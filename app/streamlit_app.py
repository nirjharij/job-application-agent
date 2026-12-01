import asyncio
import base64
import csv
import logging
import os
import time
import uuid

import streamlit as st
from langchain.messages import HumanMessage
from langgraph.types import Command

from agent import ResumeContext, build_agent
from config import CSV_FILENAME, OUTPUT_DIRECTORY
from logging_config import configure_logging
from prompts.main_agent_prompt import OFF_TOPIC_REPLY
from tools.apply_jobs_agent_tools import pending_tabs_open
from utilities.jobs_csv import (
    JOB_APPLICATION_STATUS_APPLIED,
    JOB_APPLICATION_STATUS_APPLYING,
    recover_and_reset_jobs_csv,
    update_job_row,
)
from utilities.jobs_db import mark_job_applied
from utilities.validation import _validate_prompt, _validate_resume

configure_logging()
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Job Application Agent", layout="wide")


@st.cache_resource
def get_event_loop():
    # A single persistent loop for the whole process, reused by every run() call below (including
    # the one that builds the agents) — asyncio.run() creates *and closes* a fresh loop each call,
    # which would leave apply_jobs_agent_tools.py's shared Playwright browser connection (opened
    # inside whichever loop built it) unusable from every subsequent call on a different loop, since
    # asyncio transports can't be used across event loops. See CLAUDE.md's "Applying to jobs" section
    # for the related must-use-async-API note this pitfall is adjacent to.
    return asyncio.new_event_loop()


def run(coro):
    try:
        return get_event_loop().run_until_complete(coro)
    except BaseException:
        logger.exception("Agent call failed (phase=%s)", st.session_state.get("phase"))
        raise


@st.cache_resource
def get_agents():
    return run(build_agent())


agents = get_agents()
main_agent = agents["main_agent"]

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "phase" not in st.session_state:
    # idle -> starting -> reviewing -> applying_wait -> resuming -> done
    # (resuming is shared: it's used both after "Continue" in reviewing, and after every
    # application tab is closed in applying_wait, since both are just resuming main_agent's
    # own interrupted thread — applying_wait's resume lets the now-trivial
    # request_application_review tool finish, it does no marking itself)
    st.session_state.phase = "idle"
if "main_response" not in st.session_state:
    st.session_state.main_response = None
if "pending_inputs" not in st.session_state:
    st.session_state.pending_inputs = None
if "resume_pdf" not in st.session_state:
    st.session_state.resume_pdf = None
if "user_prompt" not in st.session_state:
    st.session_state.user_prompt = None
if "schedule" not in st.session_state:
    # None for a one-off search; for repeated search, {"interval_hours", "next_run_at", "runs"}.
    st.session_state.schedule = None

RUN_ONCE = "Search once"
RUN_REPEATEDLY = "Search repeatedly"
# Phases mid-agent-call: no buttons are rendered during these (see the note above the phase handlers).
BUSY_PHASES = ("starting", "resuming")


def reset_session():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.phase = "idle"
    st.session_state.main_response = None
    st.session_state.pending_inputs = None
    st.session_state.resume_pdf = None
    st.session_state.user_prompt = None
    st.session_state.schedule = None


def stop_schedule():
    st.session_state.schedule = None


def begin_run(now: float | None = None):
    """Kick off a search with the saved prompt; with a schedule, also set when the next one is due."""
    now = time.time() if now is None else now
    st.session_state.pending_inputs = {"userPrompt": st.session_state.user_prompt}
    st.session_state.phase = "starting"
    schedule = st.session_state.schedule
    if schedule:
        schedule["next_run_at"] = now + schedule["interval_hours"] * 3600
        schedule["runs"] += 1


def start_next_cycle(now: float | None = None):
    """Start the next scheduled search on a fresh thread, keeping the prompt, resume and schedule."""
    # Jobs the previous cycle filled in are treated as applied, as on process start — otherwise every
    # cycle would find and fill in the same unmarked jobs again.
    recover_and_reset_jobs_csv(os.path.join(OUTPUT_DIRECTORY, CSV_FILENAME))
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.main_response = None
    begin_run(now)


def format_remaining(seconds: float) -> str:
    minutes = max(0, int(seconds // 60))
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


@st.fragment(run_every=30)
def schedule_countdown():
    """While waiting between scheduled runs, start the next one once it's due. Only ticks while
    this page is open in a browser tab."""
    schedule = st.session_state.schedule
    if not schedule:
        return
    remaining = schedule["next_run_at"] - time.time()
    if remaining <= 0:
        start_next_cycle()
        st.rerun(scope="app")
    next_at = time.strftime("%H:%M", time.localtime(schedule["next_run_at"]))
    st.info(
        f"Searching every {schedule['interval_hours']} h ({schedule['runs']} run(s) so far). "
        f"Next search at {next_at} (in {format_remaining(remaining)}). Keep this page open."
    )


def advance_phase(response) -> str:
    """Decide the next phase from main_agent's own response. Since resume_handler_agent and
    apply_jobs_agent now run nested under main_agent's own checkpointer/thread (see agent.py),
    their HumanInTheLoopMiddleware interrupts surface directly as main_agent's own __interrupt__
    instead of a subagent-local one — so this is the single place that inspects it, for both the
    initial call and every resume."""
    if not response.get("pathToJobsCsv"):
        messages = response.get("messages")
        if messages and messages[-1].text.strip() == OFF_TOPIC_REPLY:
            return "off_topic"
        # No jobs csv produced at all (e.g. the model never called the search tool, or the search
        # itself failed) — nothing to review or apply to yet.
        return "search_failed"
    interrupts = response.get("__interrupt__")
    if interrupts:
        action_name = interrupts[0].value["action_requests"][0]["name"]
        if action_name == "resume_corrections_and_download":
            return "reviewing"
        if action_name == "request_application_review":
            return "applying_wait"
    return "done"


config = {"configurable": {"thread_id": st.session_state.thread_id}}

with st.sidebar:
    st.header("Job Application Agent")
    st.caption(
        "Upload a resume and describe what you're looking for in one message (role, location, "
        "and platform if you have one), and it will find jobs and suggest resume tailoring for "
        "each one."
    )
    if st.button("Start new session"):
        reset_session()
        st.rerun()
    schedule = st.session_state.schedule
    if schedule:
        st.divider()
        st.markdown(f"**Repeating every {schedule['interval_hours']} h**")
        if st.session_state.phase in BUSY_PHASES:
            st.caption("You can stop repeating once the current step finishes.")
        else:
            if st.session_state.phase not in ("done", "search_failed"):
                st.caption("The next search starts once this run is done.")
            st.button("Stop repeating", type="primary", on_click=stop_schedule)

st.title("Job Application Agent")

# Phases that involve a long-running agent call are handled up front, before any
# interactive widget is rendered — this ensures the UI reflects the "busy" state
# (no clickable submit/approve buttons) on the very next rerun, closing the window
# for a duplicate click to fire a second overlapping call on the same thread.

if st.session_state.phase == "starting":
    inputs = st.session_state.pending_inputs
    st.info("Searching for jobs and analyzing your resume against them...")
    with st.spinner("Working..."):
        response = run(main_agent.ainvoke(
            {
                "messages": [HumanMessage(content=inputs["userPrompt"])],
            },
            context=ResumeContext(resume_pdf=st.session_state.resume_pdf),
            config=config,
        ))
    st.session_state.main_response = response
    st.session_state.pending_inputs = None
    st.session_state.phase = advance_phase(response)
    st.rerun()

elif st.session_state.phase == "search_failed":
    st.error(
        "Job search didn't produce any results to analyze. This can happen if the agent couldn't "
        "find matching jobs, or the search itself failed. See the message below for details, then "
        "try again with a new search."
    )
    st.write(st.session_state.main_response["messages"][-1].content)
    schedule_countdown()
    st.button("Start a new search", on_click=reset_session)

elif st.session_state.phase == "off_topic":
    # Repeating an off-topic prompt would only get the same refusal every time.
    stop_schedule()
    st.warning(OFF_TOPIC_REPLY)
    st.button("Start a new search", on_click=reset_session)

elif st.session_state.phase == "resuming":
    st.info("Continuing...")
    with st.spinner("Working..."):
        response = run(main_agent.ainvoke(
            Command(resume={"decisions": [{"type": "approve"}]}),
            context=ResumeContext(resume_pdf=st.session_state.resume_pdf),
            config=config,
        ))
    st.session_state.main_response = response
    st.session_state.phase = advance_phase(response)
    st.rerun()

elif st.session_state.phase == "applying_wait":
    if run(pending_tabs_open()):
        st.info("Applications are open in the browser — review, submit, and close each tab.")
        st.caption("This page will keep checking until every tab is closed.")
        time.sleep(2)
        st.rerun()
    else:
        st.session_state.phase = "resuming"
        st.rerun()

elif st.session_state.phase == "idle":
    # Outside the form: widgets inside one don't rerun the page, so the interval input couldn't
    # appear/disappear as the mode changes.
    run_mode = st.radio("How often?", [RUN_ONCE, RUN_REPEATEDLY], horizontal=True, key="run_mode")
    if run_mode == RUN_REPEATEDLY:
        interval_hours = st.number_input(
            "Search and apply every (hours)", min_value=1, max_value=24, value=1, step=1, key="interval_hours"
        )
        st.caption(
            "Each run still pauses for you to review resume suggestions and the filled-in applications; "
            "the next one starts after that, once the interval has passed. Keep this page open."
        )

    with st.form("search_form"):
        resume_file = st.file_uploader("Resume (PDF)", type=["pdf"])
        user_prompt = st.text_area(
            "What are you looking for?",
            placeholder="I am looking for a SDE role in Noida which is part time or contract based",
            height=100,
        )

        submitted = st.form_submit_button("Find jobs & analyze resume")

    if submitted:
        validation_error = _validate_resume(resume_file) or _validate_prompt(user_prompt)
        if validation_error:
            st.error(validation_error)
        else:
            resume_bytes = resume_file.getvalue()
            with open(os.path.join(OUTPUT_DIRECTORY, "resume.pdf"), "wb") as f:
                f.write(resume_bytes)
            st.session_state.user_prompt = user_prompt.strip()
            # Kept apart from pending_inputs (cleared after the first call): context isn't
            # checkpointed, so every later resume call has to pass it again.
            st.session_state.resume_pdf = base64.b64encode(resume_bytes).decode("utf-8")
            if run_mode == RUN_REPEATEDLY:
                st.session_state.schedule = {"interval_hours": int(interval_hours), "next_run_at": None, "runs": 0}
            begin_run()
            st.rerun()

if st.session_state.phase in ("reviewing", "done") and st.session_state.main_response:
    main_response = st.session_state.main_response

    st.subheader("Jobs found")
    csv_path = main_response.get("pathToJobsCsv")
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        st.info("No jobs were found for that role and location.")
        if st.session_state.phase == "done":
            schedule_countdown()
            st.button("Start a new search", on_click=reset_session)
    else:
        header_cols = st.columns([3, 2, 2, 3, 2])
        for col, label in zip(header_cols, ["Title", "Company", "Location", "URL", "Applied"]):
            col.markdown(f"**{label}**")
        for r in rows:
            job_key = r["url"]
            status = r.get("job_application_status", "")
            row_cols = st.columns([3, 2, 2, 3, 2])
            row_cols[0].write(r["title"])
            row_cols[1].write(r["company"])
            row_cols[2].write(r["location"])
            row_cols[3].write(r["url"])
            if status == JOB_APPLICATION_STATUS_APPLIED:
                row_cols[4].markdown("✅ Applied")
            elif status == JOB_APPLICATION_STATUS_APPLYING:
                if row_cols[4].button("Mark as Applied", key=f"mark_applied_{job_key}"):
                    mark_job_applied(job_key)
                    update_job_row(csv_path, job_key, job_application_status=JOB_APPLICATION_STATUS_APPLIED)
                    st.rerun()
            else:
                row_cols[4].write("—")

        if st.session_state.phase == "done":
            st.subheader("Agent summary")
            st.write("Agent completed execution.")
            st.table([
                {
                    "Job Title": r["title"],
                    "Resume Used": os.path.basename(r["tailored_resume_path"])
                    if r.get("tailored_resume_path") else "Not tailored",
                    "Status": "Applied"
                    if r.get("job_application_status") == JOB_APPLICATION_STATUS_APPLIED
                    else r.get("fill_status") or "Not attempted",
                }
                for r in rows
            ])
            st.write("Next step: mark jobs as applied if you submitted the application.")
            schedule_countdown()
            st.button("Start a new search", on_click=reset_session)
        else:
            tailored = [r for r in rows if r.get("resume_corrections")]
            if tailored:
                st.subheader("Resume tailoring suggestions")
                if st.session_state.phase == "reviewing":
                    st.warning(
                        "The agent is paused, waiting for you to review these suggestions. Approve/Reject "
                        "below just mark which jobs to generate a tailored resume for — click Continue when "
                        "you're done reviewing to let the agent proceed."
                    )

                for r in tailored:
                    apply_flag = str(r.get("apply_resume_corrections", "")).strip().lower() == "true"
                    status_badge = " ✅ Marked for tailoring" if apply_flag else ""
                    job_key = r["url"]
                    with st.expander(f"{r['title']} — {r['company']}{status_badge}", expanded=True):
                        for suggestion in r["resume_corrections"].split(" | "):
                            if suggestion.strip():
                                st.markdown(f"- {suggestion.strip()}")

                        if st.session_state.phase == "reviewing":
                            approve_col, reject_col = st.columns(2)
                            if approve_col.button("Approve", key=f"approve_{job_key}", type="primary" if apply_flag else "secondary"):
                                update_job_row(csv_path, job_key, apply_resume_corrections=True)
                                st.rerun()
                            if reject_col.button("Reject", key=f"reject_{job_key}", type="secondary" if apply_flag else "primary"):
                                update_job_row(csv_path, job_key, apply_resume_corrections=False)
                                st.rerun()

                        resume_path = r.get("tailored_resume_path")
                        if resume_path and os.path.exists(resume_path):
                            with open(resume_path, "rb") as rf:
                                st.download_button(
                                    "Download tailored resume",
                                    data=rf.read(),
                                    file_name=os.path.basename(resume_path),
                                    key=f"download_{job_key}",
                                )

                st.divider()
                if st.button("Continue", type="primary"):
                    st.session_state.phase = "resuming"
                    st.rerun()