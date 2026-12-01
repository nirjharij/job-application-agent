import logging
import re

from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import ToolRuntime, tool

from config import get_llm
from prompts.job_filler_agent_prompt import JOB_FILLER_AGENT_SYSTEM_PROMPT
from utilities.applicant_profile import get_or_extract_applicant_profile
from utilities.jobs_csv import (
    JOB_APPLICATION_STATUS_APPLYING,
    read_job_rows,
    update_job_row,
)
from utilities.mcp_tools import MCPConnectionError, get_apply_jobs_mcp_tools, get_current_apply_jobs_session

# Bounds each job's tool-calling loop below so a confused model can't run forever on one job.
_MAX_STEPS_PER_JOB = 40

# Must match the labels JOB_FILLER_AGENT_SYSTEM_PROMPT tells the model to reply with.
FILL_STATUSES = ("Form filled", "Needs manual sign-in", "No apply option found", "Could not complete")
FILL_STATUS_FALLBACK = "Could not complete"


def _to_fill_status(reply: str) -> str:
    for status in FILL_STATUSES:
        if status.lower() in reply.lower():
            return status
    return FILL_STATUS_FALLBACK

logger = logging.getLogger(__name__)

async def _fill_one_job(llm_with_tools, tools_by_name: dict, job: dict, profile_lines: str) -> str:
    """Drive a single job application to completion via a plain bind_tools() + loop"""
    messages = [
        SystemMessage(content=JOB_FILLER_AGENT_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"URL: {job['url']}\n"
            f"Description: {job.get('description', '')}\n"
            f"Tailored resume file: {job.get('tailored_resume_path') or 'none'}\n\n"
            f"Applicant details:\n{profile_lines}"
        )),
    ]
    for _ in range(_MAX_STEPS_PER_JOB):
        response = await llm_with_tools.ainvoke(messages)
        messages.append(response)

        logger.info("Tool calls for Applying to job %s", str(response.tool_calls))

        if not response.tool_calls:
            return str(response.content)
        for call in response.tool_calls:
            tool_fn = tools_by_name.get(call["name"])
            if tool_fn is None:
                messages.append(ToolMessage(content=f"Unknown tool '{call['name']}'.", tool_call_id=call["id"]))
                continue
            try:
                result = await tool_fn.ainvoke(call)
            except Exception as e:
                logger.exception("Tool '%s' failed while filling job %s", call["name"], job.get("url"))
                messages.append(ToolMessage(content=f"Tool '{call['name']}' failed: {e}", tool_call_id=call["id"]))
                continue
            messages.append(result)
    return FILL_STATUS_FALLBACK

@tool
async def start_applying(runtime: ToolRuntime) -> str:
    """Fill out every job application in the jobs csv, one at a time, each in its own fresh \
    conversation so nothing from one job carries over to the next. Call this once, exactly once, \
    before touching the browser."""
    csv_path = runtime.state.get("pathToJobsCsv")
    if not csv_path:
        return ToolMessage("No jobs csv path found in state.", tool_call_id=runtime.tool_call_id)

    rows = read_job_rows(csv_path)

    if not rows:
        return ToolMessage("No jobs found in the csv — nothing to apply to.", tool_call_id=runtime.tool_call_id)

    resume_pdf = runtime.context.resume_pdf
    profile = await get_or_extract_applicant_profile(resume_pdf) if resume_pdf else {}
    profile_lines = "\n".join(f"- {k}: {v}" for k, v in profile.items() if v) or "(none provided)"

    try:
        tools = await get_apply_jobs_mcp_tools()
    except MCPConnectionError as e:
        return ToolMessage(f"Could not start applying: {e}", tool_call_id=runtime.tool_call_id)
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = get_llm().bind_tools(tools)

    # Sequential, not asyncio.gather: every job shares the same underlying browser, which only ever
    # has one "current" tab — running jobs concurrently would race on that shared focus state (unlike
    # resume_handler_agent_tools.py's parallel LLM calls, which touch no shared browser state).
    results = []
    for job in rows:
        update_job_row(csv_path, job["url"], job_application_status=JOB_APPLICATION_STATUS_APPLYING)
        try:
            fill_status = _to_fill_status(await _fill_one_job(llm_with_tools, tools_by_name, job, profile_lines))
        except Exception:
            logger.exception("Filling job %s failed", job["url"])
            fill_status = FILL_STATUS_FALLBACK
        update_job_row(csv_path, job["url"], fill_status=fill_status)
        results.append(f"- {job['title']}: {fill_status}")

    return ToolMessage(
        f"Processed {len(rows)} job(s):\n" + "\n".join(results),
        tool_call_id=runtime.tool_call_id,
    )

async def pending_tabs_open() -> bool:
    """True if any tab this run opened is still open. Polled by the Streamlit UI to decide when to \
    resume apply_jobs_agent's request_application_review interrupt — the actual wait for the human \
    to review, submit, and close each tab happens there, not inside this module."""
    session = get_current_apply_jobs_session()
    if session is None:
        return False
    try:
        result = await session.call_tool("browser_tabs", {"action": "list"})
        text = result.content[0].text if result.content else ""
    except Exception:
        logger.exception("Failed to check open tabs via MCP — assuming tabs are still open")
        return True
    urls = re.findall(r"\]\((\S+)\)", text)
    return any(url != "about:blank" for url in urls)

@tool
async def request_application_review(runtime: ToolRuntime) -> str:
    """Pause here so the human can review, submit, and close every job's browser tab — call this \
    once, immediately after start_applying returns. The system automatically pauses for human \
    approval the moment you call it, and only resumes once every tab has been closed, so there's \
    nothing to confirm in chat before or after calling it."""
    return ToolMessage(
        "Every application tab has been reviewed and closed.",
        tool_call_id=runtime.tool_call_id,
    )
