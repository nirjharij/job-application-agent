from types import SimpleNamespace

import pytest

from tools import apply_jobs_agent_tools as aj
from tools.apply_jobs_agent_tools import (
    _MAX_STEPS_PER_JOB,
    FILL_STATUS_FALLBACK,
    FILL_STATUSES,
    _fill_one_job,
    _to_fill_status,
    pending_tabs_open,
    request_application_review,
    start_applying,
)

from conftest import CSV_FIELDNAMES, FakeResponse, FakeResumeContext, FakeRuntime, read_csv, write_csv

JOB = {"url": "https://x/jobs/view/1/", "description": "Python role", "tailored_resume_path": "/r.pdf"}


class FakeTool:
    def __init__(self, name, result="ok"):
        self.name = name
        self.result = result
        self.calls = []

    async def ainvoke(self, call):
        self.calls.append(call)
        return SimpleNamespace(content=self.result, tool_call_id=call["id"])


# --- _fill_one_job --------------------------------------------------------------------------


async def test_fill_one_job_returns_the_models_summary(fake_llm):
    llm = fake_llm("Filled in the application.")
    assert await _fill_one_job(llm, {}, JOB, "- name: Jane") == "Filled in the application."


async def test_fill_one_job_prompt_carries_the_job_and_the_applicant(fake_llm):
    llm = fake_llm("done")
    await _fill_one_job(llm, {}, JOB, "- name: Jane\n- email: jane@example.com")

    human = llm.calls[0][1].content
    assert "URL: https://x/jobs/view/1/" in human
    assert "Description: Python role" in human
    assert "Tailored resume file: /r.pdf" in human
    assert "- email: jane@example.com" in human


async def test_fill_one_job_reports_a_missing_tailored_resume_as_none(fake_llm):
    llm = fake_llm("done")
    await _fill_one_job(llm, {}, {"url": "https://x/1", "description": ""}, "(none provided)")
    assert "Tailored resume file: none" in llm.calls[0][1].content


async def test_fill_one_job_dispatches_tool_calls_and_feeds_results_back(fake_llm):
    navigate = FakeTool("browser_navigate")
    llm = fake_llm(
        FakeResponse("", [{"name": "browser_navigate", "id": "t1", "args": {}}]),
        FakeResponse("Submitted the form."),
    )

    result = await _fill_one_job(llm, {"browser_navigate": navigate}, JOB, "- name: Jane")

    assert result == "Submitted the form."
    assert navigate.calls == [{"name": "browser_navigate", "id": "t1", "args": {}}]
    # The tool result is appended to the history the second model call sees.
    assert len(llm.calls[1]) == 4


async def test_fill_one_job_reports_an_unknown_tool_without_stopping(fake_llm):
    llm = fake_llm(
        FakeResponse("", [{"name": "nope", "id": "t1", "args": {}}]),
        FakeResponse("Recovered."),
    )

    assert await _fill_one_job(llm, {}, JOB, "-") == "Recovered."
    assert llm.calls[1][-1].content == "Unknown tool 'nope'."


async def test_fill_one_job_gives_up_after_the_step_cap(fake_llm):
    llm = fake_llm(FakeResponse("", [{"name": "nope", "id": "t1", "args": {}}]))

    assert await _fill_one_job(llm, {}, JOB, "-") == FILL_STATUS_FALLBACK
    assert len(llm.calls) == _MAX_STEPS_PER_JOB


# --- _to_fill_status ------------------------------------------------------------------------


@pytest.mark.parametrize("status", FILL_STATUSES)
def test_an_exact_label_maps_to_itself(status):
    assert _to_fill_status(status) == status


def test_a_label_is_found_case_insensitively_inside_extra_text():
    assert _to_fill_status("Status: needs MANUAL sign-in.") == "Needs manual sign-in"


def test_an_unrecognized_reply_falls_back():
    assert _to_fill_status("I filled some of it in.") == FILL_STATUS_FALLBACK


# --- start_applying -------------------------------------------------------------------------


async def test_start_applying_without_a_csv_path():
    result = await start_applying.coroutine(runtime=FakeRuntime(state={}))
    assert result.content == "No jobs csv path found in state."


async def test_start_applying_with_an_empty_csv(tmp_path):
    path = write_csv(tmp_path / "jobs.csv", [], CSV_FIELDNAMES)
    result = await start_applying.coroutine(runtime=FakeRuntime(state={"pathToJobsCsv": path}))
    assert result.content == "No jobs found in the csv — nothing to apply to."


@pytest.fixture
def apply_env(monkeypatch, fake_llm):
    """Stubs the two things start_applying reaches for after its guards: MCP tools and the model."""

    def _setup(fill_results=None):
        llm = fake_llm("done")
        monkeypatch.setattr(aj, "get_llm", lambda: llm)

        async def fake_tools():
            return [FakeTool("browser_navigate")]

        monkeypatch.setattr(aj, "get_apply_jobs_mcp_tools", fake_tools)

        seen = []

        async def fake_fill(llm_with_tools, tools_by_name, job, profile_lines):
            seen.append((job, profile_lines))
            outcome = (fill_results or {}).get(job["url"], "Form filled")
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(aj, "_fill_one_job", fake_fill)
        return seen

    return _setup


async def test_start_applying_processes_every_row_sequentially(jobs_csv, apply_env):
    seen = apply_env()
    runtime = FakeRuntime(state={"pathToJobsCsv": jobs_csv}, context=FakeResumeContext())

    result = await start_applying.coroutine(runtime=runtime)

    assert [job["url"] for job, _ in seen] == [
        "https://www.linkedin.com/jobs/view/111/",
        "https://www.linkedin.com/jobs/view/222/",
    ]
    assert "Processed 2 job(s):" in result.content


async def test_start_applying_formats_the_applicant_profile(jobs_csv, apply_env, monkeypatch):
    seen = apply_env()
    profile = {"name": "Jane", "email": "jane@example.com", "phone": "", "notice_period": None}

    async def fake_extract(resume_pdf):
        assert resume_pdf == "fake-pdf-bytes"
        return profile

    monkeypatch.setattr(aj, "get_or_extract_applicant_profile", fake_extract)
    runtime = FakeRuntime(state={"pathToJobsCsv": jobs_csv}, context=FakeResumeContext("fake-pdf-bytes"))

    await start_applying.coroutine(runtime=runtime)

    _, profile_lines = seen[0]
    assert profile_lines == "- name: Jane\n- email: jane@example.com"  # blank fields are dropped


async def test_start_applying_falls_back_when_there_is_no_resume(jobs_csv, apply_env):
    seen = apply_env()
    runtime = FakeRuntime(state={"pathToJobsCsv": jobs_csv}, context=FakeResumeContext(None))

    await start_applying.coroutine(runtime=runtime)
    assert seen[0][1] == "(none provided)"


async def test_start_applying_falls_back_when_nothing_was_extracted(jobs_csv, apply_env, monkeypatch):
    seen = apply_env()

    async def fake_extract(resume_pdf):
        return {}

    monkeypatch.setattr(aj, "get_or_extract_applicant_profile", fake_extract)
    runtime = FakeRuntime(state={"pathToJobsCsv": jobs_csv}, context=FakeResumeContext("fake-pdf-bytes"))

    await start_applying.coroutine(runtime=runtime)
    assert seen[0][1] == "(none provided)"


async def test_start_applying_reports_a_failed_job_without_aborting_the_rest(jobs_csv, apply_env):
    seen = apply_env({"https://www.linkedin.com/jobs/view/111/": RuntimeError("tab crashed")})
    runtime = FakeRuntime(state={"pathToJobsCsv": jobs_csv}, context=FakeResumeContext())

    result = await start_applying.coroutine(runtime=runtime)

    assert len(seen) == 2  # the second job still ran
    assert f"- Backend Engineer: {FILL_STATUS_FALLBACK}" in result.content
    assert "- Data Engineer: Form filled" in result.content


async def test_start_applying_saves_each_jobs_fill_status_to_the_csv(jobs_csv, apply_env):
    apply_env({"https://www.linkedin.com/jobs/view/111/": "Needs manual sign-in"})
    runtime = FakeRuntime(state={"pathToJobsCsv": jobs_csv}, context=FakeResumeContext())

    await start_applying.coroutine(runtime=runtime)

    rows, _ = read_csv(jobs_csv)
    assert [r["fill_status"] for r in rows] == ["Needs manual sign-in", "Form filled"]


async def test_start_applying_binds_the_mcp_tools_to_the_model(jobs_csv, apply_env, monkeypatch):
    apply_env()
    runtime = FakeRuntime(state={"pathToJobsCsv": jobs_csv}, context=FakeResumeContext())
    await start_applying.coroutine(runtime=runtime)

    assert [t.name for t in aj.get_llm().bound_tools] == ["browser_navigate"]


# --- pending_tabs_open ----------------------------------------------------------------------


async def test_pending_tabs_open_is_false_before_the_browser_has_launched(monkeypatch):
    # A bare read: polling must never trigger the lazy MCP launch just to answer the question.
    monkeypatch.setattr(aj, "get_current_apply_jobs_session", lambda: None)
    assert await pending_tabs_open() is False


def _session(monkeypatch, text, has_content=True):
    content = [SimpleNamespace(text=text)] if has_content else []

    class Session:
        async def call_tool(self, name, args):
            assert (name, args) == ("browser_tabs", {"action": "list"})
            return SimpleNamespace(content=content)

    monkeypatch.setattr(aj, "get_current_apply_jobs_session", lambda: Session())


@pytest.mark.parametrize(
    "tab_list,expected",
    [
        ("- 0: [Backend Engineer](https://x/jobs/view/1/)", True),
        ("- 0: [New Tab](about:blank)", False),
        ("- 0: [New Tab](about:blank)\n- 1: [New Tab](about:blank)", False),
        ("- 0: [New Tab](about:blank)\n- 1: [Job](https://x/jobs/view/1/)", True),
        ("no tabs", False),
    ],
)
async def test_pending_tabs_open_reads_the_tab_list(monkeypatch, tab_list, expected):
    _session(monkeypatch, tab_list)
    assert await pending_tabs_open() is expected


async def test_pending_tabs_open_is_false_when_the_tool_returns_nothing(monkeypatch):
    _session(monkeypatch, "", has_content=False)
    assert await pending_tabs_open() is False


async def test_a_titled_markdown_link_matches_nothing(monkeypatch):
    # The regex captures \S+, which cannot span the space before a link title, so a titled link
    # yields no url at all. Pinned because it makes a genuinely open tab look closed and would
    # let the UI resume the interrupt early.
    _session(monkeypatch, '- 0: [Job](https://x/jobs/view/1/ "Backend Engineer")')
    assert await pending_tabs_open() is False


# --- request_application_review --------------------------------------------------------------


async def test_request_application_review_returns_a_confirmation():
    result = await request_application_review.coroutine(runtime=FakeRuntime(tool_call_id="c9"))

    assert result.content == "Every application tab has been reviewed and closed."
    assert result.tool_call_id == "c9"


async def test_request_application_review_does_not_mark_anything_applied(monkeypatch):
    # Marking a job applied is now an independent Streamlit button, not this tool's job.
    calls = []
    monkeypatch.setattr(aj, "mark_job_applied", calls.append, raising=False)
    await request_application_review.coroutine(runtime=FakeRuntime())

    assert calls == []
