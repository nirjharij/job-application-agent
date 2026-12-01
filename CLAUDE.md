# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project structure

- **`app/`** — the finished, working application. A Streamlit UI (`streamlit_app.py`) backed by
  `agent.py`, a multi-agent system built with LangChain/LangGraph: a `main_agent` that delegates to
  `job_search_agent`, `resume_handler_agent`, and `apply_jobs_agent` subagents. The Streamlit UI drives
  the full pipeline end to end: search → resume tailoring (with human review) → filling out
  applications (with a human review-and-close-tabs step) → done — see "Streamlit app" below.
  - `agent.py` only defines the `AgentState` subclasses and builds the four agents — prompts and
    tools live elsewhere so agent wiring stays readable on its own.
  - `prompts/` — one file per agent's system prompt (`main_agent_prompt.py`,
    `job_search_agent_prompt.py`, `resume_handler_agent_prompt.py`, `apply_jobs_agent_prompt.py`),
    plus `job_filler_agent_prompt.py` — the system prompt for the per-job form-filling loop inside
    `start_applying` (not a `create_agent` graph of its own; see "Applying to jobs" below).
  - `tools/` — one file per subagent's toolset (`job_search_agent_tools.py`,
    `resume_handler_agent_tools.py`, `apply_jobs_agent_tools.py`); the `call_*_agent` tools stay
    defined inline in `agent.py` since each closes over the subagent graph built in the same function.
  - `utilities/`:
    - `linkedin/linkedin_scraper.py` — the LinkedIn scraper (via the LinkedIn MCP server).
    - `linkedin/linkedin_session.py` — one-time script that writes the Playwright storage_state
      file from LinkedIn cookies (see "Setup & running" below).
    - `mcp_tools.py` — the two long-lived MCP sessions (LinkedIn for search, Playwright for
      applying) and `_call_mcp_tool`'s timeout/retry wrapper.
    - `jobs_db.py` — the Postgres `jobs_applied` dedup table helpers.
    - `jobs_csv.py` — read/update helpers for the jobs csv, the `job_application_status` values,
      and the startup recovery `recover_and_reset_jobs_csv`.
    - `applicant_profile.py` — extracts the applicant's details from the resume, cached in Postgres.
    - `validation.py` — resume upload / prompt validation for the Streamlit form.
  - `ui/browser.py` — a Playwright helper that opens a job's URL in a real browser window; no longer
    called from anywhere (superseded by `apply_jobs_agent`'s bulk-apply flow), left in place as dead
    code rather than deleted along with the feature that used it.
  - `config.py` — shared constants and `get_llm()`: `MODEL`, LLM timeout/retry settings, the
    output directory and csv filename, the LinkedIn storage_state path, and both MCP server configs.
    Split out so both `agent.py` and the tools modules can import it without a circular import.
  - `logging_config.py` — `configure_logging()`: a rotating file under `app/logs/` plus the console.
- **`notebooks/`** — the code for building the agent from scratch, in steps, with duplicated copies
  of `job_scraper.py`/`linkedin_scraper.py`. This shows how the agent was built and why; it is not
  the thing to modify when fixing/extending app behavior — `app/` is.

Tests live in `tests/` (pytest + pytest-asyncio, configured in `pyproject.toml`); run them from the
repo root with `uv run pytest`. `tests/conftest.py` has the shared fakes (`FakeRuntime`,
`FakeResumeContext`, `FakeJobSearchContext`, ...) and explains the conventions. Lint with
`uv run ruff check app` (`ruff` is a dev dependency; a `.claude` PostToolUse hook also runs it on
every edited file). There is no build step.

## Setup & running

Dependency management is via `uv` (see `pyproject.toml` / `uv.lock`); `requirements.txt` also exists
but `uv` is the primary workflow.

```bash
uv sync                                    # install dependencies
```

A `.env` file in the project root must define at least `OPENAI_API_KEY` (`LANGSMITH_*` vars are
optional, for tracing). `JOBS_DB_URI` (defaults to
`postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable` if unset — see `app/utilities/jobs_db.py`)
points at a running Postgres instance used for `main_agent`'s long-term memory store, the
`jobs_applied` dedup table, and the `applicant_profiles` cache; nothing else in the app touches Postgres.

Run the app (from the `app/` directory):
```bash
cd app
uv run --project .. streamlit run streamlit_app.py
```
Starts at `http://localhost:8501`. First load takes ~15-20s (starts the LinkedIn MCP server and
builds the agents).

Run the notebooks:
```bash
uv sync
uv run jupyter lab
```

To search jobs on LinkedIn, a one-time interactive login is required so the LinkedIn MCP server has
a session to reuse:
```bash
uvx mcp-server-linkedin@latest --login
```

The first time a search actually runs, expect a real Chromium window to flash on screen for well
under a second, then vanish — this is `mcp-server-linkedin` itself (an external `uvx`-installed
package, unrelated to `apply_jobs_agent`'s own Playwright browser below), not a bug. It deliberately
avoids running fully headless, since headless Chromium announces itself to LinkedIn via its user
agent and gets flagged as a bot; instead it launches headed, then hands off to a windowless CDP
target and closes the visible startup window — a handoff Chromium can't complete before its startup
window is drawn, so the brief flash is unavoidable. It only happens once per app run because
`get_linkedin_mcp_tools()` (`app/utilities/mcp_tools.py`) holds one MCP session open and loads tools
from it — tools from `MultiServerMCPClient.get_tools()` instead carry no session, and
`langchain_mcp_adapters` would spawn a fresh server subprocess (and flash) on *every* tool call. If a
search fails, `reset_linkedin_mcp_session()` drops the session so the next search starts a new server.
There's nothing to configure on the server side since the package isn't vendored in this repo.

`apply_jobs_agent`'s browser is the Playwright MCP server (`@playwright/mcp`, launched via `npx`, so
Node.js must be installed). To let it open LinkedIn job pages already signed in (rather than
hitting LinkedIn's sign-in wall on every run), a one-time setup seeds a storage_state file from
manually-copied `li_at` and `JSESSIONID` cookies — see `app/utilities/linkedin/linkedin_session.py`
for why (in short: signing into LinkedIn via "Sign in with Google" inside the automated browser gets
blocked by Google itself, not LinkedIn, so the login has to happen in a normal browser instead).
Both cookies are required — `li_at` alone produces an `ERR_TOO_MANY_REDIRECTS` loop on
linkedin.com, since LinkedIn also uses `JSESSIONID` as a CSRF token paired with `li_at`:
1. Log into LinkedIn normally in your everyday Chrome.
2. DevTools → Application → Cookies → `https://www.linkedin.com` → copy the `li_at` value, and
   separately the `JSESSIONID` value (including its surrounding `"` quotes, exactly as DevTools
   shows it — LinkedIn's own frontend JS reads the cookie verbatim to set a CSRF header).
3. From `app/`: `uv run --project .. python -m utilities.linkedin.linkedin_session`, paste both
   values when prompted.

This writes `app/linkedin_storage_state.json` (gitignored, same sensitivity tier as `.env`), which
`PLAYWRIGHT_MCP_CONFIG` in `config.py` passes to the server as `--storage-state`. Redo it
whenever the cookie stops working (password change, LinkedIn's "unusual activity" check, or its
natural ~1yr expiry).

## Architecture

### Agent graph (`app/agent.py`)

Four `create_agent` (LangGraph) agents. Only `main_agent` has a real checkpointer
(`InMemorySaver`) — `job_search_agent`, `resume_handler_agent`, and `apply_jobs_agent` are compiled
with `checkpointer=True`, LangGraph's "nested-only" sentinel (raises if one is ever invoked as a
root graph). All three are only ever invoked through `main_agent`'s own `call_*_agent` tools, each
passing `config=runtime.config` (main_agent's own ambient config, not a hand-built dict) rather than
a fresh `{"configurable": {"thread_id": ...}}`. That one detail is what makes this a genuine nested
LangGraph run rather than an unrelated top-level one: `runtime.config` already carries LangGraph's
internal `CONFIG_KEY_TASK_ID`/`CONFIG_KEY_CHECKPOINTER` markers (stamped on automatically since the
tool itself is executing as part of `main_agent`'s own Pregel run), so the subagent's own
`interrupt()` call is *not* caught and converted locally — it propagates straight out through the
`await subagent.ainvoke(...)` call, through the tool, through `main_agent`'s own `ToolNode` (which
explicitly re-raises `GraphInterrupt`/`GraphBubbleUp` rather than swallowing it), and is only caught
by `main_agent`'s own (non-nested) run — meaning `main_agent.ainvoke()` itself returns `__interrupt__`
whenever a nested subagent pauses. Resuming is symmetric: `main_agent.ainvoke(Command(resume=...),
config=main_config)` replays into the same nested tool call and finishes the paused subagent using
checkpoints now stored under `main_agent`'s own checkpointer, and `main_agent`'s own reasoning
continues naturally afterward in the same call (e.g. deciding to call `call_apply_jobs_agent` right
after being resumed) — no relay message needed. See "Streamlit app" below for how this drives the UI.

- **`main_agent`** (`JobApplicationAgentState`) — user-facing entry point, and the *only* way any
  subagent gets invoked at all (the Streamlit app never calls `job_search_agent`/
  `resume_handler_agent`/`apply_jobs_agent` itself — see "Streamlit app" below). Tools:
  `call_job_search_agent` (wraps `job_search_agent`), `call_resume_handler_agent` (wraps
  `resume_handler_agent`, invoked automatically right after search succeeds), and
  `call_apply_jobs_agent` (wraps `apply_jobs_agent`, invoked once tailoring is complete — see
  `prompts/main_agent_prompt.py`). It never searches, analyzes resumes, fills forms, or fabricates
  job details itself; it just relays each subagent's output — and since nested interrupts pause
  `main_agent`'s own run (see above), there's no separate "pending" flag to track: Streamlit reads
  `main_agent`'s own `__interrupt__` directly. Also carries a `PostgresStore` (see "Long-term memory"
  below) as long-term memory, entered once in `build_agent()` and never explicitly closed — it needs
  to outlive `build_agent()` for the life of the Streamlit process, same as `main_agent`'s
  `InMemorySaver`.
- **`job_search_agent`** (`JobSearchAgentState`) — `main_agent`'s subagent for the search step only.
  Tools: `job_finder` (scrapes LinkedIn via MCP, writes `job_details.csv`, returns a `Command`
  updating `pathToJobsCsv`).
- **`resume_handler_agent`** (`ResumeHandlerAgentState`) — entered only via `main_agent`'s
  `call_resume_handler_agent`. Tools: `analyze_resume_and_make_suggestions` (compares the resume PDF
  to each job description, writes suggestions + `apply_resume_corrections=False` back into the jobs
  csv), `resume_corrections_and_download` (for each row with `apply_resume_corrections=True`, has the
  LLM rewrite the resume and renders it as a PDF at `output/<company>/<name>_resume.pdf`, styled to
  match the original; every other row, or a failed rewrite, gets the original `output/resume.pdf`
  path; the original is never overwritten) — its `HumanInTheLoopMiddleware` interrupt is configured on
  this tool, and per the nested-propagation design above, pausing here pauses `main_agent`'s own run.
- **`apply_jobs_agent`** (`ApplyJobsAgentState`) — entered only via `main_agent`'s
  `call_apply_jobs_agent`; its `HumanInTheLoopMiddleware` interrupt is configured on
  `request_application_review`, not `start_applying` — every job gets opened and filled in
  automatically with no approval gate first (filling a form never submits anything, so there's
  nothing to approve), and the pause instead happens right after every job has been filled in, so the
  human can review, submit, and close each tab. `request_application_review` itself does nothing but
  serve as that pause point — it does not mark anything applied. Marking a job applied is a separate,
  independent action: a "Mark as Applied" button per job row in the Streamlit UI (see "Streamlit app"
  below), decoupled entirely from the agent run. See "Applying to jobs" below for its tools.

Key state-passing conventions:
- State vs. runtime context: state (`*AgentState`) is mutable, checkpointed, and updated by tools
  via `Command(update=...)`; context (`context_schema=` dataclass, read as `runtime.context`) is
  read-only, set by whoever calls `.ainvoke(..., context=...)`, and *not* checkpointed — so it must
  be passed again on every call, including `Command(resume=...)` calls.
- Search is LinkedIn-only — there is no `platform` concept anywhere in the pipeline. `role`,
  `location`, and `num_jobs` are parsed once by `main_agent`'s own LLM from the user's free-text
  message as `call_job_search_agent` tool-call arguments (`num_jobs` defaults to 3), which passes
  them into `job_search_agent` as `JobSearchContext`. `job_finder` takes no LLM arguments at all — it
  reads them from `runtime.context`, so the subagent's LLM can't drift from what main decided — and
  clamps `num_jobs` to `[1, 10]`. The same goes for the optional LinkedIn search filters
  (`date_posted`, `job_type`, `experience_level`, `work_type`, `easy_apply`, `sort_by`): `main_agent`
  sets them as `call_job_search_agent` arguments only when the user's message asks for them, typed as
  `Literal`s from `utilities/linkedin/search_filters.py` so the tool schema only allows the values
  `mcp-server-linkedin`'s `search_jobs` accepts. They travel as `JobSearchContext.filters`
  (a `JobSearchFilters`) down to the scraper, which sends only the ones that are set. Accounts on
  LinkedIn's redesigned job search drop every filter except `date_posted` (the server reports this
  as a `filters_dropped` section error); when `location` or work type (`f_WT`) was dropped, the
  scraper searches once more with them folded into the keywords (`"remote dev in Berlin"`), since
  that search reads them from the words of the query. The others can't be recovered, so they're
  only logged. `max_pages` stays fixed at 1 (one page already holds more than the 10-job cap);
  `start`/`tool_timeout` are on the server's internal extractor, not on its MCP tool.
- The resume PDF (base64) is `ResumeContext(resume_pdf=...)`, the `context_schema` of `main_agent`,
  `resume_handler_agent`, and `apply_jobs_agent` — not state, since it never changes during a run.
  Streamlit keeps it in `st.session_state.resume_pdf` and passes it on both the initial
  `main_agent.ainvoke` and every resume; `call_resume_handler_agent`/`call_apply_jobs_agent` forward
  it with `context=runtime.context`.
- `pathToJobsCsv` is the single source of truth for where the jobs csv lives; it flows from
  `job_finder` → `main_agent` state → the Streamlit session → `resume_handler_agent` state, and
  `call_apply_jobs_agent` reads it back out of `main_agent`'s own state (`runtime.state.get
  ("pathToJobsCsv")`, unchanged since the original search) to pass into `apply_jobs_agent`.
- The applicant's details (name/email/phone/etc.) aren't collected in the form — they're extracted
  from the resume by `get_or_extract_applicant_profile` (`utilities/applicant_profile.py`, cached in
  Postgres by resume hash), called from `start_applying` with `runtime.context.resume_pdf`.
- The jobs csv itself accumulates columns as the pipeline progresses: scraper output
  (`title`/`company`/`location`/.../`description`/`url`) → `+resume_corrections`,
  `+apply_resume_corrections` (from analysis) → `+tailored_resume_path` (from download) →
  `+job_application_status`, `+fill_status` (from `start_applying`: status `"applying"`, and one of
  `FILL_STATUSES` in `tools/apply_jobs_agent_tools.py`, the labels the job-filler prompt must reply
  with) → `job_application_status="applied"` (from the "Mark as Applied" button). The csv status is
  only for the UI; whether a job has been applied to, for dedup across searches, lives in Postgres
  (`jobs_applied`) — see "Long-term memory & dedup" below.
- The Streamlit "Approve"/"Reject" buttons during the `reviewing` phase do not go through the
  human-in-the-loop `Command(resume=...)` decision at all — they just flip `apply_resume_corrections` True/False
  directly in the csv via `update_job_row`. The single "Continue" button always resumes the
  interrupted graph with `{"type": "approve"}` regardless of which rows were picked; the interrupt
  exists purely to pause before generation so the human can review suggestions, not to gate
  individual rows through the HITL mechanism itself.

### Long-term memory & dedup (`app/utilities/jobs_db.py`)

A single Postgres instance (`JOBS_DB_URI`) serves three unrelated purposes:
- **`main_agent`'s long-term memory** — a `langgraph.store.postgres.PostgresStore`, passed as
  `store=` to `main_agent`'s `create_agent(...)` call. `PostgresStore.from_conn_string(...)` is a
  context manager; `build_agent()` enters it manually (`.__enter__()`) and never exits, so the pool
  survives for the process lifetime rather than closing the moment `build_agent()` returns.
- **`jobs_applied` dedup table** — a plain table (`id UUID PRIMARY KEY, url TEXT UNIQUE, applied_at`)
  managed by hand-written SQL in `jobs_db.py`, unrelated to the store's own internal tables. `id` is
  `uuid.uuid5(uuid.NAMESPACE_URL, url)` — deterministic, so the same job url always maps to the same
  row without needing a prior lookup to get an id. `mark_job_applied(url)` is called directly from
  `streamlit_app.py`'s per-job "Mark as Applied" button handler (see "Streamlit app" below) — not from
  any `apply_jobs_agent` tool — once the human clicks it for that specific job. It is also called at
  startup by `recover_and_reset_jobs_csv` (`utilities/jobs_csv.py`, from `build_agent()`) for every
  row of the previous run's csv still at `job_application_status="applying"`, before that csv is
  deleted. `is_job_applied(url)` gates `linkedin_scraper.py` so already-applied jobs are skipped
  before being written to a new search's csv. Urls are normalized (query string, fragment, and
  trailing slash stripped) before hashing, so LinkedIn's tracking params don't change the id.
- **`applicant_profiles` cache** — `utilities/applicant_profile.py` stores each resume's extracted
  applicant profile, keyed by a sha256 of the resume, so it is extracted once per resume.

### Streamlit app (`app/streamlit_app.py`)

A phase-based state machine driven by `st.session_state.phase`:
`idle → starting → reviewing → applying_wait → resuming → done` (plus a `search_failed` branch).
Everything runs on a single LangGraph thread (`st.session_state.thread_id`) against `main_agent`
only — there is no separate thread or direct `.ainvoke()` call for `resume_handler_agent`/
`apply_jobs_agent` anymore, since their interrupts now surface as `main_agent`'s own `__interrupt__`
(see "Agent graph" above).

`starting` makes the initial `main_agent.ainvoke({...})` call (search + resume analysis, since
`main_agent` chains into `call_resume_handler_agent` itself in the same turn). `resuming` makes every
subsequent call, always `main_agent.ainvoke(Command(resume={"decisions": [{"type": "approve"}]}),
config=main_config)` — used both after "Continue" in `reviewing` and after every tab closes in
`applying_wait`. Both phases funnel their response through a shared `advance_phase()` helper that:
- returns `search_failed` if `pathToJobsCsv` is still missing,
- else, if `response.get("__interrupt__")` is set, inspects
  `response["__interrupt__"][0].value["action_requests"][0]["name"]` (the `HITLRequest` shape
  `HumanInTheLoopMiddleware` raises) to tell the two possible pauses apart —
  `"resume_corrections_and_download"` → `reviewing`, `"request_application_review"` → `applying_wait`,
- else → `done`.

`applying_wait` is a pure poll loop, independent of any agent call: while `pending_tabs_open()`
(`tools/apply_jobs_agent_tools.py`) reports any job tab still open, it shows a waiting message,
sleeps briefly, and reruns; once every tab is closed, it just sets phase to `resuming` — the actual
resume (which lets the now-trivial `request_application_review` tool finish, so `main_agent`'s run
can complete) happens there, uniformly with every other resume. Once the run completes, `done` shows
a "Mark as Applied" button in the "Jobs found" table for each job row at `job_application_status="applying"`.
The "Agent summary" under it is rendered from the csv, not from `main_agent`'s final message: a fixed
"Agent completed execution." line, a Job Title / Resume Used / Status table, and a fixed next-step
line. That's also why none of the agents/tools append "Next step: ..." text to their outputs anymore.

**Repeated search.** The `idle` form offers "Search once" or "Search repeatedly" plus an interval in
hours (shown only for the latter; both widgets sit outside the `st.form`, since widgets inside one
don't rerun the page). Repeating sets `st.session_state.schedule` (`interval_hours`, `next_run_at`,
`runs`); `begin_run()` sets `next_run_at` one interval after each run *starts*. Every cycle is the
full pipeline, human review pauses included. While `done`/`search_failed`, the
`schedule_countdown()` fragment (`st.fragment(run_every=30)`) shows the countdown and, once due,
calls `start_next_cycle()`: `recover_and_reset_jobs_csv` (so the last cycle's filled-in jobs count as
applied and aren't refilled), a fresh `thread_id`, and the saved `user_prompt`/`resume_pdf`. The
sidebar's "Stop repeating" button only clears the schedule. It isn't rendered during `BUSY_PHASES`,
so it never interrupts an agent call, and the current run's results stay on screen. `off_topic` and
"Start new session"/"Start a new search" also stop it. The schedule lives in the browser session, so
it only ticks while the page is open.

Phases that call a long-running agent (`starting`, `resuming`) are handled at the very top of the
script, before any interactive widget renders — this ensures the "busy" UI state (no clickable
buttons) is shown on the very next rerun, closing the window for a duplicate click to fire a second
overlapping call on the same LangGraph thread. `applying_wait` follows the same convention.

### Scraper

- **`app/utilities/linkedin/linkedin_scraper.py`** — LinkedIn: goes through the `mcp-server-linkedin`
  MCP server (`langchain_mcp_adapters.MultiServerMCPClient`, stdio transport) rather than scraping
  HTML directly, since LinkedIn exposes no structured job schema. `_parse_job_posting_text` is a
  best-effort heuristic split of unstructured MCP text output into company/location/description
  (company = first line, location = first line containing `" · "`, description = text after "About
  the job"). `linkedin_tool_messages_to_csv` is an alternate path for consolidating results when the
  LLM calls the LinkedIn MCP tools directly via dynamic tool selection, instead of going through
  `scrape_linkedin_jobs_to_csv`.

The output csv schema is `title, company, location, employment_type, date_posted, salary_min,
salary_max, salary_currency, description, url`.

### Applying to jobs (`app/tools/apply_jobs_agent_tools.py`)

`apply_jobs_agent` itself has only two tools, `start_applying` and `request_application_review`, and
never touches the browser. `prompts/apply_jobs_agent_prompt.py` just tells it to call them in that
order. All browser work happens inside `start_applying`, using the Playwright MCP server's tools
(`browser_tabs`, `browser_snapshot`, `browser_click`, `browser_type`, `browser_fill_form`,
`browser_file_upload`, `browser_navigate`, ...).

- `start_applying` reads every row in the jobs csv (deliberately unfiltered — whether a job's resume
  was tailored/approved is an independent decision from whether to apply to it), gets the applicant's
  details (extracted from the resume, see above), and then fills in each job **sequentially**, one at
  a time. For each job it sets `job_application_status="applying"` in the csv, runs `_fill_one_job`,
  and writes the result to `fill_status`. It is *not* gated, so the whole fill-in loop runs
  automatically once it's called, and it returns a one-line-per-job summary.
- `_fill_one_job` is a plain `llm.bind_tools(mcp_tools)` loop, not a `create_agent` graph: a fresh
  conversation per job (system prompt `prompts/job_filler_agent_prompt.py`, plus the job's url,
  description, tailored resume path, and applicant details), capped at `_MAX_STEPS_PER_JOB` LLM turns.
  A fresh conversation per job keeps one job's page snapshots from filling up the next job's context.
  The prompt tells the model to open the job in a new tab (`browser_tabs` action=`new`), so every
  earlier job's filled-in tab stays open; never to submit or log in; and to finish with exactly one
  of `FILL_STATUSES` (`_to_fill_status` maps its reply onto one, falling back to "Could not complete").
  A tool error is returned to the model as a `ToolMessage` rather than ending the job.
- Jobs run sequentially, not with `asyncio.gather`, because they all share one browser and its
  "current tab" — running them concurrently would race on it.
- The browser is a single Playwright MCP session (`get_apply_jobs_mcp_tools()` in
  `utilities/mcp_tools.py`): launched lazily on the first `start_applying` call, then held open for
  the app's entire process lifetime, the same way `get_linkedin_mcp_tools()` holds the LinkedIn
  session. `PLAYWRIGHT_MCP_CONFIG` (`config.py`) launches it headed with `--isolated` and
  `--storage-state` (the LinkedIn cookies file, see "Setup & running"), plus
  `--allow-unrestricted-file-access` so `browser_file_upload` can read the tailored resume from
  `output/`. `browser_close` is filtered out of the tool list, since an accidental call would kill
  the shared browser. There is no reset for this session (unlike `reset_linkedin_mcp_session()`), so
  if the MCP server dies the Streamlit process needs restarting.
- **`streamlit_app.py` runs everything on one persistent event loop, not a fresh `asyncio.run()` per
  call.** `asyncio.run()` creates a new loop and closes it when the coroutine returns. Both MCP
  sessions are stdio subprocess connections opened inside whichever loop first used them and reused
  for the process's lifetime; asyncio transports can't be used across event loops, so calling them
  from a later `asyncio.run()` loop fails with a "transport closed" error (or a hang) the first time a
  tool is called, not when the session is opened. `streamlit_app.py` avoids this with
  `get_event_loop()` (an `@st.cache_resource`-cached `asyncio.new_event_loop()`) and a `run(coro)`
  helper that calls `get_event_loop().run_until_complete(coro)` — used for every agent call in the
  file, including the one inside `get_agents()` that runs `build_agent()` itself, plus
  `pending_tabs_open()`.
- `request_application_review` is the tool `HumanInTheLoopMiddleware` gates
  (`interrupt_on={"request_application_review": True}` in `agent.py`) — the pause happens right before
  it runs, after every job has already been opened and filled in, not before any browser action (see
  `apply_jobs_agent` in "Agent graph" above for why filling isn't gated). It does nothing but serve as
  that pause point and returns a confirmation string once resumed. The "wait for the human to review,
  submit, and close every tab" logic lives in Streamlit's `applying_wait` phase (see "Streamlit app"
  above), which polls `pending_tabs_open()` — a `browser_tabs` action=`list` call on the shared
  session, true while any tab is on a url other than `about:blank` (and assumed true if the call
  fails) — and only moves on to resuming `main_agent` once every tab is closed. Marking a job applied
  is fully decoupled from this tool/interrupt: once the run completes, `streamlit_app.py` shows a
  "Mark as Applied" button per job row whose `job_application_status` is `"applying"`, and clicking it
  calls `mark_job_applied` + `update_job_row` directly — a plain Streamlit action, not a graph call.

### Model

Every LLM call (all four agents, `_fill_one_job`, and the direct calls inside the resume and
applicant-profile tools) goes through `get_llm()` in `app/config.py`: `MODEL = "gpt-5-nano"` with a
shared `LLM_TIMEOUT_SECONDS`/`LLM_MAX_RETRIES` policy (retries are the provider SDK's own backoff).
`build_agent()` builds one instance and shares it across all four agents. The number of jobs per
search (1-10, default 3) reaches `job_finder` through `JobSearchContext` rather than as a
`job_finder` tool argument, to bound scraping time/LLM cost reliably (see "Key state-passing
conventions" above).
