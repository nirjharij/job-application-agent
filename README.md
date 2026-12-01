# Job Application Agent

An AI agent that searches LinkedIn for jobs, analyzes your resume against each job description,
produces tailored versions of the resume for the jobs you approve, and then fills in the
application forms in a real browser for you to review and submit. It never submits an
application itself.

## How it works

1. **Search**: describe what you're looking for in one message (e.g. "SDE role in Noida, part
   time or contract, 5 jobs"). The agent searches LinkedIn and skips jobs you've already applied
   to. It returns 3 jobs by default, up to 10.
2. **Resume review**: for each job, it suggests changes to your resume. You approve or reject each
   job's suggestions, then click **Continue**.
3. **Tailoring**: approved jobs get an LLM-rewritten resume PDF, saved under
   `app/output/<company>/`. The rest use your original resume.
4. **Applying**: a browser window opens one tab per job, and the agent fills in each application
   form using details extracted from your resume, uploading the matching resume. It stops before
   submitting. If a page needs you to sign in, it waits for you.
5. **Your review**: check each tab, submit the ones you want, and close every tab. The app
   continues once all tabs are closed.
6. **Done**: click **Mark as Applied** for each job you submitted, so future searches skip it.

## Architecture: multi-agent system

The app is built with LangChain/LangGraph (`app/agent.py`). A main **job application agent**
orchestrates three subagents, each with its own system prompt and tools:

```mermaid
flowchart LR
    UI[Streamlit UI] --> M[Job application agent<br/>main_agent]
    M -->|call_job_search_agent| S[Job search agent]
    M -->|call_resume_handler_agent| R[Resume handler agent]
    M -->|call_apply_jobs_agent| A[Apply jobs agent]
    S --> LI[(LinkedIn MCP server)]
    A --> PW[(Playwright MCP browser)]
```

- **Job application agent (`main_agent`)** — the only agent the UI talks to. It reads the role,
  location, number of jobs and any LinkedIn filters (date posted, job type, experience level, work
  type, Easy Apply, sort order) from your message. Then it calls the subagents in order: search,
  then resume handling, then applying. It never searches, edits resumes or fills forms itself. It
  keeps long-term memory in Postgres.
- **Job search agent**: its `job_finder` tool searches LinkedIn through the LinkedIn MCP server,
  skips jobs you've already applied to, and writes the results to `app/output/job_details.csv`.
- **Resume handler agent**: `analyze_resume_and_make_suggestions` compares your resume with each
  job description. The run then pauses for your review. `resume_corrections_and_download` writes a
  tailored resume PDF for each job you approved.
- **Apply jobs agent**: `start_applying` opens each job in its own tab of a Playwright browser and
  fills in the form, one job at a time. It never submits. `request_application_review` then pauses
  the run while you review, submit and close the tabs.

The steps share one jobs csv, which gains columns as the pipeline runs: suggestions, tailored resume
path, application status. When a subagent pauses for your review, the main agent's whole run pauses
too, and the UI resumes it once you've finished.

## Project structure

```
job_application_agent/
├── app/                        # the finished, working application — run this to use the tool
│   ├── streamlit_app.py        # Streamlit UI: search → resume review → applying → done
│   ├── agent.py                # builds the main agent and its three subagents
│   ├── config.py               # model, timeouts, output paths, MCP server configs
│   ├── logging_config.py       # rotating log file under app/logs/ plus the console
│   ├── prompts/                # one system prompt per agent, plus the per-job form-filler prompt
│   ├── tools/                  # one toolset per subagent (job search, resume handler, apply jobs)
│   ├── utilities/
│   │   ├── linkedin/           # LinkedIn scraper, search filters, storage-state setup script
│   │   ├── mcp_tools.py        # long-lived LinkedIn and Playwright MCP sessions
│   │   ├── jobs_db.py          # Postgres table of applied jobs (dedup across searches)
│   │   ├── jobs_csv.py         # jobs csv read/update helpers and startup recovery
│   │   ├── applicant_profile.py# applicant details extracted from the resume, cached in Postgres
│   │   └── validation.py       # resume upload and prompt validation
│   ├── output/                 # jobs csv and tailored resumes (generated)
│   └── logs/                   # app logs (generated)
├── evals/                      # LangSmith evaluations for the main agent and job search agent
├── tests/                      # pytest unit tests
└── notebooks/                  # building the agent from scratch, step by step
```

The notebooks show how the agent was built and why. To change how the app behaves, edit `app/`.

## Tests

The unit tests live in `tests/` and use pytest with pytest-asyncio. They run fully offline:
`tests/conftest.py` supplies fakes for agent runtimes and contexts. LinkedIn, the browser and
Postgres are stubbed out per test, so you don't need API keys or services.

```bash
uv run pytest              # run the whole suite
uv run ruff check app      # lint
```

| File | Covers |
| --- | --- |
| `test_job_search_agent_tools.py` | `job_finder`: argument clamping, csv path, failure messages |
| `test_resume_handler_agent_tools.py` | resume analysis, suggestions, tailored PDF generation |
| `test_apply_jobs_agent_tools.py` | `start_applying`, the per-job fill loop, fill statuses, open-tab check |
| `test_linkedin_scraper.py` | LinkedIn search/details parsing, filters, retries, dedup |
| `test_linkedin_session.py` | the LinkedIn storage-state setup script |
| `test_jobs_db.py` | applied-jobs table and url normalization |
| `test_streamlit_helpers.py` | Streamlit phase transitions, csv row updates, repeated-search scheduling |

## Evals

`evals/` holds [LangSmith](https://smith.langchain.com/) evaluations. They need `OPENAI_API_KEY` and
`LANGSMITH_API_KEY` in `.env`. Run them from the repo root.

**Job application agent (`main_agent`)**: checks that it reads your message correctly and calls
the subagents in the right order. `run_main_agent.py` rebuilds the main agent with its real prompt
and model, but with stub subagent tools, so nothing is scraped or filled in. The evaluators in
`main_agent_evaluators.py` are:
- `search_decision`
- `role_match`
- `location_match`
- `num_jobs_match`
- `pipeline_order`

The examples come from the `JobApplicationDataset` LangSmith dataset, whose source rows are in
`evals/job_search_dataset.csv`.

```bash
uv run python evals/run_eval.py
```

**Job search agent**: runs against the `JobSearchAgentDataset`. It has two kinds of evaluators:
- **Code evaluators** in `job_search_agent_evaluators.py`. These check that `job_finder` was called
  once, how the outcome was reported, the job count, the required fields and the location.
- **LLM-as-judge evaluators** in `job_search_agent_judges.py`. `grounded_summary` checks that the
  agent's summary is backed by the tool output, and `title_relevance` checks that the job titles
  fit the requested role.

```bash
uv run python evals/create_job_search_dataset.py        # once: create the dataset in LangSmith
uv run python evals/run_job_search_eval.py              # stub mode: fake scraper, no LinkedIn calls
uv run python evals/run_job_search_eval.py --live --limit 5   # live LinkedIn scrape (needs login + Postgres)
```

## Requirements

- [uv](https://docs.astral.sh/uv/) for Python dependency management
- Node.js (`npx`), to run the Playwright MCP server that drives the browser
- A running PostgreSQL instance (for applied-job tracking and agent memory)
- An OpenAI API key and a LinkedIn account

## Setup

1. Install dependencies:
   ```bash
   uv sync
   ```
2. Create a `.env` file in this directory (`job_application_agent/`) with at least:
   ```
   OPENAI_API_KEY=your-key-here
   ```
   Optional:
   - `JOBS_DB_URI` — Postgres connection string. Defaults to
     `postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable`.
   - `LANGSMITH_*` — only needed for tracing and for running the evals (see "Evals" above).
3. Log in to LinkedIn once so the LinkedIn MCP server (used for search) has a session to reuse:
   ```bash
   uvx mcp-server-linkedin@latest --login
   ```
4. Give the application browser your LinkedIn session, so job pages open already signed in. Logging
   in inside the automated browser doesn't work (Google sign-in blocks it), so instead copy two
   cookies from your normal browser:
   1. Log into LinkedIn in your everyday Chrome.
   2. Open DevTools → Application → Cookies → `https://www.linkedin.com`. Copy the `li_at` value,
      and the `JSESSIONID` value **including its surrounding `"` quotes**.
   3. Run the following and paste both values when prompted:
      ```bash
      cd app
      uv run --project .. python -m utilities.linkedin.linkedin_session
      ```

   This writes `app/linkedin_storage_state.json`. Keep it private, like `.env`. Redo this step
   whenever the cookies stop working (password change, LinkedIn's "unusual activity" check, or
   roughly yearly expiry).

## Running the app

From this directory:
```bash
cd app
uv run --project .. streamlit run streamlit_app.py
```
This starts the app at `http://localhost:8501`. The first load takes ~15-20 seconds while it builds
the agents. Upload a resume (PDF), describe the role and location you're looking for, and click
**Find jobs & analyze resume** to start.

The first search briefly flashes a Chromium window. That's the LinkedIn MCP server starting up, not
a bug.

## Running the notebooks

From this directory:
```bash
uv sync
uv run jupyter lab
```
