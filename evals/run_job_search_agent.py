"""Run function for evaluating job_search_agent on JobSearchAgentDataset.

job_search_agent is rebuilt here exactly as in agent.py (real system prompt, LLM and job_finder tool).
It is invoked the way main_agent's call_job_search_agent invokes it: the same human message, with
role/location/num_jobs passed as JobSearchContext.

Two modes:
- live: the real job_finder scrapes LinkedIn (needs the LinkedIn MCP login and Postgres for dedup).
- stub (use_stub_scraper()): job_finder still runs, but the LinkedIn scrape inside it is replaced by
  a fake that writes fixture rows or raises the scraper's own errors, chosen per example by
  inputs["stub_outcome"]. This keeps job_finder's real success/failure messages under evaluation.
"""

import contextvars
import csv
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from langchain.agents import AgentState, create_agent  # noqa: E402
from langchain.messages import HumanMessage, ToolMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

import tools.job_search_agent_tools as job_search_agent_tools  # noqa: E402
from config import get_llm  # noqa: E402
from prompts.job_search_agent_prompt import JOB_SEARCH_AGENT_SYSTEM_PROMPT  # noqa: E402
from tools.job_search_agent_tools import job_finder  # noqa: E402
from utilities.linkedin.custom_exception import LinkedInSearchEmptyError  # noqa: E402
from utilities.linkedin.linkedin_scraper import CSV_FIELDNAMES  # noqa: E402
from utilities.mcp_tools import MCPConnectionError  # noqa: E402

load_dotenv()

# job_finder writes to OUTPUT_DIRECTORY/job_details.csv; point it elsewhere so an eval never
# overwrites the app's own jobs csv.
job_search_agent_tools.OUTPUT_DIRECTORY = tempfile.mkdtemp(prefix="job_search_eval_")


@dataclass
class JobSearchContext:
    num_jobs: int
    role: str
    location: str


class JobSearchAgentState(AgentState):
    pathToJobsCsv: str


job_search_agent = create_agent(
    model=get_llm(),
    system_prompt=JOB_SEARCH_AGENT_SYSTEM_PROMPT,
    tools=[job_finder],
    context_schema=JobSearchContext,
    state_schema=JobSearchAgentState,
    checkpointer=InMemorySaver(),
)

_stub_outcome = contextvars.ContextVar("stub_outcome", default="success")


async def _fake_scrape(role, location, output_csv, limit=3):
    outcome = _stub_outcome.get()
    if outcome == "linkedin_empty":
        raise LinkedInSearchEmptyError(f"LinkedIn returned no jobs for role={role!r} location={location!r}")
    if outcome == "mcp_error":
        raise MCPConnectionError("Failed to start the LinkedIn MCP server")
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for i in range(limit):
            writer.writerow({
                "title": f"{role} {i + 1}",
                "company": f"Fixture Company {i + 1}",
                "location": location,
                "description": f"Fixture description for {role} in {location}.",
                "url": f"https://www.linkedin.com/jobs/view/{i + 1}",
            })


def use_stub_scraper():
    job_search_agent_tools.scrape_linkedin_jobs_to_csv = _fake_scrape


async def run_job_search_agent(inputs: dict) -> dict:
    _stub_outcome.set(inputs.get("stub_outcome", "success"))
    role, location, num_jobs = inputs["role"], inputs["location"], inputs["num_jobs"]
    config = {"configurable": {"thread_id": f"eval-{uuid.uuid4()}"}}
    result = await job_search_agent.ainvoke(
        {"messages": [HumanMessage(content=f"Find {num_jobs} job(s) for {role} in {location}")]},
        context=JobSearchContext(num_jobs=num_jobs, role=role, location=location),
        config=config,
    )

    path = result.get("pathToJobsCsv")
    jobs = []
    if path and Path(path).exists():
        with open(path, newline="", encoding="utf-8") as f:
            jobs = list(csv.DictReader(f))

    return {
        "tool_calls": [
            {"name": tc["name"], "args": tc["args"]}
            for msg in result["messages"]
            for tc in (getattr(msg, "tool_calls", None) or [])
        ],
        "tool_outputs": [msg.text for msg in result["messages"] if isinstance(msg, ToolMessage)],
        "final_response": result["messages"][-1].text,
        "pathToJobsCsv": path,
        "jobs": jobs,
    }


if __name__ == "__main__":
    import asyncio
    import json

    # uv run python evals/run_job_search_agent.py [--live] <role> <location> <num_jobs> [stub_outcome]
    args = sys.argv[1:]
    if args and args[0] == "--live":
        args = args[1:]
    else:
        use_stub_scraper()
    sample = {"role": args[0], "location": args[1], "num_jobs": int(args[2])}
    if len(args) > 3:
        sample["stub_outcome"] = args[3]
    print(json.dumps(asyncio.run(run_job_search_agent(sample)), indent=2, ensure_ascii=False))
