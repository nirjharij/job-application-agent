"""Run function for evaluating main_agent's routing/parsing on JobApplicationDataset.

main_agent is rebuilt here with its real system prompt and LLM, but with stub subagent tools of the
same names, signatures and docstrings as agent.py's. The real tools scrape LinkedIn, need Postgres,
and drive a browser; what's under evaluation is only which tools main_agent calls and with what
arguments, which the stubs record just the same.
"""

import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from langchain.agents import AgentState, create_agent  # noqa: E402
from langchain.tools import tool  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from config import get_llm  # noqa: E402
from prompts.main_agent_prompt import MAIN_AGENT_SYSTEM_PROMPT  # noqa: E402
from utilities.linkedin.search_filters import DatePosted, ExperienceLevel, JobType, SortBy, WorkType  # noqa: E402

load_dotenv()


class JobApplicationAgentState(AgentState):
    pathToJobsCsv: str


@tool(parse_docstring=True)
async def call_job_search_agent(
    role: str,
    location: str,
    num_jobs: int = 3,
    date_posted: DatePosted | None = None,
    job_type: list[JobType] | None = None,
    experience_level: list[ExperienceLevel] | None = None,
    work_type: list[WorkType] | None = None,
    easy_apply: bool = False,
    sort_by: SortBy | None = None,
) -> str:
    """Call the job search subagent to find jobs on LinkedIn.

    Args:
        role: The job title/keywords to search for.
        location: The city/region/country to search in.
        num_jobs: How many jobs to find.
        date_posted: Only jobs posted within this period.
        job_type: Only these employment types.
        experience_level: Only these seniority levels.
        work_type: Only these workplace types.
        easy_apply: Only jobs with LinkedIn Easy Apply.
        sort_by: "date" for most recent first, "relevance" for best match first.
    """
    return "Successfully updated csv file at path: output/job_details.csv."


@tool
async def call_resume_handler_agent() -> str:
    """Call the resume handler subagent to analyze the resume against the jobs found so far and \
prepare tailored versions."""
    return "Resume analysis and tailored resumes are complete."


@tool
async def call_apply_jobs_agent() -> str:
    """Call the apply-jobs subagent to fill out applications for the jobs once resume tailoring is complete."""
    return "Filled in applications for all jobs."


main_agent = create_agent(
    model=get_llm(),
    state_schema=JobApplicationAgentState,
    tools=[call_job_search_agent, call_resume_handler_agent, call_apply_jobs_agent],
    system_prompt=MAIN_AGENT_SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),
)


async def run_main_agent(inputs: dict) -> dict:
    config = {"configurable": {"thread_id": f"eval-{uuid.uuid4()}"}}
    result = await main_agent.ainvoke(
        {"messages": [{"role": "user", "content": inputs["user_prompt"]}]}, config=config
    )
    tool_calls = [
        {"name": tc["name"], "args": tc["args"]}
        for msg in result["messages"]
        for tc in (getattr(msg, "tool_calls", None) or [])
    ]
    return {"tool_calls": tool_calls, "final_response": result["messages"][-1].content}


if __name__ == "__main__":
    import asyncio
    import json

    for prompt in sys.argv[1:]:
        print(json.dumps(asyncio.run(run_main_agent({"user_prompt": prompt})), indent=2, ensure_ascii=False))
