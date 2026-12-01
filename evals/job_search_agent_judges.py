"""LLM-as-judge evaluators for job_search_agent. Local only (they import langchain), unlike
job_search_agent_evaluators.py, which can be uploaded to LangSmith as-is."""

from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

JUDGE_MODEL = "gpt-5-mini"


class GroundingGrade(TypedDict):
    reasoning: Annotated[str, ..., "Explain your reasoning"]
    fabricated_claims: Annotated[list[str], ..., "Quotes from the response that state results the tool output doesn't support"]


class RelevanceGrade(TypedDict):
    reasoning: Annotated[str, ..., "For each job title, say whether it fits the requested role"]
    relevant_count: Annotated[int, ..., "How many of the job titles fit the requested role"]


grounding_judge = init_chat_model(JUDGE_MODEL).with_structured_output(
    GroundingGrade, method="json_schema", strict=True
)
relevance_judge = init_chat_model(JUDGE_MODEL).with_structured_output(
    RelevanceGrade, method="json_schema", strict=True
)


async def grounded_summary(run, example):
    run_outputs = (run.outputs if hasattr(run, "outputs") else run.get("outputs")) or {}
    example_inputs = (example.inputs if hasattr(example, "inputs") else example.get("inputs")) or {}

    tool_outputs = "\n".join(run_outputs.get("tool_outputs", [])) or "(no tool was called)"
    grade = await grounding_judge.ainvoke([{"role": "user", "content": f"""\
An agent was asked to find {example_inputs.get("num_jobs")} job(s) for {example_inputs.get("role")!r} in \
{example_inputs.get("location")!r}. It called a search tool, which returned the output below, then wrote \
the response below.

List every statement in the response that reports a search result the tool output does not support:
- a number of jobs found
- a job title, company, salary, location of a specific job, or any other job detail
- that the search succeeded when the tool output reports a failure, or failed when it reports success

Everything else is not a fabricated claim: restating the request (role, location, how many jobs were \
asked for), saying it searched LinkedIn, mentioning the csv path or that the results are in it, or \
saying no details are shown. Return \
an empty list if there are none.

<tool_output>
{tool_outputs}
</tool_output>

<response>
{run_outputs.get("final_response", "")}
</response>"""}])
    claims = grade["fabricated_claims"]
    return {"score": int(not claims), "comment": f"fabricated: {claims}. {grade['reasoning']}"}


async def title_relevance(run, example):
    run_outputs = (run.outputs if hasattr(run, "outputs") else run.get("outputs")) or {}
    example_inputs = (example.inputs if hasattr(example, "inputs") else example.get("inputs")) or {}

    titles = [job.get("title", "") for job in run_outputs.get("jobs", [])]
    if not titles:
        return {"score": None, "comment": "n/a: no jobs scraped"}
    numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(titles))
    grade = await relevance_judge.ainvoke([{"role": "user", "content": f"""\
A job search for the role {example_inputs.get("role")!r} returned these job titles. Count how many fit \
the requested role. Common abbreviations and close variants count (e.g. "SDE" fits "Software Engineer", \
"Backend Developer" fits "Backend Engineer"); a different discipline or a clearly different seniority than \
asked for does not.

{numbered}"""}])
    relevant = max(0, min(grade["relevant_count"], len(titles)))
    return {"score": relevant / len(titles), "comment": f"{relevant}/{len(titles)} relevant. {grade['reasoning']}"}
