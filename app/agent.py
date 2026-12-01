import logging
import os

from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphBubbleUp
from langgraph.store.postgres import PostgresStore
from langgraph.types import Command

from config import CSV_FILENAME, OUTPUT_DIRECTORY, get_llm
from dataclasses import dataclass, field
from utilities.jobs_csv import recover_and_reset_jobs_csv
from utilities.jobs_db import DB_URI
from utilities.linkedin.search_filters import (
    DatePosted,
    ExperienceLevel,
    JobSearchFilters,
    JobType,
    SortBy,
    WorkType,
)
from prompts.apply_jobs_agent_prompt import APPLY_JOBS_AGENT_SYSTEM_PROMPT
from prompts.job_search_agent_prompt import JOB_SEARCH_AGENT_SYSTEM_PROMPT
from prompts.main_agent_prompt import MAIN_AGENT_SYSTEM_PROMPT
from prompts.resume_handler_agent_prompt import RESUME_HANDLER_AGENT_SYSTEM_PROMPT
from tools.apply_jobs_agent_tools import (
    request_application_review,
    start_applying,
)
from tools.job_search_agent_tools import job_finder
from tools.resume_handler_agent_tools import (
    analyze_resume_and_make_suggestions,
    resume_corrections_and_download,
)

load_dotenv()

logger = logging.getLogger(__name__)

@dataclass
class JobSearchContext:
    num_jobs: int
    role: str
    location: str
    filters: JobSearchFilters = field(default_factory=JobSearchFilters)

@dataclass
class ResumeContext:
    resume_pdf: str

class JobApplicationAgentState(AgentState):
    pathToJobsCsv: str

class JobSearchAgentState(AgentState):
    pathToJobsCsv: str

class ResumeHandlerAgentState(AgentState):
    pathToJobsCsv: str
    tailoredResumeFiles: list

class ApplyJobsAgentState(AgentState):
    pathToJobsCsv: str

_store_cm = None  # holds a reference to the entered context manager below so it isn't garbage
                  # collected (which would close its connection) once build_agent() returns.

async def build_agent():
    """Build the full 3-agent system: main_agent delegates to job_search_agent and resume_handler_agent
    and apply_jobs_agent"""

    recover_and_reset_jobs_csv(os.path.join(OUTPUT_DIRECTORY, CSV_FILENAME))

    # needed so that it is not garbage collected
    global _store_cm
    _store_cm = PostgresStore.from_conn_string(DB_URI)
    store = _store_cm.__enter__()
    store.setup()

    # One shared instance (timeout/retry policy from config.get_llm()) reused across every agent
    # below, rather than a fresh one per create_agent call.
    llm = get_llm()

    job_search_agent = create_agent(
        model=llm,
        system_prompt=JOB_SEARCH_AGENT_SYSTEM_PROMPT,
        tools=[job_finder],
        context_schema=JobSearchContext,
        state_schema=JobSearchAgentState,
        checkpointer=True,
    )

    apply_jobs_agent = create_agent(
        model=llm,
        system_prompt=APPLY_JOBS_AGENT_SYSTEM_PROMPT,
        tools=[
            start_applying,
            request_application_review,
        ],
        state_schema=ApplyJobsAgentState,
        context_schema=ResumeContext,
        checkpointer=True,
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={"request_application_review": True}
            ),
        ],
    )

    resume_handler_agent = create_agent(
        model=llm,
        system_prompt=RESUME_HANDLER_AGENT_SYSTEM_PROMPT,
        tools=[analyze_resume_and_make_suggestions, resume_corrections_and_download],
        state_schema=ResumeHandlerAgentState,
        context_schema=ResumeContext,
        checkpointer=True,
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={"resume_corrections_and_download": True}
            ),
        ],
    )

    @tool(parse_docstring=True)
    async def call_job_search_agent(
        runtime: ToolRuntime,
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
        filters = JobSearchFilters(
            date_posted=date_posted,
            job_type=job_type or [],
            experience_level=experience_level or [],
            work_type=work_type or [],
            easy_apply=easy_apply,
            sort_by=sort_by,
        )
        request = f"Find {num_jobs} job(s) for {role} in {location}"
        if filters.describe():
            request += f" with filters: {filters.describe()}"
        try:
            response = await job_search_agent.ainvoke(
                {"messages": [HumanMessage(content=request)]},
                context=JobSearchContext(num_jobs=num_jobs, role=role, location=location, filters=filters),
                config=runtime.config,
            )
        except GraphBubbleUp:
            raise
        except Exception as exc:
            logger.exception("job_search_agent failed")
            return Command(update={
                "pathToJobsCsv": None,
                "messages": [ToolMessage(
                    f"job_search_agent failed: {exc}", tool_call_id=runtime.tool_call_id
                )],
            })
        return Command(update={
            "pathToJobsCsv": response.get("pathToJobsCsv"),
            "messages": [ToolMessage(response["messages"][-1].content, tool_call_id=runtime.tool_call_id)],
        })

    @tool
    async def call_resume_handler_agent(runtime: ToolRuntime) -> str:
        """Call the resume handler subagent to analyze the resume against the jobs found so far and \
prepare tailored versions."""
        try:
            response = await resume_handler_agent.ainvoke(
                {
                    "messages": [HumanMessage(
                        content="Analyze my resume against the job descriptions, then prepare tailored versions."
                    )],
                    "pathToJobsCsv": runtime.state.get("pathToJobsCsv"),
                },
                context=runtime.context,
                config=runtime.config,
            )
        except GraphBubbleUp:
            raise
        except Exception as exc:
            logger.exception("resume_handler_agent failed")
            return Command(update={
                "messages": [ToolMessage(
                    f"resume_handler_agent failed: {exc}", tool_call_id=runtime.tool_call_id
                )],
            })
        return Command(update={
            "pathToJobsCsv": response.get("pathToJobsCsv"),
            "messages": [ToolMessage(response["messages"][-1].content, tool_call_id=runtime.tool_call_id)],
        })

    @tool
    async def call_apply_jobs_agent(runtime: ToolRuntime) -> str:
        """Call the apply-jobs subagent to fill out applications for the jobs once resume tailoring is complete."""
        # Same as call_resume_handler_agent above: apply_jobs_agent's own request_application_review
        # interrupt propagates straight out of this await and pauses main_agent's own run instead —
        # nothing below this line runs until apply_jobs_agent has genuinely finished.
        try:
            response = await apply_jobs_agent.ainvoke(
                {
                    "messages": [HumanMessage(content="Apply to the jobs in the jobs csv.")],
                    "pathToJobsCsv": runtime.state.get("pathToJobsCsv"),
                },
                context=runtime.context,
                config=runtime.config,
            )
        except GraphBubbleUp:
            raise
        except Exception as exc:
            logger.exception("apply_jobs_agent failed")
            return Command(update={
                "messages": [ToolMessage(
                    f"apply_jobs_agent failed: {exc}", tool_call_id=runtime.tool_call_id
                )],
            })
        return Command(update={
            "messages": [ToolMessage(response["messages"][-1].content, tool_call_id=runtime.tool_call_id)],
        })

    main_agent = create_agent(
        model=llm,
        state_schema=JobApplicationAgentState,
        context_schema=ResumeContext,
        tools=[call_job_search_agent, call_resume_handler_agent, call_apply_jobs_agent],
        system_prompt=MAIN_AGENT_SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
        store=store,
    )

    return {
        "main_agent": main_agent,
    }