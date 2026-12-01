import logging
import os

from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command
from config import OUTPUT_DIRECTORY, CSV_FILENAME
from utilities.linkedin.linkedin_scraper import LinkedInSearchEmptyError, scrape_linkedin_jobs_to_csv
from utilities.mcp_tools import MCPConnectionError

logger = logging.getLogger(__name__)

@tool
async def job_finder(runtime: ToolRuntime) -> str:
    """Search LinkedIn for jobs and save them to a csv"""
    context = runtime.context
    csv_path = os.path.join(OUTPUT_DIRECTORY, CSV_FILENAME)
    limit = max(1, min(int(context.num_jobs), 10))

    try:
        await scrape_linkedin_jobs_to_csv(
            context.role, context.location, csv_path, limit=limit, filters=context.filters
        )
    except (LinkedInSearchEmptyError, MCPConnectionError) as e:
        logger.exception("Failed to scrape job from LinkedIn for role=%s, location=%s", context.role, context.location)
        return Command(update={
            "pathToJobsCsv": None,
            "messages": [ToolMessage(f"LinkedIn search failed for role={context.role!r} "
                                     f"location={context.location!r}: {e}",
                                     tool_call_id=runtime.tool_call_id)],
        })

    return Command(update={
        "pathToJobsCsv": csv_path,
        "messages": [ToolMessage(
            f"Successfully updated csv file at path: {csv_path}.",
            tool_call_id=runtime.tool_call_id,
        )]})
