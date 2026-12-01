import csv
import json
import logging

from utilities.jobs_db import is_job_applied
from utilities.mcp_tools import (
    MCP_TOOL_MAX_ATTEMPTS,
    _call_mcp_tool,
    get_linkedin_mcp_tools,
    reset_linkedin_mcp_session,
)
from utilities.linkedin.custom_exception import LinkedInSearchEmptyError
from utilities.linkedin.search_filters import JobSearchFilters

logger = logging.getLogger(__name__)

CSV_FIELDNAMES = [
    "title",
    "company",
    "location",
    "employment_type",
    "date_posted",
    "salary_min",
    "salary_max",
    "salary_currency",
    "description",
    "url",
]

# mcp-server-linkedin's reply while it downloads its browser on first run. Restarting the server
# then interrupts the download, so this must never trigger reset_linkedin_mcp_session().
_SERVER_SETUP_MARKER = "setup is not complete"


# The only dropped filters LinkedIn's redesigned search can still honor, by reading them from the keywords.
_KEYWORD_FILTERS = {"location", "f_WT"}


def _is_server_setting_up(text: str) -> bool:
    return _SERVER_SETUP_MARKER in text


class LinkedInJobScraper:
    async def scrape_linkedin_jobs_to_csv(
        self, role: str, location: str, output_csv: str, limit: int = 3,
        filters: JobSearchFilters | None = None,
    ) -> None:
        """Search LinkedIn for jobs (via the authenticated mcp-server-linkedin MCP server) and save to csv.

        Requires a logged-in LinkedIn session — run `uvx mcp-server-linkedin@latest --login` once beforehand.
        """

        tools_by_name = {t.name: t for t in await get_linkedin_mcp_tools()}
        search_jobs = tools_by_name.get("search_jobs")
        get_job_details = tools_by_name.get("get_job_details")

        if search_jobs is None or get_job_details is None:
            logger.error("LinkedIn MCP server is missing search_jobs/get_job_details; tools=%s", list(tools_by_name))
            await reset_linkedin_mcp_session()
            raise LinkedInSearchEmptyError("LinkedIn MCP server exposes no search_jobs/get_job_details tool")

        filters = filters or JobSearchFilters()
        search_args = {"keywords": role, "location": location, "max_pages": 1, **filters.to_mcp_args()}
        logger.info("Searching LinkedIn: %s", search_args)
        search_result = await self._search(search_jobs, search_args, role, location)

        dropped = self._dropped_filters(search_result)
        if dropped:
            logger.warning("LinkedIn dropped search filters %s for role=%r location=%r", dropped, role, location)
        if dropped & _KEYWORD_FILTERS:
            # LinkedIn's redesigned search ignores the location/work type parameters but reads them out
            # of the keywords instead (per mcp-server-linkedin's search_jobs docs), so search once more
            # with them folded in. The redesigned search keeps only keywords, date_posted and paging.
            retry_args = {
                "keywords": self._keywords_with_location(role, location, filters.work_type),
                "max_pages": 1,
            }
            if filters.date_posted:
                retry_args["date_posted"] = filters.date_posted
            logger.info("Retrying LinkedIn search with filters in the keywords: %s", retry_args)
            search_result = await self._search(search_jobs, retry_args, role, location)

        logger.info("Jobs Found for role=%s & location=%s are: %s", role, location, str(search_result))

        job_ids = search_result.get("job_ids", [])

        logger.info("Job Ids for role=%s & location=%s are: %s", role, location, str(job_ids))

        if job_ids == []:
            reason = "search_jobs returned no job_ids"
            logger.error("LinkedIn search failed: role=%r location=%r reason=%s", role, location, reason)
            raise LinkedInSearchEmptyError(
                f"LinkedIn search for role={role!r} location={location!r} returned no jobs ({reason})."
            )

        job_ids = job_ids[:limit]

        titles_by_id = self._titles_by_id(search_result)

        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()
            for job_id in job_ids:
                # search_jobs' ref["url"] is a relative path (e.g. "/jobs/view/123/"), not the absolute
                # url get_job_details/the csv/jobs_applied use — build the canonical absolute form
                # directly from job_id instead, so the dedup check actually matches applied jobs.
                fallback_url = f"https://www.linkedin.com/jobs/view/{job_id}/"
                if is_job_applied(fallback_url):
                    continue

                try:
                    details = self._extract_json(
                        await _call_mcp_tool(get_job_details, {"job_id": job_id})
                    )
                except Exception:
                    continue

                raw_text = details.get("sections", {}).get("job_posting", "")
                company, title, parsed_location, description = self._parse_job_posting_text(raw_text)

                writer.writerow({
                    "title": title or titles_by_id.get(job_id, ""),
                    "company": company,
                    "location": parsed_location or location,
                    "employment_type": "",
                    "date_posted": "",
                    "salary_min": "",
                    "salary_max": "",
                    "salary_currency": "",
                    "description": description,
                    "url": details.get("url", fallback_url),
                })

    async def _search(self, search_jobs, search_args: dict, role: str, location: str) -> dict:
        try:
            raw_search_result = await _call_mcp_tool(search_jobs, search_args)
        except Exception as exc:
            logger.error(
                "LinkedIn search_jobs MCP call failed after %d attempts: role=%r location=%r error=%s",
                MCP_TOOL_MAX_ATTEMPTS, role, location, exc,
            )
            if not _is_server_setting_up(str(exc)):
                await reset_linkedin_mcp_session()
            raise LinkedInSearchEmptyError(
                f"LinkedIn search for role={role!r} location={location!r} failed: {exc}"
            ) from exc

        try:
            return self._extract_json(raw_search_result)
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            logger.error(
                "LinkedIn search_jobs returned an unparseable result: role=%r location=%r error=%s",
                role, location, exc,
            )
            # The server reports non-fatal states (e.g. still downloading its browser on first run)
            # as plain text, so surface that text rather than the JSON decode error.
            try:
                server_message = raw_search_result[0]["text"]
            except (KeyError, IndexError, TypeError):
                server_message = str(exc)
            raise LinkedInSearchEmptyError(
                f"LinkedIn search for role={role!r} location={location!r} did not return results: {server_message}"
            ) from exc

    def _titles_by_id(self, search_result: dict) -> dict[str, str]:
        # Only a fallback: search_jobs refs often carry no text, or unrelated text, for a job.
        return {
            ref["url"].strip("/").split("/")[-1]: ref["text"]
            for ref in search_result.get("references", {}).get("search_results", [])
            if ref.get("kind") == "job" and ref.get("url") and ref.get("text")
        }

    def _dropped_filters(self, search_result: dict) -> set[str]:
        """LinkedIn url parameter names (e.g. "location", "f_WT") the server reported as dropped, parsed
        from its message "LinkedIn did not keep location, f_WT (landed on <url>), ..."."""
        error = (search_result.get("section_errors") or {}).get("search_results") or {}
        message = error.get("error_message", "")
        if error.get("error_type") != "filters_dropped" or "did not keep " not in message:
            return set()
        names = message.split("did not keep ", 1)[1].split(" (landed on", 1)[0]
        return {name.strip() for name in names.split(",") if name.strip()}

    def _keywords_with_location(self, role: str, location: str | None, work_type: list[str]) -> str:
        work_words = " ".join(w.replace("_", "-") for w in work_type)
        keywords = f"{work_words} {role}".strip()
        return f"{keywords} in {location}" if location else keywords

    def _extract_json(self, mcp_result) -> dict:
        """ MCP tool results come back as a list of content blocks; the payload is JSON text in the first one."""
        logger.info("Job Search MCP result: %s", str(mcp_result))
        return json.loads(mcp_result[0]["text"])

    def _parse_job_posting_text(self, text: str) -> tuple[str, str, str, str]:
        """ Best-effort split of LinkedIn's unstructured job posting text into (company, title, location, description).

        LinkedIn exposes no structured job schema, so this relies on the page's typical text layout: \
        company name on the first line, then title, then a
        "location · posted-time · applicants" line, then the full description after "About the job".
        """
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        company = lines[0] if lines else ""
        title = lines[1] if len(lines) > 1 and " · " not in lines[1] else ""

        location = ""
        for line in lines[:6]:
            if " · " in line:
                location = line.split(" · ")[0].strip()
                break

        description = text.split("About the job", 1)[1].strip() if "About the job" in text else text
        return company, title, location, description

    def linkedin_tool_messages_to_csv(self, messages, output_csv: str, location: str = "") -> int:
        """ Consolidate raw search_jobs/get_job_details ToolMessage results already present in the \
            conversation into a jobs csv, matching the standard jobs csv schema.

            Use this when the LLM called LinkedIn's MCP tools directly (via dynamic tool selection) \
            instead of going through scrape_linkedin_jobs_to_csv. Returns the number of rows written.
        """
        titles_by_id: dict[str, str] = {}
        job_details: dict[str, dict] = {}

        for message in messages:
            name = getattr(message, "name", None)
            if name == "search_jobs" and isinstance(message.content, list):
                try:
                    search_result = self._extract_json(message.content)
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                titles_by_id.update(self._titles_by_id(search_result))

            elif name == "get_job_details" and isinstance(message.content, list):
                try:
                    details = self._extract_json(message.content)
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                url = details.get("url", "")
                job_id = url.strip("/").split("/")[-1] if url else None
                if job_id:
                    job_details[job_id] = details

        rows = []
        for job_id, details in job_details.items():
            url = details.get("url", f"https://www.linkedin.com/jobs/view/{job_id}/")
            if is_job_applied(url):
                continue
            raw_text = details.get("sections", {}).get("job_posting", "")
            company, title, parsed_location, description = self._parse_job_posting_text(raw_text)
            rows.append({
                "title": title or titles_by_id.get(job_id, ""),
                "company": company,
                "location": parsed_location or location,
                "employment_type": "",
                "date_posted": "",
                "salary_min": "",
                "salary_max": "",
                "salary_currency": "",
                "description": description,
                "url": url,
            })

        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)

        return len(rows)


_scraper = LinkedInJobScraper()


async def scrape_linkedin_jobs_to_csv(
    role: str, location: str, output_csv: str, limit: int = 3, filters: JobSearchFilters | None = None,
) -> None:
    await _scraper.scrape_linkedin_jobs_to_csv(role, location, output_csv, limit=limit, filters=filters)
