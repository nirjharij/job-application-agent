"""Tests for job_finder (LinkedIn-only search)."""

import os

import pytest

from tools import job_search_agent_tools
from tools.job_search_agent_tools import job_finder
from utilities.linkedin.search_filters import JobSearchFilters

from conftest import FakeJobSearchContext, FakeRuntime


@pytest.fixture
def scraper(monkeypatch):
    calls = []

    async def fake_linkedin(role, location, output_csv, **kwargs):
        calls.append((role, location, output_csv, kwargs))

    monkeypatch.setattr(job_search_agent_tools, "scrape_linkedin_jobs_to_csv", fake_linkedin)
    return calls


def _runtime(**context):
    return FakeRuntime(context=FakeJobSearchContext(**context), tool_call_id="call-xyz")


async def test_role_and_location_come_from_the_context(scraper):
    await job_finder.coroutine(runtime=_runtime(role="dev", location="Berlin"))

    (role, location, _, _), = scraper
    assert (role, location) == ("dev", "Berlin")


async def test_filters_from_the_context_reach_the_scraper(scraper):
    filters = JobSearchFilters(work_type=["remote"], date_posted="past_week")
    await job_finder.coroutine(runtime=_runtime(filters=filters))

    assert scraper[0][3]["filters"] is filters


@pytest.mark.parametrize("num_jobs,expected", [(5, 5), (0, 1), (-3, 1), (15, 10), (3, 3)])
async def test_num_jobs_is_clamped_between_one_and_ten(scraper, num_jobs, expected):
    await job_finder.coroutine(runtime=_runtime(num_jobs=num_jobs))
    assert scraper[0][3]["limit"] == expected


async def test_csv_lands_in_the_configured_output_directory(scraper):
    result = await job_finder.coroutine(runtime=_runtime())

    expected = os.path.join(job_search_agent_tools.OUTPUT_DIRECTORY, job_search_agent_tools.CSV_FILENAME)
    assert result.update["pathToJobsCsv"] == expected
    assert scraper[0][2] == expected


async def test_returns_a_command_updating_state_and_messages(scraper):
    result = await job_finder.coroutine(runtime=_runtime())

    (message,) = result.update["messages"]
    assert message.tool_call_id == "call-xyz"
    assert result.update["pathToJobsCsv"] in message.content


async def test_search_failure_clears_the_csv_path_and_reports_the_error(monkeypatch):
    async def fake_linkedin(role, location, output_csv, **kwargs):
        raise job_search_agent_tools.LinkedInSearchEmptyError("no jobs found")

    monkeypatch.setattr(job_search_agent_tools, "scrape_linkedin_jobs_to_csv", fake_linkedin)

    result = await job_finder.coroutine(runtime=_runtime())

    assert result.update["pathToJobsCsv"] is None
    (message,) = result.update["messages"]
    assert "no jobs found" in message.content
