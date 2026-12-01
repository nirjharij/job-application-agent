import json
from types import SimpleNamespace

import pytest

from utilities.linkedin import linkedin_scraper
from utilities.linkedin.linkedin_scraper import CSV_FIELDNAMES, LinkedInJobScraper
from utilities.linkedin.search_filters import JobSearchFilters

from conftest import read_csv

scraper = LinkedInJobScraper()

POSTING = """Acme GmbH
Backend Engineer
Berlin, Germany · 2 days ago · 47 applicants
Full-time · Mid-Senior level

About the job
   We need Python and SQL.
"""


def test_extract_json_reads_the_first_content_block():
    assert scraper._extract_json([{"text": json.dumps({"job_ids": ["1"]})}]) == {"job_ids": ["1"]}


def test_parse_job_posting_text_splits_a_typical_posting():
    company, title, location, description = scraper._parse_job_posting_text(POSTING)
    assert company == "Acme GmbH"
    assert title == "Backend Engineer"
    assert location == "Berlin, Germany"
    assert description == "We need Python and SQL."


@pytest.mark.parametrize("text", ["", "   \n\n  \t "])
def test_parse_job_posting_text_handles_empty_input(text):
    assert scraper._parse_job_posting_text(text) == ("", "", "", text)


def test_title_is_blank_when_the_second_line_is_the_location():
    _, title, location, _ = scraper._parse_job_posting_text("Acme\nBerlin · 2 days ago")
    assert title == ""
    assert location == "Berlin"


def test_company_is_the_first_non_blank_line():
    company, title, _, _ = scraper._parse_job_posting_text("\n\n   \nAcme GmbH\nBackend Engineer")
    assert company == "Acme GmbH"
    assert title == "Backend Engineer"


def test_separator_must_have_surrounding_spaces():
    # The heuristic looks for " · " (U+00B7 padded); LinkedIn's unpadded variant is not a match.
    _, _, location, _ = scraper._parse_job_posting_text("Acme\nBerlin·2 days ago")
    assert location == ""


def test_separator_line_beyond_the_sixth_is_missed():
    # lines[:6] bounds the search, so a posting with a long preamble yields no location.
    text = "Acme\nl2\nl3\nl4\nl5\nl6\nBerlin · 2 days ago"
    _, _, location, _ = scraper._parse_job_posting_text(text)
    assert location == ""


def test_only_the_first_about_the_job_marker_splits():
    text = "Acme\nAbout the job\nfirst\nAbout the job\nsecond"
    _, _, _, description = scraper._parse_job_posting_text(text)
    assert description == "first\nAbout the job\nsecond"


def test_description_falls_back_to_the_raw_unstripped_text():
    # Asymmetry worth pinning: with the marker the description is .strip()ed, without it the
    # original text (leading whitespace and all) is returned verbatim.
    text = "  Acme\n  the whole body  "
    _, _, _, description = scraper._parse_job_posting_text(text)
    assert description == text


def _search_message(refs):
    payload = {"references": {"search_results": refs}}
    return SimpleNamespace(name="search_jobs", content=[{"text": json.dumps(payload)}])


def _details_message(url, posting=POSTING):
    payload = {"url": url, "sections": {"job_posting": posting}}
    return SimpleNamespace(name="get_job_details", content=[{"text": json.dumps(payload)}])


@pytest.fixture
def no_dedup(monkeypatch):
    def _apply(applied=()):
        monkeypatch.setattr(linkedin_scraper, "is_job_applied", lambda url: url in applied)

    _apply()
    return _apply


def test_tool_messages_to_csv_joins_titles_to_details(tmp_path, no_dedup):
    messages = [
        _search_message([{"kind": "job", "url": "/jobs/view/111/", "text": "Backend Engineer"}]),
        _details_message("https://www.linkedin.com/jobs/view/111/"),
    ]
    out = tmp_path / "jobs.csv"
    written = scraper.linkedin_tool_messages_to_csv(messages, str(out))

    rows, fieldnames = read_csv(out)
    assert written == 1
    assert fieldnames == CSV_FIELDNAMES
    assert rows[0]["title"] == "Backend Engineer"
    assert rows[0]["company"] == "Acme GmbH"
    assert rows[0]["location"] == "Berlin, Germany"
    assert rows[0]["url"] == "https://www.linkedin.com/jobs/view/111/"


def test_relative_and_absolute_urls_resolve_to_the_same_job_id(tmp_path, no_dedup):
    # ref urls come back relative ("/jobs/view/111/") but details urls are absolute; .strip("/")
    # plus the last path segment is what makes the two join.
    messages = [
        _search_message([{"kind": "job", "url": "/jobs/view/111/", "text": "Backend Engineer"}]),
        _details_message("https://www.linkedin.com/jobs/view/111/"),
    ]
    out = tmp_path / "jobs.csv"
    scraper.linkedin_tool_messages_to_csv(messages, str(out))
    assert read_csv(out)[0][0]["title"] == "Backend Engineer"


def test_title_comes_from_the_posting_when_no_search_ref_matched(tmp_path, no_dedup):
    out = tmp_path / "jobs.csv"
    scraper.linkedin_tool_messages_to_csv([_details_message("https://x/jobs/view/999/")], str(out))
    assert read_csv(out)[0][0]["title"] == "Backend Engineer"


def test_posting_title_wins_over_search_ref_text(tmp_path, no_dedup):
    messages = [
        _search_message([{"kind": "job", "url": "/jobs/view/111/", "text": "Is this information helpful?"}]),
        _details_message("https://www.linkedin.com/jobs/view/111/"),
    ]
    out = tmp_path / "jobs.csv"
    scraper.linkedin_tool_messages_to_csv(messages, str(out))
    assert read_csv(out)[0][0]["title"] == "Backend Engineer"


def test_non_job_refs_are_ignored(tmp_path, no_dedup):
    messages = [
        _search_message([{"kind": "company", "url": "/company/111/", "text": "Acme"}]),
        _details_message("https://www.linkedin.com/jobs/view/111/", posting="Acme\nBerlin · 2 days ago"),
    ]
    out = tmp_path / "jobs.csv"
    scraper.linkedin_tool_messages_to_csv(messages, str(out))
    assert read_csv(out)[0][0]["title"] == ""


def test_columns_linkedin_cannot_supply_are_blank(tmp_path, no_dedup):
    out = tmp_path / "jobs.csv"
    scraper.linkedin_tool_messages_to_csv([_details_message("https://x/jobs/view/111/")], str(out))
    row = read_csv(out)[0][0]
    assert all(
        row[c] == ""
        for c in ("employment_type", "date_posted", "salary_min", "salary_max", "salary_currency")
    )


def test_location_argument_is_the_fallback(tmp_path, no_dedup):
    message = _details_message("https://x/jobs/view/111/", posting="Acme\nno separator here")
    out = tmp_path / "jobs.csv"
    scraper.linkedin_tool_messages_to_csv([message], str(out), location="Munich")
    assert read_csv(out)[0][0]["location"] == "Munich"


def test_applied_jobs_are_excluded(tmp_path, no_dedup):
    no_dedup(applied={"https://www.linkedin.com/jobs/view/111/"})
    messages = [
        _details_message("https://www.linkedin.com/jobs/view/111/"),
        _details_message("https://www.linkedin.com/jobs/view/222/"),
    ]
    out = tmp_path / "jobs.csv"
    written = scraper.linkedin_tool_messages_to_csv(messages, str(out))

    rows, _ = read_csv(out)
    assert written == 1
    assert [r["url"] for r in rows] == ["https://www.linkedin.com/jobs/view/222/"]


def test_string_content_messages_are_skipped(tmp_path, no_dedup):
    # The isinstance(..., list) gate: a ToolMessage whose content is plain text is not MCP output.
    messages = [
        SimpleNamespace(name="get_job_details", content="not a content-block list"),
        _details_message("https://x/jobs/view/111/"),
    ]
    out = tmp_path / "jobs.csv"
    assert scraper.linkedin_tool_messages_to_csv(messages, str(out)) == 1


def test_malformed_json_in_one_message_does_not_abort(tmp_path, no_dedup):
    messages = [
        SimpleNamespace(name="get_job_details", content=[{"text": "{not json"}]),
        _details_message("https://x/jobs/view/111/"),
    ]
    out = tmp_path / "jobs.csv"
    assert scraper.linkedin_tool_messages_to_csv(messages, str(out)) == 1


def test_return_value_matches_the_rows_written(tmp_path, no_dedup):
    messages = [_details_message(f"https://x/jobs/view/{i}/") for i in (1, 2, 3)]
    out = tmp_path / "jobs.csv"
    written = scraper.linkedin_tool_messages_to_csv(messages, str(out))
    assert written == len(read_csv(out)[0]) == 3


class _FakeMcpTool:
    def __init__(self, name, result=None, error=None, results=None):
        """`results`, if given, are returned one per call, the last one repeating."""
        self.name = name
        self.results = results or [result]
        self.error = error
        self.calls = 0
        self.args = []

    async def ainvoke(self, args):
        self.calls += 1
        self.args.append(args)
        if self.error:
            raise self.error
        return self.results[min(self.calls, len(self.results)) - 1]


@pytest.fixture
def fake_linkedin_mcp(monkeypatch):
    resets = []

    def _install(*tools):
        async def _get_tools():
            return list(tools)

        async def _reset():
            resets.append(True)

        monkeypatch.setattr(linkedin_scraper, "get_linkedin_mcp_tools", _get_tools)
        monkeypatch.setattr(linkedin_scraper, "reset_linkedin_mcp_session", _reset)
        monkeypatch.setattr("utilities.mcp_tools.MCP_TOOL_RETRY_BACKOFF_SECONDS", 0)
        return resets

    return _install


async def test_search_call_is_retried_before_failing(tmp_path, fake_linkedin_mcp, caplog):
    search = _FakeMcpTool("search_jobs", error=RuntimeError("pipe closed"))
    resets = fake_linkedin_mcp(search, _FakeMcpTool("get_job_details"))

    with pytest.raises(linkedin_scraper.LinkedInSearchEmptyError):
        await scraper.scrape_linkedin_jobs_to_csv("dev", "Berlin", str(tmp_path / "jobs.csv"))

    assert search.calls == linkedin_scraper.MCP_TOOL_MAX_ATTEMPTS
    assert "failed after 3 attempts" in caplog.text
    assert resets == [True]


async def test_unparseable_search_result_is_not_reported_as_retried(tmp_path, fake_linkedin_mcp, caplog):
    search = _FakeMcpTool("search_jobs", result=[{"text": "LinkedIn rate limit hit"}])
    resets = fake_linkedin_mcp(search, _FakeMcpTool("get_job_details"))

    with pytest.raises(linkedin_scraper.LinkedInSearchEmptyError, match="LinkedIn rate limit hit"):
        await scraper.scrape_linkedin_jobs_to_csv("dev", "Berlin", str(tmp_path / "jobs.csv"))

    assert search.calls == 1
    assert "unparseable result" in caplog.text
    assert "attempts" not in caplog.text
    assert resets == []


SETUP_MESSAGE = (
    "LinkedIn setup is not complete yet: the server is downloading the Patchright Chromium browser "
    "in the background. Just wait and call this tool again in a minute or two."
)


async def test_setup_message_as_a_result_is_surfaced_without_reset(tmp_path, fake_linkedin_mcp):
    search = _FakeMcpTool("search_jobs", result=[{"text": SETUP_MESSAGE}])
    resets = fake_linkedin_mcp(search, _FakeMcpTool("get_job_details"))

    with pytest.raises(linkedin_scraper.LinkedInSearchEmptyError, match="setup is not complete"):
        await scraper.scrape_linkedin_jobs_to_csv("dev", "Berlin", str(tmp_path / "jobs.csv"))

    assert resets == []


async def test_setup_message_as_an_error_does_not_reset_the_session(tmp_path, fake_linkedin_mcp):
    search = _FakeMcpTool("search_jobs", error=RuntimeError(SETUP_MESSAGE))
    resets = fake_linkedin_mcp(search, _FakeMcpTool("get_job_details"))

    with pytest.raises(linkedin_scraper.LinkedInSearchEmptyError, match="setup is not complete"):
        await scraper.scrape_linkedin_jobs_to_csv("dev", "Berlin", str(tmp_path / "jobs.csv"))

    assert resets == []


async def test_missing_search_tool_fails_without_calling_anything(tmp_path, fake_linkedin_mcp):
    details = _FakeMcpTool("get_job_details")
    resets = fake_linkedin_mcp(details)

    with pytest.raises(linkedin_scraper.LinkedInSearchEmptyError, match="no search_jobs"):
        await scraper.scrape_linkedin_jobs_to_csv("dev", "Berlin", str(tmp_path / "jobs.csv"))

    assert details.calls == 0
    assert resets == [True]


def test_module_level_scraper_is_a_shared_singleton():
    assert isinstance(linkedin_scraper._scraper, LinkedInJobScraper)


def _search_payload(job_ids=("1",), section_errors=None):
    payload = {"job_ids": list(job_ids), "references": {}}
    if section_errors:
        payload["section_errors"] = section_errors
    return [{"text": json.dumps(payload)}]


def _dropped(names):
    return {"search_results": {
        "error_type": "filters_dropped",
        "error_message": f"LinkedIn did not keep {names} (landed on https://www.linkedin.com/jobs/search-results/"
                         "?keywords=dev), so the results are broader than the search asked for.",
    }}


DETAILS = [{"text": json.dumps({"url": "https://www.linkedin.com/jobs/view/1/", "sections": {"job_posting": POSTING}})}]


def test_filters_to_mcp_args_only_sends_what_was_set():
    assert JobSearchFilters().to_mcp_args() == {}
    assert JobSearchFilters(
        date_posted="past_week",
        job_type=["part_time", "contract", "part_time"],
        work_type=["remote"],
        easy_apply=True,
        sort_by="date",
    ).to_mcp_args() == {
        "date_posted": "past_week",
        "job_type": "part_time,contract",
        "work_type": "remote",
        "easy_apply": True,
        "sort_by": "date",
    }


async def test_filters_are_passed_to_search_jobs(tmp_path, fake_linkedin_mcp, no_dedup):
    search = _FakeMcpTool("search_jobs", result=_search_payload())
    fake_linkedin_mcp(search, _FakeMcpTool("get_job_details", result=DETAILS))

    await scraper.scrape_linkedin_jobs_to_csv(
        "dev", "Berlin", str(tmp_path / "jobs.csv"),
        filters=JobSearchFilters(experience_level=["entry", "associate"], easy_apply=True),
    )

    assert search.args == [{
        "keywords": "dev", "location": "Berlin", "max_pages": 1,
        "experience_level": "entry,associate", "easy_apply": True,
    }]


async def test_dropped_location_or_work_type_is_retried_in_the_keywords(tmp_path, fake_linkedin_mcp, no_dedup):
    search = _FakeMcpTool("search_jobs", results=[
        _search_payload(section_errors=_dropped("location, f_WT, f_JT")), _search_payload(),
    ])
    fake_linkedin_mcp(search, _FakeMcpTool("get_job_details", result=DETAILS))

    await scraper.scrape_linkedin_jobs_to_csv(
        "dev", "Berlin", str(tmp_path / "jobs.csv"),
        filters=JobSearchFilters(work_type=["remote", "on_site"], job_type=["contract"], date_posted="past_week"),
    )

    assert search.calls == 2
    assert search.args[1] == {"keywords": "remote on-site dev in Berlin", "max_pages": 1, "date_posted": "past_week"}


async def test_dropped_filters_without_a_keyword_form_are_not_retried(tmp_path, fake_linkedin_mcp, no_dedup, caplog):
    search = _FakeMcpTool("search_jobs", result=_search_payload(section_errors=_dropped("f_JT, sortBy")))
    fake_linkedin_mcp(search, _FakeMcpTool("get_job_details", result=DETAILS))

    await scraper.scrape_linkedin_jobs_to_csv(
        "dev", "Berlin", str(tmp_path / "jobs.csv"), filters=JobSearchFilters(job_type=["contract"], sort_by="date"),
    )

    assert search.calls == 1
    assert "dropped search filters" in caplog.text
    rows, _ = read_csv(tmp_path / "jobs.csv")
    assert len(rows) == 1


async def test_search_refs_without_text_still_get_the_posting_title(tmp_path, fake_linkedin_mcp, no_dedup):
    payload = {
        "job_ids": ["1", "2"],
        "references": {"search_results": [
            {"kind": "job", "url": "/jobs/view/1/", "text": "Is this information helpful?"},
            {"kind": "job", "url": "/jobs/view/2/"},
        ]},
    }
    search = _FakeMcpTool("search_jobs", result=[{"text": json.dumps(payload)}])
    fake_linkedin_mcp(search, _FakeMcpTool("get_job_details", result=DETAILS))

    await scraper.scrape_linkedin_jobs_to_csv("dev", "Berlin", str(tmp_path / "jobs.csv"))

    rows, _ = read_csv(tmp_path / "jobs.csv")
    assert [r["title"] for r in rows] == ["Backend Engineer", "Backend Engineer"]
