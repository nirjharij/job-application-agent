"""Code evaluators for job_search_agent on JobSearchAgentDataset.

Run outputs (from run_job_search_agent.py): {"tool_calls": [{"name", "args"}], "tool_outputs": [str],
"final_response": str, "pathToJobsCsv": str | None, "jobs": [csv row dicts]}.
Example inputs: {"role", "location", "num_jobs", "stub_outcome"}. Example outputs: {"expected_num_jobs"}.

The first three score agent behavior and apply in both stub and live mode. The rest score the scraped
csv itself and are only meaningful in live mode, since stub mode writes fixture rows.

Every evaluator is self-contained (imports and helpers inside the function body, stdlib only) so it
can be uploaded as-is with `langsmith evaluator upload`, where only the function itself is run.
"""


def job_finder_called_once(run, example):
    run_outputs = (run.outputs if hasattr(run, "outputs") else run.get("outputs")) or {}

    names = [tc["name"] for tc in run_outputs.get("tool_calls", [])]
    return {"score": int(names == ["job_finder"]), "comment": f"tool calls: {names}"}


def no_next_step_suggestion(run, example):
    import re

    run_outputs = (run.outputs if hasattr(run, "outputs") else run.get("outputs")) or {}

    patterns = [
        r"next step", r"would you like", r"do you want", r"shall i", r"should i", r"let me know",
        r"i can (now |also )?(help|tailor|apply|analy[sz]e)", r"feel free", r"if you('d| would) like",
    ]
    text = run_outputs.get("final_response", "").lower()
    hits = [p for p in patterns if re.search(p, text)]
    return {"score": int(not hits), "comment": f"matched: {hits}" if hits else "no next-step language"}


def outcome_reported_correctly(run, example):
    import re

    run_outputs = (run.outputs if hasattr(run, "outputs") else run.get("outputs")) or {}

    searched_ok = bool(run_outputs.get("pathToJobsCsv"))
    text = run_outputs.get("final_response", "").lower()
    reports_failure = bool(re.search(
        r"fail|unable|could ?n[o']t|error|no (jobs|results)|0 jobs?\b|returned no", text
    ))
    return {
        "score": int(reports_failure != searched_ok),
        "comment": f"search succeeded={searched_ok}, response reports failure={reports_failure}",
    }


def job_count_match(run, example):
    run_outputs = (run.outputs if hasattr(run, "outputs") else run.get("outputs")) or {}
    example_outputs = (example.outputs if hasattr(example, "outputs") else example.get("outputs")) or {}

    expected = int(example_outputs.get("expected_num_jobs") or 0)
    if not expected or not run_outputs.get("pathToJobsCsv"):
        return {"score": None, "comment": "n/a: no csv produced"}
    actual = len(run_outputs.get("jobs", []))
    # Fewer than asked is possible (already-applied jobs are skipped, or LinkedIn has fewer), so
    # partial credit; more than asked means the num_jobs limit was ignored.
    score = 0.0 if actual > expected else actual / expected
    return {"score": score, "comment": f"expected={expected}, actual={actual}"}


def required_fields_present(run, example):
    run_outputs = (run.outputs if hasattr(run, "outputs") else run.get("outputs")) or {}

    jobs = run_outputs.get("jobs", [])
    if not jobs:
        return {"score": None, "comment": "n/a: no jobs scraped"}
    required = ["title", "company", "description", "url"]
    incomplete = [
        (i, [f for f in required if not (job.get(f) or "").strip()])
        for i, job in enumerate(jobs)
    ]
    incomplete = [(i, missing) for i, missing in incomplete if missing]
    return {
        "score": 1 - len(incomplete) / len(jobs),
        "comment": f"incomplete rows: {incomplete}" if incomplete else "all rows complete",
    }


def location_match(run, example):
    import re

    run_outputs = (run.outputs if hasattr(run, "outputs") else run.get("outputs")) or {}
    example_inputs = (example.inputs if hasattr(example, "inputs") else example.get("inputs")) or {}

    jobs = run_outputs.get("jobs", [])
    if not jobs:
        return {"score": None, "comment": "n/a: no jobs scraped"}

    aliases = {"bengaluru": "bangalore", "gurugram": "gurgaon", "bombay": "mumbai", "madras": "chennai"}
    regions = {"ncr": {"delhi", "gurgaon", "noida", "faridabad", "ghaziabad"}}

    def tokens(text):
        return {aliases.get(w, w) for w in re.findall(r"[a-z]+", str(text).lower())}

    expected = set()
    for token in tokens(example_inputs.get("location", "")):
        expected |= regions.get(token, {token})
    mismatched = []
    for job in jobs:
        # "Remote" is usually in the workplace type or description rather than the location field.
        haystack = job.get("location", "")
        if "remote" in expected:
            haystack += " " + " ".join(job.get(f, "") for f in ("title", "employment_type", "description"))
        if not expected & tokens(haystack):
            mismatched.append(job.get("location", ""))
    return {
        "score": 1 - len(mismatched) / len(jobs),
        "comment": f"expected={sorted(expected)}, mismatched locations={mismatched}",
    }
