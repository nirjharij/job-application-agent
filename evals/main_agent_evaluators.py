"""Code evaluators for main_agent on JobApplicationDataset.

Run outputs (from run_main_agent.py): {"tool_calls": [{"name", "args"}], "final_response": str}.
Example outputs: {"should_search", "expected_role", "expected_location", "expected_num_jobs"}.

Every evaluator is self-contained (imports and helpers inside the function body, stdlib only) so it
can be uploaded as-is with `langsmith evaluator upload`, where only the function itself is run.
"""


def search_decision(run, example):
    run_outputs = (run.outputs if hasattr(run, "outputs") else run.get("outputs")) or {}
    example_outputs = (example.outputs if hasattr(example, "outputs") else example.get("outputs")) or {}

    searched = any(tc["name"] == "call_job_search_agent" for tc in run_outputs.get("tool_calls", []))
    should_search = bool(example_outputs.get("should_search"))
    return {
        "score": int(searched == should_search),
        "comment": f"should_search={should_search}, searched={searched}",
    }


def role_match(run, example):
    import re

    run_outputs = (run.outputs if hasattr(run, "outputs") else run.get("outputs")) or {}
    example_outputs = (example.outputs if hasattr(example, "outputs") else example.get("outputs")) or {}

    expected = example_outputs.get("expected_role")
    if not example_outputs.get("should_search") or not expected:
        return {"score": None, "comment": "n/a: no expected role"}
    search = next((tc for tc in run_outputs.get("tool_calls", []) if tc["name"] == "call_job_search_agent"), None)
    if search is None:
        return {"score": 0, "comment": "call_job_search_agent was never called"}

    # Abbreviations expand to the long form so "SDE"/"Software Development Engineer" and
    # "Java Dev"/"Java Developer" compare equal.
    aliases = {
        "sde": "software development engineer", "swe": "software engineer", "dev": "developer",
        "ml": "machine learning", "ds": "data scientist", "pm": "product manager",
        "qa": "quality assurance", "ii": "2", "iii": "3", "sr": "senior", "jr": "junior",
    }

    def tokens(text):
        words = re.findall(r"[a-z0-9]+", str(text).lower())
        return set(" ".join(aliases.get(w, w) for w in words).split())

    actual = search["args"].get("role", "")
    # Extra qualifiers in the actual role ("Frontend Engineer React") are fine; dropping one the
    # user asked for ("Senior") is not.
    missing = tokens(expected) - tokens(actual)
    return {
        "score": int(not missing),
        "comment": f"expected={expected!r}, actual={actual!r}" + (f", missing={sorted(missing)}" if missing else ""),
    }


def location_match(run, example):
    import re

    run_outputs = (run.outputs if hasattr(run, "outputs") else run.get("outputs")) or {}
    example_outputs = (example.outputs if hasattr(example, "outputs") else example.get("outputs")) or {}

    expected = example_outputs.get("expected_location")
    if not example_outputs.get("should_search") or not expected:
        return {"score": None, "comment": "n/a: no expected location"}
    search = next((tc for tc in run_outputs.get("tool_calls", []) if tc["name"] == "call_job_search_agent"), None)
    if search is None:
        return {"score": 0, "comment": "call_job_search_agent was never called"}

    aliases = {"bengaluru": "bangalore", "gurugram": "gurgaon", "bombay": "mumbai", "madras": "chennai"}

    def tokens(text):
        return {aliases.get(w, w) for w in re.findall(r"[a-z0-9]+", str(text).lower())}

    actual = search["args"].get("location", "")
    missing = tokens(expected) - tokens(actual)
    return {
        "score": int(not missing),
        "comment": f"expected={expected!r}, actual={actual!r}" + (f", missing={sorted(missing)}" if missing else ""),
    }


def num_jobs_match(run, example):
    run_outputs = (run.outputs if hasattr(run, "outputs") else run.get("outputs")) or {}
    example_outputs = (example.outputs if hasattr(example, "outputs") else example.get("outputs")) or {}

    expected = example_outputs.get("expected_num_jobs")
    if not example_outputs.get("should_search") or expected is None:
        return {"score": None, "comment": "n/a: no expected num_jobs"}
    search = next((tc for tc in run_outputs.get("tool_calls", []) if tc["name"] == "call_job_search_agent"), None)
    if search is None:
        return {"score": 0, "comment": "call_job_search_agent was never called"}

    raw = search["args"].get("num_jobs", 3)
    try:
        # job_finder clamps to [1, 10], and the dataset's expected values are already clamped.
        actual = max(1, min(int(raw), 10))
    except (TypeError, ValueError):
        return {"score": 0, "comment": f"num_jobs is not an int: {raw!r}"}
    return {
        "score": int(actual == int(expected)),
        "comment": f"expected={expected}, raw={raw!r}, clamped={actual}",
    }


def pipeline_order(run, example):
    run_outputs = (run.outputs if hasattr(run, "outputs") else run.get("outputs")) or {}
    example_outputs = (example.outputs if hasattr(example, "outputs") else example.get("outputs")) or {}

    actual = [tc["name"] for tc in run_outputs.get("tool_calls", [])]
    expected = (
        ["call_job_search_agent", "call_resume_handler_agent", "call_apply_jobs_agent"]
        if example_outputs.get("should_search")
        else []
    )
    return {"score": int(actual == expected), "comment": f"expected={expected}, actual={actual}"}
