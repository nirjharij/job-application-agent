"""Run job_search_agent against JobSearchAgentDataset.

From the repo root:
  uv run python evals/run_job_search_eval.py             # stub mode: every example, no LinkedIn calls
  uv run python evals/run_job_search_eval.py --live      # live mode: real LinkedIn scrape
  uv run python evals/run_job_search_eval.py --live --limit 5

Live mode needs the LinkedIn MCP login (`uvx mcp-server-linkedin@latest --login`) and Postgres
(JOBS_DB_URI) for the already-applied dedup. It only runs the stub_outcome="success" examples, and
only the first --limit of them (default 3), to keep the number of LinkedIn requests small.
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from langsmith import Client, aevaluate  # noqa: E402

from create_job_search_dataset import DATASET_NAME  # noqa: E402
from job_search_agent_evaluators import (  # noqa: E402
    job_count_match,
    job_finder_called_once,
    location_match,
    no_next_step_suggestion,
    outcome_reported_correctly,
    required_fields_present,
)
from job_search_agent_judges import grounded_summary, title_relevance  # noqa: E402
from run_job_search_agent import run_job_search_agent, use_stub_scraper  # noqa: E402

BEHAVIOR_EVALUATORS = [job_finder_called_once, no_next_step_suggestion, outcome_reported_correctly, grounded_summary]
LIVE_EVALUATORS = [job_count_match, required_fields_present, location_match, title_relevance]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()

    if args.live:
        examples = [
            ex for ex in Client().list_examples(dataset_name=DATASET_NAME)
            if ex.inputs.get("stub_outcome") == "success"
        ][:args.limit]
        data, evaluators, prefix = examples, BEHAVIOR_EVALUATORS + LIVE_EVALUATORS, "job-search-live"
    else:
        use_stub_scraper()
        data, evaluators, prefix = DATASET_NAME, BEHAVIOR_EVALUATORS, "job-search-stub"

    # Sequential: job_finder always writes the same csv path (and live mode shares one LinkedIn MCP
    # session), so concurrent runs would read each other's jobs.
    results = await aevaluate(
        run_job_search_agent,
        data=data,
        evaluators=evaluators,
        experiment_prefix=prefix,
        max_concurrency=1,
    )
    columns = ["inputs.role", "inputs.location", "inputs.num_jobs", "inputs.stub_outcome"] + [
        f"feedback.{e.__name__}" for e in evaluators
    ]
    df = results.to_pandas()
    print(df[[c for c in columns if c in df.columns]].to_string())


if __name__ == "__main__":
    asyncio.run(main())
