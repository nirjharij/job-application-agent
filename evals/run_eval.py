"""Run main_agent against JobApplicationDataset with the code evaluators.

From the repo root: uv run python evals/run_eval.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from langsmith import aevaluate  # noqa: E402

from main_agent_evaluators import (  # noqa: E402
    location_match,
    num_jobs_match,
    pipeline_order,
    role_match,
    search_decision,
)
from run_main_agent import run_main_agent  # noqa: E402


async def main():
    results = await aevaluate(
        run_main_agent,
        data="JobApplicationDataset",
        evaluators=[search_decision, role_match, location_match, num_jobs_match, pipeline_order],
        experiment_prefix="main-agent-code-evals",
        max_concurrency=4,
    )
    print(results.to_pandas()[[
        "inputs.user_prompt",
        "feedback.search_decision",
        "feedback.role_match",
        "feedback.location_match",
        "feedback.num_jobs_match",
        "feedback.pipeline_order",
    ]].to_string())


if __name__ == "__main__":
    asyncio.run(main())
