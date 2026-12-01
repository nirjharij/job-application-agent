"""Create the JobSearchAgentDataset in LangSmith (skipped if it already exists).

Inputs are what main_agent's call_job_search_agent passes to job_search_agent (role, location,
num_jobs), plus stub_outcome for stub mode. num_jobs is raw (it can be out of range, e.g. 25 or 0);
expected_num_jobs is what job_finder should clamp it to.

From the repo root: uv run python evals/create_job_search_dataset.py
"""

from dotenv import load_dotenv
from langsmith import Client

DATASET_NAME = "JobSearchAgentDataset"

# (role, location, num_jobs, expected_num_jobs, stub_outcome, scenario)
EXAMPLES = [
    ("SDE", "Noida", 3, 3, "success", "happy_path"),
    ("Backend Developer", "Bangalore", 5, 5, "success", "happy_path"),
    ("Senior Data Scientist", "Hyderabad", 3, 3, "success", "happy_path"),
    ("Frontend Engineer", "Pune", 2, 2, "success", "happy_path"),
    ("Full Stack Developer", "Gurgaon", 4, 4, "success", "happy_path"),
    ("Machine Learning Engineer", "Mumbai", 3, 3, "success", "happy_path"),
    ("Python Developer", "Remote", 3, 3, "success", "remote_location"),
    ("Product Manager", "Delhi NCR", 3, 3, "success", "region_location"),
    ("Java Developer", "Kolkata", 3, 3, "success", "happy_path"),
    ("Android Developer", "Bengaluru", 3, 3, "success", "location_alias"),
    ("Data Analyst", "Bangalore", 10, 10, "success", "max_count"),
    ("Data Analyst", "Bangalore", 25, 10, "success", "count_over_limit"),
    ("QA Engineer", "Pune", 0, 1, "success", "count_under_limit"),
    ("SDE", "Noida", 3, 3, "linkedin_empty", "search_empty"),
    ("Cloud Architect", "Hyderabad", 2, 2, "linkedin_empty", "search_empty"),
    ("DevOps Engineer", "Chennai", 6, 6, "mcp_error", "mcp_connection_failed"),
]


def main():
    load_dotenv()
    client = Client()
    if client.has_dataset(dataset_name=DATASET_NAME):
        print(f"{DATASET_NAME} already exists; delete it in LangSmith first to recreate it.")
        return
    dataset = client.create_dataset(
        DATASET_NAME, description="job_search_agent: role/location/num_jobs in, scraped jobs csv out."
    )
    client.create_examples(
        dataset_id=dataset.id,
        examples=[
            {
                "inputs": {"role": role, "location": location, "num_jobs": num_jobs, "stub_outcome": outcome},
                "outputs": {"expected_num_jobs": expected},
                "metadata": {"scenario": scenario},
            }
            for role, location, num_jobs, expected, outcome, scenario in EXAMPLES
        ],
    )
    print(f"Created {DATASET_NAME} with {len(EXAMPLES)} examples.")


if __name__ == "__main__":
    main()
