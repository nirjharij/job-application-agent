from dataclasses import dataclass, field
from typing import Literal

# The exact values mcp-server-linkedin's search_jobs accepts; anything else it rejects.
DatePosted = Literal["past_hour", "past_24_hours", "past_week", "past_month"]
JobType = Literal["full_time", "part_time", "contract", "temporary", "volunteer", "internship", "other"]
ExperienceLevel = Literal["internship", "entry", "associate", "mid_senior", "director", "executive"]
WorkType = Literal["on_site", "remote", "hybrid"]
SortBy = Literal["date", "relevance"]


@dataclass
class JobSearchFilters:
    date_posted: DatePosted | None = None
    job_type: list[JobType] = field(default_factory=list)
    experience_level: list[ExperienceLevel] = field(default_factory=list)
    work_type: list[WorkType] = field(default_factory=list)
    easy_apply: bool = False
    sort_by: SortBy | None = None

    def to_mcp_args(self) -> dict:
        """Only the filters actually set, with multi-value ones comma-joined as search_jobs expects."""
        args = {}
        if self.date_posted:
            args["date_posted"] = self.date_posted
        for name in ("job_type", "experience_level", "work_type"):
            values = list(dict.fromkeys(getattr(self, name) or []))
            if values:
                args[name] = ",".join(values)
        if self.easy_apply:
            args["easy_apply"] = True
        if self.sort_by:
            args["sort_by"] = self.sort_by
        return args

    def describe(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self.to_mcp_args().items())
