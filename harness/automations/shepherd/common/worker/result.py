"""What a Worker returns: the Result of each target. Every Worker uses it as it is."""

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from common.worker.reporter import replace_file
from common.worker.target import Target

RESULTS_DIRECTORY = Path("results")


class Outcome(str, Enum):
    """Whether the Worker did what the target asks. Whether that completes the request is for Shepherd to decide."""

    SUCCESS = "success"
    # The work ended by itself, without what the target asks.
    UNMET = "unmet"
    INTERRUPTED = "interrupted"
    # The work broke down, which says nothing about what was tried.
    FAILURE = "failure"

    @property
    def is_final(self) -> bool:
        """Whether the target has a verdict, so that it is not run again as it is."""
        return self in (Outcome.SUCCESS, Outcome.UNMET)


@dataclass(frozen=True, kw_only=True)
class Result:
    """How one target ended, and why."""

    target: Target
    outcome: Outcome
    reason: str
    # Metrics and evidence. Only the scenario reads them.
    details: dict = field(default_factory=dict)

    def save(self) -> None:
        path = RESULTS_DIRECTORY / f"{self.target.id}.json"
        replace_file(path, json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, target: Target) -> "Result | None":
        """The target's saved result, or None when there is none for exactly this target."""
        path = RESULTS_DIRECTORY / f"{target.id}.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text())
        if data["target"] != asdict(target):
            return None
        return cls(**{**data, "target": target, "outcome": Outcome(data["outcome"])})
