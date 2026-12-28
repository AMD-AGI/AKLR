"""Report progress from the script of a Worker job:

    ProgressReporter().stage("gemm-a", "benchmarking")

The reporter only writes to the results directory, which publisher.cjs watches and publishes, so a script needs
no credentials. Outside a Worker job reporting does nothing.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path


def replace_file(path, text):
    """Write the file in one step, because a snapshot may be taken at any time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    unfinished.write_text(text)
    os.replace(unfinished, path)


def directory_from_environment(variable):
    path = os.environ.get(variable)
    return Path(path) if path else None


class ProgressReporter:
    def __init__(self):
        self.results = directory_from_environment("SHEPHERD_RESULTS")
        self.earlier_checkpoints = directory_from_environment("SHEPHERD_EARLIER_CHECKPOINTS")

    def stage(self, target_id: str, name: str, columns: dict | None = None) -> None:
        """The target entered a stage, named by a short phrase such as `benchmarking`.

        `columns` are the scenario's own for the target's row in the dashboard, by heading, such as {"Rounds": 3}. They
        stay until the target reports others.
        """
        self._report(target_id, stage=name, **({"columns": columns} if columns else {}))

    def save_checkpoint(self, target_id: str, state: dict, file: Path | None = None) -> None:
        """Save what a later attempt or run needs to continue the target, and publish it.

        `file` is moved into the checkpoint. It must lie in the results directory, with the suffix `.tmp` until then.
        """
        if not self.results:
            return
        checkpoint = self.results / "checkpoints" / f"{target_id}.json"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if file:
            os.replace(file, checkpoint.with_suffix(".data"))
        replace_file(checkpoint, json.dumps(state))
        self._report(target_id)

    def load_checkpoint(self, target_id: str) -> tuple[dict, Path] | None:
        """The state and the path of the file in the target's newest checkpoint, of this run or else an earlier one.

        The scenario checks whether it can still be used.
        """
        current_checkpoints = self.results / "checkpoints" if self.results else None
        for directory in (current_checkpoints, self.earlier_checkpoints):
            if directory and (directory / f"{target_id}.json").is_file():
                checkpoint = directory / f"{target_id}.json"
                return json.loads(checkpoint.read_text()), checkpoint.with_suffix(".data")
        return None

    def _report(self, target_id, **fact):
        if not self.results:
            return
        time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        self.results.mkdir(exist_ok=True)
        # One short write in append mode, so that lines of concurrent processes do not mix.
        with open(self.results / "progress.jsonl", "a") as log:
            log.write(json.dumps({"target": target_id, **fact, "at": time}) + "\n")
