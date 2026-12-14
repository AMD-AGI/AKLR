"""Jobs as GitHub's REST API listed them for a real run of run-on-safe, zhenhuang12/AKLR run 49239758281
attempt 1 (`GET /repos/{repo}/actions/runs/{run}/attempts/{attempt}/jobs`), cut to the fields the scripts
read. A step not yet run is `pending`, not only `queued`."""

import copy

RUNNING_EXECUTE = {
    "name": "execute",
    "status": "in_progress",
    "conclusion": None,
    "run_attempt": 1,
    "runner_id": 657,
    "runner_name": "shepherd-jit-78aea2660f2a",
    "labels": ["shepherd-jit-78aea2660f2a"],
    "steps": [
        {"name": "Set up job", "number": 1, "status": "completed", "conclusion": "success"},
        {"name": "Verify JIT runner assignment", "number": 2, "status": "completed", "conclusion": "skipped"},
        {
            "name": "Run actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
            "number": 3,
            "status": "completed",
            "conclusion": "success",
        },
        {"name": "Check the campaign", "number": 4, "status": "completed", "conclusion": "success"},
        {"name": "Run campaigns as UID 65534", "number": 5, "status": "in_progress", "conclusion": None},
        {"name": "Upload campaign artifacts", "number": 6, "status": "pending", "conclusion": None},
        {
            "name": "Post Run actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
            "number": 12,
            "status": "pending",
            "conclusion": None,
        },
    ],
}


def running_execute(attempt=1):
    """The replayed execute job, at another attempt when asked."""
    return {**copy.deepcopy(RUNNING_EXECUTE), "run_attempt": attempt}


def waiting_execute(attempt=1):
    """The same job before its runner took it: queued, no runner, every step listed `pending`."""
    job = running_execute(attempt)
    job.update(status="queued", runner_id=None, runner_name=None)
    for step in job["steps"]:
        step.update(status="pending", conclusion=None)
    return job
