CAMPAIGN_ARTIFACT_FILES = ("result.json", "changes.patch", "log_tail.txt")
OUTPUT_MAX_BYTES = 16 << 20
CHECKPOINT_FILE = "checkpoint.tar.gz"
CHECKPOINT_DIGEST_FILE = "checkpoint.sha256"
CHECKPOINT_MAX_BYTES = 256 << 20
CHECKS = ("export-check", "validate", "stress")
LIVE_PHASES = ("preparing", "running", "finalizing", "validating")
END_STAGE = "end"
SUCCESS_PATH = ("prepare", "agent", END_STAGE)
TIME_PAUSES = ("budget_exhausted", "round_budget_exhausted")
HARD_STOPS = ("directions_exhausted", "round_cap_reached", "force_stop")
COMPLETED_ENDINGS = {"gate_met", "roofline_target_met", *TIME_PAUSES, *HARD_STOPS}
# A search that ended this way never runs again: what it kept only needs finalizing.
SEARCH_ENDINGS = {"gate_met", "roofline_target_met", *HARD_STOPS}
TERMINAL_LOOP_STATUSES = ("paused", "completed")
LOOP_FAILURES = ("device_contended", "orchestration_failed")
STEP_NAMES = (
    "bootstrap",
    "runtime",
    "clone",
    "baseline",
    "target",
    "prepare",
    "baseline-stress",
    "no-time",
    "agent",
    "unchanged",
    "verify-clone",
    *CHECKS,
    END_STAGE,
)


def find_loop_ending(loop_state):
    if loop_state is None:
        return None
    if not isinstance(loop_state, dict) or loop_state.get("session_status") not in TERMINAL_LOOP_STATUSES:
        return "crashed"
    reason = loop_state.get("termination_reason")
    return reason if isinstance(reason, str) and reason in COMPLETED_ENDINGS else "crashed"


def find_failure(steps, ended):
    for step in steps:
        if step.get("exit_code") != 0:
            return {"stage": step["stage"], "code": step.get("exit_code")}
    stages = [step["stage"] for step in steps]
    if stages[-1:] != [END_STAGE]:
        return {"stage": END_STAGE, "code": None}
    path = [
        "agent" if stage == "unchanged" else stage
        for stage in stages
        if stage in SUCCESS_PATH or stage == "unchanged"
    ]
    for expected, seen in zip(SUCCESS_PATH, path):
        if expected != seen:
            return {"stage": expected, "code": None}
    if len(path) != len(SUCCESS_PATH):
        return {"stage": END_STAGE, "code": None}
    if ended not in COMPLETED_ENDINGS:
        return {"stage": "loop", "code": None}
    return None


def build_base_result(spec, start):
    return {
        "id": spec["id"],
        "issue": spec.get("issue"),
        "target": spec["target"],
        "start": start,
        "stage": "unstarted",
        "loop_started": False,
        "steps": [],
    }
