CAMPAIGN_ARTIFACT_FILES = ("result.json", "changes.patch", "log_tail.txt")
OUTPUT_MAX_BYTES = 16 << 20
CHECKPOINT_FILE = "checkpoint.tar.gz"
CHECKPOINT_MAX_BYTES = 256 << 20
CHECKS = ("export-check", "validate", "stress")
END_STAGE = "end"
SUCCESS_PATH = ("prepare", "agent", END_STAGE)
LOOP_ENDINGS = {
    "gate_met": "gate",
    "roofline_target_met": "roofline_target_met",
    "directions_exhausted": "directions_exhausted",
    "force_stop": "force_stop",
    "budget_exhausted": "hours",
    "round_budget_exhausted": "hours",
    "round_cap_reached": "rounds",
}
COMPLETED_ENDINGS = set(LOOP_ENDINGS.values())
TERMINAL_LOOP_STATUSES = ("paused", "completed")
STEP_NAMES = (
    "bootstrap",
    "runtime",
    "clone",
    "start-from",
    "merge-base",
    "target",
    "prepare",
    "baseline-stress",
    "no-time",
    "agent",
    "verify-clone",
    *CHECKS,
    END_STAGE,
)


def find_loop_ending(loop_state):
    if loop_state is None:
        return None
    if not isinstance(loop_state, dict) or loop_state.get("session_status") not in TERMINAL_LOOP_STATUSES:
        return "crashed"
    return LOOP_ENDINGS.get(str(loop_state.get("termination_reason")), "crashed")


def find_failure(steps, ended):
    for step in steps:
        if step.get("exit_code") != 0:
            return {"stage": step["stage"], "code": step.get("exit_code")}
    stages = [step["stage"] for step in steps]
    if stages[-1:] != [END_STAGE]:
        return {"stage": END_STAGE, "code": None}
    path = [stage for stage in stages if stage in SUCCESS_PATH]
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
        "start_from": spec.get("start_from"),
        "stage": "started",
        "ended": None,
        "loop": None,
        "failure": find_failure([], None),
        "knowledge_commit": None,
        "steps": [],
        "head": None,
        "commits": 0,
        "changed_files": [],
        "checks": dict.fromkeys(CHECKS),
        "validation": None,
        "validate_tail": None,
        "stress_tail": None,
        "prepare_tail": None,
        "baseline_stress_tail": None,
        "report": None,
    }
