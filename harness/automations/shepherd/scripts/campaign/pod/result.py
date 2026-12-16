CAMPAIGN_ARTIFACT_FILES = ("result.json", "changes.patch", "log_tail.txt")
OUTPUT_MAX_BYTES = 16 << 20
CHECKS = ("export-check", "validate", "stress")
END_STAGE = "end"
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


def find_failure(steps, ended):
    for step in steps:
        if step.get("exit_code") != 0:
            return {"stage": step["stage"], "code": step.get("exit_code")}
    if ended == "crashed":
        return {"stage": "loop", "code": None}
    if not any(step["stage"] == END_STAGE for step in steps):
        return {"stage": END_STAGE, "code": None}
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
        "failure": find_failure([], None),
        "knowledge_commit": None,
        "steps": [],
        "head": None,
        "commits": 0,
        "changed_files": [],
        "checks": dict.fromkeys(CHECKS),
        "validate_tail": None,
        "stress_tail": None,
        "prepare_tail": None,
        "baseline_stress_tail": None,
        "report": None,
    }
