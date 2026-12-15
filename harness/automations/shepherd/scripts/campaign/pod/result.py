CAMPAIGN_ARTIFACT_FILES = ("result.json", "changes.patch", "log_tail.txt")
OUTPUT_MAX_BYTES = 16 << 20
CHECKS = ("export-check", "validate", "stress")


def build_base_result(spec, start):
    return {
        "id": spec["id"],
        "issue": spec.get("issue"),
        "target": spec["target"],
        "start": start,
        "start_from": spec.get("start_from"),
        "stage": "started",
        "ended": None,
        "knowledge_commit": None,
        "steps": [],
        "head": None,
        "commits": 0,
        "changed_files": [],
        "checks": dict.fromkeys(CHECKS),
        "validate_tail": None,
        "stress_tail": None,
        "report": None,
    }
