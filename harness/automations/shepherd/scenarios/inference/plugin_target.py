"""A hotspot of a workload that is to get an AKLR interface."""

from dataclasses import dataclass

from scenarios.inference.workload_target import E2E_TARGET_ID, WorkloadTarget

LANGUAGES = ("flydsl", "triton")


@dataclass(frozen=True, kw_only=True)
class PluginTarget(WorkloadTarget):
    # The hotspot as the diagnosis wrote it.
    hotspot: dict
    # What earlier tries at the hotspot showed, for the agent.
    findings: str = ""
    # Of the kernel that is to be written for the interface.
    language: str = "flydsl"

    def validate(self):
        super().validate()
        self.check(self.id != E2E_TARGET_ID, "id", "another one than that of the end-to-end step")
        is_hotspot = (
            isinstance(self.hotspot, dict) and self.hotspot.get("id") and self.hotspot.get("call_site")
        )
        self.check(is_hotspot, "hotspot", "one of the diagnosis, with its id and call_site")
        self.check(self.language in LANGUAGES, "language", f"one of {LANGUAGES}")
