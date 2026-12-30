"""A hotspot of a workload that is to get an AKLR interface, or another change of the repository's code."""

from dataclasses import dataclass

from scenarios.inference.workers.workload import E2E_TARGET_ID, WorkloadTarget

LANGUAGES = ("flydsl", "triton")


@dataclass(frozen=True, kw_only=True)
class PluginTarget(WorkloadTarget):
    # The hotspot as the diagnosis wrote it.
    hotspot: dict
    # What earlier tries at the hotspot showed, for the agent.
    findings: str = ""
    # Of the kernel that is to be written for the interface.
    language: str = "flydsl"
    # False: the hotspot needs a change that adds no interface, in AKLR's own dispatch for instance. `findings` says which.
    interface: bool = True

    def validate(self):
        super().validate()
        self.check(self.id != E2E_TARGET_ID, "id", "another one than that of the end-to-end step")
        is_hotspot = (
            isinstance(self.hotspot, dict) and self.hotspot.get("id") and self.hotspot.get("call_site")
        )
        self.check(is_hotspot, "hotspot", "one of the diagnosis, with its id and call_site")
        self.check(self.language in LANGUAGES, "language", f"one of {LANGUAGES}")
        self.check(type(self.interface) is bool, "interface", "true or false")
        has_task = self.interface or (isinstance(self.findings, str) and self.findings.strip())
        self.check(has_task, "findings", "what to change, for a target without an interface")
