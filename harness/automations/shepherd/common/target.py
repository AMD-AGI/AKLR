"""What a Worker is given: a Target, one unit of work. A scenario subclasses it."""

import re
from dataclasses import dataclass
from typing import TypeVar

TARGET_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
TargetT = TypeVar("TargetT", bound="Target")


@dataclass(frozen=True, kw_only=True)
class Target:
    """One unit of work. A scenario adds its fields in a subclass and checks them in `validate`."""

    id: str

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Raise ValueError when a field is invalid. A subclass calls super().validate() first."""
        if not isinstance(self.id, str) or not TARGET_ID_PATTERN.fullmatch(self.id):
            raise ValueError(f"target id must be a lowercase slug of at most 64 characters: {self.id!r}")

    def check(self, is_valid: object, name: str, expected: object) -> None:
        """Raise ValueError that the field `name` must be what is expected, unless it is valid."""
        if not is_valid:
            raise ValueError(f"target {self.id} {name} must be {expected}: {getattr(self, name)!r}")

    @classmethod
    def from_dict(cls: type[TargetT], data: dict) -> TargetT:
        try:
            return cls(**data)
        except TypeError as error:
            raise ValueError(f"invalid target {data!r}: {error}") from error
