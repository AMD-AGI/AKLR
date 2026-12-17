# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Pair each edit with a falsifiable attainment prediction, score it against the
measured result, and escalate when the bottleneck model is wrong.

The prediction error steers the loop: a calibrated prediction → CONTINUE; a predicted
gain that didn't materialise → PROBE (falsify via oracle_probe); persistent
miscalibration → RE_ATTRIBUTE. Attainment is a fraction of the MAF roofline (0..1).
Pure; no GPU/LLM — the runner seam captures the prediction and feeds back the measured
attainment.
"""

from __future__ import annotations

from dataclasses import dataclass

# Attainment band (fraction-of-roofline points) within which a prediction is "right".
DEFAULT_TOL = 0.05
# Consecutive miscalibrated predictions after which the bottleneck attribution — not
# just the last edit — is presumed wrong.
DEFAULT_PERSIST = 3

CALIBRATED = "CALIBRATED"
OVER_OPTIMISTIC = "OVER_OPTIMISTIC"      # predicted more attainment than delivered
UNDER_PREDICTED = "UNDER_PREDICTED"      # delivered more than predicted
DIRECTION_WRONG = "DIRECTION_WRONG"      # predicted a gain over prior; none materialised

CONTINUE = "CONTINUE"
PROBE = "PROBE"
RE_ATTRIBUTE = "RE_ATTRIBUTE"


@dataclass(frozen=True)
class PredictionScore:
    """A prediction judged against the measured attainment (all fracs of roofline, 0..1)."""

    predicted: float
    actual: float
    error: float        # signed: predicted - actual (positive = over-optimistic)
    abs_error: float
    verdict: str


def score_prediction(
    predicted: float,
    actual: float,
    *,
    prior: float | None = None,
    tol: float = DEFAULT_TOL,
) -> PredictionScore:
    """Judge a predicted attainment against the measured one.

    ``prior`` (attainment before the edit) enables the strongest wrong-model signal:
    if the edit was predicted to IMPROVE on prior by more than ``tol`` but the measured
    attainment shows no real gain, the bottleneck premise was wrong (DIRECTION_WRONG) —
    regardless of how close the predicted number happened to land.
    """
    error = predicted - actual
    abs_error = abs(error)
    if (
        prior is not None
        and predicted > prior + tol         # a real gain was predicted
        and actual <= prior + tol           # no real gain delivered
    ):
        verdict = DIRECTION_WRONG
    elif abs_error <= tol:
        verdict = CALIBRATED
    elif error > 0:
        verdict = OVER_OPTIMISTIC
    else:
        verdict = UNDER_PREDICTED
    return PredictionScore(predicted, actual, error, abs_error, verdict)


@dataclass(frozen=True)
class Escalation:
    """What the loop should do next given the prediction history."""

    action: str         # CONTINUE | PROBE | RE_ATTRIBUTE
    reason: str


def escalation_policy(
    scores: list[PredictionScore],
    *,
    tol: float = DEFAULT_TOL,
    persist: int = DEFAULT_PERSIST,
) -> Escalation:
    """Decide the loop's response to the prediction history.

    - a predicted gain that didn't materialise (DIRECTION_WRONG), or a single badly
      over-optimistic prediction, means the last edit's premise is wrong → PROBE
      (falsify the suspected bottleneck cheaply before another rewrite);
    - ``persist`` consecutive miscalibrated predictions means the ATTRIBUTION is wrong,
      not just one edit → RE_ATTRIBUTE (recompute / switch lever family);
    - otherwise the model is tracking reality → CONTINUE.
    """
    if not scores:
        return Escalation(CONTINUE, "no predictions yet")

    tail = scores[-persist:]
    if len(tail) >= persist and all(s.verdict != CALIBRATED for s in tail):
        return Escalation(
            RE_ATTRIBUTE,
            f"{persist} consecutive miscalibrated predictions — the bottleneck "
            "attribution is wrong; re-attribute / switch lever family.",
        )

    last = scores[-1]
    if last.verdict == DIRECTION_WRONG:
        return Escalation(
            PROBE,
            f"predicted +{(last.predicted - last.actual) * 100:.0f} pts of gain that did "
            "not materialise — falsify the suspected bottleneck with an oracle probe.",
        )
    if last.verdict == OVER_OPTIMISTIC and last.abs_error > 2 * tol:
        return Escalation(
            PROBE,
            f"prediction over-optimistic by {last.abs_error * 100:.0f} pts — probe before "
            "spending another rewrite on this lever.",
        )
    return Escalation(CONTINUE, "predictions are tracking measured attainment")


class Calibration:
    """Accumulates prediction scores over a campaign → the calibration figure + summary.

    A signal-blind (generate-and-test) loop cannot produce any of this: it never made a
    falsifiable prediction to score. ``bias`` > 0 means the loop is systematically
    over-optimistic (a known failure mode); ``hit_rate`` is the fraction of edits whose
    outcome the loop called correctly.
    """

    def __init__(self) -> None:
        self.scores: list[PredictionScore] = []

    def add(self, score: PredictionScore) -> None:
        self.scores.append(score)

    @property
    def n(self) -> int:
        return len(self.scores)

    @property
    def mae(self) -> float | None:
        """Mean absolute attainment error."""
        return sum(s.abs_error for s in self.scores) / self.n if self.n else None

    @property
    def bias(self) -> float | None:
        """Mean signed error; positive ⇒ systematically over-optimistic."""
        return sum(s.error for s in self.scores) / self.n if self.n else None

    @property
    def hit_rate(self) -> float | None:
        """Fraction of predictions that were CALIBRATED."""
        if not self.n:
            return None
        return sum(1 for s in self.scores if s.verdict == CALIBRATED) / self.n

    def curve(self) -> list[tuple[float, float]]:
        """(predicted, actual) pairs — the calibration scatter for the paper figure."""
        return [(s.predicted, s.actual) for s in self.scores]
