"""
smart_diagnosis/fuzzy.py
-------------------------
Fuzzy scoring for the Smart Diagnosis rule engine.

Turns particle counts into a condition degree between 0 and 1:

    1. Membership — each particle is "elevated" to a degree. A linear ramp:
       0 at `start` (the normal range max), 1 at `full`, clamped outside.
    2. Rules — each rule lists particles that must be elevated together.
       Its strength is the smallest membership among them (fuzzy AND).
    3. Degree — the bounded sum of all rule strengths, min(1, sum)
       (Lukasiewicz fuzzy OR).

Because memberships stop at 1, no single particle can push a condition
past full on its own, and a particle that appears only inside AND rules
(erythrocytes) contributes nothing without its partner.

Public functions:
    membership(count, start, full) -> float
    condition_degree(classification, fuzzy_config) -> float
"""

from __future__ import annotations

from typing import Any

from urolens_ai.utils.logging import get_logger

logger = get_logger(__name__)


def membership(count: float, start: float, full: float) -> float:
    """
    Degree to which a particle count is elevated.

    Parameters
    ----------
    count : float
        Detected count (an average per field for multi-field specimens).
    start : float
        Count at or below which the degree is 0.
    full : float
        Count at or above which the degree is 1. Must be greater than start.

    Returns
    -------
    float
        0.0 at or below start, 1.0 at or above full, linear in between.
    """
    if count <= start:
        return 0.0
    if count >= full:
        return 1.0
    return (count - start) / (full - start)


def condition_degree(
    classification: dict[str, float],
    fuzzy_config: dict[str, Any],
) -> float:
    """
    Combine particle memberships into one degree for a condition.

    Parameters
    ----------
    classification : dict[str, float]
        Particle names mapped to confirmed counts. Missing keys are 0.
    fuzzy_config : dict
        The condition's `fuzzy` section from config.yaml: `memberships`
        (particle -> {start, full}) and `rules` (lists of particle names).

    Returns
    -------
    float
        Condition degree in [0.0, 1.0].
    """
    memberships: dict[str, float] = {
        name: membership(classification.get(name, 0), ramp["start"], ramp["full"])
        for name, ramp in fuzzy_config["memberships"].items()
    }
    rules: list[list[str]] = fuzzy_config["rules"]
    strengths = [min(memberships[name] for name in rule) for rule in rules]
    degree = min(1.0, sum(strengths))

    logger.debug(
        "condition_degree",
        extra={"memberships": memberships, "strengths": strengths, "degree": degree},
    )

    return degree
