"""
smart_diagnosis/rules/base.py
------------------------------
Shared rule evaluator for all Smart Diagnosis conditions.

Every condition scores the same way — weighted excess over each particle's
normal range — so the loop lives here once. The condition files only name
the condition and carry its clinical rationale.

Public classes:
    MatchedParticle — a particle that exceeded its normal range
    RuleResult      — output of one condition evaluation
    ConditionRules  — evaluator driven by a condition's config.yaml section
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from urolens_ai.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class MatchedParticle:
    """
    A particle that exceeded its normal range and contributed to a condition score.

    Attributes
    ----------
    name : str
        Internal particle key matching config.yaml and labels.txt.
    display_name : str
        Human-readable label for evidence attribution UI.
    detected_count : float
        Confirmed particle count from the MedTech classification; an average
        per field for multi-field specimens.
    normal_range_max : float
        Upper bound of normal range from config.yaml.
    weight : float
        Per-particle weight from config.yaml.
    contribution : float
        (detected_count - normal_range_max) * weight.
    """

    name: str
    display_name: str
    detected_count: float
    normal_range_max: float
    weight: float
    contribution: float


@dataclass
class RuleResult:
    """
    Output of a single condition rule evaluation.

    Attributes
    ----------
    condition : str
        Condition identifier — 'gout', 'glomerulonephritis', or 'nephrolithiasis'.
    weighted_score : float
        Sum of contributions across all matched particles.
    matched_particles : list[MatchedParticle]
        Particles that exceeded their normal range.
    """

    condition: str
    weighted_score: float
    matched_particles: list[MatchedParticle] = field(
        default_factory=lambda: []
    )


class ConditionRules:
    """
    Rule evaluator for one condition, driven by its config.yaml section.

    Subclasses set `condition` to the config key they evaluate.

    Parameters
    ----------
    config : dict
        The condition's section from config.yaml, containing particles,
        thresholds, and evidence_min_count.
    """

    condition: str = ""

    def __init__(self, config: dict[str, Any]) -> None:
        self.particles: dict[str, Any] = config["particles"]
        self.thresholds: dict[str, Any] = config["thresholds"]
        self.evidence_min_count: int = config["evidence_min_count"]

    def evaluate(self, classification: dict[str, float]) -> RuleResult:
        """
        Evaluate particle counts against this condition's rules.

        Parameters
        ----------
        classification : dict[str, float]
            Particle names mapped to confirmed counts (averages per field allowed).
            Missing keys are treated as count = 0.

        Returns
        -------
        RuleResult
            weighted_score = 0.0 and empty matched_particles when all
            counts are within normal range.
        """
        weighted_score: float = 0.0
        matched_particles: list[MatchedParticle] = []

        for particle_name, particle_config in self.particles.items():
            detected_count: float = classification.get(particle_name, 0)
            normal_max: float = particle_config["normal_range_max"]
            weight: float = particle_config["weight"]
            display_name: str = particle_config["display_name"]

            if detected_count > normal_max:
                excess = detected_count - normal_max
                contribution = excess * weight
                weighted_score += contribution
                matched_particles.append(
                    MatchedParticle(
                        name=particle_name,
                        display_name=display_name,
                        detected_count=detected_count,
                        normal_range_max=normal_max,
                        weight=weight,
                        contribution=contribution,
                    )
                )

        logger.debug(
            f"{self.condition}_rules_evaluated",
            extra={
                "weighted_score": weighted_score,
                "matched_count": len(matched_particles),
            },
        )

        return RuleResult(
            condition=self.condition,
            weighted_score=weighted_score,
            matched_particles=matched_particles,
        )
