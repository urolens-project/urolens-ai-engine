"""
smart_diagnosis/rule_engine.py
--------------------------------
Rule engine orchestrator for the Smart Diagnosis pipeline.

Loads config.yaml, initialises all three condition rule evaluators,
applies them to the particle classification, and produces a complete
SmartDiagnosisOutput with probability levels and evidence attribution.

Public functions:
    run_rule_engine(classification) -> SmartDiagnosisOutput
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from urolens_ai.schemas.smart_diagnosis import (
    ConditionScore,
    ProbabilityLevel,
    SmartDiagnosisOutput,
)
from urolens_ai.smart_diagnosis.evidence import build_attribution
from urolens_ai.smart_diagnosis.fuzzy import condition_degree
from urolens_ai.smart_diagnosis.rules.base import ConditionRules
from urolens_ai.smart_diagnosis.rules.glomerulonephritis import GlomerulonephritisRules
from urolens_ai.smart_diagnosis.rules.gout import GoutRules
from urolens_ai.smart_diagnosis.rules.nephrolithiasis import NephrolithiasisRules
from urolens_ai.smart_diagnosis.scoring import cap_without_marker, compute_level
from urolens_ai.utils.exceptions import RuleEngineError
from urolens_ai.utils.logging import get_logger

logger = get_logger(__name__)

_CONFIG_PATH: str = os.environ.get(
    "RULE_ENGINE_CONFIG_PATH",
    str(Path(__file__).resolve().parent / "config.yaml"),
)

# Scoring engines selectable with config.yaml `engine`.
_ENGINES: tuple[str, ...] = ("crisp", "fuzzy")

# One evaluator per condition, in output order.
_RULES: tuple[type[ConditionRules], ...] = (
    GoutRules,
    GlomerulonephritisRules,
    NephrolithiasisRules,
)


def _load_config() -> dict[str, Any]:
    """
    Load and parse config.yaml.

    Raises
    ------
    RuleEngineError
        code="CONFIG_ERROR" if the file is missing or malformed.
    """
    path = Path(_CONFIG_PATH)
    if not path.exists():
        raise RuleEngineError(
            code="CONFIG_ERROR",
            message=f"Rule engine config not found at '{_CONFIG_PATH}'.",
        )
    try:
        with open(path, "r") as f:
            config: dict[str, Any] = yaml.safe_load(f)
        return config
    except yaml.YAMLError as exc:
        raise RuleEngineError(
            code="CONFIG_ERROR",
            message=f"Failed to parse config.yaml: {exc}",
        ) from exc


def run_rule_engine(
    classification: dict[str, float],
) -> SmartDiagnosisOutput:
    """
    Apply all three condition rules to a particle classification.

    Parameters
    ----------
    classification : dict[str, float]
        Particle names mapped to confirmed counts (averages per field allowed).
        Missing keys are treated as 0. Unknown keys are ignored.

    Returns
    -------
    SmartDiagnosisOutput
        Probability levels and evidence for all three conditions.
        no_significant_indicators=True when all levels are LOW
        and all evidence lists are empty.

    Raises
    ------
    RuleEngineError
        code="CONFIG_ERROR" — config.yaml missing or malformed.
        code="RULE_EVALUATION_FAILED" — unexpected error during evaluation.
    """
    try:
        config = _load_config()
        conditions: dict[str, Any] = config["conditions"]
        display_names: dict[str, str] = config.get("display_names", {})
        engine: str = config.get("engine", "crisp")
        if engine not in _ENGINES:
            raise RuleEngineError(
                code="CONFIG_ERROR",
                message=f"Unknown engine '{engine}' in config.yaml; expected one of {_ENGINES}.",
            )

        scores: dict[str, ConditionScore] = {}
        for rules_class in _RULES:
            condition_config: dict[str, Any] = conditions[rules_class.condition]
            result = rules_class(config=condition_config).evaluate(classification)

            degree: float | None = None
            if engine == "fuzzy":
                fuzzy_config: dict[str, Any] = condition_config["fuzzy"]
                fuzzy_degree = condition_degree(classification, fuzzy_config)
                degree = fuzzy_degree
                level = compute_level(
                    fuzzy_degree,
                    fuzzy_config["thresholds"]["low_max_degree"],
                    fuzzy_config["thresholds"]["high_min_degree"],
                )
            else:
                level = compute_level(
                    result.weighted_score,
                    condition_config["thresholds"]["low_max_score"],
                    condition_config["thresholds"]["high_min_score"],
                )
                # HIGH requires each condition's primary marker, not erythrocytes alone
                level = cap_without_marker(
                    level,
                    {p.name for p in result.matched_particles},
                    condition_config.get("high_requires"),
                )

            scores[rules_class.condition] = ConditionScore(
                condition=rules_class.condition,
                level=level,
                weighted_score=result.weighted_score,
                degree=degree,
                evidence=build_attribution(
                    result.matched_particles,
                    condition_config["evidence_min_count"],
                    display_names,
                ),
            )

        no_significant_indicators = all(
            score.level == ProbabilityLevel.LOW and len(score.evidence) == 0
            for score in scores.values()
        )

        logger.info(
            "smart_diagnosis_completed",
            extra={
                "engine": engine,
                **{name: score.level.value for name, score in scores.items()},
                "no_significant_indicators": no_significant_indicators,
            },
        )

        return SmartDiagnosisOutput(
            gout=scores["gout"],
            glomerulonephritis=scores["glomerulonephritis"],
            nephrolithiasis=scores["nephrolithiasis"],
            no_significant_indicators=no_significant_indicators,
            engine_version=os.environ.get("MODEL_VERSION", "unknown"),
        )

    except RuleEngineError:
        raise
    except Exception as exc:
        logger.error(
            "smart_diagnosis_failed",
            extra={"error_code": "RULE_EVALUATION_FAILED", "detail": str(exc)},
        )
        raise RuleEngineError(
            code="RULE_EVALUATION_FAILED",
            message=f"Unexpected error during rule evaluation: {exc}",
        ) from exc