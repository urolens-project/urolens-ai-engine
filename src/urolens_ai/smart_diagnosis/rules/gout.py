"""
smart_diagnosis/rules/gout.py
------------------------------
Gout condition rule evaluator.

Evaluates particle counts against clinically reviewed thresholds from
config.yaml and returns a RuleResult containing the weighted score and
matched particles for scoring and evidence attribution.

Domain expert reviewed: Yes — Medical Technologist sign-off obtained.
See docs/rule_engine_design.md Section 9.
"""

from __future__ import annotations

from urolens_ai.smart_diagnosis.rules.base import (
    ConditionRules,
    MatchedParticle,
    RuleResult,
)

# MatchedParticle and RuleResult moved to base.py; re-exported for existing imports.
__all__ = ["GoutRules", "MatchedParticle", "RuleResult"]


class GoutRules(ConditionRules):
    """
    Rule evaluator for Gout condition.

    Evaluates crystal counts against clinically reviewed thresholds.
    Elevated crystal counts indicate hyperuricemia and potential gout risk.

    Parameters
    ----------
    config : dict
        The 'gout' section from config.yaml, containing particles,
        thresholds, and evidence_min_count.
    """

    condition = "gout"
