"""
smart_diagnosis/rules/glomerulonephritis.py
--------------------------------------------
Glomerulonephritis condition rule evaluator.

Evaluates urinary cast and erythrocyte counts against clinically reviewed
thresholds from config.yaml.

Domain expert reviewed: Yes — Medical Technologist sign-off obtained.
Weights reduced and thresholds raised per MedTech review — GN cannot be
reliably diagnosed from urine sediment alone. This condition is retained
as a supportive indicator only.
See docs/rule_engine_design.md Section 9.
"""

from __future__ import annotations

from urolens_ai.smart_diagnosis.rules.base import ConditionRules


class GlomerulonephritisRules(ConditionRules):
    """
    Rule evaluator for Glomerulonephritis condition.

    Evaluates urinary cast and erythrocyte counts against reduced weights
    and raised thresholds per Medical Technologist review. This condition
    is a supportive indicator only — definitive diagnosis requires additional
    clinical tests (biopsy, serology).

    Parameters
    ----------
    config : dict
        The 'glomerulonephritis' section from config.yaml.
    """

    condition = "glomerulonephritis"
