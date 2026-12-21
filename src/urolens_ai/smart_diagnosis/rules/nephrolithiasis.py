"""
smart_diagnosis/rules/nephrolithiasis.py
-----------------------------------------
Nephrolithiasis condition rule evaluator.

Evaluates crystal and erythrocyte counts against clinically reviewed
thresholds from config.yaml.

Domain expert reviewed: Yes — Medical Technologist sign-off obtained.
Weights reduced and thresholds raised significantly per MedTech review —
Nephrolithiasis cannot be reliably diagnosed from urine sediment alone.
Imaging (ultrasound, CT) is required for definitive diagnosis.
This condition is retained as a supportive indicator only.
See docs/rule_engine_design.md Section 9.
"""

from __future__ import annotations

from urolens_ai.smart_diagnosis.rules.base import ConditionRules


class NephrolithiasisRules(ConditionRules):
    """
    Rule evaluator for Nephrolithiasis condition.

    Evaluates crystal and erythrocyte counts against significantly reduced
    weights and raised thresholds per Medical Technologist review.
    This condition is a supportive indicator only — definitive diagnosis
    requires imaging confirmation.

    Parameters
    ----------
    config : dict
        The 'nephrolithiasis' section from config.yaml.
    """

    condition = "nephrolithiasis"
