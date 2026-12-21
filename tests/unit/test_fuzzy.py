"""
tests/unit/test_fuzzy.py
-------------------------
Unit tests for smart_diagnosis/fuzzy.py and the fuzzy engine path of
run_rule_engine().
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from urolens_ai.schemas.smart_diagnosis import ProbabilityLevel
from urolens_ai.smart_diagnosis import rule_engine
from urolens_ai.smart_diagnosis.fuzzy import condition_degree, membership
from urolens_ai.smart_diagnosis.rule_engine import run_rule_engine
from urolens_ai.utils.exceptions import RuleEngineError

_SHIPPED_CONFIG = Path(rule_engine.__file__).resolve().parent / "config.yaml"


def _use_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, engine: str) -> None:
    """Point the rule engine at a copy of the shipped config with `engine` set."""
    config: dict[str, Any] = yaml.safe_load(_SHIPPED_CONFIG.read_text(encoding="utf-8"))
    config["engine"] = engine
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(rule_engine, "_CONFIG_PATH", str(path))


@pytest.fixture
def fuzzy_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _use_engine(monkeypatch, tmp_path, "fuzzy")


@pytest.fixture
def crisp_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _use_engine(monkeypatch, tmp_path, "crisp")


class TestMembership:

    @pytest.mark.parametrize("count", [0, 3, 5])
    def test_at_or_below_start_is_zero(self, count: float) -> None:
        assert membership(count, start=5, full=55) == 0.0

    @pytest.mark.parametrize("count", [55, 80, 1000])
    def test_at_or_above_full_is_one(self, count: float) -> None:
        assert membership(count, start=5, full=55) == 1.0

    def test_linear_between_start_and_full(self) -> None:
        assert membership(30, start=5, full=55) == pytest.approx(0.5)

    def test_accepts_decimal_averages(self) -> None:
        assert membership(5.5, start=5, full=55) == pytest.approx(0.01)


_TWO_RULES: dict[str, Any] = {
    "memberships": {
        "a": {"start": 0, "full": 10},
        "b": {"start": 0, "full": 10},
    },
    "rules": [["a"], ["a", "b"]],
}


class TestConditionDegree:

    def test_and_rule_needs_every_particle(self) -> None:
        assert condition_degree({"b": 10}, _TWO_RULES) == 0.0

    def test_and_rule_takes_the_smaller_degree(self) -> None:
        # rule [a] = 0.2, rule [a, b] = min(0.2, 0.9) = 0.2
        assert condition_degree({"a": 2, "b": 9}, _TWO_RULES) == pytest.approx(0.4)

    def test_sum_is_bounded_at_one(self) -> None:
        assert condition_degree({"a": 8, "b": 8}, _TWO_RULES) == 1.0

    def test_missing_particles_count_as_zero(self) -> None:
        assert condition_degree({}, _TWO_RULES) == 0.0


@pytest.mark.usefixtures("fuzzy_engine")
class TestFuzzyEngine:

    def test_erythrocytes_alone_are_low(self) -> None:
        result = run_rule_engine({"erythrocytes": 359})
        assert result.glomerulonephritis.level == ProbabilityLevel.LOW
        assert result.nephrolithiasis.level == ProbabilityLevel.LOW
        assert result.glomerulonephritis.degree == 0.0
        assert result.nephrolithiasis.degree == 0.0

    def test_erythrocytes_still_listed_as_evidence(self) -> None:
        result = run_rule_engine({"erythrocytes": 359})
        names = [e.particle_name for e in result.glomerulonephritis.evidence]
        assert names == ["erythrocytes"]

    def test_casts_alone_can_reach_high(self) -> None:
        result = run_rule_engine({"urinary_casts": 90})
        assert result.glomerulonephritis.level == ProbabilityLevel.HIGH

    def test_erythrocytes_raise_degree_alongside_casts(self) -> None:
        casts_only = run_rule_engine({"urinary_casts": 10})
        with_rbc = run_rule_engine({"urinary_casts": 10, "erythrocytes": 30})
        assert with_rbc.glomerulonephritis.degree is not None
        assert casts_only.glomerulonephritis.degree is not None
        assert with_rbc.glomerulonephritis.degree > casts_only.glomerulonephritis.degree
        assert with_rbc.glomerulonephritis.level == ProbabilityLevel.MODERATE

    def test_normal_specimen_has_no_indicators(self) -> None:
        result = run_rule_engine({"crystals": 2, "erythrocytes": 1})
        assert result.no_significant_indicators is True

    def test_weighted_score_still_reported(self) -> None:
        result = run_rule_engine({"crystals": 15})
        assert result.gout.weighted_score == pytest.approx(10.0)


class TestFuzzyMatchesCrispInsideRange:
    """Breakpoints derive from the crisp thresholds, so single-marker levels agree."""

    @pytest.mark.parametrize("crystals", [0, 6, 7, 8, 20, 54, 55, 80])
    def test_gout_levels_match(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, crystals: float
    ) -> None:
        _use_engine(monkeypatch, tmp_path, "crisp")
        crisp = run_rule_engine({"crystals": crystals}).gout.level
        _use_engine(monkeypatch, tmp_path, "fuzzy")
        fuzzy = run_rule_engine({"crystals": crystals}).gout.level
        assert fuzzy == crisp

    @pytest.mark.parametrize("casts", [0, 5, 20, 60, 100])
    def test_gn_casts_only_levels_match(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, casts: float
    ) -> None:
        _use_engine(monkeypatch, tmp_path, "crisp")
        crisp = run_rule_engine({"urinary_casts": casts}).glomerulonephritis.level
        _use_engine(monkeypatch, tmp_path, "fuzzy")
        fuzzy = run_rule_engine({"urinary_casts": casts}).glomerulonephritis.level
        assert fuzzy == crisp


class TestEngineSwitch:

    @pytest.mark.usefixtures("crisp_engine")
    def test_crisp_engine_leaves_degree_unset(self) -> None:
        assert run_rule_engine({"crystals": 15}).gout.degree is None

    def test_shipped_config_defaults_to_fuzzy(self) -> None:
        config = yaml.safe_load(_SHIPPED_CONFIG.read_text(encoding="utf-8"))
        assert config["engine"] == "fuzzy"

    def test_unknown_engine_raises_config_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _use_engine(monkeypatch, tmp_path, "neural")
        with pytest.raises(RuleEngineError) as exc_info:
            run_rule_engine({"crystals": 5})
        assert exc_info.value.code == "CONFIG_ERROR"
