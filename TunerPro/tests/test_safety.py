"""
Tests for src/safety.py

Tests cover:
  - Pre-flash parameter validation (both legacy CalibrationOffset and RegionCalibration)
  - Post-run safety validation (hard limits, soft limits)
  - Rollback trigger detection
  - Safety report generation
  - Region-aware forbidden combinations
"""

import pytest
from datetime import datetime, timezone

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import CalibrationOffset, RegionCalibration, RunResult
from src.safety import SafetyValidator


# ---- Fixtures -----------------------------------------------------------

def make_safe_result(**overrides) -> RunResult:
    """Build a RunResult that passes all safety checks."""
    defaults = dict(
        run_id="test_001",
        phase="A1",
        timestamp=datetime.now(tz=timezone.utc),
        route_avg_mpg=28.5,
        avg_engine_load=60.0,
        avg_timing_advance=27.0,
        avg_stft=2.0,
        avg_ltft=9.0,
        max_coolant_temp_f=196.0,
        max_catalyst_temp_f=1200.0,
        knock_proxy_count=0,
        avg_lambda=1.00,
        duration_s=900.0,
        distance_miles=25.0,
    )
    defaults.update(overrides)
    return RunResult(**defaults)


# ---- Pre-flash validation tests (legacy CalibrationOffset) ---------------

class TestPreFlashValidationLegacy:

    def setup_method(self):
        self.validator = SafetyValidator()

    def test_oem_baseline_passes(self):
        cal = CalibrationOffset.oem_baseline()
        ok, violations = self.validator.validate_pre_flash(cal)
        assert ok
        assert len(violations) == 0

    def test_max_timing_advance_passes(self):
        cal = CalibrationOffset(timing_offset_deg=3.0, boost_offset_psi=-1.0)
        ok, violations = self.validator.validate_pre_flash(cal)
        assert ok

    def test_max_timing_with_no_boost_reduction_forbidden(self):
        cal = CalibrationOffset(timing_offset_deg=3.0, boost_offset_psi=0.0)
        ok, violations = self.validator.validate_pre_flash(cal)
        assert not ok

    def test_timing_exceeds_max_fails(self):
        cal = CalibrationOffset(timing_offset_deg=4.0)
        ok, violations = self.validator.validate_pre_flash(cal)
        assert not ok
        assert any("timing_offset_deg" in v for v in violations)

    def test_positive_boost_forbidden(self):
        cal = CalibrationOffset(boost_offset_psi=0.5)
        ok, violations = self.validator.validate_pre_flash(cal)
        assert not ok
        assert any("boost_offset_psi" in v for v in violations)

    def test_forbidden_combination_timing_fuel(self):
        cal = CalibrationOffset(timing_offset_deg=2.5, fuel_scalar=1.03)
        ok, violations = self.validator.validate_pre_flash(cal)
        assert not ok
        assert any("FORBIDDEN" in v for v in violations)


# ---- Pre-flash validation tests (RegionCalibration) ---------------------

class TestPreFlashValidationRegion:

    def setup_method(self):
        self.validator = SafetyValidator()

    def test_oem_region_baseline_passes(self):
        cal = RegionCalibration.oem_baseline()
        ok, violations = self.validator.validate_pre_flash(cal)
        assert ok
        assert len(violations) == 0

    def test_cruise_at_max_bounds_passes(self):
        cal = RegionCalibration(
            timing_cruise_deg=3.0,
            fuel_cruise_scalar=1.05,
            throttle_cruise_pct=10.0,
            boost_cruise_psi=-1.0,
        )
        ok, violations = self.validator.validate_pre_flash(cal)
        assert ok

    def test_highload_timing_exceeds_bound_fails(self):
        cal = RegionCalibration(timing_highload_deg=1.5)  # > 1.0 max
        ok, violations = self.validator.validate_pre_flash(cal)
        assert not ok
        assert any("timing_highload_deg" in v for v in violations)

    def test_highload_fuel_exceeds_bound_fails(self):
        cal = RegionCalibration(fuel_highload_scalar=1.05)  # > 1.02 max
        ok, violations = self.validator.validate_pre_flash(cal)
        assert not ok
        assert any("fuel_highload_scalar" in v for v in violations)

    def test_highload_throttle_exceeds_bound_fails(self):
        cal = RegionCalibration(throttle_highload_pct=7.0)  # > 5.0 max
        ok, violations = self.validator.validate_pre_flash(cal)
        assert not ok
        assert any("throttle_highload_pct" in v for v in violations)

    def test_highload_boost_exceeds_bound_fails(self):
        cal = RegionCalibration(boost_highload_psi=-0.6)  # < -0.5 min
        ok, violations = self.validator.validate_pre_flash(cal)
        assert not ok
        assert any("boost_highload_psi" in v for v in violations)

    def test_forbidden_combo_highload_timing_fuel(self):
        """timing_highload_deg > 0.5 AND fuel_highload_scalar > 1.01 = forbidden."""
        cal = RegionCalibration(timing_highload_deg=0.8, fuel_highload_scalar=1.015)
        ok, violations = self.validator.validate_pre_flash(cal)
        assert not ok
        assert any("FORBIDDEN" in v for v in violations)

    def test_forbidden_combo_highload_boost_timing(self):
        """boost_highload_psi > -0.2 AND timing_highload_deg > 0.8 = forbidden."""
        cal = RegionCalibration(boost_highload_psi=-0.1, timing_highload_deg=0.9)
        ok, violations = self.validator.validate_pre_flash(cal)
        assert not ok
        assert any("FORBIDDEN" in v for v in violations)

    def test_borderline_forbidden_combo_ok(self):
        """Just under forbidden threshold should pass."""
        cal = RegionCalibration(timing_highload_deg=0.4, fuel_highload_scalar=1.005)
        ok, violations = self.validator.validate_pre_flash(cal)
        assert ok

    def test_positive_boost_cruise_forbidden(self):
        cal = RegionCalibration(boost_cruise_psi=0.5)
        ok, violations = self.validator.validate_pre_flash(cal)
        assert not ok

    def test_positive_boost_highload_forbidden(self):
        cal = RegionCalibration(boost_highload_psi=0.1)
        ok, violations = self.validator.validate_pre_flash(cal)
        assert not ok

    def test_cruise_aggressive_with_highload_conservative_passes(self):
        """Cruise can be aggressive if high-load stays conservative."""
        cal = RegionCalibration(
            timing_cruise_deg=2.5,
            timing_highload_deg=0.3,
            fuel_cruise_scalar=1.04,
            fuel_highload_scalar=1.00,
        )
        ok, violations = self.validator.validate_pre_flash(cal)
        assert ok


# ---- Post-run validation tests ------------------------------------------

class TestPostRunValidation:

    def setup_method(self):
        self.validator = SafetyValidator()

    def test_safe_run_passes(self):
        result = make_safe_result()
        ok, messages = self.validator.validate_post_run(result)
        assert ok
        assert not any(m.startswith("HARD") for m in messages)

    def test_coolant_over_hard_limit_fails(self):
        result = make_safe_result(max_coolant_temp_f=235.0)
        ok, messages = self.validator.validate_post_run(result)
        assert not ok
        assert any("coolant" in m.lower() for m in messages)

    def test_coolant_in_warning_zone(self):
        result = make_safe_result(max_coolant_temp_f=222.0)
        ok, messages = self.validator.validate_post_run(result)
        assert ok
        assert any("WARN" in m and "coolant" in m.lower() for m in messages)

    def test_coolant_below_warning_clean(self):
        result = make_safe_result(max_coolant_temp_f=200.0)
        ok, messages = self.validator.validate_post_run(result)
        assert ok
        assert not any("coolant" in m.lower() for m in messages)

    def test_catalyst_over_limit_fails(self):
        result = make_safe_result(max_catalyst_temp_f=1750.0)
        ok, messages = self.validator.validate_post_run(result)
        assert not ok
        assert any("catalyst" in m.lower() for m in messages)

    def test_knock_event_fails(self):
        result = make_safe_result(knock_proxy_count=1)
        ok, messages = self.validator.validate_post_run(result)
        assert not ok
        assert any("knock" in m.lower() for m in messages)

    def test_zero_knock_passes(self):
        result = make_safe_result(knock_proxy_count=0)
        ok, _ = self.validator.validate_post_run(result)
        assert ok

    def test_ltft_above_hard_limit_fails(self):
        result = make_safe_result(avg_ltft=16.0)
        ok, messages = self.validator.validate_post_run(result)
        assert not ok

    def test_ltft_negative_above_limit_fails(self):
        result = make_safe_result(avg_ltft=-16.0)
        ok, messages = self.validator.validate_post_run(result)
        assert not ok

    def test_ltft_in_warning_zone(self):
        result = make_safe_result(avg_ltft=11.0)
        ok, messages = self.validator.validate_post_run(result)
        assert ok
        assert any("LTFT" in m or "ltft" in m.lower() for m in messages)

    def test_lambda_too_lean_fails(self):
        result = make_safe_result(avg_lambda=1.08)
        ok, messages = self.validator.validate_post_run(result)
        assert not ok

    def test_lambda_too_rich_fails(self):
        result = make_safe_result(avg_lambda=0.90)
        ok, messages = self.validator.validate_post_run(result)
        assert not ok

    def test_lambda_stoich_passes(self):
        result = make_safe_result(avg_lambda=1.00)
        ok, _ = self.validator.validate_post_run(result)
        assert ok

    def test_multiple_violations_all_reported(self):
        result = make_safe_result(
            max_coolant_temp_f=240.0,
            knock_proxy_count=3,
            avg_ltft=20.0,
        )
        ok, messages = self.validator.validate_post_run(result)
        assert not ok
        hard_messages = [m for m in messages if m.startswith("HARD")]
        assert len(hard_messages) >= 3


# ---- Rollback tests -------------------------------------------------------

class TestRollbackCheck:

    def setup_method(self):
        self.validator = SafetyValidator()

    def test_no_rollback_for_safe_run(self):
        result = make_safe_result()
        needed, reason = self.validator.check_rollback_needed(result)
        assert not needed

    def test_rollback_on_high_coolant(self):
        result = make_safe_result(max_coolant_temp_f=226.0)
        needed, reason = self.validator.check_rollback_needed(result)
        assert needed
        assert "coolant" in reason.lower()

    def test_rollback_on_excessive_knock(self):
        result = make_safe_result(knock_proxy_count=3)
        needed, reason = self.validator.check_rollback_needed(result)
        assert needed
        assert "knock" in reason.lower()

    def test_rollback_on_high_ltft(self):
        result = make_safe_result(avg_ltft=13.0)
        needed, reason = self.validator.check_rollback_needed(result)
        assert needed
        assert "ltft" in reason.lower()

    def test_no_rollback_at_rollback_threshold_minus_epsilon(self):
        result = make_safe_result(max_coolant_temp_f=224.0)
        needed, _ = self.validator.check_rollback_needed(result)
        assert not needed


# ---- Safety report generation -------------------------------------------

class TestSafetyReport:

    def setup_method(self):
        self.validator = SafetyValidator()

    def test_report_is_string(self):
        result = make_safe_result()
        report = self.validator.generate_safety_report(result)
        assert isinstance(report, str)
        assert len(report) > 100

    def test_report_contains_run_id(self):
        result = make_safe_result(run_id="my_run_42")
        report = self.validator.generate_safety_report(result)
        assert "my_run_42" in report

    def test_report_contains_status(self):
        result = make_safe_result()
        report = self.validator.generate_safety_report(result)
        assert "SAFE" in report

    def test_failed_report_contains_violation(self):
        result = make_safe_result(knock_proxy_count=2)
        report = self.validator.generate_safety_report(result)
        assert "knock" in report.lower() or "HARD" in report


# ---- apply_validation_to_result ----------------------------------------

class TestApplyValidation:

    def test_updates_safety_passed_flag(self):
        validator = SafetyValidator()
        result = make_safe_result()
        result.safety_passed = True

        result.knock_proxy_count = 1
        updated = validator.apply_validation_to_result(result)
        assert not updated.safety_passed

    def test_violations_list_populated(self):
        validator = SafetyValidator()
        result = make_safe_result(max_coolant_temp_f=240.0, knock_proxy_count=2)
        updated = validator.apply_validation_to_result(result)
        assert len(updated.safety_violations) >= 2
