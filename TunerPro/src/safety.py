"""
Safety validation for ECU calibration experiments.

Two validation layers:
  1. Pre-flash: check proposed CalibrationOffset against hard limits before
     it is applied to the ECU binary
  2. Post-run: check RunResult metrics against safety thresholds after a
     test run is completed

Any hard-limit violation halts the experiment. Soft-limit violations generate
warnings but allow the run to proceed (with flags in the report).

Safety limits are loaded from config/safety_limits.yaml.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from .models import CalibrationOffset, RegionCalibration, RunResult

logger = logging.getLogger(__name__)

# Default safety limits (mirrors config/safety_limits.yaml)
# These are used if the YAML file is not found.
DEFAULT_HARD_LIMITS: Dict = {
    "coolant_temp_f_max": 230,
    "catalyst_temp_f_max": 1600,
    "knock_proxy_max_per_run": 0,
    "long_fuel_trim_pct_abs_max": 15,
    "lambda_min": 0.95,
    "lambda_max": 1.05,
    "timing_advance_max_deg": 35,
    "boost_psi_max": 18.0,
}

DEFAULT_SOFT_LIMITS: Dict = {
    "coolant_temp_f_warn": 220,
    "catalyst_temp_f_warn": 1400,
    "long_fuel_trim_pct_abs_warn": 10,
    "knock_proxy_warn": 0,
    "lambda_lean_warn": 1.02,
}

DEFAULT_ROLLBACK_LIMITS: Dict = {
    "coolant_temp_f": 225,
    "coolant_temp_duration_s": 30,
    "timing_drop_threshold_deg": 3,
    "timing_drops_max": 2,
    "fuel_trim_abs_max": 12,
    "drivability_score_min": 3,
    "consecutive_fails": 2,
}

DEFAULT_PARAMETER_BOUNDS: Dict = {
    "timing_cruise_deg": {"min": -3.0, "max": 3.0},
    "timing_highload_deg": {"min": -1.0, "max": 1.0},
    "fuel_cruise_scalar": {"min": 0.95, "max": 1.05},
    "fuel_highload_scalar": {"min": 0.98, "max": 1.02},
    "throttle_cruise_pct": {"min": -10.0, "max": 10.0},
    "throttle_highload_pct": {"min": -5.0, "max": 5.0},
    "boost_cruise_psi": {"min": -1.0, "max": 0.0},
    "boost_highload_psi": {"min": -0.5, "max": 0.0},
}


def load_safety_limits(config_path: Optional[str] = None) -> Dict:
    """
    Load safety limits from YAML file.

    Falls back to hardcoded defaults if file not found.

    Args:
        config_path: Path to safety_limits.yaml. If None, searches default locations.

    Returns:
        Dict with keys: hard_limits, soft_limits, rollback, parameter_bounds
    """
    search_paths = []
    if config_path:
        search_paths.append(Path(config_path))
    # Auto-search relative to this module
    module_dir = Path(__file__).parent.parent
    search_paths += [
        module_dir / "config" / "safety_limits.yaml",
        Path("config") / "safety_limits.yaml",
        Path("safety_limits.yaml"),
    ]

    for path in search_paths:
        if path.exists():
            try:
                with open(path) as f:
                    data = yaml.safe_load(f)
                logger.info(f"Loaded safety limits from {path}")
                return data
            except Exception as e:
                logger.warning(f"Could not parse {path}: {e}")

    logger.warning("Safety limits YAML not found — using hardcoded defaults.")
    return {
        "hard_limits": DEFAULT_HARD_LIMITS,
        "soft_limits": DEFAULT_SOFT_LIMITS,
        "rollback": DEFAULT_ROLLBACK_LIMITS,
        "parameter_bounds": DEFAULT_PARAMETER_BOUNDS,
    }


class SafetyValidator:
    """
    Validates calibrations and run results against safety thresholds.

    Usage:
        validator = SafetyValidator()
        ok, violations = validator.validate_pre_flash(calibration)
        if not ok:
            print("Cannot flash:", violations)

        result = ingest_file("run.csv")
        ok, warnings = validator.validate_post_run(result)
        rollback_needed, reason = validator.check_rollback_needed(result)
    """

    def __init__(self, config_path: Optional[str] = None):
        self._limits = load_safety_limits(config_path)
        self._hard = self._limits.get("hard_limits", DEFAULT_HARD_LIMITS)
        self._soft = self._limits.get("soft_limits", DEFAULT_SOFT_LIMITS)
        self._rollback = self._limits.get("rollback", DEFAULT_ROLLBACK_LIMITS)
        self._bounds = self._limits.get("parameter_bounds", DEFAULT_PARAMETER_BOUNDS)

    # ---- Pre-flash validation -----------------------------------------------

    def validate_pre_flash(
        self, offset
    ) -> Tuple[bool, List[str]]:
        """
        Check a proposed calibration before flashing to ECU.

        Supports both RegionCalibration (8D) and legacy CalibrationOffset (4D).

        Validates:
          1. All parameters within allowed bounds
          2. No forbidden parameter combinations
          3. High-load region has stricter validation

        Args:
            offset: Proposed RegionCalibration or CalibrationOffset.

        Returns:
            (is_safe, list_of_violation_messages)
        """
        if isinstance(offset, RegionCalibration):
            return self._validate_pre_flash_region(offset)
        return self._validate_pre_flash_legacy(offset)

    def _validate_pre_flash_region(
        self, cal: RegionCalibration
    ) -> Tuple[bool, List[str]]:
        """Validate a region-aware calibration (8D)."""
        violations: List[str] = []

        # Check parameter bounds
        params = cal.to_ax_parameters()
        for name, value in params.items():
            if name in self._bounds:
                lo = self._bounds[name]["min"]
                hi = self._bounds[name]["max"]
                if value < lo - 1e-9:
                    violations.append(
                        f"PARAM_VIOLATION: {name}={value:.4f} below minimum {lo}"
                    )
                elif value > hi + 1e-9:
                    violations.append(
                        f"PARAM_VIOLATION: {name}={value:.4f} exceeds maximum {hi}"
                    )

        # High-load forbidden combinations
        if cal.timing_highload_deg > 0.5 and cal.fuel_highload_scalar > 1.01:
            violations.append(
                "FORBIDDEN_COMBO: timing_highload_deg > 0.5 AND fuel_highload_scalar > 1.01 "
                "(lean + advance at high load = knock risk)"
            )

        if cal.boost_highload_psi > -0.2 and cal.timing_highload_deg > 0.8:
            violations.append(
                "FORBIDDEN_COMBO: boost_highload_psi > -0.2 AND timing_highload_deg > 0.8 "
                "(high boost + advance at high load)"
            )

        # Boost must be <= 0 (economy mode only)
        if cal.boost_cruise_psi > 0.0:
            violations.append(
                f"PARAM_VIOLATION: boost_cruise_psi={cal.boost_cruise_psi:.2f} > 0.0 "
                "(must be <= 0, economy-mode only)"
            )
        if cal.boost_highload_psi > 0.0:
            violations.append(
                f"PARAM_VIOLATION: boost_highload_psi={cal.boost_highload_psi:.2f} > 0.0 "
                "(must be <= 0, economy-mode only)"
            )

        is_safe = len(violations) == 0
        if not is_safe:
            logger.warning(f"Pre-flash validation FAILED: {violations}")
        else:
            logger.info("Pre-flash validation passed.")
        return is_safe, violations

    def _validate_pre_flash_legacy(
        self, offset: CalibrationOffset
    ) -> Tuple[bool, List[str]]:
        """Validate a legacy 4D calibration offset."""
        violations: List[str] = []

        # Legacy bounds check — use the legacy subset of bounds if available
        legacy_bounds = {
            "timing_offset_deg": {"min": -3.0, "max": 3.0},
            "fuel_scalar": {"min": 0.95, "max": 1.05},
            "throttle_response_pct": {"min": -10.0, "max": 10.0},
            "boost_offset_psi": {"min": -1.0, "max": 0.0},
        }
        params = offset.to_ax_parameters()
        for name, value in params.items():
            if name in legacy_bounds:
                lo = legacy_bounds[name]["min"]
                hi = legacy_bounds[name]["max"]
                if value < lo - 1e-9:
                    violations.append(
                        f"PARAM_VIOLATION: {name}={value:.4f} below minimum {lo}"
                    )
                elif value > hi + 1e-9:
                    violations.append(
                        f"PARAM_VIOLATION: {name}={value:.4f} exceeds maximum {hi}"
                    )

        # Forbidden combinations
        if offset.timing_offset_deg > 2.0 and offset.fuel_scalar > 1.02:
            violations.append(
                "FORBIDDEN_COMBO: timing_offset_deg > 2.0 AND fuel_scalar > 1.02 "
                "(advanced timing + lean = knock risk)"
            )

        if offset.boost_offset_psi > -0.5 and offset.timing_offset_deg > 2.5:
            violations.append(
                "FORBIDDEN_COMBO: boost_offset_psi > -0.5 AND timing_offset_deg > 2.5 "
                "(high boost + aggressive timing)"
            )

        # boost_offset_psi must be <= 0 (economy mode only)
        if offset.boost_offset_psi > 0.0:
            violations.append(
                f"PARAM_VIOLATION: boost_offset_psi={offset.boost_offset_psi:.2f} > 0.0 "
                "(must be <= 0, economy-mode only)"
            )

        is_safe = len(violations) == 0
        if not is_safe:
            logger.warning(f"Pre-flash validation FAILED: {violations}")
        else:
            logger.info("Pre-flash validation passed.")
        return is_safe, violations

    # ---- Post-run validation -----------------------------------------------

    def validate_post_run(
        self, result: RunResult
    ) -> Tuple[bool, List[str]]:
        """
        Check a completed run against safety thresholds.

        Hard violations → run marked as failed, do not report to optimizer.
        Soft violations → warnings recorded in run notes.

        Args:
            result: RunResult from data_ingestion.

        Returns:
            (is_safe, list_of_all_messages_including_warnings)
        """
        hard_violations: List[str] = []
        warnings: List[str] = []

        hard = self._hard
        soft = self._soft

        # ---- Coolant temp ----
        if result.max_coolant_temp_f > hard["coolant_temp_f_max"]:
            hard_violations.append(
                f"HARD: max_coolant_temp_f={result.max_coolant_temp_f:.1f}°F "
                f"> limit {hard['coolant_temp_f_max']}°F"
            )
        elif result.max_coolant_temp_f > soft.get("coolant_temp_f_warn", 220):
            warnings.append(
                f"WARN: max_coolant_temp_f={result.max_coolant_temp_f:.1f}°F "
                f"> warning threshold {soft['coolant_temp_f_warn']}°F"
            )

        # ---- Catalyst temp ----
        if result.max_catalyst_temp_f > hard["catalyst_temp_f_max"]:
            hard_violations.append(
                f"HARD: max_catalyst_temp_f={result.max_catalyst_temp_f:.1f}°F "
                f"> limit {hard['catalyst_temp_f_max']}°F"
            )
        elif result.max_catalyst_temp_f > soft.get("catalyst_temp_f_warn", 1400):
            warnings.append(
                f"WARN: max_catalyst_temp_f={result.max_catalyst_temp_f:.1f}°F "
                f"> warning threshold {soft['catalyst_temp_f_warn']}°F"
            )

        # ---- Knock proxy ----
        if result.knock_proxy_count > hard["knock_proxy_max_per_run"]:
            hard_violations.append(
                f"HARD: knock_proxy_count={result.knock_proxy_count} "
                f"> limit {hard['knock_proxy_max_per_run']} (zero tolerance)"
            )

        # ---- Long fuel trim ----
        ltft_abs = abs(result.avg_ltft)
        if ltft_abs > hard["long_fuel_trim_pct_abs_max"]:
            hard_violations.append(
                f"HARD: |avg_ltft|={ltft_abs:.1f}% "
                f"> limit {hard['long_fuel_trim_pct_abs_max']}%"
            )
        elif ltft_abs > soft.get("long_fuel_trim_pct_abs_warn", 10):
            warnings.append(
                f"WARN: |avg_ltft|={ltft_abs:.1f}% "
                f"> warning threshold {soft['long_fuel_trim_pct_abs_warn']}%"
            )

        # ---- Lambda ----
        if result.avg_lambda < hard["lambda_min"]:
            hard_violations.append(
                f"HARD: avg_lambda={result.avg_lambda:.4f} < minimum {hard['lambda_min']}"
            )
        if result.avg_lambda > hard.get("lambda_max", 1.05):
            hard_violations.append(
                f"HARD: avg_lambda={result.avg_lambda:.4f} > maximum {hard.get('lambda_max', 1.05)}"
            )
        elif result.avg_lambda > soft.get("lambda_lean_warn", 1.02):
            warnings.append(
                f"WARN: avg_lambda={result.avg_lambda:.4f} > lean warning {soft['lambda_lean_warn']}"
            )

        all_messages = hard_violations + warnings
        is_safe = len(hard_violations) == 0

        if not is_safe:
            logger.warning(
                f"Run {result.run_id} FAILED safety check: {hard_violations}"
            )
        elif warnings:
            logger.warning(f"Run {result.run_id} passed with warnings: {warnings}")
        else:
            logger.info(f"Run {result.run_id} passed all safety checks.")

        return is_safe, all_messages

    # ---- Rollback check -----------------------------------------------------

    def check_rollback_needed(
        self, result: RunResult
    ) -> Tuple[bool, str]:
        """
        Determine if OEM ROM rollback is required based on run result.

        Rollback criteria are more conservative than hard limits — they trigger
        when conditions suggest sustained or systematic safety risks, not just
        a single extreme value.

        Args:
            result: RunResult from a completed run.

        Returns:
            (rollback_needed, reason_string)
        """
        rb = self._rollback

        # Coolant temp rollback
        if result.max_coolant_temp_f >= rb.get("coolant_temp_f", 225):
            return True, (
                f"ROLLBACK: max_coolant_temp_f={result.max_coolant_temp_f:.1f}°F "
                f">= rollback threshold {rb['coolant_temp_f']}°F"
            )

        # Knock events rollback
        if result.knock_proxy_count > rb.get("timing_drops_max", 2):
            return True, (
                f"ROLLBACK: knock_proxy_count={result.knock_proxy_count} "
                f"> rollback limit {rb['timing_drops_max']}"
            )

        # Fuel trim rollback
        ltft_abs = abs(result.avg_ltft)
        if ltft_abs > rb.get("fuel_trim_abs_max", 12):
            return True, (
                f"ROLLBACK: |avg_ltft|={ltft_abs:.1f}% "
                f"> rollback threshold {rb['fuel_trim_abs_max']}%"
            )

        return False, "No rollback required."

    # ---- Report generation --------------------------------------------------

    def generate_safety_report(self, result: RunResult) -> str:
        """
        Generate a markdown safety summary for a run result.

        Includes traffic-light status for each metric.
        """
        is_safe, messages = self.validate_post_run(result)
        rollback_needed, rollback_reason = self.check_rollback_needed(result)

        hard = self._hard
        soft = self._soft

        def status_icon(value, warn_threshold, hard_threshold, reverse=False):
            """Return 🟢/🟡/🔴 based on thresholds."""
            if reverse:
                # Lower is worse (e.g., lambda)
                if value < hard_threshold:
                    return "🔴"
                if value < warn_threshold:
                    return "🟡"
                return "🟢"
            else:
                if value > hard_threshold:
                    return "🔴"
                if value > warn_threshold:
                    return "🟡"
                return "🟢"

        lines = [
            f"# Safety Report — Run {result.run_id} (Phase {result.phase})",
            "",
            f"**Overall Status**: {'✅ SAFE' if is_safe else '❌ SAFETY VIOLATION'}",
            f"**Rollback Required**: {'⚠️ YES — ' + rollback_reason if rollback_needed else 'No'}",
            "",
            "## Metric Status",
            "",
            "| Metric | Value | Warning | Hard Limit | Status |",
            "|--------|-------|---------|------------|--------|",
        ]

        # Coolant temp
        icon = status_icon(
            result.max_coolant_temp_f,
            soft.get("coolant_temp_f_warn", 220),
            hard["coolant_temp_f_max"],
        )
        lines.append(
            f"| Max Coolant Temp | {result.max_coolant_temp_f:.1f}°F "
            f"| {soft.get('coolant_temp_f_warn', 220)}°F "
            f"| {hard['coolant_temp_f_max']}°F | {icon} |"
        )

        # Catalyst temp
        icon = status_icon(
            result.max_catalyst_temp_f,
            soft.get("catalyst_temp_f_warn", 1400),
            hard["catalyst_temp_f_max"],
        )
        lines.append(
            f"| Max Catalyst Temp | {result.max_catalyst_temp_f:.1f}°F "
            f"| {soft.get('catalyst_temp_f_warn', 1400)}°F "
            f"| {hard['catalyst_temp_f_max']}°F | {icon} |"
        )

        # Knock proxy
        knock_icon = "🟢" if result.knock_proxy_count == 0 else "🔴"
        lines.append(
            f"| Knock Proxy Count | {result.knock_proxy_count} "
            f"| 0 | 0 | {knock_icon} |"
        )

        # LTFT
        ltft_abs = abs(result.avg_ltft)
        icon = status_icon(
            ltft_abs,
            soft.get("long_fuel_trim_pct_abs_warn", 10),
            hard["long_fuel_trim_pct_abs_max"],
        )
        lines.append(
            f"| |Avg LTFT| | {ltft_abs:.1f}% "
            f"| {soft.get('long_fuel_trim_pct_abs_warn', 10)}% "
            f"| {hard['long_fuel_trim_pct_abs_max']}% | {icon} |"
        )

        # Lambda
        lambda_icon = "🟢"
        if result.avg_lambda < hard["lambda_min"] or result.avg_lambda > hard.get("lambda_max", 1.05):
            lambda_icon = "🔴"
        elif result.avg_lambda > soft.get("lambda_lean_warn", 1.02):
            lambda_icon = "🟡"
        lines.append(
            f"| Avg Lambda | {result.avg_lambda:.4f} "
            f"| {soft.get('lambda_lean_warn', 1.02)} "
            f"| [{hard['lambda_min']}, {hard.get('lambda_max', 1.05)}] | {lambda_icon} |"
        )

        lines += [""]

        if messages:
            lines += ["## Messages", ""]
            for msg in messages:
                prefix = "❌" if msg.startswith("HARD") else "⚠️"
                lines.append(f"- {prefix} {msg}")
            lines.append("")

        lines += [
            "## Run Statistics",
            "",
            f"- **Route MPG**: {result.route_avg_mpg:.2f}",
            f"- **Distance**: {result.distance_miles:.2f} miles",
            f"- **Duration**: {result.duration_s:.0f} seconds",
            f"- **Avg Load**: {result.avg_engine_load:.1f}%",
            f"- **Avg Timing Advance**: {result.avg_timing_advance:.1f}°",
            f"- **Avg STFT**: {result.avg_stft:.1f}%",
            f"- **Avg LTFT**: {result.avg_ltft:.1f}%",
            "",
        ]

        return "\n".join(lines)

    def apply_validation_to_result(self, result: RunResult) -> RunResult:
        """
        Run post-run validation and update result.safety_passed / safety_violations in-place.

        Returns the modified RunResult for convenience.
        """
        is_safe, messages = self.validate_post_run(result)
        result.safety_passed = is_safe
        result.safety_violations = [m for m in messages if m.startswith("HARD")]
        return result
