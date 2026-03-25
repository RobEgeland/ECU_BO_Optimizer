"""
Calibration parameter space definition and human-readable offset generation.

IMPORTANT: This module generates HUMAN-READABLE INSTRUCTIONS for applying
calibration offsets in TunerPro RT (free ECU editing software) using an XDF
definition file that maps the Bosch MEV17.2 binary. It does NOT modify
binary ROM files directly. That is Phase 2 scope.

Phase 1 workflow:
  1. BO system suggests RegionCalibration values (8 parameters, 2 per map)
  2. This module generates a markdown report explaining exactly what to change
  3. User opens TunerPro RT with the MEV17.2 XDF, locates named maps, applies offsets manually
  4. User saves modified .bin and flashes via Mini RGen2 Quickflash
  5. User drives test route, ingests CSV, reports back to BO

Region definitions for Bosch MEV17.2 maps (12x16 RPM x Load):
  - Cruise:    RPM <= 3500 AND Load <= 60%
  - High-load: RPM > 3500 OR Load > 60%

Bosch MEV17.2 map naming follows Bosch Funktionsrahmen convention.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Union

from .models import CalibrationOffset, RegionCalibration

logger = logging.getLogger(__name__)


# ---- Parameter bounds -------------------------------------------------------

# Legacy bounds (kept for backward compatibility)
PARAMETER_BOUNDS_LEGACY: Dict[str, Tuple[float, float]] = {
    "timing_offset_deg": (-3.0, 3.0),
    "fuel_scalar": (0.95, 1.05),
    "throttle_response_pct": (-10.0, 10.0),
    "boost_offset_psi": (-1.0, 0.0),
}

# Region-aware parameter bounds (8D)
PARAMETER_BOUNDS: Dict[str, Tuple[float, float]] = {
    "timing_cruise_deg": (-3.0, 3.0),
    "timing_highload_deg": (-1.0, 1.0),       # Tighter — safety at WOT
    "fuel_cruise_scalar": (0.95, 1.05),
    "fuel_highload_scalar": (0.98, 1.02),      # Tighter — avoid lean at high load
    "throttle_cruise_pct": (-10.0, 10.0),
    "throttle_highload_pct": (-5.0, 5.0),      # Tighter — less aggressive at WOT
    "boost_cruise_psi": (-1.0, 0.0),
    "boost_highload_psi": (-0.5, 0.0),         # Tighter — less boost reduction range
}

PARAMETER_DESCRIPTIONS: Dict[str, str] = {
    "timing_cruise_deg": (
        "Ignition timing offset for cruise region (RPM<=3500, Load<=60%). "
        "Applied to KFZWOP/KFZW cells in the low-RPM, low-load area. "
        "+3.0 = add 3 deg advance. Safe range for fuel economy gains."
    ),
    "timing_highload_deg": (
        "Ignition timing offset for high-load region (RPM>3500 OR Load>60%). "
        "Applied to KFZWOP/KFZW cells at high RPM or high load. "
        "TIGHTER BOUNDS: -1.0 to +1.0 deg. Knock risk increases with load."
    ),
    "fuel_cruise_scalar": (
        "Lambda target multiplier for cruise region. Applied to LAMFA cells "
        "in cruise area. 1.0 = stock AFR. 1.02 = 2% leaner."
    ),
    "fuel_highload_scalar": (
        "Lambda target multiplier for high-load region. TIGHTER BOUNDS: 0.98-1.02. "
        "Running lean under high load risks knock and elevated EGTs."
    ),
    "throttle_cruise_pct": (
        "Part-throttle load request scaling for cruise (KFMIRL). "
        "+10 = 10% more aggressive load request at part-throttle positions."
    ),
    "throttle_highload_pct": (
        "Throttle response scaling for high-load region (KFMIRL). "
        "TIGHTER BOUNDS: -5% to +5%. Large changes at WOT risk drivability issues."
    ),
    "boost_cruise_psi": (
        "Boost limit reduction for cruise RPM range (LDRXN). "
        "-1.0 PSI = reduce boost ceiling by 1 PSI. Economy mode only (<=0)."
    ),
    "boost_highload_psi": (
        "Boost limit reduction for high-RPM range (LDRXN). "
        "TIGHTER BOUNDS: -0.5 to 0.0 PSI. Minimal change at high RPM for safety."
    ),
}

# Typical MEV17.2 map axis breakpoints for region visualization
MEV17_RPM_AXIS = [800, 1200, 1600, 2000, 2800, 3500, 4000, 4500, 5000, 5500, 6000, 6500]
MEV17_LOAD_AXIS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

# Region boundary indices (0-based)
CRUISE_RPM_MAX_IDX = 5   # RPM <= 3500 -> rows 0-5
CRUISE_LOAD_MAX_IDX = 5  # Load <= 60% -> columns 0-5


class CalibrationSpace:
    """
    Defines and validates the 8-dimensional region-aware ECU calibration search space.

    Region definitions:
      - Cruise:    RPM <= 3500 AND Load <= 60%
      - High-load: RPM > 3500 OR Load > 60%

    Provides utilities for:
      - Bounds checking (with stricter high-load validation)
      - Forbidden combination detection
      - Human-readable descriptions
      - Ax-compatible parameter definitions
    """

    def __init__(self, bounds: Optional[Dict[str, Tuple[float, float]]] = None):
        self.bounds = bounds or PARAMETER_BOUNDS

    def get_bounds(self) -> Dict[str, Tuple[float, float]]:
        """Return {param_name: (min, max)} for all parameters."""
        return dict(self.bounds)

    def validate_calibration(self, cal: RegionCalibration) -> Tuple[bool, List[str]]:
        """
        Check that a RegionCalibration is within all parameter bounds.

        Returns:
            (is_valid, list_of_violation_messages)
        """
        violations = []

        params = cal.to_ax_parameters()
        for name, value in params.items():
            if name not in self.bounds:
                continue
            lo, hi = self.bounds[name]
            if value < lo - 1e-9:
                violations.append(
                    f"{name}={value:.4f} is below minimum {lo} (violation: {value - lo:.4f})"
                )
            elif value > hi + 1e-9:
                violations.append(
                    f"{name}={value:.4f} exceeds maximum {hi} (violation: {value - hi:.4f})"
                )

        # Forbidden combinations for high-load region
        if cal.timing_highload_deg > 0.5 and cal.fuel_highload_scalar > 1.01:
            violations.append(
                "Forbidden: timing_highload_deg > 0.5 AND fuel_highload_scalar > 1.01 "
                "(lean + advance at high load = knock risk)"
            )

        if cal.boost_highload_psi > -0.2 and cal.timing_highload_deg > 0.8:
            violations.append(
                "Forbidden: boost_highload_psi > -0.2 AND timing_highload_deg > 0.8 "
                "(high boost + advance at high load exceeds safe envelope)"
            )

        return len(violations) == 0, violations

    def validate_offset(self, offset: Union[CalibrationOffset, RegionCalibration]) -> Tuple[bool, List[str]]:
        """
        Validate either a legacy CalibrationOffset or a RegionCalibration.

        Dispatches to the appropriate validation method.
        """
        if isinstance(offset, RegionCalibration):
            return self.validate_calibration(offset)

        # Legacy CalibrationOffset validation
        violations = []
        params = offset.to_ax_parameters()
        legacy_bounds = PARAMETER_BOUNDS_LEGACY
        for name, value in params.items():
            if name not in legacy_bounds:
                continue
            lo, hi = legacy_bounds[name]
            if value < lo - 1e-9:
                violations.append(
                    f"{name}={value:.4f} is below minimum {lo} (violation: {value - lo:.4f})"
                )
            elif value > hi + 1e-9:
                violations.append(
                    f"{name}={value:.4f} exceeds maximum {hi} (violation: {value - hi:.4f})"
                )

        if offset.timing_offset_deg > 2.0 and offset.fuel_scalar > 1.02:
            violations.append(
                "Forbidden: timing_offset_deg > 2.0 AND fuel_scalar > 1.02 "
                "(aggressive advance + lean mixture risks knock under load)"
            )
        if offset.boost_offset_psi > -0.5 and offset.timing_offset_deg > 2.5:
            violations.append(
                "Forbidden: boost_offset_psi > -0.5 AND timing_offset_deg > 2.5 "
                "(high boost + aggressive advance exceeds safe envelope)"
            )

        return len(violations) == 0, violations

    def calibration_to_description(self, cal: RegionCalibration) -> str:
        """Return a one-line human-readable summary of a region calibration."""
        parts = []
        if abs(cal.timing_cruise_deg) >= 0.1 or abs(cal.timing_highload_deg) >= 0.1:
            parts.append(
                f"timing: cruise {cal.timing_cruise_deg:+.1f}°, "
                f"highload {cal.timing_highload_deg:+.1f}°"
            )
        if abs(cal.fuel_cruise_scalar - 1.0) >= 0.005 or abs(cal.fuel_highload_scalar - 1.0) >= 0.005:
            cruise_pct = (cal.fuel_cruise_scalar - 1.0) * 100
            highload_pct = (cal.fuel_highload_scalar - 1.0) * 100
            parts.append(f"fuel: cruise {cruise_pct:+.1f}%, highload {highload_pct:+.1f}%")
        if abs(cal.throttle_cruise_pct) >= 1.0 or abs(cal.throttle_highload_pct) >= 1.0:
            parts.append(
                f"throttle: cruise {cal.throttle_cruise_pct:+.0f}%, "
                f"highload {cal.throttle_highload_pct:+.0f}%"
            )
        if abs(cal.boost_cruise_psi) >= 0.1 or abs(cal.boost_highload_psi) >= 0.1:
            parts.append(
                f"boost: cruise {cal.boost_cruise_psi:+.1f}psi, "
                f"highload {cal.boost_highload_psi:+.1f}psi"
            )
        if not parts:
            return "OEM baseline (no changes)"
        return ", ".join(parts)

    def offset_to_description(self, offset: Union[CalibrationOffset, RegionCalibration]) -> str:
        """Return a one-line human-readable summary."""
        if isinstance(offset, RegionCalibration):
            return self.calibration_to_description(offset)
        # Legacy
        parts = []
        if abs(offset.timing_offset_deg) >= 0.1:
            direction = "advance" if offset.timing_offset_deg > 0 else "retard"
            parts.append(f"{abs(offset.timing_offset_deg):.1f} deg timing {direction}")
        if abs(offset.fuel_scalar - 1.0) >= 0.005:
            direction = "leaner" if offset.fuel_scalar > 1.0 else "richer"
            pct = abs(offset.fuel_scalar - 1.0) * 100
            parts.append(f"{pct:.1f}% {direction} AFR")
        if abs(offset.throttle_response_pct) >= 1.0:
            direction = "more" if offset.throttle_response_pct > 0 else "less"
            parts.append(f"{abs(offset.throttle_response_pct):.0f}% {direction} throttle response")
        if abs(offset.boost_offset_psi) >= 0.1:
            parts.append(f"{abs(offset.boost_offset_psi):.1f} PSI boost reduction")
        if not parts:
            return "OEM baseline (no changes)"
        return ", ".join(parts)

    def clamp_to_bounds(self, cal: RegionCalibration) -> RegionCalibration:
        """Return a new RegionCalibration with all values clamped to bounds."""
        def clamp(val, lo, hi):
            return max(lo, min(hi, val))

        return RegionCalibration(
            timing_cruise_deg=clamp(cal.timing_cruise_deg, *self.bounds["timing_cruise_deg"]),
            timing_highload_deg=clamp(cal.timing_highload_deg, *self.bounds["timing_highload_deg"]),
            fuel_cruise_scalar=clamp(cal.fuel_cruise_scalar, *self.bounds["fuel_cruise_scalar"]),
            fuel_highload_scalar=clamp(cal.fuel_highload_scalar, *self.bounds["fuel_highload_scalar"]),
            throttle_cruise_pct=clamp(cal.throttle_cruise_pct, *self.bounds["throttle_cruise_pct"]),
            throttle_highload_pct=clamp(cal.throttle_highload_pct, *self.bounds["throttle_highload_pct"]),
            boost_cruise_psi=clamp(cal.boost_cruise_psi, *self.bounds["boost_cruise_psi"]),
            boost_highload_psi=clamp(cal.boost_highload_psi, *self.bounds["boost_highload_psi"]),
            label=cal.label,
        )


# ---- ASCII grid helpers ---------------------------------------------------

def _format_cell(value: float, is_additive: bool) -> str:
    """Format a cell value for the ASCII grid."""
    if is_additive:
        return f"[{value:+.1f}]"
    else:
        return f"[{value:.3f}]"


def _generate_region_grid(
    cruise_value: float,
    highload_value: float,
    is_additive: bool = True,
    label: str = "",
) -> List[str]:
    """
    Generate an ASCII grid showing which cells belong to cruise vs high-load regions.

    Args:
        cruise_value: The offset/scalar applied to cruise cells.
        highload_value: The offset/scalar applied to high-load cells.
        is_additive: True for additive offsets (timing, throttle, boost), False for multiplicative (fuel).
        label: Unit label (e.g., "deg" or "x").
    """
    lines = []

    cruise_cell = _format_cell(cruise_value, is_additive)
    highload_cell = _format_cell(highload_value, is_additive)
    no_change = "  ---  "

    # Determine column widths
    cell_width = max(len(cruise_cell), len(highload_cell), len(no_change))
    cruise_cell = cruise_cell.center(cell_width)
    highload_cell = highload_cell.center(cell_width)
    no_change = no_change.center(cell_width)

    # Header row (Load axis)
    header_parts = ["          Load ->"]
    for i, load in enumerate(MEV17_LOAD_AXIS):
        if i == CRUISE_LOAD_MAX_IDX + 1:
            header_parts.append("|")
        header_parts.append(f"{load:>3d}%".center(cell_width))
    lines.append(" ".join(header_parts))

    # Separator
    lines.append(f"RPM v          " + "-" * ((cell_width + 1) * len(MEV17_LOAD_AXIS) + 3))

    # Data rows
    for r, rpm in enumerate(MEV17_RPM_AXIS):
        is_cruise_rpm = (r <= CRUISE_RPM_MAX_IDX)

        # Add horizontal divider between cruise and high-load RPM rows
        if r == CRUISE_RPM_MAX_IDX + 1:
            divider_width = (cell_width + 1) * len(MEV17_LOAD_AXIS) + 3
            lines.append(f"  -------------|" + "-" * divider_width)

        row_parts = [f"  {rpm:>5d}       "]
        for c, load in enumerate(MEV17_LOAD_AXIS):
            is_cruise_load = (c <= CRUISE_LOAD_MAX_IDX)

            if c == CRUISE_LOAD_MAX_IDX + 1:
                row_parts.append("|")

            if is_cruise_rpm and is_cruise_load:
                row_parts.append(cruise_cell)
            elif not is_cruise_rpm or not is_cruise_load:
                row_parts.append(highload_cell)
            else:
                row_parts.append(no_change)

        lines.append(" ".join(row_parts))

    return lines


# ---- Calibration report generation -----------------------------------------

def generate_calibration_report(
    cal: Union[RegionCalibration, CalibrationOffset],
    run_number: Optional[int] = None,
    phase: Optional[str] = None,
) -> str:
    """
    Generate a detailed markdown report for manual TunerPro RT application.

    Supports both RegionCalibration (8D, region-aware) and legacy
    CalibrationOffset (4D, global). If given a CalibrationOffset, converts
    it to RegionCalibration first.

    Args:
        cal:         RegionCalibration or legacy CalibrationOffset.
        run_number:  Optional run/trial number for labeling.
        phase:       Experiment phase label (A1, B1, etc.)

    Returns:
        Markdown string suitable for printing or saving to file.
    """
    # Convert legacy to region format if needed
    if isinstance(cal, CalibrationOffset):
        cal = RegionCalibration.from_dict(cal.to_dict())

    space = CalibrationSpace()
    is_valid, violations = space.validate_calibration(cal)

    label = cal.label or (f"Trial {run_number}" if run_number is not None else "Unnamed Trial")
    phase_str = f" -- Phase {phase}" if phase else ""

    lines = [
        f"# ECU Calibration Instructions: {label}{phase_str}",
        "",
        "> **SAFETY NOTICE**: Apply these changes ONLY in TunerPro RT on the stock ROM .bin file.",
        "> Flash with Mini RGen2 Quickflash. Keep the OEM ROM backed up.",
        "> If any safety check fails during the test run, flash back to OEM immediately.",
        "> **Region-aware calibration**: Different offsets for cruise vs. high-load regions.",
        "",
    ]

    if not is_valid:
        lines += [
            "## VALIDATION WARNINGS",
            "",
        ]
        for v in violations:
            lines.append(f"- {v}")
        lines.append("")

    # Summary table (8 parameters)
    lines += [
        "## Summary",
        "",
        f"**Description**: {space.calibration_to_description(cal)}",
        "",
        "| Parameter | Region | Offset | Bounds |",
        "|-----------|--------|--------|--------|",
        f"| Timing (KFZWOP/KFZW) | Cruise | {cal.timing_cruise_deg:+.2f} deg | [-3.0, +3.0] |",
        f"| Timing (KFZWOP/KFZW) | High-load | {cal.timing_highload_deg:+.2f} deg | [-1.0, +1.0] |",
        f"| Fuel scalar (LAMFA) | Cruise | {cal.fuel_cruise_scalar:.4f}x | [0.95, 1.05] |",
        f"| Fuel scalar (LAMFA) | High-load | {cal.fuel_highload_scalar:.4f}x | [0.98, 1.02] |",
        f"| Throttle (KFMIRL) | Cruise | {cal.throttle_cruise_pct:+.1f}% | [-10, +10] |",
        f"| Throttle (KFMIRL) | High-load | {cal.throttle_highload_pct:+.1f}% | [-5, +5] |",
        f"| Boost limit (LDRXN) | Cruise | {cal.boost_cruise_psi:+.2f} PSI | [-1.0, 0.0] |",
        f"| Boost limit (LDRXN) | High-load | {cal.boost_highload_psi:+.2f} PSI | [-0.5, 0.0] |",
        "",
        "**Region definitions (MEV17.2 12x16 map layout)**:",
        "- **Cruise**: RPM <= 3500 AND Load <= 60% (rows 1-6, columns 1-6)",
        "- **High-load**: RPM > 3500 OR Load > 60% (all other cells)",
        "",
        "---",
        "",
        "## Detailed Map Changes",
        "",
    ]

    # ---- 1. Timing ----
    lines += _generate_timing_section(cal)

    # ---- 2. Fuel scalar ----
    lines += _generate_fuel_section(cal)

    # ---- 3. Throttle response ----
    lines += _generate_throttle_section(cal)

    # ---- 4. Boost ----
    lines += _generate_boost_section(cal)

    # Pre/Post flash checklists
    lines += [
        "",
        "---",
        "",
        "## Pre-Flash Checklist",
        "",
        "- [ ] OEM ROM backup saved to external drive",
        "- [ ] TunerPro RT map changes verified visually (no outlier cells -- use 3D graph view)",
        "- [ ] No KFZWOP cells exceed 35 deg BTDC",
        "- [ ] No LAMFA cells below 0.85 at any operating point",
        "- [ ] Region boundaries verified: cruise cells != high-load cells",
        "- [ ] Modified .bin saved from TunerPro RT (File -> Save As to avoid overwriting OEM)",
        "- [ ] RGen2 Quickflash connected, ignition on (KOEO)",
        "- [ ] Flash successful, no error codes",
        "",
        "## Post-Flash Checks",
        "",
        "- [ ] Cold start OK (no rough idle, no CEL)",
        "- [ ] Short fuel trims at idle: within +/-5%",
        "- [ ] No immediate knock events",
        "- [ ] Test route started with data logger running",
        "",
        "---",
        "",
        f"*Generated by ECU BO Optimizer v0.2.0 (region-aware) -- {label}{phase_str}*",
    ]

    return "\n".join(lines)


def _generate_timing_section(cal: RegionCalibration) -> List[str]:
    """Generate the timing map section of the calibration report."""
    lines = [
        "### 1. Ignition Timing -- KFZWOP / KFZW",
        "",
    ]

    # Cruise region
    lines += [
        "#### Cruise Region (RPM <= 3500, Load <= 60%)",
        f"**Offset**: {cal.timing_cruise_deg:+.2f} deg",
        "",
    ]
    if abs(cal.timing_cruise_deg) < 0.1:
        lines.append("**Action**: No change needed (offset ~= 0). Leave cruise cells at OEM values.")
    else:
        direction = "ADD" if cal.timing_cruise_deg > 0 else "SUBTRACT"
        magnitude = abs(cal.timing_cruise_deg)
        lines += [
            f"**Action**: {direction} {magnitude:.2f} deg to KFZWOP/KFZW cells in the cruise region.",
            "",
            "TunerPro RT steps:",
            "1. Open KFZWOP in the parameter tree",
            "2. Select cells in rows where RPM <= 3500 AND columns where Load <= 60%",
            "   (Typically: rows 1-6, columns 1-6 -- verify against your XDF axis values)",
            f"3. Right-click -> 'Add to selection' -> enter `{cal.timing_cruise_deg:+.2f}`",
            "4. Verify no cells exceed 35 deg BTDC",
        ]

    lines.append("")

    # High-load region
    lines += [
        "#### High-Load Region (RPM > 3500 OR Load > 60%)",
        f"**Offset**: {cal.timing_highload_deg:+.2f} deg",
        "",
    ]
    if abs(cal.timing_highload_deg) < 0.1:
        lines.append("**Action**: No change needed (offset ~= 0). Leave high-load cells at OEM values.")
    else:
        direction = "ADD" if cal.timing_highload_deg > 0 else "SUBTRACT"
        magnitude = abs(cal.timing_highload_deg)
        lines += [
            f"**Action**: {direction} {magnitude:.2f} deg to KFZWOP/KFZW cells in the high-load region.",
            "",
            "TunerPro RT steps:",
            "1. Open KFZWOP in the parameter tree",
            "2. Select cells in rows where RPM > 3500 AND/OR columns where Load > 60%",
            "   (Typically: rows 7-12, and/or columns 7-10 -- verify against your XDF axis values)",
            f"3. Right-click -> 'Add to selection' -> enter `{cal.timing_highload_deg:+.2f}`",
            "4. Verify no cells exceed 35 deg BTDC (especially critical at high load!)",
        ]

    lines.append("")

    # ASCII grid
    lines += [
        "Cell selection guide (12x10 typical MEV17.2 layout):",
        "```",
    ]
    lines += _generate_region_grid(
        cal.timing_cruise_deg, cal.timing_highload_deg,
        is_additive=True, label="deg"
    )
    lines += ["```", ""]

    lines += [
        "6. Repeat for KFZW (and KFZW2 if present) using the same region offsets",
        "",
    ]

    return lines


def _generate_fuel_section(cal: RegionCalibration) -> List[str]:
    """Generate the fuel/lambda map section of the calibration report."""
    lines = [
        "### 2. Lambda Target -- LAMFA",
        "",
    ]

    # Cruise region
    lines += [
        "#### Cruise Region (RPM <= 3500, Load <= 60%)",
        f"**Scalar**: {cal.fuel_cruise_scalar:.4f}x",
        "",
    ]
    if abs(cal.fuel_cruise_scalar - 1.0) < 0.005:
        lines.append("**Action**: No change needed (scalar ~= 1.0). Leave cruise cells at OEM values.")
    else:
        fuel_pct = (cal.fuel_cruise_scalar - 1.0) * 100
        direction = "LEANER" if cal.fuel_cruise_scalar > 1.0 else "RICHER"
        lines += [
            f"**Action**: MULTIPLY LAMFA cruise cells by {cal.fuel_cruise_scalar:.4f} ({fuel_pct:+.1f}% {direction} than OEM).",
            "",
            "TunerPro RT steps:",
            "1. In the parameter tree, navigate to `LAMFA` (requested lambda target, RPM x Load)",
            "2. Select cells in the cruise region (rows 1-6, columns 1-6)",
            f"3. Right-click -> 'Multiply selection' -> enter `{cal.fuel_cruise_scalar:.4f}`",
            "4. Verify lambda values remain in range [0.85, 1.05]",
        ]

    lines.append("")

    # High-load region
    lines += [
        "#### High-Load Region (RPM > 3500 OR Load > 60%)",
        f"**Scalar**: {cal.fuel_highload_scalar:.4f}x",
        "",
    ]
    if abs(cal.fuel_highload_scalar - 1.0) < 0.005:
        lines.append("**Action**: No change needed (scalar ~= 1.0). Leave high-load cells at OEM values.")
    else:
        fuel_pct = (cal.fuel_highload_scalar - 1.0) * 100
        direction = "LEANER" if cal.fuel_highload_scalar > 1.0 else "RICHER"
        lines += [
            f"**Action**: MULTIPLY LAMFA high-load cells by {cal.fuel_highload_scalar:.4f} ({fuel_pct:+.1f}% {direction} than OEM).",
            "**CAUTION**: Tight bounds (0.98-1.02) -- running lean at high load risks knock.",
            "",
            "TunerPro RT steps:",
            "1. In the parameter tree, navigate to `LAMFA`",
            "2. Select cells in the high-load region (rows 7-12, and/or columns 7-10)",
            f"3. Right-click -> 'Multiply selection' -> enter `{cal.fuel_highload_scalar:.4f}`",
            "4. Verify WOT lambda stays at 0.85-0.90 (OEM rich for safety)",
        ]

    lines.append("")

    # ASCII grid (fuel is multiplicative)
    lines += [
        "Cell selection guide:",
        "```",
    ]
    lines += _generate_region_grid(
        cal.fuel_cruise_scalar, cal.fuel_highload_scalar,
        is_additive=False, label="x"
    )
    lines += ["```", ""]

    return lines


def _generate_throttle_section(cal: RegionCalibration) -> List[str]:
    """Generate the throttle response map section of the calibration report."""
    lines = [
        "### 3. Part-Throttle Load Request -- KFMIRL",
        "",
    ]

    # Cruise region
    lines += [
        "#### Cruise Region (RPM <= 3500, Load <= 60%)",
        f"**Offset**: {cal.throttle_cruise_pct:+.1f}%",
        "",
    ]
    if abs(cal.throttle_cruise_pct) < 1.0:
        lines.append("**Action**: No change needed (offset < 1%). Leave cruise cells at OEM values.")
    else:
        pct_scalar = 1.0 + cal.throttle_cruise_pct / 100.0
        lines += [
            f"**Action**: MULTIPLY KFMIRL cruise cells by {pct_scalar:.3f}.",
            "",
            "TunerPro RT steps:",
            "1. Navigate to `KFMIRL` (engine load desired, torque% -> load%)",
            "2. Select cells in the cruise region (rows 1-6, columns 1-6)",
            f"3. Right-click -> 'Multiply selection' -> enter `{pct_scalar:.3f}`",
        ]

    lines.append("")

    # High-load region
    lines += [
        "#### High-Load Region (RPM > 3500 OR Load > 60%)",
        f"**Offset**: {cal.throttle_highload_pct:+.1f}%",
        "",
    ]
    if abs(cal.throttle_highload_pct) < 1.0:
        lines.append("**Action**: No change needed (offset < 1%). Leave high-load cells at OEM values.")
    else:
        pct_scalar = 1.0 + cal.throttle_highload_pct / 100.0
        lines += [
            f"**Action**: MULTIPLY KFMIRL high-load cells by {pct_scalar:.3f}.",
            "**CAUTION**: Tight bounds (-5% to +5%) at high load to avoid drivability issues.",
            "",
            "TunerPro RT steps:",
            "1. Navigate to `KFMIRL`",
            "2. Select cells in the high-load region (rows 7-12, and/or columns 7-10)",
            f"3. Right-click -> 'Multiply selection' -> enter `{pct_scalar:.3f}`",
            "4. Smooth transitions at region boundaries",
        ]

    lines.append("")

    # ASCII grid
    lines += [
        "Cell selection guide:",
        "```",
    ]
    lines += _generate_region_grid(
        cal.throttle_cruise_pct, cal.throttle_highload_pct,
        is_additive=True, label="%"
    )
    lines += ["```", ""]

    return lines


def _generate_boost_section(cal: RegionCalibration) -> List[str]:
    """Generate the boost limit map section of the calibration report."""
    lines = [
        "### 4. Maximum Boost Limit -- LDRXN",
        "",
    ]

    # Cruise region
    lines += [
        "#### Cruise Region (RPM <= 3500)",
        f"**Offset**: {cal.boost_cruise_psi:+.2f} PSI",
        "",
    ]
    if abs(cal.boost_cruise_psi) < 0.1:
        lines.append("**Action**: No change needed (offset ~= 0). Leave cruise cells at OEM values.")
    else:
        psi_reduction = abs(cal.boost_cruise_psi)
        kpa_reduction = psi_reduction * 6.895
        lines += [
            f"**Action**: REDUCE LDRXN cruise cells by {psi_reduction:.2f} PSI ({kpa_reduction:.1f} kPa).",
            "",
            "TunerPro RT steps:",
            "1. Navigate to `LDRXN` (maximum boost/load limit vs RPM)",
            "2. Select cells in the cruise RPM range (RPM <= 3500)",
            f"3. Right-click -> 'Add to selection' -> enter `-{kpa_reduction:.1f}` (if stored in kPa)",
        ]

    lines.append("")

    # High-load region
    lines += [
        "#### High-Load Region (RPM > 3500)",
        f"**Offset**: {cal.boost_highload_psi:+.2f} PSI",
        "",
    ]
    if abs(cal.boost_highload_psi) < 0.1:
        lines.append("**Action**: No change needed (offset ~= 0). Leave high-RPM cells at OEM values.")
    else:
        psi_reduction = abs(cal.boost_highload_psi)
        kpa_reduction = psi_reduction * 6.895
        lines += [
            f"**Action**: REDUCE LDRXN high-RPM cells by {psi_reduction:.2f} PSI ({kpa_reduction:.1f} kPa).",
            "**CAUTION**: Tight bounds (-0.5 to 0.0) -- minimal change at high RPM for safety.",
            "",
            "TunerPro RT steps:",
            "1. Navigate to `LDRXN`",
            "2. Select cells in the high-RPM range (RPM > 3500)",
            f"3. Right-click -> 'Add to selection' -> enter `-{kpa_reduction:.1f}` (if stored in kPa)",
        ]

    lines.append("")

    # ASCII grid
    lines += [
        "Cell selection guide:",
        "```",
    ]
    lines += _generate_region_grid(
        cal.boost_cruise_psi, cal.boost_highload_psi,
        is_additive=True, label="psi"
    )
    lines += ["```", ""]

    return lines


def generate_rollback_instructions() -> str:
    """Generate instructions for flashing back to OEM calibration."""
    return """# ECU Rollback to OEM -- Instructions

## When to rollback immediately:
- Coolant temperature exceeds 225 deg F for more than 30 seconds
- More than 2 timing-drop knock events in a single run
- Long fuel trims exceed +/-12%
- Any CEL (check engine light) that was not pre-existing
- Any drivability issue (misfire, rough idle, loss of power)
- Run fails safety checks in BO system

## Steps:
1. Safely pull over and stop the vehicle
2. Connect RGen2 Quickflash to OBD port
3. Flash OEM_backup.bin (keep this file labeled and accessible!)
4. Verify flash successful (green LED, no errors)
5. Start engine, confirm idle is smooth
6. Clear any fault codes with OBD scanner
7. Document the issue in the experiment log

## OEM backup file location:
Keep OEM_backup.bin in TWO places:
  - Laptop local storage: ~/Documents/MiniJCW_OEM_ROM/
  - USB drive in the glove box

*Do not delete the OEM backup until the experiment is complete.*
"""
