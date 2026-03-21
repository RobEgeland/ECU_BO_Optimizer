"""
Calibration parameter space definition and human-readable offset generation.

IMPORTANT: This module generates HUMAN-READABLE INSTRUCTIONS for applying
calibration offsets in TunerPro RT (free ECU editing software) using an XDF
definition file that maps the Bosch MEV17.2 binary. It does NOT modify
binary ROM files directly. That is Phase 2 scope.

Phase 1 workflow:
  1. BO system suggests CalibrationOffset values
  2. This module generates a markdown report explaining exactly what to change
  3. User opens TunerPro RT with the MEV17.2 XDF, locates named maps, applies offsets manually
  4. User saves modified .bin and flashes via Mini RGen2 Quickflash
  5. User drives test route, ingests CSV, reports back to BO

Bosch MEV17.2 map naming follows Bosch Funktionsrahmen convention.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

from .models import CalibrationOffset

logger = logging.getLogger(__name__)


# ---- Parameter bounds -------------------------------------------------------

PARAMETER_BOUNDS: Dict[str, Tuple[float, float]] = {
    "timing_offset_deg": (-3.0, 3.0),
    "fuel_scalar": (0.95, 1.05),
    "throttle_response_pct": (-10.0, 10.0),
    "boost_offset_psi": (-1.0, 0.0),
}

PARAMETER_DESCRIPTIONS: Dict[str, str] = {
    "timing_offset_deg": (
        "Global ignition timing offset (degrees BTDC). "
        "Applied uniformly across KFZWOP and KFZW base maps. "
        "+3.0 = add 3° advance to every cell. -3.0 = retard 3°."
    ),
    "fuel_scalar": (
        "Lambda target multiplier. Applied to LAMFA map values. "
        "1.0 = stock AFR. 1.02 = 2% leaner. 0.98 = 2% richer."
    ),
    "throttle_response_pct": (
        "Part-throttle load request scaling (KFMIRL map). "
        "+10 = 10% more aggressive torque request at the same pedal position."
    ),
    "boost_offset_psi": (
        "Maximum boost limit reduction (LDRXN map). "
        "-1.0 PSI = reduce maximum boost ceiling by 1 PSI. Must be ≤ 0 (economy mode)."
    ),
}


class CalibrationSpace:
    """
    Defines and validates the 4-dimensional ECU calibration search space.

    Provides utilities for:
      - Bounds checking
      - Human-readable descriptions
      - Ax-compatible parameter definitions
    """

    def __init__(self, bounds: Optional[Dict[str, Tuple[float, float]]] = None):
        self.bounds = bounds or PARAMETER_BOUNDS

    def get_bounds(self) -> Dict[str, Tuple[float, float]]:
        """Return {param_name: (min, max)} for all parameters."""
        return dict(self.bounds)

    def validate_offset(self, offset: CalibrationOffset) -> Tuple[bool, List[str]]:
        """
        Check that a CalibrationOffset is within all parameter bounds.

        Returns:
            (is_valid, list_of_violation_messages)
        """
        violations = []

        params = offset.to_ax_parameters()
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

        # Forbidden combinations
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

    def offset_to_description(self, offset: CalibrationOffset) -> str:
        """Return a one-line human-readable summary of an offset."""
        parts = []
        if abs(offset.timing_offset_deg) >= 0.1:
            direction = "advance" if offset.timing_offset_deg > 0 else "retard"
            parts.append(f"{abs(offset.timing_offset_deg):.1f}° timing {direction}")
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

    def clamp_to_bounds(self, offset: CalibrationOffset) -> CalibrationOffset:
        """Return a new CalibrationOffset with all values clamped to bounds."""
        def clamp(val, lo, hi):
            return max(lo, min(hi, val))

        return CalibrationOffset(
            timing_offset_deg=clamp(offset.timing_offset_deg, *self.bounds["timing_offset_deg"]),
            fuel_scalar=clamp(offset.fuel_scalar, *self.bounds["fuel_scalar"]),
            throttle_response_pct=clamp(offset.throttle_response_pct, *self.bounds["throttle_response_pct"]),
            boost_offset_psi=clamp(offset.boost_offset_psi, *self.bounds["boost_offset_psi"]),
            label=offset.label,
        )


# ---- Calibration report generation -----------------------------------------

def generate_calibration_report(
    offset: CalibrationOffset,
    run_number: Optional[int] = None,
    phase: Optional[str] = None,
) -> str:
    """
    Generate a detailed markdown report for manual TunerPro RT application.

    This report tells the tuner EXACTLY which ECU maps to modify and by
    how much, based on the BO-suggested offset values.

    IMPORTANT: Phase 1 relies on MANUAL application of these offsets in TunerPro RT.
    Do not modify ROM binaries programmatically without extensive additional
    validation (Phase 2).

    Args:
        offset:      The CalibrationOffset to describe.
        run_number:  Optional run/trial number for labeling.
        phase:       Experiment phase label (A1, B1, etc.)

    Returns:
        Markdown string suitable for printing or saving to file.
    """
    space = CalibrationSpace()
    is_valid, violations = space.validate_offset(offset)

    label = offset.label or (f"Trial {run_number}" if run_number is not None else "Unnamed Trial")
    phase_str = f" — Phase {phase}" if phase else ""

    lines = [
        f"# ECU Calibration Instructions: {label}{phase_str}",
        "",
        "> **SAFETY NOTICE**: Apply these changes ONLY in TunerPro RT on the stock ROM .bin file.",
        "> Flash with Mini RGen2 Quickflash. Keep the OEM ROM backed up.",
        "> If any safety check fails during the test run, flash back to OEM immediately.",
        "",
    ]

    if not is_valid:
        lines += [
            "## ⚠️ VALIDATION WARNINGS",
            "",
        ]
        for v in violations:
            lines.append(f"- {v}")
        lines.append("")

    lines += [
        "## Summary",
        "",
        f"**Description**: {space.offset_to_description(offset)}",
        "",
        "| Parameter | Offset | From OEM |",
        "|-----------|--------|----------|",
        f"| Timing (KFZWOP/KFZW) | {offset.timing_offset_deg:+.2f}° | Add to all cells |",
        f"| Fuel scalar (LAMFA) | {offset.fuel_scalar:.4f}× | Multiply all cells |",
        f"| Throttle response (KFMIRL) | {offset.throttle_response_pct:+.1f}% | Scale all cells |",
        f"| Boost limit (LDRXN) | {offset.boost_offset_psi:+.2f} PSI | Reduce all cells |",
        "",
        "---",
        "",
        "## Detailed Map Changes",
        "",
    ]

    # ---- Timing ----
    lines += [
        "### 1. Ignition Timing — KFZWOP / KFZW",
        "",
        f"**Offset**: {offset.timing_offset_deg:+.2f} degrees",
        "",
    ]
    if abs(offset.timing_offset_deg) < 0.1:
        lines.append("**Action**: No change needed (offset = 0). Leave KFZWOP and KFZW at OEM values.")
    else:
        direction = "ADD" if offset.timing_offset_deg > 0 else "SUBTRACT"
        magnitude = abs(offset.timing_offset_deg)
        lines += [
            f"**Action**: {direction} {magnitude:.2f}° to ALL cells in both KFZWOP and KFZW.",
            "",
            "**TunerPro RT steps**:",
            "1. Open .bin file in TunerPro RT with the MEV17.2 XDF loaded",
            "2. In the parameter tree, navigate to `KFZWOP` (Optimal ignition timing, 12×16, RPM × Load)",
            "3. Select all cells (Ctrl+A)",
            f"4. Right-click → 'Add to selection' → enter `{offset.timing_offset_deg:+.2f}`",
            "5. Verify no cells exceed 35° BTDC (hard limit for N14)",
            "6. Navigate to `KFZW` in the parameter tree and repeat the same offset",
            "7. Repeat for KFZW2 if present in your XDF",
            "",
            "**Bosch MEV17.2 note**: Values stored as uint16 with scaling.",
            "The XDF definition handles the raw-to-engineering-unit conversion automatically.",
        ]

    lines.append("")

    # ---- Fuel scalar ----
    lines += [
        "### 2. Lambda Target — LAMFA",
        "",
        f"**Scalar**: {offset.fuel_scalar:.4f}×",
        "",
    ]
    if abs(offset.fuel_scalar - 1.0) < 0.005:
        lines.append("**Action**: No change needed (scalar ≈ 1.0). Leave LAMFA at OEM values.")
    else:
        fuel_pct = (offset.fuel_scalar - 1.0) * 100
        direction = "LEANER" if offset.fuel_scalar > 1.0 else "RICHER"
        lines += [
            f"**Action**: MULTIPLY all LAMFA cells by {offset.fuel_scalar:.4f} ({fuel_pct:+.1f}% {direction} than OEM).",
            "",
            "**TunerPro RT steps**:",
            "1. In the parameter tree, navigate to `LAMFA` (requested lambda target, RPM × Load)",
            "2. Select all cells (Ctrl+A)",
            f"3. Right-click → 'Multiply selection' → enter `{offset.fuel_scalar:.4f}`",
            "4. Verify lambda values remain in range [0.85, 1.05] across all cells",
            "5. At WOT (high load, high RPM), OEM typically runs 0.85–0.90. Adjust only part-throttle if needed.",
            "",
            "**Alternative**: If LAMFA is difficult to locate, adjust KRKATE (injection scaling)",
            "or FKKVS (fuel enrichment correction) instead, applying inverse scalar.",
        ]

    lines.append("")

    # ---- Throttle response ----
    lines += [
        "### 3. Part-Throttle Load Request — KFMIRL",
        "",
        f"**Offset**: {offset.throttle_response_pct:+.1f}%",
        "",
    ]
    if abs(offset.throttle_response_pct) < 1.0:
        lines.append("**Action**: No change needed (offset < 1%). Leave KFMIRL at OEM values.")
    else:
        pct_scalar = 1.0 + offset.throttle_response_pct / 100.0
        lines += [
            f"**Action**: MULTIPLY KFMIRL cells in the part-throttle region by {pct_scalar:.3f}.",
            "",
            "**TunerPro RT steps**:",
            "1. In the parameter tree, navigate to `KFMIRL` (engine load desired, torque% → load%)",
            "2. Select ONLY the part-throttle region (typically throttle < 60%)",
            f"3. Right-click → 'Multiply selection' → enter `{pct_scalar:.3f}`",
            "4. Leave WOT region (throttle > 80%) unchanged",
            "5. Smooth transitions at region boundaries to avoid step changes",
            "",
            "**Note**: KFMIRL and KFMIOP are inverse maps. If changing KFMIRL,",
            "optionally update KFMIOP as the inverse to maintain consistency.",
        ]

    lines.append("")

    # ---- Boost ----
    lines += [
        "### 4. Maximum Boost Limit — LDRXN",
        "",
        f"**Offset**: {offset.boost_offset_psi:+.2f} PSI",
        "",
    ]
    if abs(offset.boost_offset_psi) < 0.1:
        lines.append("**Action**: No change needed (offset ≈ 0). Leave LDRXN at OEM values.")
    else:
        psi_reduction = abs(offset.boost_offset_psi)
        # Convert PSI to kPa for map reference
        kpa_reduction = psi_reduction * 6.895
        lines += [
            f"**Action**: REDUCE LDRXN maximum load limit by {psi_reduction:.2f} PSI ({kpa_reduction:.1f} kPa).",
            "",
            "**TunerPro RT steps**:",
            "1. In the parameter tree, navigate to `LDRXN` (maximum boost/load limit vs RPM, 1D or 2D)",
            "2. Select all cells",
            f"3. Right-click → 'Add to selection' → enter `-{kpa_reduction:.1f}` (if stored in kPa)",
            "4. Alternatively: multiply by scalar to reduce uniformly",
            "5. Also check `KFLDHBN` (pressure ratio limitation) — may be the actual binding constraint",
            "",
            f"**Context**: JCW N14 stock peak boost ~17 PSI. Reducing by {psi_reduction:.1f} PSI",
            "lowers peak to ~{:.0f} PSI, which can improve efficiency at cruise.".format(17 - psi_reduction),
        ]

    lines += [
        "",
        "---",
        "",
        "## Pre-Flash Checklist",
        "",
        "- [ ] OEM ROM backup saved to external drive",
        "- [ ] TunerPro RT map changes verified visually (no outlier cells — use 3D graph view)",
        "- [ ] No KFZWOP cells exceed 35° BTDC",
        "- [ ] No LAMFA cells below 0.85 at any operating point",
        "- [ ] Modified .bin saved from TunerPro RT (File → Save As to avoid overwriting OEM)",
        "- [ ] RGen2 Quickflash connected, ignition on (KOEO)",
        "- [ ] Flash successful, no error codes",
        "",
        "## Post-Flash Checks",
        "",
        "- [ ] Cold start OK (no rough idle, no CEL)",
        "- [ ] Short fuel trims at idle: within ±5%",
        "- [ ] No immediate knock events",
        "- [ ] Test route started with data logger running",
        "",
        "---",
        "",
        f"*Generated by ECU BO Optimizer v0.1.0 — {label}{phase_str}*",
    ]

    return "\n".join(lines)


def generate_rollback_instructions() -> str:
    """Generate instructions for flashing back to OEM calibration."""
    return """# ECU Rollback to OEM — Instructions

## When to rollback immediately:
- Coolant temperature exceeds 225°F for more than 30 seconds
- More than 2 timing-drop knock events in a single run
- Long fuel trims exceed ±12%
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
