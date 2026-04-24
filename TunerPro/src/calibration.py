"""
Calibration parameter space and TunerPro RT instruction generation for KFZW.

IMPORTANT: This module generates HUMAN-READABLE INSTRUCTIONS for applying
ignition timing offsets in TunerPro RT using the MINI_N14_MEV172.xdf definition
file. It does NOT modify binary ROM files directly — see kfzw_patcher.py for
that. Manual instructions are the primary Phase 1 workflow.

Only the KFZW ignition timing map is optimized. Lambda (LAMFA), throttle
(KFMIRL), and boost (LDRXN) maps are left at OEM values.

KFZW map details (from MINI_N14_MEV172.xdf):
  - 12x12 matrix, 16-bit unsigned LE, row-major (row per RPM)
  - Z address: 0x37824
  - Z formula: degrees = raw * 0.004167 + (-114.05)
  - X axis (load, % rl): 0.28, 0.40, 0.48, 0.56, 0.64, 0.80, 1.00, 1.20,
                          1.40, 1.60, 2.00, 2.40
  - Y axis (RPM): 500, 800, 1000, 1200, 1300, 1600, 2000, 2500, 3000,
                   4000, 4500, 6500

Region boundary (validated against OBD logs, city driving 2026-04):
  - Cruise:    RPM <= 3000 AND load <= 0.80% rl  (rows 1-9, cols 1-6)
  - High-load: RPM > 3000 OR load > 0.80% rl    (rows 10-12, and/or cols 7-12)
  ~97% of city driving falls in the cruise region.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Union

from .models import CalibrationOffset, RegionCalibration

logger = logging.getLogger(__name__)


# ---- Parameter bounds -------------------------------------------------------

PARAMETER_BOUNDS: Dict[str, Tuple[float, float]] = {
    "timing_cruise_deg": (-3.0, 3.0),
    "timing_highload_deg": (-1.0, 1.0),   # Tighter — knock risk at high load
}

PARAMETER_DESCRIPTIONS: Dict[str, str] = {
    "timing_cruise_deg": (
        "Ignition timing offset for cruise region (RPM<=3000, load<=0.80% rl). "
        "Applied to KFZW cells in rows 1-9, columns 1-6. "
        "+3.0 = add 3 deg advance. Safe range for fuel economy gains."
    ),
    "timing_highload_deg": (
        "Ignition timing offset for high-load region (RPM>3000 OR load>0.80% rl). "
        "Applied to KFZW cells in rows 10-12 and/or columns 7-12. "
        "TIGHTER BOUNDS: -1.0 to +1.0 deg. Knock risk increases at high load/boost."
    ),
}

# KFZW map axis values (from MINI_N14_MEV172.xdf)
KFZW_RPM_AXIS: List[int] = [
    500, 800, 1000, 1200, 1300, 1600, 2000, 2500, 3000, 4000, 4500, 6500
]
KFZW_LOAD_RL_AXIS: List[float] = [
    0.28, 0.40, 0.48, 0.56, 0.64, 0.80, 1.00, 1.20, 1.40, 1.60, 2.00, 2.40
]

# Cruise boundary indices (0-based)
# RPM[8] = 3000 -> rows 0-8 are cruise RPM rows (TunerPro rows 1-9)
# Load[5] = 0.80 -> cols 0-5 are cruise load cols (TunerPro cols 1-6)
CRUISE_RPM_MAX_IDX = 8
CRUISE_LOAD_MAX_IDX = 5


class CalibrationSpace:
    """
    Defines and validates the 2-dimensional KFZW ignition timing search space.

    Region definitions (data-validated, 2009 Mini JCW city driving):
      - Cruise:    RPM <= 3000 AND load <= 0.80% rl
      - High-load: RPM > 3000 OR load > 0.80% rl
    """

    def __init__(self, bounds: Optional[Dict[str, Tuple[float, float]]] = None):
        self.bounds = bounds or PARAMETER_BOUNDS

    def get_bounds(self) -> Dict[str, Tuple[float, float]]:
        return dict(self.bounds)

    def validate_calibration(self, cal: RegionCalibration) -> Tuple[bool, List[str]]:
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
        return len(violations) == 0, violations

    # Keep validate_offset as an alias for backward compat with safety.py
    def validate_offset(self, offset: Union[CalibrationOffset, RegionCalibration]) -> Tuple[bool, List[str]]:
        if isinstance(offset, RegionCalibration):
            return self.validate_calibration(offset)
        violations = []
        lo, hi = -3.0, 3.0
        if offset.timing_offset_deg < lo - 1e-9:
            violations.append(f"timing_offset_deg={offset.timing_offset_deg:.4f} below minimum {lo}")
        elif offset.timing_offset_deg > hi + 1e-9:
            violations.append(f"timing_offset_deg={offset.timing_offset_deg:.4f} exceeds maximum {hi}")
        return len(violations) == 0, violations

    def calibration_to_description(self, cal: RegionCalibration) -> str:
        if abs(cal.timing_cruise_deg) < 0.1 and abs(cal.timing_highload_deg) < 0.1:
            return "OEM baseline (no KFZW changes)"
        return (
            f"KFZW timing: cruise {cal.timing_cruise_deg:+.1f}°, "
            f"highload {cal.timing_highload_deg:+.1f}°"
        )

    def offset_to_description(self, offset: Union[CalibrationOffset, RegionCalibration]) -> str:
        if isinstance(offset, RegionCalibration):
            return self.calibration_to_description(offset)
        if abs(offset.timing_offset_deg) < 0.1:
            return "OEM baseline (no changes)"
        direction = "advance" if offset.timing_offset_deg > 0 else "retard"
        return f"{abs(offset.timing_offset_deg):.1f} deg timing {direction}"

    def clamp_to_bounds(self, cal: RegionCalibration) -> RegionCalibration:
        def clamp(val, lo, hi):
            return max(lo, min(hi, val))
        return RegionCalibration(
            timing_cruise_deg=clamp(cal.timing_cruise_deg, *self.bounds["timing_cruise_deg"]),
            timing_highload_deg=clamp(cal.timing_highload_deg, *self.bounds["timing_highload_deg"]),
            label=cal.label,
        )


# ---- ASCII grid helpers ------------------------------------------------------

def _format_cell(value: float) -> str:
    return f"[{value:+.1f}]"


def _generate_kfzw_grid(
    cruise_value: float,
    highload_value: float,
) -> List[str]:
    """
    Generate an ASCII grid showing which KFZW cells get cruise vs high-load offset.
    Uses actual KFZW axis values from the XDF.
    """
    lines = []

    cruise_cell = _format_cell(cruise_value).center(8)
    highload_cell = _format_cell(highload_value).center(8)
    no_change = "  ---  ".center(8)

    # Header row (load axis in % rl)
    header = "          Load (% rl) ->"
    for i, load in enumerate(KFZW_LOAD_RL_AXIS):
        if i == CRUISE_LOAD_MAX_IDX + 1:
            header += "  |"
        header += f"  {load:.2f}"
    lines.append(header)

    sep_width = 8 * len(KFZW_LOAD_RL_AXIS) + 6
    lines.append(f"RPM v          " + "-" * sep_width)

    for r, rpm in enumerate(KFZW_RPM_AXIS):
        is_cruise_rpm = (r <= CRUISE_RPM_MAX_IDX)

        if r == CRUISE_RPM_MAX_IDX + 1:
            lines.append(f"  -------------|" + "-" * sep_width)

        row_parts = [f"  {rpm:>5d}       "]
        for c in range(len(KFZW_LOAD_RL_AXIS)):
            is_cruise_load = (c <= CRUISE_LOAD_MAX_IDX)
            if c == CRUISE_LOAD_MAX_IDX + 1:
                row_parts.append("|")
            if is_cruise_rpm and is_cruise_load:
                row_parts.append(cruise_cell)
            else:
                row_parts.append(highload_cell)
        lines.append(" ".join(row_parts))

    return lines


# ---- Calibration report generation ------------------------------------------

def generate_calibration_report(
    cal: Union[RegionCalibration, CalibrationOffset],
    run_number: Optional[int] = None,
    phase: Optional[str] = None,
) -> str:
    """
    Generate a markdown report for manual application in TunerPro RT.

    Covers only the KFZW ignition timing map. Lambda, throttle, and boost
    maps are not touched — leave them at OEM values.

    Args:
        cal:         RegionCalibration (2-param) or legacy CalibrationOffset.
        run_number:  Optional trial number for labeling.
        phase:       Experiment phase label (A1, B1, etc.)

    Returns:
        Markdown string suitable for printing or saving to file.
    """
    if isinstance(cal, CalibrationOffset):
        cal = RegionCalibration(
            timing_cruise_deg=cal.timing_offset_deg,
            timing_highload_deg=max(-1.0, min(1.0, cal.timing_offset_deg)),
            label=cal.label,
        )

    space = CalibrationSpace()
    is_valid, violations = space.validate_calibration(cal)

    label = cal.label or (f"Trial {run_number}" if run_number is not None else "Unnamed Trial")
    phase_str = f" -- Phase {phase}" if phase else ""

    lines = [
        f"# KFZW Ignition Timing Instructions: {label}{phase_str}",
        "",
        "> **SAFETY NOTICE**: Apply changes ONLY in TunerPro RT on the stock ROM .bin file.",
        "> Flash with Mini RGen2 Quickflash. Keep the OEM ROM backed up.",
        "> If any safety check fails during the test run, flash back to OEM immediately.",
        "> **Lambda, throttle, and boost maps: leave at OEM — do not touch.**",
        "",
    ]

    if not is_valid:
        lines += ["## VALIDATION WARNINGS", ""]
        for v in violations:
            lines.append(f"- {v}")
        lines.append("")

    lines += [
        "## Summary",
        "",
        f"**Description**: {space.calibration_to_description(cal)}",
        "",
        "| Parameter | Region | Offset | Bounds |",
        "|-----------|--------|--------|--------|",
        f"| KFZW timing | Cruise (RPM<=3000, load<=0.80% rl) | {cal.timing_cruise_deg:+.2f} deg | [-3.0, +3.0] |",
        f"| KFZW timing | High-load (RPM>3000 OR load>0.80% rl) | {cal.timing_highload_deg:+.2f} deg | [-1.0, +1.0] |",
        "",
        "**Region definitions (KFZW 12x12 map)**:",
        "- **Cruise**: rows 1-9 (RPM 500-3000) AND columns 1-6 (load 0.28-0.80% rl)",
        "- **High-load**: rows 10-12 (RPM 4000-6500) AND/OR columns 7-12 (load 1.00-2.40% rl)",
        "- Validated against city OBD logs: ~97% of drive time in cruise region.",
        "",
        "---",
        "",
        "## TunerPro RT Steps",
        "",
    ]

    lines += _generate_timing_section(cal)

    lines += [
        "",
        "---",
        "",
        "## Pre-Flash Checklist",
        "",
        "- [ ] OEM ROM backup saved (keep as OEM_backup.bin in two locations)",
        "- [ ] Opened correct .bin file in TunerPro RT with MINI_N14_MEV172.xdf",
        "- [ ] Located KFZW in parameter tree (Category: Ignition)",
        "- [ ] Applied offsets to correct region cells only",
        "- [ ] No cells exceed 38 deg BTDC after offset",
        "- [ ] No cells below -10 deg BTDC after offset",
        "- [ ] Verified with 3D graph view — no outlier spikes",
        "- [ ] Saved modified .bin via File -> Save As (do NOT overwrite OEM backup)",
        "- [ ] RGen2 Quickflash connected, ignition on (KOEO)",
        "- [ ] Flash successful, no error codes",
        "",
        "## Post-Flash Checks",
        "",
        "- [ ] Cold start OK (no rough idle, no CEL)",
        "- [ ] Short fuel trims at idle within +/-5%",
        "- [ ] No immediate knock events",
        "- [ ] OBD logger running before starting test route",
        "",
        "## Binary Patcher (alternative to manual steps above)",
        "",
        "If you prefer to skip the manual TunerPro steps, use the binary patcher:",
        "```python",
        "from src.kfzw_patcher import patch_bin",
        "summary = patch_bin(",
        f"    input_path='OEM_backup.bin',",
        f"    output_path='trial_{run_number or label}.bin',",
        f"    timing_cruise_deg={cal.timing_cruise_deg:.4f},",
        f"    timing_highload_deg={cal.timing_highload_deg:.4f},",
        ")",
        "print(summary)",
        "```",
        "Then flash the output .bin directly with RGen2 Quickflash.",
        "",
        "---",
        "",
        f"*Generated by ECU BO Optimizer (KFZW-only, TunerPro) -- {label}{phase_str}*",
    ]

    return "\n".join(lines)


def _generate_timing_section(cal: RegionCalibration) -> List[str]:
    lines = [
        "### KFZW -- Ignition Timing Advance",
        "",
        "**Map location in TunerPro RT**: Parameter tree -> Ignition -> KFZW - Ignition Timing Advance",
        "",
    ]

    # ---- Cruise region ----
    lines += [
        "#### Step 1: Cruise Region  (rows 1-9, columns 1-6)",
        f"**Offset**: {cal.timing_cruise_deg:+.2f} deg",
        f"**Cells**: RPM 500-3000 (rows 1-9)  x  load 0.28-0.80% rl (columns 1-6)",
        "",
    ]
    if abs(cal.timing_cruise_deg) < 0.1:
        lines.append("**Action**: No change — offset is ~0. Leave cruise cells at OEM values.")
    else:
        direction = "ADD" if cal.timing_cruise_deg > 0 else "SUBTRACT"
        magnitude = abs(cal.timing_cruise_deg)
        lines += [
            f"**Action**: {direction} {magnitude:.2f} deg to KFZW cruise cells.",
            "",
            "TunerPro RT steps:",
            "1. Click the KFZW table to open it",
            "2. Click the first cell at RPM=500, load=0.28 (top-left of the table)",
            "3. Hold Shift and click the cell at RPM=3000, load=0.80 (row 9, column 6)",
            "   — this selects the entire cruise rectangle",
            f"4. Right-click the selection -> 'Offset Selected Cells' -> enter `{cal.timing_cruise_deg:+.4f}`",
            "5. Verify: no selected cell should now read above 38 deg BTDC",
        ]

    lines.append("")

    # ---- High-load region ----
    lines += [
        "#### Step 2: High-Load Region  (rows 10-12 and/or columns 7-12)",
        f"**Offset**: {cal.timing_highload_deg:+.2f} deg",
        f"**Cells**: RPM 4000-6500 (rows 10-12) OR load 1.00-2.40% rl (columns 7-12)",
        "",
    ]
    if abs(cal.timing_highload_deg) < 0.1:
        lines.append("**Action**: No change — offset is ~0. Leave high-load cells at OEM values.")
    else:
        direction = "ADD" if cal.timing_highload_deg > 0 else "SUBTRACT"
        magnitude = abs(cal.timing_highload_deg)
        lines += [
            f"**Action**: {direction} {magnitude:.2f} deg to KFZW high-load cells.",
            "**CAUTION**: Tighter bounds (-1.0 to +1.0 deg) — knock risk increases at high load and in boost.",
            "",
            "TunerPro RT steps (select high-load cells in two passes):",
            "Pass A — high-RPM rows (all loads):",
            "1. Click cell at RPM=4000, load=0.28 (row 10, column 1)",
            "2. Hold Shift and click cell at RPM=6500, load=2.40 (row 12, column 12)",
            f"3. Right-click -> 'Offset Selected Cells' -> enter `{cal.timing_highload_deg:+.4f}`",
            "",
            "Pass B — boost columns in cruise RPM rows (RPM<=3000, load>0.80):",
            "1. Click cell at RPM=500, load=1.00 (row 1, column 7)",
            "2. Hold Shift and click cell at RPM=3000, load=2.40 (row 9, column 12)",
            f"3. Right-click -> 'Offset Selected Cells' -> enter `{cal.timing_highload_deg:+.4f}`",
            "4. Verify: no cell exceeds 38 deg BTDC",
        ]

    lines.append("")

    # ASCII grid
    lines += [
        "#### Cell Map (+ = cruise offset, values show which offset applies)",
        "```",
    ]
    lines += _generate_kfzw_grid(cal.timing_cruise_deg, cal.timing_highload_deg)
    lines += ["```", ""]

    return lines


def generate_rollback_instructions() -> str:
    return """# ECU Rollback to OEM -- Instructions

## Rollback immediately if:
- Coolant temperature exceeds 225 deg F for more than 30 seconds
- More than 2 timing-retard knock events in a single run
- Long fuel trims exceed +/-12%
- Any CEL that was not pre-existing
- Any drivability issue (misfire, rough idle, loss of power)

## Steps:
1. Safely pull over and stop the vehicle
2. Connect RGen2 Quickflash to OBD port
3. Flash OEM_backup.bin
4. Verify flash successful (green LED, no errors)
5. Start engine, confirm smooth idle
6. Clear any fault codes with OBD scanner
7. Document the issue in the experiment log

## OEM backup file location:
Keep OEM_backup.bin in TWO places:
  - Laptop: ~/Documents/MiniJCW_OEM_ROM/OEM_backup.bin
  - USB drive in the glove box

*Do not delete the OEM backup until the experiment is complete.*
"""
