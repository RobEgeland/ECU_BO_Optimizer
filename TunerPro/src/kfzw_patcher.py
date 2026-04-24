"""
Binary ROM patcher for the KFZW ignition timing map.

Reads a Bosch MEV17.2 .bin ROM file, applies cruise and high-load timing
offsets to the KFZW table, and writes a new .bin ready to flash.

XDF source: MINI_N14_MEV172.xdf
  KFZW Z data address : 0x37824
  Cell format         : 16-bit unsigned, little-endian
  Storage order       : row-major, row = RPM index
  Decode formula      : degrees = raw * 0.004167 + (-114.05)
  Encode formula      : raw = round((degrees + 114.05) / 0.004167)

Region boundary (validated against OBD logs, 2009 Mini JCW city driving):
  Cruise    RPM <= 3000 AND load <= 0.80% rl  -> rows 0-8,  cols 0-5
  High-load RPM > 3000  OR  load > 0.80% rl  -> rows 9-11 and/or cols 6-11

Safety clamp applied to every patched cell: [-10, 38] deg BTDC.
The stock map already has cells near 38 deg at light cruise; the clamp
prevents the patcher from pushing any cell over the absolute ceiling.

Usage:
    from src.kfzw_patcher import patch_bin, read_kfzw, verify_patch

    summary = patch_bin(
        input_path='OEM_backup.bin',
        output_path='trial_01.bin',
        timing_cruise_deg=+1.5,
        timing_highload_deg=+0.5,
    )
    print(summary)
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---- XDF constants ----------------------------------------------------------

KFZW_Z_ADDR: int = 0x37824          # Z data start address in ROM
KFZW_ROWS: int = 12                  # RPM rows
KFZW_COLS: int = 12                  # Load columns
KFZW_CELL_BYTES: int = 2             # 16-bit per cell
KFZW_TOTAL_BYTES: int = KFZW_ROWS * KFZW_COLS * KFZW_CELL_BYTES  # 288 bytes

KFZW_SCALE: float = 0.004167         # raw -> degrees (factor)
KFZW_OFFSET: float = -114.05         # raw -> degrees (offset)

# Safety clamp: never let any cell leave this range
TIMING_MIN_DEG: float = -10.0
TIMING_MAX_DEG: float = 38.0

# Axis labels (informational / for reports)
KFZW_RPM_AXIS: List[int] = [
    500, 800, 1000, 1200, 1300, 1600, 2000, 2500, 3000, 4000, 4500, 6500
]
KFZW_LOAD_RL_AXIS: List[float] = [
    0.28, 0.40, 0.48, 0.56, 0.64, 0.80, 1.00, 1.20, 1.40, 1.60, 2.00, 2.40
]

# Cruise boundary (0-based indices)
CRUISE_RPM_MAX_IDX: int = 8   # KFZW_RPM_AXIS[8]  = 3000 RPM
CRUISE_LOAD_MAX_IDX: int = 5  # KFZW_LOAD_RL_AXIS[5] = 0.80 % rl


# ---- Cell encode / decode ---------------------------------------------------

def decode_cell(raw: int) -> float:
    """Convert a raw 16-bit KFZW cell value to degrees BTDC."""
    return raw * KFZW_SCALE + KFZW_OFFSET


def encode_cell(degrees: float) -> int:
    """Convert degrees BTDC to a raw 16-bit KFZW cell value (clamped)."""
    degrees = max(TIMING_MIN_DEG, min(TIMING_MAX_DEG, degrees))
    raw = (degrees - KFZW_OFFSET) / KFZW_SCALE
    return max(0, min(65535, round(raw)))


def is_cruise_cell(row: int, col: int) -> bool:
    """Return True if the cell is in the cruise region."""
    return row <= CRUISE_RPM_MAX_IDX and col <= CRUISE_LOAD_MAX_IDX


# ---- ROM read / write -------------------------------------------------------

def read_kfzw(rom: bytes) -> List[List[float]]:
    """
    Read the KFZW table from a ROM byte string.

    Returns a 12x12 list of lists in degrees BTDC,
    indexed as [row_rpm][col_load].
    """
    table: List[List[float]] = []
    for row in range(KFZW_ROWS):
        row_vals: List[float] = []
        for col in range(KFZW_COLS):
            offset = KFZW_Z_ADDR + (row * KFZW_COLS + col) * KFZW_CELL_BYTES
            raw = struct.unpack_from("<H", rom, offset)[0]
            row_vals.append(decode_cell(raw))
        table.append(row_vals)
    return table


def patch_bin(
    input_path: Path,
    output_path: Path,
    timing_cruise_deg: float,
    timing_highload_deg: float,
    dry_run: bool = False,
) -> Dict:
    """
    Apply KFZW timing offsets to a ROM .bin file and write the result.

    Args:
        input_path:          Path to the source .bin (typically OEM_backup.bin).
        output_path:         Path to write the patched .bin.
        timing_cruise_deg:   Offset in degrees for cruise cells (RPM<=3000, load<=0.80% rl).
        timing_highload_deg: Offset in degrees for high-load cells (all others).
        dry_run:             If True, compute the patch but do not write the file.

    Returns:
        Dict with keys:
          cruise_cells_modified   int
          highload_cells_modified int
          cruise_offset_deg       float
          highload_offset_deg     float
          cells_clamped           int   (cells where safety clamp was applied)
          max_timing_after_deg    float
          min_timing_after_deg    float
          output_path             str
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    with open(input_path, "rb") as f:
        rom = bytearray(f.read())

    if len(rom) < KFZW_Z_ADDR + KFZW_TOTAL_BYTES:
        raise ValueError(
            f"ROM file too small: {len(rom)} bytes. "
            f"KFZW table ends at 0x{KFZW_Z_ADDR + KFZW_TOTAL_BYTES:X}."
        )

    cruise_modified = 0
    highload_modified = 0
    clamped = 0
    all_after: List[float] = []

    for row in range(KFZW_ROWS):
        for col in range(KFZW_COLS):
            cell_addr = KFZW_Z_ADDR + (row * KFZW_COLS + col) * KFZW_CELL_BYTES
            raw_before = struct.unpack_from("<H", rom, cell_addr)[0]
            deg_before = decode_cell(raw_before)

            if is_cruise_cell(row, col):
                deg_after = deg_before + timing_cruise_deg
                cruise_modified += 1
            else:
                deg_after = deg_before + timing_highload_deg
                highload_modified += 1

            # Detect clamping before encode_cell silently clamps
            if deg_after < TIMING_MIN_DEG or deg_after > TIMING_MAX_DEG:
                clamped += 1

            raw_after = encode_cell(deg_after)
            all_after.append(decode_cell(raw_after))  # read back actual stored value
            struct.pack_into("<H", rom, cell_addr, raw_after)

    if not dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(rom)

    return {
        "cruise_cells_modified": cruise_modified,
        "highload_cells_modified": highload_modified,
        "cruise_offset_deg": timing_cruise_deg,
        "highload_offset_deg": timing_highload_deg,
        "cells_clamped": clamped,
        "max_timing_after_deg": max(all_after),
        "min_timing_after_deg": min(all_after),
        "output_path": str(output_path) if not dry_run else "(dry run)",
    }


def verify_patch(
    original_path: Path,
    patched_path: Path,
    timing_cruise_deg: float,
    timing_highload_deg: float,
    tolerance_deg: float = 0.01,
) -> Tuple[bool, List[str]]:
    """
    Verify that a patched .bin matches expected offsets.

    Reads both ROMs and checks that every KFZW cell differs by exactly
    the expected offset (within tolerance), subject to the safety clamp.

    Returns:
        (passed, list_of_failure_messages)
    """
    with open(Path(original_path), "rb") as f:
        orig = f.read()
    with open(Path(patched_path), "rb") as f:
        patched = f.read()

    failures: List[str] = []

    for row in range(KFZW_ROWS):
        for col in range(KFZW_COLS):
            addr = KFZW_Z_ADDR + (row * KFZW_COLS + col) * KFZW_CELL_BYTES
            orig_deg = decode_cell(struct.unpack_from("<H", orig, addr)[0])
            patch_deg = decode_cell(struct.unpack_from("<H", patched, addr)[0])

            expected_offset = timing_cruise_deg if is_cruise_cell(row, col) else timing_highload_deg
            expected_after = max(TIMING_MIN_DEG, min(TIMING_MAX_DEG, orig_deg + expected_offset))
            actual_delta = patch_deg - orig_deg

            if abs(patch_deg - expected_after) > tolerance_deg:
                failures.append(
                    f"Cell [{row}][{col}] RPM={KFZW_RPM_AXIS[row]} load={KFZW_LOAD_RL_AXIS[col]:.2f}% rl: "
                    f"orig={orig_deg:.2f}, expected={expected_after:.2f}, got={patch_deg:.2f} "
                    f"(delta={actual_delta:+.2f})"
                )

    return len(failures) == 0, failures


def print_kfzw_table(rom_path: Path, label: str = "") -> None:
    """Print the KFZW table as a formatted grid (degrees BTDC) for visual inspection."""
    with open(Path(rom_path), "rb") as f:
        rom = f.read()

    table = read_kfzw(rom)
    header = label or str(rom_path)
    print(f"\nKFZW Ignition Timing -- {header}")
    print(f"{'RPM':>6}  " + "  ".join(f"{l:.2f}" for l in KFZW_LOAD_RL_AXIS))
    print("-" * 100)
    for row, rpm in enumerate(KFZW_RPM_AXIS):
        marker = " <cruise" if row <= CRUISE_RPM_MAX_IDX else ""
        print(f"{rpm:>6}  " + "  ".join(f"{v:>5.1f}" for v in table[row]) + marker)
    print(f"{'':>6}  " + "  ".join("  ^  " if c <= CRUISE_LOAD_MAX_IDX else "     " for c in range(KFZW_COLS)))
    print(f"{'':>6}  cruise load cols (<=0.80% rl)")
