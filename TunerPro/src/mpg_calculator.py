"""
MAF-based MPG calculation for OBD-II logged data.

Primary formula:
  MPG = VSS_mph × 7.718 / MAF_gps

Where:
  7.718 = conversion constant derived from stoichiometric AFR (14.7) and
          gasoline density (2797 g/gal):
          (14.7 g_air/g_fuel) * (1 gal_fuel / 2797 g_fuel) * 3600 s/hr
          ≈ 7.718 (miles/hr) / (g/s) ← so: MPG = mph / (MAF/7.718)

With lambda correction (more accurate):
  fuel_gps = MAF_gps / (AFR_stoich × Lambda)
  MPG = VSS_mph / (fuel_gps × 3600 / gasoline_density_g_per_gallon)

Reference: https://hemdata.com/products/dawn/enews/fuel-economy-obd/
"""

from __future__ import annotations

import logging
from typing import Optional, Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Physical constants
STOICH_AFR: float = 14.7           # Stoichiometric air/fuel ratio (gasoline)
GASOLINE_DENSITY_G_PER_GAL: float = 2797.0  # grams per US gallon
MPG_CONSTANT: float = STOICH_AFR * GASOLINE_DENSITY_G_PER_GAL / 3600.0
# ≈ 7.718: MPG = VSS_mph × MPG_CONSTANT / MAF_gps
KPH_TO_MPH: float = 0.621371


def instant_mpg(
    speed_kph: float,
    maf_gps: float,
    lambda_val: float = 1.0,
) -> float:
    """
    Calculate instantaneous MPG from OBD parameters.

    Args:
        speed_kph:  Vehicle speed in km/h (from OBD SPEED PID).
        maf_gps:    Mass Air Flow in grams/second (from OBD MAF PID).
        lambda_val: Commanded equivalence ratio (1.0 = stoich).
                    Set >1.0 if running lean, <1.0 if rich.
                    Use COMMANDED_EQUIV_RATIO OBD PID if available.

    Returns:
        Instantaneous MPG estimate. Returns 0.0 for invalid inputs.
    """
    speed_mph = speed_kph * KPH_TO_MPH
    if maf_gps <= 0.0 or speed_mph <= 0.0:
        return 0.0

    # With lambda correction: actual fuel flow = MAF / (AFR_stoich * lambda)
    # Then convert g/s → gal/s and compute MPG
    effective_afr = STOICH_AFR * lambda_val
    fuel_gps = maf_gps / effective_afr  # grams/second of fuel
    fuel_gal_per_hr = fuel_gps * 3600.0 / GASOLINE_DENSITY_G_PER_GAL  # gallons/hour
    if fuel_gal_per_hr <= 0.0:
        return 0.0

    return speed_mph / fuel_gal_per_hr


def route_average_mpg(
    df: pd.DataFrame,
    speed_col: str = "SPEED_KPH",
    maf_col: str = "MAF_gps",
    lambda_col: Optional[str] = "COMMANDED_EQUIV_RATIO",
    min_speed_kph: float = 10.0,
) -> float:
    """
    Calculate route-average MPG using the total-distance / total-fuel method.

    This is more accurate than averaging instantaneous MPG values, because
    low-speed/idle rows (with near-zero denominator) would skew an arithmetic
    mean badly.

    Method:
        1. Filter out idle rows (speed < min_speed_kph)
        2. Compute time-delta between consecutive rows (dt)
        3. Accumulate: total_fuel_gallons = Σ (fuel_gps × dt / gasoline_density)
        4. Accumulate: total_distance_miles = Σ (speed_mph × dt / 3600)
        5. route_mpg = total_distance / total_fuel

    Args:
        df:           DataFrame with at minimum SPEED_KPH and MAF_gps columns.
        speed_col:    Name of speed column (km/h).
        maf_col:      Name of MAF column (g/s).
        lambda_col:   Name of lambda column; if None or missing, defaults to 1.0.
        min_speed_kph: Rows below this speed are excluded (filters idle/stop).

    Returns:
        Route-average MPG. Returns 0.0 if no valid data.
    """
    df = df.copy()

    # Guard: require minimum columns
    required = {speed_col, maf_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")

    # Filter idle/parked rows
    moving = df[df[speed_col] >= min_speed_kph].copy()
    if len(moving) < 2:
        logger.warning("Fewer than 2 moving rows; cannot compute route MPG.")
        return 0.0

    # Compute time delta in seconds
    if "TIME_ISO" in moving.columns:
        try:
            times = pd.to_datetime(moving["TIME_ISO"])
            dt = times.diff().dt.total_seconds().fillna(0.0)
        except Exception:
            logger.warning("Could not parse TIME_ISO; assuming uniform 0.2 s interval.")
            dt = pd.Series([0.2] * len(moving), index=moving.index)
            dt.iloc[0] = 0.0
    else:
        # Fall back to uniform 0.2 s (5 Hz logger)
        dt = pd.Series([0.2] * len(moving), index=moving.index)
        dt.iloc[0] = 0.0

    # Lambda (equivalence ratio) — default to 1.0 if not available
    if lambda_col and lambda_col in moving.columns:
        lam = moving[lambda_col].clip(0.8, 1.2)
    else:
        lam = pd.Series(1.0, index=moving.index)

    # Effective fuel flow (g/s)
    effective_afr = STOICH_AFR * lam
    fuel_gps = (moving[maf_col] / effective_afr).clip(lower=0.0)

    # Accumulate fuel (gallons) and distance (miles)
    total_fuel_gal = (fuel_gps * dt / GASOLINE_DENSITY_G_PER_GAL).sum()
    speed_mph = moving[speed_col] * KPH_TO_MPH
    total_distance_miles = (speed_mph * dt / 3600.0).sum()

    if total_fuel_gal <= 0.0:
        logger.warning("Total fuel accumulated is zero; check MAF data.")
        return 0.0

    route_mpg = total_distance_miles / total_fuel_gal
    logger.debug(
        f"Route MPG={route_mpg:.2f}  dist={total_distance_miles:.2f}mi  "
        f"fuel={total_fuel_gal:.4f}gal"
    )
    return float(route_mpg)


def validate_against_fuel_level(
    start_level_pct: float,
    end_level_pct: float,
    distance_miles: float,
    calculated_mpg: float,
    tank_size_gallons: float = 13.2,
) -> Dict[str, float]:
    """
    Cross-validate MAF-derived MPG against fuel-level drop.

    Fuel level PIDs are low-resolution (typically 1% steps on N14) so this
    is a sanity check, not a replacement for MAF-based calculation.

    Args:
        start_level_pct:  Fuel level at start of run (0–100%).
        end_level_pct:    Fuel level at end of run (0–100%).
        distance_miles:   Route distance in miles.
        calculated_mpg:   MAF-derived MPG estimate.
        tank_size_gallons: Tank capacity (Mini R55: 13.2 gal).

    Returns:
        Dict with keys: tank_mpg, maf_mpg, delta_mpg, delta_pct, agreement.
    """
    fuel_used_pct = start_level_pct - end_level_pct
    if fuel_used_pct <= 0.0:
        return {
            "tank_mpg": float("nan"),
            "maf_mpg": calculated_mpg,
            "delta_mpg": float("nan"),
            "delta_pct": float("nan"),
            "agreement": False,
            "note": "No fuel level drop detected (sensor resolution too low?)",
        }

    fuel_used_gal = (fuel_used_pct / 100.0) * tank_size_gallons
    tank_mpg = distance_miles / fuel_used_gal if fuel_used_gal > 0 else float("nan")

    delta_mpg = abs(calculated_mpg - tank_mpg)
    delta_pct = (delta_mpg / tank_mpg * 100.0) if tank_mpg > 0 else float("nan")
    agreement = delta_pct < 15.0  # within 15% = reasonable cross-check

    return {
        "tank_mpg": round(tank_mpg, 2),
        "maf_mpg": round(calculated_mpg, 2),
        "delta_mpg": round(delta_mpg, 2),
        "delta_pct": round(delta_pct, 1),
        "agreement": agreement,
        "note": (
            f"MAF-derived {calculated_mpg:.1f} vs tank-derived {tank_mpg:.1f} MPG "
            f"({delta_pct:.1f}% difference)"
        ),
    }


def compute_distance_miles(df: pd.DataFrame, speed_col: str = "SPEED_KPH") -> float:
    """
    Integrate speed over time to compute total route distance in miles.

    Uses trapezoidal integration of speed * dt.
    """
    if "TIME_ISO" in df.columns:
        try:
            times = pd.to_datetime(df["TIME_ISO"])
            dt = times.diff().dt.total_seconds().fillna(0.0)
        except Exception:
            dt = pd.Series([0.2] * len(df), index=df.index)
            dt.iloc[0] = 0.0
    else:
        dt = pd.Series([0.2] * len(df), index=df.index)
        dt.iloc[0] = 0.0

    speed_mph = df[speed_col] * KPH_TO_MPH
    return float((speed_mph * dt / 3600.0).sum())
