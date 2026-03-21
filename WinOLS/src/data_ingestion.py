"""
OBD CSV log parsing and run summarization.

Parses raw Raspberry Pi OBD logger CSV files into RunResult objects
suitable for reporting to the Bayesian optimizer.

Expected CSV format (from obd_logger.py):
    RUN_ID,TIME_ISO,RPM,SPEED_KPH,LOAD_PCT,THROTTLE_PCT,STFT1_PCT,LTFT1_PCT,MAF_gps

Optional columns (used when present):
    COOLANT_TEMP_C, INTAKE_TEMP_C, TIMING_ADVANCE, COMMANDED_EQUIV_RATIO,
    CATALYST_TEMP_C, FUEL_LEVEL_PCT, BAROMETRIC_PRESSURE
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd

from .models import CalibrationOffset, RunResult
from .mpg_calculator import route_average_mpg, compute_distance_miles

logger = logging.getLogger(__name__)


# ---- Unit conversion helpers ----------------------------------------

def celsius_to_fahrenheit(c: float) -> float:
    return c * 9.0 / 5.0 + 32.0


def series_c_to_f(series: pd.Series) -> pd.Series:
    return series * 9.0 / 5.0 + 32.0


# ---- Constants for knock proxy ----------------------------------------

KNOCK_TIMING_DROP_DEG: float = 2.0     # deg drop from rolling mean = potential knock
KNOCK_ROLLING_WINDOW_S: float = 30.0   # rolling window for timing mean
DEFAULT_SAMPLE_RATE_HZ: float = 5.0    # 5 Hz logger


# ---- Core parsing -------------------------------------------------------

def parse_obd_csv(filepath: str) -> pd.DataFrame:
    """
    Read a raw OBD CSV log from the Raspberry Pi logger.

    Performs basic cleaning:
      - Drops rows with null SPEED_KPH or MAF_gps
      - Parses TIME_ISO to datetime
      - Ensures numeric types for sensor columns

    Args:
        filepath: Path to the CSV file.

    Returns:
        Cleaned DataFrame with standardized column names.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required columns are missing.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"OBD log not found: {filepath}")

    df = pd.read_csv(filepath, low_memory=False)
    logger.info(f"Loaded {len(df)} rows from {filepath.name}")

    # ---- Validate required columns ----
    required_cols = {"SPEED_KPH", "MAF_gps"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    # ---- Parse timestamps ----
    if "TIME_ISO" in df.columns:
        df["TIME_ISO"] = pd.to_datetime(df["TIME_ISO"], errors="coerce")
        n_bad_ts = df["TIME_ISO"].isna().sum()
        if n_bad_ts > 0:
            logger.warning(f"{n_bad_ts} rows have unparseable timestamps — will be dropped.")
        df = df.dropna(subset=["TIME_ISO"])
        df = df.sort_values("TIME_ISO").reset_index(drop=True)

    # ---- Coerce numerics ----
    numeric_cols = [
        "RPM", "SPEED_KPH", "LOAD_PCT", "THROTTLE_PCT",
        "STFT1_PCT", "LTFT1_PCT", "MAF_gps",
        "COOLANT_TEMP_C", "INTAKE_TEMP_C", "TIMING_ADVANCE",
        "COMMANDED_EQUIV_RATIO", "CATALYST_TEMP_C",
        "FUEL_LEVEL_PCT", "BAROMETRIC_PRESSURE",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ---- Drop rows missing critical measurements ----
    before = len(df)
    df = df.dropna(subset=["SPEED_KPH", "MAF_gps"])
    after = len(df)
    if before != after:
        logger.info(f"Dropped {before - after} rows with null SPEED_KPH or MAF_gps.")

    # ---- Clamp obviously bad values ----
    df["SPEED_KPH"] = df["SPEED_KPH"].clip(lower=0.0, upper=300.0)
    df["MAF_gps"] = df["MAF_gps"].clip(lower=0.0, upper=500.0)
    if "RPM" in df.columns:
        df["RPM"] = df["RPM"].clip(lower=0.0, upper=9000.0)

    logger.info(f"Parsed {len(df)} clean rows from {filepath.name}")
    return df


def _compute_knock_proxy(df: pd.DataFrame, sample_rate_hz: float = DEFAULT_SAMPLE_RATE_HZ) -> int:
    """
    Estimate knock events via timing retard heuristic.

    Method: For each row, compare TIMING_ADVANCE to a 30-second rolling mean.
    If timing drops > KNOCK_TIMING_DROP_DEG below the rolling mean, flag as knock.

    This is a proxy because the N14 has no knock PID accessible via generic OBD-II.
    The ECU retards timing when it detects knock via its internal sensor, and this
    retard is visible in the TIMING_ADVANCE PID.

    Args:
        df:             DataFrame with TIMING_ADVANCE column (degrees BTDC).
        sample_rate_hz: Logger sample rate in Hz (default 5 Hz).

    Returns:
        Count of knock-proxy events.
    """
    if "TIMING_ADVANCE" not in df.columns:
        logger.warning("TIMING_ADVANCE column not found; knock proxy = 0.")
        return 0

    timing = df["TIMING_ADVANCE"].dropna()
    if len(timing) < 5:
        return 0

    window_rows = max(3, int(KNOCK_ROLLING_WINDOW_S * sample_rate_hz))
    rolling_mean = timing.rolling(window=window_rows, min_periods=3, center=True).mean()

    # Knock event: timing drops > threshold below rolling mean
    drop = rolling_mean - timing
    knock_events = (drop > KNOCK_TIMING_DROP_DEG).sum()
    return int(knock_events)


def _infer_run_id(df: pd.DataFrame, filepath: Path) -> str:
    """Extract RUN_ID from data or derive from filename."""
    if "RUN_ID" in df.columns and not df["RUN_ID"].isna().all():
        val = df["RUN_ID"].iloc[0]
        if pd.notna(val):
            return str(val)
    # Fallback to stem of filename
    return filepath.stem


def _infer_sample_rate(df: pd.DataFrame) -> float:
    """Estimate logger sample rate from timestamp deltas."""
    if "TIME_ISO" not in df.columns or len(df) < 10:
        return DEFAULT_SAMPLE_RATE_HZ
    dts = pd.to_datetime(df["TIME_ISO"]).diff().dt.total_seconds().dropna()
    median_dt = dts.median()
    if median_dt <= 0:
        return DEFAULT_SAMPLE_RATE_HZ
    return 1.0 / median_dt


# ---- Main public function -----------------------------------------------

def compute_run_summary(
    df: pd.DataFrame,
    run_id: Optional[str] = None,
    phase: str = "A1",
    calibration: Optional[CalibrationOffset] = None,
    min_speed_kph: float = 10.0,
) -> RunResult:
    """
    Convert a parsed OBD DataFrame into a RunResult summary.

    Steps:
      1. Filter out idle/low-speed rows (< min_speed_kph)
      2. Compute MAF-based route-average MPG
      3. Compute knock proxy count
      4. Convert temperatures to Fahrenheit
      5. Compute route statistics (distance, duration)
      6. Return fully-populated RunResult

    Args:
        df:            Cleaned DataFrame from parse_obd_csv().
        run_id:        Run identifier (auto-derived from data if None).
        phase:         Experiment phase label (A1, B1, A2, B2, …).
        calibration:   CalibrationOffset used for this run (None = OEM).
        min_speed_kph: Speed threshold for idle filtering.

    Returns:
        RunResult populated with all available metrics.
    """
    filepath_hint = Path("unknown.csv")  # for error messages
    if run_id is None:
        run_id = _infer_run_id(df, filepath_hint)

    # ---- Timestamp ----
    if "TIME_ISO" in df.columns and not df["TIME_ISO"].isna().all():
        ts = pd.to_datetime(df["TIME_ISO"].iloc[0])
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        timestamp = ts.to_pydatetime()
    else:
        timestamp = datetime.now(tz=timezone.utc)

    # ---- Filter idle ----
    moving = df[df["SPEED_KPH"] >= min_speed_kph].copy()
    if len(moving) < 2:
        logger.warning(f"Run {run_id}: fewer than 2 moving rows after idle filter.")
        moving = df.copy()  # use all data rather than fail

    # ---- MPG ----
    route_mpg = route_average_mpg(
        moving,
        speed_col="SPEED_KPH",
        maf_col="MAF_gps",
        lambda_col="COMMANDED_EQUIV_RATIO" if "COMMANDED_EQUIV_RATIO" in moving.columns else None,
        min_speed_kph=min_speed_kph,
    )

    # ---- Distance and duration ----
    distance_miles = compute_distance_miles(moving, speed_col="SPEED_KPH")
    if "TIME_ISO" in moving.columns and len(moving) >= 2:
        times = pd.to_datetime(moving["TIME_ISO"])
        duration_s = (times.iloc[-1] - times.iloc[0]).total_seconds()
    else:
        # Assume 5 Hz
        duration_s = len(moving) * (1.0 / DEFAULT_SAMPLE_RATE_HZ)

    # ---- Engine metrics (moving averages) ----
    avg_load = float(moving["LOAD_PCT"].mean()) if "LOAD_PCT" in moving.columns else 0.0
    avg_timing = float(moving["TIMING_ADVANCE"].mean()) if "TIMING_ADVANCE" in moving.columns else 0.0
    avg_stft = float(moving["STFT1_PCT"].mean()) if "STFT1_PCT" in moving.columns else 0.0
    avg_ltft = float(moving["LTFT1_PCT"].mean()) if "LTFT1_PCT" in moving.columns else 0.0

    # ---- Lambda ----
    if "COMMANDED_EQUIV_RATIO" in moving.columns:
        avg_lambda = float(moving["COMMANDED_EQUIV_RATIO"].mean())
    else:
        # Estimate from fuel trims: lambda ≈ 1 / (1 + (STFT + LTFT) / 100)
        combined_trim = (avg_stft + avg_ltft) / 100.0
        avg_lambda = 1.0 / (1.0 + combined_trim) if combined_trim > -1.0 else 1.0

    # ---- Temperatures (convert C → F if needed) ----
    if "COOLANT_TEMP_C" in moving.columns:
        max_coolant_f = float(celsius_to_fahrenheit(moving["COOLANT_TEMP_C"].max()))
    else:
        max_coolant_f = 195.0  # assume normal operating temp if not logged

    if "CATALYST_TEMP_C" in moving.columns:
        max_catalyst_f = float(celsius_to_fahrenheit(moving["CATALYST_TEMP_C"].max()))
    else:
        max_catalyst_f = 1200.0  # conservative estimate if not logged

    # ---- Ambient temp ----
    ambient_f: Optional[float] = None
    if "INTAKE_TEMP_C" in moving.columns:
        # Use min intake temp as ambient proxy (before heat soak)
        ambient_f = float(celsius_to_fahrenheit(moving["INTAKE_TEMP_C"].min()))

    # ---- Knock proxy ----
    sample_rate = _infer_sample_rate(df)
    knock_count = _compute_knock_proxy(moving, sample_rate_hz=sample_rate)

    result = RunResult(
        run_id=run_id,
        phase=phase,
        timestamp=timestamp,
        route_avg_mpg=round(route_mpg, 3),
        avg_engine_load=round(avg_load, 2),
        avg_timing_advance=round(avg_timing, 2),
        avg_stft=round(avg_stft, 3),
        avg_ltft=round(avg_ltft, 3),
        max_coolant_temp_f=round(max_coolant_f, 1),
        max_catalyst_temp_f=round(max_catalyst_f, 1),
        knock_proxy_count=knock_count,
        avg_lambda=round(avg_lambda, 4),
        ambient_temp_f=round(ambient_f, 1) if ambient_f is not None else None,
        duration_s=round(duration_s, 1),
        distance_miles=round(distance_miles, 3),
        calibration=calibration,
    )
    logger.info(f"Run {run_id}: {result}")
    return result


def ingest_file(
    filepath: str,
    run_id: Optional[str] = None,
    phase: str = "A1",
    calibration: Optional[CalibrationOffset] = None,
    min_speed_kph: float = 10.0,
) -> RunResult:
    """
    One-call convenience: parse CSV file and return RunResult.

    Combines parse_obd_csv() + compute_run_summary() into a single call.
    """
    df = parse_obd_csv(filepath)
    if run_id is None:
        run_id = _infer_run_id(df, Path(filepath))
    return compute_run_summary(df, run_id=run_id, phase=phase, calibration=calibration,
                                min_speed_kph=min_speed_kph)
