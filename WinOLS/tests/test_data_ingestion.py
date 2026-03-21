"""
Tests for src/data_ingestion.py

Tests cover:
  - CSV parsing (standard and edge cases)
  - Knock proxy calculation
  - run summary computation
  - Unit conversions
  - ingest_file integration
"""

import pytest
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_ingestion import (
    parse_obd_csv,
    compute_run_summary,
    ingest_file,
    celsius_to_fahrenheit,
    _compute_knock_proxy,
)
from src.models import CalibrationOffset, RunResult


# ---- Unit conversion tests -----------------------------------------------

class TestCelsiusToFahrenheit:

    def test_boiling_point(self):
        assert abs(celsius_to_fahrenheit(100.0) - 212.0) < 0.001

    def test_freezing_point(self):
        assert abs(celsius_to_fahrenheit(0.0) - 32.0) < 0.001

    def test_body_temp(self):
        assert abs(celsius_to_fahrenheit(37.0) - 98.6) < 0.01

    def test_normal_coolant(self):
        # 90°C = 194°F
        assert abs(celsius_to_fahrenheit(90.0) - 194.0) < 0.01


# ---- CSV parsing tests ---------------------------------------------------

def make_csv_content(n_rows: int = 60, include_optional: bool = True) -> str:
    """Generate minimal valid CSV content."""
    rng = np.random.default_rng(123)
    start = datetime(2024, 3, 1, 10, 0, 0)
    rows = []

    header = "RUN_ID,TIME_ISO,RPM,SPEED_KPH,LOAD_PCT,THROTTLE_PCT,STFT1_PCT,LTFT1_PCT,MAF_gps"
    if include_optional:
        header += ",COOLANT_TEMP_C,INTAKE_TEMP_C,TIMING_ADVANCE,COMMANDED_EQUIV_RATIO,CATALYST_TEMP_C"
    rows.append(header)

    for i in range(n_rows):
        t = (start + timedelta(milliseconds=i * 200)).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3]
        speed = float(max(10.0, float(rng.normal(100, 5))))
        maf = float(max(1.0, float(rng.normal(22, 1))))
        row = f"test_run_001,{t},{rng.integers(2000,3000)},{speed:.1f},{rng.normal(60,5):.1f},{rng.normal(20,3):.1f},{rng.normal(2,1):.2f},{rng.normal(9,0.5):.2f},{maf:.2f}"
        if include_optional:
            row += f",{rng.normal(90,2):.1f},{rng.normal(25,3):.1f},{rng.normal(27,1):.1f},{rng.normal(1.0,0.01):.4f},{rng.normal(450,20):.1f}"
        rows.append(row)

    return "\n".join(rows)


@pytest.fixture
def sample_csv_file(tmp_path):
    """Write sample CSV to temp file and return path."""
    csv_path = tmp_path / "test_run.csv"
    csv_path.write_text(make_csv_content(n_rows=100))
    return str(csv_path)


@pytest.fixture
def minimal_csv_file(tmp_path):
    """CSV with only required columns."""
    csv_path = tmp_path / "minimal_run.csv"
    csv_path.write_text(make_csv_content(n_rows=50, include_optional=False))
    return str(csv_path)


class TestParseObdCsv:

    def test_returns_dataframe(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        assert isinstance(df, pd.DataFrame)

    def test_row_count_reasonable(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        assert len(df) > 90  # Some rows may be dropped, but most should survive

    def test_required_columns_present(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        assert "SPEED_KPH" in df.columns
        assert "MAF_gps" in df.columns

    def test_timestamps_parsed(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        assert "TIME_ISO" in df.columns
        assert pd.api.types.is_datetime64_any_dtype(df["TIME_ISO"])

    def test_sorted_by_time(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        times = df["TIME_ISO"].values
        assert all(times[i] <= times[i + 1] for i in range(len(times) - 1))

    def test_no_negative_maf(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        assert (df["MAF_gps"] >= 0).all()

    def test_no_negative_speed(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        assert (df["SPEED_KPH"] >= 0).all()

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            parse_obd_csv("/nonexistent/file.csv")

    def test_missing_required_column_raises(self, tmp_path):
        bad_csv = tmp_path / "bad.csv"
        bad_csv.write_text("RUN_ID,TIME_ISO,RPM\ntest,2024-01-01,2000")
        with pytest.raises(ValueError, match="SPEED_KPH"):
            parse_obd_csv(str(bad_csv))

    def test_minimal_csv_works(self, minimal_csv_file):
        df = parse_obd_csv(minimal_csv_file)
        assert len(df) > 0

    def test_numeric_columns_are_float(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        assert pd.api.types.is_float_dtype(df["SPEED_KPH"])
        assert pd.api.types.is_float_dtype(df["MAF_gps"])

    def test_extreme_values_clamped(self, tmp_path):
        """Outlier values (e.g., RPM=99999) should be clamped."""
        csv_path = tmp_path / "extreme.csv"
        csv_path.write_text(
            "RUN_ID,TIME_ISO,RPM,SPEED_KPH,MAF_gps\n"
            "test,2024-01-01T10:00:00,99999,500,22.0\n"
            "test,2024-01-01T10:00:01,2500,100,22.0\n"
        )
        df = parse_obd_csv(str(csv_path))
        assert df["SPEED_KPH"].max() <= 300.0


# ---- Knock proxy tests ---------------------------------------------------

class TestComputeKnockProxy:

    def _make_timing_series(self, base: float = 27.0, n: int = 300, rng_seed: int = 0):
        rng = np.random.default_rng(rng_seed)
        return pd.DataFrame({
            "TIMING_ADVANCE": rng.normal(base, 0.5, n)
        })

    def test_no_knock_clean_signal(self):
        df = self._make_timing_series(base=27.0)
        count = _compute_knock_proxy(df)
        assert count == 0

    def test_knock_detected_on_drop(self):
        """Inject a clear timing retard event."""
        base_timing = 27.0
        timing = [base_timing] * 150 + [base_timing - 5.0] * 10 + [base_timing] * 140
        df = pd.DataFrame({"TIMING_ADVANCE": timing})
        count = _compute_knock_proxy(df, sample_rate_hz=5.0)
        assert count > 0

    def test_no_timing_column_returns_zero(self):
        df = pd.DataFrame({"MAF_gps": [22.0] * 100})
        count = _compute_knock_proxy(df)
        assert count == 0

    def test_small_data_returns_zero(self):
        df = pd.DataFrame({"TIMING_ADVANCE": [27.0, 26.5, 27.1]})
        count = _compute_knock_proxy(df)
        assert count == 0


# ---- compute_run_summary tests -------------------------------------------

class TestComputeRunSummary:

    def test_returns_run_result(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        result = compute_run_summary(df, run_id="r1", phase="A1")
        assert isinstance(result, RunResult)

    def test_mpg_positive(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        result = compute_run_summary(df)
        assert result.route_avg_mpg > 0.0

    def test_run_id_set(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        result = compute_run_summary(df, run_id="my_run_id")
        assert result.run_id == "my_run_id"

    def test_phase_preserved(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        result = compute_run_summary(df, phase="B1")
        assert result.phase == "B1"

    def test_calibration_attached(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        cal = CalibrationOffset(timing_offset_deg=1.5)
        result = compute_run_summary(df, calibration=cal)
        assert result.calibration is not None
        assert result.calibration.timing_offset_deg == 1.5

    def test_temperature_in_fahrenheit(self, sample_csv_file):
        """coolant and catalyst temps should be in °F, not °C."""
        df = parse_obd_csv(sample_csv_file)
        result = compute_run_summary(df)
        # 90°C coolant → 194°F. If column is present, result should be ~194°F
        assert result.max_coolant_temp_f > 100.0  # Definitely not in Celsius range

    def test_distance_miles_positive(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        result = compute_run_summary(df)
        assert result.distance_miles > 0.0

    def test_duration_positive(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        result = compute_run_summary(df)
        assert result.duration_s > 0.0

    def test_avg_ltft_abs_computed(self, sample_csv_file):
        df = parse_obd_csv(sample_csv_file)
        result = compute_run_summary(df)
        assert result.avg_ltft_abs == pytest.approx(abs(result.avg_ltft), abs=0.001)


# ---- ingest_file integration test ----------------------------------------

class TestIngestFile:

    def test_returns_run_result(self, sample_csv_file):
        result = ingest_file(sample_csv_file, run_id="integration_test", phase="A1")
        assert isinstance(result, RunResult)
        assert result.run_id == "integration_test"

    def test_ingest_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            ingest_file("/no/such/file.csv")

    def test_ingest_sample_data_csv(self):
        """Integration test using the project's sample_run.csv."""
        sample_path = Path(__file__).parent.parent / "data" / "sample_run.csv"
        if not sample_path.exists():
            pytest.skip("sample_run.csv not yet generated")
        result = ingest_file(str(sample_path), phase="A1")
        assert result.route_avg_mpg > 15.0
        assert result.distance_miles > 0.1
