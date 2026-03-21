"""
Tests for src/mpg_calculator.py

Tests cover:
  - instant_mpg formula correctness
  - route_average_mpg with synthetic data
  - Edge cases (zero MAF, zero speed, idle filtering)
  - validate_against_fuel_level cross-check
  - compute_distance_miles integration
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.mpg_calculator import (
    instant_mpg,
    route_average_mpg,
    validate_against_fuel_level,
    compute_distance_miles,
    STOICH_AFR,
    GASOLINE_DENSITY_G_PER_GAL,
    KPH_TO_MPH,
)


# ---- Fixtures -----------------------------------------------------------

def make_cruise_df(
    speed_kph: float = 100.0,
    maf_gps: float = 22.0,
    n_rows: int = 300,
    sample_rate_hz: float = 5.0,
    lambda_val: float = 1.0,
) -> pd.DataFrame:
    """Create a synthetic steady-state cruise DataFrame."""
    start_time = datetime(2024, 3, 1, 10, 0, 0)
    dt = timedelta(seconds=1.0 / sample_rate_hz)
    times = [start_time + dt * i for i in range(n_rows)]

    rng = np.random.default_rng(42)
    speeds = rng.normal(speed_kph, 2.0, n_rows).clip(min=0)
    mafs = rng.normal(maf_gps, 0.5, n_rows).clip(min=0.1)
    lambdas = rng.normal(lambda_val, 0.01, n_rows).clip(0.9, 1.1)

    return pd.DataFrame({
        "RUN_ID": "test_run",
        "TIME_ISO": [t.isoformat() for t in times],
        "RPM": rng.normal(2500, 50, n_rows).clip(600, 8000),
        "SPEED_KPH": speeds,
        "LOAD_PCT": rng.normal(60, 3, n_rows).clip(0, 100),
        "THROTTLE_PCT": rng.normal(20, 2, n_rows).clip(0, 100),
        "STFT1_PCT": rng.normal(2.0, 1.0, n_rows),
        "LTFT1_PCT": rng.normal(9.0, 0.5, n_rows),
        "MAF_gps": mafs,
        "COMMANDED_EQUIV_RATIO": lambdas,
        "COOLANT_TEMP_C": rng.normal(90, 2, n_rows),
        "TIMING_ADVANCE": rng.normal(27, 1, n_rows),
    })


# ---- instant_mpg tests --------------------------------------------------

class TestInstantMpg:

    def test_formula_stoich(self):
        """Verify formula: MPG = speed_mph * AFR * density / (MAF * 3600)"""
        speed_kph = 100.0
        maf_gps = 22.0
        result = instant_mpg(speed_kph, maf_gps, lambda_val=1.0)
        speed_mph = speed_kph * KPH_TO_MPH
        expected = speed_mph * STOICH_AFR * GASOLINE_DENSITY_G_PER_GAL / (maf_gps * 3600.0)
        assert abs(result - expected) < 0.001

    def test_zero_speed_returns_zero(self):
        assert instant_mpg(0.0, 22.0) == 0.0

    def test_zero_maf_returns_zero(self):
        assert instant_mpg(100.0, 0.0) == 0.0

    def test_negative_maf_returns_zero(self):
        assert instant_mpg(100.0, -1.0) == 0.0

    def test_negative_speed_returns_zero(self):
        assert instant_mpg(-10.0, 22.0) == 0.0

    def test_lambda_lean_increases_mpg(self):
        """Running lean (λ > 1.0) should improve estimated MPG."""
        base = instant_mpg(100.0, 22.0, lambda_val=1.0)
        lean = instant_mpg(100.0, 22.0, lambda_val=1.02)
        assert lean > base

    def test_lambda_rich_decreases_mpg(self):
        """Running rich (λ < 1.0) should decrease estimated MPG."""
        base = instant_mpg(100.0, 22.0, lambda_val=1.0)
        rich = instant_mpg(100.0, 22.0, lambda_val=0.90)
        assert rich < base

    def test_highway_typical_range(self):
        """Highway cruise at 100 KPH, MAF ~22 g/s should give ~25-35 MPG."""
        result = instant_mpg(100.0, 22.0)
        assert 20.0 < result < 45.0, f"Expected 20-45 MPG, got {result:.1f}"

    def test_higher_speed_proportional(self):
        """MPG scales proportionally with speed at fixed MAF."""
        mpg1 = instant_mpg(80.0, 20.0)
        mpg2 = instant_mpg(160.0, 20.0)
        ratio = mpg2 / mpg1
        assert abs(ratio - 2.0) < 0.01  # Should be exactly 2x


# ---- route_average_mpg tests --------------------------------------------

class TestRouteAverageMpg:

    def test_steady_cruise_sensible_range(self):
        """Steady highway cruise should yield ~25-35 MPG."""
        df = make_cruise_df(speed_kph=100.0, maf_gps=22.0)
        result = route_average_mpg(df, min_speed_kph=10.0)
        assert 22.0 < result < 40.0, f"Expected 22-40 MPG, got {result:.2f}"

    def test_route_method_vs_mean_of_instants(self):
        """
        Total-distance/total-fuel should differ from mean(instant_mpg).
        The route method is more accurate (avoids harmonic mean distortion).
        """
        df = make_cruise_df()
        route_mpg = route_average_mpg(df, lambda_col=None)
        # Compute mean of instants for comparison
        speed_mph = df["SPEED_KPH"] * KPH_TO_MPH
        instant_vals = speed_mph * STOICH_AFR * GASOLINE_DENSITY_G_PER_GAL / (df["MAF_gps"] * 3600.0)
        mean_instant = instant_vals[df["SPEED_KPH"] >= 10.0].mean()
        # They shouldn't be identical — route method is different calculation
        # But should be in same ballpark
        assert abs(route_mpg - mean_instant) / mean_instant < 0.15  # within 15%

    def test_idle_filtering(self):
        """Rows below min_speed_kph should be excluded."""
        df = make_cruise_df(speed_kph=100.0, n_rows=300)
        # Add 50 idle rows
        idle_rows = pd.DataFrame({
            "TIME_ISO": ["2024-03-01T09:00:00"] * 50,
            "SPEED_KPH": [5.0] * 50,
            "MAF_gps": [2.0] * 50,  # High MAF at idle would skew results
            "COMMANDED_EQUIV_RATIO": [1.0] * 50,
        })
        df_with_idle = pd.concat([idle_rows, df], ignore_index=True)

        mpg_filtered = route_average_mpg(df_with_idle, min_speed_kph=10.0)
        mpg_unfiltered = route_average_mpg(df_with_idle, min_speed_kph=0.0)
        # With idle (high MAF, low speed), unfiltered should be lower
        assert mpg_filtered > mpg_unfiltered

    def test_empty_after_filter_returns_zero(self):
        """All rows below min_speed → should return 0.0, not crash."""
        df = make_cruise_df(speed_kph=5.0, n_rows=50)
        result = route_average_mpg(df, min_speed_kph=10.0)
        assert result == 0.0

    def test_missing_required_column_raises(self):
        """Missing MAF_gps column should raise ValueError."""
        df = make_cruise_df()
        df_no_maf = df.drop(columns=["MAF_gps"])
        with pytest.raises(ValueError, match="MAF_gps"):
            route_average_mpg(df_no_maf)

    def test_lambda_correction_applied(self):
        """Lambda > 1.0 should increase MPG vs lambda = 1.0."""
        df_stoich = make_cruise_df(lambda_val=1.0)
        df_lean = make_cruise_df(lambda_val=1.03)
        mpg_stoich = route_average_mpg(df_stoich, lambda_col="COMMANDED_EQUIV_RATIO")
        mpg_lean = route_average_mpg(df_lean, lambda_col="COMMANDED_EQUIV_RATIO")
        assert mpg_lean > mpg_stoich

    def test_no_lambda_col_fallback(self):
        """Should work without COMMANDED_EQUIV_RATIO column."""
        df = make_cruise_df()
        df_no_lambda = df.drop(columns=["COMMANDED_EQUIV_RATIO"])
        result = route_average_mpg(df_no_lambda, lambda_col=None)
        assert result > 0.0

    def test_uniform_dt_fallback(self):
        """Without TIME_ISO, should fall back to 0.2s uniform intervals."""
        df = make_cruise_df()
        df_no_time = df.drop(columns=["TIME_ISO"])
        result = route_average_mpg(df_no_time, lambda_col=None)
        assert result > 0.0


# ---- validate_against_fuel_level ----------------------------------------

class TestValidateAgainstFuelLevel:

    def test_consistent_readings(self):
        """MAF-derived and tank-derived should agree within 15% for realistic numbers."""
        # If we used ~1 gallon on a 30-mile run, that's 30 MPG
        result = validate_against_fuel_level(
            start_level_pct=50.0,
            end_level_pct=42.4,  # ~1 gallon drop (7.6% × 13.2 gal ≈ 1.0 gal)
            distance_miles=30.0,
            calculated_mpg=30.0,
        )
        assert result["agreement"] is True
        assert abs(result["tank_mpg"] - 30.0) < 5.0  # within 5 MPG

    def test_no_fuel_drop_handled(self):
        """Zero fuel drop (sensor resolution limit) should return NaN cleanly."""
        result = validate_against_fuel_level(
            start_level_pct=50.0,
            end_level_pct=50.0,  # No change detected
            distance_miles=25.0,
            calculated_mpg=28.0,
        )
        assert result["agreement"] is False
        assert "no fuel level drop" in result["note"].lower()

    def test_large_discrepancy_not_agreement(self):
        """Very different values should not agree."""
        result = validate_against_fuel_level(
            start_level_pct=50.0,
            end_level_pct=35.0,  # 2 gallons used → 12.5 MPG at 25 miles
            distance_miles=25.0,
            calculated_mpg=40.0,  # But MAF says 40 MPG
        )
        assert result["agreement"] is False


# ---- compute_distance_miles ---------------------------------------------

class TestComputeDistanceMiles:

    def test_constant_speed(self):
        """60 MPH for 1 hour = 60 miles."""
        speed_kph = 96.5606  # ≈ 60 MPH
        n_samples = 3600 * 5  # 1 hour at 5 Hz
        start = datetime(2024, 1, 1, 0, 0, 0)
        times = [start + timedelta(seconds=i * 0.2) for i in range(n_samples)]
        df = pd.DataFrame({
            "TIME_ISO": [t.isoformat() for t in times],
            "SPEED_KPH": [speed_kph] * n_samples,
        })
        dist = compute_distance_miles(df)
        assert abs(dist - 60.0) < 1.0  # within 1 mile

    def test_zero_speed_zero_distance(self):
        df = make_cruise_df(speed_kph=0.0, n_rows=100)
        dist = compute_distance_miles(df)
        assert dist == pytest.approx(0.0, abs=0.01)
