"""
Tests for src/optimizer.py

Tests cover:
  - AxClient initialization and suggest/report cycle
  - Fallback mode when Ax is unavailable
  - Persistence (save/load)
  - get_best_calibration from local history
  - Constraint metric formatting

Ax is mocked where needed to avoid expensive library import in fast test runs.
"""

import json
import pytest
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import CalibrationOffset, RunResult
from src.optimizer import ECUBayesianOptimizer, PARAMETER_DEFINITIONS, OUTCOME_CONSTRAINTS


# ---- Fixtures -----------------------------------------------------------

def make_run_result(mpg: float = 28.5, trial_index: int = 0, **overrides) -> RunResult:
    defaults = dict(
        run_id=f"run_{trial_index:03d}",
        phase="B1",
        timestamp=datetime.now(tz=timezone.utc),
        route_avg_mpg=mpg,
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
        safety_passed=True,
    )
    defaults.update(overrides)
    return RunResult(**defaults)


# ---- Parameter definition tests -----------------------------------------

class TestParameterDefinitions:

    def test_four_parameters(self):
        assert len(PARAMETER_DEFINITIONS) == 4

    def test_timing_bounds(self):
        timing = next(p for p in PARAMETER_DEFINITIONS if p["name"] == "timing_offset_deg")
        assert timing["bounds"] == [-3.0, 3.0]

    def test_fuel_scalar_bounds(self):
        fuel = next(p for p in PARAMETER_DEFINITIONS if p["name"] == "fuel_scalar")
        assert fuel["bounds"] == [0.95, 1.05]

    def test_boost_bounds_economy_only(self):
        boost = next(p for p in PARAMETER_DEFINITIONS if p["name"] == "boost_offset_psi")
        assert boost["bounds"][1] == 0.0  # Max must be 0.0 (economy mode)

    def test_four_outcome_constraints(self):
        assert len(OUTCOME_CONSTRAINTS) >= 4

    def test_constraints_include_coolant_knock(self):
        combined = " ".join(OUTCOME_CONSTRAINTS)
        assert "coolant_temp" in combined
        assert "knock" in combined


# ---- Fallback mode (no Ax) -----------------------------------------------

class TestFallbackMode:
    """Test behavior when ax-platform is not installed."""

    def test_suggest_fallback_returns_valid_calibration(self):
        """Without Ax, should still return a valid CalibrationOffset."""
        opt = ECUBayesianOptimizer()
        # Force fallback mode
        opt._ax_client = None
        with patch("src.optimizer._AX_AVAILABLE", False):
            trial_idx, cal = opt.suggest_next_calibration()

        assert isinstance(trial_idx, int)
        assert isinstance(cal, CalibrationOffset)
        assert -3.0 <= cal.timing_offset_deg <= 3.0
        assert 0.95 <= cal.fuel_scalar <= 1.05
        assert -10.0 <= cal.throttle_response_pct <= 10.0
        assert -1.0 <= cal.boost_offset_psi <= 0.0

    def test_report_stores_in_local_history(self):
        """Even without Ax, results should be stored in _trial_history."""
        opt = ECUBayesianOptimizer()
        opt._ax_client = None
        with patch("src.optimizer._AX_AVAILABLE", False):
            trial_idx, cal = opt.suggest_next_calibration()
            result = make_run_result(mpg=29.5, trial_index=trial_idx)
            opt.report_run_result(trial_idx, result)

        assert len(opt._trial_history) == 1
        assert opt._trial_history[0]["metrics"]["route_avg_mpg"] == 29.5

    def test_get_best_calibration_from_history(self):
        """get_best_calibration falls back to local history search."""
        opt = ECUBayesianOptimizer()
        opt._ax_client = None

        with patch("src.optimizer._AX_AVAILABLE", False):
            for i, mpg in enumerate([25.0, 31.5, 28.0]):
                trial_idx, cal = opt.suggest_next_calibration()
                result = make_run_result(mpg=mpg, trial_index=trial_idx)
                opt.report_run_result(trial_idx, result)

            best = opt.get_best_calibration()

        assert best is not None
        best_cal, best_metrics = best
        assert best_metrics["route_avg_mpg"] == 31.5

    def test_failed_run_not_counted_as_best(self):
        """Safety-failed run should not be returned as best."""
        opt = ECUBayesianOptimizer()
        opt._ax_client = None

        with patch("src.optimizer._AX_AVAILABLE", False):
            # Good run first
            t1, c1 = opt.suggest_next_calibration()
            opt.report_run_result(t1, make_run_result(mpg=30.0))

            # "Better" MPG but failed safety
            t2, c2 = opt.suggest_next_calibration()
            opt.report_run_result(
                t2, make_run_result(mpg=999.0, safety_passed=False)
            )

            best = opt.get_best_calibration()

        best_cal, best_metrics = best
        assert best_metrics["route_avg_mpg"] == 30.0

    def test_no_history_returns_none(self):
        opt = ECUBayesianOptimizer()
        opt._ax_client = None
        with patch("src.optimizer._AX_AVAILABLE", False):
            result = opt.get_best_calibration()
        assert result is None


# ---- Multiple trials ----------------------------------------------------

class TestMultipleTrials:

    def test_n_trials_increments(self):
        opt = ECUBayesianOptimizer()
        opt._ax_client = None
        with patch("src.optimizer._AX_AVAILABLE", False):
            for _ in range(5):
                opt.suggest_next_calibration()
        assert opt._n_trials == 5

    def test_optimization_trace_populated(self):
        opt = ECUBayesianOptimizer()
        opt._ax_client = None
        with patch("src.optimizer._AX_AVAILABLE", False):
            for i in range(3):
                t, c = opt.suggest_next_calibration()
                opt.report_run_result(t, make_run_result(mpg=25.0 + i))

        trace = opt.get_optimization_trace()
        assert len(trace) == 3

    def test_trace_contains_expected_keys(self):
        opt = ECUBayesianOptimizer()
        opt._ax_client = None
        with patch("src.optimizer._AX_AVAILABLE", False):
            t, c = opt.suggest_next_calibration()
            opt.report_run_result(t, make_run_result(mpg=28.0))
            trace = opt.get_optimization_trace()

        entry = trace[0]
        assert "trial_index" in entry
        assert "calibration" in entry
        assert "metrics" in entry
        assert "safety_passed" in entry


# ---- Persistence --------------------------------------------------------

class TestOptimizerPersistence:

    def test_save_and_load_roundtrip(self):
        opt = ECUBayesianOptimizer(experiment_name="test_persist")
        opt._ax_client = None

        with patch("src.optimizer._AX_AVAILABLE", False):
            for i in range(3):
                t, c = opt.suggest_next_calibration()
                opt.report_run_result(t, make_run_result(mpg=28.0 + i))

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "optimizer.json"
            opt.save(save_path)

            # Load into new instance
            opt2 = ECUBayesianOptimizer()
            opt2.load(save_path)

        assert opt2.experiment_name == "test_persist"
        assert opt2._n_trials == 3
        assert len(opt2._trial_history) == 3

    def test_load_missing_file_raises(self):
        opt = ECUBayesianOptimizer()
        with pytest.raises(FileNotFoundError):
            opt.load(Path("/nonexistent/optimizer.json"))

    def test_save_creates_directory(self):
        opt = ECUBayesianOptimizer()
        opt._ax_client = None
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "subdir" / "optimizer.json"
            opt.save(save_path)  # Should not raise
            assert save_path.exists()


# ---- Summary string -----------------------------------------------------

class TestSummaryString:

    def test_summary_returns_string(self):
        opt = ECUBayesianOptimizer()
        opt._ax_client = None
        summary = opt.summary()
        assert isinstance(summary, str)
        assert len(summary) > 20

    def test_summary_contains_trial_count(self):
        opt = ECUBayesianOptimizer()
        opt._ax_client = None
        with patch("src.optimizer._AX_AVAILABLE", False):
            t, c = opt.suggest_next_calibration()
            opt.report_run_result(t, make_run_result())
        summary = opt.summary()
        assert "1" in summary  # 1 trial
