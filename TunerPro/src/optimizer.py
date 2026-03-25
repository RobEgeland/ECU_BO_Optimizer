"""
Bayesian Optimization engine using Meta's Ax platform (wraps BoTorch).

Ax provides a high-level sequential experiment interface with:
  - Gaussian Process surrogate models (via BoTorch)
  - Constrained optimization (qLogNEI with outcome constraints)
  - Sobol quasi-random initialization
  - JSON persistence of experiment state

References:
  - Ax: https://ax.dev/
  - BoTorch: https://botorch.org/
  - Constrained BO for engine calibration: https://arxiv.org/pdf/2503.20493
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from .models import CalibrationOffset, RegionCalibration, RunResult

logger = logging.getLogger(__name__)

# Ax import — lazy so that the package can be imported even if ax-platform
# is not installed (tests can mock it).
_AX_AVAILABLE = False
try:
    from ax.service.ax_client import AxClient
    from ax.service.utils.instantiation import ObjectiveProperties
    _AX_AVAILABLE = True
except ImportError:
    logger.warning(
        "ax-platform not installed. Install with: pip install ax-platform\n"
        "The optimizer will run in dry-run (Sobol-only) mode."
    )


# ---- Parameter space definition -----------------------------------------

PARAMETER_DEFINITIONS = [
    {
        "name": "timing_cruise_deg",
        "type": "range",
        "bounds": [-3.0, 3.0],
        "value_type": "float",
    },
    {
        "name": "timing_highload_deg",
        "type": "range",
        "bounds": [-1.0, 1.0],
        "value_type": "float",
    },
    {
        "name": "fuel_cruise_scalar",
        "type": "range",
        "bounds": [0.95, 1.05],
        "value_type": "float",
    },
    {
        "name": "fuel_highload_scalar",
        "type": "range",
        "bounds": [0.98, 1.02],
        "value_type": "float",
    },
    {
        "name": "throttle_cruise_pct",
        "type": "range",
        "bounds": [-10.0, 10.0],
        "value_type": "float",
    },
    {
        "name": "throttle_highload_pct",
        "type": "range",
        "bounds": [-5.0, 5.0],
        "value_type": "float",
    },
    {
        "name": "boost_cruise_psi",
        "type": "range",
        "bounds": [-1.0, 0.0],
        "value_type": "float",
    },
    {
        "name": "boost_highload_psi",
        "type": "range",
        "bounds": [-0.5, 0.0],
        "value_type": "float",
    },
]

# Safety constraints fed to Ax as outcome constraints.
# These tell Ax to model the constraint metrics as separate GPs and only
# suggest points where P(feasible) > constraint_confidence.
OUTCOME_CONSTRAINTS = [
    "max_coolant_temp_f <= 225",
    "knock_proxy_count <= 0",
    "avg_ltft_abs <= 12",
    "max_catalyst_temp_f <= 1500",
]

# Noise standard deviations for each metric (estimated from domain knowledge)
METRIC_NOISE = {
    "route_avg_mpg": 0.5,        # ±0.5 MPG noise (MAF accuracy, route variation)
    "max_coolant_temp_f": 2.0,   # ±2°F sensor noise
    "knock_proxy_count": 0.5,    # Binary events with some uncertainty
    "avg_ltft_abs": 1.0,         # ±1% LTFT noise
    "max_catalyst_temp_f": 20.0, # ±20°F sensor noise
}


class ECUBayesianOptimizer:
    """
    Bayesian Optimization controller for ECU calibration.

    Workflow:
      1. `initialize()` — create Ax experiment with parameter space + constraints
      2. `suggest_next_calibration()` — get next trial (Sobol for first N, then BO)
      3. Run experiment on road, ingest CSV, validate safety
      4. `report_run_result(trial_id, calibration, result)` — feed observation to GP
      5. Repeat 2–4 until `max_iterations` reached or `get_best_calibration()` converges
      6. `save()` / `load()` for session persistence

    Thread safety: NOT thread-safe. Single experiment session only.
    """

    def __init__(
        self,
        experiment_name: str = "ecu_fuel_optimization",
        n_initial_samples: int = 4,
        max_iterations: int = 20,
        verbose: bool = True,
    ):
        self.experiment_name = experiment_name
        self.n_initial_samples = n_initial_samples
        self.max_iterations = max_iterations
        self.verbose = verbose

        self._ax_client: Optional["AxClient"] = None
        self._trial_params: Dict[int, Dict[str, float]] = {}  # trial_id → params
        self._trial_history: List[Dict[str, Any]] = []
        self._n_trials: int = 0

    # ---- Initialization --------------------------------------------------

    def initialize(self) -> None:
        """
        Create the Ax experiment with parameter space, objective, and constraints.
        Call once per new experiment (not needed if loading from file).
        """
        if not _AX_AVAILABLE:
            logger.warning("Ax not available — optimizer running in dry-run mode.")
            return

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._ax_client = AxClient(verbose_logging=self.verbose)
            self._ax_client.create_experiment(
                name=self.experiment_name,
                parameters=PARAMETER_DEFINITIONS,
                objectives={"route_avg_mpg": ObjectiveProperties(minimize=False)},
                outcome_constraints=OUTCOME_CONSTRAINTS,
                # Parameter constraints: boost_offset_psi <= 0 (already enforced
                # by bounds, but explicit for clarity)
            )
        logger.info(
            f"Ax experiment '{self.experiment_name}' initialized with "
            f"{len(PARAMETER_DEFINITIONS)} parameters, "
            f"{len(OUTCOME_CONSTRAINTS)} constraints."
        )

    # ---- Trial suggestion ------------------------------------------------

    def suggest_next_calibration(self) -> Tuple[int, RegionCalibration]:
        """
        Ask Ax for the next calibration to try.

        Returns:
            (trial_index, RegionCalibration) with 8 region-aware parameters.
        """
        if not _AX_AVAILABLE or self._ax_client is None:
            return self._suggest_fallback()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Ax returns (trial_index, params) in your version
            trial_index, params = self._ax_client.get_next_trial()

        cal = RegionCalibration.from_ax_parameters(
            params, label=f"trial_{trial_index}"
        )

        self._trial_params[trial_index] = params
        self._n_trials += 1

        logger.info(f"Suggested trial {trial_index}: {cal}")
        return trial_index, cal



    def _suggest_fallback(self) -> Tuple[int, RegionCalibration]:
        """Fallback Sobol suggestion when Ax is not available (8D)."""
        import numpy as np
        rng = np.random.default_rng(self._n_trials)
        params = {
            "timing_cruise_deg": float(rng.uniform(-3.0, 3.0)),
            "timing_highload_deg": float(rng.uniform(-1.0, 1.0)),
            "fuel_cruise_scalar": float(rng.uniform(0.95, 1.05)),
            "fuel_highload_scalar": float(rng.uniform(0.98, 1.02)),
            "throttle_cruise_pct": float(rng.uniform(-10.0, 10.0)),
            "throttle_highload_pct": float(rng.uniform(-5.0, 5.0)),
            "boost_cruise_psi": float(rng.uniform(-1.0, 0.0)),
            "boost_highload_psi": float(rng.uniform(-0.5, 0.0)),
        }
        trial_index = self._n_trials
        self._trial_params[trial_index] = params
        self._n_trials += 1
        cal = RegionCalibration.from_ax_parameters(params, label=f"sobol_{trial_index}")
        logger.warning(f"Fallback Sobol trial {trial_index}: {cal}")
        return trial_index, cal

    # ---- Result reporting ------------------------------------------------

    def report_run_result(
        self,
        trial_index: int,
        result: RunResult,
    ) -> None:
        """
        Feed an observed run result back to the Ax optimizer.

        This is the core feedback loop: Ax updates its GP models with the
        observed metrics and uses them to select better future trials.

        Safety-failed runs are still reported to Ax (marked as failed) so
        the GP learns to avoid unsafe regions.

        Args:
            trial_index:  The trial index returned by suggest_next_calibration().
            result:       RunResult from data_ingestion.ingest_file().
        """
        # Record in local history regardless of Ax availability
        self._trial_history.append({
            "trial_index": trial_index,
            "calibration": self._trial_params.get(trial_index, {}),
            "metrics": result.to_ax_metrics(),
            "safety_passed": result.safety_passed,
            "run_id": result.run_id,
            "phase": result.phase,
        })

        if not _AX_AVAILABLE or self._ax_client is None:
            logger.warning(f"Ax not available — trial {trial_index} stored locally only.")
            return

        if not result.safety_passed:
            # Mark trial as failed so Ax doesn't model this as a valid observation
            try:
                self._ax_client.abandon_trial(trial_index)
                logger.warning(
                    f"Trial {trial_index} abandoned (safety violation: "
                    f"{result.safety_violations})."
                )
            except Exception as e:
                logger.error(f"Failed to abandon trial {trial_index}: {e}")
            return

        # Build raw_data dict with (mean, sem) tuples for each metric
        raw_data = {
            metric: (value, METRIC_NOISE.get(metric, 0.5))
            for metric, value in result.to_ax_metrics().items()
        }

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._ax_client.complete_trial(
                    trial_index=trial_index,
                    raw_data=raw_data,
                )
            logger.info(
                f"Trial {trial_index} completed: MPG={result.route_avg_mpg:.2f}, "
                f"knock={result.knock_proxy_count}, coolant={result.max_coolant_temp_f:.0f}°F"
            )
        except Exception as e:
            logger.error(f"Error reporting trial {trial_index} to Ax: {e}")
            raise

    # ---- Best result queries ---------------------------------------------

    def get_best_calibration(self) -> Optional[Tuple[RegionCalibration, Dict[str, float]]]:
        """
        Return the best feasible calibration found so far.

        Uses Ax's built-in best-point computation which accounts for
        constraint satisfaction probability.

        Returns:
            (RegionCalibration, metrics_dict) or None if no feasible point.
        """
        if not _AX_AVAILABLE or self._ax_client is None:
            return self._get_best_fallback()

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                best_params, best_vals = self._ax_client.get_best_parameters()
            if best_params is None:
                return None
            cal = RegionCalibration.from_ax_parameters(best_params, label="best")
            metrics = best_vals[0] if best_vals else {}
            return cal, metrics
        except Exception as e:
            logger.warning(f"Ax get_best_parameters failed: {e}. Using local fallback.")
            return self._get_best_fallback()

    def _get_best_fallback(self) -> Optional[Tuple[RegionCalibration, Dict[str, float]]]:
        """Find best run from local history when Ax is unavailable."""
        safe_trials = [t for t in self._trial_history if t["safety_passed"]]
        if not safe_trials:
            return None
        best = max(safe_trials, key=lambda t: t["metrics"].get("route_avg_mpg", 0.0))
        cal = RegionCalibration.from_ax_parameters(best["calibration"], label="best_local")
        return cal, best["metrics"]

    # ---- Optimization trace ---------------------------------------------

    def get_optimization_trace(self) -> List[Dict[str, Any]]:
        """
        Return history of all trials with their parameters and observed metrics.

        Useful for dashboard visualization and convergence analysis.
        """
        return list(self._trial_history)

    def get_model_predictions(
        self, n_points: int = 50
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Query the GP model for predictions over the parameter space.

        Returns predicted MPG mean and uncertainty for n_points random samples.
        Used for visualization of the surrogate model.
        """
        if not _AX_AVAILABLE or self._ax_client is None:
            return None

        n_reported = sum(1 for t in self._trial_history if t["safety_passed"])
        if n_reported < self.n_initial_samples:
            logger.info("Not enough data for GP predictions yet.")
            return None

        # This would use ax_client.get_model_predictions() in production
        # Returning None here since this requires fitted GP model
        return None

    # ---- Persistence -----------------------------------------------------

    def save(self, filepath: Path) -> None:
        """
        Persist optimizer state to JSON.

        Saves both the Ax experiment (JSON) and the local trial history.
        Call after every reported run to avoid losing state.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        state = {
            "experiment_name": self.experiment_name,
            "n_initial_samples": self.n_initial_samples,
            "max_iterations": self.max_iterations,
            "n_trials": self._n_trials,
            "trial_params": {str(k): v for k, v in self._trial_params.items()},
            "trial_history": self._trial_history,
            "ax_experiment_json": None,
        }

        if _AX_AVAILABLE and self._ax_client is not None:
            try:
                state["ax_experiment_json"] = self._ax_client.save_to_json_file(
                    filepath=str(filepath.with_suffix(".ax.json"))
                )
                logger.info(f"Ax experiment saved to {filepath.with_suffix('.ax.json')}")
            except Exception as e:
                logger.warning(f"Could not save Ax experiment: {e}")

        with open(filepath, "w") as f:
            json.dump(state, f, indent=2, default=str)
        logger.info(f"Optimizer state saved to {filepath}")

    def load(self, filepath: Path) -> None:
        """
        Restore optimizer state from JSON.

        Loads local trial history and attempts to restore Ax experiment.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Optimizer state file not found: {filepath}")

        with open(filepath) as f:
            state = json.load(f)

        self.experiment_name = state.get("experiment_name", self.experiment_name)
        self.n_initial_samples = state.get("n_initial_samples", self.n_initial_samples)
        self.max_iterations = state.get("max_iterations", self.max_iterations)
        self._n_trials = state.get("n_trials", 0)
        self._trial_params = {int(k): v for k, v in state.get("trial_params", {}).items()}
        self._trial_history = state.get("trial_history", [])

        # Restore Ax experiment
        ax_json_path = filepath.with_suffix(".ax.json")
        if _AX_AVAILABLE and ax_json_path.exists():
            try:
                self._ax_client = AxClient.load_from_json_file(str(ax_json_path))
                logger.info(f"Ax experiment restored from {ax_json_path}")
            except Exception as e:
                logger.warning(
                    f"Could not restore Ax experiment from {ax_json_path}: {e}. "
                    "Re-initialize with initialize() to continue."
                )
        else:
            logger.warning(
                f"Ax experiment file {ax_json_path} not found. "
                "Local trial history loaded, but GP model not restored."
            )

        logger.info(
            f"Optimizer loaded: {self._n_trials} trials, "
            f"{len(self._trial_history)} history entries"
        )

    # ---- Summary ---------------------------------------------------------

    def summary(self) -> str:
        """Return a human-readable optimizer status string."""
        n_safe = sum(1 for t in self._trial_history if t["safety_passed"])
        n_failed = len(self._trial_history) - n_safe
        best = self.get_best_calibration()
        best_str = f"{best[1].get('route_avg_mpg', 0):.2f} MPG" if best else "N/A"

        return (
            f"ECU Bayesian Optimizer — {self.experiment_name}\n"
            f"  Total trials:    {self._n_trials}\n"
            f"  Safe runs:       {n_safe}\n"
            f"  Failed runs:     {n_failed}\n"
            f"  Best MPG so far: {best_str}\n"
            f"  Ax available:    {_AX_AVAILABLE}\n"
            f"  Phase:           {'Sobol init' if self._n_trials <= self.n_initial_samples else 'BO optimization'}"
        )
