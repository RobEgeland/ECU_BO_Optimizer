"""
Experiment state machine for ABAB reversal design.

Phase progression:
  A1 → B1 → A2 → B2 → A3 (optional)

  A phases = OEM baseline calibration
  B phases = BO-optimized calibration

Phase transitions require stability:
  - Last `stability_window` runs (default 3) must be within ±stability_tolerance
    (default ±2%) of the phase mean MPG

This mirrors SAE J1321 stability criteria: first 3 data points within a 2%
window establish the baseline before recording begins.

Reference: https://www.sae.org/standards/j1321-fuel-consumption-test-procedure-type-ii
"""

from __future__ import annotations

import logging
import statistics
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .models import CalibrationOffset, ExperimentState, RunResult
from .safety import SafetyValidator

logger = logging.getLogger(__name__)

PHASE_ORDER = ["A1", "B1", "A2", "B2", "A3"]
BASELINE_PHASES = {"A1", "A2", "A3"}
TREATMENT_PHASES = {"B1", "B2"}


class ExperimentManager:
    """
    Manages the ABAB experiment lifecycle.

    Responsibilities:
      - Track current phase and all runs
      - Detect phase stability (readiness for transition)
      - Compute phase and experiment statistics
      - Persist/restore full state to JSON

    Usage:
        mgr = ExperimentManager.load("experiments/my_experiment.json")
        mgr.add_run(result)
        if mgr.is_phase_stable():
            mgr.transition_phase()
        mgr.save("experiments/my_experiment.json")
    """

    def __init__(
        self,
        experiment_id: Optional[str] = None,
        state: Optional[ExperimentState] = None,
        safety_config_path: Optional[str] = None,
        stability_window: int = 3,
        stability_tolerance: float = 0.02,
        runs_per_phase: int = 8,
    ):
        self._state = state or ExperimentState(
            experiment_id=experiment_id or self._generate_id(),
        )
        self._validator = SafetyValidator(safety_config_path)
        self.stability_window = stability_window
        self.stability_tolerance = stability_tolerance
        self.runs_per_phase = runs_per_phase

    @staticmethod
    def _generate_id() -> str:
        import uuid
        return f"exp_{str(uuid.uuid4())[:6]}"

    # ---- Phase management ------------------------------------------------

    @property
    def current_phase(self) -> str:
        return self._state.current_phase

    @property
    def phase_index(self) -> int:
        try:
            return PHASE_ORDER.index(self._state.current_phase)
        except ValueError:
            return 0

    def is_baseline_phase(self) -> bool:
        return self._state.current_phase in BASELINE_PHASES

    def is_treatment_phase(self) -> bool:
        return self._state.current_phase in TREATMENT_PHASES

    def is_experiment_complete(self) -> bool:
        """Return True if all planned phases are complete."""
        return all(p in self._state.phases_completed for p in ["A1", "B1", "A2", "B2"])

    # ---- Run management --------------------------------------------------

    def add_run(self, result: RunResult, validate_safety: bool = True) -> RunResult:
        """
        Add a completed run to the experiment.

        Optionally runs safety validation and updates result.safety_passed.
        Updates best_mpg/best_calibration if this is the best run.

        Args:
            result:          RunResult from data_ingestion.
            validate_safety: If True, run SafetyValidator and update flags.

        Returns:
            The (possibly modified) RunResult.
        """
        if validate_safety:
            result = self._validator.apply_validation_to_result(result)

        # Ensure phase is set
        if not result.phase:
            result.phase = self._state.current_phase

        self._state.runs.append(result)
        if result.calibration and result.calibration not in self._state.calibrations_tried:
            self._state.calibrations_tried.append(result.calibration)

        self._state.update_best()

        # Update baseline MPG from A1 phase
        if self._state.baseline_mpg == 0.0:
            a1_runs = self._state.runs_in_phase("A1")
            if a1_runs:
                self._state.baseline_mpg = statistics.mean(
                    r.route_avg_mpg for r in a1_runs if r.safety_passed
                )

        logger.info(
            f"Added run {result.run_id} to phase {result.phase}. "
            f"Total runs: {len(self._state.runs)}"
        )
        return result

    def runs_in_current_phase(self) -> List[RunResult]:
        """Return all runs in the current phase."""
        return self._state.runs_in_phase(self._state.current_phase)

    def passed_runs_in_current_phase(self) -> List[RunResult]:
        """Return safety-passed runs in the current phase."""
        return [r for r in self.runs_in_current_phase() if r.safety_passed]

    # ---- Stability check -------------------------------------------------

    def is_phase_stable(self) -> bool:
        """
        Check if the current phase has achieved stability.

        Stability = last `stability_window` (default 3) consecutive passed runs
        have MPG values within ±stability_tolerance (default ±2%) of their mean.

        This mirrors the SAE J1321 Type II first-3-within-2% criterion.

        Returns:
            True if stable and ready to transition.
        """
        passed = self.passed_runs_in_current_phase()
        if len(passed) < self.stability_window:
            return False

        recent = passed[-self.stability_window:]
        mpg_values = [r.route_avg_mpg for r in recent]
        mean_mpg = statistics.mean(mpg_values)

        if mean_mpg <= 0:
            return False

        deviations = [abs(v - mean_mpg) / mean_mpg for v in mpg_values]
        max_deviation = max(deviations)

        is_stable = max_deviation <= self.stability_tolerance
        logger.info(
            f"Phase {self.current_phase} stability check: "
            f"last {self.stability_window} runs MPG={[f'{v:.2f}' for v in mpg_values]}, "
            f"mean={mean_mpg:.2f}, max_dev={max_deviation:.1%} "
            f"({'STABLE' if is_stable else 'NOT STABLE'})"
        )
        return is_stable

    def stability_progress(self) -> Tuple[int, int, float]:
        """
        Return (stable_count, window_needed, max_deviation).

        stable_count: number of consecutive recent runs within tolerance
        window_needed: stability_window required
        max_deviation: worst deviation in recent window
        """
        passed = self.passed_runs_in_current_phase()
        if not passed:
            return 0, self.stability_window, 1.0

        # Count from the end
        n = min(len(passed), self.stability_window)
        recent = passed[-n:]
        mpg_values = [r.route_avg_mpg for r in recent]
        mean_mpg = statistics.mean(mpg_values)
        if mean_mpg <= 0:
            return 0, self.stability_window, 1.0

        deviations = [abs(v - mean_mpg) / mean_mpg for v in mpg_values]
        max_dev = max(deviations)
        stable_count = sum(1 for d in deviations if d <= self.stability_tolerance)
        return stable_count, self.stability_window, max_dev

    # ---- Phase transitions -----------------------------------------------

    def transition_phase(self) -> str:
        """
        Advance to the next experiment phase.

        Records the current phase as completed and moves to the next phase
        in PHASE_ORDER.

        Returns:
            The new current phase name.

        Raises:
            RuntimeError: If experiment is already complete.
        """
        if self.is_experiment_complete():
            raise RuntimeError(
                "Experiment is already complete (A1, B1, A2, B2 all done)."
            )

        old_phase = self._state.current_phase
        self._state.phases_completed.append(old_phase)

        current_idx = PHASE_ORDER.index(old_phase)
        if current_idx + 1 >= len(PHASE_ORDER):
            logger.info(f"All phases complete. Last phase was {old_phase}.")
            return old_phase

        new_phase = PHASE_ORDER[current_idx + 1]
        self._state.current_phase = new_phase

        logger.info(f"Phase transition: {old_phase} → {new_phase}")
        return new_phase

    # ---- Statistics -------------------------------------------------------

    def get_phase_summary(self, phase: Optional[str] = None) -> Dict:
        """
        Compute statistics for a specific phase (or current phase).

        Returns:
            Dict with keys: phase, n_runs, n_passed, n_failed, mean_mpg,
            std_mpg, min_mpg, max_mpg, mean_knock, is_stable
        """
        phase = phase or self._state.current_phase
        runs = self._state.runs_in_phase(phase)
        passed = [r for r in runs if r.safety_passed]

        if not passed:
            return {
                "phase": phase,
                "n_runs": len(runs),
                "n_passed": 0,
                "n_failed": len(runs),
                "mean_mpg": None,
                "std_mpg": None,
                "min_mpg": None,
                "max_mpg": None,
                "mean_knock": None,
                "is_stable": False,
            }

        mpg_vals = [r.route_avg_mpg for r in passed]
        return {
            "phase": phase,
            "n_runs": len(runs),
            "n_passed": len(passed),
            "n_failed": len(runs) - len(passed),
            "mean_mpg": round(statistics.mean(mpg_vals), 3),
            "std_mpg": round(statistics.stdev(mpg_vals), 3) if len(mpg_vals) > 1 else 0.0,
            "min_mpg": round(min(mpg_vals), 3),
            "max_mpg": round(max(mpg_vals), 3),
            "mean_knock": round(statistics.mean(r.knock_proxy_count for r in passed), 2),
            "is_stable": self.is_phase_stable() if phase == self._state.current_phase else True,
        }

    def get_experiment_summary(self) -> Dict:
        """
        Compute full experiment statistics across all phases.

        Returns:
            Dict with per-phase summaries, best results, and improvement metrics.
        """
        phases = {p: self.get_phase_summary(p) for p in PHASE_ORDER}

        # Compute improvement vs baseline
        baseline = phases["A1"].get("mean_mpg") or 0
        b1_mean = phases["B1"].get("mean_mpg") or 0

        improvement_pct = None
        if baseline and baseline > 0 and b1_mean:
            improvement_pct = round((b1_mean - baseline) / baseline * 100, 2)

        # Check for ABAB reversal validation
        a2_mean = phases["A2"].get("mean_mpg") or 0
        b2_mean = phases["B2"].get("mean_mpg") or 0

        reversal_validated = None
        if a2_mean and b2_mean and a2_mean > 0:
            # B2 should be higher than A2 for positive treatment effect
            b2_vs_a2 = round((b2_mean - a2_mean) / a2_mean * 100, 2)
            reversal_validated = b2_mean > a2_mean
        else:
            b2_vs_a2 = None

        return {
            "experiment_id": self._state.experiment_id,
            "current_phase": self._state.current_phase,
            "phases_completed": self._state.phases_completed,
            "total_runs": len(self._state.runs),
            "passed_runs": len(self._state.passed_runs()),
            "phases": phases,
            "baseline_mpg": round(baseline, 3) if baseline else None,
            "best_mpg": round(self._state.best_mpg, 3),
            "best_calibration": self._state.best_calibration.to_dict() if self._state.best_calibration else None,
            "improvement_pct": improvement_pct,
            "b2_vs_a2_pct": b2_vs_a2,
            "reversal_validated": reversal_validated,
            "experiment_complete": self.is_experiment_complete(),
        }

    def print_status(self) -> str:
        """Return a formatted status string for CLI display."""
        summary = self.get_experiment_summary()
        phase_summaries = summary["phases"]
        stable_count, window_needed, max_dev = self.stability_progress()

        lines = [
            "=" * 60,
            "  ECU BO OPTIMIZER — EXPERIMENT STATUS",
            "=" * 60,
            f"  ID:              {summary['experiment_id']}",
            f"  Current Phase:   {summary['current_phase']}",
            f"  Phases Done:     {', '.join(summary['phases_completed']) or 'None'}",
            f"  Total Runs:      {summary['total_runs']}  ({summary['passed_runs']} passed)",
            f"  Baseline MPG:    {summary['baseline_mpg'] or 'N/A'}",
            f"  Best MPG:        {summary['best_mpg']}",
            "",
            "  Phase Summaries:",
        ]

        for phase in PHASE_ORDER:
            ps = phase_summaries[phase]
            if ps["n_runs"] == 0:
                lines.append(f"    {phase}: no data")
            else:
                mpg = f"{ps['mean_mpg']:.2f}" if ps["mean_mpg"] else "N/A"
                std = f"±{ps['std_mpg']:.2f}" if ps["std_mpg"] else ""
                lines.append(
                    f"    {phase}: n={ps['n_passes'] if 'n_passes' in ps else ps['n_passed']}  "
                    f"MPG={mpg} {std}"
                )

        if summary["improvement_pct"] is not None:
            lines.append(f"  Improvement (B1 vs A1): {summary['improvement_pct']:+.1f}%")

        lines += [
            "",
            f"  Stability: {stable_count}/{window_needed} runs within ±{self.stability_tolerance:.0%}",
            f"             (max deviation: {max_dev:.1%})",
            "=" * 60,
        ]
        return "\n".join(lines)

    # ---- Persistence -------------------------------------------------------

    def save(self, filepath: Path) -> None:
        """Persist experiment state to JSON."""
        self._state.save(Path(filepath))
        logger.info(f"Experiment state saved to {filepath}")

    @classmethod
    def load(cls, filepath: Path, **kwargs) -> "ExperimentManager":
        """Load experiment from JSON state file."""
        state = ExperimentState.load(Path(filepath))
        return cls(state=state, **kwargs)

    @property
    def state(self) -> ExperimentState:
        return self._state
