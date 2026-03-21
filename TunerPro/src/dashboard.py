"""
Dashboard and visualization module using Matplotlib.

Generates static PNG/PDF charts suitable for experiment reporting.
No server required — all plots saved to files.

Available plots:
  - MPG timeline with phase boundaries
  - Phase comparison box plots
  - BO convergence (optimization trace)
  - Parameter exploration scatter matrix
  - Safety metrics dashboard (multi-panel)

Usage:
    from src.dashboard import Dashboard
    dash = Dashboard(output_dir="experiments/plots")
    dash.plot_all(experiment_manager, optimizer)
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .experiment import ExperimentManager
    from .optimizer import ECUBayesianOptimizer

from .models import RunResult

logger = logging.getLogger(__name__)

# Matplotlib import — handle gracefully if display not available
try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend (works without display)
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import Patch
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False
    logger.warning("matplotlib not installed. Dashboard functionality disabled.")

# Phase colors
PHASE_COLORS = {
    "A1": "#2196F3",  # Blue (baseline)
    "B1": "#4CAF50",  # Green (treatment)
    "A2": "#1565C0",  # Dark blue (baseline repeat)
    "B2": "#2E7D32",  # Dark green (treatment repeat)
    "A3": "#0D47A1",  # Navy (final baseline)
}
PHASE_LABELS = {
    "A1": "A1 (OEM Baseline)",
    "B1": "B1 (BO Optimized)",
    "A2": "A2 (OEM Repeat)",
    "B2": "B2 (BO Repeat)",
    "A3": "A3 (Final Baseline)",
}


class Dashboard:
    """Generates experiment visualization plots."""

    def __init__(
        self,
        output_dir: str = "experiments/plots",
        figsize: tuple = (12, 6),
        dpi: int = 150,
        style: str = "seaborn-v0_8-whitegrid",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figsize = figsize
        self.dpi = dpi

        if _MPL_AVAILABLE:
            try:
                plt.style.use(style)
            except OSError:
                plt.style.use("ggplot")

    def _save(self, fig, filename: str) -> Path:
        """Save figure and close."""
        outpath = self.output_dir / filename
        fig.savefig(outpath, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved plot: {outpath}")
        return outpath

    # ---- MPG Timeline -------------------------------------------------------

    def plot_mpg_timeline(self, runs: List[RunResult], filename: str = "mpg_timeline.png") -> Optional[Path]:
        """
        Plot MPG over run index with phase boundary markers.

        Shows individual run MPGs and rolling mean, colored by phase.
        Failed safety runs are marked with X.
        """
        if not _MPL_AVAILABLE:
            logger.warning("matplotlib not available. Skipping plot.")
            return None

        passed = [r for r in runs if r.safety_passed]
        if not passed:
            logger.warning("No passed runs to plot.")
            return None

        fig, ax = plt.subplots(figsize=self.figsize)

        phases_seen = []
        for i, run in enumerate(passed):
            color = PHASE_COLORS.get(run.phase, "#999")
            ax.scatter(i + 1, run.route_avg_mpg, color=color, s=80, zorder=5)
            if run.phase not in phases_seen:
                phases_seen.append(run.phase)

        # Draw phase boundaries
        prev_phase = None
        for i, run in enumerate(passed):
            if run.phase != prev_phase and i > 0:
                ax.axvline(x=i + 0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7)
            prev_phase = run.phase

        # Rolling mean (3-run window)
        mpg_values = [r.route_avg_mpg for r in passed]
        if len(mpg_values) >= 3:
            rolling_mean = []
            for i in range(len(mpg_values)):
                window = mpg_values[max(0, i - 1):i + 2]
                rolling_mean.append(np.mean(window))
            ax.plot(range(1, len(passed) + 1), rolling_mean, "k--", linewidth=1.5,
                    alpha=0.5, label="Rolling mean (3 runs)")

        # Failed runs
        failed = [r for r in runs if not r.safety_passed]
        for run in failed:
            # Find position
            idx = runs.index(run) + 1
            ax.scatter(idx, run.route_avg_mpg if run.route_avg_mpg > 0 else 20,
                       color="red", marker="x", s=100, zorder=6)

        # Legend
        legend_handles = [
            Patch(color=PHASE_COLORS[p], label=PHASE_LABELS.get(p, p))
            for p in phases_seen
        ]
        if failed:
            legend_handles.append(
                plt.scatter([], [], color="red", marker="x", s=100, label="Safety failed")
            )
        ax.legend(handles=legend_handles, loc="lower right", fontsize=9)

        ax.set_xlabel("Run Number")
        ax.set_ylabel("Route Average MPG")
        ax.set_title("MPG Over Time — ECU Calibration Experiment\n(2009 Mini Cooper Clubman JCW)")
        ax.grid(True, alpha=0.3)

        return self._save(fig, filename)

    # ---- Phase comparison box plots -----------------------------------------

    def plot_phase_comparison(
        self, runs: List[RunResult], filename: str = "phase_comparison.png"
    ) -> Optional[Path]:
        """Box plots comparing MPG distribution across phases."""
        if not _MPL_AVAILABLE:
            return None

        passed = [r for r in runs if r.safety_passed]
        phases_data: Dict[str, List[float]] = {}
        for run in passed:
            phases_data.setdefault(run.phase, []).append(run.route_avg_mpg)

        if not phases_data:
            return None

        phases = [p for p in ["A1", "B1", "A2", "B2", "A3"] if p in phases_data]
        data = [phases_data[p] for p in phases]
        colors = [PHASE_COLORS.get(p, "#999") for p in phases]
        labels = [PHASE_LABELS.get(p, p) for p in phases]

        fig, ax = plt.subplots(figsize=self.figsize)
        bp = ax.boxplot(data, patch_artist=True, labels=labels, notch=False)

        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        # Add individual points
        for i, (phase_data, phase) in enumerate(zip(data, phases)):
            x_jitter = np.random.uniform(-0.1, 0.1, len(phase_data))
            ax.scatter(
                np.full(len(phase_data), i + 1) + x_jitter,
                phase_data,
                color=PHASE_COLORS.get(phase, "#333"),
                alpha=0.6,
                s=30,
                zorder=5,
            )

        ax.set_ylabel("Route Average MPG")
        ax.set_title("MPG by Experiment Phase")
        ax.grid(True, alpha=0.3, axis="y")
        plt.xticks(rotation=15)

        return self._save(fig, filename)

    # ---- BO convergence plot ------------------------------------------------

    def plot_optimization_trace(
        self, trials: List[Dict], filename: str = "optimization_trace.png"
    ) -> Optional[Path]:
        """
        Plot BO optimization convergence: MPG of each trial + running best.
        """
        if not _MPL_AVAILABLE or not trials:
            return None

        safe_trials = [t for t in trials if t.get("safety_passed", True)]
        if not safe_trials:
            return None

        fig, ax = plt.subplots(figsize=self.figsize)

        mpg_vals = [t["metrics"].get("route_avg_mpg", 0) for t in safe_trials]
        x = list(range(1, len(safe_trials) + 1))

        ax.scatter(x, mpg_vals, c="steelblue", s=60, zorder=5, label="Trial MPG")

        # Running best
        running_best = []
        current_best = 0
        for v in mpg_vals:
            if v > current_best:
                current_best = v
            running_best.append(current_best)
        ax.plot(x, running_best, "r-", linewidth=2, label="Running best", zorder=4)

        # Mark phase boundary (after n_initial_samples)
        n_sobol = next(
            (i for i, t in enumerate(safe_trials)
             if i > 0 and t.get("trial_index", i) >= 4),
            None
        )
        ax.axvline(x=4.5, color="orange", linestyle=":", linewidth=1.5,
                   alpha=0.8, label="Sobol → GP-BO boundary")

        ax.set_xlabel("Trial Number")
        ax.set_ylabel("Route Average MPG")
        ax.set_title("Bayesian Optimization Convergence")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        return self._save(fig, filename)

    # ---- Parameter exploration scatter matrix --------------------------------

    def plot_parameter_exploration(
        self, trials: List[Dict], filename: str = "parameter_exploration.png"
    ) -> Optional[Path]:
        """
        Scatter plots of explored parameters vs achieved MPG.
        One subplot per parameter.
        """
        if not _MPL_AVAILABLE or not trials:
            return None

        safe_trials = [t for t in trials if t.get("safety_passed", True)]
        if not safe_trials:
            return None

        params = ["timing_offset_deg", "fuel_scalar", "throttle_response_pct", "boost_offset_psi"]
        param_labels = {
            "timing_offset_deg": "Timing Offset (°)",
            "fuel_scalar": "Fuel Scalar",
            "throttle_response_pct": "Throttle Response (%)",
            "boost_offset_psi": "Boost Offset (PSI)",
        }

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()

        mpg_vals = np.array([t["metrics"].get("route_avg_mpg", 0) for t in safe_trials])

        for ax, param in zip(axes, params):
            x_vals = np.array([t["calibration"].get(param, 0) for t in safe_trials])
            sc = ax.scatter(x_vals, mpg_vals, c=mpg_vals, cmap="RdYlGn", s=60, zorder=5)
            plt.colorbar(sc, ax=ax, label="MPG")
            ax.set_xlabel(param_labels.get(param, param))
            ax.set_ylabel("Route Average MPG")
            ax.set_title(f"MPG vs {param_labels.get(param, param)}")
            ax.grid(True, alpha=0.3)

        fig.suptitle("Parameter Space Exploration", fontsize=14, y=1.02)
        plt.tight_layout()

        return self._save(fig, filename)

    # ---- Safety dashboard ---------------------------------------------------

    def plot_safety_dashboard(
        self, runs: List[RunResult], filename: str = "safety_dashboard.png"
    ) -> Optional[Path]:
        """
        Multi-panel safety metrics plot over all runs.
        Panels: coolant temp, catalyst temp, knock count, LTFT, lambda.
        """
        if not _MPL_AVAILABLE or not runs:
            return None

        fig = plt.figure(figsize=(14, 10))
        gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)

        x = list(range(1, len(runs) + 1))
        phases = [r.phase for r in runs]
        colors = [PHASE_COLORS.get(p, "#999") for p in phases]

        # 1. Coolant temp
        ax1 = fig.add_subplot(gs[0, 0])
        coolant = [r.max_coolant_temp_f for r in runs]
        ax1.bar(x, coolant, color=colors, alpha=0.8)
        ax1.axhline(y=220, color="orange", linestyle="--", linewidth=1, label="Warn 220°F")
        ax1.axhline(y=230, color="red", linestyle="--", linewidth=1, label="Hard 230°F")
        ax1.set_ylabel("°F")
        ax1.set_title("Max Coolant Temp")
        ax1.legend(fontsize=7)

        # 2. Catalyst temp
        ax2 = fig.add_subplot(gs[0, 1])
        catalyst = [r.max_catalyst_temp_f for r in runs]
        ax2.bar(x, catalyst, color=colors, alpha=0.8)
        ax2.axhline(y=1400, color="orange", linestyle="--", linewidth=1, label="Warn 1400°F")
        ax2.axhline(y=1600, color="red", linestyle="--", linewidth=1, label="Hard 1600°F")
        ax2.set_ylabel("°F")
        ax2.set_title("Max Catalyst Temp")
        ax2.legend(fontsize=7)

        # 3. Knock proxy
        ax3 = fig.add_subplot(gs[1, 0])
        knock = [r.knock_proxy_count for r in runs]
        bar_colors = ["red" if k > 0 else "#4CAF50" for k in knock]
        ax3.bar(x, knock, color=bar_colors, alpha=0.8)
        ax3.set_ylabel("Count")
        ax3.set_title("Knock Proxy Events")

        # 4. LTFT
        ax4 = fig.add_subplot(gs[1, 1])
        ltft = [r.avg_ltft for r in runs]
        ltft_colors = [
            "red" if abs(v) > 12 else "orange" if abs(v) > 10 else "#4CAF50"
            for v in ltft
        ]
        ax4.bar(x, ltft, color=ltft_colors, alpha=0.8)
        ax4.axhline(y=10, color="orange", linestyle="--", linewidth=1)
        ax4.axhline(y=-10, color="orange", linestyle="--", linewidth=1)
        ax4.axhline(y=12, color="red", linestyle="--", linewidth=1)
        ax4.axhline(y=-12, color="red", linestyle="--", linewidth=1)
        ax4.set_ylabel("%")
        ax4.set_title("Avg Long-Term Fuel Trim")

        # 5. Lambda
        ax5 = fig.add_subplot(gs[2, :])
        lam = [r.avg_lambda for r in runs]
        ax5.plot(x, lam, "o-", color="steelblue", linewidth=1.5)
        ax5.axhline(y=1.0, color="green", linestyle="-", linewidth=1, alpha=0.5, label="Stoich (λ=1.0)")
        ax5.axhline(y=0.95, color="red", linestyle="--", linewidth=1, label="Min 0.95")
        ax5.axhline(y=1.05, color="red", linestyle="--", linewidth=1, label="Max 1.05")
        ax5.set_xlabel("Run Number")
        ax5.set_ylabel("λ")
        ax5.set_title("Avg Lambda (Equivalence Ratio)")
        ax5.legend(fontsize=8)

        # Phase legend
        legend_handles = [
            Patch(color=PHASE_COLORS[p], label=PHASE_LABELS.get(p, p))
            for p in PHASE_COLORS if any(r.phase == p for r in runs)
        ]
        fig.legend(handles=legend_handles, loc="lower center", ncol=5,
                   bbox_to_anchor=(0.5, -0.02), fontsize=8)

        fig.suptitle("Safety Metrics Dashboard — All Runs", fontsize=14)

        return self._save(fig, filename)

    # ---- Full report --------------------------------------------------------

    def generate_full_report(
        self,
        experiment: "ExperimentManager",
        optimizer: Optional["ECUBayesianOptimizer"] = None,
    ) -> str:
        """
        Generate all plots + a markdown summary report.

        Saves plots to output_dir, returns markdown report string.
        """
        runs = experiment.state.runs
        summary = experiment.get_experiment_summary()
        trials = optimizer.get_optimization_trace() if optimizer else []

        paths: Dict[str, Optional[Path]] = {}
        if runs:
            paths["mpg_timeline"] = self.plot_mpg_timeline(runs)
            paths["phase_comparison"] = self.plot_phase_comparison(runs)
            paths["safety_dashboard"] = self.plot_safety_dashboard(runs)
        if trials:
            paths["optimization_trace"] = self.plot_optimization_trace(trials)
            paths["parameter_exploration"] = self.plot_parameter_exploration(trials)

        # Markdown report
        lines = [
            "# ECU BO Optimizer — Experiment Report",
            "",
            f"**Generated**: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
            f"**Experiment ID**: {summary['experiment_id']}",
            f"**Vehicle**: 2009 Mini Cooper Clubman JCW (N14 / Bosch MEV17.2)",
            "",
            "## Summary",
            "",
            f"- **Total Runs**: {summary['total_runs']} ({summary['passed_runs']} passed)",
            f"- **Current Phase**: {summary['current_phase']}",
            f"- **Phases Completed**: {', '.join(summary['phases_completed']) or 'None'}",
            f"- **Baseline MPG (A1)**: {summary['baseline_mpg'] or 'N/A'}",
            f"- **Best MPG**: {summary['best_mpg']}",
        ]

        if summary["improvement_pct"] is not None:
            lines.append(f"- **Improvement (B1 vs A1)**: {summary['improvement_pct']:+.1f}%")

        if summary.get("reversal_validated") is not None:
            val = "✅ Yes" if summary["reversal_validated"] else "❌ Not yet confirmed"
            lines.append(f"- **Reversal Validated**: {val}")

        lines += ["", "## Phase Results", ""]
        lines += ["| Phase | Runs | Mean MPG | Std | Min | Max |",
                  "|-------|------|----------|-----|-----|-----|"]
        for phase in ["A1", "B1", "A2", "B2"]:
            ps = summary["phases"][phase]
            if ps["n_runs"] > 0:
                lines.append(
                    f"| {phase} | {ps['n_passed']}/{ps['n_runs']} | "
                    f"{ps['mean_mpg'] or 'N/A'} | "
                    f"{ps['std_mpg'] or 'N/A'} | "
                    f"{ps['min_mpg'] or 'N/A'} | "
                    f"{ps['max_mpg'] or 'N/A'} |"
                )

        lines += ["", "## Plots", ""]
        for name, path in paths.items():
            if path:
                lines.append(f"- [{name}]({path.name})")

        if summary.get("best_calibration"):
            from .models import CalibrationOffset
            best_cal = CalibrationOffset.from_dict(summary["best_calibration"])
            lines += [
                "",
                "## Best Calibration Found",
                "",
                f"```",
                f"{best_cal}",
                f"```",
            ]

        report_text = "\n".join(lines)
        report_path = self.output_dir / "experiment_report.md"
        with open(report_path, "w") as f:
            f.write(report_text)
        logger.info(f"Saved report to {report_path}")

        return report_text
