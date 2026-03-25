"""
CLI entry point for ECU BO Optimizer.

Commands:
  ecu-bo init             Initialize new experiment
  ecu-bo ingest <csv>     Process a run CSV file
  ecu-bo suggest          Get next calibration from BO
  ecu-bo report <run_id>  Report a run result to optimizer
  ecu-bo status           Show experiment status
  ecu-bo safety-check     Validate a run against safety limits
  ecu-bo dashboard        Generate visualization plots
  ecu-bo export           Export data to Excel

Usage:
    pip install -e .
    ecu-bo --help
    ecu-bo init --name my_experiment
    ecu-bo ingest data/run_001.csv --phase A1
    ecu-bo suggest
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import click
import yaml

logger = logging.getLogger(__name__)


# ---- Shared state helpers -----------------------------------------------

EXPERIMENT_DIR = Path("experiments")
OPTIMIZER_STATE_FILE = EXPERIMENT_DIR / "optimizer_state.json"
EXPERIMENT_STATE_FILE = EXPERIMENT_DIR / "experiment_state.json"
CONFIG_FILE = Path("config") / "experiment_config.yaml"
SAFETY_CONFIG = Path("config") / "safety_limits.yaml"


def _load_config() -> dict:
    """Load experiment config YAML."""
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE) as f:
            return yaml.safe_load(f) or {}
    return {}


def _get_experiment_manager(**kwargs):
    """Load or create ExperimentManager."""
    from .experiment import ExperimentManager
    if EXPERIMENT_STATE_FILE.exists():
        mgr = ExperimentManager.load(EXPERIMENT_STATE_FILE, **kwargs)
    else:
        mgr = ExperimentManager(**kwargs)
    return mgr


def _get_optimizer():
    """Load or create ECUBayesianOptimizer."""
    from .optimizer import ECUBayesianOptimizer
    cfg = _load_config().get("optimizer", {})
    opt = ECUBayesianOptimizer(
        n_initial_samples=cfg.get("n_initial_samples", 4),
        max_iterations=cfg.get("max_iterations", 20),
        verbose=False,
    )
    if OPTIMIZER_STATE_FILE.exists():
        try:
            opt.load(OPTIMIZER_STATE_FILE)
        except Exception as e:
            click.echo(f"Warning: could not restore optimizer state: {e}", err=True)
    return opt


def _save_all(mgr, opt) -> None:
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    mgr.save(EXPERIMENT_STATE_FILE)
    opt.save(OPTIMIZER_STATE_FILE)


# ---- CLI group ----------------------------------------------------------

@click.group()
@click.option("--verbose", "-v", is_flag=True, default=False, help="Enable debug logging.")
@click.pass_context
def cli(ctx, verbose):
    """
    ECU BO Optimizer — Bayesian Optimization for ECU Fuel Economy Calibration.

    \b
    Vehicle: 2009 Mini Cooper Clubman JCW (N14 / Bosch MEV17.2)
    Source:  https://github.com/your-repo/ecu-bo-optimizer

    Run 'ecu-bo COMMAND --help' for per-command details.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    ctx.ensure_object(dict)


# ---- init ---------------------------------------------------------------

@cli.command()
@click.option("--name", default="ecu_fuel_optimization", help="Experiment name.")
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Overwrite existing experiment state.",
)
def init(name: str, force: bool):
    """
    Initialize a new experiment.

    Creates directory structure and initializes optimizer + experiment state.
    Safe to call at the start of each new ABAB experiment cycle.

    \b
    Example:
        ecu-bo init --name mini_jcw_economy_v1
    """
    if EXPERIMENT_STATE_FILE.exists() and not force:
        click.echo(
            f"Experiment already exists at {EXPERIMENT_STATE_FILE}. "
            "Use --force to reinitialize.",
            err=True,
        )
        raise SystemExit(1)

    from .experiment import ExperimentManager
    from .optimizer import ECUBayesianOptimizer

    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    (EXPERIMENT_DIR / "logs").mkdir(exist_ok=True)
    (EXPERIMENT_DIR / "calibrations").mkdir(exist_ok=True)
    (EXPERIMENT_DIR / "plots").mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)

    cfg = _load_config()
    opt_cfg = cfg.get("optimizer", {})
    exp_cfg = cfg.get("experiment", {})

    mgr = ExperimentManager(
        stability_window=exp_cfg.get("stability_window", 3),
        stability_tolerance=exp_cfg.get("stability_tolerance", 0.02),
        runs_per_phase=exp_cfg.get("runs_per_phase", 8),
    )
    mgr.state.experiment_name = name

    opt = ECUBayesianOptimizer(
        experiment_name=name,
        n_initial_samples=opt_cfg.get("n_initial_samples", 4),
        max_iterations=opt_cfg.get("max_iterations", 20),
    )
    opt.initialize()

    _save_all(mgr, opt)

    click.echo(f"✓ Experiment '{name}' initialized.")
    click.echo(f"  Experiment ID: {mgr.state.experiment_id}")
    click.echo(f"  State file:    {EXPERIMENT_STATE_FILE}")
    click.echo(f"  Optimizer:     {OPTIMIZER_STATE_FILE}")
    click.echo("")
    click.echo("Next steps:")
    click.echo("  1. Drive A1 baseline runs (OEM calibration) on your test route")
    click.echo("  2. For each run: ecu-bo ingest <csv_file> --phase A1")
    click.echo("  3. After 3+ stable A1 runs: ecu-bo suggest")


# ---- ingest -------------------------------------------------------------

@cli.command()
@click.argument("csv_path")
@click.option("--run-id", default=None, help="Run identifier (auto-derived from filename if omitted).")
@click.option("--phase", default=None, help="Experiment phase (A1, B1, A2, B2). Defaults to current phase.")
@click.option("--calibration-file", default=None, help="Path to calibration JSON file for this run.")
@click.option("--no-safety-check", is_flag=True, default=False, help="Skip safety validation.")
@click.option("--min-speed", default=10.0, help="Minimum speed KPH to include (filters idle). Default: 10.")
def ingest(
    csv_path: str,
    run_id: Optional[str],
    phase: Optional[str],
    calibration_file: Optional[str],
    no_safety_check: bool,
    min_speed: float,
):
    """
    Parse an OBD CSV log and add the run to the experiment.

    CSV_PATH is the path to a raw OBD log from the Raspberry Pi logger.
    Expected columns: RUN_ID,TIME_ISO,RPM,SPEED_KPH,LOAD_PCT,THROTTLE_PCT,
                      STFT1_PCT,LTFT1_PCT,MAF_gps

    \b
    Examples:
        ecu-bo ingest data/run_001.csv --phase A1
        ecu-bo ingest data/run_b1_trial5.csv --phase B1 --calibration-file experiments/calibrations/trial_5.json
    """
    from .data_ingestion import ingest_file
    from .models import CalibrationOffset

    mgr = _get_experiment_manager()

    # Determine phase
    use_phase = phase or mgr.current_phase
    click.echo(f"Ingesting {csv_path} for phase {use_phase}...")

    # Load calibration if provided
    cal = None
    if calibration_file:
        try:
            with open(calibration_file) as f:
                cal = CalibrationOffset.from_dict(json.load(f))
            click.echo(f"  Using calibration: {cal}")
        except Exception as e:
            click.echo(f"Warning: could not load calibration file: {e}", err=True)

    try:
        result = ingest_file(
            csv_path,
            run_id=run_id,
            phase=use_phase,
            calibration=cal,
            min_speed_kph=min_speed,
        )
    except Exception as e:
        click.echo(f"Error parsing CSV: {e}", err=True)
        raise SystemExit(1)

    # Add to experiment (with optional safety check)
    result = mgr.add_run(result, validate_safety=not no_safety_check)

    _save_all(mgr, _get_optimizer())

    # Print summary
    click.echo("")
    click.echo(f"  Run ID:          {result.run_id}")
    click.echo(f"  Phase:           {result.phase}")
    click.echo(f"  Route MPG:       {result.route_avg_mpg:.2f}")
    click.echo(f"  Distance:        {result.distance_miles:.2f} miles")
    click.echo(f"  Duration:        {result.duration_s:.0f} seconds")
    click.echo(f"  Knock events:    {result.knock_proxy_count}")
    click.echo(f"  Max coolant:     {result.max_coolant_temp_f:.1f}°F")
    click.echo(f"  Avg LTFT:        {result.avg_ltft:.1f}%")
    click.echo(f"  Safety:          {'✅ PASSED' if result.safety_passed else '❌ FAILED'}")

    if result.safety_violations:
        for v in result.safety_violations:
            click.echo(f"    ⚠️  {v}")

    # Stability check
    if mgr.is_phase_stable():
        click.echo("")
        click.echo(f"  ✅ Phase {use_phase} is STABLE. Ready to transition.")
        click.echo("     Run: ecu-bo suggest  (if moving to B phase)")
        click.echo("     or:  check status with: ecu-bo status")
    else:
        stable_count, window_needed, max_dev = mgr.stability_progress()
        click.echo(
            f"\n  Stability: {stable_count}/{window_needed} runs within ±2% "
            f"(max deviation: {max_dev:.1%})"
        )


# ---- suggest ------------------------------------------------------------

@cli.command()
@click.option("--output", "-o", default=None, help="Save calibration instructions to file.")
@click.option("--json-output", default=None, help="Save calibration JSON to file.")
def suggest(output: Optional[str], json_output: Optional[str]):
    """
    Get the next calibration to try from the Bayesian optimizer.

    Outputs human-readable TunerPro RT instructions and saves calibration to
    experiments/calibrations/ for use with the 'ingest' command.

    \b
    Example:
        ecu-bo suggest
        ecu-bo suggest --output experiments/calibrations/trial_5.md
    """
    mgr = _get_experiment_manager()
    opt = _get_optimizer()

    click.echo("Asking Bayesian optimizer for next trial (8D region-aware)...")
    try:
        trial_idx, calibration = opt.suggest_next_calibration()
    except Exception as e:
        click.echo(f"Error getting suggestion: {e}", err=True)
        raise SystemExit(1)

    from .calibration import generate_calibration_report, CalibrationSpace
    space = CalibrationSpace()

    click.echo("")
    click.echo(f"  Trial Index:     {trial_idx}")
    click.echo(f"  Calibration:     {calibration}")
    click.echo(f"  Description:     {space.calibration_to_description(calibration)}")
    click.echo("")
    click.echo("  Region parameters:")
    click.echo(f"    Timing:   cruise={calibration.timing_cruise_deg:+.2f} deg, "
               f"highload={calibration.timing_highload_deg:+.2f} deg")
    click.echo(f"    Fuel:     cruise={calibration.fuel_cruise_scalar:.4f}x, "
               f"highload={calibration.fuel_highload_scalar:.4f}x")
    click.echo(f"    Throttle: cruise={calibration.throttle_cruise_pct:+.1f}%, "
               f"highload={calibration.throttle_highload_pct:+.1f}%")
    click.echo(f"    Boost:    cruise={calibration.boost_cruise_psi:+.2f} PSI, "
               f"highload={calibration.boost_highload_psi:+.2f} PSI")
    click.echo("")

    # Validate
    is_valid, violations = space.validate_calibration(calibration)
    if not is_valid:
        click.echo("  Validation warnings:", err=True)
        for v in violations:
            click.echo(f"     - {v}", err=True)

    # Generate calibration report
    report = generate_calibration_report(
        calibration,
        run_number=trial_idx,
        phase=mgr.current_phase,
    )

    # Default output path
    cal_dir = EXPERIMENT_DIR / "calibrations"
    cal_dir.mkdir(parents=True, exist_ok=True)
    default_md = cal_dir / f"trial_{trial_idx}.md"
    default_json = cal_dir / f"trial_{trial_idx}.json"

    report_path = Path(output) if output else default_md
    with open(report_path, "w") as f:
        f.write(report)
    click.echo(f"  Calibration instructions saved: {report_path}")

    json_path = Path(json_output) if json_output else default_json
    with open(json_path, "w") as f:
        json.dump(calibration.to_dict(), f, indent=2)
    click.echo(f"  Calibration JSON saved:         {json_path}")

    # Save updated optimizer state
    _save_all(mgr, opt)

    click.echo("")
    click.echo("Next steps:")
    click.echo(f"  1. Open TunerPro RT with the .bin file and MEV17.2 XDF loaded")
    click.echo(f"  2. Follow instructions in: {report_path}")
    click.echo(f"     (Region-aware: different offsets for cruise vs. high-load cells)")
    click.echo(f"  3. Flash modified .bin via RGen2 Quickflash")
    click.echo(f"  4. Drive test route with OBD logger running")
    click.echo(
        f"  5. ecu-bo ingest <csv_path> --phase {mgr.current_phase} "
        f"--calibration-file {json_path}"
    )


# ---- report -------------------------------------------------------------

@cli.command()
@click.argument("run_id")
@click.option("--trial-index", "-t", required=True, type=int,
              help="Ax trial index returned by 'ecu-bo suggest'.")
def report(run_id: str, trial_index: int):
    """
    Report a completed run result to the Bayesian optimizer.

    This feeds the observed MPG and safety metrics back to the GP model,
    allowing Ax to update its surrogate and suggest better calibrations.

    RUN_ID is the run identifier (shown in 'ecu-bo ingest' output).

    \b
    Example:
        ecu-bo report run_b1_001 --trial-index 4
    """
    mgr = _get_experiment_manager()
    opt = _get_optimizer()

    # Find the run
    matching = [r for r in mgr.state.runs if r.run_id == run_id]
    if not matching:
        click.echo(f"Run '{run_id}' not found in experiment. Run 'ecu-bo ingest' first.", err=True)
        raise SystemExit(1)

    result = matching[-1]
    click.echo(f"Reporting run {run_id} (trial {trial_index}) to optimizer...")
    click.echo(f"  MPG:             {result.route_avg_mpg:.2f}")
    click.echo(f"  Safety passed:   {result.safety_passed}")

    try:
        opt.report_run_result(trial_index, result)
    except Exception as e:
        click.echo(f"Error reporting to optimizer: {e}", err=True)
        raise SystemExit(1)

    _save_all(mgr, opt)

    best = opt.get_best_calibration()
    if best:
        best_cal, best_metrics = best
        click.echo(f"\n  Best so far: MPG={best_metrics.get('route_avg_mpg', '?'):.2f}")
        click.echo(f"  Best cal:    {best_cal}")
        click.echo(f"    Timing:   cruise={best_cal.timing_cruise_deg:+.2f} deg, "
                   f"highload={best_cal.timing_highload_deg:+.2f} deg")
        click.echo(f"    Fuel:     cruise={best_cal.fuel_cruise_scalar:.4f}x, "
                   f"highload={best_cal.fuel_highload_scalar:.4f}x")


# ---- status -------------------------------------------------------------

@cli.command()
@click.option("--json", "as_json", is_flag=True, default=False, help="Output as JSON.")
def status(as_json: bool):
    """
    Show current experiment status.

    Displays phase progress, run counts, MPG statistics, and stability check.

    \b
    Example:
        ecu-bo status
        ecu-bo status --json
    """
    mgr = _get_experiment_manager()
    opt = _get_optimizer()

    if as_json:
        summary = mgr.get_experiment_summary()
        summary["optimizer"] = opt.summary()
        click.echo(json.dumps(summary, indent=2, default=str))
    else:
        click.echo(mgr.print_status())
        click.echo("")
        click.echo(opt.summary())


# ---- safety-check -------------------------------------------------------

@cli.command("safety-check")
@click.argument("csv_path")
@click.option("--phase", default="A1", help="Phase label for the run.")
def safety_check(csv_path: str, phase: str):
    """
    Parse a CSV and validate it against safety limits without adding to experiment.

    Useful for reviewing a run before deciding whether to include it.

    \b
    Example:
        ecu-bo safety-check data/run_suspicious.csv
    """
    from .data_ingestion import ingest_file
    from .safety import SafetyValidator

    click.echo(f"Safety checking {csv_path}...")

    try:
        result = ingest_file(csv_path, phase=phase)
    except Exception as e:
        click.echo(f"Error parsing CSV: {e}", err=True)
        raise SystemExit(1)

    validator = SafetyValidator(str(SAFETY_CONFIG))
    report = validator.generate_safety_report(result)
    click.echo(report)

    rollback_needed, reason = validator.check_rollback_needed(result)
    if rollback_needed:
        click.echo(f"\n⚠️  ROLLBACK RECOMMENDED: {reason}", err=True)
        raise SystemExit(2)


# ---- dashboard ----------------------------------------------------------

@cli.command()
@click.option("--output-dir", default="experiments/plots", help="Directory for plot files.")
def dashboard(output_dir: str):
    """
    Generate visualization plots for the current experiment.

    Saves PNG files to the specified directory and prints a markdown summary.

    \b
    Example:
        ecu-bo dashboard
        ecu-bo dashboard --output-dir my_plots/
    """
    from .dashboard import Dashboard

    mgr = _get_experiment_manager()
    opt = _get_optimizer()

    if not mgr.state.runs:
        click.echo("No runs recorded yet. Run 'ecu-bo ingest' first.", err=True)
        raise SystemExit(1)

    click.echo(f"Generating plots in {output_dir}...")
    dash = Dashboard(output_dir=output_dir)
    report = dash.generate_full_report(mgr, opt)

    click.echo("")
    click.echo(report)
    click.echo(f"\nPlots saved to: {output_dir}")


# ---- export -------------------------------------------------------------

@cli.command()
@click.option(
    "--output",
    "-o",
    default="experiments/experiment_export.xlsx",
    help="Output Excel file path.",
)
def export(output: str):
    """
    Export all experiment data to an Excel workbook.

    Creates sheets for: Runs, Phase Summary, Calibrations, Optimizer History.

    \b
    Example:
        ecu-bo export
        ecu-bo export --output results/final_export.xlsx
    """
    try:
        import pandas as pd
    except ImportError:
        click.echo("pandas is required for export. Install with: pip install pandas openpyxl", err=True)
        raise SystemExit(1)

    mgr = _get_experiment_manager()
    opt = _get_optimizer()

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- Runs sheet ----
    runs_data = []
    for r in mgr.state.runs:
        row = r.to_dict()
        if "calibration" in row and row["calibration"]:
            cal = row.pop("calibration")
            for k, v in cal.items():
                row[f"cal_{k}"] = v
        else:
            row.pop("calibration", None)
        row.pop("safety_violations", None)
        runs_data.append(row)

    # ---- Phase summary sheet ----
    phase_summary = []
    for phase in ["A1", "B1", "A2", "B2", "A3"]:
        ps = mgr.get_phase_summary(phase)
        phase_summary.append(ps)

    # ---- Optimizer history ----
    trials = opt.get_optimization_trace()

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        if runs_data:
            pd.DataFrame(runs_data).to_excel(writer, sheet_name="Runs", index=False)
        pd.DataFrame(phase_summary).to_excel(writer, sheet_name="Phase Summary", index=False)
        if trials:
            # Flatten trials
            flat_trials = []
            for t in trials:
                row = {"trial_index": t["trial_index"], "run_id": t["run_id"], "phase": t["phase"]}
                row.update(t.get("calibration", {}))
                row.update(t.get("metrics", {}))
                row["safety_passed"] = t.get("safety_passed", True)
                flat_trials.append(row)
            pd.DataFrame(flat_trials).to_excel(writer, sheet_name="Optimizer History", index=False)

    click.echo(f"✓ Exported experiment data to {output_path}")
    click.echo(f"  Runs:   {len(runs_data)}")
    click.echo(f"  Trials: {len(trials)}")


# ---- phase-transition ---------------------------------------------------

@cli.command("transition")
@click.option("--force", is_flag=True, default=False,
              help="Force phase transition even if stability not met.")
def transition(force: bool):
    """
    Manually transition to the next experiment phase.

    Normally called after 'ecu-bo status' confirms the current phase is stable.

    \b
    Example:
        ecu-bo transition          # Only if stable
        ecu-bo transition --force  # Override stability check
    """
    mgr = _get_experiment_manager()
    opt = _get_optimizer()

    if not mgr.is_phase_stable() and not force:
        stable_count, window_needed, max_dev = mgr.stability_progress()
        click.echo(
            f"Phase {mgr.current_phase} is not yet stable "
            f"({stable_count}/{window_needed} runs within ±2%, "
            f"max deviation: {max_dev:.1%}).",
            err=True,
        )
        click.echo("Continue running more passes, or use --force to override.", err=True)
        raise SystemExit(1)

    old_phase = mgr.current_phase
    new_phase = mgr.transition_phase()
    _save_all(mgr, opt)

    click.echo(f"✓ Transitioned: {old_phase} → {new_phase}")

    if new_phase in {"B1", "B2"}:
        click.echo(f"\nEntering treatment phase {new_phase}.")
        click.echo("Next: ecu-bo suggest  (to get optimized calibration)")
    elif new_phase in {"A2", "A3"}:
        click.echo(f"\nEntering baseline phase {new_phase} (OEM calibration).")
        click.echo("Flash back to OEM ROM before driving.")


# ---- Entry point --------------------------------------------------------

def main():
    cli()


if __name__ == "__main__":
    main()
