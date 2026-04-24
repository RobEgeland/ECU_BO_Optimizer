# ECU BO Optimizer

Bayesian Optimization system for ECU fuel economy calibration.

**Vehicle**: 2009 Mini Cooper Clubman JCW (R55, N14 turbocharged, Bosch MEV17.2 ECU)  
**Goal**: 10%+ fuel efficiency improvement through data-driven ECU calibration  
**Method**: ABAB reversal experiment + Gaussian Process Bayesian Optimization with safety constraints

---

## Overview

This system automates the search for fuel-efficient ECU calibrations on the Mini JCW, using:

1. **OBD-II data logging** (Raspberry Pi 5 + Vgate vLinker FS, ~5 Hz) to measure real fuel economy
2. **MAF-based MPG calculation** as the optimization objective
3. **Bayesian Optimization** (Meta's Ax/BoTorch) to suggest calibrations based on prior observations
4. **ABAB reversal design** (A=OEM baseline, B=BO calibration) to statistically validate improvements
5. **Safety constraints** on coolant temp, knock proxy, fuel trims, and lambda

### Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  Laptop (Windows/Ubuntu)                │
│                                                         │
│  ┌──────────┐   ┌─────────────┐   ┌──────────────────┐ │
│  │  ecu-bo  │   │  optimizer  │   │   experiment     │ │
│  │   CLI    │──▶│  (Ax/BoTorch│──▶│   state machine  │ │
│  │ (Click)  │   │  + GP model)│   │   (ABAB phases)  │ │
│  └──────────┘   └─────────────┘   └──────────────────┘ │
│       │               │                   │             │
│       ▼               ▼                   ▼             │
│  ┌──────────┐   ┌─────────────┐   ┌──────────────────┐ │
│  │ ingest   │   │ calibration │   │    safety        │ │
│  │  (CSV    │   │  report     │   │  validator       │ │
│  │  parser) │   │  generator  │   │  (hard limits)   │ │
│  └──────────┘   └─────────────┘   └──────────────────┘ │
│       │               │                                 │
│       ▼               ▼                                 │
│  ┌──────────┐   ┌─────────────┐                        │
│  │dashboard │   │ experiments/│                        │
│  │ (plots)  │   │  *.json     │  ← persistent state    │
│  └──────────┘   └─────────────┘                        │
└─────────────────────────────────────────────────────────┘
         │                    │
         ▼                    ▼
  Raspberry Pi 5         TunerPro RT / RGen2
  (OBD logging)         (Manual ROM edit
  → run_XXX.csv          + flash via OBD)
```

### Calibration Parameters (2D search space)

Only the KFZW ignition timing map is optimized. Lambda (LAMFA), throttle (KFMIRL),
and boost (LDRXN) maps are left at OEM values.

Region boundary validated against OBD logs from 5 city runs — ~97% of drive time
falls in the cruise zone (RPM ≤ 3000, load ≤ 0.80% rl).

| Parameter | Range | Map | Region |
|-----------|-------|-----|--------|
| `timing_cruise_deg` | −3° to +3° | KFZW | RPM ≤ 3000 AND load ≤ 0.80% rl (rows 1–9, cols 1–6) |
| `timing_highload_deg` | −1° to +1° | KFZW | RPM > 3000 OR load > 0.80% rl (rows 10–12, cols 7–12) |

The high-load region has tighter bounds (±1°) because knock risk increases with RPM and boost.

### Safety Constraints

All constraints are enforced both as pre-flash validation and as GP outcome constraints in the BO:

| Metric | Warning | Hard Limit | Rollback |
|--------|---------|------------|---------|
| Max coolant temp | 220°F | 230°F | 225°F |
| Max catalyst temp | 1400°F | 1600°F | — |
| Knock proxy count | 0 | 0 | >2 |
| \|Avg LTFT\| | 10% | 15% | 12% |
| Avg lambda | — | [0.95, 1.05] | — |

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/your-repo/ecu-bo-optimizer
cd ecu-bo-optimizer

# Install core dependencies (without ax-platform for light testing)
pip install -e .

# Install with Bayesian optimization engine (large: ~1-2 GB for PyTorch)
pip install -e ".[bo]"
```

**Windows note**: If ax-platform install fails on Windows, try:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ax-platform
```

### 2. Set Up TunerPro RT

TunerPro RT is a free, community-supported ECU binary editor for Windows.

1. Download TunerPro RT from [tunerpro.net](https://www.tunerpro.net/downloadApp.htm) (free, Windows 7+)
2. You need an **XDF definition file** for the Bosch MEV17.2. Options:
   - **OldSkullTuning** ([oldskulltuning.com](https://oldskulltuning.com)) creates custom XDFs for ~€50-70. Email them your stock .bin file and they'll build one with all the maps (KFZWOP, LAMFA, KFMIRL, LDRXN, etc.). This is the recommended path.
   - **a2l2xdf** ([github.com/bri3d/a2l2xdf](https://github.com/bri3d/a2l2xdf)) — If you can source an A2L/DAMOS file for the MEV17.2, this Python tool converts it to a TunerPro XDF automatically. A2L files for Bosch ECUs sometimes circulate on tuning forums.
   - **Manual creation** — TunerPro has a built-in XDF editor. You can define map addresses, axis scaling, and data types yourself. This requires reverse-engineering the binary layout (advanced).
3. Load the XDF: In TunerPro, go to `XDF → Select XDF` and point to your `.xdf` file
4. Open your stock .bin: `File → Open Bin` and load the ROM read from your ECU via RGen2

**Important**: The XDF must define at minimum:
- `KFZW` (ignition timing — the only map the optimizer touches)

Lambda, throttle, and boost maps are left at OEM so you do not need XDF definitions
for LAMFA, KFMIRL, or LDRXN (though having them for inspection is still useful).

### 3. Initialize Experiment

```bash
# Run from the project root directory
cd ecu-bo-optimizer

ecu-bo init --name mini_jcw_economy_v1
```

This creates:
- `experiments/experiment_state.json` — experiment state
- `experiments/optimizer_state.json` — BO model state
- `experiments/calibrations/` — calibration instruction files
- `experiments/plots/` — visualization output

### 4. Run A1 Baseline (OEM ROM)

Flash the **stock OEM ROM** via RGen2 Quickflash, then drive your test route 3+ times:

```bash
# After each run, ingest the CSV from the Pi
ecu-bo ingest /path/to/pi_logs/run_001.csv --phase A1
ecu-bo ingest /path/to/pi_logs/run_002.csv --phase A1
ecu-bo ingest /path/to/pi_logs/run_003.csv --phase A1

# Check stability
ecu-bo status
```

The system will show when A1 is stable (last 3 runs within ±2%).

### 5. Get First B1 Calibration

```bash
ecu-bo suggest
```

Output example:
```
Suggested trial 0: RegionCalibration(timing_cruise=+1.50°, timing_highload=+0.50°)

Calibration instructions saved: experiments/calibrations/trial_0.md
Calibration JSON saved:         experiments/calibrations/trial_0.json
```

### 6. Apply Calibration in TunerPro RT

Open `experiments/calibrations/trial_0.md` — it contains step-by-step TunerPro RT instructions for the KFZW map only:

```
### KFZW — Ignition Timing Advance

#### Step 1: Cruise Region (rows 1-9, columns 1-6)
Offset: +1.50 deg  |  Cells: RPM 500-3000 x load 0.28-0.80% rl

TunerPro RT steps:
1. Open .bin in TunerPro RT with MINI_N14_MEV172.xdf loaded
2. Click the KFZW table (Ignition → KFZW - Ignition Timing Advance)
3. Click cell at RPM=500, load=0.28 (top-left); Shift-click RPM=3000, load=0.80
4. Right-click → Offset Selected Cells → enter +1.5000
5. Verify no cell exceeds 38 deg BTDC

#### Step 2: High-Load Region (rows 10-12 and/or columns 7-12)
Offset: +0.50 deg  |  RPM > 3000 OR load > 0.80% rl
...
```

**Alternative — skip the manual steps entirely** using the binary patcher:
```bash
python -c "
from src.kfzw_patcher import patch_bin
patch_bin('OEM_backup.bin', 'trial_0.bin',
          timing_cruise_deg=1.5, timing_highload_deg=0.5)
"
```
Then flash `trial_0.bin` directly with RGen2. The patcher applies identical offsets, includes a safety clamp at [-10, 38] deg BTDC, and can be verified with `verify_patch()`.

Flash the modified .bin via RGen2, then drive and ingest:

```bash
ecu-bo ingest /path/to/pi_logs/run_b1_001.csv \
  --phase B1 \
  --calibration-file experiments/calibrations/trial_0.json

# Report result to BO optimizer
ecu-bo report run_b1_001 --trial-index 0
```

### 7. Continue BO Loop

Repeat `suggest → apply → ingest → report` for 4–8 B1 runs. The GP model improves with each observation.

```bash
ecu-bo suggest          # Get next trial
# ... drive and log ...
ecu-bo ingest <csv> --phase B1 --calibration-file experiments/calibrations/trial_N.json
ecu-bo report <run_id> --trial-index N
```

### 8. Transition Phases (ABAB)

```bash
ecu-bo status           # Check stability

ecu-bo transition       # A1 → B1 (or B1 → A2, etc.)
```

**Phase sequence**: A1 (OEM) → B1 (BO) → A2 (OEM again) → B2 (BO again) → A3 (optional)

The reversal design validates that MPG returns to baseline when OEM is flashed back (A2), confirming
the effect is due to the calibration and not confounds (weather, traffic, etc.).

### 9. Generate Report

```bash
ecu-bo dashboard        # Save plots to experiments/plots/
ecu-bo export           # Export to Excel
```

---

## Full CLI Reference

```
ecu-bo --help

Commands:
  init         Initialize a new experiment
  ingest       Parse OBD CSV log and add run to experiment
  suggest      Get next calibration from Bayesian optimizer
  report       Report a run result to the optimizer
  status       Show experiment status
  transition   Advance to next experiment phase
  safety-check Validate a CSV against safety limits (no state changes)
  dashboard    Generate visualization plots
  export       Export experiment data to Excel
```

### `ecu-bo init`

```
ecu-bo init [--name NAME] [--force]

  --name TEXT    Experiment name (default: ecu_fuel_optimization)
  --force        Overwrite existing experiment
```

### `ecu-bo ingest`

```
ecu-bo ingest CSV_PATH [OPTIONS]

  CSV_PATH              Path to OBD log CSV from Raspberry Pi

  --run-id TEXT         Run identifier (auto-derived if omitted)
  --phase TEXT          Experiment phase: A1, B1, A2, B2 (default: current phase)
  --calibration-file    Path to CalibrationOffset JSON (from ecu-bo suggest)
  --no-safety-check     Skip safety validation
  --min-speed FLOAT     Minimum speed KPH for idle filtering (default: 10.0)
```

### `ecu-bo suggest`

```
ecu-bo suggest [OPTIONS]

  --output PATH         Save markdown calibration instructions to custom path
  --json-output PATH    Save calibration JSON to custom path
```

### `ecu-bo report`

```
ecu-bo report RUN_ID --trial-index INTEGER

  RUN_ID                Run ID (from ingest output)
  --trial-index, -t     Ax trial index (from suggest output)
```

### `ecu-bo status`

```
ecu-bo status [--json]

  --json    Output as JSON instead of formatted text
```

### `ecu-bo safety-check`

```
ecu-bo safety-check CSV_PATH [--phase PHASE]
```

### `ecu-bo dashboard`

```
ecu-bo dashboard [--output-dir DIR]
```

### `ecu-bo export`

```
ecu-bo export [--output PATH]
```

### `ecu-bo transition`

```
ecu-bo transition [--force]

  --force    Override stability check and force phase transition
```

---

## Configuration

### `config/experiment_config.yaml`

Key settings:

```yaml
experiment:
  phases: ["A1", "B1", "A2", "B2", "A3"]
  stability_window: 3        # runs needed within tolerance
  stability_tolerance: 0.02  # ±2% MPG deviation

mpg_calculation:
  method: "maf"
  stoichiometric_afr: 14.7
  gasoline_density_g_per_gallon: 2797

optimizer:
  n_initial_samples: 4    # Sobol space-filling before GP fitting
  max_iterations: 20
```

### `config/safety_limits.yaml`

Hard limits, soft limits (warnings), and rollback triggers. See the file for full documentation.
**Edit with care** — these are safety-critical values.

---

## Workflow Reference

### Complete ABAB Experiment (32+ runs)

```
Phase A1 (OEM): 8 runs
  ├── ecu-bo init
  ├── Flash OEM ROM
  ├── Drive + ingest × 8
  └── ecu-bo transition (when stable)

Phase B1 (BO): 8 runs
  ├── ecu-bo suggest → TunerPro RT → flash
  ├── Drive + ingest × 8
  ├── ecu-bo report after each run
  └── ecu-bo transition (when stable)

Phase A2 (OEM): 8 runs
  ├── Flash OEM ROM
  ├── Drive + ingest × 8
  └── ecu-bo transition (when stable)

Phase B2 (BO best): 8 runs
  ├── Flash best B1 calibration
  ├── Drive + ingest × 8
  └── ecu-bo transition (when stable)

Analysis:
  ├── ecu-bo dashboard
  ├── ecu-bo export
  └── Paired t-test: B1 vs A1, B2 vs A2
```

---

## Technical Details

### MPG Calculation

Route-average MPG uses the total-distance / total-fuel method (more accurate than averaging instantaneous MPGs):

```
fuel_gps = MAF_gps / (AFR_stoich × Lambda)      # g/s fuel flow
total_fuel_gal = Σ(fuel_gps × dt) / 2797        # grams → gallons
total_dist_mi = Σ(speed_kph × 0.621371 × dt / 3600)
route_mpg = total_dist_mi / total_fuel_gal
```

MAF-based MPG accuracy is ~80-90% vs direct fuel measurement.
Validated against fuel-level drop when available.

Reference: [HEMdata OBD fuel economy calculation](https://hemdata.com/products/dawn/enews/fuel-economy-obd/)

### Knock Proxy

No knock PID is available via generic OBD-II on the N14. The proxy uses timing retard:

```python
if TIMING_ADVANCE < rolling_mean(30s) - 2.0°:
    knock_proxy_count += 1
```

When the ECU detects knock via its internal sensor, it retards timing — this is visible
in the TIMING_ADVANCE PID. Zero tolerance enforced.

Reference: [HP Academy OEM vs Bosch knock sensor](https://www.hpacademy.com/forum/boost-control/show/oem-vs-bosch-knock-sensor/)

### Bayesian Optimization

Uses Meta's [Ax platform](https://ax.dev/) on top of [BoTorch](https://botorch.org/):

- **Initialization**: 4 Sobol quasi-random trials (space-filling)
- **Model**: SingleTaskGP per metric, ModelListGP for combined constraints
- **Acquisition**: qLogNEI with outcome constraints (reject points where P(violation) > 5%)
- **Persistence**: Ax experiment JSON + local trial history JSON

Reference: [Constrained BO for engine calibration (2025)](https://arxiv.org/pdf/2503.20493)

### ABAB Reversal Design

Statistical design from behavioral science / crossover trials:

- A = OEM baseline, B = treatment (BO calibration)
- ABAB structure validates: treatment works AND effect is reversible
- Stability criterion (SAE J1321-inspired): 3 consecutive runs within ±2% MPG
- Analysis: paired t-test on matched A/B run pairs (controlled for weather, route, conditions)

Reference: [SAE J1321 Type II fuel consumption test](https://www.sae.org/standards/j1321-fuel-consumption-test-procedure-type-ii)

---

## Project Structure

```
ecu-bo-optimizer/
├── README.md
├── requirements.txt
├── setup.py
├── config/
│   ├── experiment_config.yaml    # All experiment parameters
│   └── safety_limits.yaml       # Safety thresholds (edit with care)
├── src/
│   ├── __init__.py
│   ├── cli.py                    # Click CLI entry point
│   ├── models.py                 # RegionCalibration (2D timing), RunResult, ExperimentState
│   ├── data_ingestion.py         # OBD CSV parser → RunResult
│   ├── mpg_calculator.py         # MAF-based MPG formula
│   ├── optimizer.py              # Ax/BoTorch BO engine (2D KFZW parameter space)
│   ├── calibration.py            # CalibrationSpace + TunerPro RT report generator (KFZW only)
│   ├── kfzw_patcher.py           # Binary ROM patcher (XDF addr 0x37824, 12x12 16-bit LE)
│   ├── safety.py                 # SafetyValidator (pre-flash + post-run)
│   ├── experiment.py             # ExperimentManager (ABAB state machine)
│   └── dashboard.py              # Matplotlib visualization
├── tests/
│   ├── test_mpg_calculator.py
│   ├── test_optimizer.py
│   ├── test_safety.py
│   └── test_data_ingestion.py
├── data/
│   ├── sample_run.csv            # 300-row synthetic OBD log
│   └── generate_sample.py        # Script to regenerate sample data
└── experiments/                  # Created by ecu-bo init
    ├── experiment_state.json
    ├── optimizer_state.json
    ├── calibrations/
    └── plots/
```

---

## FAQ

**Q: Can this run without ax-platform installed?**

Yes. The optimizer falls back to Sobol random sampling when Ax is not available. This still works for exploration, but without the GP model you won't get intelligent adaptive suggestions. Install `ax-platform` for full BO capability.

**Q: Do I need a GPU?**

No. CPU-only PyTorch is fine for this 2D problem. GP fitting on 20-30 observations takes <1 second on CPU.

**Q: How do I handle different weather conditions between runs?**

Record ambient temperature via the INTAKE_TEMP_C PID (available in the Pi logger). The system stores this per-run. For analysis, you can co-vary weather conditions — this is one reason the ABAB design is recommended over simple before/after comparison.

**Q: Why is LTFT ~9% on a stock Mini?**

The N14 engine is factory-calibrated slightly lean from the factory. A LTFT of ~8-10% is normal for these engines. The safety warning threshold is set at 10% (above factory baseline) to catch deviations from a new baseline.

**Q: What if a run fails safety checks?**

The run is still stored in the experiment, but marked `safety_passed=False`. It is reported to Ax as an abandoned trial (so the GP learns to avoid unsafe regions). The calibration report and rollback instructions explain the next steps.

**Q: Can this modify binary ROM files automatically?**

**Yes, via `kfzw_patcher.py`** — but the manual TunerPro RT instructions are the primary Phase 1 workflow and are always generated first. The binary patcher (`src/kfzw_patcher.py`) uses the KFZW map address from the XDF (0x37824) to apply offsets directly to the .bin without opening TunerPro. It includes a safety clamp ([-10, 38] deg BTDC), a `verify_patch()` diff function, and a `print_kfzw_table()` for visual inspection. Either way, manual review before flashing is strongly recommended.

**Q: Why TunerPro RT instead of WinOLS?**

TunerPro RT is free and open-definition. WinOLS is powerful but costs ~€600+ and is overkill for Phase 1 where we only need to apply uniform offsets to 4 maps. TunerPro's XDF-based workflow is simpler: load an XDF that defines where the maps live in the binary, then edit values directly. The 3D graph view and compare mode are sufficient for verifying changes. If you later need advanced features (automatic checksum correction, map-pack sharing, pattern search), WinOLS or a similar tool can import/export XDF definitions.

**Q: How do I update safety limits?**

Edit `config/safety_limits.yaml`. The file is heavily commented. Hard limits should only be relaxed with explicit engineering justification. When in doubt, keep the defaults.

---

## Troubleshooting

**`ax-platform` install fails with CUDA errors**

Use CPU-only PyTorch:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install ax-platform
```

**`ecu-bo` command not found after install**

Check that the package is installed:
```bash
pip install -e .
which ecu-bo   # Linux/Mac
where ecu-bo   # Windows
```

**CSV parse error: missing SPEED_KPH**

Check that your Pi logger is writing the expected column headers. See `config/experiment_config.yaml` → `data.csv_columns` for the expected format.

**TunerPro shows raw hex values instead of engineering units**

Your XDF definition is missing the conversion formula for that map. In TunerPro's XDF editor, set the correct `Expression` (e.g., `X*0.75` for timing maps stored as raw counts). If you purchased the XDF from OldSkullTuning, contact them — scaling support is included.

**TunerPro checksum error after saving**

Bosch MEV17.2 binaries have internal checksums. TunerPro does not auto-correct them. Options:
- Use a free checksum correction plugin/tool (search for "MEV17 checksum corrector")
- Some RGen2 flash tools can correct checksums on-the-fly during write
- If flashing fails with checksum error, correct the checksum before retrying

**Stability never reached**

- Check for route consistency: same roads, similar traffic, similar time of day
- Check tire pressure: low pressure = higher rolling resistance = lower MPG
- Check fuel: consistent fuel grade (N14 prefers 93 octane)
- Cold weather: fuel economy drops in cold conditions — consider filtering by ambient temp

---

## License

MIT License. See LICENSE file.

## Contributing

This is a personal research project. Issues and PRs welcome.
