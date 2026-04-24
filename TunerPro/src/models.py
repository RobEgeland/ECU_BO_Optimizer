"""
Data models for ECU BO Optimizer.

All data classes are JSON-serializable for persistence between sessions.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any


# ---------------------------------------------------------------------------
# CalibrationOffset (LEGACY — kept for backward compatibility)
# ---------------------------------------------------------------------------

@dataclass
class CalibrationOffset:
    """
    LEGACY: The original 4 global ECU parameter offsets.

    Superseded by RegionCalibration which splits each parameter into
    cruise and high-load regions for safer, more effective tuning.

    Kept for backward compatibility with existing experiment_state.json files
    and the data ingestion pipeline.

    These offsets correspond to changes applied to specific Bosch MEV17.2 maps:
      - timing_offset_deg  → KFZWOP / KFZW  (base ignition timing tables)
      - fuel_scalar        → LAMFA           (requested lambda target)
      - throttle_response_pct → KFMIRL       (load request scaling)
      - boost_offset_psi   → LDRXN           (maximum load/boost limit)

    All values are offsets from OEM; 0.0 / 1.0 means 'stock'.
    """

    # Global ignition timing offset in degrees BTDC.
    # Positive = advance, negative = retard from OEM map values.
    # Range: -3.0 to +3.0 deg
    timing_offset_deg: float = 0.0

    # Lambda target multiplier.
    # 1.0 = OEM target AFR, 1.02 = ~2% leaner than OEM.
    # Range: 0.95 to 1.05
    fuel_scalar: float = 1.0

    # Part-throttle load request scaling percentage.
    # +10 = 10% more aggressive load request at same pedal position.
    # Range: -10.0 to +10.0
    throttle_response_pct: float = 0.0

    # Boost limit reduction in PSI (economy-mode only, must be ≤ 0).
    # -1.0 = reduce maximum boost by 1 PSI from OEM limit.
    # Range: -1.0 to 0.0
    boost_offset_psi: float = 0.0

    # Optional label for human reference
    label: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CalibrationOffset":
        return cls(
            timing_offset_deg=d.get("timing_offset_deg", 0.0),
            fuel_scalar=d.get("fuel_scalar", 1.0),
            throttle_response_pct=d.get("throttle_response_pct", 0.0),
            boost_offset_psi=d.get("boost_offset_psi", 0.0),
            label=d.get("label"),
        )

    @classmethod
    def oem_baseline(cls) -> "CalibrationOffset":
        """Return the stock / OEM calibration (all zeros)."""
        return cls(label="OEM Baseline")

    def is_oem(self, tol: float = 1e-6) -> bool:
        """Return True if all parameters are at OEM values."""
        return (
            abs(self.timing_offset_deg) < tol
            and abs(self.fuel_scalar - 1.0) < tol
            and abs(self.throttle_response_pct) < tol
            and abs(self.boost_offset_psi) < tol
        )

    def to_ax_parameters(self) -> Dict[str, float]:
        """Return dict suitable for feeding into Ax AxClient."""
        return {
            "timing_offset_deg": self.timing_offset_deg,
            "fuel_scalar": self.fuel_scalar,
            "throttle_response_pct": self.throttle_response_pct,
            "boost_offset_psi": self.boost_offset_psi,
        }

    @classmethod
    def from_ax_parameters(cls, params: Dict[str, float], label: Optional[str] = None) -> "CalibrationOffset":
        return cls(
            timing_offset_deg=params["timing_offset_deg"],
            fuel_scalar=params["fuel_scalar"],
            throttle_response_pct=params["throttle_response_pct"],
            boost_offset_psi=params["boost_offset_psi"],
            label=label,
        )

    def __repr__(self) -> str:
        return (
            f"CalibrationOffset("
            f"timing={self.timing_offset_deg:+.2f}°, "
            f"fuel_scalar={self.fuel_scalar:.3f}, "
            f"throttle={self.throttle_response_pct:+.1f}%, "
            f"boost={self.boost_offset_psi:+.2f}psi"
            f")"
        )


# ---------------------------------------------------------------------------
# RegionCalibration
# ---------------------------------------------------------------------------

@dataclass
class RegionCalibration:
    """
    KFZW ignition timing calibration with separate cruise and high-load offsets.

    Region definitions (validated against OBD logs, city driving 2026-04):
      - Cruise:    RPM <= 3000 AND load <= 0.80% rl  (~97% of city drive time)
      - High-load: RPM > 3000 OR load > 0.80% rl

    Maps to KFZW (Bosch MEV17.2 main ignition timing table, 12x12).
    Only KFZW is optimized — lambda, throttle, and boost maps are left at OEM.
    """

    # Ignition timing offsets applied to KFZW cells (degrees BTDC)
    timing_cruise_deg: float = 0.0       # Range: -3.0 to +3.0
    timing_highload_deg: float = 0.0     # Range: -1.0 to +1.0

    # Optional label for human reference
    label: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RegionCalibration":
        return cls(
            timing_cruise_deg=d.get("timing_cruise_deg", 0.0),
            timing_highload_deg=d.get("timing_highload_deg", 0.0),
            label=d.get("label"),
        )

    @classmethod
    def oem_baseline(cls) -> "RegionCalibration":
        """Return the stock / OEM calibration (no offset)."""
        return cls(label="OEM Baseline")

    def is_oem(self, tol: float = 1e-6) -> bool:
        return (
            abs(self.timing_cruise_deg) < tol
            and abs(self.timing_highload_deg) < tol
        )

    def to_ax_parameters(self) -> Dict[str, float]:
        """Return 2-parameter dict for Ax AxClient."""
        return {
            "timing_cruise_deg": self.timing_cruise_deg,
            "timing_highload_deg": self.timing_highload_deg,
        }

    @classmethod
    def from_ax_parameters(cls, params: Dict[str, float], label: Optional[str] = None) -> "RegionCalibration":
        return cls(
            timing_cruise_deg=params["timing_cruise_deg"],
            timing_highload_deg=params["timing_highload_deg"],
            label=label,
        )

    def to_legacy_offset(self) -> CalibrationOffset:
        """Convert to legacy CalibrationOffset (timing average, everything else OEM)."""
        return CalibrationOffset(
            timing_offset_deg=(self.timing_cruise_deg + self.timing_highload_deg) / 2.0,
            label=self.label,
        )

    def __repr__(self) -> str:
        return (
            f"RegionCalibration("
            f"timing_cruise={self.timing_cruise_deg:+.2f}°, "
            f"timing_highload={self.timing_highload_deg:+.2f}°"
            f")"
        )


# ---------------------------------------------------------------------------
# RunResult
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    """
    Summary of a single test-run on the dyno route.

    Computed from a raw OBD CSV log after ingestion.
    Safety flags are set by the SafetyValidator before the run is reported
    to the Bayesian optimizer.
    """

    run_id: str
    phase: str
    timestamp: datetime

    # Primary objective
    route_avg_mpg: float

    # Engine metrics (route averages)
    avg_engine_load: float
    avg_timing_advance: float
    avg_stft: float      # Short-term fuel trim %
    avg_ltft: float      # Long-term fuel trim %

    # Safety-critical metrics
    max_coolant_temp_f: float
    max_catalyst_temp_f: float
    knock_proxy_count: int     # Count of timing-retard events
    avg_lambda: float

    # Derived
    avg_ltft_abs: float = 0.0  # |avg_ltft|, used as optimizer constraint metric

    # Ambient / context
    ambient_temp_f: Optional[float] = None

    # Route stats
    duration_s: float = 0.0
    distance_miles: float = 0.0

    # Status
    safety_passed: bool = True
    safety_violations: List[str] = field(default_factory=list)

    # Associated calibration (None = OEM baseline run)
    calibration: Optional[CalibrationOffset] = None

    # Notes
    notes: str = ""

    def __post_init__(self):
        self.avg_ltft_abs = abs(self.avg_ltft)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RunResult":
        cal = CalibrationOffset.from_dict(d["calibration"]) if d.get("calibration") else None
        return cls(
            run_id=d["run_id"],
            phase=d["phase"],
            timestamp=datetime.fromisoformat(d["timestamp"]),
            route_avg_mpg=d["route_avg_mpg"],
            avg_engine_load=d["avg_engine_load"],
            avg_timing_advance=d["avg_timing_advance"],
            avg_stft=d["avg_stft"],
            avg_ltft=d["avg_ltft"],
            max_coolant_temp_f=d["max_coolant_temp_f"],
            max_catalyst_temp_f=d["max_catalyst_temp_f"],
            knock_proxy_count=d["knock_proxy_count"],
            avg_lambda=d["avg_lambda"],
            avg_ltft_abs=d.get("avg_ltft_abs", abs(d["avg_ltft"])),
            ambient_temp_f=d.get("ambient_temp_f"),
            duration_s=d.get("duration_s", 0.0),
            distance_miles=d.get("distance_miles", 0.0),
            safety_passed=d.get("safety_passed", True),
            safety_violations=d.get("safety_violations", []),
            calibration=cal,
            notes=d.get("notes", ""),
        )

    def to_ax_metrics(self) -> Dict[str, float]:
        """Return dict of all metrics for Ax reporting."""
        return {
            "route_avg_mpg": self.route_avg_mpg,
            "max_coolant_temp_f": self.max_coolant_temp_f,
            "knock_proxy_count": float(self.knock_proxy_count),
            "avg_ltft_abs": self.avg_ltft_abs,
            "max_catalyst_temp_f": self.max_catalyst_temp_f,
        }

    def __repr__(self) -> str:
        return (
            f"RunResult(id={self.run_id}, phase={self.phase}, "
            f"mpg={self.route_avg_mpg:.2f}, "
            f"knock={self.knock_proxy_count}, "
            f"safety={'OK' if self.safety_passed else 'FAIL'})"
        )


# ---------------------------------------------------------------------------
# ExperimentState
# ---------------------------------------------------------------------------

@dataclass
class ExperimentState:
    """
    Tracks the complete state of an optimization experiment.

    Persisted to JSON in the experiments/ directory so that state
    survives between sessions (laptop reboots, etc.).
    """

    experiment_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    experiment_name: str = "ecu_fuel_optimization"
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)

    current_phase: str = "A1"
    phases_completed: List[str] = field(default_factory=list)

    runs: List[RunResult] = field(default_factory=list)
    calibrations_tried: List[CalibrationOffset] = field(default_factory=list)

    best_calibration: Optional[CalibrationOffset] = None
    best_mpg: float = 0.0
    baseline_mpg: float = 0.0  # Mean MPG of A1 phase

    # Ax trial IDs that have been completed (for deduplication)
    completed_ax_trial_ids: List[int] = field(default_factory=list)

    notes: str = ""

    # ---- Serialization ----

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "current_phase": self.current_phase,
            "phases_completed": self.phases_completed,
            "runs": [r.to_dict() for r in self.runs],
            "calibrations_tried": [c.to_dict() for c in self.calibrations_tried],
            "best_calibration": self.best_calibration.to_dict() if self.best_calibration else None,
            "best_mpg": self.best_mpg,
            "baseline_mpg": self.baseline_mpg,
            "completed_ax_trial_ids": self.completed_ax_trial_ids,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentState":
        runs = [RunResult.from_dict(r) for r in d.get("runs", [])]
        cals = [CalibrationOffset.from_dict(c) for c in d.get("calibrations_tried", [])]
        best_cal = CalibrationOffset.from_dict(d["best_calibration"]) if d.get("best_calibration") else None
        return cls(
            experiment_id=d.get("experiment_id", ""),
            experiment_name=d.get("experiment_name", "ecu_fuel_optimization"),
            created_at=datetime.fromisoformat(d.get("created_at", datetime.utcnow().isoformat())),
            updated_at=datetime.fromisoformat(d.get("updated_at", datetime.utcnow().isoformat())),
            current_phase=d.get("current_phase", "A1"),
            phases_completed=d.get("phases_completed", []),
            runs=runs,
            calibrations_tried=cals,
            best_calibration=best_cal,
            best_mpg=d.get("best_mpg", 0.0),
            baseline_mpg=d.get("baseline_mpg", 0.0),
            completed_ax_trial_ids=d.get("completed_ax_trial_ids", []),
            notes=d.get("notes", ""),
        )

    def save(self, filepath: Path) -> None:
        """Persist experiment state to JSON."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        self.updated_at = datetime.utcnow()
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    @classmethod
    def load(cls, filepath: Path) -> "ExperimentState":
        """Load experiment state from JSON."""
        with open(Path(filepath)) as f:
            return cls.from_dict(json.load(f))

    # ---- Convenience queries ----

    def runs_in_phase(self, phase: str) -> List[RunResult]:
        return [r for r in self.runs if r.phase == phase]

    def passed_runs(self) -> List[RunResult]:
        return [r for r in self.runs if r.safety_passed]

    def update_best(self) -> None:
        """Recompute best_calibration and best_mpg from passed runs."""
        passed = self.passed_runs()
        if not passed:
            return
        best_run = max(passed, key=lambda r: r.route_avg_mpg)
        if best_run.route_avg_mpg > self.best_mpg:
            self.best_mpg = best_run.route_avg_mpg
            self.best_calibration = best_run.calibration
