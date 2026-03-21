"""
Generate a realistic sample OBD CSV for the 2009 Mini Cooper Clubman JCW (N14).

Simulates a ~60-second highway cruise segment:
  - RPM ~2500 (cruising in 6th gear at ~60 MPH)
  - SPEED ~100 KPH (~62 MPH)
  - ENGINE_LOAD ~60%
  - MAF ~22 g/s (gives ~28-30 MPG)
  - STFT ±5%, LTFT ~9% (N14 runs lean from factory, LTFT slightly positive is normal)
  - TIMING_ADVANCE ~25-30° BTDC
  - COOLANT_TEMP ~90°C (~194°F)
  - CATALYST_TEMP ~470°C (~878°F)

Format: RUN_ID,TIME_ISO,RPM,SPEED_KPH,LOAD_PCT,THROTTLE_PCT,STFT1_PCT,LTFT1_PCT,MAF_gps
+ optional: COOLANT_TEMP_C,INTAKE_TEMP_C,TIMING_ADVANCE,COMMANDED_EQUIV_RATIO,CATALYST_TEMP_C,FUEL_LEVEL_PCT

Run: python data/generate_sample.py
"""

import csv
import math
import random
from datetime import datetime, timedelta
from pathlib import Path


def generate_sample_run(
    output_path: str = "data/sample_run.csv",
    n_rows: int = 300,
    sample_rate_hz: float = 5.0,
    run_id: str = "SAMPLE_001",
    seed: int = 42,
):
    random.seed(seed)

    start_time = datetime(2024, 3, 15, 9, 30, 0)
    dt = timedelta(seconds=1.0 / sample_rate_hz)

    # Simulate realistic driving:
    # - First 30 rows: slight acceleration from 80→100 KPH
    # - Middle 200 rows: steady highway cruise at 100 KPH
    # - Last 70 rows: brief deceleration + steady at 95 KPH

    rows = []
    for i in range(n_rows):
        t = start_time + timedelta(milliseconds=i * 200)
        progress = i / n_rows

        # Speed profile (KPH)
        if i < 30:
            speed_base = 80.0 + i * (20.0 / 30)  # accelerate 80→100
        elif i < 230:
            speed_base = 100.0  # steady cruise
        else:
            speed_base = 100.0 - (i - 230) * 0.07  # gentle deceleration
        speed = max(0, speed_base + random.gauss(0, 1.5))

        # RPM correlates with speed (6th gear, ~42 km/h per 1000 RPM for N14)
        rpm_base = max(800, speed * 24.5)  # ~2450 RPM at 100 KPH
        rpm = rpm_base + random.gauss(0, 30)

        # Engine load
        load_base = 58.0 + (speed - 100) * 0.3
        load = max(5, load_base + random.gauss(0, 2.5))

        # Throttle position
        throttle_base = max(0, min(100, load * 0.35 + random.gauss(0, 1.5)))

        # MAF (g/s) — correlates with load and RPM
        # N14 at cruise: ~22 g/s
        maf_base = load * 0.35 + rpm * 0.0012 - 5.0
        maf = max(0.5, maf_base + random.gauss(0, 0.4))

        # Fuel trims — N14 typically has LTFT ~+9% due to factory lean calibration
        stft = random.gauss(2.0, 1.8)  # STFT oscillates ±5% around 0
        stft = max(-8.0, min(8.0, stft))
        ltft = 9.0 + random.gauss(0, 0.3)  # LTFT stable at ~9%

        # Timing advance (degrees BTDC)
        # N14 at cruise: ~25-30° advance, dips slightly under load
        timing_base = 28.0 - (load - 60) * 0.05
        timing = timing_base + random.gauss(0, 0.8)

        # Lambda (commanded equivalence ratio)
        # Close to 1.0 in closed-loop cruise
        lambda_cmd = 1.000 + random.gauss(0, 0.008)
        lambda_cmd = max(0.95, min(1.05, lambda_cmd))

        # Coolant temp (stabilized at ~90°C = 194°F)
        coolant_c = 90.0 + random.gauss(0, 1.0)

        # Intake air temp (~25°C at moderate ambient)
        intake_c = 25.0 + progress * 3.0 + random.gauss(0, 1.5)  # slight heat soak

        # Catalyst temp (~450-480°C at cruise)
        cat_c = 465.0 + random.gauss(0, 8.0)

        # Fuel level (slow decline)
        fuel_level_pct = 55.0 - progress * 1.2  # ~1% drop over this short run

        rows.append({
            "RUN_ID": run_id,
            "TIME_ISO": t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}",
            "RPM": round(rpm, 0),
            "SPEED_KPH": round(speed, 2),
            "LOAD_PCT": round(load, 2),
            "THROTTLE_PCT": round(throttle_base, 2),
            "STFT1_PCT": round(stft, 3),
            "LTFT1_PCT": round(ltft, 3),
            "MAF_gps": round(maf, 3),
            "COOLANT_TEMP_C": round(coolant_c, 1),
            "INTAKE_TEMP_C": round(intake_c, 1),
            "TIMING_ADVANCE": round(timing, 2),
            "COMMANDED_EQUIV_RATIO": round(lambda_cmd, 4),
            "CATALYST_TEMP_C": round(cat_c, 1),
            "FUEL_LEVEL_PCT": round(fuel_level_pct, 1),
        })

    # Write CSV
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {n_rows} rows → {output_path}")
    print(f"  Speed: {min(r['SPEED_KPH'] for r in rows):.1f} - {max(r['SPEED_KPH'] for r in rows):.1f} KPH")
    print(f"  MAF: {min(r['MAF_gps'] for r in rows):.2f} - {max(r['MAF_gps'] for r in rows):.2f} g/s")
    print(f"  Coolant: {min(r['COOLANT_TEMP_C'] for r in rows):.1f} - {max(r['COOLANT_TEMP_C'] for r in rows):.1f} °C")


if __name__ == "__main__":
    import os
    # Run from project root
    script_dir = Path(__file__).parent.parent
    os.chdir(script_dir)
    generate_sample_run("data/sample_run.csv")
