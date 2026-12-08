
from pathlib import Path

import numpy as np
import pandas as pd


def create_condition_schedule(samples, rng):
    """Place fault events at different points in the simulated timeline."""

    conditions = np.full(samples, "Normal", dtype=object)
    occupied = np.zeros(samples, dtype=bool)

    events_per_type = max(1, samples // 200)

    event_types = [
        ("Door Open", 4, 7),
        ("Compressor Failure", 15, 24),
        ("Power Outage", 8, 15),
    ]

    events = []

    for condition, minimum, maximum in event_types:
        for _ in range(events_per_type):
            events.append((condition, minimum, maximum))

    rng.shuffle(events)

    for condition, minimum, maximum in events:
        max_duration = min(maximum, max(4, samples // 10))
        min_duration = min(minimum, max_duration)

        duration = int(rng.integers(min_duration, max_duration + 1))

        possible_starts = []

        for start in range(samples - duration + 1):
            left = max(0, start - 3)
            right = min(samples, start + duration + 3)

            if not occupied[left:right].any():
                possible_starts.append(start)

        if not possible_starts:
            continue

        start = int(rng.choice(possible_starts))

        conditions[start:start + duration] = condition
        occupied[start:start + duration] = True

    return conditions


def generate_readings(samples=1000, seed=42, interval_minutes=5):

    if samples < 50:
        raise ValueError("Generate at least 50 readings.")

    if interval_minutes <= 0:
        raise ValueError("Interval must be greater than zero.")

    rng = np.random.default_rng(seed)

    # Create a simulated timeline
    timestamps = pd.date_range(
        start="2026-12-01 00:00:00",
        periods=samples,
        freq=f"{interval_minutes}min"
    )

    # Create normal and faulty operating periods
    conditions = create_condition_schedule(samples, rng)

    # Simulate changing outside temperatures
    outside_temps = (
        31
        + 4 * np.sin(
            2 * np.pi * (
                (timestamps.hour + timestamps.minute / 60) - 9
            ) / 24
        )
        + rng.normal(0, 0.5, samples)
    )

    inside_temp = 4.0
    humidity = 55.0

    readings = []

    for i in range(samples):

        condition = conditions[i]

        ambient_heat = max(outside_temps[i] - 20, 0) * 0.002

        # Calculate temperature changes for each condition
        if condition == "Normal":

            if inside_temp > 4.2:
                cooling = 0.08
            elif inside_temp < 3.8:
                cooling = 0.01
            else:
                cooling = 0.045

            temperature_change = (
                ambient_heat - cooling + rng.normal(0, 0.035)
            )

            humidity_change = (
                -0.08 * (humidity - 55) + rng.normal(0, 0.25)
            )

        elif condition == "Door Open":

            temperature_change = (
                0.22 + ambient_heat + rng.normal(0, 0.045)
            )

            humidity_change = 0.28 + rng.normal(0, 0.30)

        elif condition == "Compressor Failure":

            temperature_change = (
                0.085 + ambient_heat + rng.normal(0, 0.035)
            )

            humidity_change = 0.05 + rng.normal(0, 0.20)

        else:  # Power Outage

            temperature_change = (
                0.12 + ambient_heat + rng.normal(0, 0.04)
            )

            humidity_change = 0.08 + rng.normal(0, 0.25)

        # Update refrigerator readings
        inside_temp = float(
            np.clip(inside_temp + temperature_change, 2.0, 20.0)
        )

        humidity = float(
            np.clip(humidity + humidity_change, 35.0, 90.0)
        )

        readings.append({
            "reading_id": i + 1,
            "timestamp": timestamps[i],
            "inside_temp": round(inside_temp, 2),
            "humidity": round(humidity, 2),
            "outside_temp": round(float(outside_temps[i]), 2),
            "condition": condition,
            "fault_label": 0 if condition == "Normal" else 1
        })

    df = pd.DataFrame(readings)

    # Calculate temperature trends from previous readings
    df["temp_change"] = df["inside_temp"].diff().fillna(0).round(2)

    df["temp_change_3"] = (
        df["inside_temp"].diff(3).fillna(0).round(2)
    )

    return df


if __name__ == "__main__":

    df = generate_readings()

    # Save dataset in the project's data folder
    project_root = Path(__file__).resolve().parents[1]
    output_folder = project_root / "data"
    output_folder.mkdir(parents=True, exist_ok=True)

    output_file = output_folder / "refrigerator_readings.csv"

    df.to_csv(output_file, index=False)

    print("Dataset generated successfully!")
    print(f"Total readings: {len(df)}")
    print(f"Saved to: {output_file}")

    print("\nFirst 10 readings:")
    print(df.head(10))

    print("\nCondition distribution:")
    print(df["condition"].value_counts())

    print(
        f"\nFaulty readings: {df['fault_label'].sum()} "
        f"({df['fault_label'].mean() * 100:.1f}%)"
    )
