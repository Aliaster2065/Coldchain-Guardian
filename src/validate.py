
from pathlib import Path
import pandas as pd


REQUIRED_COLUMNS = [
    "reading_id",
    "timestamp",
    "inside_temp",
    "humidity",
    "outside_temp",
    "condition",
    "fault_label",
    "temp_change",
    "temp_change_3"
]

VALID_CONDITIONS = {
    "Normal",
    "Door Open",
    "Compressor Failure",
    "Power Outage"
}


def validate_dataset():

    project_root = Path(__file__).resolve().parents[1]
    file_path = project_root / "data" / "refrigerator_readings.csv"

    print("Starting dataset validation...\n")

    if not file_path.exists():
        print("FAIL: Dataset file not found.")
        return

    df = pd.read_csv(file_path, parse_dates=["timestamp"])

    results = []

    def check(name, passed):
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")
        results.append(passed)

    # 1. Check required columns
    check(
        "All required columns exist",
        all(column in df.columns for column in REQUIRED_COLUMNS)
    )

    if not all(column in df.columns for column in REQUIRED_COLUMNS):
        print("\nCannot continue: required columns are missing.")
        return

    # 2. Check dataset is not empty
    check("Dataset contains readings", len(df) > 0)

    # 3. Check missing values
    check(
        "No missing values",
        df[REQUIRED_COLUMNS].isnull().sum().sum() == 0
    )

    # 4. Check duplicate readings
    check(
        "No duplicate reading IDs",
        not df["reading_id"].duplicated().any()
    )

    check(
        "No duplicate timestamps",
        not df["timestamp"].duplicated().any()
    )

    # 5. Check operating conditions
    check(
        "Only valid operating conditions exist",
        set(df["condition"].unique()).issubset(VALID_CONDITIONS)
    )

    check(
        "All four conditions are represented",
        VALID_CONDITIONS.issubset(set(df["condition"].unique()))
    )

    # 6. Check fault labels
    expected_labels = (
        df["condition"] != "Normal"
    ).astype(int)

    check(
        "Fault labels match operating conditions",
        df["fault_label"].equals(expected_labels)
    )

    # 7. Check sensor ranges
    check(
        "Inside temperature is within 2-20°C",
        df["inside_temp"].between(2, 20).all()
    )

    check(
        "Humidity is within 35-90%",
        df["humidity"].between(35, 90).all()
    )

    check(
        "Outside temperature is within 20-45°C",
        df["outside_temp"].between(20, 45).all()
    )

    # 8. Check timestamps
    check(
        "Timestamps are in chronological order",
        df["timestamp"].is_monotonic_increasing
    )

    expected_interval = pd.Timedelta(minutes=5)

    check(
        "Readings are five minutes apart",
        df["timestamp"].diff().dropna().eq(expected_interval).all()
    )

    # 9. Check temperature-change calculations
    expected_change = (
        df["inside_temp"].diff().fillna(0).round(2)
    )

    check(
        "Temperature change is calculated correctly",
        df["temp_change"].equals(expected_change)
    )

    expected_change_3 = (
        df["inside_temp"].diff(3).fillna(0).round(2)
    )

    check(
        "Three-reading temperature change is correct",
        df["temp_change_3"].equals(expected_change_3)
    )

    # Final report
    passed = sum(results)
    total = len(results)

    print("\n------------------------------")
    print(f"Validation results: {passed}/{total} checks passed")
    print("------------------------------")

    if passed == total:
        print("Dataset passed all quality checks!")
    else:
        print("Some checks failed. Review the results above.")


if __name__ == "__main__":
    validate_dataset()
