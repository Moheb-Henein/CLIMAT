"""
CLIMAT - Climate Data Analysis Tool

Loads climate data from a CSV file, computes basic statistics,
and prints a summary report.
"""

import argparse
import csv
import sys
from statistics import mean, stdev


def load_data(filepath):
    """Load climate records from a CSV file.

    Expected columns: date, temperature, precipitation
    Returns a list of dicts with float values for temperature and precipitation.
    """
    records = []
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for lineno, row in enumerate(reader, start=2):
            try:
                records.append(
                    {
                        "date": row["date"],
                        "temperature": float(row["temperature"]),
                        "precipitation": float(row["precipitation"]),
                    }
                )
            except (ValueError, KeyError) as exc:
                raise ValueError(
                    f"Invalid data on line {lineno} of '{filepath}': {exc}"
                ) from exc
    return records


def compute_statistics(records):
    """Compute mean and standard deviation for temperature and precipitation."""
    temperatures = [r["temperature"] for r in records]
    precipitations = [r["precipitation"] for r in records]
    return {
        "count": len(records),
        "temp_mean": mean(temperatures),
        "temp_stdev": stdev(temperatures) if len(temperatures) > 1 else 0.0,
        "precip_mean": mean(precipitations),
        "precip_stdev": stdev(precipitations) if len(precipitations) > 1 else 0.0,
    }


def print_report(stats):
    """Print a formatted statistics report."""
    print("=" * 40)
    print("        CLIMAT — Statistics Report")
    print("=" * 40)
    print(f"Records analyzed : {stats['count']}")
    print(f"Temperature (°C) : mean={stats['temp_mean']:.2f}, σ={stats['temp_stdev']:.2f}")
    print(f"Precipitation(mm): mean={stats['precip_mean']:.2f}, σ={stats['precip_stdev']:.2f}")
    print("=" * 40)


def main():
    parser = argparse.ArgumentParser(description="Analyze climate data from a CSV file.")
    parser.add_argument("--input", required=True, help="Path to the input CSV file")
    args = parser.parse_args()

    records = load_data(args.input)
    if not records:
        print("No records found in the input file.", file=sys.stderr)
        sys.exit(1)

    stats = compute_statistics(records)
    print_report(stats)


if __name__ == "__main__":
    main()
