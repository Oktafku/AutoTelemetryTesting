"""
Builds the small VED sample committed in datasets/ved_sample/ from the full Vehicle Energy Dataset.

Full dataset: https://github.com/gsoh/VED (Apache-2.0). Extract the weekly CSVs from
VED_DynamicData_Part1.7z / Part2.7z first, then run:

    uv run python -m tools.build_ved_sample /path/to/extracted 171101 171108 180718

Keeps the first 30 vehicles present in every chosen week and the signals the checks use.
"""

import csv
import gzip
import sys
from pathlib import Path

OUT_DIR = Path(__file__).parent.parent / "datasets" / "ved_sample"
N_VEHICLES = 30
COLUMNS = [
    "DayNum",
    "VehId",
    "Trip",
    "Timestamp(ms)",
    "Vehicle Speed[km/h]",
    "MAF[g/sec]",
    "Engine RPM[RPM]",
    "Absolute Load[%]",
    "OAT[DegC]",
]


def _vehicles(path: Path) -> set[str]:
    with open(path, newline="") as f:
        return {row["VehId"] for row in csv.DictReader(f)}


def build(source_dir: Path, weeks: list[str]) -> None:
    files = [source_dir / f"VED_{w}_week.csv" for w in weeks]
    common = set.intersection(*(_vehicles(p) for p in files))
    keep = set(sorted(common, key=int)[:N_VEHICLES])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for week, path in zip(weeks, files):
        out = OUT_DIR / f"ved_{week}_week.csv.gz"
        with open(path, newline="") as src, gzip.open(out, "wt", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(row for row in csv.DictReader(src) if row["VehId"] in keep)
        print(f"{out.name}: {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    build(Path(sys.argv[1]), sys.argv[2:])
