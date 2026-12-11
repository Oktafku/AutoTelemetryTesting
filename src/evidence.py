"""
Requirement-traced evidence report for a batch of vehicle telemetry.

Each requirement in requirements/telemetry_requirements.csv names a metric, a comparator and a
threshold. This module measures every metric on the current batch (against a reference batch
where needed), decides pass/fail, ranks failures by risk (impact x likelihood x change) and
writes a dated JSON + Markdown report. Exit code 1 if any requirement fails, so CI can gate on it.

    uv run telemetry-evidence                       # sample data, no fault
    uv run telemetry-evidence --fault speed-mph     # simulated unit change after an update
"""

import argparse
import csv
import hashlib
import json
import logging
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pyspark.sql.functions as F
from pyspark.sql import DataFrame, SparkSession

from src import checks, maf_model
from src.drift import detect_drift
from src.ved import load_ved
from tools.faults import FAULTS

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "datasets" / "ved_sample"
REQUIREMENTS = ROOT / "requirements" / "telemetry_requirements.csv"
DRIFT_FEATURES = ["speed_kmh", "rpm", "load_pct"]


@dataclass(frozen=True)
class Requirement:
    id: str
    statement: str
    metric: str
    comparator: str
    threshold: float
    rationale: str
    impact: int
    likelihood: int
    change: int

    @property
    def risk(self) -> int:
        return self.impact * self.likelihood * self.change


@dataclass(frozen=True)
class Result:
    requirement: Requirement
    measured: float
    passed: bool
    detail: str


def load_requirements(path: Path = REQUIREMENTS) -> list[Requirement]:
    with open(path, newline="") as f:
        return [
            Requirement(
                id=row["id"],
                statement=row["statement"],
                metric=row["metric"],
                comparator=row["comparator"],
                threshold=float(row["threshold"]),
                rationale=row["rationale"],
                impact=int(row["impact"]),
                likelihood=int(row["likelihood"]),
                change=int(row["change"]),
            )
            for row in csv.DictReader(f)
        ]


def measure(
    reference: DataFrame, current: DataFrame, seed: int = 7
) -> dict[str, tuple[float, str]]:
    """All metrics the requirements refer to: name -> (value, human-readable detail)."""
    ref = checks.annotate(reference).cache()
    cur = checks.annotate(current).cache()
    ref_clean, _ = checks.quarantine(ref)
    cur_clean, cur_quarantined = checks.quarantine(cur)

    train, holdout = ref_clean.randomSplit([0.8, 0.2], seed=seed)
    model = maf_model.train(train, seed=seed)

    drift = detect_drift(ref_clean, cur_clean, DRIFT_FEATURES)
    worst = max(drift, key=lambda r: r.psi)
    n_cur, n_quarantined = cur.count(), cur_quarantined.count()
    scale_share, scale_outliers = checks.speed_scale_outliers(ref_clean, cur_clean)

    return {
        "identity_missing_share": (checks.identity_missing(cur), f"{n_cur} records"),
        "speed_completeness": (checks.completeness(cur, "speed_kmh"), "all vehicles"),
        "rpm_completeness_combustion": (
            checks.completeness(cur, "rpm", checks.COMBUSTION),
            "ICE and HEV vehicles (PHEV/EV may report no RPM)",
        ),
        "out_of_range_share": (
            checks.share(cur, F.col("flag_range")),
            ", ".join(f"{c} {lo:g}-{hi:g}" for c, (lo, hi) in checks.LIMITS.items()),
        ),
        "implausible_accel_share": (checks.share(cur, F.col("flag_accel")), "per sample"),
        "stuck_rpm_trips": (float(checks.stuck_segments(cur)), "trips with a stuck RPM run"),
        "gap_share": (checks.gap_share(cur), f"intervals > {checks.GAP_SECONDS:g} s within a trip"),
        "input_drift_max_psi": (
            worst.psi,
            ", ".join(f"{r.column} {r.psi:.3f}" for r in drift),
        ),
        "speed_scale_outlier_share": (
            scale_share,
            f"vehicles outside {checks.SPEED_SCALE_BAND}: {scale_outliers or 'none'}",
        ),
        "maf_mae_reference_holdout": (
            maf_model.mae(model, holdout),
            "random forest on rpm + load, 20 % reference hold-out",
        ),
        "maf_mae_current": (
            maf_model.mae(model, cur_clean),
            "current batch, quarantined rows excluded",
        ),
        "_quarantined": (float(n_quarantined), f"{n_quarantined} of {n_cur} records"),
    }


def evaluate(
    requirements: list[Requirement], metrics: dict[str, tuple[float, str]]
) -> list[Result]:
    results = []
    for req in requirements:
        value, detail = metrics[req.metric]
        passed = value <= req.threshold if req.comparator == "<=" else value >= req.threshold
        results.append(Result(req, value, passed, detail))
    return results


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _window(df: DataFrame) -> str:
    row = df.select(F.min("event_time").alias("a"), F.max("event_time").alias("b")).first()
    return f"{row['a']:%Y-%m-%d} to {row['b']:%Y-%m-%d}"


def _fmt(value: float) -> str:
    return f"{value:.4g}"


def render_markdown(results: list[Result], context: dict) -> str:
    failed = sorted((r for r in results if not r.passed), key=lambda r: -r.requirement.risk)
    lines = [
        f"# Telemetry evidence report: {context['current']}",
        "",
        f"- Generated: {context['generated_at']} (UTC), commit `{context['commit']}`",
        f"- Requirements: `{context['requirements_file']}` "
        f"(sha256 {context['requirements_sha256'][:12]})",
        f"- Reference batch: `{context['reference']}` ({context['reference_window']})",
        f"- Current batch: `{context['current']}` ({context['current_window']})",
        f"- Injected fault: {context['fault'] or 'none'}",
        f"- Quarantined records: {context['quarantined']}",
        f"- Result: **{len(results) - len(failed)} of {len(results)} requirements passed**",
        "",
        "## Results",
        "",
        "| Requirement | Statement | Measured | Threshold | Result | Risk |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        req = r.requirement
        lines.append(
            f"| {req.id} | {req.statement} | {_fmt(r.measured)} ({r.detail}) | "
            f"{req.comparator} {_fmt(req.threshold)} | {'PASS' if r.passed else '**FAIL**'} | "
            f"{req.risk} |"
        )
    if failed:
        lines += ["", "## Failed, highest risk first", ""]
        lines += [
            f"{i}. {r.requirement.id} (risk {r.requirement.risk}): {r.requirement.rationale}"
            for i, r in enumerate(failed, 1)
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", default=str(SAMPLE / "ved_171101_week.csv.gz"))
    parser.add_argument("--current", default=str(SAMPLE / "ved_171108_week.csv.gz"))
    parser.add_argument("--vehicles", default=str(SAMPLE / "vehicles.csv"))
    parser.add_argument(
        "--fault", choices=sorted(FAULTS), help="inject a fault into the current batch"
    )
    parser.add_argument("--out", default=str(ROOT / "reports"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    spark = (
        SparkSession.builder.appName("TelemetryEvidence")
        .master("local[*]")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    try:
        reference = load_ved(spark, args.reference, args.vehicles)
        current = load_ved(spark, args.current, args.vehicles)
        if args.fault:
            current = FAULTS[args.fault](current)

        requirements = load_requirements()
        metrics = measure(reference, current)
        results = evaluate(requirements, metrics)

        context = {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "commit": _git_commit(),
            "requirements_file": str(REQUIREMENTS.relative_to(ROOT)),
            "requirements_sha256": hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest(),
            "reference": Path(args.reference).name,
            "current": Path(args.current).name,
            "reference_window": _window(reference),
            "current_window": _window(current),
            "fault": args.fault,
            "quarantined": metrics["_quarantined"][1],
        }
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stem = f"evidence-{Path(args.current).name.split('.')[0]}" + (
            f"-{args.fault}" if args.fault else ""
        )
        (out / f"{stem}.md").write_text(render_markdown(results, context))
        (out / f"{stem}.json").write_text(
            json.dumps(
                {
                    "context": context,
                    "results": [asdict(r) | {"risk": r.requirement.risk} for r in results],
                },
                indent=2,
            )
        )
        failed = [r.requirement.id for r in results if not r.passed]
        logger.info(f"Report: {out / stem}.md; failed: {', '.join(failed) or 'none'}")
        return 1 if failed else 0
    finally:
        spark.stop()


if __name__ == "__main__":
    sys.exit(main())
