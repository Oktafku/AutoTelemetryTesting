"""End-to-end: the evidence report on the committed VED sample, clean and with injected faults."""

import pytest

from src import evidence
from src.ved import load_ved
from tools.faults import FAULTS

SAMPLE = evidence.SAMPLE


@pytest.fixture(scope="module")
def batches(spark):
    vehicles = str(SAMPLE / "vehicles.csv")
    reference = load_ved(spark, str(SAMPLE / "ved_171101_week.csv.gz"), vehicles).cache()
    current = load_ved(spark, str(SAMPLE / "ved_171108_week.csv.gz"), vehicles).cache()
    return reference, current


def _failed(reference, current):
    results = evidence.evaluate(evidence.load_requirements(), evidence.measure(reference, current))
    return {r.requirement.id for r in results if not r.passed}


def test_every_requirement_has_a_metric_and_risk():
    requirements = evidence.load_requirements()

    assert len({r.id for r in requirements}) == len(requirements)
    assert all(r.comparator in ("<=", ">=") and r.rationale for r in requirements)
    assert all(1 <= v <= 3 for r in requirements for v in (r.impact, r.likelihood, r.change))


def test_clean_week_passes_every_requirement(batches):
    assert _failed(*batches) == set()


@pytest.mark.parametrize(
    "fault, expected",
    [
        ("stuck-rpm", {"REQ-DQ-06"}),
        ("speed-mph", {"REQ-MON-02"}),
        ("load-scaled", {"REQ-MON-01"}),
    ],
)
def test_injected_fault_fails_its_requirement(batches, fault, expected):
    reference, current = batches

    assert _failed(reference, FAULTS[fault](current)) == expected


def test_markdown_report_lists_failures_by_risk():
    low = evidence.Requirement("REQ-A", "a", "m", "<=", 0, "low", 1, 1, 1)
    high = evidence.Requirement("REQ-B", "b", "m", "<=", 0, "high", 3, 3, 3)
    results = [evidence.Result(low, 1, False, ""), evidence.Result(high, 1, False, "")]
    context = dict.fromkeys(
        ["generated_at", "commit", "requirements_file", "reference", "current"], "x"
    ) | {
        "requirements_sha256": "0" * 64,
        "reference_window": "w",
        "current_window": "w",
        "fault": None,
        "quarantined": "0 of 1 records",
    }

    report = evidence.render_markdown(results, context)

    assert "0 of 2 requirements passed" in report
    assert report.index("1. REQ-B") < report.index("2. REQ-A")
