import pytest
from pyspark.sql import Row

from src.drift import detect_drift, population_stability_index, split_by_time
from src.etl import load_raw_data, transform_silver
from tools.data_generator import generate_telemetry_data

FEATURES = ["speed_kmh", "engine_temp_celsius"]


def _silver_batch(spark, tmp_path, name, **generator_args):
    path = str(tmp_path / f"{name}.json")
    generate_telemetry_data(5_000, path, **generator_args)
    return transform_silver(load_raw_data(spark, path)).filter("NOT is_anomaly")


@pytest.fixture(scope="module")
def reference(spark, tmp_path_factory):
    return _silver_batch(spark, tmp_path_factory.mktemp("drift"), "reference", seed=1).cache()


def test_identical_data_has_zero_psi(reference):
    assert population_stability_index(reference, reference, "speed_kmh") == pytest.approx(0.0)


def test_same_distribution_is_not_flagged(spark, tmp_path, reference):
    """A new sample from the same fleet behaviour (different seed) must not raise an alarm."""
    current = _silver_batch(spark, tmp_path, "current", seed=2)

    results = detect_drift(reference, current, FEATURES)

    assert not any(r.drifted for r in results), results
    assert all(r.psi < 0.1 for r in results), results


def test_engine_temperature_shift_is_flagged(spark, tmp_path, reference):
    """
    Fleet engine temperatures run 3 C warmer (still under the 130 C row-level limit, so no
    single record is an anomaly). Only the drift check can see this; speed must stay quiet.
    """
    current = _silver_batch(spark, tmp_path, "warmer", seed=2, temp_offset_celsius=3.0)
    assert current.filter("engine_temp_celsius > 130").count() == 0

    results = {r.column: r for r in detect_drift(reference, current, FEATURES)}

    assert results["engine_temp_celsius"].drifted, results
    assert not results["speed_kmh"].drifted, results


def test_split_by_time_puts_older_records_in_reference(spark):
    df = spark.createDataFrame(
        [Row(timestamp=f"2026-01-01T12:00:0{i}", speed_kmh=float(i)) for i in range(6)]
    )

    older, newer = split_by_time(df)

    assert older.count() + newer.count() == 6
    assert max(r.speed_kmh for r in older.collect()) < min(r.speed_kmh for r in newer.collect())
