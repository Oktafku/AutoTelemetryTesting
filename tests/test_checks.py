import pytest
from pyspark.sql import Row

from src import checks

T0 = 1_000_000
SCHEMA = (
    "veh_id int, trip int, ts_ms long, speed_kmh double, rpm double, load_pct double, "
    "powertrain string"
)


def _trip(spark, speeds, rpms, step_ms=1000, veh_id=1, trip=1, powertrain="ICE", load=30.0):
    rows = [
        Row(
            veh_id=veh_id,
            trip=trip,
            ts_ms=T0 + i * step_ms,
            speed_kmh=float(s) if s is not None else None,
            rpm=float(r) if r is not None else None,
            load_pct=load,
            powertrain=powertrain,
        )
        for i, (s, r) in enumerate(zip(speeds, rpms))
    ]
    return spark.createDataFrame(rows, SCHEMA)


@pytest.mark.req("REQ-DQ-04")
def test_out_of_range_values_are_flagged_and_quarantined(spark):
    df = checks.annotate(_trip(spark, [50, 300, 50], [2000, 2000, 9000]))

    clean, quarantined = checks.quarantine(df)

    assert [r.flag_range for r in df.orderBy("ts_ms").collect()] == [False, True, True]
    assert clean.count() == 1 and quarantined.count() == 2


@pytest.mark.req("REQ-DQ-05")
def test_impossible_speed_jump_is_flagged_but_quantisation_is_not(spark):
    # 0 -> 30 km/h in 0.5 s is 60 km/h/s (flag); 1 km/h in 0.1 s is resolution noise (no flag)
    jump = checks.annotate(_trip(spark, [0, 30], [800, 800], step_ms=500))
    noise = checks.annotate(_trip(spark, [50, 51], [2000, 2000], step_ms=100))

    assert checks.share(jump, jump.flag_accel) == 0.5
    assert checks.share(noise, noise.flag_accel) == 0.0


@pytest.mark.req("REQ-DQ-06")
def test_frozen_rpm_while_speed_changes_is_stuck(spark):
    speeds = list(range(20, 60))  # 40 s of acceleration, 1 sample per second
    df = checks.annotate(_trip(spark, speeds, [1500] * len(speeds)))

    assert checks.stuck_segments(df) == 1


@pytest.mark.req("REQ-DQ-06")
def test_rpm_zero_while_moving_is_engine_off_not_stuck(spark):
    speeds = list(range(20, 60))
    df = checks.annotate(_trip(spark, speeds, [0] * len(speeds), powertrain="HEV"))

    assert checks.stuck_segments(df) == 0


@pytest.mark.req("REQ-DQ-07")
def test_gap_share_counts_long_intervals_within_a_trip(spark):
    df = spark.createDataFrame(
        [
            Row(veh_id=1, trip=1, ts_ms=T0 + t, speed_kmh=50.0, rpm=2000.0, load_pct=30.0)
            for t in (0, 1000, 2000, 9000)  # one 7 s gap out of three intervals
        ]
    )

    assert checks.gap_share(checks.annotate(df)) == pytest.approx(1 / 3)


@pytest.mark.req("REQ-DQ-03")
def test_rpm_completeness_ignores_electric_vehicles(spark):
    ice = _trip(spark, [50, 50], [2000, 2000], veh_id=1)
    ev = _trip(spark, [50, 50], [None, None], veh_id=2, powertrain="EV")
    df = ice.unionByName(ev)

    assert checks.completeness(df, "rpm") == 0.5
    assert checks.completeness(df, "rpm", checks.COMBUSTION) == 1.0
