"""
Telemetry checks for the requirement-traced evidence report.

`annotate` adds one boolean flag column per fault type. A record with any flag goes to
quarantine; the metric functions turn flags and columns into the numbers that
requirements/telemetry_requirements.csv sets thresholds for.
"""

import pyspark.sql.functions as F
from pyspark.sql import DataFrame, Window

# Physical plausibility limits for a passenger car (REQ-DQ-03)
LIMITS = {"speed_kmh": (0.0, 250.0), "rpm": (0.0, 8000.0), "load_pct": (0.0, 300.0)}
# REQ-DQ-04: 40 km/h per second is about 1.1 g. Changes of 10 km/h or less are ignored, because
# 1 km/h speed resolution over 100 ms samples alone gives 10 km/h/s.
MAX_ACCEL_KMH_PER_S = 40.0
MIN_SPEED_STEP_KMH = 10.0
# REQ-DQ-05: engine RPM identical for this long while the car speeds up or slows down
STUCK_MIN_SECONDS = 30.0
STUCK_MIN_SPEED_RANGE_KMH = 5.0
# REQ-DQ-06
GAP_SECONDS = 5.0

FLAGS = ["flag_range", "flag_accel", "flag_stuck_rpm"]
COMBUSTION = ["ICE", "HEV"]


def _trip() -> Window:
    """Samples of one trip in time order (built lazily: needs an active Spark session)."""
    return Window.partitionBy("veh_id", "trip").orderBy("ts_ms")


def annotate(df: DataFrame) -> DataFrame:
    """Adds kinematics (dt_s, dv_kmh) and the fault flag columns."""
    out_of_range = F.lit(False)
    for col, (low, high) in LIMITS.items():
        out_of_range = out_of_range | F.coalesce(
            (F.col(col) < low) | (F.col(col) > high), F.lit(False)
        )

    df = (
        df.withColumn("dt_s", (F.col("ts_ms") - F.lag("ts_ms").over(_trip())) / 1000.0)
        .withColumn("dv_kmh", F.col("speed_kmh") - F.lag("speed_kmh").over(_trip()))
        .withColumn("flag_range", out_of_range)
        .withColumn(
            "flag_accel",
            F.coalesce(
                (F.abs("dv_kmh") > MIN_SPEED_STEP_KMH)
                & (F.abs(F.col("dv_kmh") / F.col("dt_s")) > MAX_ACCEL_KMH_PER_S),
                F.lit(False),
            ),
        )
    )
    return _flag_stuck_rpm(df)


def _flag_stuck_rpm(df: DataFrame) -> DataFrame:
    """
    A run is consecutive samples with the same non-zero RPM. RPM 0 while moving is normal
    for hybrids and EVs (engine off), so it never counts as stuck.
    """
    changed = F.coalesce(F.col("rpm") != F.lag("rpm").over(_trip()), F.lit(True))
    df = df.withColumn("_run", F.sum(changed.cast("int")).over(_trip()))
    runs = (
        df.filter((F.col("rpm") > 0) & (F.col("speed_kmh") > 5))
        .groupBy("veh_id", "trip", "_run")
        .agg(
            ((F.max("ts_ms") - F.min("ts_ms")) / 1000.0).alias("_dur"),
            (F.max("speed_kmh") - F.min("speed_kmh")).alias("_dspeed"),
        )
        .filter(
            (F.col("_dur") >= STUCK_MIN_SECONDS) & (F.col("_dspeed") >= STUCK_MIN_SPEED_RANGE_KMH)
        )
        .select("veh_id", "trip", "_run", F.lit(True).alias("flag_stuck_rpm"))
    )
    return (
        df.join(runs, ["veh_id", "trip", "_run"], "left")
        .withColumn("flag_stuck_rpm", F.coalesce("flag_stuck_rpm", F.lit(False)))
        .drop("_run")
    )


def quarantine(df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Splits an annotated batch into (clean, quarantined) records."""
    any_flag = F.greatest(*[F.col(f) for f in FLAGS])
    return df.filter(~any_flag), df.filter(any_flag)


def share(df: DataFrame, condition) -> float:
    row = df.select(F.avg(condition.cast("double")).alias("s")).first()
    return float(row["s"] or 0.0)


def identity_missing(df: DataFrame) -> float:
    return share(df, F.col("veh_id").isNull() | F.col("trip").isNull() | F.col("ts_ms").isNull())


def completeness(df: DataFrame, column: str, powertrains: list[str] | None = None) -> float:
    if powertrains:
        df = df.filter(F.col("powertrain").isin(powertrains))
    return share(df, F.col(column).isNotNull())


def gap_share(df: DataFrame) -> float:
    intervals = df.filter(F.col("dt_s").isNotNull())
    return share(intervals, F.col("dt_s") > GAP_SECONDS)


def stuck_segments(df: DataFrame) -> int:
    return df.filter("flag_stuck_rpm").select("veh_id", "trip").distinct().count()


# REQ-MON-02: speed per 1000 RPM in high gear is a property of the car (gearing, tyres).
# Its 90th percentile per vehicle stays within about 0.83-1.15 of the reference week for most
# vehicles in the sample; a km/h -> mph change moves it to 0.62.
SPEED_SCALE_BAND = (0.75, 1.33)
SPEED_SCALE_MIN_SAMPLES = 200


def _speed_per_krpm_p90(df: DataFrame) -> DataFrame:
    return (
        df.filter((F.col("speed_kmh") > 40) & (F.col("rpm") > 600))
        .groupBy("veh_id")
        .agg(
            F.count("*").alias("n"),
            F.percentile_approx(F.col("speed_kmh") / F.col("rpm") * 1000, 0.9).alias("p90"),
        )
        .filter(F.col("n") >= SPEED_SCALE_MIN_SAMPLES)
    )


def speed_scale_outliers(reference: DataFrame, current: DataFrame) -> tuple[float, list[int]]:
    """Share of vehicles whose speed-per-RPM fingerprint left the band, and their IDs."""
    low, high = SPEED_SCALE_BAND
    joined = (
        _speed_per_krpm_p90(reference)
        .alias("r")
        .join(_speed_per_krpm_p90(current).alias("c"), "veh_id")
        .withColumn("ratio", F.col("c.p90") / F.col("r.p90"))
    )
    rows = joined.select("veh_id", "ratio").collect()
    outliers = sorted(r["veh_id"] for r in rows if not low <= r["ratio"] <= high)
    return (len(outliers) / len(rows) if rows else 0.0), outliers
