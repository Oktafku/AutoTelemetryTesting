"""
Fault injection for the evidence demo and tests. Each function returns a copy of a VED batch
with one realistic telemetry fault, so the matching requirement should fail.
"""

import pyspark.sql.functions as F
from pyspark.sql import DataFrame

KMH_PER_MPH = 1.609344


def speed_in_mph(df: DataFrame, share_of_vehicles: float = 0.5) -> DataFrame:
    """After a (simulated) logger software update, part of the fleet reports speed in mph."""
    affected = F.abs(F.hash("veh_id")) % 100 < int(share_of_vehicles * 100)
    return df.withColumn(
        "speed_kmh",
        F.when(affected, F.col("speed_kmh") / KMH_PER_MPH).otherwise(F.col("speed_kmh")),
    )


def stuck_rpm(df: DataFrame, trips: int = 3) -> DataFrame:
    """The RPM signal freezes at its first moving value for the first `trips` long trips."""
    long_trips = (
        df.groupBy("veh_id", "trip")
        .agg(((F.max("ts_ms") - F.min("ts_ms")) / 1000).alias("dur"))
        .filter("dur > 300")
        .orderBy("veh_id", "trip")
        .limit(trips)
        .withColumn("_stuck", F.lit(True))
        .drop("dur")
    )
    frozen = (
        df.join(long_trips, ["veh_id", "trip"])
        .filter("rpm > 0 AND speed_kmh > 5")
        .groupBy("veh_id", "trip")
        .agg(F.min_by("rpm", "ts_ms").alias("_frozen_rpm"), F.min("ts_ms").alias("_from_ts"))
    )
    return (
        df.join(frozen, ["veh_id", "trip"], "left")
        .withColumn(
            "rpm",
            F.when(F.col("ts_ms") >= F.col("_from_ts"), F.col("_frozen_rpm")).otherwise(
                F.col("rpm")
            ),
        )
        .drop("_frozen_rpm", "_from_ts")
    )


FAULTS = {"speed-mph": speed_in_mph, "stuck-rpm": stuck_rpm}


def load_scaled(df: DataFrame, factor: float = 0.7) -> DataFrame:
    """A calibration change scales the reported absolute load; the MAF estimator's input shifts."""
    return df.withColumn("load_pct", F.col("load_pct") * factor)


FAULTS["load-scaled"] = load_scaled
