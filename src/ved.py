"""Loads the Vehicle Energy Dataset (VED) weekly CSVs into a typed Spark DataFrame."""

import pyspark.sql.functions as F
from pyspark.sql import DataFrame, SparkSession

# DayNum 1.0 = 2017-11-01 00:00 local time (VED README)
_VED_EPOCH = "2017-10-31 00:00:00"

_RENAME = {
    "VehId": "veh_id",
    "Trip": "trip",
    "Timestamp(ms)": "ts_ms",
    "DayNum": "day_num",
    "Vehicle Speed[km/h]": "speed_kmh",
    "Engine RPM[RPM]": "rpm",
    "MAF[g/sec]": "maf_gs",
    "Absolute Load[%]": "load_pct",
    "OAT[DegC]": "oat_c",
}


def load_ved(spark: SparkSession, path: str, vehicles_path: str) -> DataFrame:
    """Reads a VED week (CSV or CSV.gz) and joins each vehicle's powertrain (ICE/HEV/PHEV/EV)."""
    raw = spark.read.csv(path, header=True, inferSchema=True, nullValue="NaN")
    df = raw.select([F.col(f"`{src}`").alias(dst) for src, dst in _RENAME.items()])
    df = df.select(
        F.col("veh_id").cast("int"),
        F.col("trip").cast("int"),
        F.col("ts_ms").cast("long"),
        (F.unix_timestamp(F.lit(_VED_EPOCH)) + F.col("day_num") * 86400)
        .cast("timestamp")
        .alias("event_time"),
        *[F.col(c).cast("double") for c in ["speed_kmh", "rpm", "maf_gs", "load_pct", "oat_c"]],
    )
    vehicles = spark.read.csv(vehicles_path, header=True).select(
        F.col("VehId").cast("int").alias("veh_id"), F.col("Powertrain").alias("powertrain")
    )
    return df.join(F.broadcast(vehicles), "veh_id", "left")
