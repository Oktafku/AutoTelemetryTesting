import logging

import pyspark.sql.functions as F
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

from src.config import LOG_DISPLAY_ROWS, LOG_TRUNCATE_LENGTH, TELEMETRY_DATA_PATH

logger = logging.getLogger(__name__)

# Explicit Schema for Silver Layer Enforcement
TELEMETRY_SCHEMA = StructType(
    [
        StructField("vin", StringType(), False),
        StructField("timestamp", StringType(), False),
        StructField("speed_kmh", DoubleType(), True),
        StructField("engine_temp_celsius", DoubleType(), True),
        StructField("gps_location", StringType(), True),
    ]
)


def load_raw_data(spark: SparkSession, file_path: str) -> DataFrame:
    """
    Bronze Layer Ingestion: Loads raw JSON telemetry data.
    Uses a local bypass for JSON reading to avoid Hadoop/Java 21 issues.
    """
    logger.info(f"Bronze Layer: Loading raw telemetry from {file_path}")

    import json

    try:
        with open(file_path, "r") as f:
            records = [json.loads(line) for line in f]
        df = spark.createDataFrame(records)
        # Add audit metadata
        return df.withColumn("ingested_at", F.current_timestamp())
    except Exception as e:
        logger.error(f"Failed to load raw data: {e}")
        raise


def transform_silver(df: DataFrame) -> DataFrame:
    """
    Silver Layer Transformation:
    - Enforces schema and types.
    - Drops duplicates based on VIN and timestamp.
    - Removes records with null critical identifiers.
    - Flags sensor anomalies.
    """
    logger.info("Silver Layer: Cleaning, deduplicating, and flagging anomalies.")

    # 1. Deduplication & Null Handling
    cleaned_df = df.dropDuplicates(["vin", "timestamp"]).dropna(subset=["vin", "timestamp"])

    # 2. Type Casting & Schema Alignment
    for field in TELEMETRY_SCHEMA.fields:
        if field.name in cleaned_df.columns:
            cleaned_df = cleaned_df.withColumn(field.name, F.col(field.name).cast(field.dataType))
        else:
            # Add missing optional columns as nulls
            cleaned_df = cleaned_df.withColumn(field.name, F.lit(None).cast(field.dataType))

    # 3. Anomaly Detection Logic
    is_invalid_speed = (F.col("speed_kmh") < 0) | (F.col("speed_kmh") > 300)
    is_overheating = F.col("engine_temp_celsius") > 130.0

    silver_df = cleaned_df.withColumn(
        "is_anomaly", F.when(is_invalid_speed | is_overheating, True).otherwise(False)
    ).withColumn("processed_at", F.current_timestamp())

    return silver_df


def transform_gold(df: DataFrame) -> DataFrame:
    """
    Gold Layer Transformation:
    - Aggregates healthy telemetry data per vehicle for business reporting.
    """
    logger.info("Gold Layer: Generating vehicle health aggregations.")

    # Only aggregate healthy data
    healthy_df = df.filter(~F.col("is_anomaly"))

    gold_df = (
        healthy_df.groupBy("vin")
        .agg(
            F.round(F.avg("speed_kmh"), 2).alias("avg_speed_kmh"),
            F.max("engine_temp_celsius").alias("max_engine_temp_celsius"),
            F.count("timestamp").alias("record_count"),
        )
        .withColumn("report_generated_at", F.current_timestamp())
    )

    return gold_df


if __name__ == "__main__":
    # Configure logging for the standalone run
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    logger.info("Starting Telemetry ETL Pipeline (Local Simulation)...")

    spark = SparkSession.builder.appName("TelemetryETL").master("local[*]").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    try:
        # Execute the pipeline steps
        bronze_df = load_raw_data(spark, TELEMETRY_DATA_PATH)
        silver_df = transform_silver(bronze_df)
        gold_df = transform_gold(silver_df)

        logger.info("Pipeline execution completed successfully.")

        table_string = gold_df._jdf.showString(LOG_DISPLAY_ROWS, LOG_TRUNCATE_LENGTH, False)
        logger.info(f"Sample of Gold Data:\n{table_string}")

    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
    finally:
        spark.stop()
