import logging
from pyspark.sql import SparkSession, DataFrame
import pyspark.sql.functions as F
from src.config import TELEMETRY_DATA_PATH, LOG_DISPLAY_ROWS, LOG_TRUNCATE_LENGTH

logger = logging.getLogger(__name__)


def load_data(spark: SparkSession, file_path: str) -> DataFrame:
    """Loads JSON telemetry data into a PySpark DataFrame."""
    logger.info(f"Loading telemetry data from: {file_path}")

    import json

    with open(file_path, "r") as f:
        records = [json.loads(line) for line in f]

    return spark.createDataFrame(records, samplingRatio=1.0)


def clean_data(df: DataFrame) -> DataFrame:
    """
    Cleans the raw dataframe.
    - Drops records with missing critical identifiers (VIN or timestamp).
    """
    logger.info("Cleaning data: dropping records with missing VIN or timestamp.")
    cleaned_df = df.dropna(subset=["vin", "timestamp"])
    return cleaned_df


def detect_anomalies(df: DataFrame) -> DataFrame:
    """
    Flags records containing sensor anomalies.
    This addresses the data quality and anomaly detection requirement.
    """
    logger.info(
        "Applying anomaly detection rules (speed and engine temperature bounds)."
    )

    # Define physical boundary rules
    is_invalid_speed = (F.col("speed_kmh") < 0) | (F.col("speed_kmh") > 300)
    is_overheating = F.col("engine_temp_celsius") > 130.0

    anomaly_df = df.withColumn(
        "is_anomaly", F.when(is_invalid_speed | is_overheating, True).otherwise(False)
    )
    return anomaly_df


def aggregate_telemetry(df: DataFrame) -> DataFrame:
    """
    Aggregates data per vehicle to find the maximum engine temperature
    and average speed. Excludes anomalies from the clean aggregation.
    """
    logger.info("Aggregating healthy telemetry data per vehicle.")

    # Only aggregate healthy data
    healthy_df = df.filter(F.col("is_anomaly") == False)

    aggregated_df = healthy_df.groupBy("vin").agg(
        F.round(F.avg("speed_kmh"), 2).alias("avg_speed_kmh"),
        F.max("engine_temp_celsius").alias("max_engine_temp_celsius"),
    )
    return aggregated_df


if __name__ == "__main__":
    # Configure logging for the standalone run
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    logger.info("Starting Telemetry ETL Pipeline...")

    spark = (
        SparkSession.builder.appName("TelemetryETL").master("local[*]").getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:
        # Define the path to the mock data we generated earlier

        # Execute the pipeline steps
        raw_df = load_data(spark, TELEMETRY_DATA_PATH)
        clean_df = clean_data(raw_df)
        anomaly_df = detect_anomalies(clean_df)
        final_df = aggregate_telemetry(anomaly_df)

        logger.info("Pipeline execution completed successfully.")

        table_string = final_df._jdf.showString(
            LOG_DISPLAY_ROWS, LOG_TRUNCATE_LENGTH, False
        )
        logger.info(f"Sample of Processed Aggregated Data:\n{table_string}")

        anomalies_only_df = anomaly_df.filter(F.col("is_anomaly") == True)
        anomalies_table_string = anomalies_only_df._jdf.showString(
            LOG_DISPLAY_ROWS, LOG_TRUNCATE_LENGTH, False
        )
        logger.warning(f"Sample of Detected Anomalies:\n{anomalies_table_string}")

    except Exception as e:
        logger.exception(f"Pipeline failed due to an unexpected error: {e}")
    finally:
        logger.info("Stopping Spark session.")
        spark.stop()
