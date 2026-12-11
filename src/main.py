import logging

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession

from src.config import (
    BRONZE_DATA_PATH,
    GOLD_DATA_PATH,
    LOG_DISPLAY_ROWS,
    LOG_TRUNCATE_LENGTH,
    SILVER_DATA_PATH,
    TELEMETRY_DATA_PATH,
)
from src.drift import detect_drift, split_by_time
from src.etl import load_raw_data, transform_gold, transform_silver
from tools.data_generator import generate_telemetry_data

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    """
    Main entry point for the Telemetry Validation Framework.
    1. Generates fresh mock data.
    2. Runs the Spark ETL pipeline (Medallion Architecture).
    3. Displays results.
    """
    logger.info("Initializing Connected Vehicle Telemetry Framework...")

    # 1. Generate Mock Data
    # 5,000 records: enough for each drift window to hold > 1,000 rows (see src/drift.py)
    logger.info("Generating mock telemetry data (5,000 records)...")
    generate_telemetry_data(5_000)

    # 2. Run ETL Pipeline
    logger.info("Starting Spark session with Delta Lake support...")
    builder = (
        SparkSession.builder.appName("TelemetryFramework")
        .master("local[*]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
    )

    # Wrap the builder in the Delta configuration function
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    try:
        logger.info("Executing Medallion ETL Pipeline...")

        # 1. BRONZE LAYER (Load & Save Raw Data)
        bronze_df = load_raw_data(spark, TELEMETRY_DATA_PATH)
        logger.info(f"Writing raw data to Bronze Layer: {BRONZE_DATA_PATH}")
        bronze_df.write.format("delta").mode("overwrite").save(BRONZE_DATA_PATH)

        # 2. SILVER LAYER (Clean, Deduplicate, Flag & Save)
        silver_df = transform_silver(bronze_df)
        logger.info(f"Writing validated data to Silver Layer: {SILVER_DATA_PATH}")
        silver_df.write.format("delta").mode("overwrite").save(SILVER_DATA_PATH)

        # DRIFT CHECK (older half of the batch is the reference, newer half is current)
        reference_df, current_df = split_by_time(silver_df.filter("NOT is_anomaly"))
        drift_results = detect_drift(
            reference_df, current_df, columns=["speed_kmh", "engine_temp_celsius"]
        )
        drifted = [r.column for r in drift_results if r.drifted]
        logger.info(f"Drift check: {'drift in ' + ', '.join(drifted) if drifted else 'no drift'}")

        # 3. GOLD LAYER (Aggregate & Save)
        gold_df = transform_gold(silver_df)
        logger.info(f"Writing aggregated business data to Gold Layer: {GOLD_DATA_PATH}")
        gold_df.write.format("delta").mode("overwrite").save(GOLD_DATA_PATH)

        logger.info("Medallion Pipeline execution completed successfully.")

        # Show Results
        table_string = gold_df._jdf.showString(LOG_DISPLAY_ROWS, LOG_TRUNCATE_LENGTH, False)
        logger.info(f"Sample of Processed Gold Data (Aggregated Vehicle Health):\n{table_string}")

    except Exception as e:
        logger.exception(f"Framework execution failed: {e}")
    finally:
        logger.info("Shutting down Spark session.")
        spark.stop()


if __name__ == "__main__":
    main()
