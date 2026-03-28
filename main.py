import logging

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession

from src.config import LOG_DISPLAY_ROWS, LOG_TRUNCATE_LENGTH, TELEMETRY_DATA_PATH
from src.data_generator import generate_telemetry_data
from src.etl import aggregate_telemetry, clean_data, detect_anomalies, load_data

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
    2. Runs the Spark ETL pipeline.
    3. Displays results.
    """
    logger.info("Initializing Connected Vehicle Telemetry Framework...")

    # 1. Generate Mock Data
    logger.info("Generating mock telemetry data (200 records)...")
    generate_telemetry_data(200)

    # 2. Run ETL Pipeline
    logger.info("Starting Spark session with Delta Lake support...")
    builder = (
        SparkSession.builder.appName("TelemetryFramework")
        .master("local[*]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog"
        )
    )

    # Wrap the builder in the Delta configuration function
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    try:
        logger.info("Executing ETL Pipeline steps...")

        # Load
        raw_df = load_data(spark, TELEMETRY_DATA_PATH)

        # Clean
        clean_df = clean_data(raw_df)

        # Anomaly Detection
        anomaly_df = detect_anomalies(clean_df)

        # Aggregation
        final_df = aggregate_telemetry(anomaly_df)

        logger.info("Pipeline execution completed successfully.")

        # Show Results
        table_string = final_df._jdf.showString(LOG_DISPLAY_ROWS, LOG_TRUNCATE_LENGTH, False)
        logger.info(f"Sample of Processed Aggregated Data:\n{table_string}")

    except Exception as e:
        logger.exception(f"Framework execution failed: {e}")
    finally:
        logger.info("Shutting down Spark session.")
        spark.stop()


if __name__ == "__main__":
    main()
