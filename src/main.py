import logging

from delta import configure_spark_with_delta_pip
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession

from src.config import (
    BRONZE_DATA_PATH,
    GOLD_DATA_PATH,
    LOG_DISPLAY_ROWS,
    LOG_TRUNCATE_LENGTH,
    SILVER_DATA_PATH,
    TELEMETRY_DATA_PATH,
)
from src.data_generator import generate_telemetry_data
from src.etl import load_raw_data, transform_gold, transform_silver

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
    logger.info("Generating mock telemetry data (200 records)...")
    generate_telemetry_data(200)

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

        # 3. GOLD LAYER (Aggregate & Save)
        gold_df = transform_gold(silver_df)
        logger.info(f"Writing aggregated business data to Gold Layer: {GOLD_DATA_PATH}")
        gold_df.write.format("delta").mode("overwrite").save(GOLD_DATA_PATH)

        logger.info("Medallion Pipeline execution completed successfully.")

        # ML Model Training and Validation
        logger.info("Preparing data for ML model training...")
        ml_df = silver_df.selectExpr(
            "speed_kmh as feature1",
            "engine_temp_celsius as feature2",
            "cast(is_anomaly as int) as label",
        )

        assembler = VectorAssembler(inputCols=["feature1", "feature2"], outputCol="features")
        assembled_df = assembler.transform(ml_df)

        train_data, test_data = assembled_df.randomSplit([0.8, 0.2], seed=42)

        logger.info("Training ML model...")
        lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=10)
        lr_model = lr.fit(train_data)

        logger.info("Evaluating ML model...")
        predictions = lr_model.transform(test_data)
        evaluator = MulticlassClassificationEvaluator(labelCol="label")
        accuracy = evaluator.evaluate(predictions, {evaluator.metricName: "accuracy"})

        logger.info(f"ML Model Accuracy: {accuracy:.2f}")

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
