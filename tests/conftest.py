import logging

import pytest
from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession

# Suppress overly verbose PySpark logging during tests
logging.getLogger("py4j").setLevel(logging.ERROR)


@pytest.fixture(scope="session")
def spark():
    """
    Creates a session-scoped SparkSession for Pytest with Delta Lake support.
    """
    builder = (
        SparkSession.builder.master("local[2]")
        .appName("TelemetryTestFramework")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog"
        )
    )

    spark_session = configure_spark_with_delta_pip(builder).getOrCreate()

    yield spark_session

    spark_session.stop()
