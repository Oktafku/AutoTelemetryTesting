import logging
import pytest
from pyspark.sql import SparkSession

# Suppress overly verbose PySpark logging during tests
logging.getLogger("py4j").setLevel(logging.ERROR)

@pytest.fixture(scope="session")
def spark():
    """
    Creates a session-scoped SparkSession for Pytest.
    Using scope='session' ensures the Spark context is created only once 
    per test run, drastically reducing test execution time.
    """
    spark_session = (
        SparkSession.builder
        .master("local[2]") # Use 2 local cores
        .appName("TelemetryTestFramework")
        # Reducing it to 4 speeds up local aggregations significantly.
        .config("spark.sql.shuffle.partitions", "4") 
        .config("spark.ui.enabled", "false")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )
    
    yield spark_session
    
    spark_session.stop()