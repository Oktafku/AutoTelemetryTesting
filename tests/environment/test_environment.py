def test_spark_session_is_active(spark):
    """
    A simple test to verify that our conftest.py is providing 
    a working SparkSession.
    """
    df = spark.createDataFrame([("VIN123", 120.5)], ["vin", "speed"])
    
    assert df.count() == 1
    assert df.columns == ["vin", "speed"]