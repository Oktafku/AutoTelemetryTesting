import logging
import time
from pathlib import Path

import pytest

from src.etl import load_raw_data, transform_gold, transform_silver
from tools.data_generator import generate_telemetry_data

logger = logging.getLogger(__name__)


@pytest.mark.performance
def test_pipeline_scalability_and_throughput(spark):
    """
    Performance Benchmark: Processes 50,000 records and validates throughput targets.
    This demonstrates the Senior Test Engineer's ability to define and verify SLIs.
    """
    num_records = 50_000
    perf_data_path = "data/perf_test_data.json"

    # 1. Generate large dataset
    start_gen = time.time()
    generate_telemetry_data(num_records, perf_data_path)
    gen_duration = time.time() - start_gen
    logger.info(f"Generated {num_records} records in {gen_duration:.2f}s")

    # 2. Measure Bronze (Load) Performance
    start_load = time.time()
    bronze_df = load_raw_data(spark, perf_data_path)
    load_count = bronze_df.count()
    load_duration = time.time() - start_load
    load_throughput = load_count / load_duration
    logger.info(f"Bronze Layer Throughput: {load_throughput:.2f} rec/sec")

    # 3. Measure Silver (Transform/Cleaning) Performance
    start_silver = time.time()
    silver_df = transform_silver(bronze_df)
    silver_count = silver_df.count()
    silver_duration = time.time() - start_silver
    silver_throughput = silver_count / silver_duration
    logger.info(f"Silver Layer Throughput: {silver_throughput:.2f} rec/sec")

    # 4. Measure Gold (Aggregations) Performance
    start_gold = time.time()
    gold_df = transform_gold(silver_df)
    gold_count = gold_df.count()
    gold_duration = time.time() - start_gold
    gold_throughput = silver_count / gold_duration  # Throughput relative to input size
    logger.info(f"Gold Layer Throughput: {gold_throughput:.2f} rec/sec (input records)")

    # --- ASSERTIONS ---
    assert load_throughput > 1000, f"Bronze performance too low: {load_throughput:.2f} rec/sec"
    assert silver_throughput > 500, f"Silver performance too low: {silver_throughput:.2f} rec/sec"
    assert gold_throughput > 200, f"Gold performance too low: {gold_throughput:.2f} rec/sec"

    assert load_count == num_records, "Data loss detected during high-volume ingestion!"
    assert gold_count > 0, "Gold layer resulted in empty dataset (unexpected given mock data)!"
    assert gold_count <= silver_count, "Integrity failure: Gold records exceed Silver records!"

    # Cleanup
    Path(perf_data_path).unlink(missing_ok=True)
