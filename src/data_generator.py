"""
Module for generating mock telemetry data for testing the ETL pipeline.
Simulates realistic vehicle data including VINs, timestamps, and sensor readings.
Includes logic for injecting anomalies to test validation rules.
"""

import json
import logging
import os
import random
from datetime import datetime, timedelta

from src.config import TELEMETRY_DATA_PATH

DATA_PATH = "data/telemetry_data.json"

logger = logging.getLogger(__name__)


def generate_telemetry_data(num_records: int = 200) -> None:
    """
    Generates mock vehicle telemetry data and writes it to a JSONL file.

    Args:
        num_records: The number of telemetry records to generate.
    """
    data = []
    # Create 5 mock Vehicle Identification Numbers (VINs)
    vins = [f"VIN{str(i).zfill(5)}" for i in range(1, 6)]

    base_time = datetime.now()

    for i in range(num_records):
        record = {
            "vin": random.choice(vins),
            "timestamp": (base_time - timedelta(minutes=i)).isoformat(),
            "speed_kmh": round(random.uniform(0, 130), 1),
            "engine_temp_celsius": round(random.uniform(80, 105), 1),
            "gps_location": (
                f"{round(random.uniform(-90, 90), 4)}, {round(random.uniform(-180, 180), 4)}"
            ),
        }

        # --- INJECT ANOMALIES FOR TESTING ---
        anomaly_chance = random.random()
        if anomaly_chance < 0.05:
            # 5% chance of impossible speed (negative or insanely fast)
            record["speed_kmh"] = random.choice([-15.0, 310.0])
        elif anomaly_chance > 0.95:
            # 5% chance of critical engine overheating
            record["engine_temp_celsius"] = 145.0

        data.append(record)

    with open(DATA_PATH, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")


if __name__ == "__main__":
    os.makedirs(os.path.dirname(TELEMETRY_DATA_PATH), exist_ok=True)
    generate_telemetry_data(200)
    logger.info("Success! Generated 200 mock records in 'telemetry_data.json'.")
