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


def generate_telemetry_data(num_records: int = 200, output_path: str = DATA_PATH) -> None:
    """
    Generates mock vehicle telemetry data and writes it to a JSONL file using a
    streaming approach to minimize memory footprint.
    """
    random.seed(42)

    vins = [f"VIN{str(i).zfill(5)}" for i in range(1, 11)]  # Increased to 10 vehicles
    base_time = datetime.now()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w") as f:
        for i in range(num_records):
            record = {
                "vin": random.choice(vins),
                "timestamp": (base_time - timedelta(seconds=i)).isoformat(),
                "speed_kmh": round(random.uniform(0, 130), 1),
                "engine_temp_celsius": round(random.uniform(80, 105), 1),
                "gps_location": (
                    f"{round(random.uniform(-90, 90), 4)}, {round(random.uniform(-180, 180), 4)}"
                ),
            }

            # --- INJECT ANOMALIES ---
            anomaly_chance = random.random()
            if anomaly_chance < 0.05:
                record["speed_kmh"] = random.choice([-15.0, 310.0])
            elif anomaly_chance > 0.95:
                record["engine_temp_celsius"] = 145.0

            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    import sys

    count = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    logging.basicConfig(level=logging.INFO)
    generate_telemetry_data(count, TELEMETRY_DATA_PATH)
    logger.info(f"Success! Generated {count} mock records in '{TELEMETRY_DATA_PATH}'.")
