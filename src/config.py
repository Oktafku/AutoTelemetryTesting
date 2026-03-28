from pathlib import Path

# General config
PROJECT_ROOT = Path(__file__).parent.parent

TELEMETRY_DATA_PATH = str(PROJECT_ROOT / "data" / "telemetry_data.json")

# PySpark output log config
LOG_DISPLAY_ROWS = 5
LOG_TRUNCATE_LENGTH = 20

# Medallion Architecture Paths
BRONZE_DATA_PATH = str(PROJECT_ROOT / "data" / "bronze_telemetry")
SILVER_DATA_PATH = str(PROJECT_ROOT / "data" / "silver_telemetry")
GOLD_DATA_PATH = str(PROJECT_ROOT / "data" / "gold_telemetry")
