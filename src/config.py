from pathlib import Path

# Rutas
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
METRICS = ROOT / "reports" / "metrics"

RAW_FILE = DATA_RAW / "MiningProcess_Flotation_Plant_Database.csv"

# Parámetros del proyecto
RANDOM_STATE = 42
TARGET_REG = "% Silica Concentrate"
LEAKAGE_COLS = ["% Iron Concentrate"]  # viene del laboratorio: no se usa como feature
SILICA_THRESHOLD = None                # se define después del EDA