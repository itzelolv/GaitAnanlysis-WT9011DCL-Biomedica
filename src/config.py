from pathlib import Path

# Rutas principales del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
DATA_REALTIME_DIR = BASE_DIR / "data" / "real_time_data"
DATA_TEST_DIR = BASE_DIR / "data" / "test_samples"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODEL_PATH = MODELS_DIR / "gait_pipeline.joblib"


# Configuración BLE del sensor WitMotion WT9011DCL
DEVICE_NAME_PREFIX = "WT9011DCL"
UUID_DATOS = "0000ffe4-0000-1000-8000-00805f9a34fb"
UUID_COMANDO = "0000ffe9-0000-1000-8000-00805f9a34fb"
PACKET_HEADER = b"\x55\x61"
PACKET_LEN = 20

# Roles anatómicos del protocolo de marcha (pie, pantorrilla, muslo, cintura)
# Coloca la MAC conocida donde corresponda y deja None las que aún no conoces.
# Podrás asignarlas/actualizarlas en tiempo de ejecución desde consola o GUI.
SENSOR_ROLES = [
    {"role": "foot", "label": "Foot", "address": "FA:81:12:D8:44:D0"},
    {"role": "calf", "label": "Calf", "address": None},
    {"role": "thigh", "label": "Thigh", "address": None},
    {"role": "waist", "label": "Waist", "address": None},
]

# Compatibilidad con código previo que use un solo sensor por defecto
DEFAULT_SENSOR_NAME = "WTSensor1"
DEFAULT_SENSOR_ADDRESS = SENSOR_ROLES[0]["address"]


# Parámetros de adquisición y segmentación
FS = 50                                             # Frecuencia de muestreo (Hz)
WINDOW_SECONDS = 2                                  # Duración de ventana (s)
WINDOW_SIZE = FS * WINDOW_SECONDS                   # 100 muestras
OVERLAP = 0.5                                       # 50% de traslape
STEP_SIZE = int(WINDOW_SIZE * (1 - OVERLAP))        # 50 muestras
DISCARD_INITIAL_SECONDS = 1                         # Segundos descartados al inicio
DISCARD_INITIAL_SAMPLES = FS * DISCARD_INITIAL_SECONDS


# Columnas esperadas y etiquetas
SENSOR_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]
# Condiciones o patrones de marcha que definan en su protocolo
# (Por ejemplo: marcha normal vs. marcha alterada / simulada, o distintas velocidades)
PATRONES_MARCHA = ["normal", "alterada"]