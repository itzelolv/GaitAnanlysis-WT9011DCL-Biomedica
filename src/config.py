from pathlib import Path

# ---------- Rutas ----------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
DATA_REALTIME_DIR = BASE_DIR / "data" / "real_time_data"
DATA_TEST_DIR = BASE_DIR / "data" / "test_samples"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODEL_PATH = MODELS_DIR / "gait_pipeline.joblib"

# ---------- BLE ----------
DEVICE_NAME_PREFIX = "WT9011DCL"
UUID_DATOS = "0000ffe4-0000-1000-8000-00805f9a34fb"
UUID_COMANDO = "0000ffe9-0000-1000-8000-00805f9a34fb"
PACKET_HEADER = b"\x55\x61"
PACKET_LEN = 20

# ---------- Sensores ----------
SENSOR_ROLES = [
    {"role": "foot",  "label": "Foot",  "address": "D0:1C:1B:3A:EE:9D"},
    {"role": "calf",  "label": "Calf",  "address": "DD:70:A7:9C:C7:0F"},
    {"role": "thigh", "label": "Thigh", "address": "C9:06:7F:1C:AE:0D"},
    {"role": "waist", "label": "Waist", "address": "FA:81:12:D8:44:D0"},
]

# ---------- Adquisición / ventanas ----------
FS = 50
WINDOW_SECONDS = 2
WINDOW_SIZE = FS * WINDOW_SECONDS
OVERLAP = 0.66
STEP_SIZE = int(WINDOW_SIZE * (1 - OVERLAP))

DISCARD_INITIAL_SECONDS = 5

SENSOR_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]

# ---------- Protocolo ----------
CLASES = ["normal", "tandem", "tiptoe"]
VARIANTES = ["slow", "comfortable", "fast"]

DURACION_TRIAL_S = 25
CALIBRACION_ESTATICA_S = 5
UMBRAL_TAP_G = 0.15

SUJETO = "S20"

# ---------- Traducciones (para la comunicación) ----------
CLASES_ES = {"normal": "normal", "tandem": "tandem", "tiptoe": "puntillas"}
VARIANTES_ES = {"slow": "lenta", "comfortable": "comoda", "fast": "rapida"}

INSTRUCCIONES = {
    "normal": "Camina en línea recta",
    "tandem": "Camina talón-punta en línea recta",
    "tiptoe": "Camina de puntillas",
}
