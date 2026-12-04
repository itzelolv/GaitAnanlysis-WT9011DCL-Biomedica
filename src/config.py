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

# Colocar las direcciones de los sensores faltantes.

SENSOR_ROLES = [
    {"role": "foot", "label": "Foot", "address": "D0:1C:1B:3A:EE:9D"},
    {"role": "calf", "label": "Calf", "address": "DD:70:A7:9C:C7:0F"},
    {"role": "thigh", "label": "Thigh", "address": "C9:06:7F:1C:AE:0D"},
    {"role": "waist", "label": "Waist", "address": "FA:81:12:D8:44:D0"},
]



# Compatibilidad con código previo que use un solo sensor por defecto
#ah??? 

DEFAULT_SENSOR_NAME = "WTSensor1"
DEFAULT_SENSOR_ADDRESS = SENSOR_ROLES[0]["address"]


# Parámetros de adquisición y segmentación
# Revisar parámetros para el procesamiento 

FS = 50                                             # Frecuencia de muestreo (Hz)
WINDOW_SECONDS = 2                                  # Duración de ventana (s)
WINDOW_SIZE = FS * WINDOW_SECONDS                   # 100 muestras
OVERLAP = 0.5                                       # 50% de traslape
STEP_SIZE = int(WINDOW_SIZE * (1 - OVERLAP))        # 50 muestras                        
DISCARD_INITIAL_SECONDS = 2                         # TAP + arranque
DISCARD_INITIAL_SAMPLES = FS * DISCARD_INITIAL_SECONDS
TAIL_SECONDS = 2                                    #TAP + freno
TAIL_SAMPLES = FS * TAIL_SECONDS


# Columnas esperadas y etiquetas
SENSOR_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]

# Protocolo de analisis de la marcha
CLASES = ["normal", "tandem", "puntillas"]
VARIANTES = ["lenta", "comoda", "rapida"]        

DURACION_TRIAL_S = 25              
#DISTANCIA_PASARELA_M = 10.0        # ajusta a tu pasillo
CALIBRACION_ESTATICA_S = 5

SUJETO = "S01"
