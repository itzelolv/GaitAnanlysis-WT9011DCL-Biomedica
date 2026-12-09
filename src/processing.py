from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.signal import butter, filtfilt, find_peaks, welch

try:
    from src.config import (
        DATA_PROCESSED_DIR, DATA_RAW_DIR, FS, SENSOR_COLS, STEP_SIZE, WINDOW_SIZE,
    )
except ImportError:
    from config import (
        DATA_PROCESSED_DIR, DATA_RAW_DIR, FS, SENSOR_COLS, STEP_SIZE, WINDOW_SIZE,
    )

ROLES = ["waist", "thigh", "calf", "foot"]

# Tramo útil: se usa la columna en_trial; si el CSV no la trae, se descarta inicio y final
DESCARTE_INICIO_S = 5
DESCARTE_FINAL_S = 5

# Calibración estática (data/raw/calibracion/SXX_[rol]_calib.csv)
USAR_CALIBRACION = False        # se puede actiavr la calibración, lo que sea mas conveniente. 
ALINEAR_GRAVEDAD = True        # gira cada sensor para que la gravedad en reposo quede en el eje Y
ANGULO_MAX_ALINEAR_DEG = 30    # si la gravedad está a más de esto del eje Y, no se alinea (y se avisa)

NOMBRE_SALIDA = "features_ventanas.csv"

# =====================================================================
# 1. CARGA Y FILTRADO
# =====================================================================
def cargar_archivo(filepath: str | Path) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df.columns = [str(c).strip().lower() for c in df.columns]
    faltantes = [c for c in SENSOR_COLS if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas {faltantes} en {Path(filepath).name}")
    for col in SENSOR_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=SENSOR_COLS).reset_index(drop=True)


def aplicar_butterworth(df: pd.DataFrame, fs: float = FS) -> pd.DataFrame:
    b_acc, a_acc = butter(4, 20.0 / (fs / 2.0), btype="low")
    b_gyr, a_gyr = butter(4, 15.0 / (fs / 2.0), btype="low")
    df_filtrado = df.copy()
    for col in ["ax", "ay", "az"]:
        df_filtrado[col] = filtfilt(b_acc, a_acc, df[col])
    for col in ["gx", "gy", "gz"]:
        df_filtrado[col] = filtfilt(b_gyr, a_gyr, df[col])
    return df_filtrado

def recortar_trial(df: pd.DataFrame, fs: float = FS) -> pd.DataFrame:
    """Se queda con el tramo útil: en_trial == 1 o, si no existe esa columna, sin el inicio ni el final."""
    if "en_trial" in df.columns and (df["en_trial"] == 1).any():
        return df[df["en_trial"] == 1].reset_index(drop=True)
    ini = int(DESCARTE_INICIO_S * fs)
    fin = len(df) - int(DESCARTE_FINAL_S * fs)
    return df.iloc[ini:fin].reset_index(drop=True)

# =====================================================================
# 2. CALIBRACIÓN ESTÁTICA 
# =====================================================================
def cargar_calibracion(raw_dir: Path, sujeto: str, rol: str) -> pd.DataFrame | None:
    """Lee data/raw/calibracion/SXX_[rol]_calib.csv. Devuelve None si no existe."""
    for nombre in (sujeto, sujeto.lower()):
        archivo = Path(raw_dir) / "calibracion" / f"{nombre}_{rol}_calib.csv"
        if archivo.exists():
            return cargar_archivo(archivo)
    return None


def parametros_calibracion(df_calib: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    A partir de los ~5 s de pie y quieto calcula:
      - sesgo del giroscopio (promedio de gx, gy, gz: en reposo debería ser 0)
      - rotación R que lleva la gravedad medida al eje +Y (corrige la inclinación con que quedó el sensor)
    Devuelve (sesgo_giro, R, info).
    """
    sesgo = df_calib[["gx", "gy", "gz"]].mean().to_numpy()
    g_med = df_calib[["ax", "ay", "az"]].mean().to_numpy()
    norma = float(np.linalg.norm(g_med))
    info = {
        "g_medio": norma,
        "giro_std": float(df_calib[["gx", "gy", "gz"]].std().max()),
        "angulo_vertical_deg": np.nan,
        "alineado": False,
    }

    R = np.eye(3)
    if norma > 0:
        u = g_med / norma
        y = np.array([0.0, 1.0, 0.0])
        c = float(np.clip(u @ y, -1.0, 1.0))
        info["angulo_vertical_deg"] = float(np.degrees(np.arccos(c)))
        if ALINEAR_GRAVEDAD and info["angulo_vertical_deg"] <= ANGULO_MAX_ALINEAR_DEG:
            v = np.cross(u, y)
            vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
            R = np.eye(3) + vx + (vx @ vx) / (1.0 + c)      # fórmula de Rodrigues
            info["alineado"] = True
    return sesgo, R, info


def aplicar_calibracion(df: pd.DataFrame, sesgo_giro: np.ndarray, R: np.ndarray) -> pd.DataFrame:
    """Resta el sesgo del giroscopio y gira acelerómetro y giroscopio con R."""
    df_corr = df.copy()
    df_corr[["ax", "ay", "az"]] = df[["ax", "ay", "az"]].to_numpy() @ R.T
    df_corr[["gx", "gy", "gz"]] = (df[["gx", "gy", "gz"]].to_numpy() - sesgo_giro) @ R.T
    return df_corr


def avisos_calibracion(info: dict) -> list[str]:
    avisos = []
    if not 0.9 <= info["g_medio"] <= 1.1:
        avisos.append(f"|a| en reposo = {info['g_medio']:.2f} g (debería ser ~1 g)")
    if info["giro_std"] > 5.0:
        avisos.append("el sujeto se movió durante la calibración")
    if ALINEAR_GRAVEDAD and not info["alineado"]:
        avisos.append(f"la gravedad está a {info['angulo_vertical_deg']:.0f}° del eje Y: no se alineó")
    return avisos

# =====================================================================
# 3. EXTRACCIÓN DE CARACTERÍSTICAS ML (58 por sensor = 232 totales)
# =====================================================================
def _features_espectrales(signal: np.ndarray, fs: float) -> tuple[float, float, float, float]:
    freqs, psd = welch(signal, fs=fs, nperseg=len(signal))
    valid = (freqs >= 0.5) & (freqs <= 10.0)
    if not np.any(valid):
        return 0.0, 0.0, 0.0, 0.0

    f_valid = freqs[valid]
    psd_valid = psd[valid]

    idx_pico = np.argmax(psd_valid)
    pot_total = np.sum(psd_valid)
    f_dom = float(f_valid[idx_pico])
    p_rel = float(psd_valid[idx_pico] / pot_total) if pot_total > 0 else 0.0

    psd_norm = psd_valid / pot_total if pot_total > 0 else np.ones_like(psd_valid) / len(psd_valid)
    entropia = float(-np.sum(psd_norm * np.log2(psd_norm + 1e-12)))
    centroide = float(np.sum(f_valid * psd_valid) / pot_total) if pot_total > 0 else 0.0

    return f_dom, p_rel, entropia, centroide


def _features_autocorrelacion(signal: np.ndarray) -> float:
    signal_centered = signal - np.mean(signal)
    acorr = np.correlate(signal_centered, signal_centered, mode="full")
    acorr = acorr[len(acorr) // 2 :]
    if acorr[0] == 0:
        return 0.0
    acorr /= acorr[0]
    picos = np.where((acorr[1:-1] > acorr[:-2]) & (acorr[1:-1] > acorr[2:]))[0] + 1
    return float(np.max(acorr[picos])) if len(picos) > 0 else 0.0


CHANNELS_8 = SENSOR_COLS + ["acc_mag", "giro_mag"]
STATS_6 = ["mean", "std", "min", "max", "range", "rms"]
FEATURES_STATS = [f"{ch}_{st}" for ch in CHANNELS_8 for st in STATS_6]
FEATURES_ESPECTRALES = [
    "acc_f_dom", "acc_p_rel", "acc_entropia", "acc_centroide",
    "giro_f_dom", "giro_p_rel", "giro_entropia", "giro_centroide",
]
FEATURES_REGULARIDAD = ["acc_autocorr", "giro_autocorr"]
FEATURE_NAMES_BASE = FEATURES_STATS + FEATURES_ESPECTRALES + FEATURES_REGULARIDAD

FEATURE_NAMES = [f"{rol}_{fname}" for rol in ROLES for fname in FEATURE_NAMES_BASE]

COLS_BIOMECANICAS = [
    "bio_cadencia_spm",
    "bio_apoyo_pct",
    "bio_balanceo_pct",
    "bio_simetria_pct",
    "bio_rom_cadera_deg",
    "bio_rom_rodilla_deg",
]

def extraer_caracteristicas_ventana(ventana_6ejes: np.ndarray, fs: float = FS) -> np.ndarray:
    acc_mag = np.linalg.norm(ventana_6ejes[:, 0:3], axis=1)
    giro_mag = np.linalg.norm(ventana_6ejes[:, 3:6], axis=1)
    datos_8 = np.column_stack([ventana_6ejes, acc_mag, giro_mag])

    feats = []
    media = np.mean(datos_8, axis=0)
    desv = np.std(datos_8, axis=0, ddof=1) if datos_8.shape[0] > 1 else np.zeros(8)
    minimo = np.min(datos_8, axis=0)
    maximo = np.max(datos_8, axis=0)
    rango = maximo - minimo
    rms = np.sqrt(np.mean(np.square(datos_8), axis=0))

    matriz_stats = np.vstack([media, desv, minimo, maximo, rango, rms]).T
    feats.extend(matriz_stats.ravel())

    f_acc, p_acc, e_acc, c_acc = _features_espectrales(acc_mag, fs)
    f_gyr, p_gyr, e_gyr, c_gyr = _features_espectrales(giro_mag, fs)
    feats.extend([f_acc, p_acc, e_acc, c_acc, f_gyr, p_gyr, e_gyr, c_gyr])

    feats.append(_features_autocorrelacion(acc_mag))
    feats.append(_features_autocorrelacion(giro_mag))

    return np.array(feats, dtype=np.float64)

# =====================================================================
# 4. PARÁMETROS BIOMECÁNICOS (TUS FÓRMULAS)
# =====================================================================
def calcular_biomecanica_trial(dict_dfs: dict[str, pd.DataFrame], fs: float = FS) -> dict[str, float]:
    """
    Calcula las métricas de marcha que no dependen de la estatura ni de la longitud de la pierna
    (cadencia, apoyo/balanceo, simetría y ROM), sin doble integración.
    """
    dt = 1.0 / fs
    acc_waist_v = dict_dfs["waist"]["ay"].to_numpy() * 9.80665

    gy_waist = np.radians(dict_dfs["waist"]["gz"].to_numpy())
    gy_thigh = np.radians(dict_dfs["thigh"]["gz"].to_numpy())
    gy_calf = np.radians(dict_dfs["calf"]["gz"].to_numpy())
    gy_foot = np.radians(dict_dfs["foot"]["gz"].to_numpy())

    # 1. Detectar picos principales de balanceo (Mid-Swing)
    picos_swing, _ = find_peaks(gy_foot, height=1.5, distance=int(0.60 * fs), prominence=1.0)

    if len(picos_swing) >= 2:
        stride_times = np.diff(picos_swing) * dt
        stride_time_mean = float(np.mean(stride_times))
        cadencia = 120.0 / stride_time_mean

        stance_ratios, rom_caderas, rom_rodillas = [], [], []
        margen = int(0.35 * fs)

        for i in range(len(picos_swing) - 1):
            sw1, sw2 = picos_swing[i], picos_swing[i + 1]
            stride_t = (sw2 - sw1) * dt

            # Fases de apoyo y balanceo
            if sw1 + margen < sw2 - margen:
                ic = sw1 + np.argmin(gy_foot[sw1 : sw1 + margen])
                to = (sw2 - margen) + np.argmin(gy_foot[sw2 - margen : sw2])
                if to > ic:
                    stance_ratios.append(((to - ic) * dt / stride_t) * 100.0)

            # Ángulos articulares por ciclo
            ang_w = cumulative_trapezoid(gy_waist[sw1:sw2] - np.mean(gy_waist[sw1:sw2]), dx=dt, initial=0)
            ang_t = cumulative_trapezoid(gy_thigh[sw1:sw2] - np.mean(gy_thigh[sw1:sw2]), dx=dt, initial=0)
            ang_c = cumulative_trapezoid(gy_calf[sw1:sw2] - np.mean(gy_calf[sw1:sw2]), dx=dt, initial=0)

            rom_cad_rad = np.ptp(ang_t - ang_w)
            rom_rod_rad = np.ptp(ang_t - ang_c)
            rom_caderas.append(np.degrees(rom_cad_rad))
            rom_rodillas.append(np.degrees(rom_rod_rad))

        apoyo_pct = float(np.mean(stance_ratios)) if stance_ratios else np.nan
        balanceo_pct = 100.0 - apoyo_pct if stance_ratios else np.nan
        rom_cadera = float(np.mean(rom_caderas))
        rom_rodilla = float(np.mean(rom_rodillas))
    else:
        cadencia = apoyo_pct = balanceo_pct = rom_cadera = rom_rodilla = np.nan

    # 2. Simetría de paso (%) desde cintura
    picos_paso, _ = find_peaks(acc_waist_v, distance=int(0.35 * fs), prominence=1.2)
    if len(picos_paso) >= 4:
        t_paso = np.diff(picos_paso) * dt
        pares, impares = np.mean(t_paso[0::2]), np.mean(t_paso[1::2])
        asim = (abs(pares - impares) / (0.5 * (pares + impares))) * 100.0
        simetria = max(0.0, 100.0 - asim)
    else:
        simetria = np.nan

    return {
        "bio_cadencia_spm": cadencia,
        "bio_apoyo_pct": apoyo_pct,
        "bio_balanceo_pct": balanceo_pct,
        "bio_simetria_pct": simetria,
        "bio_rom_cadera_deg": rom_cadera,
        "bio_rom_rodilla_deg": rom_rodilla,
    }
# =====================================================================
# 5. CONSTRUCCIÓN COMPLETA DEL DATASET (El que llamará train_model.py)
# =====================================================================
def construir_dataset_completo(raw_dir: Path, calidad: list | None = None) -> pd.DataFrame:
    """
    Recorre las tomas que existen en raw_dir y devuelve una fila por ventana.
    Si se pasa una lista en `calidad`, se le agrega una entrada por cada toma o calibración con problemas.
    """
    raw_dir = Path(raw_dir)
    if calidad is None:
        calidad = []

    archivos = sorted(raw_dir.glob("*.csv"))
    if not archivos:
        raise FileNotFoundError(f"No hay archivos .csv en {raw_dir}")

    trials = {}
    for f in archivos:
        partes = f.stem.split("_")
        if len(partes) < 5:
            continue
        sujeto = partes[0].upper()
        rol = partes[1].lower()
        clase = partes[2].lower()
        variante = partes[3].lower()
        rep = partes[4].lower()

        clave = (sujeto, clase, variante, rep)
        trials.setdefault(clave, {})[rol] = f

    calibraciones = {}   # (sujeto, rol) -> (sesgo_giro, R) o None

    def obtener_calibracion(sujeto: str, rol: str):
        if (sujeto, rol) in calibraciones:
            return calibraciones[(sujeto, rol)]
        resultado = None
        if USAR_CALIBRACION:
            df_cal = cargar_calibracion(raw_dir, sujeto, rol)
            if df_cal is None:
                calidad.append({"sujeto": sujeto, "clase": "calibracion", "variante": rol, "rep": "",
                                "estado": "sin calibración", "aviso": "no se corrigió sesgo ni inclinación"})
            else:
                sesgo, R, info = parametros_calibracion(df_cal)
                resultado = (sesgo, R)
                avisos = avisos_calibracion(info)
                if avisos:
                    calidad.append({"sujeto": sujeto, "clase": "calibracion", "variante": rol, "rep": "",
                                    "estado": "revisar", "aviso": "; ".join(avisos)})
        calibraciones[(sujeto, rol)] = resultado
        return resultado

    bloques = []
    for (sujeto, clase, variante, rep), archivos_rol in sorted(trials.items()):
        meta = {"sujeto": sujeto, "clase": clase, "variante": variante, "rep": rep}

        faltan = [r for r in ROLES if r not in archivos_rol]
        if faltan:
            calidad.append(dict(meta, estado="omitida", aviso=f"faltan sensores: {faltan}"))
            continue

        try:
            dict_dfs = {}
            for rol in ROLES:
                df = cargar_archivo(archivos_rol[rol])
                calib = obtener_calibracion(sujeto, rol)
                if calib is not None:
                    df = aplicar_calibracion(df, *calib)
                df = aplicar_butterworth(df, fs=FS)      # se filtra la grabación completa
                dict_dfs[rol] = recortar_trial(df, fs=FS)  # se recorta el tramo útil

            min_len = min(len(df) for df in dict_dfs.values())
            if min_len < WINDOW_SIZE:
                calidad.append(dict(meta, estado="omitida", aviso=f"tramo muy corto ({min_len} muestras)"))
                continue

            for rol in ROLES:
                dict_dfs[rol] = dict_dfs[rol].iloc[:min_len].reset_index(drop=True)

            # 1. Extraer métricas biomecánicas
            metricas_bio = calcular_biomecanica_trial(dict_dfs, fs=FS)

            # 2. Extraer ventanas para clasificación ML
            filas_ventanas = []
            for inicio in range(0, min_len - WINDOW_SIZE + 1, STEP_SIZE):
                fin = inicio + WINDOW_SIZE
                feats_w = []
                for rol in ROLES:
                    ventana = dict_dfs[rol][SENSOR_COLS].values[inicio:fin]
                    feats_w.extend(extraer_caracteristicas_ventana(ventana, fs=FS))
                filas_ventanas.append(feats_w)

            if not filas_ventanas:
                continue
        except Exception as e:
            calidad.append(dict(meta, estado="error", aviso=str(e)))
            continue

        df_trial = pd.DataFrame(filas_ventanas, columns=FEATURE_NAMES)
        df_trial["sujeto"] = sujeto
        df_trial["movimiento"] = clase  # train_model.py espera "movimiento"
        df_trial["variante"] = variante
        df_trial["rep"] = rep

        for k, v in metricas_bio.items():
            df_trial[k] = v

        bloques.append(df_trial)

    if not bloques:
        raise RuntimeError("No se pudo construir ninguna ventana válida. Revisa los nombres de tus archivos.")

    return pd.concat(bloques, ignore_index=True)


# =====================================================================
# 6. GUARDAR EN data/processed
# =====================================================================
def procesar_y_guardar(raw_dir: Path = DATA_RAW_DIR, salida_dir: Path = DATA_PROCESSED_DIR) -> pd.DataFrame:
    """Construye el dataset y guarda features_ventanas.csv y calidad_tomas.csv en data/processed."""
    calidad: list = []
    df = construir_dataset_completo(raw_dir, calidad=calidad)

    salida_dir = Path(salida_dir)
    salida_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(salida_dir / NOMBRE_SALIDA, index=False)
    df_calidad = pd.DataFrame(calidad, columns=["sujeto", "clase", "variante", "rep", "estado", "aviso"])
    df_calidad.to_csv(salida_dir / "calidad_tomas.csv", index=False)

    n_tomas = df.groupby(["sujeto", "movimiento", "variante", "rep"]).ngroups
    print(f"Guardado: {salida_dir / NOMBRE_SALIDA}")
    print(f"  {len(df)} ventanas | {n_tomas} tomas | {df['sujeto'].nunique()} sujetos | {len(FEATURE_NAMES)} características")
    print("  Ventanas por clase:", df["movimiento"].value_counts().to_dict())
    if len(df_calidad):
        print(f"\nRevisar ({len(df_calidad)} avisos, detalle en calidad_tomas.csv):")
        print(df_calidad.to_string(index=False))
    return df


if __name__ == "__main__":
    procesar_y_guardar()
