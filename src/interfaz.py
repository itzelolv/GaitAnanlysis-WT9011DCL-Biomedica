"""
Código que genera la interfaz gráfica para monitoreo de marcha
"""

# Librerías a utilizar
import asyncio
from collections import deque
from datetime import datetime
from pathlib import Path
import sys
import threading
import time

# Permite insertar los otros archivos que se encuentran en la carpeta para su uso posterior
RAIZ = Path(__file__).resolve().parent
CARPETA_DATA = RAIZ.parent / "data"
CARPETA_TEST_SAMPLES = CARPETA_DATA / "test_samples"
CARPETA_REAL_TIME_DATA = CARPETA_DATA / "real_time_data"

if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

# Más librerías
from bleak import BleakClient, BleakScanner
import joblib
import matplotlib as mpl
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PyQt6.QtCore import QObject, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

# Extrae información relevante de códigos utilizados para la adquisición y procesamiento de datos
from config import (
    DATA_RAW_DIR,
    FS,
    MODEL_PATH,
    RESULTS_DIR,
    SENSOR_COLS,
    SENSOR_ROLES,
    STEP_SIZE,
    UUID_DATOS,
    WINDOW_SIZE,
)
from processing import (
    FEATURE_NAMES,
    ROLES,
    aplicar_butterworth,
    calcular_biomecanica_trial,
    cargar_archivo,
    extraer_caracteristicas_ventana,
    recortar_trial,
)
from wt9011 import decodificar

# Prefijo por defecto para identificar sensores si no está definido en config
DEVICE_NAME_PREFIX = globals().get("DEVICE_NAME_PREFIX", "WT")
# Etiquetas en español por rol si no están definidas en config
ETIQUETAS_ES = globals().get(
    "ETIQUETAS_ES",
    {item["role"]: item["label"] for item in SENSOR_ROLES},
)

# Paleta: fondo crema, texto casi negro, verde y lila como acentos
FONDO = "#FAF6EE"
SUPERFICIE = "#FFFFFF"
BORDE = "#E4D9C6"
TINTA = "#241E18"
VERDE = "#2E7D4F"
VERDE_OSC = "#256640"
ROJO = "#C0392B"
ROJO_OSC = "#9E2E22"
LILA = "#9A7BD6"
LILA_OSC = "#8262C4"
TEAL = "#1F7A7A"

# Pares (fondo, texto) para las etiquetas de estado
CHIP_NEUTRO = ("#EFE5D3", "#4E3F2A")
CHIP_BIEN = ("#DDF0E1", "#1F6B3A")
CHIP_AVISO = ("#FBE9B7", "#6E4B00")
CHIP_MAL = ("#F6D5D0", "#8A2B20")
CHIP_DENTRO = ("#6B3FBF", "#FFFFFF")
CHIP_FUERA = ("#C0392B", "#FFFFFF")

mpl.rcParams.update(
    {
        "figure.facecolor": FONDO,
        "axes.facecolor": SUPERFICIE,
        "axes.edgecolor": BORDE,
        "axes.labelcolor": TINTA,
        "axes.titlecolor": TINTA,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=[VERDE, LILA, TEAL, ROJO]),
        "xtick.color": TINTA,
        "ytick.color": TINTA,
        "grid.color": BORDE,
        "legend.frameon": False,
    }
)


def estilo_boton(fondo: str, hover: str, texto: str = "white") -> str:
    return (
        f"QPushButton {{ background-color: {fondo}; color: {texto}; font-weight: bold;"
        " border-radius: 6px; padding: 9px 18px; border: none; }"
        f" QPushButton:hover {{ background-color: {hover}; }}"
        " QPushButton:disabled { background-color: #EADFCB; color: #A39378; }"
    )


def estilo_chip(colores: tuple[str, str], tam: int = 13) -> str:
    fondo, texto = colores
    return (
        f"background-color: {fondo}; color: {texto}; border-radius: 6px;"
        f" padding: 5px 10px; font-weight: bold; font-size: {tam}px;"
    )


# Estilo de los botones: nombre, color del perímetro y del relleno
BOTON_CONECTAR = estilo_boton(VERDE, VERDE_OSC)
BOTON_DETENER = estilo_boton(ROJO, ROJO_OSC)
BOTON_ACCION = estilo_boton(LILA, LILA_OSC)
BOTON_CANCELAR = estilo_boton("#EFE5D3", "#E4D6BC", texto=TINTA)

ESTILO_BARRA = f"QFrame#barra {{ background-color: {SUPERFICIE}; border: 1px solid {BORDE}; border-radius: 10px; }}"

ESTILO_GLOBAL = f"""
    QWidget {{ font-family: 'Segoe UI', Arial; color: {TINTA}; }}
    QMainWindow, QDialog {{ background-color: {FONDO}; }}
    QLabel {{ background: transparent; }}
    QTabWidget::pane {{ border: 1px solid {BORDE}; border-radius: 8px; background: {FONDO}; }}
    QTabBar::tab {{ background: transparent; padding: 10px 22px; font-weight: bold; margin-right: 4px;
                    border-bottom: 3px solid transparent; }}
    QTabBar::tab:selected {{ border-bottom: 3px solid {LILA}; }}
    QTabBar::tab:hover:!selected {{ border-bottom: 3px solid {BORDE}; }}
"""


def crear_barra() -> QFrame:
    barra = QFrame()
    barra.setObjectName("barra")
    barra.setStyleSheet(ESTILO_BARRA)
    return barra


class TarjetaMetrica(QFrame):
    def __init__(self, titulo: str, unidad: str):
        super().__init__()
        self.unidad = unidad
        self.setObjectName("tarjeta")
        self.setStyleSheet(
            f"QFrame#tarjeta {{ background-color: {SUPERFICIE}; border: 1px solid {BORDE};"
            " border-radius: 10px; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        self.lbl_titulo = QLabel(titulo)
        self.lbl_titulo.setStyleSheet("font-size: 15px; font-weight: bold;")
        self.lbl_valor = QLabel("-")
        self.lbl_valor.setStyleSheet("font-size: 26px; font-weight: bold;")
        self.lbl_ref = QLabel("")
        self.lbl_ref.setStyleSheet("font-size: 13px;")
        self.lbl_estado = QLabel("En espera")
        self.lbl_estado.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_estado.setStyleSheet(estilo_chip(CHIP_NEUTRO, 12))

        layout.addWidget(self.lbl_titulo)
        layout.addWidget(self.lbl_valor)
        layout.addWidget(self.lbl_ref)
        layout.addWidget(self.lbl_estado)

    def _poner_estado(self, texto: str, colores: tuple[str, str]):
        self.lbl_estado.setText(texto)
        self.lbl_estado.setStyleSheet(estilo_chip(colores, 12))

    def actualizar(self, valor: float, ref_media: float, ref_std: float):
        if valor is None or np.isnan(valor):
            self.lbl_valor.setText("-")
            self._poner_estado("Calculando", CHIP_NEUTRO)
            return

        self.lbl_valor.setText(f"{valor:.2f} {self.unidad}")

        if ref_media is not None and not np.isnan(ref_media):
            margen = (
                ref_std
                if (ref_std is not None and not np.isnan(ref_std) and ref_std > 0)
                else (ref_media * 0.15)
            )
            self.lbl_ref.setText(f"Ref {ref_media:.2f} ± {margen:.2f}")
            desv = abs(valor - ref_media) / margen

            if desv <= 1.0:
                self._poner_estado("Dentro del rango", CHIP_DENTRO)
            else:
                self._poner_estado("Fuera del rango", CHIP_FUERA)
        else:
            self.lbl_ref.setText("Sin referencia")
            self._poner_estado("Medido", CHIP_NEUTRO)


# =====================================================================
# 1. ESCANEO BLE Y DIÁLOGO DE ASIGNACIÓN POR ROL
# =====================================================================
class HiloEscaneo(QThread):
    # Emite la lista de dispositivos encontrados: (nombre, direccion, rssi)
    terminado = pyqtSignal(list)
    # Emite el mensaje si ocurre un error al escanear
    fallo = pyqtSignal(str)

    def __init__(self, timeout: float = 6.0, solo_wt: bool = True, parent=None):
        super().__init__(parent)
        self.timeout = timeout
        self.solo_wt = solo_wt

    def run(self):
        # Crea un bucle asyncio propio para este hilo sin congelar la interfaz
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            self.terminado.emit(loop.run_until_complete(self._escanear()))
        except Exception as exc:
            self.fallo.emit(str(exc))
        finally:
            loop.close()

    async def _escanear(self) -> list[tuple[str, str, int]]:
        # Busca dispositivos BLE y obtiene su anuncio para leer nombre y señal RSSI
        encontrados = await BleakScanner.discover(timeout=self.timeout, return_adv=True)
        lista = []
        for direccion, (dispositivo, anuncio) in encontrados.items():
            nombre = dispositivo.name or anuncio.local_name or ""
            low = nombre.lower()
            parece_sensor = DEVICE_NAME_PREFIX.lower() in low or "wt" in low or "wit" in low
            if self.solo_wt and not parece_sensor:
                continue
            rssi = anuncio.rssi if anuncio.rssi is not None else -127
            lista.append((nombre or "(sin nombre)", direccion, rssi))
        # Ordena de mayor a menor intensidad de señal (más cerca de 0 primero)
        lista.sort(key=lambda x: x[2], reverse=True)
        return lista


class DialogoAsignacionSensores(QDialog):
    # Ventana para asignar un sensor detectado (reconocible por nombre) a cada rol anatómico
    def __init__(
        self,
        dispositivos: list[tuple[str, str, int]],
        mapa_previo: dict[str, str] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Asignar sensores")
        self.resize(560, 280)
        self.combos: dict[str, QComboBox] = {}

        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)

        for fila, info in enumerate(SENSOR_ROLES):
            rol = info["role"]
            lbl_rol = QLabel(info["label"])
            lbl_rol.setMinimumWidth(110)
            lbl_rol.setStyleSheet("font-weight: bold; font-size: 14px;")

            combo = QComboBox()
            combo.setMinimumWidth(380)
            combo.setStyleSheet(
                f"QComboBox {{ background-color: {SUPERFICIE}; border: 1px solid {BORDE};"
                " border-radius: 5px; padding: 6px 10px; }"
                f"QComboBox QAbstractItemView {{ background-color: {SUPERFICIE};"
                f" selection-background-color: {VERDE}; selection-color: white; }}"
            )
            combo.addItem("Sin asignar", "")
            for nombre, direccion, rssi in dispositivos:
                # Muestra primero el nombre del sensor para reconocerlo fácilmente
                combo.addItem(f"{nombre}   {direccion}   {rssi} dBm", direccion)

            previo = (mapa_previo or {}).get(rol, "")
            if previo:
                idx = combo.findData(previo)
                if idx < 0:
                    combo.addItem(f"Guardado   {previo}", previo)
                    idx = combo.findData(previo)
                combo.setCurrentIndex(idx)

            self.combos[rol] = combo
            grid.addWidget(lbl_rol, fila, 0)
            grid.addWidget(combo, fila, 1)

        layout.addLayout(grid)

        botones = QHBoxLayout()
        botones.addStretch()
        btn_cancelar = QPushButton("Cancelar")
        btn_cancelar.setStyleSheet(BOTON_CANCELAR)
        btn_cancelar.clicked.connect(self.reject)
        btn_aceptar = QPushButton("Conectar")
        btn_aceptar.setStyleSheet(BOTON_CONECTAR)
        btn_aceptar.clicked.connect(self.accept)
        botones.addWidget(btn_cancelar)
        botones.addWidget(btn_aceptar)
        layout.addLayout(botones)

    def obtener_mapa(self) -> dict[str, str]:
        # Devuelve el diccionario {rol: direccion} elegido por el usuario
        return {rol: combo.currentData() or "" for rol, combo in self.combos.items()}


# =====================================================================
# 2. TRABAJADOR BLE (HILO ASÍNCRONO)
# =====================================================================
class WorkerBLE(QObject):
    estado_sensor = pyqtSignal(str, str)   # (rol, texto de estado)
    error_general = pyqtSignal(str)        # mensaje de error
    conectado_todo = pyqtSignal(bool)      # True = conectado | False = desconectado o falló

    def __init__(self, buffers_tiempo_real: dict[str, deque]):
        super().__init__()
        self.buffers = buffers_tiempo_real
        self.corriendo = False
        self.mapa: dict[str, str] = {}
        self._loop = None

    def iniciar(self, mapa: dict[str, str]):
        # Guarda la asignación {rol: direccion} elegida y arranca el hilo BLE
        self.mapa = dict(mapa)
        self.corriendo = True
        threading.Thread(target=self._run_loop, daemon=True).start()

    def detener(self):
        # Indica al bucle asíncrono que debe salir y cerrar conexiones
        self.corriendo = False

    def _run_loop(self):
        # Crea y ejecuta el bucle de eventos asyncio en el hilo secundario
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._conectar_y_escuchar())
        except Exception as e:
            self.error_general.emit(str(e))
        finally:
            self.corriendo = False
            self.conectado_todo.emit(False)
            self._loop.close()

    async def _conectar_y_escuchar(self):
        clientes = {}
        errores = {}
        buffers_bytes = {rol: bytearray() for rol in ROLES}
        try:
            for rol in ROLES:
                mac = self.mapa.get(rol)
                if not mac:
                    self.estado_sensor.emit(rol, "Sin asignar")
                    continue

                self.estado_sensor.emit(rol, "Buscando")

                try:
                    device = await BleakScanner.find_device_by_address(mac, timeout=20.0)
                    if not device:
                        errores[rol] = f"no apareció en 20 s ({mac})"
                        self.estado_sensor.emit(rol, "No encontrado")
                        continue

                    client = BleakClient(device, timeout=10.0)
                    await client.connect()

                    if not client.is_connected:
                        errores[rol] = f"no quedó conectado ({mac})"
                        self.estado_sensor.emit(rol, "Error")
                        continue
                except Exception as e:
                    errores[rol] = f"{e} ({mac})"
                    print(f"[ERROR] {rol} ({mac}): {e}")
                    self.estado_sensor.emit(rol, "Error")
                    continue

                def crear_callback(r):
                    # Acumula bytes entrantes y vuelca muestras decodificadas al buffer del rol
                    def callback(_, data: bytearray):
                        buffers_bytes[r].extend(data)
                        for muestra in decodificar(buffers_bytes[r]):
                            self.buffers[r].append(muestra)
                    return callback

                clientes[rol] = client
                await client.start_notify(UUID_DATOS, crear_callback(rol))
                self.estado_sensor.emit(rol, "Activo")

            faltantes = [r for r in ROLES if r not in clientes]
            if faltantes:
                detalle = "\n".join(
                    f"{ETIQUETAS_ES.get(r, r)}: {errores.get(r, 'sin dirección asignada')}"
                    for r in faltantes
                )
                raise ConnectionError(f"Sin conexión en:\n{detalle}")

            self.conectado_todo.emit(True)

            while self.corriendo:
                await asyncio.sleep(0.1)

        finally:
            # Detiene notificaciones y desconecta cada cliente al finalizar
            for rol, client in clientes.items():
                try:
                    if client.is_connected:
                        await client.stop_notify(UUID_DATOS)
                        await client.disconnect()
                except Exception:
                    pass
                self.estado_sensor.emit(rol, "Desconectado")


# =====================================================================
# 3. VENTANA PRINCIPAL
# =====================================================================
class MonitorMarchaWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Monitoreo de marcha")
        self.resize(1280, 800)
        self.setStyleSheet(ESTILO_GLOBAL)

        self.artefacto = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
        self.df_ref = self._cargar_referencias()

        # Guarda la asignación {rol: direccion} elegida por el usuario
        self.mapa_sensores: dict[str, str] = {
            info["role"]: info.get("address") or "" for info in SENSOR_ROLES
        }
        self.hilo_escaneo: HiloEscaneo | None = None

        # Buffer de 30 segundos para permitir grabar tomas en vivo
        self.buffers_rt = {rol: deque(maxlen=int(30 * FS)) for rol in ROLES}
        self.worker_ble = WorkerBLE(self.buffers_rt)
        self.worker_ble.error_general.connect(lambda m: QMessageBox.warning(self, "Error BLE", m))
        self.worker_ble.conectado_todo.connect(self._on_estado_conexion)

        self.timer_rt = QTimer(self)
        self.timer_rt.setInterval(1000)
        self.timer_rt.timeout.connect(self._actualizar_tiempo_real)

        # Variables para grabación en vivo
        self.grabando = False
        self.tiempo_inicio_grabacion = 0

        # Historiales para gráficas en vivo
        self.hist_feat1 = deque(maxlen=30)
        self.hist_feat2 = deque(maxlen=30)

        self._construir_ui()

    def _cargar_referencias(self) -> pd.DataFrame | None:
        ruta = RESULTS_DIR / "referencia_normal.csv"
        if not ruta.exists():
            return None
        return pd.read_csv(ruta).set_index("metrica")

    def _construir_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._crear_tab_offline(), "Toma guardada")
        self.tabs.addTab(self._crear_tab_aceleracion(), "Captura")
        self.tabs.addTab(self._crear_tab_prediccion(), "En vivo")
        layout.addWidget(self.tabs)

    # ---------------- PESTAÑA 1: OFFLINE ----------------
    def _crear_tab_offline(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        bar = crear_barra()
        bar_layout = QHBoxLayout(bar)

        btn_cargar = QPushButton("Abrir toma")
        btn_cargar.setStyleSheet(BOTON_ACCION)
        btn_cargar.clicked.connect(self._cargar_offline)

        self.lbl_patron_off = QLabel("Sin predicción")
        self.lbl_patron_off.setStyleSheet(estilo_chip(CHIP_NEUTRO, 15))

        bar_layout.addWidget(btn_cargar)
        bar_layout.addStretch()
        bar_layout.addWidget(self.lbl_patron_off)
        layout.addWidget(bar)

        grid = QGridLayout()
        self.tarjetas = {
            "bio_cadencia_spm": TarjetaMetrica("Cadencia", "pasos/min"),
            "bio_apoyo_pct": TarjetaMetrica("Apoyo", "%"),
            "bio_balanceo_pct": TarjetaMetrica("Balanceo", "%"),
            "bio_simetria_pct": TarjetaMetrica("Simetría", "%"),
            "bio_rom_cadera_deg": TarjetaMetrica("ROM cadera", "°"),
            "bio_rom_rodilla_deg": TarjetaMetrica("ROM rodilla", "°"),
        }
        for i, card in enumerate(self.tarjetas.values()):
            grid.addWidget(card, 0, i)
        layout.addLayout(grid)

        self.fig_off = Figure(figsize=(10, 5), dpi=100)
        self.canvas_off = FigureCanvas(self.fig_off)
        layout.addWidget(self.canvas_off, stretch=1)

        return tab

    def _cargar_offline(self):
        # Abre directamente en data/test_samples; si no existe, usa DATA_RAW_DIR o RAIZ
        if CARPETA_TEST_SAMPLES.exists():
            carpeta_ini = str(CARPETA_TEST_SAMPLES)
        elif DATA_RAW_DIR.exists():
            carpeta_ini = str(DATA_RAW_DIR)
        else:
            carpeta_ini = str(RAIZ)

        ruta_str, _ = QFileDialog.getOpenFileName(
            self, "Elige uno de los 4 CSV", carpeta_ini, "CSV (*.csv)"
        )
        if not ruta_str:
            return

        archivo = Path(ruta_str)
        partes = archivo.stem.split("_")
        if len(partes) < 5:
            QMessageBox.warning(self, "Error", "El nombre debe ser Sujeto_rol_clase_variante_rep.csv")
            return

        sujeto, _, clase, variante, rep = partes[0], partes[1], partes[2], partes[3], partes[4]

        dict_dfs = {}
        for rol in ROLES:
            ruta_rol = archivo.parent / f"{sujeto}_{rol}_{clase}_{variante}_{rep}.csv"
            if not ruta_rol.exists():
                QMessageBox.critical(self, "Error", f"No se encontró {ruta_rol.name}")
                return
            dict_dfs[rol] = cargar_archivo(ruta_rol)

        self._procesar_y_mostrar_offline(dict_dfs, variante)

    def _procesar_y_mostrar_offline(self, dict_dfs, variante):
        dict_dfs_proc = {}
        for rol in ROLES:
            df = aplicar_butterworth(dict_dfs[rol], fs=FS)
            dict_dfs_proc[rol] = recortar_trial(df, fs=FS)

        min_len = min(len(df) for df in dict_dfs_proc.values())
        for rol in ROLES:
            dict_dfs_proc[rol] = dict_dfs_proc[rol].iloc[:min_len].reset_index(drop=True)

        metricas = calcular_biomecanica_trial(dict_dfs_proc, fs=FS)
        for clave, tarjeta in self.tarjetas.items():
            val = metricas.get(clave, np.nan)
            ref_media, ref_std = None, None
            if self.df_ref is not None and clave in self.df_ref.index:
                ref_media = self.df_ref.loc[clave, "media"]
                ref_std = self.df_ref.loc[clave, "std"]
            tarjeta.actualizar(val, ref_media, ref_std)

        if self.artefacto is not None and min_len >= WINDOW_SIZE:
            filas = []
            for inicio in range(0, min_len - WINDOW_SIZE + 1, STEP_SIZE):
                feats_w = []
                for rol in ROLES:
                    ventana = dict_dfs_proc[rol][SENSOR_COLS].values[inicio : inicio + WINDOW_SIZE]
                    feats_w.extend(extraer_caracteristicas_ventana(ventana, fs=FS))
                filas.append(feats_w)
            if filas:
                df_w = pd.DataFrame(filas, columns=FEATURE_NAMES)
                X_sc = self.artefacto["scaler"].transform(df_w[self.artefacto["selected_features"]])
                preds = self.artefacto["model"].predict(X_sc)
                vals, counts = np.unique(preds, return_counts=True)
                ganador = vals[np.argmax(counts)]
                conf = (np.max(counts) / len(preds)) * 100
                self.lbl_patron_off.setText(f"{ganador.upper()} ({conf:.0f}%)")
                self.lbl_patron_off.setStyleSheet(estilo_chip(CHIP_BIEN, 15))

        self.fig_off.clear()
        ax1 = self.fig_off.add_subplot(121)
        ax2 = self.fig_off.add_subplot(122)

        rom_actual = [metricas.get("bio_rom_cadera_deg", 0), metricas.get("bio_rom_rodilla_deg", 0)]
        rom_ref = [0, 0]
        if (
            self.df_ref is not None
            and "bio_rom_cadera_deg" in self.df_ref.index
            and "bio_rom_rodilla_deg" in self.df_ref.index
        ):
            rom_ref = [
                self.df_ref.loc["bio_rom_cadera_deg", "media"],
                self.df_ref.loc["bio_rom_rodilla_deg", "media"],
            ]
        x = np.arange(2)
        ax1.bar(x - 0.2, rom_actual, 0.4, label="Sujeto", color=LILA)
        ax1.bar(x + 0.2, rom_ref, 0.4, label="Normal", color=VERDE)
        ax1.set_xticks(x)
        ax1.set_xticklabels(["Cadera", "Rodilla"])
        ax1.set_title("Rango de movimiento")
        ax1.set_ylabel("Grados")
        ax1.legend()

        gy_foot = np.radians(dict_dfs_proc["foot"]["gz"].to_numpy())
        t = np.arange(len(gy_foot)) / FS
        ax2.plot(t, gy_foot, color=TEAL, lw=1.5)
        ax2.set_title("Ciclos de marcha")
        ax2.set_xlabel("Tiempo (s)")
        ax2.set_ylabel("Velocidad angular (rad/s)")
        ax2.grid(alpha=0.5)

        self.fig_off.tight_layout()
        self.canvas_off.draw()

    # ---------------- PESTAÑA 2: ACELERACIÓN LIVE ----------------
    def _crear_tab_aceleracion(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        bar = crear_barra()
        bar_layout = QHBoxLayout(bar)
        self.btn_ble_acc = QPushButton("Conectar sensores")
        self.btn_ble_acc.setStyleSheet(BOTON_CONECTAR)
        self.btn_ble_acc.clicked.connect(self._toggle_ble)

        self.badges_acc = {}
        for info in SENSOR_ROLES:
            lbl = QLabel(f"{info['label']}: Apagado")
            lbl.setStyleSheet(estilo_chip(CHIP_NEUTRO))
            self.badges_acc[info["role"]] = lbl
            bar_layout.addWidget(lbl)

        bar_layout.addStretch()
        bar_layout.addWidget(self.btn_ble_acc)
        layout.addWidget(bar)

        # Contenedor para la imagen de colocación (izquierda) y tu texto explicativo (derecha)
        guia_frame = crear_barra()
        guia_layout = QHBoxLayout(guia_frame)

        self.lbl_imagen_colocacion = QLabel()
        self.lbl_imagen_colocacion.setFixedSize(220, 160)
        self.lbl_imagen_colocacion.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._cargar_imagen_colocacion()

        # Escribe aquí el texto que quieras colocar a un lado de la imagen:
        # ejemplo: self.lbl_texto_colocacion.setText("Tu texto aquí")
        self.lbl_texto_colocacion = QLabel("Coloca cada sensor como se ve en la imagen.")
        self.lbl_texto_colocacion.setWordWrap(True)
        self.lbl_texto_colocacion.setStyleSheet("font-size: 15px;")

        guia_layout.addWidget(self.lbl_imagen_colocacion)
        guia_layout.addWidget(self.lbl_texto_colocacion, stretch=1)
        layout.addWidget(guia_frame)

        self.fig_acc = Figure(figsize=(10, 5), dpi=100)
        self.canvas_acc = FigureCanvas(self.fig_acc)
        layout.addWidget(self.canvas_acc, stretch=1)

        self.worker_ble.estado_sensor.connect(self._actualizar_badges)
        return tab

    def _cargar_imagen_colocacion(self):
        # Busca colocacion_sensores.png o colocacion_sensores.jpg dentro de data/
        for nombre_archivo in ("colocacion_sensores.png", "colocacion_sensores.jpg"):
            ruta_img = CARPETA_DATA / nombre_archivo
            if ruta_img.exists():
                pixmap = QPixmap(str(ruta_img)).scaled(
                    self.lbl_imagen_colocacion.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.lbl_imagen_colocacion.setPixmap(pixmap)
                return

    # ---------------- PESTAÑA 3: PREDICCIÓN LIVE ----------------
    def _crear_tab_prediccion(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        bar = crear_barra()
        bar_layout = QHBoxLayout(bar)

        self.btn_ble_pred = QPushButton("Conectar sensores")
        self.btn_ble_pred.setStyleSheet(BOTON_CONECTAR)
        self.btn_ble_pred.clicked.connect(self._toggle_ble)

        self.btn_grabar = QPushButton("Grabar 15 s")
        self.btn_grabar.setStyleSheet(BOTON_ACCION)
        self.btn_grabar.clicked.connect(self._toggle_grabacion)
        self.btn_grabar.setEnabled(False)

        self.lbl_patron_rt = QLabel("Sin datos")
        self.lbl_patron_rt.setStyleSheet(estilo_chip(CHIP_NEUTRO, 15))

        bar_layout.addWidget(self.btn_ble_pred)
        bar_layout.addWidget(self.btn_grabar)
        bar_layout.addStretch()
        bar_layout.addWidget(self.lbl_patron_rt)
        layout.addWidget(bar)

        self.fig_rt = Figure(figsize=(10, 5), dpi=100)
        self.canvas_rt = FigureCanvas(self.fig_rt)
        layout.addWidget(self.canvas_rt, stretch=1)
        return tab

    # ---------------- LÓGICA BLE Y GRABACIÓN ----------------
    def _botones_modo_conectar(self):
        for btn in (self.btn_ble_acc, self.btn_ble_pred):
            btn.setText("Conectar sensores")
            btn.setStyleSheet(BOTON_CONECTAR)

    def _botones_modo_detener(self):
        for btn in (self.btn_ble_acc, self.btn_ble_pred):
            btn.setText("Detener")
            btn.setStyleSheet(BOTON_DETENER)

    def _toggle_ble(self):
        # Si no está corriendo, primero escanea y abre la lista para elegir sensor por rol
        if not self.worker_ble.corriendo:
            if self.hilo_escaneo and self.hilo_escaneo.isRunning():
                return
            self.btn_ble_acc.setEnabled(False)
            self.btn_ble_pred.setEnabled(False)
            self.hilo_escaneo = HiloEscaneo(timeout=5.0, solo_wt=False, parent=self)
            self.hilo_escaneo.terminado.connect(self._abrir_dialogo_asignacion)
            self.hilo_escaneo.fallo.connect(self._on_fallo_escaneo)
            self.hilo_escaneo.start()
        else:
            # Detiene el temporizador y el trabajador BLE
            self.timer_rt.stop()
            self.worker_ble.detener()
            self._botones_modo_conectar()
            self.lbl_patron_rt.setText("Sin datos")
            self.lbl_patron_rt.setStyleSheet(estilo_chip(CHIP_NEUTRO, 15))
            self.btn_grabar.setEnabled(False)

    def _on_fallo_escaneo(self, mensaje: str):
        # Reactiva botones y muestra error si el escaneo falla
        self.btn_ble_acc.setEnabled(True)
        self.btn_ble_pred.setEnabled(True)
        QMessageBox.warning(self, "Error BLE", mensaje)

    def _abrir_dialogo_asignacion(self, dispositivos: list[tuple[str, str, int]]):
        # Reactiva botones y muestra el diálogo para asignar cada sensor por nombre
        self.btn_ble_acc.setEnabled(True)
        self.btn_ble_pred.setEnabled(True)

        dialogo = DialogoAsignacionSensores(dispositivos, self.mapa_sensores, parent=self)
        if dialogo.exec() != QDialog.DialogCode.Accepted:
            return

        self.mapa_sensores = dialogo.obtener_mapa()
        if not any(self.mapa_sensores.values()):
            return

        for buf in self.buffers_rt.values():
            buf.clear()

        self._botones_modo_detener()
        self.worker_ble.iniciar(self.mapa_sensores)
        self.timer_rt.start()

    def _on_estado_conexion(self, conectado: bool):
        if not conectado:
            self.timer_rt.stop()
            self._botones_modo_conectar()
            self.btn_grabar.setEnabled(False)
        else:
            self.btn_grabar.setEnabled(True)

    def _actualizar_badges(self, rol: str, estado: str):
        lbl = self.badges_acc.get(rol)
        if lbl:
            activo = "Activo" in estado
            buscando = "Buscando" in estado
            colores = CHIP_BIEN if activo else CHIP_AVISO if buscando else CHIP_NEUTRO
            lbl.setText(f"{ETIQUETAS_ES.get(rol, rol)}: {estado}")
            lbl.setStyleSheet(estilo_chip(colores))

    def _toggle_grabacion(self):
        if not self.grabando:
            self.grabando = True
            self.tiempo_inicio_grabacion = time.perf_counter()
            self.btn_grabar.setText("Grabando 0 s")
            self.btn_grabar.setStyleSheet(BOTON_DETENER)
        else:
            self.grabando = False
            self.btn_grabar.setText("Grabar 15 s")
            self.btn_grabar.setStyleSheet(BOTON_ACCION)
            self._procesar_grabacion_en_vivo()

    def _guardar_datos_tiempo_real(self, dict_dfs: dict[str, pd.DataFrame]):
        # Crea data/real_time_data si no existe y guarda un CSV por rol con marca de tiempo
        CARPETA_REAL_TIME_DATA.mkdir(parents=True, exist_ok=True)
        marca = datetime.now().strftime("%Y%m%d_%H%M%S")
        for rol, df in dict_dfs.items():
            df.to_csv(CARPETA_REAL_TIME_DATA / f"rt_{rol}_{marca}.csv", index=False)

    def _procesar_grabacion_en_vivo(self):
        n = int(15 * FS)
        if not self.buffers_rt:
            return

        min_muestras = min(len(b) for b in self.buffers_rt.values())
        if min_muestras < n:
            QMessageBox.warning(self, "Faltan datos", "Aún no hay 15 s de muestras.")
            return

        dict_dfs = {}
        for rol in ROLES:
            arr = np.array(self.buffers_rt[rol])[-n:]
            dict_dfs[rol] = pd.DataFrame(arr, columns=SENSOR_COLS)

        # Guarda los datos capturados en tiempo real en data/real_time_data
        self._guardar_datos_tiempo_real(dict_dfs)
        self._procesar_y_mostrar_offline(dict_dfs, variante="comfortable")
        self.tabs.setCurrentIndex(0)

    # ---------------- ACTUALIZACIÓN EN TIEMPO REAL ----------------
    def _actualizar_tiempo_real(self):
        min_muestras = min(len(b) for b in self.buffers_rt.values())
        if min_muestras < 50:
            return

        # 1. Modo Aceleración (Pestaña 2)
        if self.tabs.currentIndex() == 1:
            self.fig_acc.clear()
            ax = self.fig_acc.add_subplot(111)
            t = np.arange(min_muestras) / FS

            for rol in ROLES:
                arr = np.array(self.buffers_rt[rol])[-min_muestras:]
                acc_mag = np.linalg.norm(arr[:, 0:3], axis=1) - 1.0
                ax.plot(t, acc_mag, label=ETIQUETAS_ES.get(rol, rol), lw=1.5)

            ax.set_title("Aceleración")
            ax.set_xlabel("Tiempo (s)")
            ax.set_ylabel("g")
            ax.legend(loc="upper right")
            ax.grid(alpha=0.5)
            self.fig_acc.tight_layout()
            self.canvas_acc.draw()

        # 2. Modo Predicción (Pestaña 3)
        elif self.tabs.currentIndex() == 2:
            if self.grabando:
                transcurrido = int(time.perf_counter() - self.tiempo_inicio_grabacion)
                self.btn_grabar.setText(f"Grabando {transcurrido} s")
                if transcurrido >= 15:
                    self._toggle_grabacion()

            if min_muestras < WINDOW_SIZE:
                return

            dict_dfs = {}
            for rol in ROLES:
                arr = np.array(self.buffers_rt[rol])[-WINDOW_SIZE:]
                dict_dfs[rol] = pd.DataFrame(arr, columns=SENSOR_COLS)

            # Detección de quietud a partir de la aceleración en la cintura
            acc_waist = np.linalg.norm(dict_dfs["waist"].values[:, 0:3], axis=1)
            if np.std(acc_waist) < 0.05:
                self.lbl_patron_rt.setText("QUIETO")
                self.lbl_patron_rt.setStyleSheet(estilo_chip(CHIP_NEUTRO, 15))
                return

            if self.artefacto is not None:
                feats_w = []
                for rol in ROLES:
                    df_filt = aplicar_butterworth(dict_dfs[rol], fs=FS)
                    feats_w.extend(extraer_caracteristicas_ventana(df_filt[SENSOR_COLS].values, fs=FS))

                df_w = pd.DataFrame([feats_w], columns=FEATURE_NAMES)
                X_sc = self.artefacto["scaler"].transform(df_w[self.artefacto["selected_features"]])
                pred = self.artefacto["model"].predict(X_sc)[0]
                probs = self.artefacto["model"].predict_proba(X_sc)[0]
                conf = np.max(probs) * 100

                self.lbl_patron_rt.setText(f"{pred.upper()} ({conf:.0f}%)")
                self.lbl_patron_rt.setStyleSheet(estilo_chip(CHIP_BIEN, 15))

                idx_f1 = FEATURE_NAMES.index("waist_acc_entropia")
                idx_f2 = FEATURE_NAMES.index("foot_gy_rms")
                self.hist_feat1.append(feats_w[idx_f1])
                self.hist_feat2.append(feats_w[idx_f2])

                self.fig_rt.clear()
                ax1 = self.fig_rt.add_subplot(211)
                ax2 = self.fig_rt.add_subplot(212)

                ax1.plot(self.hist_feat1, color=VERDE, marker="o")
                ax1.set_title("Entropía de aceleración (cintura)")
                ax1.grid(alpha=0.5)

                ax2.plot(self.hist_feat2, color=LILA, marker="o")
                ax2.set_title("RMS del giroscopio (pie)")
                ax2.grid(alpha=0.5)

                self.fig_rt.tight_layout()
                self.canvas_rt.draw()

    def closeEvent(self, event):
        self.timer_rt.stop()
        self.worker_ble.detener()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    ventana = MonitorMarchaWindow()
    ventana.show()
    sys.exit(app.exec())