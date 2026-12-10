import asyncio
import sys
import threading
import time
from collections import deque
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import joblib
import numpy as np
import pandas as pd
from bleak import BleakClient, BleakScanner
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QTabWidget, QVBoxLayout, QWidget
)

from config import (
    DATA_RAW_DIR, FS, MODEL_PATH, RESULTS_DIR, SENSOR_COLS,
    SENSOR_ROLES, STEP_SIZE, UUID_DATOS, WINDOW_SIZE
)
from processing import (
    FEATURE_NAMES, ROLES, aplicar_butterworth, calcular_biomecanica_trial,
    cargar_archivo, extraer_caracteristicas_ventana, recortar_trial
)
from wt9011 import decodificar

# =====================================================================
# 0. ESTILOS Y CONSTANTES
# =====================================================================
ESTILO_BOTON_VERDE = "QPushButton { background-color: #16A34A; color: white; font-weight: bold; border-radius: 6px; padding: 8px 16px; border: none; } QPushButton:hover { background-color: #15803D; }"
ESTILO_BOTON_ROJO = "QPushButton { background-color: #DC2626; color: white; font-weight: bold; border-radius: 6px; padding: 8px 16px; border: none; } QPushButton:hover { background-color: #B91C1C; }"
ESTILO_BOTON_AZUL = "QPushButton { background-color: #2563EB; color: white; font-weight: bold; border-radius: 6px; padding: 8px 16px; border: none; } QPushButton:hover { background-color: #1D4ED8; }"

# =====================================================================
# 1. TRABAJADOR BLE (HILO ASÍNCRONO)
# =====================================================================
class WorkerBLE(QObject):
    estado_sensor = pyqtSignal(str, str)
    error_general = pyqtSignal(str)
    conectado_todo = pyqtSignal(bool)

    def __init__(self, buffers_tiempo_real: dict[str, deque]):
        super().__init__()
        self.buffers = buffers_tiempo_real
        self.corriendo = False
        self._loop = None

    def iniciar(self):
        self.corriendo = True
        threading.Thread(target=self._run_loop, daemon=True).start()

    def detener(self):
        self.corriendo = False

    def _run_loop(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._conectar_y_escuchar())
        except Exception as e:
            self.error_general.emit(str(e))
        finally:
            self.conectado_todo.emit(False)
            self._loop.close()

    async def _conectar_y_escuchar(self):
        clientes = {}
        buffers_bytes = {rol: bytearray() for rol in ROLES}
        try:
            for info in SENSOR_ROLES:
                rol, mac = info["role"], info["address"]
                self.estado_sensor.emit(rol, "Buscando...")
                
                try:
                    device = await BleakScanner.find_device_by_address(mac, timeout=15.0)
                    if not device:
                        self.estado_sensor.emit(rol, "No encontrado")
                        continue
                        
                    client = BleakClient(device, timeout=10.0)
                    await client.connect()
                    
                    if not client.is_connected:
                        self.estado_sensor.emit(rol, "Error conexión")
                        continue
                except Exception:
                    self.estado_sensor.emit(rol, "Error")
                    continue

                def crear_callback(r):
                    def callback(_, data: bytearray):
                        buffers_bytes[r].extend(data)
                        for muestra in decodificar(buffers_bytes[r]):
                            self.buffers[r].append(muestra)
                    return callback

                clientes[rol] = client
                await client.start_notify(UUID_DATOS, crear_callback(rol))
                self.estado_sensor.emit(rol, "Activo (50 Hz)")

            if not clientes:
                raise ConnectionError("No se pudo conectar a ningún sensor. Revisa que estén encendidos.")

            self.conectado_todo.emit(True)
            
            while self.corriendo:
                await asyncio.sleep(0.1)
                
        finally:
            for rol, client in clientes.items():
                try:
                    if client.is_connected:
                        await client.stop_notify(UUID_DATOS)
                        await client.disconnect()
                except Exception:
                    pass
                self.estado_sensor.emit(rol, "Desconectado")

# =====================================================================
# 2. COMPONENTES VISUALES
# =====================================================================
class TarjetaMetrica(QFrame):
    def __init__(self, titulo: str, unidad: str):
        super().__init__()
        self.unidad = unidad
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet("TarjetaMetrica { background-color: #FFFFFF; border: 1px solid #DCE1E7; border-radius: 10px; padding: 8px; }")

        layout = QVBoxLayout(self)
        self.lbl_titulo = QLabel(titulo)
        self.lbl_titulo.setStyleSheet("color: #5A6877; font-size: 12px; font-weight: bold;")
        self.lbl_valor = QLabel("--")
        self.lbl_valor.setStyleSheet("color: #1E293B; font-size: 22px; font-weight: bold;")
        self.lbl_ref = QLabel("Ref: --")
        self.lbl_ref.setStyleSheet("color: #64748B; font-size: 11px;")
        self.lbl_estado = QLabel("En espera")
        self.lbl_estado.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_estado.setStyleSheet("background-color: #F1F5F9; color: #475569; border-radius: 5px; padding: 3px; font-size: 11px; font-weight: bold;")

        layout.addWidget(self.lbl_titulo)
        layout.addWidget(self.lbl_valor)
        layout.addWidget(self.lbl_ref)
        layout.addWidget(self.lbl_estado)

    def actualizar(self, valor: float, ref_media: float, ref_std: float):
        if valor is None or np.isnan(valor):
            self.lbl_valor.setText("--")
            self.lbl_estado.setText("Calculando...")
            self.lbl_estado.setStyleSheet("background-color: #F1F5F9; color: #475569; border-radius: 5px; padding: 3px; font-weight: bold;")
            return

        self.lbl_valor.setText(f"{valor:.2f} {self.unidad}")
        
        if ref_media is not None and not np.isnan(ref_media):
            margen = ref_std if (ref_std is not None and not np.isnan(ref_std) and ref_std > 0) else (ref_media * 0.15)
            self.lbl_ref.setText(f"Ref: {ref_media:.2f} ± {margen:.2f}")
            desv = abs(valor - ref_media) / margen

            if desv <= 1.0:
                self.lbl_estado.setText("Dentro de ref.")
                self.lbl_estado.setStyleSheet("background-color: #DCFCE7; color: #166534; border-radius: 5px; padding: 3px; font-weight: bold;")
            elif desv <= 2.0:
                self.lbl_estado.setText("Variación moderada")
                self.lbl_estado.setStyleSheet("background-color: #FEF9C3; color: #854D0E; border-radius: 5px; padding: 3px; font-weight: bold;")
            else:
                self.lbl_estado.setText("Fuera de rango")
                self.lbl_estado.setStyleSheet("background-color: #FEE2E2; color: #991B1B; border-radius: 5px; padding: 3px; font-weight: bold;")
        else:
            self.lbl_ref.setText("Ref: no disponible")
            self.lbl_estado.setText("Medido")

# =====================================================================
# 3. VENTANA PRINCIPAL
# =====================================================================
class MonitorMarchaWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sistema de Monitoreo Biomecánico - HAR WT9011DCL")
        self.resize(1280, 800)
        self.setStyleSheet("background-color: #F4F7FA; font-family: 'Segoe UI', Arial;")

        self.artefacto = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
        self.df_ref = self._cargar_referencias()

        # Buffer de 30 segundos para permitir grabar tomas en vivo
        self.buffers_rt = {rol: deque(maxlen=int(30 * FS)) for rol in ROLES}
        self.worker_ble = WorkerBLE(self.buffers_rt)
        self.worker_ble.error_general.connect(lambda m: QMessageBox.warning(self, "Error BLE", m))
        self.worker_ble.conectado_todo.connect(self._on_estado_conexion)

        self.timer_rt = QTimer(self)
        self.timer_rt.setInterval(1000) # 1 segundo
        self.timer_rt.timeout.connect(self._actualizar_tiempo_real)

        # Variables para grabación en vivo
        self.grabando = False
        self.tiempo_inicio_grabacion = 0

        # Historiales para gráficas en vivo
        self.hist_feat1 = deque(maxlen=30)
        self.hist_feat2 = deque(maxlen=30)

        self._construir_ui()

    def _cargar_referencias(self) -> pd.DataFrame:
        ruta = RESULTS_DIR / "referencia_normal.csv"
        if not ruta.exists():
            return None
        return pd.read_csv(ruta).set_index("metrica")

    def _construir_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("""
            QTabWidget::pane { border: 1px solid #DCE1E7; border-radius: 8px; background: #F4F7FA; }
            QTabBar::tab { background: #E2E8F0; color: #334155; padding: 10px 20px; font-weight: bold; border-top-left-radius: 8px; border-top-right-radius: 8px; margin-right: 4px; }
            QTabBar::tab:selected { background: #2563EB; color: white; }
        """)

        self.tabs.addTab(self._crear_tab_offline(), "1. Evaluación Offline / Grabación")
        self.tabs.addTab(self._crear_tab_aceleracion(), "2. Aceleración Dinámica (Live)")
        self.tabs.addTab(self._crear_tab_prediccion(), "3. Predicción en Vivo (Live)")
        layout.addWidget(self.tabs)

    # ---------------- PESTAÑA 1: OFFLINE ----------------
    def _crear_tab_offline(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        bar = QFrame()
        bar.setStyleSheet("background-color: #FFFFFF; border: 1px solid #DCE1E7; border-radius: 10px;")
        bar_layout = QHBoxLayout(bar)
        
        btn_cargar = QPushButton("Cargar 4 CSV de Toma")
        btn_cargar.setStyleSheet(ESTILO_BOTON_AZUL)
        btn_cargar.clicked.connect(self._cargar_offline)
        
        self.lbl_patron_off = QLabel("Predicción: --")
        self.lbl_patron_off.setStyleSheet("font-size: 16px; font-weight: bold; color: #1E40AF;")
        
        bar_layout.addWidget(btn_cargar)
        bar_layout.addStretch()
        bar_layout.addWidget(self.lbl_patron_off)
        layout.addWidget(bar)

        grid = QGridLayout()
        self.tarjetas = {
            "bio_cadencia_spm": TarjetaMetrica("Cadencia", "pasos/min"),
            "bio_apoyo_pct": TarjetaMetrica("Fase de Apoyo", "%"),
            "bio_balanceo_pct": TarjetaMetrica("Fase de Balanceo", "%"),
            "bio_simetria_pct": TarjetaMetrica("Simetría de Paso", "%"),
            "bio_rom_cadera_deg": TarjetaMetrica("ROM Cadera", "°"),
            "bio_rom_rodilla_deg": TarjetaMetrica("ROM Rodilla", "°"),
        }
        for i, (_, card) in enumerate(self.tarjetas.items()):
            grid.addWidget(card, 0, i)
        layout.addLayout(grid)

        self.fig_off = Figure(figsize=(10, 5), dpi=100)
        self.fig_off.patch.set_facecolor("#FFFFFF")
        self.canvas_off = FigureCanvas(self.fig_off)
        layout.addWidget(self.canvas_off, stretch=1)
        
        return tab

    def _cargar_offline(self):
        carpeta_ini = str(DATA_RAW_DIR) if DATA_RAW_DIR.exists() else str(RAIZ)
        ruta_str, _ = QFileDialog.getOpenFileName(self, "Selecciona uno de los 4 CSV", carpeta_ini, "CSV (*.csv)")
        if not ruta_str: return

        archivo = Path(ruta_str)
        partes = archivo.stem.split("_")
        if len(partes) < 5:
            QMessageBox.warning(self, "Error", "Formato esperado: Sujeto_rol_clase_variante_rep.csv")
            return

        sujeto, _, clase, variante, rep = partes[0], partes[1], partes[2], partes[3], partes[4]
        
        dict_dfs = {}
        for rol in ROLES:
            ruta_rol = archivo.parent / f"{sujeto}_{rol}_{clase}_{variante}_{rep}.csv"
            if not ruta_rol.exists():
                QMessageBox.critical(self, "Falta sensor", f"No se encontró: {ruta_rol.name}")
                return
            dict_dfs[rol] = cargar_archivo(ruta_rol)

        self._procesar_y_mostrar_offline(dict_dfs, variante)

    def _procesar_y_mostrar_offline(self, dict_dfs, variante):
        # 1. Procesar todos los DF
        dict_dfs_proc = {}
        for rol in ROLES:
            df = aplicar_butterworth(dict_dfs[rol], fs=FS)
            dict_dfs_proc[rol] = recortar_trial(df, fs=FS)

        min_len = min(len(df) for df in dict_dfs_proc.values())
        for rol in ROLES:
            dict_dfs_proc[rol] = dict_dfs_proc[rol].iloc[:min_len].reset_index(drop=True)

        # 2. Biomecánica
        metricas = calcular_biomecanica_trial(dict_dfs_proc, fs=FS)
        for clave, tarjeta in self.tarjetas.items():
            val = metricas.get(clave, np.nan)
            ref_media, ref_std = None, None
            if self.df_ref is not None and clave in self.df_ref.index:
                ref_media = self.df_ref.loc[clave, "media"]
                ref_std = self.df_ref.loc[clave, "std"]
            tarjeta.actualizar(val, ref_media, ref_std)

        # 3. Predicción ML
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
                self.lbl_patron_off.setText(f"Predicción: {ganador.upper()} ({conf:.0f}%)")

        # 4. Gráficas
        self.fig_off.clear()
        ax1 = self.fig_off.add_subplot(121)
        ax2 = self.fig_off.add_subplot(122)

        rom_actual = [metricas.get("bio_rom_cadera_deg", 0), metricas.get("bio_rom_rodilla_deg", 0)]
        rom_ref = [0, 0]
        if self.df_ref is not None and "bio_rom_cadera_deg" in self.df_ref.index and "bio_rom_rodilla_deg" in self.df_ref.index:
            rom_ref = [
                self.df_ref.loc["bio_rom_cadera_deg", "media"],
                self.df_ref.loc["bio_rom_rodilla_deg", "media"]
            ]
        x = np.arange(2)
        ax1.bar(x - 0.2, rom_actual, 0.4, label="Sujeto", color="#2563EB")
        ax1.bar(x + 0.2, rom_ref, 0.4, label="Ref. Normal", color="#94A3B8")
        ax1.set_xticks(x); ax1.set_xticklabels(["Cadera", "Rodilla"])
        ax1.set_title("Rango de Movimiento (ROM)")
        ax1.set_ylabel("Grados (°)"); ax1.legend()

        gy_foot = np.radians(dict_dfs_proc["foot"]["gz"].to_numpy())
        t = np.arange(len(gy_foot)) / FS
        ax2.plot(t, gy_foot, color="#0F766E", lw=1.5)
        ax2.set_title("Ciclos de Marcha (Giroscopio Pie Gz)")
        ax2.set_xlabel("Tiempo (s)"); ax2.set_ylabel("Vel. Angular (rad/s)")
        ax2.grid(alpha=0.3)

        self.fig_off.tight_layout()
        self.canvas_off.draw()

    # ---------------- PESTAÑA 2: ACELERACIÓN LIVE ----------------
    def _crear_tab_aceleracion(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        bar = QFrame()
        bar.setStyleSheet("background-color: #FFFFFF; border: 1px solid #DCE1E7; border-radius: 10px;")
        bar_layout = QHBoxLayout(bar)
        self.btn_ble_acc = QPushButton("Conectar Sensores")
        self.btn_ble_acc.setStyleSheet(ESTILO_BOTON_VERDE)
        self.btn_ble_acc.clicked.connect(self._toggle_ble)
        
        self.badges_acc = {}
        for info in SENSOR_ROLES:
            lbl = QLabel(f"{info['label']}: Off")
            lbl.setStyleSheet("background: #F1F5F9; color: #475569; padding: 5px 10px; border-radius: 6px; font-weight: bold;")
            self.badges_acc[info["role"]] = lbl
            bar_layout.addWidget(lbl)
            
        bar_layout.addStretch()
        bar_layout.addWidget(self.btn_ble_acc)
        layout.addWidget(bar)

        self.fig_acc = Figure(figsize=(10, 5), dpi=100)
        self.canvas_acc = FigureCanvas(self.fig_acc)
        layout.addWidget(self.canvas_acc, stretch=1)
        
        self.worker_ble.estado_sensor.connect(self._actualizar_badges)
        return tab

    # ---------------- PESTAÑA 3: PREDICCIÓN LIVE ----------------
    def _crear_tab_prediccion(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        bar = QFrame()
        bar.setStyleSheet("background-color: #FFFFFF; border: 1px solid #DCE1E7; border-radius: 10px;")
        bar_layout = QHBoxLayout(bar)
        
        self.btn_ble_pred = QPushButton("Conectar Sensores")
        self.btn_ble_pred.setStyleSheet(ESTILO_BOTON_VERDE)
        self.btn_ble_pred.clicked.connect(self._toggle_ble)
        
        self.btn_grabar = QPushButton("Grabar Toma (15s)")
        self.btn_grabar.setStyleSheet(ESTILO_BOTON_AZUL)
        self.btn_grabar.clicked.connect(self._toggle_grabacion)
        self.btn_grabar.setEnabled(False) # Solo habilitar al conectar
        
        self.lbl_patron_rt = QLabel("Patrón en vivo: --")
        self.lbl_patron_rt.setStyleSheet("background-color: #EFF6FF; color: #1E40AF; border: 1px solid #BFDBFE; border-radius: 6px; padding: 6px 12px; font-weight: bold; font-size: 14px;")
        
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
    def _toggle_ble(self):
        if not self.worker_ble.corriendo:
            for buf in self.buffers_rt.values(): buf.clear()
            self.btn_ble_acc.setText("Detener"); self.btn_ble_acc.setStyleSheet(ESTILO_BOTON_ROJO)
            self.btn_ble_pred.setText("Detener"); self.btn_ble_pred.setStyleSheet(ESTILO_BOTON_ROJO)
            self.worker_ble.iniciar()
            self.timer_rt.start()
        else:
            self.timer_rt.stop()
            self.worker_ble.detener()
            self.btn_ble_acc.setText("Conectar Sensores"); self.btn_ble_acc.setStyleSheet(ESTILO_BOTON_VERDE)
            self.btn_ble_pred.setText("Conectar Sensores"); self.btn_ble_pred.setStyleSheet(ESTILO_BOTON_VERDE)
            self.lbl_patron_rt.setText("Patrón en vivo: --")
            self.btn_grabar.setEnabled(False)

    def _on_estado_conexion(self, conectado: bool):
        if not conectado:
            self.timer_rt.stop()
            self.btn_ble_acc.setText("Conectar Sensores"); self.btn_ble_acc.setStyleSheet(ESTILO_BOTON_VERDE)
            self.btn_ble_pred.setText("Conectar Sensores"); self.btn_ble_pred.setStyleSheet(ESTILO_BOTON_VERDE)
            self.btn_grabar.setEnabled(False)
        else:
            self.btn_grabar.setEnabled(True)

    def _actualizar_badges(self, rol: str, estado: str):
        lbl = self.badges_acc.get(rol)
        if lbl:
            lbl.setText(f"{rol.capitalize()}: {estado}")
            color = "#DCFCE7" if "Activo" in estado else "#FEF9C3" if "Conectando" in estado or "Buscando" in estado else "#F1F5F9"
            text_color = "#166534" if "Activo" in estado else "#854D0E" if "Conectando" in estado or "Buscando" in estado else "#475569"
            lbl.setStyleSheet(f"background: {color}; color: {text_color}; padding: 5px 10px; border-radius: 6px; font-weight: bold;")

    def _toggle_grabacion(self):
        if not self.grabando:
            self.grabando = True
            self.tiempo_inicio_grabacion = time.perf_counter()
            self.btn_grabar.setText("Grabando... (0s)")
            self.btn_grabar.setStyleSheet(ESTILO_BOTON_ROJO)
        else:
            self.grabando = False
            self.btn_grabar.setText("Grabar Toma (15s)")
            self.btn_grabar.setStyleSheet(ESTILO_BOTON_AZUL)
            self._procesar_grabacion_en_vivo()

    def _procesar_grabacion_en_vivo(self):
        # Tomamos los últimos 15 segundos del buffer (que retiene 30s)
        n = int(15 * FS) 
        min_muestras = min(len(b) for b in self.buffers_rt.values())
        if min_muestras < n:
            QMessageBox.warning(self, "Muy corto", "No hay suficientes datos grabados. Camina un poco más.")
            return

        dict_dfs = {}
        for rol in ROLES:
            arr = np.array(self.buffers_rt[rol])[-n:]
            dict_dfs[rol] = pd.DataFrame(arr, columns=SENSOR_COLS)

        # Procesar y cambiar a la pestaña 1 (Offline)
        # Usamos "comfortable" por defecto para la referencia
        self._procesar_y_mostrar_offline(dict_dfs, variante="comfortable")
        self.tabs.setCurrentIndex(0)

    # ---------------- ACTUALIZACIÓN EN TIEMPO REAL ----------------
    def _actualizar_tiempo_real(self):
        min_muestras = min(len(b) for b in self.buffers_rt.values())
        if min_muestras < 50: return 

        # 1. Modo Aceleración (Pestaña 2)
        if self.tabs.currentIndex() == 1:
            self.fig_acc.clear()
            ax = self.fig_acc.add_subplot(111)
            t = np.arange(min_muestras) / FS
            
            for rol in ROLES:
                arr = np.array(self.buffers_rt[rol])[-min_muestras:]
                acc_mag = np.linalg.norm(arr[:, 0:3], axis=1) - 1.0 
                ax.plot(t, acc_mag, label=rol, lw=1.5)
                
            ax.set_title("Aceleración Dinámica (Detección de Desfase)")
            ax.set_xlabel("Tiempo (s)"); ax.set_ylabel("Aceleración (g)")
            ax.legend(loc="upper right"); ax.grid(alpha=0.3)
            self.fig_acc.tight_layout()
            self.canvas_acc.draw()

        # 2. Modo Predicción (Pestaña 3)
        elif self.tabs.currentIndex() == 2:
            # Lógica de grabación
            if self.grabando:
                transcurrido = int(time.perf_counter() - self.tiempo_inicio_grabacion)
                self.btn_grabar.setText(f"Grabando... ({transcurrido}s)")
                if transcurrido >= 15:
                    self._toggle_grabacion()

            if min_muestras < WINDOW_SIZE: return
            
            dict_dfs = {}
            for rol in ROLES:
                arr = np.array(self.buffers_rt[rol])[-WINDOW_SIZE:]
                dict_dfs[rol] = pd.DataFrame(arr, columns=SENSOR_COLS)

            # --- DETECCIÓN DE QUIETUD ---
            # Tomamos la aceleración de la cintura de la ventana actual
            acc_waist = np.linalg.norm(dict_dfs["waist"].values[:, 0:3], axis=1)
            # Si la desviación estándar es muy baja, el sujeto está quieto
            if np.std(acc_waist) < 0.05:
                self.lbl_patron_rt.setText("Patrón en vivo: QUIETO (Esperando marcha...)")
                self.lbl_patron_rt.setStyleSheet("background-color: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; border-radius: 6px; padding: 6px 12px; font-weight: bold; font-size: 14px;")
                return # No predecir y salir de la función

            # Si hay movimiento, predecimos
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
                
                self.lbl_patron_rt.setText(f"Patrón en vivo: {pred.upper()} ({conf:.0f}%)")
                self.lbl_patron_rt.setStyleSheet("background-color: #EFF6FF; color: #1E40AF; border: 1px solid #BFDBFE; border-radius: 6px; padding: 6px 12px; font-weight: bold; font-size: 14px;")

                # Actualizar gráficas
                idx_f1 = FEATURE_NAMES.index("waist_acc_entropia")
                idx_f2 = FEATURE_NAMES.index("foot_gy_rms")
                self.hist_feat1.append(feats_w[idx_f1])
                self.hist_feat2.append(feats_w[idx_f2])

                self.fig_rt.clear()
                ax1 = self.fig_rt.add_subplot(211)
                ax2 = self.fig_rt.add_subplot(212)
                
                ax1.plot(self.hist_feat1, color="#2563EB", marker="o")
                ax1.set_title("Entropía Aceleración Cintura")
                ax1.grid(alpha=0.3)
                
                ax2.plot(self.hist_feat2, color="#16A34A", marker="o")
                ax2.set_title("RMS Giroscopio Pie")
                ax2.grid(alpha=0.3)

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
