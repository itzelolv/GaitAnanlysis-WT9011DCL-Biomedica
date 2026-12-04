"""
acquisition.py — Adquisición en consola de 4 IMUs WT9011DCL.
Protocolo: 3 clases x 3 velocidades x 3 repeticiones = 27 trials por sujeto.
Sin cronómetro ni distancia: la velocidad es una instrucción.

Uso:  python acquisition.py                          -> adquisición real
      python acquisition.py --simular                -> prueba SIN sensores (datos sintéticos)
      python acquisition.py --simular --rapido 10    -> igual, pero 10 veces más rápido
(Los MAC de los sensores se obtienen con `python wt9011.py` y se escriben en config.py)
"""
import asyncio
import math
import random
import struct
import sys
import time

import pandas as pd
from bleak import BleakClient, BleakScanner

try:
    from src.config import (
        FS, SENSOR_ROLES, SENSOR_COLS, PACKET_HEADER,
        UUID_DATOS, DATA_RAW_DIR, DISCARD_INITIAL_SECONDS,
        CLASES, VARIANTES, DURACION_TRIAL_S, CALIBRACION_ESTATICA_S, SUJETO,
    )
    from src.wt9011 import decodificar
except ImportError:
    from config import (
        FS, SENSOR_ROLES, SENSOR_COLS, PACKET_HEADER,
        UUID_DATOS, DATA_RAW_DIR, DISCARD_INITIAL_SECONDS,
        CLASES, VARIANTES, DURACION_TRIAL_S, CALIBRACION_ESTATICA_S, SUJETO,
    )
    from wt9011 import decodificar

SIMULAR = "--simular" in sys.argv
FACTOR_VELOCIDAD = 1.0
if "--rapido" in sys.argv:
    FACTOR_VELOCIDAD = float(sys.argv[sys.argv.index("--rapido") + 1])

# En simulación se guarda en otra carpeta para no mezclar datos falsos con los reales
CARPETA_DATOS = DATA_RAW_DIR.parent / "raw_simulado" if SIMULAR else DATA_RAW_DIR
CARPETA_CALIB = CARPETA_DATOS / "calibracion"
CARPETA_DATOS.mkdir(parents=True, exist_ok=True)
CARPETA_CALIB.mkdir(parents=True, exist_ok=True)

# Cada grabación = [tap inicial + arranque] + [tramo de 25 s] + [cola con el tap final]
COLA_S = 2
DURACION_TOTAL_S = DISCARD_INITIAL_SECONDS + DURACION_TRIAL_S + COLA_S
UMBRAL_TAP_G = 0.5      # amplitud mínima para considerar que hubo un tap
DESFASE_MAX_S = 0.10    # desfase máximo tolerado entre sensores

# Nomenclatura del protocolo: SXX_[waist|thigh|calf|foot]_[normal|tandem|tiptoe]_[slow|comfortable|fast]_rYY.csv
NOMBRE_CLASE = {"normal": "normal", "tandem": "tandem", "puntillas": "tiptoe"}
NOMBRE_VARIANTE = {"lenta": "slow", "comoda": "comfortable", "rapida": "fast"}


# ---------- Sensores simulados (solo para probar el flujo sin hardware) ----------
class ClienteSimulado:
    """
    Imita a BleakClient: genera paquetes de 20 bytes con una caminata sintética
    (taps cerca de t = 0.5 s y t = 27.5 s) y los entrega al callback, como haría el sensor real.
    """
    DESFASE_S = {"foot": 0.00, "calf": 0.02, "thigh": 0.04, "waist": 0.06}   # retraso de cada sensor

    def __init__(self, role: str):
        self.role = role
        self.is_connected = False
        self._tarea = None

    async def connect(self):
        self.is_connected = True

    async def disconnect(self):
        self.is_connected = False

    async def start_notify(self, _uuid, callback):
        self._tarea = asyncio.create_task(self._generar(callback))

    async def stop_notify(self, _uuid):
        if self._tarea:
            self._tarea.cancel()
            self._tarea = None

    def _paquete(self, t: float) -> bytes:
        t -= self.DESFASE_S.get(self.role, 0.0)
        caminando = DISCARD_INITIAL_SECONDS <= t < DISCARD_INITIAL_SECONDS + DURACION_TRIAL_S
        ay = 1.0 + (0.3 * math.sin(2 * math.pi * 1.8 * t) if caminando else 0.0)
        ax = 0.2 * math.sin(2 * math.pi * 0.9 * t) if caminando else 0.0
        az = 0.0
        gx = 50 * math.sin(2 * math.pi * 0.9 * t) if caminando else 0.0
        tap = (0.5 <= t < 0.54) or (27.5 <= t < 27.54)
        if tap:
            az += 2.0
        vals = [ax, ay, az]
        vals = [v + random.gauss(0, 0.01) for v in vals]
        acc_raw = [int(v / 16 * 32768) for v in vals]
        giro_raw = [int((g + random.gauss(0, 0.5)) / 2000 * 32768) for g in (gx, 0.0, 0.0)]
        return bytes(PACKET_HEADER) + struct.pack("<6h", *acc_raw, *giro_raw) + bytes(6)

    async def _generar(self, callback):
        t0 = time.perf_counter()
        enviadas = 0
        while True:
            debidas = int((time.perf_counter() - t0) * FS * FACTOR_VELOCIDAD)
            while enviadas < debidas:
                callback(None, bytearray(self._paquete(enviadas / FS)))
                enviadas += 1
            await asyncio.sleep(0.01)


# ---------- Conexión a los 4 sensores ----------
async def conectar_todos() -> dict[str, BleakClient]:
    """Conecta a los sensores con MAC configurada. Devuelve {role: client}."""
    clients: dict[str, BleakClient] = {}
    if SIMULAR:
        print(f"*** MODO SIMULACIÓN (x{FACTOR_VELOCIDAD:g}): sensores virtuales, se guarda en {CARPETA_DATOS} ***")
        for cfg in SENSOR_ROLES:
            clients[cfg["role"]] = ClienteSimulado(cfg["role"])
            await clients[cfg["role"]].connect()
            print(f"  OK {cfg['role']} (simulado)")
        return clients
    print("Buscando sensores...")
    for cfg in SENSOR_ROLES:
        role, addr = cfg["role"], cfg.get("address")
        if not addr:
            print(f"  [SKIP] {role}: MAC no configurada en config.SENSOR_ROLES")
            continue
        try:
            device = await BleakScanner.find_device_by_address(addr, timeout=20)
            if not device:
                print(f"  [ERROR] No encontré {role} ({addr})")
                continue
            client = BleakClient(device)
            await client.connect()
        except Exception as e:
            print(f"  [ERROR] {role} ({addr}): {e}")
            continue
        clients[role] = client
        print(f"  OK {role}: {addr}")
    if not clients:
        raise RuntimeError("Ningún sensor conectado. Revisa MACs en config.py")
    if len(clients) < len(SENSOR_ROLES):
        print(f"AVISO: solo {len(clients)} de {len(SENSOR_ROLES)} sensores conectados")
    return clients


async def reconectar(clients: dict[str, BleakClient]) -> None:
    """Reconecta los sensores que se hayan caído entre tomas."""
    for role, client in clients.items():
        if not client.is_connected:
            print(f"Reconectando {role}...")
            await client.connect()


# ---------- Lectura multi-sensor con auto-stop ----------
async def leer_multi(clients: dict[str, BleakClient], segundos: int) -> dict[str, pd.DataFrame]:
    """
    Lee simultáneamente los sensores y RETORNA automáticamente
    cuando cada uno tiene `segundos * FS` muestras.
    """
    esperadas = segundos * FS
    limite_s = 2 * segundos + 10
    buffers: dict[str, list] = {role: [] for role in clients}
    restos: dict[str, bytearray] = {role: bytearray() for role in clients}

    def make_cb(role):
        def cb(_, data: bytearray):
            restos[role].extend(data)
            buffers[role].extend(decodificar(restos[role]))
        return cb

    for role, client in clients.items():
        await client.start_notify(UUID_DATOS, make_cb(role))

    inicio = time.perf_counter()
    ultimo_print = None
    try:
        while True:
            if all(len(buf) >= esperadas for buf in buffers.values()):
                break
            if time.perf_counter() - inicio > limite_s:
                counts = {r: len(b) for r, b in buffers.items()}
                raise TimeoutError(f"Muestras insuficientes: {counts}")
            restante = min(
                math.ceil((esperadas - len(buf)) / FS) for buf in buffers.values()
            )
            if restante != ultimo_print:
                print(restante, end=" ", flush=True)
                ultimo_print = restante
            await asyncio.sleep(0.05)
    finally:
        for client in clients.values():
            if client.is_connected:
                await client.stop_notify(UUID_DATOS)

    return {
        role: pd.DataFrame(buf[:esperadas], columns=SENSOR_COLS)
        for role, buf in buffers.items()
    }


# ---------- Protocolo ----------
INSTRUCCIONES = {
    "normal":    "Camina en línea recta",
    "tandem":    "Camina talón-punta en línea recta",
    "puntillas": "Camina de puntillas",
}
VARIANTE_TXT = {"lenta": "LENTO", "comoda": "NORMAL", "rapida": "RÁPIDO"}


def construir_protocolo() -> pd.DataFrame:
    """
    3 clases x 3 variantes x 3 reps. Se completa una vuelta (cada clase con sus 3
    variantes) y luego se repite la vuelta: repetición -> clase -> variante.
    Alternar clases y velocidades reduce la fatiga y favorece la variabilidad.
    """
    filas = []
    for rep in range(1, 4):
        for clase in CLASES:
            for var in VARIANTES:
                filas.append({
                    "clase": clase, "variante": var, "repeticion": rep,
                    "instruccion": f"{INSTRUCCIONES[clase]} a paso {VARIANTE_TXT[var]}",
                    "duracion_s": DURACION_TRIAL_S,
                })
    return pd.DataFrame(filas).reset_index(drop=True)


PROTOCOLO = construir_protocolo()
PROTOCOLO.index += 1


def mostrar_protocolo() -> None:
    total_s = len(PROTOCOLO) * DURACION_TOTAL_S + CALIBRACION_ESTATICA_S
    print(f"{len(PROTOCOLO)} trials, ~{total_s/60:.0f} min de grabación (sin pausas)")
    print(PROTOCOLO[["clase", "variante", "repeticion", "duracion_s"]])


def _archivo(toma, role: str):
    return CARPETA_DATOS / (
        f"{SUJETO}_{role}_{NOMBRE_CLASE[toma.clase]}_{NOMBRE_VARIANTE[toma.variante]}"
        f"_r{toma.repeticion:02d}.csv"
    )


def _archivo_calibracion(role: str):
    return CARPETA_CALIB / f"{SUJETO}_{role}_calib.csv"


def tomas_pendientes(roles: list[str]) -> list[int]:
    """Tomas a las que les falta el CSV de alguno de los sensores conectados."""
    pend = []
    for numero, toma in PROTOCOLO.iterrows():
        if not all(_archivo(toma, role).exists() for role in roles):
            pend.append(numero)
    return pend


def calibracion_pendiente(roles: list[str]) -> bool:
    return any(not _archivo_calibracion(role).exists() for role in roles)


# ---------- Verificación de sincronía (taps) ----------
def verificar_sync(datos: dict[str, pd.DataFrame]) -> None:
    """Ubica el tap inicial y final en cada sensor y reporta el desfase entre ellos."""
    ventanas = {
        "inicial": (0, DISCARD_INITIAL_SECONDS),
        "final": (DISCARD_INITIAL_SECONDS + DURACION_TRIAL_S, DURACION_TOTAL_S),
    }
    for nombre, (a, b) in ventanas.items():
        picos = {}
        for role, df in datos.items():
            seg = df.iloc[int(a * FS):int(b * FS)]
            norma = (seg[["ax", "ay", "az"]] ** 2).sum(axis=1) ** 0.5
            desv = (norma - norma.median()).abs()
            picos[role] = (desv.idxmax() / FS, desv.max())   # (segundo del tap, amplitud en g)
        tiempos = [t for t, _ in picos.values()]
        desfase = max(tiempos) - min(tiempos)
        detalle = " | ".join(f"{r} {t:.2f}s ({amp:.1f}g)" for r, (t, amp) in picos.items())
        print(f"Tap {nombre}: {detalle} | desfase máx {desfase*1000:.0f} ms")
        if desfase > DESFASE_MAX_S or any(amp < UMBRAL_TAP_G for _, amp in picos.values()):
            print("  <-- REVISAR: tap débil o sensores desfasados")


# ---------- Calibración estática (una vez por sujeto) ----------
async def grabar_calibracion(clients) -> None:
    print("=" * 70)
    print(f"  Calibración estática sujeto {SUJETO}  ({CALIBRACION_ESTATICA_S} s)")
    print("  De pie, postura neutra, pies paralelos, sin moverse.")
    print("=" * 70)

    while True:
        input("Cuando el sujeto esté quieto, Enter...")
        await reconectar(clients)
        for s in (3, 2, 1):
            print(f"{s}...", end=" ", flush=True)
            await asyncio.sleep(1)
        print("Quieto. Calibrando:", end=" ", flush=True)
        try:
            datos = await leer_multi(clients, CALIBRACION_ESTATICA_S)
            break
        except TimeoutError as e:
            print(f"\n{e}. Repetir.\n")

    for role, df in datos.items():
        df.to_csv(_archivo_calibracion(role), index=False)
    print(f"\nCalibración guardada en {CARPETA_CALIB}\n")


# ---------- Grabación ----------
async def grabar_toma(clients, numero: int) -> None:
    toma = PROTOCOLO.loc[numero]
    print("=" * 70)
    print(f"  SUJETO {SUJETO}  TOMA {numero}/{len(PROTOCOLO)}  "
          f"{toma.clase.upper()} ({toma.variante})  r{toma.repeticion}")
    print(f"  {toma.instruccion}")
    print(f"  Tramo: {toma.duracion_s} s (auto-stop a los {DURACION_TOTAL_S} s en total)")
    print("=" * 70)

    while True:
        input("Cuando estén listos, Enter...")
        await reconectar(clients)
        for s in (3, 2, 1):
            print(f"{s}...", end=" ", flush=True)
            await asyncio.sleep(1)
        print("¡YA! TAP inicial y comienza a caminar. TAP final cuando la cuenta marque 2. Grabando:",
              end=" ", flush=True)

        try:
            datos = await leer_multi(clients, DURACION_TOTAL_S)
            break
        except TimeoutError as e:
            print(f"\n{e}. Repetir.\n")

    print("\n¡ALTO!")

    esperadas = DURACION_TOTAL_S * FS
    for role, df in datos.items():
        assert len(df) == esperadas, f"{role}: {len(df)} muestras, esperaba {esperadas}"

    verificar_sync(datos)

    # Se guarda la grabación completa (con ambos taps para sincronizar).
    # en_trial = 1 solo en el tramo de 25 s que se usa para el análisis.
    i0 = DISCARD_INITIAL_SECONDS * FS
    i1 = i0 + int(toma.duracion_s * FS)
    for role, df in datos.items():
        df = df.copy()
        df["en_trial"] = 0
        df.loc[i0:i1 - 1, "en_trial"] = 1
        df["clase"] = toma.clase
        df["variante"] = toma.variante
        df["repeticion"] = toma.repeticion
        archivo = _archivo(toma, role)
        df.to_csv(archivo, index=False)
        print(f"Guardado: {archivo.name}  ({len(df)} muestras, {int(df.en_trial.sum())} en trial)")
    print()


# ---------- Main ----------
async def main() -> None:
    mostrar_protocolo()

    clients = await conectar_todos()
    roles = list(clients.keys())
    try:
        if calibracion_pendiente(roles):
            await grabar_calibracion(clients)

        while True:
            pendientes = tomas_pendientes(roles)
            print(f"\nSujeto: {SUJETO} | "
                  f"Completados: {len(PROTOCOLO) - len(pendientes)}/{len(PROTOCOLO)}")
            if pendientes:
                print(f"Siguiente toma: {pendientes[0]}")
            entrada = input(
                f"Número de toma (1-{len(PROTOCOLO)}), "
                "'todas' para pendientes en orden, 'c' para recalibrar, '0' para salir: "
            ).strip().lower()

            if entrada == "0":
                break
            if entrada == "c":
                await grabar_calibracion(clients)
            elif entrada == "todas":
                for n in pendientes:
                    await grabar_toma(clients, n)
            elif entrada.isdigit() and 1 <= int(entrada) <= len(PROTOCOLO):
                await grabar_toma(clients, int(entrada))
            else:
                print("Entrada no válida.")
    finally:
        for client in clients.values():
            if client.is_connected:
                await client.disconnect()


if __name__ == "__main__":
    asyncio.run(main())