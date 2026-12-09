"""
acquisition.py — Adquisición en consola de 4 IMUs WT9011DCL.
Protocolo: 3 clases x 3 velocidades x 3 repeticiones = 27 trials por sujeto.

Uso:  python acquisition.py
Los MAC de los sensores se obtienen con `python test_multi_ble.py` y se escriben en config.py
"""
import asyncio
import math
import time

import pandas as pd
from bleak import BleakClient, BleakScanner

try:
    from src.config import (
        FS, SENSOR_ROLES, SENSOR_COLS, UUID_DATOS, DATA_RAW_DIR,
        DISCARD_INITIAL_SECONDS, CLASES, VARIANTES,
        VARIANTES_ES, INSTRUCCIONES,
        DURACION_TRIAL_S, CALIBRACION_ESTATICA_S, SUJETO,
    )
    from src.wt9011 import decodificar
except ImportError:
    from config import (
        FS, SENSOR_ROLES, SENSOR_COLS, UUID_DATOS, DATA_RAW_DIR,
        DISCARD_INITIAL_SECONDS, CLASES, VARIANTES,
        VARIANTES_ES, INSTRUCCIONES,
        DURACION_TRIAL_S, CALIBRACION_ESTATICA_S, SUJETO,
    )
    from wt9011 import decodificar

COLA_S = 2
DURACION_TOTAL_S = DISCARD_INITIAL_SECONDS + DURACION_TRIAL_S + COLA_S

CARPETA_DATOS = DATA_RAW_DIR
CARPETA_CALIB = CARPETA_DATOS / "calibracion"
CARPETA_DATOS.mkdir(parents=True, exist_ok=True)
CARPETA_CALIB.mkdir(parents=True, exist_ok=True)


# ---------- Conexión a los 4 sensores ----------
async def conectar_todos() -> dict[str, BleakClient]:
    """Conecta a los sensores con MAC configurada. Devuelve {role: client}."""
    clients: dict[str, BleakClient] = {}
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


async def cuenta_regresiva(segundos: int = 3) -> None:
    """Imprime una cuenta regresiva por consola sin bloquear el bucle de asyncio."""
    for s in range(segundos, 0, -1):
        print(f"{s}...", end=" ", flush=True)
        await asyncio.sleep(1)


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


# ---------- Protocolo y archivos ----------
def construir_protocolo() -> pd.DataFrame:
    filas = []
    for rep in range(1, 4):
        for clase in CLASES:              # "normal" | "tandem" | "tiptoe"
            for var in VARIANTES:         # "slow" | "comfortable" | "fast"
                filas.append({
                    "clase": clase,
                    "variante": var,
                    "repeticion": rep,
                    "instruccion": f"{INSTRUCCIONES[clase]} a paso {VARIANTES_ES[var].upper()}",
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
    # Nomenclatura: SXX_[waist|thigh|calf|foot]_[normal|tandem|tiptoe]_[slow|comfortable|fast]_rYY.csv
    return CARPETA_DATOS / (
        f"{SUJETO}_{role}_{toma.clase}_{toma.variante}_r{toma.repeticion:02d}.csv"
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


# ---------- Calibración y Grabación ----------
async def grabar_calibracion(clients) -> None:
    print("=" * 70)
    print(f"  Calibración estática sujeto {SUJETO}  ({CALIBRACION_ESTATICA_S} s)")
    print("  De pie, postura neutra, pies paralelos, sin moverse.")
    print("=" * 70)

    while True:
        input("Cuando el sujeto esté quieto, Enter...")
        await reconectar(clients)
        await cuenta_regresiva(3)
        print("Quieto. Calibrando:", end=" ", flush=True)
        try:
            datos = await leer_multi(clients, CALIBRACION_ESTATICA_S)
            break
        except TimeoutError as e:
            print(f"\n{e}. Repetir.\n")

    for role, df in datos.items():
        df.to_csv(_archivo_calibracion(role), index=False)
    print(f"\nCalibración guardada en {CARPETA_CALIB}\n")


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
        await cuenta_regresiva(3)
        print("¡YA! Comienza a caminar. Grabando:", end=" ", flush=True)

        try:
            datos = await leer_multi(clients, DURACION_TOTAL_S)
            break
        except TimeoutError as e:
            print(f"\n{e}. Repetir.\n")

    print("\n¡ALTO!")

    esperadas = DURACION_TOTAL_S * FS
    for role, df in datos.items():
        assert len(df) == esperadas, f"{role}: {len(df)} muestras, esperaba {esperadas}"

    # Se guarda la grabación completa.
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
