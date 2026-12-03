import asyncio
import sys
import time
from pathlib import Path
from bleak import BleakClient, BleakScanner

# Encuentra la raíz del proyecto
RAIZ = Path(__file__).resolve().parent
if (RAIZ / "src").exists():
    sys.path.insert(0, str(RAIZ))
else:
    sys.path.insert(0, str(RAIZ.parent))

from src.config import PACKET_HEADER, PACKET_LEN, UUID_DATOS
from src.sensor_ble import decodificar_paquete_wt9011


async def escanear_sensores(timeout: float = 5.0) -> list[tuple[str, str]]:
    print(f"Escaneando dispositivos BLE durante {timeout} s...")
    dispositivos = await BleakScanner.discover(timeout=timeout)
    encontrados = []

    for d in dispositivos:
        nombre = d.name or "Sin nombre"
        low = nombre.lower()
        if "wt9011" in low or "wit" in low:
            encontrados.append((nombre, d.address))

    print("\nSensores detectados:")
    if not encontrados:
        print("  No se detectaron sensores WitMotion/WT9011DCL.")
    else:
        for i, (nombre, mac) in enumerate(encontrados, start=1):
            print(f"  {i}. {nombre} -> {mac}")
    return encontrados


async def leer_sensor(role: str, address: str, duracion: float, t_ref: float, contadores: dict):
    buffer = bytearray()
    contadores[role] = 0

    def on_data(_sender, data: bytearray):
        buffer.extend(data)
        while len(buffer) >= PACKET_LEN:
            idx = buffer.find(PACKET_HEADER)
            if idx == -1:
                buffer.clear()
                break
            if idx > 0:
                del buffer[:idx]
            if len(buffer) < PACKET_LEN:
                break

            paquete = bytes(buffer[:PACKET_LEN])
            del buffer[:PACKET_LEN]

            muestra = decodificar_paquete_wt9011(paquete)
            if muestra is not None:
                contadores[role] += 1
                ax, ay, az, gx, gy, gz = muestra
                t_rel = time.perf_counter() - t_ref
                # Imprime cada 10 muestras para no saturar la consola
                if contadores[role] % 10 == 1:
                    print(
                        f"[{role:11s} | {address}] t={t_rel:5.2f}s | "
                        f"acc=({ax:+.2f}, {ay:+.2f}, {az:+.2f})g | "
                        f"gyr=({gx:+.1f}, {gy:+.1f}, {gz:+.1f})°/s"
                    )

    print(f"\nConectando a [{role}] ({address})...")
    async with BleakClient(address, timeout=10.0) as client:
        if not client.is_connected:
            print(f"[{role}] No se pudo conectar.")
            return
        print(f"[{role}] Conectado. Leyendo durante {duracion} s...")
        await client.start_notify(UUID_DATOS, on_data)
        await asyncio.sleep(duracion)
        if client.is_connected:
            await client.stop_notify(UUID_DATOS)
    print(f"[{role}] Desconectado. Total de paquetes decodificados: {contadores[role]}")


async def main():
    # 1. Escanear primero para ver qué MACs aparecen
    await escanear_sensores(timeout=5.0)

    # 2. Proner los sensores con MAC conocidas, despues del escaneo. Descomentar
    sensores_a_probar = [
        {"role": "pie", "address": "FA:81:12:D8:44:D0"},
        # {"role": "pantorrilla", "address": "XX:XX:XX:XX:XX:XX"},
        # {"role": "muslo", "address": "YY:YY:YY:YY:YY:YY"},
        # {"role": "cintura", "address": "ZZ:ZZ:ZZ:ZZ:ZZ:ZZ"},
    ]

    duracion_prueba = 6.0  # segundos
    t_ref = time.perf_counter()
    contadores = {}

    tareas = [
        leer_sensor(s["role"], s["address"], duracion_prueba, t_ref, contadores)
        for s in sensores_a_probar
        if s.get("address")
    ]

    if tareas:
        await asyncio.gather(*tareas)
        print("\nResumen de muestras recibidas:")
        for rol, total in contadores.items():
            print(f"  - {rol}: {total} muestras en {duracion_prueba} s (~{total / duracion_prueba:.1f} Hz)")


if __name__ == "__main__":
    asyncio.run(main())