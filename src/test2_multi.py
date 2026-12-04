"""
test2_multi.py — Escanea sensores WT9011DCL y prueba conectividad simultánea.

Uso (desde la raíz del proyecto):
    python -m src.test2_multi
"""
import asyncio
import sys
import time
from pathlib import Path
from bleak import BleakClient, BleakScanner

RAIZ = Path(__file__).resolve().parent
if (RAIZ / "src").exists():
    sys.path.insert(0, str(RAIZ))
else:
    sys.path.insert(0, str(RAIZ.parent))

from src.config import PACKET_HEADER, PACKET_LEN, UUID_DATOS
from src.wt9011 import decodificar_paquete_wt9011


DURACION_PRUEBA_S = 6.0


async def escanear_sensores(timeout: float = 8.0) -> list[tuple[str, str, int]]:
    """Devuelve [(nombre, mac, rssi)] solo de sensores WitMotion."""
    print(f"Escaneando BLE durante {timeout:.0f} s...")
    dispositivos = await BleakScanner.discover(timeout=timeout, return_adv=True)

    encontrados = []
    for address, (d, adv) in dispositivos.items():
        nombre = d.name or ""
        low = nombre.lower()
        if "wt" in low or "wit" in low:
            encontrados.append((nombre or "(sin nombre)", address, adv.rssi))

    encontrados.sort(key=lambda x: x[2], reverse=True)  # más cercano primero

    print("\nSensores detectados:")
    if not encontrados:
        print("  Ninguno. Revisa que estén encendidos y no conectados a otro dispositivo.")
    else:
        for i, (nombre, mac, rssi) in enumerate(encontrados, 1):
            print(f"  {i}. {nombre:<22s} {mac}   ({rssi} dBm)")
    return encontrados


async def leer_sensor(role: str, address: str, duracion: float, t_ref: float, contadores: dict):
    buffer = bytearray()
    contadores[role] = {"muestras": 0, "conectado": False}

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
                contadores[role]["muestras"] += 1
                ax, ay, az, gx, gy, gz = muestra
                t_rel = time.perf_counter() - t_ref
                if contadores[role]["muestras"] % 10 == 1:
                    print(
                        f"[{role:<10} | {address}] t={t_rel:5.2f}s | "
                        f"acc=({ax:+.2f}, {ay:+.2f}, {az:+.2f})g | "
                        f"gyr=({gx:+.1f}, {gy:+.1f}, {gz:+.1f})°/s"
                    )

    try:
        async with BleakClient(address, timeout=10.0) as client:
            if not client.is_connected:
                print(f"[{role}] No se pudo conectar.")
                return
            contadores[role]["conectado"] = True
            print(f"[{role}] Conectado ({address}). Leyendo {duracion:.0f} s...")
            await client.start_notify(UUID_DATOS, on_data)
            await asyncio.sleep(duracion)
            if client.is_connected:
                await client.stop_notify(UUID_DATOS)
        print(f"[{role}] Desconectado. Paquetes: {contadores[role]['muestras']}")
    except Exception as e:
        print(f"[{role}] Error: {e}")


async def main():
    encontrados = await escanear_sensores(timeout=8.0)
    if not encontrados:
        return

    print(f"\nSe probarán los {len(encontrados)} sensores a la vez durante {DURACION_PRUEBA_S:.0f} s.")
    print("Asegúrate de que todos están encendidos y a menos de 3 m.")
    input("Pulsa Enter para comenzar...")

    sensores = [
        {"role": f"sensor_{i+1}", "address": mac}
        for i, (_nombre, mac, _rssi) in enumerate(encontrados)
    ]

    t_ref = time.perf_counter()
    contadores = {}

    tareas = [
        leer_sensor(s["role"], s["address"], DURACION_PRUEBA_S, t_ref, contadores)
        for s in sensores
    ]
    await asyncio.gather(*tareas, return_exceptions=True)

    # Resumen
    print("\n" + "=" * 60)
    print("  RESUMEN")
    print("=" * 60)
    ok = 0
    for i, (_nombre, mac, _rssi) in enumerate(encontrados):
        role = f"sensor_{i+1}"
        c = contadores.get(role, {"muestras": 0, "conectado": False})
        if c["conectado"] and c["muestras"] > 0:
            hz = c["muestras"] / DURACION_PRUEBA_S
            estado = "OK" if 35 <= hz <= 65 else "AVISO"
            print(f"  [{estado:<5}] {mac}  {c['muestras']:4d} muestras (~{hz:5.1f} Hz)")
            if estado == "OK":
                ok += 1
        elif c["conectado"]:
            print(f"  [FALLO] {mac}  conectó pero no envía datos")
        else:
            print(f"  [FALLO] {mac}  no conectó")

    print(f"\n  {ok}/{len(encontrados)} sensores OK en simultáneo.")


if __name__ == "__main__":
    asyncio.run(main())
