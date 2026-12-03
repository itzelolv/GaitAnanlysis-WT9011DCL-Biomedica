"""
wt9011.py Sobre el sensor WitMotion WT9011DCL. Funciones para no duplicar la decodificación
Se llama para la adquisición de datos desde consola (acquisition.py) y desde GUI (sensor_ble.py).

Uso como script:  python wt9011.py -> escanea y lista los sensores (para obtener sus MAC)
"""
import asyncio
import struct

from bleak import BleakScanner

try:
    from src.config import PACKET_HEADER, PACKET_LEN
except ImportError:
    from config import PACKET_HEADER, PACKET_LEN

ESCALA_ACC_G = 16.0         # rango del acelerómetro: ±16 g
ESCALA_GIRO_DPS = 2000.0    # rango del giroscopio: ±2000 °/s


def decodificar_paquete_wt9011(paquete: bytes) -> tuple[float, float, float, float, float, float] | None:
    """
    Decodifica UN paquete de 20 bytes (encabezado 0x55 0x61).
    Devuelve (ax, ay, az, gx, gy, gz) en [g] y [deg/s], o None si el paquete no es válido.
    """
    if len(paquete) != PACKET_LEN or paquete[0:2] != PACKET_HEADER:
        return None

    ax, ay, az, gx, gy, gz = struct.unpack("<6h", paquete[2:14])
    return (
        ax / 32768.0 * ESCALA_ACC_G,
        ay / 32768.0 * ESCALA_ACC_G,
        az / 32768.0 * ESCALA_ACC_G,
        gx / 32768.0 * ESCALA_GIRO_DPS,
        gy / 32768.0 * ESCALA_GIRO_DPS,
        gz / 32768.0 * ESCALA_GIRO_DPS,
    )


def decodificar(datos: bytearray) -> list[list[float]]:
    """
    Extrae de `datos` todos los paquetes completos y devuelve las mediciones
    [ax, ay, az, gx, gy, gz]. Consume los bytes procesados; si queda un paquete
    a medias lo deja en `datos` para unirlo con la siguiente notificación BLE.
    """
    mediciones = []
    while len(datos) >= PACKET_LEN:
        if datos[0:2] == PACKET_HEADER:
            muestra = decodificar_paquete_wt9011(bytes(datos[:PACKET_LEN]))
            del datos[:PACKET_LEN]
            mediciones.append(list(muestra))
        else:
            del datos[0]
    return mediciones


async def escanear_sensores(timeout: int = 8) -> None:
    """Lista los sensores WitMotion cercanos con su MAC y RSSI (para llenar config.py)."""
    print(f"Escaneando dispositivos Bluetooth durante {timeout} s...")
    encontrados = await BleakScanner.discover(timeout=timeout, return_adv=True)
    for direccion, (d, anuncio) in encontrados.items():
        if d.name and d.name.startswith("WT"):
            print(f"{direccion}   {d.name}   señal: {anuncio.rssi} dBm")


if __name__ == "__main__":
    asyncio.run(escanear_sensores())