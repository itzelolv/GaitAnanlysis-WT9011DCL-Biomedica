"""
test_multi_ble.py Identificación y prueba de conectividad WT9011DCL.
Indentifica cada sensor uno por uno y asigna un rol anatómico (foot/calf/thigh/waist).
    Enciendes un solo sensor, el script escanea, eliges el rol y se guarda la MAC → rol en data/raw/sensor_roles.json.
Prueba la conectividad simultánea y reporta la cantidad de muestras y la frecuencia de muestreo por rol.
Uso python src/test_multi_ble.py
"""
import asyncio
import json
import sys
import time
from pathlib import Path
from bleak import BleakClient, BleakScanner

RAIZ = Path(__file__).resolve().parent
if (RAIZ / "src").exists():
    sys.path.insert(0, str(RAIZ))
else:
    sys.path.insert(0, str(RAIZ.parent))

try:
    from src.config import (
        PACKET_HEADER, PACKET_LEN, UUID_DATOS, DATA_RAW_DIR, SENSOR_ROLES,
    )
    from src.wt9011 import decodificar_paquete_wt9011
except ImportError:
    from config import (
        PACKET_HEADER, PACKET_LEN, UUID_DATOS, DATA_RAW_DIR, SENSOR_ROLES,
    )
    from wt9011 import decodificar_paquete_wt9011


MAPPING_FILE = DATA_RAW_DIR / "sensor_roles.json"
DURACION_PRUEBA_S = 6.0
ROLES = [c["role"] for c in SENSOR_ROLES]   # ["foot", "calf", "thigh", "waist"]


# ---------------- Mapeo persistente ----------------
def cargar_mapeo() -> dict[str, str]:
    if MAPPING_FILE.exists():
        try:
            with open(MAPPING_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def guardar_mapeo(mapeo: dict[str, str]) -> None:
    MAPPING_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(MAPPING_FILE, "w", encoding="utf-8") as f:
        json.dump(mapeo, f, indent=2, ensure_ascii=False)


def mostrar_mapeo(mapeo: dict[str, str]) -> None:
    if not mapeo:
        print("  (Sin mapeo)")
        return
    for role in ROLES:
        mac = mapeo.get(role, "—")
        print(f"  {role:<8} → {mac}")


# ---------------- Escaneo ----------------
async def escanear(timeout: float = 6.0) -> list[tuple[str, str, int]]:
    print(f"\nEscaneando BLE durante {timeout:.0f} s...")
    dispositivos = await BleakScanner.discover(timeout=timeout, return_adv=True)
    encontrados = []
    for address, (d, adv) in dispositivos.items():
        nombre = d.name or ""
        low = nombre.lower()
        if "wt" in low or "wit" in low:
            encontrados.append((nombre or "(sin nombre)", address, adv.rssi))
    encontrados.sort(key=lambda x: x[2], reverse=True)  # más cercano primero
    return encontrados


# ---------------- Identificación rol por rol ----------------
async def identificar_sensor(mapeo: dict[str, str]) -> None:
    print("\n" + "=" * 60)
    print("  Identificar sensor")
    print("=" * 60)

    pendientes = [r for r in ROLES if r not in mapeo]
    asignados = [r for r in ROLES if r in mapeo]

    if not pendientes:
        print("\n  Todos los roles ya están asignados.")
        mostrar_mapeo(mapeo)
        return

    print(f"\n  Roles pendientes: {', '.join(pendientes)}")
    print(f"  Roles asignados:  {', '.join(asignados) or 'ninguno'}\n")

    # 1. Elegir rol
    print("  ¿Qué rol le vas a asignar al sensor?")
    for i, r in enumerate(pendientes, 1):
        print(f"    {i}) {r}")
    opcion = input("  Opción: ").strip()
    if not opcion.isdigit() or not (1 <= int(opcion) <= len(pendientes)):
        print("  Opción no válida.")
        return
    role = pendientes[int(opcion) - 1]

    # 2. Instrucciones físicas
    print("\n" + "-" * 60)
    print(f"  ROL: {role}")
    print("-" * 60)
    print("  AHORA:")
    print(f"    1. Enciende solo el sensor que asignaste a '{role}'.")
    input("\n  Pulsa Enter cuando esté listo...")

    encontrados = await escanear(timeout=8.0)

    if not encontrados:
        print("\n  No se detectó ningún sensor. Reintenta.")
        return

    # 3. Confirmar sensor
    if len(encontrados) == 1:
        nombre, mac, rssi = encontrados[0]
        print(f"\n  Detectado: {nombre}  {mac}  ({rssi} dBm)")
        confirma = input(f" Confirma asignación al rol '{role} apretando [s] ").strip().lower() or "s"
        if confirma != "s":
            print("  Cancelado.")
            return
    else:
        print(f"\n  Se detectaron {len(encontrados)} sensores (debería haber SOLO uno):")
        for i, (nombre, mac, rssi) in enumerate(encontrados, 1):
            print(f"    {i}) {nombre:<22s} {mac}   {rssi} dBm")
        print("\n  APAGA los demás y vuelve a intentar, o elige uno:")
        opcion = input("  Número del sensor correcto (Enter para cancelar): ").strip()
        if not opcion or not opcion.isdigit():
            print("  Cancelado.")
            return
        idx = int(opcion) - 1
        if not (0 <= idx < len(encontrados)):
            print("  Opción no válida.")
            return
        _nombre, mac, _rssi = encontrados[idx]

    # 4. Guardar
    mapeo[role] = mac
    guardar_mapeo(mapeo)
    print(f"\n Asignado: {role} → {mac}")
    print(f"  Guardado en: {MAPPING_FILE}")
    input("  Listo. Pulsa Enter cuando lo hayas apagado...")


# ---------------- Prueba de conectividad simultánea ----------------
async def leer_sensor(role: str, address: str, duracion: float, t_ref: float, contadores: dict):
    buffer = bytearray()
    contadores[role] = {"muestras": 0, "conectado": False, "t_primera": None, "t_ultima": None}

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
                ahora = time.perf_counter()
                if contadores[role]["t_primera"] is None:
                    contadores[role]["t_primera"] = ahora
                contadores[role]["t_ultima"] = ahora
                ax, ay, az, gx, gy, gz = muestra
                t_rel = time.perf_counter() - t_ref
                if contadores[role]["muestras"] % 10 == 1:
                    print(
                        f"[{role:<6} | {address}] t={t_rel:5.2f}s | "
                        f"acc=({ax:+.2f}, {ay:+.2f}, {az:+.2f})g | "
                        f"gyr=({gx:+.1f}, {gy:+.1f}, {gz:+.1f})°/s"
                    )

    try:
        async with BleakClient(address, timeout=10.0) as client:
            if not client.is_connected:
                print(f"[{role}] No se pudo conectar.")
                return
            contadores[role]["conectado"] = True
            print(f"[{role}] Conectado. Leyendo {duracion:.0f} s...")
            await client.start_notify(UUID_DATOS, on_data)
            await asyncio.sleep(duracion)
            if client.is_connected:
                await client.stop_notify(UUID_DATOS)
        print(f"[{role}] Desconectado. Paquetes: {contadores[role]['muestras']}")
    except Exception as e:
        print(f"[{role}] Error: {e}")


async def probar_simultaneo(mapeo: dict[str, str]) -> None:
    if not mapeo:
        print("\n  No hay sensores asignados. Usa 'Identificar sensor' primero.")
        return

    sensores = [{"role": r, "address": mapeo[r]} for r in ROLES if r in mapeo]
    if not sensores:
        print("\n  No hay sensores en el mapeo.")
        return

    print("\n" + "=" * 60)
    print("  Prueba de conectividad simultánea")
    print("=" * 60)
    print(f"\n  Se probarán {len(sensores)} sensores a la vez durante {DURACION_PRUEBA_S:.0f} s:")
    for s in sensores:
        print(f"    - {s['role']:<8} {s['address']}")

    print("    Enciende todos los sensores")
    print("    Verifica que no esten conectados a otro dispositivo")
    input("\n  Pulsa Enter para comenzar...")

    t_ref = time.perf_counter()
    contadores = {}

    tareas = [
        leer_sensor(s["role"], s["address"], DURACION_PRUEBA_S, t_ref, contadores)
        for s in sensores
    ]
    await asyncio.gather(*tareas, return_exceptions=True)

    # Resumen
    print("\n" + "=" * 60)
    print("  Resumen de conectividad")
    print("=" * 60)
    ok = 0
    for role in ROLES:
        if role not in mapeo:
            continue
        c = contadores.get(role, {"muestras": 0, "conectado": False})
        if c["conectado"] and c["muestras"] > 0:
            dt = c["t_ultima"] - c["t_primera"]
            hz = (c["muestras"] - 1) / dt if dt > 0 else 0.0   # frecuencia efectiva (tiempos reales de llegada)
            if 35 <= hz <= 65:
                print(f"  [OK    ] {role:<8} {c['muestras']:4d} muestras (~{hz:5.1f} Hz)")
                ok += 1
            else:
                print(f"  [AVISO ] {role:<8} {c['muestras']:4d} muestras (~{hz:5.1f} Hz) — tasa fuera de rango")
        elif c["conectado"]:
            print(f"  [FALLO ] {role:<8} conectó pero no envía datos")
        else:
            print(f"  [FALLO ] {role:<8} no conectó")

    print(f"\n  {ok}/{len(sensores)} sensores OK en simultáneo.")

    if ok < len(sensores):
        print("\n  Si alguno falló en simultáneo pero individualmente funciona,")
        print("  suele ser límite de conexiones BLE del adaptador del equipo.")
        print("  Prueba en otro equipo o reparte los sensores en 2 equipos.")

    # Bloque para copiar a config.py
    print("\n" + "-" * 60)
    print("  Bloque para pegar en config.SENSOR_ROLES:")
    print("-" * 60)
    for c in SENSOR_ROLES:
        r = c["role"]
        addr = mapeo.get(r, "None")
        addr_str = f'"{addr}"' if addr != "None" else "None"
        print(f'    {{"role": "{r}", "label": "{c.get("label", r)}", "address": {addr_str}}},')


# ---------------- Menú principal ----------------
async def main():
    print("=" * 70)
    print("  TEST MULTI-SENSOR WT9011DCL")
    print("=" * 70)

    mapeo = cargar_mapeo()

    while True:
        print("\n" + "-" * 50)
        print("  MENÚ")
        print("-" * 50)
        print("  1) Ver mapeo actual")
        print("  2) Identificar un sensor (asignar rol)")
        print("  3) Probar conectividad simultánea")
        print("  4) Resetear mapeo")
        print("  0) Salir")
        opcion = input("\n  Opción: ").strip()

        if opcion == "0":
            break
        elif opcion == "1":
            print("\n  Mapeo actual:")
            mostrar_mapeo(mapeo)
        elif opcion == "2":
            await identificar_sensor(mapeo)
            mapeo = cargar_mapeo()
        elif opcion == "3":
            await probar_simultaneo(mapeo)
        elif opcion == "4":
            confirma = input("  ¿Borrar mapeo? (s/n): ").strip().lower()
            if confirma == "s":
                if MAPPING_FILE.exists():
                    MAPPING_FILE.unlink()
                mapeo = {}
                print("  Mapeo borrado.")
        else:
            print("  Opción no válida.")


if __name__ == "__main__":
    asyncio.run(main())
