# README  Test de sensores WT9011DCL

Guía para identificar y verificar los 4 sensores inerciales (IMUs) del protocolo de marcha antes de empezar a grabar.

---

## ¿Qué hace este script?

`test_multi_ble.py` cumple dos objetivos:

1. **Identificar qué sensor físico corresponde a cada rol anatómico** (`foot`, `calf`, `thigh`, `waist`), guardando la MAC de cada uno en un archivo JSON.
2. **Verificar que los 4 sensores pueden conectarse y transmitir a la vez** 

No graba datos del protocolo. Solo comprueba hardware.

---

## Requisitos

**Hardware y condiciones antes de correrlo:**

- Los 4 sensores 
- Bluetooth del equipo activado
- Ningún sensor conectado a otro dispositivo (celular, tablet, otra laptop). 
- Sensores cerca del equipo.
- Idealmente, lejos de routers WiFi y microondas (interfieren con BLE).

---

## Cómo ejecutarlo

Desde la raíz del proyecto:

```bash
python -m src.test_multi_ble
```

o

```bash
python src/test_multi_ble.py
```

Aparece un menú:

```
==================================================
  TEST MULTI-SENSOR WT9011DCL
==================================================

--------------------------------------------------
  MENÚ
--------------------------------------------------
  1) Ver mapeo actual
  2) Identificar un sensor (asignar rol)
  3) Probar conectividad simultánea
  4) Resetear mapeo
  0) Salir

  Opción:
```

---

### Paso 1. Identificar los 4 sensores uno por uno

Hay que hacer esto una sola vez (el mapeo se guarda en `data/raw/sensor_roles.json`).

1. En el menú, elige 2 
2. El script por el rol (región anatómica) a asignar. Elige uno de los pendientes (ej. `foot`).
3. Te pide encender SOLO ese sensor. 
5. Pulsa **Enter**. El script escanea 8 s.
6. Si detecta **un solo sensor**, confirma con `s`. Si detecta varios, te avisa y puedes elegir cuál.
8. Repite desde el paso 1 para `calf`, `thigh` y `waist`.

Cuando termines los 4, verás algo así al elegir la opción `1`:

```
Mapeo actual:
  foot     → FA:81:12:D8:44:D0
  calf     → AB:CD:EF:01:23:45
  thigh    → AB:CD:EF:01:23:46
  waist    → AB:CD:EF:01:23:47
```

### Paso 2 — Probar la conectividad simultánea

Con los 4 sensores asignados y todos encendidos:

1. En el menú, elige 3
2. Asegúrate de que los 4 estén encendidos y ninguno conectado a otro dispositivo.
3. Pulsa **Enter**. El script se conecta a los 4 a la vez durante 6 s.
4. Verás en vivo los datos de cada sensor y, al final, un resumen:

```
[OK    ] foot      299 muestras (~49.8 Hz)
[OK    ] calf      301 muestras (~50.2 Hz)
[OK    ] thigh     296 muestras (~49.3 Hz)
[OK    ] waist     298 muestras (~49.7 Hz)

4/4 sensores OK en simultáneo.
```

Si todo va bien, el script imprime al final un **bloque listo para pegar en `config.py`**:

```python
{"role": "foot",  "label": "Foot",  "address": "FA:81:12:D8:44:D0"},
{"role": "calf",  "label": "Calf",  "address": "AB:CD:EF:01:23:45"},
{"role": "thigh", "label": "Thigh", "address": "AB:CD:EF:01:23:46"},
{"role": "waist", "label": "Waist", "address": "AB:CD:EF:01:23:47"},
```

Cópialo y pégalo dentro de `SENSOR_ROLES` en `src/config.py`. A partir de ese momento, `acquisition.py` usará las MACs correctas automáticamente.
