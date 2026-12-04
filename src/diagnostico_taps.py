"""
Script de diagnóstico de sincronización mediante taps para adquisiciones multi-IMU.
Este código sirve para determinar el umbral de detección de taps y el desfase máximo tolerable entre sensores
Esos valores están fijos en adquisition.py como UMBRAL_TAP_G y DESFASE_MAX_S, pero pueden ajustarse según los resultados de este script.

Carga los CSV de los 4 roles (waist, thigh, calf, foot) para un trial dado, calcula la aceleración dinámica y detecta el pico de tap.
Calcula el desfase máximo entre sensores y lo compara contra DESFASE_MAX_S. 
Grafica los 4 canales superpuestos con la línea de umbral y marcas en los picos detectados.
Uso:
python diagnostico_taps.py --sujeto S01 --patron normal --velocidad comfortable --rep 1 --ventana 0 4
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Permite importar src.config si existe en el repositorio, con valores por defecto seguros.
RAIZ = Path(__file__).resolve().parent
if (RAIZ / "src").exists():
    sys.path.insert(0, str(RAIZ))
elif (RAIZ.parent / "src").exists():
    sys.path.insert(0, str(RAIZ.parent))

try:
    from src.config import DATA_RAW_DIR, FS  # type: ignore
except Exception:
    DATA_RAW_DIR = Path("data/raw")
    FS = 50.0

ROLES = ["waist", "thigh", "calf", "foot"]
UMBRAL_TAP_G = 0.50      # Amplitud mínima dinámica (g) para considerar un tap
DESFASE_MAX_S = 0.10     # Desfase máximo tolerado entre sensores (s)


def resolver_ruta_csv(
    carpeta: Path,
    sujeto: str,
    rol: str,
    patron: str,
    velocidad: str,
    repeticion: int,
) -> Path | None:
    """
    Busca el archivo CSV correspondiente a un rol y trial siguiendo la nomenclatura:
    SXX_[rol]_[patron]_[velocidad]_rYY.csv 
    """
    patron_base = f"{sujeto}_{rol}_{patron}_{velocidad}_r{repeticion:02d}"
    candidata_exacta = carpeta / f"{patron_base}.csv"
    if candidata_exacta.exists():
        return candidata_exacta

    # Búsqueda flexible por si el nombre incluye sufijo adicional (p. ej. timestamp)
    coincidencias = sorted(carpeta.glob(f"{patron_base}*.csv"))
    return coincidencias[0] if coincidencias else None


def cargar_senal_rol(ruta_csv: Path, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Carga un CSV de un sensor y devuelve (tiempo_s, a_dinamica_g).
    Usa 't_rel' si existe; de lo contrario construye el eje temporal con `fs`.
    """
    df = pd.read_csv(ruta_csv)

    columnas_requeridas = {"ax", "ay", "az"}
    if not columnas_requeridas.issubset(df.columns):
        raise ValueError(
            f"El archivo {ruta_csv.name} no contiene las columnas {columnas_requeridas}. "
            f"Columnas encontradas: {list(df.columns)}"
        )

    ax = df["ax"].to_numpy(dtype=float)
    ay = df["ay"].to_numpy(dtype=float)
    az = df["az"].to_numpy(dtype=float)

    a_mag = np.sqrt(ax**2 + ay**2 + az**2)
    a_din = np.abs(a_mag - 1.0)

    if "t_rel" in df.columns and not df["t_rel"].isna().all():
        t = df["t_rel"].to_numpy(dtype=float)
        # Normaliza si no empieza cerca de 0 o viene en ms
        if np.nanmax(t) > 1000 and fs <= 200:
            t = t / 1000.0
    else:
        t = np.arange(len(a_din), dtype=float) / float(fs)

    return t, a_din


def detectar_pico_tap(
    t: np.ndarray,
    a_din: np.ndarray,
    umbral_g: float,
    ventana_s: tuple[float, float] | None = None,
) -> tuple[float | None, float | None]:
    """
    Busca el máximo de `a_din` que supere `umbral_g` dentro de `ventana_s` (si se indica).
    Devuelve (t_pico, amp_pico) o (None, None) si ningún punto supera el umbral.
    """
    if len(t) == 0 or len(a_din) == 0:
        return None, None

    if ventana_s is not None:
        t_min, t_max = ventana_s
        mascara = (t >= t_min) & (t <= t_max)
        if not np.any(mascara):
            return None, None
        indices = np.flatnonzero(mascara)
        sub_valores = a_din[indices]
        idx_rel = int(np.argmax(sub_valores))
        idx_pico = int(indices[idx_rel])
    else:
        idx_pico = int(np.argmax(a_din))

    amp_pico = float(a_din[idx_pico])
    if amp_pico >= umbral_g:
        return float(t[idx_pico]), amp_pico
    return None, None


def analizar_y_graficar_trial(
    carpeta: Path,
    sujeto: str,
    patron: str,
    velocidad: str,
    repeticion: int,
    fs: float,
    umbral_g: float,
    desfase_max_s: float,
    ventana_s: tuple[float, float] | None = None,
    guardar_png: Path | None = None,
) -> None:
    """Carga los 4 canales, evalúa el tap y genera la gráfica diagnóstica."""
    datos_por_rol: dict[str, tuple[np.ndarray, np.ndarray, float | None, float | None]] = {}
    tiempos_detectados: list[float] = []

    print(
        f"\n=== Diagnóstico de tap | Sujeto: {sujeto} | Condición: {patron} "
        f"({velocidad}) | Repetición: r{repeticion:02d} ==="
    )
    print(f"Umbral tap: {umbral_g:.2f} g | Desfase máximo tolerado: {desfase_max_s*1000:.0f} ms")
    if ventana_s is not None:
        print(f"Ventana de búsqueda: [{ventana_s[0]:.2f} s, {ventana_s[1]:.2f} s]")
    print("-" * 72)

    for rol in ROLES:
        ruta = resolver_ruta_csv(carpeta, sujeto, rol, patron, velocidad, repeticion)
        if ruta is None:
            print(f"[{rol:10s}] CSV no encontrado en {carpeta}")
            continue

        try:
            t, a_din = cargar_senal_rol(ruta, fs=fs)
            t_pico, amp_pico = detectar_pico_tap(t, a_din, umbral_g=umbral_g, ventana_s=ventana_s)
            datos_por_rol[rol] = (t, a_din, t_pico, amp_pico)

            if t_pico is not None and amp_pico is not None:
                tiempos_detectados.append(t_pico)
                print(f"[{rol:10s}] Pico detectado en t = {t_pico:6.3f} s | Amplitud = {amp_pico:.3f} g ({ruta.name})")
            else:
                max_val = float(np.max(a_din)) if len(a_din) else 0.0
                print(
                    f"[{rol:10s}] SIN DETECCIÓN >= {umbral_g:.2f} g "
                    f"(máx en rango: {max_val:.3f} g) ({ruta.name})"
                )
        except Exception as exc:
            print(f"[{rol:10s}] Error al procesar {ruta.name}: {exc}")

    print("-" * 72)

    # Evaluación de desfase entre los sensores que detectaron el tap
    desfase_s: float | None = None
    sincronizado_ok = False
    if len(tiempos_detectados) >= 2:
        desfase_s = float(max(tiempos_detectados) - min(tiempos_detectados))
        sincronizado_ok = desfase_s <= desfase_max_s
        estado = "OK (dentro del límite)" if sincronizado_ok else "FUERA DE LÍMITE (revisar/repetir)"
        print(
            f"Sensores con tap detectado: {len(tiempos_detectados)}/{len(ROLES)} | "
            f"Desfase máx: {desfase_s*1000:.1f} ms ({desfase_s:.4f} s) -> {estado}"
        )
    elif len(tiempos_detectados) == 1:
        print("Solo 1 sensor superó el umbral; no es posible calcular desfase entre sensores.")
    else:
        print("Ningún sensor superó el umbral en la ventana evaluada.")

    if not datos_por_rol:
        print("No hay datos cargados para graficar.")
        return

    # Construcción de la gráfica diagnóstica
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ciclo_colores = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2", "C3"])

    for idx, rol in enumerate(ROLES):
        if rol not in datos_por_rol:
            continue
        t, a_din, t_pico, amp_pico = datos_por_rol[rol]
        color = ciclo_colores[idx % len(ciclo_colores)]
        ax.plot(t, a_din, label=f"{rol}", color=color, linewidth=1.3, alpha=0.9)

        if t_pico is not None and amp_pico is not None:
            ax.scatter(
                [t_pico],
                [amp_pico],
                color=color,
                s=65,
                zorder=5,
                edgecolors="black",
                linewidths=0.8,
            )
            ax.axvline(t_pico, color=color, linestyle=":", linewidth=1.0, alpha=0.75)

    # Línea horizontal del umbral de tap
    ax.axhline(
        umbral_g,
        color="crimson",
        linestyle="--",
        linewidth=1.4,
        label=f"Umbral tap ({umbral_g:.2f} g)",
    )

    # Sombreado opcional de la ventana de búsqueda
    if ventana_s is not None:
        ax.axvspan(
            ventana_s[0],
            ventana_s[1],
            color="gray",
            alpha=0.10,
            label=f"Ventana [{ventana_s[0]:.1f}, {ventana_s[1]:.1f}] s",
        )

    resumen_titulo = (
        f"Diagnóstico de Tap — {sujeto} | {patron} ({velocidad}) | r{repeticion:02d}"
    )
    if desfase_s is not None:
        etiqueta_ok = "OK" if sincronizado_ok else "EXCEDE LÍMITE"
        subtitulo = (
            f"Desfase entre sensores: {desfase_s*1000:.1f} ms "
            f"(límite: {desfase_max_s*1000:.0f} ms → {etiqueta_ok})"
        )
    else:
        subtitulo = "Desfase no calculable (< 2 detecciones sobre umbral)"

    ax.set_title(f"{resumen_titulo}\n{subtitulo}", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Tiempo relativo (s)")
    ax.set_ylabel("Aceleración dinámica |‖a‖ − 1| (g)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    if guardar_png is not None:
        guardar_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(guardar_png, dpi=150)
        print(f"Gráfica guardada en: {guardar_png}")

    plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grafica los 4 canales de aceleración dinámica y evalúa el desfase del tap."
    )
    parser.add_argument("--carpeta", type=Path, default=DATA_RAW_DIR, help="Carpeta con los CSV crudos.")
    parser.add_argument("--sujeto", type=str, default="S01", help="Código del sujeto (ej. S01).")
    parser.add_argument("--patron", type=str, default="normal", help="Patrón/clase (normal, tandem, tiptoe).")
    parser.add_argument(
        "--velocidad",
        type=str,
        default="comfortable",
        help="Variante de velocidad (slow, comfortable, fast).",
    )
    parser.add_argument("--rep", type=int, default=1, help="Número de repetición (ej. 1).")
    parser.add_argument("--fs", type=float, default=float(FS), help="Frecuencia de muestreo en Hz (por defecto 50).")
    parser.add_argument("--umbral", type=float, default=UMBRAL_TAP_G, help="Umbral de tap en g (por defecto 0.50).")
    parser.add_argument(
        "--desfase-max",
        type=float,
        default=DESFASE_MAX_S,
        help="Desfase máximo tolerado en segundos (por defecto 0.10).",
    )
    parser.add_argument(
        "--ventana",
        type=float,
        nargs=2,
        metavar=("T_INICIO", "T_FIN"),
        default=None,
        help="Ventana temporal en segundos para buscar el tap (ej. --ventana 0 4).",
    )
    parser.add_argument(
        "--guardar",
        type=Path,
        default=None,
        help="Ruta opcional para guardar la figura como PNG (ej. diagnostico_tap.png).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ventana = tuple(args.ventana) if args.ventana is not None else None
    analizar_y_graficar_trial(
        carpeta=args.carpeta,
        sujeto=args.sujeto,
        patron=args.patron,
        velocidad=args.velocidad,
        repeticion=args.rep,
        fs=args.fs,
        umbral_g=args.umbral,
        desfase_max_s=args.desfase_max,
        ventana_s=ventana,
        guardar_png=args.guardar,
    )