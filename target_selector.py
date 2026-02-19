"""
target_selector.py — Selector inteligente de objetivos estelares para ExoHunter.

Tres estrategias para maximizar la probabilidad de encontrar algo nuevo:

  1. Lista TOI de ExoFOP  → excluye lo que NASA ya sabe
  2. Enanas M del TIC     → estrellas pequeñas = tránsitos más profundos
  3. Zonas CVZ de TESS    → más sectores = más datos = más confianza
"""

import io
import warnings
import logging

import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord, BarycentricMeanEcliptic
import astropy.units as u
from astroquery.mast import Catalogs

warnings.filterwarnings("ignore")
logging.getLogger("astroquery").setLevel(logging.ERROR)

# URL pública de la lista TOI de ExoFOP (NASA) — CSV sin autenticación
URL_TOI_EXOFOP = (
    "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
)

# Latitud eclíptica mínima (valor absoluto) para considerar CVZ de TESS.
# Las Zonas de Visión Continua cubren ~±78° eclípticos con >10 sectores;
# usamos 60° como umbral conservador que incluye estrellas con 6+ sectores.
CVZ_LAT_ECLIPT_MIN_DEG = 60.0


# ─────────────────────────────────────────────────────────────────────────────
# 1. Lista TOI — qué NO analizar (ya lo conoce NASA)
# ─────────────────────────────────────────────────────────────────────────────
def descargar_lista_toi(timeout_s: int = 30) -> set:
    """
    Descarga la lista oficial de TESS Objects of Interest (TOI) de ExoFOP/IPAC.
    Retorna un conjunto de TIC IDs (int) ya catalogados por NASA.

    Si la descarga falla por falta de conexión, devuelve un set vacío con
    advertencia en consola (el pipeline continúa sin filtro TOI).
    """
    print("  → Descargando lista TOI desde ExoFOP (NASA/IPAC)...")
    try:
        resp = requests.get(URL_TOI_EXOFOP, timeout=timeout_s)
        resp.raise_for_status()

        # El CSV tiene cabeceras con '#' al inicio; filtrarlas antes de parsear
        lineas_validas = [
            l for l in resp.text.splitlines()
            if l.strip() and not l.startswith("#")
        ]
        df_toi = pd.read_csv(io.StringIO("\n".join(lineas_validas)))

        # Buscar la columna que contiene el TIC ID (varía por versión del CSV)
        col_tic = next(
            (c for c in df_toi.columns if "TIC" in c.upper() and "ID" in c.upper()),
            next((c for c in df_toi.columns if "TIC" in c.upper()), None),
        )

        if col_tic is None:
            print("  → [AVISO] Columna TIC no encontrada en CSV de TOI; omitiendo filtro")
            return set()

        toi_tics = set(df_toi[col_tic].dropna().astype(int).tolist())
        print(f"  → Lista TOI cargada: {len(toi_tics):,} estrellas conocidas excluidas")
        return toi_tics

    except Exception as exc:
        print(f"  → [AVISO] No se pudo descargar lista TOI: {exc}")
        print("     El análisis continuará sin filtro TOI.")
        return set()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Zona de Visión Continua (CVZ)
# ─────────────────────────────────────────────────────────────────────────────
def es_cvz(ra_deg: float, dec_deg: float) -> bool:
    """
    Retorna True si las coordenadas ecuatoriales (J2000) caen dentro de una
    Zona de Visión Continua de TESS (|latitud eclíptica| ≥ CVZ_LAT_ECLIPT_MIN_DEG).

    Las CVZ se forman en los polos eclípticos porque TESS apunta siempre
    perpendicular al Sol: las zonas polares se solapan en muchos sectores
    consecutivos, dando hasta 1 año de observación ininterrumpida.
    """
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    eclipt = coord.barycentricmeanecliptic
    return abs(float(eclipt.lat.deg)) >= CVZ_LAT_ECLIPT_MIN_DEG


# ─────────────────────────────────────────────────────────────────────────────
# 3. Búsqueda de enanas M sin TOI conocido
# ─────────────────────────────────────────────────────────────────────────────
def buscar_enanas_m_sin_toi(
    n_estrellas: int = 30,
    tmag_min: float = 9.0,
    tmag_max: float = 13.0,
    teff_max: float = 4000.0,
    radio_max: float = 0.65,
    solo_cvz: bool = False,
    toi_conocidos: set = None,
) -> list:
    """
    Consulta el catálogo TIC de MAST y devuelve una lista de enanas M que:
      - No están en la lista TOI de NASA (candidatos genuinamente nuevos)
      - Tienen magnitud TESS en el rango observable (no saturadas, no muy débiles)
      - Tienen Teff y radio estelar compatibles con una enana M
      - (Opcionalmente) están en Zona de Visión Continua

    ¿Por qué enanas M?
    ─────────────────
    • Radio típico ~0.3 R☉ → un planeta del tamaño de la Tierra produce un
      tránsito ~11x más profundo que alrededor del Sol (~1000 ppm vs ~84 ppm)
    • Teff baja → menos variabilidad estelar intrínseca → menos ruido
    • Periodos habitables cortos (7-30 días) → más tránsitos en 27 días de TESS
    • El catálogo TIC tiene millones sin analizar en detalle

    Args:
        n_estrellas : Número máximo de IDs TIC a retornar
        tmag_min/max: Rango de magnitud TESS (9-13 es el rango óptimo para SPOC)
        teff_max    : Temperatura efectiva máxima en K (enanas M: 2300–4000 K)
        radio_max   : Radio estelar máximo en radios solares
        solo_cvz    : Si True, solo retorna estrellas en Zonas de Visión Continua
        toi_conocidos: Set de TIC IDs a excluir; si None, no se filtra

    Returns:
        Lista de strings ['TIC 123456', 'TIC 789012', ...]
    """
    if toi_conocidos is None:
        toi_conocidos = set()

    print(f"\n  ┌─ Búsqueda de objetivos en catálogo TIC ─────────────────┐")
    print(f"  │  Teff < {teff_max:.0f} K  |  Radio < {radio_max} R☉  |  Tmag [{tmag_min}–{tmag_max}]  │")
    print(f"  │  CVZ solamente: {'Sí' if solo_cvz else 'No':<42}│")
    print(f"  └─────────────────────────────────────────────────────────┘")

    try:
        # Consultar MAST con los filtros de enana M.
        # Pedimos más estrellas de las necesarias para poder filtrar después.
        resultado = Catalogs.query_criteria(
            catalog="TIC",
            Teff=[2300, int(teff_max)],
            rad=[0.05, float(radio_max)],
            Tmag=[float(tmag_min), float(tmag_max)],
        )

        if resultado is None or len(resultado) == 0:
            print("  → [AVISO] No se encontraron enanas M con esos criterios en el TIC")
            return []

        df = resultado.to_pandas()
        print(f"  → TIC devolvió {len(df):,} enanas M antes de filtros")

        # Asegurar que las columnas clave existen
        columnas_necesarias = {"ID", "ra", "dec"}
        if not columnas_necesarias.issubset(df.columns):
            print(f"  → [ERROR] Columnas inesperadas en respuesta TIC: {df.columns.tolist()}")
            return []

        df = df.dropna(subset=["ID", "ra", "dec"])
        df["ID"] = df["ID"].astype(int)

        # Filtrar TOIs ya conocidos
        n_antes = len(df)
        df = df[~df["ID"].isin(toi_conocidos)]
        print(f"  → Excluidas {n_antes - len(df):,} estrellas ya en lista TOI de NASA")

        # Filtrar por CVZ si se solicita
        if solo_cvz:
            mascara_cvz = df.apply(
                lambda f: es_cvz(float(f["ra"]), float(f["dec"])), axis=1
            )
            df = df[mascara_cvz]
            print(f"  → Filtro CVZ: {len(df):,} estrellas en Zona de Visión Continua")

        if len(df) == 0:
            print("  → [AVISO] Ninguna estrella cumple todos los criterios")
            return []

        # Ordenar por magnitud TESS ascendente (más brillantes primero → mejor SNR)
        col_tmag = "Tmag" if "Tmag" in df.columns else df.columns[df.columns.str.contains("mag", case=False)][0]
        df = df.sort_values(col_tmag).reset_index(drop=True)
        df_sel = df.head(n_estrellas)

        # Mostrar tabla de los primeros 10 objetivos seleccionados
        print(f"\n  {'#':<4} {'TIC ID':<18} {'Teff (K)':<11} {'Radio (R☉)':<13} {'Tmag':<8} {'CVZ'}")
        print(f"  {'─'*4} {'─'*18} {'─'*11} {'─'*13} {'─'*8} {'─'*5}")
        for i, (_, fila) in enumerate(df_sel.head(10).iterrows(), 1):
            en_cvz = es_cvz(float(fila["ra"]), float(fila["dec"]))
            teff_str = f"{fila['Teff']:.0f}" if pd.notna(fila.get("Teff")) else "N/D"
            rad_str  = f"{fila['rad']:.3f}"  if pd.notna(fila.get("rad"))  else "N/D"
            tmag_str = f"{fila[col_tmag]:.2f}" if pd.notna(fila.get(col_tmag)) else "N/D"
            print(
                f"  {i:<4} TIC {int(fila['ID']):<14} {teff_str:<11} {rad_str:<13} "
                f"{tmag_str:<8} {'✓ Sí' if en_cvz else 'No'}"
            )
        if len(df_sel) > 10:
            print(f"  ... y {len(df_sel) - 10} estrellas más")

        lista_ids = [f"TIC {int(r['ID'])}" for _, r in df_sel.iterrows()]
        print(f"\n  → Total de objetivos seleccionados: {len(lista_ids)}")
        return lista_ids

    except Exception as exc:
        print(f"  → [ERROR] Fallo al consultar el catálogo TIC: {exc}")
        return []
