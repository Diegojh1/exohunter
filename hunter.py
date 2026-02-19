"""
hunter.py — Lógica principal del pipeline de detección de exoplanetas.

Descarga curvas de luz reales del telescopio TESS (NASA) usando lightkurve,
limpia la señal, aplica BLS para detectar tránsitos periódicos, realiza
validaciones para descartar falsas alarmas (eclipses binarios) y genera
visualizaciones diagnósticas para cada estrella analizada.

Validaciones implementadas:
  • Eclipse secundario — señal de binaria eclipsante (EB)
  • Asimetría odd/even — tránsitos alternos con diferente profundidad
"""

import os
import warnings
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Backend sin pantalla para entornos de servidor
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import lightkurve as lk
from astropy.timeseries import BoxLeastSquares
import astropy.units as u

# ── Silenciar advertencias menores de librerías externas ──────────────────────
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
logging.getLogger("lightkurve").setLevel(logging.ERROR)

# ── Directorio de salida para todas las gráficas ─────────────────────────────
OUTPUTS_DIR = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Estructura de datos para almacenar el resultado de cada estrella
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class CandidatoExoplaneta:
    """Contiene todos los parámetros detectados para un candidato a exoplaneta."""
    tic_id: str
    sector: int
    periodo_dias: float
    profundidad_ppm: float          # Profundidad del tránsito en partes por millón
    duracion_horas: float
    tiempo_central_bjd: float       # Tiempo del primer tránsito (BJD - 2457000)
    potencia_bls: float             # Potencia máxima del periodograma BLS
    snr: float                      # Relación señal/ruido estimada
    n_transitos_esperados: int
    # ── Flags de validación (False = limpio = bueno) ──────────────────────────
    eclipse_secundario: bool = False  # True → posible binaria eclipsante
    asimetria_odd_even: float = 0.0   # >0.5 → tránsitos impares ≠ pares (sospechoso)
    exito: bool = True
    error_msg: str = ""
    archivos_graficas: list = field(default_factory=list)

    def probabilidad_score(self) -> float:
        """
        Puntuación heurística de 0-100 que estima la probabilidad de que
        la señal sea un tránsito planetario real y no una falsa alarma.

        Componentes positivos (máx. 80 pts):
          • SNR del tránsito          → hasta 40 pts
          • Potencia BLS              → hasta 25 pts
          • Nº de tránsitos vistos    → hasta 15 pts

        Bonificación por validación limpia (máx. 20 pts):
          • Sin eclipse secundario Y asimetría odd/even < 0.2 → +20 pts

        Penalizaciones:
          • Eclipse secundario detectado              → -30 pts
          • Asimetría odd/even elevada (posible 2×P)  → hasta -20 pts
        """
        if not self.exito:
            return 0.0

        score_snr       = min(self.snr / 15.0, 1.0) * 40
        score_bls       = min(self.potencia_bls / 500.0, 1.0) * 25
        score_transitos = min(self.n_transitos_esperados / 3.0, 1.0) * 15

        # Bonificación si pasa ambas validaciones sin alertas
        bonus_validacion = 20.0 if (
            not self.eclipse_secundario and self.asimetria_odd_even < 0.2
        ) else 0.0

        # Penalizaciones por señales de binaria eclipsante
        penalizacion_eclipse  = 30.0 if self.eclipse_secundario else 0.0
        penalizacion_odd_even = min(self.asimetria_odd_even * 20.0, 20.0)

        total = (score_snr + score_bls + score_transitos
                 + bonus_validacion
                 - penalizacion_eclipse
                 - penalizacion_odd_even)
        return max(0.0, round(total, 2))


# ─────────────────────────────────────────────────────────────────────────────
# Clase principal del pipeline
# ─────────────────────────────────────────────────────────────────────────────
class ExoHunter:
    """
    Pipeline completo de búsqueda de exoplanetas con datos TESS.

    Pasos del pipeline por cada estrella:
        1. Descarga de la curva de luz (lightkurve)
        2. Limpieza y normalización de la señal (flatten + sigma-clip)
        3. Periodograma BLS para detectar tránsitos periódicos
        4. Identificación del periodo candidato más probable
        5. Fold plot para confirmar el tránsito visualmente
        6. Guardado de gráficas en outputs/
        7. Retorno de un objeto CandidatoExoplaneta con todos los parámetros
    """

    # Rango de periodos a explorar (días)
    PERIODO_MIN_DIAS = 0.5
    PERIODO_MAX_DIAS = 20.0
    N_PERIODOS_BLS = 5000          # Resolución del periodograma
    DURACION_MIN_HORAS = 0.5
    DURACION_MAX_HORAS = 10.0   # Debe ser < PERIODO_MIN_DIAS * 24 = 12 h para que BLS no falle

    def analizar_estrella(self, tic_id: str) -> CandidatoExoplaneta:
        """
        Ejecuta el pipeline completo para una estrella dada por su ID TIC.

        Args:
            tic_id: Identificador TIC, ej. 'TIC 144065872'

        Returns:
            CandidatoExoplaneta con los resultados del análisis.
        """
        print(f"\n{'═'*60}")
        print(f"  Analizando {tic_id}")
        print(f"{'═'*60}")

        try:
            # Paso 1: Descarga
            lc, sector = self._descargar_curva_luz(tic_id)

            # Paso 2: Limpieza
            lc_limpia = self._limpiar_curva(lc)

            # Paso 3 y 4: BLS y detección del periodo candidato
            periodo, t0, duracion_dias, profundidad, potencia_bls, modelo_bls = \
                self._aplicar_bls(lc_limpia)

            # Calcular métricas derivadas
            duracion_horas  = duracion_dias * 24.0
            profundidad_ppm = profundidad * 1e6
            snr        = self._calcular_snr(lc_limpia, periodo, t0, duracion_dias)
            n_transitos = self._contar_transitos_esperados(lc_limpia, periodo)

            # Validaciones para descartar falsas alarmas
            print("  → Validando señal (eclipse secundario, odd/even)...")
            hay_eclipse_sec = self._verificar_eclipse_secundario(
                lc_limpia, periodo, t0, duracion_dias, profundidad
            )
            asimetria = self._verificar_odd_even(lc_limpia, periodo, t0, duracion_dias)
            if not hay_eclipse_sec and asimetria < 0.2:
                print("  → Validaciones OK — sin señales de binaria eclipsante")

            # Paso 5 y 6: Visualizaciones
            archivos = self._generar_visualizaciones(
                tic_id, sector, lc, lc_limpia, modelo_bls,
                periodo, t0, duracion_dias, profundidad
            )

            candidato = CandidatoExoplaneta(
                tic_id=tic_id,
                sector=sector,
                periodo_dias=round(periodo, 6),
                profundidad_ppm=round(profundidad_ppm, 2),
                duracion_horas=round(duracion_horas, 3),
                tiempo_central_bjd=round(t0, 6),
                potencia_bls=round(potencia_bls, 2),
                snr=round(snr, 2),
                n_transitos_esperados=n_transitos,
                eclipse_secundario=hay_eclipse_sec,
                asimetria_odd_even=round(asimetria, 3),
                exito=True,
                archivos_graficas=archivos,
            )

            self._imprimir_reporte(candidato)
            return candidato

        except Exception as exc:
            print(f"  [ERROR] No se pudo analizar {tic_id}: {exc}")
            return CandidatoExoplaneta(
                tic_id=tic_id,
                sector=0,
                periodo_dias=0.0,
                profundidad_ppm=0.0,
                duracion_horas=0.0,
                tiempo_central_bjd=0.0,
                potencia_bls=0.0,
                snr=0.0,
                n_transitos_esperados=0,
                exito=False,
                error_msg=str(exc),
            )

    # ── Paso 1: Descarga ──────────────────────────────────────────────────────
    def _descargar_curva_luz(self, tic_id: str):
        """
        Busca y descarga la curva de luz PDC-SAP del telescopio TESS.
        PDC-SAP (Pre-search Data Conditioning Simple Aperture Photometry)
        ya tiene correcciones sistemáticas aplicadas por el pipeline de NASA.
        Usa el sector más reciente disponible con mayor cantidad de datos.
        """
        print(f"  → Buscando datos TESS para {tic_id}...")
        id_numerico = tic_id.replace("TIC ", "").strip()

        # Buscar todos los archivos de curva de luz disponibles en MAST
        resultados = lk.search_lightcurve(
            f"TIC {id_numerico}",
            mission="TESS",
            author="SPOC",       # Science Processing Operations Center (calidad alta)
        )

        if len(resultados) == 0:
            raise ValueError(f"No se encontraron datos TESS/SPOC para {tic_id}")

        print(f"  → Encontrados {len(resultados)} sectores disponibles")

        # Descargar el sector con más tiempo de observación (último disponible)
        lc_coleccion = resultados.download_all(flux_column="pdcsap_flux")

        # Combinar todos los sectores en una sola curva de luz
        if len(lc_coleccion) > 1:
            lc = lk.LightCurveCollection(lc_coleccion).stitch()
            sector = -1  # Indica múltiples sectores combinados
            print(f"  → Combinados {len(lc_coleccion)} sectores en una sola curva")
        else:
            lc = lc_coleccion[0]
            # Obtener número de sector del primer archivo
            sector = int(lc_coleccion[0].meta.get("SECTOR", 0))
            print(f"  → Sector {sector} descargado")

        # Quitar valores NaN y normalizar alrededor de 1.0
        lc = lc.remove_nans().normalize()
        print(f"  → Curva de luz: {len(lc)} puntos de datos")
        return lc, sector

    # ── Paso 2: Limpieza ──────────────────────────────────────────────────────
    def _limpiar_curva(self, lc):
        """
        Elimina variaciones estelares lentas (rotación, ruido instrumental)
        usando flatten() con una ventana de filtro Savitzky-Golay.
        Después aplica sigma-clipping para remover outliers agresivos.

        El resultado es una curva de luz 'aplanada' donde sólo los tránsitos
        (bajadas breves de flujo) quedan como señal relevante.
        """
        print("  → Aplanando curva de luz (removiendo variaciones estelares)...")

        # Para curvas muy largas (>400k puntos, ej. cadencia 20s o muchos sectores),
        # binear a 10 min preserva tránsitos (mínimo 30 min de duración) y es ~30x más rápido.
        if len(lc) > 400_000:
            lc = lc.bin(time_bin_size=10.0 / 1440.0)   # 10 min en días
            window_length = 79   # 79 × 10 min ≈ 13 horas (impar)
            print(f"  → Reducida a {len(lc)} puntos (bin 10 min para eficiencia)")
        else:
            window_length = 401  # 401 × 2 min ≈ 13 horas (cadencia estándar TESS 2 min)

        lc_flat, tendencia = lc.flatten(
            window_length=window_length,
            return_trend=True,
            niters=3,              # Iteraciones de sigma-clipping durante el ajuste
            sigma=3.0,             # Umbral de sigma para outliers
        )

        # Eliminar outliers adicionales con sigma-clip global
        lc_limpia = lc_flat.remove_outliers(sigma=4.0)
        print(f"  → Curva limpia: {len(lc_limpia)} puntos (removidos {len(lc_flat) - len(lc_limpia)} outliers)")
        return lc_limpia

    # ── Pasos 3 y 4: BLS ─────────────────────────────────────────────────────
    def _aplicar_bls(self, lc):
        """
        Aplica el algoritmo Box Least Squares (Kovács et al. 2002) para
        detectar señales de tránsito periódico. BLS busca la 'caja' (bajada
        rectangular de flujo) que mejor se ajusta a todos los datos.

        Returns:
            periodo (días), t0 (BJD-2457000), duracion (días),
            profundidad (fracción), potencia_bls, modelo BoxLeastSquares
        """
        print("  → Calculando periodograma BLS...")

        tiempo = lc.time.value
        flujo = lc.flux.value

        # Malla de periodos en escala logarítmica para mejor resolución en periodos cortos
        periodos = np.exp(
            np.linspace(
                np.log(self.PERIODO_MIN_DIAS),
                np.log(self.PERIODO_MAX_DIAS),
                self.N_PERIODOS_BLS,
            )
        )

        # Duraciones a explorar (en días)
        duraciones = np.linspace(
            self.DURACION_MIN_HORAS / 24.0,
            self.DURACION_MAX_HORAS / 24.0,
            50,
        )

        # Construir y ejecutar el modelo BLS de astropy
        modelo_bls = BoxLeastSquares(tiempo * u.day, flujo)
        periodograma = modelo_bls.power(periodos, duraciones, objective="snr")

        # Encontrar el pico más alto del periodograma
        idx_mejor = np.argmax(periodograma.power)
        periodo_mejor = float(periodograma.period[idx_mejor].value)
        potencia_bls = float(periodograma.power[idx_mejor])

        # Obtener los parámetros del mejor tránsito
        stats = modelo_bls.compute_stats(
            periodograma.period[idx_mejor],
            periodograma.duration[idx_mejor],
            periodograma.transit_time[idx_mejor],
        )

        t0 = float(periodograma.transit_time[idx_mejor].value)
        duracion = float(periodograma.duration[idx_mejor].value)
        profundidad = float(stats["depth"][0])   # Profundidad media del tránsito

        print(f"  → Periodo candidato: {periodo_mejor:.4f} días")
        print(f"  → Potencia BLS máxima: {potencia_bls:.2f}")

        return periodo_mejor, t0, duracion, profundidad, potencia_bls, modelo_bls

    # ── Cálculo de SNR ────────────────────────────────────────────────────────
    def _calcular_snr(self, lc, periodo: float, t0: float, duracion_dias: float) -> float:
        """
        Estima la relación señal/ruido del tránsito detectado.
        Compara el flujo dentro del tránsito con la dispersión fuera de él.
        SNR = |profundidad_media| / (desviacion_estandar_fuera / sqrt(n_puntos_dentro))
        """
        tiempo = lc.time.value
        flujo = lc.flux.value

        # Fase de cada punto respecto al tránsito (entre -0.5 y 0.5)
        fase = ((tiempo - t0) % periodo) / periodo
        fase[fase > 0.5] -= 1.0

        # Puntos dentro del tránsito (±1.5 duraciones por seguridad)
        en_transito = np.abs(fase) < (1.5 * duracion_dias / periodo)
        fuera_transito = ~en_transito

        if en_transito.sum() < 3 or fuera_transito.sum() < 10:
            return 0.0

        flujo_dentro = flujo[en_transito]
        flujo_fuera = flujo[fuera_transito]

        profundidad = np.median(flujo_fuera) - np.median(flujo_dentro)
        ruido = np.std(flujo_fuera) / np.sqrt(len(flujo_dentro))

        return float(profundidad / ruido) if ruido > 0 else 0.0

    def _contar_transitos_esperados(self, lc, periodo: float) -> int:
        """Estima cuántos tránsitos se esperan en la ventana de observación."""
        tiempo = lc.time.value
        span = tiempo.max() - tiempo.min()
        return max(0, int(span / periodo))

    # ── Validación: eclipse secundario ────────────────────────────────────────
    def _verificar_eclipse_secundario(
        self, lc, periodo: float, t0: float,
        duracion_dias: float, profundidad: float
    ) -> bool:
        """
        Busca un eclipse secundario en la fase 0.5 (media órbita desde el tránsito).

        En un sistema de binarias eclipsantes (EB), ambas estrellas producen
        bajadas de flujo: el eclipse principal (fase 0) y uno secundario (fase 0.5).
        Un exoplaneta real NO produce eclipse secundario detectable en TESS.

        Criterios para marcar como sospechoso:
          • SNR del posible eclipse secundario > 3σ
          • Profundidad del secundario > 10% del tránsito principal
        """
        tiempo = lc.time.value
        flujo  = lc.flux.value

        # Tiempo central del eclipse secundario esperado (fase 0.5)
        t0_sec = t0 + periodo / 2.0

        # Fase relativa al eclipse secundario
        fase_sec = ((tiempo - t0_sec) % periodo) / periodo
        fase_sec[fase_sec > 0.5] -= 1.0

        # Fase relativa al tránsito principal (para definir zona fuera del tránsito)
        fase_pri = ((tiempo - t0) % periodo) / periodo
        fase_pri[fase_pri > 0.5] -= 1.0

        ancho_medio = 1.5 * duracion_dias / periodo
        en_secundario  = np.abs(fase_sec) < ancho_medio
        fuera_principal = np.abs(fase_pri) > (3.0 * ancho_medio)

        if en_secundario.sum() < 3:
            return False

        mascara_base = fuera_principal & ~en_secundario
        flujo_base = flujo[mascara_base] if mascara_base.sum() > 5 else flujo[fuera_principal]

        if len(flujo_base) == 0:
            return False

        prof_sec = np.median(flujo_base) - np.median(flujo[en_secundario])
        ruido    = np.std(flujo_base)
        snr_sec  = prof_sec / ruido if ruido > 0 else 0.0

        sospechoso = (snr_sec > 3.0) and (prof_sec > 0.10 * profundidad)
        if sospechoso:
            print(
                f"  [ALERTA] Eclipse secundario detectado "
                f"(SNR={snr_sec:.1f}, prof={prof_sec*1e6:.0f} ppm) "
                f"→ posible binaria eclipsante"
            )
        return sospechoso

    # ── Validación: asimetría odd/even ────────────────────────────────────────
    def _verificar_odd_even(
        self, lc, periodo: float, t0: float, duracion_dias: float
    ) -> float:
        """
        Compara la profundidad de tránsitos de número impar vs par.

        En una binaria eclipsante con periodo detectado P (que en realidad
        tiene periodo 2P), los tránsitos alternos corresponden a eclipses
        de distintas estrellas y tienen diferente profundidad.
        Un exoplaneta real produce tránsitos idénticos en todos los órdenes.

        Returns:
            Asimetría normalizada: 0.0 = perfectamente iguales,
            >0.5 = diferencia significativa (sospechoso de EB con P doble)
        """
        tiempo = lc.time.value
        flujo  = lc.flux.value

        # Fase relativa al tránsito principal
        fase = ((tiempo - t0) % periodo) / periodo
        fase[fase > 0.5] -= 1.0

        # Índice ordinal de tránsito de cada punto
        n_transito = np.floor((tiempo - t0) / periodo).astype(int)

        ancho_medio   = 1.5 * duracion_dias / periodo
        en_transito   = np.abs(fase) < ancho_medio
        fuera_transito = ~en_transito

        if en_transito.sum() < 6:
            return 0.0

        flujo_base = np.median(flujo[fuera_transito]) if fuera_transito.sum() > 5 else 1.0

        impares = en_transito & (n_transito % 2 == 1)
        pares   = en_transito & (n_transito % 2 == 0)

        if impares.sum() < 3 or pares.sum() < 3:
            return 0.0

        prof_impar = flujo_base - np.median(flujo[impares])
        prof_par   = flujo_base - np.median(flujo[pares])
        prof_media = (prof_impar + prof_par) / 2.0

        if prof_media <= 0:
            return 0.0

        asimetria = abs(prof_impar - prof_par) / prof_media
        if asimetria > 0.5:
            print(
                f"  [ALERTA] Asimetría odd/even = {asimetria:.2f} "
                f"→ posible EB con periodo 2× el detectado"
            )
        return float(asimetria)

    # ── Pasos 5 y 6: Visualizaciones ─────────────────────────────────────────
    def _generar_visualizaciones(
        self, tic_id, sector, lc_original, lc_limpia,
        modelo_bls, periodo, t0, duracion_dias, profundidad
    ) -> list:
        """
        Genera y guarda tres gráficas diagnósticas:
          1. curva_de_luz_<TIC>.png   — Curva original + tendencia eliminada
          2. periodograma_bls_<TIC>.png — Periodograma BLS con pico señalado
          3. fold_plot_<TIC>.png      — Curva plegada al periodo candidato
        """
        id_limpio = tic_id.replace(" ", "_")
        archivos = []

        # ── Gráfica 1: Curva de luz original vs limpia ────────────────────
        ruta1 = os.path.join(OUTPUTS_DIR, f"curva_de_luz_{id_limpio}.png")
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        fig.suptitle(f"{tic_id} — Curva de Luz TESS", fontsize=14, fontweight="bold")

        axes[0].plot(
            lc_original.time.value, lc_original.flux.value,
            ".", ms=1.5, alpha=0.5, color="#4A90D9", label="Flujo PDC-SAP original"
        )
        axes[0].set_ylabel("Flujo normalizado")
        axes[0].legend(loc="upper right", fontsize=8)
        axes[0].set_title("Curva original (con variaciones estelares)")

        axes[1].plot(
            lc_limpia.time.value, lc_limpia.flux.value,
            ".", ms=1.5, alpha=0.5, color="#E74C3C", label="Flujo aplanado"
        )
        axes[1].axhline(1.0, color="k", lw=0.8, ls="--", alpha=0.4)
        axes[1].set_xlabel("Tiempo [BJD - 2457000]")
        axes[1].set_ylabel("Flujo normalizado")
        axes[1].legend(loc="upper right", fontsize=8)
        axes[1].set_title("Curva limpia (variaciones estelares eliminadas)")

        plt.tight_layout()
        plt.savefig(ruta1, dpi=150, bbox_inches="tight")
        plt.close(fig)
        archivos.append(ruta1)
        print(f"  → Guardada: {ruta1}")

        # ── Gráfica 2: Periodograma BLS ───────────────────────────────────
        ruta2 = os.path.join(OUTPUTS_DIR, f"periodograma_bls_{id_limpio}.png")
        periodos_test = np.exp(
            np.linspace(
                np.log(self.PERIODO_MIN_DIAS),
                np.log(self.PERIODO_MAX_DIAS),
                self.N_PERIODOS_BLS,
            )
        )
        duraciones_test = np.linspace(
            self.DURACION_MIN_HORAS / 24.0,
            self.DURACION_MAX_HORAS / 24.0,
            50,
        )
        periodograma = modelo_bls.power(periodos_test, duraciones_test, objective="snr")

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(
            periodograma.period.value,
            periodograma.power,
            lw=0.8, color="#2C3E50", alpha=0.8, label="Potencia BLS"
        )
        ax.axvline(
            periodo, color="#E74C3C", lw=1.5, ls="--",
            label=f"Periodo candidato: {periodo:.4f} d"
        )
        ax.set_xscale("log")
        ax.set_xlabel("Periodo [días]")
        ax.set_ylabel("Potencia BLS (SNR)")
        ax.set_title(f"{tic_id} — Periodograma Box Least Squares")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(ruta2, dpi=150, bbox_inches="tight")
        plt.close(fig)
        archivos.append(ruta2)
        print(f"  → Guardada: {ruta2}")

        # ── Gráfica 3: Fold plot (curva plegada al periodo candidato) ─────
        ruta3 = os.path.join(OUTPUTS_DIR, f"fold_plot_{id_limpio}.png")
        lc_plegada = lc_limpia.fold(period=periodo, epoch_time=t0)

        # Binning para visualizar mejor la forma del tránsito
        lc_binned = lc_plegada.bin(bins=100)

        fig = plt.figure(figsize=(12, 7))
        gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.05)

        # Panel principal: curva plegada
        ax_main = fig.add_subplot(gs[0])
        ax_main.plot(
            lc_plegada.time.value, lc_plegada.flux.value,
            ".", ms=1.5, alpha=0.3, color="#7F8C8D", zorder=1, label="Datos individuales"
        )
        ax_main.plot(
            lc_binned.time.value, lc_binned.flux.value,
            "o-", ms=4, lw=1.5, color="#E74C3C", zorder=2, label="Promedio binned"
        )

        # Modelo de tránsito de caja para referencia
        fase_modelo = np.linspace(-0.5, 0.5, 1000)
        flujo_modelo = np.ones(1000)
        en_caja = np.abs(fase_modelo) < (duracion_dias / periodo / 2.0)
        flujo_modelo[en_caja] = 1.0 - profundidad
        ax_main.plot(
            fase_modelo * periodo, flujo_modelo,
            "--", lw=2, color="#2980B9", alpha=0.8, zorder=3, label="Modelo BLS (caja)"
        )

        ax_main.set_ylabel("Flujo normalizado")
        ax_main.set_title(
            f"{tic_id} — Fold Plot\n"
            f"Periodo: {periodo:.5f} d  |  Profundidad: {profundidad*1e6:.0f} ppm  |  "
            f"Duración: {duracion_dias*24:.2f} h",
            fontsize=10
        )
        ax_main.legend(fontsize=8, loc="lower center")
        ax_main.set_xlim(-periodo / 2, periodo / 2)
        ax_main.xaxis.set_ticklabels([])

        # Panel inferior: residuos
        ax_res = fig.add_subplot(gs[1])
        flujo_res = lc_plegada.flux.value - 1.0
        ax_res.plot(
            lc_plegada.time.value, flujo_res,
            ".", ms=1.5, alpha=0.3, color="#95A5A6"
        )
        ax_res.axhline(0, color="k", lw=0.8, ls="--")
        ax_res.set_xlabel("Tiempo desde tránsito central [días]")
        ax_res.set_ylabel("Residuo")
        ax_res.set_xlim(-periodo / 2, periodo / 2)

        plt.savefig(ruta3, dpi=150, bbox_inches="tight")
        plt.close(fig)
        archivos.append(ruta3)
        print(f"  → Guardada: {ruta3}")

        return archivos

    # ── Reporte en consola ────────────────────────────────────────────────────
    def _imprimir_reporte(self, c: CandidatoExoplaneta):
        """Imprime un reporte detallado del candidato en la consola."""
        # Iconos de estado para los flags de validación
        icono_eclipse = "⚠ SÍ (posible EB)" if c.eclipse_secundario else "OK"
        icono_odd_even = (
            f"⚠ {c.asimetria_odd_even:.2f} (sospechoso)"
            if c.asimetria_odd_even > 0.5
            else f"OK ({c.asimetria_odd_even:.2f})"
        )

        print(f"\n  ┌{'─'*52}┐")
        print(f"  │  REPORTE DEL CANDIDATO: {c.tic_id:<26}│")
        print(f"  ├{'─'*52}┤")
        print(f"  │  Sector(es) TESS       : {str(c.sector):<25}│")
        print(f"  │  Periodo orbital       : {c.periodo_dias:.6f} días{' '*17}│")
        print(f"  │  Periodo orbital       : {c.periodo_dias * 24:.4f} horas{' '*17}│")
        print(f"  │  Profundidad tránsito  : {c.profundidad_ppm:.1f} ppm{' '*22}│")
        print(f"  │  Duración tránsito     : {c.duracion_horas:.3f} horas{' '*18}│")
        print(f"  │  Tiempo central (BJD)  : {c.tiempo_central_bjd:.4f}{' '*19}│")
        print(f"  │  Potencia BLS máx.     : {c.potencia_bls:.2f}{' '*28}│")
        print(f"  │  SNR estimado          : {c.snr:.2f}{' '*28}│")
        print(f"  │  Nº tránsitos esperados: {c.n_transitos_esperados:<25}│")
        print(f"  ├{'─'*52}┤")
        print(f"  │  VALIDACIONES:{'':37}│")
        print(f"  │  Eclipse secundario    : {icono_eclipse:<25}│")
        print(f"  │  Asimetría odd/even    : {icono_odd_even:<25}│")
        print(f"  ├{'─'*52}┤")
        score = c.probabilidad_score()
        barra = "█" * int(score / 5) + "░" * (20 - int(score / 5))
        print(f"  │  Score probabilidad    : {score:.1f}/100  {barra}│")
        print(f"  └{'─'*52}┘")


# ─────────────────────────────────────────────────────────────────────────────
# Función de alto nivel: analizar lista de estrellas y exportar CSV
# ─────────────────────────────────────────────────────────────────────────────
def analizar_y_exportar(lista_tic: list, ruta_csv: str = "candidatos.csv") -> pd.DataFrame:
    """
    Itera sobre una lista de IDs TIC, analiza cada estrella y exporta los
    resultados a un archivo CSV ordenado por probabilidad de tránsito real.

    Args:
        lista_tic: Lista de strings con IDs, ej. ['TIC 144065872', 'TIC 261136679']
        ruta_csv: Ruta donde guardar el archivo CSV de resultados.

    Returns:
        DataFrame con todos los resultados.
    """
    hunter = ExoHunter()
    resultados = []

    for tic_id in lista_tic:
        candidato = hunter.analizar_estrella(tic_id)
        resultados.append({
            "TIC_ID": candidato.tic_id,
            "Sector": candidato.sector,
            "Periodo_dias": candidato.periodo_dias,
            "Profundidad_ppm": candidato.profundidad_ppm,
            "Duracion_horas": candidato.duracion_horas,
            "Tiempo_central_BJD": candidato.tiempo_central_bjd,
            "Potencia_BLS": candidato.potencia_bls,
            "SNR": candidato.snr,
            "N_transitos_esperados": candidato.n_transitos_esperados,
            # Flags de validación
            "Eclipse_secundario": candidato.eclipse_secundario,
            "Asimetria_odd_even": candidato.asimetria_odd_even,
            "Score_probabilidad": candidato.probabilidad_score(),
            "Exito": candidato.exito,
            "Error": candidato.error_msg,
            "Graficas": "; ".join(candidato.archivos_graficas),
        })

    df = pd.DataFrame(resultados)

    # Ordenar de mayor a menor probabilidad de ser un tránsito real
    df = df.sort_values("Score_probabilidad", ascending=False).reset_index(drop=True)

    df.to_csv(ruta_csv, index=False, encoding="utf-8")
    print(f"\n{'═'*60}")
    print(f"  Resultados exportados a: {ruta_csv}")
    print(f"{'═'*60}")

    return df
