"""
main.py — Punto de entrada del pipeline ExoHunter.

Uso:
    python main.py                    # Analiza la lista predeterminada de estrellas TIC
    python main.py TIC123 TIC456 ...  # Analiza IDs personalizados pasados como argumentos

El pipeline descarga datos reales del telescopio TESS (NASA), detecta posibles
tránsitos de exoplanetas usando el algoritmo BLS y exporta los resultados a
candidatos.csv junto con visualizaciones diagnósticas en la carpeta outputs/.
"""

import sys
import time
import pandas as pd
from hunter import analizar_y_exportar

# ─────────────────────────────────────────────────────────────────────────────
# Configuración: lista de estrellas TIC a analizar
# ─────────────────────────────────────────────────────────────────────────────
ESTRELLAS_PREDETERMINADAS = [
    "TIC 144065872",
    "TIC 261136679",
    "TIC 349488688",
]

RUTA_CSV_SALIDA = "candidatos.csv"


def banner():
    """Imprime el encabezado del programa."""
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║           E X O H U N T E R  —  NASA TESS               ║")
    print("║      Pipeline de Detección de Exoplanetas v1.0           ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print("  Datos reales del telescopio TESS (NASA/MIT)")
    print("  Algoritmo BLS (Box Least Squares) para detección de tránsitos")
    print("  Visualizaciones guardadas en: outputs/")
    print()


def resumen_final(df: pd.DataFrame):
    """Imprime un resumen tabular de todos los candidatos analizados."""
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║                  RESUMEN FINAL                          ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    exitosos = df[df["Exito"] == True]
    fallidos = df[df["Exito"] == False]

    print(f"  Total de estrellas analizadas : {len(df)}")
    print(f"  Análisis exitosos             : {len(exitosos)}")
    print(f"  Análisis fallidos             : {len(fallidos)}")
    print()

    if len(exitosos) > 0:
        print("  Ranking de candidatos (por score de probabilidad):")
        print(f"  {'#':<3} {'TIC ID':<20} {'Periodo (d)':<14} {'Profund. (ppm)':<16} {'SNR':<8} {'Score':<8}")
        print(f"  {'─'*3} {'─'*20} {'─'*14} {'─'*16} {'─'*8} {'─'*8}")

        for i, (_, fila) in enumerate(exitosos.iterrows(), start=1):
            print(
                f"  {i:<3} {fila['TIC_ID']:<20} "
                f"{fila['Periodo_dias']:<14.5f} "
                f"{fila['Profundidad_ppm']:<16.1f} "
                f"{fila['SNR']:<8.2f} "
                f"{fila['Score_probabilidad']:<8.2f}"
            )

    if len(fallidos) > 0:
        print()
        print("  Estrellas con error:")
        for _, fila in fallidos.iterrows():
            print(f"    • {fila['TIC_ID']}: {fila['Error']}")

    # Mostrar el mejor candidato con detalle
    if len(exitosos) > 0:
        mejor = exitosos.iloc[0]
        print()
        print("  ★ MEJOR CANDIDATO A EXOPLANETA:")
        print(f"    ID       : {mejor['TIC_ID']}")
        print(f"    Periodo  : {mejor['Periodo_dias']:.5f} días ({mejor['Periodo_dias']*24:.3f} horas)")
        print(f"    Tránsito : {mejor['Profundidad_ppm']:.1f} ppm de profundidad, {mejor['Duracion_horas']:.3f} h de duración")
        print(f"    SNR      : {mejor['SNR']:.2f}")
        print(f"    Score    : {mejor['Score_probabilidad']:.2f} / 100")
        print(f"    Gráficas : {mejor['Graficas']}")

    print()
    print(f"  Resultados completos en: {RUTA_CSV_SALIDA}")
    print()


def main():
    """Función principal: parsea argumentos, lanza el pipeline y muestra el resumen."""
    banner()

    # Leer IDs TIC desde la línea de comandos o usar los predeterminados
    if len(sys.argv) > 1:
        lista_tic = [arg if arg.startswith("TIC ") else f"TIC {arg}" for arg in sys.argv[1:]]
        print(f"  Estrellas a analizar (argumento CLI):")
    else:
        lista_tic = ESTRELLAS_PREDETERMINADAS
        print(f"  Estrellas a analizar (lista predeterminada):")

    for tic in lista_tic:
        print(f"    • {tic}")
    print()

    # Registrar tiempo de inicio
    t_inicio = time.time()

    # Ejecutar el pipeline completo
    df_resultados = analizar_y_exportar(lista_tic, ruta_csv=RUTA_CSV_SALIDA)

    t_total = time.time() - t_inicio
    print(f"\n  Tiempo total de análisis: {t_total:.1f} segundos")

    # Mostrar resumen final
    resumen_final(df_resultados)


if __name__ == "__main__":
    main()
