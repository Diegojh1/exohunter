"""
main.py — Punto de entrada del pipeline ExoHunter.

Modos de uso:
  python main.py
      → Analiza la lista predeterminada de estrellas TIC

  python main.py 144065872 261136679
      → Analiza los IDs TIC indicados

  python main.py --buscar-objetivos
      → Modo automático: busca enanas M en el catálogo TIC que no estén
        en la lista TOI de NASA y los analiza (mayor probabilidad de descubrir algo nuevo)

  python main.py --buscar-objetivos --cvz --n 20
      → Igual pero solo en Zonas de Visión Continua y con 20 estrellas
"""

import sys
import time
import argparse
import pandas as pd

from hunter import analizar_y_exportar

# ─────────────────────────────────────────────────────────────────────────────
# Configuración predeterminada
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
    print("║      Pipeline de Detección de Exoplanetas v2.0           ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print("║  • BLS para detección de tránsitos                       ║")
    print("║  • Validación: eclipse secundario + odd/even             ║")
    print("║  • Modo búsqueda: enanas M sin TOI conocido              ║")
    print("╚══════════════════════════════════════════════════════════╝")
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
        print("  Ranking de candidatos (ordenados por score de probabilidad):")
        print(
            f"  {'#':<3} {'TIC ID':<18} {'Periodo(d)':<12} "
            f"{'Depth(ppm)':<12} {'SNR':<7} {'Ecl.Sec':<9} {'Score'}"
        )
        print(f"  {'─'*3} {'─'*18} {'─'*12} {'─'*12} {'─'*7} {'─'*9} {'─'*7}")

        for i, (_, f) in enumerate(exitosos.iterrows(), start=1):
            ecl = "⚠ Sí" if f.get("Eclipse_secundario", False) else "OK"
            print(
                f"  {i:<3} {f['TIC_ID']:<18} "
                f"{f['Periodo_dias']:<12.5f} "
                f"{f['Profundidad_ppm']:<12.1f} "
                f"{f['SNR']:<7.2f} "
                f"{ecl:<9} "
                f"{f['Score_probabilidad']:.2f}"
            )

    if len(fallidos) > 0:
        print()
        print("  Estrellas con error:")
        for _, fila in fallidos.iterrows():
            print(f"    • {fila['TIC_ID']}: {fila['Error']}")

    # Detalle del mejor candidato
    if len(exitosos) > 0:
        mejor = exitosos.iloc[0]
        print()
        print("  ★ MEJOR CANDIDATO A EXOPLANETA:")
        print(f"    ID         : {mejor['TIC_ID']}")
        print(f"    Periodo    : {mejor['Periodo_dias']:.5f} d  ({mejor['Periodo_dias']*24:.3f} h)")
        print(f"    Profund.   : {mejor['Profundidad_ppm']:.1f} ppm")
        print(f"    Duración   : {mejor['Duracion_horas']:.3f} h")
        print(f"    SNR        : {mejor['SNR']:.2f}")
        print(f"    Ecl. sec.  : {'Sí (⚠)' if mejor.get('Eclipse_secundario', False) else 'No (OK)'}")
        print(f"    Odd/even   : {mejor.get('Asimetria_odd_even', 0):.3f}")
        print(f"    Score      : {mejor['Score_probabilidad']:.2f} / 100")
        print(f"    Gráficas   : {mejor['Graficas']}")

    print()
    print(f"  Resultados completos en: {RUTA_CSV_SALIDA}")
    print()


def parsear_argumentos():
    """Define y parsea los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="ExoHunter — Detección de exoplanetas con datos TESS/NASA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python main.py
  python main.py 144065872 261136679 349488688
  python main.py --buscar-objetivos
  python main.py --buscar-objetivos --cvz --n 15
        """,
    )

    parser.add_argument(
        "tic_ids",
        nargs="*",
        help="IDs TIC a analizar (sin el prefijo 'TIC'). Ej: 144065872 261136679",
    )
    parser.add_argument(
        "--buscar-objetivos",
        action="store_true",
        help=(
            "Modo búsqueda automática: consulta el catálogo TIC para encontrar "
            "enanas M que no estén en la lista TOI de NASA."
        ),
    )
    parser.add_argument(
        "--cvz",
        action="store_true",
        help="(Requiere --buscar-objetivos) Solo estrellas en Zonas de Visión Continua.",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=10,
        metavar="N",
        help="(Requiere --buscar-objetivos) Número de estrellas a seleccionar (default: 10).",
    )
    parser.add_argument(
        "--tmag-max",
        type=float,
        default=13.0,
        help="Magnitud TESS máxima para búsqueda (default: 13.0).",
    )
    return parser.parse_args()


def main():
    """Función principal."""
    banner()
    args = parsear_argumentos()
    t_inicio = time.time()

    # ── Modo 1: Búsqueda automática de enanas M sin TOI ───────────────────────
    if args.buscar_objetivos:
        # Importar aquí para no ralentizar arranques normales
        from target_selector import descargar_lista_toi, buscar_enanas_m_sin_toi

        print("  MODO: Búsqueda automática de nuevos candidatos")
        print("  ─────────────────────────────────────────────")
        print()

        toi_conocidos = descargar_lista_toi()

        lista_tic = buscar_enanas_m_sin_toi(
            n_estrellas=args.n,
            tmag_max=args.tmag_max,
            solo_cvz=args.cvz,
            toi_conocidos=toi_conocidos,
        )

        if not lista_tic:
            print("\n  [ERROR] No se encontraron objetivos con los criterios dados.")
            print("  Prueba con --tmag-max 15 o sin el flag --cvz.")
            return

    # ── Modo 2: IDs específicos por CLI ───────────────────────────────────────
    elif args.tic_ids:
        lista_tic = [
            f"TIC {arg}" if not arg.upper().startswith("TIC") else arg
            for arg in args.tic_ids
        ]
        print(f"  MODO: IDs TIC personalizados ({len(lista_tic)} estrellas)")
        for tic in lista_tic:
            print(f"    • {tic}")

    # ── Modo 3: Lista predeterminada ──────────────────────────────────────────
    else:
        lista_tic = ESTRELLAS_PREDETERMINADAS
        print("  MODO: Lista predeterminada")
        for tic in lista_tic:
            print(f"    • {tic}")

    print()

    # Ejecutar el pipeline completo
    df_resultados = analizar_y_exportar(lista_tic, ruta_csv=RUTA_CSV_SALIDA)

    t_total = time.time() - t_inicio
    print(f"\n  Tiempo total de análisis: {t_total:.1f} segundos")

    resumen_final(df_resultados)


if __name__ == "__main__":
    main()
