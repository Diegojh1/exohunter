# ExoHunter — Pipeline de Detección de Exoplanetas con TESS

Pipeline automatizado en Python para detectar candidatos a exoplanetas usando datos fotométricos reales del telescopio espacial **TESS** (Transiting Exoplanet Survey Satellite) de la NASA.

---

## ¿Qué hace este proyecto?

ExoHunter implementa el método de **fotometría de tránsito**: cuando un exoplaneta pasa frente a su estrella, bloquea una pequeña fracción de su luz, produciendo una bajada periódica y característica en el flujo estelar. El pipeline detecta estas bajadas automáticamente usando el algoritmo **BLS (Box Least Squares)**.

### Pasos del pipeline

```
TIC ID
  │
  ├─ 1. Descarga de curva de luz TESS (SPOC/PDC-SAP) vía lightkurve
  │         ↓
  ├─ 2. Limpieza de señal — flatten() elimina variaciones estelares lentas
  │         ↓
  ├─ 3. Periodograma BLS — busca tránsitos periódicos en rango 0.5–20 días
  │         ↓
  ├─ 4. Identificación del periodo candidato más probable (pico BLS máximo)
  │         ↓
  ├─ 5. Generación de visualizaciones diagnósticas (3 gráficas por estrella)
  │         ↓
  └─ 6. Exportación a candidatos.csv ordenado por score de probabilidad
```

### Visualizaciones generadas

Para cada estrella se generan **3 archivos PNG** en la carpeta `outputs/`:

| Archivo | Contenido |
|---|---|
| `curva_de_luz_TIC_XXXXXXX.png` | Curva original vs curva aplanada (sin variaciones estelares) |
| `periodograma_bls_TIC_XXXXXXX.png` | Espectro de potencia BLS con el periodo candidato marcado |
| `fold_plot_TIC_XXXXXXX.png` | Curva plegada al periodo candidato + modelo de caja BLS |

---

## Estructura del proyecto

```
exohunter/
├── main.py           # Punto de entrada CLI
├── hunter.py         # Lógica principal del pipeline
├── requirements.txt  # Dependencias Python
├── candidatos.csv    # Resultados exportados (generado al ejecutar)
└── outputs/          # Gráficas diagnósticas (generadas al ejecutar)
    ├── curva_de_luz_TIC_144065872.png
    ├── periodograma_bls_TIC_144065872.png
    ├── fold_plot_TIC_144065872.png
    └── ...
```

---

## Instalación

```bash
# Clonar el repositorio
git clone <url-del-repo>
cd exohunter

# Instalar dependencias
pip install -r requirements.txt
```

**Dependencias principales:**

| Librería | Versión mínima | Uso |
|---|---|---|
| `lightkurve` | 2.4.0 | Descarga y manejo de curvas de luz TESS |
| `numpy` | 1.24.0 | Operaciones numéricas |
| `matplotlib` | 3.7.0 | Generación de gráficas |
| `astropy` | 5.3.0 | Algoritmo BLS y unidades astronómicas |
| `pandas` | 2.0.0 | Manejo de datos tabulares y exportación CSV |
| `scipy` | 1.11.0 | Filtros y estadística |

---

## Uso

### Ejecutar con las estrellas predeterminadas

```bash
python main.py
```

Analiza por defecto:
- `TIC 144065872`
- `TIC 261136679`
- `TIC 349488688`

### Ejecutar con estrellas personalizadas

```bash
python main.py 144065872 261136679 1234567890
# o con el prefijo TIC:
python main.py "TIC 144065872" "TIC 261136679"
```

### Salida esperada

```
╔══════════════════════════════════════════════════════════╗
║           E X O H U N T E R  —  NASA TESS               ║
║      Pipeline de Detección de Exoplanetas v1.0           ║
╚══════════════════════════════════════════════════════════╝

  ════════════════════════════════════════════════════════════
    Analizando TIC 144065872
  ════════════════════════════════════════════════════════════
  → Buscando datos TESS para TIC 144065872...
  → Encontrados 3 sectores disponibles
  → Combinados 3 sectores en una sola curva
  → Curva de luz: 38420 puntos de datos
  → Aplanando curva de luz...
  → Calculando periodograma BLS...
  → Periodo candidato: 3.4821 días
  ...

  ┌────────────────────────────────────────────────┐
  │  REPORTE DEL CANDIDATO: TIC 144065872          │
  ├────────────────────────────────────────────────┤
  │  Periodo orbital    : 3.482100 días            │
  │  Profundidad tráns. : 1842.3 ppm               │
  │  Duración tránsito  : 2.145 horas              │
  │  SNR estimado       : 12.34                    │
  │  Score probabilidad : 71.20 / 100              │
  └────────────────────────────────────────────────┘
```

---

## Algoritmos utilizados

### Flatten (Savitzky-Golay)
Elimina variaciones lentas de la curva de luz (rotación estelar, deriva instrumental) usando un filtro Savitzky-Golay de ventana ~13 horas. Preserve la forma de los tránsitos (eventos breves) mientras elimina tendencias de largo período.

### Box Least Squares (BLS)
Kovács et al. (2002). Busca una señal de forma rectangular (tránsito) que se repite periódicamente. El algoritmo prueba miles de combinaciones de periodo y duración, calculando qué modelo minimiza mejor los residuos. El pico del periodograma BLS indica el periodo más probable.

### Score de probabilidad
Puntuación heurística (0–100) que combina:
- **SNR del tránsito** (hasta 50 puntos): relación señal/ruido del evento detectado
- **Potencia BLS** (hasta 30 puntos): intensidad del pico en el periodograma
- **Número de tránsitos** (hasta 20 puntos): más tránsitos observados = mayor confianza

---

## Interpretación de resultados

| Score | Interpretación |
|---|---|
| > 70 | Candidato fuerte, requiere seguimiento |
| 40–70 | Candidato moderado, posible señal de tránsito |
| < 40 | Señal débil, probable ruido o variabilidad estelar |

**Nota:** Este pipeline es una herramienta de *screening* inicial. Los candidatos deben ser confirmados con observaciones de seguimiento (espectroscopía radial, fotometría de alta precisión) antes de ser clasificados como exoplanetas confirmados.

---

## Fuente de datos

Los datos son descargados en tiempo real del archivo **MAST** (Mikulski Archive for Space Telescopes) de la NASA:
- **Misión:** TESS (Transiting Exoplanet Survey Satellite)
- **Pipeline de origen:** SPOC (Science Processing Operations Center, MIT/NASA)
- **Tipo de fotometría:** PDC-SAP (Pre-search Data Conditioning Simple Aperture Photometry)
- **Catálogo:** TIC (TESS Input Catalog)

---

## Licencia

MIT License — libre para uso educativo, científico y comercial.
