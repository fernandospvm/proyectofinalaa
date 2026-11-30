# Predicción de la dirección y la volatilidad de Bitcoin con LSTM/GRU y reentrenamiento incremental

Proyecto final de **Aprendizaje Automático** (Grado en Ingeniería Matemática, UFV, curso 2026–2027).
Autores: Fernando San Prudencio Villanueva y Pedro González Santiago.

Estado: **Base de la Entrega 2 en revisión para la Entrega 3**. El PDF de la Entrega 2 se distribuyó por separado.

## Qué hace el código

| Paso | Script | Qué hace | Salida |
|---|---|---|---|
| 1 | `src/datos.py` | Lee el CSV de minutos (7,8 M filas), comprueba la calidad y agrega a velas horarias | `data/processed/btc_1h.parquet`, `resultados/calidad_datos.csv` |
| 2 | `src/features.py` | Calcula las variables (retornos, volatilidad, RSI, MACD, Bollinger, volumen, calendario, HAR) y los objetivos | `data/processed/btc_1h_features.parquet` |
| 3 | `src/eda.py` | Análisis exploratorio: estadísticos, test ADF, autocorrelaciones y figuras | `figuras/fig1_serie.pdf`, `figuras/fig2_eda.pdf`, `resultados/eda_resumen.csv` |
| 4 | `src/experimentos.py` | Modelos de referencia, MLP, LSTM y GRU (estáticos) y primer experimento *walk-forward* | `resultados/*.csv`, `figuras/fig3*.pdf`, `figuras/fig4*.pdf` |
| — | `src/celdas_desde_cero.py` | LSTM y GRU programadas con NumPy y comparadas con PyTorch | salida por consola |

Módulos de apoyo: `src/config.py` (rutas, fechas de corte, semillas) y `src/redes.py`
(definición de MLP/LSTM/GRU y bucle de entrenamiento con parada temprana).

La explicación detallada de cómo funcionan las LSTM y las GRU está en
[`docs/LSTM_GRU_explicado.md`](docs/LSTM_GRU_explicado.md).

## Cómo reproducirlo

1. Descargar `btcusd_1-min_data.csv` de
   [Kaggle: Bitcoin Historical Data](https://www.kaggle.com/datasets/mczielinski/bitcoin-historical-data)
   y guardarlo en `data/raw/` (no se sube al repositorio porque ocupa ~400 MB).
2. Instalar dependencias (probado con Python 3.14 en Windows, CPU):
   ```bash
   pip install -r requirements.txt
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```
3. Ejecutar en orden desde la raíz del repositorio:
   ```bash
   python src/datos.py          # ~10 s
   python src/features.py       # ~5 s
   python src/eda.py            # ~30 s
   python src/experimentos.py   # ~5 min en CPU (--rapido para una prueba de 1 min)
   python src/celdas_desde_cero.py
   ```
4. El artículo LaTeX de la Entrega 3 se añadirá al completar y verificar los experimentos.

Las semillas están fijadas (`config.SEMILLA = 42`). Con PyTorch en CPU los resultados son
reproducibles en la misma máquina; entre máquinas distintas pueden variar en el tercer decimal.

## Diseño experimental (resumen)

- Datos desde el 1 de enero de 2018 (antes hay demasiados minutos sin operaciones).
- **Train**: 2018-01-01 → 2025-05-12 · **Validación**: 12 meses siguientes ·
  **Test**: últimos 6 meses (2026-05-12 → fin), **reservado y sin tocar** hasta la entrega final.
- Embargo de 24 h entre train y validación (el objetivo de volatilidad mira 24 h hacia delante).
- Escaladores ajustados solo con train. Nunca se baraja el orden temporal entre periodos.

## Estructura

```
data/raw/            CSV original (no versionado)
data/processed/      parquet intermedios (no versionados, se regeneran)
src/                 código
figuras/             figuras generadas
resultados/          tablas de resultados (.csv) y log de la ejecución
informe/             artículo LaTeX final (pendiente)
docs/                apuntes (LSTM/GRU)
```

## Estado de revisión para la entrega final

- Corregida la actualización temporal del SGD en walk-forward: solo utiliza etiquetas conocidas antes del mes evaluado.
- Los resultados CSV incluidos corresponden a la Entrega 2 y **no** se han recalculado tras la corrección.
- Pendiente: ejecutar de nuevo los experimentos con el CSV original, implementar y evaluar el test final y documentar sus métricas.
- No ejecutar evaluación final sobre test hasta fijar todas las decisiones de modelado con train/validación.
