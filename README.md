# Predicción de la dirección y la volatilidad de Bitcoin con LSTM/GRU y reentrenamiento incremental

Proyecto final de **Aprendizaje Automático** (Grado en Ingeniería Matemática, UFV, curso 2026–2027).
Autores: Fernando San Prudencio Villanueva y Pedro González Santiago.

El artículo final está en [`informe/entrega_3_AU.pdf`](informe/entrega_3_AU.pdf).

## Qué hace el código

| Paso | Script | Qué hace | Salida |
|---|---|---|---|
| 1 | `src/datos.py` | Lee el CSV de minutos (7,8 M filas), comprueba la calidad y agrega a velas horarias | `data/processed/btc_1h.parquet`, `resultados/calidad_datos.csv` |
| 2 | `src/features.py` | Calcula las variables (retornos, volatilidad, RSI, MACD, Bollinger, volumen, calendario, HAR) y los objetivos | `data/processed/btc_1h_features.parquet` |
| 3 | `src/eda.py` | Análisis exploratorio: estadísticos, test ADF, autocorrelaciones y figuras | `figuras/fig1_serie.pdf`, `figuras/fig2_eda.pdf`, `figuras/figA_calidad.pdf`, `resultados/eda_resumen.csv` |
| 4 | `src/experimentos_final.py` | Experimentos finales: modelos de referencia, regresiones, MLP, LSTM y GRU (estáticos) y comparación *walk-forward* mensual con actualizaciones incrementales, en validación y en test | `resultados/*_validacion.csv`, `resultados/*_test.csv`, `resultados/config_ejecucion_*.json`, `figuras/volatilidad_*.pdf`, `figuras/walkforward_*.pdf` |
| — | `src/celdas_desde_cero.py` | LSTM y GRU programadas con NumPy y comparadas con PyTorch | salida por consola |

Módulos de apoyo:

- `src/config.py`: rutas, fechas de corte y semillas.
- `src/redes2.py`: definición de MLP/LSTM/GRU y bucle de entrenamiento con parada temprana
  (versión revisada, utilizada en los experimentos finales).
- `src/redes.py`: versión original de las redes (Entrega 2).

`src/experimentos.py` es el script de experimentos de la Entrega 2 (validación y primer *walk-forward*).
Se conserva como referencia, pero **no** genera los resultados del artículo final y escribe en los mismos
ficheros `direccion_validacion.csv`, `volatilidad_validacion.csv` y `walkforward_validacion.csv`:
si se ejecuta, sobrescribe esos resultados finales.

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
   python src/datos.py
   python src/features.py
   python src/eda.py
   python src/experimentos_final.py --fase validacion
   python src/experimentos_final.py --fase test
   python src/celdas_desde_cero.py
   ```
   `--fase todo` ejecuta validación y test seguidos. La opción `--rapido` es solo una prueba técnica de
   funcionamiento: sus salidas llevan el sufijo `_PRUEBA` y no son resultados del artículo.

Las semillas están fijadas (`config.SEMILLA = 42`). Con PyTorch en CPU los resultados son
reproducibles en la misma máquina; entre máquinas distintas pueden variar en el tercer decimal.
Las fechas de corte se calculan a partir del final del CSV, por lo que para obtener exactamente las
cifras del artículo hay que usar la misma versión del dataset (actualizada al 28/11/2026). Los cortes
utilizados quedan registrados en `resultados/config_ejecucion_validacion.json` y
`resultados/config_ejecucion_test.json`.

## Diseño experimental (resumen)

- Datos desde el 1 de enero de 2018 (antes hay demasiados minutos sin operaciones).
- **Train**: 2018-01-01 → 2025-05-28 · **Validación**: 2025-05-28 → 2026-05-28 (12 meses) ·
  **Test**: 2026-05-28 → 2026-11-28 (últimos 6 meses).
- Embargo de 24 h antes de cada periodo evaluado (el objetivo de volatilidad mira 24 h hacia delante).
- Escaladores ajustados solo con los datos de entrenamiento. Nunca se baraja el orden temporal entre periodos.
- Los hiperparámetros se fijan con validación; para el test los modelos se reajustan con train + validación
  y el test no interviene en ninguna decisión.
- *Walk-forward* mensual: regresión logística y HAR reajustados con una ventana móvil de 3 años, SGD
  actualizado online y GRU ajustada 2 épocas sobre los últimos 90 días, siempre con etiquetas ya disponibles.

## Resultados principales (test)

- **Dirección**: la mejor exactitud es la de la regresión logística (51,73 %, MCC 0,0364); la señal
  predictiva es débil para todos los modelos.
- **Volatilidad**: la MLP obtiene el menor error (RMSE logarítmico 0,3587), un 26,32 % menos que HAR;
  LSTM y GRU también mejoran claramente a HAR.
- **Aprendizaje incremental**: el reajuste mensual apenas mejora HAR y empeora la GRU.

Las tablas completas están en `resultados/` y su análisis en el artículo.

## Versiones del dataset

- Las figuras correspondientes a la Entrega 2 (`figA_calidad.pdf`, `fig1_serie.pdf`, `fig2_eda.pdf`,
  `fig3_vol_validacion.pdf` y `fig4_walkforward.pdf`) se generaron con el dataset descargado el 13/11/2026.
- El resto de figuras (`volatilidad_*` y `walkforward_*`) y los resultados del informe final
  se generaron con el dataset actualizado al 28/11/2026.
- Esta diferencia es completamente indiferente para el análisis y las conclusiones del proyecto.

## Estructura

```
data/raw/            CSV original (no versionado)
data/processed/      parquet intermedios (no versionados, se regeneran)
src/                 código
figuras/             figuras generadas
resultados/          tablas de resultados (.csv), configuración de las ejecuciones (.json) y log
informe/             artículo final (entrega_3_AU.pdf) e informe de la Entrega 2 (entrega2.tex / .pdf)
docs/                apuntes (LSTM/GRU)
```
