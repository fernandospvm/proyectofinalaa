"""
Configuración común del proyecto (rutas, fechas de corte y semillas).

Todo lo que se puede "tocar" está aquí para que los experimentos sean
reproducibles y no haya números mágicos repartidos por el código.
"""
from pathlib import Path
import random

import numpy as np

# --- Rutas -----------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[1]
CSV_MINUTOS = RAIZ / "data" / "raw" / "btcusd_1-min_data.csv"
PARQUET_HORAS = RAIZ / "data" / "processed" / "btc_1h.parquet"
PARQUET_FEATURES = RAIZ / "data" / "processed" / "btc_1h_features.parquet"
DIR_FIGURAS = RAIZ / "figuras"
DIR_RESULTADOS = RAIZ / "resultados"

# --- Periodos ----------------------------------------------------------------
# Antes de 2018 hay muchos minutos sin operaciones y el volumen es muy bajo
# (ver EDA), así que el modelado empieza en 2018.
INICIO_MODELADO = "2018-01-01"
# El test final (últimos 6 meses) NO se toca hasta la entrega final.
MESES_TEST = 6
# Validación: los 12 meses anteriores al test.
MESES_VALIDACION = 12

# --- Objetivos -----------------------------------------------------------------
HORIZONTE_VOL = 24      # horas hacia delante para la volatilidad realizada
VENTANA_RNN = 48        # nº de horas que "ve" la LSTM/GRU en cada ejemplo

SEMILLA = 42


def fijar_semillas(semilla: int = SEMILLA) -> None:
    """Fija las semillas de Python, NumPy y PyTorch (si está instalado)."""
    random.seed(semilla)
    np.random.seed(semilla)
    try:
        import torch
        torch.manual_seed(semilla)
    except ImportError:
        pass
