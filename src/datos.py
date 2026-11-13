"""
Paso 1: carga del CSV de minutos, limpieza y agregación a velas horarias.

Uso:
    python src/datos.py

Genera data/processed/btc_1h.parquet y resultados/calidad_datos.csv.
"""
import numpy as np
import pandas as pd

import config


def cargar_minutos(ruta=config.CSV_MINUTOS) -> pd.DataFrame:
    """Lee el CSV de Kaggle (una fila por minuto) con tipos ligeros."""
    tipos = {"Timestamp": "int64", "Open": "float64", "High": "float64",
             "Low": "float64", "Close": "float64", "Volume": "float64"}
    df = pd.read_csv(ruta, dtype=tipos)
    # El Timestamp es UNIX en segundos (UTC).
    df["fecha"] = pd.to_datetime(df["Timestamp"], unit="s", utc=True)
    df = df.drop(columns="Timestamp").set_index("fecha").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def informe_calidad(df_min: pd.DataFrame) -> pd.DataFrame:
    """Huecos y minutos sin volumen por año (para el EDA)."""
    anio = df_min.index.year
    filas = df_min.groupby(anio).size()
    sin_vol = (df_min["Volume"] == 0).groupby(anio).mean()
    # minutos que deberían existir en ese año (el primer y el último año están incompletos)
    esperados = df_min.groupby(anio).apply(
        lambda g: int((g.index.max() - g.index.min()).total_seconds() // 60) + 1)
    out = pd.DataFrame({
        "minutos_presentes": filas,
        "minutos_esperados": esperados,
        "pct_huecos": 100 * (1 - filas / esperados),
        "pct_minutos_volumen_cero": 100 * sin_vol,
    })
    out.index.name = "anio"
    return out.round(3)


def agregar_horas(df_min: pd.DataFrame) -> pd.DataFrame:
    """Agrega a velas de 1 hora (OHLCV). La vela de las 10:00 cubre [10:00, 11:00)."""
    h = df_min.resample("1h", label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    n_min = df_min["Close"].resample("1h", label="left", closed="left").count()
    h["minutos_con_dato"] = n_min
    # Horas completamente vacías: se rellena el precio con el último cierre conocido
    # (no se inventa movimiento) y volumen 0. Se marcan para poder filtrarlas.
    h["hora_vacia"] = n_min == 0
    h["Close"] = h["Close"].ffill()
    for c in ["Open", "High", "Low"]:
        h[c] = h[c].fillna(h["Close"])
    h["Volume"] = h["Volume"].fillna(0.0)
    return h


def comprobar_coherencia(h: pd.DataFrame) -> dict:
    """Comprobaciones básicas de calidad sobre las velas horarias."""
    return {
        "horas": len(h),
        "horas_vacias": int(h["hora_vacia"].sum()),
        "high<low": int((h["High"] < h["Low"]).sum()),
        "precios<=0": int((h[["Open", "High", "Low", "Close"]] <= 0).sum().sum()),
        "max_ret_abs_1h": float(np.abs(np.log(h["Close"]).diff()).max()),
    }


if __name__ == "__main__":
    print("Leyendo CSV de minutos (tarda ~1 min)...")
    df_min = cargar_minutos()
    print(f"Filas: {len(df_min):,}  desde {df_min.index.min()} hasta {df_min.index.max()}")

    calidad = informe_calidad(df_min)
    config.DIR_RESULTADOS.mkdir(exist_ok=True)
    calidad.to_csv(config.DIR_RESULTADOS / "calidad_datos.csv")
    print(calidad)

    h = agregar_horas(df_min)
    print(comprobar_coherencia(h))
    config.PARQUET_HORAS.parent.mkdir(parents=True, exist_ok=True)
    h.to_parquet(config.PARQUET_HORAS)
    print(f"Guardado {config.PARQUET_HORAS} ({len(h):,} velas horarias)")
