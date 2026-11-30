"""
Experimentos finales: predicción de dirección y volatilidad de Bitcoin.

Ejecutar desde la carpeta repositorio:
    python src/experimentos.py --rapido
    python src/experimentos.py --fase validacion
    python src/experimentos.py --fase todo

La opción --rapido es solo una prueba técnica (NO resultados del artículo).
El test se evalúa únicamente con decisiones fijadas tras la validación.
"""
import argparse
import copy
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, SGDClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, matthews_corrcoef,
                             mean_absolute_error, mean_squared_error, r2_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

import config
from features import FEATURES_SECUENCIA, FEATURES_TABULARES, periodos
from redes2 import MLP, RedRecurrente, crear_ventanas, entrenar, predecir

HAR = ["log_rv_d", "log_rv_w", "log_rv_m"]
EMBARGO = config.HORIZONTE_VOL
LOTE = 256


def bootstrap_mcc(y, pred, n=300, bloque=168, semilla=42):
    """IC percentil mediante remuestreo de bloques consecutivos."""
    rng = np.random.default_rng(semilla)
    N = len(y)
    if N < 2:
        return (np.nan, np.nan)
    bloque = min(bloque, N)
    valores = []
    for _ in range(n):
        comienzos = rng.integers(0, N - bloque + 1, size=int(np.ceil(N / bloque)))
        ids = (comienzos[:, None] + np.arange(bloque)).ravel()[:N]
        valores.append(matthews_corrcoef(y[ids], pred[ids]))
    return tuple(np.percentile(valores, [2.5, 97.5]))


def metricas_dir(y, prob):
    pred = (np.asarray(prob) > 0.5).astype(int)
    y = np.asarray(y).astype(int)
    ic = bootstrap_mcc(y, pred)
    return {
        "accuracy": accuracy_score(y, pred),
        "bal_accuracy": balanced_accuracy_score(y, pred),
        "MCC": matthews_corrcoef(y, pred),
        "AUC": roc_auc_score(y, prob) if len(np.unique(y)) == 2 else np.nan,
        "MCC_IC95_inf": ic[0],
        "MCC_IC95_sup": ic[1],
        "pct_predice_sube": 100 * pred.mean(),
    }


def metricas_vol(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return {
        "RMSE_log": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE_log": float(mean_absolute_error(y, pred)),
        "R2": float(r2_score(y, pred)),
        "RMSE_vol_pp": float(100 * np.sqrt(mean_squared_error(np.exp(y), np.exp(pred)))),
    }


def guardar_csv(tabla, nombre):
    tabla.to_csv(config.DIR_RESULTADOS / nombre, index=True)


def limites(f):
    _, inicio_val, inicio_test = periodos(f.index)
    return inicio_val, inicio_test


def datos_entrenamiento(f, inicio_eval):
    """Embargo temporal: etiqueta de volatilidad t usa t+1 ... t+24."""
    tr = (f.index >= pd.Timestamp(config.INICIO_MODELADO, tz="UTC")) & (
        f.index < inicio_eval - pd.Timedelta(hours=EMBARGO))
    if tr.sum() < 500:
        raise ValueError("Entrenamiento insuficiente.")
    return tr


def entrenar_red(nombre, tarea, Xtr, ytr, Xeval, epocas, semilla):
    config.fijar_semillas(semilla)
    if nombre == "MLP":
        modelo = MLP(Xtr.shape[-1])
    else:
        modelo = RedRecurrente(nombre.lower(), Xtr.shape[-1])
    # Validación interna cronológica, también con embargo entre train e interna.
    corte = int(0.85 * len(Xtr))
    fin_train = corte - EMBARGO
    if fin_train <= 0 or len(Xtr) - corte < 10:
        raise ValueError("No hay suficientes observaciones para validación interna.")
    modelo, historial = entrenar(
        modelo, Xtr[:fin_train], ytr[:fin_train],
        Xtr[corte:], ytr[corte:], tarea,
        epocas=epocas, lote=LOTE, verbose=False)
    return modelo, predecir(modelo, Xeval, tarea), historial


def estaticos(f, inicio_eval, fin_eval, etiqueta, rapido=False, semilla=42):
    """Ajusta SOLO con datos previos al periodo y predice el periodo completo."""
    tr = datos_entrenamiento(f, inicio_eval)
    ev = (f.index >= inicio_eval) & (f.index < fin_eval)
    if not ev.any():
        raise ValueError(f"No hay observaciones para {etiqueta}")
    Xtr = f.loc[tr, FEATURES_TABULARES].to_numpy()
    Xev = f.loc[ev, FEATURES_TABULARES].to_numpy()
    esc = StandardScaler().fit(Xtr)
    Ztr = np.clip(esc.transform(Xtr), -10, 10).astype(np.float32)
    Zev = np.clip(esc.transform(Xev), -10, 10).astype(np.float32)
    Sraw = f[FEATURES_SECUENCIA].to_numpy()
    esc_s = StandardScaler().fit(Sraw[tr])
    S = np.clip(esc_s.transform(Sraw), -10, 10).astype(np.float32)
    posiciones = np.arange(len(f))
    L = config.VENTANA_RNN
    itr = posiciones[tr]
    itr = itr[itr >= L - 1]
    iev = posiciones[ev]
    Wtr = crear_ventanas(S, itr, L)
    Wev = crear_ventanas(S, iev, L)
    ydir_tr = f.loc[tr, "y_dir"].to_numpy()
    ydir_ev = f.loc[ev, "y_dir"].to_numpy()
    yvol_tr = f.loc[tr, "y_logvol"].to_numpy()
    yvol_ev = f.loc[ev, "y_logvol"].to_numpy()
    ydir_w = f["y_dir"].to_numpy()[itr]
    yvol_w = f["y_logvol"].to_numpy()[itr]
    epocas = 2 if rapido else 30

    pred_dir = {
        "Siempre sube": np.ones(len(iev)),
        "Persistencia": (f.loc[ev, "ret_1h"].to_numpy() > 0).astype(float),
    }
    logit = LogisticRegression(C=1.0, max_iter=2000).fit(Ztr, ydir_tr)
    pred_dir["Regresion_logistica"] = logit.predict_proba(Zev)[:, 1]
    sgd = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=semilla)
    for _ in range(5):
        sgd.partial_fit(Ztr, ydir_tr, classes=np.array([0., 1.]))
    pred_dir["SGD"] = sgd.predict_proba(Zev)[:, 1]

    modelos = {}
    tiempos = {}
    for nombre in ["MLP", "LSTM", "GRU"]:
        a, b, y = (Ztr, Zev, ydir_tr) if nombre == "MLP" else (Wtr, Wev, ydir_w)
        print(f"  {etiqueta}: {nombre} direccion")
        t0 = time.time()
        modelo, pred, _ = entrenar_red(nombre, "clasificacion", a, y, b, epocas, semilla)
        pred_dir[nombre] = pred
        tiempos["direccion_" + nombre] = time.time() - t0
        modelos["direccion_" + nombre] = modelo

    pred_vol = {
        "Persistencia": f.loc[ev, "log_rv_d"].to_numpy(),
        "Media_semanal": f.loc[ev, "log_rv_w"].to_numpy(),
    }
    har = LinearRegression().fit(f.loc[tr, HAR].to_numpy(), yvol_tr)
    pred_vol["HAR"] = har.predict(f.loc[ev, HAR].to_numpy())
    ridge = Ridge(alpha=1.0).fit(Ztr, yvol_tr)
    pred_vol["Ridge"] = ridge.predict(Zev)
    mu, sd = float(yvol_tr.mean()), float(yvol_tr.std())
    if sd <= 0:
        raise ValueError("Desviacion tipica nula en objetivo de volatilidad.")
    for nombre in ["MLP", "LSTM", "GRU"]:
        a, b, y = (Ztr, Zev, yvol_tr) if nombre == "MLP" else (Wtr, Wev, yvol_w)
        print(f"  {etiqueta}: {nombre} volatilidad")
        t0 = time.time()
        modelo, pred, _ = entrenar_red(
            nombre, "regresion", a, (y - mu) / sd, b, epocas, semilla)
        pred_vol[nombre] = pred * sd + mu
        tiempos["volatilidad_" + nombre] = time.time() - t0
        modelos["volatilidad_" + nombre] = modelo

    rd = pd.DataFrame({k: metricas_dir(ydir_ev, v) for k, v in pred_dir.items()}).T
    rv = pd.DataFrame({k: metricas_vol(yvol_ev, v) for k, v in pred_vol.items()}).T
    referencia = rv.loc["HAR", "RMSE_log"]
    rv["mejora_vs_HAR_pct"] = 100 * (1 - rv["RMSE_log"] / referencia)
    for k, t in tiempos.items():
        tarea, nombre = k.split("_", 1)
        (rd if tarea == "direccion" else rv).loc[nombre, "tiempo_s"] = t
    sufijo = "_PRUEBA" if rapido else ""
    guardar_csv(rd, f"direccion_{etiqueta}{sufijo}.csv")
    guardar_csv(rv, f"volatilidad_{etiqueta}{sufijo}.csv")
    predicciones = pd.DataFrame(index=f.index[ev])
    predicciones.index.name = "fecha"
    predicciones["y_dir"] = ydir_ev
    predicciones["y_logvol"] = yvol_ev
    predicciones["retorno_siguiente"] = f.loc[ev, "y_ret_sig"].to_numpy()
    for nombre, pred in pred_dir.items():
        predicciones["dir_" + nombre] = pred
    for nombre, pred in pred_vol.items():
        predicciones["vol_" + nombre] = pred
    guardar_csv(predicciones, f"predicciones_{etiqueta}{sufijo}.csv")
    print("\nDIRECCION", etiqueta, "\n", rd.round(4).to_string())
    print("\nVOLATILIDAD", etiqueta, "\n", rv.round(4).to_string())

    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(predicciones.index, 100 * np.exp(yvol_ev), label="Real", lw=0.6)
    ax.plot(predicciones.index, 100 * np.exp(pred_vol["HAR"]), label="HAR", lw=0.8)
    ax.plot(predicciones.index, 100 * np.exp(pred_vol["GRU"]), label="GRU", lw=0.8)
    ax.set_ylabel("Volatilidad futura 24h (%)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(config.DIR_FIGURAS / f"volatilidad_{etiqueta}{sufijo}.pdf")
    plt.close(fig)
    return {
        "esc": esc, "S": S, "logit": logit, "sgd": sgd, "har": har,
        "gru": modelos["volatilidad_GRU"], "mu": mu, "sd": sd,
        "predicciones": predicciones, "metricas_dir": rd, "metricas_vol": rv,
    }


def walk_forward(f, artefactos, inicio, fin, etiqueta, rapido=False):
    """Predicción mensual y actualización usando SOLO etiquetas ya conocidas."""
    fechas = [inicio]
    fechas += list(pd.date_range(inicio.normalize() + pd.offsets.MonthBegin(1),
                                 fin, freq="MS", tz="UTC"))
    fechas = sorted(set([d for d in fechas if inicio < d < fin] + [inicio, fin]))
    S, esc, L = artefactos["S"], artefactos["esc"], config.VENTANA_RNN
    pos = np.arange(len(f))
    gru_est = copy.deepcopy(artefactos["gru"])
    gru_inc = copy.deepcopy(artefactos["gru"])
    sgd = copy.deepcopy(artefactos["sgd"])
    optim = torch.optim.Adam(gru_inc.parameters(), lr=3e-4)
    perdida = torch.nn.MSELoss()
    mu, sd = artefactos["mu"], artefactos["sd"]
    ultimo_sgd = inicio - pd.Timedelta(hours=EMBARGO)
    filas = []
    predicciones = []

    for a, b in zip(fechas[:-1], fechas[1:]):
        conocido = a - pd.Timedelta(hours=EMBARGO)
        bloque = (f.index >= a) & (f.index < b)
        if not bloque.any():
            continue
        nuevos = (f.index >= ultimo_sgd) & (f.index < conocido)
        if nuevos.any():
            Zn = np.clip(
    esc.transform(f.loc[nuevos, FEATURES_TABULARES]),
    -10, 10
).astype(np.float32)
            sgd.partial_fit(Zn, f.loc[nuevos, "y_dir"].to_numpy())
            ultimo_sgd = conocido

        # Ventana de tres años; embargo también antes de cada ajuste.
        ventana = (f.index >= conocido - pd.DateOffset(years=3)) & (f.index < conocido)
        Xw = f.loc[ventana, FEATURES_TABULARES].to_numpy()
        Xb = f.loc[bloque, FEATURES_TABULARES].to_numpy()
        esc_w = StandardScaler().fit(Xw)
        lw = LogisticRegression(max_iter=2000).fit(
            esc_w.transform(Xw), f.loc[ventana, "y_dir"].to_numpy())
        hw = LinearRegression().fit(
            f.loc[ventana, HAR], f.loc[ventana, "y_logvol"])
        yd = f.loc[bloque, "y_dir"].to_numpy()
        yv = f.loc[bloque, "y_logvol"].to_numpy()
        Zb = np.clip(esc.transform(Xb), -10, 10)
        Wb = crear_ventanas(S, pos[bloque], L)
        pge = predecir(gru_est, Wb, "regresion") * sd + mu
        pgi = predecir(gru_inc, Wb, "regresion") * sd + mu
        p_he = artefactos["har"].predict(f.loc[bloque, HAR])
        p_hw = hw.predict(f.loc[bloque, HAR])
        fila = {
            "mes": a.strftime("%Y-%m-%d"), "n": int(bloque.sum()),
            "MCC_logit_estatico": matthews_corrcoef(yd, artefactos["logit"].predict(Zb)),
            "MCC_logit_walkforward": matthews_corrcoef(yd, lw.predict(esc_w.transform(Xb))),
            "MCC_sgd_online": matthews_corrcoef(yd, sgd.predict(Zb)),
            "RMSE_HAR_estatico": np.sqrt(mean_squared_error(yv, p_he)),
            "RMSE_HAR_walkforward": np.sqrt(mean_squared_error(yv, p_hw)),
            "RMSE_GRU_estatica": np.sqrt(mean_squared_error(yv, pge)),
            "RMSE_GRU_incremental": np.sqrt(mean_squared_error(yv, pgi)),
        }
        filas.append(fila)
        pb = pd.DataFrame({
            "fecha": f.index[bloque], "y_logvol": yv,
            "HAR_estatico": p_he, "HAR_walkforward": p_hw,
            "GRU_estatica": pge, "GRU_incremental": pgi,
        })
        predicciones.append(pb)

        # Actualizar GRU DESPUÉS de predecir el bloque, con datos ya etiquetados.
        fin_bloque = min(b, f.index[bloque].max() + pd.Timedelta(hours=1))
        corte = fin_bloque - pd.Timedelta(hours=EMBARGO)
        reciente = (f.index >= corte - pd.Timedelta(days=90)) & (f.index < corte)
        ids = pos[reciente]
        ids = ids[ids >= L - 1]
        if len(ids) == 0:
            continue
        Wr = torch.from_numpy(crear_ventanas(S, ids, L))
        yr = torch.from_numpy(
            ((f["y_logvol"].to_numpy()[ids] - mu) / sd).astype(np.float32))
        gru_inc.train()
        for _ in range(1 if rapido else 2):
            orden = torch.randperm(len(Wr))
            for i in range(0, len(Wr), LOTE):
                j = orden[i:i + LOTE]
                optim.zero_grad()
                loss = perdida(gru_inc(Wr[j]), yr[j])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gru_inc.parameters(), 1.0)
                optim.step()

    wf = pd.DataFrame(filas).set_index("mes")
    sufijo = "_PRUEBA" if rapido else ""
    guardar_csv(wf, f"walkforward_{etiqueta}{sufijo}.csv")
    p = pd.concat(predicciones, ignore_index=True)
    p.to_csv(config.DIR_RESULTADOS / f"predicciones_walkforward_{etiqueta}{sufijo}.csv", index=False)
    # Métrica agregada: sobre TODAS las predicciones, no media simple de RMSE mensuales.
    resumen = pd.DataFrame({
        nombre: metricas_vol(p["y_logvol"], p[nombre])
        for nombre in ["HAR_estatico", "HAR_walkforward", "GRU_estatica", "GRU_incremental"]
    }).T
    guardar_csv(resumen, f"walkforward_resumen_{etiqueta}{sufijo}.csv")
    print("\nWALK-FORWARD", etiqueta, "\n", wf.round(4).to_string())
    print("\nRESUMEN WALK-FORWARD", etiqueta, "\n", resumen.round(4).to_string())
    fig, ax = plt.subplots(figsize=(9, 3))
    for nombre in ["HAR_estatico", "HAR_walkforward", "GRU_estatica", "GRU_incremental"]:
        ax.plot(wf.index, wf["RMSE_" + nombre], marker="o", label=nombre)
    ax.set_ylabel("RMSE log-volatilidad")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(config.DIR_FIGURAS / f"walkforward_{etiqueta}{sufijo}.pdf")
    plt.close(fig)
    return wf


def main():
    parser = argparse.ArgumentParser(description="Experimentos Bitcoin")
    parser.add_argument("--rapido", action="store_true", help="Prueba de funcionamiento, NO resultados finales")
    parser.add_argument("--fase", choices=["validacion", "test", "todo"], default="validacion")
    parser.add_argument("--semilla", type=int, default=config.SEMILLA)
    args = parser.parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    config.fijar_semillas(args.semilla)
    config.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    config.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    f = pd.read_parquet(config.PARQUET_FEATURES).sort_index()
    inicio_val, inicio_test = limites(f)
    print(f"Datos: {len(f):,} | Validacion: {inicio_val} a {inicio_test} | Test: {inicio_test} a {f.index.max()}")
    print("AVISO: --rapido es una prueba; sus resultados NO son para el informe.")
    if args.fase in ("validacion", "todo"):
        art = estaticos(f, inicio_val, inicio_test, "validacion", args.rapido, args.semilla)
        walk_forward(f, art, inicio_val, inicio_test, "validacion", args.rapido)
    if args.fase in ("test", "todo"):
        # Tras fijar los hiperparámetros con validación, reajustamos con train+validación.
        # El test no interviene en la selección ni en el escalado.
        art = estaticos(f, inicio_test, f.index.max() + pd.Timedelta(hours=1),
                        "test", args.rapido, args.semilla)
        walk_forward(f, art, inicio_test, f.index.max() + pd.Timedelta(hours=1),
                     "test", args.rapido)
    manifiesto = {
        "fase": args.fase, "rapido": args.rapido, "semilla": args.semilla,
        "inicio_validacion": str(inicio_val), "inicio_test": str(inicio_test),
        "fin_datos": str(f.index.max()), "horizonte_vol_h": EMBARGO,
        "ventana_rnn_h": config.VENTANA_RNN,
        "nota": "Los resultados PRUEBA no deben incluirse como resultados finales.",
    }
    sufijo = "_PRUEBA" if args.rapido else ""
    with open(config.DIR_RESULTADOS / f"config_ejecucion_{args.fase}{sufijo}.json",
              "w", encoding="utf-8") as salida:
        json.dump(manifiesto, salida, indent=2, ensure_ascii=False)
    print("\nTerminado. Resultados guardados en resultados/ y figuras/.")


if __name__ == "__main__":
    main()
