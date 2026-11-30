"""
Paso 4: primeros experimentos (Entrega 2).

  A) Modelos ESTÁTICOS: se entrenan una vez con train (2018 -> val) y se
     evalúan en el periodo de validación (12 meses). El test final
     (últimos 6 meses) no se usa todavía.
  B) Primer experimento WALK-FORWARD: el periodo de validación se parte en
     12 meses; antes de predecir cada mes, el modelo se actualiza con los
     datos disponibles hasta ese momento.

Uso:
    python src/experimentos.py            # todo (~10-15 min en CPU)
    python src/experimentos.py --rapido   # menos épocas, para probar
"""
import argparse
import copy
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from features import FEATURES_SECUENCIA, FEATURES_TABULARES, periodos
from redes2 import MLP, RedRecurrente, crear_ventanas, entrenar, predecir

HAR = ["log_rv_d", "log_rv_w", "log_rv_m"]
EMBARGO = config.HORIZONTE_VOL  # horas que se quitan al final de train (el objetivo mira 24h adelante)


# ----------------------------------------------------------------------------
# Métricas
# ----------------------------------------------------------------------------
def bootstrap_mcc(y, pred, n=500, bloque=24 * 7, semilla=0):
    """IC 95 % del MCC con bootstrap por bloques (respeta la dependencia temporal)."""
    rng = np.random.default_rng(semilla)
    N = len(y)
    if N < 2:
        return [float("nan"), float("nan")]
    bloque = min(bloque, N)
    n_bloques = int(np.ceil(N / bloque))
    vals = []
    for _ in range(n):
        inicios = rng.integers(0, N - bloque, n_bloques)
        idx = (inicios[:, None] + np.arange(bloque)).ravel()[:N]
        vals.append(matthews_corrcoef(y[idx], pred[idx]))
    return np.percentile(vals, [2.5, 97.5])


def metricas_dir(y, prob, umbral=0.5, ic=True):
    pred = (prob > umbral).astype(int)
    m = {"accuracy": accuracy_score(y, pred),
         "bal_accuracy": balanced_accuracy_score(y, pred),
         "MCC": matthews_corrcoef(y, pred),
         "AUC": roc_auc_score(y, prob) if len(np.unique(prob)) > 1 else 0.5,
         "%_predice_sube": 100 * pred.mean()}
    if ic:
        lo, hi = bootstrap_mcc(y.astype(int), pred)
        m["MCC_IC95"] = f"[{lo:.3f}, {hi:.3f}]"
    return m


def metricas_vol(y_log, pred_log):
    return {"RMSE_log": np.sqrt(mean_squared_error(y_log, pred_log)),
            "MAE_log": mean_absolute_error(y_log, pred_log),
            "R2": r2_score(y_log, pred_log),
            # RMSE en la escala original de volatilidad (puntos porcentuales)
            "RMSE_vol_pp": 100 * np.sqrt(mean_squared_error(np.exp(y_log), np.exp(pred_log)))}


# ----------------------------------------------------------------------------
# A) Experimentos estáticos
# ----------------------------------------------------------------------------
def preparar(f):
    ini, ini_val, ini_test = periodos(f.index)
    tr = (f.index >= ini) & (f.index < ini_val - pd.Timedelta(hours=EMBARGO))
    va = (f.index >= ini_val) & (f.index < ini_test)
    return tr, va, ini_val, ini_test


def estaticos(f, rapido=False):
    tr, va, *_ = preparar(f)
    Xtr, Xva = f.loc[tr, FEATURES_TABULARES].values, f.loc[va, FEATURES_TABULARES].values
    ydir_tr, ydir_va = f.loc[tr, "y_dir"].values, f.loc[va, "y_dir"].values
    yv_tr, yv_va = f.loc[tr, "y_logvol"].values, f.loc[va, "y_logvol"].values

    esc = StandardScaler().fit(Xtr)                     # SOLO con train
    Ztr = np.clip(esc.transform(Xtr), -10, 10).astype(np.float32)
    Zva = np.clip(esc.transform(Xva), -10, 10).astype(np.float32)

    # Ventanas para las redes recurrentes (se escalan también solo con train)
    S = f[FEATURES_SECUENCIA].values
    esc_s = StandardScaler().fit(S[tr])
    S = np.clip(esc_s.transform(S), -10, 10).astype(np.float32)
    pos = np.arange(len(f))
    L = config.VENTANA_RNN
    i_tr = pos[tr][pos[tr] >= L - 1]
    i_va = pos[va]
    Wtr, Wva = crear_ventanas(S, i_tr, L), crear_ventanas(S, i_va, L)
    ydir_tr_w, yv_tr_w = f["y_dir"].values[i_tr], f["y_logvol"].values[i_tr]

    # Validación interna para parada temprana: el 15 % final de train
    def corte(n):
        return int(n * 0.85)

    epocas = 3 if rapido else 30
    res_dir, res_vol, preds = {}, {}, {}

    # ------------------------- DIRECCIÓN -------------------------
    print("\n=== Dirección (clasificación) ===")
    res_dir["Clase mayoritaria (siempre sube)"] = metricas_dir(ydir_va, np.ones_like(ydir_va))
    persist = (f.loc[va, "ret_1h"].values > 0).astype(float)
    res_dir["Persistencia (signo última hora)"] = metricas_dir(ydir_va, persist)

    logit = LogisticRegression(C=1.0, max_iter=2000).fit(Ztr, ydir_tr)
    res_dir["Regresión logística"] = metricas_dir(ydir_va, logit.predict_proba(Zva)[:, 1])

    sgd = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=config.SEMILLA)
    for _ in range(5):                       # 5 pasadas por train con partial_fit
        sgd.partial_fit(Ztr, ydir_tr, classes=[0.0, 1.0])
    res_dir["SGD (logística online, estático)"] = metricas_dir(ydir_va, sgd.predict_proba(Zva)[:, 1])

    for nombre, construir, Xa, Xb, ya in [
        ("MLP", lambda: MLP(Ztr.shape[1]), Ztr, Zva, ydir_tr),
        ("LSTM", lambda: RedRecurrente("lstm", S.shape[1]), Wtr, Wva, ydir_tr_w),
        ("GRU", lambda: RedRecurrente("gru", S.shape[1]), Wtr, Wva, ydir_tr_w),
    ]:
        config.fijar_semillas()
        print(f"-- {nombre} (dirección)")
        t0 = time.time()
        c = corte(len(Xa))
        m, _ = entrenar(construir(), Xa[:c], ya[:c], Xa[c:], ya[c:], "clasificacion", epocas=epocas)
        res_dir[nombre] = metricas_dir(ydir_va, predecir(m, Xb, "clasificacion"))
        res_dir[nombre]["tiempo_s"] = time.time() - t0

    # ------------------------- VOLATILIDAD -------------------------
    print("\n=== Volatilidad 24h (regresión sobre log-volatilidad) ===")
    res_vol["Persistencia (vol. últimas 24h)"] = metricas_vol(yv_va, f.loc[va, "log_rv_d"].values)
    res_vol["Media semanal"] = metricas_vol(yv_va, f.loc[va, "log_rv_w"].values)
    har = LinearRegression().fit(f.loc[tr, HAR].values, yv_tr)
    preds["HAR"] = har.predict(f.loc[va, HAR].values)
    res_vol["HAR (Corsi)"] = metricas_vol(yv_va, preds["HAR"])
    ridge = Ridge(alpha=1.0).fit(Ztr, yv_tr)
    res_vol["Regresión lineal (Ridge, todas las variables)"] = metricas_vol(yv_va, ridge.predict(Zva))

    # Las redes aprenden el objetivo estandarizado y luego se deshace el cambio
    mu, sd = yv_tr.mean(), yv_tr.std()
    modelos_vol = {}
    for nombre, construir, Xa, Xb, ya in [
        ("MLP", lambda: MLP(Ztr.shape[1]), Ztr, Zva, yv_tr),
        ("LSTM", lambda: RedRecurrente("lstm", S.shape[1]), Wtr, Wva, yv_tr_w),
        ("GRU", lambda: RedRecurrente("gru", S.shape[1]), Wtr, Wva, yv_tr_w),
    ]:
        config.fijar_semillas()
        print(f"-- {nombre} (volatilidad)")
        t0 = time.time()
        yz = (ya - mu) / sd
        c = corte(len(Xa))
        m, hist = entrenar(construir(), Xa[:c], yz[:c], Xa[c:], yz[c:], "regresion", epocas=epocas)
        preds[nombre] = predecir(m, Xb, "regresion") * sd + mu
        res_vol[nombre] = metricas_vol(yv_va, preds[nombre])
        res_vol[nombre]["tiempo_s"] = time.time() - t0
        modelos_vol[nombre] = m

    ref = res_vol["HAR (Corsi)"]["RMSE_log"]
    for k in res_vol:
        res_vol[k]["mejora_vs_HAR_%"] = 100 * (1 - res_vol[k]["RMSE_log"] / ref)

    d = pd.DataFrame(res_dir).T
    v = pd.DataFrame(res_vol).T
    d.to_csv(config.DIR_RESULTADOS / "direccion_validacion.csv")
    v.to_csv(config.DIR_RESULTADOS / "volatilidad_validacion.csv")
    print(d.round(4).to_string())
    print(v.round(4).to_string())

    # Figura: volatilidad real vs predicha (GRU y HAR) en validación
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    idx = f.index[va]
    ax.plot(idx, 100 * np.exp(yv_va), color="#999999", lw=0.6, label="Real")
    ax.plot(idx, 100 * np.exp(preds["HAR"]), color="#d9822b", lw=0.8, label="HAR")
    ax.plot(idx, 100 * np.exp(preds["GRU"]), color="#1f5f99", lw=0.8, label="GRU")
    ax.set_ylabel("Vol. 24h siguiente (%)")
    ax.legend(ncol=3, fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.DIR_FIGURAS / "fig3_vol_validacion.pdf")
    plt.close(fig)

    return {"esc": esc, "esc_s": esc_s, "S": S, "modelo_gru_vol": modelos_vol["GRU"],
            "mu": mu, "sd": sd, "logit": logit, "sgd": sgd, "har": har}


# ----------------------------------------------------------------------------
# B) Primer experimento walk-forward (estático vs. incremental)
# ----------------------------------------------------------------------------
def walk_forward(f, art, rapido=False, anios_ventana=3):
    tr, va, ini_val, ini_test = preparar(f)
    meses = pd.date_range(ini_val, ini_test, freq="MS", tz="UTC")
    meses = [ini_val] + [m for m in meses if ini_val < m < ini_test] + [ini_test]
    esc, S, L = art["esc"], art["S"], config.VENTANA_RNN
    pos = np.arange(len(f))
    sgd = copy.deepcopy(art["sgd"])   # copia: el SGD estático de A no se modifica
    mu, sd = art["mu"], art["sd"]
    filas = []
    ultimo_sgd = ini_val
    for a, b in zip(meses[:-1], meses[1:]):
        # Actualizar solo con etiquetas ya observables al inicio del mes.
        # Se excluyen las 24 horas previas por el objetivo futuro de volatilidad.
        limite_conocido = a - pd.Timedelta(hours=EMBARGO)
        nuevos = (f.index >= ultimo_sgd) & (f.index < limite_conocido)
        if nuevos.any():
            X_nuevos = np.clip(esc.transform(f.loc[nuevos, FEATURES_TABULARES].values), -10, 10).astype(np.float32)
            sgd.partial_fit(X_nuevos, f.loc[nuevos, "y_dir"].values)
            ultimo_sgd = limite_conocido
        bloque = (f.index >= a) & (f.index < b)
        # Datos "conocidos" antes de empezar el mes (con embargo de 24 h)
        hasta = a - pd.Timedelta(hours=EMBARGO)
        ventana = (f.index >= hasta - pd.DateOffset(years=anios_ventana)) & (f.index < hasta)
        X_b = np.clip(esc.transform(f.loc[bloque, FEATURES_TABULARES].values), -10, 10).astype(np.float32)
        yd_b, yv_b = f.loc[bloque, "y_dir"].values, f.loc[bloque, "y_logvol"].values
        fila = {"mes": a.strftime("%Y-%m"), "n": int(bloque.sum())}

        # Dirección: logística estática vs. reentrenada con los últimos 3 años
        fila["MCC_logit_estatico"] = matthews_corrcoef(yd_b, art["logit"].predict(X_b))
        lw = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        lw.fit(f.loc[ventana, FEATURES_TABULARES].values, f.loc[ventana, "y_dir"].values)
        fila["MCC_logit_walkforward"] = matthews_corrcoef(
            yd_b, lw.predict(f.loc[bloque, FEATURES_TABULARES].values))
        # SGD online: solo se ha actualizado con meses anteriores ya observables
        fila["MCC_sgd_online"] = matthews_corrcoef(yd_b, sgd.predict(X_b))

        # Volatilidad: HAR estático vs. HAR reentrenado
        fila["RMSE_HAR_estatico"] = np.sqrt(mean_squared_error(
            yv_b, art["har"].predict(f.loc[bloque, HAR].values)))
        hw = LinearRegression().fit(f.loc[ventana, HAR].values, f.loc[ventana, "y_logvol"].values)
        fila["RMSE_HAR_walkforward"] = np.sqrt(mean_squared_error(
            yv_b, hw.predict(f.loc[bloque, HAR].values)))

        filas.append((fila, bloque, yv_b))

    # GRU de volatilidad: una copia congelada (estática) y otra que se ajusta
    # mes a mes (aprendizaje incremental por ajuste fino)
    gru_est = copy.deepcopy(art["modelo_gru_vol"])
    gru_inc = copy.deepcopy(art["modelo_gru_vol"])
    opt = torch.optim.Adam(gru_inc.parameters(), lr=3e-4)
    perdida = torch.nn.MSELoss()
    salida = []
    for fila, bloque, yv_b in filas:
        Wb = crear_ventanas(S, pos[bloque], L)
        fila["RMSE_GRU_estatica"] = np.sqrt(mean_squared_error(
            yv_b, predecir(gru_est, Wb, "regresion") * sd + mu))
        fila["RMSE_GRU_incremental"] = np.sqrt(mean_squared_error(
            yv_b, predecir(gru_inc, Wb, "regresion") * sd + mu))
        # Tras el mes: ajuste fino con los ÚLTIMOS 90 días (incluye el mes recién
        # terminado, salvo las 24 h finales cuyo objetivo aún no se conoce)
        fin_mes = f.index[bloque].max() + pd.Timedelta(hours=1)
        reciente = (f.index >= fin_mes - pd.Timedelta(days=90)) & \
                   (f.index < fin_mes - pd.Timedelta(hours=EMBARGO))
        Wr = torch.from_numpy(crear_ventanas(S, pos[reciente], L))
        yr = torch.from_numpy(((f.loc[reciente, "y_logvol"].values - mu) / sd).astype(np.float32))
        gru_inc.train()
        for _ in range(1 if rapido else 2):
            orden = torch.randperm(len(Wr))
            for i in range(0, len(Wr), 256):
                j = orden[i:i + 256]
                opt.zero_grad()
                perdida(gru_inc(Wr[j]), yr[j]).backward()
                opt.step()
        salida.append(fila)

    wf = pd.DataFrame(salida).set_index("mes")
    wf.loc["MEDIA"] = wf.mean(numeric_only=True)
    wf.to_csv(config.DIR_RESULTADOS / "walkforward_validacion.csv")
    print("\n=== Walk-forward mensual en validación ===")
    print(wf.round(4).to_string())

    # Figura: RMSE mensual estático vs incremental
    w = wf.drop(index="MEDIA")
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.4))
    x = np.arange(len(w))
    ax[0].plot(x, w["RMSE_HAR_estatico"], "o-", ms=3, color="#d9822b", label="HAR estático")
    ax[0].plot(x, w["RMSE_HAR_walkforward"], "s--", ms=3, color="#d9822b", alpha=0.6, label="HAR walk-forward")
    ax[0].plot(x, w["RMSE_GRU_estatica"], "o-", ms=3, color="#1f5f99", label="GRU estática")
    ax[0].plot(x, w["RMSE_GRU_incremental"], "s--", ms=3, color="#1f5f99", alpha=0.6, label="GRU incremental")
    ax[0].set_title("(a) Volatilidad: RMSE (log) por mes", fontsize=8)
    ax[0].legend(fontsize=6, frameon=False)
    ax[1].plot(x, w["MCC_logit_estatico"], "o-", ms=3, color="#1f5f99", label="Logística estática")
    ax[1].plot(x, w["MCC_logit_walkforward"], "s--", ms=3, color="#1f5f99", alpha=0.6, label="Logística walk-forward")
    ax[1].plot(x, w["MCC_sgd_online"], "^:", ms=3, color="#d9822b", label="SGD online")
    ax[1].axhline(0, color="#888888", lw=0.7)
    ax[1].set_title("(b) Dirección: MCC por mes", fontsize=8)
    ax[1].legend(fontsize=6, frameon=False)
    for a_ in ax:
        a_.set_xticks(x[::2])
        a_.set_xticklabels(w.index[::2], rotation=45, fontsize=6)
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.DIR_FIGURAS / "fig4_walkforward.pdf")
    plt.close(fig)
    return wf


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rapido", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(8)
    config.fijar_semillas()
    config.DIR_RESULTADOS.mkdir(exist_ok=True)
    config.DIR_FIGURAS.mkdir(exist_ok=True)
    f = pd.read_parquet(config.PARQUET_FEATURES)
    art = estaticos(f, rapido=args.rapido)
    walk_forward(f, art, rapido=args.rapido)
