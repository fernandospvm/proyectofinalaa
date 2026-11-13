"""
Paso 3: análisis exploratorio (EDA). Genera las figuras del informe y
resultados/eda_resumen.csv con los estadísticos que se citan en el texto.

Uso:
    python src/eda.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf, adfuller

import config
from features import periodos

plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
AZUL, NARANJA, GRIS = "#1f5f99", "#d9822b", "#888888"


def main():
    h = pd.read_parquet(config.PARQUET_HORAS)
    f = pd.read_parquet(config.PARQUET_FEATURES)
    calidad = pd.read_csv(config.DIR_RESULTADOS / "calidad_datos.csv", index_col=0)
    ini, ini_val, ini_test = periodos(f.index)
    r = f["ret_1h"]
    config.DIR_FIGURAS.mkdir(exist_ok=True)

    resumen = {}
    # ---------- Estadísticos de los retornos horarios (desde 2018) ----------
    resumen["n_horas_modelado"] = len(f)
    resumen["media_ret_pct"] = 100 * r.mean()
    resumen["std_ret_pct"] = 100 * r.std()
    resumen["asimetria"] = stats.skew(r)
    resumen["curtosis_exceso"] = stats.kurtosis(r)
    resumen["jarque_bera_p"] = stats.jarque_bera(r).pvalue
    resumen["pct_horas_sube"] = 100 * f["y_dir"].mean()
    # Estacionariedad: test ADF sobre log-precio y sobre retornos
    logp = np.log(h.loc[h.index >= ini, "Close"])
    resumen["adf_p_logprecio"] = adfuller(logp.values[::4], autolag="AIC", result_object=False)[1]
    resumen["adf_p_retornos"] = adfuller(r.values[::4], autolag="AIC", result_object=False)[1]
    # Autocorrelaciones: retornos vs retornos absolutos
    acf_r = acf(r, nlags=72, fft=True)
    acf_abs = acf(r.abs(), nlags=72, fft=True)
    resumen["acf1_ret"] = acf_r[1]
    resumen["acf1_absret"] = acf_abs[1]
    resumen["acf24_absret"] = acf_abs[24]
    resumen["banda_95"] = 1.96 / np.sqrt(len(r))
    # Correlación entre volatilidad pasada y futura (persistencia)
    resumen["corr_logvol_pasada_futura"] = f[["log_rv_d", "y_logvol"]].corr().iloc[0, 1]
    # Valores atípicos: horas con |r| > 5 desviaciones típicas
    resumen["horas_|r|>5sd"] = int((r.abs() > 5 * r.std()).sum())
    resumen["max_ret_abs_pct"] = 100 * r.abs().max()
    resumen["fecha_max_ret_abs"] = str(r.abs().idxmax())
    pd.Series(resumen).to_csv(config.DIR_RESULTADOS / "eda_resumen.csv", header=["valor"])
    print(pd.Series(resumen))

    # ---------- Figura 1: precio, retornos y volatilidad ----------
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 5.6), sharex=True)
    ax[0].plot(h.index, h["Close"], color=AZUL, lw=0.6)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("Precio (USD, log)")
    ax[0].axvline(ini, color=GRIS, ls=":", lw=1)
    ax[0].text(ini, ax[0].get_ylim()[1] * 0.4, " inicio modelado", color=GRIS, fontsize=7)
    hh = f.index
    ax[1].plot(hh, 100 * r, color=AZUL, lw=0.3)
    ax[1].set_ylabel("Retorno 1h (%)")
    ax[2].plot(hh, 100 * f["rv_pasada_24h"], color=NARANJA, lw=0.5)
    ax[2].set_ylabel("Vol. realizada 24h (%)")
    for a in ax[1:]:
        a.axvspan(ini_val, ini_test, color="#cfe3f5", alpha=0.6, lw=0)
        a.axvspan(ini_test, hh.max(), color="#f6d6d6", alpha=0.6, lw=0)
    ax[2].text(ini_val, ax[2].get_ylim()[1] * 0.85, " val.", fontsize=7)
    ax[2].text(ini_test, ax[2].get_ylim()[1] * 0.85, " test", fontsize=7)
    fig.tight_layout()
    fig.savefig(config.DIR_FIGURAS / "fig1_serie.pdf")
    plt.close(fig)

    # ---------- Figura 2: distribución, ACF y estacionalidad ----------
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4))
    z = (r - r.mean()) / r.std()
    ax[0].hist(z.clip(-8, 8), bins=160, density=True, color=AZUL, alpha=0.8)
    xs = np.linspace(-8, 8, 400)
    ax[0].plot(xs, stats.norm.pdf(xs), color=NARANJA, lw=1.2, label="Normal")
    ax[0].set_yscale("log")
    ax[0].set_ylim(1e-5, 1)
    ax[0].set_title("(a) Retornos 1h estandarizados", fontsize=8)
    ax[0].legend(fontsize=7, frameon=False)

    lags = np.arange(1, 73)
    ax[1].bar(lags - 0.2, acf_r[1:], width=0.4, color=AZUL, label="$r_t$")
    ax[1].bar(lags + 0.2, acf_abs[1:], width=0.4, color=NARANJA, label="$|r_t|$")
    ax[1].axhline(resumen["banda_95"], color=GRIS, ls="--", lw=0.7)
    ax[1].axhline(-resumen["banda_95"], color=GRIS, ls="--", lw=0.7)
    ax[1].set_xlabel("retardo (horas)")
    ax[1].set_title("(b) Autocorrelación", fontsize=8)
    ax[1].legend(fontsize=7, frameon=False)

    por_hora = r.abs().groupby(f.index.hour).mean() * 100
    ax[2].bar(por_hora.index, por_hora.values, color=AZUL)
    ax[2].set_xlabel("hora (UTC)")
    ax[2].set_title("(c) $|r|$ medio por hora (%)", fontsize=8)
    fig.tight_layout()
    fig.savefig(config.DIR_FIGURAS / "fig2_eda.pdf")
    plt.close(fig)

    # ---------- Figura A: calidad de datos por año (anexo / presentación) ----------
    fig, a = plt.subplots(figsize=(4.5, 2.2))
    a.bar(calidad.index, calidad["pct_minutos_volumen_cero"], color=AZUL)
    a.set_ylabel("% minutos con volumen 0")
    a.axvline(2017.5, color=NARANJA, ls="--", lw=1)
    fig.tight_layout()
    fig.savefig(config.DIR_FIGURAS / "figA_calidad.pdf")
    plt.close(fig)
    print("Figuras guardadas en", config.DIR_FIGURAS)


if __name__ == "__main__":
    main()
