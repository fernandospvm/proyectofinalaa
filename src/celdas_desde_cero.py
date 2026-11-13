"""
LSTM y GRU programadas "a mano" con NumPy, paso a paso, y comprobación de que
dan EXACTAMENTE lo mismo que nn.LSTM / nn.GRU de PyTorch con los mismos pesos.

Sirve para entender qué hace por dentro la librería (y para la defensa).

Uso:
    python src/celdas_desde_cero.py
"""
import numpy as np
import torch
from torch import nn


def sigmoide(x):
    return 1 / (1 + np.exp(-x))


# ---------------------------------------------------------------------------
# LSTM
# ---------------------------------------------------------------------------
def paso_lstm(x, h, c, W, U, b):
    """Un paso de tiempo de una LSTM.

    x: entrada de esta hora (n_entradas,)
    h: estado oculto anterior ("memoria a corto plazo", lo que la celda muestra)
    c: estado de la celda anterior ("memoria a largo plazo", la cinta)
    W, U, b: pesos de las 4 "piezas" apiladas en el orden de PyTorch: i, f, g, o
    """
    z = W @ x + U @ h + b                     # todas las piezas a la vez
    n = len(h)
    i = sigmoide(z[0 * n:1 * n])              # puerta de ENTRADA: cuánto apunto de lo nuevo (0..1)
    f = sigmoide(z[1 * n:2 * n])              # puerta de OLVIDO: cuánto conservo de c (0..1)
    g = np.tanh(z[2 * n:3 * n])               # CANDIDATO: información nueva propuesta (-1..1)
    o = sigmoide(z[3 * n:4 * n])              # puerta de SALIDA: cuánto de c enseño en h (0..1)
    c_nuevo = f * c + i * g                   # borrar un poco + apuntar un poco
    h_nuevo = o * np.tanh(c_nuevo)            # lo que la celda "dice" en esta hora
    return h_nuevo, c_nuevo


def lstm_numpy(X, W, U, b):
    """Recorre la secuencia X (tiempo, n_entradas) y devuelve todos los h."""
    n = U.shape[1]
    h, c = np.zeros(n), np.zeros(n)
    salidas = []
    for x in X:                               # de la hora más antigua a la más reciente
        h, c = paso_lstm(x, h, c, W, U, b)
        salidas.append(h)
    return np.array(salidas)


# ---------------------------------------------------------------------------
# GRU
# ---------------------------------------------------------------------------
def paso_gru(x, h, W, U, bW, bU):
    """Un paso de tiempo de una GRU (orden de PyTorch: r, z, n).

    Solo hay un estado h (la GRU fusiona la "cinta" y la salida de la LSTM).
    """
    n = len(h)
    a = W @ x + bW                            # parte que viene de la entrada
    m = U @ h + bU                            # parte que viene de la memoria
    r = sigmoide(a[0:n] + m[0:n])             # puerta de REINICIO: cuánto pasado uso para el candidato
    z = sigmoide(a[n:2 * n] + m[n:2 * n])     # puerta de ACTUALIZACIÓN: cuánto conservo de h
    cand = np.tanh(a[2 * n:] + r * m[2 * n:]) # candidato (usa el pasado filtrado por r)
    return (1 - z) * cand + z * h             # mezcla: z cerca de 1 -> casi no cambia


def gru_numpy(X, W, U, bW, bU):
    h = np.zeros(U.shape[1])
    salidas = []
    for x in X:
        h = paso_gru(x, h, W, U, bW, bU)
        salidas.append(h)
    return np.array(salidas)


if __name__ == "__main__":
    torch.manual_seed(0)
    n_entradas, n_ocultas, T = 13, 8, 48      # mismas dimensiones que en el proyecto (salvo ocultas)
    X = torch.randn(1, T, n_entradas)

    lstm = nn.LSTM(n_entradas, n_ocultas, batch_first=True)
    out_torch, _ = lstm(X)
    p = {k: v.detach().numpy().astype(np.float64) for k, v in lstm.named_parameters()}
    out_np = lstm_numpy(X[0].numpy().astype(np.float64), p["weight_ih_l0"], p["weight_hh_l0"],
                        p["bias_ih_l0"] + p["bias_hh_l0"])
    print("LSTM: diferencia máxima NumPy vs PyTorch =",
          np.abs(out_np - out_torch[0].detach().numpy()).max())

    gru = nn.GRU(n_entradas, n_ocultas, batch_first=True)
    out_torch, _ = gru(X)
    p = {k: v.detach().numpy().astype(np.float64) for k, v in gru.named_parameters()}
    out_np = gru_numpy(X[0].numpy().astype(np.float64), p["weight_ih_l0"], p["weight_hh_l0"],
                       p["bias_ih_l0"], p["bias_hh_l0"])
    print("GRU:  diferencia máxima NumPy vs PyTorch =",
          np.abs(out_np - out_torch[0].detach().numpy()).max())

    # Nº de parámetros: la LSTM tiene 4 bloques de pesos y la GRU 3
    print("Parámetros LSTM:", sum(v.numel() for v in lstm.parameters()),
          "| GRU:", sum(v.numel() for v in gru.parameters()),
          "(ratio 4:3)")
