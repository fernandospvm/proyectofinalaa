"""
Redes neuronales en PyTorch: MLP, LSTM y GRU, y una función de entrenamiento
común con parada temprana.

Idea general de las redes recurrentes (ver docs/LSTM_GRU_explicado.md):
la red lee la ventana de 48 horas de una en una, de la más antigua a la más
reciente, y va actualizando un "estado" (su memoria). Al terminar de leer la
ventana, el último estado resume lo que ha pasado y una capa lineal lo
convierte en la predicción.
"""
import copy

import numpy as np
import torch
from torch import nn


class RedRecurrente(nn.Module):
    """LSTM o GRU + capa lineal de salida.

    tipo: "lstm" o "gru"
    n_entradas: nº de variables en cada hora de la ventana
    """

    def __init__(self, tipo: str, n_entradas: int, ocultas: int = 32,
                 capas: int = 1, dropout: float = 0.2):
        super().__init__()
        Celda = nn.LSTM if tipo == "lstm" else nn.GRU
        # batch_first=True -> las entradas tienen forma (lote, tiempo, variables)
        self.rnn = Celda(n_entradas, ocultas, num_layers=capas, batch_first=True,
                         dropout=dropout if capas > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.salida = nn.Linear(ocultas, 1)

    def forward(self, x):
        secuencia_estados, _ = self.rnn(x)       # (lote, 48, ocultas)
        ultimo = secuencia_estados[:, -1, :]      # estado tras leer la última hora
        return self.salida(self.dropout(ultimo)).squeeze(-1)


class MLP(nn.Module):
    """Perceptrón multicapa sobre las variables tabulares (sin noción de orden)."""

    def __init__(self, n_entradas: int, ocultas=(64, 32), dropout: float = 0.2):
        super().__init__()
        capas, prev = [], n_entradas
        for h in ocultas:
            capas += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        capas.append(nn.Linear(prev, 1))
        self.red = nn.Sequential(*capas)

    def forward(self, x):
        return self.red(x).squeeze(-1)


def crear_ventanas(X: np.ndarray, indices: np.ndarray, L: int) -> np.ndarray:
    """Para cada índice t devuelve X[t-L+1 : t+1] -> array (n, L, n_features).

    La ventana termina en t (incluido), así que solo contiene pasado.
    """
    vista = np.lib.stride_tricks.sliding_window_view(X, L, axis=0)  # (N-L+1, F, L)
    vista = vista.transpose(0, 2, 1)                                 # (N-L+1, L, F)
    return np.ascontiguousarray(vista[indices - L + 1]).astype(np.float32)


def entrenar(modelo: nn.Module, X_tr, y_tr, X_va, y_va, tarea: str,
             epocas: int = 30, lote: int = 256, lr: float = 1e-3,
             paciencia: int = 4, verbose: bool = True):
    """Entrena con Adam y parada temprana sobre (X_va, y_va).

    tarea: "clasificacion" (BCE con logits) o "regresion" (MSE).
    X_va / y_va es un trozo FINAL del train (validación interna), nunca el
    periodo de validación con el que se comparan los modelos.
    """
    perdida = nn.BCEWithLogitsLoss() if tarea == "clasificacion" else nn.MSELoss()
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)
    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))
    Xv, yv = torch.from_numpy(X_va), torch.from_numpy(y_va.astype(np.float32))
    mejor, mejor_estado, sin_mejora, historial = np.inf, None, 0, []
    for ep in range(epocas):
        modelo.train()
        orden = torch.randperm(len(Xt))  # barajar ventanas está bien: cada una ya lleva su pasado
        suma = 0.0
        for i in range(0, len(Xt), lote):
            idx = orden[i:i + lote]
            opt.zero_grad()
            l = perdida(modelo(Xt[idx]), yt[idx])
            l.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)  # evita gradientes explosivos
            opt.step()
            suma += l.item() * len(idx)
        modelo.eval()
        with torch.no_grad():
            suma_va = 0.0
            for i in range(0, len(Xv), lote):
                j = slice(i, i + lote)
                suma_va += perdida(modelo(Xv[j]), yv[j]).item() * len(Xv[j])
            l_va = suma_va / len(Xv)
        historial.append((suma / len(Xt), l_va))
        if verbose:
            print(f"  época {ep + 1:2d}  pérdida train {suma / len(Xt):.4f}  val {l_va:.4f}")
        if l_va < mejor - 1e-5:
            mejor, mejor_estado, sin_mejora = l_va, copy.deepcopy(modelo.state_dict()), 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    modelo.load_state_dict(mejor_estado)
    return modelo, historial


@torch.no_grad()
def predecir(modelo: nn.Module, X: np.ndarray, tarea: str) -> np.ndarray:
    modelo.eval()
    salidas = []
    for i in range(0, len(X), 256):
        salidas.append(modelo(torch.from_numpy(X[i:i + 256])).cpu().numpy())
    out = np.concatenate(salidas) if salidas else np.empty(0, dtype=np.float32)
    return 1 / (1 + np.exp(-np.clip(out, -80, 80))) if tarea == "clasificacion" else out
