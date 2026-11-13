# LSTM y GRU explicadas desde cero

Estos son nuestros apuntes para entender bien las dos redes que usamos en el proyecto y
poder explicarlas en la defensa. El código que acompaña a estos apuntes está en
`src/celdas_desde_cero.py`: ahí programamos las dos celdas con NumPy, línea a línea, y
comprobamos que dan lo mismo que PyTorch (la diferencia es de 10⁻⁷, o sea, redondeo).

---

## 1. El problema: los datos tienen orden

En nuestro proyecto cada ejemplo es una **ventana de 48 horas** de Bitcoin. Para cada hora
tenemos 13 variables (retorno, rango alto-bajo, volatilidad, RSI, etc.). Así que un ejemplo
es una tabla de 48 filas × 13 columnas, y queremos predecir algo de la hora siguiente.

Un MLP (perceptrón multicapa) no entiende el orden: si le damos las 48 horas "aplanadas"
en un vector de 624 números, para él la hora 1 y la hora 48 son simplemente dos columnas
más. No sabe que una va antes que la otra.

Una **red recurrente (RNN)** lee la ventana como lo haríamos nosotros: hora a hora, de la
más antigua a la más reciente, y va actualizando un resumen de lo que ha visto. Ese resumen
es el **estado oculto** `h`. Es como ir leyendo un libro y llevar en la cabeza "de qué va
la historia hasta ahora".

## 2. La RNN simple y por qué no basta

La RNN más sencilla hace en cada hora `t`:

```
h_t = tanh( W·x_t + U·h_{t-1} + b )
```

- `x_t` = las 13 variables de la hora t.
- `h_{t-1}` = el resumen que llevábamos hasta la hora anterior.
- `W, U, b` = pesos que se aprenden (los mismos para todas las horas: la red aplica la
  misma "regla" en cada paso).

**El problema: el gradiente que se desvanece.** Para entrenar, el error de la predicción
tiene que viajar hacia atrás por las 48 horas (*backpropagation through time*). En cada paso
hacia atrás el gradiente se multiplica por algo parecido a `U · tanh'(...)`. Si ese factor es,
por ejemplo, 0,5, después de 48 pasos queda multiplicado por 0,5⁴⁸ ≈ 3·10⁻¹⁵: prácticamente
cero. Resultado: la red **no aprende nada de lo que pasó hace muchas horas**, solo de las
últimas. (Si el factor es mayor que 1 pasa lo contrario, el gradiente "explota"; por eso en
`redes.py` usamos `clip_grad_norm_`.)

Además, la RNN simple sobrescribe todo su resumen en cada paso: no tiene forma de decidir
"esto es importante, guárdalo" o "esto es ruido, ignóralo".

## 3. LSTM (Long Short-Term Memory, Hochreiter y Schmidhuber, 1997)

### 3.1 La idea con una analogía

Imaginemos que somos un *trader* que lleva una **libreta**:

- La **libreta** es el **estado de la celda `c`** (memoria a largo plazo). Pasa de una hora
  a la siguiente casi sin tocarse.
- Cada hora llega información nueva (`x_t`) y, mirando la libreta y lo que dijimos la hora
  anterior (`h_{t-1}`), decidimos tres cosas:
  1. **¿Qué borro de la libreta?** → puerta de **olvido** `f`.
  2. **¿Qué apunto nuevo?** → puerta de **entrada** `i` y el **candidato** `g`.
  3. **¿Qué digo en voz alta ahora?** → puerta de **salida** `o`. Lo que decimos es `h`
     (memoria a corto plazo, la salida de la celda).

Una **puerta** es simplemente un número entre 0 y 1 (sale de una sigmoide) que multiplica
algo: 0 = "cierro del todo", 1 = "dejo pasar todo". Hay una puerta para cada componente
del vector, así que la red puede olvidar unas cosas y conservar otras.

### 3.2 Las ecuaciones (las mismas que en `paso_lstm`)

Con σ = sigmoide (da valores entre 0 y 1) y ⊙ = multiplicación elemento a elemento:

```
f_t = σ( W_f·x_t + U_f·h_{t-1} + b_f )     puerta de olvido     (0..1)
i_t = σ( W_i·x_t + U_i·h_{t-1} + b_i )     puerta de entrada    (0..1)
g_t = tanh( W_g·x_t + U_g·h_{t-1} + b_g )  candidato nuevo      (-1..1)
o_t = σ( W_o·x_t + U_o·h_{t-1} + b_o )     puerta de salida     (0..1)

c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t            actualizar la libreta
h_t = o_t ⊙ tanh(c_t)                      lo que la celda "dice"
```

Las cuatro primeras líneas tienen la misma forma: son cuatro "mini-capas" que miran lo
mismo (`x_t` y `h_{t-1}`) pero con pesos distintos. Por eso en el código se calculan todas
de golpe con `z = W @ x + U @ h + b` y luego se corta `z` en 4 trozos.

### 3.3 Ejemplo con números (una sola neurona)

Supongamos que la libreta tiene `c_{t-1} = 2,0` (la red "se ha apuntado" que hay mucha
volatilidad) y llega una hora tranquila. La red calcula:

| Pieza | Valor | Interpretación |
|---|---|---|
| f | 0,9 | conservo el 90 % de lo apuntado |
| i | 0,2 | apunto poco de lo nuevo |
| g | −1,0 | lo nuevo dice "calma" |
| o | 0,5 | enseño la mitad |

```
c_t = 0,9·2,0 + 0,2·(−1,0) = 1,8 − 0,2 = 1,6
h_t = 0,5·tanh(1,6) = 0,5·0,92 = 0,46
```

La memoria baja un poco (de 2,0 a 1,6) pero no se borra por una sola hora tranquila. Eso
es justo lo que queremos para la volatilidad, que es **persistente** (en el EDA vimos que
la autocorrelación de |r| sigue siendo 0,15 a 72 horas).

### 3.4 Por qué la LSTM resuelve el gradiente que se desvanece

Fijémonos en `c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t`. La derivada de `c_t` respecto a `c_{t-1}`
es simplemente `f_t`. No hay `tanh` ni matriz de pesos de por medio. Si la red aprende
`f ≈ 1` para algo que quiere recordar, el gradiente pasa hacia atrás casi intacto:
0,95⁴⁸ ≈ 0,085, frente a 0,5⁴⁸ ≈ 3·10⁻¹⁵ de la RNN simple. Por eso se dice que el estado de
la celda es una "autopista" para el gradiente. **La clave es que la memoria se actualiza
sumando, no sobrescribiendo.**

## 4. GRU (Gated Recurrent Unit, Cho et al., 2014)

### 4.1 La idea

La GRU es una versión simplificada de la LSTM:

- **No tiene libreta separada**: solo un estado `h`, que hace de memoria y de salida a la vez.
- **Tiene 2 puertas en vez de 3**:
  - **Actualización `z`**: cuánto del estado anterior conservo. Hace a la vez el papel de
    la puerta de olvido y de la de entrada de la LSTM (lo que no conservo es lo que
    sustituyo por lo nuevo).
  - **Reinicio `r`**: cuánto del pasado uso para *proponer* el candidato nuevo. Si `r ≈ 0`,
    el candidato se calcula casi solo con la hora actual ("empiezo de cero").

### 4.2 Las ecuaciones (las mismas que en `paso_gru`)

```
r_t = σ( W_r·x_t + U_r·h_{t-1} + b_r )              puerta de reinicio
z_t = σ( W_z·x_t + U_z·h_{t-1} + b_z )              puerta de actualización
ĥ_t = tanh( W_h·x_t + r_t ⊙ (U_h·h_{t-1}) + b_h )   candidato
h_t = (1 − z_t) ⊙ ĥ_t + z_t ⊙ h_{t-1}               mezcla
```

La última línea es una **media ponderada** entre lo viejo y lo nuevo. Con `z = 0,9`: el 90 %
es el estado anterior y el 10 % el candidato. Igual que en la LSTM, la derivada de `h_t`
respecto a `h_{t-1}` contiene el término `z_t`, así que si `z ≈ 1` el gradiente también
viaja lejos.

### 4.3 LSTM vs GRU

| | LSTM | GRU |
|---|---|---|
| Estados | 2 (`c` y `h`) | 1 (`h`) |
| Puertas | 3 (olvido, entrada, salida) + candidato | 2 (reinicio, actualización) + candidato |
| Bloques de pesos | 4 | 3 |
| Parámetros (nuestro caso, 13 entradas, 32 ocultas) | 4·(32·13 + 32·32 + 2·32) = **6 016** | 3·(…) = **4 512** |
| Ventaja | más control sobre qué se muestra y qué se guarda | más ligera, menos sobreajuste con pocos datos |

(PyTorch usa dos vectores de sesgo por bloque, por eso aparece `2·32`. Más la capa de
salida, 32 + 1 = 33 parámetros.) En la literatura ninguna gana siempre; por eso probamos
las dos.

## 5. Cómo las usamos en el proyecto (`src/redes.py`)

1. **Entrada**: tensor de forma `(lote, 48, 13)` = 256 ventanas de 48 horas con 13 variables.
   Las variables se estandarizan con media y desviación típica **solo de train**.
2. **Capa recurrente**: `nn.LSTM(13, 32)` o `nn.GRU(13, 32)`, 32 neuronas ocultas. Recorre
   las 48 horas y devuelve los 48 estados `h`.
3. **Nos quedamos con el último estado** `h_48` (el resumen tras leer toda la ventana), le
   aplicamos *dropout* (apaga aleatoriamente el 20 % de las neuronas al entrenar, para
   evitar sobreajuste) y una capa lineal 32 → 1.
4. **Salida y pérdida**:
   - Dirección: la salida es un *logit*; con sigmoide da la probabilidad de que suba.
     Pérdida: entropía cruzada binaria (`BCEWithLogitsLoss`).
   - Volatilidad: la salida es la log-volatilidad de las 24 h siguientes (estandarizada).
     Pérdida: error cuadrático medio (`MSELoss`).
5. **Entrenamiento**: Adam (lr = 0,001), lotes de 256, máximo 30 épocas. El 15 % final del
   periodo de train se usa como validación interna para la **parada temprana**: si en 4
   épocas no mejora, paramos y nos quedamos con los mejores pesos.
6. **¿Por qué se pueden barajar las ventanas?** Porque cada ventana ya lleva dentro su propio
   pasado; el orden importa *dentro* de la ventana, no entre ventanas. Lo que nunca hacemos es
   mezclar periodos: train siempre es anterior a validación, que es anterior a test.

## 6. Preguntas que nos pueden hacer (y cómo contestarlas)

- **¿Por qué una LSTM y no un MLP?** Porque el MLP no tiene noción de orden. Aun así lo
  incluimos como comparación, y de hecho en volatilidad el MLP con buenas variables (que ya
  resumen el pasado: volatilidad de 6 h, 24 h, 1 semana…) funciona igual o un poco mejor. La
  ventaja de la LSTM es que aprende sola esos resúmenes a partir de la secuencia.
- **¿Qué es el estado oculto?** Un vector de 32 números que resume lo que la red ha visto de
  la ventana hasta ese momento.
- **¿Qué diferencia hay entre `c` y `h` en la LSTM?** `c` es la memoria interna (la libreta),
  que cambia poco a poco; `h` es lo que la celda muestra hacia fuera en cada paso, filtrado
  por la puerta de salida.
- **¿Por qué sigmoide en las puertas y tanh en el candidato?** La sigmoide da 0..1, que es lo
  que necesita un "porcentaje que dejo pasar". La tanh da −1..1, que permite que la
  información nueva sume o reste en la memoria.
- **¿Qué es el gradiente que se desvanece y cómo lo arregla la LSTM?** Ver el apartado 3.4:
  la memoria se actualiza sumando y la derivada respecto al estado anterior es la puerta de
  olvido, que puede valer casi 1.
- **¿Cuántos parámetros tiene vuestra LSTM?** 6 016 + 33 = 6 049. La GRU 4 512 + 33 = 4 545.
- **¿Por qué 48 horas de ventana?** Dos días: cubre el ciclo diario que vimos en el EDA (la
  hora de mayor actividad es en torno a las 14 h UTC, apertura de EE. UU.). Es un
  hiperparámetro que queremos ajustar con el algoritmo genético en la siguiente fase.
- **¿Las habéis programado vosotros?** Usamos `nn.LSTM`/`nn.GRU` de PyTorch para entrenar,
  pero en `src/celdas_desde_cero.py` las reprogramamos con NumPy y comprobamos que dan el
  mismo resultado.
