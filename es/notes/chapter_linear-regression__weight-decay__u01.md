# Notes on chapter_linear-regression/weight-decay.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:21 UTC)

- 302b7fd5, 35b2b139 y a4462d77: Con pesos (1, 1), el modelo A suma las lecturas. La reducción a la mitad de la varianza del ruido corresponde a la media, que se obtiene al dividir esa suma por dos, y supone ruidos independientes de igual varianza.
- 64d1378c y 3f744e10: La salida de B menos la de A es exactamente 500 veces la diferencia entre las lecturas. La desviación de +1000 para una diferencia de 2 grados se mide respecto a la salida de A.
- 248ab259: Una correlación muestral leve con el ruido puede favorecer pesos grandes de signos opuestos, pero no determina el par exacto. Se presenta el par indicado como ejemplo.
- 64f716a8, 6503debe y 8ea25100: El original describe el régimen de decaimiento gradual. Para que cada multiplicación acerque los pesos a cero sin cambiarles el signo, el factor debe estar entre cero y uno. La desigualdad impresa solo da la cota superior.
- 3cd5388f: La desigualdad incluye el interior y la frontera. Se traduce «sphere» por «bola».
- 95ba93f3: El intercepto desplaza el nivel de referencia de la salida y conserva la unidad de medida. Así se interpreta «shifts baseline output units».
- d00aec2a y e83f8235: La regresión ridge puede dar coordenadas exactamente nulas. «Suele» conserva el alcance de la explicación geométrica del texto principal.
- fd70f1b9: La equivalencia requiere elegir el radio de la bola en función de la penalización. Un radio arbitrario puede dar otra solución.
