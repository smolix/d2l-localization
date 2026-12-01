# Notes on chapter_computational-performance/multiple-gpus.md#u01 (codex gpt-6.2-astra (low))

- 6f57d25f: «Kernels» designa rutinas que ejecuta la GPU. La entrada «núcleo» del glosario corresponde al tensor de pesos de una convolución.
- af82eaaf: Se conserva el orden del borrador, primero el tamaño $S$ y después el tráfico $(k-1)S$. Se explicita que esta última cantidad se transfiere en cada sentido.
- 77aaad12: El original dice «exact sum», pero el código comprueba la concordancia con `np.allclose`. Se conserva la formulación que describe la prueba. La grafía «1024» corresponde a «1,024» según la regla española para números de cuatro cifras.
- 449a1999: Un único paso con aritmética de precisión finita comprueba la concordancia dentro del error de redondeo. El factor $1/k$ equivale a dividir por el número de dispositivos. «Cambio de escala de la pérdida» corresponde aquí a la normalización de la pérdida media por fragmento.
- c48463af: La expresión del tráfico por GPU es estrictamente menor que $2S$ para todo número finito de GPU y tiene límite $2S$. La traducción explicita ambos enunciados.
- En `b0c529d2`, `10cc3507` y `1733e9c3`, se aplica «paralelismo de pipeline», la decisión registrada en Lecturas complementarias para el reparto de capas por etapas. El glosario suministrado propone «paralelismo por etapas» para ese mismo sentido.
