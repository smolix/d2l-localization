# Notes on chapter_optimization/practice.md#u02 (codex gpt-6.2-astra (low))

- 46cd5967: El original confunde la agudeza local, $L$, con el límite de estabilidad del tamaño de paso, $2/L$. La traducción explicita el límite.
- f972e312: Falso positivo del comprobador para «3». La cifra se conserva en «Llama 3 405B». En esta fila, «8k» se desarrolla como «8000» y «4M» y «16M» como «4 millones» y «16 millones».
- 6db75bf6, 00aefb2f: «2k» se desarrolla como «2000». Los valores «3,072», «15,360» y «1,024» se escriben «3072», «15 360» y «1024» según la agrupación española.
- 747ef2b9: «67M» se desarrolla como «67 millones».
- 9fcc0871: Falso positivo del glosario para «batch sizes». «Tamaños de lote» es una forma plural que conserva el sentido de «tamaño del lote».
- 6ccd0c1c: Falso positivo del comprobador para «3». «3.3 millones» conserva el valor de «3.3M» y desarrolla la abreviatura.
- f770ecc5: Falso positivo del glosario para «batch size». «Tamaño crítico del lote» conserva el término compuesto con el adjetivo «crítico» intercalado.
- 83fc1f30, 983b6fdf: «Decay by» indica aquí que queda una fracción $e^{-3}$ del exceso inicial. Los recuentos de pasos usan la aproximación de tres constantes de tiempo al decaimiento discreto.
- 54002266: La cancelación del cambio de escala en AdamW es aproximada. El argumento supone un cambio de escala sostenido y un término de estabilización numérica despreciable. En el original, $\approx \eta$ se refiere al régimen estacionario.
- 671d0021: El pico infla el denominador y paraliza el aprendizaje. La traducción explicita el efecto que el original atribuye al denominador.
- En `4be3e303`, la respuesta habla de atenuación de las fluctuaciones. Una tasa final nula detiene las nuevas actualizaciones. El resultado de `f17a0e1d` cuantifica la diferencia de pérdida entre los pesos actuales y su EMA.
