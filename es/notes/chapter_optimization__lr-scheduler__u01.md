# Notes on chapter_optimization/lr-scheduler.md#u01 (codex gpt-6.2-astra (low))

- 486172f7 — La expresión es la contribución del sesgo al error cuadrático medio. Con un presupuesto finito puede hacerse despreciable en la dirección más plana.
- 45f3cabb, 2892d3d6 — Cuando la tasa final es cero, la igualdad del presupuesto corresponde al área continua. La suma discreta definida en la página incluye el paso inicial y excluye el extremo final, por lo que supera esa área en la mitad de la tasa inicial. Se conservan las fórmulas del original.
- 1cc804ed — El original dice «only half», pero 3.0 es aproximadamente el 56 % de 5.4. «Poco más de la mitad» concuerda con los valores.
- 856a410f — La descripción idealizada parte de cero. La implementación usa una tasa positiva en el primer paso mediante el factor `(t + 1) / num_steps`.
- 97a923be, 8887e1df — El 67 % corresponde al cociente entre la magnitud RMS del cambio y la magnitud RMS de los pesos iniciales. El cambio porcentual de cada peso depende de su valor inicial.
- 3cf3bcee — El código promedia las distancias al cuadrado al mínimo en cada paso. La traducción explicita esa magnitud.
- 6ac2ad2e, 37db9dbb — La diapositiva suma desde el paso posterior a $s$, mientras que el cuerpo incluye el paso $s$. Se conservan ambas fórmulas. La primera corresponde al presupuesto disponible después de introducir el ruido.
- 4438107c — La desigualdad indica que queda contracción insuficiente para disipar el ruido. El original afirma que toda contracción cesa, aunque las tasas posteriores siguen siendo positivas.
- bf3910cf — El rótulo inglés llama exacta a la varianza, pero la fórmula usa un signo de aproximación. El rótulo español sigue la fórmula.
- 8887e1df — El aviso de numeral ausente corresponde al «1» de «step-1» en el rótulo. «Salto inicial» expresa la misma posición y el texto conserva tanto $t = 1$ como «paso 1».
- 9690755e — El aviso sobre el orden de las expresiones matemáticas correspondía al borrador, que adelantaba $\eta_0 = 0.03$. La edición recupera el orden del original mediante dos oraciones.
- a5089bb1 — «Tasa máxima» designaba la tasa de aprendizaje en el borrador. La edición recupera la forma completa «tasa de aprendizaje máxima», que corresponde a «peak learning rate».
- d5740d9c — La fórmula de la regla práctica da el área de un triángulo continuo. El calentamiento discreto comienza con una tasa positiva, de ahí que el déficit del ejemplo sea 9.5 veces la tasa máxima en vez de 10. Se conservan ambas expresiones.
- 4abce262, a39bd6bc y d6f81460. «Noise floor» se refiere aquí a las fluctuaciones que persisten con una tasa de aprendizaje positiva. En el modelo del valle se cuantifican mediante la varianza del iterado.
- 4f317f74. En el valle, la distancia cuadrática media al mínimo es el error cuadrático medio respecto a la solución. Se usa el mismo nombre para la magnitud a lo largo de la comparación, en consonancia con 3cf3bcee.
- 5b00265b, 3952423e y 97a923be. Las diapositivas usan el umbral $2/\eta$ en pasajes sobre AdamW y Adam. El cuerpo atribuye ese umbral al descenso de gradiente y da aproximadamente $38/\eta_t$ para la agudeza precondicionada de Adam. Conviene precisar qué medida de agudeza usan las diapositivas. Se conservan las fórmulas.
