# Notes on chapter_builders-guide/numerics.md#u03 (codex gpt-6.2-astra (medium), 2026-11-30 21:40 UTC)

- df7541ec: El original atribuye a jax_debug_nans la detección tanto de infinitos como de NaN. En JAX, jax_debug_infs controla la detección de infinitos y jax_debug_nans la de NaN.
- 69bb28de: El valor 12.4 es el resultado redondeado a un decimal.
- 00adeb21: Lo que se pierde por redondeo es la contribución del sumando al total. El sumando sigue siendo representable en fp16. Además, en el ejemplo basta con llegar exactamente al punto medio para que el desempate al par deje intacta la suma.
- d7f562b9: «Trace back to» expresa un origen común. La advertencia del glosario sobre «traza» es un falso positivo. El original también afirma que los resultados nunca coinciden bit a bit con fp32 puro. En cálculos concretos sí pueden coincidir, por lo que se expresa que esa coincidencia no está garantizada.
- 1306b986: La advertencia sobre «matrix multiplications» correspondía a la formulación verbal «multiplicamos las matrices». La revisión usa «multiplicaciones de matrices».
- 75c0bf01: La media de los cuadrados es la varianza más el cuadrado de la media. Para que la desviación estándar determine los umbrales de la última pregunta, se explicita el supuesto de media cero en cada fila. En la primera pregunta, la operación que se desborda primero depende de los valores concretos y de cómo se acumule la reducción.
- cbb4411b: El desbordamiento de la exponencial produce `inf`. El valor `NaN` puede aparecer en una operación posterior.
- a2e07a05: bf16 y fp32 tienen el mismo intervalo de exponentes normales. Sus máximos finitos y sus mínimos subnormales difieren por el número de bits de mantisa.
