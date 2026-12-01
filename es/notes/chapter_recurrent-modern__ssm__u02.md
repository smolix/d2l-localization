# Notes on chapter_recurrent-modern/ssm.md#u02 (codex gpt-6.2-astra (low), 2026-12-01 03:53 UTC)

- c35c7df7: El original confunde la precisión relativa de float32 con el límite de representación. Un valor del orden de 10⁻⁴⁴ puede representarse como subnormal. La traducción expresa el efecto observado sobre la semivida sin afirmar que el factor de atenuación se redondee a cero.
- d59e130a: Falso positivo de «numbers not found: 1». «Menos de un paso» conserva la cantidad de «under 1 step» y sigue la convención española de escribir el numeral con palabra en esta construcción.
- 1745f88b: El original presenta `log_neg_rate` y `log_dt` como las cantidades que se parametrizan. Según el código, son los parámetros logarítmicos con los que se expresan las tasas y los tamaños de paso.
- f90ef5bc: El valor $\sim 10^{-7}$ describe la precisión relativa de `float32`. Comparar con ese valor el factor de atenuación no basta para establecer que el gradiente sea distinto de cero.
- 20ffc36d: El factor indicado es representable como subnormal en `float32`. Su valor por sí solo no demuestra que la acumulación de gradientes se redondee a cero por subdesbordamiento. La traducción conserva el resultado observado sobre la semivida.
