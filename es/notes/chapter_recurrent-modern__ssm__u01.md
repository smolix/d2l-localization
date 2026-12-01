# Notes on chapter_recurrent-modern/ssm.md#u01 (codex gpt-6.2-astra (low))

- 2ee9485f: Falso positivo del glosario. «Inicializar todas las puertas de la misma manera» traduce «uniform gate initialization» con un infinitivo y conserva la condición de uniformidad.
- 6c79490d: La condición estricta del original corresponde a estabilidad asintótica. Se explicita ese sentido y se precisa que el crecimiento sin límite para una tasa positiva corresponde a un estado inicial distinto de cero.
- 775ff312: «Legendre» lleva mayúscula por ser un apellido. El original lo escribe en minúscula.
- 6c5e8e17, 24d6c5c2: Se conserva la afirmación de ortogonalidad del original. Conviene especificar el producto interno y la rejilla de frecuencias, pues el amortiguamiento exponencial común no conserva en general la ortogonalidad con el producto interno usual.
- a8b45d49: La igualdad protegida $2^{-1000} = 0$ describe el resultado del subdesbordamiento en `float32`.
- affc721a: Se reordenaron $T$ y $\mathbf{K}$ para nombrar el filtro antes de su longitud.
- 45106644: «Cancel to $10$ decimal places» se interpreta como cancelación de cifras significativas entre contribuciones de gran magnitud.
- `7e0658bd` y `6daaceda` · El original llama «update gate» al coeficiente en el cuerpo y «keep gate» en la diapositiva. Se unificó como «puerta de retención» porque el coeficiente multiplica el estado anterior.
