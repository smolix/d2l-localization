# Notes on chapter_recurrent-modern/hybrids.md#u02 (codex gpt-6.2-astra (low))

a2021b28: «Equal Size» se concreta como igualdad de anchura y profundidad. Los modelos tienen la misma anchura y el mismo número de bloques, pero la tabla indica distintos recuentos de parámetros.
7de36247: Falso positivo numérico. El «1,023» del original se escribe «1023» en español porque las cifras de cuatro dígitos se escriben sin separador.
4ae70aed: Falso positivo numérico. El «6,000» del original se escribe «6000» según la regla española para cifras de cuatro dígitos.
5929cb61: Falso positivo de glosario. «Flatten» describe el aplanamiento de la curva de pérdida, que apenas baja, y el término «aplanar» del glosario corresponde a una operación sobre arrays o tensores.
a571b209: Falso positivo de glosario. «Tamaño máximo del lote» conserva el término «tamaño del lote» con el adjetivo «máximo» intercalado.
bb3f09ac: El original reúne resultados de configuraciones distintas. La recuperación perfecta se midió con `GA`, que tiene atención en uno de sus dos bloques. La reducción de la caché por un factor de 4 a 8 corresponde a híbridos con atención en una de cada cuatro u ocho capas.
8bf0cb0e: Se conserva «ejercicios» para «calculations» porque la tercera pregunta pide explicar un mecanismo.
57e6de21: La pregunta se formula en términos de la cota inferior, que es lo que calcula la respuesta. El original pide el mínimo posible, pero el pasaje no demuestra que la cota se alcance con estos parámetros.
28816659: La fórmula original mezcla conversiones decimales y binarias. Con 1024 MB por GB, el híbrido ocupa aproximadamente 2.055 GB por secuencia y admite 31 secuencias. Se conserva la fórmula protegida del original.
- `827315dd` y `ec37e5bd`. Estas diapositivas extienden a híbridos 3:1 o 7:1 el resultado de recuperación exacta que se midió con `GA`. Se conserva el alcance de la afirmación inglesa para revisión del editor.
