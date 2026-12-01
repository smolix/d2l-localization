# Notes on chapter_computational-performance/further-reading.md#u01 (codex gpt-6.2-astra (low))

- 896b73c9, 977e410a, f311bb68, 7ebe969a, 4234eebd, 4246a638, 6f6ab4d5: Si el verificador aplica la entrada de «kernel» convolucional, sería un falso positivo. En estos bloques, «kernel» designa código que se ejecuta en la GPU.
- 7ebe969a: «ranks» se usa como verbo y se traduce por «clasifica». Una alerta sobre el rango de una matriz o el orden de un tensor sería un falso positivo.
- 261372a5: «70B» equivale a «70 000 millones de parámetros». Si la comprobación numérica señala un cambio, es un falso positivo debido a la expansión de la abreviatura inglesa.
- 9ca89418: El máximo de 4.5 bits por valor solo incluye la escala por bloque. La escala fp32 por tensor de NVFP4, que el propio original menciona, añade un pequeño costo adicional por valor. La traducción explicita el alcance del máximo.
- 33201ec9: «Binomial checkpointing» designa una estrategia de recálculo. Una alerta que exija «guardado de checkpoints» aplicaría la entrada del guardado del estado de entrenamiento a otro sentido.
- 7e0cc107: El original afirma que todo dispositivo es hoja en un árbol de NCCL y nodo interno en el otro. La complementariedad garantiza que un nodo interno en un árbol sea hoja en el otro y admite que un dispositivo sea hoja en ambos. «Saltos» se refiere a transferencias entre dispositivos. Una alerta que exija «saltos entre capas» sería un falso positivo.
- cfd5025b: «Sharding notation» se refiere a la notación general de partición. En 5899876d, el reparto se refiere específicamente a las estimaciones de momentos del estado del optimizador.
- fast-transformer.md, diapositiva de JAX de la etapa 2a: El título inglés atribuye 1.45× a los productos matriciales y el título español lo atribuye al paso completo. La medición no figura entre los materiales suministrados, por lo que queda pendiente verificar a qué operación corresponde el factor.
