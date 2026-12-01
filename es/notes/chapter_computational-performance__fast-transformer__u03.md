# Notes on chapter_computational-performance/fast-transformer.md#u03 (codex gpt-6.2-astra (low))

- 95040ba4: Las decisiones de la página ofrecen «host» y «anfitrión» para el mismo sentido. Se conserva «envío de operaciones desde el anfitrión», la formulación de la sección de resultados.
- 060568ca: El aviso de glosario sobre «batch size» era un falso positivo semántico. «Lotes de $B$ ventanas» ya expresaba el tamaño del lote. La revisión usa la forma explícita del glosario, «tamaño del lote».
- e2ef6486: Se antepone $\mathbf{W}_o$ a $256 \times 256$ para seguir el orden español de nombre antes de tamaño. Las expresiones matemáticas se conservan literalmente.
- En 95040ba4, «tamaño del lote de 512» conserva el alcance del resumen inglés. La expresión «por GPU» de la traducción anterior añadía una precisión ausente en ese bloque.
- En la diapositiva de la etapa 2a de JAX, el título inglés atribuye el factor 1.45× a los productos matriciales y el título español lo atribuye al paso completo. Falta cotejar la medición, que no figura entre los materiales suministrados. En la etapa 2 de PyTorch, ambos títulos atribuyen el factor 1.75× al paso completo.
