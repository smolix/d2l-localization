# Notes on chapter_computational-performance/multi-gpu-practice.md#u02 (codex gpt-6.2-astra (low))

36948aa3, 553c3576, 8e21cfd8 y 20d756af — Las decisiones de página registran variantes de «allreduce» y «bucket». Se aplican las últimas registradas, «reducción global» y «bloque de gradientes».
553c3576 — El original indica un barrido de 1 MB a 100 MB. `bucket_cap_mb` interpreta sus valores en MiB, como indica la explicación anterior de DDP. Se conservan las unidades del enunciado para que el editor revise la discrepancia.
77f4c861 — Una alerta por «state» sería un falso positivo. En «state how» funciona como verbo de la consigna y se traduce por «indique». El espacio en «95 %» sigue la tipografía española.
20d756af — Una alerta por «cost» sería un falso positivo. El verbo de «how much step time they cost» se traduce como «cuánto tiempo añaden a cada paso».
- 36948aa3, 553c3576, 8e21cfd8 y 20d756af. La decisión de capítulo sobre «allreduce» y «grupo de gradientes» sustituye la nota anterior sobre «reducción global» y «bloque de gradientes».
- fast-transformer.md, diapositiva de la etapa 2a de JAX. El título inglés atribuye 1.45× a los productos matriciales y el español lo atribuye al paso completo. Los materiales suministrados solo incluyen los títulos de esa diapositiva, por lo que queda pendiente cotejar la atribución con la medición.
