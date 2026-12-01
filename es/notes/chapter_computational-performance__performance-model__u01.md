# Notes on chapter_computational-performance/performance-model.md#u01 (codex gpt-6.2-astra (low))

- 1c5e19c2: «Their ratio» tiene un antecedente ambiguo. La ecuación define la intensidad como el cociente entre las operaciones ejecutadas y los bytes transferidos, que son los dos recuentos que explicita la traducción.
- 227bf092: «1B» se traduce como «1000 millones» para conservar el número de parámetros del original.
- 4a1949db: Falso positivo del verificador numérico. El «1» aislado que reclama forma parte del multiplicador «~1.6×», conservado en «aproximadamente 1.6 veces».
- 2ac18b01: Falso positivo del glosario. «Prediction» designa aquí una estimación teórica del tiempo de ejecución. «Los 0.83 ms previstos» conserva ese sentido.
- 55c4c1bd, 55d8f406, a5c4d808: Se unifica «ridge point» como «punto de cresta» en el cuerpo y las diapositivas de esta unidad. El contexto de la página aún contiene «punto de inflexión» en bloques de otras unidades.
- 288741ad: Los «streams» son las secuencias que se decodifican juntas con $B = 64$. «Secuencias concurrentes» conserva ese sentido y distingue el concepto de los flujos de ejecución de la GPU.
- 38e385eb. El original describe $1/\beta$ como el tiempo que tarda en transferirse un byte. La traducción lo expresa como el intervalo medio por byte a la tasa de transferencia de la DRAM. La latencia de acceso es una magnitud distinta.
