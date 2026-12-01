# Notes on chapter_computational-performance/compilation.md#u01 (codex gpt-6.2-astra (low))

1c591a15: Falso positivo del glosario. «Traces» es el verbo de captura de grafos y se traduce como «se registran las operaciones». La entrada «traza» corresponde a la suma de la diagonal de una matriz.
8db0d260: Falso positivo del glosario. «Traces» describe el registro de operaciones tensoriales en un grafo y se traduce como «registra». Aquí no se usa la acepción matricial «traza».
d7d6149b: Falso positivo del glosario. «Prediction» designa una estimación teórica de la aceleración a partir del recuento de bytes. «Que predice el recuento de bytes» expresa esa relación con un verbo. La entrada «predicción» corresponde al resultado de un modelo.
913152c4: «Three traces» cuenta tres instancias del registro para capturar grafos en cuatro llamadas. La entrada «traza de ejecución» designa una secuencia de operaciones ejecutadas para una entrada concreta.
f853597c: «1B» se expresa como «1000 millones» en español. Se conserva el recuento de parámetros.
f020f291: «1B» se expresa como «mil millones». El párrafo f853597c aclara que el recuento corresponde al GPT completo.
8e7c1fad: El título inglés abrevia el alcance de la fusión. Se explicita que elimina las transferencias intermedias, pues df199337 conserva una lectura de la entrada y una escritura del resultado.
fbf2ba05: Conviene revisar «$< 8\%$». Los tiempos redondeados de esta diapositiva dan $0.27/3.3 \approx 8.2\%$. Se conserva la desigualdad del original.
7c74e082: El cálculo del original queda por aclarar. Seis pasadas completas por 16 MiB de parámetros y 2 MiB de activaciones sumarían 108 MiB. Se conservan las cifras aproximadas de la diapositiva, que no detalla qué datos mueve cada pasada.
44e0f922, 325b12e9, 978513f3 y 759545f6: Las decisiones de página daban «sistema anfitrión», «host» y «anfitrión» para el mismo sentido. La unidad usa «sistema anfitrión» al presentarlo y «anfitrión» como forma breve.
5d9858b6, 5be46261, edbaa7ac y edbaa7ac-2: Se unifica en «trazador» la denominación del mecanismo y de los objetos abstractos que usa.
d69e06ac, a7adc669, 3e503c19, b94bcc63 y 45eb0d3f: Se unifican las variantes de «graph break» en «corte en el grafo».
- fast-transformer.md, diapositiva de la etapa 2a de JAX. El título inglés atribuye el factor de 1.45× a los productos matriciales y el español se lo atribuye al paso completo. El material facilitado contiene los títulos, pero no la medición. La atribución queda pendiente de cotejo con el resultado antes de cerrar el título.
