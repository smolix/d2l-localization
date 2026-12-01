# Notes on chapter_transformers/kv-cache.md#u01 (codex gpt-6.2-astra (low))

- a53c9ef7, c3194b5d, af8f48dd y 5dce16dd: La explicación inicial y la diapositiva sobre causalidad usan índices desde 1. El búfer, el código y la diapositiva de decodificación usan índices desde 0. Se conservaron ambas convenciones del original.
- 1062e509: La glosa de «sumideros de atención» pasa a la primera aparición en el cuerpo de la página. La sección posterior sobre reducción de la caché todavía repite la glosa.
- 718cb812: El original describe la atención como si se aplicara a una rebanada del búfer. El código opera sobre el búfer completo y usa la máscara para limitar la atención al prefijo visible para cada consulta. Se conservaron las expresiones de código del original.
- 5833f957: Falso positivo del glosario para «latency». «Tiempo medio transcurrido por paso» expresa la latencia media medida por `time_decode` y conserva el sentido de «wall-clock».
- e5763145: El original presenta todo el recorrido como potencias de dos. El código duplica la longitud hasta 2048 y termina en 4032, que no es una potencia de dos. La traducción recoge la excepción.
- 40694422: La comparación con el límite de cómputo corresponde al throughput alcanzable a esa intensidad aritmética. La traducción explicita la magnitud. El factor superior a 100 concuerda con los valores FP32 de la figura, pero el original no especifica un límite de cómputo BF16 para comprobar la misma comparación en ese formato.
- d03e0ba6: Falso positivo del glosario para «batch sizes». «Con lotes pequeños» expresa el régimen de tamaños de lote pequeños, que la desigualdad del mismo bloque precisa.
- d03e0ba6 y 674445eb: Las decisiones de partida daban dos versiones de «KV-bandwidth ceiling» para el mismo límite. Se unificó la denominación con la del título de la diapositiva.
- 8f1123af: Las 3840 evaluaciones del original cuentan el último token generado. El código mostrado omite el paso posterior a ese token, así que evalúa 3583 + 256 tokens, es decir, 3839. Se conservó la cifra protegida del original.
- 1fa95fb7: La diapositiva indica un máximo de 4096 tokens, mientras que el barrido de tiempos mostrado termina en 4032. Se conservó la cifra protegida de la diapositiva.
- cba7b250: «VRAM capacity» se refiere aquí al número de secuencias cuyas cachés caben en la VRAM disponible. Esa cantidad varía en proporción inversa al tamaño de la caché por secuencia.
- 1062e509 y b5e297bb. Se adopta «el prefill», en redonda, para la etapa que procesa el prompt completo antes de la decodificación autorregresiva.
