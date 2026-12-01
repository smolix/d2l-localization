# Notes on chapter_computational-performance/fast-transformer.md#u01 (codex gpt-6.2-astra (low))

- 4ee7e692: Falso positivo de «matrix → matriz». «Matrix products» se traduce como «productos matriciales».
- 388405c0, aafccd39 y 37418439: Falsos positivos de «batch size → tamaño del lote». «Un lote de tamaño 512» expresa el mismo tamaño con una construcción natural para ese valor concreto.
- 747a1da8: Falso positivo de «batch size → tamaño del lote». En la diapositiva, «un lote de $512$» expresa el tamaño concreto sin repetir la palabra «tamaño».
- 8680a8c1: Los 16 bytes por parámetro incluyen el peso, el gradiente y los dos momentos. «Estado de entrenamiento con AdamW» precisa qué ocupa los $0.3\text{ GiB}$.
- 3110f490: El rótulo inglés resume la eliminación del costo del recorrido. El bloque 768fbf32 mide todavía $0.23\text{ ms}$ de envío desde el anfitrión, por lo que el rótulo español indica una reducción.
- 191eb09d: La viñeta da 1.74× y el título 150996e3 y el desglose b257f906 dan 1.75×. Se conserva la cifra de cada bloque.
- b5d11595: El título inglés atribuye el factor de 1.45× a los productos matriciales. La medición corresponde al throughput del paso completo, tal como indican 1e5b2b97 y cac5dbca. El título español identifica la operación medida.
- b31a5396: La expresión protegida del rótulo iguala el tráfico por parámetro y el tráfico total sin mostrar el factor de 19 millones de parámetros. El bloque 0daa2ff8 aclara que 0.76 GB corresponde al tráfico por paso.
- 9c4a6f4d: Se conservan `60%` y `40%` tal como figuran en el atributo `title`.
- 0daa2ff8: Se adelantó el intervalo de 64 a 512 ventanas para evitar «factor de $8\times$, de 64 a 512». Esto cambia el orden de dos expresiones matemáticas protegidas.
- 7fb32258 y 7e984dcb: Los porcentajes de ocupación de la GPU se calculan sobre el tiempo transcurrido del paso. El reparto entre productos matriciales y otros kernels se expresa sobre el tiempo de actividad del dispositivo, como en 9360717d.
