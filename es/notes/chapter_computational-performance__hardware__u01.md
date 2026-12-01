# Notes on chapter_computational-performance/hardware.md#u01 (codex gpt-6.2-astra (low))

- 8c1d525f y e9ec4f16: «1B» se expresa como «1000 millones de parámetros» en ambos bloques. El cambio de notación conserva el recuento.
- 27b5060f, 7e21786d, 8aba480d, 930c1ef2, 47d2f167, 7b5ca0d2, ac361101, 7c70234a, 2ca8ab27, b226c581, 92b35be2, 627a28cc y 770f9622: El registro de la página ofrece variantes incompatibles para «die», «shoreline», «interposer» y «ridge point». Se unifican como «dado», «perímetro del dado», «interpositor» y «punto de transición», de acuerdo con el cuerpo de la página.
- 7e21786d, 47d2f167 y 7b5ca0d2: Falso positivo del glosario. «Traces» designa pistas conductoras de una placa de circuito impreso.
- 3b6e2834: La diapositiva afirma que `fp8` cuadruplica el throughput. El cuerpo de la página precisa que esa cifra es nominal y que los ejemplos de código no la miden.
- 48dc42ec: El original incluye `fp8` entre los formatos de menos de 8 bits y atribuye microescalado a ambos formatos. Se adopta la distinción del cuerpo de la página entre los factores de escala por tensor o por bloque en `fp8` y el microescalado por bloques en `fp4`.
- 47d2578c: Falso positivo del control numérico. «Por sentido» expresa «1-way» e indica que cada cifra corresponde a un solo sentido del enlace.
- 46abf130 y 64fb383f. La comparación de 24× usa 384 conductores de GDDR6X y 16 carriles de PCIe. El original llama «wires» a ambas unidades en la comparación final. La traducción mantiene la distinción y conserva las cifras.
- 211bd83a. El párrafo 48e46416 vincula la transferencia de 10 MB con 10 µs. La diapositiva explicita que corresponde al extremo inferior del intervalo de envío.
- fast-transformer.md, etapa 2a de JAX. El título inglés atribuye 1.45× a los productos matriciales y el título español del listado atribuye el factor al paso completo. La medición queda pendiente de cotejo porque las filas suministradas corresponden a Hardware.
