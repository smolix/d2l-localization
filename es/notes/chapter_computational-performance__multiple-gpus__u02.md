# Notes on chapter_computational-performance/multiple-gpus.md#u02 (codex gpt-6.2-astra (low))

- 4955fec1: Falso positivo numérico. «Un solo número de punto flotante» conserva la cantidad de «1-float».
- 52a3b2b4, 81bfecd0: El original alterna entre «validation accuracy» y «test accuracy». El código obtiene los datos de `data.val`, los guarda en `test_data` y rotula el resultado como exactitud de prueba. Cada bloque conserva la denominación de su fuente.
- 2259d3b8: El original llama «per-call latency» a $c\alpha$. La latencia de una llamada es $\alpha$ y el producto es la latencia de inicio acumulada de las $c$ llamadas.
- 4a712844: El ancho de banda debe superar estrictamente el valor crítico para que haya aceleración. «Umbral» expresa esa condición. La abreviatura «M» se desarrolla como «millones» fuera de la fórmula.
- af35d421, 62688d4b: «64M» se desarrolla como «64 millones» en las consignas.
- e786ebde: El título inglés llama ancho de banda a β_link. La ecuación y el código lo definen como el inverso del ancho de banda, es decir, el tiempo de transferencia por byte.
- e844cf9e: Falso positivo numérico. «Un único valor de punto flotante» conserva la cantidad de «1-float».
- 4b5af0f2: Falso positivo del glosario. «Tamaño crítico del lote» es la denominación completa del concepto «critical batch size».
- 694faba1, 3dda73ed: «1B» se expresa como «mil millones» en el recuento de parámetros del GPT.
- En e997b6f6, b8ff765a y 1405e196, el inglés alterna «dispatch» y «launch» para el mismo tiempo del anfitrión. Se usa «tiempo de envío» para esa medición, de acuerdo con la decisión del capítulo.
- En 3664279c, se aplica «paralelismo de pipeline», la decisión registrada en Lecturas complementarias para el mismo sentido de «pipeline parallelism». El glosario aún recoge «paralelismo por etapas» como propuesta.
- En b7f6d050, los diez tensores de parámetros determinan el tamaño del intercambio. La operación se aplica a sus gradientes y los 247 KB corresponden a los bytes enviados por GPU en la prueba con dos GPU.
