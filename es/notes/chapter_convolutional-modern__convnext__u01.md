# Notes on chapter_convolutional-modern/convnext.md#u01 (codex gpt-6.2-astra (medium))

- b3e0ff6f: «slices» es un verbo que describe cómo la etapa inicial divide la imagen en parches. La entrada «rebanada» corresponde al sustantivo que designa una porción de un array.
- 9e563797: la primera mención de «4.5» forma parte de «4.5 billion», que equivale a «4500 millones». La segunda conserva los «4.5 GFLOPs» del artículo.
- 6a1aeed8: «dense layer» designa aquí la convolución de 3 × 3 que combina todos los canales del cuello de botella de ResNet. «Convolución densa» la distingue de una capa totalmente conectada.
- b2d2e4e6, a72818cf, ce2447a8, 8e16de5b, 5433ef7d: los incrementos son diferencias entre dos porcentajes de exactitud. Se expresan en puntos porcentuales. El 46 % de la mejora total y el 50 % de los bloques sí son proporciones.
- 92a62e2a, 7b1301e4, c2f554c2: los incrementos de 0.7, 0.2 y 0.5 también son puntos porcentuales. En estos bloques, el signo de porcentaje pertenece a una expresión matemática protegida.
- 7f3fd738: eliminar dos activaciones aporta 0.7 puntos y eliminar dos normalizaciones aporta 0.1. Los 1.4 puntos incluyen además el cambio de BN a LN (0.1) y el submuestreo independiente (0.5).
745bfbf6, 90679531 y 629e58bd: el original cuenta MAC. Se desarrolla la sigla en la primera diapositiva y se conserva en los recuentos por píxel y por bloque. En 9e563797, el original cuenta «multiply-adds», de ahí «operaciones de multiplicación y suma».
