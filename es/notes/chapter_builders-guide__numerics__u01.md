# Notes on chapter_builders-guide/numerics.md#u01 (codex gpt-6.2-astra (medium))

- ccc19a83: El aviso por la ausencia del numeral 8 es un falso positivo. «8-billion-parameter» equivale a «de 8000 millones de parámetros».
- d29aceba: «Spans» indica qué valores toma el exponente. La acepción algebraica «espacio generado» no corresponde aquí. Se precisa también que bf16 y fp32 cubren las mismas escalas de valores normales, como se explica en e282682a.
- cfd77475: La separación indicada corresponde al lado superior de 1, donde se aplican los dos incrementos. Se circunscribe la condición estricta al peso inicial de 1. Con desempate al par, una actualización de exactamente medio paso se redondea a 1 desde ambos lados. Para otros pesos, el empate puede resolverse a favor del vecino.
- e282682a: «Truncates» describe aquí el reparto de bits. Una conversión de fp32 a bf16 puede redondear la mantisa. «Exact dynamic range» también requiere precisión: coinciden los intervalos de exponentes normales, pero difieren el mayor valor finito y el menor subnormal positivo.
- 8ed7d580: Se conservan las cifras del original y se identifican como aproximaciones. Desde 1, los umbrales exactos son 0.00390625 al sumar y 0.001953125 al restar. En particular, una disminución ligeramente inferior a 0.0020 puede superar el umbral exacto.
41b1e754 y 3c2484d6: 65 504 es el mayor valor finito de fp16. Con redondeo al más cercano y desempate al par, algunos valores superiores aún se redondean a 65 504. El desbordamiento a infinito se produce a partir de 65 520 para valores positivos.
