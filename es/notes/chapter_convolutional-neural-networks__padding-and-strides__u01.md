# Notes on chapter_convolutional-neural-networks/padding-and-strides.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:45 UTC)

- 2a517bb8, 3bb2a0d7: El 30 % del original es una aproximación. Al pasar de 240 a 200 píxeles por eje, la pérdida de área es de aproximadamente el 30.6 %.
- 12bf77dd: La equivalencia se refiere al tamaño de salida que produce el relleno simétrico. El original compara ese tamaño con la cantidad de relleno.
- 4eb9a971: El aviso por la ausencia de la cifra «1» es un falso positivo. «Una sola ventana» conserva la cantidad y el énfasis de «only 1 window».
- 6d4d3d27: El recuento de ventanas demuestra que los píxeles del margen participan en menos cálculos. Por sí solo no demuestra que su influencia disminuya exponencialmente con la profundidad. Conviene revisar esta afirmación del original.
- e66b8254: El factor de ahorro es aproximado por el redondeo del número de posiciones válidas en cada eje, tal como indica el texto principal.
