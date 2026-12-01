# Notes on chapter_convolutional-modern/blocks.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:52 UTC)

- c53876b3: El aviso sobre «7.5» se debe a la conversión de «7.5 billion» a «7500 millones». Ambas expresiones designan el mismo número de operaciones por imagen.
- 73437086: El aviso sobre «128» es un falso positivo. «128.8M» figura en español como «128.8 millones», con el valor decimal completo.
- 0eb07bd0: El numeral «1» se expresa como «una sola» en referencia a una activación ReLU.
- 202e9168: Las dos tuplas indican el número de convoluciones de cada bloque. En el código, cada elemento de `arch` incluye además el número de canales de salida.
- 47015710: «Halving channel widths fourfold» mezcla dos factores de reducción. Al comparar los canales de cada bloque con los de VGG-11, se comprueba que la variante conserva la cuarta parte.
