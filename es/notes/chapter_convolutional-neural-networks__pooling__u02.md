# Notes on chapter_convolutional-neural-networks/pooling.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:45 UTC)

- 7f76be93: El aviso sobre «initialization» es un falso positivo. «No hace falta inicializar ningún parámetro» expresa con un verbo la misma operación que «parameter initialization».
- 0bb2fdd0: El original llama al cero «elemento neutro» de la convolución. El cero es neutro para la suma y absorbente para la multiplicación. La traducción precisa que cada celda de relleno aporta cero a la suma ponderada.
- fd1bd384: La última igualdad del original mezcla una longitud con una forma bidimensional. La fórmula da 2 en cada eje y la salida tiene forma de 2 por 2. Se conserva la expresión matemática protegida.
- 942b6cee: El original habla de un único elemento máximo. Si varios elementos empatan en el máximo, los pesos límite se reparten entre ellos y la media ponderada sigue dando ese máximo.
