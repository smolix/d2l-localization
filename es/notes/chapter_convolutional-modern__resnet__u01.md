# Notes on chapter_convolutional-modern/resnet.md#u01 (codex gpt-6.2-astra (medium))

- d7c8289b: El aviso sobre «initialization» es un falso positivo. «Al inicializar en 0» expresa la operación y conserva su valor. Anular la rama residual recupera la entrada no negativa solo en los bloques con conexión de identidad. En los demás se aplica la proyección del atajo.
- 19a9f8bd: El original llama «escala» a ambos parámetros. En la normalización por lotes, el primero es la escala y el segundo es el desplazamiento.
- 958253b1: «Additive identity» designa aquí la matriz identidad que aparece como sumando en la matriz jacobiana. El elemento neutro de la suma de matrices sería la matriz cero.
- 878951c7: La rama residual se anula en ambas variantes del bloque. Recuperar la entrada no negativa requiere una conexión de identidad.
- 9205c011 y 87f897b9. La afirmación del original sobre la identidad requiere precisar el modo de la normalización por lotes. Con estadísticas fijas, la escala y el desplazamiento pueden compensar la normalización. Durante el entrenamiento, las estadísticas dependen del minilote y unos parámetros fijos no garantizan la identidad para cualquier minilote.
- El encabezado «Plain and Residual Networks Compared» figura en el índice de títulos y carece de ancla en esta unidad. En la unidad que contiene el encabezado corresponde «Comparación entre redes sin atajos y redes residuales».
