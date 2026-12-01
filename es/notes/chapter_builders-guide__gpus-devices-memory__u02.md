# Notes on chapter_builders-guide/gpus-devices-memory.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:40 UTC)

- 6a1af672: «Trace» es un verbo cuyo sujeto son las mediciones. Estas muestran cómo cambia el uso de memoria. El aviso sobre «traza», la suma de los elementos diagonales de una matriz, es un falso positivo.
- 7e8d23b1: Se conserva el alias inglés «gradient checkpointing» al presentar los nombres de la técnica. Traducirlo como «guardado selectivo de gradientes» daría a entender que se guardan gradientes, cuando lo que se conserva son entradas de los segmentos.
- 617eb86b: «Layer» designa un nivel de la jerarquía de memoria. El aviso que pide «capa» en el sentido de capa de una red neuronal es un falso positivo.
- 0c208b2e: La diapositiva sitúa la creación de los momentos de Adam durante `backward`. El código y el texto de la sección la sitúan en el primer paso del optimizador. La traducción sigue esa secuencia.
- e0e66f5a: «8B» equivale a «8000 millones de parámetros». La cifra cambia de representación al expresar la cantidad en millones.
- 21797b75: La cota de memoria de activaciones supone que el tamaño de los segmentos crece como la raíz cuadrada del número de bloques. El ejemplo cumple esa condición con 16 bloques y segmentos de 4. Mantener fijo el tamaño en 4 al aumentar el número de bloques daría un crecimiento lineal.
