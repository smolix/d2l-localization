# Notes on chapter_convolutional-modern/cnn-design.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:52 UTC)

- 147fcec6: El original atribuye a la entrada de todos los bloques la anchura de salida de la etapa. El primer bloque recibe la salida de la etapa anterior, que puede tener otra anchura. La fórmula de la anchura interna sí se aplica a todos los bloques.
- 147fcec6, 8799cfe4, 11e7c4b7: Las decisiones de la página dan «factor», «razón» y «relación» para el mismo cociente. Se unifican las dos denominaciones inglesas bajo «factor de compresión del cuello de botella», la forma de la definición inicial. Conviene extenderla a las demás unidades de la página.
- 543f804e, 148aec12, edc510e6: El recuento multiplica opciones de hiperparámetros antes de comprobar que la anchura interna sea divisible por la anchura de grupo. Es una cota superior del número de arquitecturas realizables.
- 543f804e: La última igualdad protegida mezcla la longitud de un lado con la forma de la cuadrícula. Al dividir 224 entre 32 se obtiene 7 por lado, lo que da una cuadrícula de 7 por 7. Conviene corregir la fórmula inglesa.
- 8799cfe4: Los puntos suspensivos de la fórmula protegida no indican por sí solos que solo se admiten potencias de dos. El cuerpo de la sección y el factor 6 del recuento confirman los seis valores posibles.
- 11e7c4b7, 6b19ae37: Los errores medios cambian ligeramente. La conservación de la CDF que describe el original es aproximada.
- 2817b177: La reducción de 16 a 10 es acumulada. Compartir el factor de compresión y la anchura de grupo elimina seis hiperparámetros libres. Las dos reglas de monotonía restringen sus valores.
