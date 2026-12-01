# Notes on chapter_recurrent-modern/matrix-state.md#u02 (codex gpt-6.2-astra (low))

8c2f15ff. La fórmula acota la esperanza del cuadrado de la interferencia, como precisa el ejercicio citado. La traducción explicita la magnitud.
d5b3a7c5. El original atribuye rango uno a todos los bloques fuera de la diagonal de la máscara. La figura y el ejercicio confirman que la afirmación se aplica a los bloques bajo la diagonal. Los bloques superiores tienen rango cero por causalidad.
d5b3a7c5, 3d0629df, 676da4f0, 3047b8ac, 924f9621, 1260dfe1, be75fd21, 969fb426, 43fb5364, a2fecba2, cc29b9e4, 0af3e80b, 3245cd82, 793b0633, 3b09942a y de2f4c6a. Las decisiones previas ofrecen «bloque» y «segmento» para la partición de la secuencia. Se adopta «segmento» para los tramos de la secuencia y «bloque» para las submatrices, de acuerdo con las diapositivas sobre la estructura semiseparable.
d6b11775, 385f4e66, a66ce3e5 y 7809603f. Cambiar el número de cabezas cambia el número de salidas y sesgos de la proyección de decaimiento. La traducción expresa que el ancho es fijo y que los recuentos totales son casi idénticos, como indican el cuerpo y el texto de la diapositiva.
18be78bc y 9f5fb2eb. El aumento de exactitud de $\sim 0.50$ a $\sim 0.75$ se mide con 64 pares. La duplicación aproximada del número de pares a exactitud fija se presenta como una comparación distinta de las curvas. En 9f5fb2eb se conserva que no se añaden parámetros entrenables, ya que pasar de 8 a 4 cabezas reduce ligeramente su número.
956f11f4. La inicialización distribuye uniformemente los logaritmos de las escalas temporales. Los factores de decaimiento se calculan a partir de esas escalas, de modo que la traducción atribuye la distribución a la magnitud que se inicializa.
3b09942a. Los recuentos binarios corresponden a 64 MiB y 2 MiB. Se conserva «MB» dentro de las fórmulas protegidas.
cd63b668. Las decisiones anteriores ofrecen «libro de códigos» y «diccionario de códigos». Se adopta la segunda forma, que ya se definió en el cuerpo de la página.
8c2f15ff. Una coincidencia de glosario con «span» en el sentido de espacio generado sería un falso positivo. Aquí designa un tramo de la secuencia.
500c3b18. Una coincidencia con «fold» en el sentido de pliegue de validación cruzada sería un falso positivo. Aquí se habla de combinar y volver a separar ejes de un tensor.
1110dfe7, 83e54df0, 18be78bc, 691c7277, 5645bf42 y 9f5fb2eb. Una exigencia de «exhaustividad» para «recall» sería un falso positivo. En estos bloques se mide la recuperación correcta de valores asociados a claves.
25d350da y 1102ea04. Una coincidencia con «return» en el sentido de retorno del aprendizaje por refuerzo o rendimiento de una inversión sería un falso positivo. Aquí «returns» indica qué resultado se obtiene al consultar la memoria.
1110dfe7. Si el comprobador advierte sobre 2000 o 1024, ambos conservan las cantidades de «2,000» y «1,024». La guía española omite el separador en números de cuatro cifras.
- 5922a188 y 793b0633. Se antepone la expresión que identifica la matriz a su tamaño, conforme al orden del español. El comprobador puede advertir sobre el orden de los dos elementos matemáticos.
- 1102ea04. Se coloca $\mathbf{v}^{\text{new}}$ junto a «un nuevo valor» para que el símbolo identifique el valor que se escribe.
- 2313cf0b y a4f0b65c. El ejemplo del cuerpo usa el intervalo de identificadores `4..515` para las claves y la diapositiva indica $128$ claves posibles. Conviene comprobar si la diapositiva describe un subconjunto experimental.
