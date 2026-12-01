# Notes on chapter_computational-performance/hardware.md#u02 (codex gpt-6.2-astra (low))

- a146d685: El registro de la página da «dado» y «chip» para die en el mismo sentido. Se usa «dado», como en la explicación inmediatamente anterior sobre el área y el perímetro.
- a4e9d5bf: «Range» se refiere al rango dinámico de los valores representables. Se dice «similar» porque los formatos comparten la anchura del exponente y la distinta anchura de la mantisa afecta al máximo representable.
- b34b5278, 7695a731, 9b4c845f, 394a8301 y f3d02f2e: El registro da «punto de equilibrio» y «punto de transición» para ridge point en el mismo sentido. Se usa la decisión más reciente, «punto de transición», en toda la unidad.
- 878b1873, 6c670de2 y 445aee07: «1B» se expresa como «1000 millones». En 878b1873, la comparación con los 0.3 s de cómputo corresponde al traslado de gradientes en la estación de trabajo.
- 6f1cf57e: El aviso «numbers not found: 1» es un falso positivo. «Una sola secuencia» expresa la cantidad de «1 stream» y sigue la terminología fijada para la decodificación.
- ce62d29d: El original dice «any model». Se explicita «modelo denso» porque el límite supone la lectura de todos los pesos por token y el bloque c819778b explica la excepción de la mezcla de expertos.
- 394a8301: El punto de transición de 164 FLOP/byte se conserva tal como figura en el original. Corresponde al ancho de banda nominal de la tabla de especificaciones, mientras que 0.9 TB/s es el ancho de banda medido.
- d62d1ae2: «8B» se expresa como «8000 millones» para conservar la cantidad de parámetros.
- f3d02f2e: La fórmula protegida compara el costo energético de una lectura de DRAM con el de 500 operaciones de punto flotante. El rótulo «Perímetro y energía» da el contexto de esa comparación.
- 9eaa867a. El original afirma que el prefill alcanza el techo de cómputo. En el modelo roofline, eso requiere que la intensidad aritmética alcance o supere el punto de transición. Se conservó la afirmación del original para revisión editorial.
