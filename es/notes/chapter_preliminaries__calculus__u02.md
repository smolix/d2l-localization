# Notes on chapter_preliminaries/calculus.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:14 UTC)

- 66674809: El aviso sobre «slice» es un falso positivo. Aquí se mide la pendiente de un corte de la superficie al variar una coordenada. «Rebanada» corresponde a la selección de una parte de un array o una secuencia.
- 825f904e, fc0740c9, 4d8c76bd: Las decisiones de la página recogen tanto «máximo ascenso» y «máximo descenso» como «ascenso más pronunciado» y «descenso más pronunciado». El resumen y el repaso siguen la terminología de la diapositiva sobre la geometría del gradiente.
- 2aa487b4: Para una función cuadrática, la diferencia central es exacta en aritmética exacta. En `float64` queda el error de redondeo, que depende del paso. La traducción presenta el épsilon de la máquina como orden de magnitud para el paso indicado.
- d457ddb3: El nombre de la matriz precede a sus dimensiones, según la convención española. En el último apartado conviene interpretar el mejor paso y el umbral de error como resultados del ensayo con la matriz y el vector elegidos. Para esta forma cuadrática, la diferencia central carece de error de truncamiento y el error relativo puede ser grande en una coordenada cuyo gradiente sea cercano a cero.
- f068524e: La pregunta inglesa solo menciona las pasadas hacia adelante. La segunda pregunta explicita ambos sentidos para que la comparación corresponda a la respuesta de 06c13fb1.
- bde749dc: En la columna «Forma», el original indica el número de evaluaciones de la función. Se conserva ese dato.
