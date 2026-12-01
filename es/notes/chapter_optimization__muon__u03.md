# Notes on chapter_optimization/muon.md#u03 (codex gpt-6.2-astra (low))

- 79bec545: El original llama gradiente ortogonalizado al paso $-\eta\mathbf{U}\mathbf{V}^\top$. La traducción distingue el gradiente ortogonalizado del paso en la dirección opuesta, conforme a la derivación de la sección.
- 79bec545: La referencia :eqref:`eq_muon-quintic` cambia de posición respecto a $\mathbf{U}\mathbf{V}^\top$ al presentar primero la operación y después su resultado. Ambos elementos se conservan literalmente.
- b648b5d9: El símbolo $\mathbf{M}$ precede al tamaño $m \times n$ conforme a la convención española de presentar primero el nombre de la matriz. Ambos elementos se conservan literalmente.
En 79bec545, se puede retirar la nota sobre el orden de la referencia porque la revisión restablece el orden de los tokens del original.
En el título de la diapositiva sobre máximo descenso en Muon, «Paso de máximo descenso espectral proporcional a −UVᵀ» concuerda con el minimizador de la :eqref:`eq_muon-spectral-step` que recoge el ejercicio 9a685631. En el original inglés, UVᵀ designa el gradiente ortogonalizado. Si el título presenta el paso completo, la expresión correspondiente es −ηUVᵀ.
