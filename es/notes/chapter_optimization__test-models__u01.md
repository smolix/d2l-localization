# Notes on chapter_optimization/test-models.md#u01 (codex gpt-6.2-astra (low))

92b2a721, 1228b174, 1d5a9879, dab91ca2 y 744a2a8b: El código muestrea las posiciones iniciales con reemplazo. Las ventanas pueden repetirse o solaparse. El porcentaje compara el volumen procesado con el tamaño del corpus y no mide la fracción de bytes distintos. La traducción conserva el propósito de limitar la repetición y la memorización sin presentar ese propósito como una garantía de texto inédito ni de ausencia de sobreajuste.
85b3351e: El constructor descarga los fragmentos. La llamada posterior a `data.vocab.decode` decodifica los primeros bytes.
aea00d9d, c23d8e09 y c1da6721: La dispersión por filas puede darse en la tabla de tokens cuando el minilote no contiene todos los valores del byte. Cada ventana completa usa todas las filas de la tabla de posiciones. El recuento de apariciones determina el número de contribuciones al gradiente de cada fila, pero por sí solo no determina su magnitud.
7a6b8dd0: La forma $64 \times 7 \times 7$ incluye el eje de canales. La resolución espacial corresponde a los dos últimos ejes. La traducción distingue ambas magnitudes.
494e346f: El original agrupa las tres funciones bajo «factory closures». Solo `make_lm` y `sgd` crean el modelo y el optimizador. `new_seed` genera una semilla.
30e270a5 y c6f0da15: El cuerpo exige superar el umbral y la diapositiva admite la igualdad mediante $\ge$. Se conserva el criterio de cada bloque para que el editor pueda resolver la discrepancia.
f31c97d2: Falso positivo del glosario. «Seed variance» alude aquí a la variación de resultados entre semillas. El bloque no define ni calcula la varianza como estadístico.
12d364fc: El código inicializa por separado las tablas de embeddings de token y posición. La distribución indicada se aplica a esas inicializaciones. El tensor mostrado es la suma de los embeddings obtenidos por consulta.
162a45a9: Falso positivo del glosario para «layer». El código y el recuento muestran cuatro matrices por bloque Transformer. Muon ortogonaliza las actualizaciones de las matrices internas.
c1da6721: Los porcentajes se calculan sobre el total de parámetros de cada modelo. El $90.5\%$ de `TinyLM` corresponde a las matrices de proyección y excluye los embeddings.
00643857: El margen en nats se mide respecto a la pérdida que se obtiene con la tasa óptima, como aclara 665eaf1a.
bce57f3d: Las cifras son las diferencias entre el máximo y el mínimo observados con cinco semillas. La expresión inglesa «shift 5-seed ranges by» sugeriría un desplazamiento de los intervalos.
- 30e270a5, bce57f3d, c6f0da15, 4bb73f1f y 845f8f4b. Las diferencias y los umbrales de exactitud de FashionCNN se interpretan en puntos porcentuales, como muestra la resta de exactitudes del repaso. Se conserva la notación porcentual protegida del original.
- 30e270a5, c6f0da15, 557db4b6 y 4bb73f1f. «Significación» y «empate estadístico» designan el criterio operativo del protocolo. El umbral se fija con tres veces la amplitud observada entre semillas.
