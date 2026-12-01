# Notes on chapter_attention/multihead-attention.md#u02 (codex gpt-6.2-astra (low))

a10417bb — Se explicita que hay una capa lineal por tipo de proyección. La implementación usa capas distintas para consultas, claves y valores. Cada una calcula en bloque las proyecciones de sus cabezas.
97d83595 — El original describe los primeros $n/H$ tokens como tokens completos. Esto presupone que $n$ es divisible por $H$. Si no lo es, el bloque de la cabeza 0 termina dentro del vector de un token.
b08a16e8 — Se conserva «MSE relativo» porque la cota de la proposición se expresa respecto de la varianza total de los valores que se deben copiar.
9bf608b4 — El original presenta la asimetría como consecuencia de usar matrices distintas. La desigualdad entre las matrices permite que la matriz de puntuaciones sea asimétrica, pero no lo garantiza. La cota de la proyección compartida también puede seguir cumpliéndose en casos particulares.
60cddb2b — Una alerta para «stacked» sería un falso positivo. «Colocamos una junto a otra» expresa que las matrices se concatenan horizontalmente.
bd0eb6e6 y e79e3c2e — Una alerta para «span» sería un falso positivo. «Abarcan» traduce el verbo que indica cuántas coordenadas cubren las cabezas. La entrada «espacio generado» corresponde al sustantivo matemático.
bd0eb6e6 y 8c07284f — Una alerta para «return» sería un falso positivo. En el primer bloque, el error vuelve a un valor anterior. En el segundo, «devuelven» describe el resultado de una operación.
55b15d40, 1a3e9b40 y a2172bd7 — Una alerta para «target» sería un falso positivo. «Destino» identifica la secuencia de la que proceden las consultas en la atención cruzada.
- En `69f61a19` se explicitan las condiciones del ejemplo de «Alice gave Bob the book». La propiedad se aplica a la autoatención sin máscara ni información posicional, como se retoma en el repaso y en la página siguiente.
- En `656c96ac` y `cdfc0045` se precisa que la independencia respecto de $H$ corresponde al recuento principal. El costo adicional de la función softmax depende de $H$, como se explica en `8eea6b05`.
