# Notes on chapter_recurrent-modern/mamba.md#u02 (codex gpt-6.2-astra (low))

2a4d0b44, bd861032: El original cuenta «fillers». `copy_batch` sustituye cuatro tokens de relleno por símbolos marcados dentro del tramo indicado. La traducción expresa el número de posiciones, de acuerdo con el código y con el ejercicio.
26e52489: «Each earlier position» podría sugerir que se excluye el primer token de consulta. La suma y el código incluyen la posición $T$, por lo que la traducción sigue la desigualdad $s \le T$.
6a43e6bd, cb5123e9, 350b591a: La proporción se calcula como la suma de las normas de las contribuciones en las ventanas dividida por la suma de las normas en todas las posiciones. Mide la proporción de la contribución total según esa definición.
dd011d86, 094e1515: El original llama «token de relleno» al token inmediatamente anterior al símbolo. El código excluye los símbolos en la posición inicial, pero admite símbolos contiguos. En ese caso el denominador corresponde a otro símbolo.
b5f6e63a: Con pasos de aproximadamente $10^{-5}$, la recurrencia admite un decaimiento y una escritura pequeños. La traducción conserva esa aproximación.
e093d374, 350b591a: El porcentaje se refiere a la unión de las cuatro ventanas. El $1.6\%$ de 350b591a es el valor redondeado que muestra el código para el ejemplo.
f22b1e91: «Final forward states» se refiere a la secuencia completa de estados devuelta por el barrido hacia adelante, como muestra `ctx.save_for_backward(a, h)`.
ce92a697: Si el glosario marca «returns», es un falso positivo. La proyección recupera la anchura original.
ac9e82df, 0d92956e: Si el glosario marca «count» o «parameter-matched», la equivalencia se expresa con «número de parámetros» conforme a la entrada compuesta. El valor $3.99\textrm{M}$ del párrafo y el valor $3.99\text{M}$ de la diapositiva conservan su notación original.
26e52489, ca84bbf6, 72084a19: «Query token» significa «token de consulta». En 72084a19, «queried by» se traduce con el verbo «consultar». Ninguno de estos usos requiere el término para un vector de consulta de atención.
5c336082: «Ancho del modelo» sigue la entrada específica «model width». «Anchura 4» se refiere a la convolución.
bd861032: Si el glosario marca «scores», es un falso positivo. El verbo introduce una medida de exactitud y se traduce como «alcanza una exactitud».
- 72084a19 aplica «entrenamiento por segmentos» al remitir a Recurrencias con estado matricial. Los productos de matrices describen las operaciones del método.
- 86e36aea presenta el entrenamiento de ambas variantes como parte de la misma comparación. El original no especifica que las ejecuciones sean simultáneas.
