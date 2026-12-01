# Notes on chapter_convolutional-modern/convnext.md#u02 (codex gpt-6.2-astra (medium))

- fb403840: El aviso «numbers not found: 3» es un falso positivo. «3.35 millones» conserva el valor de «3.35M» y «tres pasos» corresponde a «three cumulative steps».
- fa3d9c60, ae3af592, a17b64a1, 9cdffe32: El registro contiene dos traducciones de «layer scale». Se unifica el término como «factor de escala de capa». En 9cdffe32, el valor indicado es el inicial, ya que el factor es entrenable.
- a3efe332, cfd6719c: Las dos decisiones sobre «mixin» designaban el mismo tipo de clase. Se conserva «clase de mezcla», con la glosa inglesa en la primera mención del texto.
- da372328: El intervalo de filas del original incluye literalmente el cambio de etapa inicial. El código conserva la etapa inicial de ResNet en este paso y la sustituye en el último. La ganancia de +3.0 también excluye ese cambio.
- fa318c3e: La comparación de la página es con Swin-T. Los 2.7 puntos representan cerca del 52 % de la diferencia entre 76.1 % y 81.3 %, y cerca del 46 % de la mejora total hasta el 82.0 % de ConvNeXt. «Cerca de la mitad» conserva la comparación sin indicar que la fracción es inferior a la mitad.
- fef1ccdc: El orden de los dos últimos fragmentos matemáticos cambia para que «las dos capas» sea el sujeto de «requieren juntas» y quede claro que el recuento corresponde a la suma de ambas.
