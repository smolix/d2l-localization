# Notes on chapter_convolutional-modern/training-recipes.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:52 UTC)

- cf9543d0: El mínimo teórico corresponde a la pérdida calculada con valores objetivo suavizados. Se aclara el referente del paréntesis inglés.
- 6dcbe7d2: La caída de exactitud en el estudio citado se mide en puntos porcentuales. Se precisa «caída absoluta» para conservar la expresión matemática protegida. La relación lineal se refiere a las exactitudes en los dos conjuntos.
- d3cba3a4: Se explicita «error top-1» porque el límite inferior que impone la ambigüedad entre etiquetas corresponde al error.
- 7e314645: El original dice «más de un tercio», pero 12.7 épocas de un total de 45 representan aproximadamente el 28.2 %. Se conserva «algo más de una cuarta parte».
- 82cac13a: La ecuación de mezcla de imágenes solo describe Mixup. CutMix sustituye un parche rectangular. La ecuación de las etiquetas se aplica a ambos métodos y, en CutMix, el coeficiente corresponde a la fracción de área conservada.
