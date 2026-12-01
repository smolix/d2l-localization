<!--en:325423f8-->
# Transformers

<!--en:e785897f-->
En el :numref:`chap_attention` desarrollamos la capa de atención multicabeza (en inglés, multi-head attention), las codificaciones posicionales y las variantes de atención que admiten contextos largos. Sin embargo, la atención por sí sola es un operador de mezcla de tokens. Si apilamos capas de atención sin transformaciones no lineales por token, conexiones residuales ni normalización, no obtenemos una red profunda que podamos entrenar. En este capítulo integramos la atención en arquitecturas **Transformer** completas :cite:`Vaswani.Shazeer.Parmar.ea.2017`. Estudiamos cómo se entrenan, cómo se usan para atender solicitudes de inferencia y cómo se amplía su escala.

<!--en:2bb20a08-->
Empezamos por construir y entrenar desde cero una pila de bloques causales. En la :numref:`sec_transformer-block` combinamos la atención multicabeza con una red prealimentada por posición en un flujo residual (en inglés, residual stream) con normalización previa (en inglés, pre-norm). El bloque utiliza `RMSNorm` y `SwiGLU`. Veremos por qué escalar las proyecciones de salida residuales por $1/\sqrt{2L}$ y normalizar las consultas y las claves mantiene dentro de ciertos límites las normas de la señal y los logits de atención a lo largo de las capas. En la :numref:`sec_gpt` apilamos estos bloques causales entre los embeddings de tokens y un cabezal del modelo de lenguaje que comparte los pesos con los embeddings. Entrenamos un GPT byte a byte en WikiText-103 y lo comparamos con un modelo recurrente de referencia con un número similar de parámetros. Cargamos los pesos preentrenados de GPT-2 (`124M`) para examinar la temperatura de softmax y el muestreo entre los $k$ tokens más probables. Por último, identificamos la configuración que comparten los modelos de lenguaje de gran tamaño (en inglés, large language models, LLM) modernos de pesos abiertos (véase la :numref:`sec_modern-recipe`). La generación autorregresiva directa (en inglés, autoregressive generation) vuelve a calcular todo el prefijo en cada paso. Por eso, en la :numref:`sec_kv-cache` introducimos la caché de claves y valores, o caché KV (en inglés, key-value cache). Con el modelo roofline del hardware comparamos el prefill, limitado por cómputo, con la decodificación, limitada por el ancho de banda de la memoria. Reducimos el número de cabezas de claves y valores mediante la atención de consultas agrupadas (en inglés, grouped-query attention, GQA) y la atención de consulta múltiple (en inglés, multi-query attention, MQA). Con proyecciones de rango bajo de claves y valores reducimos el número de canales. Con ventanas deslizantes (en inglés, sliding windows) y sumideros de atención (en inglés, attention sinks) limitamos el número de posiciones que se guardan en caché.

<!--en:77ccb35a-->
No todas las tareas consisten en generar texto de forma causal. En la :numref:`sec_transformer` comparamos los decodificadores causales con los codificadores bidireccionales que se entrenan mediante el modelado de lenguaje enmascarado (en inglés, masked language modeling) :cite:`Devlin.Chang.Lee.ea.2018`. También los comparamos con arquitecturas de secuencia a secuencia en las que la atención cruzada (en inglés, cross-attention) conecta el codificador y el decodificador. Algunas de estas arquitecturas usan cuellos de botella latentes de tamaño fijo :cite:`Jaegle.Gimeno.Brock.ea.2021`. En la :numref:`sec_vision-transformer` aplicamos el codificador bidireccional directamente a imágenes. Para ello, proyectamos parches de píxeles sin solapamiento en embeddings de tokens :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`. Comparamos la estructura posicional 2D aprendida y la eficiencia en el uso de los datos con las de una ResNet de igual número de parámetros.

<!--en:fe1fa0b4-->
Por último, estudiamos el escalado y el cómputo condicional. En la :numref:`sec_scaling-laws` contamos los parámetros ($N \approx 12 L d^2$) y las operaciones de punto flotante (FLOPs) del entrenamiento ($C \approx 6 N D$). Entrenamos 15 modelos según una cuadrícula de tamaños de modelo y presupuestos de datos. A partir de los ajustes publicados de las leyes de potencias de Chinchilla :cite:`kaplan2020scaling,hoffmann2022training`, trazamos las curvas IsoFLOP y determinamos el reparto óptimo para el presupuesto de cómputo entre parámetros y tokens de entrenamiento. Explicamos por qué el costo de inferencia durante la vida útil del modelo orienta el preentrenamiento moderno hacia modelos más pequeños. Estos se entrenan con muchos más tokens por parámetro de los que indica el óptimo de Chinchilla. En la :numref:`sec_moe` desacoplamos la capacidad que dan los parámetros almacenados del número de operaciones de punto flotante por token. Para ello, sustituimos la red prealimentada densa por un conjunto de expertos que selecciona el enrutador :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017,fedus2022switch`. Comparamos el equilibrio de carga mediante una pérdida auxiliar con el control del sesgo del enrutador sin pérdida auxiliar :cite:`Wang.Gao.Zeng.ea.2024`. En la :numref:`sec_transformers-further-reading` repasamos otras propuestas sobre la ubicación de la normalización, la atención latente y la decodificación especulativa.

<!--en:e6c857bf-->
Transformers: de un bloque a las arquitecturas más avanzadas<br>**flujo residual · normalización previa y SwiGLU · GPT · caché KV y modelo roofline · codificadores y ViT · leyes de escalado · mezcla de expertos**

<!--en:296b0aa1-->
::: {.slide title="Por qué la atención por sí sola no basta"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:8fb6c38e-->
- **Falta de no linealidad por token:** Sin una red prealimentada por posición (FFN), las capas de atención apiladas no pueden construir características no lineales jerárquicas dentro del vector de cada token.

<!--en:5b46cad7-->
- **Inestabilidad al aumentar la profundidad y límites del ancho de banda:** Las redes profundas requieren flujos residuales con normalización previa. Durante la generación se leen de la memoria HBM los $12 L d^2$ pesos de los bloques y toda la caché KV.

<!--en:4068a1dd-->
::: {.slide title="Los cuatro pilares arquitectónicos del capítulo §{num:chap_transformers}"}

<!--en:c7d201c1-->
[Recorrido por las arquitecturas]{.kicker}

<!--en:253ff008-->
- **1. Construcción y entrenamiento (§§{sec_transformer-block}–§{num:sec_gpt}):** Normalización previa, `RMSNorm`, `QK-Norm`, escalado por $1/\sqrt{2L}$, `SwiGLU` y preentrenamiento de GPT con arquitectura de solo decodificador

<!--en:af465b30-->
- **2. Atención de solicitudes de inferencia y compresión (§{sec_kv-cache}):** Uso de la caché KV, análisis con el modelo roofline, GQA, MLA de rango bajo y sumideros de atención

<!--en:a69656bd-->
- **3. Reconfiguración y escalado (§§{sec_transformer}–§{num:sec_moe}):** Codificadores, atención cruzada, parches de ViT, leyes de escalado de Chinchilla y mezcla dispersa de expertos (MoE)

<!--en:bf119ab2-->
::: {.slide title="Benchmarks prácticos con una sola GPU en el capítulo §{num:chap_transformers}"}

<!--en:ff9e6bb1-->
[Ejemplos a lo largo del capítulo]{.kicker}

<!--en:b30403f7-->
- Cada mecanismo arquitectónico del capítulo se verifica con modelos reproducibles que se pueden entrenar o perfilar en minutos con una sola GPU:

<!--en:f8ebc089-->
- **Validación de extremo a extremo:** Desde el análisis de la inicialización en redes de 32 capas y el preentrenamiento byte a byte en WikiText-103 hasta el perfilado con el modelo roofline en una RTX 4090, una cuadrícula de escalado de 15 modelos y el enrutamiento en una mezcla de 8 expertos.

<!--en:9913bfa1-->
::: {.slide title="Del Transformer de 2017 a la configuración moderna"}

<!--en:688e3215-->
[La configuración moderna]{.kicker}

<!--en:aeced3fa-->
- Cada modelo de este capítulo es una instancia de un mismo constructor parametrizado. Su configuración predeterminada coincide con la de los LLM de vanguardia de pesos abiertos (`RMSNorm`, `RoPE`, `SwiGLU`, GQA/MLA, MoE).

<!--en:b3f79a21-->
- **A continuación (§{sec_transformer-block} El bloque Transformer):** Cómo la normalización previa a cada subcapa, `RMSNorm`, `QK-Norm` y `SwiGLU` evitan el colapso de los tokens y mantienen estables los gradientes a lo largo de las capas.
