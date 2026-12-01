<!--en:6d566a4e-->
# Atención de solicitudes de inferencia

<!--en:d8564eaf-->
Los modelos de lenguaje de este libro generaron texto en un cuaderno de
Jupyter, un prompt a la vez, para quien ejecutaba la celda. Supongamos ahora
que cien colegas envían solicitudes al mismo modelo de lenguaje cuando les
conviene. Si la GPU las responde una tras otra a razón de dos segundos cada
una, el último colega espera más de tres minutos. ¿Qué debe cambiar entre
invocar un modelo y atender solicitudes de inferencia con él?

<!--en:4b845d92-->
La atención de solicitudes de inferencia hace que un solo acelerador trabaje
en muchas peticiones a la vez. Para generar un token se leen de la memoria
los pesos y la caché de claves y valores (:numref:`sec_hardware_buyers`).
Todas las solicitudes comparten los pesos, de modo que un motor que hace
avanzar muchas solicitudes en el mismo paso lee los pesos una sola vez para
todas ellas, siempre que la memoria albergue la caché de cada solicitud
activa. Comenzamos por las cifras de latencia que perciben los usuarios,
repasamos los motores locales y de servidor a noviembre de 2026 y explicamos
las técnicas que los hacen rápidos.

<!--en:8e52e143-->
## Cargas de trabajo y métricas de latencia

<!--en:94a4c9ff-->
Quien usa un asistente de chat percibe dos demoras: la espera hasta que
aparece la primera palabra y el ritmo de las palabras siguientes. La primera
es el **tiempo hasta el primer token** (en inglés, time to first token,
TTFT), medido desde la llegada de la solicitud. En un servidor inactivo está
dominado por el *prefill*, que procesa todos los tokens del prompt en
paralelo y está limitado por cómputo. La segunda es el **tiempo por token de
salida** (en inglés, time per output token, TPOT), dominado por la
*decodificación*, que produce un token por secuencia y paso y está limitada
por el ancho de banda de memoria. El throughput, es decir, los tokens por
segundo sumados entre todos los usuarios, presenta un compromiso frente a
ambas métricas.

<!--en:776644ad-->
![El prefill del prompt es paralelo y suele requerir mucho cómputo; la decodificación autorregresiva avanza un token por secuencia y exige un intenso movimiento de memoria.](../img/tools-prefill-decode.svg)

<!--en:bb6f6412-->
Qué cifras importan depende de la carga de trabajo, y esta determina la
herramienta:

<!--en:112f3221-->
:Cargas de trabajo de atención de solicitudes de inferencia y puntos de partida de ejemplo (a noviembre de 2026)

<!--en:8d76a1b1-->
| Carga de trabajo | Objetivo de optimización | Punto de partida |

<!--en:763f96de-->
| Asistente personal en la propia computadora | simplicidad, privacidad | Ollama / LM Studio (llama.cpp), MLX en Mac |

<!--en:4f415ada-->
| Evaluación por lotes sin conexión | throughput por dólar | Modo sin conexión de vLLM |

<!--en:10d53be5-->
| API de una sola aplicación | operabilidad | vLLM detrás de un pequeño proxy autenticado |

<!--en:72e8b470-->
| Servicio multiusuario o de agentes | goodput bajo un SLO | vLLM o SGLang y, a gran escala, NVIDIA Dynamo |

<!--en:1776ee70-->
| Máximo throughput en una flota fija de NVIDIA | throughput por GPU | TensorRT-LLM |

<!--en:179436d5-->
Un objetivo de nivel de servicio (en inglés, service level objective, SLO)
fija una meta de latencia, como un TTFT inferior a 1 s. El *goodput*, es
decir, la tasa de solicitudes completadas que además cumplieron su meta, es
la métrica de producción. La sobrecarga puede elevar el throughput bruto
mientras el goodput se desploma, porque las solicitudes hacen cola hasta
incumplir sus objetivos.

<!--en:f9145fc0-->
## Atención local de solicitudes de inferencia

<!--en:8aed1fd9-->
En una computadora portátil o una estación de trabajo con un solo usuario,
las preguntas son si el modelo cabe en memoria y con qué rapidez responde.
Muchas herramientas de inferencia local usan **llama.cpp** y su formato de
archivo **GGUF**, y los repositorios de la comunidad suelen publicar
conversiones a GGUF de modelos de pesos abiertos. Por lo general, se accede
a llama.cpp mediante un envoltorio (en inglés, wrapper):

<!--en:aff32ff0-->
* **Ollama** se apoya en llama.cpp y, en procesadores Apple Silicon, también
  en MLX. `ollama run qwen3:8b` descarga, almacena en caché y pone en
  servicio un modelo con una API compatible con OpenAI en
  `http://localhost:11434/v1`.

<!--en:3137bd3e-->
* **LM Studio** ofrece los mismos motores tras una interfaz gráfica, con
  control sobre qué parte del modelo se traslada a la GPU.

<!--en:ea40b5fd-->
* **MLX** es el framework de arrays de Apple. Su paquete `mlx-lm` ejecuta
  modelos y les aplica ajuste fino en Apple Silicon, y la organización
  `mlx-community` en Hugging Face publica miles de modelos convertidos.

<!--en:7bed0d9f-->
Entre las cuantizaciones GGUF habituales figuran `Q4_K_M` (unos 4.9 bits por
peso), `Q5_K_M` (unos 5.7) y `Q8_0` (unos 8.5). Para los 8200 millones de
parámetros de Qwen3-8B, `Q4_K_M` arroja $8.2 \times 10^9 \times 4.9 / 8
\approx 5.0$ GB, cifra cercana a los 5.2 GB de la descarga de `qwen3:8b` en
Ollama. Los 4.9 bits se midieron en Llama 3.1 8B, y `Q4_K_M` mantiene una
proporción de tensores, dependiente del modelo, en mayor precisión. La caché
de un contexto completo de 32 768 tokens en bf16 añade casi otro tanto. Los
formatos con más bits suelen conservar mejor la calidad; mida el efecto en
su propia tarea. La velocidad de decodificación es como máximo el ancho de
banda de memoria dividido entre los bytes leídos por token, de modo que cada
bit adicional cuesta tanto velocidad como memoria. Una regla habitual
consiste en elegir el modelo más grande cuyos pesos cuantizados quepan en
memoria con margen para la caché y, después, el formato con más bits que
siga cabiendo.

<!--en:ba7a933e-->
## Motores de servidor

<!--en:2dd63b8c-->
### Motores de código abierto y de NVIDIA

<!--en:518ac29a-->
Un servidor compartido necesita un motor que planifique las solicitudes de
forma conjunta. Para un servidor GPU de código abierto, **vLLM** ofrece
procesamiento por lotes continuo (en inglés, continuous batching), gestión
paginada de la caché KV, almacenamiento en caché de prefijos (en inglés,
prefix caching), paralelismo de tensores, compatibilidad con modelos
cuantizados y un servidor compatible con OpenAI en un solo comando:

<!--en:4c2eaadf-->
**SGLang** es su homólogo más cercano. Su mecanismo *RadixAttention*
:cite:`Zheng.Yin.Xie.ea.2024` guarda las claves y los valores en caché
dentro de un árbol radix compartido entre solicitudes, lo que resulta útil
cuando muchas solicitudes comparten prefijos largos: conversaciones con un
prompt de sistema, recuperación sobre los mismos documentos o árboles de
llamadas de agentes. Ambos proyectos evolucionan con rapidez y admiten
varios backends de aceleradores; evalúe ambos con sus propias distribuciones
de longitud de prompt y concurrencia antes de elegir uno.

<!--en:469cf17d-->
Las herramientas de NVIDIA cambian portabilidad por optimización
específica para el hardware. **TensorRT-LLM** ejecuta modelos sobre PyTorch con
kernels optimizados por NVIDIA, lo que puede mejorar el throughput en
régimen estacionario a cambio de una configuración más compleja. **Dynamo**
coordina muchas GPU y nodos, con vLLM, SGLang o TensorRT-LLM como motores
subyacentes. Ejecuta el prefill y la decodificación en grupos separados de
GPU y encamina cada solicitud según la carga de cada nodo de trabajo y la
fracción del prefijo que ya tenga en caché. Estas herramientas cobran
importancia a escala de centro de datos; con unas pocas GPU, resulta más
sencillo usar solo vLLM o SGLang.

<!--en:70576e59-->
### Una API de cliente común

<!--en:31d9815b-->
Una aplicación no debería tener que reescribirse al pasar de una computadora
portátil a un servidor. Muchas de estas herramientas implementan la API de
completado de chat de OpenAI, por lo que el mismo código cliente puede
apuntar a una instancia local de Ollama, a un servidor vLLM propio o a un
proveedor comercial con solo cambiar la URL base y el nombre del modelo:

<!--en:9bc909dd-->
Los servidores que aceptan las mismas solicitudes pueden responderlas de
manera distinta: varían la tokenización, los valores predeterminados de
muestreo, la compatibilidad con salidas estructuradas, el comportamiento del
envío en flujo continuo y el conteo de tokens. Mantenga una pequeña prueba
de conformidad y vuelva a ejecutarla antes de cambiar de motor.

<!--en:d7830a37-->
## Técnicas de los motores

<!--en:fd3ff5d4-->
Cuatro técnicas combinables explican gran parte de la velocidad de estos
motores.

<!--en:a5e13069-->
**Procesamiento por lotes continuo.** Un lote estático espera a su miembro
más lento. El procesamiento por lotes continuo admite nuevas solicitudes y
retira las terminadas entre pasos de decodificación, de modo que mantiene el
lote casi lleno:

<!--en:62053be5-->
![Dos ranuras de lote que atienden solicitudes de 5, 2, 7 y 3 tokens de salida, como en el planificador de ejemplo de abajo. El procesamiento por lotes estático rellena cada lote hasta la longitud de su miembro más largo; el procesamiento por lotes continuo vuelve a ocupar una ranura libre en el paso siguiente y termina en 9 pasos en lugar de 12.](../img/tools-continuous-batching.svg)

<!--en:08e1a195-->
El planificador de ejemplo siguiente resume la idea en pocas líneas. El
ejercicio :exref:`ex_model-serving-arrivals` lo amplía con tiempos de
llegada y un presupuesto de memoria:

<!--en:142f2586-->
**Caché KV paginada.** La caché de claves y valores de cada secuencia activa
crece con su longitud. PagedAttention de vLLM :cite:`Kwon.Li.Zhuang.ea.2023`
reserva memoria para ella en bloques de tamaño fijo, como la memoria
virtual, y así elimina casi por completo la fragmentación que antes limitaba
el tamaño del lote. De ahí se deriva la planificación de capacidad: la
memoria de la GPU debe albergar los pesos *más* la caché de cada secuencia
concurrente. Un modelo que cabe para una sola solicitud puede, por tanto,
superar la memoria disponible con una concurrencia elevada.

<!--en:ce8ea209-->
**Almacenamiento en caché de prefijos.** Cuando dos solicitudes comparten un
prefijo tokenizado (el mismo prompt de sistema o el mismo documento), sus
claves y valores en caché se pueden calcular una sola vez y reutilizar:

<!--en:fd767b0c-->
![Una caché de prefijos reutiliza el estado KV solo cuando coinciden los prefijos tokenizados y luego calcula el sufijo propio de cada solicitud.](../img/tools-prefix-cache.svg)

<!--en:a9671e2b-->
Algunas API comerciales cobran menos por los tokens de entrada almacenados
en caché, con reglas que varían según el proveedor. Colocar el contenido
compartido y estable antes de la parte variable de un prompt ahorra así
dinero además de tiempo de prefill.

<!--en:761e9843-->
**Decodificación especulativa y cuantización.** Un pequeño modelo borrador
propone varios tokens y el modelo objetivo los verifica en una sola pasada
en paralelo. Esto acelera la decodificación cuando se acepta la mayoría de
las propuestas y conserva la distribución objetivo. La cuantización reduce
los bytes leídos durante la decodificación: menos bytes por peso
proporcionan más tokens por segundo, hasta que la calidad se degrada con
las anchuras de bits más bajas. Los Tensor Core recientes de NVIDIA admiten
FP8 (desde las generaciones Hopper y Ada) y NVFP4 (desde Blackwell), y vLLM
y SGLang también cargan pesos AWQ de 4 bits. Los formatos GGUF desempeñan la
misma función en local.

<!--en:b10e1541-->
## Operaciones

<!--en:f5398fb9-->
Un motor que escucha en un puerto todavía carece de los controles que necesita un servicio compartido. Coloque la autenticación, TLS y los límites de tasa en un proxy delante del motor y no exponga directamente su puerto. El control de admisión debe rechazar o encolar las solicitudes *antes* de que se agote la memoria, no tras un error por falta de memoria. Propague las cancelaciones de los clientes para que las generaciones abandonadas dejen de consumir cómputo. Mida el TTFT, el TPOT y la latencia de extremo a extremo mediante los percentiles p50 y p95 bajo patrones de llegada realistas, no como promedios con un bucle cerrado de clientes. Evite registrar los prompts sin procesar de forma predeterminada. Fije conjuntamente las versiones del modelo, del tokenizador, de la cuantización y del motor: un servidor más rápido que responde de otra manera es un sistema distinto, así que condicione los despliegues tanto a la calidad en la tarea como a la latencia.

<!--en:e0a2b9d7-->
Ahora ya puede estimar si un modelo y las cachés de sus usuarios caben en una tarjeta, así como qué motor probar primero. Queda abierta la cuestión de cómo debe admitir y ordenar las solicitudes un servidor bajo carga; los simuladores de los ejercicios exploran este problema.

<!--en:30ac03ff-->
## Resumen

<!--en:bcb43b23-->
La latencia en la atención de solicitudes de inferencia se divide en el prefill limitado por cómputo, que determina el tiempo hasta el primer token (TTFT), y la decodificación limitada por ancho de banda, que determina el tiempo por token de salida (TPOT); conviene elegir el motor según la carga de trabajo, desde Ollama, LM Studio o MLX en local hasta vLLM o SGLang para servicios compartidos y TensorRT-LLM con Dynamo en grandes flotas de NVIDIA. La cuantización en formatos GGUF en local y en AWQ, FP8 o NVFP4 en servidores convierte los bytes ahorrados en los pesos directamente en una generación de tokens más rápida, hasta que la calidad se degrada con las anchuras de bits más bajas. Los motores modernos combinan el procesamiento por lotes continuo, las cachés KV paginadas, el almacenamiento en caché de prefijos y la decodificación especulativa, mientras que el orden del prompt en el cliente determina cuánto estado de prefijo se puede reutilizar. Aunque la API de completado de chat compatible con OpenAI mantiene portátil el código cliente entre servidores locales y en la nube, las sutiles diferencias de comportamiento siguen justificando una pequeña prueba de conformidad antes de cambiar de motor. Por último, la capacidad de memoria debe alojar los pesos del modelo junto con la caché KV de cada usuario concurrente, y los despliegues en producción requieren control de admisión, propagación de cancelaciones de clientes, supervisión de la latencia de cola y versiones fijadas conjuntamente para el modelo y el motor.

<!--en:2294243a-->
## Ejercicios

<!--en:6088e58b-->
1. **Límites del tamaño del lote.** El comando `vllm serve Qwen/Qwen3-8B` despliega un modelo con $L = 36$ capas y $H_\textrm{kv} = 8$ cabezas de claves y valores de dimensión $d_h = 128$, cuyos pesos en bf16 ocupan $B_w = 16.4$ GB. Su caché también se almacena en bf16. Despliéguelo en una H100 SXM, cuyo ancho de banda de memoria es $\beta = 3.35$ TB/s y cuya tasa densa en bf16 es de 989 TFLOP/s (:numref:`tab_gpu_specs`). Un paso de decodificación lee los pesos una vez para todo el lote y la caché de cada secuencia activa. Para $b$ secuencias que mantienen cada una $n$ tokens en caché, el paso, y por tanto el tiempo por token de salida de cada secuencia, tarda aproximadamente

   $$t(b) = \frac{B_w + b\, n\, B_\textrm{kv}}{\beta},$$

   donde $B_\textrm{kv}$ es el tamaño de la caché por token.
    1. Cada capa almacena un vector de clave y uno de valor por cada cabeza de claves y valores y token, de modo que $B_\textrm{kv} = 2 \cdot L \cdot H_\textrm{kv} \cdot d_h \cdot (\textrm{bytes per element})$ (:numref:`sec_kv-cache`). Calcule $B_\textrm{kv}$. Evalúe el TPOT y el throughput $b / t(b)$ en $n = 2048$ para $b \in \{1, 8, 64, 256\}$. ¿A qué valor tiende el throughput a medida que crece $b$, y qué término de $t(b)$ lo determina? Cuente 2 operaciones de punto flotante por parámetro y token para los 8200 millones de parámetros, y compruebe con la tasa en bf16 que el paso en $b = 256$ sigue limitado por el tráfico de memoria.
    1. Un servicio interactivo promete un TPOT de como máximo 20 ms. ¿Cuál es el lote más grande que puede ejecutar? ¿Qué lote elegiría en cambio una tarea de evaluación sin conexión de la :numref:`tab_serving_workloads`, y por qué?
    1. Suponga que el motor utiliza 72 GB de la tarjeta para los pesos y la caché, y que las secuencias contienen 2048 tokens en promedio. Antes de las cachés paginadas, los servidores reservaban una región contigua por solicitud para su longitud máxima. ¿Cuántas secuencias caben cuando cada una reserva el `--max-model-len` de 32 768 tokens? ¿Qué fracción de la caché reservada contiene entonces estados de tokens? :citet:`Kwon.Li.Zhuang.ea.2023` midieron entre un 20.4 % y un 38.2 % en sistemas de este tipo. ¿Por qué es menor su fracción? ¿Cuántas secuencias caben cuando la caché se asigna en bloques de 16 tokens? Acote la memoria que desperdician los bloques parcialmente llenos.
    1. ¿Qué límite fija el lote del servicio interactivo bajo cada uno de los dos esquemas de asignación: la memoria o el objetivo de TPOT?
   :exlabel:`ex_model-serving-batch-limits`

<!--en:20d06a0f-->
1. [code] **Prueba de conformidad.** La :numref:`subsec_model-serving-contract` recomienda una pequeña prueba de conformidad antes de cambiar de motor.
    1. Escriba una función `conformance(base_url, model)` con el cliente `openai` de la :numref:`subsec_model-serving-contract` que ejecute cuatro comprobaciones e informe cuáles se superan. Cada comprobación exige también un `content` no vacío. En primer lugar, dos solicitudes idénticas con temperatura 0 devuelven el mismo texto. En segundo lugar, una solicitud con `max_tokens=8` termina con `finish_reason` igual a `"length"` e indica como máximo 8 tokens de completado en `usage`. En tercer lugar, una solicitud que pide al modelo contar del 1 al 20 con `stop=["7"]` devuelve texto sin el dígito 7. En cuarto lugar, una solicitud en flujo continuo con temperatura 0 y `stream_options={"include_usage": True}` produce fragmentos cuyo contenido concatenado y cuyo `usage` final coinciden con los de la misma solicitud sin flujo continuo. Ejecute la prueba contra Ollama con un modelo pequeño como `qwen3:0.6b`, que se ejecuta en CPU, y contra un segundo servidor compatible con OpenAI de su elección. ¿Qué comprobaciones fallan y por qué?
    1. En un servidor vLLM, la primera comprobación se supera mientras el servidor está inactivo y falla ocasionalmente cuando otros clientes le envían solicitudes. Con temperatura 0 no hay muestreo. Explique el fallo.
    1. Ambos servidores cargan el mismo modelo con el mismo tokenizador y reciben los mismos mensajes, pero indican valores de `usage.prompt_tokens` que difieren en unos pocos tokens. Indique dos causas posibles. ¿Por qué importa esta diferencia a un cliente más allá de la facturación?

<!--en:269bd065-->
1. [code] **Caché de prefijos para un agente.** Un agente de programación llama a un modelo 30 veces. El primer prompt contiene un prompt de sistema y contexto del repositorio por un total de 20 000 tokens. Cada prompt posterior repite el anterior y añade 1000 tokens: la respuesta previa del modelo y el resultado de una herramienta.
    1. ¿Cuántos tokens de prompt debe procesar el motor en la fase de prefill a lo largo de las 30 llamadas sin almacenamiento en caché de prefijos, y cuántos con una caché que conserva cada prompt anterior? Un proveedor cobra una décima parte de su precio de entrada por los tokens en caché. ¿Qué fracción de la factura de entrada sin caché queda por pagar?
    1. vLLM solo almacena en caché bloques completos e indexa cada bloque mediante un hash de la clave del bloque anterior y de los identificadores de token del propio bloque. Implemente este esquema con bloques de 16 tokens como una función `prefill_tokens(cache, tokens)` que devuelva el número de tokens por calcular y añada los nuevos bloques completos al conjunto `cache`. Simule el agente con identificadores de token aleatorios y compare el resultado con su recuento del primer apartado. ¿Por qué la clave de un bloque incluye la clave del bloque anterior?
    1. El framework del agente escribe la hora actual, con precisión de segundos, en la primera línea del prompt de sistema. Vuelva a ejecutar la simulación. ¿Dónde debería colocarse en su lugar la marca temporal?
    1. Una aplicación de recuperación coloca tres de 50 documentos después de un prompt de sistema compartido, en orden de relevancia. Dos solicitudes recuperan los mismos tres documentos en distinto orden. ¿Qué bloques reutiliza la segunda solicitud? Proponga un orden que aumente la reutilización e indique a qué renuncia.

<!--en:59bb69c7-->
1. [code] **Llegadas y presupuesto de memoria.** ● Extienda la celda que construye `timeline` para convertirla en un simulador en el que el tiempo avance en pasos de decodificación. La solicitud $i$ llega en el paso $a_i$, tiene un prompt de $P_i$ tokens y genera $T_i$ tokens, uno por paso a partir del paso en que es admitida. El servidor ejecuta como máximo 64 secuencias y aloja como máximo 32 768 tokens de caché; cada secuencia ocupa en caché su prompt más los tokens generados hasta ese momento. Extraiga las llegadas de un proceso de Poisson con $\lambda$ solicitudes por paso, extraiga $P_i$ uniformemente entre 100 y 1000, y defina $T_i$ como uno más una variable exponencial de media 200, redondeada hacia abajo y limitada a `max_tokens = 1024`. Mida el tiempo hasta el primer token en pasos, desde la llegada hasta el primer token generado.
    1. Admita las solicitudes por orden de llegada cuando la caché pueda alojar el prompt más `max_tokens`, que es lo máximo que puede llegar a necesitar una solicitud. Rechace cualquier solicitud entrante cuando ya haya 50 solicitudes en espera. Para $\lambda \in \{0.05, 0.1, 0.15, 0.2\}$, indique los tokens generados por paso, los percentiles p50 y p95 del TTFT y la fracción de solicitudes rechazadas.
    1. Admita en cambio una solicitud siempre que la caché pueda alojar su prompt más un token. Cuando las secuencias activas superen la capacidad de la caché, desaloje la admitida más recientemente, libere su caché y devuélvala al principio de la cola, de modo que vuelva a calcular su caché al ser readmitida. Repita las mediciones. El simulador no descuenta tiempo por el prefill. ¿Qué recurso consume el recálculo en un servidor real y qué recurso consumiría en su lugar intercambiar la caché hacia la memoria de la CPU? ¿Cómo cambiaría su comparación con el primer apartado si se contabilizara el tiempo de prefill?
    1. Ordene la cola por el número de tokens restantes, de menor a mayor, y ejecute ambas reglas de admisión con $\lambda = 0.2$. Compare este orden con el orden de llegada en el p95 del TTFT de todas las solicitudes y en el del 5 % de solicitudes con las salidas más largas.
    1. Un servidor conoce `max_tokens`, pero no $T_i$. ¿Según qué criterio podría ordenar la cola en su lugar, y qué parte de la mejora del tercer apartado esperaría conservar?
   :exlabel:`ex_model-serving-arrivals`

<!--en:da8f655b-->
1. **Muestreo especulativo.** ● En la decodificación especulativa de :citet:`Leviathan.Kalman.Matias.2023`, un modelo borrador con distribución del siguiente token $q$ propone un token $x \sim q$, y el modelo objetivo, con distribución del siguiente token $p$, lo acepta con probabilidad $\min(1, p(x) / q(x))$. Tras un rechazo, el token se extrae en su lugar de la distribución residual

   $$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_{x'} \max(0, p(x') - q(x'))}.$$

    1. Demuestre que el token emitido se distribuye según $p$ y que la probabilidad de aceptación es $\beta = \sum_x \min(p(x), q(x))$.
    1. En cada ronda, el borrador propone $\gamma$ tokens uno tras otro, y una pasada del modelo objetivo los puntúa todos. El modelo objetivo emite los tokens aceptados hasta el primer rechazo y luego un token propio, extraído de $p'$ tras un rechazo o de $p$ cuando se aceptan los $\gamma$ tokens. Sea $\alpha$ la media de la probabilidad de aceptación $\beta$ del primer apartado a lo largo de las posiciones de una secuencia, y suponga que cada token del borrador se acepta de forma independiente con probabilidad $\alpha$. Demuestre que una ronda emite $(1 - \alpha^{\gamma + 1}) / (1 - \alpha)$ tokens en esperanza. Un paso del borrador tarda una fracción $c$ del tiempo de un paso del modelo objetivo, y la pasada de puntuación tarda un paso del modelo objetivo. Deduzca la aceleración esperada frente a la decodificación normal y halle el mejor $\gamma$ para $c = 0.05$ y $\alpha \in \{0.6, 0.8, 0.9\}$.
    1. La pasada de puntuación tarda un paso del modelo objetivo solo mientras esté limitada por el tráfico de memoria. Un servidor decodifica $b$ secuencias a la vez y cada secuencia puntúa $\gamma + 1$ posiciones por ronda. Ignore la caché, almacene los pesos en bf16 y cuente 2 operaciones de punto flotante por parámetro y token. ¿A partir de qué valor de $b$ queda la pasada limitada por cómputo en la H100 del ejercicio :exref:`ex_model-serving-batch-limits` para $\gamma = 4$? ¿Qué implica esto para la decodificación especulativa en un servidor ocupado en comparación con un solo usuario?

<!--en:5335d342-->
1. [extended] **Goodput bajo carga.** ●● Convierta su simulador del ejercicio :exref:`ex_model-serving-arrivals` en uno cuyo reloj avance en segundos en lugar de pasos de decodificación, para Qwen3-8B en la H100 del ejercicio :exref:`ex_model-serving-batch-limits` con 72 GB para los pesos y una caché paginada. Un paso procesa $p$ tokens de prompt y un token por cada una de las $b$ secuencias en decodificación, que en conjunto mantienen $K$ tokens en caché. Con $N$ parámetros, la tasa densa en bf16 $F$ y la notación del ejercicio :exref:`ex_model-serving-batch-limits`, el paso tarda

   $$t_\textrm{step} = \max\left(\frac{2N(p + b)}{F}, \frac{B_w + K B_\textrm{kv}}{\beta}\right),$$

   expresión que omite las operaciones de punto flotante de las puntuaciones de atención. Las solicitudes llegan según un proceso de Poisson a razón de $\lambda$ solicitudes por segundo, con prompts distribuidos uniformemente entre 500 y 4000 tokens, y longitudes de salida iguales a uno más una variable exponencial de media 250, redondeada hacia abajo y limitada a 2048. Una solicitud cuenta para el goodput cuando su TTFT es de como máximo 1 s y su TPOT, el tiempo medio entre sus tokens de salida, es de como máximo 50 ms.
    1. Procese en fase de prefill por completo cada prompt admitido en un solo paso. Estime la tasa de saturación a partir de $t_\textrm{step}$ antes de simular. A continuación, haga un barrido de $\lambda$ desde carga ligera hasta mucho más allá de la saturación y represente gráficamente el throughput y el goodput en solicitudes por segundo. ¿En qué tasa alcanza su máximo el goodput y cómo se compara con su estimación?
    1. Un prefill completo de un prompt largo retrasa el siguiente token de cada secuencia en decodificación. Implemente el prefill por fragmentos :cite:`Agrawal.Kedia.Panwar.ea.2024`, que limita los tokens de un paso, incluidos los de decodificación, a un presupuesto y reparte un prompt en varios pasos. Repita el barrido para presupuestos de 512, 2048 y 8192 tokens. ¿Qué presupuesto maximiza el goodput? ¿Cómo depende la respuesta de los dos SLO?
    1. Añada un control de admisión que rechace una solicitud en cuanto ya no sea posible cumplir su objetivo de TTFT. ¿Cómo cambia el goodput más allá de la saturación? Explique por qué el goodput se desploma sin este control mientras el throughput se mantiene alto.
    1. Suponga que cada cliente abandona su solicitud al cabo de 10 s y la vuelve a enviar una vez más. Compare el goodput cuando el servidor sigue generando las solicitudes abandonadas y cuando las cancela.
    1. Indique la mayor tasa de solicitudes con la que al menos el 90 % de todas las solicitudes entrantes cumplen ambos SLO, contando las solicitudes rechazadas como incumplimientos, así como la configuración que la consigue.

<!--en:75a07f82-->
[Discusiones](https://d2l.discourse.group/t/36847)

<!--en:fbd44802-->
Atención de solicitudes de inferencia: prefill frente a decodificación, procesamiento por lotes continuo, PagedAttention y SLO<br>**TTFT y TPOT · goodput · GGUF y AWQ/FP8 · vLLM y SGLang · procesamiento por lotes continuo · PagedAttention · caché de prefijos · decodificación especulativa**

<!--en:925423d1-->
::: {.slide title="De cuadernos de un usuario a la atención multiusuario"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:bbb39ad7-->
- **Por qué colapsa la atención en serie:** Ejecutar 100 solicitudes de dos segundos una tras otra obliga al usuario 100 a esperar **más de 3 minutos** mientras se leen los pesos 100 veces por separado ($98\%$ de inactividad de la ALU).

<!--en:f16e4aae-->
- **Por qué el procesamiento por lotes dinámico transforma la decodificación:** Hacer avanzar a $b$ usuarios concurrentes juntos lee los $16.4\text{ GB}$ de pesos del modelo **una vez por paso** para los $b$ usuarios, lo que multiplica el throughput por $30\text{--}50\times$.

<!--en:ce006152-->
::: {.slide title="Dos fases de la generación: prefill frente a decodificación"}

<!--en:0a9c33e3-->
[Anatomía de la carga de trabajo]{.kicker}

<!--en:5f8df57e-->
Cada solicitud generativa ejecuta dos regímenes de cómputo físicamente distintos que se corresponden de forma directa con las dos métricas de latencia que percibe el usuario:

<!--en:0bd5a4e7-->
- **1. Prefill del prompt $\to$ Tiempo hasta el primer token (TTFT):**
  - Procesa en paralelo los $p$ tokens del prompt para llenar la caché KV inicial.
  - Alta intensidad aritmética (**limitado por cómputo**); fija la espera antes de que aparezca la primera palabra.

<!--en:79e9d361-->
- **2. Decodificación autorregresiva $\to$ Tiempo por token de salida (TPOT):**
  - Genera un token nuevo por secuencia activa en cada paso.
  - Baja intensidad aritmética (**limitado por ancho de banda de memoria**); fija el ritmo de lectura en flujo continuo ($\text{tok/s} = 1/\text{TPOT}$).

<!--en:4e0e602c-->
::: {.slide title="SLO de latencia, throughput bruto y goodput"}

<!--en:bb40f9ca-->
[Métricas de producción]{.kicker}

<!--en:cc5cde65-->
- **Objetivos de nivel de servicio (SLO):** Acotan tanto el tiempo hasta el primer token (p. ej., $\text{TTFT} \le 1.0\text{ s}$) como el tiempo por token de salida ($\text{TPOT} \le 50\text{ ms}$, o $\ge 20\text{ tok/s}$ por usuario).

<!--en:b3ee6d35-->
- **Goodput frente a throughput bruto:** Bajo sobrecarga, la profundidad de la cola se dispara y el **goodput (solicitudes/s que cumplen el SLO) cae hacia cero**, aun cuando los tokens/s brutos permanecen cerca del $100\%$ del pico.

<!--en:f211de96-->
::: {.slide title="Elección de la pila de inferencia según la carga (nov. 2026)"}

<!--en:ec4fd786-->
[Panorama de motores]{.kicker}

<!--en:8221a62b-->
- **Local y por lotes sin conexión:** Usar **Ollama / LM Studio** (`llama.cpp` GGUF) o **MLX** para privacidad local de un solo usuario, y el **modo sin conexión de vLLM** para maximizar tokens/dólar al evaluar conjuntos de datos.

<!--en:ef593be1-->
- **API en línea y flotas de centro de datos:** Usar **vLLM** o **SGLang** (árbol de prefijos de RadixAttention) para servicios multiusuario de baja latencia, y **NVIDIA Dynamo + TensorRT-LLM** para flotas multinodo desagregadas.

<!--en:32def55e-->
::: {.slide title="Motores locales de inferencia y cuantización GGUF"}

<!--en:faa801e1-->
[Inferencia de un solo usuario]{.kicker}

<!--en:472fe4f7-->
- **Tamaño GGUF de Qwen3-8B ($8.2\text{B}$):** `Q4_K_M` ($\sim 4.9\text{ bits/w}$) ocupa $\sim 5.2\text{ GB}$, `Q5_K_M` ocupa $\sim 5.8\text{ GB}$ y `Q8_0` ocupa $\sim 8.7\text{ GB}$.

<!--en:73b8563b-->
- **Capacidad + velocidad + caché KV:** Los pesos de 4 bits casi duplican la velocidad de decodificación con lote 1 frente a los de 8 bits, y dejan espacio en una tarjeta de 16 GB para una caché KV en BF16 de 32K ($\sim 4.8\text{ GB}$).

<!--en:1ee27c3c-->
::: {.slide title="Aritmética de la decodificación por lotes y techo del TPOT"}

<!--en:240528a6-->
[Modelo roofline multiusuario]{.kicker}

<!--en:9ba668f9-->
- **Qwen3-8B (BF16) en H100 ($\beta = 3.35\text{ TB/s}$, $n = 2{,}048$):** Aumentar $b$ de $1 \to 64$ eleva el TPOT solo $2.1\times$ ($5.0 \to 10.7\text{ ms}$) y multiplica el throughput **$30\times$** ($201 \to 6{,}000\text{ tok/s}$).

<!--en:fb596ed5-->
- **SLO y techo de la caché KV:** Un SLO de TPOT de $20\text{ ms}$ limita el tamaño del lote a $b_{\max} = 167$ ($8{,}350\text{ tok/s}$), cerca del techo de la caché KV $\beta/(n B_{\text{kv}}) \approx 11{,}090\text{ tok/s}$.

<!--en:3e94836c-->
::: {.slide title="Motores de servidor: vLLM, SGLang, TensorRT-LLM y Dynamo"}

<!--en:1951c28f-->
[Arquitecturas multiusuario]{.kicker}

<!--en:b3d9f40a-->
- **vLLM y SGLang:** vLLM estandariza PagedAttention, el procesamiento por lotes continuo y la atención de solicitudes compatible con OpenAI (`vllm serve`); **RadixAttention** de SGLang almacena las cachés KV en un árbol radix para agentes multiturno.

<!--en:b040a898-->
- **TensorRT-LLM y NVIDIA Dynamo:** TensorRT-LLM compila kernels FP8/NVFP4 ajustados al hardware, mientras que Dynamo desagrega el **prefill y la decodificación en grupos separados de GPU** con encaminamiento consciente de prefijos.

<!--en:56561445-->
::: {.slide title="Contrato de la API de OpenAI y pruebas de conformidad"}

<!--en:64d679f3-->
[Código cliente portátil]{.kicker}

<!--en:8c938eaf-->
Como los motores locales y de servidor implementan el esquema Chat Completions de OpenAI, las aplicaciones cliente pasan de una instancia local de Ollama a un clúster vLLM en la nube cambiando solo `base_url` y `model`:

<!--en:2297e73e-->
- **Por qué esquemas de API idénticos siguen divergiendo en comportamiento:**
  - Las diferencias de espacios en blanco o tokens BOS en plantillas de chat Jinja desplazan `usage.prompt_tokens` y consumen el presupuesto de contexto de forma distinta.
  - Los fragmentos de uso en flujo continuo (`stream_options`), el truncamiento por cadenas `stop` y los motores de gramáticas para salidas estructuradas varían según el servidor.
  - **No determinismo por tamaño del lote:** Incluso con `temperature=0`, un servidor vLLM ocupado agrupa solicitudes en lotes de forma variable, lo que altera el orden de reducción en punto flotante lo suficiente para invertir empates ajustados en argmax.

<!--en:651358c8-->
::: {.slide title="Procesamiento por lotes continuo: fin del relleno estático"}

<!--en:315be2e8-->
[Técnica de motor 1]{.kicker}

<!--en:beca1164-->
El procesamiento por lotes estático mantiene juntas $b$ solicitudes hasta que termina la generación más larga y desaprovecha ranuras de la GPU cuando las respuestas más cortas acaban antes:

<!--en:e2374378-->
- **Planificación por iteración (procesamiento por lotes continuo):**
  - Al final de *cada paso de decodificación*, el motor comprueba qué secuencias emitieron `<eos>` o alcanzaron `max_tokens`.
  - Las secuencias terminadas salen de inmediato, liberan sus bloques de caché KV y las solicitudes en espera de la cola entran al lote en el paso siguiente.

<!--en:f04035e4-->
- **Resultado en solicitudes de `[5, 2, 7, 3]` tokens de salida en 2 ranuras:** El procesamiento por lotes continuo termina las cuatro solicitudes en **9 pasos de decodificación en lugar de 12** ($25\%$ menos pasos; la ocupación de ranuras sube del $71\%$ al $94\%$).

<!--en:9c345563-->
::: {.slide title="Simulación en código de un planificador por lotes continuo"}

<!--en:86fa69b7-->
[Planificador ejecutable]{.kicker}

<!--en:956d53cb-->
Diez líneas de Python recogen la máquina de estados central de un bucle de procesamiento por lotes continuo a nivel de iteración:

<!--en:24d8be3d-->
- **Reposición de ranuras paso a paso:**
  - El paso 1 arranca con `(5, 2)`. Tras 2 pasos, termina la solicitud de 2 tokens (queda `(3,)`) y la solicitud de 7 tokens ocupa de inmediato la ranura 2 (`(3, 7)`).
  - Al terminar la primera solicitud en el paso 5, la última solicitud de 3 tokens se une a la de 7 tokens, a la que le quedan 4 (`(4, 3)`), y queda solo 1 paso final con una única ranura ocupada.

<!--en:0a78e147-->
::: {.slide title="PagedAttention y planificación de capacidad de la caché KV"}

<!--en:993f397d-->
[Técnica de motor 2]{.kicker}

<!--en:e64996d6-->
- **Desperdicio de la reserva contigua (`max_len=32,768`):** Reserva $4.83\text{ GB/seq}$ de los $55.6\text{ GB}$ de VRAM libre en una H100, por lo que solo caben **$b = 11$ secuencias** y queda vacío el $93.7\%$ de la memoria KV reservada con $n = 2{,}048$.

<!--en:065fdfad-->
- **PagedAttention (bloques virtuales de 16 tokens):** Reserva bloques de $2.36\text{ MB}$ bajo demanda ($< 0.7\%$ de desperdicio interno), lo que amplía la capacidad concurrente **$16.7\times$ hasta $b = 184$ secuencias**, de modo que el SLO de TPOT de $20\text{ ms}$ ($b = 167$) impone el límite antes.

<!--en:ae76088e-->
::: {.slide title="Caché de prefijos y diseño de prompts para aciertos"}

<!--en:8cc6044e-->
[Técnica de motor 3]{.kicker}

<!--en:724274b8-->
Cuando las solicitudes comparten una secuencia inicial idéntica de tokens (instrucciones de sistema, ejemplos few-shot o contexto de un repositorio), la **caché de prefijos** reutiliza los bloques KV precalculados sin repetir el prefill:

<!--en:d13f2600-->
- **Hash encadenado de bloques:** Cada bloque de 16 tokens se indexa mediante $\text{hash}(\text{parent\_block\_key}, \text{token\_ids})$, ya que la autoatención causal hace que la representación de cada token dependa de todos los anteriores.

<!--en:adcaf5c9-->
- **Agente de programación de 30 turnos ($20\text{K}$ de contexto base + $1\text{K}$ añadidos por turno):**
  - El prefill sin caché calcula $\sum_{k=0}^{29} (20 + k)\text{K} = \mathbf{1{,}035{,}000\text{ tokens}}$.
  - La caché de prefijos calcula solo $20\text{K} + 29 \times 1\text{K} = \mathbf{49{,}000\text{ tokens}}$ (**$21\times$ menos trabajo de prefill**).

<!--en:ec27b42a-->
- **Regla de diseño de prompts:** No colocar una marca temporal al segundo en la línea 1 de un prompt de sistema: invalida la cadena de hashes desde el bloque 0. Colocar los metadatos volátiles al *final* del prompt.

<!--en:a89d9df7-->
::: {.slide title="Decodificación especulativa y cuantización en servidor"}

<!--en:8f14c006-->
[Técnica de motor 4]{.kicker}

<!--en:99ef6cb8-->
- **Borrador y verificación en paralelo:** Un pequeño modelo borrador $q$ (costo $c \ll 1$) propone $\gamma$ tokens; una pasada del modelo objetivo $p$ verifica los $\gamma+1$ tokens en paralelo y conserva la distribución objetivo exacta (aceleración de $2.80\times$ con $\alpha=0.8, \gamma=4, c=0.05$).

<!--en:82cb739c-->
- **Advertencia en servidores ocupados:** La verificación en paralelo es gratuita solo mientras el cálculo está limitado por memoria; en una H100 ($I^* \approx 295$), cualquier lote $b > 295/(\gamma+1) = 59$ pasa a estar limitado por cómputo.

<!--en:cd977368-->
::: {.slide title="Prefill por fragmentos, control de admisión y operación"}

<!--en:804dd38b-->
[Fiabilidad en producción]{.kicker}

<!--en:b1542776-->
- **Prefill por fragmentos:** Divide prompts largos de 16K en presupuestos fijos por paso (p. ej., $2{,}048$ tokens/paso) e intercala tokens de decodificación activos para que las ráfagas de prefill no disparen el TPOT.

<!--en:b4716b67-->
- **Admisión, cancelación y fijación conjunta:** Rechazar llegadas de forma temprana cuando la cola supere el SLO de TTFT, abortar flujos HTTP desconectados, anteponer un proxy con TLS, autenticación y límite de tasa, y fijar conjuntamente `(model_sha, tokenizer, quant, engine)`.

<!--en:d16e92a8-->
::: {.slide title="Repaso de conceptos: caché KV, lotes y reutilización de prefijos"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:a2fc0fd0-->
Cálculo práctico de sistemas de atención de solicitudes de inferencia en tres escenarios:

<!--en:9a741ecd-->
1. En un servicio de generación aumentada por recuperación (RAG), un prompt de sistema compartido de 2000 tokens va seguido de 3 documentos recuperados de un corpus de 50 documentos. La solicitud 1 recupera `[Doc A, Doc B, Doc C]` y la solicitud 2 recupera `[Doc B, Doc A, Doc C]`. Con caché de prefijos basada en hashes de bloques, ¿qué bloques KV reutiliza la solicitud 2 y cómo se pueden aumentar los aciertos de caché?

<!--en:040a11d1-->
2. En una H100 que atiende solicitudes de Qwen3-8B ($n = 2{,}048$ de contexto medio, $72\text{ GB}$ de presupuesto de memoria), el servicio exige un SLO de $\text{TPOT} \le 20\text{ ms}$ ($b_{\max,\text{SLO}} = 167$). Con reserva contigua `max_model_len=32768` ($b_{\max,\text{mem}} = 11$) frente a PagedAttention ($b_{\max,\text{mem}} = 184$), ¿qué restricción limita el tamaño del lote en cada caso?

<!--en:557b98b6-->
**Respuestas:**

<!--en:e857af46-->
1. La solicitud 2 reutiliza **solo el prompt de sistema de 2000 tokens**. Como `Doc B` ocupa la posición 2001 en lugar de `Doc A`, cambia el hash de cada bloque a partir del token 2001. Ordenar los documentos recuperados según un **orden canónico de identificador** (`[Doc A, Doc B, Doc C]`) permite reutilizar el prefijo completo cuando los subconjuntos comparten documentos iniciales, a cambio de un sesgo posicional respecto al orden de relevancia.

<!--en:609faaad-->
2. Con **reserva contigua**, **la capacidad de memoria limita primero** ($11 \ll 167$, lo que deja infrautilizada la GPU). Con **PagedAttention**, la memoria alberga $184$ secuencias, por lo que el **SLO de latencia TPOT de $20\text{ ms}$ limita primero** en $b = 167$.

<!--en:a2cd1cc1-->
::: {.slide title="Repaso de conceptos: caché KV, lotes y reutilización de prefijos (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:4b0228ef-->
3. En la decodificación especulativa con costo del borrador $c = 0.05$, tasa de aceptación $\alpha = 0.8$ y $\gamma = 4$ tokens borrador, ¿cuál es la aceleración esperada respecto a la decodificación estándar con lote 1?

<!--en:23db34b8-->
**Respuesta:**

<!--en:19f1302a-->
3. Tokens esperados por ronda $= (1 - 0.8^5) / (1 - 0.8)$ $= 0.67232 / 0.2 = \mathbf{3.362\text{ tokens}}$ en un tiempo de $1 + 4(0.05) = \mathbf{1.20\text{ target steps}}$, lo que da una **aceleración de $\mathbf{2.80\times}$**.

<!--en:40b7a0d2-->
::: {.slide title="Resumen: sistemas de atención de solicitudes de inferencia"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:9096ab99-->
| Componente del servicio | Principio físico o algorítmico | Regla de ingeniería en producción |

<!--en:986a80e3-->
| **Prefill frente a decodificación** | El prefill es paralelo y limitado por cómputo (fija el TTFT); la decodificación es secuencial y limitada por ancho de banda (fija el TPOT) | Optimizar el prefill con Tensor Core y caché de prefijos; optimizar la decodificación con procesamiento por lotes y cuantización |

<!--en:6c5590a7-->
| **Escalado de la decodificación por lotes** | $t(b) = (B_w + b \, n \, B_{\text{kv}}) / \beta$ | El procesamiento por lotes amortiza las lecturas de pesos $B_w$ hasta que el ancho de banda de la caché KV $b \, n \, B_{\text{kv}}$ o el SLO de TPOT limitan $b$ |

<!--en:09713019-->
| **Procesamiento por lotes continuo** | Retira las secuencias terminadas y rellena las ranuras en cada paso de decodificación | Elimina las burbujas de relleno estático y aumenta la ocupación de ranuras de la GPU |

<!--en:e99d33b4-->
| **PagedAttention** | Reserva la caché KV en bloques virtuales de 16 tokens bajo demanda | Elimina el desperdicio de $\sim 90\%+$ de la reserva contigua y amplía la capacidad concurrente del lote en $> 10\times$ |

<!--en:0f1b10f1-->
| **Caché de prefijos** | Reutiliza bloques KV cuando coinciden los hashes encadenados de bloques | Colocar los prompts de sistema estáticos y el contexto canónico *antes* de las marcas temporales dinámicas o las consultas del usuario |

<!--en:f5d4a93f-->
| **Goodput y admisión** | La sobrecarga infla las colas y desploma el goodput mientras el throughput bruto sigue alto | Usar prefill por fragmentos, control de admisión temprano basado en el TTFT y propagación de cancelaciones del cliente |
