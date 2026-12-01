<!--en:b8374a83-->
# Hardware

<!--en:6865db47-->
La mayoría de quienes leen este libro ejecutan los cuadernos en la GPU que tienen a mano: una computadora portátil, un cuaderno alojado en la nube o una tarjeta alquilada. Tarde o temprano se plantean si conviene comprar una máquina y cuál elegir. Suponga que quiere aplicar un ajuste fino (en inglés, fine-tuning) a un modelo de lenguaje de 8000 millones de parámetros con sus propios documentos. Una ficha técnica enumera decenas de cifras, y la tarjeta que parece más rápida no siempre es capaz de ejecutar el modelo.

<!--en:0521de38-->
Tres magnitudes deciden casi todas estas elecciones: la capacidad de memoria, el ancho de banda de memoria y el throughput de cómputo. La :numref:`sec_hardware` explicó cómo determinan el comportamiento de una máquina; esta sección aborda qué comprar. El método consiste en identificar la magnitud que limita la carga de trabajo y comprar más de ella. Las máquinas y los precios que aparecen a continuación corresponden a una instantánea de noviembre de 2026 y cambiarán; el método, no.

<!--en:a13c92f0-->
**La capacidad decide qué se puede ejecutar.** El entrenamiento mantiene en memoria los pesos, sus gradientes y el estado del optimizador, lo que ocupa varias veces el tamaño del modelo, ya sea replicado en varias GPU mediante Distributed Data Parallel (DDP) o fragmentado entre ellas mediante Fully Sharded Data Parallel (FSDP) y Zero Redundancy Optimizer (ZeRO), como veremos en la :numref:`sec_training_systems`. Un modelo que no cabe no puede ejecutarse, por rápida que sea la tarjeta. **El ancho de banda decide con qué rapidez genera texto un modelo.** Cada token nuevo exige leer todos los pesos que utiliza, además de la caché KV (de claves y valores), es decir, las claves y valores que la atención conserva para todos los tokens anteriores (véase la :numref:`sec_kv-cache`, y a escala de servicio en la :numref:`sec_model_serving`). Por tanto,

<!--en:c85d2288-->
Una vez ajustado el modelo de 8B y cuantizados sus pesos a 4 bits, lee unos 4.5 GB por token con un contexto corto, de modo que una tarjeta capaz de transferir 900 GB/s genera como máximo unos 200 tokens por segundo. El procesamiento del prompt (*prefill*) y el entrenamiento operan sobre muchos tokens a la vez y reutilizan cada peso que leen, por lo que su límite está en el cómputo. Las máquinas difieren en un orden de magnitud en cada eje, a menudo en direcciones opuestas, así que la mejor elección depende de la carga de trabajo.

<!--en:561b64dc-->
## Requisitos de la carga de trabajo

<!--en:74734a5c-->
La compra parte de la carga de trabajo y no de la tarjeta. Para entrenar, la cuestión es si el pico de memoria (véase la :numref:`fig_tools_memory_fit`) cabe en el acelerador:

<!--en:d4d68ab5-->
![Pico de memoria de entrenamiento, aproximadamente a escala para un modelo de 7B entrenado en BF16 con Adam: a los parámetros se suman los gradientes, el estado del optimizador y las activaciones, y el total debe caber en la memoria del acelerador con margen disponible.](../img/tools-memory-fit.svg)

<!--en:efd6cea3-->
Un ajuste fino completo de un modelo de 7B necesita unos 86 GiB, más de lo que ofrece cualquier tarjeta de consumo. QLoRA :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` congela los pesos, los almacena en 4 bits y entrena pequeñas matrices adaptadoras junto a ellos. Así reduce el estado de entrenamiento de la misma tarea de 78 GiB a unos 4 GiB, de modo que algunos ajustes finos con adaptadores para modelos de 7B caben en una tarjeta de 16 GB. Para la inferencia, aplicamos la cota de decodificación a cada máquina de esta sección:

<!--en:4dc23cbd-->
La velocidad real depende de los kernels, pero la cota suele predecir el orden relativo. El DGX Spark y un equipo con Strix Halo tienen casi el mismo ancho de banda y decodifican a velocidades similares (véase la :numref:`subsec_hardware-buyers-unified`), aunque el Spark cuesta aproximadamente el doble y dispone de mucho más cómputo.

<!--en:2df7f230-->
![Las GPU dedicadas combinan una capacidad modesta con un ancho de banda muy alto; las máquinas de memoria unificada invierten ese compromiso. Una GPU de centro de datos alquilada (H100) encabeza el eje de ancho de banda; ninguna opción del catálogo llega a la esquina superior derecha, donde tanto la capacidad como el ancho de banda son elevados.](../img/tools-hardware-menu.svg)

<!--en:ec19b250-->
La :numref:`fig_tools_hardware_menu` sitúa máquinas representativas en estos dos ejes. Forman dos familias: las GPU dedicadas, rápidas pero de poca capacidad, y los sistemas de memoria unificada, de gran capacidad pero más lentos. La RTX PRO 6000, de gama de estación de trabajo, tiende un puente entre ambas a un precio elevado.

<!--en:61b85b73-->
## GPU dedicadas para entrenamiento

<!--en:54a89667-->
Para muchas cargas de entrenamiento y ajuste fino, una GPU dedicada de NVIDIA ofrece un gran ancho de banda de memoria y una amplia compatibilidad de software, incluidos los frameworks de este libro, FlashAttention, kernels de cuantización y el conjunto de componentes de CUDA habitual en las máquinas alquiladas.

<!--en:dbe0cef6-->
### La RTX 5070 Ti y la RTX 3090 de segunda mano

<!--en:af18ceb5-->
Para una primera máquina de entrenamiento, la capacidad de memoria fija el mínimo. La RTX 5070 Ti (16 GB de GDDR7 a 896 GB/s y 300 W) salió al mercado a un precio oficial de 749 dólares y se vendía entre 1100 y 1300 dólares aproximadamente en noviembre de 2026. Dieciséis gigabytes bastan para ejecutar todos los cuadernos de una sola GPU de este libro, cuyos picos máximos rondan los 13 GiB, y admiten ajustes finos con QLoRA de modelos de 7B a 8B; una tarjeta de 12 GB descarta muchas más configuraciones. El precio de la memoria condiciona el resto del equipo de escritorio: 64 GB de DDR5 costaban entre 1000 y 1200 dólares, casi lo mismo que la tarjeta. La RTX 3090 de segunda mano (24 GB a 936 GB/s, entre 1250 y 1450 dólares aproximadamente) ofrece más memoria y un ancho de banda similar, pero consume 350 W, carece de Tensor Core para FP8 y FP4, no incluye garantía y su precio en el mercado de segunda mano subió a lo largo de 2026.

<!--en:59ecdec3-->
### La estación de trabajo con RTX 5090

<!--en:234f8576-->
Cuando 16 o 24 GB se quedan cortos, el siguiente escalón en un equipo de escritorio son 32 GB. La RTX 5090 (32 GB de GDDR7 a 1.79 TB/s y 575 W) tenía un precio oficial de 1999 dólares, pero nueva se vendía entre 6000 y 8000 dólares aproximadamente en noviembre de 2026, debido a la escasez de suministro. Es la tarjeta de consumo más rápida: ofrece aproximadamente la mitad del ancho de banda de una H100, dispone de Tensor Core para FP8 y FP4 y cuenta con memoria suficiente para ajustes finos completos de hasta unos 2B de parámetros y ajustes finos con QLoRA de hasta unos 30B. NVIDIA especifica una fuente de alimentación de 1000 W para el sistema, el chasis debe evacuar 575 W de calor y el circuito eléctrico debe soportar el consumo total del equipo. Una configuración equilibrada (véase la :numref:`fig_tools_workstation`) añade una CPU de 16 núcleos, entre 64 y 128 GB de RAM y almacenamiento NVMe rápido, con un costo total aproximado de entre 8500 y 12 500 dólares.

<!--en:540e2451-->
![Una estación de trabajo equilibrada abastece a la GPU, almacena los datos y checkpoints y mantiene el suministro eléctrico y la refrigeración bajo carga.](../img/tools-workstation.svg)

<!--en:eccc9f6b-->
Los sistemas de consumo con varias GPU, a menudo montados con dos a cuatro 3090 de segunda mano, suman su capacidad de memoria. El paralelismo de datos funciona sobre PCIe, pero las placas base de consumo solo ofrecen una ranura de ancho de banda completo, por lo que quienes montan estos equipos recurren a plataformas Threadripper o EPYC por sus carriles PCIe, y es habitual usar dos fuentes de alimentación. Ninguna tarjeta de consumo posterior a la 3090 incluye NVLink, de modo que el paralelismo de tensores, intensivo en comunicación, escala mal. Alquilar brevemente un nodo con varias GPU (véase la :numref:`sec_cloud_instances`) permite comprobar si el ancho de banda de interconexión limita la carga de trabajo antes de comprar.

<!--en:2fa5a551-->
## Máquinas de memoria unificada para inferencia

<!--en:fce9a3be-->
![Las GPU dedicadas copian datos entre la RAM del sistema y la VRAM; los sistemas de memoria unificada comparten un único espacio de direcciones, pero la capacidad y el ancho de banda siguen siendo restricciones distintas.](../img/tools-memory-path.svg)

<!--en:19b5f8b7-->
Una segunda familia de máquinas responde a una pregunta distinta: no con qué rapidez se puede entrenar, sino qué tamaño de modelo se puede *ejecutar* en casa. Estos sistemas dan a la GPU acceso directo a un gran volumen de memoria LPDDR5X, la memoria habitual en portátiles y teléfonos, que aporta capacidad con una fracción del ancho de banda de la GDDR7 o la HBM (véase la :numref:`fig_tools_memory_path`). La cota de decodificación predice el compromiso: los modelos grandes caben, pero decodifican despacio. Un modelo de mezcla de expertos (en inglés, mixture of experts, MoE) solo ejecuta unas pocas de sus redes de expertos para cada token, por lo que lee únicamente sus parámetros activos y decodifica más rápido que un modelo denso de tamaño total similar.

<!--en:a22622f7-->
:Máquinas de memoria unificada para inferencia local (en noviembre de 2026)

<!--en:ea79714a-->
| Máquina | Memoria | Ancho de banda | ≈ Precio | Notas |

<!--en:f6e4ab01-->
| Mini-PC AMD Strix Halo (Ryzen AI Max+ 395) | 128 GB | 256 GB/s | 3400-4400 dólares | Framework, GMKtec, Minisforum, Beelink y otros; ROCm o Vulkan en Linux |

<!--en:9908d388-->
| NVIDIA DGX Spark (GB10) | 64 o 128 GB | 273 GB/s | 5000 dólares (64 GB, de socios OEM), 6950 dólares (128 GB) | Blackwell con CUDA nativo; prefill rápido; hasta cuatro unidades en clúster por ConnectX-7 |

<!--en:b1f0ea9e-->
| Mac Studio M5 Max | hasta 128 GB | 614 GB/s | desde 2500 dólares | Ecosistema MLX; el modelo base tiene 36 GB a 460 GB/s |

<!--en:59009e0d-->
| Mac Studio M5 Ultra | 96-512 GB | 1.2 TB/s | desde 5500 dólares | La mayor memoria y ancho de banda de esta categoría |

<!--en:d759fe36-->
| MacBook Pro M5 Max | hasta 128 GB | 614 GB/s | desde 3600 dólares | El M5 Max en portátil; el modelo base tiene 36 GB a 460 GB/s |

<!--en:3d4ba3ed-->
Las mediciones de la comunidad siguen a grandes rasgos el orden del ancho de banda. El modelo MoE gpt-oss-120b tiene 117B de parámetros, pero utiliza unos 5B por token. En los benchmarks de llama.cpp genera unos 60 tokens/s en un DGX Spark y unos 50 en Strix Halo, y quienes han probado el M5 Ultra registran entre 115 y 120 con Ollama y MLX. Un modelo denso de 70B en 4 bits lee unos 40 GB por token, de modo que la cota por sí sola lo mantiene por debajo de 7 tokens/s en el Spark y en Strix Halo, y por debajo de 30 en el M5 Ultra. Las máquinas se diferencian más en el prefill: en esos mismos benchmarks de llama.cpp, los Tensor Core del Spark procesan un prompt de 2048 tokens aproximadamente dos veces y media más rápido que Strix Halo. El conjunto de componentes de software también importa (CUDA en el Spark, ROCm o Vulkan en Strix Halo, MLX en las máquinas de Apple), así que mida los modelos que le interesen.

<!--en:bcf8a85c-->
## GPU para estaciones de trabajo

<!--en:784737af-->
Quien necesita tanto capacidad como ancho de banda, por ejemplo para aplicar un ajuste fino a un modelo de 70B en casa, llega a la gama de estaciones de trabajo. La RTX PRO 6000 Blackwell incorpora 96 GB de GDDR7 con el mismo ancho de banda de 1.79 TB/s que la 5090. Salió al mercado en 2025 por 8565 dólares, y la tienda de NVIDIA la ofrecía a 16 000 dólares en noviembre de 2026. Una variante Max-Q de 300 W con la misma memoria permite alojar cuatro tarjetas en un mismo chasis. Dos tarjetas suman 192 GB, suficientes para la inferencia sin cuantizar de modelos de 70B y su ajuste fino con LoRA; cuatro suman 384 GB, suficientes para modelos MoE de varios cientos de miles de millones de parámetros a 4 bits. Las tarjetas de estación de trabajo perdieron NVLink tras la generación Ampere, por lo que el tráfico entre tarjetas circula por PCIe 5.0 a unos 64 GB/s por dirección, casi treinta veces más lento que la memoria propia de cada tarjeta. Las cargas de trabajo con paralelismo de datos y paralelismo de pipeline toleran esta limitación; el paralelismo de tensores, en cambio, se ralentiza.

<!--en:5a61beab-->
Ante un presupuesto así, conviene calcular el costo de la alternativa. Los 64 000 dólares que cuestan cuatro tarjetas permiten alquilar unas 32 000 horas de H100 a una tarifa de mercado de 2 dólares por hora (:numref:`tab_cloud_prices`). Una compra alcanza el punto de equilibrio tras el número de horas productivas cuyo alquiler equivaldría al precio de compra:

<!--en:b6d80708-->
A razón de ocho horas productivas al día, 5250 horas equivalen a unos 1.8 años, y una máquina en casa pasa más tiempo inactiva de lo que espera quien la compra. La electricidad, el valor de reventa y la diferencia de velocidad entre máquinas modifican este recuento (:exref:`ex_hardware-break-even`). En el otro lado de la balanza están la privacidad, la ausencia de colas y el valor de un hardware que se puede desmontar.

<!--en:bfd3061c-->
## Fuentes para cifras actualizadas

<!--en:58cb0dc5-->
Los precios anteriores cambiarán, y las mediciones más recientes seguirán requiriendo verificación cruzada. Para consejos de montaje y precios de mercado, pueden consultarse [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) (hilos recopilatorios de hardware) y el [foro de Level1Techs](https://forum.level1techs.com/) (registros de montajes multi-GPU y notas sobre Strix Halo); para reseñas de equipos Strix Halo, del DGX Spark y de servidores de segunda mano, [ServeTheHome](https://www.servethehome.com/); y para cifras comparables, los hilos de benchmarks en los [debates de llama.cpp](https://github.com/ggml-org/llama.cpp/discussions), donde se ejecuta `llama-bench` con los mismos archivos de modelo en numerosas máquinas. La [guía](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/) de Tim Dettmers, actualizada por última vez en 2023, ofrece un método basado en la carga de trabajo más que recomendaciones actuales de componentes. Muchos resultados de búsqueda sobre GPU corresponden a páginas generadas automáticamente que citan benchmarks estimados o inventados. Conviene fiarse de las hojas de especificaciones, de evaluadores identificados por su nombre y de cifras que superen la comprobación de la cota de decodificación.

<!--en:30ac03ff-->
## Resumen

<!--en:52a27664-->
La selección de hardware parte de la restricción física limitante: la capacidad de memoria decide qué modelos pueden ejecutarse, el ancho de banda de memoria fija la velocidad de decodificación autorregresiva (con predicciones dentro de un factor de dos para la generación de tokens) y el throughput de cómputo determina la velocidad de entrenamiento y de prefill del prompt. En noviembre de 2026, una RTX 5070 Ti de 16 GB (entre 1100 y 1300 dólares aproximadamente) sirve como tarjeta dedicada de entrada para entrenamiento, una RTX 5090 de 32 GB (entre 6000 y 8000 dólares) constituye la base de una computadora de escritorio de gama alta con exigencias considerables de potencia y refrigeración, y las RTX 3090 de segunda mano sacrifican la garantía y los formatos tensoriales más recientes a cambio de 24 GB de capacidad. Los sistemas de memoria unificada (Strix Halo, DGX Spark y Apple Silicon) invierten ese compromiso al ofrecer gran capacidad con menor ancho de banda, lo que hace especialmente atractivos los modelos dispersos de mezcla de expertos, mientras que el prefill del prompt distingue a máquinas de ancho de banda similar. Las tarjetas de estación de trabajo de la gama RTX PRO 6000 de 96 GB tienden un puente entre ambas familias a precios de cinco cifras, que siempre conviene sopesar frente al costo equivalente en horas alquiladas en la nube. Anote la fecha de cada precio que tome como referencia y contraste las cifras empíricas con hojas de especificaciones y benchmarks primarios de la comunidad en lugar de páginas sintéticas de buscadores.

<!--en:2294243a-->
## Ejercicios

<!--en:efe6896b-->
1. [code] **Memoria de entrenamiento.** `training_memory_gib` asigna a cada
   parámetro 2 bytes de pesos, 2 bytes de gradientes y 8 bytes de estado del
   optimizador, y suma cantidades fijas para las activaciones y el espacio de
   trabajo.
    1. El entrenamiento en precisión mixta con Adam, según el recuento de
       :citet:`Rajbhandari.Rasley.Ruwase.ea.2020`, mantiene 16 bytes por
       parámetro. ¿Qué tensor omiten los valores predeterminados de
       `training_memory_gib` y cómo cambia la estimación para el modelo de 7B
       al añadirlo? Con ambos recuentos, encuentre el modelo más grande cuyo
       ajuste fino completo quepa en tarjetas de 16, 24, 32 y 96 GB, tratando
       los GB de la tarjeta como GiB.
    1. LoRA :cite:`Hu.Shen.Wallis.ea.2021` congela los pesos preentrenados y
       entrena pequeñas matrices adaptadoras junto a ellos. QLoRA
       :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` además almacena los pesos
       congelados en 4 bits, más 0.127 bits por parámetro en constantes de
       cuantización. Añada a `training_memory_gib` un argumento para la
       fracción entrenable de los parámetros: un parámetro congelado cuesta
       solo sus bytes almacenados, mientras que uno entrenable cuesta pesos,
       gradientes y estado del optimizador como antes. Evalúe la función para
       un modelo de 8B con un 1 % de parámetros entrenables y los términos
       predeterminados de activaciones y espacio de trabajo, una vez para LoRA
       con pesos congelados en bf16 y otra para QLoRA. ¿Cuál de los dos
       ajustes finos cabe en una tarjeta de 16 GB? ¿Qué término es el mayor en
       el que sí cabe?
    1. El término de activaciones no es una constante: crece con el número de
       tokens por paso. Con el guardado selectivo de activaciones por bloque
       (:numref:`subsec_mp-checkpointing`), un modelo solo conserva la entrada
       de cada bloque, $d$ valores bf16 por token, más las activaciones de un
       bloque durante su recálculo, que este apartado ignora. Asigne al ajuste
       fino con QLoRA del segundo apartado la forma de Llama 3.1 8B
       :cite:`Grattafiori.Dubey.Jauhri.ea.2024`: 32 bloques de anchura
       $d = 4096$ y un vocabulario de 128 256 tokens. ¿Cuántos tokens por paso
       caben en la memoria que la tarjeta de 16 GB deja libre para las
       activaciones?
    1. La capa de salida también conserva un logit en bf16 por elemento del
       vocabulario y por token para calcular la pérdida. ¿Cuántos tokens por
       paso caben una vez que se contabilizan también los logits? Compare los
       bytes de logits por token con los bytes de las entradas de los bloques
       por token.
   :exlabel:`ex_hardware-training-memory`

<!--en:d7cc792f-->
1. **Longitud del contexto y decodificación.** Cada paso de decodificación lee
   la caché KV de todos los tokens anteriores además de los pesos, razón por
   la cual el código que define `bandwidth_gbs` asigna a un modelo de 8B a
   4 bits `active_gb = 4.5` GB por token. Un modelo con $L$ capas y
   $H_\textrm{kv}$ cabezas clave-valor de dimensión $d_h$ almacena
   $2 L H_\textrm{kv} d_h$ valores por token de contexto, una clave y un valor
   por cabeza y capa (:numref:`sec_kv-cache`). Llama 3.1 8B
   :cite:`Grattafiori.Dubey.Jauhri.ea.2024` tiene 32 capas y 8 cabezas
   clave-valor de dimensión 128, y mantiene su caché en bf16.
    1. Calcule los bytes de caché por token. ¿A qué longitud del contexto
       corresponden los 0.5 GB de tráfico de caché en `active_gb`?
    1. Acote la tasa de decodificación en la RTX 5070 Ti y en el M5 Ultra con
       contextos de 4K, 32K y 128K tokens, e indique la proporción de la caché
       en los bytes leídos por token. ¿En cuáles de estos contextos siguen
       cabiendo los pesos y la caché en la tarjeta de 16 GB?
    1. Cuantizar los pesos de bf16 a 4 bits divide sus bytes entre 4. ¿En qué
       factor eleva la cota de decodificación con 4K tokens y en qué factor
       con 128K tokens? ¿Qué implica esto para quien tiene una carga de
       trabajo de contexto largo?
   :exlabel:`ex_hardware-context-decode`

<!--en:e7e0de89-->
1. **Decodificación en modelos de mezcla de expertos.** Un modelo de mezcla de
   expertos (MoE) almacena muchas redes de expertos, pero solo ejecuta unas
   pocas para cada token, de modo que un paso de decodificación lee únicamente
   los parámetros *activos*. Considere un modelo 30B-A3B, con 30 000 millones
   de parámetros de los cuales 3000 millones están activos por token, y un
   modelo denso de 30B, ambos con pesos de 4 bits. Ignore la caché KV.
    1. Use la :eqref:`eq_hardware-buyers-decode` para acotar la tasa de
       decodificación de ambos modelos en cada máquina de la
       :numref:`tab_unified_memory`. ¿Qué máquinas decodifican cada modelo a
       más de 20 tokens/s, un umbral habitual para el uso interactivo?
    1. Un modelo denso de 3B a 4 bits lee tantos bytes por token como el MoE.
       ¿Qué costo impone el MoE a quien compra el equipo que no impone el
       modelo denso de 3B? ¿Qué tarjetas de `bandwidth_gbs` pueden ejecutar el
       MoE?
    1. La ficha del modelo gpt-oss-120b :cite:`OpenAI.2025` contabiliza
       114.71B de parámetros en los expertos de sus 36 capas MoE, 0.96B de
       parámetros de atención y 1.16B de parámetros en sus matrices no
       compartidas de embeddings y de salida, que tienen el mismo tamaño. Cada
       capa tiene 128 expertos, de los cuales cada token usa 4. Los expertos
       se almacenan en MXFP4 a 4.25 bits por parámetro, y todos los demás
       pesos en bf16. Calcule los bytes que lee un paso de decodificación,
       teniendo en cuenta que la consulta en la matriz de embeddings lee una
       sola fila. Acote la tasa de decodificación en el DGX Spark y en Strix
       Halo, y compare las cotas con las tasas de llama.cpp que recoge la
       :numref:`subsec_hardware-buyers-unified`.
    1. La tasa medida en el DGX Spark supera su cota. El archivo del modelo de
       llama.cpp correspondiente ocupa 59.02 GiB para 116.83B de parámetros.
       ¿Qué implica su tamaño sobre el formato de los pesos fuera de los
       expertos? Recalcule los bytes por paso de decodificación y la fracción
       de cada cota que alcanzan las tasas medidas. ¿Qué indica la comparación
       entre el DGX Spark y Strix Halo sobre el ancho de banda como predictor
       de la velocidad de decodificación?
   :exlabel:`ex_hardware-moe-decode`

<!--en:6ec7db4d-->
1. [code] **Punto de equilibrio con costos operativos.** El código que calcula
   el punto de equilibrio divide `purchase` entre `rental_per_productive_hour`,
   el precio de alquiler del trabajo que realiza la máquina en propiedad en
   una hora productiva.
    1. Una máquina en propiedad también consume electricidad en cada hora
       productiva y puede revenderse después. Escriba la condición de punto de
       equilibrio para un precio de compra $C$, un valor de reventa $R$, una
       potencia en la toma de corriente $p$ bajo carga, un precio de la
       electricidad $e$ por kWh y un precio de alquiler $r$ por hora
       productiva, y despeje el número de horas productivas $H$.
    1. Evalúe $H$ para el equipo de escritorio con RTX 5070 Ti de la
       :numref:`subsec_hardware-buyers-training` a 3000 dólares, con un valor
       de reventa de 800 dólares tras tres años y 450 W en la toma de
       corriente, frente a una RTX 4090 de mercado de la
       :numref:`tab_cloud_prices` a 0.35 dólares por hora, con la electricidad
       a 0.20 dólares por kWh. Suponga que la 5070 Ti completa el 70 % del
       trabajo de una 4090 por hora. ¿Cuántos años de ocho horas productivas
       al día requiere $H$?
    1. El código compara un equipo con 5090 con el precio de alquiler de una
       máquina de clase H100, lo que cuenta una hora en cualquiera de las dos
       máquinas como la misma cantidad de trabajo. Use la
       :numref:`tab_gpu_specs` para estimar cuánto trabajo más realiza una H100
       por hora en entrenamiento limitado por cómputo y en decodificación
       limitada por ancho de banda. Recalcule $H$ para ambas cargas de trabajo
       con el montaje de la 5090 de la
       :numref:`subsec_hardware-buyers-training` en el punto medio de su
       intervalo de precios, sin reventa y con 900 W en la toma de corriente.
   :exlabel:`ex_hardware-break-even`

<!--en:f9e8b1f3-->
1. **Prefill frente a decodificación.** ● Una solicitud procesa primero su
   prompt (prefill) y después genera su respuesta token a token
   (decodificación). La :numref:`subsec_hardware-buyers-unified` indica que
   gpt-oss-120b decodifica a unos 60 tokens/s en el DGX Spark y a unos
   50 tokens/s en Strix Halo. Suponga que el prefill se ejecuta a 2400 tokens
   de prompt/s en el DGX Spark y a 1000 tokens de prompt/s en Strix Halo, y
   que cada respuesta tiene 500 tokens.
    1. Calcule el tiempo hasta el primer token y el tiempo total de una
       solicitud de chat con un prompt de 500 tokens y de una solicitud de un
       agente de programación con un prompt de 30 000 tokens en ambas
       máquinas. ¿En qué factor es más rápido el DGX Spark en cada solicitud?
       El Spark de 128 GB cuesta aproximadamente el doble que un equipo Strix
       Halo (:numref:`tab_unified_memory`). ¿Para qué carga de trabajo resulta
       más fácil justificar el mayor precio?
    1. Cuente 2 operaciones de punto flotante por parámetro activo y token
       para los 5.13B de parámetros activos de gpt-oss-120b
       :cite:`OpenAI.2025`, e ignore las operaciones de punto flotante de las
       puntuaciones de atención. Convierta ambas tasas de prefill en FLOP/s
       sostenidos.
    1. Un prefill que procesa su prompt en fragmentos de 512 tokens lee una
       vez por fragmento cada peso utilizado por algún token de ese fragmento.
       Suponga que cada token elige sus 4 expertos de una capa de forma
       uniformemente aleatoria entre los 128, con independencia de los demás
       tokens. ¿Cuántos expertos distintos de una capa lee en promedio un
       fragmento? Use el desglose del problema :exref:`ex_hardware-moe-decode`c
       para calcular los bytes que lee un fragmento y acote la tasa de prefill
       de cada máquina por su ancho de banda. ¿Qué máquina podría alcanzar su
       tasa de prefill supuesta con fragmentos de 512 tokens? ¿Qué implica
       esto sobre el tamaño de fragmento de la medición en el DGX Spark?
    1. ¿Cómo cambia la cota por ancho de banda del prefill del DGX Spark con
       fragmentos de 2048 tokens? ¿Por qué un modelo MoE necesita fragmentos
       más largos que un modelo denso con los mismos parámetros activos antes
       de que su prefill quede limitado por cómputo?

<!--en:128d9e88-->
1. [extended] **Calibración de la cota de decodificación.** ●● El resumen
   afirma que la :eqref:`eq_hardware-buyers-decode` predice la velocidad de
   generación dentro de un factor de dos. Compruebe esta afirmación en un
   hardware al que tenga acceso y sustituya la cota por un modelo calibrado.
   Basta con la CPU de una computadora portátil, ya que llama.cpp se ejecuta
   en CPU.
    1. Mida el ancho de banda que sostiene su máquina en una copia secuencial
       de gran tamaño y compárelo con el ancho de banda de su hoja de
       especificaciones.
    1. Use `llama-bench` de llama.cpp para medir la tasa de decodificación de
       al menos seis configuraciones que abarquen distintos tamaños de modelo
       y formatos de pesos, por ejemplo modelos densos de 1B, 3B y 8B de
       parámetros a 4 y 8 bits, y un modelo MoE. Calcule los bytes que lee
       cada configuración por token a partir de su número de parámetros y su
       formato, y represente las tasas medidas frente a la cota.
    1. Ajuste el modelo
       $1/\textrm{rate} = t_0 + \textrm{bytes}/(\eta \beta)$, donde $\beta$
       es el ancho de banda del primer apartado, para estimar la fracción
       $\eta$ del ancho de banda que alcanza la decodificación y un tiempo
       fijo $t_0$ por token. ¿Qué configuraciones se desvían más del ajuste y
       por qué?
    1. Prediga la tasa de decodificación de una configuración no utilizada en
       el ajuste y la de una configuración con un contexto de 16K tokens,
       sumando los bytes de caché del problema
       :exref:`ex_hardware-context-decode`. Mida ambas y compare sus errores
       de predicción con el factor de dos del resumen y con una cifra
       publicada para su hardware en las fuentes de la
       :numref:`subsec_hardware-buyers-current`.

<!--en:7c8acad0-->
[Discusiones](https://d2l.discourse.group/t/36844)

<!--en:8b88de19-->
Hardware: capacidad de memoria, cotas de ancho de banda, memoria unificada y TCO<br>**presupuesto de memoria de entrenamiento · cota de ancho de banda en decodificación · GPU dedicadas GDDR7 · LPDDR5X unificada · aritmética de MoE · punto de equilibrio entre alquilar y comprar**

<!--en:0d20903d-->
::: {.slide title="Tres magnitudes deciden cada compra de hardware"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:3ed8c491-->
- **1. Capacidad de memoria (GB / GiB):** Decide **qué se puede ejecutar**: si el estado de entrenamiento de $16N$ o los pesos de inferencia + la caché KV superan la RAM/VRAM, los FLOP/s resultan irrelevantes.

<!--en:7af44f31-->
- **2. Ancho de banda de memoria (GB/s o TB/s):** Decide **con qué rapidez genera tokens un modelo** ($\text{tok/s} \lesssim \beta / B_{\text{active}}$).

<!--en:697327ff-->
- **3. Throughput de cómputo (TFLOP/s):** Decide **la velocidad de entrenamiento y de prefill del prompt**, donde los pesos se reutilizan en cientos de tokens.

<!--en:73de1c3a-->
::: {.slide title="La restricción de capacidad de memoria en entrenamiento"}

<!--en:2167a76e-->
[Presupuesto de capacidad]{.kicker}

<!--en:d8aa6b42-->
¿Por qué el entrenamiento o el ajuste fino completo requieren $4\times\text{--}8\times$ más memoria que cargar el mismo modelo para inferencia?

<!--en:7c43d2bf-->
- **Estado de Adam en precisión mixta ($16\text{ B/param}$):**
  - Parámetros en BF16 ($2\text{ B}$) + gradientes en BF16 ($2\text{ B}$).
  - Pesos principales en FP32 ($4\text{ B}$) + dos momentos de Adam en FP32 $m, v$ ($8\text{ B}$).
  - Sin una copia principal separada ($12\text{ B/param}$), el estado por sí solo ya equivale a $6\times$ el tamaño del modelo en BF16.

<!--en:0b2a764d-->
- **Activaciones y espacio de trabajo:** Las activaciones hacia adelante guardadas para retropropagación (que crecen con lote $\times$ longitud de secuencia) más el espacio temporal de cuBLAS/cuDNN añaden varios GiB adicionales.

<!--en:c34d77f9-->
::: {.slide title="Estimación del pico de memoria de entrenamiento por escala"}

<!--en:7c223d15-->
[Ajuste fino completo frente a QLoRA]{.kicker}

<!--en:c7d52f78-->
La función de dimensionamiento suma el estado de los parámetros ($12\text{ B/param}$ sin pesos principales, o $16\text{ B/param}$ con ellos) más el costo adicional de activaciones y espacio de trabajo:

<!--en:8264dac2-->
- **Ajuste fino completo de 7B ($\approx 86\text{--}112\text{ GiB}$):** Supera cualquier GPU de escritorio de consumo ($16\text{--}32\text{ GB}$).

<!--en:2c439d6f-->
- **Cómo logra QLoRA ajustar 7B-8B en una tarjeta de 16 GB:**
  - Congela los pesos base en NormalFloat de 4 bits ($\sim 0.52\text{ B/param} \approx 4\text{ GiB}$ para 8B).
  - Entrena adaptadores de rango bajo en $\sim 1\%$ de los parámetros ($\approx 0.08\text{B} \times 12\text{ B} \approx 1\text{ GiB}$) y deja $\sim 11\text{ GiB}$ para activaciones y logits.

<!--en:c9d41ea0-->
::: {.slide title="Cota de ancho de banda en decodificación autorregresiva"}

<!--en:f7af5858-->
[Modelo roofline de inferencia]{.kicker}

<!--en:4beaeab1-->
- **Ejemplo resuelto (modelo denso de 8B en 4 bits):** Transfiere $B_w = 4.0\text{ GB}$ de pesos más $B_{\text{kv}} \approx 0.5\text{ GB}$ de caché KV de 4K en BF16 ($4.5\text{ GB/token}$ en total).

<!--en:8eac1c58-->
- **Por qué el cómputo queda inactivo:** Ejecutar $16\text{ GFLOPs}$ sobre $4.5\text{ GB}$ da $I \approx 3.5\text{ FLOP/B}$, es decir, $40\times\text{--}85\times$ por debajo del punto de transición de la GPU.

<!--en:11107663-->
::: {.slide title="Clasificación de hardware según la cota de ancho de banda"}

<!--en:4364a2e8-->
[Orden por ancho de banda]{.kicker}

<!--en:76672644-->
Aplicar $\beta / (4.5\text{ GB})$ a tarjetas dedicadas de consumo, equipos de memoria unificada y una H100 de centro de datos predice la velocidad de generación con un margen de un factor de dos:

<!--en:d14e3189-->
- **El ancho de banda fija el techo:**
  - Una H100 SXM ($3{,}350\text{ GB/s}$) limita la decodificación a $\le 744\text{ tok/s}$.
  - Una RTX 5090 o PRO 6000 ($1{,}792\text{ GB/s}$) alcanza $\le 398\text{ tok/s}$.
  - Un DGX Spark ($273\text{ GB/s}$) y un Strix Halo ($256\text{ GB/s}$) se sitúan ambos en $\le 57\text{--}61\text{ tok/s}$, aunque el Spark cuesta el doble y tiene mucho más cómputo.

<!--en:efe33c47-->
::: {.slide title="Cómo los contextos largos desplazan el cuello de botella a la caché KV"}

<!--en:1053cc5f-->
[Aritmética de contexto largo]{.kicker}

<!--en:17d55b40-->
- **Llama 3.1 8B ($128\text{ KiB/token}$):** La caché KV crece de $0.5\text{ GB}$ a $4\text{K}$ ($11\%$ del tráfico) a $4.0\text{ GB}$ a $32\text{K}$ ($50\%$) y **$16.0\text{ GB}$ a $128\text{K}$** ($80\%$ del tráfico, lo que desborda una tarjeta de 16 GB).

<!--en:87c1bf1a-->
- **Rendimientos decrecientes al cuantizar solo pesos:** Los pesos de 4 bits aceleran la decodificación $3.6\times$ con contexto de $4\text{K}$, pero solo $1.6\times$ a $128\text{K}$ salvo que también se cuantice la caché KV.

<!--en:e850e799-->
::: {.slide title="Dos familias de hardware local"}

<!--en:acf23fe9-->
[Panorama del hardware]{.kicker}

<!--en:90a6d62c-->
Representar las máquinas según **capacidad de memoria** (horizontal) frente a **ancho de banda de memoria** (vertical) revela una clara división arquitectónica:

<!--en:e2215859-->
- **GPU dedicadas de consumo (arriba a la izquierda):** Combinan GDDR6X/GDDR7 ultrarrápida ($896\text{--}1792\text{ GB/s}$) con capacidad modesta ($16\text{--}32\text{ GB}$). Rápidas para entrenamiento y modelos pequeños o medianos.

<!--en:5af0f79e-->
- **Sistemas de memoria unificada (abajo a la derecha):** Combinan gran capacidad LPDDR5X ($64\text{--}512\text{ GB}$) con menor ancho de banda ($256\text{--}1200\text{ GB/s}$). Ejecutan modelos enormes en local a tasas de tokens más bajas.

<!--en:a688785d-->
- **Tarjetas de estación de trabajo y centro de datos (parte superior del eje de ancho de banda):** La RTX PRO 6000 ($96\text{ GB}$, $1.79\text{ TB/s}$) y una H100 alquilada ($80\text{ GB}$, $3.35\text{ TB/s}$) son las más rápidas con capacidad moderada, a precios de cinco cifras; nada alcanza la esquina superior derecha.

<!--en:fd446b99-->
::: {.slide title="GPU dedicadas de entrada: 5070 Ti frente a 3090 usada"}

<!--en:4823fc5d-->
[Tarjetas de escritorio de 16 GB a 24 GB]{.kicker}

<!--en:a7389bae-->
- **RTX 5070 Ti nueva (16 GB GDDR7, $896\text{ GB/s}$):** Ejecuta todos los cuadernos de D2L en una sola GPU ($< 13\text{ GiB}$), QLoRA de 7B-8B y Tensor Core Blackwell nativos **FP8/FP4** con $300\text{ W}$ y garantía comercial.

<!--en:1c8e3ef7-->
- **RTX 3090 de segunda mano (24 GB GDDR6X, $936\text{ GB/s}$):** Sacrifica la compatibilidad con FP8/FP4 y la garantía a cambio de **$+8\text{ GB}$ de VRAM adicional** a un precio de mercado similar ($\sim\$1{,}250\text{--}1{,}450$).

<!--en:8dc096e7-->
::: {.slide title="Entrenamiento de escritorio de gama alta: estación RTX 5090"}

<!--en:189c7d54-->
[Diseño equilibrado del sistema]{.kicker}

<!--en:f5392d9f-->
Dar el salto a **32 GB GDDR7 a $1.79\text{ TB/s}$** (RTX 5090, precio de mercado $\approx \$6{,}000\text{--}8{,}000$ en nov. de 2026) admite ajustes finos completos de hasta $\sim 2\text{B}$ de parámetros y QLoRA hasta $\sim 30\text{B}$:

<!--en:2f2789f5-->
- **Envolvente térmica y eléctrica:** La GPU sola disipa **$575\text{ W}$**; NVIDIA especifica una fuente de alimentación de **$1000\text{ W}$**, un chasis de alto flujo de aire y capacidad suficiente en el circuito eléctrico.

<!--en:410119ce-->
- **Alimentar la GPU ($\approx \$8{,}500\text{--}12{,}500$ el equipo completo):** Combinar con una CPU de 16 núcleos, $64\text{--}128\text{ GB}$ de RAM DDR5 y SSD NVMe PCIe Gen4/5 rápidos para que la carga de datos y el guardado de checkpoints no frenen el cómputo.

<!--en:6704ccdd-->
- **Límites multi-GPU en consumo:** Ninguna tarjeta de consumo posterior a la 3090 tiene NVLink, y las placas base de escritorio rara vez ofrecen varias ranuras PCIe x16 completas sin plataformas Threadripper o EPYC.

<!--en:b8f5cfba-->
::: {.slide title="Arquitectura de memoria unificada: capacidad frente a ancho de banda"}

<!--en:b2910723-->
[Inferencia local de modelos grandes]{.kicker}

<!--en:01d75594-->
¿Cómo puede un mini-PC o un Mac Studio ejecutar un modelo de lenguaje de 70B o 120B que no cabe en una RTX 5090?

<!--en:1819b934-->
- **Eliminación del cuello de botella de copia por PCIe:** Las GPU dedicadas copian tensores por PCIe entre la DDR5 del sistema anfitrión y un pequeño bloque de VRAM GDDR7 soldada.

<!--en:24113e35-->
- **Memoria LPDDR5X compartida:** Los sistemas de memoria unificada conectan directamente los núcleos de CPU y GPU a un único bloque amplio de LPDDR5X de bus ancho ($64\text{--}512\text{ GB}$).

<!--en:f705c159-->
- **Compromiso físico:** Se obtiene $4\times\text{--}16\times$ más capacidad de memoria que en una GPU de escritorio, con un $15\%\text{--}65\%$ del ancho de banda de memoria de una RTX 5090.

<!--en:45184d67-->
::: {.slide title="Comparación de sistemas de memoria unificada (nov. 2026)"}

<!--en:50b6ea44-->
[Catálogo de memoria unificada]{.kicker}

<!--en:59b11367-->
- **Nivel de $256\text{--}273\text{ GB/s}$ (128 GB):** AMD Strix Halo ($\sim\$3.4\text{K--}4.4\text{K}$) ofrece el equipo de 128 GB más económico, mientras que NVIDIA DGX Spark ($\$5\text{K--}7\text{K}$) añade CUDA nativo y un prefill de prompts $2.4\times$ más rápido.

<!--en:86065120-->
- **Nivel de $614\text{--}1{,}200\text{ GB/s}$ (Apple Silicon):** Mac Studio y MacBook Pro M5 Max ($128\text{ GB}$, $614\text{ GB/s}$) y M5 Ultra (hasta $512\text{ GB}$, $1.2\text{ TB/s}$) duplican o cuadruplican el ancho de banda de decodificación en memoria unificada.

<!--en:b990f493-->
::: {.slide title="Por qué la mezcla de expertos (MoE) destaca en memoria unificada"}

<!--en:5e8101e3-->
[Decodificación densa frente a dispersa]{.kicker}

<!--en:1318e589-->
- **Denso de 70B (4 bits, $\sim 40\text{ GB}$ leídos/token):** Cabe en 128 GB de memoria unificada, pero leer $40\text{ GB}$ por token se queda en $< 7\text{ tok/s}$ en Strix Halo o Spark ($256\text{--}273\text{ GB/s}$).

<!--en:1a0f7bca-->
- **MoE `gpt-oss-120b` (117B totales, 5.1B activos/token):** Necesita $\sim 59\text{ GiB}$ de capacidad para alojar todos los expertos, pero lee solo **$\sim 3\text{--}3.5\text{ GB/token}$**, y decodifica a **$50\text{--}60\text{ tok/s}$** en Strix/Spark y a **$115\text{--}120\text{ tok/s}$** en M5 Ultra.

<!--en:aaa00cd1-->
::: {.slide title="El cómputo de prefill distingue máquinas de igual ancho de banda"}

<!--en:7e7ae4eb-->
[Procesamiento del prompt frente a decodificación]{.kicker}

<!--en:bedef404-->
- **Chat corto (prompt de 500 tokens + respuesta de 500 tokens):** Domina el ancho de banda de decodificación, por lo que DGX Spark ($273\text{ GB/s}$) y Strix Halo ($256\text{ GB/s}$) terminan en tiempos similares ($8.5\text{ s}$ frente a $10.5\text{ s}$).

<!--en:076e1300-->
- **Prompt de agente de programación de 30 000 tokens:** El prefill está limitado por cómputo; los Tensor Core Blackwell del Spark procesan el prefill a $2{,}400\text{ tok/s}$ frente a $1{,}000\text{ tok/s}$ y reducen el tiempo hasta el primer token de **$30.0\text{ s} \to 12.5\text{ s}$** ($2.4\times$ más rápido).

<!--en:71468c60-->
::: {.slide title="GPU de estación de trabajo y punto de equilibrio entre alquilar y comprar"}

<!--en:ffcf5006-->
[Costo total de propiedad]{.kicker}

<!--en:db9875b4-->
La **RTX PRO 6000 Blackwell** ofrece **96 GB GDDR7 a $1.79\text{ TB/s}$** ($\$16{,}000$, nov. 2026); cuatro tarjetas Max-Q de 300 W suman $384\text{ GB}$ en un chasis por $\$64{,}000$, enlazadas por PCIe 5.0 de $64\text{ GB/s}$. ¿Cuándo conviene más comprar que alquilar?

<!--en:b7e20bcd-->
- **Punto de equilibrio simple:** Dividir una estación de trabajo RTX 5090 de $\$10{,}500$ entre una tarifa de mercado de $\$2.00/\text{hr}$ para H100 da **$5{,}250$ horas productivas** ($\approx 1.8\text{ years}$ a $8\text{ hr/day}$, todos los días).

<!--en:7c4810de-->
- **Punto de equilibrio TCO completo con consumo, reventa y velocidad relativa $s$:**
  $$H = \frac{C_{\text{buy}} - R_{\text{resale}}}{s \cdot r_{\text{cloud}} - p_{\text{kW}} \cdot e_{\text{kWh}}}$$
  Al tener en cuenta que una H100 realiza entre $1.9\times$ (decodificación limitada por ancho de banda) y $4.7\times$ (entrenamiento limitado por cómputo) más trabajo por hora, más $0.9\text{ kW} \times \$0.20/\text{kWh}$ de electricidad, el punto de equilibrio sube a **unos 4 años** (decodificación) o **unos 15 años** (entrenamiento) a $8\text{ hr/day}$. Comprar por privacidad, acceso inmediato y experimentación con el hardware; alquilar para picos de escala.

<!--en:761c46b2-->
::: {.slide title="Verificación de benchmarks y filtrado de ruido sintético"}

<!--en:1b250133-->
[Rigor en las fuentes]{.kicker}

<!--en:6e8addc1-->
- **Comprobación básica de límites físicos:** Cualquier blog que afirme que una tarjeta de $900\text{ GB/s}$ decodifica un modelo denso de $35\text{ GB}$ a $45\text{ tok/s}$ ($1{,}575\text{ GB/s} > 900\text{ GB/s}$) incumple la cota de ancho de banda.

<!--en:af83594b-->
- **Modelo afín calibrado y fuentes primarias:** Ajustar el costo adicional por token $t_0$ y la eficiencia del bus $\eta \in [0.6, 0.85]$ a partir de los debates estandarizados de `llama-bench`, las reseñas de ServeTheHome/Level1Techs y los registros de `r/LocalLLaMA`.

<!--en:5ea85b37-->
::: {.slide title="Repaso de conceptos: dimensionamiento de hardware y cotas roofline"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:a1144914-->
Resolver estos tres cálculos de dimensionamiento de hardware:

<!--en:ad4fd1ba-->
1. Se desea aplicar un ajuste fino a Llama 3.1 8B con LoRA ($1\%$ de parámetros entrenables, $6\text{ GiB}$ de activaciones y $2\text{ GiB}$ de espacio de trabajo) en una **RTX 5070 Ti de 16 GB**. ¿Cabe LoRA estándar (pesos base congelados en BF16) o se necesita QLoRA (pesos base congelados en 4 bits)?

<!--en:6b048553-->
2. Comparar un modelo denso de 30B y un modelo **MoE 30B-A3B** ($30\text{B}$ de parámetros totales, $3\text{B}$ activos por token), ambos cuantizados a 4 bits ($0.5\text{ B/param}$). Sin contar la caché KV, ¿cuál es la cota de ancho de banda en decodificación en un Mac Studio M5 Max ($614\text{ GB/s}$)?

<!--en:825e5e16-->
3. ¿Por qué no puede ejecutarse el modelo MoE 30B-A3B en una RTX 5070 Ti de 16 GB aunque solo lea $1.5\text{ GB}$ de pesos por token?

<!--en:98b6bc76-->
::: {.slide title="Repaso de conceptos: dimensionamiento de hardware y cotas roofline (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:b3c730e5-->
1. **LoRA estándar en BF16 no cabe:** Solo los pesos congelados en BF16 ocupan $8\text{B} \times 2\text{ B} \approx 14.9\text{ GiB}$, más $1\text{ GiB}$ de estado de los adaptadores $+ 8\text{ GiB}$ de activaciones y espacio de trabajo $\approx 23.9\text{ GiB} > 16\text{ GB}$. **QLoRA cabe con holgura:** Los pesos base en 4 bits ocupan $\approx 3.9\text{ GiB} + 0.9\text{ GiB}$ de adaptadores $+ 8\text{ GiB} \approx 12.8\text{ GiB} < 16\text{ GB}$.

<!--en:abdc26da-->
2. **Denso 30B** lee $15\text{ GB/tok}$ $\implies$ $614 / 15 \approx \mathbf{41\text{ tok/s}}$. **MoE 30B-A3B** lee $1.5\text{ GB/tok}$ $\implies$ $614 / 1.5 \approx \mathbf{409\text{ tok/s}}$ ($10\times$ más rápido).

<!--en:9896874a-->
3. **Capacidad frente a ancho de banda:** Los $30\text{B}$ de parámetros ($\approx 15\text{ GB}$ más la caché KV y los búferes de ejecución $> 16\text{ GB}$) deben permanecer residentes en memoria porque cualquier experto puede activarse en el siguiente token.

<!--en:798707f1-->
::: {.slide title="Resumen: selección de hardware según la carga de trabajo"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:fcfb914c-->
| Perfil de carga de trabajo | Restricción física limitante | Gama de hardware recomendada (nov. 2026) |

<!--en:84b18e79-->
| **Cuadernos de D2L y QLoRA 7B-8B** | $\ge 16\text{ GB}$ de VRAM + conjunto de componentes de software CUDA | **RTX 5070 Ti (16 GB)** o **RTX 3090 de segunda mano (24 GB)** |

<!--en:debe0365-->
| **Entrenamiento de escritorio y QLoRA 30B** | $32\text{ GB}$ de VRAM + alto ancho de banda GDDR7 ($1.79\text{ TB/s}$) | **Estación de trabajo RTX 5090** (fuente de $1000\text{ W}$, 64-128 GB de RAM) |

<!--en:13b6df5b-->
| **Inferencia local MoE 70B-120B (chat)** | Capacidad de $64\text{--}128\text{ GB}$ a bajo precio de compra | **AMD Strix Halo (128 GB)** o **Mac Studio M5 Max** |

<!--en:2d99ba16-->
| **MoE local 70B-120B + agentes de prompt largo** | Capacidad de $128\text{ GB+}$ + prefill rápido / mayor ancho de banda | **NVIDIA DGX Spark (128 GB)** o **Mac Studio M5 Ultra (hasta 512 GB)** |

<!--en:e5621b75-->
| **LoRA local 70B / 70B sin cuantizar** | $96\text{--}384\text{ GB}$ al ancho de banda completo de $1.79\text{ TB/s}$ | **1-4$\times$ RTX PRO 6000 (96 GB)** (comparar primero con horas de H100 alquiladas) |

<!--en:2d28f0ee-->
| **Entrenamiento multi-GPU con paralelismo de tensores** | Interconexión GPU a GPU de alta velocidad ($450+\text{ GB/s}$) | **Alquilar nodos en la nube con NVLink** (las tarjetas de consumo y estación de trabajo usan PCIe de $64\text{ GB/s}$) |
