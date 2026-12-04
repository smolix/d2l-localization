<!--en:48166296-->
# Computación en la nube

<!--en:f354a725-->
La mayoría de quienes leen este libro ejecutan sus cuadernos en una computadora portátil, en una GPU de escritorio o en un servicio alojado como Colab (:numref:`sec_hosted_notebooks`). Tarde o temprano, un proyecto supera los límites de las tres opciones: el preprocesamiento dura más que una sesión alojada, un modelo necesita 80 GB de memoria de acelerador o un experimento requiere varias GPU a la vez. La solución habitual consiste en alquilar una máquina por horas, lo que plantea dos preguntas. ¿Qué máquina debemos alquilar y cuánto costará un resultado completo? ¿Y cómo trabajamos en una máquina que puede desaparecer en cualquier momento?

<!--en:e15a7879-->
Los precios cambian cada mes, por lo que las cifras siguientes son ejemplos fechados y no un catálogo. Dos ideas perduran más allá de esas cifras. Una máquina se elige por su costo por resultado completo y no por su precio por hora, y toda instancia alquilada se trata como desechable: todo lo importante se copia a un almacenamiento duradero antes de eliminar la instancia. Los propios cuadernos de este libro requieren hardware modesto: se ejecutan en tarjetas RTX 4090 de 24 GB y la mayoría usa menos de 8 GB, de modo que una máquina alquilada de 24 GB ejecuta todos los cuadernos de una sola GPU. Solo las secciones multi-GPU del :numref:`chap_performance` necesitan más de una tarjeta.

<!--en:0b494136-->
## El mercado de alquiler

<!--en:039d70c2-->
### Tres niveles de proveedores

<!--en:30316478-->
El alquiler de GPU lo ofrecen tres tipos de empresas, que se diferencian menos por el hardware que por los servicios que lo rodean y por quién lo opera (:numref:`fig_tools_cloud_spectrum`).

<!--en:f33c04bb-->
![Las opciones en la nube intercambian integración gestionada y gobernanza por dispersión de precios y responsabilidad operativa.](../img/tools-cloud-spectrum.svg)

<!--en:6c780629-->
* **Hiperescaladores** (hyperscalers) como AWS, Google Cloud y Microsoft Azure venden GPU dentro de una nube completa: gestión de identidades, redes virtuales, almacenamiento gestionado y todos los servicios complementarios. Sus precios de GPU bajo demanda son los más altos, y las instancias más grandes suelen requerir una solicitud de cuota o contacto con el equipo comercial. Resultan adecuados para trabajos cuyos datos ya residen en esa nube, proyectos con requisitos de cumplimiento normativo y entrenamientos que forman parte de un sistema gestionado más amplio. Google también alquila TPU, que ejecutan el código JAX de este libro; un chip v5e cuesta 1.20 dólares por hora en noviembre de 2026.

<!--en:0444c838-->
* **Proveedores especializados en GPU** como Lambda, Nebius, Voltage Park y CoreWeave alquilan aceleradores con interconexión rápida e imágenes de aprendizaje automático, y poco más. En noviembre de 2026, una H100 cuesta entre 2 y 6 dólares por hora de GPU en este nivel, y Lambda, Nebius y Voltage Park permiten que una cuenta nueva lance una instancia sin contactar con ventas. Este nivel resulta adecuado para ejecuciones de entrenamiento considerables que no necesitan los demás servicios de un hiperescalador.

<!--en:821cbf86-->
* **Mercados de cómputo** (marketplaces) como Vast.ai y RunPod agrupan máquinas de numerosos operadores independientes, incluidas GPU de consumo que las grandes nubes no ofrecen. Presentan los precios por hora más bajos: en noviembre de 2026, una RTX 4090 cuesta de 0.30 a 0.50 dólares por hora y una H100 parte de unos 1.80 dólares. La calidad varía según la oferta. La fiabilidad del anfitrión, la velocidad del disco y la calidad de la red cambian de un equipo a otro, y el código se ejecuta en la máquina de un tercero. Esto basta para prácticas de curso y datos públicos, pero no es apropiado para información sensible salvo que el trabajo se ejecute en un nivel de centro de datos verificado, como Secure Cloud de RunPod.

<!--en:e7ccf5d8-->
### Una instantánea fechada de precios

<!--en:2a678855-->
Los precios varían según la región, la disponibilidad, el compromiso de uso y el anfitrión. La :numref:`tab_cloud_prices` ilustra la dispersión entre niveles; conviene comprobar las tarifas vigentes antes de contratar.

<!--en:6a1855b9-->
:Instantánea de alquiler de GPU, bajo demanda, por GPU (noviembre de 2026)

<!--en:03395bfe-->
| Proveedor (nivel) | Opción económica de GPU | ≈ \$/h | 1× H100 80 GB ≈ \$/h |

<!--en:abed5e1b-->
| Vast.ai (mercado) | RTX 4090 24 GB | 0.30-0.50 | 1.80-2.40 |

<!--en:55559b2c-->
| RunPod (mercado) | RTX 4090 24 GB | 0.34-0.89 | 1.99-3.99 |

<!--en:a5ceef48-->
| Lambda (especialista) | A100 40 GB | 1.99 | 3.29-4.29 |

<!--en:59e0af8d-->
| Nebius (especialista) | RTX PRO 6000 96 GB | 1.80 | 4.50 |

<!--en:cd8e0177-->
| Voltage Park (especialista) | H100 80 GB (único precio publicado) | 1.99 | 1.99 |

<!--en:364ebbcb-->
| AWS (hiperescalador) | L4 24 GB (g6.xlarge) | 0.80 | 6.88 (p5) |

<!--en:14e4eafc-->
| Azure (hiperescalador) | T4 16 GB (NC4as T4 v3) | 0.53 | 6.98 (NC40ads H100 v5, 94 GB) |

<!--en:90ef12ac-->
| Google Cloud (hiperescalador) | L4 24 GB (g2-standard-4) | 0.71 | ≈ 11 (A3 de 8 GPU) |

<!--en:4e94d595-->
Los intervalos de RunPod abarcan desde anfitriones comunitarios hasta su nivel de centro de datos. La instancia H100 de una sola GPU de Azure incorpora la H100 NVL de 94 GB. Google Cloud vende la H100 bajo demanda únicamente como una máquina de 8 GPU, con el precio expresado por GPU.

<!--en:a6cce338-->
Conviene hacer dos matices. Primero, el precio de los nodos multi-GPU escala aproximadamente de forma lineal con el número de GPU, pero la interconexión no: una máquina de 8×H100 con NVLink es una herramienta distinta de ocho tarjetas PCIe, y el entrenamiento intensivo en comunicación (:numref:`sec_training_systems`) pone de manifiesto la diferencia. Segundo, lo más reciente no siempre resulta más barato por unidad de trabajo. Las instancias B200 cuestan entre 7 y 14 dólares por hora de GPU en noviembre de 2026, y solo compensan cuando un trabajo aprovecha su mayor memoria y su throughput en FP8/FP4.

<!--en:3b626a76-->
### Costo por resultado completo

<!--en:af6755f3-->
El precio por hora es el término más visible de una suma mayor que también incluye el tiempo de configuración, el tiempo de inactividad mientras se depura, el almacenamiento que sigue facturándose tras la ejecución, el egreso de datos (data egress) y el tiempo de ingeniería. Por tanto, una GPU más rápida y cara puede reducir el costo de un experimento *completo*. El modelo siguiente calcula cuál de tres GPU de un mercado de cómputo completa un trabajo al menor costo cuando este tarda ocho horas en la más lenta. Puede volver a ejecutarlo con sus propios supuestos:

<!--en:d4185e1b-->
Las facturas ascienden a 5.40, 8.60 y 9.92 dólares, de modo que la factura favorece a la tarjeta económica. Media hora de tiempo de ingeniería lleva los totales a 35.40, 38.60 y 39.92 dólares, mucho más próximos aunque en el mismo orden. Si la tarjeta lenta requiere una ronda de depuración adicional de media hora frente a la rápida, su total supera los 65 dólares y el orden se invierte; por ello, el número de rondas debe figurar en el modelo de costos tanto como el precio por hora. El tamaño de la carga de trabajo importa aún más: un ajuste fino con LoRA de un modelo de 7B puede tardar horas en una sola GPU de consumo, mientras que el preentrenamiento de un modelo de lenguaje pequeño puede requerir miles de horas de GPU. Estime la carga de trabajo antes de comparar pequeñas diferencias en el precio por hora.

<!--en:89cb8cd2-->
Dos costos pasan fácilmente desapercibidos:

<!--en:870a1ee4-->
* **La capacidad spot e interrumpible** suele ofrecer descuentos de la mitad o más y resulta adecuada para trabajos que guardan checkpoints y se reanudan de forma limpia (:numref:`sec_training_systems`), no para sesiones interactivas ni ejecuciones sin checkpoints. AWS avisa con dos minutos de antelación, Google Cloud concede de forma predeterminada un periodo de apagado de como máximo 30 segundos y una instancia interrumpible de Vast.ai se detiene y termina sus procesos en cuanto otra puja la supera. Pruebe la recuperación antes de la ejecución larga, no durante ella.

<!--en:4031bbf8-->
* **Tarifas de egreso.** En noviembre de 2026, AWS y Azure cobran unos 0.09 dólares por GB de datos enviados a internet más allá de los primeros 100 GB al mes. Descargar un checkpoint de 140 GB a diario durante un mes cuesta unos 370 dólares, más que mantener una RTX 4090 de un mercado de cómputo en funcionamiento continuo (720 horas a 0.44 dólares, unos 320 dólares). Mantenga los datos y el cómputo en la misma región y prefiera proveedores que no cobren por el egreso, entre ellos RunPod, cuando el flujo de trabajo transfiera artefactos de gran tamaño.

<!--en:a45e3f3e-->
## Trabajo en una máquina alquilada

<!--en:181ce5c9-->
### Configuración y comprobaciones de la instancia

<!--en:444ebe16-->
Una instancia nueva es una máquina desconocida, y los primeros minutos en ella
deciden si es fiable para una ejecución larga. Parta de la imagen actual de
aprendizaje profundo del proveedor, que ya trae preinstalados los
controladores, CUDA y el entorno de ejecución de contenedores; una imagen
básica del sistema operativo exige una configuración que luego habrá que
reproducir. Conéctese mediante el túnel SSH de la
:numref:`sec_interactive_development`, que funciona igual en todos los
proveedores, o con VS Code Remote SSH. Ejecute las tareas largas dentro de
`tmux` para que una desconexión de SSH no interrumpa el entrenamiento, y
compruebe primero la máquina:

<!--en:501c4493-->
Una prueba rápida de verificación (smoke test) —pasar un lote por el
modelo, escribir un checkpoint y volver a leerlo— detecta problemas que los
indicadores de estado del proveedor pasan por alto: controladores defectuosos,
discos llenos, montajes de solo lectura y conjuntos de datos que se transmiten
demasiado despacio para mantener ocupada la GPU.

<!--en:3be3f75a-->
### Instancias desechables, resultados duraderos

<!--en:58d2e1d2-->
Una instancia alquilada puede ser desalojada por el proveedor, fallar o
eliminarse por error, y el trabajo que contiene debe sobrevivir a los tres
casos.

<!--en:3c76535a-->
![Aprovisionar el cómputo, conectarse de forma segura, guardar checkpoints en almacenamiento duradero y eliminar la máquina virtual; reanudar desde ese almacenamiento en una máquina de reemplazo.](../img/tools-cloud-lifecycle.svg)

<!--en:1d06494e-->
El flujo de trabajo de la :numref:`fig_tools_cloud_lifecycle` separa el ciclo de
vida de la máquina del ciclo de vida del trabajo. El código se guarda en Git y
se clona en la instancia. Los datos y los checkpoints se copian a un
almacenamiento duradero de objetos (S3, GCS o el servicio de volúmenes del
proveedor) con la periodicidad que controla la tarea. Así, perder la instancia
cuesta como máximo el trabajo posterior al último checkpoint, y una máquina de
reemplazo reanuda la ejecución desde el almacenamiento.

<!--en:a4f4c885-->
Cuando termine el experimento, elimine todo lo que genere facturación: la
instancia, sus discos e instantáneas, las direcciones IP reservadas y los
buckets en desuso. Configure una alerta de facturación el primer día. Una GPU
inactiva se factura a la misma tarifa que una ocupada. Las alertas llegan con
retraso respecto al consumo, de modo que la cuota de GPU de la cuenta es lo que
limita la pérdida ante una credencial filtrada.

<!--en:ace9a186-->
Ya podemos elegir una máquina alquilada según el costo de un resultado
completo y mantener el trabajo a salvo cuando la máquina falle. Una GPU que
permanece ocupada casi todos los días del año acaba costando más en alquiler
que en compra, y la :numref:`sec_hardware_buyers` analiza qué hardware conviene
adquirir.

<!--en:30ac03ff-->
## Resumen

<!--en:822c7fbc-->
La mayoría de los cuadernos del libro requieren menos de 8 GB de memoria de GPU y todos los cuadernos de una sola GPU caben en una tarjeta de 24 GB, por lo que las facturas de alquiler elevadas aparecen sobre todo a escala de modelos de lenguaje. El mercado de GPU en la nube abarca hiperescaladores, especialistas en GPU y mercados de cómputo, y ofrece diferencias de precio de varios factores para los mismos chips junto con niveles muy distintos de integración gestionada, fiabilidad y confianza operativa. Compare siempre las máquinas según el costo total por resultado completo en lugar de la tarifa horaria anunciada, e incluya la configuración, las rondas de depuración, el almacenamiento persistente, el egreso de datos y el tiempo de ingeniería. La capacidad spot reduce la factura de cómputo en tareas con checkpoints y reiniciables, pero no es adecuada para sesiones interactivas ni para ejecuciones sin checkpoints, y las tarifas de egreso entre nubes penalizan rápidamente las transferencias repetidas de checkpoints grandes. Trate cada instancia alquilada como desechable: arranque desde una imagen preconfigurada, conéctese por un túnel SSH dentro de `tmux`, envíe los checkpoints a un almacenamiento duradero y elimine todos los recursos facturables en cuanto termine la ejecución.

<!--en:2294243a-->
## Ejercicios

<!--en:c409e02e-->
1. [code] **Pico de memoria y tamaño del lote.** La mayoría de los cuadernos
   del libro consumen menos de 8 GB de memoria de GPU, de modo que una tarjeta
   de 24 GB de la :numref:`tab_cloud_prices` deja margen para un lote mayor.
   Ejecute el ajuste fino del codificador de la [:numref:`sec_natural-language-inference-bert`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_bert`]{.content-visible when-profile="staging"} en una
   GPU, por ejemplo en un cuaderno alojado en la nube
   (:numref:`sec_hosted_notebooks`), una vez con su tamaño de lote original y
   otra con la mitad. Registre el pico de cada una de las tres vistas de la
   memoria de la GPU de la :numref:`fig_bg_allocator` en ambas ejecuciones.
    1. ¿Cuál de las tres vistas decide si una ejecución cabe en una tarjeta y
       por qué?
    1. Ajuste el pico de esa vista como una función lineal del tamaño del lote
       y prediga el mayor lote que cabe en una tarjeta de 24 GB y en una de
       80 GB. ¿Qué parte de la memoria representa el intercepto?
    1. Ejecute un tamaño de lote intermedio entre sus dos ejecuciones, o la
       predicción para 24 GB si dispone de una tarjeta así, y compare el pico
       medido con la predicción lineal.
   :exlabel:`ex_cloud-instances-peak-memory`

<!--en:b16ce611-->
1. **Frontera de confianza.** Una tarea de ajuste fino lee sus datos de
   entrenamiento desde un almacenamiento de objetos mediante una clave de
   acceso guardada en la instancia y escribe los checkpoints en el disco local
   de esta.
    1. Los datos son un conjunto de datos público y la tarea se ejecuta en un
       sistema anfitrión de un mercado de cómputo. Además del conjunto de
       datos, ¿qué puede leer o modificar el operador del anfitrión mientras se
       ejecuta la tarea? ¿Cuáles de esos elementos importan aunque los datos
       sean públicos? ¿Por qué cifrar el disco de la instancia no los protege
       frente al operador del anfitrión?
    1. Los datos son los historiales médicos de un hospital y la tarea pasa a
       un hiperescalador. ¿Qué partes pueden seguir leyendo los datos y los
       checkpoints mientras se ejecuta la tarea? Además de los controles
       técnicos, ¿qué debe existir antes de poder subir los historiales?

<!--en:95619864-->
1. [code] **Tiempo de ingeniería en el modelo de costos.** En
   `#cloud-instances-cost-model`, la columna `complete` suma
   `setup_hours * engineer_per_hour` a la factura.
    1. Explique por qué este término no puede cambiar qué GPU resulta más
       barata, sea cual sea el valor de `engineer_per_hour`, siempre que
       `setup_hours` sea igual para las tres GPU.
    1. Quien espera los resultados o supervisa la ejecución dedica a ello una
       fracción $f$ de `wall_hours`. Sume ese tiempo a razón de
       `engineer_per_hour` en `complete` y halle el valor de $f$ para el que la
       H100 y la RTX 4090 cuestan lo mismo. ¿A cuántos minutos de atención
       durante la ejecución de 8 horas en la RTX 4090 corresponde ese valor?
    1. Omita ambos términos de ingeniería. ¿Qué valor de `relative_speed`
       necesitaría la H100 para igualar a la RTX 4090 solo en la factura?
    1. Obtenga los precios bajo demanda actuales de las tres GPU en uno de los
       mercados de cómputo de la :numref:`tab_cloud_prices`, anote la fecha y
       vuelva a calcular la fracción de equilibrio $f$. ¿Cambia en más de un
       factor de dos?
   :exlabel:`ex_cloud-instances-engineering-time`

<!--en:47408d3e-->
1. [code] **Script de prueba rápida de verificación.** Escriba un script que
   una máquina alquilada deba superar antes de una ejecución larga. El script
   entrena un modelo pequeño de su elección en `d2l.FashionMNIST` y termina con
   un mensaje claro ante la primera comprobación fallida.
    1. Implemente cuatro comprobaciones: que el acelerador indicado en la línea
       de comandos sea visible; que el directorio de checkpoints disponga de un
       número dado de bytes libres; que se ejecute un paso de entrenamiento en
       el acelerador; y que un checkpoint escrito con `d2l.save_checkpoint` y
       vuelto a leer con `d2l.load_checkpoint` reproduzca exactamente cada
       parámetro y cada tensor del optimizador.
    1. Añada una quinta comprobación que compare los lotes por segundo que
       entrega el iterador de datos con los pasos de entrenamiento por segundo
       que sostiene el modelo con un lote ya cargado en el dispositivo. ¿Por
       qué deben medirse ambas tasas por separado?
    1. Provoque cada fallo en su propia máquina. Pida más espacio libre del que
       tiene el disco, configure el directorio de checkpoints como de solo
       lectura y ralentice el iterador con un `time.sleep` por lote. Ejecute la
       prueba de solo lectura como un usuario sin privilegios de root, ya que
       root ignora los permisos de los directorios. Sin el script, ¿cuándo
       habría salido a la luz cada fallo en una ejecución de 8 horas que guarda
       un checkpoint cada hora? ¿Cuál de ellos nunca detendría la ejecución?
   :exlabel:`ex_cloud-instances-smoke-test`

<!--en:c4992092-->
1. **NVLink o PCIe.** ● Dos proveedores ofrecen ocho H100 al mismo precio por
   hora de GPU. Un nodo conecta las GPU con NVLink y el otro solo mediante
   PCIe 5.0. Una tarea con paralelismo de datos entrena un Transformer con $N$
   parámetros y gradientes en BF16, de modo que $S = 2N$ bytes intervienen en
   el tiempo de comunicación (:numref:`sec_multi_gpu`). Cada GPU procesa $b$
   tokens por paso, lo que cuesta $6Nb$ operaciones de punto flotante
   (:numref:`sec_scaling-laws`). Tome el ancho de banda del bus
   $1/\beta_\textrm{link}$ como la tasa nominal por dirección, 450 GB/s para
   NVLink y 64 GB/s para PCIe, y suponga que ambos nodos sostienen el 40 % de
   los 989 TFLOPS de cómputo denso en BF16 de la H100. Suponga que la
   comunicación no se solapa con el cómputo.
    1. Para $N = 1.3 \times 10^9$, calcule el tiempo de paso en cada nodo con
       $b = 16{,}384$ y con $b = 4{,}096$. ¿En qué fracción debe bajar el
       precio de PCIe para igualar al nodo con NVLink en costo por token?
    1. La razón entre el tiempo de comunicación y el tiempo de cómputo no
       depende de $N$, porque ambos tiempos crecen en proporción a ese valor
       (:numref:`sec_hardware`). En cada nodo, halle el número de tokens por
       GPU y paso para el que la comunicación tarda tanto como el cómputo.
    1. La acumulación de gradientes (:numref:`subsec_mp-accumulation`) comunica
       una vez cada $N_{\textrm{accumulation}}$ microlotes. ¿Cómo cambia el
       umbral hallado y qué cambia en el entrenamiento?

<!--en:5e51df06-->
1. **Reinicios en capacidad spot.** ● Una tarea necesita $T$ horas de cómputo.
   En capacidad spot, las interrupciones llegan según un proceso de Poisson con
   tiempo medio $M$ entre ellas. Tras cada interrupción, una instancia de
   reemplazo tarda $R$ horas en arrancar y la tarea vuelve a empezar desde
   cero. La capacidad spot cuesta una fracción $q$ del precio bajo demanda, y
   el tiempo de reinicio también se factura. No se producen interrupciones
   mientras arranca un reemplazo, y el tiempo transcurrido esperado hasta
   terminar es

   $$\mathbb{E}[T_{\textrm{wall}}] = \left(e^{T/M} - 1\right)(M + R).$$

   El problema :exref:`ex_hosted-notebooks-checkpoint-interval`b de la
   :numref:`sec_hosted_notebooks` deduce la fórmula correspondiente para una
   restauración que también puede sufrir interrupciones. Allí el factor
   $M + R$ pasa a ser $M e^{R/M}$.
    1. Para $T = 8$ h, $R = 0.25$ h y $q = 0.5$, calcule el costo esperado en
       capacidad spot como fracción del costo bajo demanda para $M = 24$, $8$ y
       $4$ h.
    1. Sean $R \ll M$ y $q = 0.5$. Demuestre que la capacidad spot es más
       barata en esperanza exactamente cuando $T$ está por debajo de un
       múltiplo fijo de $M$, y calcule ese múltiplo.
    1. Suponga ahora que la tarea escribe un checkpoint cada $\tau = \sqrt{2 \delta
       M}$ horas de cómputo, el intervalo de :citet:`Young.1974` del problema
       :exref:`ex_hosted-notebooks-checkpoint-interval`a, donde cada escritura
       tarda $\delta$ horas. Una interrupción pierde solo el trabajo posterior
       al último checkpoint. Aplique la fórmula de
       $\mathbb{E}[T_{\textrm{wall}}]$ a un segmento de longitud
       $\tau + \delta$ y halle el mayor $q$ para el que la capacidad spot es
       más barata en esperanza con $\delta = 2$ min, $R = 0.25$ h y $M = 24$,
       $8$, $4$, $2$ y $1$ h.
   :exlabel:`ex_cloud-instances-spot-restart`

<!--en:6f2f5d3a-->
[Discusiones](https://d2l.discourse.group/t/36843)

<!--en:f2f65b97-->
Computación en la nube: niveles de alquiler de GPU, costo por resultado completo y resiliencia en instancias spot<br>**hiperescaladores frente a especialistas y mercados · costo por resultado · NVLink frente a PCIe · reinicios spot · tarifas de egreso · VM desechables**

<!--en:de0a669e-->
::: {.slide title="Cuando un proyecto supera los entornos locales y alojados"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:734e2594-->
- **Tres límites que obligan a alquilar en la nube:** (1) El entrenamiento supera las sesiones o cuotas alojadas de 12 horas; (2) el ajuste fino completo o los contextos largos exigen $80\text{--}96\text{ GB}$ de HBM; (3) el escalado multi-GPU requiere NVLink de $450\text{--}900\text{ GB/s}$.

<!--en:e804ab1e-->
- **Dos reglas duraderas en la nube:** Elegir instancias por el **costo total por resultado completo** (nunca solo por el precio por hora) y tratar cada VM alquilada como **desechable**.

<!--en:d723510d-->
::: {.slide title="Tres niveles de proveedores de aceleradores en la nube"}

<!--en:e2ad9d75-->
[El mercado de alquiler]{.kicker}

<!--en:dd8c7c00-->
Los proveedores de alquiler de GPU se diferencian menos por el silicio que por los servicios gestionados asociados, la dispersión de precios y la frontera de confianza operativa:

<!--en:e8ac7f97-->
- **Hiperescaladores (AWS, GCP, Azure):** Nube empresarial completa (IAM, VPC, cumplimiento normativo, almacenamiento gestionado y TPU de GCP a $\sim\$1.20/\text{hr}$ para v5e); precios de GPU bajo demanda más altos y aprobación de cuotas.

<!--en:b59ef5fb-->
- **Especialistas en GPU (Lambda, Nebius, Voltage Park, CoreWeave):** Interconexión multi-GPU rápida e imágenes preconfiguradas de aprendizaje automático con lanzamiento autónomo ($\sim\$2\text{--}6/\text{hr}$ por H100).

<!--en:6c93e948-->
- **Mercados de cómputo (Vast.ai, RunPod):** Agrupan centros de datos y anfitriones comunitarios, incluidas RTX 4090 de consumo ($\sim\$0.30\text{--}0.89/\text{hr}$) y H100 desde $\sim\$1.80/\text{hr}$.

<!--en:10c7c72f-->
::: {.slide title="Fronteras de confianza, cumplimiento y aislamiento del anfitrión"}

<!--en:601ce421-->
[Arquitectura de seguridad]{.kicker}

<!--en:7ecdfc55-->
- **Anfitriones comunitarios de mercados:** Los operadores externos tienen acceso físico y de superusuario al hipervisor; el cifrado de disco no oculta las claves ni los pesos que deben permanecer sin cifrar en RAM/VRAM durante la ejecución.

<!--en:a6d9c34a-->
- **Centros de datos verificados e hiperescaladores:** Usar niveles verificados y tokens de corta duración y alcance limitado para pesos propios, y exigir un acuerdo legal **BAA** firmado (además de controles VPC/KMS) antes de subir datos regulados (HIPAA).

<!--en:0373268b-->
::: {.slide title="Instantánea fechada de precios de GPU bajo demanda (nov. 2026)"}

<!--en:bfe6f3da-->
[Dispersión del mercado]{.kicker}

<!--en:fb0600b7-->
- **Dispersión de precios de $3\times\text{--}5\times$ para el mismo silicio:** Una H100 de 80 GB se alquila por $\$1.80\text{--}3.99/\text{hr}$ en mercados, $\$1.99\text{--}4.50/\text{hr}$ en especialistas en GPU y $\$6.88\text{--}11.00/\text{hr}$ en hiperescaladores.

<!--en:241a3eaf-->
- **Nivel de entrada de 24 GB:** Las RTX 4090 de mercados ($\$0.30\text{--}0.89/\text{hr}$) y las L4 de hiperescaladores ($\$0.71\text{--}0.80/\text{hr}$) cubren el ajuste fino y la evaluación en una sola GPU con un costo mínimo de factura.

<!--en:e379b70b-->
::: {.slide title="Por qué las interconexiones multi-GPU no tienen precio lineal"}

<!--en:0090f05f-->
[Aritmética de interconexión]{.kicker}

<!--en:62986f88-->
- **NVLink ($450\text{ GB/s}$) frente a PCIe 5.0 ($64\text{ GB/s}$) en $8\times\text{H100}$:** A $395.6\text{ TFLOP/s}$ sostenidos, la comunicación iguala al cómputo en $b_{\text{balance}} \approx 513$ tokens/GPU con NVLink frente a $3{,}606$ tokens/GPU con PCIe ($W = 8$).

<!--en:a0b439f4-->
- **Impacto con $b = 4{,}096$ tokens/GPU:** NVLink añade solo un $\sim 13\%$ de costo adicional, mientras que PCIe añade un **$88\%$ de costo adicional** salvo que se amortice mediante acumulación de gradientes.

<!--en:5101a0ef-->
::: {.slide title="Costo total por resultado completo frente al precio por hora"}

<!--en:1bd8ba3a-->
[Economía de experimentos]{.kicker}

<!--en:448750b8-->
- **Factura directa de la nube:** Incluye el tiempo transcurrido de ejecución $T_{\text{wall}}$, las horas de configuración $T_{\text{setup}}$, el almacenamiento persistente $C_{\text{store}}$ (facturado incluso con la instancia detenida) y el egreso de datos $C_{\text{egress}}$.

<!--en:99a068aa-->
- **Tiempo de ingeniería ($p_{\text{eng}}$):** Las rondas de configuración y depuración más la fracción de atención durante la espera $f \cdot T_{\text{wall}}$ suelen superar la factura bruta de GPU.

<!--en:58f05932-->
::: {.slide title="Modelado del costo experimental por niveles de GPU" layout="tight"}

<!--en:0553b36a-->
[Modelo ejecutable de costos]{.kicker}

<!--en:0a3ed353-->
Comparar una RTX 4090 de un mercado de cómputo ($\$0.40/\text{hr}$), una A100 de 80 GB ($\$1.20/\text{hr}$) y una H100 ($\$2.50/\text{hr}$) en un trabajo que tarda 8 horas en la 4090:

<!--en:f724decc-->
- **Solo factura:** Gana la 4090 ($\$5.40$ frente a $\$8.60$ y $\$9.92$) porque su precio por hora $6.25\times$ menor compensa la aceleración de $3\times$ de la H100.

<!--en:ff31fbf0-->
- **Con 0.5 h de configuración a $\$60/\text{hr}$:** Los costos totales convergen a **$\$35.40$ frente a $\$38.60$ y $\$39.92$**; un costo fijo de configuración desplaza las tres opciones por igual y deja la diferencia por debajo de $\$5$.

<!--en:7b5ccff9-->
::: {.slide title="Modelado del costo experimental por niveles de GPU (código)" layout="tight"}

<!--en:0553b36a-2-->
[Modelo ejecutable de costos]{.kicker}

<!--en:4cb1c5cb-->
::: {.slide title="Cuándo una GPU más cara resulta más económica en conjunto"}

<!--en:304bac5c-->
[Análisis de punto de equilibrio]{.kicker}

<!--en:7ed72f16-->
- **1. Una ronda de depuración adicional de 30 min ($\$30+$):** Eleva una ejecución de 8 horas en RTX 4090 de $\$35.40$ a más de $\$65$, por lo que la H100 de 2.67 horas ($\$39.92$) resulta mucho más barata.

<!--en:8d7bb770-->
- **2. El umbral de 7 minutos de atención ($f \approx 1.4\%$):** Como la H100 ahorra $5.33\text{ hours}$ de tiempo transcurrido por solo $\$4.52$ adicionales en factura, si esperar a la ejecución de 8 horas consume al menos **$6.8\text{ minutes}$** de atención de ingeniería a $\$60/\text{hr}$, gana la H100.

<!--en:5e0c7e77-->
::: {.slide title="Economía de la capacidad spot e interrumpible"}

<!--en:125427aa-->
[Cómputo interrumpible]{.kicker}

<!--en:62cdd198-->
- **Crecimiento exponencial sin checkpoints:** Si una ejecución de $8\text{ h}$ se reinicia desde cero tras interrupciones de Poisson ($M = 4\text{ h}$, $R = 0.25\text{ h}$), el tiempo transcurrido esperado alcanza $27.2\text{ h}$, lo que cuesta **$1.70\times$ más** que bajo demanda incluso con un $50\%$ de descuento spot.

<!--en:99e13f47-->
- **No ejecutar nunca trabajos sin checkpoints ni sesiones interactivas en vivo en VM spot.**

<!--en:e23b326e-->
::: {.slide title="Cómo el guardado de checkpoints hace rentable la capacidad spot"}

<!--en:1616a06c-->
[Ejecuciones spot resilientes]{.kicker}

<!--en:2821b1ff-->
Cuando un script de entrenamiento guarda un checkpoint duradero de duración $\delta$ cada $\tau^* = \sqrt{2\delta M}$ horas, cada interrupción pierde como máximo $\tau^*$ de avance en lugar de toda la ejecución:

<!--en:f9c3bf53-->
- **Esperanza del tiempo transcurrido por segmento:** Cada segmento de longitud $\tau^* + \delta$ concluye en un tiempo transcurrido esperado de:
  $$\mathbb{E}[T_{\text{seg}}] = \left(e^{(\tau^* + \delta)/M} - 1\right)(M + R)$$

<!--en:b419726d-->
- Como $(\tau^* + \delta) / M \ll 1$, desaparece el crecimiento exponencial ($e^x - 1 \approx x + x^2/2$).

<!--en:ee9f3aaf-->
- **Impacto concreto ($T = 8\text{ h}$, $\delta = 2\text{ min}$, $R = 15\text{ min}$):**
  - Incluso cuando las interrupciones ocurren cada $M = 4\text{ hours}$ en promedio, el guardado de checkpoints cada $\tau^* \approx 31\text{ minutes}$ mantiene el costo adicional total lo bastante bajo como para que las instancias spot sigan siendo más baratas que bajo demanda para cualquier razón de precios $q \lesssim 0.80$.

<!--en:3159c391-->
::: {.slide title="La factura oculta: egreso de datos y almacenamiento inactivo"}

<!--en:ec6c7757-->
[Costos de almacenamiento y red]{.kicker}

<!--en:e51e2639-->
- **El impacto de las tarifas de egreso ($\sim\$0.09/\text{GB}$):** Descargar un checkpoint de $140\text{ GB}$ una vez al día durante 30 días ($4.2\text{ TB}$) cuesta **$\approx\$370$ en tarifas de egreso**, más que alquilar una RTX 4090 en un mercado de cómputo 24/7 durante todo el mes.

<!--en:6682e559-->
- **Tres reglas preventivas:** Ubicar el cómputo y el almacenamiento de objetos en la misma región de la nube, usar almacenamiento sin tarifas de egreso (p. ej., R2 o RunPod) en flujos multinube y eliminar de inmediato los volúmenes NVMe desacoplados.

<!--en:95fc5039-->
::: {.slide title="Comprobaciones iniciales y prueba rápida de verificación"}

<!--en:7012bfd8-->
[Puesta en marcha de la instancia]{.kicker}

<!--en:b73e2bc2-->
- **Comprobación de arranque y consola:** Iniciar dentro de `tmux new -s train`, ejecutar `nvidia-smi` y `df -h`, y verificar la visibilidad de CUDA en el framework antes de lanzar trabajos largos.

<!--en:e6f83c1b-->
- **Prueba rápida automatizada de 60 segundos:** Verificar (1) VRAM libre en la GPU, (2) montaje de checkpoints con permiso de escritura (detecta discos de solo lectura antes de la hora 1), (3) 1 paso hacia adelante y hacia atrás más escritura y lectura bit a bit de un checkpoint, y (4) lotes/s del cargador de datos $>$ pasos/s de la GPU.

<!--en:e96e2fdf-->
::: {.slide title="Cómputo desechable, artefactos duraderos"}

<!--en:9ff61899-->
[Ciclo de vida operativo]{.kicker}

<!--en:d0c050b9-->
Separar el ciclo de vida de la investigación del ciclo de vida de cualquier máquina virtual concreta:

<!--en:bce3864c-->
- **Aprovisionar y clonar:** Arrancar desde una imagen estándar de aprendizaje profundo, conectar por túnel SSH y ejecutar `git clone` del repositorio.

<!--en:2546d4b7-->
- **Sincronizar checkpoints fuera de la máquina:** Enviar periódicamente checkpoints y registros a almacenamiento de objetos duradero (S3, GCS, R2) para que perder la VM suponga como máximo un intervalo de checkpoint.

<!--en:c36f99b1-->
- **Desmantelamiento y salvaguardas:** Eliminar la VM, los discos temporales, las instantáneas y las IP reservadas en cuanto termine el trabajo. Configurar una **alerta de facturación** el primer día y mantener ajustadas las **cuotas de GPU de la cuenta** para que una clave de API filtrada no pueda lanzar 100 GPU durante la noche.

<!--en:06f5b97a-->
::: {.slide title="Repaso de conceptos: economía y fiabilidad en la nube"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:cd25949f-->
Poner a prueba el razonamiento sobre sistemas en la nube con estos tres problemas:

<!--en:73127adc-->
1. Al perfilar la memoria del ajuste fino de BERT para distintos tamaños de lote, el pico de memoria activa sigue $M(B) = 1.8\text{ GiB} + 0.15\text{ GiB} \cdot B$, mientras que el bloque reservado del asignador con caché es un $10\%$ mayor. ¿Qué representa el intercepto de $1.8\text{ GiB}$ y qué métrica de memoria determina si una ejecución se queda sin memoria (OOM) en una tarjeta de 24 GB?

<!--en:11def560-->
2. Sin una prueba rápida previa, ¿cuándo saldría a la luz un directorio de checkpoints de solo lectura (`/mnt/ckpt`) durante una ejecución de entrenamiento de 8 horas que guarda cada hora? ¿Y un disco de red lento que suministra 2 lotes/s a una GPU capaz de procesar 10 pasos/s?

<!--en:bb8a30fa-->
3. Sin contar el tiempo de ingeniería, ¿qué `relative_speed` necesitaría la H100 ($\$2.50/\text{hr}$) en `#cloud-instances-cost-model` para igualar a la RTX 4090 ($\$0.40/\text{hr}$) considerando solo la factura de la nube?

<!--en:7babdaf6-->
::: {.slide title="Repaso de conceptos: economía y fiabilidad en la nube (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:7b95968f-->
1. El **intercepto de $1.8\text{ GiB}$** corresponde a la memoria independiente del lote (parámetros, gradientes, estados del optimizador y contexto de CUDA). La **memoria reservada o el pico de memoria asignada por el asignador frente a la VRAM física** determina si ocurre un error OOM.

<!--en:45812d13-->
2. El directorio de solo lectura falla **al cumplirse 1 hora de ejecución**, en el primer guardado (con lo que se desperdicia una hora de cómputo). El cargador de datos lento **nunca lanza un error**: infrautiliza la GPU de forma silenciosa al $20\%$ con un costo $5\times$ mayor.

<!--en:068a3a0f-->
3. Igualar la factura de $\$5.40$ de la 4090 ($\$3.40$ de cómputo en GPU tras $\$2.00$ de almacenamiento y egreso) requiere $(8.0 / s + 0.5) \times 2.50 = 3.40$ $\implies$ $8.0 / s = 0.86$ $\implies$ **`relative_speed` $\approx 9.3\times$**.

<!--en:7b4c9b7d-->
::: {.slide title="Resumen: ingeniería de aceleradores en la nube"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:42251f8e-->
| Área de decisión | Enfoque ingenuo | Práctica de ingeniería de sistemas |

<!--en:ad38497f-->
| **Selección del nivel de proveedor** | Elegir siempre la oferta con el menor $\$/\text{hr}$ | Ajustar el nivel a la frontera de confianza: mercados para datos públicos, especialistas o hiperescaladores para datos privados o regulados |

<!--en:5bfd6b42-->
| **Selección de nodos multi-GPU** | Alquilar $8\times\text{H100}$ en PCIe al mismo precio que con NVLink | Verificar el ancho de banda de interconexión ($450\text{ GB/s}$ en NVLink frente a $64\text{ GB/s}$ en PCIe) según el lote de tokens por paso $b$ |

<!--en:15399a0b-->
| **Comparación de costos** | Comparar el precio de alquiler por hora de GPU $p_{\text{gpu}}$ | Comparar el **costo por resultado completo**, incluidos tiempo transcurrido, rondas de configuración y depuración, almacenamiento, egreso y tiempo de ingeniería |

<!--en:2db76214-->
| **VM spot o interrumpibles** | Ejecutar trabajos largos o sesiones interactivas sin checkpoints | Usar instancias spot solo con guardado de checkpoints automatizado ($\tau^* = \sqrt{2\delta M}$) y scripts de recuperación probados |

<!--en:73eb592a-->
| **Transferencias de datos y checkpoints** | Descargar repetidamente checkpoints de más de 100 GB entre nubes | Ubicar cómputo y almacenamiento en la misma región o usar proveedores sin tarifas de egreso |

<!--en:ca8e9552-->
| **Ciclo de vida de la instancia** | Guardar el código y los únicos checkpoints en el disco local de la VM | Tratar las VM como desechables: Git para el código, `tmux` y prueba rápida al arrancar, sincronización con almacenamiento de objetos y eliminación de todos los recursos |
