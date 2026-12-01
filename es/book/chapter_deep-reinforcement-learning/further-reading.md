<!--en:7902ddfd-->
# Lecturas adicionales

<!--en:c45e1dc7-->
Cada sección de este capítulo presentó un método y lo evaluó en una tarea pequeña. Quien abra un artículo reciente encontrará variantes de estos métodos, y la mayoría cambia un solo aspecto: un detalle de la actualización, los datos que esta puede usar o lo que restringe. Esta página enumera las variantes más habituales, en el orden del capítulo, con el problema que aborda cada una y lo que modifica, y concluye con recursos de referencia y un proyecto que construye por completo el bucle de postentrenamiento de la :numref:`sec_rl_sequences`.

<!--en:e16fc97d-->
## Optimización de políticas en la práctica

<!--en:3a647a0d-->
El PPO de la :numref:`sec_ppo` alcanza el techo de CartPole, pero una implementación que reproduzca los resultados publicados en tareas más difíciles difiere de él en muchas pequeñas decisiones que los artículos rara vez mencionan. :citet:`Huang.Dossa.Raffin.ea.2022` rastrearon 37 de ellas hasta líneas del código de referencia. Las que más cambian la actualización son estas:

<!--en:e3d9467b-->
| detalle | qué cambia |

<!--en:d331c4dc-->
| normalización de observaciones y recompensas | las estadísticas acumuladas mantienen las entradas de la red y los valores objetivo del crítico cerca de la escala unitaria |

<!--en:b34efdf3-->
| normalización de ventajas por minilote | la estandarización por lote de la :numref:`sec_baselines`, aplicada a cada minilote |

<!--en:2cfda119-->
| una tasa de aprendizaje que decae hasta cero | pasos más pequeños hacia el final del entrenamiento |

<!--en:203d32d7-->
| inicialización ortogonal y cabezal de política pequeño | la primera política es casi uniforme, por lo que los primeros cocientes permanecen cerca de 1 |

<!--en:d2749ec0-->
| un recorte de la norma global del gradiente | una cota también sobre cada paso en el espacio de parámetros |

<!--en:d6bc0311-->
| una única pérdida para el actor y el crítico | los términos de política, valor y entropía comparten cada pasada por minilote, mientras que la :numref:`sec_ppo` ajusta primero el crítico |

<!--en:2b7af87a-->
| recorte de la pérdida de valor | una banda de recorte sobre el cambio del crítico, incluida en algunas implementaciones y ausente en otras |

<!--en:eadfa0d7-->
| parada temprana según la KL aproximada | las épocas de un lote terminan en cuanto la KL medida supera un umbral |

<!--en:daea6e43-->
Dos estudios midieron cuáles de estos detalles importan. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` observaron que sin ellos los cocientes de PPO salen libremente de la banda de recorte y que TRPO, con los mismos detalles, rinde casi tan bien como PPO; gran parte de la ventaja de PPO proviene así del código que rodea a su función objetivo. :citet:`Andrychowicz.Raichuk.Stanczyk.ea.2021` entrenaron cientos de miles de agentes sobre una cuadrícula de estas decisiones y convirtieron los resultados en recomendaciones: normalizar las observaciones ayudó en la mayoría de las tareas, y ninguno de los dos estudios halló que recortar la pérdida de valor ayudara. Leer una implementación mantenida de un solo archivo junto con la :numref:`sec_ppo` convierte esta tabla en código.

<!--en:973bddb1-->
El artículo de PPO ofrece una segunda forma de acotar el paso :cite:`Schulman.Wolski.Dhariwal.ea.2017`: una penalización KL sobre el cambio respecto a la política anterior, cuyo peso se duplica tras un lote que supera una KL objetivo y se reduce a la mitad tras uno que queda por debajo. En sus experimentos funcionó peor que el recorte, pero es un pariente cercano de la penalización respecto a una referencia fija de la :numref:`sec_regularized`.

<!--en:f4fdeda7-->
En el entrenamiento distribuido, muchos actores recogen datos con copias de la política que van varias actualizaciones por detrás del aprendiz. El valor objetivo V-trace de IMPALA :cite:`Espeholt.Soyer.Munos.ea.2018` corrige los valores objetivo de $n$ pasos de la :numref:`sec_actorcritic` con cocientes de importancia truncados en uno. El truncamiento mantiene acotada la varianza y, a cambio, los valores objetivo estiman el valor de una política intermedia entre la de los actores y la del aprendiz.

<!--en:a0168576-->
Cuando el propio simulador se ejecuta en la GPU, miles de entornos avanzan en paralelo y el costo pasa a ser el tiempo transcurrido en lugar del número de muestras :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`. En ese caso, PPO con lotes muy grandes y aleatorización de dominio es la receta habitual para robots con patas y de manipulación diestra :cite:`Rudin.Hoeller.Reist.ea.2022`, mientras que los métodos off-policy y basados en modelos que veremos a continuación se prefieren cuando los pasos se ejecutan en hardware real.

<!--en:af00877e-->
## Aprendizaje de valores después de DQN

<!--en:eeb56867-->
La DQN de la :numref:`sec_dqn` necesita decenas de miles de pasos en CartPole, y su máximo sobre estimaciones ruidosas sobreestima. Cada uno de sus sucesores cambia una parte. Un valor objetivo multipaso introduce el retorno de $n$ pasos de la :numref:`sec_actorcritic` dentro del valor objetivo de Q-learning, de modo que una recompensa alcanza estados anteriores en menos actualizaciones. La repetición priorizada :cite:`Schaul.Quan.Antonoglou.ea.2016` muestrea las transiciones en proporción a su error TD y las repondera para deshacer el sesgo que esto introduce. Una red dueling :cite:`Wang.Schaul.Hessel.ea.2016` divide la salida en un valor de estado y ventajas por acción, de manera que el valor compartido aprende de las transiciones de todas las acciones.

<!--en:a747ee68-->
Los métodos distribucionales aprenden la distribución completa del retorno en lugar de su media, mediante una ecuación de Bellman para distribuciones :cite:`Bellemare.Dabney.Munos.2017`. :citet:`Lyle.Castro.Bellemare.2019` demostraron que, en casos tabulares y lineales, los valores esperados que aprenden coinciden con los de la actualización ordinaria, por lo que sus mejoras provienen de la forma en que un valor objetivo más rico entrena a una red profunda. Rainbow :cite:`Hessel.Modayil.vanHasselt.ea.2018` combinó seis de estos cambios, entre ellos el estimador doble de la :numref:`sec_dqn`. Su estudio de ablación en Atari situó la repetición priorizada y los valores objetivo multipaso como las piezas más importantes, y el estimador doble y el cabezal dueling como las menos relevantes. Un hallazgo posterior apunta en la misma dirección que Lyle et al.: un crítico entrenado con una pérdida de entropía cruzada, con su valor objetivo escalar repartido entre intervalos vecinos de un retorno discretizado, escala a redes grandes donde la pérdida cuadrática no lo hace :cite:`Farebrother.Orbay.Vuong.ea.2024`. Dreamer y TD-MPC2, que aparecen más adelante, entrenan sus funciones de valor con una pérdida de este tipo.

<!--en:8ed574de-->
:citet:`vanHasselt.Doron.Strub.ea.2018` midieron con qué frecuencia la tríada mortal de la :numref:`sec_dqn` causa problemas en redes Q profundas entrenadas en numerosas configuraciones. La divergencia no acotada fue poco frecuente, pero sí fueron habituales las estimaciones que subían temporalmente por encima de cualquier retorno alcanzable; los valores objetivo multipaso y las redes objetivo redujeron la frecuencia de tales episodios. Dos diseños recientes prescinden por completo de las soluciones de la :numref:`sec_dqn`. PQN :cite:`Gallici.Fellows.Ellis.ea.2025` se entrena con lotes procedentes de muchos entornos paralelos con normalización por capas en la red, y no utiliza ni búfer de repetición ni red objetivo. Los métodos en flujo continuo :cite:`Elsayed.Vasan.Mahmood.2024` aprenden de cada transición una sola vez, conforme llega, tras normalizar las observaciones y las recompensas y acotar el tamaño de cada actualización. La repetición de experiencias y una copia congelada son, por tanto, una forma de corregir los datos correlacionados y los valores objetivo móviles, pero no la única.

<!--en:6ccc93a2-->
## Control continuo desde 2018

<!--en:6a0c1161-->
TD3 :cite:`Fujimoto.vanHoof.Meger.2018` introdujo tres cambios en DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016`, cuyo actor determinista asciende por los errores de su crítico: los críticos gemelos que adoptó la :numref:`sec_sac`, un actor que se actualiza con menor frecuencia que los críticos y ruido en la acción objetivo, para que el actor no pueda explotar un pico estrecho del crítico.

<!--en:5e87cef5-->
Desde entonces, la mayor parte del avance ha venido de dar más pasos de gradiente por cada paso de interacción con el entorno (la razón de actualización de la :numref:`sec_sac`) sin que las estimaciones del crítico se disparen. REDQ :cite:`Chen.Wang.Zhou.ea.2021` mantiene un gran ensamble de críticos y toma el mínimo de un par elegido al azar, lo que sostiene muchas actualizaciones por paso. DroQ :cite:`Hiraoka.Imagawa.Hashimoto.ea.2022` sustituye el ensamble por dropout y normalización por capas en dos críticos. CrossQ :cite:`Bhatt.Palenicek.Belousov.ea.2024` es la excepción: iguala a REDQ con una sola actualización por paso y prescinde de redes objetivo; su crítico emplea normalización por lotes y pasa los pares estado-acción actuales y los siguientes por la red en un mismo lote, de modo que ambos vean las mismas estadísticas. BRO :cite:`Nauman.Ostaszewski.Jankowski.ea.2024` amplía el crítico a una red residual ancha con normalización por capas y añade exploración optimista. El hilo conductor con PQN es la normalización dentro del crítico.

<!--en:dbd6958e-->
La sobreestimación no es el único límite de la razón de actualización. :citet:`Nikishin.Schwarzer.DOro.ea.2022` comprobaron que los agentes entrenados con razones altas se sobreajustan a sus primeros datos y luego aprenden mal de los siguientes (un sesgo de primacía), y que reiniciar periódicamente las redes conservando el búfer de repetición restaura la capacidad de aprendizaje. Con estos reinicios se puede elevar la razón mucho más antes de que los retornos dejen de mejorar :cite:`DOro.Schwarzer.Nikishin.ea.2023`.

<!--en:4671e4cb-->
## Modelos, imaginación y búsqueda

<!--en:ef7763ae-->
El planificador de la :numref:`sec_model_based` consume miles de evaluaciones del modelo por paso real y solo confía en él cerca de los datos; los métodos siguientes aprovechan un modelo aprendido de otra manera. Dyna :cite:`Sutton.1990` lo emplea para imaginar transiciones adicionales destinadas a un método sin modelo; el modelo por recuentos de la :numref:`sec_qlearning` impulsa así actualizaciones de Q-learning entre pasos reales. MBPO :cite:`Janner.Fu.Zhang.ea.2019` mantiene cortos los despliegues imaginados (unos pocos pasos que parten de estados del búfer de repetición) y los mezcla en los lotes del actor-crítico suave, de modo que el error acumulado del modelo se mantiene pequeño. REDQ, visto en el tema anterior, igualó la eficiencia muestral de MBPO sin usar un modelo, lo que sugiere que gran parte de la ganancia de MBPO provenía de un mayor número de actualizaciones por paso real.

<!--en:ae2866c9-->
PETS :cite:`Chua.Calandra.McAllister.ea.2018` ajusta un ensamble de redes probabilísticas y planifica a partir de muestras extraídas de él mediante el método de entropía cruzada. Los miembros coinciden donde los datos son densos y discrepan fuera de esas regiones, de modo que su desacuerdo señala dónde no conviene confiar en un plan. Dreamer :cite:`Hafner.Pasukonis.Ba.ea.2025` aprende un modelo recurrente de la dinámica en un espacio latente aprendido, a partir de imágenes, y entrena el actor y el crítico por completo con trayectorias latentes imaginadas, con una única configuración de hiperparámetros en numerosos dominios.

<!--en:4ca316a1-->
La búsqueda con un valor aprendido cierra el ciclo de la :numref:`sec_model_based`. AlphaZero :cite:`Silver.Schrittwieser.Simonyan.ea.2017,Silver.Hubert.Schrittwieser.ea.2018` busca con las reglas del juego como modelo y una red de valor en las hojas, y destila las elecciones de la búsqueda en la política. MuZero :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020` aprende un modelo que predice solo recompensas, valores y políticas (no observaciones), y busca en él. TD-MPC2 :cite:`Hansen.Su.Wang.2024` planifica en horizontes cortos dentro de un modelo latente y cierra cada plan con un valor aprendido.

<!--en:e1a51a38-->
Un modelo aprendido también ayuda cuando no se pueden recopilar datos nuevos, siempre que el método sin interacción con el entorno desconfíe de él donde los datos escasean. MOPO :cite:`Yu.Thomas.Yu.ea.2020` y MOReL :cite:`Kidambi.Rajeswaran.Netrapalli.ea.2020` penalizan las recompensas imaginadas allí donde un ensamble de modelos discrepa: es el pesimismo de la :numref:`sec_offline`, aplicado a un modelo.

<!--en:ddb2a44d-->
## Métodos sin interacción con el entorno a gran escala

<!--en:3e2199a9-->
La penalización de la :numref:`sec_offline` disminuye con la raíz cuadrada del recuento de un par estado-acción en el registro. Con acciones continuas, casi toda acción que propone una política aprendida tiene recuento cero, por lo que los métodos profundos sin interacción con el entorno sustituyen el recuento por una magnitud que una red pueda estimar. Estos métodos difieren en lo que restringen:

<!--en:0812710f-->
| método | qué restringe | cómo |

<!--en:03f34a7b-->
| BCQ :cite:`Fujimoto.Meger.Precup.2019` | las acciones que puede tomar la política | un modelo generativo de las acciones registradas propone candidatas y la política elige entre ellas |

<!--en:617d5a47-->
| CQL :cite:`Kumar.Zhou.Tucker.ea.2020` | los valores | un término de pérdida reduce $Q$ en las acciones de la política y lo eleva en las registradas |

<!--en:6727e182-->
| IQL :cite:`Kostrikov.Nair.Levine.2022` | qué acciones consulta la actualización de Bellman | se ajusta $V$ a un expectil superior de $Q$ solo sobre las acciones registradas y la política se extrae mediante regresión ponderada por ventaja |

<!--en:d4c9ebf6-->
| TD3+BC :cite:`Fujimoto.Gu.2021` | la distancia de la política a los datos | se añade un término de clonación a la pérdida del actor de TD3 |

<!--en:4facf895-->
Los modelos de secuencias condicionados al retorno, que forman la otra familia, se analizan en la :numref:`sec_offline` junto con sus limitaciones.

<!--en:bb6913cb-->
La mayoría de estos métodos ajustan una política gaussiana o determinista, pero las demostraciones a menudo no tienen esa forma: los operadores humanos resuelven la misma tarea de varias maneras, y una sola gaussiana ajustada a dos de ellas las promedia en una acción que nadie tomó. Las políticas de difusión :cite:`Chi.Feng.Du.ea.2023` clonan las demostraciones con los modelos generativos del :numref:`chap_diffusion`, capaces de representar varios modos a la vez, y se han convertido en la forma habitual de clonación de comportamiento (en inglés, behavior cloning) en robótica. Los métodos sin interacción con el entorno toman entonces un modelo de este tipo como política y lo restringen hacia el registro como antes :cite:`Wang.Hunt.Zhou.2023`, a menudo seguidos del ajuste fino en línea que describimos a continuación.

<!--en:136660bc-->
Muchas aplicaciones disponen de un registro y también pueden recopilar una pequeña cantidad de datos nuevos. Cal-QL :cite:`Nakamoto.Zhai.Singh.ea.2023` calibra los valores pesimistas para que nunca queden por debajo de los de una política de referencia, como la política de registro, lo que elimina la caída en el retorno que de otro modo provocan los valores demasiado bajos al iniciar el ajuste fino en línea. RLPD :cite:`Ball.Smith.Kostrikov.ea.2023` omite el entrenamiento sin interacción con el entorno y ejecuta un algoritmo off-policy en línea desde el principio, con la mitad de cada lote extraída del registro y con los críticos normalizados de los temas anteriores.

<!--en:9fa65a88-->
## Variantes de postentrenamiento

<!--en:f4229ff7-->
La :numref:`sec_rl_sequences` construye la actualización de postentrenamiento a partir del peso de grupo de la :numref:`sec_baselines`, la razón recortada de PPO y la penalización KL de la :numref:`sec_regularized`, y menciona DAPO, Dr. GRPO y GSPO. Al entrenarse a la escala de los modelos de razonamiento :cite:`Shao.Wang.Zhu.ea.2024,DeepSeekAI.2025`, esta actualización tropezó con problemas que la tarea de un solo token no puede mostrar, a los que responden estas variantes. DAPO :cite:`Yu.Zhang.Zhu.ea.2025` también promedia la pérdida sobre todos los tokens de un lote en lugar de hacerlo primero dentro de cada respuesta, para que una respuesta larga cuente en proporción a su longitud, y moldea la recompensa de las respuestas truncadas al alcanzar el límite de longitud. Dr. GRPO :cite:`Liu.Chen.Li.ea.2025` atribuye dos sesgos a las divisiones que elimina: dividir por la longitud de la respuesta reduce la penalización por token de las respuestas largas e incorrectas, de modo que el entrenamiento las alarga, y dividir por la desviación estándar del grupo otorga el mayor peso a los prompts en los que casi todas las respuestas del grupo son correctas o casi todas son incorrectas. GSPO :cite:`Zheng.Liu.Li.ea.2025` se introdujo para estabilizar los grandes modelos de mezcla de expertos, cuyas razones por token son especialmente ruidosas.

<!--en:11549c34-->
Las recompensas de proceso cambian el origen de la recompensa. :citet:`Lightman.Kosaraju.Burda.ea.2024` entrenaron un modelo de recompensa con etiquetas humanas de pasos individuales de razonamiento, y este evaluó las soluciones mejor que un modelo entrenado únicamente con las respuestas finales. Una recompensa de proceso aprendida otorga a cada paso su propio crédito, como hacen los valores de prefijo de la :numref:`sec_rl_sequences`, y conlleva los errores explotables de una recompensa aprendida que midió la :numref:`sec_regularized`.

<!--en:9d0a786d-->
## Más allá del capítulo

<!--en:05b55ee2-->
Cuatro supuestos de estos dos capítulos pueden fallar. Cuando varios agentes aprenden a la vez, el entorno de cada uno incluye a los demás y nada es estacionario; el autojuego (en inglés, self-play) combinado con la búsqueda alcanzó un nivel sobrehumano en el póquer sin límite mano a mano :cite:`Brown.Sandholm.2017`. Cuando el agente percibe observaciones en lugar del estado, la propiedad de Markov de la :numref:`sec_mdp` deja de cumplirse y la política necesita memoria, una red recurrente o una creencia sobre los estados :cite:`Kaelbling.Littman.Cassandra.1998`. Cuando las tareas cambian, un agente puede aprender a adaptarse a una tarea nueva a partir de unos pocos episodios (metaaprendizaje), o aprender subpolíticas que actúan a lo largo de muchos pasos junto con una política que elige entre ellas (aprendizaje jerárquico). Cuando las recompensas son tan dispersas que las acciones aleatorias casi nunca alcanzan una, la estrategia $\epsilon$-voraz y una bonificación de entropía exploran demasiado despacio, y el agente debe buscar lo que aún no ha visto. Una red no mantiene recuentos de visitas para convertirlos en la bonificación de la :numref:`sec_exploration`, por lo que los métodos profundos los sustituyen por una magnitud que una red pueda proporcionar: el seudorrecuento de un modelo de densidad :cite:`Bellemare.Srinivasan.Ostrovski.ea.2016`, o el error de una red que predice el estado siguiente :cite:`Pathak.Agrawal.Efros.ea.2017` o la salida de una red aleatoria fija :cite:`Burda.Edwards.Storkey.ea.2019`; cada uno de estos términos se suma a la recompensa donde la experiencia del agente es escasa. Como alternativa, el agente sigue durante un episodio completo a un miembro elegido al azar de un ensamble de funciones de valor, cuyos miembros discrepan donde los datos escasean :cite:`Osband.Blundell.Pritzel.ea.2016`. La panorámica de Murphy :cite:`Murphy.2025` examina los cuatro casos.

<!--en:2619697c-->
## Textos de referencia, benchmarks y bases de código

<!--en:a398a79c-->
Junto con los recursos fundamentales del :numref:`chap_reinforcement_learning` (incluidas las implementaciones en un solo archivo de CleanRL :cite:`Huang.Dossa.Ye.ea.2022` y el catálogo de detalles de implementación de PPO :cite:`Huang.Dossa.Raffin.ea.2022`), los siguientes acompañan a secciones concretas de este capítulo:

<!--en:4ec45e61-->
- Los capítulos 11 a 13 de Sutton y Barto :cite:`Sutton.Barto.2018` tratan el retorno $\lambda$ y las trazas de elegibilidad de la :numref:`sec_actorcritic`, los métodos actor-crítico basados en ellos y la tríada mortal de la :numref:`sec_dqn`, junto con lo que se puede demostrar cuando se elimina uno de sus tres ingredientes; el capítulo 8 desarrolla Dyna y la planificación con un modelo aprendido (:numref:`sec_model_based`).

<!--en:5ced3d7c-->
- El estudio controlado de :citet:`Engstrom.Ilyas.Santurkar.ea.2020` acompaña a la :numref:`sec_ppo`: cuando se igualan las decisiones de implementación, PPO y TRPO obtienen un rendimiento casi idéntico, por lo que gran parte de la ventaja práctica de PPO procede de detalles que su función objetivo no menciona.

<!--en:13768bd2-->
- [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) :cite:`Raffin.Hill.Gleave.ea.2021` incluye hiperparámetros ajustados por entorno para PPO (:numref:`sec_ppo`), DQN (:numref:`sec_dqn`) y SAC (:numref:`sec_sac`).

<!--en:79721658-->
- [rliable](https://github.com/google-research/rliable) :cite:`Agarwal.Schwarzer.Castro.ea.2021` proporciona intervalos de confianza de bootstrap estratificado y perfiles de rendimiento para comparar ejecuciones de aprendizaje por refuerzo profundo con un número reducido de semillas.

<!--en:47df5cc5-->
- La revisión de :citet:`Levine.Kumar.Tucker.ea.2020` continúa la :numref:`sec_offline` desde el diagnóstico tabular hasta los métodos profundos sin interacción con el entorno.

<!--en:8307001c-->
- [The RLHF Book](https://rlhfbook.com/) :cite:`Lambert.2026` desarrolla los métodos de postentrenamiento cuya actualización construyen la :numref:`sec_regularized` y la :numref:`sec_rl_sequences`, a la escala de modelos de lenguaje completos.

<!--en:2c81a0f1-->
## Un proyecto

<!--en:99499977-->
La :numref:`sec_rl_sequences` ensambla la actualización de postentrenamiento y la aplica a un solo grupo. Este proyecto construye el bucle de entrenamiento en torno a ella y lo comprueba frente a lo que el capítulo puede calcular de forma exacta.

<!--en:01c88719-->
1. **La tarea.** Use los cuatro prompts de la tarea del verificador, respondidos con dos tokens de dígito como en la :numref:`sec_rl_sequences`, de modo que `04`, `12`, `64` y `81` sean las respuestas correctas. La política es una tabla de preferencias para el dígito de las decenas por prompt y para el dígito de las unidades por prompt y dígito de las decenas; la referencia es uniforme.

<!--en:254869dd-->
2. **La actualización.** Extienda `grpo_step` a respuestas de dos tokens. Para cada prompt, muestree un grupo de 16 respuestas, guarde las log-probabilidades de sus tokens y estandarice las recompensas dentro del grupo. A continuación, ejecute $E$ épocas de ascenso de gradiente con tamaño de paso 1 sobre el objetivo sustituto recortado por token con $\epsilon_{\textrm{clip}} = 0.2$, promediado sobre los tokens del grupo, menos $\beta$ veces el término $k_3$ de la :numref:`sec_rl_sequences`; registre la fracción de recorte de cada época.

<!--en:f1987787-->
3. **Las comprobaciones.** En la primera época, todos los cocientes son iguales a 1 y la fracción de recorte es cero, de modo que con $E = 1$ la actualización coincide con el paso de REINFORCE con pesos estandarizados por grupo.

<!--en:78a18370-->
4. **El criterio para la reutilización.** Con $\beta = 0$ y el mismo tamaño de paso, cuatro épocas por grupo deberían alcanzar una tasa de éxito de 0.9 con aproximadamente la mitad de las respuestas muestreadas que necesita una época, en cada semilla que pruebe, mientras la fracción de recorte aumenta de la primera época a la cuarta.

<!--en:dd0af492-->
5. **El criterio para la penalización.** En la tarea del verificador de un solo token con el comprobador permisivo de la :numref:`sec_rl_sequences`, use el peso dejando uno fuera de la :numref:`sec_baselines` y $\beta = 1/2$, y entrene hasta que la política se estabilice. Con la pérdida $k_3$, la respuesta comodín debería conservar aproximadamente la mitad de la probabilidad en `8*8`, el maximizador de la función objetivo con la KL en la dirección opuesta (ejercicio :exref:`ex_rl-sequences-kl-loss`); con la penalización incorporada en la recompensa debería mantenerse por debajo del dos por ciento, el óptimo inclinado. Explique por qué el peso dejando uno fuera es necesario para obtener estos dos valores y qué cambiaría la estandarización por grupo.

<!--en:829dcf23-->
[Discusiones](https://d2l.discourse.group/t/36873)
