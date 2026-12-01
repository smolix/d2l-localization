<!--en:8fb4d2dc-->
# Herramientas para el aprendizaje profundo

<!--en:8b1ec08f-->
Un cuaderno que se ejecuta en una computadora portátil puede fallar en cuanto
crecen el modelo, el lote o el contexto. La siguiente decisión no es
automáticamente comprar el acelerador con el mayor throughput anunciado. Primero
determine si la carga de trabajo cabe en memoria, si la limita el cómputo o el
movimiento de datos y cuánto costará un experimento completo. A partir de ahí,
el entrenamiento y la atención de solicitudes de inferencia (en inglés, serving)
imponen restricciones distintas: el entrenamiento distribuido conlleva costos de
comunicación entre aceleradores, mientras que la atención de solicitudes debe
cumplir además objetivos de latencia y throughput, al tiempo que almacena el
estado persistente del modelo y de la caché.

<!--en:4bf478ec-->
Esta parte desarrolla estas decisiones desde un solo cuaderno hasta un sistema
desplegado. Utilice la tabla siguiente para encontrar la sección que corresponde
a su problema.

<!--en:4b99a004-->
| Tarea | Sección | Pregunta principal |

<!--en:73f42508-->
| Ejecutar e inspeccionar el libro de forma local | :numref:`sec_interactive_development` | ¿Cómo deben organizarse el código, el estado y las salidas para iterar de forma reproducible? |

<!--en:2303e278-->
| Empezar sin instalación local | :numref:`sec_hosted_notebooks` | ¿Qué entorno alojado ofrece el framework y el acelerador necesarios? |

<!--en:2f8f4438-->
| Alquilar cómputo | :numref:`sec_cloud_instances` | ¿Cuál es el costo total por ejecución completa, incluidas la configuración y la transferencia de datos? |

<!--en:39e3be02-->
| Elegir hardware | :numref:`sec_hardware_buyers` | ¿Cabe la carga de trabajo? ¿La limitará el cómputo, el ancho de banda de memoria o la interconexión? |

<!--en:0f6cb96f-->
| Buscar modelos, conjuntos de datos y resultados | :numref:`sec_software_ecosystem` | ¿Qué artefacto, implementación o benchmark se puede reproducir y resulta confiable? |

<!--en:25872e60-->
| Escalar el entrenamiento | :numref:`sec_training_systems` | ¿Cómo deben particionarse los parámetros, las activaciones, los datos y la comunicación? |

<!--en:3b9484b4-->
| Atender solicitudes de inferencia con un modelo | :numref:`sec_model_serving` | ¿Cómo interactúan el procesamiento por lotes, la latencia, el throughput y la memoria caché? |

<!--en:68228702-->
| Contribuir al libro | :numref:`sec_developers_guide` | ¿Cómo se prueban los cambios y se mantienen coherentes en cuatro frameworks? |

<!--en:c6cbd04f-->
| Consultar las utilidades del libro | :numref:`sec_utils` y :numref:`sec_d2l` | ¿Dónde está definida y documentada una clase o función? |

<!--en:d3bb345c-->
Quienes construyen un sistema pueden seguir la tabla de arriba abajo. Quienes
tengan una pregunta operativa concreta pueden consultar directamente la sección
correspondiente. Los nombres de hardware, los precios, las interfaces en la nube
y las versiones de las bibliotecas cambian con rapidez, por lo que las secciones
enlazadas fechan esos datos y destacan mediciones que siguen siendo útiles
cuando cambian los productos. Las páginas de utilidades y de la API de `d2l` son
referencias consultables mediante búsqueda, más que parte de la secuencia
didáctica.
