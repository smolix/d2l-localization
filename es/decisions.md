# Decisions log: Español (es)

Binding like a verified glossary entry (TRANSLATING.md §7). The lexicon below has one line per English term and sense, `- english / variant (sense) → term — note`; a work file shows only the lines whose English occurs in its unit. `l10n apply` appends a section per unit after the lexicon; each chapter's editorial pass folds them in with `bin/l10n fold es <lines>` (DESIGN.md §5).

## Lexicon

<!-- l10n:lexicon -->
- action-value function → función de valor de acción — Da el retorno esperado al tomar una acción en un estado y seguir después la política indicada.
- Advanced (book part) → Temas avanzados
- agentic AI → agentes de inteligencia artificial — en prosa sobre herramientas capaces de actuar.
- Attic (book part) → Archivo — reúne capítulos de la primera edición pendientes de actualizar.
- backend (framework-specific library implementation) → implementación correspondiente al framework — Se puede intercalar el nombre de la biblioteca después de «implementación».
- Basics (book part) → Fundamentos
- build (compiled software release) → versión compilada — Designa el producto de la compilación para una plataforma.
- build dependency → dependencia de compilación — Paquete o componente necesario para compilar el software.
- compiler flag → opción del compilador — Conservar la grafía literal de cada opción cuando aparezca en código.
- computation graph → grafo computacional — En plural, «grafos computacionales».
- data curation → curación de datos — En este capítulo aparece en «bibliotecas de curación de datos».
- density ratio → razón de densidades — Es el cociente de dos densidades. Su logaritmo se denomina «logaritmo de la razón de densidades».
- environment (software installation) → entorno — Admite especificaciones como «entorno de CPU» y «entorno de desarrollo».
- flow matching → flow matching — Préstamo masculino en redonda para el método que entrena un campo de velocidades.
- guidance scale (diffusion) → escala de guiado — Factor que regula la intensidad del guiado durante la generación.
- hosted notebook → cuaderno alojado en la nube — En este capítulo designa el cuaderno que se ejecuta en un servicio remoto.
- Image Models (book part) → Modelos de imágenes
- issue (GitHub) → incidencia — elemento de seguimiento en un repositorio.
- Language Models (book part) → Modelos de lenguaje
- lock file → archivo de bloqueo — Fija las versiones de las dependencias de un entorno.
- Markov transition kernel → núcleo de transición de Markov — Especifica la distribución del estado siguiente dado el estado actual y, cuando corresponde, la acción.
- Mathematics for Deep Learning (book part) → Matemáticas para el aprendizaje profundo
- namespace → espacio de nombres
- noise schedule (diffusion) → programación del ruido — Describe cómo varía el coeficiente de ruido a lo largo de la trayectoria.
- notebook bundle → paquete de cuadernos — Designa el conjunto descargable que se distribuye para cada framework.
- outer product → producto exterior — En la actualización matricial, el producto de un vector columna por un vector fila da una matriz.
- pin (dependency version) → fijar — Usar «fijar las versiones de las dependencias» cuando el archivo de bloqueo sea el sujeto.
- probability mass function → función de masa de probabilidad — Se conserva la sigla inglesa PMF para la función que asigna probabilidades a valores discretos.
- probability path (diffusion) → trayectoria de distribuciones de probabilidad — Cada instante de la trayectoria corresponde a una distribución.
- pull request → solicitud de incorporación de cambios — en el contexto de GitHub.
- scaled dot-product attention → atención de producto escalar escalado — «Escalado» califica al producto escalar entre la consulta y la clave.
- schedule (Optax) → función de programación de hiperparámetros — Determina el valor de un hiperparámetro en función del paso de entrenamiento.
- semi-supervised learning → aprendizaje semisupervisado — el prefijo se escribe unido.
- serving (model deployment) → atención de solicitudes de inferencia — el modelo ya está disponible para responder.
- software stack (GPU installation) → conjunto de componentes de software — Añadir «para GPU» cuando el original especifique el acelerador.
- stateful → con estado — Se aplica aquí a las clases que conservan estado.
- stateless → sin estado — Se aplica aquí a las funciones que operan sin conservar estado.
- Tools for Deep Learning (book part) → Herramientas para el aprendizaje profundo — Título de la parte del libro.
- virtual environment → entorno virtual — En Python designa el entorno aislado en el que se instalan los paquetes.
- wheel (Python package format) → paquete wheel — El nombre del formato se mantiene en singular también en «paquetes wheel».
<!-- l10n:lexicon-end -->
