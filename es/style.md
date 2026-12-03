# Style guide: Spanish (es)

Read this guide with every Spanish translation unit (TRANSLATING.md §§7–8).
Section 11 records the author's decisions of 2026-11-30 on the 2026-11-26
draft. Examples marked *(test)* come from `evals/es-conv-layer/`.

Use the live glossary entry for the sense in the English block. Verified terms,
invariants and recorded decisions are binding (TRANSLATING.md §7). If they
conflict, identify the term, sense and block in NOTES for the editor.
Follow a proposal when it fits. For an unresolved or missing sense, or a
proposal that needs replacing, record the choice in DECISIONS. This guide
covers register, inflection and editorial choices among variants (§12).

## 1. Variety and register

### 1.1 Which Spanish

**Decision: one neutral international Spanish (*español neutro*), readable in
Spain and in all of Latin America, in the orthography of the RAE/ASALE
*Ortografía* of 2010.** Reason: the book has one Spanish edition (`es`, not
`es-ES` or `es-MX`), and about nine in ten Spanish speakers live outside Spain. Where the
regions differ, take the form that no region finds wrong or comic; where both
forms are equally understood, use the table for the edition. A newer preferred term in the live glossary
takes precedence for the same sense.

| Point | Write | Not | Reason |
|---|---|---|---|
| Second person plural | (not needed; see §1.2) | vosotros, *os*, *habéis visto*, *fijaos* | Spain only |
| Voseo | never | *vos tenés*, *fijate* | Río de la Plata and Central America only |
| Past of earlier sections | pretérito simple: *En … vimos*, *dedujimos* | *hemos visto* for a section read days ago | the simple past is right in every region |
| Object pronouns | *lo/la* for direct objects: *el modelo, lo entrenamos* | leísmo: *le entrenamos* | Spain only |
| "to take, pick" | tomar, elegir, extraer | coger | vulgar in much of Latin America |
| computer | la computadora | el ordenador (Spain), el computador | understood everywhere |
| file | el archivo | el fichero | |
| cost | el costo (glossary) | el coste | edition preference |
| video, pixel | el video; el píxel, los píxeles | el vídeo; el pixel | RAE lists both pairs; fixed here |
| to run code | ejecutar | correr (un programa) | calque |
| loop | el bucle | el ciclo, el lazo, el loop | all three test translators chose it |
| library | la biblioteca | la librería (= bookshop) | false friend |
| array (in code) | el array, los arrays | el arreglo (Latin America), el vector/la matriz for a code object of any rank | see §3.3 |
| to plot | representar (gráficamente), trazar | plotear, graficar | *graficar* is American only |
| to check | comprobar, verificar | chequear, checar | regional |
| here, there | aquí, allí | acá, allá | |
| floating point | punto flotante | coma flotante | edition preference; both terms occur in Spanish teaching (§12) |

### 1.2 We, you, and the impersonal

Use the first person plural for reasoning shared with the reader (*veamos*,
*calculamos*). Use *usted* for direct advice and exercises (*Demuestre que …*).
Verb endings normally supply the person. This is the register of the Spanish
edition across regions.

| English | Spanish | Example |
|---|---|---|
| we + action in the text | first person plural, **no pronoun** | "We minimize the loss with SGD." → Minimizamos la pérdida con SGD. ✗ Nosotros minimizamos … |
| "let us", "let's" | present subjunctive: Veamos, Consideremos, Supongamos | "Let us look at the gradient." → Veamos el gradiente. ✗ Dejemos que …, ✗ Vamos a ver … (every time) |
| "we will see", "we will use" | simple future or present; *vamos a* + infinitive at most once per page | "We will return to this in …" → Volveremos sobre esto en … |
| "note that", "recall that" | *nosotros*: Observemos que …, Recordemos que … ; or drop it (§9.4) | ✗ Observa que la salida se encoge un poco *(test)* ✓ Observemos que la salida se reduce ligeramente en cada eje *(test)* |
| "you" = the reader (advice, a question to the reader, exercises) | *usted* forms, the pronoun itself only where needed for clarity; lower case *usted*, *su* | "Suppose you want to estimate the price of a house." → Suponga que quiere estimar el precio de una casa. (or: Supongamos que queremos …) |
| "you can", "one can" = anyone | *se* + verb, or *nosotros* | "You can verify this numerically." → Esto se puede comprobar numéricamente. ✗ Puedes comprobar … |
| "your model", "our model" | the article | "our model overfits" → el modelo se sobreajusta |
| "we recommend", "we believe" | *nosotros* | "We recommend AdamW." → Recomendamos AdamW. |
| "we" = people, the field | los seres humanos, la comunidad, *se* | "We humans attend selectively." → Los seres humanos atendemos de forma selectiva. |

Most English "you" sentences are general statements: translate them with
*nosotros* or *se*, and keep *usted* for exercises (§8) and for the few
sentences that give the reader advice.

### 1.3 Sentence shape

Each point is checkable.

- **No subject pronoun** where the verb ending shows the person (✗ *Nosotros
  calculamos*, ✗ *Usted puede ver*). Write *nosotros* or *usted* only for
  contrast.
- **Active or *se*, not *ser* + participle.** The English passive becomes
  first person plural or the *pasiva refleja*; *ser* + participle only where
  the agent is named. ✗ El gradiente es calculado mediante la regla de la
  cadena. ✓ Calculamos el gradiente con la regla de la cadena. ✓ El gradiente
  se calcula con la regla de la cadena. Never *puede ser calculado*: *se puede
  calcular*.
- **Gerund only for an action simultaneous with the main verb and with the
  same subject.** No gerund for a result or a later action, none as an
  adjective. ✗ El modelo converge, obteniendo una exactitud del 92 % ✓ El modelo
  converge y alcanza una exactitud del 92 %. ✗ una matriz conteniendo los pesos
  ✓ una matriz que contiene los pesos.
- **Verbs, not noun chains.** No sentence whose only verb is *realizar*,
  *llevar a cabo*, *efectuar* or *proceder a*. ✗ Realizamos la actualización de
  los pesos. ✓ Actualizamos los pesos.
- **At most three *de* phrases in a row.** ✗ la forma de la salida de la
  primera capa de la red ✓ la forma que produce la primera capa de la red.
- **One main clause and at most two subordinate clauses** per sentence; split
  English sentences at "which", "where", "so that" (TRANSLATING.md §3 allows
  splitting within a block).
- **No two adverbs in *-mente* in a row**, and no literal "simply"/"just"/
  "basically": drop it or write *solo*, *basta con*.
- **Subjunctive where Spanish requires it:** *para que el modelo converja*,
  *cuando el gradiente sea cero* (future reference), *supongamos que … es* (the
  indicative after *suponer que*).
- **No anglicisms beyond the loan list in §3.** In particular never *layer*,
  *loss*, *weights*, *feature*, *learning rate*, *dataset*, *batch*, *input*,
  *output*, *performance*, *accuracy*, *shape*, *training* as Spanish words:
  capa, pérdida, pesos, característica, tasa de aprendizaje, conjunto de datos,
  lote, entrada, salida, rendimiento, exactitud, forma, entrenamiento.

### 1.4 Orthography points that matter here (RAE 2010)

| Point | Rule | Example |
|---|---|---|
| *solo*, demonstratives | No accent, ever. | ✓ solo depende del núcleo ; este, ese, aquel ✗ sólo, éste |
| *o* between numerals | No accent. | 2 o 3 capas ✗ 2 ó 3 |
| *y* → *e*, *o* → *u* | Before a word, numeral or symbol **as it is read**: *e* before the sound /i/, *u* before /o/. | *entrada e inicialización*, *7 u 8*. With variables, both `X` y `Y` (*equis y ye*) and `X` e `Y` (*equis e i griega*) follow the rule. |
| Prefixes | Joined, no hyphen: preentrenamiento, autoatención, hiperparámetro, sobreajuste, subajuste, multicapa, minilote, retropropagación, autorregresivo (double *r*), semisupervisado, antisimétrico. Hyphen only before a capital, an acronym or a numeral: pre-BERT, anti-GAN, sub-10. | ✗ pre-entrenamiento, ✗ auto-atención, ✗ hiper parámetro |
| Coordinated pairs | A hyphen joins two nouns or names of equal rank: codificador-decodificador, actor-crítico, Cauchy-Schwarz. | la arquitectura codificador-decodificador |
| Acronyms (siglas) | Capitals, no full stops, **no plural *-s***; the article shows the number. Gender in §3.3. | las GPU, los MLP, las CNN *(test)* ✗ las GPUs, ✗ los MLP's |
| Lower case | Languages, months, days, adjectives from names, and the generic word in a name. | inglés, enero, gaussiano, el teorema de Bayes, la ecuación de Bellman |
| *porque / por qué / porqué*, *sino / si no* | Keep them apart: *porque* gives the cause, *por qué* asks, *el porqué* is a noun. | ¿Por qué converge? Porque la función es convexa. |
| *de que* | *asegurarse de que*, *el hecho de que*, *darse cuenta de que*; but *pensamos que*, *resulta que*. | ✗ nos aseguramos que ✗ pensamos de que |
| Adapted loans take Spanish accents | píxel, clúster, búfer, caché, perceptrón, bucle, estándar, escáner. | los clústeres, los búferes |

## 2. Punctuation and typography

| Item | Rule | Example |
|---|---|---|
| Opening ¿ and ¡ | Always, in body text, headings, captions, slides and `title="…"` attributes. The opening mark stands where the question begins, which may be mid-sentence; what follows a comma is lower case. After `?` or `!` no full stop. Avoid exclamations. | Si la banda negra llegara al borde, ¿cuál sería la pérdida inicial? ; `title="¿Por qué ayuda la profundidad?"` ✗ Por qué converge? |
| Several questions | Each has its own marks. | ¿Cuál es la forma de la salida? ¿Y con capas de $5 \times 5$? |
| Quotation marks | «…» (U+00AB, U+00BB); inside them “…”, then ‘…’. Never straight `"…"` in prose. The full stop or comma goes **after** the closing mark. Book titles in italics as in the source. | the "attention" weights → los pesos de «atención» ; llamamos «convolución» a la correlación cruzada *(test)* ✗ el núcleo de nitidez "el doble de la identidad menos el desenfoque" *(test)* |
| Quotes in attributes | A slide `title="…"` is delimited by ASCII `"`; inside it use «…» only. | `title="¿Qué significa «profundo»?"` |
| Dash | Do not copy the English em dash `—`. Use a comma, a colon, a semicolon or parentheses. The Spanish raya for an aside (—así—, attached to the words it encloses) is allowed at most once per paragraph. Never a hyphen with spaces. | "the bias—an offset—shifts the plane" → el sesgo (un desplazamiento) traslada el plano |
| Comma | Spanish rules: no comma between subject and verb, however long the subject; no comma before *y*, *e*, *o*, *u* in a list; a comma after a fronted connector (Sin embargo, Por tanto, Es decir, En cambio, Además,) and around *es decir*, *por ejemplo*; a comma after a long fronted adverbial or subordinate clause. | "Adam, RMSProp, and SGD" → Adam, RMSProp y SGD ; ✗ La capa que definimos antes, calcula … ✓ Sin embargo, la pérdida aumenta. |
| Colon | Lower case after a colon in running text, also before a list or an explanation. Capital only after a bold lead-in label (below) and before a quoted full sentence. No colon between a preposition or verb and its list (✗ *formado por: A y B*). | Hay tres hiperparámetros: la tasa de aprendizaje, el tamaño del lote y el número de épocas. |
| Bold lead-in | `**Label:**` keeps the bold and the colon inside it, and the text after it starts with a **capital**, as in English (RAE: text after the colon of an epigraph). | **Supuesto central:** Los errores son independientes. |
| Full stop | After a closing parenthesis, bracket or quotation mark, never before it. None after headings, slide titles, kickers. | … (véase la sección anterior). |
| Abbreviations | In body text write them out: por ejemplo, es decir; *etc.* is allowed at the end of a list. In parentheses, captions, slides and tables: p. ej., etc., aprox., cap., fig., n.º, EE. UU. (space inside). "i.e." → es decir; "e.g." → por ejemplo; "cf." → véase; "vs." → frente a; "et al." stays, roman. | "learned vs. hand-designed" → **Aprender frente a diseñar a mano:** *(test)* ✗ i.e., ✗ vs. |
| Spaces | Type ordinary spaces in `10 000`, `24 GiB` and `p. ej.`. See §10 for the forms the build keeps together. Do not type no-break or narrow spaces yourself (TRANSLATING.md §8). Type an ordinary space before `%` in prose (§4). | |
| Apostrophe | Spanish has none: no `'s`, no plural apostrophe. | ✗ los MLP's ✗ la tasa de Adam's ✓ la tasa de aprendizaje de Adam |
| Emphasis | Keep `*…*` and `**…**` on the corresponding word(s), around the whole inflected word; add none. In particular **do not italicise loans** (stride, dropout, token), although the RAE asks for italics on unadapted foreign words: in this book `*…*` marks a term being defined. | "*regression* predicts …" → la *regresión* predice … ; ✗ el *stride* (where the English has no emphasis) |
| Headline case | Spanish has no title case: capital on the first word and on proper names only. | "The Model and the Loss" → El modelo y la pérdida ✗ El Modelo y la Pérdida |

### 2.1 References

With Quarto's Spanish language file, numbered references normally take the
following forms:

| Label | Printed | Gender |
|---|---|---|
| `sec_…`, `subsec_…` | Sección 7.2, Sección 7.2.1 | feminine |
| `fig_…`, `img_…` | Figura 7.2.1 | feminine |
| `tab_…`, `table_…` | Tabla 7.2.1 | feminine |
| ``:eqref:`…` `` (any label) | Ecuación 7.2.1 | feminine |
| Numbered `chap_…` | Capítulo 7 | **masculine** |
| a label with no such prefix (`field_visual`) | usually Figura; not known from the label | unknown |

**Supply the article for the noun that readers will see.** Use *la* with a
numbered section, figure, table or equation and *el* (also *al*, *del*) with
a numbered chapter. For unnumbered front matter the PDF prints the translated
page title. For `chap_installation`, `chap_notation` and `chap_introduction`,
use a construction that works with the actual title in PDF and the reference
in HTML. Parentheses work even when the two formats differ. For an unfamiliar
label, check its target before choosing an article.

| English | Spanish |
|---|---|
| "In :numref:`sec_why-conv` we derived …" | En la :numref:`sec_why-conv` dedujimos … ✗ En :numref:`sec_why-conv` dedujimos … *(test)* |
| "as shown in :numref:`fig_x`, the loss falls" | Como muestra la :numref:`fig_x`, la pérdida disminuye. |
| "We implement :eqref:`eq_corr2d` directly" | Implementamos la :eqref:`eq_corr2d` directamente … ✗ Implementamos :eqref:`eq_corr2d` *(test)* |
| "the MLPs of :numref:`chap_perceptrons`" | los MLP del :numref:`chap_perceptrons` ✗ de la :numref:`chap_perceptrons` |
| "the environment described in :numref:`chap_installation`" | el entorno descrito (:numref:`chap_installation`) |
| "see :numref:`tab_x`" | véase la :numref:`tab_x` ; (:numref:`tab_x`) |
| "the term from :numref:`field_visual`" | el término (véase :numref:`field_visual`) |
| ":numref:`sec_a` and :numref:`sec_b`" | la :numref:`sec_a` y la :numref:`sec_b` (repeat the article; never *las* + two references) |
| ":citet:`Vaswani.2017` introduced …" | :citet:`Vaswani.2017` introdujeron … (plural verb for "et al." names; ✓ el modelo de :citet:`…`) |

- Never write Sección, Figura, Tabla, Capítulo or Ecuación before a reference:
  the build prints it. ✗ la figura :numref:`fig_x`.
- When a numbered reference opens the sentence, include its article (La
  :numref:`fig_x` muestra …).
- `§{sec_x}` prints "§7.3" and occurs on slides: copy it where the English has
  it, without an article: (§{sec_channels}).
- A citation `:cite:` stands at the end of the clause it supports, before the
  comma or full stop, as in English.

### 2.2 Math and code in a sentence

- **Give a symbol or code name its noun and article** where the sentence needs
  gender or number: la matriz $\mathbf{X}$, el núcleo `K`, la tasa de
  aprendizaje $\eta$. A bare symbol is masculine singular: $n$ es par.
- **Sizes follow the noun, with *de*:** una matriz de $m \times n$, un núcleo de
  $2 \times 2$, una capa convolucional de $3 \times 3$, una imagen de
  $28 \times 28$ *(test)*. ✗ un $2 \times 2$ núcleo, ✗ un núcleo
  $2 \times 2$.
- **Name before size:** "a $k_\textrm{h} \times k_\textrm{w}$ kernel
  $\mathbf{K}$" → un núcleo $\mathbf{K}$ de $k_\textrm{h} \times k_\textrm{w}$.
  This reorders two math tokens, which `l10n check` reports as a warning: write
  the Spanish order and name the block in NOTES (TRANSLATING.md §4). Do not
  write the calque ✗ *el núcleo de $1 \times 2$ $\mathbf{K}$* to keep the order.
- **No Spanish ending on a symbol or code**, and no article in the plural
  before one: ✗ las `X` ✓ los tensores `X`. A hyphen joins a symbol to a word
  only in fixed forms ($k$-ésimo, $n$-grama); otherwise use *de*: "a
  $d$-dimensional vector" → un vector de dimensión $d$.
- **Protected math is copied as it is**, even when it contains English: "the
  $i^{\textrm{th}}$ layer" → la capa $i^{\textrm{th}}$ (symbol after the noun).
  Do not change it and do not report it in NOTES.
- **A closing `$` must not be followed by a digit** (the check rejects it):
  with stride $s$ and 2 layers → con stride $s$ y 2 capas, never `$s$2`.
- **Display equations:** end the clause before the equation with a colon or
  nothing, as the English does, and continue after it in lower case (*donde
  $n$ es …*). If the Spanish verb would have to follow the equation, split:
  "… is given by $$…$$ where $n$ is …" → … viene dada por $$…$$ donde $n$ es ….

## 3. Terminology: Spanish term or English loan

### 3.1 How to choose

**Use the Spanish term wherever mathematics, statistics or computer-science
teaching in Spanish has one. Keep established loans selected for this edition
when both forms occur in the literature (§12). Never coin a Spanish word
for an English term, and use one term consistently for each sense.** Consult the glossary for the sense and status. For a term without an entry,
apply the rule, check Spanish Wikipedia or a Spanish-language textbook, and
record the choice in DECISIONS.

| Case | Rule | Examples |
|---|---|---|
| Established Spanish term | Use it. | capa, peso, sesgo, pérdida, núcleo (✗ kernel for a convolution), convolución, relleno (✗ padding), característica (✗ feature), tasa de aprendizaje, descenso de gradiente, sobreajuste, regularización, retropropagación, lote, minilote, época, entrenamiento, preentrenamiento, ajuste fino, atención, autoatención, codificador, decodificador, recompensa, política, verosimilitud, esperanza, conjunto de datos, exactitud, aprendizaje profundo (✗ deep learning as a common noun), aprendizaje automático (✗ aprendizaje de máquina), red neuronal (✗ red neural) |
| Established loan chosen for this edition | English loan, lower case, roman, with gender and plural (§3.3). | dropout, stride, token, prompt, embedding, logit, softmax, momentum, bootstrap, framework, broadcasting, pooling (§12), teacher forcing, score matching, throughput, benchmark, checkpoint, pipeline |
| Names of models, architectures, optimizers, libraries, datasets, metrics; acronyms; code | Leave in English; never translate a name in part. | Transformer (§12), ResNet, BERT, Adam, AdamW, PyTorch, ImageNet, BLEU, ReLU, SGD, MLP, LSTM, GPU; Q-learning; Proximal Policy Optimization (✗ optimización de política proximal as the name); Tensor Core, im2col, GEMM |
| Name or loan + Spanish noun | Spanish noun first, then *de* or apposition; no hyphen. | el optimizador Adam, la activación ReLU, la función softmax, la tasa de dropout, la caché KV, un bloque Transformer, la memoria de la GPU, la capa de pooling |

The acronym is the English one even when the term is translated: *red neuronal
convolucional* (CNN), *descenso de gradiente estocástico* (SGD), *perceptrón
multicapa* (MLP), *modelo de lenguaje de gran tamaño* (LLM). ✗ RNC, ✗ DGE,
✗ PMC. A slide does not invent Spanish abbreviations either: ✗ **CR teórico**
*(test)* ✓ **Campo receptivo teórico** *(test)*.

### 3.2 Frequent head words, with gender

el modelo · el entrenamiento · el gradiente · la media · la capa · la matriz
(las matrices) · el estado · la probabilidad · la varianza · el valor · el peso
· la política · el vector · la entropía · la norma · el núcleo · la exactitud
(accuracy) · el crítico · el sesgo · la secuencia · la clave (key) · la consulta
(query) · la característica · el rango (rank) · la predicción · el perceptrón
multicapa (MLP) · la distribución a posteriori · el residuo · la forma (shape) ·
la acción · el conjunto de datos · el tensor · la recompensa · la optimización ·
el retorno (RL return) · la precisión · el descenso de gradiente estocástico
(SGD) · la derivada · la exhaustividad (recall) · el aprendizaje por refuerzo ·
el canal · la activación · la tasa de aprendizaje · la época · la matriz
jacobiana · la convolución · la entropía cruzada · la distribución a priori ·
la esperanza · la máscara · el tamaño de paso · el tamaño del lote · la
clasificación · la generalización · el entorno · el agente · el vocabulario ·
la pasada hacia adelante, la pasada hacia atrás · el decaimiento de pesos · el
modelo de lenguaje · el preentrenamiento · la capa oculta · la red neuronal ·
la red neuronal convolucional (CNN) · el parámetro · el hiperparámetro · la
función de pérdida · la función objetivo · el mapa de características · el
campo receptivo · el relleno · el valor propio, el vector propio · el punto de
silla · la muestra · el muestreo · la etiqueta · la traza · el producto escalar.

Adjectives agree in gender and number and follow the noun: *redes neuronales
convolucionales*, *capas ocultas*, *gradientes estocásticos*. In *X de Y*
terms the plural goes on the head: *tasas de aprendizaje*, *funciones de
pérdida*, *mapas de características*, *conjuntos de datos*.

### 3.3 Loan nouns: gender, plural, spelling

Loans are written in lower case, roman (§2), with a Spanish article. Gender:
the Spanish word the loan stands for decides if there is an obvious one;
otherwise **masculine**. Plural: add *-s* (or *-es* to an adapted loan ending
in a consonant); never invariable, never an English plural with an apostrophe.
An acronym takes the gender of its Spanish head noun and no plural ending.

| Loan | Plural | Note |
|---|---|---|
| el stride | los strides | all three test translators; el stride 2, con stride 1 |
| el dropout | — | la tasa de dropout |
| el token | los tokens | |
| el prompt | los prompts | |
| el embedding | los embeddings | (§12) capa de embedding, matriz de embeddings |
| el logit | los logits | |
| la función softmax; softmax as a name without article | — | ✗ el softmax, ✗ la softmax: write *la función softmax*, *la capa softmax*, *la regresión softmax* |
| el momentum | — | use *momentum* in optimization to distinguish it from a statistical *momento* |
| el pooling | — | (§12) el max pooling, la capa de pooling |
| el framework | los frameworks | the deep learning frameworks of the tabs; a *biblioteca* is any library |
| el array | los arrays | the code object; mathematical objects are *vector*, *matriz*, *tensor* |
| el bootstrap, el broadcasting, el teacher forcing, el score matching, el throughput | — | |
| el score | los scores | only $\nabla \log p$ (función score, red de score); a rating is *la puntuación* |
| el benchmark, el checkpoint, el pipeline, el kernel (GPU or OS code only) | -s | *el pipeline*, not *la pipeline* |
| la caché | las cachés | adapted; la caché KV; verb *almacenar en caché* |
| el píxel, el clúster, el búfer, el bit, el byte, el hardware, el software, el script | píxeles, clústeres, búferes, bits, bytes, scripts | adapted forms carry Spanish accents |
| la GPU, la CPU, la API, la RAM | las GPU | ← unidad, interfaz, memoria |
| la CNN, la RNN, la GAN, la LSTM, la GRU | las CNN | ← red, memoria, unidad |
| el MLP, el SGD, el LLM, el MDP | los MLP, los LLM | ← perceptrón, descenso, modelo, proceso |
| el Transformer | los Transformers | a name used as a common noun for the architecture; capital kept |

Model names used as names take no article: BERT usa …, los pesos de BERT.
Model families used as countable nouns are feminine when they are networks and
masculine when they are models: una ResNet-18, una VGG; un GPT, un modelo BERT.

A loan not listed here: choose by the rule above and record it in DECISIONS
with its gender.

### 3.4 Verbs

Spanish verbs for actions. A verb built on an English stem is allowed only
where the dictionary (DLE) or settled technical usage has it.

| English | Spanish | Not |
|---|---|---|
| train, pretrain, fine-tune | entrenar; preentrenar (un modelo preentrenado); ajustar (ajuste fino: *aplicar un ajuste fino a*, *un modelo ajustado*) | finetunear, tunear, afinar |
| sample (from a distribution), draw | muestrear; extraer (una muestra) de | samplear |
| overfit, underfit | sobreajustar(se): el modelo se sobreajusta; subajustar | overfitear |
| update, compute, run | actualizar; calcular; ejecutar | updatear; computar; correr |
| pad, pool, clip, mask, flatten, stack, slide | rellenar; aplicar pooling; recortar; enmascarar; aplanar; apilar; deslizar *(test)* | padear, poolear, clipear |
| reshape | cambiar la forma de *(test)* | reformar, redimensionar (= resize) |
| cache, shuffle, map, fit, plot | almacenar en caché; barajar, mezclar; aplicar, asignar (map $x$ to $y$: *lleva $x$ a $y$*); ajustar; representar | cachear, shufflear, mapear, fitear, plotear |
| tokenize, initialize, normalize, regularize, quantize, parallelize, optimize, encode, decode, index, vectorize | tokenizar, inicializar, normalizar, regularizar, cuantizar, paralelizar, optimizar, codificar, decodificar, indexar, vectorizar | encodear; descodificar (fixed: *decodificar*) |
| backpropagate, cross-correlate | retropropagar; calcular la correlación cruzada de … con … *(test)* | correlacionar cruzadamente |
| deploy, benchmark, log, download, debug, test | desplegar; evaluar, comparar; registrar; descargar; depurar; probar, evaluar | deployar, loguear, debuguear, testear |
| assume, support (a feature), remove | suponer; admitir, ser compatible con; eliminar, quitar | asumir; soportar; remover |

### 3.5 The English term in parentheses

Add the English once per page (one numbered section of the book), at the first
occurrence of a key term in body text, as the bare English in parentheses,
`(…)`, lower case as in the glossary, roman, outside the emphasis markers. No
label: write *relleno* (padding), never *relleno* (en inglés, padding); the
reader sees that the word is English **[ruled 2026-12-01]**. Check the English
page in CONTEXT: if an earlier unit of the page introduced the term, do not
repeat it.

- Gloss Spanish terms whose English form the reader meets in code and papers
  and would not guess: *relleno* (padding), *núcleo* (kernel), *sobreajuste*
  (overfitting), *ajuste fino* (fine-tuning), *política* (policy), *lote*
  (batch).
- Do not gloss loans (dropout, token), cognates (regularización, gradiente,
  tensor, matriz, convolución, correlación cruzada), or school vocabulary
  (derivada, probabilidad, media). ✗ correlación cruzada bidimensional
  (two-dimensional cross-correlation) *(test)*.
- With an acronym: *descenso de gradiente estocástico* (stochastic
  gradient descent, SGD); afterwards write what the English writes (SGD).
- Where the English itself names the term in emphasis, the emphasis goes on
  the Spanish term: "a border of zeros (*padding*)" → un marco de ceros
  (*relleno*; padding) *(test)*. A gloss inside a parenthesis that goes on
  after it is separated by semicolons: (*calentamiento de la tasa de
  aprendizaje*; learning-rate warmup; véase la :numref:`sec_scheduler`).
- Never in headings, captions, slides, exercises or table cells.

Reason: readers go on to English papers, documentation and code; once per page
keeps the text clean.

## 4. Numbers and units

**Decision: the decimal point everywhere, a space as thousands separator.**
Write decimal fractions with a point in Spanish prose, including percentages
(*0.5*, *92.3 %*). Use a space for groups of thousands. Copy the source
literally inside math, code, identifiers and other protected markup.

| Item | Rule | Example |
|---|---|---|
| Decimal | As in the source, with a point. | "a dropout rate of 0.5" → una tasa de dropout de 0.5 ✗ 0,5 |
| Thousands | A space from five digits on; none in four-digit numbers and years (RAE, ISO). Never `10,000` or `10.000`. | "10,000 images" → 10 000 imágenes ; 2048 ; 60 000 |
| Number words | million → millón (un millón **de** parámetros, 3 millones de …); **billion → mil millones**; **trillion → billón**. | "3 billion parameters" → 3000 millones de parámetros ✗ 3 billones ; "1.5 billion tokens" → 1500 millones de tokens |
| Digits or words | As the English: a number spelled out in English is spelled out in Spanish; digits with units, symbols and comparisons. *uno* agrees: una capa, un canal, veintiuna capas. | "two hidden layers" → dos capas ocultas ; 10 épocas |
| Percent | Put an ordinary space between the number and `%` in prose, including slide text, captions and tables. The build keeps them together. Use the article in a sentence and omit it in an isolated table cell. | "45% fewer parameters" → un 45 % menos de parámetros. In a table, `92.3 %`. [RAE/ASALE, *porcentajes*](https://www.rae.es/dpd/porcentajes) |
| Units | Symbols as in the source, with a space (except the symbol `°` for an angle); time words written out become segundos, minutos, horas, días. | 24 GiB, 5 ms ; "3 hours" → 3 horas |
| Ranges | In prose *de … a …* or *entre … y …*; in tables, slides and captions a hyphen without spaces, unit once. Not the English en dash. | "40–55" → de 40 a 55 ; 40-55 ; "45–50%" → entre el 45 % y el 50 % ; 45-50 % |
| Multipliers | In prose *el doble de*, *N veces más*; keep `×` in slides, tables, captions and math. | "about 2× faster" → aproximadamente el doble de rápido ; "3× larger" → 3 veces mayor ; slide: 2× más rápido |
| Approximation | aproximadamente, unos/unas, cerca de; *aprox.* only in tables and slides; "an order of magnitude" → un orden de magnitud. | "roughly 90%" → aproximadamente el 90 % ; "about 100 pixels" → unos 100 píxeles |
| Ordinals | Written out up to *décimo*, agreeing (la tercera época, el primer paso); beyond that the cardinal after the noun. No `3ª`, no `3.º` in body text. | "the 12th layer" → la capa 12 |
| Decades, years | "the 2010s" → la década de 2010; "in 2017" → en 2017. | ✗ los 2010s, ✗ los años 2010's |
| Money | Amount, space, currency name, in the source's currency. | "\$2.50" → 2.50 dólares |

Quantities, signs and orders of magnitude stay exact; do not round or convert
units or currencies. The only change to a numeral is the thousands grouping
(`10,000` → `10 000`); `l10n check` accepts it with the Spanish setting
`check: {thousands: space}` (§10). Two cases make the check report a numeral as
missing although the translation is right; name the block in NOTES: a digit
that Spanish must write as a word ("1 path" → un solo camino *(test)*), and
"billion" ("3 billion" → 3000 millones).

## 5. Gender-inclusive language

**One rule: neutral wording where it is natural, the generic masculine
otherwise, no doubled forms and no invented endings.** No `@`, `x` or `e`
endings (✗ l@s usuari@s, lxs, les usuaries) and no slash or doubled forms
(✗ los/las investigadores/as, ✗ los usuarios y las usuarias). Reason: the RAE
does not admit the invented endings, they cannot be read aloud or by screen
readers, and doubling breaks the short sentences this book needs.

- People in general: collective or relative forms. "the practitioner … she" →
  quien entrena modelos … ; la comunidad, el equipo, el personal, las personas
  que ….
- "the reader", "the user": *usted* or *nosotros* (§1.2); *quien lee*.
- Technical roles are not people and keep their grammatical gender: el agente,
  el actor, el crítico, el generador, el discriminador, el optimizador, el
  maestro (in distillation; *teacher forcing* stays).
- Named people keep the pronoun of the source.

## 6. Names

- **Models, libraries, datasets, companies, hardware, benchmarks:** exactly as
  in English: Fashion-MNIST, RTX 4090, OpenAI, GPT-2. Product names take no
  plural: los Tensor Core *(test)* ✗ los Tensor Cores.
- **People:** as in the English source, without title; this includes
  transliterated names (Markov, Kolmogorov, Chebyshev, Lyapunov). Reason:
  citations, searches and code use these forms, and one rule can be checked.
  This departs from the RAE's transliterations (✗ Márkov, Chebyshov,
  Kolmogórov); the glossary has *cadena de Markov*.
- **Terms named after people:** Spanish noun + *de* + name, the name
  unchanged: teorema de Bayes, ecuación de Bellman, método de Newton, serie de
  Taylor, cadena de Markov, desigualdad de Chebyshev, desigualdad de
  Cauchy-Schwarz, divergencia de Kullback-Leibler, estimador de Monte Carlo,
  constante de Lipschitz, multiplicador de Lagrange.
- **Adjectives from names:** lower case, and only where the glossary or
  mathematical usage has the adjective: gaussiano (ruido gaussiano,
  distribución gaussiana), bayesiano, euclidiano (not *euclídeo*), markoviano,
  lagrangiano, jacobiana, hessiana, lipschitziano, booleano, laplaciano.
  ✗ Gaussiano, ✗ ruido Gaussiano, ✗ Bayesiano.
- **The book:** *Dive into Deep Learning* stays in English; "this book" → este
  libro.
- **Titles of English-language material** (courses, assignments, books without
  a Spanish edition) stay in English as link text, so that the reader can find
  them: [Assignment 2](…), *Neural Networks and Deep Learning* *(test, all
  three)*. Around them: "Adapted from" → Adaptado de; "notebook" → cuaderno;
  "Chapter 6" of another book → capítulo 6.
- **Languages and places:** Spanish, lower case for languages (inglés; Estados
  Unidos, in tables EE. UU.); programming languages stay (Python).
- **Structure words:** chapter capítulo, section sección, subsection
  subsección, appendix apéndice, Summary → Resumen, Exercises → Ejercicios,
  Discussions → Discusiones, Concept Check → Repaso de conceptos; Theorem →
  Teorema, Proposition → Proposición, Lemma → Lema, Corollary → Corolario,
  Definition → Definición, **Proof → Demostración** (✗ Prueba), Remark →
  Observación, Example → Ejemplo.

## 7. Senses that share a word

Spanish has one word for several English ones here; the translator must keep
the senses apart in the sentence.

| Spanish word | English senses | Rule |
|---|---|---|
| entrada | input; entry of a matrix; (dictionary) entry | *entrada* = input only. An entry of a matrix, tensor or output is **el elemento**. ✗ sumamos los productos para obtener la entrada $(i, j)$ de la salida *(test)* ✓ … el elemento $(i, j)$ de la salida |
| borde | edge (image feature); border of an image | *borde* = edge (detector de bordes, mapa de bordes). The outer frame of an image is *el margen* or *el borde de la imagen* in full; a border of zeros is *un marco de ceros*; a boundary between regions is *la frontera* *(test)* |
| rango | rank; range | *rango* = rank of a matrix. A range of values is *intervalo*; the range of a map is *imagen* or *recorrido* |
| sesgo | bias parameter $b$; bias of an estimator; social bias | one word for all three; add the noun where both occur: *el término de sesgo $b$*, *el sesgo del estimador*; unbiased → insesgado |
| muestra | sample (one draw); sample (a set of draws); generated sample | *muestra* for all; a data point is *el ejemplo* (ejemplo de entrenamiento) |
| precisión | precision (metric); numerical precision | both *precisión* (precisión mixta, doble precisión); **accuracy is never *precisión***: *exactitud* |
| paso | step (of training); step size; pass | step → *paso* (paso de gradiente, paso temporal); pass → *pasada* (pasada hacia adelante); stride → *stride* |
| forma | shape; form | *forma* = shape of a tensor (✗ dimensión, ✗ tamaño for shape); "closed form" → forma cerrada |

## 8. Headings, captions, slides, exercises, notes

| Kind | Rule | Example |
|---|---|---|
| `heading` | Noun phrase, sentence case, no full stop, no English gloss. English "-ing + object" becomes a noun + *de*, not a gerund or infinitive. A question stays a question, with ¿…?. | "Learning a Kernel" → Aprendizaje de un núcleo *(test)* ✗ Aprendiendo un núcleo ; "Edge Detection" → Detección de bordes ; "Why Depth Helps" → Por qué ayuda la profundidad ; "Why Does Depth Help?" → ¿Por qué ayuda la profundidad? |
| `caption` | Body register without *nosotros*/*usted*; a full stop exactly when the English caption has one. Keep `(a)`, `(b)`. | "Masks compose by logical AND." → Las máscaras se combinan mediante un Y lógico. |
| `slide_title`, `kicker` | Noun phrase, sentence case, as short as the English, no full stop. Drop articles where Spanish headlines allow. | `title="Implementing 2D Cross-Correlation in Code"` → `title="Implementación de la correlación cruzada 2D"` ; `[Concept Check]{.kicker}` → `[Repaso de conceptos]{.kicker}` |
| `slide_text` | Short statements with *se* or noun phrases; no *nosotros*, no *usted*, no *tú*; instructions as infinitives; one line where the English is one line; no full stop after a single-phrase bullet. Bold lead-ins keep bold and colon; a capital follows (§2). | "**4D framework tensors:** Reshape `X` and `Y` to 4D tensors … and minimize …" → **Tensores 4D del framework:** Dar forma de tensor 4D a cada variable (`X`, `Y`) … y minimizar … |
| Concept-check slides | Questions to the audience are impersonal: *se aplica*, *¿cuál es …?*. | "You apply an unpadded $3 \times 3$ kernel … What is the output shape?" → Se aplica un núcleo de $3 \times 3$ sin relleno … ¿Cuál es la forma de la salida? ✗ aplicas un núcleo … *(test)* |
| `exercise` | *usted* imperative for instructions (Demuestre, Calcule, Deduzca, Diseñe, Implemente, Compare, Explique); direct questions with ¿…?, conditional for "how would you": *¿Cómo diseñaría …?*. Reason: the form of Spanish-language university textbooks, and the imperative of the body register (§1.2). The bare infinitive (*Diseñar …*) is kept for slides. A bold exercise title stays bold, with its full stop. `[code]` and ● are copied. | "1. [code] **Hand-designed kernels.** Design some kernels manually." → 1. [code] **Núcleos diseñados a mano.** Diseñe algunos núcleos manualmente. ✗ Diseña … *(test)* ✗ Diseñar … *(test)* ; "Show that the errors sum to zero. Why?" → Demuestre que los errores suman cero. ¿Por qué? |
| `tab_note` | Body register. Keep the focus of the English tab, including any comparison or limitation it states. API names stay in code. | "PyTorch's `nn.LazyLinear(1)` requires only the output dimension." → En PyTorch, `nn.LazyLinear(1)` solo necesita la dimensión de salida. |
| `note` | Register of its surroundings. Labels: **Note:** → **Nota:**, **Warning:** → **Advertencia:**, **Answers:** → **Respuestas:**, **Tip:** → **Consejo:** | "**Answers:**" → **Respuestas:** *(test)* |
| `table_row` | Noun phrases; numbers and units as in §4. | "Training time" → Tiempo de entrenamiento |

The cover kicker `[Dive into Deep Learning · §2.1]{.kicker}` is rewritten by the
build; copy it unchanged.

## 9. Known pitfalls

### 9.1 English words with more than one sense

| English | Sense → Spanish | Not |
|---|---|---|
| kernel | convolution → el núcleo (tamaño del núcleo); kernel methods, covariance → la función núcleo, la matriz de núcleo; of a linear map → el núcleo (null space → espacio nulo); GPU or OS code → el kernel | kernel for a convolution |
| return | RL → el retorno; of a function → valor devuelto, devolver | regreso, rendimiento; retornar for code |
| score | $\nabla \log p$ → el score, la función score; attention, rating → la puntuación; a metric → the metric's name (F1, BLEU) | partitura, marcador |
| feature | → la característica (vector de características, mapa de características); of a library or product → la función, la funcionalidad | rasgo, feature |
| policy | RL → la política | póliza, directiva |
| loss, cost, objective, error, risk | Five words, five terms: pérdida, costo, función objetivo, error, riesgo. | merging them |
| accuracy, precision, recall | exactitud, precisión, exhaustividad | precisión for accuracy; recuerdo |
| recall (verb), return (verb), span (verb) | recordar, devolver, abarcar: ordinary verbs, not the glossary terms; if the check warns, name the false match in NOTES | |
| normalization | of activations or data → normalización (normalización por lotes); normal distribution → distribución normal; *regularization* → regularización; *standardization* → estandarización | mixing them |
| normal, Gaussian | "normal distribution", "standard normal" → distribución normal, normal estándar *(test)*; "Gaussian" → gaussiana | distribución gaussiana estándar |
| step size, stride | el tamaño de paso (optimization); el stride (convolution) | paso for both |
| mean, average | la media; to average → promediar; "on average" → en promedio | el medio |
| sequence | la secuencia (ML data); in mathematics → la sucesión (sucesión convergente) | secuencia for $(x_n)$ |
| map, mapping | → la aplicación, la función; feature map → mapa de características; attention map → mapa de atención | mapeo |
| inference | running a trained model, statistics → la inferencia; "the layer infers its input size" → determina automáticamente | |
| translation | of an image or function → traslación (equivarianza a traslaciones, invariancia a traslaciones) *(test)*; of language → traducción | invariancia a la traducción |
| gradient, derivative | el gradiente; la derivada, "with respect to $x$" → respecto a $x$ | la gradiente; derivado |
| likelihood, evidence | la verosimilitud; Bayesian → la evidencia; "empirical evidence" → indicios, pruebas, resultados | probabilidad; evidencia for "proof" |
| expectation | la esperanza (glossary); "in expectation" → en esperanza; "expected squared gradient" → valor esperado del cuadrado del gradiente | expectativa |
| performance | of a model → rendimiento, calidad; of code → rendimiento, velocidad | performance, desempeño |
| patch | of an image → el parche *(test, two of three)* | fragmento, trozo |
| flip, flatten, unroll, unfold | voltear (núcleo volteado; *invertido* suggests an inverse); aplanar; desenrollar; desplegar | |
| banded, sparse, dense | matriz banda; dispersa (✗ escasa, ✗ rala); densa | matriz de bandas |
| trade-off | compromiso, contrapartida; bias–variance trade-off as in the glossary | trade-off, intercambio |
| built-in, hand-crafted | integrado (la capa integrada); diseñado a mano *(test)* | incorporado, empotrado; artesanal |
| end to end | de extremo a extremo | punta a punta, end-to-end |
| converge | converge **a** $x^*$ | converge hacia, en |

### 9.2 False friends

| English | Spanish | Not (because) |
|---|---|---|
| eventually | finalmente, con el tiempo, al final | eventualmente (= possibly, occasionally) |
| actual, actually | real, verdadero; en realidad, de hecho | actual, actualmente (= current, currently) |
| consistent | coherente, uniforme; *consistent with* → acorde con; only *consistent estimator* → estimador consistente | consistente (= solid) |
| sensible | sensato, razonable | sensible (= sensitive) |
| sensitive | sensible (sensible a la inicialización) | sensitivo |
| assume | suponer | asumir (= to take on) |
| support (a feature) | admitir, ser compatible con | soportar (= to endure, to bear a load) |
| library | biblioteca | librería (= bookshop) |
| remove | eliminar, quitar | remover (= to stir) |
| realize | darse cuenta de, comprobar | realizar (= to carry out) |
| resume | reanudar | resumir (= to summarize) |
| billion, trillion | mil millones, billón | billón, trillón |
| "makes sense" | tiene sentido | hace sentido |
| significant | considerable, notable; *significativo* only in the statistical sense | significativo for "large" |
| ultimately | en última instancia, al final | últimamente (= lately) |
| discussion | análisis, debate | discusión (also = quarrel) outside the fixed heading |
| naive | ingenuo (Bayes ingenuo), directo (implementación directa) | naíf, nativo |
| random | aleatorio | randómico, random |
| topic | tema | tópico (= cliché) |
| typically | por lo general, normalmente | típicamente (every time) |
| "in order to" | para | en orden a, con el fin de (every time) |

### 9.3 Fixed logical and mathematical phrases

because → porque, ya que; therefore → por tanto, por consiguiente; however →
sin embargo, no obstante; only if → solo si; if and only if → si y solo si; at
most → como máximo, a lo sumo; at least → al menos, como mínimo; "let $x$ be
…" → Sea $x$ … (plural *Sean*); such that → tal que (plural *tales que*);
with respect to → respecto a, con respecto a; without loss of generality → sin
pérdida de generalidad; for all → para todo (para toda, para todos: agrees);
there exists → existe; respectively → respectivamente; almost surely → casi
seguramente; i.i.d. → independientes e idénticamente distribuidas (then i.i.d.,
as the English); bounded → acotado; smooth → suave; elementwise → elemento a
elemento; dot product → producto escalar; inner product → producto interno; up
to (a sign, a constant) → salvo (salvo el signo); "it follows that" → se sigue
que, de aquí que; "the following" + colon → as in English, never ✗ *lo
siguiente:* before a display equation: end the clause naturally.

### 9.4 Translationese

| Pattern | Write instead | Example |
|---|---|---|
| "It is important to note that", "Note that" word for word | Drop it, or Observemos que … once per page | ✗ Es importante notar que el sesgo no se regulariza. ✓ El sesgo no se regulariza. |
| "Recall that", "Recall from …" | Recordemos que … ; Como vimos en … | ✗ Recuerda de :numref:`subsec_why-conv-channels` que … *(test)* ✓ Recordemos de la :numref:`subsec_why-conv-channels` que … |
| "based on" as *basado en* every time; *en base a* | según, a partir de, con base en; or the verb *se basa en* | ✗ en base a los datos ✓ a partir de los datos |
| Gerund clauses | A clause with *al* + infinitive, *si*, *cuando*, *con* | "By minimizing the loss, we obtain …" ✗ Minimizando la pérdida obtenemos … ✓ Al minimizar la pérdida obtenemos … ; "Using the chain rule, …" → Con la regla de la cadena, … |
| English possessives | The article; *su* only where the owner is unambiguous | "its kernel and its bias" → el núcleo y el sesgo ; ✗ su entrada y su salida y su forma |
| *el mismo / la misma* as a pronoun | A pronoun, a demonstrative, or nothing | ✗ la capa y los parámetros de la misma ✓ la capa y sus parámetros |
| Subject first in every sentence | Put what is known first, the new information last | ✗ Calculamos luego … Actualizamos luego … ✓ A continuación calculamos … Con ello actualizamos … |
| Inanimate subject + "tells us", "allows us to" | De aquí se deduce, Esto muestra que, Así podemos | "This result tells us that depth helps." ✗ Este resultado nos dice que … ✓ Este resultado muestra que la profundidad ayuda. ; ✗ Esto nos permite calcular (every time) ✓ Así podemos calcular |
| "we can" every time as *podemos* | Keep *podemos* or *se puede* when the claim is about feasibility, permission or a choice of methods. Use the present tense when narrating a step we actually take. | "We can integrate in either order." → Podemos integrar en cualquiera de los dos órdenes. "We now compute the gradient." → Calculamos ahora el gradiente. |
| "there is / there are" as *hay* every time | A full verb | "There are three reasons." → Tres razones lo explican. |
| "for 10 epochs" | durante 10 épocas | ✗ por 10 épocas |
| "X times faster/larger than" | N veces más rápido que; el doble de | ✗ 2 veces tan rápido como |
| "in terms of" | en función de, respecto a, expresado mediante | ✗ en términos de (every time) |
| *y/o*, *a nivel de*, *es por eso que*, *jugar un papel* | o ; en ; por eso ; desempeñar un papel | ✗ a nivel de píxel ✓ píxel a píxel *(test)* |
| Idioms translated by image | The meaning | "under the hood" → internamente ; "from scratch" → desde cero ; "out of the box" → sin configuración adicional ; "sanity check" → comprobación básica ; "rule of thumb" → regla práctica |
| Compressed English noun stacks (slide labels) | The meaning, as a Spanish noun phrase | "Edge-loss boundary shift" ✗ Desplazamiento de la frontera y pérdida por bordes *(test)* ✓ La pérdida si la banda llega al borde de la imagen *(test)* |
| Title Case, English plural or genitive | Spanish forms | ✗ La Función de Pérdida ✗ las GPUs ✗ Adam's |

## 10. Settings

In `languages.yml`, entry `es` (existing keys of `tools/l10n/config.py` and
`protect.CheckOptions`):

- `check: {thousands: space}`: `10,000` → `10 000` and `1,000` → `1000` pass
  the number check (§4). Without it every regrouped number is a warning.
- `typography: {nbsp: true}`: the build puts no-break spaces into `10 000`
  and between a number and its unit or percent sign (`24 GiB`, `92.3 %`); translators type ordinary
  spaces (§2).
- Unchanged defaults: `dir: ltr`; `check.cjk_adjacent` (irrelevant);
  `check.order: warning` (name-before-size reorders, §2.2, are acknowledged in
  NOTES); `check.numbers: warning`.

In `es/strings.yml` (the existing `quarto.<key>` override mechanism):

- `pdf.lang: "es"`. In the pinned Quarto/XeLaTeX build, prose and math
  retain the decimal point, and both table captions and references use *Tabla*.
  The Spanish PDF preamble sets `\unaccentedoperators` when available so
  that the mathematical operators print as *lim*, *max* and *min*.
- Optional build experiment for lowercase in-text prefixes (§2.1): `quarto.crossref-sec-prefix:
  "sección"`, `quarto.crossref-fig-prefix: "figura"`,
  `quarto.crossref-tbl-prefix: "tabla"`, `quarto.crossref-ch-prefix:
  "capítulo"`, `quarto.crossref-eq-prefix: "ecuación"`, leaving the caption
  titles (`crossref-fig-title`, `crossref-tbl-title`) capitalised.
- `quarto.callout-tip-title: "Consejo"` (Quarto's Spanish file has "Tip").

Would need new code:

- **No-break rules for Spanish abbreviations.** The `nbsp` rule for
  abbreviations matches single letters only (z. B.); `p. ej.`, `EE. UU.` and
  `n.º 3` are not covered.
- **A check for `¿`/`¡`:** a translated block that contains `?` without `¿`
  (outside protected tokens) could be a warning; no such switch exists.
- **A check for the reference article** (§2.1) would need the rendered noun
  and the target's numbering status. Exempt title-only references.

## 11. Author decisions (2026-11-30)

1. Use *usted* for direct address and the first person plural for shared reasoning (§1.2).
2. Use the decimal point and group thousands as in §4 (*0.5*, *2048*, *10 000*).
3. Put a space before the percent sign in prose (*un 92.3 %*). Preserve math and code literally.
4. Supply the article appropriate to the rendered reference, including *del* and *al* for numbered chapters. For title-only front matter, follow §2.1.
5. Capitalize a sentence after a bold lead-in, as in **Supuesto central:** Los errores son independientes.
6. Keep *computadora*, *archivo*, *costo*, *video*, *píxel*, *bucle* and *punto flotante* unless the live glossary specifies a different preferred term in that sense.
7. Keep *dropout*, *stride*, *token*, *prompt*, *embedding*, *logit*, *softmax*, *momentum*, *framework*, *pooling* and *Transformer*. Use *relleno*, *núcleo*, *lote*, *minilote*, *ajuste fino*, *preentrenamiento*, *atención*, *retropropagación*, *parada temprana* and *decaimiento de pesos* for their respective concepts.
8. Set loans in roman type. Preserve emphasis present in the English.
9. At the first eligible occurrence per page, gloss the term with the bare English in parentheses, `(…)`, following §3.5 (no "en inglés," label; ruled 2026-12-01).
10. Preserve the source spelling of people's names, including Markov, Chebyshev and Kolmogorov.
11. A matrix entry is an *elemento*. Acronyms take their number from the article (*las GPU*). Countable loans take the plural forms in §3.3 (*los tokens*, *los Transformers*).
12. Use the *usted* imperative for exercises, the infinitive for slide instructions and impersonal wording for concept checks.
13. Use *el postentrenamiento* for the stage after pretraining.

## 12. Using the live Spanish glossary

Look up the English concept and sense in the [Spanish glossary](../glossary/exports/es.md).
The earlier corrections to the Transformer, embedding, pooling and floating-point
families have been incorporated. Each compound has its own evidence status.
The [record of the original corrections](../glossary/notes/es-style-guide-corrections.md)
preserves the earlier forms.

- For classification, *exactitud* counts correct predictions overall, *precisión*
  is the fraction of predicted positives that are correct, and *exhaustividad*
  is the fraction of actual positives detected. Readers may also know the last
  metric as *sensibilidad*. Keep the three metrics distinct in tables and figures.
- For convolutions, use *núcleo*, *relleno* and *stride* in book prose.
  Spanish courses also use *kernel*, *padding* and *paso* for these operations.
  Preserve the spelling of API arguments such as `kernel_size` and `stride`.
  A GPU kernel and a covariance kernel have their own entries (§9.1).
- Match the headword even when a related compound has a translation. For
  example, consult *patch* for a bare image patch and *image patch* for
  the compound. Use *parche* for the image region and *parche de imagen*
  where the full compound is needed.

The [Spanish usage review](../glossary/review/es-usage-2026-11-30.md) compares
the glossary with course materials and research. Its corrections and the
following terms from the original style-guide review are in the catalog.

| English | Spanish |
|---|---|
| matrix entry, edge map, flatten, banded matrix | elemento, mapa de bordes, aplanar, matriz banda |
| built-in, deep learning, machine learning | integrado, aprendizaje profundo, aprendizaje automático |
| array, optimizer, standard normal distribution | array, optimizador, distribución normal estándar |
| post-training | postentrenamiento |

## 13. Sources

Read for this draft, in this repository, on 2026-11-26:

- `TRANSLATING.md`, `DESIGN.md` §10, `tools/l10n/protect.py` (number matching:
  `\d+(?:[.,]\d+)*`, compared as written; thousands regrouping only with
  `thousands: space`; token order a warning), `tools/l10n/glossary.py`
  (inflected forms of a glossary term are accepted: *matriz* in *matrices*),
  `tools/l10n/config.py`, `languages.yml`.
- `glossary/terms/es.jsonl` and `glossary/notes/es-fr-pt.md` (sources: localized Google for
  Developers glossaries and paired Stanford CS229/CS230 notes).
- `evals/es-conv-layer/`: RESULTS.md and the nine answer files of Fable, Opus
  and Sonnet with their DECISIONS and NOTES. Examples marked *(test)* are
  quoted from them.
- The English book's build: `tools/d2l_preprocess.py` (`convert_label_id`:
  label prefix → reference kind), `tools/i18n.py` and Quarto's
  `_language-es.yml` (Figura, Tabla, Sección, Capítulo, Ecuación), and the
  finished guides `de/style.md` and `ja/style.md`.

Unchecked in the original draft: the RAE/ASALE *Ortografía* (2010) and *Diccionario panhispánico de
dudas* for the points of §1.4, §2 and §4; the usage of Spanish-language
textbooks (*usted* imperative in exercises; *pooling*, *dropout*, *stride*
kept in Spanish books on deep learning); the regional distribution of the
word pairs in §1.1 and of the decimal sign. The Spanish PDF conventions in §10
were verified in the pinned build on 2026-11-30.

The 2026-11-30 review also checked the two letter names and the sound-based
conjunction rule against the [RAE/ASALE entry for *y*](https://www.rae.es/dpd/y).

On 2026-12-03, a full-book audit across all 235 in-scope files (35,933 blocks)
verified compliance with §§1–14, corrected coordinated name pairs written with
en dashes (*Kneser-Ney*, *Newton-Schulz*), pluralised acronyms (*FLOP*,
*GFLOP*), a wrapped numeral that created a spurious ordered-list marker in
`actor-critic.md`, and English em dashes in `es/strings.yml`, and recorded the
remaining Spanish syntactic token reorders in `es/notes/`.

## 14. Conventions from the translated chapters

- En instrucciones que remitan a un menú de la edición española, reproducir la etiqueta que ve quien lee, con sus mayúsculas y el énfasis del original.

- En notas paralelas de varios frameworks, repetir la formulación de las condiciones comunes y elegir el verbo de cada resultado según el comportamiento de la API.

- En las listas de notación, conservar el valor del artículo del original. El indefinido presenta un objeto genérico, como «un escalar», y el definido identifica un referente concreto, como «el conjunto de los números reales». Aplicar la distinción a cada símbolo, incluso cuando una entrada reúna varios.

- En un ejercicio que pide clasificar una lista de tareas, usar el imperativo de usted para la consigna y el infinitivo para nombrar cada tarea. Así se distingue lo que debe hacer quien lee de la actividad que debe clasificar.

- Cuando un ejemplo depende de una propiedad de las palabras citadas, conservar esa propiedad al traducir la cita. En la comparación de longitudes de reseñas, «¡Qué porquería!» conserva tanto el juicio negativo como el recuento de dos palabras.

- En un intervalo inclusivo de capítulos numerados, escribir «del :numref:`chap_preliminaries` al :numref:`chap_computation`». Usar la misma construcción tanto si el original une las referencias con `--` como si emplea «through». Para dos capítulos enumerados por separado, usar «el … y el …».

- Cuando varias diapositivas de distintos frameworks compartan el título inglés, repetir el título español completo. Si el original cambia el comportamiento descrito, conservar también esa diferencia en el título.

- En una diapositiva de continuación, conservar la traducción de la parte del título que el original repite y añadir «(cont.)». Si el título inglés abrevia el anterior, aplicar la misma abreviación al español.

- Cuando el original describa un límite impuesto por el ruido, nombrar la magnitud que alcanza ese límite. Distinguir la pérdida esperada, el error de prueba esperado y el error estándar de un parámetro. Dentro del mismo pasaje, «ese mínimo» basta si el referente sigue claro.

- Al describir tasas o una matriz de confusión normalizada, identificar el grupo que forma el denominador según las etiquetas de los ejes. En «por filas» y «por columnas», conservar la orientación de la figura concreta.

- Cuando el texto hable de la posición del eje de canales, expresar «al principio» y «al final» respecto de los ejes espaciales. En un minilote con los canales al principio, el eje de lote puede preceder al de canales.

- Al describir una partición oficial que el libro usa con otro fin, distinguir su denominación en el conjunto de datos de su uso en el experimento. Si el original dice «used for validation», conservar «usada para validación».

- Cuando un título inglés abrevie una magnitud estadística, nombrar en español la que se calcula en la fórmula, el código o la figura. Para la media de los cuadrados, comprobar si los valores se centran antes de elevarlos al cuadrado.

- Cuando un experimento reasigne etiquetas al azar, expresar el porcentaje respecto a las etiquetas seleccionadas para la reasignación. Si el sorteo admite la clase original, la proporción que termina con una clase distinta puede ser menor.

- En un título que compare el consumo de memoria, nombrar qué se mide y respecto a qué referencia se expresa el cambio. «La mitad de memoria para los pesos en inferencia» y «ahorro de memoria por paso» describen mediciones distintas.

- En las diapositivas de cierre, traducir «Summary: X» como «Resumen: X», con el tema en minúscula salvo los nombres propios y las siglas.

- En las diapositivas de cierre, traducir «Summary & Key Takeaways» como «Resumen y puntos clave». Si el título añade un tema, conservarlo después de los dos puntos.

- En comparaciones de arquitecturas, traducir «on Fashion-MNIST» como «en Fashion-MNIST» cuando el nombre identifique el conjunto de evaluación. Usar «con imágenes de Fashion-MNIST» cuando la frase describa una propiedad o transformación de las imágenes.

- Si una diapositiva presenta el resultado o las respuestas de otra y el título inglés repite el tema, conservar íntegro el título español y añadir «(resultado)» o «(respuestas)», según corresponda.

- En los títulos de repaso, desarrollar una sigla estadística cuando el desarrollo aclare qué se compara. Conservar el mismo desarrollo en el título de las respuestas.

- En comparaciones de modelos que usan tokenizadores distintos, mantener visible la unidad de cada resultado cuando figure en el original. «Por token» identifica la unidad de la perplejidad y «por byte» la base común de la comparación en bits.

- En títulos sobre predicción iterada, conservar la referencia temporal del original. «Más allá del paso 604» señala una posición de la serie, mientras que «a k pasos» expresa una distancia desde la posición inicial.

- En índices que agrupan varios capítulos bajo una misma entrada, conservar el orden de los títulos y de las referencias para que cada título pueda asociarse con su capítulo.

- Al describir un resultado de entrenamiento distribuido, mantener explícito si la limitación se mide por GPU o para el conjunto del sistema. En comparaciones de throughput, conservar la operación medida y el número de GPU de la comparación.

- Cuando dos diapositivas presenten el mismo análisis en modelos o conjuntos de datos distintos, repetir la estructura del título y cambiar el nombre correspondiente. Si el original cambia la métrica, el criterio o el protocolo, expresar también esa diferencia.

- Si el tema de una diapositiva de resumen repite el título de la página, reutilizar la formulación española del título después de «Resumen:», con la capitalización de los títulos de cierre.

- En títulos y pies de figuras de atención, identificar la magnitud que se visualiza. Usar «mapa de calor de los pesos de atención» cuando el color represente pesos normalizados, y nombrar las puntuaciones cuando la figura muestre valores anteriores a la normalización.

- En rótulos de extensión del contexto, distinguir la longitud admitida, la longitud evaluada y la distancia a la información relevante. Si una diapositiva solo mide perplejidad, conservar esa métrica en el título o en el texto y reservar las afirmaciones sobre el uso del contexto lejano para las pruebas que lo miden.

- En títulos de comparaciones controladas, nombre la magnitud que se iguala y conserve el grado de igualdad que admite el experimento. Use «de igual número de parámetros» para un recuento igualado y «con un número similar de parámetros» cuando el ajuste sea aproximado. En MoE, distinga la igualdad de parámetros activos de la igualdad de operaciones de punto flotante por token.

- En títulos que comparen formulaciones o modos de cálculo de una misma recurrencia, conserve el alcance de la afirmación original. Use «equivalencia numérica» si se comparan resultados dentro de una tolerancia y «equivalencia» si se establece una identidad algebraica.

- En títulos sobre almacenamiento asociativo, distinga la variable que se modifica de la magnitud que se mide. El número de pares, la reasignación de valores y el retardo pueden definir la prueba. La exactitud, el error y la capacidad describen resultados distintos.

- En títulos o rótulos que mencionen un umbral de rendimiento, identifique la variable que se modifica. El punto de transición del modelo roofline se expresa en intensidad aritmética. El umbral entre envío y cómputo de un barrido se expresa en tamaño de matriz.

- En un desglose de tiempos, indique si la fracción se calcula sobre el tiempo transcurrido del paso o sobre el tiempo de actividad del dispositivo cuando el perfil distinga ambas bases. Para una fase solapada, conserve la distinción entre su duración total y el tiempo que queda expuesto.

- En títulos sobre grafos capturados, conserve por separado el número de registros y el número de llamadas desde el anfitrión por reejecución. En una comparación con búferes de comandos, mantenga explícito qué secuencia de operaciones se vuelve a ejecutar.

- Cuando una figura de aprendizaje incluya tanto la política que genera los datos como la política evaluada, asocie cada curva o tasa a la política correspondiente. Conserve la distinción entre la exploración del entrenamiento y la evaluación voraz cuando el protocolo la establezca.

- En comparaciones de estimadores del gradiente, indique si la varianza se mide con una política fija o durante el entrenamiento. Si se iguala la norma de las actualizaciones, nombre la longitud del paso y distíngala del tamaño de paso configurado.

- En rótulos de bootstrap con episodios interrumpidos, explicite si la corrección corresponde al truncamiento por límite de tiempo. Si se describe una máscara, indique si se anula el valor de continuación solo en la terminación.
