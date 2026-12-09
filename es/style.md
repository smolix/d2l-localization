# Style guide: Spanish (es)

Normative style and language guide for the Spanish edition of *Dive into Deep
Learning* (`es.d2l.ai`). Read this guide with every Spanish translation or
editorial-review unit (`TRANSLATING.md` §§7–8).

- **Order of authority**:
  1. `es/decisions.md` — the folded project lexicon of context-specific senses
     and binding terminology decisions (`TRANSLATING.md` §7; record new or newly
     disambiguated term choices in `DECISIONS` with their sense).
  2. `es/style.md` — this normative style and language guide (incorporating the
     author rulings of 2026-11-30 and 2026-12-01 in §11 and the 235-file corpus
     harmonization of 2026-12-09).
  3. `glossary/terms/es.jsonl` — the 1,216-concept glossary (`verified_external`,
     `verified_d2l` and `invariant` entries are binding; `proposed` entries
     supply defaults unless `es/decisions.md` or this guide specifies a sharper
     context-dependent rendering). If two binding sources conflict, report the
     term, sense and block anchor in `NOTES` for the editor.
- **Scope and encoding** (`languages.yml`, pinned at `en-2026.12.02` across
  `235` in-scope files / `35,936` translatable blocks): `code: es`, `dir: ltr`,
  `check: {thousands: space, nfc: error}`, `typography: {nbsp: true}`,
  `pdf.lang: "es"`. All Spanish files (`es/book/**/*.md`, `es/style.md`,
  `es/decisions.md`, `es/strings.yml`) must be saved in precomposed **Unicode
  Normalization Form C (NFC)**.

## 1. Variety and register

### 1.1 Which Spanish

**Decision: one neutral international Spanish (*español neutro*), readable in
Spain and in all of Latin America, in the orthography of the RAE/ASALE
*Ortografía de la lengua española* (2010).** Reason: the book has one Spanish
edition (`es`, not `es-ES` or `es-MX`), and about nine in ten Spanish speakers
live outside Spain. Where regions differ, choose the form that no region finds
wrong or comic; where two forms are equally understood, use the edition table
below. A binding term in `es/decisions.md` or `glossary/terms/es.jsonl` takes
precedence for the same sense.

| Point | Write | Not | Reason |
|---|---|---|---|
| Second person plural | (not needed; see §1.2) | vosotros, *os*, *habéis visto*, *fijaos* | Spain only |
| Voseo | never | *vos tenés*, *fijate* | Río de la Plata and Central America only |
| Past of earlier sections | pretérito simple: *En … vimos*, *dedujimos* | *hemos visto* for a section read earlier | simple past is standard in every region |
| Object pronouns | *lo/la* for direct objects: *el modelo, lo entrenamos* | leísmo: *le entrenamos* | Spain only |
| "to take, pick" | tomar, elegir, extraer | coger | vulgar in much of Latin America |
| computer | la computadora | el ordenador (Spain), el computador | understood everywhere |
| file | el archivo | el fichero | pan-Hispanic academic standard |
| cost | el costo (glossary) | el coste | edition preference |
| video, pixel | el video; el píxel, los píxeles | el vídeo; el pixel | RAE lists both pairs; fixed here |
| to run code | ejecutar | correr (un programa) | English calque |
| loop | el bucle | el ciclo, el lazo, el loop | unanimous Spanish CS usage |
| library | la biblioteca | la librería (= bookshop) | false friend |
| array (in code) | el array, los arrays | el arreglo (regional), el vector/la matriz for a code object of arbitrary rank | see §3.3 |
| to plot | representar (gráficamente), trazar | plotear, graficar | *graficar* is regional only |
| to check | comprobar, verificar | chequear, checar | regional |
| here, there | aquí, allí | acá, allá | neutral academic register |
| floating point | punto flotante | coma flotante | edition preference (§12); matches decimal point (§4) |

### 1.2 We, you, and the impersonal

Use the first person plural for reasoning shared with the reader (*veamos*,
*calculamos*). Use *usted* for direct advice and exercises (*Demuestre que …*).
Verb endings supply the person; omit redundant subject pronouns. Never drift
into *tú* or *vosotros*.

| English | Spanish | Example |
|---|---|---|
| we + action in body text | first person plural, **no pronoun** | "We minimize the loss with SGD." → Minimizamos la pérdida con SGD. ✗ Nosotros minimizamos … |
| "let us", "let's" | present subjunctive: Veamos, Consideremos, Supongamos | "Let us look at the gradient." → Veamos el gradiente. ✗ Dejemos que …, ✗ Vamos a ver … (every time) |
| "we will see", "we will use" | simple future or present; *vamos a* + infinitive at most once per page | "We will return to this in …" → Volveremos sobre esto en … |
| "note that", "recall that" | *nosotros*: Observemos que …, Recordemos que … ; or drop it (§9.4) | ✗ Observa que la salida se encoge un poco ✓ Observemos que la salida se reduce ligeramente en cada eje |
| "you" = the reader (advice, a question to the reader, exercises) | *usted* forms, the pronoun itself only where needed for clarity; lower case *usted*, *su* | "Suppose you want to estimate the price of a house." → Suponga que quiere estimar el precio de una casa. (or: Supongamos que queremos …) |
| "you can", "one can" = anyone | *se* + verb, or *nosotros* | "You can verify this numerically." → Esto se puede comprobar numéricamente. ✗ Puedes comprobar … |
| "your model", "our model" | the definite article (obligatory on slides and captions, §8) | "our model overfits" → el modelo se sobreajusta |
| "we recommend", "we believe" | *nosotros* | "We recommend AdamW." → Recomendamos AdamW. |
| "we" = people, the field | los seres humanos, la comunidad, *se* | "We humans attend selectively." → Los seres humanos atendemos de forma selectiva. |

Most English "you" sentences in body prose are general statements: translate
them with *nosotros* or *se*, reserving *usted* for exercises (§8) and direct
reader advice.

### 1.3 Sentence shape

Each point is checkable in translation and editorial review:

- **No subject pronoun** where the verb ending shows the person (✗ *Nosotros
  calculamos*, ✗ *Usted puede ver*). Write *nosotros* or *usted* only for
  explicit contrast (*el ruido que añadimos nosotros mismos*).
- **Active or *se*, not *ser* + participle.** Convert the English passive to
  first person plural or *pasiva refleja*; use *ser* + participle only where
  the agent is named. ✗ El gradiente es calculado mediante la regla de la
  cadena. ✓ Calculamos el gradiente con la regla de la cadena. ✓ El gradiente
  se calcula con la regla de la cadena. Never *puede ser calculado*: write *se
  puede calcular*.
- **Gerund only for an action simultaneous with the main verb and sharing its
  subject.** Never use a gerund for a consequence, a subsequent action, or an
  adjectival modifier (*gerundio de posterioridad / especificativo*). ✗ El
  modelo converge, obteniendo una exactitud del 92 % ✓ El modelo converge y
  alcanza una exactitud del 92 %. ✗ una matriz conteniendo los pesos ✓ una
  matriz que contiene los pesos.
- **Verbs, not noun chains.** Avoid empty support verbs (*realizar*, *llevar a
  cabo*, *efectuar*, *proceder a*) when a direct verb exists. ✗ Realizamos la
  actualización de los pesos. ✓ Actualizamos los pesos.
- **At most three *de* phrases in a row.** ✗ la forma de la salida de la
  primera capa de la red ✓ la forma que produce la primera capa de la red.
- **One main clause and at most two subordinate clauses** per sentence; split
  long English sentences at "which", "where", "so that" (`TRANSLATING.md` §3
  allows splitting within a block).
- **No two adverbs in *-mente* in a row**, and no literal filler "simply" /
  "just" / "basically": drop it or write *solo*, *basta con*.
- **Subjunctive where Spanish requires it:** *para que el modelo converja*,
  *cuando el gradiente sea cero* (future reference), *supongamos que … es*
  (indicative after *suponer que* in mathematical hypotheses).
- **No raw anglicisms beyond the established loan list in §3.** Never use
  *layer*, *loss*, *weights*, *feature*, *learning rate*, *dataset*, *batch*,
  *input*, *output*, *performance*, *accuracy*, *shape* or *training* as
  Spanish nouns: write *capa*, *pérdida*, *pesos*, *característica*, *tasa de
  aprendizaje*, *conjunto de datos*, *lote*, *entrada*, *salida*, *rendimiento*,
  *exactitud*, *forma*, *entrenamiento*.

### 1.4 Orthography points that matter here (RAE/ASALE 2010)

| Point | Rule | Example |
|---|---|---|
| *solo*, demonstratives | Never accented (RAE 2010). | ✓ solo depende del núcleo ; este, ese, aquel ✗ sólo, éste |
| *o* between numerals | Never accented. | 2 o 3 capas ✗ 2 ó 3 |
| *y* → *e*, *o* → *u* | Before a word, numeral or symbol **as pronounced aloud**: *e* before /i/, *u* before /o/ ([RAE/ASALE entry for *y*](https://www.rae.es/dpd/y)). | *entrada e inicialización*, *Resumen e ideas clave*, *7 u 8*. With variables, both `X` y `Y` (*equis y ye*) and `X` e `Y` (*equis e i griega*) follow the rule. |
| Prefixes | Joined without hyphen: preentrenamiento, postentrenamiento, autoatención, autoinformación, hiperparámetro, sobreajuste, subajuste, multicapa, multicabeza, multietiqueta, minilote, retropropagación, autorregresivo (double *r*), semisupervisado, autosupervisado, antisimétrico, cuasióptimo. Hyphen only before a capital, acronym or numeral: pre-BERT, anti-GAN, cuasi-Newton, sub-10. | ✗ pre-entrenamiento, ✗ post-entrenamiento, ✗ auto-atención, ✗ hiper parámetro |
| Coordinated pairs | Join two nouns or surnames of equal rank with a **hyphen** (`-`), never an en dash (`–`): codificador-decodificador, actor-crítico, Cauchy-Schwarz, Kullback-Leibler, Fokker-Planck, Kneser-Ney, Newton-Schulz. | la arquitectura codificador-decodificador ; la desigualdad de Cauchy-Schwarz |
| Acronyms (*siglas*) | Capitals, no full stops, **strictly invariable in the plural (never add *-s* or *'s*)**; the article carries gender and number (§3.3). Applies equally to `FLOP`, `GFLOP`, `TFLOP`, `MAC`. | las GPU, los MLP, las CNN, los FLOP, 4.5 GFLOP ✗ las GPUs, ✗ los MLP's, ✗ 4.5 GFLOPs, ✗ los FLOPs |
| Lower case | Languages, months, days, eponymous adjectives, and the generic noun in named results. | inglés, enero, gaussiano, el teorema de Bayes, la ecuación de Bellman |
| *porque / por qué / porqué*, *sino / si no* | Keep distinct: *porque* (cause), *por qué* (direct or indirect question), *el porqué* (noun). | ¿Por qué converge? Porque la función es convexa. ; Veamos por qué converge. |
| *de que* | *asegurarse de que*, *el hecho de que*, *darse cuenta de que*; but *pensamos que*, *resulta que*, *observemos que*. | ✗ nos aseguramos que ✗ pensamos de que |
| Adapted loans take Spanish accents | píxel (píxeles), clúster (clústeres), búfer (búferes), caché (cachés), perceptrón (perceptrones), bucle, estándar (estándares), escáner. | los clústeres, los búferes, la caché KV |

## 2. Punctuation and typography

| Item | Rule | Example |
|---|---|---|
| Opening `¿` and `¡` | Mandatory in body text, headings, captions, exercises, slide text and `title="…"` attributes. Place `¿` / `¡` exactly where the question or exclamation begins (which may be mid-sentence after a comma, in lower case). Never put a full stop after `?` or `!`. Avoid exclamations unless translating a quoted exclamation. | Si la banda negra llegara al borde, ¿cuál sería la pérdida inicial? ; `title="¿Por qué ayuda la profundidad?"` ✗ Por qué converge? |
| Consecutive questions | Enclose each independent question in its own `¿…?` pair. | ¿Cuál es la forma de la salida? ¿Y con capas de $5 \times 5$? |
| Quotation marks | Angular guillemets `«…»` (`U+00AB`, `U+00BB`) without inner spaces; nested levels use `“…”`, then `‘…’`. Never straight `"…"` in Spanish prose. Closing period or comma goes **outside** `»`. Book titles in italics as in the source. | the "attention" weights → los pesos de «atención» ; llamamos «convolución» a la correlación cruzada ✗ el núcleo "el doble de la identidad" |
| Quotes in attributes | Slide fences `::: {.slide title="…"}` are delimited by ASCII `"`; use `«…»` inside them. | `title="¿Qué significa «profundo»?"` |
| Dash | Do not copy English rhetorical em dashes `—`: replace with a comma, colon, semicolon or parentheses. The Spanish *raya* for an aside (`—así—`, closed against the enclosed words, spaces outside) is allowed at most once per paragraph. Never use a spaced hyphen (` - `). | "the bias—an offset—shifts the plane" → el sesgo (un desplazamiento) traslada el plano |
| Comma | No comma between subject and verb, however long the subject; no Oxford comma before *y*, *e*, *o*, *u* in simple lists; comma after fronted connectors (*Sin embargo,*, *Por tanto,*, *Es decir,*, *En cambio,*, *Además,*) and around parenthetical *es decir*, *por ejemplo*; comma after a long fronted adverbial or conditional clause. | "Adam, RMSProp, and SGD" → Adam, RMSProp y SGD ; ✗ La capa que definimos antes, calcula … ✓ Sin embargo, la pérdida aumenta. |
| Colon | Lower case after a colon in running text, including before a list or explanation. Capitalize only after a `**Bold lead-in:**` label (below) or before a quoted full sentence. Never place a colon between a verb or preposition and its direct object list (✗ *formado por: A y B*). | Hay tres hiperparámetros: la tasa de aprendizaje, el tamaño del lote y el número de épocas. |
| Bold lead-in | `**Etiqueta:**` keeps the colon inside the bold span, and the text after it starts with a **capital** (RAE epigraph convention). | **Supuesto central:** Los errores son independientes. |
| Full stop | Always after closing `)`, `]` or `»`, never inside it. No final period on headings, slide titles, kickers or single-phrase table cells. | … (véase la sección anterior). |
| Abbreviations | Spell out in body prose: *por ejemplo*, *es decir* (*etc.* allowed at list end). In parentheses, captions, slides and tables: `p. ej.`, `etc.`, `aprox.`, `cap.`, `fig.`, `n.º`, `EE. UU.` (with space). "i.e." → *es decir*; "e.g." → *por ejemplo*; "cf." → *véase*; "vs." → *frente a*; "et al." stays roman. | "learned vs. hand-designed" → **Aprender frente a diseñar a mano:** ✗ i.e., ✗ vs. |
| Spaces | Type ordinary ASCII spaces (`0x20`) in `10 000`, `24 GiB`, `92.3 %` and `p. ej.`. Never insert raw `U+00A0` or `U+202F` in source (`typography: {nbsp: true}` handles non-breaking spaces at build time, §10). Always type an ordinary space before `%` in prose, tables, captions and `title="…"` attributes (§4). | `title="…: 60 % en GEMM y 40 % en memoria"` ✗ `60%` |
| Apostrophe | Never use English possessive `'s` or plural `'s`. | ✗ los MLP's ✗ la tasa de Adam's ✓ la tasa de aprendizaje de Adam |
| Emphasis | Preserve `*…*` and `**…**` on the corresponding Spanish phrase around the entire inflected word; add none. **Do not italicize established loans** (*stride*, *dropout*, *token*, *pooling*, *flow matching*): in this book `*…*` marks a newly defined concept. | "*regression* predicts …" → la *regresión* predice … ; ✗ el *stride* (where English has no emphasis) |
| Sentence case | Spanish uses sentence case everywhere (headings, slide titles, kickers, table headers): capitalize only the first word, proper nouns and acronyms. | "The Model and the Loss" → El modelo y la pérdida ✗ El Modelo y la Pérdida |

### 2.1 Cross-references and citations

With Quarto's Spanish language catalog, numbered cross-references print capitalized
singular nouns:

| Label | Printed output | Grammatical gender | Required article in running prose |
|---|---|---|---|
| `sec_…`, `subsec_…` | Sección 7.2, Sección 7.2.1 | feminine | *la* (*de la*, *a la*, *en la*) |
| `fig_…`, `img_…` | Figura 7.2.1 | feminine | *la* (*de la*, *en la*) |
| `tab_…`, `table_…` | Tabla 7.2.1 | feminine | *la* (*de la*, *en la*) |
| ``:eqref:`…` `` (any label) | Ecuación 7.2.1 | feminine | *la* (*de la*, *en la*) |
| Numbered `chap_…` | Capítulo 7 | **masculine** | *el* (**del**, **al**, *en el*) |
| Unprefixed figure labels (`field_visual`, `asha`, etc.) | Figura … | feminine (verify target) | *la* or parenthetical `(véase :numref:…)` |

- **Always supply the article in running prose, never the duplicate noun.**
  Because the build prints *Sección*, *Figura*, *Tabla*, *Capítulo* and
  *Ecuación*, omitting the article is ungrammatical (*En Sección 7.2*) and
  writing the noun duplicates it (*en la sección Sección 7.2*).
  - ✓ `En la :numref:`sec_why-conv` dedujimos …` (✗ `En :numref:`sec_why-conv``; ✗ `En la sección :numref:`sec_why-conv``)
  - ✓ `Implementamos la :eqref:`eq_corr2d` directamente` (✗ `Implementamos :eqref:`eq_corr2d``)
  - ✓ `los MLP del :numref:`chap_perceptrons`` (✗ `de la :numref:`chap_perceptrons``)
  - **Descriptive nouns before `:eqref:` / `:numref:`**: When naming the
    mathematical role (*la identidad*, *la cota*, *la función objetivo*), link
    with *de la* or parentheses rather than apposition, because `:eqref:` prints
    `Ecuación X.Y.Z` rather than `(X.Y.Z)`: write `la identidad de la :eqref:`eq_x``
    or `la cota (:eqref:`eq_x`)`, never ✗ `la identidad :eqref:`eq_x`` (*la identidad Ecuación X.Y.Z*).
- **Parenthetical, table-cell and range references**:
  - Inside parentheses or isolated table cells, omit the article:
    `(:numref:`sec_why-conv`, :numref:`sec_pooling`)`, `(véase la :numref:`tab_x`)`
    or `(:numref:`tab_x`)`.
  - For two coordinated references in prose, repeat the singular article on each
    (never plural *las*/*los* before two singular labels):
    `la :numref:`sec_a` y la :numref:`sec_b``; `el :numref:`chap_a` y el :numref:`chap_b``.
  - For an inclusive range of numbered chapters, write
    `del :numref:`chap_preliminaries` al :numref:`chap_computation`` (whether
    English uses `--` or *through*).
  - For unnumbered front-matter targets (`chap_installation`, `chap_notation`,
    `chap_introduction`, `chap_preface`), use parentheses `(:numref:`chap_installation`)`
    so both HTML and PDF (which prints the translated title) read naturally.
  - When a reference opens a sentence, include its capitalized article:
    `La :numref:`fig_x` muestra …`.
- **Slide section tokens**: Copy `§{sec_x}` and `§{num:sec_x}` unchanged without
  an article when parenthetical (`(§{sec_channels})`), or as `capítulo §{num:chap_x}`.
- **Pandoc line-wrap hazard in lists and exercises**: Inside `list_item` and
  `exercise` blocks, **never wrap a continuation line so that `:numref:`,
  `:eqref:`, `(:numref:…)` or `(:eqref:…)` stands at the start of the line
  followed by `.` or `)`** — Pandoc parses `@sec-x.` or `(@eq-x)` at line start
  as a new ordered-list marker and splits the item. Keep the preceding word
  (*la*, *del*, *véase*) on the same line as the reference role.
- **Citations**: Place `:cite:` at the end of the clause it supports, before the
  comma or period. `:citet:` prints author names in running text: use a plural
  verb for multi-author (`et al.`) keys (`:citet:`Vaswani.2017` introdujeron …`)
  and never place an article (*el*, *la*) directly before `:citet:` (`el modelo de :citet:`…``,
  `según :citet:`…``).

### 2.2 Math and code in a sentence

- **Give a symbol or code identifier its Spanish class noun and article** where
  gender or number is needed: *la matriz $\mathbf{X}$*, *el núcleo `K`*, *la
  tasa de aprendizaje $\eta$*. A bare symbol is masculine singular (*$n$ es par*).
- **Dimensions follow the noun with *de*:** *una matriz de $m \times n$*, *un
  núcleo de $2 \times 2$*, *una capa convolucional de $3 \times 3$*, *una imagen
  de $28 \times 28$* (✗ *un $2 \times 2$ núcleo*, ✗ *un núcleo $2 \times 2$*).
- **Symbol before size (`reordered` note):** "a $k_\textrm{h} \times k_\textrm{w}$
  kernel $\mathbf{K}$" → *un núcleo $\mathbf{K}$ de $k_\textrm{h} \times k_\textrm{w}$*.
  Write natural Spanish order and acknowledge the block anchor in `es/notes/`
  (`TRANSLATING.md` §4); never write the calque ✗ *el núcleo de $1 \times 2$ $\mathbf{K}$*.
- **Never attach Spanish suffixes or plural articles directly to bare code or
  symbols:** ✗ *las `X`* → ✓ *los tensores `X`*. Join a symbol to a word with a
  hyphen only in fixed mathematical forms (*$k$-ésimo*, *$n$-grama*); otherwise
  use *de* ("a $d$-dimensional vector" → *un vector de dimensión $d$*).
- **Preserve protected math byte for byte**, even when it contains English text
  ("the $i^{\textrm{th}}$ layer" → *la capa $i^{\textrm{th}}$*). Never alter
  `$…$`, `$$…$$`, inline code or labels.
- **Never follow a closing `$` immediately with a digit** (`l10n check` error):
  "with stride $s$ and 2 layers" → *con stride $s$ y 2 capas* (never `$s$2`).
- **Display equations:** End the lead-in clause with a colon or nothing,
  matching the syntax of the Spanish clause (never ✗ *lo siguiente:*), and
  continue after `$$…$$` in lower case (*donde $n$ es …*). If the Spanish main
  verb would fall after the display equation, restructure (*… viene dada por
  `$$…$$` donde $n$ es …*).

## 3. Terminology: Spanish term or English loan

### 3.1 How to choose

**Use the established Spanish term wherever mathematics, statistics or
computer-science teaching in Spanish has one. Keep established English loans
selected for this edition where Hispanic technical usage retains them (§3.3,
§12). Never coin an unattested Spanish calque, and use one term consistently for
each sense.** Consult `es/decisions.md` and `glossary/terms/es.jsonl` first;
record any newly resolved sense in `DECISIONS`.

| Case | Rule | Examples |
|---|---|---|
| Established Spanish term | Use it consistently. | capa, peso, sesgo, pérdida, núcleo (✗ kernel for a convolution), convolución, relleno (✗ padding), característica (✗ feature), tasa de aprendizaje, descenso de gradiente, sobreajuste, subajuste, regularización, retropropagación, lote, minilote, época, entrenamiento, preentrenamiento, postentrenamiento, ajuste fino, parada temprana, decaimiento de pesos, atención, autoatención, codificador, decodificador, recompensa, política, verosimilitud, esperanza, conjunto de datos, exactitud, perplejidad, sorpresa, aprendizaje profundo (✗ deep learning as common noun), aprendizaje automático (✗ aprendizaje de máquina), red neuronal (✗ red neural) |
| Established loan chosen for this edition | English loan, lower case, roman type, with Spanish article, gender and plural (§3.3). | dropout, stride, token, prompt, embedding, logit, softmax, momentum, bootstrap, framework, broadcasting, pooling (§12), teacher forcing, score, score matching, denoising score matching, flow matching, rectified flow, prefill, throughput, goodput, benchmark, checkpoint, pipeline |
| Proper names of models, architectures, optimizers, libraries, datasets, metrics; acronyms; code | Keep in English verbatim; never translate part of a proper name. | Transformer (§12), Diffusion Transformer (DiT), ResNet, ConvNeXt, BERT, GPT, Llama, Mamba, Adam, AdamW, Muon, FlashAttention, RoPE, LoRA, QLoRA, GQA, MoE, vLLM, PyTorch, ImageNet, BLEU, ReLU, GELU, SGD, MLP, LSTM, GRU, GPU, Tensor Core, `im2col`, GEMM; Q-learning; Proximal Policy Optimization |
| Name or loan + Spanish head noun | Spanish head noun first, then *de* or apposition; no hyphen. | el optimizador Adam, la activación ReLU, la función softmax, la tasa de dropout, la caché KV, un bloque Transformer, la memoria de la GPU, la capa de pooling, una capa MoE |

Keep the standard English acronym even when the full name is translated:
*red neuronal convolucional* (`CNN`), *descenso de gradiente estocástico*
(`SGD`), *perceptrón multicapa* (`MLP`), *modelo de lenguaje de gran tamaño*
(`LLM`), *atención de consultas agrupadas* (`GQA`), *mezcla de expertos*
(`MoE`), *cota inferior de la evidencia* (`ELBO`), *tiempo hasta el primer
token* (`TTFT`), *tiempo por token de salida* (`TPOT`). Never invent Spanish
acronyms on prose or slides (✗ *RNC*, ✗ *DGE*, ✗ *PMC*, ✗ *CR teórico* →
✓ **Campo receptivo teórico**).

### 3.2 Frequent head words, with gender

el modelo · el entrenamiento · el preentrenamiento · el postentrenamiento · el
ajuste fino · el gradiente · la media · la capa · la capa oculta · la capa densa
· la matriz (las matrices) · la matriz jacobiana · la matriz hessiana · el
estado · la probabilidad · la varianza · el valor · el valor propio · el vector
· el vector propio · el peso · el decaimiento de pesos · la política · la
entropía · la entropía cruzada · la perplejidad · la sorpresa · la norma · el
núcleo · la exactitud (`accuracy`) · el crítico · el actor · el agente · el
entorno · el sesgo · la secuencia · la sucesión · la clave (`key`) · la consulta
(`query`) · la característica · el mapa de características · el campo receptivo
· el rango (`rank`) · la predicción · el perceptrón multicapa (`MLP`) · la
distribución a priori · la distribución a posteriori · el residuo · la forma
(`shape`) · la acción · el conjunto de datos · el tensor · la recompensa · el
retorno (`RL return`) · la optimización · el optimizador · la precisión · la
exhaustividad (`recall`) · el descenso de gradiente estocástico (`SGD`) · la
derivada · el aprendizaje por refuerzo · el canal · la activación · la tasa de
aprendizaje · el tamaño de paso · el tamaño del lote (*or* tamaño de lote) · la
época · la convolución · la esperanza · la máscara · la clasificación · la
generalización · el vocabulario · la pasada hacia adelante · la pasada hacia
atrás · el modelo de lenguaje · la red neuronal · la red neuronal convolucional
(`CNN`) · el parámetro · el hiperparámetro · la función de pérdida · la función
objetivo · la cota inferior de la evidencia (`la ELBO`) · el relleno · el punto
de silla · la muestra · el muestreo · la etiqueta · la traza · el producto
escalar · el producto interno.

Adjectives agree in gender and number and follow the noun (*redes neuronales
convolucionales*, *capas ocultas*, *gradientes estocásticos*). In *X de Y*
compounds, pluralize the head noun (*tasas de aprendizaje*, *funciones de
pérdida*, *mapas de características*, *conjuntos de datos*, *tamaños de lote*).

### 3.3 Loan nouns and acronyms: gender, plural, spelling

Set established loans in **lower case, roman type** (§2), with a Spanish
article. Gender follows the underlying Spanish head noun when obvious, otherwise
**masculine**. Countable loans form their plural with `-s` (or `-es` on adapted
loans ending in a consonant), never `'s`. **Acronyms take the gender of their
Spanish head noun and are strictly invariable in the plural.**

| Loan or acronym | Plural | Usage & gender notes |
|---|---|---|
| el stride | los strides | convolution stride: *el stride 2*, *con stride 1* |
| el dropout | — | *la tasa de dropout*, *dropout invertido* |
| el token | los tokens | |
| el prompt | los prompts | |
| el embedding | los embeddings | *capa de embedding*, *tabla de embeddings*, *embedding posicional rotatorio* |
| el logit | los logits | |
| la función softmax / softmax | — | ✗ *el softmax*, ✗ *la softmax*: write *la función softmax*, *la capa softmax*, *la regresión softmax*, or bare *aplicar softmax* |
| el momentum | — | optimization *momentum* (distinct from statistical *momento*) |
| el pooling | — | *el max pooling*, *el global average pooling*, *la capa de pooling* |
| el framework | los frameworks | deep learning frameworks of the code tabs; any general library is *la biblioteca* |
| el array | los arrays | code array object; mathematical objects are *vector*, *matriz*, *tensor* |
| el score | los scores | $\nabla \log p$ only (*la función score*, *la red de score*); attention/test score is *la puntuación* |
| el score matching, el denoising score matching, el flow matching, el rectified flow | — | masculine uncountable loans in roman type |
| el prefill, el throughput, el goodput, el bootstrap, el broadcasting, el teacher forcing | — | *durante el prefill*, *el goodput bajo un SLO* |
| el benchmark, el checkpoint, el pipeline, el kernel (GPU or OS kernel only) | los benchmarks, los checkpoints, los pipelines, los kernels | *el pipeline* (never *la pipeline*); convolution kernel is always *el núcleo* |
| la caché | las cachés | adapted feminine; *la caché KV*, *almacenar en caché* (never *el caché*) |
| el píxel, el clúster, el búfer, el estándar, el bit, el byte, el script, el hardware, el software | los píxeles, los clústeres, los búferes, los estándares, los bits, los bytes, los scripts | adapted forms carry Spanish written accents |
| la GPU, la CPU, la TPU, la NPU, la API, la RAM, la VRAM | las GPU, las CPU, las API | feminine (← *unidad*, *interfaz*, *memoria*); invariable |
| la CNN, la RNN, la GAN, la LSTM, la GRU, la FFN, la U-Net | las CNN, las RNN, las GAN, las LSTM, las GRU | feminine (← *red*, *memoria*, *unidad*); invariable |
| la ODE, la SDE, la PDE, la ELBO | las ODE, las SDE, las PDE | feminine (← *ecuación*, *cota*); invariable (`la ODE de flujo de probabilidad`, `la ELBO`) |
| el MLP, el SGD, el LLM, el SSM, el MDP, el DAG, el VAE, el ViT | los MLP, los LLM, los SSM, los MDP, los DAG, los VAE | masculine (← *perceptrón*, *descenso*, *modelo*, *proceso*, *grafo*, *autocodificador*); invariable |
| el FLOP, el GFLOP, el TFLOP, el MAC | los FLOP, los GFLOP, los TFLOP, los MAC | masculine (← *operación* treated as masculine acronym unit *los FLOP*, or *las operaciones FLOP*); **never `FLOPs` or `GFLOPs` in Spanish prose** (keep English `(floating-point operations, FLOPs)` only inside a first-mention English gloss) |
| el Transformer | los Transformers | capitalized architecture name used as countable masculine noun (*un bloque Transformer*, *los Transformers*) |

Model names used proper-noun style take no article (*BERT usa …*, *los pesos de
BERT*). Model families used countably take feminine when networks (*una
ResNet-18*, *una VGG*, *una U-Net*) and masculine when models/architectures
(*un GPT*, *un ViT*, *un modelo BERT*).

### 3.4 Verbs

Use genuine Spanish verbs; never coin Spanglish *-ear* verbs on English stems.

| English | Spanish | Not |
|---|---|---|
| train, pretrain, fine-tune | entrenar; preentrenar (*un modelo preentrenado*); ajustar (*aplicar un ajuste fino a*, *un modelo ajustado*) | finetunear, tunear, afinar |
| sample (from a distribution), draw | muestrear; extraer (una muestra) de | samplear |
| overfit, underfit | sobreajustar(se) (*el modelo se sobreajusta*); subajustar | overfitear |
| update, compute, run | actualizar; calcular; ejecutar | updatear; computar; correr |
| pad, pool, clip, mask, flatten, stack, slide | rellenar; aplicar pooling; recortar; enmascarar; aplanar; apilar; deslizar | padear, poolear, clipear |
| reshape | cambiar la forma de | reformar, redimensionar (= resize) |
| cache, shuffle, map, fit, plot | almacenar en caché; barajar, mezclar; aplicar, transformar, asignar (*lleva $x$ a $y$*); ajustar; representar, trazar | cachear, shufflear, mapear, fitear, plotear, graficar |
| tokenize, initialize, normalize, regularize, quantize, parallelize, optimize, encode, decode, index, vectorize | tokenizar, inicializar, normalizar, regularizar, cuantizar, paralelizar, optimizar, codificar, **decodificar**, indexar, vectorizar | encodear; descodificar (fixed to *decodificar* across edition) |
| derive (a formula) vs. differentiate | deducir, obtener (a formula); derivar, diferenciar (a function with respect to $x$) | derivar una cota (= calque for *deducir*) |
| backpropagate, cross-correlate | retropropagar; calcular la correlación cruzada de … con … | correlacionar cruzadamente |
| deploy, benchmark, log, download, debug, test | desplegar; evaluar, medir; registrar; descargar; depurar; probar, comprobar | deployar, loguear, debuguear, testear |
| assume, support (a feature), remove | suponer; admitir, ser compatible con; eliminar, quitar | asumir; soportar; remover |

### 3.5 English gloss hygiene (`[ruled 2026-12-01]`)

Give the bare English term in parentheses **at most once per file (one numbered
section page)**, at the **first substantive body-prose occurrence** of a
translated key technical term, in **lower case**, roman type, outside emphasis
markers, with **no language label**:

- **Format**: write `*relleno* (padding)`, `*núcleo* (kernel)`, `*sobreajuste*
  (overfitting)`, `*ajuste fino* (fine-tuning)`, `*decaimiento de pesos*
  (weight decay)`, `*guardado selectivo de activaciones* (activation
  checkpointing)`. **Never** write `(en inglés, padding)` (`l10n check` rejects
  language labels).
- **Capitalization inside glosses**: lower case for common nouns (`(dropout)`,
  `(backpropagation)`, `(grouped-query attention, GQA)`); capitalize only proper
  eponyms, model names and uppercase acronyms (`(Nadaraya-Watson kernel
  regression)`, `(FlashAttention)`, `(stochastic gradient descent, SGD)`).
- **What NOT to gloss**:
  - Do **not** gloss untranslated loans (*dropout*, *token*, *stride*,
    *pooling*, *flow matching*, *prefill*), transparent cognates
    (*regularización*, *gradiente*, *tensor*, *matriz*, *convolución*,
    *correlación cruzada*, *perplejidad*), or basic mathematical vocabulary
    (*derivada*, *probabilidad*, *media*, *varianza*).
  - Do **not** repeat an English gloss later in the same file (`paragraph`,
    `list_item`, or `tab_note`), even in the section *Resumen* — once introduced
    on the page, use the Spanish term (or introduced acronym) alone.
- **Where English glosses are strictly forbidden**:
  - **Never** add parenthetical English glosses in `heading`, `caption`,
    `slide_title`, `slide_text`, `kicker`, `table_row`, `exercise`, or
    framework-tab exercise `tab_note` blocks. When a term first appears in a
    heading, place its `(english term)` gloss at the first mention in the body
    prose below.
- **No nested parentheses**: When a glossed Spanish term already stands inside
  parentheses, separate the bare English gloss with a semicolon:
  `(*relleno*; padding)`, `(*calentamiento de la tasa de aprendizaje*;
  learning-rate warmup; véase la :numref:`sec_scheduler`)`.

## 4. Numbers and units

**Decision: decimal point everywhere (`0.5`, `92.3 %`), ordinary space as
thousands separator from five digits on (`10 000`), four-digit integers
ungrouped (`1000`, `2048`), and an ordinary space before `%`.** Copy protected
math, code and version/model identifiers literally.

| Item | Rule | Example |
|---|---|---|
| Decimal | Decimal point `.` everywhere in Spanish prose, tables, captions and slides. Never a decimal comma. | "a dropout rate of 0.5" → una tasa de dropout de 0.5 ✗ 0,5 |
| Thousands | Space from **five digits on** (`10 000`, `60 000`, `460 000`); **no separator in four-digit integers or years** (`1000`, `1024`, `2048`, `4096`, `2026`) per RAE/ISO. Never `10,000` or `10.000`. | "10,000 images" → 10 000 imágenes ; "1,024 tokens" → 1024 tokens ; "8 billion" → 8000 millones |
| Large-number scale | Spanish long scale: million → *millón / millones (de)*; **billion ($10^9$) → mil millones**; **trillion ($10^{12}$) → billón / billones (de)**. Expand prose `M` / `B` shorthands (`11.2M parameters` → *11.2 millones de parámetros*; `8B` model shorthand may remain `8B` as model-size notation or `8000 millones de parámetros` in full). | "3 billion parameters" → 3000 millones de parámetros ✗ 3 billones ; "1.92 billion" → 1920 millones |
| Digits or words | Match English prose vs. numeral choice; *uno* agrees in gender (*una capa*, *un canal*, *veintiuna capas*). | "two hidden layers" → dos capas ocultas ; 10 épocas |
| Percent | Always put **one ordinary space** between the numeral and `%` in body prose, captions, tables, `slide_text`, **and `slide_title` (`title="…"`)**. Use the article in running sentences (*un 45 %*, *el 92.3 %*) and omit it in isolated table cells (`92.3 %`). ([RAE/ASALE, *porcentajes*](https://www.rae.es/dpd/porcentajes)) | "45% fewer parameters" → un 45 % menos de parámetros ; `title="…: 60 % del tiempo"` ✗ `60%` |
| Units | Keep source unit symbols after a space (`24 GiB`, `5 ms`, `300 W`, `4.5 GFLOP`), except `°` for angles. Spell out English time words (*3 horas*, *10 segundos*). `FLOP` / `GFLOP` / `MAC` take **no plural `-s`**. | 24 GiB, 5 ms, 4.5 GFLOP ✗ 4.5 GFLOPs |
| Ranges | In prose *de … a …* or *entre … y …*; in tables, slides and captions a closed hyphen `-` without spaces, unit written once. Do not copy the English en dash `–`. | "40–55" → de 40 a 55 ; `40-55` ; "45–50%" → entre el 45 % y el 50 % ; `45-50 %` |
| Multipliers | In prose *el doble de*, *el triple de*, *$N$ veces más / mayor / menor*; keep `×` on slides, tables, captions and math. | "about 2× faster" → aproximadamente el doble de rápido ; slide: `2× más rápido` |
| Approximation | *aproximadamente*, *unos / unas*, *cerca de*, *alrededor de*; *aprox.* only in tables and slides; "an order of magnitude" → *un orden de magnitud*. | "roughly 90%" → aproximadamente el 90 % |
| Ordinals | Spell out up to *décimo* with agreement (*la tercera época*, *el primer paso*); from 11 on, use the cardinal after the noun (*la capa 12*). Avoid `3ª` or `3.º` in prose. | "the 12th layer" → la capa 12 |
| Decades, years | "the 2010s" → *la década de 2010*; "in 2017" → *en 2017*. | ✗ los 2010s, ✗ los años 2010's |
| Currency | Amount + space + currency noun in the source currency (never bare `$` in prose, which opens LaTeX math). | "\$2.50" → 2.50 dólares ; "\$1,100–1,300" → entre 1100 y 1300 dólares |

Preserve all quantities, signs and digits with 100% fidelity (never round, never
drift by 1 as in `50,257` → `50 257`). When a valid Spanish rule converts a
digit into a word (`1 path` → *un solo camino*, `0–1 error` → *error cero-uno*)
or rescales `billion` (`8 billion` → *8000 millones*), `l10n check` emits an
advisory `numbers not found` warning; document genuine rescalings in `NOTES`
when needed and always verify that no factual digit was altered.

## 5. Gender-inclusive language

**One rule: neutral collective or relative wording where natural, the standard
generic masculine otherwise, no doubled forms and no non-standard endings.**
Never use `@`, `x` or `-e` endings (✗ *l@s usuari@s*, *lxs*, *les usuaries*) and
never double nouns or articles with slashes or conjunctions (✗ *los/las
investigadores/as*, ✗ *los usuarios y las usuarias*). Reason: RAE/ASALE
standards reject unpronounceable signs, screen readers fail on them, and
doubling bloats concise mathematical exposition.

- General human referents: *quien entrena modelos*, *quien lee*, *la comunidad*,
  *el equipo*, *el personal*, *las personas que …*.
- "the reader", "the user": *usted* or *nosotros* (§1.2), or *quien lee* / *quien
  usa*.
- Technical roles are grammatical nouns, not people, and keep their fixed
  gender: *el agente*, *el actor*, *el crítico*, *el generador*, *el
  discriminador*, *el optimizador*, *el estudiante*, *el maestro* (in
  distillation; *teacher forcing* stays).
- Named real people keep the gender of the source.

## 6. Proper names, eponyms and structure labels

- **Models, libraries, datasets, companies, hardware, benchmarks:** keep exact
  English spelling and capitalization (*Fashion-MNIST*, *WikiText-103*, *RTX
  4090*, *OpenAI*, *GPT-2*). Hardware/product proper names take no plural `-s`
  (*los Tensor Core*, never ✗ *los Tensor Cores*).
- **People:** preserve the spelling of the English source without honorifics,
  including standard international transliterations (*Markov*, *Kolmogorov*,
  *Chebyshev*, *Lyapunov*, *Stratonovich*, *Itô*, *Fréchet*). Do not hispanize
  with extra accents (✗ *Márkov*, ✗ *Kolmogórov*, ✗ *Chebyshov*).
- **Eponymous terms:** Spanish head noun + *de* + unchanged surname(s), joining
  two surnames with a **hyphen** (`-`): *teorema de Bayes*, *ecuación de
  Bellman*, *método de Newton*, *polinomio / serie de Taylor*, *cadena de
  Markov*, *desigualdad de Chebyshev*, *desigualdad de Cauchy-Schwarz*,
  *divergencia de Kullback-Leibler*, *ecuación de Fokker-Planck*, *método de
  Euler-Maruyama*, *suavizado de Kneser-Ney*, *iteración de Newton-Schulz*,
  *estimador de Monte Carlo*, *constante de Lipschitz*, *multiplicador de
  Lagrange*.
- **Eponymous adjectives:** always **lower case**: *gaussiano* (*distribución
  gaussiana*, *ruido gaussiano*), *bayesiano*, *euclidiano* (not *euclídeo*),
  *markoviano*, *lagrangiano*, *jacobiana*, *hessiana*, *lipschitziano*,
  *booleano*, *laplaciano*, *hamiltoniano*, *riemanniano* (✗ *Gaussiano*,
  ✗ *Bayesiano*).
- **Book and external resource titles:** *Dive into Deep Learning* stays in
  English; "this book" → *este libro*. Keep titles of untranslated English
  courses, problem sets, blog posts and papers in English inside link text so
  readers can locate them (`[Assignment 2](…)`, `*Neural Networks and Deep
  Learning*`, `[What Are Diffusion Models?](…)`). Translate surrounding credit
  prose: "Adapted from" → *Adaptado de*; "notebook" → *cuaderno*; "Problem 3" →
  *problema 3*; "Chapter 6" → *capítulo 6*.
- **Mathematical environments:** Use consistent bold Spanish headers:
  - *Theorem* → **Teorema** (e.g. `**Teorema (…).**` or `**Teorema.**`)
  - *Proposition* → **Proposición**
  - *Lemma* → **Lema**
  - *Corollary* → **Corolario**
  - *Definition* → **Definición**
  - *Assumption* → **Supuesto**
  - *Proof* → **Demostración.** (never ✗ **Prueba.**)
  - *Remark* → **Observación.**
  - *Example* → **Ejemplo.**

## 7. Senses that share a Spanish word

Keep distinct English concepts apart when Spanish maps one word to only one of
them:

| Spanish word | English senses | Normative distinction |
|---|---|---|
| entrada | input vs. matrix/tensor entry vs. dictionary entry | *entrada* = model/layer input only. A matrix, vector or tensor entry is **el elemento** (✗ *obtener la entrada $(i, j)$ de la salida* → ✓ *el elemento $(i, j)$ de la salida*). |
| borde | image edge feature vs. outer border vs. decision boundary | *borde* = image edge feature (*detector de bordes*, *mapa de bordes*). Outer image frame = *el margen* or *el borde de la imagen*; zero border = *un marco de ceros*; region/decision boundary = *la frontera*. |
| rango | matrix/tensor rank vs. value range vs. map range | *rango* = matrix rank (and BPE merge rank). A numeric range of values is *el intervalo*; the range/image of a function is *la imagen* or *el recorrido*. |
| sesgo | bias parameter $b$ vs. estimator bias vs. inductive/social bias | *sesgo* covers all; disambiguate when two meet: *el término de sesgo $b$*, *el sesgo del estimador*, *el sesgo inductivo*; unbiased → *insesgado*. |
| muestra | one random draw vs. statistical sample vs. training data point | *muestra* for probability draws and generated outputs; a dataset record is *el ejemplo* (*ejemplo de entrenamiento*). |
| precisión vs. exactitud | classification `precision` / floating-point / numerical precision vs. classification `accuracy` | **Classification `accuracy` is strictly *la exactitud*** (never *precisión*). Classification positive predictive `precision` and floating-point precision are *la precisión* (*precisión mixta*, *doble precisión*; inverse covariance *matriz de precisión*). In numerical analysis of solvers/series, *orden de precisión* / *dígitos de precisión* is idiomatic alongside *exactitud*. |
| paso vs. pasada vs. stride | training/time step & step size vs. forward/backward pass vs. convolution stride | step → *el paso* (*paso de gradiente*, *paso temporal*, *tamaño de paso*); pass → *la pasada* (*pasada hacia adelante*, *pasada hacia atrás*); convolution stride → *el stride*. |
| forma | tensor shape vs. mathematical form | *forma* = tensor shape (✗ *dimensión*, ✗ *tamaño* for `.shape`); "closed form" → *forma cerrada*; "quadratic form" → *forma cuadrática*. |

## 8. Block-kind matrix, canonical headings and slide kickers

| Block kind | Register & grammatical form | English glosses | Final punctuation |
|---|---|---|---|
| Body `paragraph` / `list_item` | Shared 1st-person plural without pronoun (*Calculamos…*, *Veamos…*) or *pasiva refleja* (*Se observa…*) | Allowed once on 1st mention in file (`(term)`) | Standard sentence punctuation |
| `heading` | Sentence-case noun phrase; English *-ing + object* → Spanish noun + *de* (*Aprendizaje de un núcleo*, never gerund ✗ *Aprendiendo…*); questions keep `¿…?` | **Never** | No final period |
| `caption` | Objective 3rd-person / *se* description; **no *nosotros* / *nuestro* / *usted*** (write *el equipo de prueba*, *los tres ejemplos*, never *nuestro equipo*); keep `(a)`, `(b)` | **Never** | Period iff English caption has one |
| `slide_title` & `kicker` | Compact sentence-case noun phrase; drop articles where natural; spaces before `%`; `«…»` inside `title="…"`; cover kicker `[Dive into Deep Learning · §…]{.kicker}` copied verbatim | **Never** | No final period |
| `slide_text` | Short 3rd-person/*se* statements, noun phrases, or bare **infinitives** for instructions (*Dar forma…*, *Minimizar…*); **no *nosotros*, *nuestro*, *supongamos*, *usted*, or *tú*** (write *En una estación…*, *Si un tokenizador…*) | **Never** (acronyms like `SGD`, `GQA`, `ELBO` allowed) | Match English bullet punctuation; capital after `**Etiqueta:**` |
| Concept-check slides | Impersonal statements and direct `¿…?` questions (*Se aplica un núcleo… ¿Cuál es la forma…?*, *Comprobar lo aprendido…*) | **Never** | `?` on questions, `.` on full answers |
| `exercise` | Formal ***usted* imperative** (*Demuestre*, *Calcule*, *Deduzca*, *Diseñe*, *Implemente*, *Compare*, *Explique*); conditional *¿Cómo diseñaría…?* for "how would you"; infinitives only when naming tasks to classify (§14.1); preserve `[code]`, `●`, bold title + period | **Never** | Standard sentence punctuation |
| `tab_note` | Body register for prose framework notes; *usted* imperative with **zero English glosses** when `tab_note` contains a multi-framework exercise; `[Discussions](…)` → `[Discusiones](…)` | Avoid (forbidden in exercise tabs) | Match surrounding block |
| `note` | Register of surroundings. Fixed callout labels: `**Note:**` → `**Nota:**`, `**Warning:**` → `**Advertencia:**`, `**Tip:**` → `**Consejo:**`, `**Answers:**` → `**Respuestas:**` | Avoid | Standard sentence punctuation |
| `table_row` | Concise parallel noun phrases; decimal point (`0.5`), space thousands (`10 000`), space before `%` (`92.3 %`), invariable `FLOP` | **Never** | No trailing period in cells |

### 8.1 Canonical recurring section headings, slide titles and `.kicker` labels

Use **one fixed Spanish form** across all 235 files for recurring structural
headings, slide titles and `.kicker` labels (eliminating synonym drift across
chapters):

| English heading / slide title / kicker | Canonical Spanish rendering | Avoid (non-canonical variants) |
|---|---|---|
| `# Summary` / `## Summary` (heading) | `Resumen` | *Conclusiones*, *Síntesis* |
| `## Exercises` (heading) | `Ejercicios` | *Problemas* |
| `# Further Reading` / `## Further Reading` (heading) | `Lecturas complementarias` | *Lecturas adicionales*, *Lecturas recomendadas* |
| `## Resources and Further Reading {.unnumbered}` | `Recursos y lecturas complementarias {.unnumbered}` | *Recursos y lecturas adicionales* |
| `[Discussions](url)` (tab link) | `[Discusiones](url)` | *Debates*, *Foro* |
| `## Implementation from Scratch` / `… from Scratch` | `Implementación desde cero` / `… desde cero` | *a partir de cero* |
| `## Concise Implementation` / `Concise Implementation of …` | `Implementación concisa` / `Implementación concisa de …` | *Implementación breve* |
| `### A Worked Example` (heading) | `Ejemplo resuelto` | *Un ejemplo resuelto* |
| `### Chunked Computation` (heading) | `Cálculo por segmentos` (or `Cálculo por bloques` when explicitly block-matrix tiled) | mixing within a chapter |
| `### Joint and Conditional Entropy` (heading) | `Entropía conjunta y condicional` | repeating *entropía* unnecessarily |
| `## Score-Function and Pathwise Gradients` (heading) | `Gradientes con la función score y por reparametrización` | *por trayectoria* for pathwise estimator |
| `title="Concept Check: …"` / `title="Concept Check — …"` | `title="Repaso de conceptos: …"` | *Autoevaluación*, *Control de conceptos* |
| `title="Summary: X"` (closing slide title) | `title="Resumen: x"` (lowercase topic after colon except proper nouns/acronyms; reuse page title wording when X repeats it) | *Síntesis: X* |
| `title="Summary & Key Takeaways"` (closing slide title) | `title="Resumen e ideas clave"` (with `e` before `i`, matching `[Ideas clave]{.kicker}`; append `: tema` if English adds a topic) | *Resumen y puntos clave*, *Resumen y conclusiones* |
| Slide continuation / answer / result suffixes | `(cont.)`, `(respuestas)`, `(resultado)` appended to the exact repeated Spanish title | *(continuación)*, *(soluciones)* |
| `[Motivation]{.kicker}` | `[Motivación]{.kicker}` | |
| `[Motivation & Mental Model]{.kicker}` | `[Motivación y modelo mental]{.kicker}` | *modelo conceptual* |
| `[Motivation & Core Problem]{.kicker}` | `[Motivación y problema central]{.kicker}` | |
| `[Key Takeaways]{.kicker}` | `[Ideas clave]{.kicker}` | *Conclusiones clave* |
| `[Section Takeaways]{.kicker}` | `[Puntos clave de la sección]{.kicker}` | |
| `[Check Your Understanding]{.kicker}` | `[Comprobación de lo aprendido]{.kicker}` | *Verifica tu comprensión* |
| `[Concept Check]{.kicker}` / `[Check]{.kicker}` | `[Repaso de conceptos]{.kicker}` / `[Repaso]{.kicker}` | |
| `[Review & Practice]{.kicker}` | `[Repaso y práctica]{.kicker}` | |
| `[Study Guide]{.kicker}` | `[Guía de estudio]{.kicker}` | |
| `[Summary]{.kicker}` / `[Section Summary]{.kicker}` / `[Section Synthesis]{.kicker}` | `[Resumen]{.kicker}` / `[Resumen de la sección]{.kicker}` / `[Síntesis de la sección]{.kicker}` | |
| `[Chapter Roadmap]{.kicker}` / `[Chapter Architecture]{.kicker}` / `[Pedagogical Thread]{.kicker}` | `[Recorrido del capítulo]{.kicker}` / `[Estructura del capítulo]{.kicker}` / `[Hilo pedagógico]{.kicker}` | *Arquitectura del capítulo* |
| `[Empirical Verification]{.kicker}` / `[Numerical Verification]{.kicker}` / `[Code Verification]{.kicker}` | `[Verificación empírica]{.kicker}` / `[Verificación numérica]{.kicker}` / `[Verificación en código]{.kicker}` | *Comprobación empírica*, *Verificación con código* |
| `[Experimental Setup]{.kicker}` / `[Empirical Comparison]{.kicker}` / `[Empirical Benchmark]{.kicker}` | `[Diseño del experimento]{.kicker}` / `[Comparación empírica]{.kicker}` / `[Benchmark empírico]{.kicker}` | *Configuración experimental* |
| `[From-Scratch Implementation]{.kicker}` / `[Code Implementation]{.kicker}` / `[Model Implementation]{.kicker}` | `[Implementación desde cero]{.kicker}` / `[Implementación en código]{.kicker}` / `[Implementación del modelo]{.kicker}` | |
| `[Practical Pitfalls]{.kicker}` / `[Numerical Pitfalls]{.kicker}` / `[Nonconvex Pitfalls]{.kicker}` | `[Dificultades prácticas]{.kicker}` / `[Riesgos numéricos]{.kicker}` / `[Dificultades no convexas]{.kicker}` | *Trampas …* |

## 9. Known pitfalls

### 9.1 English words with more than one sense

| English | Sense → Spanish | Not |
|---|---|---|
| kernel | convolution → *el núcleo* (*tamaño del núcleo*); kernel methods / RKHS → *la función núcleo*, *la matriz de núcleo*; linear-map null space → *el núcleo* (*espacio nulo*); GPU or OS kernel → *el kernel* | *kernel* for a convolution |
| return | RL cumulative return → *el retorno*; function output → *valor devuelto*, verb *devolver* | *regreso*, *rendimiento*; *retornar* for code |
| score | $\nabla \log p$ → *el score*, *la función score*, *la red de score*; attention or rating → *la puntuación*; named metric → metric name (`F1`, `BLEU`) | *partitura*, *marcador* |
| slice | array/tensor indexing → *la rebanada* (or *el segmento* / verb *extraer*); geometric cross-section → *el corte*, *la sección transversal* | mixing with image *parche* |
| trace | matrix trace $\operatorname{tr}(\mathbf{A})$ → *la traza*; program/JIT tracer → *el trazador*, verb *trazar / rastrear*; loss/execution curve or log → *la curva*, *la trayectoria*, *el registro* | *traza* for an execution curve when ambiguous |
| feature | ML representation → *la característica* (*vector / mapa de características*); software capability → *la función*, *la funcionalidad* | *rasgo*, *feature* |
| policy | RL → *la política* | *póliza*, *directiva* |
| loss, cost, objective, error, risk | Five distinct terms: *pérdida*, *costo*, *función objetivo*, *error*, *riesgo* | merging them |
| accuracy, precision, recall | *exactitud*, *precisión*, *exhaustividad* | *precisión* for classification accuracy; *recuerdo* |
| recall (verb), return (verb), span (verb), pool (verb), flatten (a curve) | *recordar*, *devolver*, *abarcar*, *combinar / agrupar*, *aplanarse / acercarse a la uniforme*: ordinary verbs, not glossary nouns (`NOTES` if `l10n check` warns) | |
| normalization vs. regularization vs. standardization | *normalización* (*por lotes*, *por capas*, *por grupos*); *distribución normal*; *regularización*; *estandarización* | mixing them |
| normal, Gaussian | "normal distribution", "standard normal" → *distribución normal*, *distribución normal estándar* (*normal estándar*); "Gaussian" → *gaussiana* | *distribución gaussiana estándar* |
| step size vs. stride | *el tamaño de paso* (optimization / solvers); *el stride* (convolution / pooling) | *paso* for both |
| mean, average | *la media*; verb *promediar*; "on average" → *en promedio* | *el medio* |
| sequence | ML data → *la secuencia*; mathematical $(x_n)$ → *la sucesión* (*sucesión convergente*) | *secuencia* for $(x_n)$ |
| map, mapping | mathematical function → *la aplicación*, *la función* (*aplicación lineal*, *aplicación afín*); feature/attention map → *mapa de características*, *mapa de atención* | *mapeo* |
| inference | running a trained model or statistical inference → *la inferencia*; "the layer infers its input size" → *determina automáticamente* | |
| translation | spatial/geometric shift → *la traslación* (*equivarianza a traslaciones*, *invariancia a traslaciones*); language → *la traducción* | *invariancia a la traducción* |
| gradient, derivative | *el gradiente*; *la derivada* (*derivada parcial*, *derivada direccional*), "with respect to $x$" → *respecto a $x$* | *la gradiente*; *derivado* |
| likelihood, evidence | statistical likelihood → *la verosimilitud*; Bayesian marginal likelihood → *la evidencia* (*cota inferior de la evidencia*); informal "likelihood of an event" → *la probabilidad*; "empirical evidence" → *indicios*, *pruebas*, *resultados* | *evidencia* for "proof" |
| expectation | *la esperanza*; "in expectation" → *en esperanza*; "expected squared gradient" → *valor esperado del cuadrado del gradiente* | *expectativa* |
| performance | model/system quality or speed → *el rendimiento*, *la calidad*, *la velocidad* | *performance*, *desempeño* |
| patch | image/token patch → *el parche* (*parche de imagen*) | *fragmento*, *trozo* |
| flip, flatten, unroll, unfold | *voltear* (*núcleo volteado*); *aplanar*; *desenrollar*; *desplegar* | *invertido* for flipped kernel |
| banded, sparse, dense | *matriz banda*; *dispersa* (✗ *escasa*, ✗ *rala*); *densa* | *matriz de bandas* |
| trade-off | *el compromiso*, *la contrapartida* (*compromiso sesgo-varianza*) | *trade-off*, *intercambio* |
| built-in, hand-crafted | *integrado* (*la capa integrada*); *diseñado a mano* | *incorporado*, *empotrado*; *artesanal* |
| end to end | *de extremo a extremo* | *punta a punta*, *end-to-end* |
| converge | *converge **a** $x^\star$* | *converge hacia*, *converge en* |

### 9.2 False friends

| English | Spanish | Not (because) |
|---|---|---|
| eventually | finalmente, con el tiempo, a la larga | eventualmente (= possibly, occasionally) |
| actual, actually | real, verdadero, efectivo; en realidad, de hecho | actual, actualmente (= current, currently) |
| consistent | coherente, uniforme; *consistent with* → acorde con, compatible con; *consistent estimator* → estimador consistente | consistente (= solid) outside statistics |
| sensible | sensato, razonable | sensible (= sensitive) |
| sensitive | sensible (*sensible a la inicialización*) | sensitivo |
| assume | suponer | asumir (= to take on responsibility) |
| support (a feature) | admitir, ser compatible con | soportar (= to endure, bear weight) |
| library | biblioteca | librería (= bookshop) |
| remove | eliminar, quitar | remover (= to stir) |
| realize | darse cuenta de, comprobar | realizar (= to carry out) |
| resume | reanudar | resumir (= to summarize) |
| derive (an equation) | deducir, obtener | derivar (= to differentiate) |
| billion, trillion | mil millones, billón | billón ($10^{12}$), trillón ($10^{18}$) |
| "makes sense" | tiene sentido | hace sentido |
| significant | considerable, notable, importante; *significativo* only in statistical significance | significativo for "large" |
| ultimately | en última instancia, al final | últimamente (= lately) |
| discussion | análisis, exposición (*Discusiones* only for the forum link) | discusión (= quarrel) in body prose |
| naive | ingenuo (*clasificador de Bayes ingenuo*), directo (*implementación directa*) | naíf, nativo |
| random | aleatorio | randómico, random |
| topic | tema | tópico (= cliché) |
| typically | por lo general, normalmente, habitualmente | típicamente (every time) |
| "in order to" | para | en orden a, con el fin de (every time) |

### 9.3 Fixed logical and mathematical phrases

because → *porque*, *ya que*, *dado que*; therefore → *por tanto*, *por
consiguiente*; however → *sin embargo*, *no obstante*; only if → *solo si*; if
and only if → *si y solo si*; at most → *como máximo*, *a lo sumo*; at least →
*al menos*, *como mínimo*; "let $x$ be …" → *Sea $x$ …* (plural *Sean*); such
that → *tal que* (plural *tales que*); with respect to → *respecto a*, *con
respecto a*; without loss of generality → *sin pérdida de generalidad*; for all
→ *para todo* (*para toda*, *para todos*: agrees); there exists → *existe*;
respectively → *respectivamente*; almost surely → *casi seguramente*; i.i.d. →
*independientes e idénticamente distribuidas* (then `i.i.d.`); bounded →
*acotado*; smooth → *suave*; elementwise → *elemento a elemento*; dot product →
*producto escalar*; inner product → *producto interno*; up to (a sign, a
constant) → *salvo* (*salvo el signo*, *salvo una constante*); "it follows that"
→ *se sigue que*, *de aquí que*; "the following" + colon before a display
equation → end the Spanish clause naturally, never ✗ *lo siguiente:*.

### 9.4 Translationese to avoid

| Pattern | Write instead | Example |
|---|---|---|
| "It is important to note that", "Note that" word for word | Drop it, or *Observemos que …* at most once per page | ✗ Es importante notar que el sesgo no se regulariza. ✓ El sesgo no se regulariza. |
| "Recall that", "Recall from …" | *Recordemos que …* ; *Como vimos en la …* | ✗ Recuerda de :numref:`subsec_why-conv-channels` que … ✓ Recordemos de la :numref:`subsec_why-conv-channels` que … |
| "based on" as *basado en* every time; *en base a* | *según*, *a partir de*, *con base en*, or finite verb *se basa en* | ✗ en base a los datos ✓ a partir de los datos |
| English adverbial/consequence gerunds | *al* + infinitive, *si*, *cuando*, *con*, or coordinated verb | "By minimizing the loss, we obtain …" → ✓ Al minimizar la pérdida obtenemos … ; "Using the chain rule, …" → ✓ Con la regla de la cadena, … |
| Overused English possessives (*its*, *our*, *your*) | Definite article; *su* only when unambiguous | "its kernel and its bias" → el núcleo y el sesgo ✗ su entrada y su salida y su forma |
| Anaphoric *el mismo / la misma* | Pronoun, possessive, demonstrative, or nothing | ✗ la capa y los parámetros de la misma ✓ la capa y sus parámetros |
| Rigid SVO order in every sentence | Known topic first, new information last | ✗ Calculamos luego … ✓ A continuación calculamos … Con ello actualizamos … |
| Inanimate subject + "tells us" / "allows us to" | *De aquí se deduce*, *Esto muestra que*, *Así podemos* | ✗ Este resultado nos dice que … ✓ Este resultado muestra que la profundidad ayuda. |
| "we can" every time as *podemos* | Keep *podemos* / *se puede* for genuine capability or choice; use simple present when narrating a step taken | "We can integrate in either order." → Podemos integrar en cualquiera de los dos órdenes. ; "We now compute the gradient." → Calculamos ahora el gradiente. |
| "there is / there are" as *hay* every time | Specific verb (*existen*, *aparecen*, *lo explican*) | "There are three reasons." → Tres razones lo explican. |
| "for 10 epochs" | *durante 10 épocas* | ✗ por 10 épocas |
| "X times faster/larger than" | *$N$ veces más rápido / mayor que*; *el doble de* | ✗ 2 veces tan rápido como |
| "in terms of" | *en función de*, *respecto a*, *expresado mediante* | ✗ en términos de (every time) |
| *y/o*, *a nivel de*, *es por eso que*, *jugar un papel* | *o* ; *en* / *píxel a píxel* ; *por eso* ; *desempeñar un papel* | ✗ a nivel de píxel ✓ píxel a píxel |
| English idioms translated literally | Translate the meaning | "under the hood" → *internamente* ; "from scratch" → *desde cero* ; "out of the box" → *sin configuración adicional* ; "sanity check" → *comprobación básica* ; "rule of thumb" → *regla práctica* ; "catch-22" → *dilema* |
| Compressed English noun stacks (slide labels) | Clear Spanish noun phrase expressing the relation | "Edge-loss boundary shift" → ✓ La pérdida si la banda llega al borde de la imagen |
| Title Case, English plural `-s` on acronyms, or `'s` genitive | Spanish sentence case, invariable acronyms, *de* | ✗ La Función de Pérdida ✗ las GPUs ✗ los FLOPs ✗ Adam's |

## 10. Build and checker settings

In `languages.yml`, entry `es` (pinned to `en-2026.12.02` across `235` in-scope
files / `35,936` translatable blocks):

- `check: {thousands: space, nfc: error}`:
  - `thousands: space` normalizes English thousands commas (`10,000`, `1,000`)
    against Spanish space-grouped 5+-digit numbers (`10 000`) and ungrouped
    4-digit numbers (`1000`, `2048`) during `l10n check` (§4). (Note: when an
    English grouped numeral is immediately followed by a punctuation comma, such
    as `2,048,` or `40,000,`, `protect.py`'s comma lookahead emits a benign
    advisory `numbers not found` warning even though `2048` and `40 000` are
    correct.)
  - `nfc: error` enforces precomposed Unicode Normalization Form C across every
    translated block, rejecting decomposed combining accents.
  - `decimal: keep` (default) enforces decimal points (`0.5`, `92.3 %`) in
    Spanish prose.
  - `order: warning` (default) reports reordered protected tokens (`math`,
    `code`, `ref`); idiomatic Spanish noun-before-size reorders (§2.2) are
    acknowledged by block anchor in `es/notes/`.
- `typography: {nbsp: true}`: at build time, `protect.nbsp()` converts ordinary
  spaces into non-breaking spaces (`U+00A0`) inside grouped numbers (`10 000`)
  and before unit symbols and `%` (`24 GiB`, `92.3 %`, `4.5 GFLOP`), including
  inside `title="…"` slide attributes. Translators always type ordinary ASCII
  spaces (`0x20`).

In `es/strings.yml` (`0` missing or untranslated keys across all UI chrome and
70 landing-page country names):

- `pdf.lang: "es"`: in the Quarto/XeLaTeX PDF build, both prose and math retain
  the decimal point, table captions and cross-references print *Tabla*, and the
  Spanish preamble sets `\unaccentedoperators` when available so operators print
  as $\lim$, $\max$, $\min$.
- `book.exercises_heading: "Ejercicios"`, `book.discussions_link: "Discusiones"`,
  `quarto.callout-tip-title: "Consejo"`.

## 11. Author decisions (2026-11-30 & 2026-12-01)

1. Use *usted* for direct address and the first person plural for shared reasoning (§1.2).
2. Use the decimal point and group thousands from five digits on as in §4 (*0.5*, *2048*, *10 000*).
3. Put an ordinary space before `%` in prose, tables, captions and slide titles (*un 92.3 %*). Preserve math and code literally.
4. Supply the gendered article appropriate to every rendered cross-reference (*la* for sections, figures, tables and equations; *el* / *del* / *al* for numbered chapters). Follow §2.1 for title-only front matter and descriptive equation nouns.
5. Capitalize the text following a bold lead-in colon, as in **Supuesto central:** Los errores son independientes.
6. Keep *computadora*, *archivo*, *costo*, *video*, *píxel*, *bucle* and *punto flotante* unless a binding entry specifies a narrower sense.
7. Keep *dropout*, *stride*, *token*, *prompt*, *embedding*, *logit*, *softmax*, *momentum*, *framework*, *pooling* and *Transformer*. Use *relleno*, *núcleo*, *lote*, *minilote*, *ajuste fino*, *preentrenamiento*, *postentrenamiento*, *atención*, *retropropagación*, *parada temprana* and *decaimiento de pesos* for their respective concepts.
8. Set loans in roman type without italics; preserve emphasis present in the English source.
9. At the first eligible body-prose occurrence per file, gloss translated key terms with bare lowercase English in parentheses, `(…)`, with **no** `en inglés,` label (§3.5, ruled 2026-12-01), and never in headings, captions, slides, tables or exercises.
10. Preserve the English source spelling of people's names, including *Markov*, *Chebyshev* and *Kolmogorov*.
11. A matrix or tensor entry is an *elemento*. Acronyms take gender and number from their Spanish article and never add `-s` (*las GPU*, *los MLP*, *los FLOP*, *4.5 GFLOP*). Countable loans take `-s` / `-es` (*los tokens*, *los Transformers*, *las cachés*).
12. Use the *usted* imperative for exercises, bare infinitives or 3rd-person/*se* statements on slides (never *nosotros*/*nuestro*/*usted*/*tú*), and impersonal wording for concept checks.
13. Use *el postentrenamiento* (closed prefix, no hyphen) for the post-training stage after pretraining.

## 12. Using the live Spanish glossary and modern 2025–2026 lexicon

Look up each English concept and sense in `es/decisions.md` and the
[Spanish glossary](../glossary/exports/es.md). The earlier corrections to the
*Transformer*, *embedding*, *pooling* and *punto flotante* families are
incorporated; see the [record of the original corrections](../glossary/notes/es-style-guide-corrections.md)
and the [Spanish usage review](../glossary/review/es-usage-2026-11-30.md).

- **Classification metrics**: *exactitud* (`accuracy`) counts overall correct
  predictions, *precisión* (`precision`) is the fraction of predicted positives
  that are correct, and *exhaustividad* (`recall`, also noted as *sensibilidad*
  where paired with medical *especificidad*) is the fraction of actual positives
  detected. Keep all three distinct across prose, tables and figures.
- **Convolutions**: use *núcleo*, *relleno* and *stride* in prose while keeping
  API identifiers (`kernel_size`, `stride`, `padding`) in code font. GPU
  compute kernels use *el kernel* (*los kernels de GPU*); RKHS/covariance
  kernels use *la función núcleo* / *matriz de núcleo* (§9.1).
- **Core baseline equivalents**: `matrix entry` → *elemento*; `edge map` → *mapa
  de bordes*; `flatten` → *aplanar*; `banded matrix` → *matriz banda*;
  `built-in` → *integrado*; `deep learning` → *aprendizaje profundo*; `machine
  learning` → *aprendizaje automático*; `array` → *array*; `optimizer` →
  *optimizador*; `standard normal distribution` → *distribución normal estándar*;
  `batch size` → *tamaño del lote* (or *tamaño de lote*); `matrix
  multiplication` → *multiplicación de matrices* (or *producto matricial*).

### 12.1 Canonical modern 2025–2026 generative, Transformer and systems terminology

Use the unified forms below across all modern LLM, attention, SSM, diffusion,
flow-matching and serving chapters (`es/decisions.md` & `glossary/terms/es.jsonl`):

| English term | Canonical Spanish rendering | Gender / acronym / editorial rule |
|---|---|---|
| `flow matching` / `conditional flow matching` | **flow matching** / **flow matching condicional** | Masculine loan in roman type (*el flow matching*; `CFM` for conditional loss). |
| `rectified flow` | **rectified flow** | Lowercase roman in prose (*la función objetivo de rectified flow*); avoid mixing *flujo rectificado*. |
| `probability-flow ODE` | **ecuación diferencial ordinaria de flujo de probabilidad** / **ODE de flujo de probabilidad** | Expand on first mention; use feminine *la ODE de flujo de probabilidad* where English abbreviates `ODE`. |
| `score matching` / `denoising score matching` | **score matching** / **denoising score matching** | Masculine loans in roman type (*el denoising score matching*, *el score matching explícito*). |
| `classifier-free guidance (CFG)` | **guiado sin clasificador** | Acronym `CFG`; keep *guiado* (not *guía* or *orientación*). |
| `KV cache` / `prefix caching` | **la caché KV** / **almacenamiento en caché de prefijos** | Feminine adapted noun (*las cachés KV*; short table/heading form *caché de prefijos*; never *el caché*). |
| `rotary position embedding (RoPE)` | **embedding posicional rotatorio** (`RoPE`) | Gloss `(rotary position embedding, RoPE)` at first mention, then `RoPE`. |
| `mixture of experts (MoE)` | **mezcla de expertos** (`MoE`) | *capa dispersa de mezcla de expertos*, *una capa MoE* (never *mixtura de expertos*). |
| `grouped-query attention (GQA)` | **atención de consultas agrupadas** (`GQA`) | Gloss `(grouped-query attention, GQA)` at first mention, then `GQA`. |
| `FlashAttention` | **FlashAttention** (`FlashAttention-2`, `FlashAttention-3`) | Closed CamelCase proper name (never spaced *Flash Attention*). |
| `prefill` vs. `decode` (serving phases) | **el prefill** vs. **la decodificación** | Masculine loan *el prefill* (`chunked prefill` → *prefill por fragmentos*); *la decodificación* (never *descodificación*). |
| `goodput` | **el goodput** | Masculine loan for throughput meeting latency SLOs (*el goodput bajo un SLO*). |
| `TTFT` / `TPOT` / `ITL` | **tiempo hasta el primer token** (`TTFT`) / **tiempo por token de salida** (`TPOT`) / **latencia entre tokens** (`ITL`) | Keep English acronyms `TTFT`, `TPOT`, `ITL` invariant. |
| `continuous batching` | **procesamiento por lotes continuo** | Fixed word order (avoid *procesamiento continuo por lotes* or raw loan). |
| `speculative decoding` | **decodificación especulativa** | Draft model = *modelo borrador*; target model = *modelo objetivo*. |
| `selective state space model` | **modelo selectivo de espacio de estados** | Plural *modelos selectivos de espacio de estados* (`SSM`). |
| `activation checkpointing` | **guardado selectivo de activaciones** | Gloss `(activation checkpointing)` once per file in body prose. |
| `evidence lower bound (ELBO)` | **cota inferior de la evidencia** (`la ELBO`) | Feminine acronym *la ELBO* agreeing with *cota*. |
| `perplexity` | **la perplejidad** | Keep unit explicit when comparing tokenizers (*perplejidad por token* vs. *bits por byte*). |
| `surprisal` / `self-information` | **la sorpresa** / **la autoinformación** | Use *sorpresa* for `surprisal`; use *autoinformación* when English explicitly introduces `self-information`. |

## 13. Sources and verification history

- **Repository architecture and checkers**: `TRANSLATING.md`, `DESIGN.md` §10,
  `tools/l10n/protect.py`, `tools/l10n/glossary.py`, `tools/l10n/tfile.py`,
  `languages.yml`, `es/strings.yml`, `es/decisions.md` (912 folded lexicon
  entries), `glossary/terms/es.jsonl` (1,216 concepts, 0 unresolved),
  `glossary/notes/es-fr-pt.md` (localized Google for Developers ML glossary and
  paired Stanford CS229/CS230 teaching notes), `evals/es-conv-layer/`, Quarto's
  `_language-es.yml` (*Figura*, *Tabla*, *Sección*, *Capítulo*, *Ecuación*), and
  sibling guides `uk/style.md`, `fr/style.md`, `de/style.md` and `ja/style.md`.
- **Orthographic and typographic authorities**: RAE/ASALE *Ortografía de la
  lengua española* (2010) and *Diccionario panhispánico de dudas* (2nd ed.),
  including [RAE/ASALE, *porcentajes*](https://www.rae.es/dpd/porcentajes) and
  the [RAE/ASALE entry for *y*](https://www.rae.es/dpd/y), together with ISO
  80000-1 thousands-grouping rules and the pinned Quarto/XeLaTeX Spanish PDF
  build verified on 2026-11-30.
- **Full-corpus audits (2026-12-03 & 2026-12-09)**:
  - On 2026-12-03 (`en-2026.11.27`), a whole-book sweep unified coordinated
    eponym hyphens (*Kneser-Ney*, *Newton-Schulz*), fixed a wrapped list numeral
    in `actor-critic.md`, removed English em dashes from `es/strings.yml`, and
    documented Spanish noun-before-size math token reorders in `es/notes/`.
  - On 2026-12-09 (`en-2026.12.02`, `235` in-scope files / `35,936` translatable
    blocks), a comprehensive automated corpus audit verified 100% Unicode NFC
    compliance, 100% opening `¿`/`¡` balance, zero *tú*/*vosotros* drift, and
    consistent 2025–2026 terminology, while locking canonical recurring headings
    and `.kicker` labels (§8.1), restructuring the chapter-level conventions
    into thematic tables (§14), and adding the Carbon editorial QA checklist
    (§15) to catch newly introduced `FLOPs` plurals, `slide_title` `%` spacing,
    duplicate glosses, and wrapped cross-references in lists/exercises.

## 14. Pedagogical, experimental and structural conventions

### 14.1 Book navigation, multi-framework tabs, notation and language-dependent examples

| Context | Normative convention & required Spanish phrasing |
|---|---|
| Spanish UI menu instructions | Reproduce the exact localized label visible to the reader in `es/strings.yml`, preserving its capitalization and source emphasis. |
| Parallel multi-framework `tab_note` blocks | Repeat identical Spanish wording for shared conditions across framework tabs, varying only the verb or API call that reflects each framework's actual behavior. |
| Notation lists (`chapter_notation`) | Preserve the definite vs. indefinite article value of the English entry for every symbol, even when one line groups several: indefinite for generic objects («un escalar»), definite for unique sets or constants («el conjunto de los números reales»). |
| Task-classification exercises | Use the *usted* imperative for the exercise prompt (*Asigne cada una de las siguientes tareas…*) and the **infinitive** to name each listed task (*1. Trazar un cuadro delimitador…*), separating the instruction to the reader from the activity being classified. |
| Examples depending on quoted word properties | Preserve the linguistic property the example measures (word count, sentiment, ambiguity). In the review-length comparison, «¡Qué porquería!» preserves both negative sentiment and the exact two-word count. |
| Inclusive chapter ranges vs. pairs | Write «del :numref:`chap_preliminaries` al :numref:`chap_computation`» for inclusive numbered chapter intervals (whether English writes `--` or *through*). For two individual chapters, repeat the article: «el :numref:`chap_a` y el :numref:`chap_b`». |
| Grouped multi-chapter index entries | Preserve the exact order of titles and cross-references so each topic maps unambiguously to its corresponding chapter. |

### 14.2 Slide deck continuity, parallel slides and controlled comparisons

| Context | Normative convention & required Spanish phrasing |
|---|---|
| Multi-framework slides with shared title | Repeat the full Spanish slide title across framework tabs; if the English title alters the behavior described for one framework, reflect that exact difference in Spanish. |
| Continuation slides (`(cont.)`) | Keep the exact Spanish translation of the repeated title stem and append «(cont.)». If the English continuation abbreviates the preceding title, apply the same abbreviation in Spanish. |
| Result and answer companion slides | When a slide presents the output or answers of an earlier slide and repeats its topic, keep the Spanish title verbatim and append «(resultado)» or «(respuestas)». |
| Concept-check title acronym expansion | Expand a statistical acronym in a review slide title when expansion clarifies what is being compared, and repeat the exact same expansion in the companion «(respuestas)» slide title. |
| Closing summary slides | Translate `Summary: X` as «Resumen: x» (lowercase after the colon except proper nouns and acronyms; reuse the Spanish page title verbatim when X repeats it). Translate `Summary & Key Takeaways` as «Resumen e ideas clave» (preserving any `: tema` suffix). |
| Paired analysis across models or datasets | Keep identical title structure across paired slides, swapping only the model or dataset name; if the English also changes metric, criterion or protocol, express that change explicitly. |
| Controlled parameter/compute comparisons | Name the equalized quantity and preserve the degree of equality: use «de igual número de parámetros» for exact parameter parity and «con un número similar de parámetros» for approximate matching. In `MoE`, distinguish equal *parámetros activos* from equal *operaciones de punto flotante por token*. |
| Algebraic vs. numerical recurrence equivalence | Preserve the scope of equivalence claims: write «equivalencia numérica» when comparing outputs within floating-point tolerance and «equivalencia» for an exact algebraic identity. |

### 14.3 Experimental protocols, datasets, metrics and systems profiling

| Context | Normative convention & required Spanish phrasing |
|---|---|
| Repurposed official dataset splits | Distinguish a split's published name in the dataset from its role in the experiment; translate *used for validation* as «usada para validación». |
| Dataset evaluation vs. image properties | Translate *on Fashion-MNIST* as «en Fashion-MNIST» when naming the evaluation benchmark, and «con imágenes de Fashion-MNIST» when describing properties or transformations of the images themselves. |
| Random label-corruption experiments | Express the corruption percentage relative to the subset of labels selected for reassignment, noting when random draw permits the original class so the fraction actually changing class is lower. |
| Normalized confusion matrices and rates | Identify the denominator group from the axis labels; preserve «por filas» vs. «por columnas» matching the orientation of the specific figure. |
| Abbreviated statistical titles | Name the exact quantity computed in the formula, code or plot (e.g. for a mean of squares, verify whether values are centered before squaring). |
| Channel-axis ordering (`channels-first` / `last`) | Express «al principio» and «al final» relative to the spatial axes, noting that in a minibatch tensor the batch axis may still precede the channel axis. |
| Iterated multi-step prediction titles | Preserve temporal reference distinctions: «Más allá del paso 604» marks an absolute series index, whereas «a $k$ pasos» expresses forecast horizon from the start position. |
| Associative-memory recall sweeps | Distinguish the swept independent variable (number of key-value pairs, value reassignment, delay/lag) from the measured outcome (*exactitud*, *error*, *capacidad*). |
| Memory-consumption comparisons | State both what is measured and the baseline: «La mitad de memoria para los pesos en inferencia» and «ahorro de memoria por paso» describe distinct measurements. |
| Distributed training & throughput scaling | Keep explicit whether a bottleneck is per GPU («por GPU») or system-wide («para el conjunto del sistema»), and retain both the measured operation and GPU count in throughput comparisons. |
| Performance thresholds & roofline transitions | Name the swept variable: roofline transition points are expressed in *intensidad aritmética*, while launch-vs.-compute sweep thresholds are expressed in *tamaño de matriz*. |
| Step-time and overlap breakdowns | Specify whether percentages use total elapsed step time («tiempo transcurrido del paso») or device active time («tiempo de actividad del dispositivo»). For overlapped phases, distinguish total duration from exposed (*no solapado / expuesto*) time. |
| Captured CUDA/execution graphs | Keep separate the count of recorded operations/nodes and the count of host launches per replay («llamadas desde el anfitrión por reejecución»), and state explicitly which sequence is replayed when comparing against command buffers. |

### 14.4 Probabilistic, information-theoretic, attention, generative and RL conventions

| Context | Normative convention & required Spanish phrasing |
|---|---|
| Noise-imposed floors and bounds | Name the specific quantity hitting the noise floor: distinguish *la pérdida esperada*, *el error de prueba esperado* and *el error estándar de un parámetro* («ese mínimo» suffices within the same passage once unambiguous). |
| Cross-tokenizer language-model comparisons | Keep units explicit whenever present in English: «por token» identifies per-token perplexity, whereas «por byte» identifies the tokenizer-invariant comparison base in bits or nats. |
| Attention heatmaps and figures | Identify the visualized quantity: write «mapa de calor de los pesos de atención» for normalized post-softmax weights, and name «puntuaciones» when displaying pre-softmax scores. |
| Context-extension benchmarks | Distinguish supported length (*longitud admitida*), evaluated length (*longitud evaluada*) and distance to relevant evidence (*distancia a la información relevante*). Do not claim long-range retrieval when a slide or plot measures perplexity alone. |
| Behavior vs. target policies in RL figures | Attribute each curve or rate to either the data-generating policy or the evaluated policy, preserving the contrast between exploratory training rollouts and greedy evaluation («evaluación voraz»). |
| Policy-gradient estimator variance comparisons | State whether variance is measured at a fixed probe policy («con una política fija») or online during training. When update norms are matched, distinguish actual update length («longitud del paso») from configured step-size parameter («tamaño de paso configurado»). |
| Bootstrapping on time-truncated RL episodes | State explicitly whether bootstrapping correction applies to time-limit truncation («truncamiento por límite de tiempo») and whether the termination mask zeroes continuation value strictly on true terminal transitions. |

## 15. Carbon editorial review & QA checklist

Before finalizing any Spanish translation unit or chapter-level editorial pass,
verify all 10 checks below (`0` errors and `0` avoidable lints):

1. **Unicode NFC & protected tokens**: File is 100% precomposed Unicode NFC
   (`nfc: error`); every `$…$`, `$$…$$`, inline code span, `:numref:`, `:eqref:`,
   `:cite:`, `:citet:`, `:exref:`, `:exlabel:`, `§{…}`, URL and `{.kicker}` /
   `{.slide}` attribute matches the English multiset byte for byte; no closing
   `$` touches a digit.
2. **Inverted `¿` / `¡` & Spanish quotes**: Every question and exclamation in
   prose, headings, captions, exercises, `slide_text` and `title="…"` has its
   opening `¿` or `¡` at the exact clause boundary; prose quotes use `«…»` (no
   straight `"…"` outside attributes/code).
3. **Numbers, spaces & `%`**: Decimal point everywhere (`0.5`, `92.3 %`);
   4-digit integers ungrouped (`1000`, `2048`); 5+-digit integers space-grouped
   (`10 000`); ordinary space before `%` **including inside `title="…"`**;
   `billion` → *mil millones*; zero digit drift (`50,257` → `50 257`).
4. **Invariable acronyms (`FLOP`, `GPU`, `MLP`)**: Zero plural `-s` or `'s` on
   acronyms in Spanish prose, slides, captions, tables or exercises (`los FLOP`,
   `4.5 GFLOP`, `las GPU`, never `FLOPs`, `GFLOPs`, `GPUs`).
5. **Register separation**: Shared 1st-person plural without redundant *nosotros*
   in body prose; formal *usted* imperative in exercises (zero *tú*, zero
   *vosotros*); **zero *nosotros* / *nuestro* / *supongamos* / *usted* / *tú***
   on `slide_title`, `slide_text`, `kicker` and `caption`.
6. **English gloss hygiene (`[ruled 2026-12-01]`)**: Bare lowercase `(english
   term)` at most **once per file** on 1st body-prose mention of non-obvious
   translated terms; **zero** `(en inglés, …)` labels; **zero** added English
   glosses in `heading`, `caption`, `slide_title`, `slide_text`, `kicker`,
   `table_row`, `exercise`, or exercise `tab_note` blocks; **zero** duplicate
   intra-file glosses.
7. **Cross-reference grammar & line wraps**: Mandatory gendered article (*la*
   for `sec_`/`fig_`/`tab_`/`:eqref:`, *el*/*del*/*al* for numbered `chap_`) in
   running prose; zero duplicate nouns (*la sección :numref:*); parentheses or
   *de la* after descriptive nouns (`la identidad (:eqref:…)`); **zero** wrapped
   lines in `list_item` or `exercise` starting with `(:numref:…).` / `:eqref:….`.
8. **Canonical headings, slide titles & kickers**: 100% alignment with §8.1
   (`Resumen`, `Ejercicios`, `Lecturas complementarias`, `Implementación desde
   cero`, `Implementación concisa`, `Resumen e ideas clave`, `[Verificación
   empírica]{.kicker}`, `[Diseño del experimento]{.kicker}`, etc.).
9. **Modern 2025–2026 & core lexicon consistency**: 100% alignment with §12.1
   (*la caché KV*, *guiado sin clasificador*, *atención de consultas agrupadas*,
   *mezcla de expertos*, *procesamiento por lotes continuo*, *decodificación
   especulativa*, *modelo selectivo de espacio de estados*, *cota inferior de la
   evidencia / la ELBO*, *exactitud* vs. *precisión* vs. *exhaustividad*).
10. **Hyphens in coordinated pairs & prefixes**: Closed prefixes
    (*preentrenamiento*, *postentrenamiento*, *autoatención*, *minilote*,
    *multicapa*) and hyphens—never en dashes—in coordinated pairs and multi-author
    eponyms (*codificador-decodificador*, *Cauchy-Schwarz*, *Kneser-Ney*,
    *Newton-Schulz*).
