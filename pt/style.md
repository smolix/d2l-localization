# Style guide: Brazilian Portuguese (pt, locale pt-BR)

Reviewed 2026-12-03 following native-speaker block-by-block evaluation of
`evals/pt-conv-layer/` (`136 / 136` blocks across nine models; §14) and
Brazilian university curriculum verification (§13). Translators read this with
every unit (TRANSLATING.md §7–§8). Each rule has one reason and one example
(English → Portuguese, or ✗ wrong / ✓ right). Examples marked with model names
(*carbon*, *neon*, *sol*, *astra*, *sonnet*, *opus*, *fable*, *terra*,
*hydrogen*) come from the native-speaker picks in `evals/pt-conv-layer/`.

Order of authority: `pt/decisions.md`, then this guide, then
`glossary/terms/pt-BR.jsonl`. The glossary says *what* a term is; this guide
says *how to choose, case, combine and inflect*.

## 1. Variety and register

### 1.1 Brazilian, not European, Portuguese

**Decision: the written standard of Brazil (Acordo Ortográfico de 1990 as
applied in Brazil, VOLP of the Academia Brasileira de Letras), in spelling,
vocabulary and syntax.** Reason: the locale is pt-BR and the readers are
Brazilian students and engineers; European forms read as foreign and several
are different technical terms.

| Point | Write (pt-BR) | Not (pt-PT) |
|---|---|---|
| The two head nouns of the book | aprendizado (de máquina, profundo, por reforço), treinamento | aprendizagem (automática, profunda), treino |
| Linear algebra | autovalor, autovetor, posto (rank), fatoração | valor próprio, vetor próprio, característica, fatorização |
| Other terms | ponto flutuante, verossimilhança, decodificador, acurácia, revocação, interseção, sequência (also for $(x_n)$), condição de contorno | vírgula flutuante, verosimilhança, descodificador, exatidão, abrangência, intersecção, sucessão, condição de fronteira |
| Spelling: ô/ê before m, n | neurônio, polinômio, binômio, fenômeno, econômico, epistêmica, gênero | neurónio, polinómio, fenómeno, económico |
| Spelling: kept consonants | detectar, detecção, aspecto, perspectiva, recepção, caractere (a character), fato, contato, seção, registrar, controle, equipe | detetar, deteção, aspeto, perspetiva, receção, carácter, facto, contacto, secção, registar, controlo, equipa |
| Numbers | dezesseis, dezessete, dezenove; bilhão, trilhão ($10^9$, $10^{12}$) | dezasseis, dezassete, dezanove; mil milhões, bilião |
| Computing words | arquivo, tela, usuário, baixar, salvar, acessar, senha, aplicativo, banco de dados, gerenciar, pixel/pixels, mouse | ficheiro, ecrã, utilizador, descarregar, guardar, aceder, palavra-passe, aplicação, base de dados, gerir, píxel/píxeis, rato |
| Progressive | estar + gerund: o modelo está convergindo | estar a + infinitive: está a convergir |
| Object pronouns | before the verb inside a sentence (o que nos permite, a perda se anula); never first in a sentence (✓ Observa-se que … ✗ Se observa que …); no mesoclisis (✗ calcular-se-á → será calculado) | enclisis by default (permite-nos, anula-se) |
| Possessives | no article by default: nosso modelo, sua entrada (article allowed after *tanto* or *como*: tanto o nosso tensor quanto …, como o nosso mapa) | o nosso modelo, a sua entrada (as default) |
| Contractions | em um, em uma, de um | num, numa, dum |
| Address | você | tu, vós, o leitor (third person) |

✓ *terra*: "testamos nosso detector de bordas projetado manualmente" ;
✓ *terra*: "seguindo uma curva em sino" ✗ *sonnet*: "numa curva em sino".

### 1.2 Authorial *nós*, the reader as *você*

**Decision: first person plural with the pronoun left out; the reader is
*você*; never *tu*, *a gente*, or the impersonal third person as a habit.**
Reason: this is the register of Brazilian university textbooks and of the
Brazilian editions of technical books, and the verb ending already says "we"
(TRANSLATING.md §8).

| English | Portuguese | Example |
|---|---|---|
| we + action in the text | verb in *-mos*, present tense, no *nós* | "We minimize the loss with SGD." → Minimizamos a perda com o SGD. ✗ Nós minimizamos … (every sentence) |
| "let us", "let's" | *Vamos* + infinitive, or first-person plural hortative / *Considere* | "Leaving channels aside … let $\mathbf{X}$ be …" → ✓ *astra*: Deixemos os canais de lado por enquanto. Suponha que a entrada $\mathbf{X}$ seja … |
| "we will see", "we will use" | present, or *vamos* + infinitive; the simple future (veremos, abordaremos) only for a forward reference | "Now we see what the formula computes." → ✓ *sonnet*: Agora vamos ver o que essa fórmula de fato calcula. "We address … next in …" → ✓ *hydrogen*: Abordaremos … em seguida na … |
| "you" = the reader (advice, a question, exercises) | *você*, *seu/sua*; imperative in the third person: Considere, Observe, Suponha | "Suppose you want to estimate the price of a house." → Suponha que você queira estimar o preço de uma casa. |
| "you can", "one can" = anyone | *podemos*, *é possível*, or the *se* passive | "You can verify this numerically." → Isso pode ser verificado numericamente. / Podemos verificar isso numericamente. |
| "our model", "our dataset" | *nosso/nossa* without article, or the plain article | "Just like our MLP weights" → ✓ *sol*: Como fizemos com os pesos do MLP |
| "we" = people, the field | nós, seres humanos; a área; os pesquisadores | "We humans attend selectively." → Nós, seres humanos, prestamos atenção de forma seletiva. |

**Sentence shape** (each point is checkable):

- **Verbs, not noun chains.** No sentence whose only verb is *realizar*,
  *efetuar*, *ocorrer* or *dar-se*. ✗ O cálculo do gradiente é realizado por
  meio da aplicação da regra da cadeia. ✓ Calculamos o gradiente com a regra
  da cadeia.
- **Active voice with *-mos*.** Passive only where the agent does not matter
  (O modelo foi pré-treinado no ImageNet); then prefer the *se* passive to
  *ser* + participle when it is shorter (calcula-se, obtém-se).
- **No *gerundismo*.** ✗ vamos estar calculando ✓ vamos calcular / calculamos.
  A plain gerund is fine in clauses ("Using the chain rule, …" → Usando a regra
  da cadeia, …) and is preferred for procedural `-ing` headings and slide
  titles (§7).
- **Split long participial and contrastive chains into finite sentences.**
  Break English *"Whereas X, Y while Z-ing"* and trailing *", which we examine
  in …"* into two crisp finite sentences (TRANSLATING.md §3 allows splitting
  inside a block). ✓ *sol*: "Quando queremos preservar as dimensões espaciais,
  acrescentamos uma borda de zeros ao redor da entrada. Esse *preenchimento* é
  examinado junto com stride e dilatação na :numref:`sec_padding`." ✗ single
  45-word sentence chaining *Enquanto …*, *além de lidar …* and *o que
  examinaremos …*.
- **No more than three *de* in a row.** ✗ a forma da saída da primeira camada
  da rede ✓ a forma que a primeira camada da rede produz.
- ***este* / *esse*.** *Este, esta, isto* for what is here or comes next
  (nesta seção, neste livro, a seguinte equação … esta); *esse, essa, isso* for
  what was just said. ✓ *sol*: "Essa é a *correlação cruzada bidimensional* de
  …" ✗ *opus*: "Esta é a *correlação cruzada bidimensional* …".
- **"where" after a formula is *em que*, never *onde*.** *Onde* is for places
  (including spatial positions in an image: *onde a intensidade muda*).
  ✓ *opus*, *carbon*: "…, em que $\mathbf{Y}$ é a correlação cruzada de
  $\mathbf{X}$ com $\mathbf{K}$" ✗ onde $\mathbf{Y}$ é ….
- ***em vez de*** for "instead of" (✗ ao invés de, which means "contrary to").
  For means, write *por*, *com*, *por meio de*, or concise ***via*** before an
  algorithm, operator or routine (✓ *carbon*: "via `corr2d(X, K)`",
  "automaticamente via descida de gradiente"; ✓ *sonnet*: "reduz com `sum`",
  not `reduz via sum`). Never *através de* for means (*através de* is spatial:
  *através das camadas intermediárias*).
- **Avoid sentence-initial *-mente* sentence adverbs calqued from English.**
  "Clearly `[1, -1]` responds …" → ✓ *fable*: "Fica claro que `[1, -1]`
  responde …" ✗ *carbon*: "Claramente, `[1, -1]` responde …".
- **No anglicisms beyond the loan list in §3.** In particular never dataset,
  feature, layer, loss, learning rate, batch, performance, default, input,
  output, shape, array-calque *arranjo* as Portuguese words: write conjunto de
  dados, característica, camada, perda, taxa de aprendizado, lote, desempenho,
  padrão, entrada, saída, forma, array.

## 2. Punctuation and typography

| Item | Rule | Example |
|---|---|---|
| Quotation marks | “…” (U+201C, U+201D); inside them ‘…’. Never «…» (European) and no straight `"…"` in prose. | 'call cross-correlation "convolution"' → ✓ *opus*: chamamos a correlação cruzada de “convolução” ✗ *fable*: `"convolução"` |
| Quotes in attributes | A slide `title="…"` is delimited by ASCII `"`; inside it use “…” only. | `title="O Que Significa “Profundo”?"` |
| Dash | The English em dash `—` becomes a comma, a colon or parentheses; where a dash is really needed, an em dash with a space on each side (` — `), at most once per paragraph. Never an unspaced `—`, never a hyphen with spaces. | ✓ *opus*: que multiplica a imagem achatada — o análogo 2D exato do painel (c) |
| Paired terms (`-` vs `–`) | Hyphen `-` in lexicalized compounds (codificador-decodificador, ator-crítico, caixa-âncora); keep the en dash `–` (or hyphen) when contrasting two poles or spaces, matching English. | ✓ *neon*: par entrada–saída ; ✓ *carbon*: **Forma matriz–vetor:** |
| Comma | Never between subject and verb; after a fronted adverbial of three words or more; before *mas*, *porém*, *pois*, *portanto*; none before *e* in a list. A comma before *e* is allowed between two clauses with different subjects. | "Adam, RMSProp, and SGD" → Adam, RMSProp e SGD ; Nesta seção, implementamos … |
| Colon | **Lower case after a colon everywhere**, both in running text and after a bold lead-in (`**Rótulo:** texto …`) on slides and numbered lists **[ruled 2026-12-03]**. | ✓ *opus*: `- **Mesma classe aprendida:** os frameworks calculam …` ; ✓ *astra*: `- **Campo receptivo teórico ($r = 2L+1$):** caixa delimitadora …` ✗ `:** Caixa …` |
| Semicolon | Allowed between two main clauses; do not copy every English semicolon — splitting into two sentences is usually cleaner in prose. | |
| Abbreviations | In body text write them out: por exemplo, isto é, ou seja. "e.g." → por exemplo; "i.e." → isto é; "vs." → contra / versus (prose) or vs. (slides, kickers, tables); "cf." → cf.; "etc." → etc., after a comma and without *e*; "et al." stays. *p. ex.* and *aprox.* only inside parentheses, captions, slides and tables. | ✓ *fable*: bordas ortogonais a $\mathbf{v}$, isto é, bordas na direção … ; ✓ *neon* (prose): 27 pesos contra 49 ; ✓ *carbon* (kicker): `[Correlação Cruzada vs. Convolução Matemática]{.kicker}` |
| Spaces | Type ordinary spaces in `10 000`, `24 GiB`; the build makes them no-break (§10). Do not type no-break or narrow spaces or soft hyphens (TRANSLATING.md §8). No space before `%`, `:`, `;`, `?`, `!`. | ✓ `45%` ✗ `45 %` |
| Apostrophe | Portuguese has no possessive apostrophe and no plural apostrophe. | ✗ a taxa de aprendizado do Adam's ✓ a taxa de aprendizado do Adam ; ✗ GPU's ✓ GPUs |
| Emphasis | Keep `*…*` and `**…**` on the corresponding word(s); add none. Loan words are **not** set in italics (§3.3). | "an *edge map*" → um *mapa de bordas* |
| Headline case | **Title Case** in `heading`, `slide_title` and `kicker` **[ruled 2026-12-03]**: capitalize content words (nouns, verbs, adjectives, adverbs, pronouns, *Não*, *Mais*, *Por Que*, *Sem* when heading a modifier phrase); keep articles (*o, a, os, as, um, uma*), unstressed prepositions (*de, da, do, em, na, no, para, por, com, a*), coordinating conjunctions (*e, ou*), *como* and *vs.* lower case unless first. **Sentence case** in `caption`, `table_row`, bold bullet labels (`**Campos receptivos empilhados:**`), and exercise titles (`**Campo receptivo efetivo.**`). | `# Convoluções para Imagens` ; `### Campos Receptivos Efetivos` ; `[Por Que a Perda Inicial É 12 e Converge para [1, -1]]{.kicker}` ✗ `# Convoluções para imagens` |
| Capitals | Lower case for languages, months, days and fields in prose (inglês, novembro, aprendizado profundo, teorema central do limite). Capital for the numbered word the build prints (Seção 7.2); lower case in prose (nesta seção, neste capítulo). | |

### 2.1 References: article, contraction and crase

The build prints the noun before the number: **Seção 7.2, Figura 7.2.1, Tabela
3.1, Equação (7.2.1)** are feminine, **Capítulo 7** is masculine. The label
tells which one will be printed, so the translator writes the article and the
contraction that Portuguese requires **[confirmed 2026-12-03]**. Reason: *em
Seção 7.2* and *de Figura 3* are not grammatical Portuguese once Quarto expands
the cross-reference (`tools/i18n.py`); ABNT academic prose writes *na Seção 2*,
*da Figura 3*, *no Capítulo 7*. *(Note: `compare.html` displays raw badges like
`[→ sec_x]`, so older test outputs without articles must not be copied.)*

| Token in the source | Printed | Gender | Write |
|---|---|---|---|
| ``:numref:`sec_…` ``, ``:numref:`subsec_…` `` | Seção 7.2 | f. | a, na, da, à, pela :numref:`sec_x` |
| ``:numref:`fig_…` ``, ``:numref:`img_…` ``, a label with no prefix | Figura 7.2.1 | f. | a, na, da, à, pela :numref:`fig_x` |
| ``:numref:`tab_…` ``, ``:numref:`table_…` `` | Tabela 3.1 | f. | a, na, da, à, pela :numref:`tab_x` |
| ``:eqref:`eq_…` `` | Equação (7.2.1) | f. | a, na, da, à, pela :eqref:`eq_x` |
| ``:numref:`chap_…` `` | Capítulo 7 | m. | o, no, do, ao, pelo :numref:`chap_x` |
| `§{sec_…}` (slides) | §7.2 | f. (*seção*) | feminine article in prose: a, na, da §{sec_x} ; bare in parentheses: `(§{sec_x})` **[ruled 2026-12-03]** |
| ``:citet:`…` `` | Luo et al. (2016) | — | no article; plural verb for "et al." names |

| English | Portuguese |
|---|---|
| "In :numref:`sec_why-conv`, we derived …" | ✓ Na :numref:`sec_why-conv`, deduzimos … ✗ Em :numref:`sec_why-conv`, deduzimos … (prints "Em Seção 7.1") |
| "In :numref:`fig_correlation`, the shaded output …" | ✓ *sol*: Na :numref:`fig_correlation`, a saída sombreada … |
| ":numref:`fig_conv_im2col` carries it out on the example of :numref:`fig_correlation`." | ✓ *sol*: A :numref:`fig_conv_im2col` mostra a transformação no exemplo da :numref:`fig_correlation`. |
| "Just like our MLP weights in :numref:`chap_perceptrons`" | Como fizemos com os pesos do MLP no :numref:`chap_perceptrons` |
| "We implement :eqref:`eq_corr2d` directly" | Implementamos a :eqref:`eq_corr2d` diretamente |
| "we return to :numref:`sec_padding`" | voltamos à :numref:`sec_padding` (crase: *a* + *a Seção*) ; voltamos ao :numref:`chap_x` |
| "the core VGG design rule in §{sec_blocks}" (slide) | ✓ *carbon*: a regra central de projeto da VGG na §{sec_blocks} ; in heading parens: `Bancos de filtros (§{sec_channels})` |
| "in :numref:`sec_a` and :numref:`sec_b`" | na :numref:`sec_a` e na :numref:`sec_b` (repeat preposition and article; ✗ nas :numref:`sec_a` e :numref:`sec_b`, which prints "nas Seção …") |
| ":citet:`Luo.Li.Urtasun.ea.2016` showed that …" | ✓ *terra*: :citet:`Luo.Li.Urtasun.ea.2016` mostraram que … ; possession with *de*: o modelo de :citet:`…` |

- Do not write a noun of your own before a reference (✗ na Seção
  :numref:`sec_x` prints "na Seção Seção 7.2").
- One label breaks the pattern: `chap_classification_generalization` names a
  section page and prints "Seção", so it takes *na*, *da*. If the chapter
  outline in CONTEXT shows that a `chap_` label belongs to a section page,
  use the feminine and name the block in NOTES.
- A reference into a chapter that is not translated yet prints the same noun
  with an "(em inglês)" marker, so the same article applies.
- A citation `:cite:` stands at the end of the clause it supports, before the
  comma or full stop, as in English.

**Crase elsewhere.** *à* = preposition *a* + article *a*; it needs a feminine
noun with an article. Write it in equivariância à translação, em relação à
entrada, igual à soma, devido à curvatura, à medida que, projetado à mão. Never
before a masculine noun, a verb, a bare symbol or code, or between repeated
words: em relação a $x$, igual a `Y`, proporcional a $\sqrt{L}$, de $-\Delta$ a
$\Delta$, a partir de, elemento a elemento, de ponta a ponta, passo a passo.
With the noun, the crase returns: proporcional à variância $\sigma^2$.

### 2.2 Math and code in a sentence

- **A bare symbol or code name takes no article and no contraction**: de
  $\mathbf{X}$, em `corr2d`, com $\mathbf{K}$ (✗ do $\mathbf{X}$, ✗ na
  `corr2d`). Give it its noun where gender or number must show: o kernel
  $\mathbf{K}$, a matriz $\mathbf{W}$, a função `corr2d`. Agreement follows
  that noun: $\mathbf{W}$ armazenada (a matriz).
- **A size follows its noun, without *de***: "a $2 \times 2$ kernel" → um
  kernel $2 \times 2$; "a $3 \times 3$ input" → uma entrada $3 \times 3$;
  "a width-$k$ window" → uma janela de largura $k$; "stride-1 layers" →
  camadas com stride 1 (or de stride 1).
- **Never abut a post-nominal size directly against a bare math symbol or code
  identifier** **[ruled 2026-12-03]**. English "the $4 \times 16$ matrix
  $\mathbf{W}$" and "the $6 \times 8$ test image `X`" put size and name on
  opposite sides of the noun; piling both bare after the noun in Portuguese
  reads awkwardly (`✗ a matriz $4 \times 16$ $\mathbf{W}$`, `✗ a imagem de
  teste $6 \times 8$ \`X\``):
  - **Noun + code variable + size:** parenthesize the appositive code name
    after the size — ✓ *astra*: `Construímos a imagem de teste $6 \times 8$
    (\`X\`)` (`#62`), `o tensor de entrada $3 \times 3$ (\`X\`)` (`#14`, `#19`)
    — or put the code name first (`o tensor \`X\` de $3 \times 3$`; math and
    code are distinct token classes, so no `NOTES` entry is needed).
  - **Noun + two math spans:** either set the symbol off with *de dimensões*
    and commas (`✓ *sonnet*: Dados uma matriz de entrada de dimensões
    $n_\textrm{h} \times n_\textrm{w}$, $\mathbf{X}$,`, `#39`) or place the
    symbol right after the noun (`✓ *opus*: Construa a matriz $\mathbf{W}$ de
    $4 \times 16$`, `#138`) and record the block anchor in `NOTES` so the
    checker suppresses the `reordered` math warning.
- **Noun before symbol in compounds**: norma $\ell_2$, vetor de dimensão $d$,
  os $k$ maiores valores; fixed forms keep the hyphen: $n$-grama, top-$k$.
- **Protected math is copied as it is** **[confirmed 2026-12-03]**, even when
  it contains English: "the $i^{\textrm{th}}$ layer" → a $i^{\textrm{th}}$
  camada; `$n_\textrm{h} \times n_\textrm{w}$` stays unchanged. Do not add
  *-ésima* and do not report it in NOTES.
- **A closing `$` must not be followed by a digit** (the checker rejects it):
  keep a word or punctuation between a formula and a number.
- End the sentence before a display equation if the verb would otherwise
  follow it: "… is given by $$…$$ where $n$ is …" → … é dada por $$…$$ em que
  $n$ é ….

## 3. Terminology: Portuguese term or English loan

### 3.1 How to choose

**Use the Portuguese term wherever Brazilian university teaching has a settled
one. Keep the English word where Brazilian practice keeps it. Never coin a
paraphrase to avoid an English word, and never use an English word where a
Portuguese term is settled.** The glossary decides each case; for a term
without an entry, apply the rule, check a Brazilian textbook or course, and
record the choice in DECISIONS.

| Case | Rule | Examples |
|---|---|---|
| Settled Portuguese term | Use it. | camada (✗ layer), peso, viés, perda (✗ loss), característica (✗ feature, ✗ recurso), rótulo, lote, minilote, época, taxa de aprendizado, descida de gradiente (✗ gradiente descendente), retropropagação, sobreajuste (✗ overfitting), subajuste, regularização, ajuste fino, pré-treinamento, preenchimento (padding), camada oculta (✗ escondida), codificador, decodificador, atenção, autoatenção, parada antecipada, decaimento de pesos, conjunto de dados, acurácia, esperança, verossimilhança, política, recompensa, retorno, contrapartida (trade-off) |
| Brazilian practice keeps the English | English word, lower case, with gender (§3.3). | kernel (✗ núcleo), stride (✗ passo), pooling (✗ agrupamento), dropout, embedding (✗ incorporação), token, prompt (✗ instrução), momentum (✗ momento), softmax, logit, transformer, checkpoint, cache, pipeline, patch (✗ recorte, ✗ fragmento), framework, array (✗ arranjo), broadcasting, bootstrap, teacher forcing, score matching, flow matching, roofline, ground truth, underflow |
| Names of models, architectures, optimizers, libraries, datasets, metrics; acronyms; code | Leave in English; never translate a name in part. | ResNet, BERT, Adam, AdamW, PyTorch, ImageNet, BLEU, ReLU, SGD, MLP, LSTM, GPU; Q-learning (✗ aprendizado Q); on-policy, off-policy (✗ fora da política) |
| Name or loan + Portuguese noun | Portuguese noun first, then *de* or the bare modifier, as in the glossary. | camada de pooling, tamanho do kernel, matriz de patches, matriz de embeddings, função kernel, bloco transformer, codificação one-hot, roteamento top-k, cache KV, memória da GPU, otimizador Adam |

Reasons for the loans that have a near-homonym in Portuguese: *núcleo* is the
null space of a linear map, *passo* is a step (tamanho do passo, passo de
tempo), *agrupamento* is clustering, *recorte* is image cropping (recorte
aleatório), *arranjo* is combinatorics, and *momento* is a statistical moment
(primeiro e segundo momentos, in the Adam sections).

**Acronyms stay English** (GPU, CNN, RNN, LSTM, MLP, SGD, PCA, SVD, MSE, KL,
ELBO, PPO). Expand an acronym into Portuguese **only where the English source
expands it**; when the English text writes bare `MLP` or `CNN`, keep bare `MLP`
or `CNN` **[ruled 2026-12-03]** (✓ *sonnet*: "em uma CNN profunda" ✗ *carbon*:
"em uma rede neural convolucional (CNN) profunda" when the English wrote "in a
deep CNN"). Exception: differential equations take the Portuguese acronyms
**EDO, EDE, EDP** for ODE, SDE, PDE (§13). **Never coin a Portuguese acronym.**
Where an English slide abbreviates a phrase that has no acronym of its own,
write it out: "Theoretical RF" → ✓ *astra*, *carbon*: Campo receptivo teórico
✗ *opus*, *sonnet*: CR teórico.

### 3.2 Frequent head words

Portuguese terms by frequency in the English book
(`glossary/review/concept-frequency.tsv`), with gender and the forms that are
easy to get wrong:

o modelo · o treinamento · o gradiente · o rótulo · a média · a camada · a
matriz (as matrizes) · o token · o estado · a probabilidade · a variância · o
valor · o peso · a atenção · a política · o vetor · a GPU · a entropia · a
norma · o softmax · o kernel · a acurácia · o crítico · o viés (os vieses) · a
regressão · a sequência · a chave · a característica · o posto · o minilote ·
a previsão · o perceptron multicamadas (MLP) · a distribuição a posteriori · a
verossimilhança · o resíduo · a forma (shape) · a ação · o conjunto de dados ·
o tensor · a recompensa · o prompt · a otimização · o retorno · a amostragem ·
a precisão · o gerador · a descida de gradiente estocástica (o SGD) · a
derivada · a revocação · o aprendizado por reforço · o canal · a ativação · a
taxa de aprendizado · a época · a consulta (query) · o pixel · o pooling · a
matriz jacobiana · a convolução · a entropia cruzada · a distribuição a priori
· o codificador · a passagem direta, a passagem reversa · o embedding · a rede
neural recorrente · a esperança · a máscara · o logit · o desvio padrão · o
momentum · o stride · a rede neural convolucional (CNN) · o tamanho do passo ·
o tamanho do lote · o preenchimento · o transformer · a hessiana · o autovalor
· o dropout · a perplexidade · o corpus (os corpora) · o decaimento de pesos ·
o modelo de linguagem · o aquecimento (warmup) · a retropropagação · a rede
neural (✗ rede neuronal) · a função de perda · a função objetivo (✗ objetiva) ·
a contrapartida (trade-off) · o patch (os patches) · o array (os arrays).

Adjectives agree with the head noun, also inside a term: descida de gradiente
estocástica (✗ estocástico), camadas convolucionais, redes neurais profundas,
distribuição a posteriori gaussiana, matriz esparsa em banda (or matriz em
banda esparsa). *A priori* and *a posteriori* are invariable and take no accent
and no italics.

### 3.3 Loan nouns: gender, plural, typography

Loan nouns are written in lower case, **without italics** and without quotes
**[confirmed 2026-12-03]**, and behave as Portuguese nouns. Reason for no
italics: `*…*` marks a term being defined in this book, and a page of the
convolution chapter has *kernel* forty times.

**Gender:** an English loan is masculine, unless the Portuguese word it stands
for in the reader's mind is feminine. An acronym takes the gender of its
Portuguese head noun. **Plural:** add *-s* (never an apostrophe, never the
European *-eis*).

| Loan | Gender and plural | Note |
|---|---|---|
| kernel, stride, pooling, dropout, embedding, token, prompt, logit, patch, checkpoint, benchmark, framework, array, buffer, pipeline, cache, cluster, bootstrap, momentum, softmax, transformer, autoencoder, notebook, pixel, bit, byte, hardware, software, backbone, baseline | o; os kernels, strides, embeddings, tokens, prompts, logits, patches, checkpoints, frameworks, arrays, pixels | no plural for pooling, dropout, momentum; *o cache* (✗ a cache); *o baseline* |
| GPU, CPU, CNN, RNN, LSTM, GRU, GAN, DQN, ReLU, SVD, PCA, GEMM, EDO, EDE, EDP | a (unidade, rede, função, decomposição, análise, multiplicação, equação); as GPUs, as CNNs | ✓ *sonnet*: em uma CNN profunda ; ✓ *carbon*: Única GEMM densa |
| MLP, MSE | o (perceptron, erro); os MLPs | KL only with its noun: a divergência KL |
| SGD, Adam, AdamW, RMSProp, PPO, SAC and other optimizers and algorithms | o (o otimizador, o algoritmo) | House rule for uniformity across all optimizers: `o SGD`, `o Adam`, `o AdamW` (see §14 on native-speaker acceptability of both `o SGD` and `a SGD`) |
| Model and dataset names | with the article, masculine unless a *rede*: o BERT, o GPT-2, a ResNet-18, a VGG, o ImageNet, o Fashion-MNIST | ✓ *sonnet*: cobrir o Fashion-MNIST (`#128`) ✗ *carbon*: cobrir a Fashion-MNIST |
| Libraries and languages | o PyTorch, o JAX, o TensorFlow, o MXNet, o NumPy | no article after *em* for the language of an implementation: implementado em PyTorch, laços em Python |

A loan noun not listed here: choose by the rule and record it in DECISIONS
with its gender.

### 3.4 Prefixes and hyphens (Acordo Ortográfico de 1990)

| Case | Rule | Examples |
|---|---|---|
| Prefix + word | Closed; double *r* or *s* after a vowel. | autoatenção, autorregressivo, autossupervisionado, multirrótulo, multiescala, multicanal, hiperparâmetro, subamostragem, subjanela, sobreajuste, minilote, retropropagação, semidefinida, reamostragem, coocorrência, antissimétrica |
| Hyphen: same vowel, *h*, or *r* after *hiper-, inter-, super-, sub-* | Hyphen. | micro-ondas, anti-horário, inter-relação, sub-rede, super-resolução |
| *pré-, pós-, pró-* (stressed) | Always a hyphen. | pré-treinamento, pré-treinado, pós-treinamento, pós-processamento, pré-ativação |
| *não* + adjective or noun | No hyphen. | não linear, não linearidade, não supervisionado, não nulo ✗ não-linear |
| Two nouns of equal rank | Hyphen (or en dash `–` when contrasting two poles, §2). | codificador-decodificador, ator-crítico, viés-variância, rede-alvo, variável-alvo, caixa-âncora; par entrada–saída, forma matriz–vetor |
| Portuguese noun + English modifier | Open; the English keeps its own hyphen. | codificação one-hot, aprendizado few-shot, métodos off-policy, treinamento de ponta a ponta (end-to-end) |
| *log-* | Hyphen, as in the glossary. | log-verossimilhança, log-probabilidade |

### 3.5 Verbs

Portuguese verbs for actions; an English stem only where the Portuguese verb
in *-izar*/*-ar* is in the dictionaries. Never an English verb with a
Portuguese ending for ordinary actions (✗ printar, setar, startar, deletar,
performar, plotar, rodar for "run" in prose).

| English | Portuguese | Not |
|---|---|---|
| train, pretrain | treinar; pré-treinar (um modelo pré-treinado) | treinar previamente |
| fine-tune | fazer o ajuste fino de; ajustar (um modelo ajustado na tarefa) | fine-tunar, afinar |
| sample, draw | sortear / sorteio (discrete random draws: ✓ *sonnet*: "Sorteie cada elemento … sobre 500 sorteios", `#139`); amostrar $x$ de $p$ | samplear; amostrar for a single draw |
| overfit, underfit | o modelo sofre sobreajuste / subajuste; ajusta-se demais aos dados | overfitar |
| update, fit | atualizar; ajustar (um modelo aos dados) | fitar |
| pad, pool, clip, mask, crop | preencher (com zeros); aplicar pooling; limitar (a norma do gradiente); mascarar; recortar | padar, clipar |
| flatten, reshape, stack, slice | achatar; remodelar (`#28`), mudar a forma de (`#59`), or redimensionar when adding/reordering tensor axes (`#74`: "redimensione `X` e `Y` para tensores 4D"; use *reduzir a resolução* for image downsampling, `#137`); empilhar; extrair uma subjanela / fatiar (`#49`) | flatar, reformatar (`✗ carbon`) |
| cache, shuffle, map | armazenar em cache; embaralhar; mapear | cachear |
| tokenize, initialize, normalize, regularize, quantize, parallelize, optimize, encode, decode, backpropagate | tokenizar, inicializar, normalizar, regularizar, quantizar, paralelizar, otimizar, codificar, decodificar, retropropagar | |
| plot | traçar (a magnitude / o gráfico de), fazer o gráfico de (`✓ sonnet`: "trace a magnitude do gradiente", `#139`); exibir **[confirmed 2026-12-03]** | plotar (`✗ carbon`), printar |
| run, debug, deploy, log, download, return (a function) | executar; depurar; implantar; registrar; baixar; retornar | rodar, debugar, deployar, logar |
| derive (a formula) | deduzir; noun *dedução* (`5 / 5` verb picks in `#2`, `#3`, `#137`, `#139`, `#140`: ✓ *sonnet*, *fable*: "deduzimos … Deduza …") **[confirmed 2026-12-03]** | derivar, which is to differentiate (`✗ carbon`: "derivamos a camada convolucional no papel") |

### 3.6 The English term in parentheses

Add the English once per page (one numbered section of the book), at the first
occurrence of a key term in body text, as the bare English in parentheses,
`(…)`, lower case, no italics, outside the emphasis markers **[confirmed
2026-12-03]**. No label: write *sobreajuste* (overfitting), never *sobreajuste*
(em inglês, overfitting) or *sobreajuste* (do inglês overfitting). Check the
English page in CONTEXT: if an earlier unit of the page introduced the term, do
not repeat it.

- Gloss **only** Portuguese terms whose English differs substantially and that
  the reader meets in code and papers: *sobreajuste* (overfitting),
  *taxa de aprendizado* (learning rate), *ajuste fino* (fine-tuning). When the
  English itself already puts the Portuguese-translated term inside parentheses
  — e.g. `a border of zeros (*padding*)` — translate the term cleanly without
  tacking on etymology (`✓ sol`: `Esse *preenchimento*`, `#11`; `✗ fable`:
  `(*preenchimento*, do inglês padding)`; `✗ sonnet`: `(*preenchimento*, ou
  *padding*)`).
- Do not gloss loans (kernel, dropout, patch), cognates a reader recognises
  (regularização, gradiente, tensor, convolução), transparent compounds
  (`✗ opus`: `um *mapa de bordas* (edge map)`, `*correlação cruzada
  bidimensional* (two-dimensional cross-correlation)`, `*campo receptivo*
  (receptive field)`), or school vocabulary (derivada, probabilidade, média).
- With an acronym: *rede neural convolucional* (convolutional neural network,
  CNN) only where the English writes out the full name; afterwards write `CNN`.
- An English identifier that abbreviates English words translates its meaning
  concisely in quotes: `*im2col* (de “imagem para colunas”, embora aqui sejam
  linhas)` (`✓ sol`, `#80`).
- Never in headings, captions, slides, exercises or table cells.

## 4. Numbers and units

**Decision: the decimal point everywhere, the space as thousands separator
**[confirmed 2026-12-03]**.** Numerals are copied from the English (`0.03`,
`0.01`, `12.0`, `92.3%`), in prose as in math, code, code output and figures.
Reason: inline and display math are protected and keep the point, and outputs
and figure axes show it; a decimal comma in prose would put two conventions
into one sentence (✗ com $\eta = 0.03$ a perda cai abaixo de 0,01) and would
need a rule for every identifier (GPT-3.5, Python 3.12). With the point as
decimal sign, **a point must never group thousands** (✗ 10.000 imagens).

What the checker does (`tools/l10n/protect.py`): it compares the numerals of
each block with the English as strings of digits with `.` and `,`. So `0,01`
for `0.01` gives the warning "numbers not found: 0.01"; with
`check: {thousands: space}` (§10) the English `10,000` and the Portuguese
`10 000` or `1000` match; `10.000` and "10 mil" do not. A digit turned into a
word ("2×" → "duas vezes") also warns. Extra numerals in the translation and
numerals inside math or code are not compared.

| Item | Rule | Example |
|---|---|---|
| Decimal | As in the source, with a point. | "drops below 0.01" → ✓ *sol*: cai para menos de 0.01 |
| Thousands | A space from five digits on; none in four-digit numbers and years. Never `10,000` or `10.000`. | "10,000 images" → 10 000 imagens ; 2048 ; 60 000 |
| Number words | million → milhão (milhões), billion → bilhão (bilhões), trillion → trilhão; with *de* before a noun. Keep digits as digits (✗ 10 mil for 10,000). | "3 billion parameters" → 3 bilhões de parâmetros ✗ 3 mil milhões |
| Digits or words | As the English: a number spelled out in English is spelled out in Portuguese (with gender: duas camadas, um canal); digits with units, symbols and comparisons. | "two hidden layers" → duas camadas ocultas ; "within just nine steps" → em apenas nove passos ; 10 passos de gradiente |
| Percent | No space before `%`, as in the source. *por cento* only for a spelled-out number. | "45% fewer parameters" → ✓ *astra*: 45% menos parâmetros |
| Units | Symbols as in the source, with a space; time words written out become segundos, minutos, horas, dias. | 24 GiB, 5 ms ; "3 hours" → 3 horas |
| Ranges | En dash without spaces, unit once; after *de* write *a*, after *entre* write *e*. | "40–55" → 40–55 ; ✗ de 40–55 ✓ de 40 a 55 ; entre 40 e 55 |
| Multipliers | Keep the digit: *N vezes* + comparative in prose; keep `×` in slides, tables, captions and math. | "about 2× faster" → cerca de 2 vezes mais rápido ; slide: 2× mais rápido |
| Approximation | cerca de, aproximadamente, por volta de; "an order of magnitude" → uma ordem de grandeza. | "within roughly 0.02" → ✓ *sonnet*: a cerca de 0.02 |
| Ordinals | Written out up to *décimo*, agreeing in gender; otherwise digit + º/ª. | "the third epoch" → a terceira época ; a 12ª camada |
| Decades, years | "the 2010s" → a década de 2010; "in 2017" → em 2017. | A ResNet surgiu em 2015. |
| Money | Currency sign, space, amount, in the source's currency. | "\$2.50" → US\$ 2.50 |

Quantities, signs and orders of magnitude stay exact; do not round or convert
units or currencies.

## 5. Gender-inclusive language

**One rule: neutral wording where it is natural, the plain grammatical form
otherwise, and no invented endings or signs.** No *x*, *@* or *-e* forms and
no slash or parenthesis doublets (✗ todxs, tod@s, todes, o(a) leitor(a),
pesquisadores/as). Reason: these forms are outside the VOLP and the official
orthography, and `@`, `*` and `/` collide with the book's markup.

- People in general: a collective or a relative clause. "the practitioner …
  she" → quem treina modelos … ; a equipe, as pessoas, a comunidade.
- "the reader", "the user": *você* (§1.2).
- Technical roles are not people and keep their grammatical gender: o agente,
  o ator, o crítico, o gerador, o discriminador, o professor and o aluno
  (distillation), o otimizador.
- Named people keep the pronoun of the source.

## 6. Names

- **Models, libraries, datasets, companies, hardware, benchmarks:** exactly as
  in English: Fashion-MNIST, RTX 4090, OpenAI, GPT-2, Tensor Cores.
- **People:** as in the English source, without title, including
  transliterated names (Markov, Kolmogorov, Chebyshev, Lyapunov). Reason:
  citations, searches and code use these forms (✗ Tchebychev, Liapunov).
- **Terms named after people:** noun + *de* + name, the name unchanged and
  capitalised: cadeia de Markov, teorema de Bayes, método de Newton, equação
  de Bellman, expansão de Taylor, multiplicador de Lagrange, constante de
  Lipschitz, distância de Wasserstein, desigualdade de Cauchy-Schwarz,
  divergência de Kullback-Leibler, estimativa de Monte Carlo, matriz de pesos
  de Toeplitz.
- **Adjectives from names:** lower case, agreeing: distribuição gaussiana,
  ruído gaussiano, inferência bayesiana, norma euclidiana, movimento
  browniano, a hessiana, a matriz jacobiana, o lagrangiano, gradiente
  lipschitziano. Follow the English word: "Gaussian" → gaussiana, "normal" →
  normal ("standard normal distribution" → ✓ *sonnet*: distribuição normal
  padrão).
- **The book:** *Dive into Deep Learning* stays in English; "this book" →
  este livro.
- **Titles of English courses, assignments, papers and books** stay in
  English, also as link text: ✓ *fable*, *sonnet*: `[Assignment 2](…)`,
  `[Neural Networks and Deep Learning](…)`, `notebook ConvolutionalNetworks`
  (✗ translating link titles to `[Tarefa 2]` or `[Redes neurais …]`);
  "Chapter 6" outside the link → Capítulo 6 (`#140`).
- **Languages and places:** Portuguese (inglês, os Estados Unidos);
  programming languages stay (Python).
- **Structure words:** chapter capítulo, section seção, subsection subseção,
  appendix apêndice, Summary → Resumo, Exercises → Exercícios, Discussions →
  Discussões; Theorem → Teorema, Proposition → Proposição, Lemma → Lema,
  Corollary → Corolário, Definition → Definição, Proof → Demonstração, Remark
  → Observação, Example → Exemplo.

## 7. Headings, captions, slides, exercises, notes

| Kind | Rule | Example |
|---|---|---|
| `heading` | **Title Case**, no full stop, no English gloss **[ruled 2026-12-03]**. Procedural English "-ing + object" headings use the **Portuguese gerund (`-ndo`)**; noun-phrase headings stay noun phrases; a question stays a question. | "Convolutions for Images" → ✓ *carbon*: `# Convoluções para Imagens` ; "Learning a Kernel" → ✓ *neon*, *carbon*: `### Aprendendo um Kernel` ✗ `### Aprendizado de um kernel` ; "Edge Detection" → ✓ *carbon*: `### Detecção de Bordas` |
| `caption` | **Sentence case**, body register without *nós*/*você*; a full stop exactly when the English caption has one. Keep `(a)`, `(b)`. | ✓ *hydrogen*, *neon*: `Correlação cruzada bidimensional. As partes sombreadas representam o primeiro elemento de saída …` |
| `slide_title`, `kicker` | **Title Case**, as concise as the English, no full stop **[ruled 2026-12-03]**; gerund (`-ndo`) for English "-ing" action titles; "&" → *e*; "vs." stays; "Concept Check" → `Teste de Conceitos`. | `title="Detecting Local Edges Across an Image"` → ✓ *carbon*: `title="Detectando Bordas Locais em uma Imagem"` ; `[Concept Check]{.kicker}` → ✓ *carbon*: `[Teste de Conceitos]{.kicker}` |
| `slide_text` | Short statements or noun phrases; no *nós*; instructions in the *você* imperative; one line where the English is one line; no full stop after a single-phrase bullet. **Bold lead-ins use sentence case and are followed by lower case after the colon** (`**Rótulo:** texto …`, §2) **[ruled 2026-12-03]**. No coined abbreviations (§3.1). | ✓ *astra*: `- **Campo receptivo teórico ($r = 2L+1$):** caixa delimitadora de todos os pixels …` ; ✓ *sonnet*: `- **Tensores 4D dos frameworks:** redimensione \`X\` e \`Y\` para tensores 4D …` |
| `exercise` | Bold lead-in in **sentence case** with full stop (`**Kernels projetados à mão.**`). *Você* imperative (Mostre, Deduza, Implemente, Compare, Sorteie, Verifique); direct questions, with *você* only where the English asks "you". Keep `[code]`, ● and `:exlabel:`. "Adapted from …" → *Adaptado de …* (keeping English course/assignment titles). | ✓ *fable*: `1. [code] **Kernels projetados à mão.** … Como você projetaria um kernel de desfoque?` ; ✓ *sonnet*: `Deduza $\partial \ell/\partial \mathbf{K}$ … em termos de $\partial \ell/\partial \mathbf{Y}$` |
| `tab_note` | Body register. Describe this framework only; never compare frameworks. API names stay in code. | "PyTorch's `nn.LazyLinear(1)` requires only the output dimension." → No PyTorch, `nn.LazyLinear(1)` exige apenas a dimensão de saída. |
| `note` | Register of its surroundings. Labels: **Note:** → **Nota:**, **Warning:** → **Atenção:**, **Tip:** → **Dica:**, **Answers:** → **Respostas:**; "Concept Check" → Teste de Conceitos; "Key Takeaways" → Principais Conclusões (in Title Case titles) / Principais conclusões (in sentence case). | |
| `table_row` | Sentence case noun phrases; numbers and units as in §4. | "Training time" → Tempo de treinamento |

*Por que* (question, two words; `Por Que` in Title Case titles/kickers),
*porque* (answer), *por quê* (before a full stop or question mark), *o porquê*
(noun): ✓ *carbon*: `[Por Que a Perda Inicial É 12 e Converge para [1, -1]]{.kicker}`.

The cover kicker `[Dive into Deep Learning · §2.1]{.kicker}` is rewritten by
the build; copy it unchanged. On the cover `slide_text` (`Title<br>**a · b · c**`),
set the title line in Title Case and the bold `·`-separated topic list in
lower case (`✓ carbon`: `Convoluções para Imagens<br>**correlação cruzada 2D ·
detecção de bordas · …**`, `#31`).

## 8. Known pitfalls

### 8.1 Words with more than one sense

| English | Sense → Portuguese | Not |
|---|---|---|
| bias | parameter $b$ → o viés; of an estimator → o viés, *unbiased* → não viesado; social → viés, preconceito | bias, vício, tendência, polarização |
| kernel | convolution, kernel methods, GPU or OS code → o kernel (tamanho do kernel, função kernel, matriz de kernel); of a linear map → o núcleo, null space → espaço nulo | núcleo de convolução |
| return | RL → o retorno; of a function → retornar, produzir, valor de retorno | devolução, rendimento |
| score | $\nabla \log p$ → o escore (função escore, rede de escore); attention, a metric → a pontuação (pontuação de atenção, pontuação BLEU); names stay (score matching) | placar, partitura |
| sample | → a amostra (média amostral, amostra aleatória; also a generated output: qualidade das amostras); a data point → o exemplo; discrete draw → sortear / sorteio (`#139`); to sample a distribution → amostrar | exemplar, espécime |
| feature | → a característica (vetor de características, mapa de características); of a library or product → o recurso, a funcionalidade | recurso for a model feature; feature |
| edge | in an image → a borda (detector de bordas, mapa de bordas); outer border of an image → a borda (`#62`, `#96`) or a margem (`#130`); of a graph → a aresta; boundary between regions → a fronteira (`#25`) | beira, canto (= corner) |
| entry | of a matrix, tensor or output → o elemento (`#6`, `#15`, `#48`, `#80`, `#107`, `#138`) | entrada, which is "input" (`✗ 42 entradas de saída`) |
| shape | → a forma (`9 / 11` picks: `forma da saída`, `formas de saída`); reshape → remodelar (`#28`), mudar a forma de (`#59`), or redimensionar for tensor axes (`#74`) | shape, reformatar (`✗ carbon`) |
| built-in | → embutido (`#139`), integrado (`#28`), or nativo (`#73`) — all three accepted by native review; default to *embutido* / *integrado* | interno |
| patch | → o patch (`os patches`, `matriz de patches`, `#82`, `#102`, `#105`, `#111`, `#116`, `#134`, `#138`); *trecho* is acceptable only for an informal local area of an image in prose (`#6`, `#86`) | recorte (= *crop*: recorte aleatório; `✗ carbon`), fragmento (`✗ hydrogen`) |
| array | → o array (`os arrays`, `indexação de arrays`, `array denso`, `#40`, `#138`) | arranjo (`✗ carbon`) |
| policy | RL → a política; English inside fixed names (on-policy, off-policy) | diretriz, apólice |
| state | → o estado (estado oculto, espaço de estados); "state of the art" → estado da arte | status |
| loss, cost, objective, error, risk | Five words, five terms: perda, custo, objetivo (função objetivo), erro, risco. | merging them; função objetiva |
| accuracy, precision, recall | acurácia, precisão, revocação; floating-point *precision* → precisão (precisão dupla, meia precisão, precisão mista) | exatidão; precisão for accuracy; "Recall that" is not the metric |
| normalization | → normalização (normalização em lote, por camada); *standardization* → padronização; *regularization* → regularização; normal distribution → distribuição normal | mixing them |
| training, learning | train → treinar, o treinamento; learn → aprender, o aprendizado | treino, aprendizagem (pt-PT) |
| network, net | → a rede (rede neural, rede residual, rede-alvo) | rede neuronal |
| step, step size, stride | o passo (passo de gradiente, passo de tempo); o tamanho do passo; o stride (convolution: convolução com stride 2, camadas com stride 1) | passo for stride |
| mean, average | a média; to average → calcular a média de; "on average" → em média | |
| expectation | → a esperança; "expected value" → valor esperado; "in expectation" → em esperança | expectativa (the old edition's "Na expectativa") |
| likelihood, evidence | a verossimilhança; Bayesian → a evidência; "empirical evidence" → evidências empíricas, indícios | probabilidade for likelihood |
| translation | of an image or function → a translação (equivariância à translação, invariância à translação); of language → a tradução | invariância da tradução |
| map, mapping | feature map → mapa; a function → mapeamento, função; linear map → transformação linear | aplicação (pt-PT) |
| inference | running a trained model → a inferência; statistics → inferência (inferência bayesiana); "the layer infers its input size" → determina automaticamente | |
| gradient, derivative | o gradiente; a derivada; "input gradient" → gradiente em relação à entrada / gradiente na entrada (`#123`, `#139`); "with respect to $x$" → em relação a $x$ | derivativo (finance) |
| rank, trace, norm | o posto, o traço, a norma; ranking → o ranqueamento | rank, classificação for matrix rank |
| exploration, exploitation | a exploração; a explotação | exploração for both |
| bound | limite superior, limite inferior; to bound (which inputs can influence) → delimitar (`#139`); bounded → limitado | cota in one place and limite in another |
| trade-off | standalone → **a contrapartida** (`A contrapartida é …`, `#82`; `- **Contrapartida:**`, `#102`); statistical compound *bias–variance trade-off* → o compromisso entre viés e variância; "at the cost of" → ao custo de (`#102`); "trades X for Y" → troca X por Y (`#134`) **[ruled 2026-12-03]** | compromisso for a general pros/cons trade-off |
| forward / backward | forward pass → passagem direta; backward pass → passagem reversa; forward propagation → propagação direta (or passagem direta) | passagem para trás (`✗ terra`) |
| performance | of a model → o desempenho; of code → desempenho, velocidade, vazão (throughput, `#134`) | performance |
| default, standard | → padrão (valor padrão, desvio padrão: invariable, no hyphen) | default |
| label | → o rótulo; of an axis → rótulo do eixo | etiqueta, label |
| converge | converge **para** $x^*$ | converge a |
| library | → a biblioteca | livraria (= bookshop) |
| fires, spikes (a detector) | fires `+1` → **ativa `+1`** (`#25`, `#35`) or **dispara `+1`** (`#67`); spikes → **apresenta picos** (`#23`: `apresenta picos onde a intensidade muda abruptamente`) **[ruled 2026-12-03]** | vale `+1` (`0 / 3` picks), atira |

### 8.2 False friends

| English | Portuguese | Not (because) |
|---|---|---|
| derive (an equation) | deduzir | derivar (= to differentiate; `0 / 5` verb picks) |
| eventually | por fim, com o tempo | eventualmente (= occasionally) |
| actual, actually | real, exato; de fato, na verdade | atual, atualmente (= current) |
| assume | supor | assumir (= to take on) |
| realize | perceber, notar | realizar (= to carry out) |
| support (a feature) | aceitar, oferecer suporte a (mathematical *support* of a function → o suporte, `#139`) | suportar (= to endure) |
| address (a problem) | abordar (`#96`), tratar, resolver | endereçar |
| resume | retomar | resumir (= to summarize) |
| consistent | coerente, uniforme; *consistent with* → compatível com; only *consistent estimator* → estimador consistente | consistente for "uniform" |
| sensible | sensato, razoável | sensível (= sensitive) |
| large | grande | largo (= wide) |
| comprehensive | abrangente | compreensivo (= understanding) |
| novel | novo, inédito | novela |
| significant | considerável, expressivo; *significativo* only in the statistical sense | significante |
| randomly | aleatoriamente, ao acaso | randomicamente |
| billion, trillion | bilhão, trilhão | bilião, mil milhões (pt-PT) |
| technically | a rigor | tecnicamente |
| dramatically | drasticamente, muito | dramaticamente |
| leverage | aproveitar | alavancar |

### 8.3 Translationese

| Pattern | Write instead | Example |
|---|---|---|
| "It is important to note that", "Note that" word for word | Drop it, or Observe que … at most once per page | ✗ É importante notar que o viés não é regularizado. ✓ O viés não é regularizado. |
| "Recall that", "Recall from …" | Como vimos na …, ; Lembre-se de que … | ✓ *opus*: "como vimos na :numref:`sec_why-conv`" |
| Subject pronoun in every sentence | The verb ending | ✗ Nós calculamos … Nós atualizamos … ✓ Calculamos … Em seguida, atualizamos … |
| Possessive for every "its", "their" | The article, or *dele/dela* where *seu* is ambiguous | "a unit's receptive field" → o campo receptivo de uma unidade ; "its forward pass" → a passagem direta |
| Passive with *por* | Active voice | ✗ O gradiente é calculado pela retropropagação. ✓ A retropropagação calcula o gradiente. |
| Inanimate subject + "tells us", "allows us to" | Daí concluímos, Isso mostra que, Com isso podemos | "This result tells us that depth helps." ✗ Este resultado nos diz que … ✓ Isso mostra que a profundidade ajuda. |
| "we can" every time as *podemos* | The verb itself | "we can compute" → calculamos |
| "there is / there are" as *tem* | *há*, *existem*, or a full verb | "There are three reasons." → Há três razões. |
| "based on" as *baseado em* (invariable) | com base em, a partir de; or agree: um modelo baseado em atenção, uma rede baseada em; "zero-based indices" → índices que começam em zero (`#7`) / índices a partir de zero (`#40`) | ✗ Baseado nisso, definimos … ✓ Com base nisso, definimos … |
| *o mesmo* as a pronoun, *sendo que*, *a nível de*, *onde* for "in which" | A pronoun, *e*, *em*, *em que* | ✗ aplicamos o kernel e somamos o mesmo ✓ … e o somamos |
| "in terms of" | em termos de (`#140` *sonnet*), em função de | ✓ *sonnet*: "Deduza $\partial \ell/\partial \mathbf{K}$ … em termos de $\partial \ell/\partial \mathbf{Y}$" |
| "simply", "just", "basically" | Drop, or *apenas*, *basta* | ✗ simplesmente chamamos ✓ basta chamar |
| Idioms translated by image | The meaning | "under the hood" → internamente ; "from scratch" → do zero ; "out of the box" → sem configuração adicional ; "rule of thumb" → regra prática ; "end to end" → de ponta a ponta ; "hand-crafted" → projetado manualmente / projetado à mão ; "sure enough" → como esperado (`#25`) ; "blessing" → vantagem (`#90`, ✗ bênção) |

Logical and mathematical phrases are fixed: because → porque, pois; therefore
→ portanto, logo; however → no entanto, porém; only if → somente se; if and
only if → se, e somente se,; at most → no máximo; at least → pelo menos; "let
$x$ be …" → Seja $x$ … (Sejam for several, or Suponha que $x$ seja …); such
that → tal que; with respect to → em relação a; without loss of generality →
sem perda de generalidade; for all → para todo; there exists → existe;
respectively → respectivamente; almost surely → quase certamente; i.i.d. →
independentes e identicamente distribuídas (then i.i.d.); bounded → limitado;
smooth → suave; dot product → produto escalar; inner product → produto
interno; piecewise-constant → constante por trechos (`#63`) / constante por
partes; "up to sign" → a menos do sinal (`#23`, ✗ a menos de sinal); "up to a
constant" → a menos de uma constante; "it follows that" → segue que; "that is"
→ isto é.

## 9. Sources

Read and verified for this guide (2026-11-26 through 2026-12-03):

- `TRANSLATING.md`, `DESIGN.md`, `tools/l10n/protect.py` (number and token
  checks, `nbsp`), `tools/l10n/config.py`, `languages.yml`, `de/style.md`,
  `es/style.md`, `ja/style.md`.
- `glossary/terms/pt-BR.jsonl`, `glossary/notes/es-fr-pt.md`,
  `glossary/review/pt-BR.md`, `glossary/review/pt-BR-master-glossary.md`,
  `glossary/sources/pt-academic-2026-12-02.jsonl`, and
  `glossary/review/concept-frequency.tsv`.
- `evals/pt-conv-layer/`: `RESULTS.md`, all nine candidate translations
  (`carbon`, `fable`, `neon`, `sonnet`, `opus`, `astra`, `sol`, `terra`,
  `hydrogen`), and the native speaker's block-by-block picks across all `136`
  translatable blocks (§14).
- Brazilian university lecture notes and syllabi at USP, UFMG, UNICAMP and
  COPPE/UFRJ (§13).
- The English build: `tools/d2l_preprocess.py` (label prefixes →
  `sec-`/`fig-`/`tbl-`/`eq-`), `tools/fix_crossref_numbers.py` and
  `tools/i18n.py` (which word is printed), and Quarto's
  `_language-pt-BR.yml` (Seção, Figura, Tabela, Equação; chapter override
  `Capítulo` in `pt/strings.yml`).

## 10. Settings

Active keys (`tools/l10n/config.py`, `protect.py`) configured in the `pt`
entry of `languages.yml` and `pt/strings.yml`:

- `translator: "gemini gemini-4-carbon (medium)"` (selected following
  native-speaker evaluation in `evals/pt-conv-layer/RESULTS.md`, guided by the
  prose rules in §§1–8 and §14).
- `check: {thousands: space}`: accept `10,000` → `10 000` and `1,000` → `1000`
  (§4). Without it every regrouped number warns.
- `typography: {nbsp: true}`: the build makes the spaces in `10 000` and
  `24 GiB` no-break.
- `dir: ltr`, `locale: pt-BR`, `forum: english`: as they are.

In `pt/strings.yml`:

- `lang: "pt-BR"` and `pdf.lang: "pt-BR"` (babel *brazilian* hyphenation).
- `quarto.crossref-ch-prefix: "Capítulo"`: Quarto's `_language-pt-BR.yml` has
  no chapter prefix, so without the override chapter references print
  "Chapter 7".
- `book.exercises_heading: "Exercícios"`, `book.discussions_link:
  "Discussões"` (§6), so the build recognises the translated headings.

## 11. Rulings from native-speaker and academic review (settled 2026-12-03)

All sixteen open points from the 2026-11-26 draft are now settled:

1. **Decimal sign (§4):** Confirmed **point** (`0.03`, `0.01`, `12.0` across
   all winning blocks).
2. **Thousands (§4):** Confirmed **space** from five digits on (`10 000`),
   never a point (`✗ 10.000`).
3. **References take article and contraction (§2.1):** Confirmed (`na
   :numref:\`sec_x\``, `no :numref:\`chap_x\``, `da :numref:\`fig_x\``) for the
   Quarto/PDF build, and **extended to slide section symbols** (`a / na / da
   §{sec_x}`, `#107` and minimal pair `#118`).
4. **Loan words without italics (§3.3):** Confirmed (`100%` of picks keep
   `kernel`, `stride`, `patch`, `array`, `framework` in roman type).
5. **Gender of SGD and optimizers (§3.3):** Native review split `1–1` across
   two 1-letter minimal pairs (`A SGD recupera` in `#78` vs `o SGD aprende` in
   `#133`), showing both *a [descida] SGD* and *o [otimizador] SGD* are
   acceptable in Brazil. Standardized on **`o SGD`** for uniformity across all
   optimizers (`o SGD`, `o Adam`, `o AdamW`, `o RMSProp`).
6. **EDO, EDE, EDP for ODE, SDE, PDE (§3.1):** Confirmed per Brazilian
   university curricula (§13).
7. **`patch` (§8.1):** Confirmed **`o patch`** (`os patches`, `matriz de
   patches`, `7 / 11` overall and `6 / 6` in technical contexts including
   minimal pairs `#111`, `#116`), allowing *trecho* only for an informal image
   region in prose (`#6`, `#86`) and banning *recorte* (= *crop*) and
   *fragmento*.
8. **`built-in` (§8.1):** Native review accepted *integrado* (`#28`), *nativo*
   (`#73`), and *embutido* (`#139`) `1–1–1`; use *embutido* or *integrado* by
   default without flagging *nativo*.
9. **`plot` (§3.5):** Confirmed **`traçar [o gráfico de]` / `fazer o gráfico
   de`** (`#139` `trace a magnitude`, rejecting `plotar`).
10. **`trade-off` and `at the cost of` (§8.1):** **Revised** standalone
    *trade-off* to **`a contrapartida`** (`#82`, `#102`; keeping `o compromisso
    entre viés e variância` only for the statistical compound); confirmed **`ao
    custo de`** (`#102`).
11. **`exploitation` (§8.1):** Confirmed **`explotação`** (contrasting with
    `exploração`).
12. **English glosses in parentheses (§3.6):** Confirmed bare `(english)` with
    no *em inglês / do inglês* label and strict restraint (`0` unprompted
    glosses accepted in `conv-layer.md`).
13. **Case after bold lead-ins on slides (§2, §7):** **Reversed** — use
    **lower case** after the colon (`- **Campo receptivo teórico:** caixa
    delimitadora …`, `2 / 2` minimal pairs `#53` and `#121`), with sentence
    case inside the bold lead-in itself (`#122`, `#135`).
14. **Protected math containing English (§2.2):** Confirmed copied unchanged
    (`$n_\textrm{h}$`, `$i^{\textrm{th}}$`) without `NOTES`.
15. **Headings and slide titles (§2, §7):** **Reversed** on both casing and
    gerunds — use **Title Case** (`48 / 48` contested titles) and **gerunds
    (`-ndo`)** for procedural English `-ing + object` titles (`12 / 12`
    contested titles: `### Aprendendo um Kernel`, `Detectando Bordas Locais em
    uma Imagem`).
16. **Core glossary pairs (§8.1):** Confirmed `previsão` (prediction),
    `minilote` (minibatch), `viés` (bias), `limite` / `delimitar` (bound), `a
    forma` (`9 / 11` for shape), `o elemento` (`6 / 8` for matrix/tensor entry,
    minimal pair `#48`), `o array` (never *arranjo*), and `o Fashion-MNIST`
    (`#128` minimal pair).

## 12. Glossary alignments

`glossary/terms/pt-BR.jsonl` aligns with this guide across all `1,216`
concepts, incorporating these rulings:

| Concept | Glossary ruling | Reason |
|---|---|---|
| `strided-convolution` | convolução com stride | `stride` stays English; *passo* is a gradient or time step (§8.1) |
| `ordinary-differential-equation`, `stochastic-differential-equation`, `ode-solver`, `neural-ode`, `probability-flow-ode`, `reverse-time-sde` | EDO / EDE added as verified alternatives; compound entries use EDO / EDE | Brazilian university standard (§3.1, §13) |
| `exploitation` | explotação | Keeps `exploration` (*exploração*) distinct (§8.1) |
| `patch`, `image-patch` | patch (m.; os patches), patch de imagem (`trecho` only for informal prose regions; never `recorte`) | Confirmed `7 / 11` in `conv-layer.md` (`6 / 6` in `im2col`/slides/exercises; §14) |
| `bias-variance-tradeoff` vs. standalone *trade-off* | compromisso entre viés e variância (compound); **contrapartida** for standalone *trade-off* | Native-speaker picks `#82`, `#102` (§8.1, §14) |
| `built-in` | embutido (alternatives: integrado, nativo) | All three accepted `1–1–1` in `#28`, `#73`, `#139` (§8.1, §14) |
| `reshape` | remodelar; mudar a forma de (alternative: redimensionar for tensor axes; never reformatar) | Native-speaker picks `#28`, `#59`, `#74` (§3.5, §14) |
| `entry`, `edge`, `edge-map`, `array` | elemento; borda; mapa de bordas; array (never arranjo) | Confirmed in `#6`, `#15`, `#40`, `#48`, `#138` (§8.1) |
| `soft-actor-critic`, `proximal-policy-optimization`, `deep-q-network` | SAC, PPO, DQN (with Portuguese gloss on first mention where expanded in English) | Acronyms stay English (§3.1) |

## 13. Academic verification and university terminology rulings (2026-12-02)

Checked on 2026-12-02 against Brazilian university curricula, lecture notes, and textbooks (`glossary/sources/pt-academic-2026-12-02.jsonl`, `glossary/review/pt-BR-master-glossary.md`):

- **Machine learning & deep learning:** [IME-USP SAA0358 — Aprendizado de Máquina e Redes Neurais](https://uspaberta.ime.usp.br/disciplinas/SAA0358) (`aprendizado de máquina`, `aprendizado profundo`, `função de perda`, `sobreajuste`, `regularização`), [DCC-UFMG — Aprendizado Profundo (Renato Assunção)](https://homepages.dcc.ufmg.br/~assuncao/AAP/Sem%2002%20-%20Aula%2002.pdf) (`camada oculta`, `camada densa`, `descida de gradiente estocástica`, `taxa de aprendizado`, `otimizador`, `retropropagação`, `kernel`, `stride`, `pooling`, `preenchimento`, `dropout`, `normalização em lote`), and [UNICAMP FEEC IA368 — Aprendizado Profundo / PLN](https://cpg.fee.unicamp.br/lista/caderno_horario_show.php?id=2026) (`modelos de linguagem`, `pré-treinamento`, `pós-treinamento`, `ajuste fino`, `transformer`, `embeddings`).
- **Linear algebra, probability & optimization:** [UNICAMP IMECC MA327 — Álgebra Linear](https://www.ime.unicamp.br/~deleo/MA327/ld4.pdf) (`elemento`, `autovalor`, `autovetor`, `posto`, `núcleo`, `base ortonormal`, `matriz em banda`, `matriz positiva definida`, `mínimos quadrados`), [IME-USP — Introdução à Probabilidade (Leonardo T. Rolla)](https://users.ime.usp.br/~leorolla/papers/intro-probab.pdf) (`esperança`, `variância`, `desvio padrão`, `distribuição normal padrão`, `teorema de Bayes`, `teorema central do limite`, `lei dos grandes números`), and [COPPE/UFRJ — Otimização de Processos (Argimiro R. Secchi)](https://www2.peq.coppe.ufrj.br/Pessoal/Professores/Arge/COQ897/Otimiza.pdf) (`função objetivo`, `otimização convexa`, `matriz jacobiana`, `matriz hessiana`, `multiplicador de Lagrange`, `decomposição em valores singulares`, `decomposição de Cholesky`).

Configuration, UI catalog, and glossary rulings applied on 2026-12-02:

1. **Build & checker configuration (`languages.yml` & `pt/strings.yml`):** enabled `check: {thousands: space}` and `typography: {nbsp: true}` in `languages.yml`, created `pt/strings.yml` (`lang: "pt-BR"`, `pdf.lang: "pt-BR"`, `quarto.crossref-ch-prefix: "Capítulo"`, `book.exercises_heading: "Exercícios"`, `book.discussions_link: "Discussões"`, all 100+ UI keys), and seeded `pt/decisions.md`.
2. **Zero unresolved concepts (`1,216 / 1,216`):** resolved all 25 previously `unresolved` concepts (`entrada`, `saída`, `parâmetro`, `janela`, `patch`, `borda`, `empilhar`, `framework`, `código`, `camada densa`, `vertical`, `notebook`, `imagem`, `localidade`, `elemento`, `mapa de bordas`, `achatar`, `matriz em banda`, `embutido`, `aprendizado profundo`, `aprendizado de máquina`, `array`, `otimizador`, `pós-treinamento`, `distribuição normal padrão`) and verified §12 entries (`convolução com stride`, `EDO`/`EDE`, `SAC`, `PPO`, `DQN`).

## 14. Native-speaker review of `evals/pt-conv-layer/` (2026-12-03)

On 2026-12-03 a Brazilian Portuguese native speaker evaluated all `136`
translatable blocks of `chapter_convolutional-neural-networks/conv-layer.md`
across nine candidate models (`carbon`, `fable`, `neon`, `sonnet`, `opus`,
`astra`, `sol`, `terra`, `hydrogen`):

- **Primary pick totals (`136` blocks):** `carbon` `67` (`68` incl. ties),
  `fable` `11` (`15`), `neon` `11` (`59`), `sonnet` `11` (`13`), `opus` `10`
  (`13`), `astra` `8`, `sol` `8`, `terra` `6` (`14`), `hydrogen` `4` (`10`).
- **Breakdown by block kind:**
  - **Titles (`49` blocks = `11` `heading` + `19` `slide_title` + `19`
    `kicker`):** `carbon` won `47` primary (`48 / 49` incl. ties; `neon` won
    `#55` `Pesos de Kernel` over `Pesos do Kernel`), while all seven
    non-Gemini-4 models scored `0 / 49` because they used sentence case and
    avoided gerunds.
  - **Slide body (`47` `slide_text` blocks):** `carbon` `16`, `fable` `9`,
    `sonnet` `5`, `opus` `5`, `astra` `5`, `neon` `4`, `sol` `1`, `terra` `1`,
    `hydrogen` `1`.
  - **Body prose, captions & exercises (`40` blocks = `32` `paragraph` + `4`
    `caption` + `4` `exercise`):** `sol` `7`, `sonnet` `6`, `neon` `5`, `opus`
    `5`, `terra` `5`, `carbon` `4` (`2` paragraphs, `2` captions, `0`
    exercises), `astra` `3`, `hydrogen` `3`, `fable` `2`.
- **Key changes incorporated into §§1–12 and `pt/decisions.md`:**
  1. Reversed headline casing to **Title Case** in `heading`, `slide_title`,
     and `kicker` (`48 / 48` contested blocks) while keeping sentence case in
     `caption`, `table_row`, bold slide lead-ins, and exercise titles.
  2. Reversed the ban on gerunds in procedural `-ing` headings, slide titles,
     and kickers (`12 / 12` contested blocks: `### Aprendendo um Kernel`,
     `Detectando Bordas Locais em uma Imagem`).
  3. Reversed post-colon capitalization on `**Rótulo:**` slide bullets to
     **lower case** (`2 / 2` exact minimal pairs `#53` and `#121`).
  4. Updated standalone `trade-off` to `a contrapartida` (`#82`, `#102`),
     `fires` to `ativa` / `dispara` (`#25`, `#35`, `#67`) and `spikes` to
     `apresenta picos` (`#23`), allowed `remodelar` / `redimensionar` (tensor
     axes) alongside `mudar a forma de` (`#28`, `#59`, `#74`; banning
     `reformatar`), allowed concise `via` (`5 / 6`) and contrasting en dashes
     `–` (`3 / 3`), and extended feminine articles to slide `§{sec_x}` (`#107`,
     `#118`).
  5. Added explicit guardrails for `carbon`'s prose habits: never `derivar` for
     *derive* (`deduzir`, `5 / 5`), never `arranjo` for *array*, never
     `recorte` for *patch* (`o patch`), never `plotar` (`traçar`), `sortear`
     for discrete draws, parenthesize appositive code identifiers after sizes
     (`a imagem $6 \times 8$ (\`X\`)`, `#14`, `#19`, `#62`), never re-expand
     known acronyms (`MLP`, `CNN`) unprompted, and split multi-clause English
     participial sentences into crisp finite sentences.
