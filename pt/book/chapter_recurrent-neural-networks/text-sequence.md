<!--en:42004d3c-->
# De Texto a Tokens

<!--en:e4bd986c-->
A maioria das sequências que modelamos neste capítulo é composta de texto, o que introduz um desafio que a série numérica sintética da :numref:`sec_sequence` não apresentava: redes neurais operam sobre vetores de números, ao passo que o texto chega como uma cadeia bruta de caracteres. Antes de podermos treinar qualquer modelo de linguagem, precisamos decidir como segmentar uma string em *tokens* (as unidades atômicas tratadas como observações $x_t$) e como mapear cada token em um índice numérico. Essa escolha aparentemente corriqueira de pré-processamento traz consequências profundas: ela determina o tamanho das camadas de embedding e de saída do modelo, o comprimento de sequência de cada documento lido pelo modelo e até quão difíceis se tornam tarefas como aritmética. Dividir *The Time Machine* em caracteres individuais obriga um modelo a percorrer cerca de 170 000 passos de tempo; dividi-lo em palavras inteiras exige uma classe de saída para cada uma das cerca de 4600 palavras distintas e ainda falha diante de qualquer palavra não vista no treinamento. Por essa razão, todo modelo de linguagem moderno vem acompanhado de um tokenizador dedicado, e o melhor é enxergar o tokenizador como parte integrante do próprio modelo.

<!--en:0cf745c7-->
Começamos comparando a tokenização em nível de caractere e em nível de palavra, que ocupam extremos opostos da contrapartida entre tamanho do vocabulário e comprimento da sequência. Em seguida, descemos ao nível de bytes brutos como alfabeto-base universal e aprendemos um vocabulário de subpalavras diretamente dos dados usando *codificação por pares de bytes* (BPE), o esquema subjacente à família de modelos GPT :cite:`Sennrich.Haddow.Birch.2015,Radford.Wu.Child.ea.2019`. Nossa implementação do zero tem apenas algumas dezenas de linhas de Python e, ainda assim, reproduz token por token o tokenizador de produção do GPT-2.

<!--en:ffe055fe-->
## Lendo o Conjunto de Dados

<!--en:90bc618b-->
Ao longo deste capítulo, nosso corpus de trabalho é [The Time Machine](http://www.gutenberg.org/ebooks/35), de H. G. Wells, uma novela de pouco mais de 30 000 palavras. Embora corpora reais de pré-treinamento cheguem a trilhões de tokens, esse conjunto de dados é rico o suficiente para exibir as propriedades estatísticas da linguagem natural e, ao mesmo tempo, pequeno o bastante para ser tokenizado em segundos. O método `_download` abaixo baixa o livro e lê o texto bruto em uma única string.

<!--en:66eff95e-->
Pipelines clássicos de PLN normalizavam o texto bruto de forma agressiva — removendo a pontuação, convertendo todas as letras para minúsculas e só então dividindo a string limpa em tokens. Mantemos aqui uma etapa simples de normalização para as comparações em nível de caractere e de palavra abaixo, bem como para seções posteriores que ainda utilizam esses pipelines. Ainda assim, tal pré-processamento é inegavelmente rudimentar: ele descarta sinais informativos (o uso de maiúsculas diferencia “Bill” de “bill”) e embute suposições frágeis sobre quais caracteres importam. Em contrapartida, o tokenizador em nível de bytes que construímos mais adiante nesta seção não exige nenhuma normalização.

<!--en:01d7b970-->
## Caracteres, Palavras e Bytes

<!--en:34f9ac63-->
### Caracteres e Palavras

<!--en:a1fe1c54-->
Como um modelo de sequência processa um token por passo de tempo, as duas escolhas mais naturais de token são caracteres individuais e palavras inteiras. Vamos examinar ambas, começando pelos caracteres.

<!--en:a951d158-->
Dividir nos espaços em branco produz, em vez disso, tokens de palavras. Para cada esquema, contamos tanto o número de tipos *distintos* de tokens (que define o tamanho do vocabulário) quanto o número total de tokens no corpus (que define o comprimento da sequência).

<!--en:0726a1b2-->
A tokenização em nível de caractere do nosso texto normalizado exige apenas 27 símbolos e jamais encontra uma letra desconhecida, mas estica a novela por mais de 170 000 passos de tempo, obrigando qualquer dependência de longo alcance, como a concordância entre sujeito e verbo, a atravessar dezenas de passos. A tokenização em nível de palavra comprime o mesmo texto em cerca de um quinto dos tokens, cada qual carregando muito mais conteúdo semântico. Mesmo nessa novela curta, contudo, a divisão em palavras já produz milhares de tipos distintos, e o vocabulário cresce continuamente com o corpus: cada nome próprio, erro tipográfico e flexão (“traveller”, “travellers”, “travelled”) reivindica seu próprio item, a maioria aparecendo apenas uma ou duas vezes (:numref:`sec_language-model`). Pior ainda, qualquer palavra ausente do conjunto de treinamento fica *fora do vocabulário* (OOV) no teste. A :numref:`fig_granularity_spectrum` ilustra essa contrapartida fundamental: ampliar o vocabulário encurta as sequências resultantes, e a questão central de projeto é em que ponto desse espectro operar. Tokenizadores de subpalavras permitem escolher esse ponto de operação com flexibilidade, e a maior parte do restante desta seção é dedicada a construir um deles.

<!--en:1e311f6c-->
![Granularidades de tokenização em uma única curva de contrapartida: um vocabulário maior codifica o mesmo texto em menos tokens. Bytes nunca ficam fora do vocabulário; uma lista fixa de palavras sim. A codificação por pares de bytes interpola entre os extremos.](../img/mdl-rnn-granularity-spectrum.svg)

<!--en:8f882c15-->
### De Tokens a Índices

<!--en:b40f45a7-->
Antes de passar às subpalavras, vamos concluir o pipeline clássico, que várias seções posteriores do livro ainda utilizam. Como redes neurais operam sobre índices inteiros em vez de strings, pipelines de caracteres e de palavras apoiam-se em um objeto de *vocabulário* que atribui a cada token distinto um índice, ordenado do mais frequente ao menos frequente, e mapeia tokens não vistos para um item reservado `<unk>`. Tokens raros que ocorrem menos de `min_freq` vezes também podem ser podados para manter o vocabulário compacto, recaindo igualmente em `<unk>`.

<!--en:98b95586-->
Para testar `Vocab`, construímos um vocabulário sobre nossos `tokens` de caracteres, mapeamos os dez primeiros caracteres em `indices` inteiros e os invertemos com `vocab.to_tokens`.

<!--en:30f6b85e-->
O método utilitário `build` empacota todo esse pipeline clássico (pré-processamento, tokenização e indexação) em uma única chamada que retorna o corpus de índices inteiros junto com seu vocabulário.

<!--en:84fad0b7-->
### Texto como Bytes

<!--en:bfad48b9-->
Para interpolar suavemente entre caracteres e palavras, precisamos primeiro de um alfabeto-base capaz de representar qualquer string possível. Os próprios caracteres são surpreendentemente inadequados para esse papel: o Unicode define cerca de 150 000 caracteres entre sistemas de escrita, diacríticos, símbolos matemáticos e emojis, de modo que um vocabulário em nível de caractere deixa de ser pequeno assim que saímos do inglês simples. Tokenizadores modernos descem um nível abaixo. Toda string armazenada em um computador é representada, em última instância, como uma sequência de *bytes* sob uma codificação de caracteres, quase universalmente UTF-8. Como um único byte assume apenas um entre $2^8 = 256$ valores, um vocabulário-base em nível de bytes contém somente 256 símbolos e *jamais* encontra uma entrada fora do vocabulário: qualquer string, em qualquer idioma, com pontuação, código ou erros de digitação, decompõe-se perfeitamente em bytes.

<!--en:0550ea91-->
O UTF-8 alcança essa universalidade por meio de uma codificação de comprimento variável que usa um byte para caracteres ASCII padrão e até quatro bytes para sistemas de escrita e símbolos menos comuns.

<!--en:50447afd-->
O preço desse alfabeto universal é o comprimento da sequência. Nossa novela se expande para quase 180 000 bytes (mais de cinco tokens por palavra) e, como letras acentuadas como “é” exigem dois bytes, caracteres chineses três e emojis quatro, sequências brutas de bytes alongam ainda mais textos fora do inglês. Tudo o que se segue preserva a universalidade dos bytes enquanto comprime as sequências de volta a comprimentos manejáveis.

<!--en:0740b647-->
## Codificação por Pares de Bytes

<!--en:f151afb2-->
### A Regra de Fusão

<!--en:bc4f8f56-->
A codificação por pares de bytes (BPE) surgiu como um esquema de compressão: substitua o par mais frequente de bytes adjacentes por um novo símbolo e repita :cite:`Gage.1994`. :citet:`Sennrich.Haddow.Birch.2015` aplicaram a mesma regra aos caracteres dentro das palavras para obter unidades de subpalavras para tradução automática, e o GPT-2 a trouxe de volta aos bytes brutos :cite:`Radford.Wu.Child.ea.2019`. Essa variante em nível de bytes é a que construímos aqui. Ela começa com os 256 símbolos de byte único e expande seu vocabulário de forma gulosa: a cada iteração, conta cada *par* adjacente de tokens no corpus de treinamento, funde o par mais frequente em um único novo token e repete o processo até que o vocabulário atinja o tamanho desejado. Como cada fusão encurta o corpus exatamente pelo número de ocorrências que substitui, o BPE atua como um algoritmo guloso de compressão cujo vocabulário aprendido forma um dicionário dos fragmentos recorrentes mais comuns do corpus.

<!--en:3b03658c-->
Rastrear o algoritmo à mão torna seu comportamento transparente. Considere um corpus de brinquedo contendo cinco palavras distintas ao longo de oito ocorrências:

<!--en:cd91f443-->
O corpus bruto tem 32 bytes de comprimento. O par adjacente mais frequente é (`u`, `g`), aparecendo seis vezes (dentro de “hug”, “pug” e “hugs”), de modo que a primeira fusão introduz o novo token `ug`. Após substituir `ug` em toda parte, o par adjacente mais frequente passa a ser (`h`, `ug`), e o processo continua:

<!--en:4f534139-->
| passo | par mais frequente | contagem | novo token | comprimento do corpus |

<!--en:1065ebcb-->
| 0    | (início pelos bytes) |       |           | 32            |

<!--en:b22df729-->
| 2    | `h`, `ug`          | 4 (empate) | `hug`   | 22            |

<!--en:100f36fb-->
| 3    | `hug`, `' '`       | 3 (empate) | `'hug '` | 19           |

<!--en:3617e964-->
Observe que os passos 2 e 3 envolvem empates: (`ug`, `' '`) também aparece quatro vezes no passo 2, enquanto (`' '`, `p`) e (`' '`, `hug`) também aparecem três vezes no passo

<!--en:a5f32a6e-->
3. Seguindo a convenção padrão, desempatamos em favor do par que ocorre primeiro no corpus.

<!--en:3b721bca-->
Duas propriedades importantes emergem diretamente desse rastreamento. Primeiro, as fusões se compõem hierarquicamente: como `hug` é formado a partir de `h` e `ug`, o vocabulário aprendido define uma *árvore de fusão* sobre o alfabeto de bytes (:numref:`fig_merge_tree`), permitindo segmentar qualquer texto inédito ao reproduzir as fusões aprendidas. A palavra “hugs”, por exemplo, divide-se de forma limpa em `hug` e `s`, enquanto a palavra rara “bun” permanece como três bytes brutos — qualquer substring não tocada pelas fusões aprendidas simplesmente recai em bytes individuais. Segundo, note que o passo 3 fundiu uma palavra com seu *espaço à direita*. Embora um espaço à direita seja inofensivo por si só, nada impede que fusões subsequentes anexem também o início da palavra seguinte. Em um corpus real, o BPE sem restrições cria facilmente tokens com múltiplas palavras, defeito que corrigimos em seguida.

<!--en:45609f10-->
![As três primeiras fusões aprendidas no corpus de brinquedo formam uma árvore sobre o alfabeto de bytes. Textos novos reutilizam a árvore: “hugs” vira dois tokens, enquanto fragmentos não vistos recaem em bytes.](../img/mdl-rnn-merge-tree.svg)

<!--en:869d223f-->
### Implementação

<!--en:a3e669f7-->
Implementamos o algoritmo BPE em três partes concisas. Primeiro, a classe `BPETokenizer` armazena o estado do tokenizador: os identificadores de tokens de 0 a 255 representam bytes brutos, e cada fusão aprendida recebe o próximo identificador inteiro disponível, de modo que os identificadores também funcionam como *ordens de fusão* (um identificador menor indica uma fusão anterior). O dicionário `merges` mapeia cada par fundido de identificadores para seu novo identificador, enquanto `vocab` mapeia cada identificador para sua sequência de bytes correspondente. Os argumentos `pattern` e `specials`, junto com `byte_ids`, entram em cena mais adiante nesta seção e podem ser ignorados por ora. Importamos também o pacote `regex`, uma extensão do módulo padrão `re` do Python que oferece suporte a classes de caracteres Unicode (como `\p{L}` para qualquer letra) necessárias na pré-tokenização.

<!--en:13755e1e-->
Tanto o treinamento quanto a codificação dependem de uma única operação central: substituir cada ocorrência de um par-alvo de identificadores adjacentes pelo identificador de seu token fundido. A função auxiliar `_merge` percorre da esquerda para a direita, gravando `new_id` e avançando duas posições sempre que `pair` coincide, ou copiando um único identificador caso contrário. Consequentemente, na string `aaa`, o par (`a`, `a`) é substituído uma vez à esquerda em vez de com sobreposição.

<!--en:83cbadc7-->
O treinamento repete o mesmo laço que rastreamos à mão: contar todos os pares adjacentes, fundir o par mais frequente em toda parte e registrar a regra resultante. Assim como no rastreamento manual, empates são resolvidos em favor do par visto primeiro — exatamente o comportamento de `max` em Python. Uma otimização prática é armazenar trechos de texto idênticos apenas uma vez, ponderando suas contagens de pares pela frequência do trecho no corpus. Antes da pré-tokenização, o corpus inteiro é um único trecho com peso 1; depois que a pré-tokenização divide o texto em palavras, uma palavra comum é processada uma única vez em vez de milhares de vezes. Treinadores de BPE em produção vão além, atualizando as contagens de pares incrementalmente ao redor de cada fusão; aqui simplesmente recontamos após cada passo, trocando velocidade por clareza.

<!--en:99666d17-->
Treinar `BPETokenizer` por três fusões (`vocab_size=256 + 3`) em nosso corpus de brinquedo e inspecionar `toy_tok.merges` reproduz os três passos de fusão do nosso rastreamento manual acima:

<!--en:1e377853-->
### Codificando e Decodificando

<!--en:42f1fc34-->
O treinamento produz uma tabela de fusões. Para *codificar* um texto novo, partimos de seus bytes UTF-8 brutos e fundimos repetidamente o par adjacente de menor ordem de fusão até que nenhum par adjacente conste na tabela. Observe que a codificação consulta apenas as ordens de fusão — jamais as contagens do corpus — sendo, portanto, uma função pura da tabela aprendida: **o tokenizador é completamente definido por suas ordens de fusão**. Aplicar primeiro a fusão de menor ordem refaz fielmente o treinamento, pois cada fusão de treinamento foi aprendida sobre um texto no qual todas as fusões anteriores já haviam sido aplicadas (propriedade formalizada nos exercícios). A decodificação é ainda mais simples: cada identificador de token mapeia diretamente para uma sequência de bytes, bastando concatenar os bytes e decodificá-los como UTF-8, usando `errors='replace'` para que qualquer sequência de bytes parcial ou malformada emitida por um modelo generativo se degrade de forma controlada em vez de lançar uma exceção.

<!--en:042232d7-->
No tokenizador de brinquedo, a codificação coincide com nosso rastreamento manual e a decodificação recupera a string original sem perdas.

<!--en:c8647434-->
### Treinando em The Time Machine

<!--en:7bc2c991-->
Para ver o que o BPE aprende em prosa real, nós o treinamos em *The Time Machine*. Como listas de tokens e trechos gerados frequentemente ultrapassam a largura de uma página impressa, definimos primeiro uma pequena função auxiliar de impressão que quebra linhas longas de forma organizada para uso aqui e no restante do livro.

<!--en:ad3d29b1-->
Treinamos agora um vocabulário de 1024 tokens diretamente no texto bruto e não normalizado da novela. As primeiras fusões capturam pares comuns de letras, ao passo que as últimas montam palavras inteiras da prosa de Wells. Note, porém, que um dos tokens na amostra codificada abaixo é o composto de duas palavras `"Time Traveller "`, com espaços e tudo — um artefato que examinamos a seguir.

<!--en:892969d4-->
Quão mais curta uma sequência se torna à medida que ampliamos o vocabulário? Como as fusões são numeradas na ordem exata em que são aprendidas, qualquer vocabulário BPE menor é um *prefixo* de um maior treinado no mesmo corpus: reter apenas as fusões com identificador estritamente menor que $|\mathcal{V}|$ reproduz exatamente o tokenizador que obteríamos ao interromper o treinamento no tamanho $|\mathcal{V}|$. Uma única execução de treinamento nos permite, portanto, varrer tamanhos de vocabulário de 256 até 4096. Abaixo, medimos a compressão em bytes por token nos primeiros 10 000 caracteres da novela (o Exercício :exref:`ex_text-sequence-pretok-ablation` avalia texto retido).

<!--en:6b224def-->
Cada duplicação do vocabulário proporciona um ganho aproximadamente constante de compressão, de modo que o número de bytes por token cresce de forma aproximadamente logarítmica com o tamanho do vocabulário. Esse escalonamento decorre diretamente da regra gulosa de fusão: fusões iniciais como `"e "`, `"th"` e `"d "` colapsam milhares de ocorrências cada uma, ao passo que a 4000ª fusão colapsa apenas um punhado. Devemos ter cuidado, porém, para não extrapolar essa curva cegamente para vocabulários de produção de 50 000 a 200 000 tokens. A extremidade superior do nosso gráfico é favorecida porque avaliamos no mesmo texto usado para treinar o tokenizador, onde um vocabulário de 4096 tokens memorizou palavras e expressões específicas de *The Time Machine*. Em prosa geral em inglês, vocabulários de produção alcançam tipicamente de quatro a cinco bytes por token — cerca de um token por palavra — como verificamos abaixo, dedicando sua capacidade extra a palavras mais raras, código-fonte e (em vocabulários multilíngues como `o200k_base`) outros idiomas.

<!--en:9a635a30-->
### Pré-Tokenização

<!--en:dfebb894-->
O composto `"Time Traveller "` está longe de ser um caso isolado. Ao lado de fragmentos genuínos de palavras, nosso tokenizador sem restrições acumula dezenas de tokens que atravessam fronteiras de palavras:

<!--en:d2f34409-->
Embora fusões de múltiplas palavras como `"of the "` ajudem a comprimir o texto de treinamento, elas formam compostos frágeis: consomem posições do vocabulário com expressões fixas enquanto fragmentam a evidência estatística de suas palavras constituintes (já que `"of"` passa a aparecer espalhada por muitos tokens distintos). Todo tokenizador BPE de produção insere, portanto, uma etapa de *pré-tokenização* antes das fusões. Uma expressão regular divide primeiro a string de entrada em trechos, e o BPE é treinado e aplicado estritamente *dentro* de cada trecho, de modo que as fusões jamais cruzem fronteiras entre trechos. O padrão do GPT-2 :cite:`Radford.Wu.Child.ea.2019`, armazenado como `BPETokenizer.GPT2_PATTERN`, consiste em cinco ramos:

<!--en:9c18fa5f-->
Esse padrão codifica três convenções deliberadas: cada palavra retém seu *espaço à esquerda* (`" the"` em vez de `"the "`), de modo que o espaçamento acompanha a própria palavra; letras, dígitos e sinais de pontuação são separados em trechos distintos para que números e símbolos nunca se fundam às palavras; e contrações comuns do inglês são isoladas como trechos independentes.

<!--en:d9fa855a-->
Ativar a pré-tokenização exige apenas passar `pattern` para `BPETokenizer`; a :numref:`fig_pretok_pipeline` ilustra o pipeline completo do texto bruto aos identificadores de tokens. Em comparação com a execução sem restrições, todos os compostos que cruzavam fronteiras desaparecem, liberando essas posições do vocabulário para palavras completas acompanhadas de seu espaço à esquerda. As primeiras fusões passam a anexar letras frequentes a espaços à esquerda (`" t"`, `" a"`) ou a unir pares comuns de letras (`"he"`, `"in"`).

<!--en:024dd1ef-->
![Pré-tokenização em ação em uma frase real. A expressão regular corta primeiro o texto em trechos: palavras com seu espaço à esquerda, sequências de dígitos e pontuação. As fusões do BPE são então aplicadas dentro de cada trecho e jamais cruzam suas fronteiras.](../img/mdl-rnn-pretokenization-pipeline.svg)

<!--en:0d1dd5e3-->
## Tokens Especiais

<!--en:613a6f50-->
Pipelines de treinamento e de serviço também exigem um pequeno conjunto de tokens de controle que carregam significado para a *infraestrutura*, e não para o texto em si: `<pad>` preenche sequências mais curtas até um comprimento comum de lote, `<bos>` marca o início de uma sequência e `<eos>` permite ao modelo sinalizar que a geração terminou (os decodificadores da :numref:`sec_decoding` o monitoram como sinal de parada). Nosso `BPETokenizer` posiciona esses identificadores especiais *acima* da faixa do BPE — um invariante deliberado de segurança que garante que texto comum jamais seja codificado acidentalmente como um token especial. Caso contrário, qualquer documento ou mensagem de usuário contendo os caracteres literais `"<eos>"` poderia injetar um sinal de controle diretamente no fluxo de entrada do modelo, um vetor clássico de *injeção de prompt* no qual texto não confiável do usuário é interpretado como instrução de sistema. Assim, nosso método `encode` trata strings de tokens especiais como bytes comuns, a menos que o chamador passe explicitamente `allow_special=True`, espelhando a proteção `allowed_special` de `tiktoken` (que lança um erro por padrão).

<!--en:3e924bc0-->
## Tokenizadores na Prática

<!--en:13fb945d-->
### A Tabela de Ordens de um Tokenizador de Produção

<!--en:e91f65e7-->
A maioria dos modelos de linguagem amplamente implantados, incluindo a família GPT e o Llama a partir da versão 3, apoia-se em tokenizadores BPE em nível de bytes construídos exatamente nesses moldes, apenas treinados em corpora imensamente maiores. O tokenizador do GPT-2 :cite:`Radford.Wu.Child.ea.2019` é armazenado de forma compacta como uma tabela de consulta que mapeia a sequência de bytes de cada token para sua ordem de fusão, acompanhada da regex de pré-tokenização e do registro de tokens especiais; não há nenhuma rede neural dentro dele. (Outras famílias de subpalavras, como WordPiece ou Unigram, armazenam adicionalmente regras de normalização de texto ou probabilidades de tokens usadas para escolher entre segmentações concorrentes.) A biblioteca `tiktoken` da OpenAI distribui diretamente a tabela de ordens do GPT-2. Abaixo, inspecionamos os elementos bem na fronteira entre bytes individuais e fusões aprendidas — observando que o sublinhado inicial em `_mergeable_ranks` indica um atributo interno cujo nome pode mudar entre versões da biblioteca.

<!--en:0c9ba6a8-->
As ordens de 0 a 255 correspondem aos bytes individuais em uma ordem permutada (o GPT-2 lista primeiro os caracteres ASCII imprimíveis), seguidas da ordem 256 em diante pelas fusões aprendidas na ordem de treinamento — exatamente a mesma organização do nosso `BPETokenizer`. De modo notável, as quatro primeiras fusões do GPT-2 aprendidas a partir de 40 gigabytes de texto da web (`" t"`, `" a"`, `"he"` e `"in"`) são idênticas às quatro primeiras fusões que `bpe` aprendeu a partir de uma única novela do século XIX, refletindo a estabilidade dos padrões de caracteres mais frequentes do inglês.

<!--en:587543e0-->
### Verificando Nossa Implementação

<!--en:74a96cb3-->
Como um tokenizador BPE é completamente especificado por sua tabela de ordens, podemos carregar as ordens publicadas do GPT-2 diretamente em nosso próprio codificador `BPETokenizer`. Cada ordem torna-se um identificador de token, e os 256 elementos de byte único definem a permutação de bytes. Como a tabela publicada registra apenas os bytes finais de cada token em vez do par de pais que o formou, reconstruímos cada par de fusão reproduzindo todas as fusões de ordem inferior sobre os bytes do token até restarem exatamente duas partes. Os detalhes de reconstrução abaixo podem ser lidos rapidamente; o ponto essencial é a célula de verificação a seguir.

<!--en:0b549eb7-->
Em um parágrafo de teste que mistura prosa, números, caracteres acentuados, símbolos monetários e um emoji, nosso codificador coincide com `tiktoken` token por token — uma asserção verificada automaticamente sempre que este livro é compilado.

<!--en:46a264d8-->
Quão bem grandes vocabulários de produção comprimem *The Time Machine*? Abaixo, comparamos nosso tokenizador de 1024 tokens com o vocabulário de 50 257 tokens do GPT-2 e com `o200k_base`, o vocabulário de cerca de 200 000 tokens usado pelo GPT-4o.

<!--en:8fb08157-->
Mesmo sendo de 50 a 200 vezes menor, nosso vocabulário alcança cerca de dois terços da taxa de compressão deles porque foi treinado especificamente nessa novela. Como qualquer modelo estatístico, um tokenizador é um modelo de compressão de sua distribuição de treinamento e tem melhor desempenho em textos semelhantes ao corpus a partir do qual foi construído.

<!--en:08b3018d-->
### Fertilidade, Dígitos e Tokens de Falha

<!--en:d678a6cb-->
O número médio de tokens que um tokenizador gasta por palavra em determinado idioma é conhecido como sua *fertilidade*. Como o tokenizador do GPT-2 foi treinado principalmente em texto da web em inglês, traduzir exatamente a mesma frase para três idiomas produz contagens de tokens drasticamente diferentes:

<!--en:643966f8-->
Sob o tokenizador do GPT-2, uma palavra grega consome cerca de sete tokens (cada letra grega ocupa dois bytes UTF-8 e pouquíssimas fusões gregas foram aprendidas), em comparação com cerca de um token por palavra em inglês. Consequentemente, uma janela de contexto de 1024 tokens comporta cerca de 900 palavras em inglês, mas apenas cerca de 140 palavras em grego, tornando a inferência ao mesmo tempo mais lenta e mais cara para usuários de outros idiomas. Em contrapartida, o vocabulário multilíngue `o200k_base` reduz a fertilidade do grego para cerca de dois tokens por palavra.

<!--en:acbdc9fa-->
Os números revelam como detalhes sutis de tokenização remodelam o que um modelo precisa aprender. Enquanto o GPT-2 divide sequências de dígitos onde quer que o BPE tenha descoberto fragmentos frequentes, tokenizadores mais recentes limitam trechos de dígitos a três caracteres durante a pré-tokenização para tornar a segmentação mais uniforme:

<!--en:9877d26f-->
Mesmo assim, nenhuma das duas segmentações se alinha às colunas da aritmética posicional, que agrupa dígitos da direita para a esquerda em unidades, dezenas e centenas. Sob um limite de três dígitos da esquerda para a direita, `"12345678"` divide-se em `"123"`, `"456"` e `"78"`, forçando o modelo de linguagem a propagar o “vai um” através de fronteiras desalinhadas. Esse descompasso é um fator bem conhecido nos erros aritméticos de modelos de linguagem e ajuda a explicar por que inserir separadores de milhar explícitos (`"12,345,678"`) pode facilitar tarefas numéricas.

<!--en:f40d0a75-->
Por fim, um item do vocabulário só é tão confiável quanto a exposição que o modelo teve a ele durante o treinamento. Os primeiros vocabulários do GPT-2 e do GPT-3 incluíam tokens como `" SolidGoldMagikarp"` — um nome de usuário do Reddit que aparecia com frequência suficiente no corpus de treinamento do *tokenizador* para ganhar uma fusão dedicada, mas estava praticamente ausente dos dados de pré-treinamento do *modelo de linguagem*. Tal *token de falha* (glitch token) ainda pode ser produzido a partir de prompts de usuários mesmo que seu vetor de embedding quase não tenha recebido atualizações de gradiente; instados a repeti-lo, os primeiros modelos frequentemente respondiam com evasivas ou palavras sem relação.

<!--en:30ac03ff-->
## Resumo

<!--en:59f62e29-->
Um tokenizador faz a ponte entre o texto bruto e as sequências de inteiros consumidas pelas redes neurais. O tamanho de seu vocabulário governa uma contrapartida central entre o comprimento da sequência e o tamanho da camada de saída, enquanto vocabulários fixos de palavras falham adicionalmente diante de palavras inéditas. O BPE em nível de bytes parte dos 256 símbolos de byte único, eliminando por completo entradas fora do vocabulário, e funde de forma gulosa os pares adjacentes mais frequentes de tokens até atingir o tamanho-alvo de vocabulário. Como a codificação reproduz as fusões aprendidas estritamente por ordem de prioridade, apenas a tabela de fusões já define o tokenizador. Na prática, uma regex de pré-tokenização impede que fusões cruzem fronteiras de palavras, e tokens especiais de controle recebem identificadores acima da faixa do BPE para que texto comum não possa sintetizá-los. O tokenizador de produção do GPT-2 segue exatamente essa construção em escala maior, e nossa implementação o reproduz token por token; sua fertilidade variável entre idiomas, suas peculiaridades na divisão de dígitos e seus tokens de falha são todos consequências diretas de seus dados de treinamento e de suas regras de fusão. Na próxima seção, passamos a modelar as sequências de tokens que um tokenizador produz.

<!--en:2294243a-->
## Exercícios

<!--en:055c6be0-->
1. **Codificação por ordem.** Suponha que um `BPETokenizer` com `vocab_size=258` tenha aprendido exatamente duas fusões: (`b`, `c`) com identificador 256 e, em seguida, (`a`, `b`) com identificador 257. A *regra de ordem* de `_encode_chunk` aplica sempre a fusão aplicável de menor ordem. A *regra mais à esquerda* funde sempre o par adjacente mais à esquerda que consta na tabela de fusões.
    1. Segmente a string “abc” sob cada uma das duas regras.
    1. Indique a segmentação que toda ocorrência de “abc” no corpus de treinamento tinha ao final do treinamento e diga qual regra concorda com ela.

<!--en:01946aa2-->
1. [code] **Ida e volta com tokens especiais.** A :numref:`subsec_special-tokens` posiciona os tokens especiais acima da faixa de identificadores do BPE para que texto comum jamais os produza. Construa um `BPETokenizer` cujo argumento `specials` adicione um separador de documentos `<sep>` aos três padrões e treine-o em `raw_text`. Seja `x` dois documentos curtos unidos por `<sep>`.
    1. Codifique `x` uma vez com e outra vez sem `allow_special=True`, e verifique que ambas as sequências de identificadores decodificam para `x`.
    1. Recodifique o texto decodificado uma vez com `allow_special=True` e outra vez sem ele. Qual das duas sequências de identificadores do subitem anterior cada recodificação reproduz? Indique o que isso implica para um pipeline que decodifica a saída de um modelo e depois realimenta o texto como entrada.
    1. `tiktoken` lança um erro quando uma string especial aparece em um texto que não tem permissão para contê-la, ao passo que `encode` trata a string como bytes comuns. Dê uma situação na qual cada política é preferível.

    *Adaptado de Andrej Karpathy, [minbpe](https://github.com/karpathy/minbpe/blob/master/exercise.md), Passo 4.*

<!--en:201710d9-->
1. [code] **Agrupamento de dígitos.** Tokenize os prompts de adição “1234+5678=”, “1234+567=” e “567+678=” e suas somas “6912”, “1801” e “1245” com as codificações `gpt2` e `o200k_base` de `tiktoken`, explicitando as fronteiras de tokens de cada número.
    1. Sob o limite de três dígitos de `o200k_base`, rotule cada token numérico com as ordens posicionais (unidades, dezenas, centenas, milhares) que ele cobre. Para cada prompt, indique se os tokens em posições correspondentes das duas parcelas e da soma cobrem as mesmas ordens posicionais. Explique o que dá errado para um modelo que soma token por token quando isso não acontece.
    1. Proponha uma regra de pré-tokenização que alinhe os tokens às ordens posicionais e aponte uma desvantagem de sua regra.

<!--en:3f0c9434-->
1. **Tokens de falha.** A :numref:`subsec_fertility-digits-glitch` atribui um token de falha a uma string que era frequente no corpus de treinamento do tokenizador, mas rara no do modelo de linguagem.
    1. Por que a regra de fusão de `BPETokenizer.train` transforma tal string em um único token em vez de vários fragmentos, e qual papel a pré-tokenização desempenha na delimitação da extensão desse token?
    1. Proponha um teste que sinalize tokens de falha dados a tabela de embeddings treinada e o corpus de treinamento do modelo, e indique o que cada uma das duas entradas contribui.

<!--en:8a0696c5-->
1. [code] **Ablação da pré-tokenização.** ● Divida `raw_text` em seus primeiros 90% e seus últimos 10%. Na primeira parte, treine dois tokenizadores de 4096 tokens que diferem apenas no padrão: um sem padrão, como `big` foi treinado, e outro com `BPETokenizer.GPT2_PATTERN`.
    1. Liste os 20 tokens mais longos aprendidos por cada tokenizador e marque aqueles que abrangem mais de uma palavra.
    1. Meça qual dos dois comprime melhor a primeira parte e explique o resultado em termos da regra de fusão.
    1. Meça os bytes por token de ambos os tokenizadores nos últimos 10%. Qual tokenizador perde a maior fração de sua compressão nesse texto retido, e qual o comprime melhor? Relacione ambas as respostas aos tokens que você listou.
   :exlabel:`ex_text-sequence-pretok-ablation`

<!--en:a79a5e6c-->
[Discussões](https://d2l.discourse.group/t/115)

<!--en:72fc827f-->
[Discussões](https://d2l.discourse.group/t/3857)

<!--en:2e3bf10e-->
[Discussões](https://d2l.discourse.group/t/3858)

<!--en:68c9fff8-->
[Discussões](https://d2l.discourse.group/t/18011)

<!--en:b880710c-->
De Texto a Tokens<br>**caracteres vs. palavras · bytes UTF-8 · codificação por pares de bytes (BPE) · árvores de fusão · pré-tokenização por regex · tokens especiais · tokenizadores de produção**

<!--en:c5df1d38-->
::: {.slide title="Por Que a Tokenização É Parte Integrante do Modelo"}

<!--en:687ed302-->
[Motivação e Modelo Mental Central]{.kicker}

<!--en:6c0bcf33-->
- **Custo de parâmetros de embedding e de saída:** cada token em $\mathcal{V}$ ocupa uma linha em $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ e uma coluna em $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$ ($89\%$ dos parâmetros da nossa RNN da §{sec_rnn}).

<!--en:765544b8-->
- **Horizonte efetivo de contexto ($T$):** dividir *The Time Machine* em caracteres produz $173{,}428$ passos de tempo, forçando a concordância sujeito–verbo a atravessar dezenas de atualizações recorrentes.

<!--en:4625272f-->
- **Robustez em vocabulário aberto:** dividir em $32{,}775$ palavras inteiras ($4{,}579$ tipos) falha diante de qualquer palavra não vista (*fora do vocabulário*, OOV) no teste; o BPE de subpalavras interpola com zero OOVs.

<!--en:43257b51-->
::: {.slide title="Ingerindo e Normalizando The Time Machine"}

<!--en:ddf983e8-->
[Pipeline do Corpus]{.kicker}

<!--en:f0ecf98e-->
Nosso corpus de trabalho é *The Time Machine*, de H. G. Wells (~30 000 palavras, 178 979 bytes UTF-8). Pipelines clássicos de caracteres/palavras normalizam o texto de forma agressiva, ao passo que nosso tokenizador BPE em nível de bytes processa `raw_text` sem perdas:

<!--en:87e5f770-->
::: {.slide title="Ingerindo e Normalizando The Time Machine (cont.)"}

<!--en:ddf983e8-2-->
[Pipeline do Corpus]{.kicker}

<!--en:25194be8-->
**Por que a normalização agressiva é frágil:** remover caracteres não ASCII e converter tudo para minúsculas (`re.sub('[^A-Za-z]+', ' ', text).lower()`) apaga pontuação, números, sintaxe de código e distinções de nomes próprios (*“Bill”* vs. *“bill”*).

<!--en:be62a7e9-->
::: {.slide title="A Contrapartida de Granularidade: Caracteres vs. Palavras"}

<!--en:b4667169-->
[Dois Extremos do Espectro]{.kicker}

<!--en:07ad7c79-->
A tokenização em nível de caractere e a em nível de palavra ocupam extremos opostos da curva de contrapartida entre o tamanho do vocabulário $|\mathcal{V}|$ e o comprimento de sequência do corpus $T$:

<!--en:4a151020-->
- **Caracteres ($|\mathcal{V}| = 27$, $T = 173{,}428$):** camada de saída minúscula e nenhuma letra ASCII desconhecida, mas sequências $5.3\times$ mais longas nas quais tokens individuais quase não carregam significado semântico.

<!--en:2ee31384-->
- **Palavras ($|\mathcal{V}| = 4{,}579$, $T = 32{,}775$):** sequências compactas com tokens semanticamente ricos, mas flexões (*“traveller”*, *“travellers”*, *“travelled”*) fragmentam as contagens e palavras novas no teste ficam fora do vocabulário (OOV).

<!--en:9435dd87-->
::: {.slide title="Indexação Clássica: Vocab e o Recurso `<unk>`"}

<!--en:dd7219fe-->
[Vocabulários Clássicos de Palavras e Caracteres]{.kicker}

<!--en:3bf46470-->
- **O colapso em `<unk>`:** mapear toda palavra rara (`< min_freq`) ou não vista para o índice `0 (<unk>)` apaga radicais morfológicos e impõe uma penalidade explícita de soletração por caracteres durante a avaliação (§{sec_language-model}).

<!--en:004dc7d1-->
::: {.slide title="Bytes UTF-8: Um Alfabeto-Base Universal de 256 Símbolos"}

<!--en:9629dbf7-->
[Texto como Bytes]{.kicker}

<!--en:60b487f9-->
- **Garantia de zero OOV:** como um byte assume $2^8 = 256$ valores, qualquer string em qualquer escrita, código ou emoji se decompõe sem perdas nos IDs `0..255`.

<!--en:6bfa9556-->
- **Largura variável em bytes:** o UTF-8 gasta 1 byte em ASCII, 2 em diacríticos latinos/grego, 3 em CJK e 4 em emojis ($178{,}979$ bytes ao longo da novela).

<!--en:49380f49-->
::: {.slide title="Codificação por Pares de Bytes (BPE): Fusão Gulosa de Pares"}

<!--en:8c1c33a5-->
[O Algoritmo BPE]{.kicker}

<!--en:015fa25a-->
- **Compressão gulosa iterativa (Sennrich et al., 2016):** comece pelos 256 tokens de byte único (`0..255`). Em cada passo, conte todos os pares adjacentes de tokens, funda o par mais frequente em um novo ID de token (`256, 257, ...`) e repita até atingir $|\mathcal{V}|$.

<!--en:bb1a1b0b-->
- **Redução do comprimento do corpus:** substituir um par de contagem $c$ em todas as ocorrências encurta a sequência de treinamento em $c$ tokens (menos auto-sobreposições em repetições como `'aaa'`).

<!--en:6c684c8a-->
- **IDs de tokens como ordens de prioridade de fusão:** como os IDs são atribuídos sequencialmente (`256, 257, ...`), o ID inteiro de um token registra a ordem exata em que sua fusão foi aprendida.

<!--en:9ec3102d-->
::: {.slide title="Árvores Hierárquicas de Fusão e Recuo para Bytes"}

<!--en:82d8ec4e-->
[Generalização em Subpalavras]{.kicker}

<!--en:29e155ff-->
Como fusões posteriores combinam tokens criados por fusões anteriores (`'h'` + `'ug'` $\to$ `'hug'`), um vocabulário BPE treinado define uma coleção de **árvores binárias de fusão** enraizadas nos 256 bytes brutos:

<!--en:0682a310-->
- **Composição morfológica:** em texto inédito ou flexionado, `"hugs"` reproduz a fusão 1 (`u`+`g` $\to$ `ug`) e a fusão 2 (`h`+`ug` $\to$ `hug`), segmentando-se de forma limpa em radical + sufixo `[b'hug', b's']`.

<!--en:121714ff-->
- **Recuo gracioso para bytes:** a palavra rara `"bun"` não compartilha fusões aprendidas, permanecendo como três tokens individuais de byte `[b'b', b'u', b'n']` em vez de colapsar em `<unk>`.

<!--en:0ad0d1d2-->
::: {.slide title="Implementando o Passo de Fusão de Pares da Esquerda para a Direita"}

<!--en:c8bf2621-->
[Implementação do Zero]{.kicker}

<!--en:c737813e-->
O treinamento e a codificação do BPE compartilham uma única primitiva, `_merge(ids, pair, new_id)`:

<!--en:42fa0a88-->
- **Semântica sem sobreposição da esquerda para a direita:** sempre que `(ids[i], ids[i + 1]) == pair`, anexamos `new_id` e avançamos por `i += 2`; assim, em `[a, a, a]`, fundir `(a, a)` produz `[aa, a]` em vez de pares sobrepostos.

<!--en:1b4a0f4f-->
- **Organização de estado em `BPETokenizer`:** `self.vocab` mapeia cada ID `0..vocab_size-1` para sua sequência bruta de `bytes` (`vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]`), enquanto `self.merges` mapeia `(id_a, id_b) -> new_id`.

<!--en:b840324c-->
::: {.slide title="Treinando BPE com Trechos Ponderados por Frequência"}

<!--en:c8bf2621-2-->
[Implementação do Zero]{.kicker}

<!--en:fb8b38f2-->
Para treinar `vocab_size - 256` fusões, contabilizamos trechos pré-tokenizados únicos uma só vez via `collections.Counter` e ponderamos cada par adjacente dentro de um trecho pela frequência `w` desse trecho no corpus:

<!--en:f9185cbd-->
**Por que desduplicar trechos?** Depois que a pré-tokenização por regex divide o corpus em trechos de palavras, uma palavra frequente como `" the"` aparece milhares de vezes; ponderar as contagens de pares pela frequência `w` do trecho processa `" the"` uma única vez por iteração em vez de milhares de vezes.

<!--en:be5e8c60-->
::: {.slide title="Codificando Texto Novo Estritamente pela Ordem de Fusão"}

<!--en:c7da86fb-->
[Mecânica de Codificação e Decodificação]{.kicker}

<!--en:6921f43a-->
::: {.slide title="Codificando Texto Novo Estritamente pela Ordem de Fusão (cont.)"}

<!--en:c7da86fb-2-->
[Mecânica de Codificação e Decodificação]{.kicker}

<!--en:fa0e51df-->
Para codificar um trecho arbitrário de bytes, `_encode_chunk` funde repetidamente o par adjacente de **menor ordem de fusão** (menor `new_id`) até que nenhum par adjacente apareça em `self.merges`:

<!--en:c7394c96-->
- **A tabela de fusões é o tokenizador:** a codificação nunca consulta contagens do corpus — apenas ordens de fusão.

<!--en:28a64250-->
- **Por que a ordem de prioridade é obrigatória:** durante o treinamento, a fusão $r$ foi aprendida sobre sequências nas quais todas as fusões $< r$ *já* haviam sido esgotadas; aplicar primeiro o par de menor ordem refaz fielmente o treinamento.

<!--en:a658ca52-->
::: {.slide title="O Que o BPE sem Restrições Aprende na Novela de Wells"}

<!--en:27c2d927-->
[Comportamento Empírico em Prosa]{.kicker}

<!--en:e3ed9e4d-->
Treinar um vocabulário BPE de 1024 tokens ($1024 - 256 = 768$ fusões) diretamente no texto bruto de *The Time Machine* revela uma progressão clara de bigramas frequentes até palavras específicas do domínio:

<!--en:215f957a-->
- **Primeiras fusões (`256..263`):** pares comuns de letras em inglês e terminações com espaço à direita (`b'e '`, `b'th'`, `b't '`, `b'in'`, `b'd '`, `b'er'`).

<!--en:03b4d7c7-->
- **Últimas fusões (`1016..1023`):** radicais e palavras inteiras com seu espaço à direita (`b'ering '`, `b'door'`, `b'after '`).

<!--en:8fb6d105-->
- **Observe a falha:** o token `[b'Time Traveller ']` fundiu duas palavras separadas e um espaço à direita em um único item do vocabulário.

<!--en:eebc07b5-->
::: {.slide title="Escalonamento Logarítmico da Compressão com o Tamanho do Vocabulário"}

<!--en:9401b14d-->
[Compressão vs. Capacidade do Vocabulário]{.kicker}

<!--en:e577d933-->
Como o BPE atribui IDs sequencialmente na ordem de treinamento, reter apenas as fusões com ID $< |\mathcal{V}|$ de uma execução de 4096 tokens fornece o tokenizador exato de tamanho $|\mathcal{V}|$:

<!--en:b73e8d96-->
- **Ganho logarítmico a cada duplicação:** traçar bytes UTF-8 por token em função de $\log |\mathcal{V}|$ de $256 \to 4{,}096$ produz uma reta quase perfeita: cada duplicação de $|\mathcal{V}|$ acrescenta cerca de $0.7$–$1$ byte/token.

<!--en:afddaa28-->
- **Contagens marginais decrescentes:** a fusão 256 colapsa milhares de ocorrências de `b'e '`, ao passo que a fusão 4095 colapsa apenas um punhado de ocorrências.

<!--en:136b7699-->
- **Ressalva de sobreajuste no domínio:** avaliar no texto de treinamento favorece valores grandes de $|\mathcal{V}|$, pois 4096 fusões memorizam expressões específicas da novela.

<!--en:15b5ac8f-->
::: {.slide title="Por Que o BPE sem Restrições Vaza entre Fronteiras de Palavras"}

<!--en:46fc583e-->
[A Motivação da Pré-Tokenização]{.kicker}

<!--en:17deb797-->
Sem restrições de fronteira, 78 das 768 fusões aprendidas em nosso vocabulário de 1024 tokens atravessam um espaço interno unindo múltiplas palavras:

<!--en:d8434300-->
- **Por que tokens de múltiplas palavras prejudicam a generalização:** posições gastas com `'of the '`, `'in the '` e `'to the '` não podem representar palavras de conteúdo, e a palavra `"of"` fica fragmentada em dezenas de IDs de tokens incompatíveis dependendo do que vem depois.

<!--en:b76b3b77-->
::: {.slide title="Por Que o BPE sem Restrições Vaza entre Fronteiras de Palavras (cont.)"}

<!--en:46fc583e-2-->
[A Motivação da Pré-Tokenização]{.kicker}

<!--en:ab94b41d-->
- **A regex de 5 ramos do GPT-2 (`GPT2_PATTERN`):** separa contrações (`'s`, `'ve`, `'ll`), anexa cada **espaço à esquerda** à sequência seguinte de letras (` ?\p{L}+`) ou de dígitos (` ?\p{N}+`), isola pontuação (` ?[^\s\p{L}\p{N}]+`) e confina as fusões do BPE estritamente *dentro* de cada trecho.

<!--en:d86510d0-->
::: {.slide title="Pipeline de Pré-Tokenização por Regex em BPE de Produção"}

<!--en:ad007263-->
[Resultados do BPE Pré-Tokenizado]{.kicker}

<!--en:6abd8e1e-->
Passar `pattern=BPETokenizer.GPT2_PATTERN` elimina todos os compostos que cruzavam fronteiras e realoca essas posições do vocabulário para palavras completas com espaço à esquerda:

<!--en:d6fbb701-->
- **Zero cruzadores de fronteira:** `len(crossers)` cai de $78 \to 0$, dando lugar a tokens limpos de palavras inteiras como `' Traveller'`, `' Machine'` e `' Morlocks'`.

<!--en:333fda5b-->
- **Convenção de espaço à esquerda:** as primeiras fusões tornam-se `b' t'`, `b' a'`, `b'he'`, `b'in'` — anexando o espaço precedente ao início da palavra para que a decodificação nunca precise inserir espaços de forma heurística.

<!--en:75138c95-->
::: {.slide title="Tokens Especiais de Controle e Segurança contra Injeção de Prompt"}

<!--en:9df4157a-->
[Invariantes de Infraestrutura e Segurança]{.kicker}

<!--en:8d2eebaa-->
- **Isolamento de IDs acima das fusões do BPE:** tokens especiais (`<pad>`, `<bos>`, `<eos>`) ficam nos IDs `1024..1026`, de modo que fusões comuns de bytes jamais conseguem sintetizar um ID de controle.

<!--en:43015c2e-->
- **Proteção explícita `allow_special`:** por padrão (`allow_special=False`), `"<bos>"` é codificado como 5 bytes ASCII literais `[60, 98, 111, 115, 62]`, bloqueando a injeção de tokens de controle via prompt.

<!--en:8f43cf9f-->
::: {.slide title="Por Dentro da Tabela de Ordens de Produção do GPT-2 (tiktoken)"}

<!--en:d90a67d3-->
[Verificação em Produção]{.kicker}

<!--en:498776e8-->
Tokenizadores BPE em nível de bytes de produção (GPT-2/3/4, Llama 3) não armazenam pesos neurais — apenas um dicionário sequência de bytes $\to$ ordem, a regex de pré-tokenização e o mapa de tokens especiais:

<!--en:f9b081ab-->
- **Estatísticas universais do inglês:** as quatro primeiras fusões do GPT-2 treinadas em 40 GB de WebText (`b' t'`, `b' a'`, `b'he'`, `b'in'` nas ordens `256..259`) são **idênticas** às quatro primeiras fusões que nosso tokenizador aprendeu em uma única novela de 1895.

<!--en:c10788fa-->
- **Paridade exata:** carregar as 50 257 ordens do GPT-2 em `BPETokenizer.from_tiktoken('gpt2')` coincide com `tiktoken` token por token em prosa, decimais, diacríticos, símbolos monetários e emojis.

<!--en:4de4ee11-->
::: {.slide title="Taxas de Compressão no Domínio vs. Gerais de Produção"}

<!--en:1cd90361-->
[Fertilidade entre Tokenizadores e Idiomas]{.kicker}

<!--en:5769150b-->
Comparar nosso tokenizador de 1024 tokens da novela com os vocabulários `gpt2` de 50k e `o200k_base` de 200k (GPT-4o) da OpenAI evidencia a compressão no domínio e a **fertilidade** entre idiomas (tokens por palavra):

<!--en:c1a4e08a-->
- **Adaptação ao domínio:** nosso BPE de 1k no domínio atinge $2.72$ bytes/token — cerca de dois terços da compressão de vocabulários $50\times$ e $200\times$ maiores ($4.06$ e $4.20$ bytes/token).

<!--en:69eb5960-->
- **O imposto multilíngue de fertilidade:** sob o `gpt2` centrado em inglês, o grego exige **$7.33$ tokens/palavra** vs. $1.14$ no inglês ($6.4\times$ menos texto cabe em uma janela fixa de contexto e custo de inferência $6.4\times$ maior); o `o200k_base` multilíngue reduz a fertilidade do grego para $1.89$.

<!--en:f030f707-->
::: {.slide title="Armadilhas: Desalinhamento Posicional e Tokens de Falha"}

<!--en:d4bc3e62-->
[Armadilhas Práticas de Sistemas]{.kicker}

<!--en:474a4782-->
Escolhas na tokenização por subpalavras explicam diretamente duas peculiaridades comportamentais famosas dos grandes modelos de linguagem modernos:

<!--en:dfb80c58-->
- **Aritmética e agrupamento de dígitos da esquerda para a direita:** `o200k_base` limita sequências de dígitos a 3 caracteres da esquerda para a direita, dividindo `"12345678"` em `['123', '456', '78']` — desalinhado com os valores posicionais da direita para a esquerda (`12,345,678`), forçando o transporte do “vai um” através de fronteiras inconsistentes de tokens.

<!--en:373db615-->
- **Tokens de falha (`' SolidGoldMagikarp'`):** quando uma string (como um nome de usuário prolífico do Reddit) é frequente na coleta de treinamento do *tokenizador*, mas filtrada do corpus de pré-treinamento do *modelo de linguagem*, ela ocupa um único ID de token (`43453`) cuja linha de embedding $\mathbf{E}_{43453}$ permanece inicializada aleatoriamente no teste.

<!--en:8e30207a-->
::: {.slide title="Teste de Conceitos: Ordem de Fusão do BPE, Regex e Fertilidade"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:1d1aa995-->
Teste seu entendimento sobre a mecânica de codificação do BPE e a pré-tokenização em produção:

<!--en:1b186310-->
1. **Ordem de prioridade vs. par mais à esquerda:** suponha que um tokenizador BPE tenha aprendido duas fusões em sequência: `('b', 'c') -> 256` (ordem 256) e depois `('a', 'b') -> 257` (ordem 257). Como a string `"abc"` é segmentada sob (a) a regra correta de menor ordem vs. (b) uma regra ingênua do par aplicável mais à esquerda? Qual delas coincide com o final do treinamento?

<!--en:707f2b15-->
2. **Rastreamento da pré-tokenização do GPT-2:** em quais trechos exatos `BPETokenizer.GPT2_PATTERN` divide a frase `"I've got 1234 cats!"` antes de executar as fusões do BPE?

<!--en:f1ba4425-->
3. **Capacidade da janela de contexto:** se um LLM tem uma janela de contexto de 1024 tokens e utiliza o tokenizador `gpt2` (fertilidade em inglês de $1.14$ tokens/palavra, fertilidade em grego de $7.33$ tokens/palavra), aproximadamente quantas palavras em inglês vs. em grego cabem em uma janela de contexto?

<!--en:557b98b6-->
**Respostas:**

<!--en:a9d9cabd-->
1. **(a) Regra de menor ordem:** funde primeiro `('b', 'c')` (ordem 256 < 257) para produzir `['a', 'bc']` (`[97, 256]`), coincidindo com o treinamento (no qual todo `'bc'` já havia sido fundido antes de `('a', 'b')` sequer ser contado). **(b) Regra mais à esquerda:** funde incorretamente `('a', 'b')` primeiro em `['ab', 'c']`.

<!--en:0ae1eea9-->
2. **Seis trechos:** `['I', "'ve", ' got', ' 1234', ' cats', '!']` (contração destacada, espaço à esquerda anexado a cada palavra e sequência de dígitos, pontuação final isolada).

<!--en:92e74664-->
3. **~898 palavras em inglês vs. ~140 palavras em grego:** $1024 / 1.14 \approx 898$ palavras em inglês, contra $1024 / 7.33 \approx 140$ palavras em grego — uma redução de $6.4\times$ no comprimento efetivo de contexto.

<!--en:af43e260-->
::: {.slide title="Resumo: Comparação entre Esquemas de Tokenização"}

<!--en:408fcbdb-->
[Principais Conclusões da Seção]{.kicker}

<!--en:6eb2bee8-->
| Esquema de tokenização | Alfabeto-base | Tamanho do vocab. $|\mathcal{V}|$ (*Time Machine*) | Comprimento $T$ | Comportamento fora do vocabulário (OOV) | Contrapartida arquitetural principal |

<!--en:01233e9d-->
| **Nível de caractere** | Caracteres ASCII normalizados / Unicode | $27$ (normalizado) a $\sim 150\textrm{k}$ (Unicode) | $173{,}428$ | Nenhum em ASCII; falha em escritas Unicode não vistas | Camada softmax minúscula, mas sequências $5\times$ mais longas e semanticamente fracas |

<!--en:cc6d03f5-->
| **Nível de palavra** | Tipos de palavras separados por espaço | $4{,}579 + \texttt{<unk>}$ (ilimitado com o corpus) | $32{,}775$ | Palavras não vistas colapsam em `<unk>` | Sequências curtas, mas camada softmax imensa e severa esparsidade de OOV/flexões |

<!--en:791b42e3-->
| **Bytes UTF-8 brutos** | Bytes individuais `0..255` | $256$ (universal fixo) | $178{,}979$ | **Zero OOV** em qualquer string de qualquer idioma | Cobertura universal, mas sequências $5.5\times$ mais longas ($2\text{--}4\times$ extras fora de ASCII) |

<!--en:4b1d8442-->
::: {.slide title="Resumo: Comparação entre Esquemas de Tokenização (cont.)"}

<!--en:408fcbdb-2-->
[Principais Conclusões da Seção]{.kicker}

<!--en:6eb2bee8-2-->
| Esquema de tokenização | Alfabeto-base | Tamanho do vocab. $|\mathcal{V}|$ (*Time Machine*) | Comprimento $T$ | Comportamento fora do vocabulário (OOV) | Contrapartida arquitetural principal |

<!--en:fcd4993c-->
| **BPE sem restrições** | Bytes UTF-8 + fusões gulosas de pares | Hiperparâmetro escolhido (p. ex., $1{,}024$) | $\sim 62{,}000$ | **Zero OOV** (radicais novos recaem em bytes) | Funde além dos espaços (`'of the '`), fragmentando estatísticas de palavras isoladas |

<!--en:913d123b-->
| **BPE pré-tokenizado (GPT-2 / Llama 3)** | Trechos por regex + BPE em bytes + especiais de ID alto | $1{,}024 + 3$ (nosso) ou $50\textrm{k}\text{--}200\textrm{k}$ (prod.) | $65{,}741$ ($2.72$ B/tok) | **Zero OOV** + especiais seguros contra injeção de prompt | Padrão da indústria que equilibra compressão de sequência, custo do softmax e vocabulário aberto |
