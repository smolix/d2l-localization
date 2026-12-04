<!--en:04598211-->
# 词的相似性和类比任务

<!--en:b5779511-->
在 :numref:`sec_word2vec_pretraining` 中，我们在一个小的数据集上训练了一个 word2vec 模型，并使用它为一个输入词寻找语义相似的词。实际上，在大型语料库上预先训练的词向量可以应用于下游的自然语言处理任务，这将在后面的 :numref:`chap_nlp_app` 中讨论。为了直观地演示大型语料库中预训练词向量的语义，让我们将预训练词向量应用到词的相似性和类比任务中。

<!--en:04920232-->
## 加载预训练词向量

<!--en:d21e1b56-->
以下列出维度为 50、100 和 300 的预训练 GloVe 嵌入，可从[GloVe 网站](https://nlp.stanford.edu/projects/glove/)下载。预训练的 fastText 嵌入有多种语言。这里我们使用可以从[fastText 网站](https://fasttext.cc/)下载 300 维度的英文版本（“wiki.en”）。

<!--en:682501a4-->
为了加载这些预训练的 GloVe 和 fastText 嵌入，我们定义了以下 `TokenEmbedding` 类。

<!--en:49c64255-->
下面我们加载 50 维 GloVe 嵌入（在维基百科的子集上预训练）。创建 `TokenEmbedding` 实例时，如果尚未下载指定的嵌入文件，则必须下载该文件。

<!--en:1de63351-->
输出词表大小。词表包含 400000 个词（词元）和一个特殊的未知词元。

<!--en:855fcc9d-->
我们可以得到词表中一个单词的索引，反之亦然。

<!--en:6e6f98bf-->
## 应用预训练词向量

<!--en:cdc18295-->
使用加载的 GloVe 向量，我们将通过下面的词相似性和类比任务中来展示词向量的语义。

<!--en:ca2c37a3-->
### 词相似度

<!--en:997ad9c7-->
与 :numref:`subsec_apply-word-embed` 类似，为了根据词向量之间的余弦相似性为输入词查找语义相似的词，我们实现了以下 `knn`（$k$ 近邻）函数。

<!--en:89cacc3c-->
然后，我们使用 `TokenEmbedding` 的实例 `embed` 中预训练好的词向量来搜索相似的词。

<!--en:df69e1de-->
`glove_6b50d` 中预训练词向量的词表包含 400000 个词和一个特殊的未知词元。排除输入词和未知词元后，我们在词表中找到与“chip”一词语义最相似的三个词。

<!--en:2d128de8-->
下面输出与“baby”和“beautiful”相似的词。

<!--en:35a2ef8f-->
### 词类比

<!--en:0681f992-->
除了查找近义词外，我们还可以将词向量应用于词类比任务。例如，“man”:“woman”::“son”:“daughter”就是一个词类比：“man”之于“woman”正如“son”之于“daughter”。具体而言，词类比补全任务可定义为：对于词类比 $a : b :: c : d$，给定前三个词 $a$、$b$ 和 $c$，找出 $d$。记词 $w$ 的向量为 $\textrm{vec}(w)$，要完成这一类比，我们将寻找向量与 $\textrm{vec}(c)+\textrm{vec}(b)-\textrm{vec}(a)$ 最相似的词。

<!--en:15325f48-->
让我们使用加载的词向量来验证“male-female”类比。

<!--en:6c5c1ac9-->
下面完成一个“首都-国家”的类比：“beijing” : “china” :: “tokyo” : “japan”。这说明了预训练词向量中的语义。

<!--en:d0181591-->
另外，对于“bad” : “worst” :: “big” : “biggest”等“形容词-形容词最高级”的比喻，预训练词向量可以捕捉到句法信息。

<!--en:9eb11b67-->
为了演示在预训练词向量中捕捉到的过去式概念，我们可以使用“现在式-过去式”的类比来测试句法：“do” : “did” :: “go” : “went”。

<!--en:30ac03ff-->
## 小结

<!--en:6208ca2f-->
* 在实践中，在大型语料库上预先练的词向量可以应用于下游的自然语言处理任务。

<!--en:27dbb63c-->
* 预训练的词向量可以应用于词的相似性和类比任务。

<!--en:2294243a-->
## 练习

<!--en:f7a7d777-->
1. 使用 `TokenEmbedding('wiki.en')` 测试 fastText 结果。

<!--en:2e2bb4a6-->
1. 编写 `knn` 的一个变体，改用点积 $\mathbf{W} \mathbf{x}$ 代替余弦相似度对候选词排序。分别在两种打分方式下对“chip”“baby”和“beautiful”运行 `get_similar_tokens`，汇报每个查询词最近的五个词及其向量范数，并解释为什么点积会偏爱那些新进入列表的词。

<!--en:fa794c7f-->
1. `get_analogy` 在包含 $a$、$b$、$c$ 本身在内的全部词中返回向量最接近 $\mathbf{x} = \textrm{vec}(b) - \textrm{vec}(a) + \textrm{vec}(c)$ 的词。
    1. 使用 `get_analogy` 与 `glove_6b50d` 补全类比“man”:“king”::“woman”:? 和“good”:“better”::“bad”:?，并汇报返回结果。
    1. 证明：按 $\textrm{vec}(d)$ 与 $\mathbf{x}$ 的余弦相似度对候选词 $d$ 排序，等价于按 $\|\textrm{vec}(b)\| \cos(d, b) - \|\textrm{vec}(a)\| \cos(d, a) + \|\textrm{vec}(c)\| \cos(d, c)$ 排序（其中 $\cos(d, b)$ 为 $\textrm{vec}(d)$ 与 $\textrm{vec}(b)$ 的余弦相似度），并据此解释上一问的结果。
    1. 修改 `get_analogy`，从候选集中排除输入词 $a$、$b$、$c$ 以及未知词元，汇报上述两个类比以及本节四个类比的新结果。

<!--en:43802420-->
1. 词向量会忠实复现训练语料库中存在的关联模式。使用排除查询词本身的 `get_analogy` 版本，汇报“man”:“doctor”::“woman”:? 与“woman”:“nurse”::“man”:? 各自排名前五的候选词；再在 `glove_6b50d` 中另找一组体现社会刻板印象（例如涉及职业或国籍）的类比示例。结合 :numref:`sec_glove` 的共现计数 $x_{ij}$ 解释这类关联是如何产生的，并说明当下游系统将这些词向量用作输入特征时可能造成的一种危害。

   *改编自斯坦福 CS224N [作业 1](https://web.stanford.edu/class/cs224n/assignments/a1_preview/exploring_word_vectors.html) 第 2.7–2.9 题。*

<!--en:f6a7291f-->
1. 当词表非常大时，我们怎样才能更快地找到相似的词或完成一个词的类比呢？

<!--en:1898cd05-->
[讨论](https://d2l.discourse.group/t/387)

<!--en:c4b268d5-->
[讨论](https://d2l.discourse.group/t/1336)

<!--en:c4b268d5-2-->
[讨论](https://d2l.discourse.group/t/1336)

<!--en:c4b268d5-3-->
[讨论](https://d2l.discourse.group/t/1336)

<!--en:9bff4100-->
::: {.slide title="词的相似性与类比"}

<!--en:b553f394-->
训练好的词嵌入究竟学到了什么？两项经典探针任务：

<!--en:317f2133-->
- **相似性**——词向量间的余弦距离；出现在相似上下文中的词应当彼此接近。

<!--en:6341200b-->
- **类比**——向量算术：$\mathbf{v}_\text{king} - \mathbf{v}_\text{man} + \mathbf{v}_\text{woman}$ 应落在 $\mathbf{v}_\text{queen}$ 附近，这是 word2vec 最著名的性质。

<!--en:e7918d84-->
本组幻灯片加载预训练 GloVe 向量（在 60 亿词元维基百科语料上训练的 50 维向量）并检验上述两项性质。

<!--en:c01c4150-->
::: {.slide title="环境准备"}

<!--en:faf71c38-->
::: {.slide title="加载 GloVe"}

<!--en:405e19a6-->
GloVe 以纯文本发布——每行格式为 `<word> <50 floats>`，将其解析为词表与向量张量：

<!--en:72bc57eb-->
::: {.slide title="加载 GloVe（续）"}

<!--en:cecfc1d5-->
::: {.slide title="词相似性"}

<!--en:e1e86851-->
按余弦距离检索 $k$ 近邻。不妨测试同义词、相关概念与命名实体——所得结果反映的是分布相似性，而非词典意义上的严格同义：

<!--en:12616583-->
::: {.slide title="更多词相似性示例"}

<!--en:dd9222f5-->
近邻中既会出现同义词，也会出现同主题词。静态词向量将多义词的所有词义压缩成单个点，因此多义词往往呈现出混合语义邻域。

<!--en:ca598ddb-->
::: {.slide title="词类比"}

<!--en:e7abf338-->
$\mathbf{v}_b - \mathbf{v}_a + \mathbf{v}_c \approx \mathbf{v}_d$——经典的 A:B :: C:D 类比，通过检索查询向量的最近邻读出答案 $D$。

<!--en:8bc0816b-->
::: {.slide title="更多类比示例"}

<!--en:f81862c8-->
成功的类比说明训练语料将对应关系编码成了近似线性方向；失败案例同样富有启发性，直观揭示了“一词一向量”静态表示的局限。

<!--en:973ac61d-->
::: {.slide title="小结"}

<!--en:bb23a9a5-->
- 无须显式监督，训练得到的词向量即可捕捉相似性、句法与语义等结构。

<!--en:e62be780-->
- 向量算术类比*部分有效*——典型关系效果显著，较难关系则常命中拼写变体或近邻干扰词。

<!--en:c1db7405-->
- 静态嵌入（每词单一向量）是 2018 年之前的标准范式；现代 NLP 已全面转向下一组幻灯片介绍的 BERT 上下文嵌入。
