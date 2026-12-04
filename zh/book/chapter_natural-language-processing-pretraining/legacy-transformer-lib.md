<!--en:b9d792fe-->
# 旧版 Transformer 辅助库（仅用于构建，未列入目录）

<!--en:8faddf21-->
**`masked_softmax`（仅限 tensorflow 与 mxnet——PyTorch/JAX 版本采用 `chapter_attention/attention-scoring.md` 中的 `#@save` 实现）。**

<!--en:fce6040e-->
**`DotProductAttention`（仅限 tensorflow 与 mxnet）。**

<!--en:36646497-->
**`MultiHeadAttention` + `transpose_qkv`/`transpose_output`（仅限 tensorflow 与 mxnet——PyTorch/JAX 版本采用 `chapter_attention/multihead-attention.md` 中的 `#@save` 实现）。**

<!--en:1d7749b7-->
**`PositionWiseFFN`（全部四种框架——与新章节无命名冲突）。**

<!--en:9236b3bb-->
**`AddNorm`（全部四种框架——与新章节无命名冲突）。**

<!--en:d34ba43f-->
**`TransformerEncoderBlock`（全部四种框架——与新章节无命名冲突；固定采用后置层规范化、ReLU 与原始函数签名。PyTorch/JAX 标签页中的 `d2l.MultiHeadAttention` 调用现解析至 `chapter_attention/multihead-attention.md` 中的四维实现，该类接受布尔掩码：PyTorch/JAX 代码块使用 `d2l.padding_mask` 转换 `valid_lens`（2026-11-01，第 10–11 章注意力 API）。）**

<!--en:39690b97-->
**`show_list_len_pair_hist`（全部四种框架）。**
