<!--en:19a28d32-->
# Biblioteca Legada Multi-GPU (apenas compilação, não listada)

<!--en:c483bfe9-->
**`split_batch` (apenas tensorflow e mxnet; PyTorch e JAX não possuem).**

<!--en:cd45a68c-->
**`resnet18` (apenas tensorflow e mxnet — a versão PyTorch/JAX está no `#@save` de `chapter_computational-performance/multi-gpu-practice.md`).**

<!--en:afb13205-->
**`evaluate_accuracy_gpus` (apenas mxnet — a função auxiliar de acurácia em múltiplas GPUs que os notebooks mxnet do Cap. 19 `image-augmentation.md` e `kaggle-cifar10.md` chamam via `d2l.evaluate_accuracy_gpus`; PyTorch/TF/JAX avaliam inline).**
