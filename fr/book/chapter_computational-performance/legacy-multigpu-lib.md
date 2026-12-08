<!--en:19a28d32-->
# Bibliothèque multi-GPU héritée (compilation uniquement, non répertoriée)

<!--en:c483bfe9-->
**`split_batch` (tensorflow et mxnet uniquement ; absent de PyTorch et JAX).**

<!--en:cd45a68c-->
**`resnet18` (tensorflow et mxnet uniquement – la version PyTorch/JAX correspond au bloc `#@save` de `chapter_computational-performance/multi-gpu-practice.md`).**

<!--en:afb13205-->
**`evaluate_accuracy_gpus` (mxnet uniquement – fonction auxiliaire d'exactitude multi-GPU appelée via `d2l.evaluate_accuracy_gpus` par les notebooks mxnet `image-augmentation.md` et `kaggle-cifar10.md` du chapitre 19 ; PyTorch, TF et JAX évaluent directement en ligne).**
