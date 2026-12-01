<!--en:19a28d32-->
# Biblioteca heredada para varias GPU (solo para la compilación del libro, fuera del índice)

<!--en:c483bfe9-->
**`split_batch` (solo para tensorflow y mxnet). PyTorch y JAX carecen de esta función.**

<!--en:cd45a68c-->
**`resnet18` (solo para tensorflow y mxnet). La versión para PyTorch y JAX está en `chapter_computational-performance/multi-gpu-practice.md`, en el bloque marcado con `#@save`.**

<!--en:afb13205-->
**`evaluate_accuracy_gpus` (solo para mxnet). En los cuadernos de Jupyter de mxnet del capítulo 19, `image-augmentation.md` y `kaggle-cifar10.md`, se llama a `d2l.evaluate_accuracy_gpus` para calcular la exactitud con varias GPU. En PyTorch, TF y JAX, la exactitud se calcula directamente en el código de evaluación.**
