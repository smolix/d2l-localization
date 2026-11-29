<!--en:19a28d32-->
# Застаріла бібліотека для роботи з кількома GPU (лише для збирання бібліотеки, поза змістом)

<!--en:c483bfe9-->
**Функція `split_batch` доступна лише для TensorFlow і MXNet. У PyTorch і JAX цієї функції немає.**

<!--en:cd45a68c-->
**Тут `resnet18` наведено лише для TensorFlow і MXNet. У файлі `chapter_computational-performance/multi-gpu-practice.md` версія для PyTorch і JAX має позначку `#@save`.**

<!--en:afb13205-->
**`evaluate_accuracy_gpus` (лише для MXNet) — допоміжна функція для обчислення частки правильних відповідей (accuracy) на кількох графічних процесорах (graphics processing units, GPU). У версіях для MXNet інтерактивні блокноти (notebooks) `image-augmentation.md` і `kaggle-cifar10.md` з розділу 19 викликають її як `d2l.evaluate_accuracy_gpus`. У версіях для PyTorch, TensorFlow і JAX цю частку обчислюють безпосередньо в коді блокнотів.**
