<!--en:19a28d32-->
# مكتبة وحدات GPU المتعددة القديمة (للبناء فقط، غير مدرجة)

<!--en:c483bfe9-->
**الدالة `split_batch` (في tensorflow و mxnet فقط؛ ولا مقابل لها في PyTorch و JAX).**

<!--en:cd45a68c-->
**الدالة `resnet18` (في tensorflow و mxnet فقط، أما نسخة PyTorch/JAX فهي في الملف
`chapter_computational-performance/multi-gpu-practice.md` ضمن الكتلة الموسومة بالعلامة `#@save`).**

<!--en:afb13205-->
**الدالة `evaluate_accuracy_gpus` (في mxnet فقط، وهي الدالة المساعدة لحساب الدقة على وحدات GPU متعددة،
ويستدعيها دفترا الفصل 19 بتبويب mxnet، وهما `image-augmentation.md` و `kaggle-cifar10.md`،
عبر `d2l.evaluate_accuracy_gpus`؛ أما PyTorch/TF/JAX فتجري التقييم ضمن شيفرة الدفتر مباشرة).**
