<!--en:19a28d32-->
# 레거시 다중 GPU 라이브러리 (빌드 전용, 미노출)

<!--en:c483bfe9-->
**`split_batch` (tensorflow, mxnet 전용; PyTorch와 JAX에는 없음).**

<!--en:cd45a68c-->
**`resnet18` (tensorflow, mxnet 전용 — PyTorch/JAX 버전은 `chapter_computational-performance/multi-gpu-practice.md` 의 `#@save` 정의를 사용함).**

<!--en:afb13205-->
**`evaluate_accuracy_gpus` (mxnet 전용 — 19장 mxnet 노트북 `image-augmentation.md` 와 `kaggle-cifar10.md` 에서 `d2l.evaluate_accuracy_gpus` 로 호출하는 다중 GPU 정확도 보조 함수; PyTorch/TF/JAX는 인라인으로 평가함).**
