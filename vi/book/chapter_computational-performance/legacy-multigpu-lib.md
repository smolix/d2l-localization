<!--en:19a28d32-->
# Thư viện đa GPU kế thừa (chỉ dùng khi dựng sách, ẩn mục lục)

<!--en:c483bfe9-->
**`split_batch` (chỉ dành cho tensorflow, mxnet; PyTorch và JAX không có).**

<!--en:cd45a68c-->
**`resnet18` (chỉ dành cho tensorflow, mxnet – phiên bản PyTorch/JAX nằm trong `#@save` của `chapter_computational-performance/multi-gpu-practice.md`).**

<!--en:afb13205-->
**`evaluate_accuracy_gpus` (chỉ dành cho mxnet – hàm phụ trợ tính độ chính xác đa GPU được các notebook mxnet chương 19 `image-augmentation.md` và `kaggle-cifar10.md` gọi qua `d2l.evaluate_accuracy_gpus`; PyTorch/TF/JAX đánh giá trực tiếp tại chỗ).**
