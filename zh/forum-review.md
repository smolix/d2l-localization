# zh forum mapping: review list

Generated 2026-12-02 by the zh/forum.json harvest (d2l-en and d2l-zh master).

## Failed verification

None. All 127 Chinese topics returned category 16 or one of its subcategories (17-22) and their first post links the same page basename as the d2l-en page the English ID came from.

## Pages that existed in old d2l-zh but kept the English thread

Title-matching pass (2026-12-02) added 351 (PyTorch tab, 3836), 36752, 36770, 36788 and 36791 with `how: "title"`. What remains:

- 36844, `chapter_appendix-tools-for-deep-learning/hardware.md`: the only d2l-zh page of that name is the computational-performance hardware page (topic 5717), which is already used for 36788. The tools-appendix page is a different, new page (hardware buying), so it stays English; the author may still choose 5717.
- All JAX-tab rows below: d2l-zh has no JAX tabs, so no Chinese thread exists.

| d2l-neu page | tab | English ID | d2l-zh page(s) |
|---|---|---|---|
| chapter_appendix-tools-for-deep-learning/hardware.md | - | 36844 | chapter_computational-performance/hardware.md |
| chapter_convolutional-modern/alexnet.md | jax | 18001 | chapter_convolutional-modern/alexnet.md |
| chapter_convolutional-modern/batch-norm.md | jax | 18005 | chapter_convolutional-modern/batch-norm.md |
| chapter_convolutional-modern/blocks.md | jax | 18002 | chapter_convolutional-modern/vgg.md |
| chapter_convolutional-modern/resnet.md | jax | 18006 | chapter_convolutional-modern/resnet.md |
| chapter_convolutional-neural-networks/channels.md | jax | 17998 | chapter_convolutional-neural-networks/channels.md |
| chapter_convolutional-neural-networks/conv-layer.md | jax | 17996 | chapter_convolutional-neural-networks/conv-layer.md |
| chapter_convolutional-neural-networks/lenet.md | jax | 18000 | chapter_convolutional-neural-networks/lenet.md |
| chapter_convolutional-neural-networks/padding-and-strides.md | jax | 17997 | chapter_convolutional-neural-networks/padding-and-strides.md |
| chapter_convolutional-neural-networks/pooling.md | jax | 17999 | chapter_convolutional-neural-networks/pooling.md |
| chapter_linear-classification/image-classification-dataset.md | jax | 17980 | chapter_linear-networks/image-classification-dataset.md |
| chapter_linear-classification/softmax-regression-scratch.md | jax | 17983 | chapter_linear-networks/softmax-regression-scratch.md |
| chapter_linear-regression/linear-regression-concise.md | jax | 17977 | chapter_linear-networks/linear-regression-concise.md |
| chapter_linear-regression/linear-regression-scratch.md | jax | 17976 | chapter_linear-networks/linear-regression-scratch.md |
| chapter_linear-regression/linear-regression.md | jax | 17973 | chapter_linear-networks/linear-regression.md |
| chapter_linear-regression/weight-decay.md | jax | 17979 | chapter_multilayer-perceptrons/weight-decay.md |
| chapter_multilayer-perceptrons/dropout.md | jax | 17987 | chapter_multilayer-perceptrons/dropout.md |
| chapter_multilayer-perceptrons/kaggle-house-price.md | jax | 17988 | chapter_multilayer-perceptrons/kaggle-house-price.md |
| chapter_multilayer-perceptrons/mlp.md | jax | 17984 | chapter_multilayer-perceptrons/mlp.md |
| chapter_multilayer-perceptrons/numerical-stability-and-init.md | jax | 17986 | chapter_multilayer-perceptrons/numerical-stability-and-init.md |
| chapter_preface/index.md | jax | 17963 | chapter_installation/index.md, chapter_introduction/index.md, chapter_notation/index.md, chapter_preface/index.md |
| chapter_preliminaries/autograd.md | jax | 17970 | chapter_preliminaries/autograd.md |
| chapter_preliminaries/calculus.md | jax | 17969 | chapter_preliminaries/calculus.md |
| chapter_preliminaries/linear-algebra.md | jax | 17968 | chapter_preliminaries/linear-algebra.md |
| chapter_preliminaries/ndarray.md | jax | 17966 | chapter_preliminaries/ndarray.md |
| chapter_preliminaries/pandas.md | jax | 17967 | chapter_preliminaries/pandas.md |
| chapter_preliminaries/probability.md | jax | 17971 | chapter_preliminaries/probability.md |
| chapter_recurrent-modern/lstm.md | jax | 18016 | chapter_recurrent-modern/lstm.md |
| chapter_recurrent-modern/seq2seq.md | jax | 18022 | chapter_recurrent-modern/seq2seq.md |
| chapter_recurrent-neural-networks/rnn.md | jax | 18014 | chapter_recurrent-neural-networks/rnn-scratch.md, chapter_recurrent-neural-networks/rnn.md |
| chapter_recurrent-neural-networks/sequence.md | jax | 18010 | chapter_recurrent-neural-networks/sequence.md |

## Pretraining, applications, Computer Vision and Attic chapters (added 2026-12-04)

32 English IDs were added to `forum.json` for the chapters `natural-language-processing-pretraining`, `natural-language-processing-applications` and `computer-vision`. Each was matched by page path and framework tab against d2l-en and d2l-zh (PyTorch tab where English reuses one ID for PyTorch, JAX and TensorFlow; the MXNet tab for the MXNet-only IDs). All 32 Chinese topics are in categories 16-19 and their first post links the matching zh-v2.d2l.ai page. `rcnn.md` is labelled "讨论区" rather than "Discussions" in d2l-zh, which the earlier harvest regex missed; its topics 3206 (MXNet) and 3207 (PyTorch) map 374 and 1409.

Kept English (no counterpart page in the old d2l-zh, so no Chinese thread exists; 18 IDs):

| d2l-neu page | English ID |
|---|---|
| chapter_gaussian-processes/gp-inference.md | 12117 |
| chapter_gaussian-processes/gp-intro.md | 12115 |
| chapter_gaussian-processes/gp-priors.md | 12116 |
| chapter_hyperparameter-optimization/hyperopt-api.md | 12092 |
| chapter_hyperparameter-optimization/hyperopt-intro.md | 12090 |
| chapter_hyperparameter-optimization/rs-async.md | 12093 |
| chapter_hyperparameter-optimization/sh-async.md | 12101 |
| chapter_hyperparameter-optimization/sh-intro.md | 12094 |
| chapter_recommender-systems/autorec.md | 401 |
| chapter_recommender-systems/ctr.md | 405 |
| chapter_recommender-systems/deepfm.md | 407 |
| chapter_recommender-systems/fm.md | 406 |
| chapter_recommender-systems/mf.md | 400 |
| chapter_recommender-systems/movielens.md | 399 |
| chapter_recommender-systems/neumf.md | 403 |
| chapter_recommender-systems/ranking.md | 402 |
| chapter_recommender-systems/recsys-intro.md | 398 |
| chapter_recommender-systems/seqrec.md | 404 |

Note: the old d2l-zh recommender-systems, Gaussian-process and hyperparameter-optimization chapters do not exist, so these pages stay on the English forum. No title-matched candidate was doubtful.
