<!--en:ef761b00-->
# 합성곱 신경망

<!--en:029944cc-->
지금까지 구축한 모든 이미지 분류기는 이미지의 공간 기하 구조를 무시한 채 2차원 픽셀 격자를 1차원 벡터로 평탄화했습니다. :numref:`chap_perceptrons` 의 MLP는 $28 \times 28$ Fashion-MNIST 사진을 순서 없는 784개의 숫자 목록으로 취급합니다. 만약 모든 이미지의 픽셀에 동일한 고정 무작위 순열을 적용한 뒤 다시 훈련하더라도, 뒤섞인 이미지가 사람의 눈에는 순수한 잡음처럼 보일지언정 MLP는 정확히 같은 정확도에 도달합니다. 사람은 윤곽선과 질감으로 운동화를 인식하는데, 이는 *이웃한* 픽셀들이 이루는 패턴이며 윤곽선은 화면 어디에 나타나든 동일한 의미를 지닙니다.

<!--en:9838d1c2-->
신경과학은 일찍이 중요한 단서를 제공했습니다. 고양이와 원숭이를 대상으로 한 고전적인 실험에서 Hubel과 Wiesel은 초기 시각 피질의 뉴런이 시야의 국소적인 패치, 즉 각 뉴런의 *수용 영역*(receptive field) 안에 나타나는 방향성 에지와 막대에 반응한다는 사실을 발견했습니다 :cite:`Hubel.Wiesel.1959,Hubel.Wiesel.1962,Hubel.Wiesel.1968`. 이후 :citet:`Field.1987` 의 연구에서는 이미지의 모든 위치를 훑는 소규모 국소 필터 뱅크를 사용해 자연 이미지에 대한 이러한 반응을 모델링했습니다 (:numref:`field_visual`).

<!--en:fb4f9a8d-->
![자연 이미지에 대한 6개의 수용 영역 필터와 그 응답 (:citet:`Field.1987` 에서 발췌·수정). 왼쪽 패널은 필터, 가운데 패널은 입력 이미지, 오른쪽 패널은 각 필터 크기에 비례하는 간격으로 샘플링한 필터링 응답을 보여 줍니다. 서로 다른 필터는 서로 다른 국소 에지 패턴에 반응합니다.](../img/field-visual.png)

<!--en:b6ce82d4-->
이러한 발견에 영감을 받아 Fukushima의 Neocognitron :cite:`Fukushima.1980` 은 국소 검출기들을 공간 전반에 반복되는 계층적 층으로 조직화했고, LeCun과 동료들은 손글씨 우편번호를 인식하기 위해 역전파로 이러한 아키텍처를 종단간 훈련하는 방법을 보였습니다 :cite:`LeCun.Boser.Denker.ea.1989,LeCun.Jackel.Bottou.ea.1995`. 비록 생물학은 실리콘 연산의 청사진이라기보다 아키텍처적 영감의 역할을 했지만, 훈련된 비전 신경망의 깊은 층은 영장류 시각 경로의 상위 단계와 표현상의 유사성까지 보여 줍니다 :cite:`Kuzovkin.Vicente.Petton.ea.2018`.

<!--en:65cf35a0-->
이러한 아키텍처의 중심에는 작은 공유 가중치 커널을 이미지의 모든 이웃 영역 위로 미끄러뜨리는 *합성곱 층*(convolutional layer)이 자리합니다. 각 출력 유닛은 주변 픽셀에만 의존하며 입력을 이동하면 출력도 그대로 이동하므로, 매개변수 수를 수 자릿수나 줄이면서 지역성과 평행이동 등변성을 신경망에 직접 내장합니다. 이러한 *합성곱 신경망*(convolutional neural network, CNN)은 ImageNet에서 분수령이 된 돌파구를 이끌어 냈으며 :cite:`Deng.Dong.Socher.ea.2009,Krizhevsky.Sutskever.Hinton.2012`, 비전 트랜스포머(:numref:`chap_transformers`)와 더불어 컴퓨터 비전의 핵심 기둥으로 남아 있습니다.

<!--en:d976ee85-->
이 장에서는 세 단계에 걸쳐 제1원리로부터 CNN을 유도하고 구축합니다. 먼저 밀집층에 지역성과 평행이동 등변성을 강제하면 선형 연산 중 합성곱이 유일한 선택지로 남음을 보인 뒤(:numref:`sec_why-conv`), 2차원 교차 상관을 구현하고 경사 하강법으로 에지 검출 커널을 학습하며, 합성곱을 행렬 곱셈(*im2col*)으로 재구성하고 층을 쌓을 때 수용 영역이 어떻게 넓어지는지 추적합니다(:numref:`sec_conv_layer`). 다음으로 패딩, 스트라이드, 팽창(:numref:`sec_padding`), 다중 채널 필터 뱅크와 $1 \times 1$ 병목(:numref:`sec_channels`), 그리고 국소 및 전역 풀링(:numref:`sec_pooling`)을 통해 공간 해상도, 시야 범위, 특성 용량을 제어합니다. 마지막으로 이 구성 요소들을 조립해 LeNet(:numref:`sec_lenet`)을 만들고 Fashion-MNIST에서 앞서 구현한 MLP와 비교하며, 학습된 첫 번째 층 필터를 점검한 뒤, 대칭성에 의해 MLP의 정확도는 변하지 않는 픽셀 셔플링 이미지에서 LeNet을 다시 훈련하여 공간 귀납적 편향의 기여도를 분리해 확인합니다. 현대적인 심층 합성곱 아키텍처는 :numref:`chap_modern_cnn` 에서 이어집니다.

<!--en:5dd576ec-->
## 참고 자료 및 더 읽을거리 {.unnumbered}

<!--en:a64691d2-->
아래 자료들은 이 장의 각 절을 보완하며, 각각 함께 볼 절을 표시해 두었습니다. 별도 표시가 없는 한 모두 온라인에서 무료로 열람할 수 있습니다.

<!--en:f3e47eb0-->
**도서**

<!--en:e68aa4cd-->
- [Deep Learning (Goodfellow, Bengio & Courville)](https://www.deeplearningbook.org/): 무료 HTML; 9장에서 희소 상호작용, 매개변수 공유, 등변성을 상세히 전개합니다 (:numref:`sec_why-conv`, :numref:`sec_pooling`).

<!--en:e398d41c-->
- [Understanding Deep Learning (Simon J. D. Prince)](https://udlbook.github.io/udlbook/): 무료 PDF; 10장에서 명확한 기하학적 도해와 함께 합성곱, 스트라이드, 팽창, 수용 영역을 다룹니다 (:numref:`sec_conv_layer`, :numref:`sec_padding`).

<!--en:2ca5481e-->
- [Neural Networks and Deep Learning (Michael Nielsen)](http://neuralnetworksanddeeplearning.com/chap6.html): 무료 온라인 교재; 6장에서 제1원리로부터 합성곱 층, 공유 가중치, 풀링을 소개합니다 (:numref:`sec_conv_layer`, :numref:`sec_pooling`).

<!--en:51311a3d-->
**강좌 및 동영상 강의**

<!--en:3911fa8a-->
- [Stanford CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/convolutional-networks/): 무료 강의 노트; “Convolutional Networks” 모듈(층 산술, 매개변수 수 계산, 층 배치 패턴)은 이 장과 함께 널리 활용되는 온라인 보조 자료입니다 (:numref:`sec_padding`, :numref:`sec_channels`).

<!--en:ffafa570-->
- [Michigan EECS 498-007: Deep Learning for Computer Vision (Justin Johnson)](https://web.eecs.umich.edu/~justincj/teaching/eecs498/): 이 장과 비슷한 호흡으로 합성곱 및 풀링 산술을 차근차근 짚어 주는 무료 강의 영상입니다 (:numref:`sec_conv_layer`, :numref:`sec_pooling`).

<!--en:b24c3731-->
**튜토리얼, 노트 및 대화형 자료**

<!--en:40460908-->
- [A guide to convolution arithmetic for deep learning (Dumoulin & Visin, 2016)](https://arxiv.org/abs/1603.07285): 무료 공개 및 보조 [애니메이션](https://github.com/vdumoulin/conv_arithmetic) 제공; 패딩, 스트라이드, 팽창, 전치 합성곱에 대한 시각적 참고 자료입니다 (:numref:`sec_padding`).

<!--en:058c280d-->
- [CNN Explainer (Wang et al., Polo Club)](https://poloclub.github.io/cnn-explainer/): 브라우저에서 활성화값, 커널, 수용 영역을 직접 살펴볼 수 있는 대화형 합성곱 신경망 도구입니다 (:numref:`sec_channels`, :numref:`sec_lenet`).

<!--en:a492243e-->
- [Computing Receptive Fields of Convolutional Neural Networks (Araujo, Norris & Sim, 2019, *Distill*)](https://distill.pub/2019/computing-receptive-fields/): 스트라이드 및 다중 경로 사례를 포함해 :numref:`sec_conv_layer` 에서 소개한 닫힌 형태의 수용 영역 산술을 유도합니다.

<!--en:6e881d9e-->
- [Conv Nets: A Modular Perspective (Chris Olah)](https://colah.github.io/posts/2014-07-Conv-Nets-Modular/): 합성곱을 구조화된 가중치 공유로 이해하는 직관을 길러 주는 짧은 고전 글입니다 (:numref:`sec_why-conv`).

<!--en:f65c5934-->
- [Image Kernels Explained Visually (Victor Powell)](https://setosa.io/ev/image-kernels/): 수작업으로 설계한 커널을 이미지 위로 미끄러뜨려 보는 대화형 도구로, :numref:`sec_conv_layer` 의 내용을 보완합니다.

<!--en:0c736337-->
- [Feature Visualization (Olah, Mordvintsev & Schubert, 2017, *Distill*)](https://distill.pub/2017/feature-visualization/): 합성곱 신경망 유닛이 무엇에 반응하는지 시각적으로 탐구하며 :numref:`sec_lenet` 의 내용을 뒷받침합니다.

<!--en:d63f4e40-->
**기초 논문**

<!--en:d85d5677-->
- [Gradient-Based Learning Applied to Document Recognition (LeCun, Bottou, Bengio & Haffner, 1998, *Proc. IEEE*)](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf): 무료 PDF; :numref:`sec_lenet` 의 바탕이 된 LeNet-5 논문입니다.

<!--en:d46d3469-->
- [Backpropagation Applied to Handwritten Zip Code Recognition (LeCun et al., 1989, *Neural Computation*)](https://doi.org/10.1162/neco.1989.1.4.541): 역전파로 종단간 훈련된 최초의 합성곱 신경망 논문입니다(유료 열람) (:numref:`sec_lenet`).

<!--en:9410a7b8-->
- [Neocognitron (Fukushima, 1980, *Biological Cybernetics*)](https://doi.org/10.1007/BF00344251): 합성곱 단계와 풀링 단계를 번갈아 쌓는 구조의 역전파 이전 원형입니다(유료 열람) (:numref:`sec_pooling`).

<!--en:fe39f3f3-->
- [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex (Hubel & Wiesel, 1962, *J. Physiology*)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1359523/): 무료(PMC); 국소 수용 영역과 계층적 특성 검출의 생물학적 뿌리가 된 논문입니다 (:numref:`sec_why-conv`).

<!--en:49541e54-->
합성곱 신경망: 기하 구조를 인식하는 비전 층<br>**지역성 · 평행이동 등변성 · 교차 상관 · 패딩 · 채널 · 풀링 · LeNet**

<!--en:67402ace-->
::: {.slide title="이미지 평탄화가 파괴하는 공간 기하 구조"}

<!--en:ae166c83-->
[동기 및 귀납적 편향]{.kicker}

<!--en:d1c67e2f-->
- **순열 맹목성**: Fashion-MNIST의 784개 픽셀을 하나의 고정 순열로 뒤섞어도 MLP 정확도는 그대로 유지된다 ($\approx 87\%$).

<!--en:874a0bc3-->
- **대규모 매개변수 폭발**: 1메가픽셀 RGB 밀집층에는 $(3 \times 10^6)^2 = 9 \times 10^{12}$ 개의 가중치가 필요하다 (`float32` 기준 **36 TB**).

<!--en:bdbc2d1f-->
- **기하학적 사전 지식**: **지역성**과 **평행이동 등변성**을 강제하면 수조 개의 가중치가 수백 개 매개변수의 공유 커널로 줄어든다.

<!--en:c2ffd101-->
::: {.slide title="생물학적 비전과 실리콘 비전의 수용 영역"}

<!--en:3ae29bb0-->
[시각 피질에서 합성곱 신경망으로]{.kicker}

<!--en:49025cdd-->
Hubel과 Wiesel은 초기 시각 피질 뉴런이 국소적인 *수용 영역* 내 방향성 에지에 반응함을 밝혀 공간 전반을 훑는 계층적 필터 뱅크에 영감을 주었다:

<!--en:02cc4043-->
- **국소 필터 뱅크 (왼쪽 $\to$ 오른쪽)**: 6개의 방향성 에지 필터를 자연 이미지와 합성곱하면 다양한 방향과 스케일의 국소 윤곽선을 강조하는 희소 활성화 맵이 생성된다.

<!--en:1169bf6b-->
- **종단간 학습**: 필터 뱅크를 수작업으로 설계하는 대신, 합성곱 신경망(CNN)은 역전파를 통해 모든 층의 커널 가중치를 동시에 학습한다.

<!--en:39d2dfa9-->
::: {.slide title="§{num:chap_cnn}장의 수학적·아키텍처 로드맵"}

<!--en:00be04d1-->
[장 구성]{.kicker}

<!--en:6e6c72e3-->
- **§§{sec_why-conv}–§{num:sec_conv_layer} (대칭성과 합성곱 층)**: 평행이동 등변성과 지역성으로부터 `im2col` GEMM으로 실행되는 2차원 교차 상관 $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ 유도.

<!--en:e2d5e914-->
- **§§{sec_padding}–§{num:sec_channels} (기하 제어와 채널)**: 패딩 $p$, 스트라이드 $s$, 팽창 $d$, 4차원 필터 뱅크 $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$ 및 $1 \times 1$ 병목.

<!--en:67976edf-->
- **§§{sec_pooling}–§{num:sec_lenet} (풀링과 LeNet)**: 매개변수 없는 풀링과 MLP 대비 종단간 LeNet 검증.

<!--en:d8bc79ea-->
::: {.slide title="§{num:chap_cnn}장 핵심 정량 지표"}

<!--en:418d9f93-->
[정량적 기준점]{.kicker}

<!--en:f9c20798-->
- **해상도 독립 가중치**: RGB를 64채널로 매핑하는 $3 \times 3$ 스템은 해상도에 관계없이 $1{,}792$ 개의 매개변수를 쓰며, $1 \times 1$ 병목은 깊은 $3 \times 3$ 비용을 $8.5\times$ 절감한다.

<!--en:f4667bb8-->
- **기하학적 도달 범위와 이동 내성**: 스트라이드 $(2,2,1)$ 이나 팽창 $(1,2,4)$ 는 3층 도달 범위를 $r=7$ 에서 $r=15$ 로 넓히고, $2 \times 2$ 풀링은 1픽셀 이동의 $50\%$ 를 흡수한다.

<!--en:e3569e2a-->
- **LeNet 자원 비대칭**: 합성곱 층은 전체 가중치의 $4.2\%$ 만 차지하지만 MAC 연산의 $85.9\%$ 를 수행한다.

<!--en:2caa5954-->
::: {.slide title="개념 확인 및 학습 전략"}

<!--en:6a3f295c-->
[점검 및 종합]{.kicker}

<!--en:3ed99e5d-->
- **1. 해상도 확장 ($224^2 \to 448^2$)**: 높이와 너비가 2배가 되면 매개변수 수, MAC 연산량, 활성화 RAM은 각각 어떻게 증가하는가?

<!--en:81f49b72-->
- **2. 귀납적 편향 검증**: 왜 CNN은 자연 이미지에서 MLP를 앞서지만 고정 무작위 픽셀 순열에서는 그 이점을 잃는가?

<!--en:e6db9f74-->
- **정답**: 매개변수는 **$1\times$** 로 불변($c_\textrm{o}, c_\textrm{i}, k$ 에 의해 고정)이고, MAC과 활성화 메모리는 면적 $H \times W$ 에 비례해 **$4\times$** 증가한다. 셔플링은 2차원 지역성을 파괴한다.
