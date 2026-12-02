<!--en:f5b9081b-->
# 딥러닝 계산

<!--en:d5436961-->
지금까지는 모델 구성, 매개변수, 초기화, 장치 실행을 프레임워크가 내부에서 알아서 처리하도록 맡겨 두었습니다. 그러나 교과서 수준의 프로토타입에서 실무 규모의 시스템으로 나아가려면 이 블랙박스를 열어야 합니다. 매개변수 80억 개 규모의 언어 모델을 32비트 부동소수점과 Adam으로 훈련하려면 활성화값을 단 하나도 저장하기 전에 매개변수, 그레이디언트, 옵티마이저 상태만으로 128 GB가 필요하며, 하드웨어 장애로 몇 시간마다 훈련이 중단되는 수천 개의 GPU 클러스터 위에서 실행됩니다. 이러한 규모에서는 프레임워크가 모델을 어떻게 표현하고, 초기화하며, 계산하고, 영구 저장하는지 이해하는 일이 필수적입니다.

<!--en:6ddf6de1-->
이 장의 모든 내용은 하나의 핵심 자료구조에서 출발합니다. 바로 신경망은 루트로부터의 경로로 각 리프를 지정하며, 리프에 *상태*(훈련 가능한 매개변수와 고정 버퍼 모두)를 담고 있는 *모듈 트리*(tree of modules)라는 점입니다. 이 장의 전반부에서는 이 구조적 추상화를 발전시키고 프레임워크 연산이 이를 어떻게 순회하는지 살펴봅니다. 먼저 모듈 계층 구조, 컨테이너 등록, 잔차 스킵 연결, 지연 형상 추론, 설정 기반 빌더(:numref:`sec_model_construction` 참조)부터 시작한 뒤, 상태 트리를 열어 훈련 가능한 매개변수와 비훈련 버퍼를 구분하고, fp32 Adam 훈련의 매개변수당 16바이트 메모리 하한을 유도하며, 저장 공간을 할당하지 않고 매개변수를 세고, 가중치를 공유하거나 동결하는 방법을 다룹니다(:numref:`sec_parameters` 참조). 이어서 층별 분산 규칙을 전체 트리와 잔차 초기화로 확장하여 스케일링하지 않은 잔차 분기가 활성화 분산을 $(1 + g^2)^N$ 배로 증폭시키는 이유와 $1/\sqrt{N}$ 또는 영초기화 출력 투영 스케일링이 깊은 스택을 안정화하는 원리를 보인 다음(:numref:`sec_init_param` 참조), 무상태 층, 매개변수화된 층(`RMSNorm`), 고정 버퍼 층(`RandomFeatures`), 직통 추정기를 이용한 사용자 정의 역전파 규칙으로 프레임워크를 확장합니다(:numref:`sec_custom_layer` 참조).

<!--en:9959aaf9-->
후반부에서는 모델 구조에서 수치 표현, 영속성, 하드웨어 실행, 진단으로 시선을 옮깁니다. 먼저 fp32, fp16, bf16을 비교하여 16비트 가중치에서 작은 업데이트가 반올림으로 소실되는 이유와 혼합 정밀도 훈련이 fp32 마스터 가중치, 16비트 연산, fp16 손실 스케일링을 결합하는 방식을 설명합니다(:numref:`sec_numerics` 참조). 다음으로 보안에 취약한 `pickle` 아카이브를 코드 실행이 없는 `safetensors` 파일과 대조하고, 비트 단위로 정확히 재개되는 원자적 5개 구획 훈련 체크포인트를 구축하며, 사전 학습된 백본을 불러올 때 누락되거나 예상치 못한 키를 감사하는 방법을 알아봅니다(:numref:`sec_read_write` 참조). 마지막으로 텐서와 모델을 GPU에 배치하고 비동기 명령 큐의 실행 시간을 정확히 측정하며, $O(\sqrt{K})$ 활성화 체크포인팅과 함께 GPU 메모리를 해부한 뒤(:numref:`sec_use_gpu` 참조), 의사 난수 시드 제어 및 GPU 결정론을 비침투적 순전파·역전파 훅과 결합합니다(:numref:`sec_repro` 참조).

<!--en:5dd576ec-->
## 참고 자료 및 더 읽을거리 {.unnumbered}

<!--en:a64691d2-->
아래 자료들은 이 장의 각 절을 보충하며, 각 항목마다 대응하는 절을 함께 표시했습니다. 별도 표기가 없는 한 모두 온라인에서 무료로 열람할 수 있습니다.

<!--en:f3e47eb0-->
**도서**

<!--en:d3974bde-->
- [Deep Learning with PyTorch (Stevens, Antiga & Viehmann)](https://web.archive.org/web/20211012030609/https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf): PyTorch 팀이 공개한 무료 PDF(아카이브 사본)로, 1부에서 :numref:`sec_model_construction` 및 :numref:`sec_parameters` 의 수준으로 텐서, 저장소, 자동 미분, `nn.Module`을 다룹니다.

<!--en:d790fd9e-->
- [Machine Learning Systems (Vijay Janapa Reddi)](https://mlsysbook.ai/): 무료 온라인 교재로, 프레임워크, 데이터 파이프라인, 훈련 인프라, 효율적 배포 등 이 장을 둘러싼 시스템 관점을 다룹니다(:numref:`sec_use_gpu`, :numref:`sec_repro` 참조).

<!--en:51311a3d-->
**강좌 및 동영상 강의**

<!--en:c7ced7f4-->
- [CMU 10-414/714: Deep Learning Systems (Chen & Kolter)](https://dlsyscourse.org/): 무료 강의 및 과제로, 자동 미분, 모듈, 초기화, GPU 지원을 갖춘 소형 프레임워크 “needle”을 직접 구현합니다(:numref:`sec_model_construction`, :numref:`sec_init_param`, :numref:`sec_use_gpu` 참조).

<!--en:7dee2f99-->
- [Neural Networks: Zero to Hero (Andrej Karpathy)](https://karpathy.ai/zero-to-hero.html): 순수 Python으로 자동 미분, 모듈, 훈련 루프를 처음부터 직접 구현하는 무료 동영상 시리즈입니다(:numref:`sec_model_construction`, :numref:`sec_custom_layer` 참조).

<!--en:b066c45d-->
- [fast.ai Part 2: Deep Learning Foundations (Howard et al.)](https://course.fast.ai/Lessons/part2.html): 모듈, 초기화, 혼합 정밀도를 포함해 텐서 연산부터 훈련 프레임워크를 다시 구축하는 무료 강좌입니다(:numref:`sec_model_construction`, :numref:`sec_init_param`, :numref:`sec_numerics` 참조).

<!--en:b24c3731-->
**튜토리얼, 노트 및 인터랙티브 자료**

<!--en:84cbfaef-->
- [PyTorch internals (Edward Yang)](http://blog.ezyang.com/2019/05/pytorch-internals/): :numref:`sec_model_construction` 보다 한 단계 아래에서 PyTorch 내부의 텐서, 스트라이드, 디스패치, 자동 미분을 안내하는 글입니다.

<!--en:565210e5-->
- [JAX: The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html): 순수 함수, 명시적 PRNG 키, JIT 제약 조건 등 JAX의 함수형 설계를 실전 주의 사항 목록으로 정리한 문서입니다(:numref:`sec_parameters`, :numref:`sec_repro` 참조).

<!--en:599e8531-->
- [Train With Mixed Precision (NVIDIA)](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html): :numref:`sec_numerics` 에서 핵심을 추린 fp16/bf16 연산과 손실 스케일링에 관한 제조사 공식 가이드입니다.

<!--en:57c07d87-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (David Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html): :numref:`sec_numerics` 의 모든 반올림 및 오버플로 문제의 기반이 되는 표준 참고 문헌입니다.

<!--en:3dcc9c62-->
- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html): 연산, 메모리 대역폭, 프레임워크 오버헤드를 제1원리부터 명쾌하게 풀어낸 글입니다(:numref:`sec_use_gpu` 참조).

<!--en:d8f41a16-->
- [safetensors (Hugging Face)](https://huggingface.co/docs/safetensors/index): 불러올 때 코드를 실행하지 않고 가중치를 공유하는 파일 형식과 이것이 pickle 기반 체크포인트를 대체한 이유를 설명합니다(:numref:`sec_read_write` 참조).

<!--en:00a668af-->
- [Reproducibility (PyTorch notes)](https://pytorch.org/docs/stable/notes/randomness.html): :numref:`sec_repro` 의 내용을 보완하는 결정론 플래그, 성능 비용 및 한계를 다룬 공식 노트입니다.

<!--en:d63f4e40-->
**핵심 논문**

<!--en:6dad5c08-->
- [Automatic Differentiation in Machine Learning: a Survey (Baydin, Pearlmutter, Radul & Siskind, 2018, *JMLR*)](https://jmlr.org/papers/v18/17-468.html): :numref:`sec_custom_layer` 의 모든 사용자 정의 그레이디언트 뒤에 있는 알고리즘인 전방·역방향 자동 미분을 총망라한 대표 서베이 논문입니다.

<!--en:f8791fdd-->
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740): :numref:`sec_numerics` 에서 다루는 fp16 + 마스터 가중치 + 손실 스케일링 기법의 원천 논문입니다.

<!--en:303a71d3-->
- [PyTorch: An Imperative Style, High-Performance Deep Learning Library (Paszke et al., 2019)](https://arxiv.org/abs/1912.01703): :numref:`sec_model_construction` 및 :numref:`sec_use_gpu` 의 명령형 스타일(즉시 실행, 자동 미분, 캐싱 할당자)의 설계 근거를 담은 논문입니다.

<!--en:8c19e674-->
딥러닝 계산: 프로토타입 코드에서 실무 시스템까지<br>**모듈 트리 · 매개변수 상태 · 초기화 · 사용자 정의 층 · 수치 형식 · 체크포인트 · GPU · 재현성**

<!--en:7ca5d243-->
::: {.slide title="배열 4개짜리 MLP에서 8B 파운데이션 모델까지"}

<!--en:961550ab-->
[시스템 과제]{.kicker}

<!--en:f970f620-->
- **메모리 용량(`128 GB` 하한)**: 8B 가중치 저장은 `bfloat16`으로 `16 GB`면 되지만, `float32` Adam 훈련에는 활성화값 계산 전에 매개변수·그레이디언트·옵티마이저 모멘트만으로 `128 GB`가 필요하다.

<!--en:c3e2c46f-->
- **수치 안정성과 정밀도**: 스케일링 없는 잔차 분기는 32개 블록에서 활성화 분산을 $2^{32}$ 배 폭증시키고, 16비트 가중치는 작은 업데이트를 반올림으로 소실시킨다.

<!--en:075308b7-->
- **내결함성, 보안 및 비동기 GPU**: 원자적 체크포인트(`96 GB`), `safetensors` 대 `pickle` 원격 코드 실행(RCE), 동기화된 GPU 타이머, 비침투적 층 훅이 필수적이다.

<!--en:798ec937-->
::: {.slide title="통합 추상화: 모델은 모듈의 트리다"}

<!--en:fc6976eb-->
[핵심 멘탈 모델]{.kicker}

<!--en:127806f1-->
- **구조화된 경로 주소 지정**: 모든 매개변수와 비훈련 버퍼는 루트 모듈에서 출발하는 경로(예: 블록 1, 층 0, 가중치)로 고유하게 식별된다.

<!--en:c82ab8fd-->
- **단일 트리 순회**: 옵티마이저 설정, 초기화, `safetensors` 직렬화, 자료형 변환, GPU 배치, 훅 모두 등록된 자식 모듈을 재귀적으로 순회한다.

<!--en:d30ce925-->
- **조용한 미등록 함정**: 모듈 레지스트리 밖의 일반 Python 속성이나 리스트에 담긴 층·텐서는 옵티마이저, 체크포인트, GPU에서 보이지 않는다.

<!--en:347e847f-->
::: {.slide title="§{num:chap_computation}장 로드맵: 아키텍처, 상태 및 실행"}

<!--en:8b8a96b7-->
[아키텍처 및 시스템 로드맵]{.kicker}

<!--en:e20c1d9c-->
- **모델 구조와 상태(§§{sec_model_construction}–§{num:sec_custom_layer})**: 모듈 트리와 `__setattr__` 등록, $16\text{ B/param}$ `fp32` Adam 하한, 가중치 공유, $(1+g^2)^N$ 잔차 분산 스케일링($g = 1/\sqrt{N}$), `RMSNorm`, 고정 버퍼, 직통 추정기.

<!--en:392bb4e2-->
- **정밀도, 입출력 및 하드웨어(§§{sec_numerics}–§{num:sec_repro})**: `fp32` 마스터 가중치와 `bf16`/`fp16` 연산, 제로카피 `safetensors`와 5개 구획 원자적 체크포인트, 비동기 GPU 큐, $O(\sqrt{K})$ 활성화 체크포인팅, PRNG 시드 제어, 순전파·역전파 훅.

<!--en:5b6075a6-->
::: {.slide title="장 전체를 관통하는 정량 벤치마크"}

<!--en:418d9f93-->
[정량 기준점]{.kicker}

<!--en:84dc51a2-->
- **매개변수와 메모리 확장(§§{sec_model_construction}–§{num:sec_parameters}, §{sec_numerics})**: 4블록 잔차 MLP($729{,}866$ 개 매개변수) 대 Llama 3 8B($291$ 개 텐서, `bf16` 추론 `16 GB`, `fp32` Adam 훈련 하한 `128 GB`).

<!--en:18c93e45-->
- **신호 안정성과 입출력(§{sec_init_param}, §{sec_read_write})**: $g = 1/\sqrt{N}$ 은 32블록 표준 편차 증가를 $\sqrt{e} \approx 1.65\times$ 이내로 억제하며(미적용 시 $65{,}536\times$), 5개 구획 `96 GB` 체크포인트는 비트 단위로 재개된다.

<!--en:7b14e43e-->
- **활성화 메모리(§{sec_use_gpu})**: $K = 16$ 개 블록을 $s = \sqrt{K} = 4$ 단위로 분할하면 스텝 피크 RAM이 $1.1\text{ GiB} \to 0.45\text{ GiB}$ 로 줄어든다.

<!--en:15d021a2-->
::: {.slide title="이 장을 학습하는 방법"}

<!--en:72fdbd10-->
[학습 및 엔지니어링 가이드]{.kicker}

<!--en:5ba38583-->
각 절은 실행 가능한 다중 프레임워크 코드와 조용한 훈련 실패를 막는 시스템 진단을 결합한다:

<!--en:93729ff5-->
- **필수 핵심 경로**: 먼저 **§{sec_model_construction}–§{sec_init_param}** 에서 모듈 등록, 매개변수·버퍼 산정, 잔차 분산 스케일링을 익힌 뒤, **§{sec_numerics}–§{sec_use_gpu}** 에서 혼합 정밀도, 안전한 체크포인팅, GPU 메모리 관리를 학습한다.

<!--en:39e92d3c-->
- **프레임워크별 관용구**: 사용 중인 프레임워크가 리스트 컨테이너, 지연 형상 추론, PRNG 상태, 그래프 컴파일을 어떻게 처리하는지 주목한다.

<!--en:4b6f6be4-->
- **즉시 적용할 진단 습관**: 작업 실행 전 매개변수·활성화 바이트 수를 계산하고, 단일 순전파로 초기 활성화 표준 편차를 확인하며, 외부 가중치를 불러올 때마다 누락·예상외 키를 감사한다.
