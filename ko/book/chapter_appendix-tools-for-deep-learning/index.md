<!--en:8fb4d2dc-->
# 딥러닝을 위한 도구

<!--en:52543bfb-->
대부분의 독자는 이 책의 코드를 노트북 컴퓨터나 브라우저 탭에서 처음 실행합니다. 주피터 노트북을 열고, 셀을 실행하고, 학습률을 바꾼 뒤 다시 실행하는 식입니다. 하지만 머지않아 무언가가 한계에 부딪힙니다. 모델이 노트북 컴퓨터의 메모리보다 더 큰 용량을 요구하거나, 훈련을 한 번 돌리는 데 일주일이 걸리거나, 주말 프로젝트용으로 내려받은 오픈 언어 모델이 초당 세 단어밖에 쓰지 못하는 상황이 찾아옵니다. 겉보기에는 각각 어떤 제품을 써야 할지의 문제처럼 보이지만, 그 이면에는 늘 똑같은 몇 가지 질문이 되풀이됩니다. 작업이 메모리에 들어가는가, 무엇이 속도를 제한하는가, 그리고 완결된 결과를 얻는 데 비용이 얼마나 드는가 하는 점입니다.

<!--en:35dc7d83-->
제품은 몇 달 만에도 바뀌지만, 그 답은 훨씬 오래 지속되는 몇 가지 원칙 위에 서 있습니다. 메모리 용량은 애초에 실행 가능 여부를 결정하므로, 속도를 높이기 전에 작업이 메모리에 들어가는지부터 확인합니다. 언어 모델이 텍스트를 생성할 때는 새 토큰마다 사용하는 모든 가중치를 메모리에서 한 번씩 읽어 오므로, 메모리 대역폭이 생성 속도를 결정합니다. 시간당 요금이 가장 저렴한 머신이라도 실행 속도가 느리거나 도중에 작업이 실패한다면 가장 저렴한 실험이 되지 못하므로, 완료된 결과당 비용을 기준으로 비교합니다. 또한 기록된 정보만으로 다시 실행할 수 없는 결과는 검증하거나 발전시킬 수 없으므로, 재현성은 첫 번째 셀부터 워크플로의 일부여야 합니다. :numref:`chap_performance` 에서는 프로그램의 성능이 산술 연산, 메모리 대역폭, 또는 연산 발행 오버헤드에 의해 제한된다는 점을 살펴보았습니다. 이러한 원칙은 그 성능 모델을 무엇을 실행하고, 임대하고, 구매하고, 배포할지 결정하는 문제에 그대로 적용한 것입니다.

<!--en:f8af5c3c-->
이 장은 단일 대화형 노트북에서 출발해 다중 머신 훈련과 프로덕션 서빙으로 나아갑니다. 먼저 일상적으로 코드가 실행되는 환경부터 살펴봅니다. 결과가 숨겨진 실행 이력에 좌우되지 않도록 주피터 커널 상태와 로컬 `uv` 환경을 관리하는 방법(:numref:`sec_interactive_development`), 로컬 설치 없이 Colab과 Kaggle에서 노트북을 실행하는 방법(:numref:`sec_hosted_notebooks`), 그리고 임대 클라우드 가속기의 비용을 완료된 결과당 총비용 기준으로 산정하는 방법(:numref:`sec_cloud_instances`)을 다룹니다. 다음으로 하드웨어와 외부 아티팩트로 눈을 돌려, 메모리 용량·대역폭·연산 한계를 바탕으로 구매할 장비를 고르는 법(:numref:`sec_hardware_buyers`)과 공개 허브에서 사전 훈련된 모델과 데이터셋을 탐색·평가·버전 고정·라이선스 검토하는 법(:numref:`sec_software_ecosystem`)을 알아봅니다. 마지막으로 여러 머신과 기여자 규모로 확장하여, 다중 가속기에 훈련을 분할하는 법(:numref:`sec_training_systems`), 지연 시간 목표 아래에서 동시 사용자를 서빙하는 법(:numref:`sec_model_serving`), 그리고 이 책 자체가 단일 소스 마크다운 파일로부터 어떻게 빌드되고 유지보수되는지(:numref:`sec_developers_guide`)를 살펴봅니다.

<!--en:7da7f1cb-->
가격, 제품명, 할당량, 라이브러리 버전은 빠르게 바뀝니다. 이러한 수치를 인용하는 절에서는 각각의 기준 시점을 함께 명시하므로, 실제로 사용하기 전에 최신 정보를 확인하시기 바랍니다.

<!--en:604fe18a-->
자동 생성되는 유틸리티 및 `d2l` API 문서는 검색 가능한 HTML 레퍼런스 페이지로 제공됩니다. 이 두 페이지는 본문 학습 순서나 PDF 판본에는 포함되지 않습니다.

<!--en:5dd576ec-->
## 참고 자료 및 더 읽을거리 {.unnumbered}

<!--en:71077584-->
아래 자료들은 단일 머신에서의 작업부터 대규모 훈련 및 서빙에 이르기까지 이 장의 각 절과 함께 읽을 수 있는 참고 자료입니다. 모두 온라인에서 무료로 열람할 수 있습니다.

<!--en:1a925603-->
**시스템 및 스케일링**

<!--en:3474c6d3-->
- [How to Scale Your Model — Austin et al., Google DeepMind (2025)](https://jax-ml.github.io/scaling-book/): 측정 전에 성능을 예측하는 방법을 다루는 온라인 교재로, :numref:`sec_hardware_buyers`, :numref:`sec_training_systems`, :numref:`sec_model_serving` 의 바탕이 되는 Roofline 모델, TPU 및 GPU 구조, 병렬화, 추론 산술을 구체적인 수치와 함께 계산해 보입니다.

<!--en:783b25e3-->
- [The Ultra-Scale Playbook — Hugging Face (2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook): 최대 512개 GPU에서 측정한 4,000건 이상의 실행 결과를 바탕으로 작성된 GPU 클러스터 훈련 가이드로, 상세한 메모리 예산과 병렬화 트레이드오프를 통해 :numref:`sec_training_systems` 의 내용을 확장합니다.

<!--en:1cb373fe-->
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/): 토큰화부터 분산 훈련과 추론까지 언어 모델을 처음부터 끝까지 직접 구현하는 YouTube 강의 및 GitHub 과제로, :numref:`sec_training_systems` 및 :numref:`sec_model_serving` 에 맞춰 함께 볼 수 있는 강좌 자료입니다.

<!--en:98115f0f-->
- [GPU MODE lectures](https://github.com/gpu-mode/lectures): CUDA 기초부터 FlashAttention과 양자화까지의 영상, 슬라이드, 노트북 모음으로, :numref:`sec_hardware_buyers` 에서 한계를 추정하는 커널들을 직접 작성해 보고자 하는 독자에게 적합합니다.

<!--en:38908ea7-->
**성능 중심 사고**

<!--en:a4fc976e-->
- [Making Deep Learning Go Brrrr From First Principles — Horace He (2022)](https://horace.io/brrr_intro.html): 프로그램 실행 시간을 연산, 메모리 대역폭, 오버헤드로 나누어 설명하는 짧은 글로, :numref:`sec_hardware_buyers` 의 핵심 구분법을 뒷받침합니다.

<!--en:46a39da1-->
- [Transformer Inference Arithmetic — kipply (2022)](https://kipp.ly/p/transformer-inference-arithmetic): KV 캐시 크기와 디코딩의 대역폭 한계를 손으로 직접 유도한 글로, :numref:`sec_hardware_buyers` 및 :numref:`sec_model_serving` 에서 사용하는 추정식의 바탕이 됩니다.

<!--en:c18a5abb-->
- [Accelerating Generative AI with PyTorch II: GPT, Fast — PyTorch team (2023)](https://pytorch.org/blog/accelerating-generative-ai-2/): [gpt-fast](https://github.com/meta-pytorch/gpt-fast) 코드와 함께 제공되며, 컴파일, 양자화, 추측 디코딩, 텐서 병렬화를 활용해 1,000줄 미만의 PyTorch 코드로 추론 속도를 단계적으로 거의 10배까지 끌어올리는 과정을 보여줍니다.

<!--en:e6855df9-->
- [Which GPU for Deep Learning? — Tim Dettmers (2023)](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/): 마지막 업데이트가 2023년 1월이라 하드웨어 예시는 오래되었지만, 워크로드로부터 GPU를 선택하는 방법론은 :numref:`sec_hardware_buyers` 의 내용을 잘 보완합니다.

<!--en:5d8b025f-->
**서베이 논문**

<!--en:5f8b0eff-->
- [A Survey on Efficient Inference for Large Language Models — Zhou et al. (2024)](https://arxiv.org/abs/2404.14294): 데이터·모델·시스템 수준의 추론 최적화를 체계적으로 분류하고 대표 기법들의 비교 실험을 제시하며, :numref:`sec_model_serving` 의 배경지식을 제공합니다.

<!--en:774f6e59-->
- [A Survey on Large Language Model Acceleration Based on KV Cache Management — Li et al. (2024)](https://arxiv.org/abs/2412.19442): :numref:`sec_model_serving` 에서 소개하는 KV 캐시의 저장, 압축, 축출 기법을 정리하고 엄선된 논문 목록을 함께 제공합니다.

<!--en:eeeb051a-->
**최신 동향 파악하기**

<!--en:bd3915f4-->
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) 및 [llama.cpp 토론](https://github.com/ggml-org/llama.cpp/discussions): 신규 모델 공개 소식, 양자화 결과, 하드웨어 실측치, 재현 시도가 공유되며, :numref:`sec_software_ecosystem` 에서 이러한 정보원을 검증하는 방법을 다룹니다.

<!--en:0b9f61a6-->
- [Pro Git — Chacon and Straub](https://git-scm.com/book/en/v2): 무료 온라인 도서로, 1~3장과 6장에서 :numref:`sec_developers_guide` 의 전제가 되는 Git 및 풀 리퀘스트 워크플로를 다룹니다.

<!--en:e76fff19-->
딥러닝을 위한 도구: 로컬 노트북부터 분산 클러스터와 서빙까지<br>**재현 가능한 커널 · 호스팅 런타임 · 클라우드 경제성 · 하드웨어 Roofline · 오픈 가중치 아티팩트 · 분산 훈련 · 추론 엔진**

<!--en:c169e67c-->
::: {.slide title="모든 도구 선택 이면의 네 가지 시스템 질문"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:6a02baab-->
- **1. 메모리에 들어가는가?** 훈련 시에는 매개변수, 그레이디언트, 옵티마이저 모멘트($16N$), 활성화값이 VRAM에 상주하며, OOM이 발생하면 FLOP/s를 따지기도 전에 실행이 중단된다.

<!--en:d07db932-->
- **2. 무엇이 처리량을 제한하는가?** 훈련과 프롬프트 프리필은 연산 병목인 반면, 배치 1 자기회귀 디코딩은 메모리 대역폭 병목이다.

<!--en:63b97272-->
- **3. 비용과 재현성:** 환경 설정, 이그레스, 스팟 복구를 포함한 완료 결과당 총비용을 최적화하고 첫 셀부터 환경과 SHA를 고정한다.

<!--en:517c847d-->
::: {.slide title="시스템 규모 산정을 위한 세 가지 제1원리 수식"}

<!--en:b2d9898b-->
[정량 규칙]{.kicker}

<!--en:7fd2b1d8-->
- **훈련 상태 및 연산량(§{sec_hosted_notebooks}, §{sec_hardware_buyers}, §{sec_training_systems}):** 혼합 정밀도 Adam은 매개변수 $N$ 개와 토큰 $D$ 개에 대해 $16\text{ B/param}$ 와 $C \approx 6ND\text{ FLOPs}$ 를 사용한다.

<!--en:50b9507a-->
- **디코드 및 체크포인트 주기(§{sec_hosted_notebooks}–§{num:sec_model_serving}):** 배치 1 디코드는 대역폭 $\beta$ 로 $B_w + B_{\text{kv}}$ 를 스트리밍하며, Young의 법칙은 $\tau^* = \sqrt{2\delta M}$ 마다 체크포인트를 저장한다.

<!--en:d694597f-->
::: {.slide title="§{num:chap_appendix_tools}장 로드맵: 노트북 컴퓨터에서 프로덕션까지"}

<!--en:00be04d1-->
[장 구성]{.kicker}

<!--en:ad3d532b-->
- **§{sec_interactive_development}–§{num:sec_cloud_instances} 노트북, 호스팅 VM 및 클라우드:** 커널 상태 관리 원칙, `uv` 잠금 파일, Colab/Kaggle 영속성, 완료 결과당 클라우드 비용.

<!--en:46b2f579-->
- **§{sec_hardware_buyers}–§{num:sec_software_ecosystem} 하드웨어 및 생태계:** 용량 대 대역폭 Roofline, MoE용 통합 메모리, Arena Elo 분해능, `safetensors`/SHA 버전 고정.

<!--en:931e7f99-->
- **§{sec_training_systems}–§{num:sec_utils} 스케일링, 서빙 및 D2L 내부 구조:** DDP/FSDP2, 3D 병렬화, 연속 배칭, PagedAttention, D2L 단일 소스 빌드.

<!--en:8142e7ce-->
::: {.slide title="장 전반에서 다루는 구체적 실전 벤치마크"}

<!--en:05adf916-->
[학습 흐름]{.kicker}

<!--en:06cebc8a-->
- **재현 가능한 환경과 경제성(§{sec_interactive_development}–§{num:sec_cloud_instances}):** `uv pip sync`, 환경 지문, 4090 / A100 / H100 전반의 엔지니어 시간 포함 클라우드 비용 모델.

<!--en:f26e36ed-->
- **규모 산정 및 검증(§{sec_hardware_buyers}–§{num:sec_software_ecosystem}):** 7B 훈련 상태(전체 미세 조정 $78\text{ GiB}$ 대 QLoRA $\sim 4\text{ GiB}$), 디코드 상한, Bradley–Terry 표준 오차($347/\sqrt{v}$), 불변 매니페스트.

<!--en:e6bc6299-->
- **분산 훈련, 서빙 및 빌드(§{sec_training_systems}–§{num:sec_developers_guide}):** 8-GPU FSDP2($22\text{ GiB}$ 대 DDP $95\text{ GiB}$), 연속 배칭 시뮬레이터, 접두사 출력 해싱.

<!--en:5ec7fbd8-->
::: {.slide title="이 장을 읽는 법과 최신 정보 유지하기"}

<!--en:123f19cf-->
[학습 가이드]{.kicker}

<!--en:33b7fe08-->
- **즉시 환경 구축(§{sec_interactive_development}–§{num:sec_hosted_notebooks}):** `uv`로 로컬에서 책의 노트북을 실행하거나 휘발성 세션에서 작업 손실 없이 Colab·Kaggle을 쓰려면 여기부터 시작한다.

<!--en:50ebd20b-->
- **인프라 의사 결정(§{sec_cloud_instances}–§{num:sec_software_ecosystem}):** 클라우드 GPU 임대, 워크스테이션 조립, Hugging Face 오픈 가중치 체크포인트 도입 전에 읽는다.

<!--en:ecb18b1a-->
- **확장 및 기여(§{sec_training_systems}–§{num:sec_utils}):** 다중 GPU 훈련과 LLM 서빙은 §{num:chap_performance}장(*연산 성능*)과 함께 §{sec_training_systems}–§{num:sec_model_serving}을 학습하고, D2L 기여는 §{sec_developers_guide}, `d2l` 유틸리티는 §{sec_utils}를 참고한다.

<!--en:c10e68dc-->
- **동반 참고 자료:** Google DeepMind의 *How to Scale Your Model*, Hugging Face의 *Ultra-Scale Playbook*, Stanford CS336 강좌를 함께 참고한다.

<!--en:05480b67-->
**다음 절(§{sec_interactive_development} 노트북):** 주피터 커널 실행 모델의 작동 원리, 숨겨진 상태가 재현성을 깨뜨리는 이유, 그리고 `uv`로 결정론적 로컬 환경을 구축하는 방법을 살펴본다.
