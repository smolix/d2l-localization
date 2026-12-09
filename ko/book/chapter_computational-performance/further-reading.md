<!--en:7902ddfd-->
# 더 읽을거리

<!--en:cfd5025b-->
이 장의 절들은 각 핵심 아이디어의 대표적인 사례를 하나씩 다루었습니다. 메모리 대역폭 하나로 그린 단일 Roofline, 단일 GPU와 그 연결 링크, 프레임워크당 하나의 컴파일러, 카드 한 장에서 메모리를 아끼는 세 가지 기법, 하나의 집합 통신 알고리즘, GPU들에 모델 상태를 나누는 한 가지 방법, 그리고 한 대의 머신 위에서 빠르게 만든 하나의 트랜스포머가 그것입니다. 두 권의 오픈 액세스 서적이 이 장 전체의 훌륭한 동반자가 되어 줍니다. [How to Scale Your Model](https://jax-ml.github.io/scaling-book/)(Austin et al., 2025)은 TPU와 GPU에 대한 Roofline, 샤딩 표기법, 집합 통신 비용을 체계적으로 풀어내며, [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)(Hugging Face, 2025)은 메모리 예산, 데이터 병렬화, ZeRO, 다중 노드 병렬화를 실증 측정치와 함께 폭넓게 조망합니다. :numref:`sec_perf_model` 의 세 가지 영역에 대한 간결한 입문 글로는 Horace He의 에세이 :cite:`He.2022` 를 권합니다.

<!--en:300df661-->
## 측정과 모델링

<!--en:f256a612-->
### 더 정교한 성능 모델

<!--en:896b73c9-->
:numref:`sec_perf_model` 의 Roofline :cite:`Williams.Waterman.Patterson.2009` 은 양방향 모두에서 오차를 낼 수 있습니다. 어떤 커널들은 72 MB L2 캐시나 공유 메모리에 들어가는 텐서가 $\beta$ 보다 빠르게 도착하기 때문에 대역폭 지붕 위에서 실행됩니다. 캐시 인지(cache-aware) Roofline :cite:`Ilic.Pratas.Sousa.2014` 은 메모리 계층의 각 수준마다 별도의 대역폭 지붕을 그리며, :citet:`Yang.Wang.Farrell.ea.2020` 의 연구에서는 딥러닝 커널에 대해 하드웨어 카운터로부터 이러한 계층별 바이트 수를 직접 읽어 냅니다. 반대로 이동 중인 바이트 수가 너무 적어(Little의 법칙, :numref:`subsec_hw-gpu`) 지붕 아래에 머무는 커널들도 있습니다. :citet:`Volkov.2016` 의 연구에서는 단일 스레드 안의 독립 명령어들이 추가 워프를 대신할 수 있으며, 초기 GPU 성능 모델들이 Little의 법칙을 잘못 적용해 처리량을 최대 1.7배까지 오예측했음을 보입니다.

<!--en:12f50225-->
### 장치 타이머와 시스템 프로파일러

<!--en:977e410a-->
`d2l.Benchmark`(:numref:`sec_perf_model`)는 시계를 읽기 전에 큐를 완전히 비우므로 실시간 훈련 루프에 넣으면 루프를 느리게 만듭니다. CUDA 이벤트(`torch.cuda.Event`)는 스트림을 비우지 않고 GPU 스트림 위에 타임스탬프를 찍지만, 그 구간에는 GPU가 호스트를 기다리며 쉰 간격도 함께 포함됩니다. :numref:`subsec_perf-profiler` 의 프로파일러는 단일 프로세스에서 가동 시간과 유휴 시간을 분리하고 Perfetto용 트레이스를 내보냅니다. NVIDIA Nsight Systems는 모든 프로세스에 걸친 OS 스레드, 메모리 복사, NCCL 호출을 하나의 타임라인 위에 올려 주며, Nsight Compute는 단일 커널을 두 지붕에 대조해 정밀 측정합니다.

<!--en:e288fbfc-->
### 입력 파이프라인

<!--en:e06cf234-->
이미지나 오디오를 훈련하는 독자라면 Python 오버헤드를 만나기 전에 굶주린 데이터 로더를 먼저 마주치곤 합니다. CPU가 다음 미니배치를 디코딩하고 증강하는 동안 GPU가 기다리는 현상입니다. 호스트의 유휴 코어 수가 GPU가 요구하는 수준에 못 미칠 때는(:numref:`subsec_hw-cpu`) 디코딩 자체를 GPU로 옮길 수 있습니다(예: NVIDIA DALI). :citet:`Mohan.Phanishayee.Raniwala.ea.2021` 의 연구에서는 여러 훈련 작업에 걸친 데이터 정체(data stall)를 분석하고 훈련 인지형 캐시와 하이퍼파라미터 스윕 간 전처리 공유를 통해 대부분의 정체 시간을 제거합니다.

<!--en:62ae0657-->
### 활용률과 목표 손실 도달 시간

<!--en:f311bb68-->
사례 연구의 대미를 장식한 커널 분해(:numref:`subsec_ft-account`)는 :citet:`Ivanov.Dryden.Ben-Nun.ea.2021` 의 연구에서 BERT에 대해 수행되었으며, 이들은 행렬 곱 사이의 메모리 대역폭 병목 커널들을 융합해 인코더 층을 $1.3\times$ 가속했습니다. 사례 연구의 `MFU` 열은 대규모 훈련 실행에서 표준으로 보고하는 지표입니다 :cite:`chowdhery2022palm`. *하드웨어 FLOPs 활용률*(hardware FLOPs utilization, HFU)은 재계산된 FLOPs까지 세므로 활성화 체크포인팅 아래에서는 MFU보다 높게 나옵니다 :cite:`Korthikanti.Casper.Lym.ea.2022`. 모델이 본래 요구하는 작업량만 인정하는 MFU만이 시스템들을 공정하게 비교합니다.

<!--en:7ebe969a-->
초당 토큰 수로 잰 처리량은 수렴에 더 많은 스텝이 필요해지는 변경이더라도 스텝 하나만 짧아지면 높은 점수를 줍니다. 그래서 modded-nanoGPT 스피드런 :cite:`Jordan.2024` 은 8개의 GPU에서 고정된 검증 손실에 도달하기까지 GPT를 훈련하는 벽시계 시간으로 변경들의 순위를 매기며, 컴파일된 커널 및 저정밀도 형식을 Muon 옵티마이저(:numref:`sec_muon`)와 결합합니다.

<!--en:a2dc8fea-->
## 하드웨어와 수 형식

<!--en:a8b82c6f-->
### 기타 가속기

<!--en:7cc73e82-->
Roofline 분석은 :numref:`tab_gpu_specs` 너머의 가속기들에도 그대로 적용됩니다. AMD Instinct MI355X, Google TPU7x, Intel Gaudi 3, AWS Trainium2는 모두 적층 HBM과 행렬 연산 유닛을 짝짓습니다. 이들의 bf16 리지 포인트는 약 230 FLOP/byte(Trainium2)부터 450 이상(Gaudi 3)에 이르러 RTX 4090의 164 FLOP/byte보다 $1.4\times$ ~ $3\times$ 높으며, 그만큼 커널 융합과 좁은 수 형식이 한층 더 중요해집니다.

<!--en:11d5e0c1-->
### 통합 메모리

<!--en:261372a5-->
단일 스트림 디코딩은 가중치가 메모리에 들어간다는 전제 아래 메모리 대역폭을 가중치 바이트 수로 나눈 값보다 빠르게 실행될 수 없습니다(:numref:`subsec_hw-two-workloads`). Apple M3 Ultra는 CPU와 GPU 사이에 최대 512 GB의 메모리를 819 GB/s로 공유합니다. 8비트로 양자화한 70B 모델(~70 GB)은 24 GB 카드에는 아예 올라가지 않지만, M3 Ultra에서는 대역폭 상한에 따라 초당 열두어 개 수준의 토큰 생성이 가능합니다. 이 같은 통합 메모리 머신은 낮은 연산 지붕을 높은 용량과 맞바꾸므로 훈련보다는 단일 스트림 추론에 적합합니다.

<!--en:12a312f2-->
### 블록 스케일링 수 형식 상세

<!--en:9ca89418-->
:numref:`subsec_hw-gpu` 의 블록 스케일은 약간의 비트 오버헤드를 덧붙입니다. OCP 마이크로스케일링 형식 :cite:`Rouhani.Zhao.More.ea.2023` 에서는 32개 값이 공유하는 8비트 2의 거듭제곱 스케일이 값당 0.25비트를 추가합니다. NVIDIA NVFP4는 16개 값마다 공유하는 fp8 스케일(값당 0.5비트)에 텐서당 fp32 스케일 하나를 더해, 각 블록의 최댓값이 2의 거듭제곱 배수 근방에 그치지 않고 fp4 표현 범위 상단인 6 부근에 정밀하게 매핑되게 합니다. 어느 쪽이든 4비트 가중치나 활성화값의 실제 저장 비용은 최대 4.5비트 이하입니다.

<!--en:4234eebd-->
## 컴파일러와 커널

<!--en:4246a638-->
### 융합 커널 직접 작성하기

<!--en:342bd9f6-->
:numref:`sec_compilation` 의 컴파일러들은 원소별 사슬과 축소 연산을 융합하지만(PyTorch 2에 대해서는 :cite:`Ansel.Yang.He.ea.2024` 참조), FlashAttention 같은 타일링 기반 알고리즘 재작성을 스스로 발견하지는 못합니다. Triton :cite:`Tillet.Kung.Cox.2019`(및 JAX의 Pallas)은 텐서 타일을 프로그래밍 기본 단위로 삼아, 작성자가 타일링과 온칩 버퍼링을 지정하면 컴파일러가 스레드, 벡터 명령어, 공유 메모리를 관리합니다. FlashAttention-2 :cite:`Dao.2024` 는 쿼리 타일에 걸쳐 병렬화하며, FlashAttention-3 :cite:`Shah.Bikshandi.Zhang.ea.2024` 은 Hopper GPU에서 데이터 이동을 텐서 코어 곱셈 및 지수 연산과 중첩시키고 fp8 지원을 추가합니다.

<!--en:090623ed-->
### 대규모 모델의 컴파일 시간

<!--en:d17843bc-->
작은 스텝을 컴파일하는 데는(:numref:`subsec_comp-wholestep`) 몇 초면 충분하지만 거대 모델을 컴파일하는 데는 프로세스당, 형상당 수 분이 걸릴 수 있습니다. 영역별 컴파일(regional compilation)은 반복되는 블록(트랜스포머 층 등)을 한 번만 컴파일해 모든 복제 층에서 재사용하며(`torch.compiler.nested_compile_region`), 영구 캐시는 프로세스 간에 컴파일 결과물을 공유합니다(`torch.compiler.save_cache_artifacts`, `jax_compilation_cache_dir`). 자동 튜닝(PyTorch의 `mode='max-autotune'`, XLA에는 기본 내장)은 컴파일 시점에 여러 행렬 곱 타일링을 직접 벤치마킹하여 초기 컴파일 시간을 더 쓰는 대신 더 빠른 스텝을 얻습니다(:numref:`subsec_comp-wholestep`).

<!--en:6f6ab4d5-->
### 훈련에서의 커널 리플레이

<!--en:578fa2da-->
기록된 CUDA 그래프는 형상과 메모리 주소를 고정합니다(:numref:`subsec_comp-overhead`). `mode='reduce-overhead'` 이면의 CUDA 그래프 트리는 공유 메모리 풀 안에서 형상별로 순전파와 역전파를 한 번씩 기록합니다. 스텝을 넘어 유지되는 텐서(예: 로깅용 손실)는 복제(clone)해 두지 않으면 다음 리플레이 때 덮어써지며, 런타임이 스텝 경계를 자동 감지하지 못할 때는 `torch.compiler.cudagraph_mark_step_begin` 으로 명시적으로 표시합니다.

<!--en:f418163a-->
### 그래프 내보내기와 초기 그래프 설계

<!--en:5ae5488c-->
캡처된 그래프는 Python 바깥에서도 실행할 수 있습니다. `torch.export` 는 그래프 단절 없이 엄격하게 전체 그래프를 캡처하며, JIT 컴파일된 JAX 함수는 모바일, 웹, 서빙 런타임 배포를 위해 StableHLO로 낮추어집니다. Theano :cite:`Bergstra.Breuleux.Bastien.ea.2010` 와 TensorFlow 1 :cite:`Abadi.Barham.Chen.ea.2016` 같은 초기 프레임워크들은 사용자가 정적 기호 그래프를 명시적으로 조립하도록 요구했지만, 추적 기반 컴파일러들은 평범한 즉시 실행 코드로부터 동일한 전체 프로그램 그래프를 복원해 냅니다 :cite:`Frostig.Johnson.Leary.2018`.

<!--en:243c0297-->
## 메모리

<!--en:ea815006-->
### 더 작은 옵티마이저 상태

<!--en:5899876d-->
:numref:`subsec_mp-anatomy` 의 매개변수당 16바이트 중 8바이트를 Adam의 두 모멘트 추정치가 차지합니다. 이를 여러 GPU에 샤딩하는 대신(:numref:`sec_sharding`), 8비트 Adam :cite:`Dettmers.Lewis.Shleifer.ea.2022` 은 정확도 손실 없이 두 모멘트를 블록 단위로 양자화해 매개변수당 2바이트로 줄이며, Adafactor :cite:`Shazeer.Stern.2018` 는 1차 모멘트를 생략하고 2차 모멘트를 행 합과 열 합으로 인수분해합니다.

<!--en:ed1ab25e-->
### 호스트 메모리와 디스크로의 오프로딩

<!--en:11df9f73-->
호스트 DRAM은 GPU 메모리보다 한 자릿수 더 크고 저렴합니다. ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` 는 fp32 마스터 가중치와 Adam 모멘트를 호스트 메모리에 두고 CPU에서 옵티마이저 업데이트를 실행하여 GPU에는 16비트 가중치와 그레이디언트만 남기며, ZeRO-Infinity :cite:`Rajbhandari.Ruwase.Rasley.ea.2021` 는 오프로딩 대상을 NVMe 드라이브까지 확장합니다.

<!--en:f5658cf5-->
### 무엇을 재계산할지 선택하기

<!--en:33201ec9-->
블록 입력만 저장하는 방식(:numref:`subsec_mp-checkpointing`, :cite:`Chen.Xu.Zhang.ea.2016`)은 트레이드오프 곡선 위의 한 점일 뿐입니다. 이항 체크포인팅(binomial checkpointing) :cite:`Griewank.Walther.2008` 은 연쇄 구조에서 저장 상태 개수가 고정되었을 때 재계산을 최소화하며, Checkmate :cite:`Jain.Jain.Nrusimha.ea.2020` 는 정수 선형 계획법으로 일반적인 계산 그래프의 최적 해를 구합니다. 현대 컴파일러들은 자동으로(PyTorch AOTAutograd의 최소 컷 파티셔너) 또는 명시적 정책을 통해(JAX의 `jax.checkpoint_policies`) 선택적 재계산을 적용하기도 합니다.

<!--en:3062a30b-->
### 단편화와 사전 할당

<!--en:ef607908-->
스텝마다 텐서 형상이 달라지면 PyTorch 캐싱 할당자가 여유 메모리를 불연속 조각들로 쪼갤 수 있으며(“예약되었으나 할당되지 않은” 메모리), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 를 설정하면 세그먼트가 제자리에서 확장될 수 있습니다. JAX에서는 기본 할당자가 시작 시 GPU 메모리의 75%를 사전 할당합니다(`XLA_PYTHON_CLIENT_PREALLOCATE=false` 로 사전 할당을 끄거나 `XLA_PYTHON_CLIENT_ALLOCATOR=vmm` 으로 CUDA 가상 메모리 관리를 사용할 수 있음).

<!--en:afbbe1cd-->
## 통신과 대규모 확장

<!--en:850e4cd9-->
### 링을 넘어서는 집합 통신 알고리즘

<!--en:7e0cc107-->
링 올리듀스(:numref:`subsec_mg-ring`)는 총 이동 바이트 수를 최소화하지만 $2(k-1)$ 번의 순차 홉이 걸립니다. 트리 알고리즘은 홉 수가 $\log_2 k$ 로 스케일링되며, NCCL은 모든 장치가 한 트리에서는 리프가 되고 다른 트리에서는 내부 노드가 되도록 상보적인 두 이진 트리를 짝짓습니다. $k$ 가 2의 거듭제곱일 때 재귀적 이등분 및 배가(recursive halving and doubling) 알고리즘은 $2\log_2 k$ 스텝 만에 링과 동일한 바이트 전송량을 달성합니다 :cite:`Thakur.Rabenseifner.Gropp.2005`.

<!--en:5f7128b4-->
### 매개변수 서버와 비동기 업데이트

<!--en:20c318c1-->
집합 통신 라이브러리가 표준으로 자리 잡기 전에는 분산 훈련이 매개변수 서버(parameter server)에서 그레이디언트를 집계했으며 :cite:`Dean.Corrado.Monga.ea.2012,Li.Andersen.Park.ea.2014`, 비동기 업데이트와 로컬 SGD :cite:`Stich.2019` 를 지원했습니다. 오래된(stale) 그레이디언트가 최적화 동역학을 바꾸기 때문에 오늘날 밀집 모델에는 동기식 올리듀스/ZeRO :cite:`Li.Zhao.Varma.ea.2020,Rajbhandari.Rasley.Ruwase.ea.2020` 가 표준이 되었지만, 초대형 희소 추천 테이블(:numref:`chap_recsys`)에서는 여전히 매개변수 서버가 널리 쓰입니다.

<!--en:8defd137-->
### 병렬화 인터페이스와 단일 머신 너머

<!--en:186506b2-->
PyTorch는 장치 메시 위에서 조합 가능한 API(`DistributedDataParallel`, `fully_shard`, `torch.distributed.tensor.parallel`, `torch.distributed.pipelining`)로 각 병렬화 전략을 노출하는 반면, JAX는 GSPMD / Shardy :cite:`Xu.Lee.Chen.ea.2021` 로 컴파일되는 이름 붙은 메시 위의 배열 배치로 모든 전략을 선언적으로 표현합니다. 다중 노드 텐서·파이프라인·전문가 병렬화[(:numref:`chap_lm_parallelism`)]{.content-visible when-profile="staging"} :cite:`shoeybi2019megatron,Narayanan.Shoeybi.Casper.ea.2021,Lepikhin.Lee.Xu.ea.2021`, fp8 훈련[(:numref:`sec_lm_low_precision`)]{.content-visible when-profile="staging"} :cite:`Micikevicius.Stosic.Burgess.ea.2022,Liu.Feng.Xue.ea.2024`, 연속 배칭과 PagedAttention[(:numref:`chap_lm_serving`)]{.content-visible when-profile="staging"} :cite:`Yu.Jeong.Kim.ea.2022,Kwon.Li.Zhuang.ea.2023`, 그리고 가중치 양자화[(:numref:`chap_lm_compression`)]{.content-visible when-profile="staging"}는 [현재 준비 중인 언어 모델 부에서 다룰 주제입니다]{.content-hidden when-profile="staging"}[언어 모델 부에서 본격적으로 전개합니다]{.content-visible when-profile="staging"}.

<!--en:191246a0-->
[토론](https://d2l.discourse.group/t/36854)
