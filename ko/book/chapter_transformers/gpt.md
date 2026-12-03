<!--en:e6e75e3c-->
# 디코더 전용 언어 모델(GPT)

<!--en:944e72b3-->
단일 `TransformerBlock`(:numref:`sec_transformer-block`)은 $d$ 차원 토큰 표현 시퀀스를 동일한 형상 $(B, T, d)$ 의 시퀀스로 사상합니다. 인과적 트랜스포머 블록 스택을 자기회귀 **생성형 사전학습 트랜스포머(Generative Pre-trained Transformer, GPT)** :cite:`Radford.Narasimhan.Salimans.ea.2018,Radford.Wu.Child.ea.2019,brown2020language` 로 만들려면 두 경계 층 사이에 $L$ 개의 블록을 감싸 넣습니다(:numref:`fig_gpt-stack`).

<!--en:262e4135-->
1. **입력 임베딩:** 토큰 임베딩 테이블 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 가 이산 토큰 ID $x_1, \dots, x_T \in \{0, \dots, V-1\}$ 를 $\mathbb{R}^d$ 의 벡터로 사상합니다(어텐션 내부에서 회전 위치 임베딩을 쓰지 않을 때는 학습된 절대 위치 임베딩 $\mathbf{P} \in \mathbb{R}^{T_{\max} \times d}$ 를 선택적으로 더함).

<!--en:d5a9b5f5-->
2. **최종 정규화와 언어 모델링 헤드:** $L$ 개의 인과적 `TransformerBlock` 층을 통과한 뒤 최종 정규화 층이 잔차 스트림 $\mathbf{H}^{(L)}$ 을 안정화하고, 선형 헤드가 각 위치 $t$ 를 다음 토큰 로짓 $\mathbf{Z} = \textrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$ 으로 투영합니다. 이때 출력 투영 가중치를 입력 임베딩 테이블 $\mathbf{E}$ 와 **공유**(가중치 공유, weight tying)합니다 :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`.

<!--en:81ff1f71-->
## 블록에서 언어 모델로

<!--en:fd61d568-->
![아래에서 위로 따라가는 GPT 구조. 테이블 $\mathbf{E}$ 가 토큰 ID를 잔차 스트림에 임베딩하고, $L$ 개의 인과적 `TransformerBlock` 층이 스트림을 읽고 쓰며, 최종 정규화와 전치 테이블 $\mathbf{E}^\top$ 가 각 위치의 벡터를 어휘 사전 전체의 로짓으로 변환합니다. 여기에 그린 현대 구성은 각 어텐션 층 내부에서 RoPE로 쿼리와 키를 회전시키며, GPT-2는 그 대신 최하단에서 학습된 위치 벡터를 한 번 더합니다.](../img/mdl-transformers-gpt-stack.svg)

<!--en:b237ddab-->
각 블록 내부에서 `CausalAttention`은 쿼리, 키, 값 투영을 하나로 융합하고, **그룹 쿼리 어텐션**(`num_kv_heads` $\le$ `num_heads`, :numref:`sec_multihead-attention`)을 지원하며, 선택적으로 **RoPE**(`rope=True`, :numref:`sec_positional-information`)를 통해 쿼리와 키를 회전시키고, 위치 $t$ 가 $s \le t$ 인 위치에만 어텐션을 기울이도록 인과 마스크를 적용합니다.

<!--en:e7d6e73a-->
`GPT` 클래스는 설정 가능한 `TransformerBlock` 모듈 `num_blks`개를 쌓고(기본값은 `norm='rms'`, `act='swiglu'`, `pos='rope'`, `pre_norm=True`이며 GPT-2의 `norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True`도 함께 지원함) 출력 투영 가중치를 토큰 임베딩 테이블 `token_emb`와 공유합니다.

<!--en:84d78175-->
GPT-2 :cite:`Radford.Wu.Child.ea.2019` 및 :numref:`subsec_signal-propagation` 의 분석을 따라 `init_weights`는 선형 및 임베딩 가중치를 $\mathcal{N}(0, 0.02^2)$ 에서 표집하되, 각 블록의 두 잔차 출력 투영(`attention.W_o`와 `ffn.W_2`)은 $1 / \sqrt{2L}$ 배로 스케일링합니다.

<!--en:fb50dd93-->
## WikiText-103에서 바이트 수준 GPT 학습하기

<!--en:9cc86c11-->
밑바닥부터 수행하는 실험을 외부 의존성 없이 완결적으로 유지하고 토크나이저에 따른 부수 효과를 배제하기 위해, 길이 $T = 128$ 바이트인 윈도 $B = 64$ 개로 이루어진 미니배치(스텝당 $8{,}192$ 토큰)를 사용해 **WikiText-103** :cite:`Merity.Xiong.Bradbury.ea.2016` 의 원시 UTF-8 바이트($V = 256$) 위에서 직접 학습합니다.

<!--en:814b7e8f-->
또한 바로 학습에 투입할 수 있도록 새로 초기화된 `GPT`를 생성하는 편의 생성자 `gpt(...)`를 정의합니다.

<!--en:866ed5c7-->
`gpt`는 모델을 GPU로 옮기고 `torch.compile`로 컴파일하며 fp32 행렬 곱이 tf32 텐서 코어를 활용하도록 설정합니다.

<!--en:5817e1c3-->
`gpt`는 모델마다 `d2l.get_key()`에서 새로운 무작위 가중치를 표집합니다.

<!--en:733fa8be-->
### 자기회귀 목적 함수

<!--en:95a106fa-->
입력 윈도 $\mathbf{x} = (x_1, \dots, x_T)$ 와 한 칸 이동한 타깃 윈도 $\mathbf{y} = (x_2, \dots, x_{T+1})$ 이 주어졌을 때, 인과 마스크는 출력 로짓의 $t$ 번째 행 $\mathbf{z}_t \in \mathbb{R}^V$ 이 오직 $(x_1, \dots, x_t)$ 에만 의존하도록 보장합니다. 학습 과정은 $T$ 개 모든 위치에 걸친 평균 교차 엔트로피 손실을 병렬로 최소화합니다.

<!--en:c6c365dc-->
아무 학습도 일어나지 않은 초기화 시점에는 모델이 모든 바이트에 거의 균등한 확률 $1/V$ 을 부여하므로, 초기 교차 엔트로피 손실은 $\ln V = \ln 256 \approx 5.55$ nats/byte에 가깝습니다. 먼저 $5 \times 5$ 하삼각 인과 마스크와 함께 한 칸 이동한 입력–타깃 윈도 쌍 `(X[0], Y[0])`을 살펴봅니다.

<!--en:9498ccb7-->
새로 초기화된 6-블록 `GPT`(약 $\approx 4.79\textrm{M}$ 개 매개변수)를 검증 미니배치에서 평가하면 학습 전 교차 엔트로피가 $\ln 256 \approx 5.55$ nats/byte 근처에 자리함을 확인할 수 있습니다.

<!--en:ce741cf0-->
### 학습 레시피(`LMOptimizer`)

<!--en:e2373fd9-->
현대 LLM 사전학습은 **AdamW**(:numref:`sec_adam`, 기본적으로 표준 모멘텀 매개변수 $\beta_1 = 0.9, \beta_2 = 0.999$ 를 쓰며 대규모 배치 실행에서는 $\beta_2 = 0.95$ 사용)에 **선택적 가중치 감쇠**(임베딩, 편향, 1차원 정규화 스케일은 제외하고 2차원 선형 투영 행렬에만 가중치 감쇠 $\lambda = 0.1$ 적용), **선형 웜업 후 코사인 학습률 감쇠**(:numref:`sec_scheduler`), 그리고 **전역 그레이디언트 노름 클리핑**($\|\nabla \mathcal{L}\|_2 \le 1.0$)을 결합합니다.

<!--en:eaaa29d2-->
6-블록 바이트 수준 `GPT`($d = 256, H = 8, L = 6$, 약 $\approx 4.8\textrm{M}$ 개 매개변수)를 1,000 스텝(약 $\approx 8.2\textrm{M}$ 바이트) 동안 학습시키면 검증 교차 엔트로피가 영어 위키백과 텍스트의 경험적 유니그램 엔트로피($3.17$ nats/byte)와 경험적 바이그램 엔트로피($2.45$ nats/byte)보다 훨씬 낮은 수준까지 내려갑니다.

<!--en:43e6d2c9-->
비교 기준을 삼기 위해 학습 말뭉치의 첫 $10\textrm{M}$ 바이트에서 경험적 유니그램 및 바이그램 바이트 엔트로피를 직접 계산하여, 6-블록 트랜스포머가 국소적인 문자 통계를 얼마나 넘어서는지 확인해 봅니다.

<!--en:37066329-->
## 통제된 비교 실험

<!--en:4f14bb99-->
### 실행 간 산포와 FFN 활성화 함수(`SwiGLU` 대 `GELU`)

<!--en:f68c6a84-->
무작위 시드 잡음과 실질적인 아키텍처 개선 효과를 구분하기 위해, 기본 `SwiGLU` 모델과 매개변수 수를 맞춘 `GELU` 모델(`act='gelu'`)을 각각 독립적인 시드 세 개로 학습시킵니다.

<!--en:34a102dc-->
무작위 시드에 따른 실행 간 변동 폭은 $\sim 0.01$ nats/byte에 불과한 반면, 동일한 매개변수 및 FLOP 예산에서 `SwiGLU`는 `GELU`를 일관되게 $\sim 0.06$ nats/byte 앞섭니다.

<!--en:1f5e6636-->
`train_lm`을 활용하면 :numref:`sec_transformer-block` 의 또 다른 설계 선택지인 정규화 배치도 검증할 수 있습니다. 초기화 시점만 놓고 보면 :numref:`subsec_signal-propagation` 에서 확인했듯 `init_weights`가 사용하는 가중치 스케일 $0.02$ 에서는 사후 정규화에도 별다른 문제가 없었습니다. 토큰들은 서로 분리된 채 유지되고 쿼리 그레이디언트도 살아남습니다. 하지만 사후 정규화가 실제로 *학습*까지 똑같이 잘되는지는 별개의 문제입니다. 사후 정규화 블록(`pre_norm=False`)을 쓴 동일 모델을 웜업 500 스텝, 본 실험과 같은 100 스텝, 웜업 없음의 세 조건으로 학습시켜 봅시다. 최대 학습률은 세 실험 모두 본 실험과 동일합니다.

<!--en:538ce59d-->
결과는 웜업 길이에 따라 갈립니다. 사전 정규화 모델을 바이트당 약 $1.34$ nats까지 학습시켰던 100 스텝 웜업 조건에서 사후 정규화 모델은 $3.17$ 에 머무르며, 웜업 없는 실행도 마찬가지입니다. 이 숫자는 앞서 계산한 유니그램 엔트로피와 정확히 같습니다. 즉, 이 두 모델은 각 바이트의 출현 빈도만 배웠을 뿐 선행 바이트에 대해서는 아무것도 배우지 못했습니다. 초기 업데이트가 너무 컸기 때문입니다. 몇 스텝 만에 학습률이 정점으로 치솟으면 어텐션과 FFN 서브층의 출력이 그것이 더해지는 정규화된 잔차 스트림보다 훨씬 커집니다. 그러면 뒤따르는 정규화 이후 모든 토큰이 거의 똑같은 최종 벡터로 수렴하고, 모든 위치에서 벡터가 같으니 바이트 빈도밖에 예측할 수 없게 됩니다. 토큰들을 다시 떼어 놓을 수 있는 그레이디언트 역시 토큰 산포와 함께 수축하므로(:numref:`subsec_signal-propagation`) 학습이 끝내 회복되지 않습니다.

<!--en:eae6523d-->
웜업을 500 스텝으로 늘리면 서브층 출력이 스트림보다 작게 유지되어 사후 정규화 모델도 사전 정규화 모델보다 약간 뒤처지는 바이트당 약 $1.38$ nats까지 학습됩니다. 결국 사전 정규화에는 충분한 웜업이 사후 정규화에는 부족합니다. 그 경계가 정확히 어디인지는 단정할 수 없습니다. 경계가 칼로 자르듯 뚜렷하지 않아서 중간 정도의 웜업 길이에서는 어떤 실행은 학습되고 어떤 실행은 붕괴하기 때문입니다. 이것이 바로 :citet:`xiong2020layer` 에서 원형 트랜스포머에 대해 보고한 현상입니다. 사후 정규화는 긴 웜업을 필요로 하는 반면, 사전 정규화는 웜업 없이도 학습되며 더 빠르게 수렴합니다.

<!--en:64302a93-->
### 동등 규모의 순환 신경망 기준선과의 비교

<!--en:b3e05a88-->
**동일한 매개변수 수**($d_{\textrm{rnn}} = 1920$, 약 $\approx 4.7\textrm{M}$ 개 매개변수)와 학습 스텝이 주어졌을 때, 6-블록 `GPT`는 순환 언어 모델(`d2l.RNNLM`, :numref:`sec_rnn-scratch`)과 비교해 어떤 성능을 보일까요? RNN 학습률을 $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ 에 걸쳐 탐색하고 윈도 위치 $t \in \{0, \dots, 127\}$ 에 따른 검증 손실(`loss_by_position`)을 비교해 봅니다.

<!--en:ce65c29b-->
이제 후보 최대 학습률 $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ 마다 두 개의 `RNNLM` 시드를 학습시키고, 가장 성능이 좋은 순환 신경망 실행을 윈도 위치 $t \in \{0, 1, 4, 16, 64, 127\}$ 에 걸쳐 `GPT`와 비교합니다.

<!--en:ff339a19-->
단 1바이트의 문맥만 주어지는 위치 $t = 0$ 에서는 `GPT`와 `RNNLM`이 거의 동일한 손실에서 출발합니다. 그러나 앞선 프리픽스 문맥이 길어질수록($t \to 127$) 트랜스포머의 검증 손실이 RNN보다 훨씬 가파르게 떨어집니다. 과거 이력을 $t$ 번의 순차적 순환 스텝으로 압축해 전달하는 대신 셀프 어텐션이 임의의 이전 바이트를 $O(1)$ 홉 만에 직접 읽어 오기 때문입니다.

<!--en:dd17b6a9-->
## 모델에서 샘플링하기

<!--en:0adf0f45-->
자기회귀 생성(`GPT.generate`)은 한 번에 토큰 하나씩을 이어붙입니다. 매 스텝마다 현재 프리픽스를 모델에 통과시키고, 마지막 위치의 로짓 $\mathbf{z}_t$ 를 **온도(temperature)** $\tau > 0$ 으로 나눈 뒤, 선택적으로 가장 큰 **상위-$k$**(top-k)개 로짓을 제외한 나머지를 $-\infty$ 로 마스킹하고 :cite:`Fan.Lewis.Dauphin.2018`, $\textrm{softmax}(\mathbf{z}_t / \tau)$ 에서 다음 토큰을 표집합니다($\tau \to 0$ 극한인 탐욕적 디코딩은 `top_k=1`인 경우에 해당함).

<!--en:1411ac05-->
세 가지 `(temperature, top_k)` 설정으로 `'The history of the '` 뒤에 이어지는 120바이트를 샘플링해 보면, 낮은 온도와 상위-$k$ 필터링이 다양성과 국소적 일관성 사이를 어떻게 절충하는지 확인할 수 있습니다.

<!--en:55654c67-->
## 사전학습된 GPT-2(`124M`) 불러오기

<!--en:f0f02b4c-->
앞서 구현한 `GPT` 클래스는 `norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True`를 지원하므로, OpenAI의 124M 매개변수 **GPT-2 Small** 아키텍처($V = 50{,}257, d = 768, H = 12, L = 12, T_{\max} = 1024$)를 그대로 인스턴스화하고 공식 `model.safetensors` 가중치와 바이트 수준 BPE 토크나이저(`gpt2_tokenizer`)를 직접 불러올 수 있습니다.

<!--en:7b9fd19b-->
:OpenAI GPT-2 `safetensors` 체크포인트 키와 `GPT` 모듈 속성의 대응 관계(`Conv1D` 가중치의 형상은 `(in, out)`임).

<!--en:c5fb60ea-->
| 체크포인트 텐서 | `GPT` 속성 | 비고 |

<!--en:1ca501b3-->
| `wte.weight` | `token_emb` | 출력 헤드와 가중치 공유 (`V x d`) |

<!--en:eb6ceffb-->
| `wpe.weight` | `pos_emb` | 학습된 위치 벡터 1,024개 |

<!--en:313df5ab-->
| `h.i.ln_1`, `h.i.ln_2` | `blks[i].norm1`, `blks[i].norm2` | 어텐션 전·FFN 전 LayerNorm |

<!--en:e3970ec6-->
| `h.i.attn.c_attn` | `blks[i].attention.W_qkv` | 융합 QKV (`Conv1D`) |

<!--en:69291e63-->
| `h.i.attn.c_proj` | `blks[i].attention.W_o` | 출력 투영 (`Conv1D`) |

<!--en:003065c0-->
| `h.i.mlp.c_fc`, `h.i.mlp.c_proj` | `blks[i].ffn.W_1`, `blks[i].ffn.W_2` | 2층 GELU MLP (`Conv1D`) |

<!--en:98bf1e30-->
| `ln_f` | `norm` | 출력 헤드 직전의 최종 LayerNorm |

<!--en:4824c297-->
`nn.Linear`는 `(out, in)` 형상으로 저장하므로 `load_gpt2`는 모든 `Conv1D` 가중치를 전치합니다.

<!--en:8859f6c7-->
`nnx.Linear` 커널은 `Conv1D`와 같은 `(in, out)` 레이아웃이므로 `load_gpt2`는 가중치를 그대로 복사합니다.

<!--en:b438f4fa-->
*타임머신*(The Time Machine)의 첫 문단에 대한 토큰당 교차 엔트로피(약 $\approx 3.9$ nats/token, 즉 혼란도 $\approx 49$)를 계산하고 이어지는 문장을 생성해 봄으로써 불러온 체크포인트를 검증합니다.

<!--en:1c822607-->
사전학습된 가중치가 검증되었으므로 탐욕적 디코딩(`top_k=1`)으로 `gpt2.generate`에 프롬프트를 넣어 결정론적 연속 문장을 생성할 수 있습니다.

<!--en:b394b9f9-->
서브워드 토큰 40개에 대해 확률적 상위-$k$ 샘플링(`temperature=0.8, top_k=50`)으로 전환하면 유창하고 다양한 완성 결과를 얻습니다.

<!--en:02e337a2-->
## 현대 표준 레시피

<!--en:2b297386-->
2019년의 `load_gpt2()` 설정과 기본 `GPT` 설정을 비교하면 현대 오픈 가중치 디코더 전용 언어 모델을 규정하는 네 가지 핵심 업그레이드가 분명히 드러납니다(:numref:`tab_modern-recipe`).

<!--en:1a5e47de-->
1. **정규화:** `LayerNorm` 대신 편향 없는 사전 정규화 `RMSNorm`(:numref:`subsec_rmsnorm`)을 사용하며, 흔히 헤드별 **QK-Norm**(:numref:`subsec_qk-norm`)이나 서브층 출력 정규화(OLMo 2, Gemma 3)를 함께 배치합니다.

<!--en:db5a8885-->
2. **위치 인코딩:** 고정된 학습 위치 테이블 `wpe` 대신 각 어텐션 층 내부에 **회전 위치 임베딩(RoPE)**(:numref:`sec_positional-information`)을 적용합니다.

<!--en:14c0d153-->
3. **피드포워드 신경망:** 2층 `GELU` MLP 대신 편향 없는 게이트형 **`SwiGLU`**(또는 `GeGLU`)를 사용합니다.

<!--en:13a78e81-->
4. **추론 캐시 및 용량 확장:** **그룹 쿼리 어텐션(GQA)**, **슬라이딩 윈도 어텐션**, 또는 **저계수 잠재 압축**(MLA)으로 KV 캐시를 줄이고(:numref:`sec_kv-cache`), **전문가 혼합(MoE)** 층(:numref:`sec_moe`)으로 토큰당 FLOPs 증가 없이 총 매개변수 수를 키웁니다.

<!--en:6e007488-->
:2023년부터 2025년 사이 기술 보고서에 발표된 7개 오픈 가중치 모델 계열의 아키텍처. 어텐션 및 캐시: :numref:`sec_kv-cache-reduction`. 정규화: :numref:`sec_transformer-block`. 위치 인코딩: :numref:`sec_positional-information`. 전문가 혼합: :numref:`sec_moe`.

<!--en:ccbb7ecb-->
| 모델 | 어텐션 및 캐시 | 정규화 | 위치 인코딩 | FFN | 밀집 또는 MoE |

<!--en:bd862735-->
| Mistral 7B (2023) :cite:`Jiang.Sablayrolles.Mensch.ea.2023` | GQA $32{:}8$; 슬라이딩 윈도 4096 | RMSNorm, 사전 | RoPE, 밑 $10^4$ | SwiGLU | 밀집 |

<!--en:da1f1d7c-->
| Llama 3 (2024) | GQA $32{:}8$ (8B), $64{:}8$ (70B), $128{:}8$ (405B) | RMSNorm, 사전 | RoPE, 밑 $5 \times 10^5$ | SwiGLU | 밀집 |

<!--en:dcc4d5fa-->
| Qwen3 (2025) :cite:`Yang.Li.Yang.ea.2025` | GQA: $64{:}8$ 밀집 (32B), $64{:}4$ MoE (235B-A22B) | RMSNorm, 사전; QK-norm | RoPE, 밑 $10^6$; YaRN | SwiGLU | 밀집 및 MoE: 전문가 128개, 활성 8개 |

<!--en:b5734b4e-->
| OLMo 2/3 (2024/25) :cite:`OLMo.2025,OLMo3.2025` | MHA (7B), GQA (32B); OLMo 3: 4층 중 3층에 윈도 4096 | 서브층 출력 RMSNorm; QK-norm | RoPE | SwiGLU | 밀집 |

<!--en:b51c73e1-->
| DeepSeek-V3 (2024) :cite:`Liu.Feng.Xue.ea.2024` | MLA: KV를 512차원 잠재 벡터로 압축 | RMSNorm, 사전 | 분리형 RoPE (64차원 공유 키) | SwiGLU | MoE: 전문가 256개 + 공유 1개, 활성 8개 |

<!--en:d498fb36-->
| Gemma 3 (2025) :cite:`Gemma.Team.2025` | GQA; 국소:전역 $5{:}1$, 윈도 1024 | RMSNorm, 사전 및 사후; QK-norm | RoPE, 전역 밑 $10^6$, 국소 밑 $10^4$ | GeGLU | 밀집 |

<!--en:d9ddcc60-->
| gpt-oss (2025) :cite:`OpenAI.2025` | GQA $64{:}8$; 격층 윈도 128; 학습된 싱크 | RMSNorm, 사전 | RoPE; YaRN | SwiGLU, 클램핑 적용 | MoE: 전문가 128개 또는 32개, 활성 4개 |

<!--en:30ac03ff-->
## 요약

<!--en:db030636-->
**디코더 전용 GPT**는 토큰 임베딩 테이블 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 와 최종 정규화 및 가중치 공유 출력 투영 $\mathbf{E}^\top$ 사이에 $L$ 개의 인과적 `TransformerBlock` 층을 배치하여 단 한 번의 병렬 순전파로 $T$ 개 모든 시퀀스 위치의 다음 토큰 로짓을 예측합니다(:eqref:`eq_gpt-loss`). **AdamW**(2차원 행렬에만 선택적 가중치 감쇠 적용), 선형 웜업, 코사인 감쇠, 그레이디언트 클리핑을 결합한 `LMOptimizer`로 학습하면 4.8M 매개변수 규모의 바이트 수준 `GPT`가 1,000 스텝 이내에 영어 텍스트의 바이그램 엔트로피보다 훨씬 낮은 손실에 도달합니다. 매개변수 수와 연산량을 맞춘 통제 비교에서 `SwiGLU`는 $0.01$-nat 시드 산포 대비 약 $0.06$ nats/byte 차이로 `GELU`를 능가하며, 문맥 위치 $t$ 가 깊어질수록 `GPT`는 동등 규모의 `RNNLM` 대비 격차를 꾸준히 벌립니다. 현대 오픈 가중치 LLM들(:numref:`tab_modern-recipe`)은 이 사전 정규화 `RMSNorm` + `RoPE` + `SwiGLU`/`GeGLU` 레시피를 공유하며, 주로 KV 캐시를 어떻게 압축하는지(:numref:`sec_kv-cache`) 그리고 밀집 FFN을 전문가 혼합으로 대체하는지(:numref:`sec_moe`)에서 차별화됩니다.

<!--en:2294243a-->
## 연습 문제

<!--en:57d0fb9f-->
1. **학습 레시피(`LMOptimizer`) 절제 실험.** `LMOptimizer`는 네 가지 요소를 결합합니다. 선택적 가중치 감쇠(2차원 가중치 행렬에만 $\lambda = 0.1$), 선형 웜업(100 스텝), 코사인 감쇠, 전역 그레이디언트 클리핑($\|\nabla \mathcal{L}\|_2 \le 1.0$)입니다. 한 번에 요소 하나씩을 끄면서 6-블록 바이트 수준 `GPT`를 1,000 스텝 동안 학습시켜 보십시오: (a) 임베딩과 RMSNorm 이득을 포함한 *모든* 매개변수에 가중치 감쇠 적용, (b) 웜업 없음(`warmup=0`), (c) 상수 학습률(내내 `lr=2e-3` 유지), (d) 그레이디언트 클리핑 없음. 어떤 단일 변경이 검증 손실을 가장 크게 악화시킵니까?
   :exlabel:`ex_gpt-recipe`

<!--en:15ac0867-->
2. **GPT-2 체크포인트 텐서 매핑 점검.** GPT-2 `model.safetensors` 파일은 148개의 가중치/편향 텐서(및 12개의 레거시 인과 마스크 버퍼 `h.i.attn.bias`)를 담고 있습니다. `d2l.num_params(gpt2)`가 파일 내 148개 매개변수 텐서의 총 원소 수($124{,}439{,}808$)와 정확히 일치하는지 확인하는 짧은 검증 코드를 작성하고, 사용 중인 프레임워크의 선형 층 가중치 레이아웃에 비추어 불러올 때 `c_attn.weight`를 전치해야 하는지 여부를 설명하십시오.
   :exlabel:`ex_gpt-checkpoint-mismatches`

<!--en:99c816e7-->
3. **0층 가중치 공유 임베딩 기준선($L = 0$).** `num_blks=0`인 `GPT`를 생각합시다. 입력 토큰 $x_t$ 가 $\mathbf{e}_{x_t}$ 로 임베딩되고 `RMSNorm`으로 정규화된 뒤 $\mathbf{E}^\top$ 와 내적되어 로짓 $\mathbf{z}_t \propto \mathbf{e}_{x_t} \mathbf{E}^\top$ 를 생성합니다.
   1. 0-블록 모델은 어떤 부류의 통계적 언어 모델($n$-그램 차수)을 표현할 수 있습니까?
   2. $\mathbf{E}$ 의 모든 행이 동일한 노름을 가질 때 입력과 출력 임베딩을 공유하면($\mathbf{W}_{\textrm{LM}} = \mathbf{E}^\top$) 왜 대칭 행렬 $\mathbf{E}\mathbf{E}^\top$ 가 항상 대각 성분 $x_{t+1} = x_t$ 에 가장 큰 값을 부여하게 되며, 가중치를 분리한 모델이나 1-블록 모델은 이 대칭성을 어떻게 깨뜨립니까?
   :exlabel:`ex_gpt-tied-head`

<!--en:eafdc1b3-->
4. **토크나이저 간 바이트당 비트 수 비교(바이트 수준 GPT 대 BPE GPT-2).** 바이트 수준 모델은 교차 엔트로피를 nats/byte 단위로 보고하는 반면, GPT-2는 nats/subword-token 단위로 보고합니다.
   1. `enc.encode`가 $N_T$ 개의 서브워드 토큰으로 토큰화하는 $N_B$ UTF-8 바이트 분량의 임의의 구절에서, 토큰당 평균 음의 로그 가능도가 $\mathcal{L}_{\textrm{tok}}$(단위: nats/token)인 서브워드 모델의 정확한 **바이트당 비트 수**(bits-per-byte, bpb)가 $\textrm{bpb} = \frac{N_T \, \mathcal{L}_{\textrm{tok}}}{N_B \ln 2}$ 임을 보이십시오.
   2. WikiText-103 검증 세트의 첫 10,000바이트에서 4.8M 매개변수 바이트 수준 `model`과 사전학습된 124M 매개변수 `gpt2`를 모두 바이트당 비트 수로 평가하십시오.
   :exlabel:`ex_gpt-bits-per-byte`

<!--en:25995c8e-->
5. **상위-$p$(핵, nucleus) 샘플링.** 온도 스케일링된 확률을 내림차순으로 정렬하고 누적 확률이 $p$ 를 초과하는 최소 프리픽스 너머의 토큰들을 마스킹하는 선택적 `top_p` 인자($0 < p < 1$) :cite:`Holtzman.Buys.Du.ea.2020` 로 `GPT.generate`를 확장하십시오. 프롬프트 `"Alan Turing theorized that computers would"`에 대해 `top_p=0.9, temperature=0.8` 설정과 필터링 없는 `temperature=1.2` 설정에서 `gpt2`가 생성한 문장을 비교하십시오.

<!--en:637cae41-->
6. **QK-Norm에 따른 학습률 안정성.** 표준 `CausalAttention`과 `CausalAttention.qkv` 내부에서 `q` 및 `k`에 `RMSNorm(d_h)`을 적용하는 변형(:numref:`subsec_qk-norm`)에 대해 최대 학습률 $\eta \in \{2\times 10^{-3}, 6\times 10^{-3}, 1.5\times 10^{-2}\}$ 을 탐색하며 6-블록 바이트 수준 `GPT`를 학습시키십시오. QK-Norm은 안정적인 최대 학습률을 어떻게 이동시킵니까?
   :exlabel:`ex_gpt-qk-norm-sensitivity`

<!--en:02c69a8b-->
[토론](https://d2l.discourse.group/t/36775)

<!--en:a300e618-->
디코더 전용 언어 모델(GPT)<br>**인과적 스택 & 가중치 공유 임베딩 · 바이트 수준 사전학습 · SwiGLU & RNN 기준선 · 샘플링 · GPT-2 불러오기 · 현대 표준 레시피**

<!--en:d95e6fda-->
::: {.slide title="길이 T인 윈도 하나로 T개의 예측 문제를 동시에 학습하기"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:c814502d-->
- 자기회귀 언어 모델은 연쇄 법칙 $P(x_{1:T+1}) = \prod_{t=1}^T P(x_{t+1} \mid x_{1:t})$ 로 시퀀스 확률을 인수분해합니다.

<!--en:8899f996-->
- **병렬 교사 강요(teacher forcing):** 길이 $1, \dots, T$ 인 프리픽스마다 별도의 순전파를 $T$ 번 실행하는 대신, **디코더 전용 GPT**는 인과 마스크 아래 **단 한 번의 병렬 순전파**로 $T$ 개 프리픽스 예측을 모두 평가합니다.

<!--en:74e8b455-->
::: {.slide title="GPT 아키텍처: 임베딩, 인과적 스택, 가중치 공유 헤드"}

<!--en:c12b0ef7-->
[아키텍처 개요]{.kicker}

<!--en:aa875cfc-->
- **입력 임베딩($\mathbf{E} \in \mathbb{R}^{V \times d}$):** 이산 토큰 ID $x_1, \dots, x_T$ 를 $\mathbb{R}^{B \times T \times d}$ 의 초기 잔차 스트림 벡터로 사상합니다.

<!--en:2505e568-->
- **인과적 트랜스포머 스택($L$ 개 블록):** 각 `TransformerBlock`이 스트림에 인과적 셀프 어텐션과 위치별 FFN을 적용합니다.

<!--en:29167e93-->
- **최종 정규화 & 가중치 공유 출력 헤드($\mathbf{E}^\top$):** 정규화된 스트림 벡터를 어휘 로짓 $\mathbf{Z} = \mathrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$ 으로 투영하며, $\mathbf{E}$ 를 재사용해 $V d$ 개 매개변수를 절약합니다(GPT-2 Small 기준 $38.6\text{M}$).

<!--en:f6e0f154-->
::: {.slide title="RoPE와 GQA를 결합한 융합 인과적 셀프 어텐션"}

<!--en:d731f9ec-->
[인과적 어텐션]{.kicker}

<!--en:50e1ad04-->
- **융합 QKV 투영:** $\mathbf{X}$ 에 단일 행렬 $\mathbf{W}_{qkv} \in \mathbb{R}^{d \times (d + 2 H_{\text{kv}} d_h)}$ 를 곱한 뒤 $H$ 개의 쿼리 헤드와 $H_{\text{kv}} \le H$ 개의 키–값 헤드로 분할합니다.

<!--en:87cd8898-->
- **RoPE + 인과 마스크(`is_causal=True`):** 위치 각도로 쿼리와 키를 회전시키고 $s > t$ 를 $-\infty$ 로 마스킹하여 $\partial \mathbf{z}_t / \partial \mathbf{x}_s = \mathbf{0}$ 을 보장합니다.

<!--en:05975dd2-->
::: {.slide title="위치 정보: 학습된 테이블 대 RoPE"}

<!--en:caa96def-->
[위치 인코딩]{.kicker}

<!--en:55e78ab5-->
- **`pos='learned'`(GPT-2, 2019):** 스택 최하단에서 `pos_emb`($T_{\max} \times d$)의 조회 행 $\mathbf{p}_t \in \mathbb{R}^d$ 를 한 번 더하며, $T_{\max} = 1{,}024$ 라는 고정 상한을 가집니다.

<!--en:c7ff61d5-->
- **`pos='rope'`(기본값 / Llama / Qwen):** 미리 계산한 `d2l.rope_tables(T, head_width)`를 이용해 *모든* 어텐션 층 내부에서 $(\mathbf{q}_t, \mathbf{k}_s)$ 를 회전시켜 $32\text{K}$–$1\text{M}$ 토큰까지 확장 가능한 상대 점수를 제공합니다.

<!--en:832273c2-->
::: {.slide title="열 줄로 구현하는 전체 GPT 순전파" only="pytorch"}

<!--en:cb6399b9-->
[순전파 구현]{.kicker}

<!--en:3194b30b-->
형상이 `(batch, T)`인 토큰 ID `X`가 주어지면 `GPT.forward`는 모든 위치에서 형상이 `(batch, T, V)`인 다음 토큰 로짓을 동시에 반환합니다:

<!--en:d104e599-->
출력 투영을 `self.token_emb.weight`와 공유하면 희귀 토큰도 입력 프리픽스에 등장할 때와 소프트맥스 분모에서 대조될 때 모두 그레이디언트 업데이트를 받습니다.

<!--en:98568517-->
::: {.slide title="열 줄로 구현하는 전체 GPT 순전파" only="jax"}

<!--en:cb6399b9-2-->
[순전파 구현]{.kicker}

<!--en:4f084454-->
형상이 `(batch, T)`인 토큰 ID `X`가 주어지면 `GPT.__call__`은 모든 위치에서 형상이 `(batch, T, V)`인 다음 토큰 로짓을 동시에 반환합니다:

<!--en:4b3ce629-->
`self.token_emb.attend`를 통해 출력 투영을 공유하면 희귀 토큰도 입력 프리픽스에 등장할 때와 소프트맥스 분모에서 대조될 때 모두 그레이디언트 업데이트를 받습니다.

<!--en:1dd498d7-->
::: {.slide title="깊이 스케일링 가중치 초기화(1/√(2L))"}

<!--en:1580e77b-->
[초기화]{.kicker}

<!--en:ddce39a5-->
- `init_weights`는 임베딩과 투영 행렬을 $\mathcal{N}(0, 0.02^2)$ 에서 표집하고, 두 잔차 쓰기 행렬(`W_o`, `W_2`)은 $1/\sqrt{2L}$ 로 스케일링합니다.

<!--en:54bfb32a-->
- $2L$ 개의 서브층이 사전 정규화 스트림에 값을 쓰더라도 1번 블록부터 끝까지 초기 스트림 분산이 임베딩 분산 근처로 유지됩니다.

<!--en:63091fa0-->
::: {.slide title="자기회귀 교차 엔트로피 목적 함수"}

<!--en:f6f8a32f-->
[학습 목적 함수]{.kicker}

<!--en:b5d924cb-->
입력 윈도 $\mathbf{x} = (x_1, \dots, x_T)$ 와 한 칸 이동한 타깃 $\mathbf{y} = (x_2, \dots, x_{T+1})$ 에 대해 $B \times T$ 모든 위치의 평균 음의 로그 가능도를 최소화합니다:

<!--en:d40cd8f4-->
::: {.slide title="WikiText-103에서의 바이트 수준 언어 모델링"}

<!--en:327a54bd-->
[말뭉치 및 초기화 점검]{.kicker}

<!--en:5174a181-->
**WikiText-103**의 원시 UTF-8 바이트 $270\text{M}$ 개 위에서 6-블록 바이트 수준 `GPT`($V = 256, d = 256, H = 8, L = 6, T = 128$, $4.79\text{M}$ 개 매개변수)를 학습시킵니다:

<!--en:279360d5-->
**학습 전 정상성 점검:** 스텝 $0$ 에서 무작위 로짓은 모든 바이트에 거의 균등한 확률 $1/256$ 을 부여하므로 초기 손실($5.5\text{--}5.7\text{ nats/byte}$)은 $\ln 256 \approx 5.55\text{ nats/byte}$ 에 가깝습니다.

<!--en:6116d67d-->
::: {.slide title="현대 사전학습 옵티마이저(LMOptimizer)"}

<!--en:821003f6-->
[최적화 레시피]{.kicker}

<!--en:63fe4672-->
- `LMOptimizer`는 AdamW($\eta_{\max} = 2 \times 10^{-3}$), 선형 웜업 + 코사인 감쇠, 전역 그레이디언트 클리핑($\le 1.0$)을 결합합니다:
  $$\eta_t = \eta_{\max} \cdot \frac{1}{2}\Bigl(1 + \cos\bigl(\pi \tfrac{t - t_w}{S - t_w}\bigr)\Bigr)$$

<!--en:f55885ee-->
- **선택적 가중치 감쇠(2차원 행렬에만 $\lambda = 0.1$):** 임베딩(`*emb*`), 1차원 `RMSNorm` 이득, 편향은 감쇠에서 제외합니다.

<!--en:f9117ee3-->
::: {.slide title="학습 곡선과 경험적 엔트로피 기준점"}

<!--en:cba18bb6-->
[학습 결과]{.kicker}

<!--en:995f03af-->
- **빠른 수렴:** $1{,}000$ 스텝($8.2\text{M}$ 바이트, 말뭉치의 $\sim 3\%$) 만에 검증 교차 엔트로피가 $\approx 5.6$ 에서 **$1.34\text{ nats/byte}$**($\approx 1.93\text{ bits/byte}$)로 떨어집니다.

<!--en:40c26715-->
- **동일 바이트 말뭉치의 빈도 기반 기준선:**
  - 균등 추측($\ln 256$): **$5.55\text{ nats/byte}$**
  - 경험적 유니그램 빈도: **$3.17\text{ nats/byte}$**
  - 경험적 바이그램 전이: **$2.45\text{ nats/byte}$**

<!--en:fc6f082c-->
::: {.slide title="학습 곡선과 경험적 엔트로피 기준점 (계속)"}

<!--en:cba18bb6-2-->
[학습 결과]{.kicker}

<!--en:c9c6f0e7-->
유니그램과 바이그램 기준선은 첫 $10\text{M}$ 학습 바이트에서 단순 빈도를 세어 구합니다:

<!--en:02569252-->
::: {.slide title="통제된 절제 실험: 시드 산포 대 SwiGLU 이득"}

<!--en:29a2cbee-->
[실험적 엄밀성]{.kicker}

<!--en:7f34a42f-->
무작위 초기화 잡음과 실질적인 아키텍처 개선을 구분하기 위해 `act='swiglu'`와 매개변수 수를 맞춘 `act='gelu'`를 각각 독립 시드 세 개로 학습시킵니다:

<!--en:3accbf68-->
- **높은 실행 간 재현성:** 세 무작위 시드에 걸친 검증 손실 변동은 **$0.01\text{ nats/byte}$ 미만**입니다.

<!--en:9c1c50a4-->
- **통계적으로 뚜렷한 `SwiGLU` 우위:** 동일한 매개변수 수($4.79\text{M}$)와 스텝 시간에서 `SwiGLU`가 `GELU`를 **$\sim 0.06\text{ nats/byte}$**(시드 산포의 $> 5\times$) 앞섭니다.

<!--en:314fd56a-->
- **사후 정규화 비교군:** 동일한 100 스텝 웜업이나 웜업 없음 조건에서 `pre_norm=False` 블록은 유니그램 엔트로피인 **$3.17\text{ nats/byte}$**에 머무릅니다. 서브층 출력이 정규화된 스트림을 압도해 모든 토큰이 동일한 벡터로 수렴하며 학습이 회복되지 않습니다. 500 스텝 웜업에서는 약 $1.38$ 까지 학습되어 사전 정규화($1.34$)보다 약간 뒤처집니다.

<!--en:cab31162-->
::: {.slide title="매개변수 수를 맞춘 순환 신경망 모델과의 비교"}

<!--en:05a118e8-->
[트랜스포머 대 RNNLM]{.kicker}

<!--en:d5a89296-->
매개변수 수를 맞춘 `d2l.RNNLM`($d_{\text{rnn}} = 1{,}920$, $4.74\text{M}$ 개 매개변수)을 세 가지 학습률로 학습시키고 윈도 위치 $t \in \{0, 1, 4, 16, 64, 127\}$ 별 검증 손실을 살펴봅니다:

<!--en:2416d618-->
**문맥 위치 $t$ 가 깊어질수록 격차가 벌어지는 이유:** $t = 0$(문맥 1바이트)에서는 두 모델 모두 약 $2.5\text{ nats}$(바이그램 한계 $2.45$)를 기록합니다. 하지만 $t = 16 \dots 127$ 에 이르면 RNN은 과거 이력이 $t$ 번의 순차적 $\tanh$ 스텝을 비집고 통과해야 하므로 약 $1.4\text{ nats}$ 에서 정체되는 반면, `GPT`는 임의의 이전 바이트에 $O(1)$ 홉으로 직접 어텐션을 기울여 약 $1.3\text{ nats}$ 에 도달합니다.

<!--en:690e79ce-->
::: {.slide title="자기회귀 디코딩: 온도 스케일링과 상위-k 샘플링"}

<!--en:80006646-->
[샘플링 메커니즘]{.kicker}

<!--en:4a09287d-->
- 매 디코드 스텝마다 `GPT.generate`는 로짓 $\mathbf{z}_t \in \mathbb{R}^V$ 를 **온도 $\tau > 0$**으로 나누고 **상위-$k$**(top-k) 후보로 절단합니다:
  $$p_v = \frac{\exp(z_{t,v} / \tau)}{\sum_{u \in \mathcal{V}_k} \exp(z_{t,u} / \tau)}$$

<!--en:c56ebfd4-->
::: {.slide title="자기회귀 디코딩: 온도 스케일링과 상위-k 샘플링 (계속)"}

<!--en:80006646-2-->
[샘플링 메커니즘]{.kicker}

<!--en:6e268d0e-->
$\tau = 0.7, k = 8$ 은 확률 질량을 깔끔한 영어 단어들에 집중시키는 반면, $\tau = 2.0$ 은 분포를 평탄화하여 무의미한 문자열로 흐르게 합니다:

<!--en:64c4534e-->
::: {.slide title="사전학습된 OpenAI GPT-2 Small(124M) 불러오기"}

<!--en:532c94b7-->
[체크포인트 불러오기]{.kicker}

<!--en:96082955-->
- GPT-2의 2019년 설정(`norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True`)을 `d2l.GPT`에 전달하면 정확한 **GPT-2 Small** 아키텍처가 생성됩니다:

<!--en:a2d4aab0-->
::: {.slide title="주의: PyTorch에서 Conv1D 가중치 전치하기" only="pytorch"}

<!--en:704e16fe-->
[가중치 레이아웃 함정]{.kicker}

<!--en:3c51e097-->
OpenAI의 원형 TensorFlow GPT-2 코드는 가중치 행렬을 `(in_features, out_features)`로 저장하는 `Conv1D` 층을 썼지만, PyTorch의 `nn.Linear`는 `(out_features, in_features)`로 저장합니다:

<!--en:99cc9585-->
**조용한 버그 위험:** `c_proj`는 정사각 형상 `(768, 768)`을 가지므로 `.T`를 빠뜨려도 모든 형상 단언문을 오류 없이 통과합니다. 오직 실제 텍스트에서의 혼란도 점검만이 전치된 행렬을 잡아냅니다.

<!--en:4b5b80fb-->
::: {.slide title="JAX에서 일치하는 Conv1D와 nnx.Linear 레이아웃" only="jax"}

<!--en:704e16fe-2-->
[가중치 레이아웃 함정]{.kicker}

<!--en:0f5cbe6e-->
OpenAI의 원형 TensorFlow GPT-2 코드는 가중치 행렬을 `(in_features, out_features)`로 저장하는 `Conv1D` 층을 사용했으며, 이는 Flax `nnx.Linear`의 커널 레이아웃과 정확히 일치합니다:

<!--en:bc0819c5-->
**조용한 버그 위험:** 프레임워크가 선형 가중치를 `(in, out)`으로 저장하는지 `(out, in)`으로 저장하는지 혼동하면 `c_proj` `(768, 768)` 같은 정사각 투영이 형상 오류 없이 뒤섞입니다. 불러온 체크포인트는 반드시 검증 텍스트의 혼란도로 확인해야 합니다.

<!--en:6ee29397-->
::: {.slide title="혼란도와 생성 텍스트로 불러온 GPT-2 Small 검증하기"}

<!--en:23e12e5c-->
[체크포인트 검증]{.kicker}

<!--en:ed3b2023-->
불러온 `124.4M` 매개변수 `gpt2` 모델을 *타임머신* 텍스트에서 평가하면 토큰당 교차 엔트로피 $3.89\text{ nats}$(균등 추측의 $50{,}257$ 대비 혼란도 $e^{3.89} \approx 49$)와 자연스러운 탐욕적/샘플링 완성 문장을 얻습니다:

<!--en:520559a1-->
::: {.slide title="GPT-2 Small의 탐욕적 및 샘플링 생성 결과"}

<!--en:23e12e5c-2-->
[체크포인트 검증]{.kicker}

<!--en:0a8c9a1a-->
::: {.slide title="현대 오픈 가중치 LLM의 아키텍처 레시피"}

<!--en:3ec0f888-->
[최전선 모델 비교]{.kicker}

<!--en:7901b569-->
- 주요 오픈 가중치 디코더 전용 모델 계열(2023–2025)은 모두 기본 `GPT` 백본(`RMSNorm`, `RoPE`, `SwiGLU`)을 공유합니다.

<!--en:2320b78c-->
- **최전선 모델이 차별화되는 두 가지 축:**
  1. **KV 캐시 압축(§{sec_kv-cache}):** GQA($32{:}8$ 또는 $64{:}8$), $5{:}1$ 국소/전역 윈도(Gemma 3), 저계수 MLA(DeepSeek-V3).
  2. **FFN 희소성(§{sec_moe}):** 밀집 `SwiGLU` 대 세분화된 MoE($128$–$256$ 개 전문가).

<!--en:fa3aece6-->
::: {.slide title="개념 점검: 매개변수, 혼란도 및 대칭성"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:4ef5ca81-->
세 가지 구체적인 계산으로 이해도를 점검해 보십시오:

<!--en:63d671b9-->
1. **GPT-2 Medium 규모 산정:** GPT-2 Medium은 블록 $L = 24$ 개, 폭 $d = 1024$, 어휘 사전 $V = 50{,}257$, 학습된 위치 $T_{\max} = 1024$ 개 및 가중치 공유 헤드를 가집니다. 총 매개변수 수를 추정하십시오.

<!--en:eaf8bb5f-->
2. **유효 분기 계수로서의 혼란도:** 바이트 수준 GPT는 $1.35\text{ nats/byte}$ 에 도달하고 GPT-2 Small은 *타임머신*에서 $3.89\text{ nats/token}$ 을 기록합니다. 각 손실은 동일 확률 선택지 몇 개에 해당합니까?

<!--en:845adf55-->
3. **0층 가중치 공유의 함정:** `num_blks=0`이고 $\mathbf{E}$ 의 모든 행이 단위 노름을 가질 때, $\mathbf{z}_t = \mathbf{e}_{x_t}\mathbf{E}^\top$ 에서 항상 가장 높은 로짓을 받는 다음 토큰 $x_{t+1}$ 은 무엇입니까?

<!--en:557b98b6-->
**정답:**

<!--en:41a969fa-->
1. **약 $\approx 355\text{M}$ 개 매개변수:** 블록 내부 $24 \times 12(1024)^2 \approx 302.0\text{M}$, `token_emb` $+ 50{,}257 \times 1024 \approx 51.5\text{M}$, `pos_emb` $+ 1.0\text{M}$.

<!--en:6f4822f9-->
2. 바이트 모델은 $256$ 개 중 **$e^{1.35} \approx 3.9$ 바이트**, GPT-2는 $50{,}257$ 개 중 **$e^{3.89} \approx 49$ 개 서브워드 토큰**에 해당합니다.

<!--en:c7bc7e4a-->
3. **$x_{t+1} = x_t$(현재 토큰의 반복):** 대칭 그람 행렬 $\mathbf{E}\mathbf{E}^\top$ 는 대각 성분 $j = i$ 에서 $\mathbf{e}_i^\top \mathbf{e}_j$ 를 최대화합니다. 어텐션과 FFN이 이 대칭성을 깨뜨립니다.

<!--en:8312f4f3-->
::: {.slide title="요약: 디코더 전용 GPT 구축 및 학습"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:a933f8f2-->
- **인과적 스택 & 가중치 공유 헤드:** 융합 $\mathbf{W}_{qkv}$, RoPE, 하삼각 마스크, 공유 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 로 단 한 번의 패스에서 $T$ 개 프리픽스 예측을 모두 학습합니다.

<!--en:5bf8b1b5-->
- **`1/√(2L)` 초기화 & `LMOptimizer`:** 2차원 전용 가중치 감쇠와 웜업 + 코사인 감쇠를 결합한 AdamW가 $1{,}000$ 스텝 만에 $1.34\text{ nats/byte}$ 에 도달합니다.

<!--en:9c33501a-->
- **통제 기준선 & GPT-2 불러오기:** `SwiGLU`가 `GELU`를 $0.06\text{ nats}$ 앞서며, 공식 `124M` GPT-2 가중치를 직접 불러올 수 있습니다.
