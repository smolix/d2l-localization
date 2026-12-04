<!--en:34366326-->
# 전문가 혼합(MoE)

<!--en:24e56bf8-->
밀집 트랜스포머(:numref:`sec_scaling-laws`)에서는 모든 토큰이 모든 매개변수를 사용합니다. 모델 용량 $N \approx 12 L d^2$ 을 두 배로 키우면 학습 비용(토큰당 $6 N$ FLOPs)도 두 배가 되고 추론 연산량(토큰당 $2 N$ FLOPs)도 두 배가 됩니다. 그렇다면 토큰당 실행되는 활성 매개변수 $N_{\textrm{active}}$ 는 늘리지 않으면서 모델의 저장 매개변수 용량 $N_{\textrm{total}}$ 만 키울 수 있을까요?

<!--en:bd9da652-->
:numref:`sec_transformer-block` 에서 살펴보았듯 피드포워드 신경망은 밀집 블록 매개변수의 3분의 2($12 d^2$ 중 $8 d^2$)를 차지하며 각 토큰 벡터 $\mathbf{x} \in \mathbb{R}^d$ 에 독립적으로 **위치별** 작용을 합니다. **희소 전문가 혼합(Sparse Mixture-of-Experts, MoE)** 층 :cite:`Jacobs.Jordan.Nowlan.ea.1991,Shazeer.Mirhoseini.Maziarz.ea.2017,Lepikhin.Lee.Xu.ea.2021,fedus2022switch` 은 바로 이 독립성을 활용합니다(:numref:`fig_moe-layer`). 블록의 단일 FFN을 $E$ 개의 병렬 FFN **전문가(expert)** 뱅크 $\{\textrm{FFN}_1, \dots, \textrm{FFN}_E\}$ 로 대체하고, 가벼운 선형 **라우터(router)** $\mathbf{W}_r \in \mathbb{R}^{d \times E}$ 를 사용해 각 토큰 $\mathbf{x}$ 를 점수가 가장 높은 상위-$k$ 개 전문가($1 \le k \ll E$)로만 보냅니다.

<!--en:248a3558-->
## 조건부 연산: 저장 매개변수 대 활성 매개변수

<!--en:aa179bba-->
각 블록이 어텐션 매개변수 $P_{\textrm{attn}}$, 중간 폭 $w$ 인 라우팅 대상 SwiGLU 전문가 $E$ 개(전문가당 매개변수 $P_{\textrm{exp}} = 3 d w$), 그리고 항상 활성화되는 공유 전문가 $E_{\textrm{shared}}$ 개 :cite:`Dai.Deng.Zhao.ea.2024` 를 갖는 $L$ 층 MoE 트랜스포머에서는 $E + E_{\textrm{shared}}$ 개 전문가 전체가 메모리에 저장되어야 하지만($N_{\textrm{total}}$), 각 토큰은 그중 $k + E_{\textrm{shared}}$ 개 전문가만 실행합니다($N_{\textrm{active}}$).

<!--en:85cc1f35-->
$N_{\textrm{total}}$ 과 $N_{\textrm{active}}$ 가 서로 다른 시스템 자원을 지배한다는 점에 주목합시다.

<!--en:da877742-->
- **토큰당 FLOPs**(학습 및 프리필)는 **$N_{\textrm{active}}$**에 비례합니다($C_{\textrm{train}} \approx 6 N_{\textrm{active}} D$).

<!--en:ba734586-->
- **VRAM 용량**은 $E$ 개 전문가가 모두 장치 메모리에 상주해야 하므로 **$N_{\textrm{total}}$**에 비례합니다.

<!--en:df01466a-->
- **배치 디코드 대역폭:** 배치 크기 $B = 1$ 에서는 토큰 하나가 $k$ 개 전문가만 HBM에서 스트리밍합니다($N_{\textrm{active}}$ 가중치 바이트). 그러나 토큰 $B$ 개짜리 배치에서는 토큰마다 서로 다른 전문가를 활성화하므로, 일단 $B \gg E / k$ 가 되면 거의 모든 $E$ 개 전문가가 배치 내 적어도 한 토큰에 의해 호출되어 매 디코드 스텝마다 $2 B N_{\textrm{active}}$ FLOPs를 수행하면서 거의 **$N_{\textrm{total}}$** 가중치 바이트를 HBM에서 스트리밍하게 됩니다.

<!--en:eb75457c-->
## 전문가 혼합 층

<!--en:3e736b30-->
### 상위-$k$ 라우팅

<!--en:6534e9aa-->
각 토큰 $\mathbf{x} \in \mathbb{R}^d$ 에 대해 라우터는 확률 $\mathbf{p}(\mathbf{x}) = \textrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$ 을 계산하고, 점수가 가장 높은 $k$ 개 전문가 집합 $T(\mathbf{x}) \subset \{1, \dots, E\}$ 를 선택한 뒤, 원래 확률을 그대로 가중치 $g_e(\mathbf{x}) = p_e(\mathbf{x})$ 로 유지하여($T(\mathbf{x})$ 위에서 재정규화하면 상위-1 라우터의 그레이디언트가 사라집니다. :exref:`ex_moe-router-gradient` 참조) 가중합을 구성합니다.

<!--en:2c19b664-->
![전문가 8개 중 토큰당 2개가 활성화되는 전문가 혼합 층. 라우터가 모든 전문가에 점수를 매기면 확률이 가장 높은 두 전문가가 실행되고, 그 출력들이 각 확률로 가중되어 더해집니다. 나머지 여섯 전문가는 메모리에 저장되어 있지만 이 토큰에 대해서는 아무 연산도 수행하지 않습니다.](../img/mdl-transformers-moe.svg)

<!--en:5ed65233-->
### 고정 용량 전문가 버퍼로의 토큰 디스패치

<!--en:307a0d85-->
컴파일 기반 학습이나 분산 학습에서는 토큰 $n$ 개짜리 배치에 대해 각 전문가 $e \in \{1, \dots, E\}$ 마다 용량 $S = \lceil \gamma \cdot n k / E \rceil$ 슬롯의 고정 버퍼를 미리 할당합니다. 여기서 $n k / E$ 는 완벽히 균등할 때의 전문가당 부하이고 $\gamma \ge 1$ 은 **용량 계수**(capacity factor)입니다($\gamma = E$ 로 두면 $S = n k$ 가 되어 토큰 드롭이 비활성화됨). 전문가 $e$ 로 향하는 토큰–전문가 배정이 $S$ 개를 넘으면 초과 배정은 **드롭**(drop)됩니다(:eqref:`eq_moe-layer` 에 0을 기여하므로 해당 토큰들은 바깥 블록의 잔차 스킵 연결만 그대로 통과함). :numref:`fig_mdl-transformers-moe-capacity` 에서는 토큰 여섯 개가 이 디스패치 과정을 거치는 모습을 따라갑니다.

<!--en:2f9ece0f-->
![용량 계수 $\gamma = 1.25$(전문가당 슬롯 $S = 4$ 개)에서 토큰 여섯 개를 각각 상위-2 방식으로 전문가 네 개에 디스패치하는 과정. 배정들은 토큰 순서대로 전문가별 대기열에 쌓입니다. 전문가 1로 향한 다섯 번째와 여섯 번째 배정은 $S$ 개 슬롯을 초과해 드롭되므로 토큰 5와 6은 두 번째 전문가 출력만 얻습니다. 모든 배정이 드롭된 토큰은 잔차 스트림 값만 유지합니다.](../img/mdl-transformers-moe-capacity.svg)

<!--en:95562f67-->
`MoELayer`는 라우터, 크기 $S$ 슬롯 버퍼로의 디스패치, 그리고 드롭 규칙을 구현합니다.

<!--en:1c2d7f25-->
작은 유틸리티 함수 두 개 `moe_layers(model)`와 `active_params(model)`는 각각 신경망 내의 모든 `MoELayer` 하위 모듈을 모으고 단일 토큰의 순전파에 참여하는 매개변수 수(전문가 뱅크의 $k / E$ 에 공유 매개변수 전체를 더한 값)를 집계합니다.

<!--en:d1b18641-->
`d2l.TransformerBlock`(:numref:`sec_transformer-block`)은 `ffn_factory` 훅을 받으므로, 밀집 FFN을 8-전문가 상위-2 `MoELayer`로 교체하려면 람다 함수 하나만 전달하면 됩니다.

<!--en:25f1d284-->
## 라우팅 붕괴와 부하 분산

<!--en:b9e50d4b-->
### 불균등한 부하와 양성 피드백

<!--en:93613a2b-->
초기화 시점부터도 무작위 라우터 가중치는 특정 전문가들에게 더 많은 토큰을 보냅니다. 부하 분산 메커니즘 없이 학습하면 **양성 피드백 루프**가 이 비대칭을 **라우팅 붕괴(routing collapse)** :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017` 로 증폭시킵니다. 스텝 1에서 더 많은 토큰을 받은 전문가가 더 큰 그레이디언트 업데이트를 받아 스텝 2에서 언어 모델링 손실을 더 빠르게 낮추고, 스텝 3에서 $\nabla_{\mathbf{W}_r}\mathcal{L}$ 로부터 더 높은 라우터 로짓으로 보상받기 때문입니다. 이를 방치하면 소수의 전문가가 상위-$k$ 슬롯 대부분을 독점하고 나머지 전문가들은 학습할 토큰조차 거의 받지 못하는 상태로 끝날 수 있습니다.

<!--en:d4a80d0c-->
### 두 가지 해법: 보조 부하 분산 손실 대 무손실 편향 제어기

<!--en:7c05ef14-->
1. **Switch 보조 부하 분산 손실** :cite:`fedus2022switch`: 토큰 $n$ 개짜리 배치에서 전문가 $e$ 에 배정된 라우팅 슬롯의 경험적 비율을 $f_e = \frac{1}{n k} \sum_{t=1}^n \mathbb{I}[e \in T(\mathbf{x}_t)]$ 라 하고, 전문가 $e$ 에 부여된 평균 라우터 확률을 $\bar{p}_e = \frac{1}{n}\sum_{t=1}^n p_e(\mathbf{x}_t)$ 라 합시다. 학습 손실에 $\alpha \mathcal{L}_{\textrm{aux}}$ 를 더하면

   $$
   \mathcal{L}_{\textrm{aux}} \;=\; E \sum_{e=1}^{E} f_e \, \bar{p}_e,
   $$
   :eqlabel:`eq_moe-aux`

   부하가 몰린 전문가(큰 $f_e$)에 높은 확률 $\bar{p}_e$ 를 주는 것을 벌칙화하며, 모든 $e$ 에 대해 $f_e = 1/E$ 일 때 최솟값 $\mathcal{L}_{\textrm{aux}} = 1$ 에 도달합니다.

<!--en:847f4a3b-->
2. **무손실 동적 라우터 편향 제어**(:citet:`Wang.Gao.Zeng.ea.2024`, DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` 에서 채택): $\nabla \mathcal{L}_{\textrm{aux}}$ 는 전문화가 언어 모델링 손실을 낮출 수 있는 상황에서도 토큰 표현을 균등 라우팅 쪽으로 밀어붙이므로, 이 기법은 보조 그레이디언트 없이 부하를 분산합니다(DeepSeek-V3는 이와 나란히 아주 작은 시퀀스 단위 균형 손실만 남겨 둠). 각 전문가는 미분 불가능한 선택 편향 $b_e$ 를 유지하여 상위-$k$ 선택 내부에만 더하고($T(\mathbf{x}) = \textrm{argtop}_k(\mathbf{p}(\mathbf{x}) + \mathbf{b})$, 게이팅 가중치 $g_e(\mathbf{x})$ 는 편향 없이 그대로 유지함), 매 스텝 이후 제어율 $\eta_b$ 를 갖는 부호 제어기로 이를 갱신합니다.

   $$
   b_e \;\leftarrow\; b_e \;+\; \eta_b \, \textrm{sign}\!\left(\frac{1}{E} - f_e\right).
   $$
   :eqlabel:`eq_moe-bias`

<!--en:26e114bc-->
### 부하 분산 기법 비교

<!--en:3f0fa347-->
`MoELayer`에 `balance(rate)`를 추가하고, WikiText-103 위에서 800 스텝 동안 2-블록 바이트 수준 `GPT`($E = 8, k = 1$, 활성 전문가 1개가 밀집 FFN 1개와 같도록 각 전문가를 전체 폭 FFN으로 설정)에 대해 다섯 가지 구성을 비교합니다. (1) 초기화 상태, (2) 부하 분산 없음, (3) **동결 라우터** 대조군(붕괴에 라우터–전문가 피드백이 필수적인지 검증), (4) Switch 보조 손실($\alpha = 0.01$), (5) 무손실 편향 제어($\eta_b = 10^{-2}$)입니다.

<!--en:3c250a3e-->
검증 세트에서 라우팅 균형을 점검하기 위해 `evaluate_moe`는 검증 교차 엔트로피, 크기순 정렬된 전문가별 토큰 점유율, 드롭된 배정 비율을 기록하고, `measure`는 설정된 용량 계수에서의 검증 손실을 무제한 버퍼($S = n k$, 드롭 0건) 조건과 비교합니다.

<!--en:f152b65b-->
다음으로 `WikiText103`을 불러오고 `capacity_factor=None`일 때는 밀집 FFN을, 그 외에는 8-전문가 상위-1 `MoELayer`를 사용하는 폭 $d = 128$ 의 2-블록 바이트 수준 `GPT` 생성 함수 `small_gpt`와 동결 라우터 대조군을 위한 `freeze_router`를 정의합니다.

<!--en:7a6ad75b-->
실행 드라이버 `balancing_run`은 선택된 부하 분산 방식 아래 용량 계수 $\gamma = 1.25$ 로 새로운 `small_gpt`를 `num_steps=800` 동안 학습시키고 `measure` 요약을 반환합니다.

<!--en:43f73fe0-->
다섯 가지 부하 분산 실험군 각각에 대해 독립적인 시드 두 개씩을 실행하여 검증 손실(버퍼 드롭 포함 및 미포함), 최대 전문가 부하, 드롭률을 표로 정리합니다.

<!--en:faf6c013-->
두 MoE 층에 걸쳐 평균 낸 순위별 전문가 토큰 점유율을 균등 기준선 $1/8 = 12.5\%$ 와 함께 그리면 두 부하 분산 메커니즘이 라우팅 붕괴를 어떻게 막아 내는지 한눈에 볼 수 있습니다.

<!--en:178bd4bc-->
부하 분산이 없을 때(`no balancing`)는 가장 바쁜 전문가 3개가 라우팅 토큰의 약 $70\%$ 를 독점하고 가장 한가한 전문가는 거의 아무 토큰도 받지 못하며, 용량 계수 $\gamma = 1.25$ 아래에서 전체 배정의 4분의 1 내지 3분의 1이 드롭됩니다. 라우터를 동결하면(`frozen router`) 쏠림이 다소 완화되지만, 학습 전 초기 모델(`initialization`)도 이미 미분산 학습 모델만큼이나 치우쳐 있습니다. 즉, 이 규모에서는 쏠림의 상당 부분이 전문가 학습과 라우터 업데이트 사이의 피드백이 아니라 입력 자체의 분포에서 비롯되며 행당 두 번의 실행만으로는 두 요인을 분리할 수 없습니다(:exref:`ex_moe-feedback` 참조). 반면 Switch 보조 손실과 무손실 편향 제어기는 모두 모든 전문가를 이상적인 점유율 $1/E = 12.5\%$ 근처(최대 부하 전문가가 그 두 배 미만, $\gamma = 1.25$ 에서 드롭률 최대 몇 퍼센트 이내)로 유지합니다.

<!--en:d9f18bcb-->
## 전문가 혼합 언어 모델

<!--en:dc45bb73-->
### 활성 매개변수를 맞춘 MoE GPT 대 밀집 GPT

<!--en:a5bbc824-->
WikiText-103 위에서 6,000 학습 스텝에 걸쳐 부하가 균등화된 8-전문가 상위-1 MoE GPT($N_{\textrm{active}} = 0.43\textrm{M}$, $N_{\textrm{total}} = 2.26\textrm{M}$)를 **활성 매개변수와 토큰당 FLOPs가 정확히 동일한** 밀집 GPT($N_{\textrm{active}} = N_{\textrm{total}} = 0.43\textrm{M}$)와 비교하면 희소 조건부 용량의 등연산량(IsoFLOP) 이점이 분명히 드러납니다.

<!--en:7cad27bf-->
Switch 보조 손실($\alpha = 0.01$)을 적용해 두 모델을 각각 두 번씩 $6{,}000$ 스텝 동안 독립 학습시키면서 $250$ 스텝마다 검증 손실을 평가하여 희소 모델이 언제 밀집 기준선을 추월하는지 추적합니다.

<!--en:cfcab959-->
MoE 모델은 초반에는 밀집 모델에 뒤처지지만 첫 2,000 스텝 안에 추월한 뒤, 동일한 토큰당 FLOP 비용에서 약 0.05 nats 더 낮은 검증 교차 엔트로피로 마무리합니다.

<!--en:44ce90f9-->
### 공개 모델들의 세분화 전문가와 공유 전문가

<!--en:8ddbd8ab-->
최근의 최전선 MoE 모델 계열들(:numref:`tab_moe-experts`)은 Mixtral 8x7B의 굵직한 8-전문가 상위-2 레시피를 두 가지 방향으로 정교화합니다(:numref:`fig_moe-fine-grained`).

<!--en:0bb64234-->
1. **세분화된 전문가 분할(fine-grained expert segmentation):** 전체 폭 전문가 $E$ 개 각각을 폭 $w / m$ 인 전문가 $m$ 개로 쪼개고 각 토큰을 총 $m E$ 개 중 $m k$ 개로 라우팅하면, 저장 및 활성 매개변수 수는 그대로 유지하면서 서로 다른 활성 전문가 조합의 수를 크게 넓힐 수 있습니다(예: $m = 4$ 일 때 $\binom{16}{2} = 120$ 개에서 $\binom{64}{8} \approx 4.4 \times 10^9$ 개로 증가). 공개된 최신 모델들은 한 걸음 더 나아가 $128$–$256$ 개 전문가 중 $4$–$8$ 개만 활성화함으로써 활성 비율 자체도 낮춥니다.

<!--en:173fe92a-->
2. **공유 전문가(shared experts)** :cite:`Dai.Deng.Zhao.ea.2024`: 라우팅 없이 *모든* 토큰에서 항상 실행되는 좁은 전문가 $E_{\textrm{shared}} \ge 1$ 개를 별도로 두면, 공통적인 문법·서식 변환은 공유 전문가가 흡수하고 라우팅 전문가들은 중복 없이 고유 영역에 전문화할 수 있습니다.

<!--en:af320cbc-->
![동일한 전문가 매개변수 예산을 쓰는 세 가지 방식. 각 상자는 전문가를 나타내며 너비는 전문가 크기에 비례하고 강조된 상자는 토큰 하나에 대해 선택된 전문가입니다. 위: 전문가 16개 중 토큰당 2개 사용. 가운데: 동일한 매개변수를 4분의 1 폭의 전문가 64개로 나누어 토큰당 8개 사용. 아래: 좁은 전문가 하나를 모든 토큰이 함께 쓰는 공유 전문가로 두고 각 토큰이 나머지 63개 중 7개를 선택. 세 행 모두 토큰당 동일한 수의 매개변수를 저장하고 실행합니다.](../img/mdl-transformers-moe-fine.svg)

<!--en:1192adf1-->
:공개된 MoE 언어 모델들의 라우팅 전문가 구성.

<!--en:09647520-->
| 모델 | 층당 전문가 수 ($E$) | 활성 $k$ | 전문가 폭 / $d$ | 공유 전문가 | 저장 / 활성 매개변수 |

<!--en:8775ba36-->
| Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` | 8 | 2 | 3.5 | 없음 | 46.7B / 12.9B = 3.6 |

<!--en:45fd708e-->
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | 256 | 8 | 0.29 | 1 | 671B / 37B = 18 |

<!--en:a43da2b6-->
| Qwen3-235B :cite:`Yang.Li.Yang.ea.2025` | 128 | 8 | 0.38 | 없음 | 235B / 22B = 11 |

<!--en:477bf832-->
| gpt-oss-120b :cite:`OpenAI.2025` | 128 | 4 | 1.0 | 없음 | 117B / 5.1B = 23 |

<!--en:30ac03ff-->
## 요약

<!--en:e431bc08-->
**전문가 혼합(MoE)** 층(:eqref:`eq_moe-layer`)은 밀집 FFN을 라우팅되는 $E$ 개의 전문가 FFN으로 대체하고 토큰당 상위 $k \ll E$ 개 전문가만 활성화하여, **저장 매개변수 $N_{\textrm{total}}$**(메모리 용량)로부터 **활성 매개변수 $N_{\textrm{active}}$**(토큰당 FLOPs)를 분리합니다. 부하 분산이 없으면 전문가 활용도가 심하게 치우치는데, 이러한 쏠림의 상당 부분은 초기화 시점부터 이미 존재하며 라우터와 전문가 사이의 양성 피드백이 이를 **라우팅 붕괴**로 증폭시킬 수 있습니다. 반면 **Switch 보조 손실** $\mathcal{L}_{\textrm{aux}} = E \sum_e f_e \bar{p}_e$(:eqref:`eq_moe-aux`)와 **무손실 동적 라우터 편향** $b_e \leftarrow b_e + \eta_b \textrm{sign}(1/E - f_e)$(:eqref:`eq_moe-bias`)는 모두 전문가 부하를 $1/E$ 근처로 유지합니다. 활성 매개변수와 학습 FLOPs를 맞춘 조건에서 균형 잡힌 MoE 언어 모델은 밀집 GPT보다 낮은 검증 교차 엔트로피에 도달합니다. 최근의 오픈 가중치 MoE 아키텍처들(:numref:`tab_moe-experts`)은 조합적 전문화 능력을 넓히기 위해 전문가를 **세분화된** 뱅크($E \in [128, 256], k \in [4, 8]$)로 더 잘게 쪼개며, 흔히 항상 활성화되는 **공유 전문가**를 함께 배치합니다(:numref:`fig_moe-fine-grained`).

<!--en:2294243a-->
## 연습 문제

<!--en:db75659d-->
1. **$k = 1$ 대 $k > 1$ 재정규화에서의 라우터 그레이디언트.** 많은 MoE 층은 선택된 전문가 확률들을 그 합으로 재정규화합니다: $g_e(\mathbf{x}) = p_e(\mathbf{x}) / \sum_{j \in T(\mathbf{x})} p_j(\mathbf{x})$.
   1. $k = 1$ 일 때도 똑같이 이 재정규화를 적용하면 $g_{e^*}(\mathbf{x}) = p_e(\mathbf{x}) / p_e(\mathbf{x}) \equiv 1$ 이 상수가 되어 $\partial \textrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ 이 되고 라우터가 과제 손실 그레이디언트를 전혀 받지 못함을 보이십시오.
   2. 구현한 `MoELayer`는 Switch Transformer :cite:`fedus2022switch` 와 마찬가지로 선택된 각 전문가에 원래 확률 그대로 가중치를 부여하여($g_{e^*}(\mathbf{x}) = p_{e^*}(\mathbf{x})$) 이 문제를 피함을 코드로 검증하십시오.
   :exlabel:`ex_moe-router-gradient`

<!--en:e3657d89-->
2. **Switch 보조 손실의 최솟값과 그레이디언트.** $f_e$ 를 그레이디언트 차단 상수로 취급하고 $\sum_e \bar{p}_e = 1$ 일 때 $\mathcal{L}_{\textrm{aux}} = E \sum_{e=1}^E f_e \bar{p}_e$(:eqref:`eq_moe-aux`)를 생각합시다.
   1. 토큰 $t$ 의 라우터 로짓 $s_{t,e} = (\mathbf{x}_t \mathbf{W}_r)_e$ 에 대한 편미분 $\partial \mathcal{L}_{\textrm{aux}} / \partial s_{t,e}$ 를 구하고, 모든 경험적 부하가 서로 같을 때($f_1 = \dots = f_E = 1/E$), 그리고 오직 그때만 이 값이 0이 됨을 보이십시오.
   2. $\bar{p}_e = f_e$ 일 때 코시–슈바르츠 부등식을 이용해 $\mathcal{L}_{\textrm{aux}} \ge 1$ 이며 등호 성립 필요충분조건이 $f_e = 1/E$ 임을 증명하고, 단일 전문가로 완전히 붕괴했을 때($f_1 = \bar{p}_1 = 1$) 최댓값 $E$ 를 가짐을 구하십시오.

<!--en:318fbb8d-->
3. **입력 분포 쏠림에서 양성 피드백 분리하기.** `balancing_run`에서 스텝 $100, 200, 400, 800$ 에 걸쳐 `frozen router` 실험군을 `no balancing`과 비교하십시오. 초기 모델의 최상위 전문가 점유율(바이트 수준 모델에서는 이미 약 3분의 1)에서 출발할 때, 구분할 수 있을 만큼 충분한 시드에서 학습 가능한 라우터의 최상위 전문가 점유율이 동결 라우터보다 더 멀리 벌어집니까? 또한 초반 스텝에서 모든 전문가가 동일한 출력을 내도록 모든 전문가의 출력 투영 `W_2`를 0으로 초기화하면 어떤 현상이 일어납니까?
   :exlabel:`ex_moe-feedback`

<!--en:e5a146b3-->
4. **무손실 편향 제어기의 스텝 크기 동역학.** `bias_rate` $\eta_b \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ 으로 `balancing_run`을 실행하고 학습 스텝에 따른 최상위 전문가 점유율과 검증 손실을 그리십시오. 제어기 스텝 크기가 지나치게 크면($\eta_b = 10^{-1}$) 왜 전문가 부하가 스텝마다 진동합니까?
   :exlabel:`ex_moe-bias-controller`

<!--en:41fd2669-->
5. **초소규모 데이터 영역에서의 MoE 과적합.** 6,000 스텝 `dense` 대 `MoE` 비교(:numref:`subsec_moe-gpt`)를 반복하되, 모델이 같은 텍스트를 수백 번 반복 순회하도록 `data.train`을 첫 $65{,}536$ 바이트($64\textrm{ KB}$)로 제한하십시오. `dense`와 `MoE`의 학습 손실 및 검증 손실을 함께 그리고, 두 모델이 토큰당 정확히 동일한 FLOPs를 쓰는데도 왜 $2.26\textrm{M}$ 매개변수 MoE가 $0.43\textrm{M}$ 매개변수 밀집 모델보다 작은 말뭉치를 훨씬 빨리 암기하고 더 일찍 과적합되기 시작하는지 설명하십시오.
   :exlabel:`ex_moe-data-regime`

<!--en:6fc416a1-->
6. **고정 예산에서의 공유 전문가와 세분성 비교.** 항상 활성화되는 폭 $w$ 의 공유 전문가 1개와 폭 $w$ 의 라우팅 전문가 $E$ 개 중 상위-$k$ 개를 함께 실행하는 `SharedMoELayer`를 구현하고, 저장 및 활성 전문가 총 폭을 일치시킨 조건(블록당 저장 $16 \times 170$, 활성 $2 \times 170$)에서 `small_gpt` 내부의 세 가지 FFN 구성을 비교하십시오: (a) 굵직한(coarse) 전문가 $E = 8, k = 1, w = 340$, (b) 중간 세분성 $E = 16, k = 2, w = 170$, (c) 세분화 + 공유 전문가 $E_{\textrm{shared}} = 1, E = 15, k = 1, w = 170$. 800 스텝 후의 검증 손실을 비교하십시오.
   :exlabel:`ex_moe-granularity`

<!--en:1af279af-->
[토론](https://d2l.discourse.group/t/36779)

<!--en:273e2ae0-->
희소 전문가 혼합(MoE) 트랜스포머<br>**저장 대 활성 용량 · 상위-k 라우팅 · 고정 용량 버퍼 · 보조 손실 대 편향 제어 · 세분화 & 공유 전문가**

<!--en:af715f66-->
::: {.slide title="용량과 FLOPs의 정비례 고리 끊기"}

<!--en:e02fdbdc-->
[동기]{.kicker}

<!--en:27131ec9-->
- **밀집 트랜스포머:** 모든 토큰이 모든 가중치 행렬과 곱해집니다($N_{\text{active}} = N_{\text{total}}$).

<!--en:c9350e15-->
- **희소 전문가 혼합(MoE):** 각 블록의 FFN($12d^2$ 중 $8d^2$ 매개변수)을 $E$ 개의 병렬 FFN **전문가** 뱅크로 바꾸고 각 토큰을 상위-$k$ 개 전문가($1 \le k \ll E$)로만 라우팅합니다.

<!--en:e552c184-->
- **최전선 모델 규모:** `DeepSeek-V3`는 **$671\text{B}$**개 매개변수를 저장하면서 토큰당 **$37\text{B}$**개만 활성화합니다.

<!--en:91b963aa-->
::: {.slide title="전문가 혼합 층 내부의 상위-k 라우팅"}

<!--en:77065343-->
[MoE 층 해부]{.kicker}

<!--en:2904a6ec-->
- **선형 라우터($\mathbf{W}_r \in \mathbb{R}^{d \times E}$):** 토큰 $\mathbf{x} \in \mathbb{R}^d$ 를 전문가 확률 $\mathbf{p}(\mathbf{x}) = \mathrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$ 로 사상합니다.

<!--en:9c114451-->
- **희소 상위-$k$ 선택:** 점수가 가장 높은 $k$ 개 전문가의 인덱스 집합 $\mathcal{T}_k(\mathbf{x}) \subset \{1, \dots, E\}$ 를 골라 가중합을 계산합니다:
  $$\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x}) \, \mathrm{FFN}_e(\mathbf{x})$$

<!--en:61921192-->
- **비선택 전문가의 연산량 0:** 나머지 $E - k$ 개 전문가는 메모리에 머물 뿐 토큰 $\mathbf{x}$ 에 대해 단 1 FLOP도 수행하지 않습니다.

<!--en:7267810b-->
::: {.slide title="저장 매개변수(N_total) 대 활성 매개변수(N_active)"}

<!--en:90b25bbf-->
[매개변수 산정]{.kicker}

<!--en:daa4bf74-->
중간 폭 $w$ 인 라우팅 대상 SwiGLU 전문가 $E$ 개(전문가당 가중치 $3 d w$)와 항상 활성화되는 공유 전문가 $E_{\text{shared}}$ 개를 갖춘 $L$-블록 MoE에서는 다음 관계가 성립합니다:

<!--en:9636f9fa-->
| 자원 / 병목 | 결정 요인 | 이유 |

<!--en:87c40101-->
| **학습 및 프리필 FLOPs** | **$N_{\text{active}}$** | 각 토큰이 $k + E_{\text{shared}}$ 개 전문가만 실행 ($C \approx 6 N_{\text{active}} D$) |

<!--en:778bb19f-->
| **GPU VRAM 용량** | **$N_{\text{total}}$** | $E + E_{\text{shared}}$ 개 전문가가 모두 장치 HBM에 상주해야 함 |

<!--en:330811ea-->
| **배치 디코드 대역폭** | **$N_{\text{active}} \to N_{\text{total}}$** | 배치 크기 $B \gg E/k$ 이면 토큰들의 합집합이 거의 모든 $E$ 개 전문가를 호출함 |

<!--en:3dc567eb-->
::: {.slide title="이산적 상위-k 선택을 통과해 라우터가 학습하는 원리"}

<!--en:f575a4a5-->
[라우터 그레이디언트]{.kicker}

<!--en:0da5a734-->
- **미분 가능한 게이트 $p_e(\mathbf{x})$:** 선택된 각 전문가 $e \in \mathcal{T}_k(\mathbf{x})$ 에 대해 연쇄 법칙이 스칼라 가중치 $p_e(\mathbf{x})$ 를 통해 미분합니다:
  $$\frac{\partial \mathcal{L}}{\partial p_e(\mathbf{x})} = \bigl(\nabla_{\mathrm{MoE}(\mathbf{x})} \mathcal{L}\bigr)^\top \mathrm{FFN}_e(\mathbf{x})$$

<!--en:3ce8554a-->
- **치명적인 $k = 1$ 재정규화 함정:** **$k = 1$**일 때 재정규화를 적용하면 $g_{e^*} = p_{e^*} / p_{e^*} \equiv 1$ 이 되어 $\partial \mathrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ 이 되므로 라우터가 전혀 학습하지 못합니다.

<!--en:bbbf4e86-->
::: {.slide title="고정 용량 버퍼와 토큰 드롭"}

<!--en:e69063d2-->
[컴파일 디스패치]{.kicker}

<!--en:83ebf274-->
- **정적 버퍼 용량 $S$($\gamma \ge 1$):** 컴파일된 GPU/TPU 커널은 형상 $(E, S, d)$ 의 정적 버퍼를 할당합니다:
  $$S = \left\lceil \gamma \cdot \frac{n k}{E} \right\rceil$$
  여기서 $\gamma = 1.25$ 는 균등 부하 위로 $25\%$ 의 여유 완충 공간을 제공합니다.

<!--en:8af8fa7c-->
- **초과 배정과 토큰 드롭:** 대기열 순번이 $\text{rank} \ge S$ 인 배정은 더미 오버플로 슬롯으로 버려지고 잔차 스트림을 그대로 통과합니다.

<!--en:672a83d2-->
::: {.slide title="벡터화된 디스패치, 배치 SwiGLU 및 재수집" only="pytorch"}

<!--en:c6695647-->
[MoELayer 구현]{.kicker}

<!--en:43ebfe90-->
`MoELayer.forward`는 원-핫 누적합으로 각 토큰의 대기열 순번을 매겨 `buf`로 분산(scatter)시키고(슬롯 `E * S`를 더미 오버플로 싱크로 사용), 단일 배치 `bmm`으로 $E$ 개 전문가를 한꺼번에 실행한 뒤 결과를 다시 모읍니다(gather):

<!--en:b4d27d1a-->
::: {.slide title="벡터화된 디스패치, 배치 SwiGLU 및 재수집" only="jax"}

<!--en:c6695647-2-->
[MoELayer 구현]{.kicker}

<!--en:ea3ed559-->
`MoELayer.__call__`은 원-핫 누적합으로 각 토큰의 대기열 순번을 매겨 `buf`로 분산(`mode='drop'`이 범위 밖 슬롯 `E * S`를 무시함)시키고, $E$ 개 전문가를 병렬 실행한 뒤 결과를 다시 모읍니다(`mode='fill', fill_value=0`):

<!--en:5088346f-->
::: {.slide title="TransformerBlock에 MoELayer 끼워 넣기"}

<!--en:c6695647-3-->
[MoELayer 구현]{.kicker}

<!--en:a9080f6a-->
::: {.slide title="불균형 라우팅이 발생하는 이유: 입력 쏠림과 피드백"}

<!--en:cb26526d-->
[라우팅 붕괴]{.kicker}

<!--en:fbf5fe9d-->
- **1. 입력 분포 쏠림($t = 0$):** 고빈도 바이트(WikiText-103의 `' '`는 $18.9\%$ 로 $\gamma / E = 15.6\%$ 를 초과함)와 공유 평균 표현이 초기 로짓을 1–2개 전문가로 몰아줍니다.

<!--en:5ab3ab07-->
- **2. 부익부 양성 피드백:** 가장 바쁜 전문가가 더 많은 그레이디언트 업데이트를 받아 손실을 더 빨리 줄이고 $\nabla_{\mathbf{W}_r}\mathcal{L}$ 로부터 더 높은 $p_e(\mathbf{x})$ 로 보상받아 유휴 전문가에 학습할 토큰이 남지 않게 됩니다.

<!--en:6c9e9e07-->
::: {.slide title="해법 1: Switch 보조 부하 분산 손실"}

<!--en:be4be804-->
[보조 손실 기반 부하 분산]{.kicker}

<!--en:2e72ebb6-->
- Switch Transformer(Fedus et al., 2022)는 보조 페널티 $\alpha \mathcal{L}_{\text{aux}}$($\alpha = 0.01$)를 더합니다:
  $$\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e \, \bar{p}_e$$

<!--en:269efbe3-->
- $f_e$ 에는 그레이디언트 차단이 걸려 있고 $\bar{p}_e$ 는 미분 가능하므로 $\partial \mathcal{L}_{\text{aux}} / \partial \bar{p}_e = E f_e$ 가 과부하 전문가($f_e > 1/E$)의 확률을 낮추며, 균등 라우팅에서 최솟값 $\mathcal{L}_{\text{aux}} = 1$ 을 가집니다.

<!--en:6e564aec-->
::: {.slide title="해법 2: 무손실 동적 라우터 편향 제어"}

<!--en:10321f9c-->
[무손실 부하 분산]{.kicker}

<!--en:89ca26c4-->
- **DeepSeek-V3 무손실 편향 제어기(Wang et al., 2024):**
  $$\mathcal{T}_k(\mathbf{x}) = \operatorname{argtop}_k\bigl(\mathbf{p}(\mathbf{x}) + \mathbf{b}\bigr), \qquad b_e \leftarrow b_e + \eta_b \, \mathrm{sign}\!\left(\frac{1}{E} - f_e\right)$$

<!--en:5e3ccfba-->
- $\sum_{e \in \mathcal{T}_k} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ 의 게이팅 가중치 $p_e(\mathbf{x})$ 는 전혀 건드리지 않고 *오직* $\operatorname{argtop}_k$ 선택 임곗값만 이동시킵니다(그레이디언트 간섭 0).

<!--en:d41c67a5-->
::: {.slide title="WikiText-103에서 다섯 가지 라우팅 방식 비교"}

<!--en:76b1be05-->
[부하 분산 절제 실험]{.kicker}

<!--en:d448e109-->
다섯 가지 라우팅 구성(각 시드 두 개)에서 2-블록, 8-전문가 상위-1 바이트 수준 GPT($d = 128, \gamma = 1.25$)를 $800$ 스텝 학습시킵니다:

<!--en:060e7293-->
- **미분산 & 초기 쏠림:** `initialization`과 `no balancing` 모두 가장 바쁜 전문가 하나에 균등 점유율의 $2.4\text{--}3.9\times$(전체 토큰의 $30\%\text{--}49\%$)를 몰아주며 배정의 **$20\%\text{--}36\%$**를 드롭합니다.

<!--en:acd2e83c-->
- **두 해법 모두 붕괴 해결:** `auxiliary loss`($\alpha = 0.01$)와 `bias controller`($\eta_b = 0.01$) 모두 최대 부하 전문가를 이상적 점유율의 $2\times$ 미만으로 억제하고 드롭률을 수 퍼센트 이내로 낮추며 검증 손실을 약 **$0.1\text{--}0.25\text{ nats/byte}$** 개선합니다.

<!--en:83d09c9d-->
::: {.slide title="기법별 전문가 부하 점유율 시각화"}

<!--en:b9b5f205-->
[부하 분포]{.kicker}

<!--en:f83096b3-->
- **정렬된 전문가 점유율(가장 바쁜 전문가 1부터 가장 한가한 전문가 8까지):** `no balancing`(`C0`)에서는 상위 3개 전문가가 토큰의 약 $70\%$ 를 차지하고 가장 한가한 전문가는 거의 받지 못합니다.

<!--en:1703a36c-->
- **균등 활용($1/8 = 12.5\%$):** Switch 보조 손실(`C1`)과 무손실 편향 제어기(`C2`) 모두 8개 전문가 전 구간에서 균등 활용을 나타내는 $12.5\%$ 검은 수평선에 바짝 밀착합니다.

<!--en:8142aabb-->
::: {.slide title="등연산량 실험 설정: 8-전문가 MoE 대 동등 활성 밀집 GPT"}

<!--en:0be646cb-->
[통제 벤치마크 설정]{.kicker}

<!--en:46779968-->
희소 조건부 용량은 **정확히 동일한 활성 매개변수와 토큰당 FLOPs**에서 밀집 트랜스포머를 능가할까요? $6{,}000$ 스텝($49\text{M}$ 바이트) 동안 2-블록 밀집 GPT와 8-전문가 상위-1 MoE GPT($\gamma = 2$)를 비교합니다:

<!--en:3865b339-->
- **동일한 활성 연산량(토큰당 활성 매개변수 $0.43\text{M}$ 개):** 두 모델 모두에서 각 토큰은 정확히 같은 횟수의 어텐션 및 FFN 행렬 곱셈을 실행합니다.

<!--en:9ebf95a8-->
- **$5.3\times$ 저장 매개변수 용량:** MoE 모델은 $2.26\text{M}$ 개 매개변수(층당 전문가 FFN $1$ 개 대신 $8$ 개)를 저장하며, 초반 고빈도 바이트 집중에도 배정이 드롭되지 않도록 용량 계수 $\gamma = 2$ 를 사용합니다.

<!--en:1b75025a-->
::: {.slide title="동일한 활성 FLOPs에서 밀집 GPT를 추월하는 MoE"}

<!--en:b8b7c7a0-->
[등연산량 학습 곡선]{.kicker}

<!--en:e2a002ac-->
- **초기 웜업 지연(스텝 $0\text{--}1{,}500$):** $8$ 개 전문가 각각이 스텝당 그레이디언트 업데이트의 약 $\sim 1/8$ 만 받고 출력도 $p_e(\mathbf{x}) \approx 1/8$ 로 스케일링되므로 초반에는 MoE 모델이 약간 뒤처집니다.

<!--en:672714c0-->
- **교차 및 $\sim 0.05\text{-nat}$ 이득:** 첫 $2{,}000$ 스텝 안에 전문화된 전문가들이 밀집 FFN을 추월하여 시드 전반에서 **$0.05\text{ nats/byte}$ 더 낮은 손실**로 마감합니다(밀집 모델 FLOPs를 3배 늘린 효과와 맞먹음).

<!--en:13d5aabe-->
::: {.slide title="세분화된 전문가 분할과 공유 전문가"}

<!--en:e7ab229e-->
[현대 MoE 설계]{.kicker}

<!--en:96680bd3-->
- **1. 세분화된 분할(DeepSeekMoE, Dai et al. 2024):** 전체 폭 전문가 $E = 16$ 개($k = 2$)를 4분의 1 폭 전문가 $m E = 64$ 개($m k = 8$)로 쪼개면 저장·활성 매개변수는 유지한 채 활성 조합 수를 $\binom{16}{2} = 120$ 개에서 $\binom{64}{8} \approx 4.4 \times 10^9$ 개로 확장합니다.

<!--en:9777922c-->
- **2. 상시 활성 공유 전문가:** *모든* 토큰에서 실행되는 $E_{\text{shared}} \ge 1$ 개의 전문가를 두어 공통 구문 변환을 흡수하게 함으로써 라우팅 전문가들의 중복을 줄입니다.

<!--en:0fb83113-->
::: {.slide title="최전선 오픈 가중치 MoE의 전문가 구성"}

<!--en:3ec0f888-->
[최전선 모델 비교]{.kicker}

<!--en:d27b198d-->
- **굵직한 라우팅(Mixtral 8x7B, 2024):** 전체 폭 전문가 $E = 8$ 개, 상위-$2$ 활성(총 $47\text{B}$ / 활성 $13\text{B}$, 용량비 $3.6\times$).

<!--en:a603e28f-->
- **세분화 전문가(Qwen3, DeepSeek-V3, gpt-oss):** $128\text{--}256$ 개의 좁은 전문가($w/d \in [0.29, 1.0]$)와 상위-$4$ 또는 상위-$8$ 라우팅으로 **저장 대 활성 용량비 $11\times\text{--}23\times$**를 달성하며 DeepSeek-V3는 공유 전문가 1개를 추가합니다.

<!--en:ea4ae731-->
::: {.slide title="개념 점검: MoE 용량, 보조 손실 및 데이터 예산"}

<!--en:929b7671-->
[개념 점검]{.kicker}

<!--en:7c4e6378-->
세 가지 MoE 설계 계산 문제를 풀어 보십시오:

<!--en:0dbfb6ae-->
1. **활성 전문가 비율:** 한 층에 폭 $w$ 인 라우팅 전문가 $E = 64$ 개가 있어 토큰당 $k = 6$ 개를 활성화하고, 같은 폭 $w$ 의 상시 활성 공유 전문가 $E_{\text{shared}} = 2$ 개를 포함합니다. 단일 토큰에 대해 이 층 전문가 매개변수의 몇 퍼센트가 실행됩니까?

<!--en:01eade3f-->
2. **Switch 보조 손실 계산:** $4$-전문가 층($E = 4$)에서 한 미니배치가 슬롯의 $50\%$ 를 전문가 1에($f_1 = \bar{p}_1 = 1/2$), 그리고 전문가 2, 3, 4 각각에 $1/6$ 씩($f_e = \bar{p}_e = 1/6$) 라우팅했습니다. $\mathcal{L}_{\text{aux}} = E \sum_{e=1}^4 f_e \bar{p}_e$ 의 값은 얼마입니까?

<!--en:76c26a90-->
3. **전문가당 관측 토큰 수:** $6{,}000$-스텝 WikiText-103 실행(스텝당 $64 \times 128 = 8{,}192$ 바이트)에서 밀집 FFN을 통과하는 학습 바이트 수와 균형 잡힌 8-전문가 상위-1 MoE 층의 각 전문가를 통과하는 바이트 수는 각각 얼마입니까?

<!--en:557b98b6-->
**정답:**

<!--en:0d4880a8-->
1. **$(k + E_{\text{shared}}) / (E + E_{\text{shared}}) = (6 + 2) / (64 + 2) = 8 / 66 \approx \mathbf{12.1\%}$**(가벼운 $d \times 64$ 라우터 행렬 별도).

<!--en:8f149bd5-->
2. **$\mathcal{L}_{\text{aux}} = 4 \times \bigl(\frac{1}{2}\cdot\frac{1}{2} + 3 \cdot \frac{1}{6}\cdot\frac{1}{6}\bigr) = 4 \times \bigl(\frac{1}{4} + \frac{1}{12}\bigr) = 4 \times \frac{1}{3} \approx \mathbf{1.333}$**(균등 최솟값 $1.000$ 보다 높음).

<!--en:8e804441-->
3. 밀집 FFN은 **$6{,}000 \times 8{,}192 \approx \mathbf{49.2\text{M}\text{ bytes}}$**를 통과시키는 반면, 각 상위-1 전문가는 $49.2\text{M} / 8 \approx \mathbf{6.1\text{M}\text{ bytes}}$ 만 보게 됩니다. 이 때문에 작은 데이터셋에서는 MoE가 빠르게 과적합되며 대규모 사전학습 말뭉치를 필요로 합니다.

<!--en:98a07d21-->
::: {.slide title="요약: 희소 전문가 혼합 트랜스포머"}

<!--en:c5a222f8-->
[핵심 요약]{.kicker}

<!--en:b3f25dfb-->
- **상위-$k$ 조건부 연산:** $\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ 로 저장 용량 $N_{\text{total}}$ 과 토큰당 FLOPs $N_{\text{active}}$ 를 분리합니다.

<!--en:c795ea8c-->
- **정적 버퍼 & 부하 분산:** 고정 용량 $S = \lceil \gamma n k / E \rceil$ 에 Switch 보조 손실 또는 무손실 동적 편향 제어 $b_e$ 를 결합합니다.

<!--en:b0be0b78-->
- **세분화 전문가:** $E \to mE, k \to mk$ 분할이 최전선 MoE의 표준 패턴이며 DeepSeek-V3는 공유 전문가를 함께 둡니다.
