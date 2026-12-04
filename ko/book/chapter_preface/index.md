<!--en:3c0e38c7-->
# 서문

<!--en:468f88d3-->
## 제2판 서문

<!--en:4cd42ef5-->
돌이켜 보면 초판은 마치 전혀 다른 세상에서 쓰인 책처럼 느껴집니다. 본문과 그림, 프로그램 코드를 모두 수작업으로 작성했고, 공동 저자들이 스타일 가이드를 철저히 관리했으며, 새로운 프레임워크를 추가하려면 Anirudh Dagar(PyTorch 및 JAX)와 Yuan Tang(TensorFlow) 같은 뛰어난 전문가들의 손길이 필요했습니다. 책의 분량이 1,000쪽을 넘어서고 수백 건의 GitHub 이슈와 PR, Discourse 댓글이 쌓이면서 이를 최신 상태로 유지하는 일은 그 자체로 전업 업무가 되었습니다. 결국 저자들이 모두 각자의 새로운 자리로 옮겨 간 뒤 이 책은 약 5년 동안 멈춰 있었습니다. 그럼에도 이해하기 쉬운 코드, 예제를 통한 학습, 주피터 노트북 기반 구성이라는 핵심 전제들은 세월의 시험을 견뎌 냈으며 2020년 당시만큼이나 여전히 유효합니다. 전체 내용의 절반가량은 지금도 가치를 유지하고 있는 반면, 나머지 절반은 그사이 등장한 훨씬 더 흥미로운 문제와 기법, 응용 사례들로 대체되었습니다. 하드웨어와 관련 소프트웨어 도구가 눈부시게 발전한 탓에 코드 면에서는 D2L 라이브러리 구성 방식을 제외하면 그대로 살아남은 부분이 거의 없었습니다.

<!--en:5da87d86-->
2026년에 일어난 두 가지 일을 계기로 저는 이 프로젝트를 다시 꺼내 들어 D2L을 새롭게 단장할 수 있을지 타진하게 되었습니다. 첫째로, 그리스의 한 출판사로부터 이 책을 그리스어로 번역해 출간해도 좋겠냐는 요청을 받았습니다. 마지막으로 손을 본 지 5년이 지났음에도 누군가 새 인쇄본을 펴내고 싶어 할 만큼 이 책이 여전히 가치를 지니고 있다는 뜻이었습니다. 둘째로, 에이전트형 AI가 급속도로 발전하면서 Anthropic, OpenAI, Google의 도구들 덕분에 과거에는 엄두조차 내기 어려웠던 광범위한 업데이트와 보수 작업이 획기적으로 수월해졌습니다. 이러한 도구들의 도움으로 최신 프레임워크에 맞춰 코드를 전면 갱신하고, 밀려 있던 GitHub 이슈와 PR을 반영하며, Discourse 스레드의 버그 제보와 댓글을 검토하고, 코드·문장·실험·수학의 일관성을 점검해 바로잡을 수 있었습니다. 출판 기술 스택 또한 현대화하여 이제 [Quarto](https://quarto.org)와 [uv](https://docs.astral.sh/uv/)를 사용하며, 토론 포럼은 [Discourse](https://d2l.discourse.group) 자체 서버에서 운영됩니다. 나아가 에이전트를 활용한 덕분에 모든 프레임워크가 동일한 문제에서 대등한 성능을 내도록 맞출 수 있었습니다. 즉, 미숙한 JIT 컴파일 활용, 초기화 방식이나 최적화 스케줄의 차이, 혹은 이른바 “마법의” 난수 시드 때문에 특정 프레임워크만 성능이 뒤처지는 일이 더 이상 없습니다. 과거에는 누릴 수 없었던 사치이지만, 전 장에 걸쳐 각 프레임워크의 모범 사례를 일관되게 보여 준다는 점에서 교육적 완성도를 크게 높여 주었다고 믿습니다.

<!--en:5e8f780f-->
이러한 기반 시설의 개편과 더불어 책의 내용 자체도 크게 진화했습니다. PDF 기준 3,000쪽을 넘어서면서 단일 권의 범위를 훌쩍 뛰어넘었기에, 이제 책을 모듈식 부(part) 단위로 재편했습니다. [기초편](../chapter_basics/index.qmd)은 딥러닝의 핵심 토대를 다루며 입문 강의를 위한 완결된 동반 교재로 설계되었습니다. [심화편](../chapter_advanced/index.qmd)은 [최적화](../chapter_optimization/index.qmd), [상태 공간 모델](../chapter_recurrent-modern/index.qmd), [트랜스포머](../chapter_transformers/index.qmd), [강화 학습](../chapter_reinforcement-learning/index.qmd), [GAN](../chapter_generative-adversarial-networks/index.qmd), [확산 모델](../chapter_diffusion-models/index.qmd) 등 여러 분야의 최신 기술 최전선 가까이 안내하되 어느 한 주제에 지나치게 깊이 매몰되지 않도록 균형을 잡았습니다. 각 분야에서 쏟아지는 방대한 정보량을 생각하면 한 권에서 그 모든 세부 사항을 끝까지 파고드는 것은 불가능하기 때문입니다. [딥러닝을 위한 수학](../chapter_mathematics-for-deep-learning/index.qmd) 역시 대폭 확장되어 [확산과 흐름](../chapter_mdl-dynamics/index.qmd), [정보 이론](../chapter_mdl-information-theory/index.qmd), [최적화](../chapter_mdl-optimization/index.qmd)를 한층 깊이 있게 다룹니다. 이 분야의 수학 입문 강좌 교재로 손색이 없으며, 연구 논문(혹은 이 책의 일부 장)을 읽을 때 흔히 당연한 전제로 여겨지는 필수 배경지식을 메워 줍니다. 강화 학습과 확산 모델 장들을 기고해 준 Rasool Fakoor에게 깊이 감사드립니다.

<!--en:2921bcf7-->
물론 앞으로 해야 할 일도 많이 남아 있습니다. [언어 모델](../chapter_language-models/index.qmd) 부는 아직 본문이 집필되지 않았고, 최신 컴퓨터 비전(이미지 모델 부는 초판 내용을 그대로 가져왔습니다), 그래픽스, 오디오, 음성, 준지도 학습도 아직 다루지 못했으며 에이전트에 대한 심층적인 설명 역시 비어 있습니다. 약간의 시간과 넉넉한 토큰, 그리고 세심한 검수가 더해진다면 후자(에이전트)가 전자(이 책)를 완성하는 데 든든한 조력자가 되어 줄 것입니다. 또한 새로운 과학적 발견이 이루어지고 새로운 기법이 발명될 때마다 책을 꾸준히 최신 상태로 유지하는 데에도 큰 힘이 될 것입니다.

<!--en:12544c61-->
*Alex Smola, 2026년 11월*

<!--en:f8105d57-->
## 초판 서문

<!--en:d55e23c5-->
불과 몇 년 전만 해도 대기업과 스타트업에서 지능형 제품과 서비스를 개발하는 대규모 딥러닝 연구자 집단은 존재하지 않았습니다. 저자들이 이 분야에 처음 발을 들였을 때만 해도 머신러닝은 일간지 머리기사를 장식하는 주제가 아니었습니다. 부모님 세대는 머신러닝이 무엇인지조차 몰랐고, 왜 의학이나 법학 대신 이 길을 택하려 하는지는 더더욱 이해하기 어려워하셨습니다. 당시 머신러닝은 음성 인식이나 컴퓨터 비전 등 제한된 일부 실세계 응용에만 산업적 의의가 국한된 순수 학문 분야에 가까웠습니다. 게다가 그러한 응용 분야조차 방대한 도메인 지식을 요구했기 때문에 완전히 별개의 영역으로 여겨졌으며, 머신러닝은 그 속의 작은 구성 요소 하나에 불과했습니다. 이 책에서 중점적으로 다루는 딥러닝 기법의 전신인 신경망 역시 당시에는 이미 시대에 뒤떨어진 방법론으로 치부되곤 했습니다.

<!--en:477fd141-->
그러나 단 몇 년 사이에 딥러닝은 세상을 놀라게 하며 컴퓨터 비전, 자연어 처리, 자동 음성 인식, 강화 학습, 생물의학 정보학 등 다채로운 분야의 비약적인 발전을 이끌었습니다. 더 나아가 실용적 가치가 큰 수많은 과제에서 거둔 딥러닝의 성공은 이론 머신러닝과 통계학의 발전까지 촉진하고 있습니다. 이러한 진전에 힘입어 이제 우리는 그 어느 때보다 높은 자율성으로 스스로 주행하는 자동차(물론 일부 기업이 홍보하는 수준만큼 완전하지는 않더라도), 확인 질문을 던지며 코드를 디버깅하는 대화 시스템, 그리고 수십 년은 더 걸릴 것이라 여겨졌던 바둑 같은 보드게임에서 세계 최고 인간 기사를 꺾는 소프트웨어 에이전트를 구현할 수 있게 되었습니다. 이미 이러한 도구들은 산업과 사회 전반에 갈수록 넓은 영향력을 발휘하며 영화 제작과 질병 진단 방식을 바꾸고 있으며, 천체물리학부터 기후 모델링, 기상 예측, 생물의학에 이르기까지 기초 과학에서도 날로 중요한 역할을 맡고 있습니다.

<!--en:7fd586dc-->
*Aston Zhang, Zach Lipton, Mu Li, Alex Smola, 2021년*

<!--en:c9dfe567-->
## 이 책에 대하여

<!--en:6e4bdc5c-->
이 책은 *개념*(concepts), *맥락*(context), 그리고 *코드*(code)를 한자리에서 가르쳐 누구나 딥러닝에 쉽게 다가갈 수 있도록 돕기 위한 시도입니다.

<!--en:bc1c9331-->
### 코드, 수식, HTML을 하나로 결합한 매체

<!--en:67f95cfd-->
어떠한 컴퓨팅 기술이든 잠재력을 온전히 발휘하려면 원리가 명확히 이해되고, 문서화가 잘 이루어지며, 성숙하고 잘 관리되는 도구들이 뒷받침되어야 합니다. 핵심 아이디어는 군더더기 없이 정제되어 입문자가 최신 지식을 익히는 데 드는 시간을 최소화해야 합니다. 또한 성숙한 라이브러리가 반복적인 작업을 자동화하고, 모범 예제 코드가 제공되어 실무자가 표준 모델을 자신의 목적에 맞게 손쉽게 수정·적용·확장할 수 있어야 합니다.

<!--en:d078b25b-->
동적 웹 애플리케이션의 역사가 좋은 비유가 됩니다. Amazon 같은 기업들은 이미 1990년대에 데이터베이스 기반 웹 애플리케이션을 성공적으로 구축했지만, 창의적인 창업가들이 이 기술의 잠재력을 폭넓게 누릴 수 있게 된 것은 그로부터 10년 동안 강력하고 잘 문서화된 웹 프레임워크들이 등장한 이후였습니다.

<!--en:765e3149-->
딥러닝의 잠재력을 실현하는 일은 단일 응용 사례만 해도 여러 학문 분야가 맞물려 돌아간다는 점에서 고유한 난제를 안고 있습니다. 딥러닝을 제대로 적용하려면 (i) 문제를 특정 방식으로 정식화하는 동기, (ii) 주어진 모델의 수학적 형태, (iii) 모델을 데이터에 적합시키는 최적화 알고리즘, (iv) 모델이 처음 보는 데이터에도 일반화될지 판단하게 해 주는 통계적 원리와 실제로 일반화되었음을 검증하는 실용적 기법, 그리고 (v) 수치 계산의 함정을 피하고 가용 하드웨어의 성능을 최대한 끌어내며 모델을 효율적으로 훈련하는 엔지니어링 기법을 동시에 이해해야 합니다. 문제를 정식화하는 비판적 사고력, 이를 풀어내는 수학, 그리고 해법을 구현하는 소프트웨어 도구를 한곳에서 가르치는 일은 결코 만만치 않은 과제입니다. 이 책의 목표는 야심 찬 실무자와 연구자가 빠르게 역량을 갖출 수 있도록 하나로 통합된 학습 자원을 제공하는 것입니다.

<!--en:d3a46cea-->
저자들이 이 책 프로젝트를 시작했을 당시에는 (i) 최신 흐름을 유지하면서도, (ii) 현대 머신러닝의 넓은 스펙트럼을 충분한 기술적 깊이로 다루고, (iii) 교과서에 걸맞은 엄밀한 설명과 실습 튜토리얼에 걸맞은 깔끔한 실행 가능 코드를 유기적으로 교차 배치한 단일 자료가 없었습니다. 블로그 글이나 GitHub 저장소 곳곳에 특정 딥러닝 프레임워크 사용법(예: TensorFlow에서의 기본 행렬 연산)이나 특정 아키텍처(LeNet, AlexNet, ResNet 등) 구현법을 보여 주는 코드 예제는 넘쳐났지만, 대개 기법을 *어떻게* 구현하는지만 보여 줄 뿐 특정 알고리즘 설계 선택이 *왜* 이루어졌는지는 설명하지 않았습니다. [Distill](http://distill.pub)이나 개인 블로그에 실린 대화형 아티클들은 선택된 주제를 시각적으로 훌륭하게 탐구했지만 일부 단편적인 영역만 다루었고 실행 코드가 빠진 경우가 많았습니다. 한편 딥러닝의 기초를 폭넓게 조망한 :citet:`Goodfellow.Bengio.Courville.2016` 의 저서처럼 이미 출간된 딥러닝 교과서들은 수학적 설명을 실제로 동작하는 구현과 연결하지 않아, 독자들이 이론에서 코드로 넘어가는 간극을 어떻게 메워야 할지 막막해하는 경우가 많았습니다. 게다가 너무나 많은 학습 자료가 상업용 강의 플랫폼의 유료 장벽 뒤에 가려져 있었습니다.

<!--en:77f09e2d-->
이에 저자들은 (i) 누구에게나 무료로 공개되고, (ii) 응용 머신러닝 연구자로 도약하는 발판이 될 만큼 충분한 기술적 깊이를 갖추며, (iii) 실제로 문제를 *어떻게* 해결하는지 보여 주는 실행 가능한 코드를 수록하고, (iv) 저자진과 커뮤니티 모두가 신속하게 업데이트할 수 있으며, (v) 세부 기술과 열린 질문들을 양방향으로 주고받을 수 있는 [토론 포럼](https://d2l.discourse.group/c/5)이 함께 뒷받침되는 교재를 만들기로 뜻을 모았습니다.

<!--en:2fdf61b3-->
이러한 목표들은 종종 서로 충돌했습니다. 수식과 정리, 참고문헌 인용은 LaTeX으로 작성하고 조판할 때 가장 깔끔하며, 코드는 Python으로 표현하는 것이 가장 자연스럽고, 웹 페이지는 본래 HTML과 JavaScript 위에서 동작합니다. 나아가 저자들은 동일한 콘텐츠를 실행 가능한 주피터 노트북, 인쇄본 도서, 다운로드 가능한 PDF, 대화형 웹사이트로 똑같이 편리하게 이용할 수 있기를 바랐습니다. 기존의 어떤 출판 워크플로도 이 모든 요구를 충족하지 못했기에 저자들은 자체 출판 시스템을 직접 구축했습니다 (:numref:`sec_how_to_contribute` 참조). 소스 코드를 호스팅하고 커뮤니티 기여를 조율하는 플랫폼으로는 GitHub를, 산문과 수식과 코드를 하나로 담고 주피터 노트북을 자동 생성하는 단일 원본 형식으로는 Markdown을, 렌더링 엔진으로는 Quarto를, 토론 플랫폼으로는 Discourse를 채택했습니다. 완벽한 시스템은 없겠지만 이러한 선택들은 상충하는 요구 사항들 사이에서 효과적인 균형을 이루어 주었습니다. *Dive into Deep Learning*은 이처럼 통합된 워크플로로 출간된 최초의 교과서라 자부합니다.

<!--en:27b0d331-->
### 직접 해 보며 배우기

<!--en:cdf06e42-->
많은 교과서는 개념을 엄격한 순서대로 나열하며 한 주제를 남김없이 다룬 뒤에야 다음 주제로 넘어갑니다. 예를 들어 :citet:`Bishop.2006` 의 고전 교과서는 각 주제를 워낙 철저하게 다루기 때문에 선형 회귀 장에 도달하기까지도 상당한 노력을 기울여야 합니다. 전문가들은 바로 그 빈틈없는 완결성 때문에 이 책을 높이 평가하지만, 입문자에게는 진입 장벽이 될 수밖에 없습니다.

<!--en:6dc8f980-->
이 책에서는 대부분의 개념을 *적시에*(just in time) 가르칩니다. 즉, 구체적이고 실용적인 목표를 달성하는 데 꼭 필요한 바로 그 순간에 새로운 개념을 만나게 됩니다. 선형대수와 확률 같은 필수 기초를 다루는 짧은 첫 장과 심화 학습을 위한 포괄적인 수학 부록을 마련해 두었지만, 추상적인 이론을 걱정하기에 앞서 실제로 동작하는 첫 모델을 직접 훈련해 보는 성취감을 먼저 경험하기를 바랍니다.

<!--en:2c6f7130-->
기초 수학 배경지식을 압축적으로 짚어 주는 몇 개의 예비 노트북을 지나면, 이어지는 각 장은 실제 데이터셋에서 독립적으로 동작하는 예제와 함께 한 번에 소화할 수 있는 분량의 새로운 개념을 소개합니다. 이 방식은 구성상의 고민을 안겨 주기도 했습니다. 논리적으로는 여러 모델을 하나의 노트북에 묶는 편이 자연스러운 경우도 있고, 반대로 여러 모델을 연달아 실행해 보아야 핵심 아이디어가 가장 잘 전달되는 경우도 있기 때문입니다. 그럼에도 *실행 예제 하나당 노트북 하나*라는 원칙을 고수하면 실용적으로 큰 이점이 있습니다. 이 책의 코드를 발판 삼아 독자 여러분이 곧바로 자신의 연구나 엔지니어링 프로젝트를 시작하기가 더없이 쉬워진다는 점입니다. 노트북 하나를 그대로 복사해 곧바로 수정을 시작하면 됩니다.

<!--en:9e130586-->
책 전반에 걸쳐 실행 가능한 코드와 이론적 배경을 필요에 따라 번갈아 배치했습니다. 원칙적으로 도구의 세부 작동 원리를 남김없이 설명하기 전에 일단 도구를 손에 쥐여 드리고, 실제로 작동하는 모습을 확인한 뒤에 더 깊은 배경지식을 채워 넣는 방식을 택했습니다. 예를 들어 초반 모델들을 훈련할 때는 *확률적 경사 하강법*(stochastic gradient descent)이 왜 그토록 효과적으로 작동하는지 분석하기 훨씬 전부터 이를 먼저 사용합니다. 이 방식은 학습 과정에서 몇 가지 교육적 구성을 잠시 믿고 따라와 달라는 작은 부탁을 드리는 대신, 실무자가 문제를 빠르게 해결하는 데 필요한 도구를 곧바로 갖추게 해 줍니다.

<!--en:9087e740-->
또한 핵심 딥러닝 개념은 밑바닥부터 직접 구현하며 배웁니다. 현대 딥러닝 프레임워크가 평소 사용자에게 감추어 두는 모델 내부의 세밀한 작동 원리를 직접 들여다보는 경우가 많습니다. 특히 기초 장들에서는 층이나 손실 함수, 옵티마이저 내부에서 일어나는 모든 과정을 속속들이 이해할 수 있도록 두 가지 구현을 나란히 제시하곤 합니다. 하나는 기본 텐서 연산과 자동 미분만 사용해 밑바닥부터 작성한 구현이고, 다른 하나는 딥러닝 프레임워크의 고수준 API로 간결하게 작성한 구현입니다. 구성 요소가 밑바닥부터 어떻게 작동하는지 한 번 완전히 이해하고 나면, 이후 장들에서는 프레임워크의 고수준 구현을 적극 활용합니다.

<!--en:02bb71cd-->
### 내용 및 구성

<!--en:c15a8c5a-->
이 책은 세 개의 짧은 도입 장으로 문을 엽니다. :numref:`chap_installation` 에서는 코드를 실행할 환경을 구축하는 과정을 안내하고, :numref:`chap_notation` 에서는 수학적 표기 관례를 요약하며, :numref:`chap_introduction` 에서는 딥러닝 전반의 지형도를 조망합니다. 나머지 본문은 일곱 부로 구성되며, 두 핵심 축인 기초편과 심화편의 장별 연결 구조는 :numref:`fig_book_org` 에 나타나 있습니다.

<!--en:eb0b5fab-->
![이 책의 구성도. 한 장에서 다른 장으로 향하는 화살표는 뒤의 장이 앞의 장을 바탕으로 전개됨을 뜻하며, 기초편에서 심화편으로 향하는 화살표는 심화편의 모든 장이 기초편을 토대로 함을 나타냅니다. 언어 모델, 이미지 모델, 보관소 부는 생략되어 있습니다.](../img/front-book-org.svg)

<!--en:579bc886-->
![이 책의 구성도. 한 장에서 다른 장으로 향하는 화살표는 뒤의 장이 앞의 장을 바탕으로 전개됨을 뜻하며, 기초편에서 심화편으로 향하는 화살표는 심화편의 모든 장이 기초편을 토대로 함을 나타냅니다. 언어 모델, 이미지 모델, 보관소 부는 생략되어 있습니다.](../img/front-book-org-staging.svg)

<!--en:8d86b3f8-->
* **기초편**.
:numref:`chap_preliminaries` 에서는 데이터를 텐서로 저장·조작하고, 도함수를 자동으로 계산하며, 확률과 불확실성을 다루는 등 실습 중심 딥러닝에 필요한 실용적 기초를 빠르게 다집니다. 이어서 :numref:`chap_regression` 및 :numref:`chap_classification` 에서는 선형 모델을 데이터에 적합시키면서 이 책의 거의 모든 기법을 이루는 세 가지 기본 요소—매개변수화된 모델, 오차를 측정하는 손실 함수, 그 손실을 줄이는 최적화 알고리즘—를 소개합니다. :numref:`chap_perceptrons` 에서는 은닉층을 추가해 심층 신경망을 구축하고, 그토록 많은 매개변수를 가진 모델이 어떻게 새로운 데이터에도 일반화될 수 있는지 묻습니다. :numref:`chap_computation` 에서는 재사용 가능한 모듈로 모델을 조립하고 초기화·저장하며 GPU에서 가속하는 딥러닝 소프트웨어의 작동 원리를 살펴봅니다. 이 부의 마지막 세 장은 도메인 구조를 아키텍처에 직접 반영합니다. :numref:`chap_cnn` 및 :numref:`chap_modern_cnn` 의 합성곱 신경망(CNN)은 이미지의 공간적 대칭성을 활용하고, :numref:`chap_rnn` 의 순환 시퀀스 모델은 텍스트와 시계열의 순차적 질서를 포착합니다. 처음 다섯 장은 순서대로 읽는 것이 가장 좋으며, 그 이후 이미지 장들과 시퀀스 장은 서로 독립적으로 읽을 수 있습니다.

<!--en:bd4cacde-->
* **심화편**.
기초편의 토대 위에서 오늘날 연구 최전선에서 쓰이는 아키텍처와 훈련 기법을 전개합니다. :numref:`fig_book_org` 의 화살표가 장 사이의 의존 관계를 나타내므로 여러 순서로 읽을 수 있습니다. 기초편에서 옵티마이저, 학습률 스케줄, 배치 크기를 주로 실용적인 레시피로 다루었다면, :numref:`chap_optimization` 에서는 이들이 왜 작동하는지 그리고 모델 규모가 커질 때 어떻게 조정되어야 하는지 파헤칩니다. :numref:`chap_attention` 에서는 시퀀스의 각 위치가 다른 임의의 위치에서 정보를 직접 검색할 수 있게 해 주는 *어텐션*(attention) 메커니즘을 소개하고, :numref:`chap_transformers` 에서는 이러한 층들을 쌓아 현대 대규모 언어 모델의 핵심 동력인 트랜스포머 아키텍처를 구축합니다. :numref:`chap_modern_rnn` 에서는 고정 크기 상태를 유지하면서도 시퀀스의 모든 위치를 병렬로 훈련하는 상태 공간 모델을 통해 순환 구조를 재조명합니다. :numref:`chap_performance` 에서는 트랜스포머를 공통 예제로 삼아 단일 GPU와 다중 GPU에서 훈련 스텝의 속도를 제한하는 요인을 분석합니다. :numref:`chap_reinforcement_learning` 및 :numref:`chap_deep_rl` 에서는 지도 학습에서 벗어나 환경과의 상호작용을 통해 보상으로부터 학습하는 에이전트로 시선을 옮겨, 정확히 풀 수 있을 만큼 작은 표 기반 문제에서 출발해 신경망으로 규모를 확장합니다. 마지막으로 :numref:`chap_gans` 및 :numref:`chap_diffusion` 에서는 생성 모델링을 다루며, 생성자와 판별자 사이의 미니맥스 게임을 통하거나 손상 과정을 반복적으로 되돌리는 법을 학습하여 새로운 데이터를 합성합니다.

<!--en:75dc5fa1-->
* **언어 모델 및 이미지 모델**.
[현재 집필 중인 언어 모델 부는 앞으로 심화편의 기법들을 현대 대규모 언어 모델로 확장할 예정입니다. 새 장들이 준비될 때까지는 초판의 자연어 처리 두 장, 즉 단어 임베딩과 BERT의 사전 학습(:numref:`chap_nlp_pretrain`), 그리고 이를 감성 분석과 자연어 추론에 적용하는 방법(:numref:`chap_nlp_app`)을 담고 있습니다.]{.content-hidden when-profile="staging"}[현재 집필 중인 언어 모델 부는 심화편의 기법들을 현대 대규모 언어 모델로 확장하여 인코더·임베딩·검색(:numref:`chap_lm_encoders`), 사전 학습(:numref:`chap_lm_pretraining`), 미세 조정(:numref:`chap_lm_finetuning`), 선호 및 검증 가능한 보상을 통한 정렬(:numref:`chap_lm_rl`), 에이전트(:numref:`chap_lm_agents`), 효율적 서빙(:numref:`chap_lm_serving`)을 다룹니다.]{.content-visible when-profile="staging"} 이미지 모델 부(:numref:`chap_cv`)는 객체 검출, 의미론적 분할, 신경망 스타일 전이를 다루며, 초판에서 가져온 내용으로 향후 전면 재집필될 예정입니다.

<!--en:2f126fdd-->
* **딥러닝을 위한 수학**.
본문의 바탕을 이루는 수학적 기초를 체계적으로 전개하는 부록입니다. 본문의 장들이 수학적 결과를 직관과 함께 제시한다면, 완전한 증명과 유도 과정 및 깊이 있는 맥락은 이곳으로 연결됩니다. :numref:`chap_mdl-linear-algebra` 에서는 기하학적 사영, 고윳값 분해, 특잇값 분해를 다루고, :numref:`chap_mdl-calculus` 에서는 다변수 도함수와 그레이디언트 및 자동 미분의 원리를 전개합니다. :numref:`chap_mdl-optimization` 에서는 곡률이 왜 학습률에 상한을 부과하는지 등 :numref:`chap_optimization` 에서 관찰한 경험적 거동 뒤의 이론적 보장을 제시합니다. :numref:`chap_mdl-probability-statistics` 에서는 통계적 추정, 베이지안 추론, 일반화 한계를 다루고, :numref:`chap_mdl-information-theory` 에서는 교차 엔트로피가 무엇을 측정하는지 그리고 발산과 최적 수송으로 확률 분포를 어떻게 비교하는지 설명하며, :numref:`chap_mdl-dynamics` 에서는 확산 및 흐름 기반 생성 모델의 토대가 되는 미분방정식과 확률 과정을 다룹니다. 이미 익숙한 주제는 건너뛰거나 참고 자료로 활용하면 되고, 처음 접하는 독자에게는 그 자체로 완결된 입문 교과서 역할을 하도록 구성했습니다.

<!--en:344d1818-->
* **딥러닝을 위한 도구**.
:numref:`chap_appendix_tools` 에서는 이 책의 주피터 노트북을 로컬이나 호스팅 클라우드 환경에서 실행하는 법, GPU 하드웨어 선택 및 프로비저닝, 분산 훈련 확장, 프로덕션 모델 서빙, 그리고 이 책에 기여하는 방법 등 실용적인 엔지니어링 워크플로를 다룹니다. 또한 `d2l` 라이브러리의 API 레퍼런스(:numref:`sec_d2l`)를 함께 제공합니다.

<!--en:3c985ab8-->
* **보관소**.
마지막 부는 이번 판에서 더 이상 확장하지 않는 초판의 장들을 보존하며, 가우스 과정, 하이퍼파라미터 최적화, 추천 시스템을 다룹니다 (:numref:`chap_gp` 부터 :numref:`chap_recsys` 까지).

<!--en:96104f9f-->
### 코드

<!--en:b3a3b264-->
이 책의 대부분 절에는 실행 가능한 프로그램 코드가 수록되어 있습니다. 딥러닝의 핵심 직관 상당수는 코드를 조금씩 바꿔 보고 결과가 어떻게 달라지는지 관찰하는 직접적인 실험을 통해 가장 잘 길러진다고 믿기 때문입니다. 이상적으로는 아키텍처나 하이퍼파라미터를 조정할 때마다 어떤 현상이 나타날지 미리 알려 주는 포괄적인 수학 이론이 있으면 좋겠지만, 현실에서 딥러닝 실무자는 형식적인 이론보다 한발 앞서 움직여야 하는 경우가 많습니다. 눈부신 발전에도 불구하고 수많은 기법이 왜 그토록 효과적인지에 대한 완벽한 이론적 해명은 여전히 쉽지 않습니다. 고도로 비선형적인 신경망을 규명하는 수학이 까다롭고, 일반화 성능은 단순한 수식화가 어려운 실제 데이터의 구조적 특성에 좌우되곤 하며, 최신 아키텍처에 대한 체계적인 이론 연구는 여전히 경험적 발견을 뒤따라가는 중이기 때문입니다. 앞으로 딥러닝 이론이 더욱 성숙해짐에 따라 향후 판본에 한층 깊은 이론적 통찰을 담아낼 수 있기를 기대합니다.

<!--en:c86f10a2-->
코드는 최대 네 가지 딥러닝 프레임워크로 제공되며 각각 독립된 대화형 탭에 표시됩니다. 기초편과 딥러닝을 위한 수학 부록은 PyTorch, JAX, TensorFlow, MXNet으로 구현되어 있고, 심화편은 PyTorch와 JAX로 구현되어 있습니다. :numref:`chap_installation` 에서는 프레임워크 선택과 실행 환경 구축을 안내합니다. 모든 주피터 노트북은 공통 임포트문을 담은 표준 셀로 시작하며, 이에 대해서는 :numref:`sec_preamble` 에서 설명합니다. 본문이 핵심 주제에 집중할 수 있도록 이 공통 프리앰블 셀은 해당 절에서 단 한 번만 보여 주고, 이후 절들에서는 곧바로 본문 주제와 직결된 코드로 들어갑니다.

<!--en:bb3d4b26-->
장마다 상용구 코드를 반복하지 않기 위해 재사용 가능한 함수와 클래스들을 경량 `d2l` 라이브러리에 모아 두었습니다. 책 전반에 걸쳐 `#@save` 표시가 붙은 코드 블록(보조 함수, 기본 클래스, 표준 임포트 등)은 본문에서 한 번 정의하고 설명함과 동시에 `d2l` 패키지에 저장되어, 이후 장들에서 `d2l`을 통해 곧바로 호출할 수 있습니다. 이러한 함수와 클래스의 전체 목록은 :numref:`sec_d2l` 에 수록되어 있습니다. 프레임워크에 독립적인 `d2l` 라이브러리의 코어는 다음과 같은 표준 Python 임포트만 필요로 합니다:

<!--en:4b9cff6b-->
현재 이 책의 MXNet 판을 읽고 계십니다. MXNet 구현은 기초편과 딥러닝을 위한 수학 부록에서 제공됩니다. :numref:`chap_optimization` 부터 시작하는 심화편은 PyTorch와 JAX로 구현되어 있으므로 심화편을 읽을 때는 두 탭 중 하나로 전환하시면 됩니다. MXNet 코드는 :numref:`chap_installation` 의 환경 설정에 고정된 MXNet 2.0 빌드로 실행하며, 버전 호환성 문제가 발생하면 해당 고정 환경을 사용해 주십시오. `d2l` 라이브러리의 MXNet 백엔드는 다음 임포트를 추가합니다:

<!--en:d3fadea1-->
현재 모든 장에 걸쳐 구현을 제공하는 PyTorch 판을 읽고 계십니다. 코드는 :numref:`chap_installation` 의 환경 설정에 고정된 PyTorch 버전으로 실행합니다. 딥러닝 프레임워크는 빠르게 변화하므로 최신 릴리스와 호환성 문제가 발생하면 해당 고정 환경을 사용하는 것을 권장합니다. `d2l` 라이브러리의 PyTorch 백엔드는 다음 임포트를 추가합니다:

<!--en:6a407cc8-->
현재 이 책의 TensorFlow 판을 읽고 계십니다. TensorFlow 구현은 기초편과 딥러닝을 위한 수학 부록에서 제공됩니다. :numref:`chap_optimization` 부터 시작하는 심화편은 PyTorch와 JAX로 구현되어 있으므로 심화편을 읽을 때는 두 탭 중 하나로 전환하시면 됩니다. TensorFlow 코드는 :numref:`chap_installation` 의 환경 설정에 고정된 TensorFlow 버전으로 실행하며, 딥러닝 프레임워크는 빠르게 변화하므로 최신 릴리스와 호환성 문제가 발생하면 해당 고정 환경을 사용하는 것을 권장합니다. `d2l` 라이브러리의 TensorFlow 백엔드는 다음 임포트를 추가합니다:

<!--en:25e699d6-->
현재 기초편, 심화편, 딥러닝을 위한 수학 부록의 구현을 제공하는 JAX 판을 읽고 계십니다. JAX는 순수 수치 Python 함수를 변환하여 자동 미분, 컴파일, 벡터화를 수행하는 방식으로 작동합니다. 책 전반에 걸쳐 신경망 모델은 Flax의 `nnx` 모듈로 정의하고 Optax의 옵티마이저로 훈련합니다. 코드는 :numref:`chap_installation` 의 환경 설정에 고정된 JAX 생태계 버전으로 실행하며, 관련 라이브러리들이 빠르게 변화하므로 최신 릴리스와 호환성 문제가 발생하면 해당 고정 환경을 사용하는 것을 권장합니다. `d2l` 라이브러리의 JAX 백엔드는 다음 임포트를 추가합니다:

<!--en:3b7e757c-->
### 대상 독자

<!--en:3d43c720-->
이 책은 현대 딥러닝을 탄탄하고 실용적으로 익히고자 하는 학부생과 대학원생, 소프트웨어 엔지니어, 연구자를 위해 집필되었습니다. 모든 개념을 밑바닥부터 차근차근 전개하므로 딥러닝이나 머신러닝에 대한 사전 지식은 필요하지 않습니다. 딥러닝 기법을 제대로 설명하려면 수학과 프로그래밍이 모두 필요하지만, 선형대수, 미적분, 확률, Python에 대한 기초적인 소양만 가정합니다. 수학적 선수 지식을 복습하고 싶거나 이론을 더 깊이 탐구하고 싶다면 [딥러닝을 위한 수학](../chapter_mathematics-for-deep-learning/index.qmd) 부록에서 이 책에 쓰이는 거의 모든 수학을 확인할 수 있습니다. 본문의 장들에서는 형식적인 수학적 일반성보다 명쾌한 직관과 핵심 아이디어를 일관되게 우선시합니다.

<!--en:ab2899ee-->
수학적 기초를 한층 더 깊이 파고들고 싶은 독자께는 몇 권의 고전 명저를 추천합니다. :citet:`Bollobas.1999` 의 *Linear Analysis*는 선형대수와 함수해석학을 깊이 있게 다루며, *All of Statistics* :cite:`Wasserman.2013` 에서는 통계적 추론을 간결하고 명쾌하게 소개합니다. 확률론 분야에서는 Joe Blitzstein의 [교과서](https://www.amazon.com/Introduction-Probability-Chapman-Statistical-Science/dp/1138369918)와 [강의](https://projects.iq.harvard.edu/stat110/home)가 교육적으로 탁월한 보석 같은 자료입니다. 마지막으로 Python이 처음이라면 본격적으로 코드를 읽기 전에 대화형 [Python 튜토리얼](http://learnpython.org/)을 먼저 실습해 보기를 권합니다.

<!--en:334b5836-->
### 노트북, 웹사이트, GitHub 및 포럼

<!--en:1cb5fffd-->
이 책의 모든 실행 가능한 주피터 노트북은 [D2L.ai 웹사이트](https://d2l.ai)와 [GitHub 저장소](https://github.com/smolix/d2l-neu)에서 내려받을 수 있습니다. 또한 [d2l.discourse.group](https://d2l.discourse.group/c/5)에서 활발한 커뮤니티 토론 포럼을 운영하고 있으며, 어느 절을 읽든 궁금한 점이 생기면 노트북 하단에서 해당 절 전용 토론 스레드로 바로 이동하는 링크를 찾을 수 있습니다.

<!--en:37aeb2c1-->
## 감사의 글

<!--en:2ea4ef65-->
영문판과 중문판 모두에 기여해 주신 수백 명의 기여자분들께 깊은 감사를 드립니다. 여러분의 소중한 피드백과 참여 덕분에 책의 완성도를 높일 수 있었습니다. 이 책은 본래 MXNet을 주 프레임워크로 삼아 구현되었습니다. 초기 MXNet 코드의 상당 부분을 각각 PyTorch와 TensorFlow 구현으로 옮겨 준 Anirudh Dagar와 Yuan Tang에게 감사드립니다. 2021년 7월부터는 PyTorch를 주 프레임워크로 삼아 PyTorch, MXNet, TensorFlow로 책 전체를 재설계하고 재구현했습니다. 최신 PyTorch 코드의 상당 부분을 JAX 구현으로 옮겨 준 Anirudh Dagar에게 다시 한번 감사드리며, 중문판에서 최신 PyTorch 코드의 상당 부분을 PaddlePaddle 구현으로 이식해 준 Baidu의 Gaosheng Wu, Liujun Hu, Ge Zhang, Jiehang Xie에게도 감사드립니다. 또한 출판사의 LaTeX 스타일을 PDF 빌드 과정에 통합해 준 Shuai Zhang에게 감사드립니다.

<!--en:5a5a5764-->
GitHub에서 모두를 위해 초판을 더 나은 책으로 만들어 주신 모든 기여자분들께 감사드립니다. 기여자분들의 GitHub ID 또는 성함은 다음과 같습니다(무순): alxnorden, avinashingit, bowen0701, brettkoonce, Chaitanya Prakash Bapat, cryptonaut, Davide Fiocco, edgarroman, gkutiel, John Mitro, Liang Pu, Rahul Agarwal, Mohamed Ali Jamaoui, Michael (Stu) Stewart, Mike Müller, NRauschmayr, Prakhar Srivastav, sad-, sfermigier, Sheng Zha, sundeepteki, topecongiro, tpdi, vermicelli, Vishaal Kapoor, Vishwesh Ravi Shrimali, YaYaB, Yuhong Chen, Evgeniy Smirnov, lgov, Simon Corston-Oliver, Igor Dzreyev, Ha Nguyen, pmuens, Andrei Lukovenko, senorcinco, vfdev-5, dsweet, Mohammad Mahdi Rahimi, Abhishek Gupta, uwsd, DomKM, Lisa Oakley, Bowen Li, Aarush Ahuja, Prasanth Buddareddygari, brianhendee, mani2106, mtn, lkevinzc, caojilin, Lakshya, Fiete Lüer, Surbhi Vijayvargeeya, Muhyun Kim, dennismalmgren, adursun, Anirudh Dagar, liqingnz, Pedro Larroy, lgov, ati-ozgur, Jun Wu, Matthias Blume, Lin Yuan, geogunow, Josh Gardner, Maximilian Böther, Rakib Islam, Leonard Lausen, Abhinav Upadhyay, rongruosong, Steve Sedlmeyer, Ruslan Baratov, Rafael Schlatter, liusy182, Giannis Pappas, ati-ozgur, qbaza, dchoi77, Adam Gerson, Phuc Le, Mark Atwood, christabella, vn09, Haibin Lin, jjangga0214, RichyChen, noelo, hansent, Giel Dops, dvincent1337, WhiteD3vil, Peter Kulits, codypenta, joseppinilla, ahmaurya, karolszk, heytitle, Peter Goetz, rigtorp, Tiep Vu, sfilip, mlxd, Kale-ab Tessera, Sanjar Adilov, MatteoFerrara, hsneto, Katarzyna Biesialska, Gregory Bruss, Duy–Thanh Doan, paulaurel, graytowne, Duc Pham, sl7423, Jaedong Hwang, Yida Wang, cys4, clhm, Jean Kaddour, austinmw, trebeljahr, tbaums, Cuong V. Nguyen, pavelkomarov, vzlamal, NotAnotherSystem, J-Arun-Mani, jancio, eldarkurtic, the-great-shazbot, doctorcolossus, gducharme, cclauss, Daniel-Mietchen, hoonose, biagiom, abhinavsp0730, jonathanhrandall, ysraell, Nodar Okroshiashvili, UgurKap, Jiyang Kang, StevenJokes, Tomer Kaftan, liweiwp, netyster, ypandya, NishantTharani, heiligerl, SportsTHU, Hoa Nguyen, manuel-arno-korfmann-webentwicklung, aterzis-personal, nxby, Xiaoting He, Josiah Yoder, mathresearch, mzz2017, jroberayalas, iluu, ghejc, BSharmi, vkramdev, simonwardjones, LakshKD, TalNeoran, djliden, Nikhil95, Oren Barkan, guoweis, haozhu233, pratikhack, Yue Ying, tayfununal, steinsag, charleybeller, Andrew Lumsdaine, Jiekui Zhang, Deepak Pathak, Florian Donhauser, Tim Gates, Adriaan Tijsseling, Ron Medina, Gaurav Saha, Murat Semerci, Lei Mao, Levi McClenny, Joshua Broyde, jake221, jonbally, zyhazwraith, Brian Pulfer, Nick Tomasino, Lefan Zhang, Hongshen Yang, Vinney Cavallo, yuntai, Yuanxiang Zhu, amarazov, pasricha, Ben Greenawald, Shivam Upadhyay, Quanshangze Du, Biswajit Sahoo, Parthe Pandit, Ishan Kumar, HomunculusK, Lane Schwartz, varadgunjal, Jason Wiener, Armin Gholampoor, Shreshtha13, eigen-arnav, Hyeonggyu Kim, EmilyOng, Bálint Mucsányi, Chase DuBois, Juntian Tao, Wenxiang Xu, Lifu Huang, filevich, quake2005, nils-werner, Yiming Li, Marsel Khisamutdinov, Francesco "Fuma" Fumagalli, Peilin Sun, Vincent Gurgul, qingfengtommy, Janmey Shukla, Mo Shan, Kaan Sancak, regob, AlexSauer, Gopalakrishna Ramachandra, Tobias Uelwer, Chao Wang, Tian Cao, Nicolas Corthorn, akash5474, kxxt, zxydi1992, Jacob Britton, Shuangchi He, zhmou, krahets, Jie-Han Chen, Atishay Garg, Marcel Flygare, adtygan, Nik Vaessen, bolded, Louis Schlessinger, Balaji Varatharajan, atgctg, Kaixin Li, Victor Barbaros, Riccardo Musto, Elizabeth Ho, azimjonn, Guilherme Miotto, Alessandro Finamore, Joji Joseph, Anthony Biel, Zeming Zhao, shjustinbaek, gab-chen, nantekoto, Yutaro Nishiyama, Oren Amsalem, Tian-MaoMao, Amin Allahyar, Gijs van Tulder, Mikhail Berkov, iamorphen, Matthew Caseres, Andrew Walsh, pggPL, RohanKarthikeyan, Ryan Choi, Likun Lei.

<!--en:0bec82b4-->
이 책을 집필하는 데 아낌없는 지원을 보내 준 Amazon Web Services, 특히 Wen-Ming Ye, George Karypis, Swami Sivasubramanian, Peter DeSantis, Adam Selipsky, Andrew Jassy에게 감사드립니다. 충분한 시간과 자원, 동료들과의 깊이 있는 논의, 그리고 꾸준한 격려가 없었다면 이 책은 세상에 나오지 못했을 것입니다. 또한 출간 준비 과정에서 훌륭한 지원을 아끼지 않은 Cambridge University Press와 전문성으로 큰 도움을 준 담당 편집자 David Tranah에게 깊이 감사드립니다.

<!--en:dc84a00f-->
### 제2판 기여자

<!--en:3945e89f-->
지난 4년 동안 GitHub와 토론 포럼을 통해 정오표를 제보하고, 수학적·교육적 설명을 보완하며, 깨진 링크와 코드 버그를 수정하거나 풀 리퀘스트를 보내 주신 수많은 커뮤니티 구성원분들께도 깊이 감사드립니다: Abhishek Gupta (\@abhishek-gupta2707), Akshaya Bali (\@akshayabali), Alankrit (\@alankrit02), Alexhead (\@Alexhead), Amirhossein (\@amirhosein-mesbah), Andrey (\@v4lproik), Andrii Oriekhov (\@andriyor), Ankit Kumar Singh (\@ankitkumarsingh19091995), Ashwinpathak20 (\@ashwinpathak20), Avinash (\@avinashscs), Baptiste (\@baptiste-pasquier), Basti564 (\@Basti564), Berke (\@berkeoral), Bhavesh Laddagiri (\@bhaveshladdagiri), Bjoernenz (\@bjoernenz), Brian Bartoldson (\@bartoldson), Catalin (\@catalin-sipos), Chaitanya (\@chaitanyab2001), Cuong V. Nguyen (\@ncv), Daniel (\@dakenf), Daniel (\@dani2442), Danishjeet Singh (\@danishjeet), dark_master (\@Dark_Master), Dd3607 (\@Dd3607), Denis Kazakov (\@Denis-Kazakov), Dilip (\@DilipSCU), doc_karl (\@Doc_Karl), DomonkosNagy (\@DomonkosNagy), Dongryeol Lee (\@dongryeol-lee), Dr.rer.nat (\@Dr.rer.nat), Duc (\@nguyenduc1102), Ebad Sayed (\@ebadsayed), Elvis (\@elvisesp), Emmett (\@emmett9001), EnesBerkSak (\@EnesBerkSak), Eurus (\@Eurus-Holmes), Evan (\@evanmiller), Evgenii (\@kaiser179), Fardin (\@fardinabbasi), Fenilgandhi (\@fenilgandhi), Fredrick (\@FriskyFred), Fzyzcjy (\@fzyzcjy), Georgy (\@goshik92), Glenn (\@glennmatlin), GoodMan (\@GoodMan666), Hannes (\@hannesdornbusch), Haocong Wang (\@HaocongWang), HappyB1rd (\@HappyB1rd), Harsh (\@Harsh8604), HenryJia (\@HenryJia), Himanshu (\@himanshurawlani), HyeongjinKim (\@HyeongjinKim), Inaki (\@InakiLPP), James (\@james-Howard), Jayanth (\@jayanthjayanth), Jcbl1 (\@jcbl1), Jiawei He (\@h-jiawei), Jinyang (\@jinyangyuan), Joe (\@joekakone), Jon (\@jontonsoup4), Jonathan (\@JonathanRayner), Juanlu (\@Juanlu001), Juha (\@kamiju), kishan_kc (\@Kishan_KC), L. Jia (\@L.Jia), Legin (\@Legin2022), Lieven (\@lievengovaerts), Lin (\@Lin13579), Lockon (\@Lockon007), Lorenzoh (\@lorenzoh), Luohao (\@luohao-brian), Mahmood (\@mahmood-taghavi), Manimaran (\@Manimaran-T), Marc (\@MarcBresson), Mark (\@Mark1001), Martin (\@mjirik), Matthieu (\@matthieubulte), Mhamed (\@mhamedbenhadj), Michael (\@michael-fonder), Mieszko (\@Mieszko4), Minato (\@Minato-namikaze), Moises (\@moises-b2), MrDiver (\@MrDiver), Noam (\@noamgot), Notplus (\@notplus), OvO (\@OvO), Pan (\@pan-x-c), Phumtawan (\@Phumtawan), Piotrek (\@piotrek-k), prajwal_pitlehra (\@Prajwal_Pitlehra), Qaq (\@qaq), Ranis (\@ranisalt), Robert (\@robert-abc), Saketh (\@sakethram), Sam (\@SamFancher), Satvik (\@Satvik-Garg), Sepehr (\@sepehr-gh), Sepehr (\@sepehrnoey), Shichao (\@shichaoy), Shiva (\@shiva-sankaran), Smsxgz (\@smsxgz), Sravan (\@sravan-s), Stest2012 (\@stest2012), Tirth (\@Tirth27), Tushar (\@tusharmaurya), Verify (\@verify-code), Victor (\@victor-iyi), Wj (\@wj-Mcat), Xinyu (\@xinyu-dev), Yibo (\@yibotongxue).

<!--en:dcd4d01d-->
아울러 포럼과 저장소에서 활발한 참여와 피드백, 기술적 논의를 나누어 주신 다음 독자분들께도 감사드립니다:

<!--en:51702d68-->
Amritansh (\@Amritansh), Angad (\@Angad_Sandhu), anh_tuan_bui (\@Anh_Tuan_Bui), arijit_das (\@Arijit_Das), Artyom (\@artyompal), carlos_arriaga (\@Carlos_Arriaga), Daniel, David (\@d_c), Fan (\@Fan_Gu), Hanker (\@Hanker), Igor (\@igormorgado), Jeet (\@Jeet), Jonathan (\@jonathan-code-r), mahmoud_taha (\@Mahmoud_Taha), Marios (\@marios_g), Mark (\@Mark_Hall), max_ah (\@Max_Ah), Maxe (\@Maxe), Mugen (\@Mugen), Nishant (\@Nishant_Thakur), Porter (\@Porter), Raj (\@Raj), Rling (\@Rling), Sansui (\@Sansui).

<!--en:dda32b61-->
[토론](https://d2l.discourse.group/t/18)

<!--en:db81ad28-->
[토론](https://d2l.discourse.group/t/20)

<!--en:dedd2dcd-->
[토론](https://d2l.discourse.group/t/186)

<!--en:ef35fe23-->
[토론](https://d2l.discourse.group/t/17963)

<!--en:473ac740-->
::: {.slide title="D2L 코드 기반 구조"}

<!--en:e6227312-->
D2L 노트북은 `d2l` 패키지의 공통 임포트와 보조 함수를 사용한다. `#@save` 표시가 붙은 블록은 이 패키지로 내보내져 이후 노트북에서 설정 코드를 반복하지 않고 모델에 집중할 수 있다. 라이브러리 헤더는 모듈을 `d2l` 이름에 바인딩하는 임포트문으로만 구성된다:

<!--en:2cd285c2-->
::: {.slide title="프레임워크별 임포트"}

<!--en:c01956d1-->
각 백엔드 탭은 책 전반에서 사용하는 텐서 라이브러리, 신경망 층, 데이터 변환 및 유틸리티를 임포트한다. 공개 `d2l` 네임스페이스는 동일하게 유지되면서 탭에 따라 내부 구현만 전환된다.

<!--en:6a7286e9-->
::: {.slide title="이후 노트북 읽는 법"}

<!--en:7b48f6d3-->
- `#@save`는 해당 코드가 재사용 가능한 `d2l` 라이브러리에 포함됨을 뜻한다.

<!--en:761e50f3-->
- `#@tab`은 MXNet, PyTorch, TensorFlow, JAX 중 특정 백엔드 전용 코드를 표시한다.

<!--en:1af7d3e0-->
- 대부분의 장은 알고리즘을 다루며, 이 서문은 공통 이름과 임포트의 출처를 설명한다.
