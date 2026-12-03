# Dive into Deep Learning (2nd Edition) — Hindi Master Glossary (`hi`)

Source-traceable English → Hindi (`hi`) terminology reference and 2026-12-02 review log for translating [Dive into Deep Learning](https://d2l.ai/) (`smolix/d2l-neu`) in `d2l-localization`.

## Summary of the 2026-12-02 Overhaul

- **Total concepts**: `1216` (`0` unresolved — all 23 previously `unresolved` concepts resolved).
- **Status breakdown**: `148` `verified_external`, `26` `invariant`, `1042` `proposed`, `0` `unresolved`.
- **Entries updated in this sweep**: `558` entries aligned with the second native-speaker review (`hi/style.md` §15) and Hindi university lectures/curricula from [NPTEL-NOC IIT Madras / IIIT-Delhi (Course 106106247)](https://nptel.ac.in/courses/106106247), [C-DAC AI/DL Curriculum](https://cdac.in/index.aspx?id=DAC&courseid=97), and [IIT Kanpur SATHEE AI Notes](https://sathee.iitk.ac.in/hi/sathee-railway-exams/rrb-exams/rrb-alp/study-materials/notes/04-general-awareness/science-technology/recent-scientific-advancements-ai-and-it-trends/).

## 1. Core Disambiguations & Native-Speaker Rulings (`2026-11-27` & `2026-12-02`)

| English Term | Preferred (`hi`) | Forbidden / Superseded Form | Rationale & Attestation |
| :--- | :--- | :--- | :--- |
| `cross-correlation` | **क्रॉस-कोरिलेशन** | ✗ क्रॉस-सहसंबंध | Ban translation–transliteration hybrid compounds (`hi/style.md` §15.1) |
| `sliding window` | **स्लाइडिंग विंडो** | ✗ खिसकती विंडो | Compound cohesion; attested in [IIT Kanpur SATHEE](https://sathee.iitk.ac.in/hi/sathee-railway-exams/rrb-exams/rrb-alp/study-materials/notes/04-general-awareness/science-technology/recent-scientific-advancements-ai-and-it-trends/) (`hi/style.md` §15.4) |
| `matrix` / `vector` / `scalar` | **मैट्रिक्स** / **वेक्टर** / **स्केलर** | ✗ आव्यूह / सदिश / अदिश | Attested in [NPTEL IITM/IIITD](https://nptel.ac.in/courses/106106247) & [C-DAC](https://cdac.in/index.aspx?id=DAC&courseid=97) (`hi/style.md` §15.3) |
| `function` | **फ़ंक्शन** (`लॉस फ़ंक्शन`, `ऐक्टिवेशन फ़ंक्शन`) | ✗ फलन | Unified across mathematical and code functions ([NPTEL](https://nptel.ac.in/courses/106106247), [C-DAC](https://cdac.in/index.aspx?id=DAC&courseid=97)) |
| `image` vs. `figure` | **इमेज** vs. **चित्र** | ✗ छवि | `इमेज` for visual inputs; `चित्र` reserved for numbered book figures (`hi/style.md` §14.2) |
| `edge` vs. `border` | **एज** (`एज डिटेक्शन`, `एज मैप`) vs. **किनारा / सीमा** | ✗ किनारा मैप / किनारा संसूचक | CV image edge vs. geometric array/region border (`hi/style.md` §15.2) |
| `deep network` vs. `depth` | **डीप नेटवर्क** (`डीप CNN`) vs. **गहराई** | ✗ गहरे नेटवर्क / गहरे CNN | Compound cohesion before technical nouns (`hi/style.md` §15.8) |
| `random` | **रैंडम** (`रैंडम कर्नेल`, `रैंडम वेरिएबल`) | ✗ यादृच्छिक | Natural technical usage & [NPTEL](https://nptel.ac.in/courses/106106247) (`hi/style.md` §15.9) |
| `Learning a Kernel` | **कर्नेल को सीखना** | ✗ कर्नेल सीखना | `को` marks concrete mathematical objects of `सीखना` (`hi/style.md` §15.7) |
| `The Layer` | **लेयर** | ✗ लेयर की बनावट | Concise heading fidelity without invented nouns (`hi/style.md` §15.6) |

## 2. Complete Changelog of Updated & Newly Verified Entries

| Concept ID | English | Previous (`hi`) | Updated Preferred (`hi`) | Status Transition |
| :--- | :--- | :--- | :--- | :--- |
| `linear-regression` | linear regression | रैखिक प्रतिगमन | **लीनियर रिग्रेशन** | `verified_external → verified_external` |
| `regression` | regression | प्रतिगमन | **रिग्रेशन** | `proposed → verified_external` |
| `classification` | classification | वर्गीकरण | **क्लासिफ़िकेशन** | `proposed → verified_external` |
| `feature` | feature | फ़ीचर | **फ़ीचर** | `proposed → verified_external` |
| `weight` | weight | वेट | **वेट** | `proposed → verified_external` |
| `bias` | bias | बायस | **बायस** | `proposed → verified_external` |
| `loss-function` | loss function | लॉस फलन | **लॉस फ़ंक्शन** | `proposed → verified_external` |
| `objective-function` | objective function | उद्देश्य फलन | **ऑब्जेक्टिव फ़ंक्शन** | `proposed → proposed` |
| `empirical-risk` | empirical risk | अनुभवजन्य जोखिम | **एम्पिरिकल रिस्क** | `proposed → proposed` |
| `optimization` | optimization | इष्टतमीकरण | **ऑप्टिमाइज़ेशन** | `verified_external → verified_external` |
| `derivative` | derivative | अवकलज | **डेरिवेटिव** | `proposed → verified_external` |
| `partial-derivative` | partial derivative | आंशिक अवकलज | **पार्शियल डेरिवेटिव** | `proposed → proposed` |
| `automatic-differentiation` | automatic differentiation | स्वचालित अवकलन | **ऑटोमैटिक डिफ़रेंशिएशन** | `proposed → proposed` |
| `vector` | vector | सदिश | **वेक्टर** | `proposed → verified_external` |
| `matrix` | matrix | आव्यूह | **मैट्रिक्स** | `proposed → verified_external` |
| `scalar` | scalar | अदिश | **स्केलर** | `proposed → verified_external` |
| `transpose` | transpose | परिवर्त | **ट्रांसपोज़** | `proposed → verified_external` |
| `dot-product` | dot product | डॉट गुणनफल | **डॉट प्रोडक्ट** | `proposed → proposed` |
| `matrix-multiplication` | matrix multiplication | आव्यूह गुणन | **मैट्रिक्स मल्टीप्लिकेशन** | `proposed → verified_external` |
| `eigenvalue` | eigenvalue | अभिलक्षणिक मान | **आइगेनवैल्यू** | `proposed → verified_external` |
| `eigenvector` | eigenvector | अभिलक्षणिक सदिश | **आइगेनवेक्टर** | `proposed → verified_external` |
| `singular-value-decomposition` | singular value decomposition | सिंगुलर मान अपघटन (SVD) | **सिंगुलर वैल्यू डीकंपोज़िशन (SVD)** | `proposed → verified_external` |
| `norm` | norm | नॉर्म | **नॉर्म** | `proposed → verified_external` |
| `linear-algebra` | linear algebra | रैखिक बीजगणित | **लीनियर अलजेब्रा** | `proposed → proposed` |
| `linear-transformation` | linear transformation | रैखिक रूपांतरण | **लीनियर ट्रांसफ़ॉर्मेशन** | `proposed → verified_external` |
| `identity-matrix` | identity matrix | तत्समक आव्यूह | **आइडेंटिटी मैट्रिक्स** | `proposed → proposed` |
| `determinant` | determinant | सारणिक | **डिटर्मिनेंट** | `proposed → verified_external` |
| `trace` | trace | अनुरेख | **ट्रेस** | `proposed → verified_external` |
| `orthogonal` | orthogonal | लांबिक | **ऑर्थोगोनल** | `verified_external → verified_external` |
| `positive-definite` | positive definite | धनात्मक निश्चित | **पॉज़िटिव डेफ़िनिट** | `proposed → verified_external` |
| `random-variable` | random variable | यादृच्छिक चर | **रैंडम वेरिएबल** | `proposed → verified_external` |
| `probability-distribution` | probability distribution | प्रायिकता वितरण | **प्रोबेबिलिटी डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `probability-density` | probability density | प्रायिकता घनत्व | **प्रोबेबिलिटी डेंसिटी** | `proposed → proposed` |
| `joint-distribution` | joint distribution | संयुक्त वितरण | **जॉइंट डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `marginal-distribution` | marginal distribution | सीमांत वितरण | **मार्जिनल डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `variance` | variance | प्रसरण | **वेरिएंस** | `proposed → verified_external` |
| `covariance` | covariance | सहप्रसरण | **कोवेरिएंस** | `proposed → verified_external` |
| `correlation` | correlation | सहसंबंध | **कोरिलेशन** | `proposed → verified_external` |
| `gaussian-distribution` | Gaussian distribution | गाउसियन वितरण | **गाउसियन डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `normal-distribution` | normal distribution | प्रसामान्य वितरण | **नॉर्मल डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `bernoulli-distribution` | Bernoulli distribution | बर्नूली वितरण | **बर्नूली डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `poisson-distribution` | Poisson distribution | पॉइसन वितरण | **पॉइसन डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `prior` | prior | पूर्व वितरण | **प्रायर** | `proposed → proposed` |
| `posterior` | posterior | पश्च वितरण | **पोस्टीरियर** | `proposed → proposed` |
| `likelihood` | likelihood | संभाविता | **लाइकलीहुड** | `verified_external → verified_external` |
| `maximum-likelihood` | maximum likelihood | अधिकतम संभाविता | **मैक्सिमम लाइकलीहुड** | `verified_external → verified_external` |
| `maximum-likelihood-estimation` | maximum likelihood estimation | अधिकतम संभाविता आकलन | **मैक्सिमम लाइकलीहुड एस्टिमेशन (MLE)** | `proposed → proposed` |
| `monte-carlo` | Monte Carlo | मोंटे कार्लो विधि | **मोंटे कार्लो मेथड** | `proposed → proposed` |
| `logistic-regression` | logistic regression | लॉजिस्टिक प्रतिगमन | **लॉजिस्टिक रिग्रेशन** | `proposed → proposed` |
| `cross-entropy-loss` | cross-entropy loss | क्रॉस-एंट्रॉपी लॉस | **क्रॉस-एंट्रॉपी लॉस** | `proposed → verified_external` |
| `confusion-matrix` | confusion matrix | कन्फ़्यूज़न आव्यूह | **कन्फ़्यूज़न मैट्रिक्स** | `proposed → proposed` |
| `activation-function` | activation function | ऐक्टिवेशन फलन | **ऐक्टिवेशन फ़ंक्शन** | `proposed → proposed` |
| `rectified-linear-unit` | rectified linear unit | ReLU | **ReLU** | `proposed → invariant` |
| `generalization` | generalization | सामान्यीकरण | **जनरलाइज़ेशन** | `verified_external → verified_external` |
| `weight-decay` | weight decay | वेट डिके | **वेट डिके** | `proposed → verified_external` |
| `hyperparameter` | hyperparameter | हाइपरपैरामीटर | **हाइपरपैरामीटर** | `proposed → verified_external` |
| `vanishing-gradient` | vanishing gradient | लुप्त होता ग्रेडिएंट | **वैनिशिंग ग्रेडिएंट** | `proposed → proposed` |
| `exploding-gradient` | exploding gradient | विस्फोटक ग्रेडिएंट | **एक्सप्लोडिंग ग्रेडिएंट** | `proposed → proposed` |
| `convolutional-neural-network` | convolutional neural network | कन्वोल्यूशनल न्यूरल नेटवर्क (CNN) | **कन्वोल्यूशनल न्यूरल नेटवर्क (CNN)** | `proposed → verified_external` |
| `kernel` | kernel | कर्नेल | **कर्नेल** | `proposed → verified_external` |
| `max-pooling` | max pooling | अधिकतम पूलिंग | **मैक्स पूलिंग** | `proposed → proposed` |
| `average-pooling` | average pooling | औसत पूलिंग | **एवरेज पूलिंग** | `proposed → proposed` |
| `receptive-field` | receptive field | रिसेप्टिव फ़ील्ड | **रिसेप्टिव फ़ील्ड** | `proposed → verified_external` |
| `object-detection` | object detection | ऑब्जेक्ट डिटेक्शन | **ऑब्जेक्ट डिटेक्शन** | `proposed → verified_external` |
| `bounding-box` | bounding box | बाउंडिंग बॉक्स | **बाउंडिंग बॉक्स** | `proposed → verified_external` |
| `image-classification` | image classification | इमेज वर्गीकरण | **इमेज क्लासिफ़िकेशन** | `proposed → verified_external` |
| `recurrent-neural-network` | recurrent neural network | रिकरेंट न्यूरल नेटवर्क (RNN) | **रिकरेंट न्यूरल नेटवर्क (RNN)** | `proposed → verified_external` |
| `hidden-state` | hidden state | हिडन अवस्था | **हिडन स्टेट** | `proposed → proposed` |
| `time-step` | time step | समय चरण | **टाइम स्टेप** | `proposed → proposed` |
| `sequence` | sequence | अनुक्रम | **सीक्वेंस** | `proposed → proposed` |
| `language-model` | language model | भाषा मॉडल | **लैंग्वेज मॉडल** | `proposed → proposed` |
| `vocabulary` | vocabulary | शब्दावली | **वोकैबुलरी** | `proposed → proposed` |
| `word-embedding` | word embedding | शब्द एंबेडिंग | **वर्ड एंबेडिंग** | `proposed → proposed` |
| `sequence-to-sequence` | sequence-to-sequence | अनुक्रम से अनुक्रम मॉडल | **सीक्वेंस-टू-सीक्वेंस** | `proposed → proposed` |
| `beam-search` | beam search | बीम खोज | **बीम सर्च** | `proposed → proposed` |
| `key` | key | कुंजी | **की** | `proposed → proposed` |
| `value` | value | मान | **वैल्यू** | `proposed → proposed` |
| `masked-language-model` | masked language model | मास्क्ड भाषा मॉडल | **मास्क्ड लैंग्वेज मॉडल** | `proposed → proposed` |
| `bert` | BERT | BERT | **BERT** | `proposed → invariant` |
| `latent-variable` | latent variable | लेटेंट चर | **लेटेंट वेरिएबल** | `proposed → proposed` |
| `latent-space` | latent space | लेटेंट समष्टि | **लेटेंट स्पेस** | `proposed → proposed` |
| `score-function` | score function | स्कोर फलन | **स्कोर फ़ंक्शन** | `proposed → proposed` |
| `markov-chain` | Markov chain | मार्कोव शृंखला | **मार्कोव चेन** | `proposed → proposed` |
| `markov-decision-process` | Markov decision process | मार्कोव निर्णय प्रक्रिया | **मार्कोव डिसीज़न प्रोसेस (MDP)** | `proposed → proposed` |
| `return` | return | प्रतिफल | **रिटर्न** | `proposed → proposed` |
| `value-function` | value function | मान फलन | **वैल्यू फ़ंक्शन** | `proposed → proposed` |
| `action-value-function` | action-value function | क्रिया मान फलन | **ऐक्शन-वैल्यू फ़ंक्शन** | `proposed → proposed` |
| `value-iteration` | value iteration | मान पुनरावृत्ति | **वैल्यू इटरेशन** | `proposed → proposed` |
| `exploration` | exploration | अन्वेषण | **एक्सप्लोरेशन** | `proposed → proposed` |
| `policy-gradient` | policy gradient | नीति ग्रेडिएंट | **पॉलिसी ग्रेडिएंट** | `proposed → proposed` |
| `convex-function` | convex function | उत्तल फलन | **कॉन्वेक्स फ़ंक्शन** | `proposed → proposed` |
| `convex-optimization` | convex optimization | उत्तल इष्टतमीकरण | **कॉन्वेक्स ऑप्टिमाइज़ेशन** | `proposed → proposed` |
| `convexity` | convexity | उत्तलता | **कॉन्वेक्सिटी** | `proposed → proposed` |
| `saddle-point` | saddle point | काठी बिंदु | **सैडल पॉइंट** | `proposed → verified_external` |
| `momentum` | momentum | संवेग | **मोमेंटम** | `proposed → proposed` |
| `adam` | Adam | Adam | **Adam** | `proposed → invariant` |
| `adagrad` | AdaGrad | AdaGrad | **AdaGrad** | `proposed → invariant` |
| `rmsprop` | RMSProp | RMSProp | **RMSProp** | `proposed → invariant` |
| `stationary-point` | stationary point | स्तब्ध बिंदु | **स्टेशनरी पॉइंट** | `proposed → proposed` |
| `gaussian-process` | Gaussian process | गाउसियन प्रक्रिया | **गाउसियन प्रोसेस (GP)** | `proposed → proposed` |
| `covariance-function` | covariance function | सहप्रसरण फलन | **कोवेरिएंस फ़ंक्शन** | `proposed → proposed` |
| `kernel-function` | kernel function | कर्नेल फलन | **कर्नेल फ़ंक्शन** | `proposed → proposed` |
| `posterior-predictive-distribution` | posterior predictive distribution | पश्च पूर्वानुमान वितरण | **पोस्टीरियर प्रेडिक्टिव डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `bayesian-optimization` | Bayesian optimization | बेज़ियन इष्टतमीकरण | **बेज़ियन ऑप्टिमाइज़ेशन** | `proposed → proposed` |
| `grid-search` | grid search | ग्रिड खोज | **ग्रिड सर्च** | `proposed → proposed` |
| `random-search` | random search | यादृच्छिक खोज | **रैंडम सर्च** | `proposed → verified_external` |
| `recommender-system` | recommender system | अनुशंसा प्रणाली | **रेकमेंडर सिस्टम** | `proposed → proposed` |
| `collaborative-filtering` | collaborative filtering | सहयोगी फ़िल्टरिंग | **कोलैबोरेटिव फ़िल्टरिंग** | `proposed → proposed` |
| `matrix-factorization` | matrix factorization | आव्यूह गुणनखंडन | **मैट्रिक्स फ़ैक्टराइज़ेशन** | `proposed → verified_external` |
| `implicit-feedback` | implicit feedback | अप्रत्यक्ष प्रतिक्रिया | **इम्प्लिसिट फ़ीडबैक** | `proposed → proposed` |
| `word2vec` | word2vec | word2vec | **word2vec** | `proposed → invariant` |
| `sentiment-analysis` | sentiment analysis | भाव विश्लेषण | **सेंटीमेंट एनालिसिस** | `proposed → verified_external` |
| `natural-language-inference` | natural language inference | प्राकृतिक भाषा इन्फ़रेंस (NLI) | **नेचुरल लैंग्वेज इन्फ़रेंस (NLI)** | `proposed → proposed` |
| `machine-translation` | machine translation | मशीन अनुवाद | **मशीन ट्रांसलेशन** | `proposed → proposed` |
| `bleu` | BLEU | BLEU | **BLEU** | `proposed → invariant` |
| `state-space` | state space | अवस्था समष्टि | **स्टेट स्पेस** | `verified_external → verified_external` |
| `ordinary-differential-equation` | ordinary differential equation | साधारण अवकल समीकरण | **ऑर्डिनरी डिफ़रेंशियल समीकरण (ODE)** | `proposed → proposed` |
| `stochastic-differential-equation` | stochastic differential equation | स्टोकेस्टिक अवकल समीकरण (SDE) | **स्टोकेस्टिक डिफ़रेंशियल समीकरण (SDE)** | `proposed → proposed` |
| `euler-method` | Euler method | ऑयलर विधि | **ऑयलर मेथड** | `proposed → proposed` |
| `neural-ode` | Neural ODE | Neural ODE | **Neural ODE** | `proposed → invariant` |
| `markov-property` | Markov property | मार्कोव गुण | **मार्कोव प्रॉपर्टी** | `proposed → proposed` |
| `stationary-distribution` | stationary distribution | स्थिर वितरण | **स्टेशनरी डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `principal-component-analysis` | principal component analysis | प्रधान घटक विश्लेषण | **प्रिंसिपल कंपोनेंट एनालिसिस (PCA)** | `proposed → verified_external` |
| `dimensionality-reduction` | dimensionality reduction | विमीयता न्यूनीकरण | **डाइमेंशनलिटी रिडक्शन** | `proposed → verified_external` |
| `principal-component` | principal component | प्रधान घटक | **प्रिंसिपल कंपोनेंट** | `proposed → proposed` |
| `convergence` | convergence | अभिसरण | **कन्वर्जेंस** | `proposed → proposed` |
| `empirical-risk-minimization` | empirical risk minimization | अनुभवजन्य जोखिम न्यूनीकरण | **एम्पिरिकल रिस्क मिनिमाइज़ेशन (ERM)** | `proposed → proposed` |
| `statistical-learning` | statistical learning | सांख्यिकीय लर्निंग | **स्टैटिस्टिकल लर्निंग** | `proposed → proposed` |
| `confidence-interval` | confidence interval | विश्वास अंतराल | **कॉन्फ़िडेंस इंटरवल** | `proposed → proposed` |
| `hypothesis-testing` | hypothesis testing | परिकल्पना परीक्षण | **हाइपोथेसिस टेस्टिंग** | `proposed → proposed` |
| `variance-reduction` | variance reduction | प्रसरण न्यूनीकरण | **वेरिएंस रिडक्शन** | `proposed → proposed` |
| `gpu` | GPU | GPU | **GPU** | `proposed → invariant` |
| `probability-mass-function` | probability mass function | प्रायिकता द्रव्यमान फलन | **प्रोबेबिलिटी मास फ़ंक्शन (PMF)** | `proposed → proposed` |
| `cumulative-distribution-function` | cumulative distribution function | संचयी वितरण फलन | **क्यूमुलेटिव डिस्ट्रिब्यूशन फ़ंक्शन (CDF)** | `proposed → proposed` |
| `conditional-distribution` | conditional distribution | सशर्त वितरण | **कंडीशनल डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `log-likelihood` | log-likelihood | लॉग-संभाविता | **लॉग-लाइकलीहुड** | `proposed → proposed` |
| `negative-log-likelihood` | negative log-likelihood | ऋणात्मक लॉग-संभाविता | **नेगेटिव लॉग-लाइकलीहुड (NLL)** | `proposed → proposed` |
| `maximum-a-posteriori` | maximum a posteriori | अधिकतम पश्च प्रायिकता | **मैक्सिमम अ पोस्टीरियरी (MAP)** | `proposed → proposed` |
| `conjugate-prior` | conjugate prior | संयुग्मी पूर्व वितरण | **कंजुगेट प्रायर** | `proposed → proposed` |
| `beta-distribution` | Beta distribution | बीटा वितरण | **बीटा डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `categorical-distribution` | categorical distribution | श्रेणीबद्ध वितरण | **कैटेगोरिकल डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `exponential-distribution` | exponential distribution | चरघातांकी वितरण | **एक्सपोनेंशियल डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `uniform-distribution` | uniform distribution | एकसमान वितरण | **यूनिफ़ॉर्म डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `sufficient-statistic` | sufficient statistic | पर्याप्त सांख्यिक | **सफ़िशिएंट स्टैटिस्टिक** | `proposed → proposed` |
| `fisher-information` | Fisher information | Fisher सूचना | **Fisher इन्फ़ॉर्मेशन** | `proposed → proposed` |
| `point-estimate` | point estimate | बिंदु आकलन | **पॉइंट एस्टिमेट** | `proposed → proposed` |
| `bias-variance-decomposition` | bias-variance decomposition | बायस-प्रसरण अपघटन | **बायस-वेरिएंस डीकंपोज़िशन** | `proposed → proposed` |
| `sampling-distribution` | sampling distribution | सैंपलिंग वितरण | **सैंपलिंग डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `null-hypothesis` | null hypothesis | शून्य परिकल्पना | **नल हाइपोथेसिस** | `proposed → proposed` |
| `credible-interval` | credible interval | विश्वसनीय अंतराल | **क्रेडिबल इंटरवल** | `proposed → proposed` |
| `posterior-predictive` | posterior predictive | पश्च पूर्वानुमान | **पोस्टीरियर प्रेडिक्टिव** | `proposed → proposed` |
| `latent-variable-model` | latent variable model | लेटेंट चर मॉडल | **लेटेंट वेरिएबल मॉडल** | `proposed → proposed` |
| `mixture-model` | mixture model | मिश्रण मॉडल | **मिक्सचर मॉडल** | `proposed → proposed` |
| `mixture-of-gaussians` | mixture of Gaussians | गाउसियन वितरणों का मिश्रण | **गाउसियन मिक्सचर** | `proposed → proposed` |
| `condition-number` | condition number | कंडीशन संख्या | **कंडीशन नंबर** | `proposed → proposed` |
| `convergence-rate` | convergence rate | अभिसरण दर | **कन्वर्जेंस रेट** | `proposed → proposed` |
| `line-search` | line search | रेखा खोज | **लाइन सर्च** | `proposed → proposed` |
| `newton-s-method` | Newton's method | न्यूटन विधि | **न्यूटन मेथड** | `proposed → proposed` |
| `quasi-newton` | quasi-Newton | अर्ध न्यूटन | **क्वाज़ी-न्यूटन** | `proposed → proposed` |
| `strong-convexity` | strong convexity | प्रबल उत्तलता | **स्ट्रॉन्ग कॉन्वेक्सिटी** | `proposed → proposed` |
| `convex-set` | convex set | उत्तल समुच्चय | **कॉन्वेक्स सेट** | `proposed → proposed` |
| `duality` | duality | द्वैतता | **डुअलिटी** | `proposed → proposed` |
| `coordinate-descent` | coordinate descent | निर्देशांक डिसेंट | **कोऑर्डिनेट डिसेंट** | `proposed → proposed` |
| `learning-rate-decay` | learning rate decay | लर्निंग रेट क्षय | **लर्निंग रेट डिके** | `proposed → proposed` |
| `weight-initialization` | weight initialization | वेट इनिशियलाइज़ेशन | **वेट इनिशियलाइज़ेशन** | `proposed → verified_external` |
| `weight-sharing` | weight sharing | वेट शेयरिंग | **वेट शेयरिंग** | `proposed → verified_external` |
| `forward-pass` | forward pass | फ़ॉरवर्ड पास | **फ़ॉरवर्ड पास** | `proposed → verified_external` |
| `loss-landscape` | loss landscape | लॉस परिदृश्य | **लॉस लैंडस्केप** | `proposed → proposed` |
| `universal-approximation` | universal approximation | सार्वत्रिक सन्निकटन | **यूनिवर्सल एप्रॉक्सिमेशन** | `proposed → proposed` |
| `supervised-learning` | supervised learning | सुपरवाइज़्ड लर्निंग | **सुपरवाइज़्ड लर्निंग** | `proposed → verified_external` |
| `unsupervised-learning` | unsupervised learning | अनसुपरवाइज़्ड लर्निंग | **अनसुपरवाइज़्ड लर्निंग** | `proposed → verified_external` |
| `next-token-prediction` | next-token prediction | अगला टोकन पूर्वानुमान | **नेक्स्ट-टोकन प्रेडिक्शन** | `proposed → proposed` |
| `scaled-dot-product-attention` | scaled dot-product attention | स्केल्ड डॉट गुणनफल अटेंशन | **स्केल्ड डॉट-प्रोडक्ट अटेंशन** | `proposed → proposed` |
| `sequence-length` | sequence length | अनुक्रम लंबाई | **सीक्वेंस लेंथ** | `proposed → proposed` |
| `additive-attention` | additive attention | योगात्मक अटेंशन | **एडिटिव अटेंशन** | `proposed → proposed` |
| `dot-product-attention` | dot-product attention | डॉट गुणनफल अटेंशन | **डॉट-प्रोडक्ट अटेंशन** | `proposed → proposed` |
| `embedding-matrix` | embedding matrix | एंबेडिंग आव्यूह | **एंबेडिंग मैट्रिक्स** | `proposed → proposed` |
| `cosine-similarity` | cosine similarity | कोज्या समानता | **कोसाइन सिमिलैरिटी** | `proposed → proposed` |
| `masked-language-modeling` | masked language modeling | मास्क्ड भाषा मॉडलिंग | **मास्क्ड लैंग्वेज मॉडलिंग (MLM)** | `proposed → proposed` |
| `next-sentence-prediction` | next sentence prediction | अगला वाक्य पूर्वानुमान | **नेक्स्ट-सेंटेंस प्रेडिक्शन (NSP)** | `proposed → proposed` |
| `question-answering` | question answering | प्रश्नोत्तर | **क्वेश्चन आंसरिंग** | `proposed → proposed` |
| `text-classification` | text classification | पाठ वर्गीकरण | **टेक्स्ट क्लासिफ़िकेशन** | `proposed → proposed` |
| `convolutional-layer` | convolutional layer | कन्वोल्यूशनल लेयर | **कन्वोल्यूशनल लेयर** | `proposed → verified_external` |
| `image-recognition` | image recognition | इमेज पहचान | **इमेज रेकग्निशन** | `proposed → proposed` |
| `random-crop` | random crop | यादृच्छिक क्रॉप | **रैंडम क्रॉप** | `proposed → verified_external` |
| `multi-scale` | multi-scale | बहु-पैमाने वाला | **मल्टी-स्केल** | `proposed → proposed` |
| `optimal-policy` | optimal policy | इष्टतम नीति | **ऑप्टिमल पॉलिसी** | `proposed → proposed` |
| `policy-iteration` | policy iteration | नीति पुनरावृत्ति | **पॉलिसी इटरेशन** | `proposed → proposed` |
| `policy-evaluation` | policy evaluation | नीति मूल्यांकन | **पॉलिसी इवैल्यूएशन** | `proposed → proposed` |
| `policy-improvement` | policy improvement | नीति सुधार | **पॉलिसी इम्प्रूवमेंट** | `proposed → proposed` |
| `markov-reward-process` | Markov reward process | मार्कोव पुरस्कार प्रक्रिया | **मार्कोव रिवॉर्ड प्रोसेस** | `proposed → proposed` |
| `bellman-optimality-equation` | Bellman optimality equation | बेलमैन इष्टतमता समीकरण | **बेलमैन ऑप्टिमैलिटी समीकरण** | `proposed → proposed` |
| `policy-gradient-theorem` | policy gradient theorem | नीति ग्रेडिएंट प्रमेय | **पॉलिसी ग्रेडिएंट प्रमेय** | `proposed → proposed` |
| `target-network` | target network | लक्ष्य नेटवर्क | **टार्गेट नेटवर्क** | `proposed → proposed` |
| `diffusion-process` | diffusion process | डिफ़्यूज़न प्रक्रिया | **डिफ़्यूज़न प्रोसेस** | `proposed → proposed` |
| `forward-process` | forward process | फ़ॉरवर्ड प्रक्रिया | **फ़ॉरवर्ड प्रोसेस** | `proposed → proposed` |
| `reverse-process` | reverse process | रिवर्स प्रक्रिया | **रिवर्स प्रोसेस** | `proposed → proposed` |
| `langevin-dynamics` | Langevin dynamics | Langevin गतिकी | **Langevin डायनेमिक्स** | `proposed → proposed` |
| `probability-flow` | probability flow | प्रायिकता फ़्लो | **प्रोबेबिलिटी फ़्लो** | `proposed → proposed` |
| `vector-field` | vector field | सदिश क्षेत्र | **वेक्टर फ़ील्ड** | `proposed → proposed` |
| `euler-maruyama` | Euler-Maruyama | ऑयलर मरुयामा विधि | **ऑयलर-मरुयामा मेथड** | `proposed → proposed` |
| `ito-calculus` | Itô calculus | इतो कलन | **इतो कैलकुलस** | `proposed → proposed` |
| `adjoint-method` | adjoint method | सहयुग्मी विधि | **एडजॉइंट मेथड** | `proposed → proposed` |
| `matrix-exponential` | matrix exponential | आव्यूह चरघातांकी | **मैट्रिक्स एक्सपोनेंशियल** | `proposed → proposed` |
| `fourier-transform` | Fourier transform | फूरिये रूपांतरण | **फूरिये ट्रांसफ़ॉर्म** | `proposed → proposed` |
| `mixture-of-experts` | mixture of experts | विशेषज्ञों का मिश्रण | **मिक्सचर ऑफ़ एक्सपर्ट्स (MoE)** | `proposed → proposed` |
| `behavior-policy` | behavior policy | व्यवहार नीति | **बिहेवियर पॉलिसी** | `proposed → proposed` |
| `target-policy` | target policy | लक्ष्य नीति | **टार्गेट पॉलिसी** | `proposed → proposed` |
| `function-approximation` | function approximation | फलन सन्निकटन | **फ़ंक्शन एप्रॉक्सिमेशन** | `proposed → proposed` |
| `fixed-point` | fixed point | नियत बिंदु | **फ़िक्स्ड पॉइंट** | `proposed → proposed` |
| `value-backup` | value backup | मान बैकअप | **वैल्यू बैकअप** | `proposed → proposed` |
| `greedy-policy` | greedy policy | लालची नीति | **ग्रीडी पॉलिसी** | `proposed → proposed` |
| `exploration-rate` | exploration rate | अन्वेषण दर | **एक्सप्लोरेशन रेट** | `proposed → proposed` |
| `partially-observable` | partially observable | आंशिकतः प्रेक्षणीय | **पार्शियली ऑब्ज़र्वेबल** | `proposed → proposed` |
| `noise-ball` | noise ball | शोर गोला | **नॉइज़ बॉल** | `proposed → proposed` |
| `implicit-bias` | implicit bias | अंतर्निहित बायस | **इम्प्लिसिट बायस** | `proposed → proposed` |
| `sharpness` | sharpness | तीक्ष्णता | **शार्पनेस** | `proposed → proposed` |
| `step-size` | step size | चरण आकार | **स्टेप साइज़** | `proposed → proposed` |
| `cosine-decay` | cosine decay | कोज्या क्षय | **कोसाइन डिके** | `proposed → proposed` |
| `adamw` | AdamW | AdamW | **AdamW** | `proposed → invariant` |
| `natural-gradient` | natural gradient | प्राकृतिक ग्रेडिएंट | **नेचुरल ग्रेडिएंट** | `proposed → proposed` |
| `shampoo` | Shampoo | Shampoo | **Shampoo** | `proposed → invariant` |
| `muon` | Muon | Muon | **Muon** | `proposed → invariant` |
| `heavy-ball-momentum` | heavy-ball momentum | हेवी-बॉल संवेग | **हेवी-बॉल मोमेंटम** | `proposed → proposed` |
| `trust-region-method` | trust-region method | विश्वास क्षेत्र विधि | **ट्रस्ट-रीजन मेथड** | `proposed → proposed` |
| `convex-conjugate` | convex conjugate | उत्तल संयुग्मी | **कॉन्वेक्स कंजुगेट** | `proposed → proposed` |
| `dual-problem` | dual problem | द्वैत समस्या | **डुअल समस्या** | `proposed → proposed` |
| `lasso` | Lasso | Lasso | **Lasso** | `proposed → invariant` |
| `ridge-regression` | ridge regression | रिज प्रतिगमन | **रिज रिग्रेशन** | `proposed → proposed` |
| `gram-matrix` | Gram matrix | ग्राम आव्यूह | **ग्राम मैट्रिक्स** | `proposed → proposed` |
| `column-space` | column space | स्तंभ समष्टि | **कॉलम स्पेस** | `proposed → proposed` |
| `null-space` | null space | शून्य समष्टि | **नल स्पेस** | `proposed → verified_external` |
| `spectral-radius` | spectral radius | वर्णक्रमीय त्रिज्या | **स्पेक्ट्रल रेडियस** | `proposed → proposed` |
| `power-iteration` | power iteration | घात पुनरावृत्ति | **पावर इटरेशन** | `proposed → proposed` |
| `projection` | projection | प्रक्षेपण | **प्रोजेक्शन** | `proposed → proposed` |
| `span` | span | रैखिक विस्तार | **लीनियर स्पैन** | `proposed → proposed` |
| `linear-independence` | linear independence | रैखिक स्वतंत्रता | **लीनियर इंडिपेंडेंस** | `proposed → proposed` |
| `covariance-matrix` | covariance matrix | सहप्रसरण आव्यूह | **कोवेरिएंस मैट्रिक्स** | `proposed → proposed` |
| `truncation-error` | truncation error | छंटाई त्रुटि | **ट्रंकेशन त्रुटि** | `proposed → proposed` |
| `taylor-expansion` | Taylor expansion | टेलर प्रसार | **टेलर एक्सपैंशन** | `proposed → proposed` |
| `gamma-function` | gamma function | गामा फलन | **गामा फ़ंक्शन** | `proposed → proposed` |
| `empirical-distribution` | empirical distribution | अनुभवजन्य वितरण | **एम्पिरिकल डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `variance-preserving` | variance-preserving | प्रसरण-संरक्षी (VP) | **वेरिएंस-प्रिज़र्विंग (VP)** | `proposed → proposed` |
| `variance-exploding` | variance-exploding | प्रसरण-विस्फोटी (VE) | **वेरिएंस-एक्सप्लोडिंग (VE)** | `proposed → proposed` |
| `probability-flow-ode` | probability-flow ODE | प्रायिकता-फ़्लो ODE | **प्रोबेबिलिटी-फ़्लो ODE** | `proposed → proposed` |
| `optimal-transport` | optimal transport | इष्टतम परिवहन | **ऑप्टिमल ट्रांसपोर्ट** | `proposed → proposed` |
| `cycle-consistency` | cycle consistency | चक्र संगति | **साइकल कंसिस्टेंसी** | `proposed → proposed` |
| `position-interpolation` | position interpolation | पोज़िशन अंतर्वेशन | **पोज़िशन इंटरपोलेशन** | `proposed → proposed` |
| `time-to-first-token` | time to first token | पहले टोकन तक का समय | **टाइम टू फ़र्स्ट टोकन (TTFT)** | `proposed → proposed` |
| `arithmetic-intensity` | arithmetic intensity | अंकगणितीय तीव्रता | **अरिथमेटिक इंटेंसिटी** | `proposed → proposed` |
| `mixed-precision` | mixed precision | मिश्रित परिशुद्धता | **मिक्स्ड प्रीसिज़न** | `proposed → proposed` |
| `stochastic-depth` | stochastic depth | स्टोकेस्टिक गहराई | **स्टोकेस्टिक डेप्थ** | `proposed → proposed` |
| `global-average-pooling` | global average pooling | वैश्विक औसत पूलिंग | **ग्लोबल एवरेज पूलिंग** | `proposed → proposed` |
| `exponential-moving-average` | exponential moving average | चरघातांकी गतिमान औसत | **एक्सपोनेंशियल मूविंग एवरेज (EMA)** | `proposed → proposed` |
| `inverted-dropout` | inverted dropout | उलटा ड्रॉपआउट | **इनवर्टेड ड्रॉपआउट** | `proposed → proposed` |
| `gelu` | GELU | GELU | **GELU** | `proposed → invariant` |
| `generalization-gap` | generalization gap | सामान्यीकरण अंतर | **जनरलाइज़ेशन गैप** | `proposed → proposed` |
| `hypothesis-class` | hypothesis class | परिकल्पना वर्ग | **हाइपोथेसिस क्लास** | `proposed → proposed` |
| `uniform-convergence` | uniform convergence | एकसमान अभिसरण | **यूनिफ़ॉर्म कन्वर्जेंस** | `proposed → proposed` |
| `vc-dimension` | VC dimension | VC विमा | **VC डाइमेंशन** | `proposed → proposed` |
| `interpolation-threshold` | interpolation threshold | अंतर्वेशन थ्रेशोल्ड | **इंटरपोलेशन थ्रेशोल्ड** | `proposed → proposed` |
| `selective-state-space-model` | selective state space model | चयनात्मक अवस्था-समष्टि मॉडल | **सेलेक्टिव स्टेट स्पेस मॉडल** | `proposed → proposed` |
| `linear-recurrence` | linear recurrence | रैखिक रिकरेंस | **लीनियर रिकरेंस** | `proposed → proposed` |
| `selective-scan` | selective scan | चयनात्मक स्कैन | **सेलेक्टिव स्कैन** | `proposed → proposed` |
| `recurrent-state` | recurrent state | रिकरेंट अवस्था | **रिकरेंट स्टेट** | `proposed → proposed` |
| `backpropagation-through-time` | backpropagation through time | समय के आर-पार बैकप्रॉपैगेशन (BPTT) | **बैकप्रॉपैगेशन थ्रू टाइम (BPTT)** | `proposed → proposed` |
| `sequence-transduction` | sequence transduction | अनुक्रम रूपांतरण | **सीक्वेंस ट्रांसडक्शन** | `proposed → proposed` |
| `sequence-modeling` | sequence modeling | अनुक्रम मॉडलिंग | **सीक्वेंस मॉडलिंग** | `proposed → proposed` |
| `beam-width` | beam width | बीम चौड़ाई | **बीम विड्थ** | `proposed → proposed` |
| `greedy-decoding` | greedy decoding | लालची डीकोडिंग | **ग्रीडी डीकोडिंग** | `proposed → proposed` |
| `causal-language-model` | causal language model | कॉज़ल भाषा मॉडल | **कॉज़ल लैंग्वेज मॉडल** | `proposed → proposed` |
| `capacity-factor` | capacity factor | क्षमता गुणक | **कैपेसिटी फ़ैक्टर** | `proposed → proposed` |
| `compute-optimal` | compute-optimal | कंप्यूट-इष्टतम | **कंप्यूट-ऑप्टिमल** | `proposed → proposed` |
| `floating-point-precision` | floating-point precision | फ़्लोटिंग-पॉइंट परिशुद्धता | **फ़्लोटिंग-पॉइंट प्रीसिज़न** | `proposed → proposed` |
| `memory-bound` | memory-bound | मेमोरी-सीमित | **मेमोरी-बाउंड** | `proposed → proposed` |
| `compute-bound` | compute-bound | कंप्यूट-सीमित | **कंप्यूट-बाउंड** | `proposed → proposed` |
| `gradient-accumulation` | gradient accumulation | ग्रेडिएंट संचय | **ग्रेडिएंट एक्यूमुलेशन** | `proposed → proposed` |
| `reproducibility` | reproducibility | पुनरुत्पादकता | **रीप्रोड्यूसिबिलिटी** | `proposed → proposed` |
| `random-number-generator` | random number generator | यादृच्छिक संख्या जनरेटर | **रैंडम नंबर जनरेटर** | `proposed → verified_external` |
| `trust-region` | trust region | विश्वास क्षेत्र | **ट्रस्ट रीजन** | `proposed → proposed` |
| `behavior-cloning` | behavior cloning | व्यवहार अनुकरण | **बिहेवियर क्लोनिंग** | `proposed → proposed` |
| `importance-weight` | importance weight | इम्पॉर्टेंस वेट | **इम्पॉर्टेंस वेट** | `proposed → verified_external` |
| `advantage-estimate` | advantage estimate | लाभ आकलन | **एडवांटेज एस्टिमेट** | `proposed → proposed` |
| `monte-carlo-return` | Monte Carlo return | मोंटे कार्लो प्रतिफल | **मोंटे कार्लो रिटर्न** | `proposed → proposed` |
| `exploration-bonus` | exploration bonus | अन्वेषण बोनस | **एक्सप्लोरेशन बोनस** | `proposed → proposed` |
| `random-vector` | random vector | यादृच्छिक सदिश | **रैंडम वेक्टर** | `proposed → verified_external` |
| `multivariate-gaussian` | multivariate Gaussian | बहुचर गाउसियन | **मल्टीवेरिएट गाउसियन** | `proposed → proposed` |
| `positive-semidefinite` | positive semidefinite | धनात्मक अर्धनिश्चित | **पॉज़िटिव सेमी-डेफ़िनिट** | `proposed → verified_external` |
| `positive-definite-matrix` | positive definite matrix | धनात्मक निश्चित आव्यूह | **पॉज़िटिव डेफ़िनिट मैट्रिक्स** | `proposed → verified_external` |
| `symmetric-matrix` | symmetric matrix | सममित आव्यूह | **सिमिट्रिक मैट्रिक्स** | `proposed → verified_external` |
| `diagonal-matrix` | diagonal matrix | विकर्ण आव्यूह | **डायगोनल मैट्रिक्स** | `proposed → verified_external` |
| `orthogonal-matrix` | orthogonal matrix | लांबिक आव्यूह | **ऑर्थोगोनल मैट्रिक्स** | `proposed → verified_external` |
| `unit-vector` | unit vector | इकाई सदिश | **यूनिट वेक्टर** | `proposed → verified_external` |
| `vector-space` | vector space | सदिश समष्टि | **वेक्टर स्पेस** | `verified_external → verified_external` |
| `subspace` | subspace | उपसमष्टि | **सबस्पेस** | `proposed → proposed` |
| `inner-product` | inner product | आंतरिक गुणनफल | **इनर प्रोडक्ट** | `proposed → verified_external` |
| `outer-product` | outer product | बाहरी गुणनफल | **आउटर प्रोडक्ट** | `proposed → proposed` |
| `quadratic-form` | quadratic form | द्विघात रूप | **क्वाड्रैटिक फ़ॉर्म** | `proposed → proposed` |
| `quadratic-function` | quadratic function | द्विघात फलन | **क्वाड्रैटिक फ़ंक्शन** | `proposed → proposed` |
| `linear-system` | linear system | रैखिक प्रणाली | **लीनियर सिस्टम** | `proposed → proposed` |
| `least-squares` | least squares | न्यूनतम वर्ग | **लीस्ट स्क्वेयर्स** | `proposed → proposed` |
| `singular-matrix` | singular matrix | अव्युत्क्रमणीय आव्यूह | **सिंगुलर मैट्रिक्स** | `proposed → proposed` |
| `invertible-matrix` | invertible matrix | व्युत्क्रमणीय आव्यूह | **इनवर्टिबल मैट्रिक्स** | `proposed → proposed` |
| `pseudoinverse` | pseudoinverse | छद्म व्युत्क्रम | **सूडो-इनवर्स** | `proposed → proposed` |
| `orthonormal-basis` | orthonormal basis | प्रसामान्य लांबिक आधार | **ऑर्थोनॉर्मल बेसिस** | `proposed → proposed` |
| `basis-vector` | basis vector | आधार सदिश | **बेसिस वेक्टर** | `proposed → proposed` |
| `eigendecomposition` | eigendecomposition | अभिलक्षणिक अपघटन | **आइगेन-डीकंपोज़िशन** | `proposed → proposed` |
| `singular-value` | singular value | सिंगुलर मान | **सिंगुलर वैल्यू** | `proposed → verified_external` |
| `left-singular-vector` | left singular vector | बायाँ सिंगुलर सदिश | **लेफ़्ट सिंगुलर वेक्टर** | `proposed → proposed` |
| `right-singular-vector` | right singular vector | दायाँ सिंगुलर सदिश | **राइट सिंगुलर वेक्टर** | `proposed → proposed` |
| `low-rank-approximation` | low-rank approximation | निम्न-रैंक सन्निकटन | **लो-रैंक एप्रॉक्सिमेशन** | `proposed → proposed` |
| `orthogonal-projection` | orthogonal projection | लांबिक प्रक्षेपण | **ऑर्थोगोनल प्रोजेक्शन** | `proposed → proposed` |
| `kronecker-product` | Kronecker product | Kronecker गुणनफल | **Kronecker प्रोडक्ट** | `proposed → proposed` |
| `hadamard-product` | Hadamard product | Hadamard गुणनफल | **Hadamard प्रोडक्ट** | `proposed → proposed` |
| `bilinear-form` | bilinear form | द्विरैखिक रूप | **बाइलीनियर फ़ॉर्म** | `proposed → proposed` |
| `affine-transformation` | affine transformation | एफ़ाइन रूपांतरण | **एफ़ाइन ट्रांसफ़ॉर्मेशन** | `proposed → proposed` |
| `hessian-vector-product` | Hessian-vector product | हेसियन-सदिश गुणनफल | **हेसियन-वेक्टर प्रोडक्ट** | `proposed → proposed` |
| `directional-derivative` | directional derivative | दिशात्मक अवकलज | **डायरेक्शनल डेरिवेटिव** | `proposed → proposed` |
| `total-derivative` | total derivative | कुल अवकलज | **टोटल डेरिवेटिव** | `proposed → proposed` |
| `second-derivative` | second derivative | द्वितीय अवकलज | **सेकंड डेरिवेटिव** | `proposed → verified_external` |
| `implicit-differentiation` | implicit differentiation | अंतर्निहित अवकलन | **इम्प्लिसिट डिफ़रेंशिएशन** | `proposed → proposed` |
| `convex-combination` | convex combination | उत्तल संयोजन | **कॉन्वेक्स कॉम्बिनेशन** | `proposed → proposed` |
| `stochastic-process` | stochastic process | स्टोकेस्टिक प्रक्रिया | **स्टोकेस्टिक प्रोसेस** | `proposed → proposed` |
| `posterior-mean` | posterior mean | पश्च माध्य | **पोस्टीरियर माध्य** | `proposed → proposed` |
| `posterior-variance` | posterior variance | पश्च प्रसरण | **पोस्टीरियर वेरिएंस** | `proposed → proposed` |
| `random-sample` | random sample | यादृच्छिक नमूना | **रैंडम सैंपल** | `proposed → verified_external` |
| `sample-variance` | sample variance | नमूना प्रसरण | **सैंपल वेरिएंस** | `proposed → proposed` |
| `estimator-variance` | estimator variance | आकलक प्रसरण | **एस्टिमेटर वेरिएंस** | `proposed → proposed` |
| `unbiased-estimator` | unbiased estimator | बायस-रहित आकलक | **बायस-रहित एस्टिमेटर** | `proposed → proposed` |
| `consistent-estimator` | consistent estimator | संगत आकलक | **कंसिस्टेंट एस्टिमेटर** | `proposed → proposed` |
| `maximum-likelihood-estimator` | maximum likelihood estimator | अधिकतम संभाविता आकलक | **मैक्सिमम लाइकलीहुड एस्टिमेटर** | `proposed → proposed` |
| `test-statistic` | test statistic | परीक्षण सांख्यिक | **टेस्ट स्टैटिस्टिक** | `proposed → proposed` |
| `monte-carlo-estimate` | Monte Carlo estimate | मोंटे कार्लो आकलन | **मोंटे कार्लो एस्टिमेट** | `proposed → proposed` |
| `proposal-distribution` | proposal distribution | प्रस्ताव वितरण | **प्रपोज़ल डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `rejection-sampling` | rejection sampling | अस्वीकृति सैंपलिंग | **रिजेक्शन सैंपलिंग** | `proposed → proposed` |
| `variational-objective` | variational objective | वेरिएशनल उद्देश्य फलन | **वेरिएशनल ऑब्जेक्टिव** | `proposed → proposed` |
| `marginal-likelihood` | marginal likelihood | सीमांत संभाविता | **मार्जिनल लाइकलीहुड** | `proposed → proposed` |
| `conditional-flow-matching` | conditional flow matching | सशर्त फ़्लो मैचिंग | **कंडीशनल फ़्लो मैचिंग** | `proposed → proposed` |
| `adaln-zero` | adaLN-Zero | adaLN-Zero | **adaLN-Zero** | `proposed → invariant` |
| `forward-posterior` | forward posterior | फ़ॉरवर्ड प्रक्रिया का पश्च वितरण | **फ़ॉरवर्ड पोस्टीरियर** | `proposed → proposed` |
| `binary-classification` | binary classification | बाइनरी वर्गीकरण | **बाइनरी क्लासिफ़िकेशन** | `proposed → verified_external` |
| `multiclass-classification` | multiclass classification | मल्टी-क्लास वर्गीकरण | **मल्टी-क्लास क्लासिफ़िकेशन** | `proposed → proposed` |
| `multi-label-classification` | multi-label classification | मल्टी-लेबल वर्गीकरण | **मल्टी-लेबल क्लासिफ़िकेशन** | `proposed → proposed` |
| `softmax-regression` | softmax regression | सॉफ़्टमैक्स प्रतिगमन | **सॉफ़्टमैक्स रिग्रेशन** | `proposed → proposed` |
| `f1-score` | F1 score | F1 स्कोर | **F1 स्कोर** | `proposed → verified_external` |
| `receiver-operating-characteristic` | receiver operating characteristic | ROC वक्र | **ROC कर्व** | `proposed → proposed` |
| `class-label` | class label | क्लास लेबल | **क्लास लेबल** | `proposed → verified_external` |
| `population-risk` | population risk | समष्टि जोखिम | **पॉपुलेशन रिस्क** | `proposed → proposed` |
| `generalization-error` | generalization error | सामान्यीकरण त्रुटि | **जनरलाइज़ेशन त्रुटि** | `proposed → proposed` |
| `learning-curve` | learning curve | लर्निंग वक्र | **लर्निंग कर्व** | `proposed → proposed` |
| `regression-target` | regression target | प्रतिगमन लक्ष्य | **रिग्रेशन टार्गेट** | `proposed → proposed` |
| `feature-vector` | feature vector | फ़ीचर सदिश | **फ़ीचर वेक्टर** | `proposed → proposed` |
| `least-squares-regression` | least-squares regression | न्यूनतम वर्ग प्रतिगमन | **लीस्ट-स्क्वेयर्स रिग्रेशन** | `proposed → proposed` |
| `linear-predictor` | linear predictor | रैखिक पूर्वानुमानक | **लीनियर प्रेडिक्टर** | `proposed → proposed` |
| `noise-variance` | noise variance | शोर प्रसरण | **नॉइज़ वेरिएंस** | `proposed → proposed` |
| `root-mean-squared-error` | root mean squared error | RMSE | **RMSE** | `proposed → invariant` |
| `classification-loss` | classification loss | वर्गीकरण लॉस | **क्लासिफ़िकेशन लॉस** | `proposed → proposed` |
| `regularized-objective` | regularized objective | रेगुलराइज़्ड उद्देश्य | **रेगुलराइज़्ड ऑब्जेक्टिव** | `proposed → proposed` |
| `random-initialization` | random initialization | यादृच्छिक इनिशियलाइज़ेशन | **रैंडम इनिशियलाइज़ेशन** | `proposed → verified_external` |
| `leaky-relu` | leaky ReLU | Leaky ReLU | **Leaky ReLU** | `proposed → invariant` |
| `hyperbolic-tangent` | hyperbolic tangent | अतिपरवलयिक स्पर्शज्या | **हाइपरबोलिक टैंजेंट (tanh)** | `proposed → proposed` |
| `training-dynamics` | training dynamics | प्रशिक्षण गतिकी | **ट्रेनिंग डायनेमिक्स** | `proposed → proposed` |
| `optimizer-state` | optimizer state | ऑप्टिमाइज़र की अवस्था | **ऑप्टिमाइज़र स्टेट** | `proposed → proposed` |
| `full-gradient` | full gradient | पूर्ण ग्रेडिएंट | **फ़ुल ग्रेडिएंट** | `proposed → proposed` |
| `gradient-noise` | gradient noise | ग्रेडिएंट शोर | **ग्रेडिएंट नॉइज़** | `proposed → proposed` |
| `stochastic-approximation` | stochastic approximation | स्टोकेस्टिक सन्निकटन | **स्टोकेस्टिक एप्रॉक्सिमेशन** | `proposed → proposed` |
| `exponential-decay` | exponential decay | चरघातांकी क्षय | **एक्सपोनेंशियल डिके** | `verified_external → verified_external` |
| `decoupled-weight-decay` | decoupled weight decay | डीकपल्ड वेट डिके | **डीकपल्ड वेट डिके** | `proposed → verified_external` |
| `cross-correlation` | cross-correlation | क्रॉस-सहसंबंध | **क्रॉस-कोरिलेशन** | `proposed → verified_external` |
| `local-receptive-field` | local receptive field | लोकल रिसेप्टिव फ़ील्ड | **लोकल रिसेप्टिव फ़ील्ड** | `proposed → verified_external` |
| `spatial-invariance` | spatial invariance | स्पेशियल इनवेरिएंस | **स्पेशियल इनवेरिएंस** | `proposed → verified_external` |
| `zero-padding` | zero padding | शून्य पैडिंग | **ज़ीरो पैडिंग** | `proposed → proposed` |
| `global-pooling` | global pooling | वैश्विक पूलिंग | **ग्लोबल पूलिंग** | `proposed → proposed` |
| `bilinear-interpolation` | bilinear interpolation | द्विरैखिक अंतर्वेशन | **बाइलीनियर इंटरपोलेशन** | `proposed → proposed` |
| `nearest-neighbor-interpolation` | nearest-neighbor interpolation | निकटतम पड़ोसी अंतर्वेशन | **नियरेस्ट-नेबर इंटरपोलेशन** | `proposed → proposed` |
| `synthetic-data` | synthetic data | कृत्रिम डेटा | **सिंथेटिक डेटा** | `proposed → proposed` |
| `training-recipe` | training recipe | प्रशिक्षण की कार्यविधि | **ट्रेनिंग रेसिपी** | `proposed → proposed` |
| `region-of-interest` | region of interest | रुचि का क्षेत्र | **रीजन ऑफ़ इंटरेस्ट (RoI)** | `proposed → proposed` |
| `explicit-feedback` | explicit feedback | स्पष्ट प्रतिक्रिया | **एक्सप्लिसिट फ़ीडबैक** | `proposed → proposed` |
| `user-embedding` | user embedding | उपयोगकर्ता एंबेडिंग | **यूज़र एंबेडिंग** | `proposed → proposed` |
| `click-through-rate` | click-through rate | क्लिक दर | **क्लिक-थ्रू रेट (CTR)** | `proposed → proposed` |
| `click-through-rate-prediction` | click-through rate prediction | क्लिक दर का पूर्वानुमान | **क्लिक-थ्रू रेट प्रेडिक्शन** | `proposed → proposed` |
| `factorization-machine` | factorization machine | गुणनखंडन मशीन | **फ़ैक्टराइज़ेशन मशीन** | `proposed → proposed` |
| `neural-collaborative-filtering` | neural collaborative filtering | न्यूरल सहयोगी फ़िल्टरिंग | **न्यूरल कोलैबोरेटिव फ़िल्टरिंग** | `proposed → proposed` |
| `pairwise-ranking` | pairwise ranking | युग्मवार रैंकिंग | **पेयरवाइज़ रैंकिंग** | `proposed → proposed` |
| `sparsity` | sparsity | विरलता | **स्पार्सिटी** | `proposed → proposed` |
| `out-of-vocabulary` | out-of-vocabulary | शब्दावली से बाहर | **आउट-ऑफ़-वोकैबुलरी (OOV)** | `proposed → proposed` |
| `unknown-token` | unknown token | अज्ञात टोकन | **अननोन टोकन (UNK)** | `proposed → proposed` |
| `beginning-of-sequence-token` | beginning-of-sequence token | अनुक्रम आरंभ टोकन | **सीक्वेंस आरंभ टोकन (BOS)** | `proposed → proposed` |
| `end-of-sequence-token` | end-of-sequence token | अनुक्रम अंत टोकन | **सीक्वेंस अंत टोकन (EOS)** | `proposed → proposed` |
| `embedding-dimension` | embedding dimension | एंबेडिंग विमा | **एंबेडिंग डाइमेंशन** | `proposed → proposed` |
| `global-vectors` | global vectors | GloVe | **GloVe** | `proposed → invariant` |
| `decoder-state` | decoder state | डीकोडर अवस्था | **डीकोडर स्टेट** | `proposed → proposed` |
| `sequence-decoding` | sequence decoding | अनुक्रम डीकोडिंग | **सीक्वेंस डीकोडिंग** | `proposed → proposed` |
| `greedy-search` | greedy search | लालची खोज | **ग्रीडी सर्च** | `proposed → proposed` |
| `brevity-penalty` | brevity penalty | संक्षिप्तता दंड | **ब्रेविटी पेनल्टी** | `proposed → proposed` |
| `sequence-classification` | sequence classification | अनुक्रम वर्गीकरण | **सीक्वेंस क्लासिफ़िकेशन** | `proposed → proposed` |
| `sentiment-classification` | sentiment classification | भाव वर्गीकरण | **सेंटीमेंट क्लासिफ़िकेशन** | `proposed → proposed` |
| `attention-weight` | attention weight | अटेंशन वेट | **अटेंशन वेट** | `proposed → verified_external` |
| `text-generation` | text generation | पाठ जनरेशन | **टेक्स्ट जनरेशन** | `proposed → proposed` |
| `sequence-generation` | sequence generation | अनुक्रम जनरेशन | **सीक्वेंस जनरेशन** | `proposed → proposed` |
| `large-language-model` | large language model | बड़ा भाषा मॉडल (LLM) | **लार्ज लैंग्वेज मॉडल (LLM)** | `verified_external → verified_external` |
| `training-distribution` | training distribution | प्रशिक्षण डेटा का वितरण | **ट्रेनिंग डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `test-distribution` | test distribution | परीक्षण डेटा का वितरण | **टेस्ट डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `data-distribution` | data distribution | डेटा वितरण | **डेटा डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `model-distribution` | model distribution | मॉडल वितरण | **मॉडल डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `conditional-likelihood` | conditional likelihood | सशर्त संभाविता | **कंडीशनल लाइकलीहुड** | `proposed → proposed` |
| `conditional-variance` | conditional variance | सशर्त प्रसरण | **कंडीशनल वेरिएंस** | `proposed → proposed` |
| `total-variance` | total variance | कुल प्रसरण | **टोटल वेरिएंस** | `proposed → proposed` |
| `posterior-probability` | posterior probability | पश्च प्रायिकता | **पोस्टीरियर प्रायिकता** | `proposed → proposed` |
| `prior-probability` | prior probability | पूर्व प्रायिकता | **प्रायर प्रायिकता** | `proposed → proposed` |
| `likelihood-ratio` | likelihood ratio | संभाविता अनुपात | **लाइकलीहुड अनुपात** | `proposed → proposed` |
| `predictive-distribution` | predictive distribution | पूर्वानुमानी वितरण | **प्रेडिक्टिव डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `predictive-uncertainty` | predictive uncertainty | पूर्वानुमानी अनिश्चितता | **प्रेडिक्टिव अनिश्चितता** | `proposed → proposed` |
| `epistemic-uncertainty` | epistemic uncertainty | ज्ञानगत अनिश्चितता | **एपिस्टेमिक अनिश्चितता** | `proposed → proposed` |
| `aleatoric-uncertainty` | aleatoric uncertainty | यादृच्छिक अनिश्चितता | **एलियटोरिक अनिश्चितता** | `proposed → proposed` |
| `uncertainty-quantification` | uncertainty quantification | अनिश्चितता का परिमाणन | **अनसर्टेंटी क्वांटिफ़िकेशन** | `proposed → proposed` |
| `posterior-inference` | posterior inference | पश्च इन्फ़रेंस | **पोस्टीरियर इन्फ़रेंस** | `proposed → proposed` |
| `likelihood-model` | likelihood model | संभाविता मॉडल | **लाइकलीहुड मॉडल** | `proposed → proposed` |
| `boltzmann-distribution` | Boltzmann distribution | Boltzmann वितरण | **Boltzmann डिस्ट्रिब्यूशन** | `proposed → proposed` |
| `energy-function` | energy function | ऊर्जा फलन | **एनर्जी फ़ंक्शन** | `proposed → proposed` |
| `energy-based-model` | energy-based model | ऊर्जा आधारित मॉडल | **एनर्जी-बेस्ड मॉडल (EBM)** | `proposed → proposed` |
| `partition-function` | partition function | विभाजन फलन | **पार्टीशन फ़ंक्शन** | `proposed → proposed` |
| `annealed-langevin-dynamics` | annealed Langevin dynamics | एनील्ड Langevin गतिकी | **एनील्ड Langevin डायनेमिक्स** | `proposed → proposed` |
| `ddpm` | DDPM | DDPM | **DDPM** | `proposed → invariant` |
| `ddim` | DDIM | DDIM | **DDIM** | `proposed → invariant` |
| `variance-schedule` | variance schedule | प्रसरण शेड्यूल | **वेरिएंस शेड्यूल** | `proposed → proposed` |
| `denoising-objective` | denoising objective | डीनॉइज़िंग उद्देश्य | **डीनॉइज़िंग ऑब्जेक्टिव** | `proposed → proposed` |
| `adversarial-training` | adversarial training | ऐडवर्सेरियल प्रशिक्षण | **ऐडवर्सेरियल ट्रेनिंग** | `proposed → proposed` |
| `adversarial-objective` | adversarial objective | ऐडवर्सेरियल उद्देश्य | **ऐडवर्सेरियल ऑब्जेक्टिव** | `proposed → proposed` |
| `wasserstein-gan` | Wasserstein GAN | Wasserstein GAN | **Wasserstein GAN** | `proposed → invariant` |
| `gradient-penalty` | gradient penalty | ग्रेडिएंट दंड | **ग्रेडिएंट पेनल्टी** | `proposed → proposed` |
| `pixel-space` | pixel-space | पिक्सेल समष्टि | **पिक्सेल स्पेस** | `proposed → proposed` |
| `critical-point` | critical point | क्रांतिक बिंदु | **क्रिटिकल पॉइंट** | `proposed → proposed` |
| `strict-convexity` | strict convexity | सख्त उत्तलता | **स्ट्रिक्ट कॉन्वेक्सिटी** | `proposed → proposed` |
| `convex-objective` | convex objective | उत्तल उद्देश्य | **कॉन्वेक्स ऑब्जेक्टिव** | `proposed → proposed` |
| `constrained-optimization` | constrained optimization | व्यवरोधयुक्त इष्टतमीकरण | **कॉन्स्ट्रेंड ऑप्टिमाइज़ेशन** | `proposed → proposed` |
| `dual-variable` | dual variable | द्वैत चर | **डुअल वेरिएबल** | `proposed → proposed` |
| `dual-function` | dual function | द्वैत फलन | **डुअल फ़ंक्शन** | `proposed → proposed` |
| `duality-gap` | duality gap | द्वैतता अंतर | **डुअलिटी गैप** | `proposed → proposed` |
| `strong-duality` | strong duality | प्रबल द्वैतता | **स्ट्रॉन्ग डुअलिटी** | `proposed → proposed` |
| `weak-duality` | weak duality | दुर्बल द्वैतता | **वीक डुअलिटी** | `proposed → proposed` |
| `complementary-slackness` | complementary slackness | पूरक शिथिलता | **कॉम्प्लीमेंटरी स्लैकनेस** | `proposed → proposed` |
| `subgradient-method` | subgradient method | सबग्रेडिएंट विधि | **सबग्रेडिएंट मेथड** | `proposed → proposed` |
| `projection-operator` | projection operator | प्रक्षेपण ऑपरेटर | **प्रोजेक्शन ऑपरेटर** | `proposed → proposed` |
| `projected-gradient-descent` | projected gradient descent | प्रक्षेपित ग्रेडिएंट डिसेंट | **प्रोजेक्टेड ग्रेडिएंट डिसेंट** | `proposed → proposed` |
| `backtracking-line-search` | backtracking line search | बैकट्रैकिंग रेखा खोज | **बैकट्रैकिंग लाइन सर्च** | `proposed → proposed` |
| `conjugate-gradient` | conjugate gradient | संयुग्मी ग्रेडिएंट | **कंजुगेट ग्रेडिएंट** | `proposed → proposed` |
| `curvature` | curvature | वक्रता | **कर्वेचर** | `proposed → proposed` |
| `hessian-eigenvalue` | Hessian eigenvalue | हेसियन अभिलक्षणिक मान | **हेसियन आइगेनवैल्यू** | `proposed → proposed` |
| `exponential-averaging` | exponential averaging | चरघातांकी औसतीकरण | **एक्सपोनेंशियल एवरेजिंग** | `proposed → proposed` |
| `momentum-buffer` | momentum buffer | संवेग बफ़र | **मोमेंटम बफ़र** | `proposed → proposed` |
| `nesterov-momentum` | Nesterov momentum | Nesterov संवेग | **Nesterov मोमेंटम** | `proposed → proposed` |
| `gradient-variance` | gradient variance | ग्रेडिएंट प्रसरण | **ग्रेडिएंट वेरिएंस** | `proposed → proposed` |
| `convergence-guarantee` | convergence guarantee | अभिसरण की गारंटी | **कन्वर्जेंस गारंटी** | `proposed → proposed` |
| `optimization-landscape` | optimization landscape | इष्टतमीकरण परिदृश्य | **ऑप्टिमाइज़ेशन लैंडस्केप** | `proposed → proposed` |
| `implicit-regularization` | implicit regularization | अंतर्निहित रेगुलराइज़ेशन | **इम्प्लिसिट रेगुलराइज़ेशन** | `proposed → proposed` |
| `minibatch-noise` | minibatch noise | मिनी-बैच शोर | **मिनी-बैच नॉइज़** | `proposed → proposed` |
| `learning-dynamics` | learning dynamics | लर्निंग की गतिकी | **लर्निंग डायनेमिक्स** | `proposed → proposed` |
| `optimization-trajectory` | optimization trajectory | इष्टतमीकरण ट्रैजेक्टरी | **ऑप्टिमाइज़ेशन ट्रैजेक्टरी** | `proposed → proposed` |
| `minimizer` | minimizer | न्यूनतमकारी बिंदु | **मिनिमाइज़र** | `proposed → proposed` |
| `maximizer` | maximizer | अधिकतमकारी बिंदु | **मैक्सिमाइज़र** | `proposed → proposed` |
| `nonconvex-optimization` | nonconvex optimization | अनुत्तल इष्टतमीकरण | **नॉन-कॉन्वेक्स ऑप्टिमाइज़ेशन** | `proposed → proposed` |
| `shrinkage` | shrinkage | संकुचन | **श्रिंकेज** | `proposed → proposed` |
| `generalized-linear-model` | generalized linear model | सामान्यीकृत रैखिक मॉडल | **जनरलाइज़्ड लीनियर मॉडल (GLM)** | `proposed → proposed` |
| `exponential-family` | exponential family | चरघातांकी कुल | **एक्सपोनेंशियल फ़ैमिली** | `proposed → proposed` |
| `fisher-information-matrix` | Fisher information matrix | Fisher सूचना आव्यूह | **Fisher इन्फ़ॉर्मेशन मैट्रिक्स** | `proposed → proposed` |
| `posterior-mode` | posterior mode | पश्च वितरण का बहुलक | **पोस्टीरियर मोड** | `proposed → proposed` |
| `bayesian-linear-regression` | Bayesian linear regression | बेज़ियन रैखिक प्रतिगमन | **बेज़ियन लीनियर रिग्रेशन** | `proposed → proposed` |
| `gaussian-prior` | Gaussian prior | गाउसियन पूर्व वितरण | **गाउसियन प्रायर** | `proposed → proposed` |
| `gaussian-likelihood` | Gaussian likelihood | गाउसियन संभाविता | **गाउसियन लाइकलीहुड** | `proposed → proposed` |
| `gaussian-posterior` | Gaussian posterior | गाउसियन पश्च वितरण | **गाउसियन पोस्टीरियर** | `proposed → proposed` |
| `hyperprior` | hyperprior | हाइपरपूर्व वितरण | **हाइपरप्रायर** | `proposed → proposed` |
| `gaussian-process-regression` | Gaussian process regression | गाउसियन प्रक्रिया प्रतिगमन | **गाउसियन प्रोसेस रिग्रेशन** | `proposed → proposed` |
| `gaussian-process-prior` | Gaussian process prior | गाउसियन प्रक्रिया का पूर्व वितरण | **गाउसियन प्रोसेस प्रायर** | `proposed → proposed` |
| `gaussian-process-posterior` | Gaussian process posterior | गाउसियन प्रक्रिया का पश्च वितरण | **गाउसियन प्रोसेस पोस्टीरियर** | `proposed → proposed` |
| `mean-function` | mean function | माध्य फलन | **मीन फ़ंक्शन** | `proposed → proposed` |
| `posterior-predictive-mean` | posterior predictive mean | पश्च पूर्वानुमान माध्य | **पोस्टीरियर प्रेडिक्टिव माध्य** | `proposed → proposed` |
| `predictive-variance` | predictive variance | पूर्वानुमानी प्रसरण | **प्रेडिक्टिव वेरिएंस** | `proposed → proposed` |
| `kernel-matrix` | kernel matrix | कर्नेल आव्यूह | **कर्नेल मैट्रिक्स** | `proposed → proposed` |
| `cholesky-decomposition` | Cholesky decomposition | Cholesky अपघटन | **Cholesky डीकंपोज़िशन** | `proposed → proposed` |
| `cholesky-factor` | Cholesky factor | Cholesky गुणक | **Cholesky फ़ैक्टर** | `proposed → proposed` |
| `log-marginal-likelihood` | log marginal likelihood | लॉग सीमांत संभाविता | **लॉग मार्जिनल लाइकलीहुड** | `proposed → proposed` |
| `hyperparameter-optimization` | hyperparameter optimization | हाइपरपैरामीटर इष्टतमीकरण | **हाइपरपैरामीटर ऑप्टिमाइज़ेशन** | `proposed → proposed` |
| `search-space` | search space | खोज समष्टि | **सर्च स्पेस** | `proposed → proposed` |
| `configuration-space` | configuration space | कॉन्फ़िगरेशन समष्टि | **कॉन्फ़िगरेशन स्पेस** | `proposed → proposed` |
| `validation-metric` | validation metric | वैलिडेशन मापदंड | **वैलिडेशन मेट्रिक** | `proposed → proposed` |
| `acquisition-function` | acquisition function | एक्विज़िशन फलन | **एक्विज़िशन फ़ंक्शन** | `proposed → proposed` |
| `multi-fidelity-optimization` | multi-fidelity optimization | मल्टी-फ़िडेलिटी इष्टतमीकरण | **मल्टी-फ़िडेलिटी ऑप्टिमाइज़ेशन** | `proposed → proposed` |
| `successive-halving` | successive halving | क्रमिक अर्धीकरण | **सक्सेसिव हाविंग** | `proposed → proposed` |
| `hyperband` | Hyperband | Hyperband | **Hyperband** | `proposed → invariant` |
| `rating-matrix` | rating matrix | रेटिंग आव्यूह | **रेटिंग मैट्रिक्स** | `proposed → proposed` |
| `interaction-matrix` | interaction matrix | परस्पर क्रिया आव्यूह | **इंटरैक्शन मैट्रिक्स** | `proposed → proposed` |
| `matrix-completion` | matrix completion | आव्यूह पूर्णन | **मैट्रिक्स कम्प्लीशन** | `proposed → proposed` |
| `low-rank-factorization` | low-rank factorization | निम्न-रैंक गुणनखंडन | **लो-रैंक फ़ैक्टराइज़ेशन** | `proposed → proposed` |
| `pairwise-loss` | pairwise loss | युग्मवार लॉस | **पेयरवाइज़ लॉस** | `proposed → proposed` |
| `pointwise-loss` | pointwise loss | बिंदुवार लॉस | **पॉइंटवाइज़ लॉस** | `proposed → proposed` |
| `negative-feedback` | negative feedback | नकारात्मक प्रतिक्रिया | **नेगेटिव फ़ीडबैक** | `proposed → proposed` |
| `infonce` | InfoNCE | InfoNCE | **InfoNCE** | `proposed → invariant` |
| `importance-sampling` | importance sampling | महत्त्व सैंपलिंग | **इम्पॉर्टेंस सैंपलिंग** | `proposed → proposed` |
| `autocorrelation` | autocorrelation | स्वसहसंबंध | **ऑटोकोरिलेशन** | `proposed → verified_external` |
| `monte-carlo-integration` | Monte Carlo integration | मोंटे कार्लो समाकलन | **मोंटे कार्लो इंटीग्रेशन** | `proposed → proposed` |
| `random-walk` | random walk | यादृच्छिक भ्रमण | **रैंडम वॉक** | `proposed → verified_external` |
| `ito-process` | Itô process | इतो प्रक्रिया | **इतो प्रोसेस** | `proposed → proposed` |
| `ito-integral` | Itô integral | इतो समाकल | **इतो इंटीग्रल** | `proposed → proposed` |
| `local-truncation-error` | local truncation error | स्थानीय छंटाई त्रुटि | **लोकल ट्रंकेशन त्रुटि** | `proposed → proposed` |
| `adaptive-step-size` | adaptive step size | अनुकूली चरण आकार | **एडैप्टिव स्टेप साइज़** | `proposed → proposed` |
| `numerical-solver` | numerical solver | संख्यात्मक सॉल्वर | **न्यूमेरिकल सॉल्वर** | `proposed → proposed` |
| `linear-stability` | linear stability | रैखिक स्थिरता | **लीनियर स्टेबिलिटी** | `proposed → proposed` |
| `continuous-normalizing-flow` | continuous normalizing flow | सतत नॉर्मलाइज़िंग फ़्लो | **कंटीन्यूअस नॉर्मलाइज़िंग फ़्लो** | `proposed → proposed` |
| `jacobian-determinant` | Jacobian determinant | जैकोबियन सारणिक | **जैकोबियन डिटर्मिनेंट** | `proposed → proposed` |
| `qk-circuit` | QK circuit | QK परिपथ | **QK सर्किट** | `proposed → proposed` |
| `ov-circuit` | OV circuit | OV परिपथ | **OV सर्किट** | `proposed → proposed` |
| `rmsnorm` | RMSNorm | RMSNorm | **RMSNorm** | `proposed → invariant` |
| `alibi` | ALiBi | ALiBi | **ALiBi** | `proposed → invariant` |
| `sparse-attention` | sparse attention | विरल अटेंशन | **स्पार्स अटेंशन** | `proposed → proposed` |
| `linear-attention` | linear attention | रैखिक अटेंशन | **लीनियर अटेंशन** | `proposed → proposed` |
| `head-dimension` | head dimension | हेड की विमा | **हेड डाइमेंशन** | `proposed → proposed` |
| `weight-tying` | weight tying | वेट टाइइंग | **वेट टाइइंग** | `proposed → verified_external` |
| `embedding-table` | embedding table | एंबेडिंग तालिका | **एंबेडिंग टेबल** | `proposed → proposed` |
| `output-projection` | output projection | आउटपुट प्रक्षेपण | **आउटपुट प्रोजेक्शन** | `proposed → proposed` |
| `induction-circuit` | induction circuit | इंडक्शन परिपथ | **इंडक्शन सर्किट** | `proposed → proposed` |
| `expert-parallelism` | expert parallelism | विशेषज्ञ पैरेललिज़्म | **एक्सपर्ट पैरेललिज़्म** | `proposed → proposed` |
| `shared-expert` | shared expert | साझा विशेषज्ञ | **शेयर्ड एक्सपर्ट** | `proposed → proposed` |
| `active-parameters` | active parameters | सक्रिय पैरामीटर | **ऐक्टिव पैरामीटर** | `proposed → proposed` |
| `half-precision` | half precision | अर्ध परिशुद्धता | **हाफ़ प्रीसिज़न** | `proposed → proposed` |
| `single-precision` | single precision | एकल परिशुद्धता | **सिंगल प्रीसिज़न** | `proposed → proposed` |
| `double-precision` | double precision | द्विगुण परिशुद्धता | **डबल प्रीसिज़न** | `proposed → proposed` |
| `batching` | batching | बैच बनाना | **बैचिंग** | `proposed → proposed` |
| `perceptual-compression` | perceptual compression | पर्सेप्चुअल संपीड़न | **पर्सेप्चुअल कम्प्रेशन** | `proposed → proposed` |
| `semantic-compression` | semantic compression | सिमेंटिक संपीड़न | **सिमेंटिक कम्प्रेशन** | `proposed → proposed` |
| `consistency-training` | consistency training | कंसिस्टेंसी प्रशिक्षण | **कंसिस्टेंसी ट्रेनिंग** | `proposed → proposed` |
| `prior-term` | prior term | पूर्व-वितरण पद | **प्रायर पद** | `proposed → proposed` |
| `mamba` | Mamba | Mamba | **Mamba** | `proposed → invariant` |
| `advantage` | advantage | लाभ | **एडवांटेज** | `proposed → proposed` |
| `input` | input | — | **इनपुट** | `unresolved → verified_external` |
| `output` | output | — | **आउटपुट** | `unresolved → verified_external` |
| `parameter` | parameter | — | **पैरामीटर** | `unresolved → verified_external` |
| `window` | window | — | **विंडो** | `unresolved → verified_external` |
| `patch` | patch | — | **पैच** | `unresolved → verified_external` |
| `edge` | edge | — | **एज** | `unresolved → verified_external` |
| `stack` | stack | — | **स्टैक** | `unresolved → verified_external` |
| `framework` | framework | — | **फ़्रेमवर्क** | `unresolved → verified_external` |
| `program-code` | code | — | **कोड** | `unresolved → verified_external` |
| `dense-layer` | dense layer | — | **डेंस लेयर** | `unresolved → verified_external` |
| `vertical` | vertical | — | **वर्टिकल** | `unresolved → verified_external` |
| `jupyter-notebook` | notebook | — | **जुपिटर नोटबुक** | `unresolved → verified_external` |
| `element` | entry | — | **अवयव** | `unresolved → verified_external` |
| `edge-map` | edge map | — | **एज मैप** | `unresolved → verified_external` |
| `flatten` | flatten | — | **फ़्लैटन** | `unresolved → verified_external` |
| `banded-matrix` | banded matrix | — | **बैंडेड मैट्रिक्स** | `unresolved → verified_external` |
| `built-in` | built-in | — | **बिल्ट-इन** | `unresolved → verified_external` |
| `deep-learning` | deep learning | — | **डीप लर्निंग** | `unresolved → verified_external` |
| `machine-learning` | machine learning | — | **मशीन लर्निंग** | `unresolved → verified_external` |
| `array` | array | — | **एरे** | `unresolved → verified_external` |
| `optimizer` | optimizer | — | **ऑप्टिमाइज़र** | `unresolved → verified_external` |
| `post-training` | post-training | — | **पोस्ट-ट्रेनिंग** | `unresolved → verified_external` |
| `standard-normal-distribution` | standard normal distribution | — | **स्टैंडर्ड नॉर्मल डिस्ट्रिब्यूशन** | `unresolved → verified_external` |
