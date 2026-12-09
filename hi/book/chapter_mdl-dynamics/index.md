<!--en:25a68c1e-->
# गतिकी: डिफ़रेंशियल समीकरण और जनरेटिव फ़्लो

<!--en:5b5ca6dc-->
रेज़िडुअल नेटवर्क हर लेयर पर अपने इनपुट में एक छोटा अपडेट जोड़ता है, ग्रेडिएंट डिसेंट वेटों को कदम-दर-कदम ढलान पर नीचे खिसकाता है, और डिफ़्यूज़न मॉडल सीखे गए वेक्टर फ़ील्ड के अनुदिश शोर को इमेज में बदल देता है। ये तीनों डिफ़रेंशियल समीकरणों—यानी अवस्था कितनी तेज़ी से बदलती है यह बताने वाले नियमों—का डिस्क्रीटाइज़ेशन करते हैं। तुरंत दो व्यावहारिक प्रश्न उठते हैं: कोई सैंपलर कितने कम चरणों में काम चला सकता है, और हम केवल उदाहरण इमेजों से वेग या स्कोर की दिशा को कैसे सीख सकते हैं?

<!--en:557aa4ba-->
प्रशिक्षण इमेजों में धीरे-धीरे शोर जोड़ने से उल्टे सिरे से दूसरे प्रश्न का उत्तर मिल जाता है। यद्यपि प्रत्येक शोरयुक्त कण अनिश्चित रूप से भटकता है, फिर भी पूरे बादल का घनत्व नियतात्मक रूप से विकसित होता है, और उस विकास को उलटने से गाउसियन शोर वापस डेटा में बदल जाता है। पिछले अध्याय इस तंत्र से पहले ही रुक जाते हैं: बैकप्रॉपैगेशन ODE हल के बजाय एक स्थिर कंप्यूटेशनल ग्राफ़ का डिफ़रेंशिएशन करता है, स्थैतिक प्रायिकता गतिशील घनत्वों का पीछा नहीं करती, और $\sqrt{\Delta t}$ कोटि की ब्राउनी वृद्धियाँ साधारण शृंखला नियम को तोड़ देती हैं।

<!--en:67dc6f1b-->
यह अध्याय तीन चरणों में खुलता है। पहला, नियतात्मक ODE एकल अवस्थाओं को सटीक और संख्यात्मक रूप से आगे बढ़ाते हैं: सबसे तेज़ी से क्षय होने वाला मोड ग्रेडिएंट डिसेंट और प्रत्येक एक्सप्लिसिट रुंगे-कुट्टा सॉल्वर के स्टेप साइज़ को सीमित कर देता है (:numref:`sec_mdl-euler-runge-kutta`), जबकि सीधे ट्रांसपोर्ट पथ अल्प-चरणीय जनरेशन को संभव बनाते हैं (:numref:`sec_mdl-rectified-flow`)। इसी क्रम में चालित रैखिक ODE स्टेट स्पेस मॉडलों की पुनरावृत्ति देते हैं (:numref:`subsec_mdl-ode-driven-linear`, :numref:`sec_ssm`), और डीप रेज़िडुअल नेटवर्क (:numref:`sec_resnet`) आगे बढ़कर Neural ODE तथा कंटीन्यूअस नॉर्मलाइज़िंग फ़्लो तक जाते हैं (:numref:`sec_mdl-neural-odes-cnf`)। दूसरा, स्टोकेस्टिक कैलकुलस शृंखला नियम की मरम्मत करता है (:numref:`sec_mdl-sdes`) और फ़ोकर-प्लांक समीकरण से बादल घनत्वों पर नज़र रखता है, तथा दिखाता है कि समय-उत्क्रमण के लिए केवल *स्कोर* $\nabla \log p_t$ की आवश्यकता होती है (:numref:`sec_mdl-fokker-planck-probability-flow`)। तीसरा, शोरयुक्त या अंतर्वेशित युग्मों पर लीस्ट-स्क्वेयर्स रिग्रेशन बिना ग्राउंड ट्रुथ क्षेत्र लेबलों के सीधे स्कोर या सीमांत वेग को सीख लेता है (:numref:`sec_mdl-score-matching-diffusion-flow`, :numref:`sec_mdl-flow-matching-transport`)।

<!--en:518ab661-->
सीधे :numref:`chap_diffusion` की ओर जाने वाले पाठक पहली बार पढ़ते समय सतत एडजॉइंट मेथड (:numref:`sec_mdl-adjoint-method`) और ऑप्टिमल ट्रांसपोर्ट (:numref:`sec_mdl-ot-connection`) को छोड़ सकते हैं। यहाँ के अधिकांश प्रयोग बंद-रूप वेक्टर फ़ील्डों पर सैंपलर परखते हैं ताकि डिस्क्रीटाइज़ेशन त्रुटियों को साफ़ तौर पर अलग किया जा सके। हम माप सिद्धांत (measure theory) के बिना आइगेन-डीकंपोज़िशन (:numref:`sec_mdl-eigendecompositions`), जैकोबियन (:numref:`subsec_mdl-jacobian`) और गाउसियन कंडीशनिंग की पूर्व-जानकारी मानकर चलते हैं।

<!--en:5f1d3268-->
## संकेतन {.unnumbered}

<!--en:a2267486-->
:numref:`tab_mdl-dyn-notation` उन प्रतीकों की सूची देता है जो एक अनुभाग से अगले अनुभाग में बार-बार आते हैं। प्रत्येक अनुभाग अपने लिए ज़रूरी प्रतीकों को दोबारा लिखता है और केवल एक बार प्रयुक्त अक्षरों को वहीं परिभाषित करता है। जहाँ तालिका के किसी अक्षर के दो अर्थ हैं, वहाँ उसकी पंक्ति बताती है कि कौन-सा अर्थ कहाँ लागू होता है।

<!--en:78248bb3-->
:गतिकी अध्याय के लिए संकेतन।

<!--en:969fc472-->
| प्रतीक | अर्थ | प्रथम उपयोग |

<!--en:812595bb-->
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | अवस्था, उसका समय डेरिवेटिव | :numref:`sec_mdl-odes-solvers` |

<!--en:b5c29849-->
| $\mathbf x_0$ | $t=0$ पर अवस्था: ट्रैजेक्टरी का प्रारंभ; शोर प्रक्रिया के लिए डेटा बिंदु | :numref:`sec_mdl-odes-solvers` |

<!--en:ad7aa4f0-->
| $\mathbf f(\mathbf x,t)$ | ODE का वेक्टर फ़ील्ड; SDE का बहाव | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-sdes` |

<!--en:ffce713d-->
| $\Phi_t$; $\Phi_{s\to t}$ | फ़्लो मैप, $\Phi_t(\mathbf x_0)=\mathbf x(t)$; समय $s$ की अवस्था से समय $t$ की अवस्था तक का मैप | :numref:`sec_mdl-odes-solvers` |

<!--en:5ba1410a-->
| $L$ | $\mathbf f$ का लिपशित्ज़ नियतांक | :numref:`sec_mdl-odes-solvers` |

<!--en:eaf73320-->
| $T$ | अंतिम समय (क्षितिज) | :numref:`sec_mdl-odes-solvers` |

<!--en:1d00be30-->
| $\mathbf A$; $\lambda_j=a_j+\mathrm i\,b_j$; $\mathbf V$, $\boldsymbol\Lambda$ | रैखिक क्षेत्र $\dot{\mathbf x}=\mathbf A\mathbf x$ का मैट्रिक्स; उसकी आइगेनवैल्यू; आइगेनवेक्टरों का मैट्रिक्स, आइगेनवैल्यू का डायगोनल मैट्रिक्स | :numref:`sec_mdl-odes-solvers` |

<!--en:4fe1fce3-->
| $\lambda$ | $\mathbf A$ या किसी जैकोबियन की आइगेनवैल्यू; रिवर्स-टाइम सैंपलर के लिए उनसे डाले गए शोर आयाम का गुणज $\lambda g$ | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:6d5a6d1a-->
| $\mathbf K$ | घूर्णन $\dot{\mathbf x}=\mathbf K\mathbf x$ का मैट्रिक्स $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ | :numref:`sec_mdl-odes-solvers` |

<!--en:0435ba08-->
| $\mathbf J$ | $\mathbf f$ का जैकोबियन | :numref:`sec_mdl-odes-solvers` |

<!--en:010cff50-->
| $\mathbf x^\star$ | किसी क्षेत्र का फ़िक्स्ड पॉइंट, $\mathbf f(\mathbf x^\star)=\mathbf 0$; ग्रेडिएंट फ़्लो के लिए लॉस का क्रिटिकल पॉइंट | :numref:`sec_mdl-odes-solvers` |

<!--en:f0264de4-->
| $\mathbf u(t)$, $\mathbf B$ | $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ में इनपुट और उसका मैट्रिक्स | :numref:`sec_mdl-odes-solvers` |

<!--en:39bf118f-->
| $h$, $t_n=nh$, $\mathbf x_n$ | स्टेप साइज़ (:numref:`sec_mdl-sdes` और :numref:`sec_mdl-fokker-planck-probability-flow` में $\Delta t$ लिखा गया), समय ग्रिड, $t_n$ पर अवस्था (सटीक, या सॉल्वर का पुनरावृत्त मान) | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:1ec22aa7-->
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | $h$ पर इनपुट स्थिर रखकर सटीक चरण, $\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | :numref:`sec_mdl-odes-solvers` |

<!--en:13ffa0e2-->
| $R(z)$, $z=h\lambda$ | किसी सॉल्वर का स्थिरता फ़ंक्शन | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:faee3d21-->
| $\varepsilon_n$ | वैश्विक त्रुटि $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:abda2338-->
| $\mathcal L$, $\eta$, $\mathbf H$ | लॉस, लर्निंग रेट, हेसियन | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:303f859c-->
| $N$ | अंतिम समय तक चरणों की संख्या: $Nh=T$ के साथ सॉल्वर चरण $n=1,\ldots,N$ (पहले दो अनुभाग इस संख्या के लिए $n$ भी लिखते हैं); :numref:`sec_mdl-score-matching-diffusion-flow` में DDPM के शोर स्तर $t=1,\ldots,N$ भी | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:cd91af6e-->
| $\boldsymbol\theta$ | नेटवर्क पैरामीटर | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:80068c08-->
| $\mathbf a(t)$ | एडजॉइंट अवस्था | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:7240586f-->
| $p_t$ | समय $t$ पर अवस्था का घनत्व | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:4bc87d8f-->
| $\boldsymbol\epsilon$ | :numref:`sec_mdl-neural-odes-cnf` में ट्रेस एस्टिमेटर का रैंडम प्रोब; :numref:`sec_mdl-sdes` से आगे मानक गाउसियन शोर, जैसे $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$ में, जिसे :numref:`sec_mdl-flow-matching-transport` शोर अंत-बिंदु $\mathbf x_1$ भी लिखता है | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |

<!--en:5d65b758-->
| $\mathbf X_t$ (एक डाइमेंशन में $X_t$) | समय $t$ पर स्टोकेस्टिक प्रोसेस की अवस्था, एक रैंडम वेरिएबल; $\mathbf x$ उसका एक मान है | :numref:`sec_mdl-sdes` |

<!--en:67e1a8a6-->
| $\mathbf W_t$ | ब्राउनी गति | :numref:`sec_mdl-sdes` |

<!--en:38783c60-->
| $g$, $g(t)$; $\mathbf G$ | किसी SDE का शोर आयाम (उसका डिफ़्यूज़न गुणांक), अचर या समय के साथ परिवर्ती; शोर मैट्रिक्स | :numref:`sec_mdl-sdes` |

<!--en:7745aba9-->
| $\theta$ | OU प्रोसेस $dX=-\theta X\,dt+g\,dW$ की दर; :numref:`sec_mdl-neural-odes-cnf` के स्केलर उदाहरण में $\dot x=\theta x$ का पैरामीटर | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |

<!--en:b708859e-->
| $\alpha_t$, $\sigma_t$ | $\mathbf X_0$ दिए होने पर $\mathbf X_t$ का माध्य गुणक और मानक विचलन; $\sigma_t$ शोर स्तर है | :numref:`sec_mdl-sdes` |

<!--en:9116a1ed-->
| $\phi$ | अवस्था का एक स्मूद फ़ंक्शन: इतो लेम्मा का फ़ंक्शन और फ़ोकर-प्लांक समीकरण के पीछे का परीक्षण फ़ंक्शन (अन्यत्र एक कोण) | :numref:`sec_mdl-sdes` |

<!--en:fcaf06cd-->
| $\psi$ | वेक्टर-कैलकुलस की प्रारंभिक सामग्री में एक स्मूद स्केलर क्षेत्र | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d47a0041-->
| $\mathbf s_t=\nabla\log p_t$; $\mathbf s_{\boldsymbol\theta}$ | स्कोर; सीखा गया स्कोर | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0d1ec1c3-->
| $\mathbf u_t$; $\mathbf u_{\boldsymbol\theta}$ | $p_t$ को ट्रांसपोर्ट करने वाला वेग (प्रोबेबिलिटी-फ़्लो वेग), इनपुट $\mathbf u(t)$ से असंबंधित; सीखा गया वेग | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-flow-matching-transport` |

<!--en:89139d0b-->
| $\mathbf j$ | प्रायिकता धारा | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:fff21276-->
| $\bar t=T-t$ | उत्क्रमित घड़ी | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:2518d8d3-->
| $w_k$, $r_k(\mathbf x)$, $v_k$ | मिश्रण वेट, उत्तरदायित्व, घटक वेरिएंस | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d7526930-->
| $\beta(t)$; $\beta_t$, $\bar\alpha_t$ | वेरिएंस-प्रिज़र्विंग SDE की दर; DDPM का शोर शेड्यूल, लगभग $\beta(t)$ गुणा चरण (:numref:`sec_mdl-sdes` में $\beta_k$ लिखा गया), और उसका संचयी गुणनफल $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$, जो हमारा $\alpha_t^2$ है | :numref:`sec_mdl-sdes`; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:c6687a99-->
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | DDIM निर्देशांक: पुनः स्केल किया गया बिंदु $\mathbf x_t/\sqrt{\bar\alpha_t}$ और उसका शोर-संकेत अनुपात $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0175a508-->
| $w(t)$; $\gamma$ | लॉस में शोर स्तर $t$ का वेट; गाइडेंस स्केल | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:32b140c1-->
| $\pi$ | युग्मन: डेटा और शोर के युग्मों का संयुक्त नियम | :numref:`sec_mdl-flow-matching-transport` |

<!--en:cc94fe75-->
| $\mathrm i$, $\mathbf I$ | काल्पनिक इकाई (सीधी), आइडेंटिटी मैट्रिक्स | सर्वत्र |

<!--en:109c4cb5-->
गतिकी: डिफ़रेंशियल समीकरण, स्टोकेस्टिक फ़्लो और ट्रांसपोर्ट<br>**ODE व सॉल्वर · Neural ODE · इतो SDE · फ़ोकर-प्लांक PDE · स्कोर मैचिंग · फ़्लो मैचिंग**

<!--en:525812b2-->
::: {.slide title="डीप लर्निंग को सतत-समय गतिकी की ज़रूरत क्यों है"}

<!--en:e02fdbdc-->
[प्रेरणा]{.kicker}

<!--en:739b4546-->
- **ऑयलर चरणों के रूप में आर्किटेक्चर और ऑप्टिमाइज़र:** एक ResNet ब्लॉक $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}(\mathbf{x}_l)$ ($h=1$) और ग्रेडिएंट डिसेंट $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla\mathcal{L}$ ($h=\eta$) किसी ODE के फ़ॉरवर्ड-ऑयलर चरण हैं, जो $\eta < 2/\lambda_{\max}(\mathbf{H})$ पर सीमित होते हैं।

<!--en:d38a9c2d-->
- **शोर को उलटकर जनरेटिव सैंपलिंग:** ब्राउनी झटके ($\sim \sqrt{dt}$) जोड़ने से फ़ोकर-प्लांक PDE के माध्यम से $p_t(\mathbf{x})$ नियतात्मक रूप से स्मूद होता है, जिसे $\mathcal{N}(\mathbf{0}, \mathbf{I})$ से वापस $p_{\text{data}}$ तक उलटा जा सकता है।

<!--en:52e627fa-->
::: {.slide title="अध्याय §{num:chap_mdl-dynamics} की त्रि-चरणीय गणितीय रूपरेखा"}

<!--en:c8dfc67f-->
[अध्याय की संरचना]{.kicker}

<!--en:6cc56c3f-->
- **चरण 1: नियतात्मक ODE और फ़्लो (§§{sec_mdl-odes-solvers}–§{num:sec_mdl-neural-odes-cnf}):** पिकार्ड-लिंडेलोफ़ अद्वितीयता, मैट्रिक्स एक्सपोनेंशियल $e^{\mathbf{A}t}$, रुंगे-कुट्टा स्थिरता $R(h\lambda)$, सतत एडजॉइंट ODE, और लिउविल का ट्रेस नियम $\frac{d}{dt}\log p_t = -\operatorname{tr}\mathbf{J}$।

<!--en:fd6d1ff6-->
- **चरण 2: स्टोकेस्टिक कैलकुलस और घनत्व फ़्लो (§§{sec_mdl-sdes}–§{num:sec_mdl-fokker-planck-probability-flow}):** द्विघात विचरण $(dW)^2 = dt$, इतो लेम्मा, OU गाउसियन कर्नेल, फ़ोकर-प्लांक PDE, एंडरसन का रिवर्स SDE, और प्रोबेबिलिटी-फ़्लो ODE।

<!--en:6aa66c40-->
- **चरण 3: जनरेटिव क्षेत्रों को सीखना (§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}):** विन्सेंट की डीनॉइज़िंग स्कोर मैचिंग, ट्वीडी का सूत्र, DDPM/DDIM, कंडीशनल फ़्लो मैचिंग, और रीफ़्लो।

<!--en:23ef19e0-->
::: {.slide title="अध्याय को आधार देने वाले ठोस बेंचमार्क"}

<!--en:05adf916-->
[शैक्षणिक सूत्र]{.kicker}

<!--en:eee4fa07-->
- **रैखिक और स्टिफ़ ODE:** समतलीय सर्पिल सिंक ($\lambda = -0.5 \pm \mathrm{i}$) और स्टिफ़ द्वि-मोड क्षय ($\mathrm{diag}(-50, -1)$) द्वारा $e^{\mathbf{A}t}$, RK4 कोटि, एडजॉइंट और एक्सप्लिसिट स्टेप सीमाओं का परीक्षण।

<!--en:0f0792e5-->
- **स्टोकेस्टिक और बहुमोडल बेंचमार्क:** ऑर्नस्टीन-उलेनबेक SDE ($dX = -\theta X\,dt + g\,dW$) और द्विमोडल गाउसियन मिश्रण द्वारा सटीक संक्रमण कर्नेलों, स्कोरों, रिवर्स SDE और DDIM स्ट्राइडों का परीक्षण।

<!--en:83aba0c8-->
- **2D ट्रांसपोर्ट बेंचमार्क:** $\mathcal{N}(\mathbf{0}, \mathbf{I})$ के साथ युग्मित टू-मून्स द्वारा प्रतिच्छेदी रेखाखंडों, CFM तल $C$ और रीफ़्लो सीधीकरण का परीक्षण।

<!--en:3cbdd1b1-->
::: {.slide title="एकीकृत समीकरण: कण, घनत्व और उत्क्रमण"}

<!--en:39418420-->
[मूल शब्दकोश]{.kicker}

<!--en:9e3e68f4-->
- **फ़ॉरवर्ड और रिवर्स SDE:** $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ का उत्क्रमण $d\mathbf{X} = [\mathbf{f} - g^2\nabla\log p_t]\,dt + g\,d\bar{\mathbf{W}}$ द्वारा होता है।

<!--en:30d78ab6-->
- **नियतात्मक प्रोबेबिलिटी-फ़्लो ODE:** $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\nabla\log p_t(\mathbf{x})$ सभी सीमांत $p_t(\mathbf{x})$ साझा करता है।

<!--en:ea5f1305-->
- **मुख्य सर्वसमिका:** $\tfrac12 g^2\Delta p_t = \nabla\cdot(p_t \cdot \tfrac12 g^2\nabla\log p_t)$ लिखने से लाप्लासियन डिफ़्यूज़न स्कोर क्षेत्र के अनुदिश नियतात्मक ट्रांसपोर्ट में बदल जाता है।

<!--en:09587a8c-->
::: {.slide title="अध्याय §{num:chap_mdl-dynamics} के पूर्व-आधार और पठन-पथ"}

<!--en:123f19cf-->
[अध्ययन मार्गदर्शिका]{.kicker}

<!--en:dcabe51c-->
- **गणितीय पूर्व-आधार:** आइगेन-डीकंपोज़िशन और स्पेक्ट्रल नॉर्म (§{chap_mdl-linear-algebra}), बहुचर जैकोबियन, डाइवर्जेंस और खंडशः समाकलन (§{chap_mdl-calculus}), तथा गाउसियन सशर्त प्रत्याशाएँ (§{chap_mdl-probability-statistics})। माप सिद्धांत आवश्यक नहीं है।

<!--en:f4de0fea-->
- **ऑप्टिमाइज़ेशन और SSM पथ (§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}):** स्टेट स्पेस मॉडलों (Mamba/S4) के लिए सटीक ज़ीरो-ऑर्डर होल्ड डिस्क्रीटाइज़ेशन, मोमेंटम में गैर-नॉर्मल क्षणिक वृद्धि, और ग्रेडिएंट डिसेंट में संख्यात्मक स्टिफ़नेस को कवर करता है।

<!--en:07b6eb34-->
- **डिफ़्यूज़न और फ़्लो मॉडलों तक त्वरित पथ:** फ़्लो और रुंगे-कुट्टा सॉल्वरों के लिए **§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}**, इतो लेम्मा और ऑर्नस्टीन-उलेनबेक कर्नेल के लिए **§{sec_mdl-sdes}**, रिवर्स-टाइम SDE और प्रोबेबिलिटी-फ़्लो ODE के लिए **§{sec_mdl-fokker-planck-probability-flow}**, तथा स्कोर और फ़्लो मैचिंग के लिए **§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}** पढ़ें।

<!--en:6fc2ec71-->
- **वैकल्पिक गहन अध्ययन:** इमेज जनरेशन की ओर पहली बार पढ़ते समय सतत एडजॉइंट मेथड (**§{sec_mdl-neural-odes-cnf}**) और Wasserstein ऑप्टिमल ट्रांसपोर्ट सिद्धांत (**§{sec_mdl-flow-matching-transport}**) को छोड़ा जा सकता है।
