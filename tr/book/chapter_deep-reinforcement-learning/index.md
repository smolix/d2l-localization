<!--en:ff4a4c24-->
# Derin Pekiştirmeli Öğrenme

<!--en:b4a2a305-->
:numref:`chap_reinforcement_learning` içindeki son etmen birkaç yüz bin adımın ardından bir sarkacı yukarı savurmuştu. Bir benzetici bunu ucuz kılar. Gerçek bir robot kolu ise daha önce aşınıp yıpranır ve kendi yanıtları üzerinde eğitilen bir dil modeli her yanıt yığınını tek bir güncellemeden sonra çöpe atamaz. O etmen her epizodun bitmesini bekledi, her yığını bir kez kullandı ve bir güncellemenin politikasını ne kadar uzağa taşıdığını hiçbir zaman sınırlamadı. Tek bir örnek ne kadar şey öğretebilir ve ondan daha fazlasını öğretmesini istediğimizde neler ters gider?

<!--en:d7be8a07-->
Her biri kendine özgü bir hata taşıyan dört fikir buna yanıt verir. Bir etmen, bir epizodun geri kalanını beklemek yerine onun öğrenilmiş bir tahminine güvenebilir :cite:`Samuel.1959,Sutton.1988`; tahmin henüz gençken yanlıdır. Daha eski bir politikanın verilerini yeniden ağırlıklandırarak veya tekrarlayarak yeniden kullanabilir :cite:`Lin.1992`; veriler eskir ve hedefler hareket eder. Her güncellemeyi politikanın davranışındaki değişimle sınırlayabilir :cite:`Kakade.Langford.2002,Schulman.Wolski.Dhariwal.ea.2017`; sınır adımların nereye varacağını değil yalnızca her bir adımı kısıtlar. Ortamın bir modelini öğrenip onun içinde planlama yapabilir :cite:`Sutton.1990`; bu durumda modelin hatalarını miras alır ve her adımda hesaplama harcar. Öğrenilmiş bir hedef, durumlar arasında paylaşılan bir ağ ve başka bir politikanın verileri bir araya geldiğinde, bir tablonun hiçbir zaman yapmayacağı biçimde değerlerin ıraksamasına yol açabilir. Denetleyiciler, oyun oynayan etmenler ve eğitim sonrası uygulanmış dil modelleri bu fikirlerden inşa edilir.

<!--en:6a9175ed-->
Bu bölüm söz konusu fikirleri üç aşamada geliştirir. Önce politika içi ve düzenlileştirilmiş politika optimizasyonuyla başlıyoruz: :numref:`sec_actorcritic` tam epizot beklemeyi özyüklemeli bir eleştirmen ve çok adımlı avantajlarla değiştirir, :numref:`sec_ppo` olasılık oranı kırpma yoluyla her açılımı koruma altındaki birkaç güncelleme boyunca yeniden kullanır ve :numref:`sec_regularized` ödülün kendisi karşılaştırmalardan uyumlandırıldığında politikayı bir referans dağılıma çıpalar. Ardından politika dışı tekrar ve planlamaya geçiyoruz: :numref:`sec_dqn` dondurulmuş hedef kopyası ve Çift DQN ile tekrarlanan geçişler üzerinde sinirsel Q-öğrenmesini kararlı kılar, :numref:`sec_sac` sarkacı birkaç bin adımda yukarı savurmak için ikiz eleştirmenleri maksimum entropili sürekli bir aktörle eşleştirir ve :numref:`sec_model_based` birkaç yüz adımdan fiziği öğrenip modelin içinde planlama yapar. Son olarak çevrim içi keşfin veya geçiş belirsizliğinin bulunmadığı ortamları inceliyoruz: :numref:`sec_offline` sabit bir kayıttan ihtiyatlı biçimde öğrenir ve :numref:`sec_rl_sequences` ise bu bölümün araçlarını belirteç düzeyinde dil modeli eğitim sonrasına özelleştirir.

<!--en:0a3d8bbd-->
CartPole ayrık eylemli yöntemleri ortak bir ortam adımı ekseninde taşırken, Pendulum yumuşak aktör-eleştirmeni ve öğrenilmiş modeli taşır; doğrulayıcı görevi ve iki küçük ızgara dünyası ise kapalı biçimli tam kontroller sağlar. Tüm örnekler PyTorch ve JAX üzerinde CPU dakikaları içinde çalışır. :numref:`fig_rl_roadmap` ve :numref:`tab_rl_map` her iki bölümdeki tüm yöntemleri konumlandırır, :numref:`sec_deep_rl-further-reading` kapsamımızın ötesindeki uzantıları tarar; Dil Modelleri kısmı ise tercih tabanlı eğitim sonrasını büyük ölçekte ele alır.

<!--en:fcb2e89d-->
Derin Pekiştirmeli Öğrenme: Örneklem Verimliliği ve Fonksiyon Yaklaşıklaması<br>**özyüklemeli eleştirmenler · güven bölgeleri · KL cezaları · tekrar tamponları · dünya modelleri · çevrim dışı kayıtlar · LLM eğitim sonrası**

<!--en:2a2457a4-->
::: {.slide title="Saf Politika Gradyanları Etkileşimleri Neden İsraf Eder?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:5b0222ea-->
- **Tam epizot bekleme:** Monte Carlo getirileri $\hat{G}_t$, bir epizot sonlanana veya süre sınırına çarpana kadar öğrenmeyi bekletir.

<!--en:d2c602f2-->
- **Tek kullanımlık deneyim:** $1{,}600$ geçişlik her yığın tek bir gradyan adımını sürer ve hemen atılır.

<!--en:4b61e0fb-->
- **Korumasız parametre adımları:** Gürültülü tek bir adımın eylem olasılıklarını ne kadar kaydıracağını hiçbir şey sınırlamaz; bu da geri döndürülemez politika çöküşü riski doğurur.

<!--en:08485b7a-->
::: {.slide title="Her Örnekten Daha Fazlasını Çıkarma İçin Dört Mekanizma"}

<!--en:1388122f-->
[Temel Fikirler]{.kicker}

<!--en:6c7c55fc-->
- **1. Bir eleştirmenden özyükleme yapma (§{sec_actorcritic}, §{sec_dqn}–§{num:sec_sac}):** Genç eleştirmen yanlılığı $e(s')$ pahasına $\hat{G}_{t+1}$ epizot kuyruğunun yerini alır.

<!--en:4b7976f8-->
- **2. Eski geçişleri yeniden kullanma (§{sec_ppo}, §{sec_dqn}–§{num:sec_offline}):** Dağılım kayması ve hareketli hedefler pahasına taze açılımların yerini alır.

<!--en:309b5e65-->
- **3. Politika kaymalarını sınırlama (§{sec_ppo}–§{num:sec_regularized}, §{sec_rl_sequences}):** Oran kırpma veya $\pi_{\textrm{ref}}$ referansına bağlı bir KL bağıyla adımları dizginler.

<!--en:c929d493-->
- **4. Bir dünya modelinde planlama (§{sec_model_based}):** Biriken açılım hatası pahasına gerçek denemelerin yerine test zamanı hayal gücünü koyar.

<!--en:1c8c8cec-->
::: {.slide title="Ölümcül Üçlü: Değer Ağları Ne Zaman Iraksar?"}

<!--en:c6154d07-->
[Temel Tehlike]{.kicker}

<!--en:d6fc516a-->
- **1. Özyükleme:** $y = r + \gamma \hat{V}_w(s')$ hedefleri ağın kendi tahminleriyle birlikte hareket eder.

<!--en:bcc0f0d4-->
- **2. Fonksiyon yaklaşıklama:** Paylaşılan $w$ parametreleri tüm durumları küresel olarak birbirine bağlar.

<!--en:8d228ef2-->
- **3. Politika dışı veri:** Geçişler mevcut politika yerine bir tekrar tamponundan veya sabit kayıttan gelir ve Baird'in doğrusal MDP'sinde bile $\|\mathbf{w}\|_\infty \to \infty$ ıraksamasına yol açar (§{sec_dqn}).

<!--en:d8bf700d-->
::: {.slide title="Derin Pekiştirmeli Öğrenmenin Sınıflandırma Yol Haritası"}

<!--en:abaa9b03-->
[Algoritmik Harita]{.kicker}

<!--en:d85c6b8e-->
- **İki düzenleyici eksen:** §{num:chap_reinforcement_learning} ve §{num:chap_deep_rl} içindeki her yöntem, *neyi öğrendiğine* (politika, eylem değeri veya dinamik modeli) ve *güncellemeyi hangi verinin sürdüğüne* (politika içi, politika dışı tekrar veya sabit çevrim dışı kayıtlar) göre konumlandırılır.

<!--en:29887adb-->
- **Soldan sağa ilerleyiş:** Sıkı politika içi açılımlardan (§{sec_actorcritic}) sınırlı çok dönemli yığın yeniden kullanımına (§{sec_ppo}), politika dışı tekrar tamponlarına (§{sec_dqn}–§{num:sec_model_based}) ve tamamen çevrim dışı veri kümelerine (§{sec_offline}–§{num:sec_rl_sequences}) ilerliyoruz.

<!--en:ec7026bf-->
::: {.slide title="Deneysel Kıyaslamalar ve Örneklem Verimliliği Kazançları"}

<!--en:f83b166d-->
[Deney Paketi]{.kicker}

<!--en:09d2058f-->
- **Sürekli Pendulum-v1 ($\ge -200$ hedefi):** Örnek maliyeti $\sim 300\text{k}$ adımdan (REINFORCE) $2.4\text{k}$–$11\text{k}$ adıma (SAC, §{sec_sac}) ve $200$–$800$ adıma (dünya modelli MPC, §{sec_model_based}) düşer.

<!--en:4f979d80-->
- **Ayrık CartPole-v1 ($500$ tavanı):** Çok dönemli PPO (§{sec_ppo}) tek dönemli güncellemelerin örnek maliyetini yarıya indirir ($\gtrsim 50\text{k} \to \sim 25\text{k}$ adım); DQN (§{sec_dqn}) ise görevi $\sim 40\text{k}$ adımda çözer.

<!--en:03895502-->
- **Tam tablolu ve doğrulayıcılı denetimler:** Ödül hilesini (§{sec_regularized}, §{sec_rl_sequences}) ve çevrim dışı aşırı tahmini (§{sec_offline}) kapalı biçimli en iyi çözümlere karşı tanılar.

<!--en:258bf3c6-->
::: {.slide title="§{num:chap_deep_rl} Yol Haritası: Sekiz Temel Soru"}

<!--en:123f19cf-->
[Çalışma Rehberi]{.kicker}

<!--en:bf63b610-->
| Bölüm | Temel soru | Temel matematiksel mekanizma |

<!--en:c46cf16b-->
| **§{sec_actorcritic} aktör-eleştirmen ve GAE** | Bir politika epizodun bitmesini beklemeli midir? | TD hatası $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ ve geriye doğru tarama $\sum_l (\gamma\lambda)^l \delta_{t+l}$ |

<!--en:258a6ca9-->
| **§{sec_ppo} güven bölgeleri ve PPO** | Tek bir yığın güvenle kaç güncellemeyi sürebilir? | Adım bazlı önem oranı $\rho_t(\theta)$ ve kırpılmış vekil amaç $\min(\rho_t \hat{A}_t, \textrm{clip}(\rho_t)\hat{A}_t)$ |

<!--en:d89282f4-->
| **§{sec_regularized} KL düzenlileştirmeli RL** | Bir politika tercih verilerinden ne kadar uzaklaşabilir? | Referans eğimi $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$ ve yumuşak geri aktarım $V_\beta = \beta \log \sum_a \pi_{\textrm{ref}} e^{Q_\beta/\beta}$ |

<!--en:6d4eaf3b-->
| **§{sec_dqn} derin Q-ağları** | Bir ağ herhangi bir geçişten değer öğrenebilir mi? | Tekdüze deneyim tekrarı, dondurulmuş $Q_{w^-}$ hedef ağı ve çift DQN ayrıştırması |

<!--en:7ea30964-->
| **§{sec_sac} yumuşak aktör-eleştirmen** | Sürekli denetimi $3{,}000$ adımda nasıl öğreniriz? | Maksimum entropi hedefi $-\beta \log \pi$, sıkıştırılmış Gauss Jacobi çarpanı, ikiz eleştirmenler $\min_j Q_j$ |

<!--en:47c64869-->
| **§{sec_model_based} dünya modelleri ve MPC** | Öğrenilmiş bir fizik modeli yukarı savurmayı planlayabilir mi? | Durum farkı regresyonu $\hat{f}_\phi(s,a)$, sıcak başlangıçlı rastgele atış, politika damıtma |

<!--en:d5eb5c1c-->
| **§{sec_offline} çevrim dışı RL** | Yeni denemeye izin verilmediğinde ne öğrenilebilir? | Ampirik MDP birleştirme ve kötümser $-\kappa/\sqrt{n(s,a)}$ cezası (CQL / TD3+BC) |

<!--en:71cf2b77-->
| **§{sec_rl_sequences} diziler için RL** | Eylemler belirteç olduğunda geriye ne kalır? | Belirteç kredi ayrışımı, doğrulanabilir ödüller, $k_3$ KL kayıplı GRPO ve DPO |
