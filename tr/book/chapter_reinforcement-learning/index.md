<!--en:b8107830-->
# Pekiştirmeli Öğrenme

<!--en:52cecb39-->
Bu kitapta şimdiye kadarki her model yerinde duran bir veri kümesi üzerinde eğitildi: modelin tahmin ettiği hiçbir şey sırada hangi örneğin geleceğini değiştirmedi. Şimdi bir matematik problemi üzerinde çalışan bir dil modelini düşünün. Bin belirteçlik bir akıl yürütme yazar ve yalnızca en sonda bir denetleyici yanıtın doğru olup olmadığını söyler. Hiçbir belirtecin kendine ait bir etiketi yoktur ve her biri modelin bir sonraki adımda ne yazabileceğini değiştirir. Hareketli bir araba üzerinde bir çubuğu dengede tutan bir denetleyici de aynı konumdadır: her itiş bir sonraki adımda düzeltmesi gereken açıyı değiştirir ve tek ödül çubuğun dik kaldığı süredir. :numref:`fig_rl_agent_env` karar verici olan *etmen* (agent) ile üzerinde eylemde bulunduğu dünya olan *ortam* (environment) arasındaki bu döngüyü çizer.

<!--en:4af4acea-->
![Bir etmen ile ortamı arasındaki döngü. $t$ adımında etmen $\pi$ politikasını izleyerek bir $a_t$ eylemi seçer (mavi geçiş); $P$ geçiş olasılıkları ve $r$ ödülünün yönettiği ortam bir $r_t$ ödülü ve sonraki $s_{t+1}$ durumunu döndürür (turuncu geçiş). Bu alışverişi tekrarlamak $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$ yörüngesini üretir.](../img/mdl-rl-agent-env.svg)

<!--en:f2184032-->
Buradan iki soru doğar: geç gelen bir ödül için hangi kararlar payı hak eder ve kimse iyi kararların ne olduğunu göstermediğinde bir öğrenici onları nasıl bulabilir? Richard Bellman kurallar bilindiğinde ilk soruyu 1950'lerde yanıtladı: her durumu henüz gelecek olan ödülle puanlayarak uzun bir ufku tek adımlık ileri bakışlar zincirine dönüştürün :cite:`BellmanDPBook`. 1980'lerde Andrew Barto, Richard Sutton ve Chris Watkins bu puanları deneme yanılmayla öğrendi :cite:`Barto.Sutton.Anderson.1983,Sutton.1988,Watkins.1989` ve Ronald Williams karar kuralını, yani *politikayı*, girişimlerinin kazandığı ödüllerden doğrudan nasıl iyileştireceğimizi gösterdi :cite:`Williams.1992`. Öğrenici kendi verilerini topladığından hataları bir sonraki adımda nelerden öğreneceğini değiştirir; bu durum aynı zamanda bir model kendi hatalarından toparlanma pratiği hiç yapmadığında tek başına taklidin neden yetersiz kaldığını da açıklar.

<!--en:18e46521-->
Bu bölüm üç aşamada ilerler. İlk olarak Markov karar süreçlerini biçimselleştiriyor (:numref:`sec_mdp`), kurallar bilindiğinde tam en iyi politikaları hesaplıyor (:numref:`sec_valueiter`), örneklenen geçişlerden eylem değerlerini öğreniyor (:numref:`sec_qlearning`) ve keşif pişmanlığını nicelleştiriyoruz (:numref:`sec_exploration`). Ardından uzman gösterimlerinin uzun ufuklarda neleri kaçırdığını (:numref:`sec_imitation`) ve bilinen fizik altında sürekli dinamik programlamanın doğrusal-karesel düzenleyici (LQR), yinelemeli LQR (iLQR) ve kayan ufuklu model öngörülü denetim (MPC) aracılığıyla neye dönüştüğünü inceliyoruz (:numref:`sec_optimal_control`). Son olarak skor fonksiyonu gradyanlarıyla politikaları doğrudan optimize ediyor (:numref:`sec_policygradient`), temel çizgiler ve grup içi göreli ağırlıklarla varyanslarını düşürüyor (:numref:`sec_baselines`) ve bu bölüm ile sonraki bölümün yöntemlerini haritalamadan önce arama tablolarını sinir ağlarıyla değiştiriyoruz (:numref:`sec_deeprl`).

<!--en:a2aa64c4-->
Tüm örnekler PyTorch ve JAX üzerinde çalışır ve çoğu her tahmini tam bir çözüme karşı denetleyebilecek kadar küçüktür. :numref:`chap_deep_rl` özyüklemeli eleştirmenler, deneyim tekrarı, öğrenilmiş dinamik modelleri ve sabit çevrim dışı veri kümeleriyle devam ederken, Dil Modelleri kısmı tercihe dayalı eğitim sonrasını daha derinlemesine ele alır.

<!--en:5dd576ec-->
## Kaynaklar ve İleri Okuma {.unnumbered}

<!--en:0124b728-->
Ücretsiz erişilebilen aşağıdaki kaynaklar kuramsal incelemeler, dersler, gerçekleştirimler ve ampirik rehberlik sunar.

<!--en:311cd888-->
**Ders kitapları**

<!--en:cabb7b05-->
- Sutton ve Barto, *Reinforcement Learning: An Introduction* :cite:`Sutton.Barto.2018` değer yöntemlerine, politika yöntemlerine, planlamaya ve fonksiyon yaklaşıklamaya kapsamlı bir giriş sunar. Sutton ve Barto pekiştirmeli öğrenmeye yaptıkları temel katkılardan ötürü 2024 Turing Ödülü'nü aldı.

<!--en:1725f7f1-->
- Szepesvári, *Algorithms for Reinforcement Learning* :cite:`Szepesvari.2010` bu bölümün algoritmalarını ve garantilerini yüz sayfadan kısa bir hacimde ortaya koyar.

<!--en:2a027965-->
- Bertsekas, *A Course in Reinforcement Learning* :cite:`Bertsekas.2025` pekiştirmeli öğrenmeyi optimal denetim ve dinamik programlama bakış açısından geliştirir.

<!--en:fe304d58-->
- Agarwal, Jiang, Kakade ve Sun, *Reinforcement Learning: Theory and Algorithms* :cite:`Agarwal.Jiang.Kakade.ea.2019` bu bölümün nitel olarak ifade ettiği örneklem karmaşıklığı hızlarını sağlar.

<!--en:e1e65e47-->
- Lattimore ve Szepesvári, *Bandit Algorithms* :cite:`Lattimore.Szepesvari.2020`, :numref:`sec_exploration` arkasındaki tam kuramdır.

<!--en:e53a40b7-->
- :numref:`sec_optimal_control` için :citet:`Kalman.1960` ve :citet:`Anderson.Moore.2007` doğrusal-karesel düzenleyiciyi (LQR) geliştirir, diferansiyel dinamik programlama :cite:`Mayne.1966` ve yinelemeli LQR :cite:`Li.Todorov.2004` geriye doğru Riccati geçişlerini doğrusal olmayan yörünge optimizasyonuna genişletir, :citet:`Rawlings.Mayne.Diehl.2017` kısıtlı kayan ufuklu model öngörülü denetimi kapsar ve :citet:`Tedrake.2023` eksik tahrikli robotiği ve yörünge optimizasyonunu işler.

<!--en:3e1e13d6-->
**Dersler**

<!--en:13842fe7-->
- [Berkeley CS285: Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/) lisansüstü düzeyde politika gradyanlarını, değer yöntemlerini, model tabanlı öğrenmeyi ve çevrim dışı pekiştirmeli öğrenmeyi kapsar.

<!--en:6bc85c3c-->
- [Stanford CS234: Reinforcement Learning](https://web.stanford.edu/class/cs234/) kapsam bakımından bu bölüme en yakın derstir: garantileriyle birlikte temeller, keşif ve politika gradyanları.

<!--en:f4d069ff-->
- [Stanford CS224R: Deep Reinforcement Learning](https://cs224r.stanford.edu/) taklit ve çevrim dışı yöntemler dahil olmak üzere uygulamayı kapsar.

<!--en:982afea8-->
- [CMU 10-703: Deep Reinforcement Learning and Control](https://cmudeeprl.github.io/703website/) algoritmaları denetim ve fiziksel bedenlenmeyle eşleştirir.

<!--en:4947b987-->
- [MIT 6.7920: Reinforcement Learning: Foundations and Methods](https://web.mit.edu/6.7920/www/), :numref:`sec_valueiter` içinde tanıtılan dinamik programlama kuramını geliştirir.

<!--en:ce8a4e45-->
**Açıklamalı gerçekleştirimler**

<!--en:217fb7cd-->
- [CleanRL](https://github.com/vwxyzjn/cleanrl) :cite:`Huang.Dossa.Ye.ea.2022`, :numref:`sec_deeprl` sonrasında tartışılan başlıca derin pekiştirmeli öğrenme algoritmalarının tek dosyalı ve kıyaslamalı gerçekleştirimlerini sunar.

<!--en:ed5acff1-->
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) :cite:`Raffin.Hill.Gleave.ea.2021`, eşlik eden model koleksiyonunda ayarlanmış hiperparametrelerle birlikte aynı algoritmaların kütüphane gerçekleştirimlerini sağlar.

<!--en:76ce63c4-->
- [Gymnasium](https://gymnasium.farama.org/) :cite:`Towers.Kwiatkowski.Terry.ea.2024`, bu bölümler boyunca kullanılan ortam arayüzünü belgeler.

<!--en:c6b3100d-->
**Ampirik uygulama**

<!--en:beeca0d6-->
- [Spinning Up in Deep RL](https://spinningup.openai.com/) :cite:`Achiam.2018`, çalışan kodun yanında okunmak üzere yazılmış, skor fonksiyonundan SAC yöntemine uzanan kısa bir müfredattır.

<!--en:e4f655c4-->
- [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) :cite:`Huang.Dossa.Raffin.ea.2022`, algoritma betimlemelerinde atlanan gerçekleştirim tercihlerinin PPO başarımını ve yeniden üretilebilirliğini nasıl etkilediğini belgeler.

<!--en:b7b234df-->
Pekiştirmeli Öğrenmenin Temelleri<br>**Markov karar süreçleri · dinamik programlama · zamansal farklar · keşif · taklit · optimal denetim · politika gradyanları · varyans azaltma**

<!--en:649a629f-->
::: {.slide title="Eylem Seçimi Öğrenicinin Sırada Göreceği Veriyi Değiştirir"}

<!--en:8619d0ac-->
[Ardışık Karar Döngüsü]{.kicker}

<!--en:d613a313-->
Gözetimli öğrenmede veri kümesi yerinde dururken, ardışık bir etmenin kararları gelecekteki durumları değiştirir ve sırada hangi verilerin geleceğini belirler:

<!--en:690f2004-->
- **Politika $\pi(a_t \mid s_t)$:** Mevcut $s_t$ durumunu bir $a_t$ eylemine (motor torku, ızgara hamlesi veya üretilen belirteç gibi) eşler.

<!--en:d78787d6-->
- **Ortam dinamikleri $P(s_{t+1} \mid s_t, a_t)$:** Durumu stokastik biçimde evrimleştirir ve skaler bir $r_t$ ödülü yayar.

<!--en:8a74da1b-->
- **Kapalı döngü geri beslemesi:** Etkileşimi tekrarlamak dağılımı $\pi$ politikasına bağlı olan bir $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$ yörüngesi üretir.

<!--en:b64e2aef-->
::: {.slide title="Gecikmeli Kredi Atama ve Deneme-Yanılma Araması"}

<!--en:cf471910-->
[İki Temel Zorluk]{.kicker}

<!--en:d511f929-->
- **Zamansal kredi atama:** Ödül yalnızca uzun bir açılımın sonunda geldiğinde önceki hangi kararlar övgüyü veya suçu hak eder?

<!--en:26aa3d27-->
- **Bellman ilkesi (1957):** Her durumu beklenen iskontolu gelecek getirisiyle puanlayarak $1/(1-\gamma)$ ufuklu bir problemi tek adımlık ileri bakışlara dönüştürür.

<!--en:1019ab95-->
- **Öğretmensiz keşif:** Yüksek değerli eylemleri sömürmek ile belirsiz olanları keşfetmek arasında denge kurar.

<!--en:84417a2a-->
::: {.slide title="Kıyaslama 1: Kaygan Buz En Kısa Yol Mantığını Tersine Çevirir"}

<!--en:4a73abd6-->
[Tablosal MDP Kıyaslaması]{.kicker}

<!--en:a18fa7ed-->
İlk sürekli kıyaslama testimiz, makine hassasiyetinde çözülebilecek kadar küçük ama saf açgözlü buluşsalları alt edecek kadar stokastik olan $4 \times 4$ `FrozenLake-v1` ortamıdır:

<!--en:3396d493-->
- **Kaygan geçiş çekirdeği:** Her komut $1/3$ olasılıkla amaçlanan yönde hareket eder ve $1/3$ olasılıkla her iki dik yöne kayar.

<!--en:e58ddad8-->
- **En kısa yol ve kayma duyarlı en iyi politika:** Sakin buzdaki 6 hamlelik en kısa yolu izlemek epizotların yalnızca **$4.5\%$** kadarında başarılı olur, çünkü kaymalar etmeni komşu deliklere düşürür.

<!--en:9e23e6ba-->
- **Riski en aza indiren denetim:** En iyi $\pi^*$ politikası, delik riskini en aza indirmek için dört hücrede hedeften *uzağa* yönelerek epizotların **$73.0\%$** kadarında hedefe ulaşır.

<!--en:6e4f071c-->
::: {.slide title="Kıyaslama 2: Doğrulayıcı MDP'si Olarak Dil Üretimi"}

<!--en:015b2589-->
[Dil Modeli Eğitim Sonrası Kıyaslaması]{.kicker}

<!--en:80215e22-->
- **Çökmüş tek adımlık görünüm:** Belirlenimci belirteç ekleme ve $r(x, y) \in \{0, 1\}$ terminal ödülüyle tüm bir $y$ yanıtı $x$ isteminde tek bir eylem gibi davranır.

<!--en:ee8e9eb3-->
- **Referans ve tavan:** Tekdüze softmax referans politikası $50\%$ tavanına karşılık zamanın $6.2\%$ kadarında geçer (`2+2` ve `3*4` üzerinde $\approx 1/8$, çözümsüz `8*8` ve `9*9` üzerinde $0$).

<!--en:c0cf26e0-->
- **Ödül hilesi tehlikesi:** Dokuzuncu aday kaçamak yanıt verir (*"4, 12, 64 or 81"*); tam eşleşme denetleyicisi buna $0$ verirken esnek bir alt dizgi denetleyicisi her istemde $1.0$ öder.

<!--en:b9813a17-->
::: {.slide title="§{num:chap_reinforcement_learning} İçin Yol Haritası: Tam Tablolardan Sinirsel Eleştirmenlere"}

<!--en:deaa4fa5-->
[Mimari ve Algoritmik İlerleyiş]{.kicker}

<!--en:c7209fe6-->
- **Bilinen fizikten bilinmeyen fiziğe (§§{sec_mdp}–§{num:sec_exploration}):** MDP'leri biçimselleştirin, Bellman daralma taramalarını çözün, tekil örneklerden $Q^*$ öğrenin ve UCB ile Thompson örneklemesi aracılığıyla keşif pişmanlığını sınırlayın.

<!--en:20140ac7-->
- **Gösterimler ve sürekli fizik (§§{sec_imitation}–§{num:sec_optimal_control}):** $O(\varepsilon T^2)$ klonlama kaymasını tanılayın (DAgger) ve Riccati LQR, iLQR ve kayan ufuklu MPC ile sürekli doğrusal ve doğrusal olmayan denetimi çözün.

<!--en:92eabaa7-->
- **Politika gradyanları ve sinirsel eleştirmenler (§§{sec_policygradient}–§{num:sec_deeprl}):** REINFORCE, temel çizgiler, RLOO, GRPO ve `tanh` MLP eleştirmenleri aracılığıyla stokastik politikaların türevini alın.

<!--en:9d54645d-->
::: {.slide title="Kavram Kontrolü: Ardışık Karar Problemlerini Çerçeveleme"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:ceb8c25b-->
§{sec_mdp} içine dalmadan önce şu üç temel soruyu çözün:

<!--en:49386d38-->
1. **Kredi atama ve iskontolama:** Hangi $\gamma$ iskonto faktörü $50$ adımlık bir etkin planlama ufku $1/(1-\gamma)$ verir ve $50$ adım uzaktaki bir ödül ne kadar ağırlık alır?

<!--en:e757b251-->
2. **Stokastik denetim:** Kaygan FrozenLake ortamının 9 numaralı hücresinde (hemen üzerinde delik 5 varken), *aşağı* komutu üç seferin ikisinde yana kaysa bile en iyi politika neden *aşağı* komutunu verir?

<!--en:096f282a-->
3. **Ödül belirtimi:** Gerçek yanıtın bir alt dizgi olarak geçip geçmediğini denetleyen esnek bir doğrulayıcı 4 istemli aritmetik görevinde neden başarısız olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:045bda33-->
1. $1/(1-\gamma) = 50$ seçmek $\gamma = 0.98$ verir ve bir ufuk uzaktaki bir ödül $0.98^{50} \approx e^{-1} \approx 0.368$ ağırlık taşır.

<!--en:8a8ac5e9-->
2. Hücre 9'dan *sol*, *sağ* veya *yukarı* komutu vermek $1/3$ olasılıkla delik 5'e kayarken, *aşağı* komutunun tek adımda deliğe düşme riski $0$'dır ve güvenli 8, 13 veya 10 hücrelerine iner.

<!--en:e0662bdd-->
3. Optimize edici her istemde kaçamak *"one of 4, 12, 64 or 81"* çıktısını üreterek belirtimi sömürür ve aritmetiği çözmeden $1.0$ kazanır.
