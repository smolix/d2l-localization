<!--en:dde63904-->
# İki Test Modeli

<!--en:c7ed911c-->
İki boyutlu karesel vadi gibi analitik modeller, eğrilik ve gradyan gürültüsünün basit güncelleme kurallarını nasıl yönettiğini açıklar; ancak modern optimize edicileri değerlendirmek gerçek sinir ağları üzerinde deneysel ölçüm gerektirir. AdamW neden Transformer'larda SGD'yi açık farkla geride bırakırken evrişimli ağlarda çok daha küçük bir üstünlük sağlar? Bu tür soruları yanıtlamak, kontrollü bir deney protokolü altında gerçek modellerin eğitilmesini gerektirir.

<!--en:520d4aa5-->
Stokastik eğitim çalışmaları rastgele ilklemeler ve mini yığın çekilişleri arasında değişiklik gösterdiğinden, iki optimize edici yapılandırması arasındaki fark yalnızca tek bir yapılandırmanın çalışmadan çalışmaya değişimini aştığında anlamlıdır. Bu bölüm, bölümün geri kalanı boyunca kullanılan iki kıyaslama mimarisini tanımlar: bayt düzeyinde Transformer dil modeli `TinyLM` ($470{,}784$ parametre) ve evrişimli sınıflandırıcı `FashionCNN` ($421{,}642$ parametre); ayrıca ortak eğitim döngümüzü, öğrenme oranı tarama düzeneğimizi, temel SGD ölçümlerimizi ve anlamlılık eşiklerimizi ortaya koyar.

<!--en:4bfce7ff-->
## Dil Modeli TinyLM

<!--en:92b2a721-->
`TinyLM`, ardışık $64$ baytlık bir bağlam penceresi verildiğinde bir sonraki UTF-8 baytını ($V = 256$) tahmin eden otoregresif, bayt düzeyinde bir dil modelidir (:numref:`sec_text-sequence`). $64$ pencerelik mini yığınlarla yapılan standart $2{,}000$ adımlık bir çalışma, $2{,}000 \times 64 \times 64 \approx 8.2 \times 10^6$ hedef bayt işler. Eğitim örneklerini tekrarlamaktan kaçınmak için (bu durum optimizasyon hızını ezberleme ile karıştırırdı), WikiText-103 veri kümesinin ilk parçası üzerinde eğitim yapıyoruz :cite:`Merity.Xiong.Bradbury.ea.2016` ($\sim 2.7 \times 10^8$ UTF-8 baytlık Vikipedi makalesi). Her eğitim mini yığını rastgele bayt konumlarından $64$ pencere örnekler; böylece $2{,}000$ adımlık bir çalışma derlemin yalnızca $\sim 3\%$ kadarını görür ve her eğitim adımı yeni bir metni değerlendirir. Doğrulama şaşkınlığı, $1.1 \times 10^6$ baytlık doğrulama ayrımının ardışık ve örtüşmeyen pencereleri üzerinde ölçülür.

<!--en:85b3351e-->
`WikiText103(batch_size=64, num_steps=64)` örneğini oluşturmak eğitim ve doğrulama parçalarını indirir ve derlemin ilk $300$ baytının kodunu çözer:

<!--en:82de5a9a-->
### Mimari ve Parametre Grupları

<!--en:0e93031e-->
`TinyLM`, gömme genişliği $d_{\text{model}} = 128$, $2$ nedensel dikkat başı ve blok başına gizli genişliği $4 d_{\text{model}} = 512$ olan iki katmanlı bir GELU MLP içeren, iki bloklu ve yalnızca kod çözücülü bir Transformer modelidir (:numref:`chap_transformers`). Her alt katmandan önce LayerNorm (:numref:`subsec_layer-normalization-in-bn`) gelir ve her alt katman bir artık bağlantı içine alınır; ardından son bir LayerNorm ve $256$ bayt logitine izdüşüm yapan doğrusal çıktı başlığı yer alır. Gömme satırları $\mathcal{N}(0, 1)$ dağılımından ilklenir; tüm doğrusal ağırlıklar ve *ek girdiler* ise $[-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}}]$ aralığından birörnek olarak çekilir.

<!--en:1577e145-->
Bir optimize edici açısından, `TinyLM` modelinin $470{,}784$ parametresi ilerleyen bölümlerde farklı biçimlerde ele alınan üç ayrı yapısal gruba ayrılır (örneğin :numref:`sec_adamw` içinde ayrıştırılmış ağırlık sönümü ve :numref:`sec_muon` içinde matris dikleştirme için):

<!--en:aea00d9d-->
* **Gömmeler ($9\%$):** Satırları belirteç sıklığıyla orantılı seyrek gradyanlar alan arama tabloları (`token_emb`, `pos_emb`).

<!--en:f8920a74-->
* **Ağırlık matrisleri ($90\%$):** Yoğun iki boyutlu izdüşüm matrisleri (`qkv`, `proj`, blok başına iki MLP katmanı ve `head`).

<!--en:ab5bee45-->
* **Tek boyutlu vektörler ($<1\%$):** Doğrusal ek girdiler ve LayerNorm ölçek/kaydırma vektörleri.

<!--en:db57fa92-->
## Görüntü Sınıflandırıcısı FashionCNN

<!--en:7a6b8dd0-->
Transformer'lardaki optimize edici sıralamaları evrişimli ağlardakilerden belirgin biçimde farklılaştığından, ikinci kıyaslama modelimiz $28 \times 28$ boyutlu Fashion-MNIST görüntüleri (:numref:`sec_fashion_mnist`) için bir sınıflandırıcı olan `FashionCNN` mimarisidir. İki adet $3 \times 3$ evrişim + ReLU + $2 \times 2$ maksimum *ortaklama* aşaması ($32$ ve $64$ kanal) uzamsal çözünürlüğü $64 \times 7 \times 7$ boyutuna düşürür; bunları iki doğrusal katman ($3{,}136 \to 128 \to 10$) izler. Tüm katmanlar toplamda $421{,}642$ parametreyle birörnek $\pm 1/\sqrt{\text{fan-in}}$ ilklemesi kullanır.

<!--en:3108b759-->
`d2l.num_params` yardımıyla `FashionCNN` modelinin $421{,}642$ eğitilebilir parametresi olduğunu doğruluyoruz:

<!--en:a1705428-->
Yığın büyüklüğü $256$ iken, $2{,}000$ adımlık bir çalışma $60{,}000$ Fashion-MNIST eğitim görüntüsü üzerinden $\sim 8.5$ geçiş yapar; bu nedenle `evaluate_accuracy` aracılığıyla eğitim kaybının yanı sıra ayrılmış test doğruluğunu da raporluyoruz:

<!--en:b1886d7f-->
## Eğitim Düzeneği ve Değerlendirme Yardımcıları

<!--en:022079bf-->
Her iki model de bir mini yığını logitlere eşler ve sabit bir adım bütçesi boyunca ortalama çapraz entropi kaybını en aza indirir. :numref:`tab_test-models-helpers`, `d2l` içine kaydedilen eğitim döngüsünü ve değerlendirme yardımcılarını özetler.

<!--en:0088b011-->
:`d2l` içine kaydedilen ortak eğitim ve değerlendirme fonksiyonları.

<!--en:ef8bc5c6-->
| Fonksiyon | Amaç |

<!--en:5b24ab20-->
| `train_steps` | `num_steps` adım boyunca (veya `stop(step)` koşulu sağlanana kadar) eğitir ve adım başına çapraz entropi kayıplarını döndürür |

<!--en:0ef63dc5-->
| `lm_perplexity` | Yığın yineleyicisi üzerinde $\exp(\text{mean cross-entropy})$ belirteç şaşkınlığını hesaplar (:numref:`sec_language-model`) |

<!--en:6b82c432-->
| `evaluate_accuracy` | Yığın yineleyicisi üzerinde sınıflandırma doğruluğunu hesaplar |

<!--en:bee000c7-->
| `final_loss` | Son $k=100$ adım kaybının ortalaması (ıraksadıysa `inf`) |

<!--en:45cbf257-->
| `smooth` | Çizim için ardışık $k=25$ kayıplık pencereler üzerinde blok ortalaması |

<!--en:ac7179ca-->
| `steps_to_reach` | $25$ adımlık yumuşatılmış kaybın `target` değerine düştüğü ilk adım (veya `None`) |

<!--en:f3b83a5f-->
| `lr_sweep` | Bir öğrenme oranı listesi boyunca özdeş başlangıç ağırlıklarından eğitir, kayıp eğrilerini ve değerlendirme puanlarını döndürür |

<!--en:13fddbea-->
İlk olarak, `num_steps` mini yığın boyunca (`-100` dolgu etiketini yok sayarak) ya da isteğe bağlı `stop(step)` koşulu sağlanana kadar ortalama çapraz entropiyi en aza indiren `train_steps` fonksiyonunu gerçekleştiriyoruz:

<!--en:040ec40d-->
Ardından `lm_perplexity`, bir mini yığın yineleyicisi üzerinde çıkarım kipinde bir dil modelini değerlendirir ve belirteç başına $\exp(\text{mean cross-entropy})$ değerini döndürür:

<!--en:e22848ec-->
Gürültülü adım kaybı geçmişlerini özetlemek ve çizdirmek için `final_loss` son $k = 100$ adım kaybının ortalamasını alır, `smooth` $25$ adımlık blok ortalamalarını hesaplar ve `steps_to_reach` yumuşatılmış kaybın `target` değerine ulaştığı ilk adımı bulur:

<!--en:c563d9f3-->
Son olarak `lr_sweep`, `lrs` içindeki her öğrenme oranı için aynı rastgele `seed` değerinden yeni bir model eğitir ve isteğe bağlı olarak her `every` adımda bir `evaluate(model)` çalıştırır:

<!--en:9c701936-->
## Temel Mini Yığın SGD Çalışmaları ve Deney Protokolü

<!--en:259b797c-->
Şimdi sabit oranlı mini yığın SGD ($2{,}000$ adım, momentum veya ağırlık sönümü olmadan) ile temel referansımızı oluşturuyoruz. `TinyLM` üzerinde eğitilmemiş bir model, birörnek dağılım çapraz entropisi olan $\ln 256 \approx 5.55$ nat/bayt değerinin biraz üzerinde başlar (başlangıç logit varyansı nedeniyle $\sim 5.71$ nat/bayt düzeyinde; Alıştırma :exref:`ex_test-models-initial-loss`). WikiText-103 üzerindeki referans noktaları olarak, bir tekli (unigram) bayt sıklığı tablosu $\sim 3.2$ nat/bayt ve bir ikili (bigram) bayt çifti tablosu $\sim 2.5$ nat/bayt elde eder (Alıştırma :exref:`ex_test-models-landmarks`). :numref:`fig_opt_loss_landmarks` bu referans noktalarını tek bir ölçeğe yerleştirir; bu bölümdeki her kayıp değeri ona göre okunabilir.

<!--en:78c7f4d1-->
![WikiText-103 üzerinde bayt düzeyinde dil modelleme için kayıp referans noktaları. Gri: eğitilmemiş `TinyLM` ve birörnek tahmin. Mavi: unigram ve bigram bayt tabloları. Turuncu: aşağıda ölçülen $2{,}000$ SGD adımından sonra ve bu bölümün ilerleyen kısımlarındaki en iyi ayarlanmış çalışmalardan sonra `TinyLM`.](../img/mdl-opt-loss-landmarks.svg)

<!--en:494e346f-->
İlk olarak model ve yalın SGD üretici kapanışları olan `make_lm`, `sgd` ve `new_seed` fonksiyonlarını tanımlıyoruz:

<!--en:8eabc941-->
`TinyLM` üzerinde $\eta \in \{0.1, 0.5, 2.5\}$ değerleri boyunca `lr_sweep` fonksiyonunu çalıştırmak ve adım kayıplarını $\ln 256$ birörnek tahmin referansına karşı çizdirmek, üç temel öğrenme oranı rejimini ortaya koyar:

<!--en:6d311fc4-->
* **Çok yüksek ($\eta = 2.5$):** İlk adımdan sonra $2/L$ yerel kararlılık eşiğini aşar ve on adım içinde `inf` değerine ıraksar.

<!--en:181111b7-->
* **Çok düşük ($\eta = 0.1$):** Düzgün ama yavaş iner ve $2{,}000$. adımda yalnızca $\sim 2.5$ nat/bayt (bigram düzeyi) değerine ulaşır.

<!--en:82af186b-->
* **İyi ayarlanmış ($\eta = 0.5$):** Ağ başlangıçtaki yüksek eğrilikli bölgelerden geçerken erken aşamada kısa geçici sıçramalar yaşar, ardından toparlanarak yaklaşık $2.1$ nat/bayt değerine ulaşır.

<!--en:36867443-->
`FashionCNN` üzerinde $\eta = 0.3$ öğrenme oranlı yalın SGD, $\sim 0.22$ eğitim kaybına ve $\sim 90\%$ ayrılmış test doğruluğuna ulaşır:

<!--en:1853090e-->
### Karşılaştırma Protokolü ve Anlamlılık Eşikleri

<!--en:6343c31a-->
Deep Learning Tuning Playbook :cite:`Godbole.Dahl.Gilmer.ea.2023` ilkelerini izleyerek, iki optimize ediciyi adil biçimde karşılaştırmak, onları keyfi bir ortak öğrenme oranında kıyaslamak yerine :cite:`Schmidt.Schneider.Hennig.2021`, $\eta$ öğrenme oranını her yöntem için bağımsız olarak taranması gereken bir **bozucu hiperparametre** olarak ele almayı gerektirir (ortak başlangıç ağırlıklarından logaritmik aralıklı bir ızgara üzerinde `lr_sweep`). Her optimize edicinin en iyi öğrenme oranında ulaştığı en düşük kaybın yanı sıra, **kullanılabilir öğrenme oranı aralığını** da (optimumun $0.15$ nat yakınında tamamlanan ızgara noktaları) izliyoruz.

<!--en:30e270a5-->
İyi ayarlanmış bir öğrenme oranında $5$ bağımsız rastgele tohum boyunca, `TinyLM` modelinin son $100$ adımlık eğitim kaybı (`final_loss`) ve doğrulama kaybı $\sim 0.01\text{--}0.015$ nat aralığında değişirken, `FashionCNN` eğitim kaybında $\sim 0.02$ ve test doğruluğunda $\sim 1\%$ kadar değişir. İhtiyatlı bir $3\times$ aralık payı benimseyerek, tek çalışmalık bir farkı yalnızca `TinyLM` üzerinde **$0.05$ nat** ya da `FashionCNN` üzerinde **$0.06$ eğitim kaybı ($3\%$ test doğruluğu)** eşiğini aşarsa istatistiksel olarak anlamlı kabul ediyoruz; daha küçük farklar birden çok tohum üzerinde doğrulanmadıkça berabere sayılır.

<!--en:30ac03ff-->
## Özet

<!--en:470421c0-->
Deneysel karşılaştırmalarımız birbirini tamamlayan iki sinir ağı kıyaslamasını eşleştirir: $2{,}000$ adımlık bir çalışmanın her adımda yeni metin değerlendirmesi için WikiText-103 veri kümesinin rastgele $64$ baytlık pencereleri üzerinde tek geçişli bir akış rejiminde eğitilen `TinyLM` ($470{,}784$ parametre: $90\%$ iki boyutlu izdüşüm matrisi, $9\%$ gömme ve $<1\%$ tek boyutlu vektör) ile Fashion-MNIST veri kümesinin $256$ görüntülük mini yığınları üzerinde $\sim 8.5$ dönem boyunca eğitilip hem eğitim kaybı hem de ayrılmış test doğruluğuyla değerlendirilen `FashionCNN` ($421{,}642$ parametre). Kapalı formlu birörnek, unigram ve bigram bayt entropileri, henüz hiçbir eğitim yapılmadan önce `TinyLM` kayıp ölçeğini sabitler. Gerçek algoritmik iyileşmeleri hiperparametre ve tohum duyarlılığından ayırmak için her karşılaştırma, özdeş başlangıç ağırlıklarından başlayarak her optimize edici için $\eta$ öğrenme oranını bağımsız olarak tarar; hem optimal kaybı hem de kullanılabilir öğrenme oranı aralığını `TinyLM` üzerinde $0.05$ nat (`FashionCNN` üzerinde $0.06$ kayıp veya $3\%$ doğruluk) çoklu tohum anlamlılık eşiğine göre raporlar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:2ba63d7a-->
1. **Eğitim öncesinde başlangıç kaybı.**
   :exlabel:`ex_test-models-initial-loss`
    1. Logitler $z_1, \ldots, z_V$ hedeften bağımsız olarak $\mathcal{N}(0, s^2)$ dağılımından bağımsız ve özdeş dağılımlı (i.i.d.) çekiliyorsa, beklenen başlangıç çapraz entropisinin yaklaşık olarak $\ln V + s^2 / 2$ olduğunu göstermek için $\sum_{i=1}^V e^{z_i} \approx V \mathbb{E}[e^{z_i}] = V e^{s^2/2}$ yaklaşıklığını kullanın.
    1. Ortalaması $0$ ve varyansı $1$ olan LayerNorm çıktıları ile $\mathcal{U}(-1/\sqrt{128}, 1/\sqrt{128})$ dağılımından çekilen başlık ağırlıkları ve ek girdileri verildiğinde, $s^2 = 129/384 \approx 1/3$ ve $\ln 256 + 1/6 \approx 5.71$ nat olduğunu, bunun da `TinyLM` modelinin $1$. adım kaybıyla eşleştiğini gösterin. Başlık ağırlıkları ve ek girdisi sıfırla ilklenirse başlangıç kaybı ne olur?

<!--en:b5b43baf-->
1. [code] **`FashionCNN` üzerinde kayıp eğrilerini tanılama.** `FashionCNN` modelini $\eta \in \{0.003, 0.03, 0.3, 1.0\}$ boyunca yalın SGD ile eğitin ve adım kayıplarını logaritmik bir adım ekseninde $\ln 10 \approx 2.3026$ birörnek temel referansına karşı çizdirin. $\ln 10$ yakınında takılıp kalan çalışma için bir mini yığın boyunca ölü ReLU aktivasyonlarının oranını inceleyerek gradyanların neden yok olduğunu açıklayın.
   :exlabel:`ex_test-models-diagnosis`

<!--en:055aec60-->
1. [code] **`TinyLM` üzerinde ıraksama sınırı.** `TinyLM` üzerinde yalın SGD'yi $5$ tohum boyunca $\eta \in \{0.7, 1.0, 1.4, 2.0\}$ değerleri için tarayın (`lr_sweep(..., verbose=False)`). Hayatta kalma oranını, ıraksayan çalışmaların başarısız olduğu adımı ve hayatta kalan en düşük kaybı kaydedin.
   :exlabel:`ex_test-models-edge`

<!--en:f4f8c6ab-->
1. [code] **Çoklu tohum yayılımı ve standart hata.** ● `TinyLM` modelini $\eta = 3 \times 10^{-3}$ (`weight_decay=0`) değerinde AdamW (:numref:`sec_adam`) ile $20$ tohum boyunca çalıştırın, `final_loss` değerinin örneklem standart sapması olan $\sigma$ büyüklüğünü $\text{range}/3.7$ normal aralık tahminleyicisiyle karşılaştırın ve iki standart hatada ($\sigma\sqrt{2/k}$) $0.005$ natlık bir farkı saptamak için kaç $k$ tohum gerektiğini hesaplayın.
   :exlabel:`ex_test-models-range`

<!--en:1ba2a463-->
1. [code] **Eğitim kaybı ile doğrulama kaybı ve küçük derlemlerde aşırı öğrenme.**
   :exlabel:`ex_test-models-held-out`
    1. `TinyLM` üzerinde `final_loss` değerinin (son $100$ eğitim adımının ortalaması) $2000$. adım sonrası doğrulama kaybından neden biraz daha yüksek ($0.02\text{--}0.03$ nat) olduğunu açıklayın ve son kontrol noktasını ayrılmış eğitim pencereleri üzerinde değerlendirerek bunu doğrulayın.
    1. `WikiText103(batch_size=64, num_steps=64, num_train=100000)` aracılığıyla derlemi $100{,}000$ bayt ile sınırlandırın ($2{,}000$ adımda $\sim 80$ dönem) ve her $250$ adımda bir (`every=250`) eğitim ve doğrulama kaybını çizdirin.

<!--en:e0b83862-->
1. [code] **Sayım tabanlı $n$-gram referans noktaları.** `WikiText103` veri kümesinin ilk $10^7$ eğitim baytından, doğrulama ayrımı üzerinde değerlendirilen deneysel bayt unigram entropisini ($\sim 3.2$ nat) ve bir eklemeli yumuşatılmış bigram ($\sim 2.5$ nat) ile trigram çapraz entropilerini hesaplayın; bunları `TinyLM` modelinin $2{,}000$ adımlık SGD (yaklaşık $2.1$ nat) ve AdamW ($1.59$ nat, :numref:`sec_adam`) kayıplarıyla karşılaştırın.
   :exlabel:`ex_test-models-landmarks`

<!--en:700b0975-->
[Tartışmalar](https://d2l.discourse.group/t/36884)

<!--en:220a2215-->
İki test modeli: TinyLM ve FashionCNN<br>**bayt düzeyinde Transformer · evrişimli sınıflandırıcı · sayım tabanlı referans noktaları · öğrenme oranı tarama protokolü · çoklu tohum anlamlılığı**

<!--en:c4792d67-->
::: {.slide title="Çözülebilir Karesel Modellerden Sinir Ağı Kıyaslamalarına"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:f31c97d2-->
- **Karesel modeller neden yeterli değildir:** Sinir ağlarında değişen keskinlik $\lambda_{\max}(\mathbf{x}_t)$, katmanlar arası $40\times$ gradyan farklılıkları ve stokastik tohum varyansı bulunur.

<!--en:3c69060d-->
- **Üç deneysel temel:**
  1. **Birbirini tamamlayan iki model:** `TinyLM` (tek geçişli bayt Transformer modeli) ve `FashionCNN` (çok dönemli görüntü CNN modeli).
  2. **Eğitimsiz kayıp referans noktaları:** Kapalı formlu birörnek, unigram ve bigram bayt entropileri.
  3. **Adil ayarlama protokolü:** Ortak tohumdan her kol için bağımsız öğrenme oranı taraması ve $3\times$ çoklu tohum anlamlılık eşikleri.

<!--en:dc37875f-->
::: {.slide title="Kıyaslama 1: Tek Geçişli WikiText-103 Baytları Üzerinde TinyLM"}

<!--en:a94e4287-->
[Dil Modelleme Kıyaslaması]{.kicker}

<!--en:758186fe-->
- **Otoregresif bayt tahmini ($V = 256$):** Ardışık $64$ baytlık bağlam penceresi verildiğinde bir sonraki UTF-8 baytını tahmin eder.

<!--en:1228b174-->
- **Tek geçişli akış rejimi:**
  - Derlem: WikiText-103 veri kümesinin ilk parçası ($\sim 2.7 \times 10^8$ UTF-8 baytlık Vikipedi makalesi).
  - Mini yığın: Rastgele bayt konumlarından örneklenen $64$ baytlık $b = 64$ pencere (adım başına $4{,}096$ hedef bayt).
  - Toplam $2{,}000$ adımlık bir çalışma $8.2 \times 10^6$ bayt işler (derlemin $\sim 3\%$ kadarı); böylece her eğitim adımı ezberleme olmaksızın yeni ve daha önce görülmemiş metni değerlendirir.

<!--en:6785d680-->
::: {.slide title="TinyLM İç Yapısı: Yalnızca Kod Çözücülü Transformer Mimarisi"}

<!--en:e2318e9f-->
[Transformer Yapısı]{.kicker}

<!--en:12d364fc-->
- **Gömmeler:** $\mathcal{N}(\mathbf{0}, \mathbf{I})$ dağılımından ilklenen $\mathbf{H}_0 = \mathbf{E}_{\text{tok}}(\mathbf{X}) + \mathbf{E}_{\text{pos}}(0..63) \in \mathbb{R}^{B \times 64 \times 128}$.

<!--en:12fc287a-->
- **Ön normalleştirmeli iki artık blok ($d_{\text{model}} = 128, 2\text{ heads}$):**
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{CausalMHA}(\text{LN}_1(\mathbf{H}))$$
  $$\mathbf{H} \leftarrow \mathbf{H} + \text{MLP}_{\text{GELU}}(\text{LN}_2(\mathbf{H}))$$

<!--en:ba0680d6-->
- **Çıktı başlığı:** $\mathcal{U}(-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}})$ dağılımından ilklenen $\text{Linear}_{128 \to 256}(\text{LN}(\mathbf{H}))$.

<!--en:b988fbac-->
::: {.slide title="TinyLM Parametre Sayımı: Üç Yapısal Grup"}

<!--en:02b290ea-->
[Parametrelerin Dağılımı]{.kicker}

<!--en:ee465477-->
Bir optimize edici açısından, `TinyLM` modelinin $470{,}784$ parametresi üç ayrı yapısal gruba ayrılır:

<!--en:162a45a9-->
- **1. Yoğun 2B ağırlık matrisleri ($425{,}984$ parametre, $90.5\%$):** Katman başına dört blok matrisi (`qkv` $128 \to 384$, `proj` $128 \to 128$, `mlp` $128 \to 512 \to 128$) ve çıktı `head` katmanı ($128 \to 256$). AdamW içinde ağırlık sönümüne uğrar (§{sec_adam}); iç matrisler Muon içinde dikleştirilir (§{sec_muon}).

<!--en:c23d8e09-->
- **2. Gömme arama tabloları ($40{,}960$ parametre, $8.7\%$):** `token_emb` ($256 \times 128$) ve `pos_emb` ($64 \times 128$); bayt sıklığıyla orantılı seyrek satır gradyanları alır.

<!--en:841fe259-->
- **3. 1B vektörler ($3{,}840$ parametre, $0.8\%$):** Doğrusal ek girdiler ve LayerNorm ölçek/kaydırma parametreleri.

<!--en:7629fbcb-->
::: {.slide title="TinyLM Parametre Sayımı: Üç Yapısal Grup (Devamı)" layout="tall-output"}

<!--en:02b290ea-2-->
[Parametrelerin Dağılımı]{.kicker}

<!--en:a3cf562e-->
Bu döküm her parametre tensörünü şekli ve boyutuyla birlikte, ardından da üç grubun toplamlarını listeler:

<!--en:7ae2af0e-->
::: {.slide title="Kıyaslama 2: Fashion-MNIST Görüntüleri Üzerinde FashionCNN"}

<!--en:8958999d-->
[Evrişimli Sınıflandırıcı]{.kicker}

<!--en:beb410b2-->
- **Neden ikinci bir mimari?** Transformer'larda büyük olan optimize edici farkları evrişimli ağlarda çoğu zaman küçülür.

<!--en:d5aa8d00-->
- **Mimari ($421{,}642$ parametre):**
  - Katman `conv1` ($1 \to 32$, $3 \times 3$, ReLU, $2 \times 2$ maks. ortaklama $\to 32 \times 14 \times 14$): $320$ parametre.
  - Katman `conv2` ($32 \to 64$, $3 \times 3$, ReLU, $2 \times 2$ maks. ortaklama $\to 64 \times 7 \times 7$): $18{,}496$ parametre.
  - Katman `fc1` ($3{,}136 \to 128$, ReLU): $401{,}536$ parametre (**toplamın $95\%$ kadarı**).
  - Katman `fc2` ($128 \to 10$ logit): $1{,}290$ parametre.

<!--en:7dad6f1f-->
::: {.slide title="İki Sinir Ağı Kıyaslamamızın Yan Yana Karşılaştırması"}

<!--en:fdeedfc1-->
[Tamamlayıcı Rejimler]{.kicker}

<!--en:1d5a9879-->
- **Tek geçişli ve çok dönemli maruz kalma ($2{,}000$ adım):**
  - Model `TinyLM` yalnızca $0.03$ dönem görür ($270\text{M}$ baytın $3\%$ kadarı): her adımda ezberleme olmaksızın yeni ve görülmemiş metin işlenir.
  - Model `FashionCNN` $8.5$ dönem görür ($60\text{K}$ görüntü üzerinde $512\text{K}$ değerlendirme) ve aşırı öğrenmeyi izlemek için ayrılmış test doğruluğu gerektirir.

<!--en:c1da6721-->
- **Tamamlayıcı parametre geometrisi:**
  - Model `TinyLM` ağırlıkların $90.5\%$ kadarını $9$ Transformer matrisine ve seyrek gömmelere yayarken, `FashionCNN` ağırlıkların $95\%$ kadarını `fc1` katmanında yoğunlaştırır.

<!--en:69e4e941-->
::: {.slide title="Ortak Eğitim Düzeneği ve Değerlendirme Yardımcıları"}

<!--en:f3b6b203-->
[Deneysel Altyapı]{.kicker}

<!--en:4713b686-->
- **Kontrollü tarama ve döngü (`lr_sweep`, `train_steps`):** Tek bir ortak rastgele ilklemeyi logaritmik aralıklı bir $\eta$ ızgarası boyunca kopyalar ve $T = 2{,}000$ mini yığın çalıştırır.

<!--en:366e23cb-->
- **Yumuşatılmış yörünge ölçütleri (`final_loss`, `steps_to_reach`):** Son $k = 100$ adım kaybının ortalamasını alır ve hedef eşiğe ulaşan ilk $25$ adımlık bloğu bulur.

<!--en:2f8bb849-->
- **Ayrılmış değerlendirme (`lm_perplexity`, `evaluate_accuracy`):** Değerlendirme kipinde $1.1\text{M}$ doğrulama baytını veya $10{,}000$ test görüntüsünü puanlar.

<!--en:04419847-->
::: {.slide title="Herhangi Bir Eğitim Öncesinde Bilgi Teorisi Referans Noktaları"}

<!--en:897bf9d4-->
[Kayıp Ölçeğini Kalibre Etme]{.kicker}

<!--en:2a46ed1d-->
- **Eğitimsiz adım 1 ($\approx 5.71$ nat):** $s^2 \approx 1/3$ varyanslı rastgele başlık logitleri $z_i \sim \mathcal{N}(0, s^2)$, birörnek seviyenin üzerine $s^2/2 \approx 0.17$ varyans cezası ekler.

<!--en:18a5a3ee-->
- **Birörnek rastgele tahmin ($5.55$ nat):** $\ln 256$ (`FashionCNN` üzerinde $\ln 10 \approx 2.30$).

<!--en:5e0ace5b-->
- **Unigram bayt sıklığı ($\approx 3.18$ nat):** Bağlamsız marjinal UTF-8 sayımları.

<!--en:99b50ddd-->
- **Bigram tablosu ($\approx 2.50$ nat):** Koşullu $p(b_t \mid b_{t-1})$; $2.50$ nat değerinin altına inmek çok baytlı bağlam öğrenildiğini gösterir.

<!--en:36fd5241-->
::: {.slide title="Üç Öğrenme Oranında TinyLM Üzerinde Temel Mini Yığın SGD"}

<!--en:72836ade-->
[Üç Temel Rejim]{.kicker}

<!--en:d89bfaad-->
- Özdeş başlangıç ağırlıklarından $\eta \in \{0.1, 0.5, 2.5\}$ boyunca yalın mini yığın SGD'yi (momentum yok, ağırlık sönümü yok, $2{,}000$ adım) taramak üç ayrı yörünge ortaya koyar:
  - **$\eta = 0.1$ (mavi eğri):** Düzgün ve monoton bir inişle **yaklaşık $2.5$ nat** seviyesinde biter; bigram tablosu referansına ($2.5$) ancak ulaşır.
  - **$\eta = 0.5$ (turuncu eğri):** İlk $30$ adımda $>1$ nat yukarı sıçrar, ardından toparlanıp **yaklaşık $2.1$ nat** değerine ulaşır.
  - **$\eta = 2.5$ (yeşil eğri):** 1. adımda düşer, 2. adımda $6$ nat üzerine patlar ve $10$ adım içinde **`inf`** değerine ıraksar.

<!--en:03a3bafa-->
::: {.slide title="Kayıp Eğrilerinden Öğrenme Oranı Hata Kiplerini Tanılama"}

<!--en:b6ed3036-->
[Eğitim Kayıtlarını Okuma]{.kicker}

<!--en:f7919ea4-->
- **$\eta = 0.1$ (Yetersiz yol bütçesi):** $2{,}000$. adımda hâlâ düşen düzgün iniş; birikimli yol $B_T = \eta T = 200$ çok küçüktür $\to$ **$\eta$ değerini artırın**.

<!--en:4e0effa8-->
- **$\eta = 0.5$ (Başlangıç keskinlik sınırı $2/L$ yakınında):** $1\text{--}30$ adımlarında erken $>1$ nat sıçrama, ardından yaklaşık $2.1$ nat düzeyine hızlı iniş $\to$ **ısınma (§{sec_scheduler}) veya kırpma (§{sec_practice}) ekleyin**.

<!--en:4dfe1837-->
- **$\eta = 2.5$ ($2/\lambda_{\max}$ sınırını aşar):** 1. adım daha dik bir çanağa savrulur ve `inf` değerine ıraksar $\to$ **$\eta$ değerini düşürün**.

<!--en:9f254e8b-->
::: {.slide title="FashionCNN Üzerinde Temel Mini Yığın SGD"}

<!--en:97e37b0e-->
[Sınıflandırma Temel Referansı]{.kicker}

<!--en:c1318232-->
- Tam olarak aynı $2{,}000$ adımlık `train_steps` döngüsünü `FashionCNN` ($b = 256$ görüntü) üzerinde $\eta = 0.3$ oranlı yalın SGD ile çalıştırmak görüntü sınıflandırma temel referansımızı belirler:
  - **Son eğitim kaybı:** $\approx 0.22\text{--}0.23$ nat (birörnek $\ln 10 \approx 2.30$ değerinden düşerek).
  - **Ayrılmış test doğruluğu:** $\approx 89.5\%\text{--}90.5\%$.

<!--en:4db63b4c-->
- Birlikte ele alındığında, **`TinyLM` (yalın SGD altında yaklaşık $2.1$ nat)** ve **`FashionCNN` ($0.22$ kayıp / $90\%$ test doğruluğu)** §{sec_momentum}–§{sec_practice} boyunca referans temel çizgileri olarak işlev görür.

<!--en:9ff6b5fc-->
::: {.slide title="Adil Karşılaştırmalar: Bozucu Parametre Protokolü"}

<!--en:0663da23-->
[Deney Tasarımı]{.kicker}

<!--en:48de5ec1-->
- **Sabit $\eta$ karşılaştırmaları neden başarısız olur:** Yalın SGD ham gradyanları çarpar ($\eta^\star \approx 0.5$), oysa AdamW adım uzunluklarını normalleştirir ($\eta^\star \approx 3 \times 10^{-3}$).

<!--en:4f06b001-->
- **Bozucu hiperparametre ayarı (Godbole vd., 2023):** Ortak başlangıç ağırlıklarından her optimize edici kolu için logaritmik aralıklı bir ızgarada $\eta$ öğrenme oranını bağımsız olarak tarayın.

<!--en:00643857-->
- **Hem tepe başarımı hem genişliği raporlayın:** $\eta^\star$ noktasındaki ayarlanmış puanı *ve* $\eta^\star$ değerinin $+0.15$ nat yakınında tamamlanan kullanılabilir öğrenme oranı aralığını çıkarın.

<!--en:344a5c0f-->
::: {.slide title="Hem Tepe Başarımı Hem Kullanılabilir Öğrenme Oranı Aralığını Raporlama"}

<!--en:83d1b931-->
[Dayanıklılık ve Tepe Başarım]{.kicker}

<!--en:b9a56cf1-->
Logaritmik aralıklı bir ızgarada (örneğin $\sim 3\times$ çarpanlarla) bir `lr_sweep` öğrenme oranı taramasını değerlendirirken, her optimize edici için iki ayrı ölçüt çıkarırız:

<!--en:665eaf1a-->
- **1. Izgara optimumu $\eta^\star$ noktasındaki ayarlanmış puan:** Özdeş başlangıç ağırlıklarından başlayarak sınanan ızgara noktaları boyunca ulaşılan en düşük `final_loss` (veya doğrulama kaybı).

<!--en:c28894b8-->
- **2. Kullanılabilir öğrenme oranı aralığı:** Optimumun **$+0.15$ nat** yakınında tamamlanan ızgara öğrenme oranlarının genişliği (çoklu tohum yayılımının $>10\times$ katı).
  - *`TinyLM` üzerinde örnek:* $\{0.1, 0.5, 2.5\}$ boyunca yalın SGD altında yalnızca tek bir ızgara noktası ($\eta = 0.5$, yaklaşık $2.1$ nat ile) kullanılabilir durumdadır ($\eta = 0.1$ yaklaşık $0.35$ nat daha kötüdür; $\eta = 2.5$ ise `inf` değerine ıraksar).
  - İleride §{sec_adam}–§{sec_muon} kapsamında göreceğimiz üzere, uyarlanabilir ve dikleştirilmiş optimize ediciler bu kullanılabilir pencereyi bir büyüklük mertebesine ($10^{-3}$ ile $10^{-2}$ veya $3 \times 10^{-2}$ arasına) genişletir.

<!--en:afa251ce-->
::: {.slide title="Çoklu Tohum Yayılımı ve 3× Anlamlılık Eşiği"}

<!--en:cc684e1e-->
[İstatistiksel Titizlik]{.kicker}

<!--en:bce57f3d-->
- **Çalışmadan çalışmaya tohum değişimi:** Farklı başlangıç ağırlıkları ve mini yığın çekilişleri, 5 tohumluk aralıkları `TinyLM` üzerinde $0.010\text{--}0.015$ nat ve `FashionCNN` üzerinde $0.8\%\text{--}1.0\%$ doğruluk kadar kaydırır.

<!--en:c6f0da15-->
- **Tek çalışmalık $3\times$ karar eşiği:**
  - **`TinyLM`:** En az **$\ge 0.05$ nat/bayt** iyileşme gerektirir.
  - **`FashionCNN`:** En az **$\ge 0.06$ kayıp** veya **$\ge 3.0\%$ doğruluk** iyileşmesi gerektirir.

<!--en:557db4b6-->
- Daha küçük tek çalışmalık farklar, birden çok tohum üzerinden ortalaması alınmadıkça **istatistiksel beraberlik** olarak değerlendirilir.

<!--en:07bfd2db-->
::: {.slide title="Kavram Kontrolü: Referans Noktaları, Eğri Tanısı ve Tohumlar"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:8a74d102-->
Bu bölümün deney protokolünü üç somut soruya uygulayın:

<!--en:be732bd0-->
1. **Sıfırla ilklenmiş başlık:** Alıştırma 1'de varsayılan rastgele başlık ağırlıklarına ($s^2 \approx 1/3$) sahip eğitilmemiş bir `TinyLM`, $\ln 256 + s^2/2 \approx 5.71$ nat değerinden başlar. Çıktı başlığı ağırlıkları ve ek girdileri tam sıfırla ilklenirse 1. adım kaybı ne olur?

<!--en:88ea756d-->
2. **Sonuç mu yoksa istatistiksel beraberlik mi?** Ortak başlangıç ağırlıklarından yapılan tek bir $2{,}000$ adımlık çalışmada Optimize Edici A `TinyLM` üzerinde $1.57$ nat ve `FashionCNN` üzerinde $90.4\%$ doğrulukla bitirirken, Optimize Edici B $1.59$ nat ve $89.6\%$ doğrulukla bitiriyor. Hangi optimize edici kazanır?

<!--en:525fd026-->
3. **`TinyLM` üzerinde eğitim ve doğrulama kaybı:** `TinyLM` modelinin $2{,}000$. adım sonrası doğrulama kaybı neden genellikle `final_loss` değerinden $0.02\text{--}0.03$ nat *daha düşüktür*?

<!--en:6fe2cdb5-->
::: {.slide title="Kavram Kontrolü: Referans Noktaları, Eğri Tanısı ve Tohumlar (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:055c1cea-->
1. Sıfır başlık ağırlıkları ve ek girdileri sıfır logitler ($\mathbf{z} = \mathbf{0}$) üreterek tam birörnek $p_i = 1/256$ dağılımı ve **$\ln 256 \approx 5.545$ nat** başlangıç kaybı verir (1. adımdan itibaren $0.17$ nat daha düşük).

<!--en:4bb73f1f-->
2. **İkisi de beraberedir.** `TinyLM` üzerinde $|1.57 - 1.59| = 0.02 < 0.05$ nat; `FashionCNN` üzerinde $|90.4\% - 89.6\%| = 0.8\% < 3.0\%$. $0.02$ natlık bir farkı ayırt etmek, birden çok tohum üzerinden ortalama almayı gerektirir.

<!--en:dab91ca2-->
3. `TinyLM` her adımda yeni metin gördüğü (aşırı öğrenme olmadığı) ve $1{,}900$ ile $2{,}000$. adımlar arasında hâlâ iyileşmeye devam ettiği için, `final_loss` $1{,}901\text{--}2{,}000$ adımlarının ortalamasını alırken doğrulama son $2{,}000$. adım ağırlıklarını değerlendirir.

<!--en:92bbb21b-->
::: {.slide title="Özet: Test Modelleri, Referans Noktaları ve Ayarlama Protokolü"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:346214f9-->
| Bileşen | Belirtim | Hatırlanacak temel sayılar | Pedagojik rol |

<!--en:744a2a8b-->
| **WikiText-103 üzerinde `TinyLM`** | 2 bloklu Transformer, $d=128$, $2$ dikkat başı, $64 \times 64$ bayt yığınları | $470{,}784$ parametre ($90\%$ matris, $9\%$ gömme, $1\%$ vektör); $2{,}000$ adımda $3\%$ derlem | Ezberlemesiz tek geçişli ön eğitim kıyaslaması |

<!--en:1a782340-->
| **Fashion-MNIST üzerinde `FashionCNN`** | 2 evrişim-ReLU-ortaklama aşaması + 2 tam bağlı katman, $b = 256$ görüntü | $421{,}642$ parametre (`fc1` içinde $95\%$); $2{,}000$ adımda $8.5$ dönem | Ayrılmış doğrulukla çok dönemli sınıflandırma kıyaslaması |

<!--en:54410060-->
| **Eğitimsiz kayıp referansları** | Kapalı formlu / sayım tabanlı bayt tahminleyicileri | Eğitimsiz $5.71 \to$ Birörnek $5.55 \to$ Unigram $3.2 \to$ Bigram $2.5$ nat | Verilen bir nat/bayt değerinin anlamsal karşılığını sabitler |

<!--en:8dd29da3-->
| **Yalın SGD temel referansları** | $2{,}000$ adım, sabit $\eta$, ızgarada ayarlanmış | $\eta=0.5$ ile `TinyLM`: **$\approx 2.1$ nat**; $\eta=0.3$ ile `FashionCNN`: **$0.22$ kayıp / $90\%$ doğruluk** | Momentum, AdamW ve Muon yöntemlerinin geçmesi gereken çıta |

<!--en:845f8f4b-->
| **Karşılaştırma ve anlamlılık** | Ortak tohumdan her kol için bağımsız öğrenme oranı taraması | Tek çalışma eşiği: **$0.05$ nat** (`TinyLM`), **$0.06$ kayıp / $3\%$ doğruluk** (`FashionCNN`) | Algoritmik kazanımları bozucu ayar ve tohum gürültüsünden ayırır |
