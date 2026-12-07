<!--en:e79c11de-->
# Durum Uzayı Modelleri

<!--en:392d9d59-->
:numref:`chap_rnn` içindeki yinelemeli ağlar metni belirteç belirteç okur ve okuduklarını sabit boyutlu bir *durum* içinde taşır. Bu nedenle milyonuncu belirteci üretmek onuncu belirteci üretmekle aynı maliyettedir. :numref:`chap_transformers` içindeki Transformer modelleri ise bunun yerine her belirteci saklar: uzun bir rapor hakkındaki bir soruyu yanıtlamak raporun her belirteci için bir anahtar ve bir değer tutar (:numref:`sec_kv-cache`); dolayısıyla hem bellek hem de belirteç başına yapılan iş bağlam uzunluğuyla büyür. Yine de :numref:`sec_gpt` içinde GPT modelimiz kadar büyük yalın bir yinelemeli ağ, bağlamın ilk birkaç baytından sonra geriye düşmüş ve bir daha arayı kapatamamıştı. Daha iyi bir yinelemeli ağ bu farkı kapatabilir mi ve dikkatin büyüyen maliyeti hangi uzunlukta önem kazanmaya başlar?

<!--en:3f113345-->
Önümüzde iki engel duruyor. Klasik yinelemeli ağlar durumlarını doğrusal olmayan biçimde güncelleyerek eğitimi adım adım ilerlemeye zorlar ve GPU'nun büyük bölümünü boşta bırakır. Ayrıca sabit boyutlu bir durum unutmak zorundadır; dolayısıyla neyi saklayacağını seçmesi gerekir. Yanıtlar üç yönden gelir: 1990'lardan gelen geçitler :cite:`Hochreiter.Schmidhuber.1997,Gers.Schmidhuber.Cummins.2000`, kontrol kuramının :cite:`Kalman.1960` eğitilebilir katmanlar olarak derin öğrenmeye taşınan doğrusal dinamik sistemleri :cite:`Gu.Dao.Ermon.ea.2020,Gu.Goel.Re.2022` ve softmax içermeyen dikkat :cite:`Katharopoulos.Vyas.Pappas.ea.2020`. Bunlar, paralel olarak eğitilen ve doğrusal dikkatin bir biçimini hesaplayan yinelemeli katmanlarda buluşur. Bu bölümdeki her yinelemeli katmanın bir durumu, her belirteci bu duruma katan bir *güncellemesi* ve çıktıyı hesaplayan bir *okuması* vardır. Kontrol mühendisleri böyle bir sisteme *durum uzayı modeli* adını verir; bölümün başlığı bu adı söz konusu geniş anlamıyla kullanırken, :numref:`sec_ssm` sürekli zamandaki doğrusal bir sistem olan dar anlamıyla kullanır.

<!--en:f74c7bba-->
Bir ağın neyi koruyacağını öğrenmesini sağlayan geçitlerle ve tek durum vektörü ölçebileceğimiz bir darboğaz yaratan 2014 kodlayıcı-kod çözücü mimarisiyle başlıyoruz. Ardından üç değişiklik durumu hızlı ve seçici hale getirir: tüm konumlar boyunca paralel olarak hesaplanabilen ve dikkate karşı süresi ölçülen doğrusal bir güncelleme (:numref:`subsec_linear-recurrence-cost`), sürekli zamandan ayrıklaştırılmış çok zaman ölçekli sönümlemeler ve her belirtecin ne kadar yazıp ne kadar unutacağına karar vermesini sağlayan girdiye bağlı adım büyüklükleri. Durumu bir vektörden bir matrise genişletmek, onu kapasitesini hesaplayabildiğimiz ve yazma kuralını delta kuralıyla keskinleştirebildiğimiz anahtar–değer çiftlerinden oluşan bir ilişkisel belleğe dönüştürür. Son olarak, araya birkaç tam dikkat katmanı serpiştirmek hiçbir sabit durumun sunamadığı tam geri çağırmayı geri kazandırır; bu, üretimdeki birçok dil modelinin benimsediği melez bir örüntüdür :cite:`Lieber.Lenz.Bata.ea.2024,Qwen.Team.2025`.

<!--en:dfa95979-->
İlk okumada :numref:`sec_seq2seq`, :numref:`sec_ssm` içindeki sürekli zaman türetimi ile :numref:`sec_matrix-state` ve :numref:`sec_deltanet` içindeki parçalı algoritmalar bekleyebilir. Her biri tek bir bellek yeteneğini yalıtmak üzere tasarlanmış küçük yapay görevler mekanizmaları sınar ve :numref:`sec_gpt` içindeki bayt düzeyinde metin kıyaslaması her karıştırıcının dil üzerinde nasıl başarım gösterdiğini denetler.

<!--en:23491531-->
Durum uzayı modelleri ve modern yinelemeli mimariler<br>**geçitli yinelemeler · paralel birleşmeli taramalar · yapılandırılmış ve seçici SSM'ler · matris bellekler · delta kuralı · melezler**

<!--en:6c404a39-->
::: {.slide title="Uzun Bağlam İkilemi: KV Önbelleği ve Sabit Durum"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:083abb07-->
- **Nedensel dikkat ($O(T)$ KV önbelleği):** Belirteç başına 4 KB saklar ($8$ KV başı $\times 128$ fp16) ve $O(T^2 d)$ puan FLOP maliyetiyle $T = 128\text{K}$ uzunluğunda **katman başına $512\text{ MB}$** düzeyine büyür.

<!--en:c82e955b-->
- **Yinelemeli durum ($O(1)$ bellek):** Geçmişi sabit **$2\text{ MB}$** boyutlu bir duruma sıkıştırır ($d=4{,}096$ genişliğinde Mamba-2) ve $T = 512$ belirteçte KV önbelleğiyle kesişir.

<!--en:89f54574-->
- **Temel soru:** $O(1)$ boyutlu bir durum GPU'larda paralel eğitilip Transformer geri çağırma başarımını yakalayabilir mi?

<!--en:3e921c00-->
::: {.slide title="Yinelemeli Ağları Modernleştirmenin Önündeki İki Engel"}

<!--en:c93f079a-->
[Temel Zorluklar]{.kicker}

<!--en:7a0f3109-->
- **Engel 1, $O(T)$ ardışık derinlik:** Doğrusal olmayan $\tanh(\mathbf{W}_{\textrm{hh}}\mathbf{h}_{t-1})$ GPU paralelliğini engeller; afin geçişler (§{sec_linear-recurrence}–§{num:sec_mamba}) $O(\log_2 T)$ paralel tarama turunda çalışır.

<!--en:d6715935-->
- **Engel 2, sabit vektör sönümlemesi:** 1B bir $\mathbf{h}_t \in \mathbb{R}^d$ durumu olguları bulanıklaştırır; çok zaman ölçekli $\Delta_t$, $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ matris durumları ve delta kuralı (§{sec_ssm}–§{num:sec_deltanet}) anahtar–değer adreslemesi ekler.

<!--en:3508a84f-->
- **Birleştirici durum uzayı görünümü:** Her karıştırıcının bir **durumu**, bir **yazma güncellemesi** ve bir **okuması** vardır.

<!--en:ae20dcc7-->
::: {.slide title="§{num:chap_modern_rnn} Boyunca Mimari İlerleyiş"}

<!--en:99e0030a-->
[Bölüm Yol Haritası]{.kicker}

<!--en:11633585-->
- **Geçitlerden doğrusal taramalara (§{sec_lstm}–§{num:sec_mamba}):** Ardışık LSTM/GRU geçitlerinden ve Seq2Seq darboğazlarından paralel `minGRU` taramalarına, çok zaman ölçekli `S4D` mimarisine ve seçici `Mamba` modeline ilerler.

<!--en:2157051e-->
- **Vektörlerden matris belleklere (§{sec_matrix-state}–§{num:sec_deltanet}):** Durumu, çevrim içi yazmadan önce oku hata düzeltmesiyle (`GatedDeltaNet`) keskinleştirilen bir dış çarpım anahtar–değer matrisine (`GLA`) genişletir.

<!--en:be69c8fa-->
- **Seyrek dikkat melezleri (§{sec_hybrids}):** Welch örtüşme tavanını aşmak için her 3 yinelemeli katman arasına 1 tam dikkat katmanı serpiştirir.

<!--en:08af958d-->
::: {.slide title="Yapay Zorlama Testleri ve Dil Kıyaslaması"}

<!--en:48261854-->
[Deneysel Yöntem]{.kicker}

<!--en:37e19683-->
- **Beş hedefli yetenek sınaması:** Gecikmeli Geri Çağırma (yarı ömür ufku), Dizge Ters Çevirme (bit/kayan nokta kapasitesi), Seçici Kopyalama (belirtece bağlı $\Delta_t$), İlişkisel Geri Çağırma (Welch kerte sınırı) ve Anahtar Yeniden Bağlama (delta kuralı silmesi).

<!--en:d775306c-->
- **Birleşik dil kıyaslaması (`SeqLM`):** Her dizi karıştırıcısı bayt düzeyindeki WikiText-103 üzerinde bire bir aynı 4 bloklu ön normalleştirmeli artık dizisi içinde değerlendirilir.

<!--en:5d26d31c-->
::: {.slide title="§{num:chap_modern_rnn} Nasıl İncelenmeli?"}

<!--en:123f19cf-->
[Çalışma Rehberi]{.kicker}

<!--en:778f6c8d-->
- **Temel mimari çizgi:** **§{sec_lstm} (Geçitli Yinelemeli Ağlar)** $\to$ **§{sec_linear-recurrence} (Doğrusal Yinelemeler ve Paralel Taramalar)** $\to$ **§{sec_mamba} (Seçici SSM'ler / Mamba)** $\to$ **§{sec_matrix-state}–§{num:sec_deltanet} (Matris Bellekler ve DeltaNet)** $\to$ **§{sec_hybrids} (Melez Mimariler)** sırasını izleyin.

<!--en:09476881-->
- **Tarihsel ve bilgi kuramsal temel (§{sec_seq2seq}):** Girdi uzunluğu büyüdükçe tek bir durum vektörünün ne kadar hızla doyuma ulaştığını ölçmek için 2014 kodlayıcı-kod çözücü mimarisini ve çeviri ölçütlerini (`chrF`, `BLEU`) yeniden ele alır.

<!--en:303c4c1a-->
- **İlk okumada bekleyebilecek matematiksel türetimler:** **§{sec_ssm}** içindeki sürekli zamanlı sıfırıncı mertebeden tutucu ayrıklaştırması ile **§{sec_matrix-state}–§{num:sec_deltanet}** içindeki blok yarı ayrılabilir parçalı algoritmalar.

<!--en:8560637e-->
- **Kontrollü kod karşılaştırmaları:** Farkların yalnızca dizi karıştırıcısını yansıtması için her karıştırıcı LeCun ilklemesiyle bire bir aynı ön normalleştirmeli artık `SeqLM` omurgasına takılır.

<!--en:8f6fc707-->
**Sırada (§{sec_lstm} Geçitli Yinelemeli Ağlar):** Sigmoid geçitlerin öğrenilmiş eleman bazında bir sönümleme yolunu nasıl oluşturduğu ve geçit ek girdisi ilklemesinin eğitimin uzun menzilli belleği keşfedip keşfedemeyeceğini neden belirlediği.
