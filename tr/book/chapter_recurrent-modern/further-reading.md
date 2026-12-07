<!--en:7902ddfd-->
# İleri Okuma

<!--en:73a3f808-->
Bu bölüm boyunca, modern uzun bağlamlı modellerin dikkat mekanizmasıyla eşleştirdiği yinelemeli katmanları oluşturdunuz, köklerini LSTM mimarisine kadar izlediniz ve sabit boyutlu bir durumun kapasitesinin nerede tükendiğini ölçtünüz. Bu literatürün büyük bölümü beş yıldan daha yenidir ve tamamı kalıcı olmayacaktır. Bu bölüm, bölüm içinde dışarıda bırakılan uzantıları ve açık soruları, referans gerçekleştirimler ve öğreticilerle birlikte tarar.

<!--en:612fedb7-->
## Yineleme ve Dikkat Bir Arada

<!--en:1ef2b51a-->
### Uygulamada Melez Modeller

<!--en:aa35300a-->
:numref:`sec_hybrids` alıştırmalarında melez bir modelin ne kadar dikkate ihtiyaç duyduğunu ve bunun katman dizisinin neresinde yer alması gerektiğini sormuştu; üçüncü bir soru ise kayan pencereli dikkatin küresel dikkatin yerini alıp alamayacağıdır. :citet:`Waleffe.Byeon.Riach.ea.2024` çalışmasındaki eşleştirilmiş 8 milyar parametreli karşılaştırma, 24 Mamba-2 katmanını 4 dikkat katmanıyla (MLP'ler dahil tüm katmanların yaklaşık %8'i) karıştırır, konumsal gömmelere gerek kalmaması için ilk sıraya bir Mamba-2 katmanı yerleştirir ve dikkat katmanlarını eşit aralıklarla dağıtır. Bu oranda melez model on iki standart kıyaslamanın tamamında bir Transformer ile eşleşti veya onu geride bıraktı; buna karşılık saf Mamba modelleri beş örnekli MMLU ve telefon rehberi arama görevlerinde geride kaldı.

<!--en:4989e43e-->
Üretim modelleri tam karışım oranlarında farklılık gösterir: Qwen3-Next :cite:`Qwen.Team.2025` ve Kimi Linear :cite:`Kimi.Team.2025b` delta kuralı yinelemelerinin (:numref:`sec_deltanet`) etrafında dört katmanda bir dikkat katmanı kullanır, Jamba :cite:`Lieber.Lenz.Bata.ea.2024,Jamba.Team.2024` sekizde bir oranını kullanır ve Nemotron-H :cite:`NVIDIA.2025` Mamba-2 katmanlarını korur. Griffin :cite:`De.Smith.Fernando.ea.2024` küresel dikkati tamamen bırakarak iki geçitli köşegen yineleme katmanıyla bir kayan pencereli dikkat katmanını (:numref:`sec_windowed-linear-attention`) nöbetleşe dizer; bir pencere yalnızca son $w$ belirtecini tuttuğundan, bağlam pencere genişliğini aştığında tam arama başarımı düşer.

<!--en:7c7b05c9-->
### Transformer Modellerinden Damıtma

<!--en:0d2fecc1-->
Yinelemeli veya melez bir modeli sıfırdan önceden eğitmek yerine, önceden eğitilmiş bir Transformer modelinin dikkat izdüşümlerinden matris durumlu katmanlar ilklenip (:numref:`sec_matrix-state`) damıtma yapılarak dönüştürme gerçekleştirilebilir. :citet:`Wang.Paliotta.May.ea.2024` bir melez model oluşturmak üzere dikkat katmanlarının bir alt kümesini korurken, :citet:`Bick.Li.Xing.ea.2024` özgün ön eğitim bütçesinin %1'inin altında kalan 3–5 milyar belirteç kullanarak dikkat haritalarını, gizli durumları ve son çıktıları aşamalı olarak hizalar.

<!--en:c931a33c-->
### Sabit Bir Durum ile Tam Önbellek Arasında

<!--en:b73440ae-->
İki tasarım sabit boyutlu durum ile tam bir KV önbelleği arasında ara değer üretir. Based :cite:`Arora.Eyuboglu.Zhang.ea.2024`, $\exp(\mathbf{q}^\top\mathbf{k})$ için ikinci mertebeden bir Taylor yaklaşıklamasını tam kayan pencereli dikkatle eşleştirerek durum boyutunu doğrudan geri çağırma başarımıyla ödünleştirir. Log-doğrusal dikkat :cite:`Guo.Yang.Goel.ea.2025`, her ikili (dyadic) geçmiş bloğu başına (geçmişe gidildikçe uzunluğu ikiye katlanan) bir matris durumu tutar; böylece bellek $O(\log T)$ olarak büyür ve doğrudan Mamba-2 ile Gated DeltaNet modellerine uygulanır.

<!--en:7cbafdb7-->
## Matris Belleğe Yazma

<!--en:94200efd-->
### Sabit Durumlu Modellerin İfade Gücü

<!--en:2546ce6c-->
Bazı ardışık görevler, durum boyutundan bağımsız olarak köşegen veya zamanla değişmeyen doğrusal yinelemelerin erişimi dışında kalır. Bir dizi yer değiştirme boyunca beş bardağın altındaki bir topu izlemeyi, yani $S_5$ simetrik grubunda permütasyonları birleştirmeyi düşünelim. :citet:`Merrill.Petty.Sabharwal.2024`, köşegen veya sabit geçişli durum uzayı modellerinin (S4 ve Mamba dahil), tıpkı Transformer modelleri gibi yalnızca sabit derinlikli eşik devre sınıfı $\mathsf{TC}^0$ içindeki fonksiyonları hesapladığını ispatlar. Beş veya daha fazla elemanın permütasyonlarını birleştirmek $\mathsf{NC}^1$ (logaritmik derinlikli devreler) için tamdır ve dolayısıyla $\mathsf{TC}^0 = \mathsf{NC}^1$ olmadığı sürece $\mathsf{TC}^0$ dışında kalır. (Üç veya dört bardakta simetrik grup çözülebilirdir ve $\mathsf{TC}^0$ içinde kalır.)

<!--en:f8e23517-->
Delta kuralının $\mathbf{I} - \beta_t \mathbf{k}_t\mathbf{k}_t^\top$ geçişi girdiye bağlı ve köşegen dışı olduğundan, $\mathsf{TC}^0$ engeli onu dışlamaz. Ancak :citet:`Grazzi.Siems.Franke.ea.2025`, sonlu hassasiyette geçiş özdeğerleri kesin olarak $[0, 1]$ içinde kalan hiçbir doğrusal yinelemenin keyfi uzunluklarda eşliği hesaplayamayacağını ve dolayısıyla yer değiştirmeleri izleyemeyeceğini gösterir. Standart `GatedDeltaNet` bir sigmoidden gelen $\beta_t \in (0, 1)$ aralığını kullanır ve bu kısıtlamaya tabidir. $\beta_t \in (0, 2)$ aralığına izin vermek geçişin negatif özdeğerlere ulaşmasını sağlar: $(\mathbf{e}_i - \mathbf{e}_j)/\sqrt{2}$ anahtarıyla $\beta_t = 2$ değerinde $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$, $i$ ve $j$ koordinatlarının yerini değiştiren bir yansımadır. :numref:`subsec_dn-state-tracking` bu türevi eşlik üzerinde eğitir.

<!--en:3f6b1545-->
### Genelleştirilmiş Delta Kuralları, Üstel Geçitler ve Ağ Bellekleri

<!--en:c04474bb-->
- **Genelleştirilmiş delta kuralları.** RWKV-7 :cite:`Peng.Zhang.Goldstein.ea.2025`, her koordinatı kendi hızında sönümleyerek, bir anahtar vektörü boyunca silerek ve farklı bir anahtar vektörü boyunca yazarak delta kuralının bir kerteli izdüşümünü çözer; böylece herhangi bir düzenli dili tanıyabilen bakışımsız bir geçiş elde eder. DeltaProduct :cite:`Siems.Carstensen.Zela.ea.2025`, tek bir adımın daha yüksek kerteli permütasyonları temsil edebilmesi için belirteç başına birden fazla $\prod_i (\mathbf{I} - \beta_i\mathbf{k}_i\mathbf{k}_i^\top)$ yansımasını birleştirir.

<!--en:bb0b5dc5-->
- **Üstel geçitler.** Bir sigmoid girdi geçidi, tek bir belirtecin yazma ağırlığını $1$ ile sınırlar. xLSTM :cite:`Beck.Poppel.Spanring.ea.2024,Beck.Poppel.Lippe.ea.2025` mimarisinin mLSTM katmanı, akan bir normalleştirici durumu ve :numref:`sec_attention-at-scale` içindeki çevrim içi log-maks kararlılaştırmasıyla eşleştirilmiş üstel girdi geçitleri kullanır.

<!--en:2ccd6ad0-->
- **Ağ bellekleri.** TTT :cite:`Sun.Li.Dalal.ea.2024` ve Titans :cite:`Behrouz.Zhong.Mirrokni.2025`, $\mathbf{S}_t$ matrisini belirteç başına gradyan adımlarıyla (Titans modelinde momentum ve ağırlık sönümüyle) güncellenen bir doğrusal katman veya küçük bir MLP ile değiştirerek :numref:`sec_deltanet` içindeki çevrim içi gradyan görünümünü genelleştirir. Doğrusal olmayan hızlı ağırlıkların durum baytı başına eşit parametre sayısına sahip bir matristen daha fazla ilişkiyi geri çağırıp çağırmadığı açık bir soru olmaya devam ediyor.

<!--en:4a2e0640-->
## Durum Uzayı Modelleri ve Uzun Evrişimler

<!--en:39f0ce63-->
### Polinom İzdüşümü ile Bellek

<!--en:7f7109f7-->
:numref:`sec_ssm`, S4D modelinin hızlarını $\lambda_n = -n$ olarak ilklemişti. Bu seçim, $x(s)$ ($s \le t$) girdi geçmişine en iyi $(N-1)$ dereceli dik polinom yaklaşıklığının katsayılarını tutan HiPPO :cite:`Gu.Dao.Ermon.ea.2020` yönteminden kaynaklanır. Bu katsayılar, sabit bir alt üçgensel $\mathbf{A}$ HiPPO matrisine sahip doğrusal bir adi diferansiyel denklemi (ODE) sağlar. S4 :cite:`Gu.Goel.Re.2022` sistemi zamanla değişmez hale getirdi (üstel olarak bükülmüş bir geçmiş üzerindeki Legendre polinomlarına karşılık gelir :cite:`Gu.Johnson.Timalsina.ea.2023`) ve hızlı çekirdek değerlendirmesi için $\mathbf{A}$ matrisini bir normal matris artı düşük kerteli bir düzeltme olarak ayrıştırdı. S4D :cite:`Gu.Gupta.Goel.Re.2022`, yalnızca köşegen elemanları (karmaşık özdeğerler veya $-1, \ldots, -N$ gerçel köşegeni) tutmanın çok daha az mekanizmayla neredeyse aynı başarımı geri kazandırdığını gösterdi. S5 :cite:`Smith.Warrington.Linderman.2023`, kanal başına skaler SSM'leri paralel tarama (:numref:`subsec_parallel-scans`) aracılığıyla değerlendirilen tek bir çok girdili, çok çıktılı köşegen SSM ile değiştirdi; Gu'nun tezi :cite:`Gu.2023` bu çalışma çizgisini sentezler.

<!--en:b85a1f39-->
### Mamba'nın Ardılları, Doğrudan Doğrusal Yinelemeler ve Uzun Evrişimler

<!--en:663c5fb6-->
- **Mamba-2 ve Mamba-3.** Mamba-2 :cite:`Dao.Gu.2024`, eğitimi :numref:`sec_matrix-state` içindeki matris çarpımlı parçalı biçime dökmek için her baş boyunca skaler bir sönümlemeyi paylaşır. Mamba-3 :cite:`Lahoti.Li.Chen.ea.2026`, yamuksal ayrıklaştırma, dönel izleme için karmaşık durumlar ve otoregresif kod çözme sırasında aritmetik yoğunluğu artıran çok girdili güncellemeler sunar.

<!--en:41f26e23-->
- **Doğrusal yinelemeli birim** (LRU). :citet:`Orvieto.Smith.Gu.ea.2023`, ayrık bir köşegen yinelemeyi birim disk içindeki karmaşık özdeğerler ve $\sqrt{1 - |\lambda|^2}$ girdi normalleştirmesiyle doğrudan parametrelendirerek Long Range Arena üzerinde sürekli zamanlı SSM'lerle eşleşir ve Griffin'de kullanılan gerçel değerli RG-LRU katmanına zemin hazırlar.

<!--en:f884f3ad-->
- **Uzun evrişimler.** H3 :cite:`Fu.Dao.Saab.ea.2023`, bir kaydırma SSM katmanını çarpımsal bir ilişkisel SSM ile zincirledi; Hyena :cite:`Poli.Massaroli.Nguyen.ea.2023` ise SSM çekirdeğini tamamen FFT aracılığıyla $O(T \log T)$ zamanda değerlendirilen örtük olarak parametrelendirilmiş tam uzunluklu bir süzgeçle değiştirdi. Genel uzun evrişimler $O(1)$ kod çözme için tıkız bir yinelemeli durumdan yoksun olduğundan, dil modelleri büyük ölçüde yinelemeli SSM'leri tercih ederken uzun evrişimler genomikte popülerliğini korur.

<!--en:0a293908-->
## Dilin Ötesinde

<!--en:93ad1fb9-->
Dil modellemenin dışında, görüntü yamaları üzerindeki çift yönlü taramalar Vision Mamba :cite:`Zhu.Liao.Zhang.ea.2024` ve VMamba :cite:`Liu.Tian.Zhao.ea.2024` modellerine güç verir; çok ölçekli S4 dizileri SaShiMi :cite:`Goel.Gu.Donahue.ea.2022` içinde ham ses dalga biçimlerini modeller; milyon nükleotitlik genomik bağlamlar ise HyenaDNA :cite:`Nguyen.Poli.Faizi.ea.2023` içinde uzun evrişimlerle veya Caduceus :cite:`Schiff.Kao.Gokaslan.ea.2024` içinde ters tümleyen eşdeğişimli çift yönlü Mamba katmanlarıyla modellenir.

<!--en:30616fcb-->
## Referans Gerçekleştirimler ve Öğreticiler

<!--en:471ed40c-->
- **Gerçekleştirimler:** [The Annotated S4](https://srush.github.io/annotated-s4/) (Rush ve Karamcheti, 2022) tam S4 modelini satır satır kurar; [state-spaces/mamba](https://github.com/state-spaces/mamba) (Gu ve Dao) referans Mamba ve Mamba-2 `ssd_minimal` gerçekleştirimini sunarken, [mamba-minimal](https://github.com/johnma2006/mamba-minimal) tek dosyalık bir PyTorch Mamba gerçekleştirimi (:numref:`sec_mamba`) verir; [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) GLA, DeltaNet ve Gated DeltaNet (:numref:`sec_matrix-state` ve :numref:`sec_deltanet`) için Triton çekirdekleri sağlar; [Gated DeltaNet for Linear Attention](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/08_deltanet) (Raschka, 2025) Gated DeltaNet melezleri üzerine sıfırdan bir öğretici sunar ve [zoology](https://github.com/HazyResearch/zoology) hem :numref:`sec_matrix-state` hem de :numref:`sec_hybrids` içinde kullanılan yapay ilişkisel geri çağırma paketini sağlar.

<!--en:46cc938d-->
- **Açıklamalar ve taramalar:** [On the Tradeoffs of SSMs and Transformers](https://goombalab.github.io/blog/2025/tradeoffs/) ve [State Space Duality (Mamba-2), parts I–IV](https://goombalab.github.io/blog/2024/mamba2-part1-model/) (Gu ve Dao, 2024–2025); [A Visual Guide to Mamba and State Space Models](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state) (Grootendorst, 2024); [DeltaNet Explained, parts I–III](https://sustcsonglin.github.io/blog/2024/deltanet-1/) (Yang, 2024) ve :numref:`sec_deltanet` sonunda yer alan birleşik regresyon bellek görünümü için [Test-Time Regression](https://arxiv.org/abs/2501.12352) (Wang, Shi ve Fox, 2025).

<!--en:3ed01eb7-->
[Tartışmalar](https://d2l.discourse.group/t/36786)
