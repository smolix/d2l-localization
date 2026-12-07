<!--en:7fa7f22f-->
# Görü Transformer'ı (ViT)

<!--en:c6fa6769-->
Evrişimli sinir ağları (:numref:`chap_cnn`, :numref:`chap_modern_cnn`), görüntülere ilişkin iki geometrik önsel bilgiyi doğrudan mimarilerine işler: **uzamsal yerellik** ($k \times k$ boyutlu bir çekirdek yalnızca komşu pikselleri birbirine bağlar) ve **ötelemeye eşdeğişim** (aynı çekirdek ağırlıkları her $(r, c)$ konumu üzerinde kayar). İki boyutlu ızgara komşularına veya ötelemeye eşdeğişime ilişkin *hiçbir* yerleşik kavram taşımayan standart bir çift yönlü Transformer kodlayıcısı (:numref:`sec_transformer`) görüntüleri rekabetçi biçimde sınıflandırabilir mi?

<!--en:53060e18-->
Özdikkati doğrudan tekil piksellere uygulamak piksel sayısında kareseldir: $96 \times 96$ boyutunda bir görüntüde bile $9{,}216$ piksel bulunur (baş başına $9216^2 \approx 8.5 \times 10^7$ dikkat çifti). :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`, bir görüntüyü örtüşmeyen $p \times p$ **yamalardan** oluşan bir ızgaraya belirteçleyerek **Görü Transformer'ı (ViT)** (:numref:`fig_vit`) mimarisini tanıttı: $p = 16$ yama boyutuna sahip $96 \times 96$ boyutlu bir görüntü, $m = (96 / 16)^2 = 36$ yama belirtecinden oluşan kısa bir diziye dönüşür. Her yama $d$ genişliğine izdüşürülür, başa öğrenilebilir bir `<cls>` belirteci eklenir, öğrenilmiş tek boyutlu konum gömmeleri toplanır ve 37 belirteç $L$ adet çift yönlü ön normalleştirmeli Transformer bloğundan geçer.

<!--en:87b0b119-->
## Belirteç Olarak Yamalar (`PatchEmbedding`)

<!--en:a07ebd71-->
$(B, C, H, W)$ şeklindeki bir görüntü tensörünü örtüşmeyen $p \times p$ yamalara bölmek ve her yamaya paylaşılan bir $\mathbb{R}^{C p^2} \to \mathbb{R}^d$ doğrusal izdüşümü uygulamak, **$p \times p$ çekirdek boyutlu, $p$ adım aralıklı ve $d$ çıktı kanallı iki boyutlu bir evrişimle** ve ardından $H/p$ yüksekliğinde ve $W/p$ genişliğindeki iki boyutlu uzamsal ızgarayı $m = (H/p)(W/p)$ belirteç vektöründen oluşan bir diziye düzleştirmekle özdeştir:

<!--en:3ac60a92-->
$p = 16$ yama boyutlu dört adet $96 \times 96$ tek kanallı görüntüden oluşan bir mini yığın üzerinde `PatchEmbedding`, $d = 512$ genişliğinde $(96 / 16)^2 = 36$ yama belirteci çıktısı üretir:

<!--en:14fec1c0-->
## Görü Transformer'ı Mimarisi

<!--en:4bc4497f-->
![$96 \times 96$ boyutlu bir görüntü üzerinde görü Transformer'ı. Adım aralıklı bir evrişim, $16 \times 16$ yamaların $6 \times 6$ ızgarasını 36 belirtece dönüştürür. Başa öğrenilmiş bir “&lt;cls&gt;” belirteci eklenir ve öğrenilmiş konum gömmeleri toplanır; $L$ adet ön normalleştirmeli Transformer bloğu tüm 37 belirteci işler ve doğrusal bir baş “&lt;cls&gt;” belirtecinin son temsilini sınıflandırır.](../img/mdl-transformers-vit.svg)

<!--en:c5faa4f9-->
### Kodlayıcı Bloğu (`ViTBlock`)

<!--en:a7eda102-->
:citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` çalışmasını izleyen `ViTBlock`, yapılandırılabilir `d2l.TransformerBlock` (:numref:`sec_transformer-block`) sınıfımızı ön normalleştirmeli `LayerNorm` ve özel `mlp_num_hiddens` gizli genişliğine sahip iki katmanlı bir `GELU` MLP ile alt sınıflar. Dikkat izdüşümleri varsayılan olarak ek girdi taşımaz (`use_bias=False`), buna karşılık MLP'nin iki doğrusal katmanı ve `LayerNorm` kendi ek girdilerini korur:

<!--en:147edaf3-->
### `<cls>` Belirteci, Konum Gömmeleri ve `ViT`

<!--en:47ddf104-->
Herhangi bir uzamsal konumu kayırmadan $m$ yama temsilini görüntü düzeyinde tek bir vektörde toplamak için `ViT`, $0$ indeksinin başına $(1, 1, d)$ şeklinde öğrenilebilir bir `cls_token` parametre vektörü ekler, $m + 1$ konum boyunca $(1, m + 1, d)$ şeklinde öğrenilebilir bir `pos_embedding` konum gömmesi tablosu toplar, $L$ adet `ViTBlock` katmanı çalıştırır, `LayerNorm` ile normalleştirir ve $0$ indeksini (`X[:, 0]`) doğrusal bir sınıflandırma başına besler:

<!--en:f22fafe5-->
## Fashion-MNIST Üzerinde Eğitim

<!--en:4f512446-->
### İlk Çalıştırma

<!--en:ff8ef1e7-->
Doğrusal ısınmalı ve kosinüs öğrenme oranı sönümlemeli AdamW ($\lambda = 0.05$) kullanarak 2 bloklu bir `ViT` modelini ($d = 512, d_{\textrm{mlp}} = 2048, H = 8, L = 2, p = 16$, $\approx 6.5\textrm{M}$ parametre) $96 \times 96$ Fashion-MNIST üzerinde 10 dönem boyunca eğitiyoruz:

<!--en:865738b7-->
Eğitimden önce `model = vit()` örneğini oluşturuyor ve eğitimin ilklemenin ötesinde ne kadar uzamsal yapı kattığını daha sonra ölçebilmek için başlangıçtaki rastgele yama konum gömmelerinin bir kopyasını `pos_init` olarak kaydediyoruz:

<!--en:c6cefe6e-->
`d2l.Trainer` ile `model` örneğini 10 dönem boyunca oturtmak, yukarı örneklenmiş $96 \times 96$ Fashion-MNIST görüntülerinde kabaca $89\%$ doğrulama doğruluğuna ulaşır:

<!--en:952c0308-->
### Uzamsal Konumun Rolü ve Öğrenilmiş 2B Izgara Topolojisi

<!--en:6073c5ae-->
`pos_embedding` olmadan `ViT`, $m = 36$ yama üzerinde **permütasyon değişmezdir**: 36 yamanın herhangi bir permütasyonu her dikkat matrisinin yalnızca $1 \dots 36$ satırlarının yerini değiştirir ve $0$ satırını (`<cls>`) kelimenin tam anlamıyla değiştirmeden bırakır. Öğrenilmiş `pos_embedding` ile $k$ yaması yerleştiği $k$ yuvasına göre $\mathbf{p}_k$ konumsal vektörünü alır. Eğitilmiş `ViT` modelinin uzamsal yerleşime ne ölçüde dayandığını, sınama zamanında her doğrulama görüntüsünün 36 yamasını 5 rastgele permütasyon boyunca karıştırarak (`shuffled_accuracy`) sınayabiliriz:

<!--en:7f33e8c4-->
$36$ yamanın beş sabit rastgele permütasyonu boyunca `shuffled_accuracy` değerini hesaplamak, sınama zamanında uzamsal yerleşim bozulduğunda doğruluğun ne kadar keskin düştüğünü ölçer:

<!--en:3d7fc488-->
$6 \times 6$ yama düzenini karıştırmak doğrulama doğruluğunu karıştırmaya bağlı olarak yaklaşık 0.89 değerinden kabaca 0.25–0.45 aralığına düşürür; dolayısıyla eğitilmiş `ViT` her yamanın nerede oturduğuna büyük ölçüde dayanır. Yine de şans düzeyi olan 0.1 değerinin oldukça üzerinde kalır; çünkü ayakkabı topukları veya yaka şekilleri gibi yerel $16 \times 16$ yama dokuları pek çok kaba giysi sınıfını bir "yama torbası" olarak şimdiden tanımlar.

<!--en:72056fdd-->
Yapılandırılmamış tek boyutlu `pos_embedding` konumsal tablosu ($36 \times d$), $6 \times 6$ görüntü ızgarasının iki boyutlu geometrisini gerçekten keşfeder mi? $6 \times 6$ ızgara üzerindeki iki boyutlu $\max(|r - r'|, |c - c'|)$ ızgara uzaklığının bir işlevi olarak yama konum vektörleri arasındaki ortalama kosinüs benzerliğini hesaplamak (`grid_similarity`) bu soruyu yanıtlar; karşılaştırma noktası olarak aynı eğriyi yapısı gereği ızgarayı kodlayan iki boyutlu bir sinüzoidal kod ve bunu kodlamayan rastgele vektörler için de hesaplıyoruz:

<!--en:bdde23ef-->
On dönem sonunda yanıt şudur: zar zor. Bitişik yamalar (uzaklık 1) ve karşı sınırlardaki yamalar (uzaklık 5) rastgele vektörlerden biraz daha benzer çıkar ($-0.03$ karşısında yaklaşık $+0.05$); aradaki uzaklıklarda öğrenilmiş eğri sıfırın biraz altında kalır ve eğitimin başlangıç gürültüsüne eklediği yapı en çok uzaklık 5'te büyüktür. Buna karşılık iki boyutlu sinüzoidal kod uzaklık 1'de yaklaşık $0.75$ değerinden sıfırın oldukça altına iner. :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` çalışmasının ViT konum gömmelerinde bulduğu net iki boyutlu yapı, çok daha büyük veri kümeleri üzerindeki çok daha uzun eğitimlerden doğar.

<!--en:03bd98aa-->
## Parametre Sayısı Eşleştirilmiş Bir Evrişimli Ağ ile Karşılaştırma

<!--en:ce0809f3-->
6.5M parametreli `ViT` modelimiz, 60 000 görüntülü bu veri kümesinde birebir aynı kosinüs çizelgeli AdamW ile 10 dönem boyunca eğitilen parametre sayısı eşleştirilmiş ResNet tarzı bir evrişimli temel modelle (`CompactResNet`, $\approx 6.5\textrm{M}$ parametre) karşılaştırıldığında nasıl bir sonuç verir?

<!--en:dc9fe370-->
Bir `compact_cnn` kurucusu oluşturuyor ve $10^{-3}$ tepe öğrenme oranıyla `cnn` modelini örneklendiriyoruz:

<!--en:5a68eccd-->
`CompactResNet` modelini 10 dönem boyunca eğitmek (artı çalıştırmalar arası kararlılığı denetlemek üzere hem `CompactResNet` hem de `ViT` için ikinci bir tohum çalıştırmak), iki mimariyi birebir aynı $6.5\textrm{M}$ parametre bütçesinde karşılaştırır:

<!--en:bbbe1ed4-->
`ViT` ve `CompactResNet` modellerinin 10 dönemlik doğrulama doğruluğu yörüngelerini üst üste çizdirmek, tüm çalıştırma boyunca örneklem verimliliği farkını öne çıkarır:

<!--en:72ac6143-->
Veri artırma veya büyük ölçekli ön eğitim olmadan 60 000 görüntülü küçük bir veri kümesinde `CompactResNet` daha hızlı yakınsar ve `ViT` modelinin kabaca 5 yüzde puan önünde bitirir. Bu sonuç :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` tarafından belirlenen temel ödünleşimi gösterir: bir CNN'nin mimariye işlenmiş iki boyutlu yerelliği ve ötelemeye eşdeğişimi küçük veri rejiminde güçlü bir **tümevarımsal yanlılık** sağlarken, bir Görü Transformer'ı uzamsal ilişkileri veriden esnek biçimde öğrenir; artırılmamış küçük veri kümelerinde CNN'lerin gerisinde kalır, ancak onlarca milyon görüntü üzerinde ön eğitildiğinde (ya da güçlü artırma, damıtma :cite:`touvron2021training` veya maskeli yama geri çatmasıyla :cite:`he2022masked` eğitildiğinde) onları yakalar veya geride bırakır.

<!--en:30ac03ff-->
## Özet

<!--en:a0fe5dc4-->
**Görü Transformer'ları (ViT)**, $p$ adım aralıklı bir evrişim (`PatchEmbedding`) aracılığıyla $(C, H, W)$ şeklindeki bir görüntüyü $m = (H/p)(W/p)$ belirteçten oluşan bir diziye dönüştürür, başa bir `<cls>` belirteci ekler, öğrenilmiş tek boyutlu konum gömmeleri toplar ve çift yönlü ön normalleştirmeli bir Transformer kodlayıcısı uygular (:numref:`fig_vit`). Konum gömmeleri olmadan bir ViT yamaları üzerinde tam permütasyon değişmezdir; öğrenilmiş tek boyutlu konum gömmelerile eğitilmiş model, Fashion-MNIST üzerindeki on dönem iki boyutlu ızgarayı konum tablosuna yalnızca belirsiz biçimde kazısa bile yama yerleşimine büyük ölçüde dayanır. ViT evrişimlerin yerleşik iki boyutlu yerelliğinden ve ötelemeye eşdeğişiminden yoksun olduğundan, artırılmamış küçük veri kümelerinde sıfırdan eğitildiğinde parametre sayısı eşleştirilmiş bir ResNet onu geride bırakır; buna karşılık ViT büyük ön eğitim ölçeklerinde CNN'leri geçer ve çok kipli modeller için birleşik bir belirteç arayüzü sunar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:189817e5-->
1. **Yama boyutu $p$, parametre sayısı ve dikkat FLOP sayısı.** $96 \times 96$ boyutlu `ViT` modelimizde yama boyutu $p = 16$ ($m = 36$ yama) olarak seçilmiştir.
   1. Yama boyutunu $p = 8$ ($m = 144$) değerine yarıya indirdiğinizde veya $p = 4$ ($m = 576$) değerine dörtte birine düşürdüğünüzde `PatchEmbedding` parametre sayısı, `pos_embedding` parametre sayısı ve $L$ adet `ViTBlock` katmanının parametre sayısı nasıl değişir?
   2. Katman başına $(m + 1)^2$ dikkat puanı matrisi boyutu $p = 16$ değerinden $p = 8$ ve $p = 4$ değerlerine geçildiğinde hangi çarpanla büyür? $p = 8$ ayarlı `ViT` modelini 10 dönem boyunca eğitin ve gerçek zaman süresini ve doğrulama doğruluğunu $p = 16$ durumuyla karşılaştırın.
   :exlabel:`ex_vision-transformer-parameters-compute`

<!--en:a373a571-->
2. **`<cls>` okuması ve küresel ortalama ortaklama.** `ViT` içindeki `<cls>` belirteci okumasını $m = 36$ yama belirteci boyunca küresel ortalama ortaklamayla değiştirin (`self.head(X[:, 1:].mean(1))` ya da `cls_token` parametresini tamamen kaldırıp tüm 36 belirtecin ortalamasını alarak). Fashion-MNIST üzerinde 10 dönem boyunca eğitin ve doğrulama doğruluğunu `<cls>` okumasıyla karşılaştırın.

<!--en:d14dd4ce-->
3. **Konum gömmeleri olmadan tam permütasyon değişmezliği.** `model.pos_embedding` tensörünü tamamen sıfırlara ayarlayın ve `model` örneğini değerlendirme kipine alın (seyreltmeyi devre dışı bırakarak). $\{0, \dots, 35\}$ kümesinin herhangi bir `perm` permütasyonu için `shuffle_patches(X, perm)` uygulamanın `model(X)` çıktı logitlerini hiç değiştirmediğini cebirsel olarak kanıtlayın ve bir doğrulama yığını üzerinde $10^{-6}$ hassasiyet dâhilinde sayısal olarak doğrulayın.
   :exlabel:`ex_vision-transformer-position-information`

<!--en:dd9df7c7-->
4. **İki boyutlu ızgara keşfi için istatistiksel permütasyon testi.** Eğitilmiş `model.pos_embedding` için bitişik yamalar (ızgara uzaklığı 1) ile ızgara uzaklığı $\ge 4$ olan yamalar arasındaki `grid_similarity` farkı $\Delta$ olsun. `pos_embedding` tablosunun 36 satırının 1000 rastgele permütasyonu boyunca $\Delta$ büyüklüğünün sıfır dağılımını hesaplayın ve deneysel $p$-değerini bildirin. Öğrenilmiş konum gömmelerinin belirsiz ızgara yapısı şanstan ayırt edilebilir düzeyde midir?
   :exlabel:`ex_vision-transformer-grid-test`

<!--en:676e510d-->
5. **Yama altı ve tam yama öteleme duyarlılığı.** Bir CNN'de girdi görüntüsünü $s$ piksel kaydırmak iç öznitelik haritalarını da (ortaklama adım aralığına kadar) $s$ piksel kaydırır. `ViT` ($p = 16$) içinde bir görüntüyü $s = 16$ piksel (bir tam yama genişliği) kaydırmak her yamayı yalnızca bitişik yama yuvasına kaydırırken, $s = 8$ piksel (yarım yama) kaydırmak her $16 \times 16$ yama sınırını ortadan keser. Eğitilmiş `ViT` ve `CompactResNet` modellerimizin doğrulama doğruluğunu sağa $s \in \{0, 2, 4, 8, 12, 16\}$ piksel kaydırılmış (sol sınırı sıfır dolgulu) doğrulama görüntüleri üzerinde değerlendirin. `ViT` neden $s = 16$ değerine kıyasla $s = 8$ noktasında monoton olmayan bir çukur gösterir?

<!--en:2f521364-->
6. **Derinlik boyunca ortalama dikkat uzaklığı.** :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`, bir başın **ortalama dikkat uzaklığını** $i$ sorgu yaması ile $j$ anahtar yaması arasındaki dikkat ağırlıklı ortalama iki boyutlu Öklid piksel uzaklığı $\sum_{i,j=1}^{36} \alpha_{ij} \, d_{\textrm{pixel}}(i, j) / 36$ olarak tanımlar. Eğitilmiş `ViT` modelimizin 1. ve 2. bloklarındaki 8 başın her biri için ortalama dikkat uzaklığını hesaplayın. Bir CNN'nin büyüyen alıcı alanına benzer biçimde erken katman başları daha derin katman başlarına göre daha yerel mi dikkat yöneltir?

<!--en:28963ddf-->
[Tartışmalar](https://d2l.discourse.group/t/36778)

<!--en:8981109a-->
Görü İçin Transformer Mimarileri (ViT)<br>**belirteç olarak yamalar · adım aralıklı evrişim gövdesi · `<cls>` ve konum gömmeleri · 2B ızgara yoklaması · eşleştirilmiş CNN karşılaştırması**

<!--en:108e2d3e-->
::: {.slide title="Piksel Düzeyinde Özdikkat Neden Karesel Olarak Patlar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:e72d1820-->
- **Piksel belirteçleri ($96 \times 96$):** $m = 9{,}216$ belirteç $\to$ baş ve katman başına $m^2 = 84.9\text{M}$ dikkat çifti ($224 \times 224$ ImageNet üzerinde $2.52\text{B}$ çift).

<!--en:c5de31ae-->
- **$16 \times 16$ yama belirteçleri (`ViT`):** Bir görüntüyü örtüşmeyen $p \times p$ yamalara bölmek dizi uzunluğunu $p^2$ ($256\times$) ve dikkat puanlarını $p^4$ (**$65{,}536\times$ daha az çift**) oranında azaltır.

<!--en:89db0573-->
::: {.slide title="Tümevarımsal Yanlılık: CNN Yerelliği ve Küresel Yama Karıştırma"}

<!--en:2cd89814-->
[Mimari Ödünleşim]{.kicker}

<!--en:6441d104-->
- **Evrişimli ağlar (CNN'ler):** 2B uzamsal yerelliği ($k \times k$ kayan filtreler) ve ötelemeye eşdeğişimi mimariye işler; alıcı alan derinlik boyunca kademeli büyür.

<!--en:3bf3359f-->
- **Görü Transformer'ları (ViT'ler):** Katman 1'den itibaren tüm çiftler arasında küresel alıcı alan ($m \times m$ dikkat) sunar, ancak konum gömmeleri olmadan yerleşik 2B ızgara önseli sıfırdır.

<!--en:5799703e-->
::: {.slide title="Görü Transformer'ının (ViT) Anatomisi"}

<!--en:c12b0ef7-->
[Mimariye Genel Bakış]{.kicker}

<!--en:6f578e53-->
- **1. Yamalama gövdesi (`PatchEmbedding`):** $p = 16$ yama boyutlu $96 \times 96$ bir görüntüyü $\mathbb{R}^d$ içinde $m = 36$ yama vektöründen oluşan $6 \times 6$ bir ızgaraya eşler.

<!--en:724be03b-->
- **2. `<cls>` belirteci ve konum tablosu:** Başa 1 öğrenilebilir `<cls>` vektörü ekler ve tüm $m + 1 = 37$ yuva boyunca öğrenilmiş 1B konum gömmeleri toplar.

<!--en:eed762ac-->
- **3. Çift yönlü kodlayıcı + baş:** 37 belirteci maskesiz $L$ adet ön normalleştirmeli `ViTBlock` katmanından geçirir ve son `<cls>` vektörü `X[:, 0]` çıktısını sınıflandırır.

<!--en:36eb8456-->
::: {.slide title="Tek Bir Adım Aralıklı Evrişimde Yamalama ve İzdüşürme"}

<!--en:621fc398-->
[Yama Gömme Gövdesi]{.kicker}

<!--en:61dc082b-->
- Bir $(H, W, C)$ görüntüsünü örtüşmeyen $m = (H/p)(W/p)$ adet $p \times p$ yamaya kesmek ve her birini $\mathbf{W}_E \in \mathbb{R}^{C p^2 \times d}$ ile çarpmak, **`kernel_size=p, stride=p` ayarlı 2B bir evrişimle** özdeştir.

<!--en:fd210403-->
- $(B, d, H/p, W/p)$ şeklindeki evrişim çıktısını $(B, m, d)$ biçimine yeniden şekillendirmek belirteç dizisini tek bir birleşik GPU çekirdeğinde üretir.

<!--en:d081e713-->
::: {.slide title="PatchEmbedding Sınıfının Gerçekleştirilmesi ve Doğrulanması"}

<!--en:65ee4e26-->
[Gövde Gerçekleştirimi]{.kicker}

<!--en:64cf8649-->
`PatchEmbedding`, `96 % 16 == 0` koşulunu denetler ve dört adet $96 \times 96$ görüntüyü `(4, 36, 512)` şekline eşler:

<!--en:bee85e49-->
::: {.slide title="Dört Görüntü Üzerinde PatchEmbedding Doğrulaması"}

<!--en:65ee4e26-2-->
[Gövde Gerçekleştirimi]{.kicker}

<!--en:319f2d20-->
::: {.slide title="ViT Kodlayıcı Bloğu (ViTBlock)"}

<!--en:96ecf918-->
[Kodlayıcı Bloğu]{.kicker}

<!--en:afff07f5-->
Dosovitskiy vd. (2021) çalışmasını izleyen `ViTBlock`, `d2l.TransformerBlock` (§{sec_transformer-block}) sınıfımızı ön normalleştirmeli `LayerNorm`, maskesiz çok başlı özdikkat ve iki katmanlı tam `GELU` MLP ile yapılandırır:

<!--en:0ca42c37-->
ViT neden `RMSNorm` ve `SwiGLU` yerine `LayerNorm` ve `GELU` kullanır? Yalnızca 2020 tarihli ViT makalesine tarihsel bağlılık için; modern görü omurgaları LLM bileşenlerini benimser: AIMv2 `RMSNorm` ve `SwiGLU` kullanırken DINOv3 2B `RoPE` kullanır.

<!--en:a1032097-->
::: {.slide title="`<cls>` Okuma Belirteci ve ViT İleri Geçişi" only="pytorch"}

<!--en:90f2d159-->
[Okuma ve İleri Geçiş]{.kicker}

<!--en:f3140bb0-->
Herhangi bir belirli yama konumunu kayırmadan $m = 36$ yama belirtecini tek bir görüntü temsilinde ortaklamak için `ViT`, $0$ indeksinin başına `self.cls_token` ekler ve $L$ bloktan sonra `X[:, 0]` dilimini okur:

<!--en:49827e40-->
$m$ yama çıktısı boyunca küresel ortalama ortaklama (`X[:, 1:].mean(dim=1)`) pratikte benzer derecede iyi çalışır; `<cls>` ise BERT modelinden miras alınan temiz bir uzlaşımdır.

<!--en:3c54726a-->
::: {.slide title="`<cls>` Okuma Belirteci ve ViT İleri Geçişi" only="jax"}

<!--en:90f2d159-2-->
[Okuma ve İleri Geçiş]{.kicker}

<!--en:f3140bb0-2-->
Herhangi bir belirli yama konumunu kayırmadan $m = 36$ yama belirtecini tek bir görüntü temsilinde ortaklamak için `ViT`, $0$ indeksinin başına `self.cls_token` ekler ve $L$ bloktan sonra `X[:, 0]` dilimini okur:

<!--en:29290362-->
$m$ yama çıktısı boyunca küresel ortalama ortaklama (`X[:, 1:].mean(axis=1)`) pratikte benzer derecede iyi çalışır; `<cls>` ise BERT modelinden miras alınan temiz bir uzlaşımdır.

<!--en:c9a0f98c-->
::: {.slide title="2B Uzamsal Konumu 1B Dizide Kodlama"}

<!--en:2f80ed13-->
[Izgaralar İçin Konumsal Kodlamalar]{.kicker}

<!--en:9df0869b-->
- **Öğrenilmiş 1B tablo (özgün ViT):** Her $k \in \{0, \dots, m\}$ tarama indeksi için serbest $\mathbf{p}_k \in \mathbb{R}^d$ vektörü; 2B ızgara topolojisini veriden keşfetmek zorundadır.

<!--en:d64d0b17-->
- **2B sinüzoidal kod:** $d/2$ boyutlu $\mathbf{s}_r$ satır kodu ile $d/2$ boyutlu $\mathbf{s}_c$ sütun kodunu birleştirir.

<!--en:f5dedde4-->
- **2B eksensel RoPE:** Sorgu/anahtar kanallarının yarısını $r$ satırına, yarısını $c$ sütununa göre döndürür (DINOv3 içinde kullanılır).

<!--en:b93b7db6-->
::: {.slide title="Optimize Edici Duyarlılığı: ViT'ler Neden AdamW Gerektirir?"}

<!--en:821003f6-->
[Optimizasyon Tarifi]{.kicker}

<!--en:8e1f839b-->
- SGD + momentum altında güvenilir biçimde eğitilen ResNet modellerinin aksine ViT'ler SGD altında belirgin biçimde daha kötü eğitilir; çünkü dikkat izdüşümleri ($\mathbf{W}_q, \mathbf{W}_k$) ile MLP katmanlarının gradyan ölçekleri birbirinden çok farklıdır.

<!--en:c6a60229-->
- **ViT tarifi:** AdamW ($\eta_{\max} = 3 \times 10^{-4}$), seçici ağırlık sönümü (yalnızca 2B/4B ağırlıklarda $\lambda = 0.05$) ve 1 dönemlik doğrusal ısınma + kosinüs sönümlemesi.

<!--en:7086b512-->
::: {.slide title="6.5M Parametreli ViT Modelimizin Fashion-MNIST Üzerinde Eğitimi"}

<!--en:14def771-->
[İlk Eğitim Çalıştırması]{.kicker}

<!--en:1e6ec4fe-->
- **Model yapılandırması:** $96 \times 96$ görüntüler, yama boyutu $p = 16$ ($m = 36$ yama), genişlik $d = 512$, MLP genişliği $d_{\text{mlp}} = 2{,}048$, $H = 8$ baş, $L = 2$ blok ($\mathbf{6.46\text{M}}$ parametre).

<!--en:f90e7eca-->
- **10 dönemlik yörünge:** Doğrulama doğruluğu, $128$ görüntülük mini yığınlardan oluşan $10$ dönemde pürüzsüzce **$\approx 89\%$** düzeyine (tohumlar genelinde $0.888\text{--}0.892$) tırmanır.

<!--en:d249e1a4-->
::: {.slide title="Eğitilmiş ViT Yama Yerleşimine Dayanır mı?"}

<!--en:9ba06f49-->
[Uzamsal Permütasyon Yoklaması]{.kicker}

<!--en:45fd7828-->
Eğitilmiş `ViT` modelinin 2B uzamsal yerleşime ne kadar güçlü bağımlı olduğunu, sınama zamanında her doğrulama görüntüsünün $36$ yamasını beş rastgele permütasyon boyunca karıştırarak (`shuffle_patches`) sınıyoruz:

<!--en:dd06c2da-->
- **Güçlü uzamsal bağımlılık ($89\% \to 25\%\text{--}45\%$):** Yamaların düştüğü yerleri karıştırmak doğruluğu kabaca **45–65 yüzde puan** düşürerek sınıflandırıcının yama konumlarına büyük ölçüde dayandığını kanıtlar.

<!--en:af71198f-->
- **Yama torbası tabanı ($\gg 10\%$ rastgele tahmin):** Karıştırılmış görüntüler bile $10\%$ şans tabanının $2.5\text{--}4.5\times$ üzerinde kalır; çünkü yerel $16 \times 16$ dokular (bot tabanları, yaka kesimleri) küresel geometri olmadan birkaç giysi sınıfını ayırt eder.

<!--en:c112abed-->
::: {.slide title="Öğrenilmiş Konum Gömmeleri 2B Izgarayı Keşfeder mi?"}

<!--en:175f74a3-->
[Konum Geometrisini Yoklama]{.kicker}

<!--en:8fe65723-->
- **$k = \max(|r - r'|, |c - c'|)$ Chebyshev ızgara uzaklığına göre kosinüs benzerliği:** Eğitilmiş $36 \times 512$ konum tablosunu sabit kodlanmış 2B sinüzoidal ızgara ve rastgele vektörlerle karşılaştırıyoruz.

<!--en:39b3df14-->
- **10 dönemden sonra belirsiz yerel yapı:** Yalnızca $k = 1$ ve $k = 5$ (karşı sınırlar) pozitif fazladan benzerlik gösterir (rastgele gürültüdeki $-0.03$ karşısında $\approx +0.05$); buna karşılık 2B sinüzoidal kod $+0.76$ değerinden $-0.46$ değerine keskin biçimde düşer.

<!--en:a39b3e9f-->
- **Neden?** 1B tarama kimliklerinden tam 2B ızgara topolojisini keşfetmek büyük veri kümeleri ve yüzlerce dönem gerektirir (Dosovitskiy vd., 2021).

<!--en:1d907085-->
::: {.slide title="Izgara Uzaklığına Göre Konum Benzerliği"}

<!--en:175f74a3-2-->
[Konum Geometrisini Yoklama]{.kicker}

<!--en:d367ee5d-->
::: {.slide title="Kontrollü Bir Karşılaştırma: ViT ve Eşleştirilmiş ResNet"}

<!--en:0663da23-->
[Deneysel Tasarım]{.kicker}

<!--en:b1718875-->
- Evrişimli tümevarımsal yanlılığı adil biçimde yalıtmak için `CompactResNet` (7 artık blok), dört deneysel eksenin tümünde `ViT` ($L = 2, d = 512, p = 16$) ile eşleşir:

<!--en:0c453e25-->
- **Özdeş bütçe:** $6.46\text{M}$ ile $6.45\text{M}$ parametre, görüntü başına $0.48$ ile $0.55\text{ GFLOPs/image}$, $96 \times 96$ Fashion-MNIST üzerinde 10 dönem ve ısınma + kosinüs sönümlemeli AdamW ($\lambda = 0.05$).

<!--en:50877f48-->
::: {.slide title="Küçük Veri Rejiminde CNN 5 Puan Öndedir"}

<!--en:436d3895-->
[ViT ve CNN Sonuçları]{.kicker}

<!--en:9111f2fe-->
- **Tutarlı 5 puanlık CNN üstünlüğü:** Her biri iki çalıştırma boyunca (tohum yayılımı en fazla yaklaşık yarım puan), `CompactResNet` **$\approx 94\%$** doğrulama doğruluğuna ulaşırken `ViT` **$\approx 89\%$** düzeyinde kalır.

<!--en:d180e70b-->
- **Daha hızlı erken yakınsama:** Yerleşik 2B yerellik ve ötelemeye eşdeğişim, CNN modeline daha 1. dönemde birkaç puanlık bir üstünlük kazandırır ve bu fark 10. döneme kadar sürer.

<!--en:cdbbe9b0-->
::: {.slide title="ViT Ne Zaman CNN'leri Geçer? Ölçek ve Ön Eğitim"}

<!--en:058a0b2b-->
[Görü İçin Ölçekleme Yasaları]{.kicker}

<!--en:7592c382-->
- **Veri kümesi ölçeği kesişimi (Dosovitskiy vd. 2021):** $10\text{M}$ görüntünün altında ResNet modelleri öndedir, ancak küresel dikkatin sabit yerel filtreleri aştığı $30\text{M}\text{--}300\text{M}$ görüntüde ViT modelleri ResNet modellerini geçer.

<!--en:2bc5aec2-->
- **Birleşik çok kipli arayüz:** ViT görüntüleri standart belirteç vektörlerine dönüştürdüğünden, görsel yamaları bir LLM veya Perceiver yeniden örnekleyicisine beslemek **sıfır mimari değişiklik** gerektirir.

<!--en:be2dcdbe-->
::: {.slide title="Kavram Kontrolü: Yama Boyutlandırma, FLOP Sayısı ve Değişmezlik"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:175ccaf7-->
Şu üç nicel soruyu adım adım çözün:

<!--en:88c71ef3-->
1. **Yama boyutunu yarıya indirme:** $96 \times 96$ boyutlu `ViT` modelimizde ($d = 512, L = 2$) yama boyutunu $p = 16$ değerinden $p = 8$ değerine yarıya indirdiğimizi varsayın. (a) $m$ yama belirteci sayısına, (b) $L$ adet `ViTBlock` katmanının parametre sayısına ve (c) görüntü başına ileri FLOP sayısına ne olur?

<!--en:c5aee1f6-->
2. **ImageNet belirteç sayısı:** $224 \times 224$ boyutlu bir ImageNet görüntüsü $p = 16$ ve $p = 8$ değerlerinde kaç $m$ yama belirteci ve baş başına kaç $m^2$ dikkat puanı üretir?

<!--en:c7c1d11e-->
3. **Sıfırlanmış konum gömmeleri:** Sınama zamanında `model.pos_embedding.zero_()` uygular ve 5 farklı rastgele `perm` permütasyonu boyunca `shuffled_accuracy(model, data, perm)` hesaplayıp karşılaştırırsanız 5 doğruluk değeri birbirinden ne kadar farklı olur?

<!--en:09b92175-->
::: {.slide title="Kavram Kontrolü: Yama Boyutlandırma, FLOP Sayısı ve Değişmezlik (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:afeed5a0-->
1. (a) Yama belirteçleri dört katına çıkar: **$m = 36 \to 144$** ($12 \times 12$ ızgara). (b) `ViTBlock` parametre sayısı ($12 L d^2$) **hiç değişmez** (ve $16 \times 16$ evrişim gövdesi $8 \times 8$ boyutuna küçüldüğü için toplam parametreler $<1\%$ azalır). (c) İleri FLOP sayısı **dört katına çıkar** ($0.48 \to 1.92\text{ GFLOPs}$).

<!--en:135cbdc3-->
2. $p = 16$ için: **$m = 14^2 = 196$ belirteç** (baş başına $38{,}416$ puan). $p = 8$ için: **$m = 28^2 = 784$ belirteç** (baş başına $614{,}656$ puan, **$16\times$ daha fazla dikkat puanı**).

<!--en:55a51afa-->
3. **Sıfır fark (kayan nokta yuvarlaması dâhilinde özdeş):** Konum gömmeleri olmadan özdikkat tam permütasyon eşdeğişkenidir ve `<cls>` okuması tam permütasyon değişmezdir.

<!--en:55f782ca-->
::: {.slide title="Özet: Görü Transformer'ları ve Evrişimli Ağlar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:19eacaf6-->
- **$p$ adım aralıklı yama gövdesi:** Blok parametrelerini ($12 L d^2$) $m$ değerinden bağımsız tutarken tek bir evrişim katmanında $(C, H, W) \to m = HW / p^2$ belirteç eşlemesini yapar.

<!--en:dcd36d6f-->
- **Uzamsal tümevarımsal yanlılık:** Konum gömmeleri olmadan ViT yamalar üzerinde permütasyon değişmezdir; sınama zamanında yamaları karıştırmak doğruluğu $89\%$ değerinden $25\%\text{--}45\%$ aralığına düşürür.

<!--en:04007229-->
- **Küçük veri ve ölçek:** Eşleştirilmiş ResNet küçük veride sıfırdan eğitimde $5\%$ öndedir; buna karşılık ön eğitimli ViT modelleri temel model ölçeğinde baskındır.
