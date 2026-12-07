<!--en:6fe17d03-->
# Diziden Diziye Öğrenme

<!--en:58851b82-->
Önceki bölümlerin dil modelleri tek bir diziyi sürdürür: metni okur ve bir sonraki belirteci tahmin eder. Birçok görev ise konumların bire bir hizalanmadığı farklı uzunluktaki bir diziyi başka bir diziye eşler: bir çevirmen İngilizce bir tümceyi okuyup Fransızca bir tümce yazar ya da bir konuşma tanıyıcı bir ses kaydını sözcüklere döker. Çeviri, sinir ağlarının 2014 yılında istatistiksel öbek tabanlı sistemlerle ilk kez boy ölçüştüğü karşılaştırma ölçütüydü :cite:`Sutskever.Vinyals.Le.2014,Cho.Van-Merrienboer.Gulcehre.ea.2014`. Mimarileri basitti: bir yinelemeli ağ kaynağı okur, ikincisi hedefi yazar ve aralarından sabit genişlikli tek bir durum vektörü geçer.

<!--en:2f5fea8f-->
Bu tasarımın tek vektörlü darboğazını aşmak için geliştirilen ardıllarıyla, yani çapraz dikkat (:numref:`chap_attention`) ve Transformer kodlayıcı-kod çözücü mimarisiyle (:numref:`sec_transformer`) daha önce karşılaşmıştınız. Öyleyse 2014 tasarımına burada neden geri dönüyoruz? Çünkü o darboğaz bu bölümün ana konusudur: izleyen bölümlerdeki her yinelemeli model geçmişini sabit boyutlu bir duruma sıkıştırır. Burada kodlayıcı-kod çözücü soyutlamasını ve standart sözcüksel çeviri ölçütlerini (`chrF` ve `BLEU`) kuruyor, ardından girdi büyüdükçe sabit boyutlu tek bir durum vektörünün ne kadar bilgi taşıyabildiğini bir dizge ters çevirme kıyaslaması üzerinde doğrudan ölçüyoruz.

<!--en:1ba44304-->
## Kodlayıcı-Kod Çözücü Soyutlaması

<!--en:5eab12a7-->
Bir diziyi değişken uzunluklu başka bir diziye eşlemek (*diziden diziye öğrenme* veya *dizi dönüştürme*) doğal olarak iki modüle ayrılır (:numref:`fig_encoder_decoder`): kaynak diziyi işleyip bir duruma özetleyen bir *kodlayıcı* ve bu durumu alıp hedefi her seferinde bir belirteç olmak üzere üreten bir *kod çözücü*. Kod çözücünün kaynak hakkında öğrendiği her şey o durumun içinden geçmek zorundadır.

<!--en:1e283721-->
![Kodlayıcı-kod çözücü mimarisi: kodlayıcı kaynak diziyi bir duruma okur ve kod çözücü bu durumdan hedef diziyi üretir.](../img/mdl-modernrnn-encoder-decoder.svg)

<!--en:8a81b761-->
Bir $x_1, \ldots, x_T$ kaynağı ve bir $y_1, \ldots, y_{T'}$ hedefi verildiğinde ($T'$ değerinin $T$ değerine eşit olması gerekmez), kod çözücü koşullu olasılığı tıpkı bir dil modeli (:numref:`sec_language-model`) gibi otoregresif olarak çarpanlarına ayırır; tek fark her çarpanın $\mathbf{c}$ kodlayıcı durumuna koşullandırılmasıdır:

<!--en:ade5b45d-->
Sağ tarafta kaynak dizinin kaybolup geriye yalnızca $\mathbf{c}$ durumunun kaldığı görülür: denklem ancak $\mathbf{c}$, kod çözücünün ihtiyaç duyacağı kaynak hakkındaki her şeyi koruyorsa geçerlidir. Eğitim sırasında gerçek önceki hedef belirteçleri besleyerek öğretici zorlama (:numref:`subsec_teacher-forcing`) altında sonraki belirteç çapraz entropisini en aza indiriyoruz; çıkarım zamanında ise kod çözücü bir dizi sonu belirteci üretene kadar kendi yaydığı belirteçleri kendisine geri besler.

<!--en:4f6adba9-->
2014 yılında iki grup bu yinelemeli tasarımı sundu. :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` istatistiksel bir çeviri sisteminin içinde öbek çiftlerini puanlamak için bir GRU kodlayıcı-kod çözücü (:numref:`sec_gru`) kullanırken, :citet:`Sutskever.Vinyals.Le.2014` tek bir vektör üzerinden birbirine bağlanan derin LSTM'lerle İngilizceden Fransızcaya uçtan uca çeviri yaptı. Özellikle Sutskever vd., çevirinin ilk sözcükleri karşılık gelen kaynak sözcüklerden yalnızca birkaç yinelemeli adım uzakta otursun diye kaynak tümceyi kodlayıcıya *tersten* besledi; bu da durumun tutmak zorunda olduğu toplam bilgi miktarını değiştirmeden gradyan yolunu kısalttı.

<!--en:428a8be0-->
Yinelemeli kodlayıcılar ve kod çözücüler daha sonra yerlerini Transformer modellerine (konuşma için Whisper :cite:`radford2023whisper` veya görsel-dil altyazılayıcıları gibi) bıraksa da kodlayıcı-kod çözücü soyutlaması kalıcı oldu. :numref:`sec_transformer` içinde değişen şey, kod çözücüye aktarılan durumun tüm kaynak için tek bir vektör yerine kaynak belirteç başına bir vektörden oluşan bir dizi haline gelmesiydi. Burada 2014'ün tek vektörlü durumunu koruyoruz; çünkü kapasite sınırı tam olarak ölçmek istediğimiz büyüklüktür.

<!--en:fdb729d2-->
## Çevirileri Puanlama

<!--en:86beb8d3-->
İnsan değerlendirmesi bir eğitim döngüsünün içinde çalıştırılamayacak kadar yavaş olduğundan, makine çevirisi modelleri bir referans çeviriye karşı sözcüksel $n$-gram örtüşmesiyle puanlanır. 2014 makaleleri BLEU raporlamıştı; günümüz değerlendirme ölçütleri onun yerine karakter düzeyinde chrF önerir :cite:`Popovic.2015,Kocmi.Federmann.Grundkiewicz.ea.2021`. Burada her ikisini de gerçekleştiriyoruz[\ ve :numref:`sec_lm_scoring` içinde yeniden kullanıyoruz]{.content-visible when-profile="staging"}.

<!--en:555b3daa-->
**chrF**, $n = 1, \ldots, 6$ dereceleri için karakter $n$-gramlarını (boşluklar ayıklanmış olarak) karşılaştırarak belirteçleme duyarlılığından kaçınır ve ortak kökler veya küçük çekim farkları için kısmi puan verir. Her $n$ derecesi için kesinlik, aday $n$-gramların referansta bulunan kesri; duyarlılık ise referans $n$-gramların adayda bulunan kesridir (tekrarlanan $n$-gramların referanstaki sayılarında kırpılması için çoklu küme kesişimi `p & r` kullanılır). $P$ ve $R$ değerlerini elde etmek üzere altı derece boyunca kesinlik ve duyarlılığın ortalamasını alan chrF, $F_\beta$ puanını hesaplar:

<!--en:861b7ddb-->
$\beta = 2$ seçildiğinde duyarlılık, kesinlikten daha yüksek ağırlık taşır.

<!--en:59397f27-->
**BLEU** :cite:`Papineni.Roukos.Ward.ea.2002`, kırpılmış sözcük $n$-gram kesinliklerini $p_n$ ($n = 1, \ldots, k$) ölçer ve kısa, yüksek kesinlikli parçaların puanı yapay olarak şişirememesi için bunların ağırlıklı geometrik ortalamasını bir *kısalık cezasıyla* çarpar:

<!--en:881910e8-->
Bir çarpım olduğundan, herhangi bir $n \le k$ derecesindeki tek bir sıfır kesinlik ($p_n = 0$) tümce düzeyindeki BLEU puanını $0$ değerine indirir. (Standart derlem düzeyindeki BLEU, $n \le 4$ derecelerini $1/4$ ile eşit ağırlıklandırır ve sıfır sayımlarının nadir olduğu tüm bir test kümesi boyunca sayımları bir araya toplar.)

<!--en:71b3c80a-->
İki ölçütün tek bir tümcede nasıl ayrıştığını görmek için bire bir kopyayı, altı sözcüğün üçüncüsünde tek bir yanlış çekim eki bulunan yakın bir tahmini ve geçerli bir yeniden ifadeyi puanlıyoruz. Altı sözcüklü bir tümcedeki her 4-gram üçüncü sözcüğe değdiğinden, yakın tahminde $p_4 = 0$ olur ve $k = 4$ ile BLEU puanını sıfıra indirirken chrF yalnızca fazladan gelen *s* harfiyle örtüşen karakter $n$-gramlarını kaybeder.

<!--en:ee3269c5-->
Yakın tahmin chrF üzerinde 0.91 ve BLEU üzerinde 0.00 puan alırken, anlamı koruyan yeniden ifade chrF üzerinde 0.67 ve BLEU üzerinde 0.00 puan alır. Her iki ölçüt de anlam yerine yüzeysel örtüşmeyi saydığından, günümüzdeki değerlendirmeler chrF ölçütünü (veya tarihsel karşılaştırmalar için derlem düzeyinde sacreBLEU :cite:`Post.2018` ölçütünü) COMET :cite:`Rei.Stewart.Farinha.ea.2020` gibi öğrenilmiş sinirsel değerlendiriciler veya LLM hakemleriyle eşleştirir.

<!--en:ae313e6e-->
## Sabit Durum Darboğazı

<!--en:80e94f5f-->
Bir girdi dizisinin ne kadarı tek bir durum vektöründen geçebilir? Doğal dil uzunluğu sözdizimsel nadirlikle karıştırdığından, durum kapasitesini :numref:`subsec_reversal-task` içindeki yapay dizge ters çevirme kıyaslamasıyla yalıtıyoruz: 16 simgelik bir alfabeden tekdüze çekilen $T$ bağımsız harften oluşan rastgele bir dizgeyi ters çevirmek. Harfler bağımsız olduğundan daha önce kodu çözülmüş harfler bir sonraki harf hakkında sıfır bilgi verir; her harf kodlayıcının son $\mathbf{c}$ durumu üzerinden geçmek zorundadır. Ters çevirme ayrıca kodlayıcının son belirtecini doğal olarak kod çözücüye ilk sırada verir ve Sutskever vd. tarafından kullanılan ters girdi sıralamasıyla örtüşür.

<!--en:614c9d24-->
Her mini yığın yeni rastgele dizgeler çeker. `Reversal`, `d2l.train_steps` için kaynak dizgeyi ve sağa kaydırılmış ters hedefi (başında bir `V` başlangıç belirteciyle) tek bir `X` tensöründe paketler.

<!--en:8dca99f6-->
Ham bit sayısında eşit olasılıklı 16 harfin her biri $\log_2 16 = 4$ bit taşır; dolayısıyla $T$ uzunluğundaki bir dizge $4T$ bit taşır ($T = 8$ için 32 bit; $T = 64$ için 256 bit). İlke olarak tek hassasiyetli 64 kayan noktalı sayı 2048 bit kaplar; bu da 512 harf için yeterli yerdir. Eğitilmiş bir GRU gerçekte 64 veya 256 kayan noktalı sayı üzerinden kaç harfi paketleyip geri açabilir?

<!--en:1ed9d7eb-->
:numref:`fig_seq2seq_details` ve :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` izlenerek, GRU kodlayıcısının son $\mathbf{c}$ durumu hem GRU kod çözücüsünü ilkler ($\mathbf{s}_0 = \mathbf{c}$) hem de her kod çözme adımında girdi gömmesine uç uca eklenir:

<!--en:a152926a-->
![Ters çevirme üzerinde açılmış bir GRU kodlayıcı-kod çözücü. Kodlayıcı kaynağı okur; son $\mathbf{c}$ durumu kod çözücüyü başlatır ve her kod çözme adımına girer. Kod çözücü bir başlangıç belirtecinin arkasına sağa kaydırılmış ters dizgeyi okur ve ters dizgeyi tahmin eder.](../img/mdl-modernrnn-seq2seq.svg)

<!--en:a4ba1544-->
:numref:`sec_transformer` ile eşleşecek biçimde $3 \times 10^{-3}$ değerinden sıfıra kosinüs sönümlemeli AdamW (`d2l.LMOptimizer` ve `d2l.train_steps`) kullanarak her modeli 128 yeni dizgeden oluşan mini yığınlar üzerinde 1000 adım boyunca eğitiyoruz. Öğretici zorlama altında 1000 yeni dizge üzerinde harf başına doğruluğu değerlendiriyoruz: harfler bağımsız olduğundan gerçek önceki belirteçleri beslemek bir sonraki hedef harf hakkında hiçbir bilgi sızdırmazken erken kod çözme hatalarının durum kapasitesi ölçümünü bulandırmasını önler.

<!--en:b890c9bd-->
$T \in \{8, 16, 32, 64\}$ uzunlukları boyunca 64 ve 256 durum genişlikleri için ikişer rastgele tohum çalıştırıyoruz (şans doğruluğu $1/16 \approx 0.06$ düzeyindedir).

<!--en:e7fbab9a-->
64 genişlikte doğruluk $T = 8$ için 0.99 düzeyinden $T = 16$ için yaklaşık 0.73 ve $T = 64$ için 0.26–0.27 düzeyine düşer. Durum genişliğini dört katına, yani 256 değerine çıkarmak $T = 16$ boyunca doğruluğu 0.99 düzeyinde tutar ve $T = 64$ uzunluğunda harflerin yaklaşık yarısını kurtarır. Yine de etkin kapasite ham kayan nokta bitlerinin küçük bir kesridir: $T = 16$ uzunluğunda dizge yalnızca 64 bit taşır (64 genişlikte durum sayısı başına 1 bit), ancak harflerin dörtte biri kaybolur. Üstelik durum genişliğini dizi uzunluğuyla orantılı ölçeklemek bile zemin kaybeder (64 genişlikte $T = 8$ doğruluğu 0.99 düzeyine ulaşırken, 256 genişlikte $T = 32$ yaklaşık ~0.80 düzeyinde kalır); çünkü ağın erken harfleri doğrusal olmayan yinelemeli güncellemelerden oluşan daha uzun bir zincir boyunca da yayması gerekir.

<!--en:0cca73db-->
Sinirsel makine çevirisi 2014 yılında bire bir aynı darboğaza çarptı :cite:`Cho.Van-Merrienboer.Bahdanau.ea.2014` ve bu durum :citet:`Bahdanau.Cho.Bengio.2014` ekibini kod çözücünün her kodlayıcı durumuna geri dönüp bakabilmesi için çapraz dikkati sunmaya yöneltti (:numref:`sec_attention-scoring-functions`, :numref:`sec_transformer`); böylece girdi uzunluğuyla doğrusal büyüyen bir önbellek pahasına 12 uzunluğundaki ters çevirme görevi 300 adım içinde eksiksiz çözüldü. Bu bölümün geri kalanı tamamlayıcı yolu araştırır: sabit boyutlu bir durumu korumak, onu paralel eğitilebilir kılmak, bir vektörden anahtar–değer matris belleğine genişletmek ve son olarak küçük bir oranda dikkat katmanıyla birleştirmek.

<!--en:30ac03ff-->
## Özet

<!--en:57460646-->
Kodlayıcı-kod çözücü mimarisi, kaynağı bir $\mathbf{c}$ kodlayıcı durumuna özetleyip otoregresif bir kod çözücüyü $\mathbf{c}$ üzerine koşullandırarak değişken uzunluklu bir kaynak diziyi değişken uzunluklu bir hedef diziye eşler. Çeviri kalitesi yaygın olarak karakter $n$-gram örtüşmesi (chrF) veya kısalık cezalı sözcük $n$-gram kesinliği (BLEU) ile ölçülür ve öğrenilmiş anlamsal ölçütlerle desteklenir. Yapay dizge ters çevirmede sabit genişlikli tek bir GRU durum vektörü dizi uzunluğu büyüdükçe hızla bozulur, durum koordinatı başına bir etkin bitten çok daha az bilgi saklar ve hem dikkat mekanizmalarına hem de bu bölümün geri kalanında geliştirilen yapılandırılmış yüksek kapasiteli yinelemeli durumlara zemin hazırlar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:f2ca1f07-->
1. **chrF karşısında BLEU.** $k = 1, 2, 3, 4$ için `bleu` fonksiyonuyla yakın tahmini ve yeniden ifadeyi puanlayın ve her değeri $n$-gram sayımlarından açıklayın. Ardından chrF ile BLEU'nun herhangi bir yönde mümkün olduğunca fazla ayrıştığı bir aday tümce kurun ve adayın her ölçütün hangi özelliğinden yararlandığını açıklayın.

<!--en:7eaba032-->
1. **Durum üzerinden geçen bitler.** Bu bölümün sayma argümanı, her biri $b$ bitlik $N$ sayıdan oluşan bir durumun en fazla $2^{Nb}$ değer alabileceğini söyler.
    1. 16 harflik bir alfabe üzerindeki $T$ harfli her dizgeyi hatasız ters çevirmenin $Nb \ge 4T$ gerektirdiğini gösterin.
    1. $p$, bu bölümde olduğu gibi doğru önceki harfler girdi olarak verildiğinde ölçülen kod çözücünün harf başına doğruluğu olsun. Fano eşitsizliğini (:numref:`subsec_mdl-fano`) ve karşılıklı bilginin zincir kuralını kullanarak, $H_\textrm{b}$ bit cinsinden ikili entropi olmak üzere dizge hakkında en az $T\,(4 - H_\textrm{b}(1 - p) - (1 - p)\log_2 15)$ bitin $\mathbf{c}$ üzerinden geçtiğini gösterin.
    1. Tablonun her hücresi için bu sınırı hesaplayın ve $32N$ ile karşılaştırın. Eğitilmiş kodlayıcı sayı başına kaç bit kullanır ve bu sayı $T$ uzunluğuna bağlı mıdır?
    1. 64 genişlikli modeli her uzunlukta dört kat daha uzun süre eğitin. En çok hangi uzunluklar kazanç sağlar ve uzunlukla birlikte görülen düşüş ortadan kalkar mı? Yanıtınız sınırı durumun mu yoksa eğitimin mi belirlediği konusunda ne söyler?

<!--en:37702c16-->
1. **Sutskever'in hilesini geri alma.** Ters çevirme görevimiz, kaynağı ters çevirmenin Sutskever vd. ekibine kazandırdığı düzene zaten sahiptir: yazılacak ilk harf okunan son harftir. Kaynağı kodlayıcıya tersten besleyerek bunu geri alın; böylece kod çözücü dizgeyi kodlayıcının okuduğu sırayla kopyalamak zorunda kalsın.
    1. Her harf için ters çevirmede ve kopyalamada okunması ile yazılması arasındaki adımları sayın. Ortalama olarak hangi görev bağımlılıklar daha kısadır ve en kısa tekil bağımlılık hangisindedir?
    1. Her iki görevi 64 genişlikte ve $T = 16$ uzunluğunda eğitin; genel doğruluğu ve her çıktı konumundaki doğruluğu ölçün. Hangi görevi öğrenmek daha kolaydır? Yanıt, :citet:`Sutskever.Vinyals.Le.2014` çalışmasının kaynağı ters çevirme argümanıyla uyuşur mu?

<!--en:220d0aa1-->
1. **Her adımda bağlam.** $\mathbf{c}$ bağlamını kod çözücüye her adımda bir girdi olarak değil, Sutskever vd. gibi yalnızca başlangıç durumu olarak aktarın. Bu değişiklik her uzunluktaki doğrulukları nasıl etkiler ve bağlamı tekrarlamak küçük bir modele neden yardımcı olabilir?

<!--en:b9b75206-->
[Tartışmalar](https://d2l.discourse.group/t/1062)

<!--en:28d28eff-->
[Tartışmalar](https://d2l.discourse.group/t/18022)

<!--en:8a96e8a4-->
Diziden diziye öğrenme ve sabit durum darboğazı<br>**kodlayıcı-kod çözücü soyutlaması · chrF ve BLEU puanlaması · dizge ters çevirme · etkin bit kapasitesi**

<!--en:3b0ea163-->
::: {.slide title="Tek Akışlı Tahminden Dizi Dönüştürmeye"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:1069d597-->
- **Hizalanmamış dönüştürme:** Çeviri, konuşma tanıma ve özetleme, $T' \neq T$ ve monoton olmayan yeniden sıralamayla $x_{1:T}$ kaynağını $y_{1:T'}$ hedefine eşler.

<!--en:a3f0445e-->
- **2014 darboğaz tasarımı:** Bir kodlayıcı RNN $x_{1:T}$ dizisini tek bir sabit $\mathbf{c} \in \mathbb{R}^d$ vektörüne sıkıştırır ve bir kod çözücü RNN buradan $y_{1:T'}$ üretir.

<!--en:45b4a084-->
- **Neden ölçüyoruz:** Tek bir yinelemeli vektörün tam bit kapasitesini niceler.

<!--en:fe6d59cb-->
::: {.slide title="Kodlayıcı-Kod Çözücü Mimarisi"}

<!--en:a44094ec-->
[Mimari Soyutlama]{.kicker}

<!--en:0859368c-->
- **Kodlayıcı modülü:** Keyfi $T$ uzunluğundaki $x_1, \ldots, x_T$ kaynak belirteçlerini işler ve sabit boyutlu bir $\mathbf{c}$ özet durumu üretir.

<!--en:e9bede1f-->
- **Kod çözücü modülü:** $\mathbf{c}$ durumunu alır ve bir dizi sonu belirteci yayana kadar her seferinde bir adım olmak üzere $y_1, \ldots, y_{T'}$ hedef belirteçlerini üretir.

<!--en:09099778-->
**Bilgi darboğazı değişmezi:** Kod çözücünün kaynak dizi hakkında bildiği her şey $\mathbf{c}$ durumu üzerinden geçmek zorundadır.

<!--en:453e60b0-->
::: {.slide title="Koşullu Otoregresif Bir Model Olarak Kod Çözücü"}

<!--en:8ce8ef8f-->
[Olasılıksal Gösterim]{.kicker}

<!--en:fa83f982-->
- **Yeterli istatistik varsayımı:** Yalnızca $\mathbf{c}$ durumu, $y_{1:T'}$ tarafından ihtiyaç duyulan her kaynak ayrıntısını koruduğunda geçerlidir.

<!--en:d5d63c30-->
- **Eğitim ve çıkarım:** Gerçek önekler üzerinde **öğretici zorlama** aracılığıyla paralel eğitilir; `<eos>` belirtecine kadar otoregresif olarak çözülür.

<!--en:739a7c01-->
::: {.slide title="2014 Sinirsel Makine Çevirisi Atılımı"}

<!--en:589b5289-->
[Tarihsel Bağlam]{.kicker}

<!--en:6f509bf6-->
- **Cho vd. ve Sutskever vd. (2014):** Tek bir $\mathbf{c}$ vektörü üzerinden GRU öbek puanlamasını ve 4 katmanlı LSTM İngilizce$\to$Fransızca çevirisini sundu.

<!--en:a32e041f-->
- **Kaynağı ters çevirme hilesi:** $x_T, \ldots, x_1$ beslemek $x_1$ ile $y_1$ belirteçlerini yan yana getirerek başlangıç gecikmesini $T+1$ adımdan $2$ adıma indirdi.

<!--en:e89313f7-->
- **20 sözcük duvarı:** Tümceler $20$–$30$ sözcüğü aştığında kalite yine de çöktü.

<!--en:e6ac03a7-->
::: {.slide title="Sözcüksel Değerlendirme: Karakter N-Gram F Puanı (chrF)"}

<!--en:7802915d-->
[Çeviri Ölçütleri]{.kicker}

<!--en:5e5aaf70-->
- **Karakter $1\ldots 6$-gramları:** Boşlukları ayıklar ve karakter alt dizgelerini sayarak belirteçleyici duyarlılığı olmadan ortak kökleri ödüllendirir.

<!--en:6541414b-->
- **Duyarlılık ağırlıklı ($\beta = 2$):** Aday sayımlarını referans sayımlarında kırpar (`p & r`) ve duyarlılığa kesinliğin $4\times$ katı ağırlık verir.

<!--en:2a44d986-->
::: {.slide title="Sözcük N-Gram Kesinliği ve Kısalık Cezası (BLEU)"}

<!--en:7802915d-2-->
[Çeviri Ölçütleri]{.kicker}

<!--en:8df5a05b-->
- **Kısalık cezası (BP):** 1-gram kesinliğini yapay olarak yükselten aşırı kısa adayları üstel olarak cezalandırır.

<!--en:b871abac-->
- **Sıfır eşleşme kırılganlığı:** Tek bir $p_n = 0$ değeri tümce düzeyindeki BLEU çarpımının tamamını $0$ düzeyine çökertir.

<!--en:31a6cb4f-->
::: {.slide title="Tuzak: Tümce Düzeyinde BLEU Sıfırları ve Yeniden İfadeler"}

<!--en:0096d524-->
[Ölçüt Hata Kipleri]{.kicker}

<!--en:3663512c-->
6 sözcüklü referans tümce üzerinde `chrF` ve tümce düzeyinde `BLEU` ($k = 4$) karşılaştırması:
`'we will visit our grandparents tomorrow'`

<!--en:8df77fa6-->
- **Yakın tahmin (3. sözcükte `'visits'`):** 6 sözcüklü bir tümcede yalnızca üç sözcük 4-gramı vardır (`1..4`, `2..5`, `3..6`) ve *her biri* 3. sözcüğü içerir; dolayısıyla $p_4 = 0$ olması BLEU puanını **$0.00$** düzeyine çökertirken `chrF` dengeli biçimde **$0.91$** puan verir.

<!--en:c6a4c725-->
- **Anlamsal yeniden ifade (`'are going to see'`):** BLEU üzerinde **$0.00$** ve `chrF` üzerinde **$0.67$** puan alır; yani dilbilgisi açısından hatalı yakın tahminden daha düşüktür.

<!--en:31a4b1ae-->
Karakter düzeyinde `chrF` (veya derlem düzeyinde `sacreBLEU`) ölçütünü COMET veya LLM hakemleri gibi öğrenilmiş anlamsal değerlendiricilerle eşleştirin.

<!--en:95cfadfa-->
::: {.slide title="Rastgele Dizge Ters Çevirmeyle Durum Kapasitesini Yalıtma"}

<!--en:da06fac8-->
[Darboğaz Deneyi]{.kicker}

<!--en:5a780f3c-->
- **Tekdüze bağımsız özdeş dağılımlı dizgeler ($V = 16$):** Rastgele $T$ harfi ($4\text{ bits/letter}$) ters çevirmek tüm $4T$ biti $\mathbf{c} \in \mathbb{R}^d$ üzerinden geçmeye zorlar.

<!--en:90b7eff0-->
- **Sıfır dil modeli kısayolu:** Daha önce kodu çözülen $y_{<t'}$ harfleri $y_{t'}$ hakkında sıfır karşılıklı bilgi verir.

<!--en:aca19258-->
- **En uygun başlangıç sıralaması:** Son girdi $x_T$ ilk olarak yayılır ($y_1 = x_T$), buna karşılık $x_1$ belirtecinin $2T$ adım boyunca korunması gerekir.

<!--en:1fd21ff3-->
::: {.slide title="Dizge Ters Çevirmede Açılmış GRU Kodlayıcı-Kod Çözücü"}

<!--en:1201dc49-->
[Model Mimarisi]{.kicker}

<!--en:a0c915d1-->
- Cho vd. (2014) izlenerek kodlayıcının son $\mathbf{c} \in \mathbb{R}^d$ durumu hem GRU kod çözücüsünü ilkler ($\mathbf{s}_0 = \mathbf{c}$) hem de kod çözücü yalnızca $\mathbf{c}$ durumunu hatırlamak için durum kapasitesi harcamak zorunda kalmasın diye her $t'$ kod çözme adımında belirteç gömmesine uç uca eklenir.

<!--en:fd2a4ffc-->
::: {.slide title="Bilgi Kuramsal Kapasite ve Öğrenilmiş Paketleme"}

<!--en:a8009656-->
[Bit Sayma Analizi]{.kicker}

<!--en:cbb7359d-->
- **Ham donanım bitleri ve dizge entropisi:** $d = 64$ boyutlu bir `float32` vektörü $2{,}048$ ham bit tutarken, $T \in \{8, 16, 64\}$ harf yalnızca $32, 64, 256$ bit gerektirir (kayan noktalı sayı başına $0.5$ ile $4.0$ bit).

<!--en:73cd036c-->
- **Öğretici zorlamalı sınama:** Biriken üretim hataları olmadan gradyan inişinin $\mathbf{c}$ içine gerçekte kaç bit paketlediğini ölçer.

<!--en:28518481-->
::: {.slide title="Uzunluklar ve Genişlikler Boyunca Deneysel Durum Kapasitesi"}

<!--en:51ab32f2-->
[Ters Çevirme Kıyaslama Sonuçları]{.kicker}

<!--en:ed030305-->
$1{,}000$ AdamW adımından sonra $1{,}000$ yeni dizge üzerinde öğretici zorlamalı harf başına doğruluk (yığın boyutu $128$, hücre başına iki tohum; rastgele tahmin $= 1/16 \approx 0.06$):

<!--en:55e06ecb-->
::: {.slide title="Eğitilmiş Yinelemeli Durumlar Neden Kayan Nokta Başına 1 Bitten Az Paketler?"}

<!--en:bc40f265-->
[Darboğazı Yorumlama]{.kicker}

<!--en:8773da3c-->
Ters çevirme kapasitesi tablosundan üç nicel bulgu öne çıkar:

<!--en:ab86072d-->
- **0.5 bit/kayan nokta sonrasında keskin düşüş:** $d = 64$ genişliğinde doğruluk $T = 8$ ($0.5\text{ bits/float}$) için **$0.99$** düzeyinden $T = 16$ ($1\text{ bit/float}$) için **$0.72\text{--}0.74$** ve $T = 64$ ($4\text{ bits/float}$) için **$0.26\text{--}0.27$** düzeyine düşer.

<!--en:9cb80a0d-->
- **Daha geniş durum eğriyi sağa kaydırır:** Durum genişliğini $d = 256$ değerine dört kat büyütmek $T = 16$ uzunluğunda **$0.99$** doğruluğu korur ve $T = 64$ uzunluğunda harflerin yaklaşık yarısını ($0.50$–$0.51$) kurtarır.

<!--en:87372511-->
- **Orantılı genişlik ölçeklemesi yine zemin kaybeder:** Durum sayısı başına harf oranı sabit tutulduğunda ($T/d = 1/8$), $d = 64$ genişliğinde $T = 8$ modeli $0.99$ doğruluğa ulaşırken, $d = 256$ genişliğinde $T = 32$ modeli $\sim 0.80$ düzeyine düşer; çünkü erken karakterlerin $4\times$ kat daha fazla doğrusal olmayan GRU geçişinden sağ çıkması gerekir.

<!--en:1742d396-->
::: {.slide title="Tek Vektörlü Darboğazdan İki Çıkış Yolu"}

<!--en:b55f05af-->
[Mimari Yol Ayrımı]{.kicker}

<!--en:4dd601f2-->
- **Yol 1, çapraz dikkat (§{num:chap_transformers}):** $O(T)$ bellek maliyetiyle tam dinamik arama için tüm $T$ adet $[\mathbf{h}_1, \ldots, \mathbf{h}_T]$ kodlayıcı durumunu korur.

<!--en:4d4d8d7b-->
- **Yol 2, yapılandırılmış ve matris durumlar (§§{sec_linear-recurrence}–§{num:sec_hybrids}):** Paralel doğrusal taramalara, $d_v \times d_k$ dış çarpım anahtar–değer matrislerine, delta kuralı silmesine ve seyrek 3:1 dikkat melezlerine yükselterek $O(1)$ çıkarım durumunu korur.

<!--en:1d07be5f-->
::: {.slide title="Kavram Kontrolü: N-Gram Ölçütleri ve Durum Bit Bütçeleri"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:d3534d8c-->
Anlayışınızı şu üç soruyla sınayın:

<!--en:eaae61c9-->
1. Altı sözcüğünden beşi doğru olduğu halde $k = 4$ ile tümce düzeyinde BLEU, altı sözcüklü yakın tahmin *we will visits our grandparents tomorrow* tümcesine neden tam olarak $0.0$ verir?

<!--en:0786d398-->
2. Kodlayıcı durumu $\mathbf{c}$ vektörünün kapasitesini ölçerken dizge ters çevirme doğruluğunu neden öğretici zorlama altında değerlendiriyoruz?

<!--en:465ff839-->
3. $64$ genişlikli bir kodlayıcı $16$ harfli bir alfabe üzerinde $T = 8$ uzunluğundaki rastgele dizgelerde $100\%$ ters çevirme doğruluğuna ulaşıyorsa, durum koordinatı başına kaç etkin bit iletir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:a282c88f-->
1. Altı sözcüklü bir tümcenin her sözcük 4-gramı 3. sözcüğü içerir; dolayısıyla hatalı *visits* sözcüğü eşleşen hiçbir 4-gram bırakmaz ve $p_4 = 0$ çarpımı sıfırlar.

<!--en:3a57eec0-->
2. Serbest çalışan kod çözmede $t'=1$ adımındaki tek bir yanlış belirteç kod çözücünün yinelemeli yörüngesini kaydırır ve sonraki adımları bozar; rastgele harfler bağımsız olduğundan öğretici zorlama $y_{t'}$ hakkında sıfır bilgi sızdırırken $\mathbf{c}$ durumunun ne içerdiğini yalıtır.

<!--en:93f8978d-->
3. Her harf $\log_2 16 = 4$ bit taşır; dolayısıyla $8$ harf $64$ kayan noktalı sayı boyunca $32$ bit taşır: $32$ ham bit içinden **$0.5\text{ effective bits per float}$**.

<!--en:67fc34a4-->
::: {.slide title="Özet: Diziden Diziye Öğrenme ve Kapasite"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:48b1e2c3-->
| Bileşen / kavram | Matematiksel biçim | Temel özellik / sınırlama |

<!--en:b6e62c2c-->
| **Kodlayıcı** | $\mathbf{c} = f_{\text{enc}}(x_1, \ldots, x_T) \in \mathbb{R}^d$ | Değişken uzunluklu kaynağı sabit boyutlu $\mathbf{c}$ vektörüne sıkıştırır |

<!--en:7e20f4e1-->
| **Otoregresif kod çözücü** | $\prod_{t'=1}^{T'} P(y_{t'} \mid y_{<t'}, \mathbf{c})$ | $\mathbf{c}$ durumunun hedefin ihtiyaç duyduğu tüm kaynak bilgisini koruduğunu varsayar |

<!--en:9188f53d-->
| **chrF ölçütü** | Karakter $1\ldots 6$-gramları üzerinde $F_2 = \frac{5PR}{4P + R}$ | Çekim eklerine ve belirteçlemeye dayanıklıdır; kısmi kök örtüşmesini ödüllendirir |

<!--en:9b9ab70b-->
| **BLEU ölçütü** | $\exp(\min(0, 1 - \ell_{\text{ref}}/\ell_{\text{cand}})) \prod_{n=1}^k p_n^{w_n}$ | Herhangi bir $p_n = 0$ olduğunda tümce düzeyinde geometrik çarpım $0$ değerine çöker |

<!--en:f9a6bfdb-->
| **Sabit vektör darboğazı** | $d$ kayan noktalı sayıda rastgele dizgenin $4T$ biti | Eğitilmiş GRU $< 1\text{ bit/float}$ paketler ($d=64$ iken $T=8 \to 64$ boyunca $0.99 \to 0.26$) |

<!--en:9bd260f2-->
| **Mimari çözümler** | Çapraz dikkat ($O(T)$ önbellek) ve matris durumu ($O(1)$) | Dikkat tüm belirteçleri saklar; §{sec_linear-recurrence}–§{num:sec_hybrids} hızlı ve yüksek kapasiteli durumlar kurar |
