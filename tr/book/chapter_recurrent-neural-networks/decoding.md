<!--en:7d2738dd-->
# Kod Çözme ve Üretim

<!--en:08fb384c-->
Bu bölümde şimdiye kadar dil modellerini yalnızca bir sonraki belirtece ne kadar iyi olasılık atadıklarına göre değerlendirdik. Oysa metin *üretmek* için modelin her adımda tahmin ettiği dağılımdan somut bir belirteç de seçmesi gerekir ve bu karar beklenenden çok daha önemlidir; çünkü farklı seçim kuralları bire bir aynı modelin çarpıcı biçimde farklı metinler üretmesine yol açar. :numref:`sec_rnn-scratch` içinde en basit kuralın yetersiz kaldığını görmüştük: her adımda açgözlü biçimde en olası tek belirteci seçmek üreticiyi hızla tekrarlı döngülere hapseder. Öyleyse sonraki belirteç dağılımlarını akıcı metne nasıl dönüştürmeliyiz?

<!--en:783cf422-->
Sonraki belirteç dağılımlarından oluşan bir diziyi çıktı belirteçlerine dönüştüren algoritmaya *kod çözme* adı verilir :cite:`Graves.2013,Holtzman.Buys.Du.ea.2020` ve kod çözme stratejileri iki ana aileye ayrılır. *Enbüyütme* algoritmaları model altında ortak olasılığı yüksek bir çıktı dizisi ararken, *örnekleme* algoritmaları dağılımın güvenilmez kuyruğunu yeniden biçimlendirdikten veya budadıktan sonra her belirteci stokastik olarak çeker. Aşağıda her iki aileyi sırasıyla geliştiriyor ve karşılaştırıyoruz. Hepsinden önemlisi, her kod çözme kuralı dil modeliyle yalnızca sonraki belirteç dağılımı üzerinden etkileşime girer; dolayısıyla burada kurduğumuz algoritmalar ister bir RNN, ister bir durum uzayı modeli, ister bir Transformer olsun herhangi bir otoregresif dil modeline değiştirilmeden uygulanır.

<!--en:bb75ee22-->
## Kod Çözme Problemi

<!--en:e8bcff04-->
Eğitilmiş bir dil modeli sonraki belirteç koşullu dağılımlarını sağlar: herhangi bir $x_{<t} = x_1, \ldots, x_{t-1}$ öneki verildiğinde $P(x_t \mid x_{<t})$ çıktısını üretir ve olasılığın zincir kuralına göre (:numref:`sec_sequence`) bu koşullu olasılıklar herhangi bir tam dizinin ortak olasılığını $P(x_1, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$ aracılığıyla tanımlar.

<!--en:1d6d7b00-->
Kod çözme bunun ters problemini ortaya koyar: bu koşullu olasılıklar verildiğinde hangi diziyi yaymalıyız? İlk bakışta *en olası* diziyi bulmak apaçık hedef gibi görünür, ancak tam enbüyütme hesaplama açısından tamamen olanaksızdır. Bir $\mathcal{V}$ sözcük dağarcığı ve $T$ ufku üzerinde $|\mathcal{V}|^T$ olası devam dizisi vardır; 1027 belirteçlik sözcük dağarcığımız ve 50 belirteçlik bir devam için $1027^{50} > 10^{150}$ aday bulunur ve bu sayı tek tek sayılabilecek her şeyin çok ötesindedir. Bu nedenle uygulamadaki her kod çözücü, her adımda hangi önekleri koruyacağına karar vererek arama ağacının yalnızca küçücük bir dilimini keşfetmek zorundadır.

<!--en:2c25784d-->
Tam arama yapılabilir olsaydı bile en yüksek olasılıklı tek dizi çoğu zaman istediğimiz şey *değildir*. Bir görev konuşmayı yazıya dökmek veya teknik bir tümceyi çevirmek gibi yalnızca dar bir doğru çıktı bandına izin verdiğinde yüksek olasılıklı bir dizi aramak iyi sonuç verir. Buna karşılık diyalog veya yaratıcı yazarlıkta olduğu gibi çok sayıda devam dizisi eşit derecede geçerli olduğunda her bir devam dizisi zorunlu olarak çok küçük bir olasılık kütlesi taşır; çünkü iyi ayarlanmış bir model olasılığı pek çok makul yörüngeye yayar. Modeli en olası tek yolu seçmeye zorlamak bu doğal çeşitliliği yok ederken, örnekleme doğrudan öğrenilmiş dağılımdan çekim yaparak çeşitliliği korur.

<!--en:020919dc-->
:numref:`fig_decoding-taskmap` kod çözme stratejilerini bu ayrıma göre düzenler. Enbüyütme yöntemleri (açgözlü kod çözme ve ışın arama) az sayıda geçerli çıktısı olan kısıtlı görevler için standart seçim olmayı sürdürürken, sıcaklık ölçeklemesi veya budamayla güçlendirilmiş örnekleme yöntemleri açık uçlu üretim için varsayılan yaklaşımdır.

<!--en:9442431c-->
![İki kod çözme kuralı ailesi. Yüksek olasılıklı dizileri aramak kabul edilebilir çıktısı az olan görevlere uygundur; örnekleme ise açık uçlu üretimde çeşitliliği korur.](../img/mdl-rnn-decoding-taskmap.svg)

<!--en:2dec320f-->
### Kod Çözülecek Model

<!--en:2949d534-->
Deneylerimiz için :numref:`sec_rnn-concise` içindeki özlü RNN dil modelini kullanıyoruz: 512 boyutlu gömmeler, 128 gizli birim, hem gömmeler hem de gizli durumlar üzerinde seyreltme ve *The Time Machine* eserinin 1027 BPE belirteci üzerinde bir çıktı katmanı. `d2l.TimeMachine` içinden 32 belirteçlik eğitim ve doğrulama pencerelerini yükleyerek başlıyoruz.

<!--en:534b9908-->
Ardından $d = 512$, $h = 128$, seyreltme ve `lr=4` öğrenme oranıyla özlü yinelemeli hücre `d2l.RNN` ve dil modeli `d2l.RNNLM` nesnelerini kuruyoruz.

<!--en:411f46c6-->
`model` nesnesini `gradient_clip_val=1` gradyan kırpmasıyla 10 dönem boyunca eğitmek, *The Time Machine* üzerinde 60 yakınında bir doğrulama şaşkınlığı üretir.

<!--en:366c915e-->
Bu bölümdeki her kod çözme algoritması, dil modeline o ana kadarki önek belirteç kimliklerini alıp sonraki belirteç logitlerinden oluşan 1 boyutlu bir NumPy vektörü döndüren modelden bağımsız tek bir `step_fn(ids)` arayüzü üzerinden erişir. Yalın NumPy dizileri döndürmek her kod çözücüyü dört çerçevenin tamamı için bir kez yazmamızı sağlar ve açık bir gizli durumu dışarıda bırakmak bilinçli bir tercihtir: ister yinelemeli ister Transformer olsun her otoregresif model bu imzaya bire bir uyar.

<!--en:24cee4d5-->
`jit_compile=True` ile `tf.function` ileri geçişi her girdi şekli için bir kez XLA ile derler; bu nedenle her öneki sıfır dolgusuyla 32 belirtecin katına tamamlıyor ve yalnızca birkaç şekil derliyoruz. Ağ diziyi soldan sağa okuduğu için dolgu, okuduğumuz konum olan son gerçek konumdaki logitleri değiştirmez.

<!--en:780a38f6-->
`nnx.jit` ileri geçişi her girdi şekli için bir kez derler; bu nedenle her öneki sıfır dolgusuyla 32 belirtecin katına tamamlıyor ve yalnızca birkaç şekil derliyoruz. Ağ diziyi soldan sağa okuduğu için dolgu, okuduğumuz konum olan son gerçek konumdaki logitleri değiştirmez.

<!--en:d0f0069b-->
Bunun ödünleşimi verimliliktir: her çağrı yalnızca tek bir logit vektörü çıkarmak için ağı *tüm* önek boyunca yeniden değerlendirir. Bir RNN için bu ek iş önlenebilir niteliktedir; bölümün sonunda bunun hesaplama maliyetine geri döneceğiz.

<!--en:820462cc-->
## Açgözlü Kod Çözme

<!--en:9b9bef28-->
Olası en basit kod çözücü her adımda koşullu olasılığı en yüksek olan tek belirtece bağlanır:

<!--en:b61727ba-->
Öneki puanlayın, argmax değerini seçin, sona ekleyin ve tekrarlayın. Açgözlü kod çözme üretilen belirteç başına yalnızca bir model değerlendirmesi gerektirir ve tamamen gerekircidir; aynı önek her zaman bire bir aynı devam dizisini verir. Aşağıdaki `show` yardımcısı belirteç kimliklerini tırnak içinde bir dizgeye çözer, satır sonlarını `\n` olarak gösterir ve yazdırılamayan baytları `U+FFFD` ile değiştirir.

<!--en:6afb7af1-->
Tıpkı :numref:`sec_rnn-scratch` içinde olduğu gibi her iki devam dizisi de hızla tekrarlı döngülere çöker. Açgözlü kod çözmenin yapısında iki zayıflık vardır. Birincisi *uzağı görememedir* (myopia): yerel olarak en iyi seçimleri arka arkaya dizmek küresel olarak en iyi diziyi vermek zorunda değildir. Modelin ilk belirteç olasılıklarını $P(A) = 0.5$ ve $P(B) = 0.4$ olarak atadığını, ardından $A$ sonrasında belirsiz bir ikinci adım (en yüksek devam olasılığı $0.3$), ancak $B$ sonrasında oldukça emin bir adım (en yüksek olasılık $0.9$) geldiğini varsayalım. Açgözlü kod çözme anında $A$ seçimine bağlanır ve $0.5 \times 0.3 = 0.15$ ortak olasılığıyla tamamlayarak $0.4 \times 0.9 = 0.36$ olasılıklı çok daha olası $B$ başlangıçlı diziyi kaçırır (:numref:`fig_greedy-myopia`).

<!--en:fb320ca7-->
![İki adımlı bir örnek üzerinde açgözlü kod çözmenin uzağı görememesi. Açgözlü kod çözme daha olası ilk belirteç olan $A$ dalını seçer ve $0.5 \times 0.3 = 0.15$ bileşik olasılıklı $AC$ dizisiyle biter. Hiç keşfetmediği $B$ üzerinden geçen yol ise $0.4 \times 0.9 = 0.36$ değerine ulaşır.](../img/mdl-rnn-greedy-myopia.svg)

<!--en:3cd4f59e-->
İkinci zayıflık tekrarın kendisidir. Açgözlü kod çözme her adımda kendi gerekirci argmax çıktısını yinelemeye geri beslediğinden bir sonraki gizli durum mevcut durumun gerekirci bir fonksiyonudur; yörünge bir çekici çevrime düştüğünde onu oradan çıkaracak hiçbir rastgelelik yoktur. Üstelik bu yalnızca küçük RNN modelimize özgü bir tuhaflık da değildir: :citet:`Holtzman.Buys.Du.ea.2020`, bin kat daha büyük dil modellerinde bire bir aynı *sinirsel metin yozlaşmasını* göstererek açık uçlu metinde olabilirlik enbüyütmesinin tutarlı biçimde insan yazısına hiç benzemeyen tekrarlı ve yavan metinler ürettiğini ortaya koydu.

<!--en:38fbc93f-->
## Işın Arama

<!--en:fefe0f47-->
Açgözlü kod çözme anında tek bir yola bağlanırken ve tam arama olası her yolu korurken, *ışın arama* tek bir hiperparametreyle, yani *ışın genişliği* $w$ ile parametrelendirilen kontrollü bir orta yol kurar. Işın arama her adımda en yüksek puanlı $w$ öneki canlı tutar. En olası $w$ ilk belirteçten başlayarak izleyen her adım hayatta kalan her öneki sözcük dağarcığı boyunca genişletir, tüm $w \cdot |\mathcal{V}|$ aday uzantıyı birikimli log-olasılıklarıyla puanlar ve yeniden en iyi $w$ diziye budar. $w = 1$ seçmek açgözlü kod çözmeyi geri verirken, hiçbir adayın budanmayacağı kadar büyük bir $w$ seçmek tam aramayı geri verir.

<!--en:831a3bd7-->
![Beş belirteçlik bir sözcük dağarcığı üzerinde ışın genişliği 2 olan ışın arama. Her adımda hayatta kalan her önek tüm sözcük dağarcığı üzerinde genişletilir ve yalnızca en yüksek puanlı iki önek korunur; burada korunanlar önce $A$ ve $C$, ardından $AB$ ve $CE$, sonra da $ABD$ ve $CED$ dizileridir.](../img/mdl-rnn-beam-tree.svg)

<!--en:eaf1d5c2-->
:numref:`fig_beam-search`, beş belirteçlik bir $\mathcal{V} = \{A, B, C, D, E\}$ sözcük dağarcığı üzerinde üç adım boyunca $w = 2$ ile ışın aramayı gösterir (paylaşılan istem gösterimden çıkarılmıştır). En olası iki ilk belirtecin $A$ ve $C$ olduğunu varsayalım. Adım 2'de tüm on $x' \in \mathcal{V}$ uzantısını puanlarız:

<!--en:da32bd52-->
ve en iyi ikisini, diyelim ki $AB$ ve $CE$ dizilerini korur, ardından adım 3'te aynı genişletmeyi tekrarlayarak $ABD$ ve $CED$ dizilerini tutarız. Tüm $5^3 = 125$ diziyi puanlamak yerine ışın arama yalnızca $5 + 10 + 10 = 25$ değerlendirme yapar. Genel olarak $T$ belirteç üretmek $O(w |\mathcal{V}| T)$ maliyetindedir; bu da açgözlü kod çözmenin yalnızca $w$ katı ve tam aramadan üstel olarak daha azdır.

<!--en:9ad4f8c0-->
Dizilerin bir dizi sonu belirteci yayarak erken sonlanmasına izin verildiğinde farklı uzunluktaki adayları karşılaştırmak bir uzunluk düzeltmesi gerektirir. Her belirteç log-olasılığı pozitif olmadığından ham birikimli log-olasılık dizi büyüdükçe monoton olarak azalır ve kısa hipotezleri haksız biçimde kayırır. Standart çözüm *uzunluk normalleştirmesidir* :cite:`Wu.Schuster.Chen.ea.2016`; $t_0$ uzunluğundaki bir öneke $T$ belirteç ekleyen bir adayı şu ifadeyle puanlar:

<!--en:3726c695-->
burada $\beta$ üssü (genellikle $0.75$ civarında) normalleştirilmemiş log-olasılık ($\beta = 0$) ile belirteç başına ortalama log-olasılık ($\beta = 1$) arasında aradeğerleme yapar; aşağıdaki kodda :citet:`Wu.Schuster.Chen.ea.2016` izlenerek bu argümana `alpha` adını veriyoruz.

<!--en:d1f9e36b-->
Aşağıdaki `beam_search` gerçekleştirimi tamamlanmış hipotezleri (`eos_id` ile bitenleri) dokunmadan ileri taşırken yalnızca etkin ışınları genişletir. Temiz bir optimizasyona dikkat edin: genel en iyi $w$ aday tek bir önekin en fazla $w$ uzantısını içerebileceğinden, tüm $|\mathcal{V}|$ uzantıyı sıralamak yerine her etkin ışından yalnızca en iyi $w$ sonraki belirteci almamız yeterlidir.

<!--en:854ff1b2-->
Aynı iki istemi $w = 1$ (açgözlü kod çözmeyi yeniden üretir) ve $w = 4$ ile çözelim ve en üstteki hipotezin uzunluk normalleştirmeli :eqref:`eq_beam-search-score` puanını yazdıralım. Derlemimizde dizi sonu belirteci bulunmadığından tüm adaylar 30 uzunluğuna ulaşır ve sabit $30^{0.75} \approx 12.8$ paydası bağıl sıralamalarını değiştirmez.

<!--en:c38b9477-->
Işını genişletmek genellikle açgözlü kod çözmeden daha yüksek olasılıklı devam dizileri keşfeder; yine de yaklaşık budama daha sonra karşılığını verecek bir öneki atabileceğinden bu kesin değildir. Ancak daha yüksek olasılık kendiliğinden *daha iyi* bir metin anlamına gelmez: açık uçlu üretimde büyük dil modellerindeki ışın arama insan yazısından belirgin biçimde daha tekrarlı metinler üretir :cite:`Holtzman.Buys.Du.ea.2020`; bu karşıtlığı birazdan niceleyeceğiz. Buna karşılık konuşma tanıma ve makine çevirisi gibi sıkı kısıtlanmış görevlerde ılımlı genişliğe (genellikle 4 ile 10 arası) sahip ışın arama standart kod çözücü olmayı sürdürür :cite:`Sutskever.Vinyals.Le.2014,Wu.Schuster.Chen.ea.2016`.

<!--en:21d45b56-->
## Örnekleme

<!--en:247e3da9-->
Modelimiz devam dizileri üzerinde makul bir dağılım öğrenmişse enbüyütmeye en doğal alternatif doğrudan *atasal örneklemedir*: $x_t \sim P(x_t \mid x_{<t})$ çekin, sona ekleyin ve tekrarlayın. Örnekleme enbüyütmenin bastırdığı zengin çeşitliliği geri kazandırır, ancak ham örnekleme doğrudan bir kuyruk problemiyle karşılaşır. Softmax fonksiyonu sözcük dağarcığındaki her elemana (burada bin belirteç, günümüz LLM modellerinde ise yüz binin üzerinde belirteç) sıfırdan farklı olasılık atadığından, binlerce olası görünmeyen belirteç üzerindeki küçücük olasılıklar her adımda hatırı sayılır bir toplam kütleye ulaşır. Sonuç olarak saf örnekleme düzenli biçimde son derece mantıksız bir belirteç çeker ve o belirteci bağlam olarak geri beslemek metnin geri kalanını raydan çıkarabilir; bu durum tam olarak :numref:`sec_sequence` içinde tartışılan üretim hatası birikimidir. :citet:`Holtzman.Buys.Du.ea.2020` bunu *güvenilmez kuyruk* olarak adlandırdı: bir dil modelinin olasılıkları dağılımın baş kısmında iyi ayarlanmışken kuyruğun derinliklerinde gürültülüdür. Uygulamadaki çözüm örneklemeden önce dağılımı yeniden biçimlendirmek veya budamaktır; yaygın kullanılan dört denetim mekanizması bunu farklı yollarla başarır.

<!--en:69a3e2c4-->
**Sıcaklık ölçeklemesi**, softmax öncesinde her $o_x$ logitini pozitif bir $\tau > 0$ skalerine böler:

<!--en:45022ec3-->
$\tau$ değerini 1'in altına indirmek dağılımı keskinleştirirken ($\tau \to 0$ iken açgözlü kod çözmeye yakınsar), $\tau$ değerini 1'in üzerine çıkarmak dağılımı tekdüze dağılıma doğru düzleştirir. Ancak sıcaklık tüm dağılımı tekdüze olarak yeniden ölçeklediği için kaba bir araçtır: güvenilmez kuyruğu bastıracak kadar softmax dağılımını soğutmak, aynı anda makul baş belirteçler arasındaki meşru çeşitliliği de çökertir.

<!--en:26068160-->
**Top-$k$ örneklemesi** sıralamaya göre budama yapar; yalnızca en olası $k$ belirteci tutar, yeniden normalleştirir ve örnekler :cite:`Fan.Lewis.Dauphin.2018,Radford.Wu.Child.ea.2019`. **Top-$p$** (veya *çekirdek*) örneklemesi ise birikimli olasılık kütlesine göre budama yaparak olasılıkları toplamı en az $p$ (yaygın olarak $p = 0.9$) olan en küçük baş belirteç kümesini korur :cite:`Holtzman.Buys.Du.ea.2020`. Bu ayrım önemlidir, çünkü modelin entropisi belirteçten belirtece çarpıcı biçimde dalgalanır: bir sonraki sözcük neredeyse kesinken sabit bir $k = 20$ seçimi on dokuz zayıf adayı içeri alır; buna karşılık onlarca sözcüğün eşit derecede doğal olduğu durumda $k = 20$ gerçek çeşitliliği kırpabilir. Top-$p$ dinamik biçimde uyum sağlayarak sivri dağılımlarda aday kümesini daraltır ve düz dağılımlarda genişletir; yine de en üstteki tek bir belirteç $p$ eşiğini aştığında (örneğin $p = 0.9$ altında $0.95$ olasılıkla güçlü bir ikinci adayı dışlayarak) aşırı açgözlü davranabilir.

<!--en:acb0f461-->
**Min-$p$ örneklemesi** eşiği modelin en yüksek olasılığına göre bağıl olarak belirler :cite:`Nguyen.Baker.Neo.ea.2025` ve olasılığı en olası tek belirtecin olasılığının en az $p_{\min}$ katı olan her belirteci korur (örneğin $p_{\min} = 0.05$). Model kendinden emin olduğunda kesme eşiği kendiliğinden yükselir ve yalnızca güçlü adayları kabul eder; model kararsız olduğunda ise daha geniş keşfe izin vermek üzere eşik düşer. :citet:`Nguyen.Baker.Neo.ea.2025`, mutlak kütle eşiğinin düzleşmiş kuyruğun büyük bölümünü içeri süpürdüğü yüksek sıcaklıklarda bu bağıl eşiğin top-$p$ yönteminden çok daha dengeli biçimde davrandığını gösterir.

<!--en:7fba9ca8-->
### Birleşik Örnekleyici

<!--en:32830180-->
Sıcaklık, top-$k$, top-$p$ ve min-$p$ yöntemlerinin tümü bire bir aynı sonraki belirteç dağılımı üzerinde çalıştığından tek bir tıkız fonksiyon her birleşimi ele alır. Aşağıda `sample_next`, `temperature == 0` olduğunda açgözlü argmax değerini döndürür; aksi halde :eqref:`eq_temperature` aracılığıyla $P_\tau$ oluşturur, belirteçleri azalan olasılık sırasına dizip her etkin kesme kuralının baştan kaç belirtece izin verdiğini hesaplar, en sıkı sınırı tutar, yeniden normalleştirir ve bir NumPy rastgele sayı üreteci `rng` kullanarak tek bir belirteç çeker.

<!--en:6ffea234-->
Sarmalayıcı `generate` otoregresif kod çözme döngüsünü paketler: `step_fn` çağırır, `sample_next` ile sonraki belirteci çeker (strateji anahtar sözcük argümanlarını ileterek), sona ekler ve `eos_id` yayılırsa erken sonlandırır. *The Time Machine* eserinden alınan açık uçlu metinde dizi sonu belirteci bulunmadığından örneklerimiz sabit sayıda belirteç üretir.

<!--en:02e37da8-->
Olasılıkları $0.45, 0.25, 0.15, 0.10$ ve $0.05$ olan beş belirteçlik küçük bir dağılım her kesme kuralını doğrudan doğrulamamızı sağlar: $k = 2$ ile top-$k$ yalnızca 0 ve 1 belirteçlerini korur; $p = 0.8$ ile top-$p$, 0, 1 ve 2 belirteçlerini korur (birikimli kütleleri $0.85$ değerine ulaşır); $p_{\min} = 0.5$ ile min-$p$ ise olasılığı en az $0.5 \times 0.45 = 0.225$ olan belirteçleri, yani yine 0 ve 1 belirteçlerini korur. Her kural altında 1000 örnek çekmek tam destek kümesini doğrular.

<!--en:f4ee7f40-->
Beklendiği gibi her kural yalnızca hayatta kalan destek kümesinden örnekleme yapar: top-$k$ ve min-$p$ için 0 ve 1 belirteçleri, top-$p$ için ise 0 ile 2 arasındaki belirteçler.

<!--en:f8bd92cc-->
### Eğitilmiş Model Üzerinde Kesme Eşikleri

<!--en:4c4c2c5a-->
Bu üç kuralın gerçek bir dil modeli üzerinde nasıl davrandığını görmek için RNN modelimizin `"The Time Traveller"` önekini izleyen sıralanmış sonraki belirteç dağılımını log–log eksenlerde çizelim. Bu açıdan bakıldığında her budama kuralının temiz bir geometrik yorumu vardır: top-$k$, eğrinin şeklinden bağımsız olarak $k$ sırasında sabit bir dikey çizgi çizer; top-$p$, hangi sıra birikimli $p$ olasılık kütlesine ulaşıyorsa orada dikey bir çizgi çizer; min-$p$ ise en yüksek olasılığın $p_{\min}$ katında, modelin güveniyle yükselip alçalan *yatay* bir çizgi çizer. Dikey bir kesme çizgisinin sağında veya yatay kesme çizgisinin altında kalan her şey budanır.

<!--en:c1bb947f-->
Log–log eksenlerde sıralanmış olasılıklar sıra 1'de $0.1$ ile $0.25$ arasından sıra 100 yakınında yaklaşık $10^{-3}$ düzeyine kadar düzenli olarak düşer, ardından geriye kalan yüzlerce belirteç boyunca çok daha dik biçimde çakılır; budamanın ortadan kaldırdığı geniş düşük olasılıklı kuyruk budur. Her kuralın model güvenine ne kadar uyumlu yanıt verdiğini gözlemlemek için `"The Time Traveller"` önekini, kısa romandaki 13 geçişinin 11'inde ardından `" Traveller"` gelen ve dolayısıyla keskin biçimde sivri bir dağılım üreten daha kısa `"The Time"` önekiyle karşılaştırıyoruz.

<!--en:f5f10d10-->
Top-$k$ bağlamdan bağımsız olarak katı biçimde 20 belirteci korurken, her iki uyarlanabilir kural model kendinden emin olduğunda keskin biçimde daralır: en üstteki belirtecin baskın olduğu `"The Time"` sonrasında her ikisi de saldırgan biçimde budama yapar ve min-$p$ yalnızca birkaç aday tutar. Ancak `"The Time Traveller"` sonrasında model kararsız kaldığında ikisi ayrışır: top-$p$ kütlenin %90'ını biriktirmek için kuyruğun derinliklerine uzanmak zorunda kalır ve çoğu tek başına %1'in altında kalan yüzden fazla belirteci kabul eder; buna karşılık min-$p$ yalnızca lider adaya demir atarak en yüksek olasılığın yirmide biri içinde kalan en fazla birkaç düzine belirteci korur.

<!--en:62eec77a-->
### Tek Önek Üzerinde Stratejilerin Karşılaştırılması

<!--en:50395db5-->
$\tau = 0.5$, $1.0$ ve $2.0$ değerlerinde salt sıcaklık ölçeklemesinden başlayarak her stratejinin ürettiği gerçek devam metinlerini inceleyelim.

<!--en:d6bd7bf6-->
$\tau = 0.5$ değerinde örnekleyici tutucu biçimde yüksek olasılıklı belirteçlerin yakınında kalır; $\tau = 1.0$ değerinde çıktılar belirgin biçimde çeşitlenir ve zaman zaman bozuk sözcüklere kayar; $\tau = 2.0$ değerinde ise dağılımı düzleştirmek kuyruk belirteçlerinin akışı bastırmasına yol açarak İngilizcenin dışına çıkar ve hatta geçerli UTF-8 karakterleri oluşturamayan bayt dizileri yayar. Ardından ana kod çözme stratejilerimizi standart ayarlarında aynı istem üzerinde başa baş karşılaştırıyoruz.

<!--en:18aaf663-->
Doğal olarak tek bir kısa roman üzerinde eğitilmiş tek katmanlı küçük bir RNN hiçbir kod çözücü altında kusursuz düzyazı üretemez ve kural başına tek bir örnek gürültülü bir kanıttır. Yine de nitel karşıtlık su götürmezdir: açgözlü kod çözme gerekircidir ve tekrarlayan bir çevrime düşerken, her örnekleyici her çağrıda döngüye girmeyen taze metin üretir. Uygulamada ılımlı bir sıcaklığı top-$p$ veya min-$p$ budamasıyla birleştirmek akıcılık ve çeşitliliği iyi dengeler ve açık uçlu üretim için varsayılan ayar olarak hizmet eder.

<!--en:0e60f4c1-->
## Değerlendirme ve Maliyet

<!--en:9b628c08-->
### Üretilen Metnin Kalitesi

<!--en:9abb864c-->
Tek tek metin parçalarını gözle incelemenin ötesinde, kod çözme stratejilerini sistematik biçimde nasıl karşılaştırabiliriz? Şaşkınlık (perplexity) bu soruyu yanıtlayamaz: şaşkınlık belirli bir kod çözme kuralını değil, ayrılmış insan metni üzerinde *modeli* değerlendirir; üretilen örnekleri kendi model olabilirliklerine göre puanlamak ise örnekleme tepe olabilirliğini bilinçli olarak çeşitlilikle takas ettiği halde totolojik biçimde enbüyütmeyi kazanan ilan eder.

<!--en:dd3e4cc7-->
Buna karşın otomatik tanı ölçütleri belirli hata kiplerini net biçimde saptayabilir. Tekrarı nicelleştirmek için üretilen bir devam metnindeki benzersiz 3-gramların toplam 3-gramlara oranı olan *distinct-3* ölçütünü kullanıyoruz; bu oran hiçbir üç belirteçlik dizilim tekrarlanmadığında 1 değerini alır, metin bir döngüye kilitlendiğinde ise 0 değerine yaklaşır. Aşağıda açgözlü kod çözme, ışın arama ($w = 4$) ve her bir örnekleyici altında rastgele seçilmiş 20 adet altı belirteçlik doğrulama önekinden 100 belirteçlik devam metinleri üretiyor; hem model altındaki belirteç başına ortalama log-olasılığı hem de ortalama distinct-3 değerini raporluyoruz.

<!--en:853abca4-->
İki ölçüt net bir şekilde zıt yönlere çeker. Her iki enbüyütme stratejisi de tüm örnekleyicilerden belirgin biçimde daha yüksek belirteç başına log-olasılık elde eder (ışın arama çoğunlukla açgözlü kod çözmeyi az farkla geçer); ancak 3-gramlarının çoğunu tekrarladıkları için distinct-3 puanları dibe vurur. Dört örnekleyicinin tamamı 1 değerine yakın distinct-3 elde ederek :citet:`Holtzman.Buys.Du.ea.2020` tarafından belgelenen olabilirlik ile çeşitlilik arasındaki ödünleşimi küçük ölçekte bire bir yeniden üretir.

<!--en:7dceee42-->
Örnekleme ailesi içinde çeşitlilik dört kuralın tümünde neredeyse doyuma ulaşırken belirteç başına log-olasılık bunları net biçimde birbirinden ayırır. Saf atasal örnekleme ($\tau = 1$) en düşük ortalama log-olasılığa (belirteç başına yaklaşık $-4$ nat) yol açarken, üç budanmış örnekleyicinin tamamı distinct-3 değerinden ödün vermeden olabilirliği önemli ölçüde yükseltir. Daha önceki kesme sayımlarımızla tutarlı biçimde, en geniş desteği koruduğu için top-$p$ ($0.9$) saf örneklemeye en yakın konumda kalırken, top-$k$ ($20$) ve min-$p$ ($0.05$) daha sert budama yaparak belirteç başına log-olasılığı yaklaşık tam bir nat artırır ve kuyruk budamanın amaçlandığı gibi çalıştığını doğrudan ortaya koyar.

<!--en:b390c2f2-->
distinct-3 gibi otomatik ölçütler somut hata kiplerini yakalamak açısından değerlidir, ancak tutarlılığı, olgusal doğruluğu veya üslubu ölçemez. Sonuç olarak açık uçlu metin üretimi insan okurlarca (veya kalibre edilmiş vekil değerlendiricilerle) değerlendirilirken, çeviri gibi referans çıktıları bulunan kısıtlı görevler bu referans çıktılara karşı ölçülebilir. Kısacası şaşkınlık *model* seçimine, insan tercihi ya da göreve özgü kıyaslamalar ise *kod çözücü* seçimine rehberlik eder.

<!--en:caeb89ac-->
### Üretim Maliyeti

<!--en:4b9d2b19-->
Herhangi bir otoregresif modeli sarabilmesi için `step_fn` fonksiyonunu durumsuz bıraktığımızdan, üretilen her yeni belirteç RNN'yi önekin *tamamı* üzerinde baştan çalıştırır ve $T$ belirteçlik bir devam üretimini $O(T^2)$ hücre güncellemesi maliyetine çıkarır. Otoregresif üretim doğası gereği aynı zamanda *ardışıktır*: tüm konumların baştan bilindiği öğretici zorlamalı eğitimin aksine, $t$ konumundaki belirteç seçilmeden $t + 1$ konumundaki belirteç puanlanamaz. Bu ardışık bağımlılık temel bir özellik olsa da karesel yeniden hesaplama bir RNN için tamamen gereksizdir: gizli durum öneki zaten özetlediği için bu durumu adımdan adıma ileri taşımak (:numref:`sec_rnn-scratch` içindeki `predict` fonksiyonunun yaptığı gibi) maliyeti dizi uzunluğundan bağımsız olarak belirteç başına tam bir hücre güncellemesine indirir. Yinelemeli durumu olmayan modeller ise geçmişteki her belirteç için hesapladıkları değerleri önbelleğe alarak aynı yeniden hesaplamadan kaçınır; bunun bedeli önek uzunluğuyla büyüyen bir bellek maliyetidir (:numref:`chap_attention`).

<!--en:6b36e163-->
Üretilen belirteç başına sabit hesaplama ve sabit bellek, yinelemeli dil modellerinin belirleyici verimlilik üstünlükleridir. Ne var ki aynı sabit boyutlu durum modelimizin darboğazıdır: önekten hatırlanan her şeyi yalnızca 128 kayan noktalı sayıdan geçmeye zorlar (:numref:`subsec_rnn-constant-memory`). Hiçbir kod çözme hilesi, sonraki belirteç dağılımları uzun menzilli yapıyı yakalayamayan bir modelden incelik çıkaramaz; öte yandan kod çözücülerimiz modeli tamamen bir kara kutu olarak ele aldığından burada geliştirilen her algoritma çok daha güçlü modellere hiçbir değişiklik gerektirmeden aktarılır.

<!--en:b8e3a8a0-->
Böylece *Temeller* Kısmı sona eriyor ve tam da keskin bir mimari sınırda kapanıyor. RNN modelimiz sabit maliyetle her seferinde bir belirteç tahmin ederek metin üretir, ancak fiilen geçmişin yalnızca son iki veya üç belirtecini kullanır (:numref:`sec_rnn-scratch`); gradyanları birkaç adım içinde kaybolduğu için de (:numref:`sec_bptt`) bundan çok daha fazlasını kullanmayı öğrenme şansı düşüktür. Buradan ileriye iki yol uzanır. İlk yol sabit boyutlu durumu korurken gradyanların uzun ufuklar boyunca hayatta kalması için yinelemeyi yeniden tasarlar (:numref:`chap_modern_rnn`). İkinci yol ise sabit boyutlu sıkıştırmayı tamamen terk ederek geçmişteki her belirtecin temsilini saklar ve dizi uzunluğuyla büyüyen bir maliyet karşılığında bunların tümüne doğrudan dikkat uygular; bu, modern büyük dil modellerinin kalbindeki *dikkat* mekanizmasıdır (:numref:`chap_attention`). Altta hangi mimari yatarsa yatsın bu bölümdeki alt sözcük belirteçleyicileri, bayt başına bit değerlendirmesi ve kod çözme algoritmaları doğrudan geçerliliğini korur.

<!--en:30ac03ff-->
## Özet

<!--en:afbbd661-->
Kod çözme, bir dil modelinin sonraki belirteç dağılımlarını somut belirteç dizilerine dönüştürür. Enbüyütme yöntemleri yüksek olasılıklı çıktılar arar: açgözlü kod çözme her adımda yerel seçim yapar ve hem uzağı görememe hem de tekrarlı döngü sorunlarından muzdariptir; ışın arama ise $w$ kat maliyetle en iyi $w$ hipotezi izler (adaylar erken sonlanabildiğinde uzunluk normalleştirmesi kullanarak) ve dar çıktı uzaylı kısıtlı görevlerde öne çıkar. Açık uçlu üretimde örnekleme doğal çeşitliliği korurken, sıcaklık ölçekleme (:eqref:`eq_temperature`) ile top-$k$, top-$p$ veya min-$p$ üzerinden yapılan kuyruk budama düşük olasılıklı kuyruk belirteçlerinin üretimi raydan çıkarmasını önleyerek distinct-3 çeşitliliğinde saf örneklemeyi yakalayan ama çok daha yüksek olasılıklı metinler üretir. Son olarak şaşkınlık kod çözücüleri değil modelleri değerlendirir ve yinelemeli gizli durumu ileri taşımak saf durumsuz kod çözmenin $O(T^2)$ yeniden hesaplama maliyetini ortadan kaldırır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:7ab29bc8-->
1. **Işın aramanın özellikleri.**
    1. Işın genişliğini 2, :numref:`fig_beam-search` içindeki beş belirteçli sözcük dağarcığını ve üç adımı ele alın. Işın aramanın en olası üç belirteçli diziyi döndürmediği koşullu olasılıklar atayın ve her iki dizinin olasılıklarını hesaplayın. Kurduğunuz bu yapı, ışın aramanın en olası diziyi nasıl kaçırabildiği hakkında ne söylüyor?
    1. Model ne olursa olsun $T$ adım boyunca yapılan ışın aramanın tüm $|\mathcal{V}|^T$ dizi arasından en olası olanı döndürmesini garanti eden en küçük ışın genişliği nedir?
    1. $w \leq |\mathcal{V}|$ olsun ve hiçbir dizi sonu belirtecinin ortaya çıkmadığını varsayın. `beam_search` fonksiyonunun $T$ adım boyunca yaptığı `step_fn` çağrılarının sayısını bulun. Ayrıca her öneki bir kez değerlendiren kapsamlı aramanın yaptığı çağrıları da sayın. Her iki sayıyı $|\mathcal{V}| = 1{,}027$, $T = 50$ ve $w = 4$ için hesaplayın.

<!--en:48af1f40-->
1. [code] **Uzunluk normalleştirmesi.** `'The Time Traveller'` ve
`'It seemed to me that'` öneklerinden sonra en fazla 40 belirteç boyunca $w = 4$ ile `beam_search` fonksiyonunu çalıştırın. Satır sonu karakterinin kimliğini, yani `data.tokenizer.encode('\n')[0]` değerini `eos_id` olarak verin ve $\beta$ değerini (`alpha` argümanı) $\{0, 0.75, 1.5\}$ kümesi üzerinde değiştirin. Kazanan adayların uzunluklarını ve toplam log-olasılıklarını karşılaştırın; eğilimi :eqref:`eq_beam-search-score` ile verilen ifadeyi kullanarak açıklayın.

<!--en:253af518-->
1. **Sıcaklık altında budama.** `sample_next` fonksiyonu her kesme kuralını :eqref:`eq_temperature` ile tanımlanan sıcaklık ölçekli $P_\tau$ dağılımına uygular. $P_\tau(x \mid x_{<t}) \geq p_{\min} \max_{x'} P_\tau(x' \mid x_{<t})$ biçimindeki min-$p$ koşulunu sıcaklıkla ölçeklenmemiş olasılıklar cinsinden bir koşul olarak yazın. Beş belirteçli 0.45, 0.25, 0.15, 0.10, 0.05 dağılımı için $\tau = 2$ değerinde $k = 2$ ile top-$k$, $p = 0.85$ ile top-$p$ ve $p_{\min} = 0.5$ ile min-$p$ kurallarının koruduğu kümeleri hesaplayın. Üç kuraldan hangisi her sıcaklıkta aynı kümeyi korur?

<!--en:12cbddb1-->
1. [code] **Top-$p$ ile min-$p$ karşılaştırması.** ● $\tau = 1.5$ değerinde bir değer ızgarası boyunca top-$p$ için $p$ ve min-$p$ için $p_{\min}$ parametrelerini tarayın. Her ayarda seçtiğiniz beş önek için 50 belirteçlik devam metinleri üretin ve üretilen belirteçler üzerinden iki ortalamayı kaydedin: kuralın koruduğu belirteç sayısı ve çekilen belirtecin sıcaklıkla ölçeklenmemiş model altındaki log-olasılığı. Her kural için bir eğri olacak şekilde ikinci ortalamayı birinciye karşı çizin. Korunan ortalama belirteç sayısı aynıyken hangi kural daha yüksek olasılıklı belirteçler çeker? Bulgunuzu :citet:`Nguyen.Baker.Neo.ea.2025` bulgularıyla karşılaştırın.

<!--en:059c475b-->
1. [code] **Belirteç başına sabit maliyet.** ● `step_fn` fonksiyonu üretilen her belirteç için ağı tüm önek üzerinde yeniden çalıştırdığından $T$ belirteçlik bir devam üretimi $O(T^2)$ hücre güncellemesine mal olur (:numref:`subsec_cost-of-generation`).
    1. `model.rnn` gizli durumunu saklayan ve her çağrının tek bir hücre güncellemesi yapması için yalnızca en yeni belirteci tüketen durumlu bir `step_fn` alternatifi yazın. `generate` fonksiyonunun her iki sürümle de aynı açgözlü devam metnini ürettiğini doğrulayın.
    1. Her iki sürümle 50, 200 ve 800 belirteç için `generate` çalışma süresini ölçün. Süre oranlarından her bir sürenin belirteç sayısıyla nasıl büyüdüğünü tahmin edin ve hücre güncellemesi sayısının öngördüğü karesel ve doğrusal büyümeden sapmaları açıklayın.
    1. Aynı değişiklik neden `beam_search` fonksiyonuna doğrudan taşınamaz ve hangi kayıt tutma düzeni bunu çalışır hale getirir?

<!--en:53a0047d-->
[Tartışmalar](https://d2l.discourse.group/t/338)

<!--en:e51f0e77-->
Kod Çözme ve Üretim<br>**açgözlü kod çözme · ışın arama ve uzunluk normalleştirmesi · sıcaklık ölçeklemesi · top-k, çekirdek (top-p) ve min-p örneklemesi · distinct-n ve karmaşıklık**

<!--en:382a8777-->
::: {.slide title="Kod Çözme Problemi: 10¹⁵⁰ Aday Devam Dizisi"}

<!--en:6a8b1bbc-->
[Motivasyon ve Kombinatoryal Arama Uzayı]{.kicker}

<!--en:733a6174-->
- **Tam küresel enbüyütme olanaksızdır:** 1027 belirteçlik BPE sözcük dağarcığımız ve 50 belirteçlik bir ufuk üzerinde $1027^{50} > 10^{150}$ devam dizisi vardır; hiçbir kod çözücü arama ağacını tek tek sayamaz.

<!--en:487ca1bd-->
- **Enbüyütme ve örnekleme ikilemi:** Açgözlü argmax üreticiyi hızla gerekirci tekrar döngülerine hapsederken, budanmamış örnekleme üretimi raydan çıkaran düşük olasılıklı kuyruk belirteçleri çeker.

<!--en:e8e02fea-->
::: {.slide title="İki Kod Çözücü Ailesi: Enbüyütme ve Örnekleme"}

<!--en:84ed5415-->
[Göreve Dayalı Kod Çözücü Seçimi]{.kicker}

<!--en:425a8216-->
Yüksek olasılıklı bir dizi mi aramamız yoksa stokastik örnekleme mi yapmamız gerektiği temelde **hedef görevin entropisine** bağlıdır:

<!--en:f3c1f84e-->
- **Enbüyütme kod çözücüleri (Açgözlü ve ışın arama):** $\operatorname*{argmax}_{x_{1:T}} P(x_{1:T})$ değerine yaklaşır. Girdinin yalnızca dar bir doğru çıktı bandına izin verdiği **kısıtlı, düşük entropili görevler** (konuşma tanıma, makine çevirisi, OCR) için en iyisidir.

<!--en:c3b39c67-->
- **Budanmış örnekleme kod çözücüleri (sıcaklık, top-$k$, top-$p$, min-$p$):** Güvenilmez düşük olasılıklı kuyruğu yeniden ölçekledikten veya budadıktan sonra $P(x_t \mid x_{<t})$ dağılımından stokastik olarak belirteç çeker. Tek bir istemin çok sayıda farklı ve akıcı devamı kabul ettiği **açık uçlu üretim** için varsayılan yaklaşımdır.

<!--en:06a3d771-->
::: {.slide title="Modelden Bağımsız Sonraki Belirteç Logit Arayüzü"}

<!--en:a4cfca2d-->
[Birleşik Kod Çözücü Sınırı]{.kicker}

<!--en:fec58a6a-->
Bu bölümdeki her kod çözme algoritması, eğitilmiş RNN dil modelimizle (`RNNLM`, $d = 512, h = 128$, doğrulama şaşkınlığı $\approx 60$) yalnızca $|\mathcal{V}| = 1{,}027$ uzunluğunda 1B bir NumPy vektörü döndüren `step_fn(ids) -> logits` kara kutu fonksiyonu üzerinden etkileşime girer:

<!--en:b9eb8441-->
- **Mimari ve çerçeve değişmezliği:** `step_fn` tamsayı belirteç kimliklerinden oluşan bir liste alıp sonraki belirteç logitlerini bir NumPy dizisi olarak döndürdüğünden, bire bir aynı kod çözücü kodu herhangi bir çerçevede bir RNN, bir durum uzayı modeli veya bir Transformer çalıştırır.

<!--en:6d5809a0-->
::: {.slide title="Açgözlü Kod Çözme ve Uzağı Görememe Tuzağı"}

<!--en:7e9b065b-->
[Enbüyütme Ailesi I: Açgözlü Arama]{.kicker}

<!--en:bf9249cd-->
- **Belirteç başına tek model çağrısı:** Gerekirci ve hızlıdır; her adımda en üstteki belirtece geri dönüşsüz olarak bağlanır.

<!--en:86283f26-->
- **Yerel argmax neden uzağı göremez:** Adım 1'de $A$ seçimine bağlanmak ($0.50 > 0.40$) dağınık bir 2. adıma yol açar ($0.50 \times 0.30 = 0.15$) ve yüksek güvenilirlikli devamı $0.40 \times 0.90 = 0.36$ ($2.4\times$ daha yüksek) veren $B$ dalını budar.

<!--en:1840bcec-->
::: {.slide title="Sinirsel Metin Yozlaşması: Gerekirci Limit Çevrimleri"}

<!--en:b898b6fc-->
[Açgözlü Üretimler Neden Döngüye Girer]{.kicker}

<!--en:6dff4cdc-->
`'The Time Traveller'` ve
`'It seemed to me that'` öneklerinden sonra 50 belirteç boyunca açgözlü kod çözmeyi çalıştırmak onun ikinci ve daha da ağır hata kipini, yani **tekrarlı döngüyü** açığa çıkarır:

<!--en:0beb3d70-->
- **Gerekirci durum uzayı çekicileri:** Açgözlü kod çözme altındaki otoregresif bir RNN'de hem $\mathbf{H}_t = g(\mathbf{H}_{t-1}, x_t)$ hem de $x_t = \operatorname*{argmax} \mathbf{O}_{t-1}$ gerekirci dönüşümlerdir. Yörünge birkaç belirteç önce uğradığı bir gizli durumun yakınına düştüğü anda matematiksel olarak sonsuza dek periyodik bir limit çevrimine kilitlenir.

<!--en:86dc4ffd-->
- **Yalnızca küçük RNN kaynaklı değil:** Holtzman vd. (2020), açık uçlu metin olabilirlik enbüyütmesiyle çözüldüğünde GPT-2 Large (774M parametre) içinde de aynı **sinirsel metin yozlaşmasını** gösterdi.

<!--en:c195cb3a-->
::: {.slide title="Işın Arama: En İyi w Kısmi Hipotezi Koruma"}

<!--en:c03324e3-->
[Enbüyütme Ailesi II: Işın Arama]{.kicker}

<!--en:086e105d-->
**Işın arama**, her adımda en yüksek puanlı $w$ kısmi önekten oluşan bir ışını koruyarak açgözlü uzağı görememeyi hafifletir (**ışın genişliği** $w = 1$ açgözlü aramayı geri verirken, $w \to \infty$ tam aramaya yaklaşır):

<!--en:b8a8db5a-->
- **Genişlet ve buda döngüsü (genişlik $w = 2$, $|\mathcal{V}| = 5$):**
  1. **Adım 1:** En olası $w = 2$ ilk belirteci ($A$ ve $C$) korur.
  2. **Adım 2:** Her etkin ışını tüm $|\mathcal{V}|$ belirteç boyunca genişletir ($w|\mathcal{V}| = 10$ aday), birikimli log-olasılık $\log P(x_1) + \log P(x_2 \mid x_1)$ ile puanlar ve yeniden en iyi $w = 2$ adaya ($AB$ ve $CE$) budar.
  3. **Adım $T$:** Toplam değerlendirmeler $O(w|\mathcal{V}|T)$ olarak doğrusal ölçeklenir ($|\mathcal{V}|^3 = 125$ yerine $5 + 10 + 10 = 25$).

<!--en:552f8d43-->
::: {.slide title="Erken Duran Işınlar İçin Uzunluk Normalleştirmesi"}

<!--en:67f853f9-->
[Değişken Uzunluklu Hipotezleri Karşılaştırma]{.kicker}

<!--en:157714a7-->
- **Ham log-olabilirlik ($\beta = 0$) neden kısa dizilere yanlıdır:** Her $\log P \le 0$ terimi pozitif olmadığından belirteç eklemek birikimli log-olasılığı monoton olarak düşürür ve zamansız `<eos>` üretimini kayırır.

<!--en:9943224d-->
- **Aradeğerleme üssü $\beta \in [0, 1]$ (Wu vd., 2016):** $\beta \approx 0.75$, birikimli olabilirlik ile belirteç başına ortalama ($\beta = 1$) arasında denge kurar.

<!--en:2645036f-->
::: {.slide title="Uzunluk Normalleştirmeli Işın Arama Gerçekleştirimi"}

<!--en:98121462-->
[Sıfırdan Gerçekleştirim ve Değerlendirme]{.kicker}

<!--en:ea32d07b-->
Işın başına en fazla $w$ uzantı hayatta kalabileceğinden her ışın yalnızca kendi en iyi $w$ belirtecini tutar:

<!--en:6a78f7c7-->
::: {.slide title="Uzunluk Normalleştirmeli Işın Arama Gerçekleştirimi (Devamı)"}

<!--en:98121462-2-->
[Sıfırdan Gerçekleştirim ve Değerlendirme]{.kicker}

<!--en:68b42c71-->
- **Daha yüksek model olabilirliği, kalıcı tekrar:** Işını $w = 1 \to 4$ aralığına genişletmek daha yüksek log-olasılık puanlı (daha az negatif uzunluk normalleştirmeli puanlı) devamlar bulur; ancak açık uçlu düzyazı yine tekrarlı yan tümcelere çöker.

<!--en:3fdbf6ef-->
::: {.slide title="Atasal Örnekleme ve Güvenilmez Kuyruk Problemi"}

<!--en:43fe5c69-->
[Örnekleme Ailesi: Motivasyon]{.kicker}

<!--en:27761e91-->
- **Saf örnekleme neden raydan çıkar (Holtzman vd., 2020):** Softmax fonksiyonu tüm $|\mathcal{V}| = 1{,}027$ belirtece pozitif olasılık atar. `'The Time Traveller'` sonrasında en olası 140–174 belirteç kütlenin $90\%$ kadarını tutarken, olası görünmeyen diğer $\sim 850$–890 kuyruk belirteci **her adımda $10\%$ kadarına varan** payı paylaşır.

<!--en:9d242715-->
- **50 adımlık biriken hata:** Adım başına $10\%$ kuyruk çekme oranında 50 belirteçlik üretimlerin yalnızca $(1 - 0.1)^{50} \approx 0.005$ kadarı sonraki bağlamı raydan çıkaran bir kuyruk belirteci çekmekten kurtulur.

<!--en:a50fdd45-->
::: {.slide title="Sıcaklık Ölçeklemesi: Softmax Entropisini Yeniden Biçimlendirme"}

<!--en:deed951b-->
[Örnekleme Denetimi I: Sıcaklık]{.kicker}

<!--en:4ddd5f76-->
**Sıcaklık ölçeklemesi**, softmax uygulanmadan önce $\mathbf{o} \in \mathbb{R}^{|\mathcal{V}|}$ logit vektörünü $\tau > 0$ değerine böler:

<!--en:09de5c76-->
- **Üç rejim:** $\tau \to 0^+$ gerekirci açgözlü argmax seçimine yakınsar; $\tau = 1$ değiştirilmemiş atasal örneklemeyi geri verir; $\tau > 1$ dağılımı tekdüze dağılıma doğru düzleştirir ($\tau = 2.0$ değerinde kuyruk baytları İngilizceyi ve hatta geçerli UTF-8 yapısını bozar).

<!--en:bfc1116f-->
- **Tek başına sıcaklık neden kaba bir araçtır:** $\tau$ değerini düşürmek (örneğin $\tau = 0.5$) güvenilmez kuyruğu ancak en üstteki 3–5 makul baş belirteç arasındaki çeşitliliği de aynı anda ezerek bastırır.

<!--en:01ad918e-->
::: {.slide title="Üç Kuyruk Budama Kuralı: Top-k, Top-p ve Min-p"}

<!--en:d439d5db-->
[Örnekleme Denetimi II: Kuyruk Budaması]{.kicker}

<!--en:e83c25f2-->
Dağılımın baş kısmını bozmak yerine **budanmış örnekleyiciler** belirteçleri $P(x_{(1)}) \ge P(x_{(2)}) \ge \cdots \ge P(x_{(|\mathcal{V}|)})$ azalan sırasına dizer, bir $K$ kesme sırasının ötesindeki her şeyi sıfırlar, kalan baş kısmı yeniden normalleştirir ve örnekler:

<!--en:c37bbcaf-->
| Budama kuralı | Kalan destek kümesi $\mathcal{S}$ | Örnek dağılım $(0.45, 0.25, 0.15, 0.10, 0.05)$ | Model entropisine uyum |

<!--en:ac77fc54-->
| **Top-$k$** (Fan vd., 2018) | Sabit sıra sayısı: $\{x_{(1)}, \ldots, x_{(k)}\}$ | $k = 2 \implies \{0, 1\}$ (kütle $0.70$) | **Yok (katı yapı):** Entropi ister $0$ yakınında ister yüksek olsun $k$ belirteç tutar |

<!--en:28486a6e-->
| **Top-$p$ / çekirdek** (Holtzman vd., 2020) | $\sum_{i=1}^K P(x_{(i)}) \ge p$ sağlayan en küçük baş küme | $p = 0.80 \implies \{0, 1, 2\}$ (birikimli kütle $0.85 \ge 0.80$) | **Birikimli kütle:** Sivriyken daralır, düzken genişler |

<!--en:3e64fabe-->
| **Min-$p$** (Nguyen vd., 2025) | Bağıl taban: $\{x : P(x) \ge p_{\min}\,P(x_{(1)})\}$ | $p_{\min} = 0.50 \implies P(x) \ge 0.225 \implies \{0, 1\}$ | **Lidere bağıl:** Eşiği doğrudan en yüksek güven $P(x_{(1)})$ ile ölçekler |

<!--en:f65aa0b3-->
::: {.slide title="On Beş Satırda Birleşik Birleştirilebilir Örnekleyici"}

<!--en:c8bf2621-->
[Sıfırdan Gerçekleştirim]{.kicker}

<!--en:bc8537c5-->
Her kural, sıralanmış baş belirteçlerden kaç tanesinin (`keep`) yeniden normalleştirmede hayatta kalacağını seçmeye indirgenir:

<!--en:76185249-->
::: {.slide title="On Beş Satırda Birleşik Birleştirilebilir Örnekleyici (Devamı)"}

<!--en:c8bf2621-2-->
[Sıfırdan Gerçekleştirim]{.kicker}

<!--en:0d683c4f-->
::: {.slide title="Eğitilmiş Bir Model Üzerinde Kesme Eşiklerinin Geometrik Görünümü"}

<!--en:15f6d797-->
[Log–Log Eksenlerde Budamayı Görselleştirme]{.kicker}

<!--en:2d78347d-->
Eğitilmiş RNN modelimizin `'The Time Traveller'` sonrasındaki sıralanmış sonraki belirteç olasılıklarını log–log eksenlerde çizmek her budama kuralına açık bir geometrik anlam kazandırır:

<!--en:3ce6ad75-->
- **Baş ve kuyruk yapısı:** Olasılıklar $1\text{--}100$ sıraları boyunca yumuşak biçimde sönümlenir ($\approx 0.1 \to 10^{-3}$), ardından 900 belirteçlik bir gürültü kuyruğuna çakılır.

<!--en:00c3c71b-->
- **Dikey ve yatay kesme eşikleri:**
  - **Top-$k$ ($k = 20$, eflatun kesikli çizgi):** Sıra 20 noktasında sabit dikey duvar.
  - **Top-$p$ ($p = 0.9$, yeşil):** Birikimli alanın $90\%$ düzeyine ulaştığı yere dinamik olarak yerleştirilen dikey duvar.
  - **Min-$p$ ($p_{\min} = 0.05$, kırmızı):** Sıra 1 tepesinin $5\%$ değerinde ($0.05\,P(x_{(1)})$) yatay taban; çizginin altındaki her şey budanır.

<!--en:ccb91191-->
::: {.slide title="Uyarlanabilir Kesme Eşikleri Model Güvenine Nasıl Yanıt Verir"}

<!--en:a769b164-->
[Sivri ve Belirsiz Bağlamlar]{.kicker}

<!--en:03b551d9-->
Belirsiz `'The Time Traveller'` önekini yüksek doğrulukla tahmin edilebilir
`'The Time'` önekiyle (kısa romandaki 13 geçişin 11'inde ardından
`' Traveller'` gelir) karşılaştırmak üç kesme kuralının entropi rejimleri boyunca nasıl davrandığını öne çıkarır:

<!--en:4d43d74a-->
- **Model kendinden emin olduğunda (`'The Time'`, yüksek $P_{\max}$):** Top-$k = 20$ gereksiz yere 19 düşük olasılıklı belirteci kabul ederken, hem top-$p$ hem de min-$p$ keskin biçimde yalnızca birkaç adaya daralır.

<!--en:ade848a3-->
- **Model kararsız olduğunda (`'The Time Traveller'`, düz baş kısım):** Olasılık kütlesinin $90\%$ kadarını biriktirmek için **top-$p = 0.9$ kuyruğun derinliklerine uzanarak yaklaşık 140–175 belirteç tutmak zorunda kalırken**, **min-$p = 0.05$ yalnızca liderin $20\times$ katı içinde kalan belirteçleri tutar** (yaklaşık 10 ile 30 arası makul seçenek).

<!--en:5bd961bb-->
::: {.slide title="Kod Çözme Stratejileri Boyunca Başa Baş Üretim" layout="tall-output"}

<!--en:3661dca8-->
[Nitel Üretim Karşılaştırması]{.kicker}

<!--en:ad606adc-->
Açgözlü kod çözme, saf örnekleme ($\tau = 1$) ve üç budanmış örnekleyicimiz altında `'The Time Traveller'` önekinden 50 belirteçlik devamlar üretmek nitel iyileşmeyi hemen gösterir:

<!--en:16aa8159-->
- **Kuyruk saçmalığına düşmeden çevrimi kırmak:** Açgözlü kod çözme gerekirci bir döngüye kilitlenir, saf $\tau = 1$ örneklemesi zaman zaman mantıksız alt sözcük birleşimlerine takılır; `top-k=20`, `top-p=0.9` ve `min-p=0.05` ise döngüye girmeyen çeşitli devam metinleri üretir.

<!--en:4978ff99-->
::: {.slide title="Olabilirlik ve Çeşitliliği Nicelleştirme (Distinct-3)"}

<!--en:dee4a510-->
[20 İstem Üzerinde Sistematik Kıyaslama]{.kicker}

<!--en:2be1a899-->
**Model olabilirliği** (üretilen belirteç başına ortalama log-olasılık) ile **sözcüksel çeşitlilik** arasındaki ödünleşimi nicelleştirmek için rastgele 20 adet 100 belirteçlik üretim boyunca **$\textrm{distinct-}3$** ölçütünü (benzersiz 3-gramların toplam 3-gramlara oranı; $1.00$ sıfır tekrar demektir) ölçüyoruz:

<!--en:ff1fb113-->
- **Enbüyütme çöküşü:** Açgözlü arama ve ışın arama ($w = 4$) en yüksek belirteç başına log-olasılığı ($\approx -1.5$ ile $-2.2$ nat arası, ışın arama açgözlü aramanın üzerinde) elde eder, ancak çıktılarının $70\%$ kadarı veya daha fazlası tekrarlanan 3-gramlardan oluştuğu için `distinct-3` puanları çöker ($\approx 0.15\text{--}0.30$).

<!--en:81167cad-->
- **Budanmış örneklemenin ideal dengesi:** Saf örnekleme ($\tau = 1$) `distinct-3` $\approx 0.99$ değerine ulaşır fakat düşük olabilirlikten ($\approx -4.0$ nat) muzdariptir; `top-k=20` ve `min-p=0.05` neredeyse aynı çeşitliliği (`distinct-3` $\approx 0.97\text{--}0.99$) korurken belirteç başına log-olasılığı tam bir nat yükseltir ($\approx -2.9$ nat).

<!--en:632b4a2f-->
::: {.slide title="Şaşkınlık Neden Kod Çözücüleri Değil Modelleri Değerlendirir?"}

<!--en:943cfd09-->
[Model Kalitesini Kod Çözücü Seçiminden Ayırma]{.kicker}

<!--en:9f904d20-->
Dil modellemede sık düşülen bir tuzak, kod çözme algoritmalarını sıralamak için şaşkınlığı (veya üretilen metnin model log-olabilirliğini) kullanmaya çalışmaktır:

<!--en:87baffb2-->
- **Şaşkınlık insan metni üzerinde modeli puanlar:** $\textrm{PPL} = \exp(-\frac{1}{T}\sum_t \log P(x_t \mid x_{<t}))$, henüz hiçbir kod çözücü çağrılmadan önce model dağılımlarının **ayrılmış gerçek metin parçalarına** ne kadar olasılık kütlesi atadığını değerlendirir.

<!--en:59ed3865-->
- **Üretilen metnin model olabilirliği neden totolojiktir:** Üretilen çıktıları $\frac{1}{T}\sum_t \log P(\hat{x}_t \mid \hat{x}_{<t})$ ile puanlamak, ortaya çıkan metin yozlaşmış bir döngü (`"and the time traveller and the time traveller..."`) olsa bile her zaman açgözlü aramayı veya ışın aramayı "kazanan" ilan eder.

<!--en:72463ab3-->
- **Doğru kod çözücü değerlendirmesi:** Yozlaşmayı yakalamak için yüzeysel tanı ölçütlerini (`distinct-n`, tekrar oranı), kısıtlı görevlerde referans ölçütlerini (BLEU, COMET, WER) ve açık uçlu üretimde kör insan tercihini (veya kalibre edilmiş hakem değerlendirmelerini) kullanın.

<!--en:28fc4d68-->
::: {.slide title="Çıkarım Karmaşıklığı: Durumsuz O(T²) ve Önbellekli O(T)"}

<!--en:372b3dfb-->
[Otoregresif Üretimin Sistem Maliyeti]{.kicker}

<!--en:c61c7b41-->
- **Durumsuz önek yeniden değerlendirmesi (`step_fn(ids)`):** $t$ adımında ağı $x_{1:t}$ üzerinde baştan çalıştırmak $\sum_{t=1}^T t = O(T^2)$ hücre güncellemesi gerçekleştirir.

<!--en:88289b0e-->
- **Durumlu yinelemeli taşıma (`predict`):** $\mathbf{H}_{t-1} \in \mathbb{R}^h$ durumunu ileri aktarmak **belirteç başına 1 hücre güncellemesine** (toplam $O(T)$) ve her dizi uzunluğunda sabit $512$ baytlık duruma mal olur.

<!--en:1e1e25d2-->
- **Sonraki ufuk (§{num:chap_attention}–§{num:chap_modern_rnn}):** Gradyanların $O(1)$ alanda hayatta kalması için $\mathbf{H}_t$ durumunu geçitlerle/SSM'lerle güçlendirin (§{chap_modern_rnn}) ya da geçmişteki tüm belirteç K/V vektörlerini $O(T)$ bellek maliyetiyle özdikkat üzerinden saklayın (§{chap_attention}–§{num:chap_transformers}).

<!--en:c7f49bfa-->
::: {.slide title="Kavram Kontrolü: Işın Arama, Kesmeler ve Karmaşıklık"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:0cb208d9-->
Kod çözme algoritmalarına ve hesaplama özelliklerine ne kadar hâkim olduğunuzu sınayın:

<!--en:a02a797a-->
1. **Işın aramada fonksiyon değerlendirmeleri:** Sözcük dağarcığı boyutu $|\mathcal{V}| = 1{,}027$, üretim uzunluğu $T = 50$ ve ışın genişliği $w = 4$ iken (erken `<eos>` gelmediğini varsayarak), tüm $|\mathcal{V}|^T$ dizi üzerindeki kapsamlı aramaya kıyasla `beam_search` fonksiyonu 50 adım boyunca `step_fn` fonksiyonunu kaç kez çağırır?

<!--en:b0675967-->
2. **Sivri bir dağılımda top-$p$ ve min-$p$:** $t$ adımında en olası belirtecin olasılığının $P(x_{(1)}) = 0.95$, ikinci sıradakinin $P(x_{(2)}) = 0.04$ olduğunu ve kalan 1025 belirtecin $0.01$ olasılığı paylaştığını varsayın. (a) $p = 0.90$ ile top-$p$ ve (b) $p_{\min} = 0.05$ ile min-$p$ altında tam olarak hangi belirteç veya belirteçler korunur?

<!--en:bdbca0f0-->
3. **Kesmelerin sıcaklık değişmezliği:** `sample_next` fonksiyonu top-$k$, top-$p$ ve min-$p$ kurallarını $P_\tau(x) \propto P(x)^{1/\tau}$ sıcaklık ölçeklemesinden *sonra* uygular. Üç kuraldan hangisi her $\tau > 0$ sıcaklığında **bire bir aynı belirteç destek kümesini** korur?

<!--en:ff395747-->
::: {.slide title="Kavram Kontrolü: Işın Arama, Kesmeler ve Karmaşıklık (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:3491b2b0-->
1. **`beam_search` fonksiyonu `step_fn` fonksiyonuna $1 + 49 \times 4 = 197$ çağrı yapar** (1. adımda başlangıç istemi için 1 çağrı, ardından $2, \ldots, 50$ adımlarında adım başına $w = 4$ çağrı yaparak $1027 + 49 \times 4 \times 1027 = 202{,}319$ aday uzantıyı puanlar); buna karşılık kapsamlı aramada $> 10^{150}$ dizi bulunur.

<!--en:3ed3a13a-->
2. **(a) Top-$p$ ($p = 0.90$) yalnızca $1$ belirteci ($x_{(1)}$) korur;** çünkü $0.95 \ge 0.90$ eşiği şimdiden aşarak tamamen açgözlü davranır ve $4\%$ olasılıklı ikinci adayı dışarıda bırakır. **(b) Min-$p$ ($p_{\min} = 0.05$) de $1$ belirteci ($x_{(1)}$) korur;** çünkü kesme eşiği $0.05 \times 0.95 = 0.0475 > 0.04$ olur ($P(x_{(2)}) \ge 0.0475$ olduğunda ise $x_{(2)}$ belirtecini de korur).

<!--en:d384d9c4-->
3. **Top-$k$ kuralı $\tau > 0$ değişimine karşı değişmezdir:** $p \mapsto p^{1/\tau}$ dönüşümü tüm $\tau > 0$ için kesin artan olduğundan tüm belirteçlerin sıra düzenini korur; dolayısıyla ilk $k$ belirteç asla değişmez (buna karşılık $\tau$ dağılımı düzleştirdikçe veya sivrilttikçe top-$p$ ve min-$p$ destek boyutunu değiştirir).

<!--en:6f976ef6-->
::: {.slide title="Özet: Kod Çözme Stratejilerinin Karşılaştırması"}

<!--en:408fcbdb-->
[Temel Çıkarımlar]{.kicker}

<!--en:a28594fa-->
| Strateji | Seçim / Budama Kuralı | Temel Hiperparametre | Dağılım Şekline Uyarlanabilirlik | Adım Başına Model Çağrısı | Başlıca Kullanım Alanı ve Hata Kipi |

<!--en:88b79d39-->
| **Açgözlü kod çözme** | $x_t = \operatorname*{argmax}_{x} P(x \mid x_{<t})$ | Yok ($\tau = 0$) | Deterministik tek tepe | $1$ | Hızlı temel ölçüt; uzağı göremez ve deterministik tekrar döngülerine kilitlenir |

<!--en:92908a68-->
| **Işın arama** | $\frac{1}{T^\beta}\sum \log P$ ile en iyi $w$ öneki tut | Genişlik $w$, uzunluk üssü $\beta \approx 0.75$ | Paralelde $w$ yol izler | $w$ | Kısıtlı görevlerde (MT, ASR) standart; açık uçlu metinde yine döngüye girer |

<!--en:891be1ca-->
| **Sıcaklık örneklemesi** | $P_\tau(x) \propto \exp(o_x / \tau)$ dağılımından örnekle | Sıcaklık $\tau > 0$ | Tekbiçimli sivriltir ($\tau < 1$) veya düzleştirir ($\tau > 1$) | $1$ | Entropiyi genel ölçekte yeniden şekillendirir; kuyruğu soğutmak tepe çeşitliliğini de öldürür |

<!--en:d211dd93-->
::: {.slide title="Özet: Kod Çözme Stratejilerinin Karşılaştırması (Devamı)"}

<!--en:408fcbdb-2-->
[Temel Çıkarımlar]{.kicker}

<!--en:a28594fa-2-->
| Strateji | Seçim / Budama Kuralı | Temel Hiperparametre | Dağılım Şekline Uyarlanabilirlik | Adım Başına Model Çağrısı | Başlıca Kullanım Alanı ve Hata Kipi |

<!--en:de4e8616-->
| **Top-$k$ örneklemesi** | $P_\tau$ içindeki ilk $k$ sıradan örnekle | Sayı $k \in \{1, \ldots, \lvert\mathcal{V}\rvert\}$ | Model güveninden bağımsız **sabit $k$ boyutu** | $1$ | $k$ sırasının ötesindeki kuyruğu keser; dağılım sivriyken $k-1$ kötü belirteci içeri alır |

<!--en:f6e50e7f-->
| **Top-$p$ (çekirdek)** | $\sum_{i=1}^K P_\tau(x_{(i)}) \ge p$ olan en küçük baş kısım | Birikimli kütle $p \in (0, 1)$ (örneğin $0.9$) | **Kütleye uyarlanır** (sivriyken daralır, düzken genişler) | $1$ | Entropiye uyum sağlar; yüksek $\tau$ değerinde düz kuyrukta yüzlerce belirtece yayılabilir |

<!--en:34b4d761-->
| **Min-$p$ örneklemesi** | $\{x : P_\tau(x) \ge p_{\min} P_\tau(x_{(1)})\}$ kümesini tut | Bağıl taban $p_{\min}$ (örneğin $0.05$) | **Güvene uyarlanır** (lider $P_{\max}$ ile doğrudan ölçeklenir) | $1$ | Sıcaklıklar genelinde gürbüzdür; düz dağılımların gürültü kuyruğunu süpürmesini önler |
