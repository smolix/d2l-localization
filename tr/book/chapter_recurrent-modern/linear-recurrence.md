<!--en:075ae896-->
# Doğrusal Yinelemeler ve Paralel Taramalar

<!--en:4ac014eb-->
:numref:`sec_lstm` içindeki geçitli ağlar bilgiyi yüzlerce adım boyunca koruyabilir, ancak her adımın geçitleri ve adayı bir önceki $\mathbf{h}_{t-1}$ durumuna bağlı olduğu için diziyi yine belirteç belirteç işlerler. $4{,}096$ belirteçlik bir dizide bir GRU $4{,}096$ ardışık güncelleme yürüterek eğitim sırasında GPU'nun büyük bölümünü boşta bırakırken, bir Transformer büyük matris çarpımları aracılığıyla tüm konumları paralel işler. Bir yinelemeli ağ, tüm konumlar boyunca paralel eğitilirken $O(1)$ durumlu otoregresif üretimi koruyabilir mi?

<!--en:67051a91-->
Evet: geçitler ve aday yalnızca mevcut $\mathbf{x}_t$ girdisine bağlı hale gelir gelmez yineleme $\mathbf{h}_{t-1}$ cinsinden *doğrusal* (daha doğrusu *afin*) olur. Afin güncellemeler tıpkı önek toplamları gibi birleşmeli olarak birleştirilebilir :cite:`Hillis.Steele.1986` ve tüm $T$ durumu $\lceil \log_2 T \rceil$ paralel turda hesaplar. Aşağıda skaler bir sönümlemeden :citet:`Feng.Tung.Ahmed.ea.2024` tarafından önerilen minimal GRU (`MinGRU`) mimarisine ilerliyor, paralel birleşmeli taramayı gerçekleştiriyor, bayt düzeyinde WikiText-103 üzerinde `MinGRU` modelini değerlendiriyor ve $16{,}384$ belirtece kadar hem ardışık GRU'lara hem de nedensel dikkate karşı gerçek çalışma süresi ölçeklenmesini ölçüyoruz.

<!--en:553186e2-->
## Doğrusal Yinelemeler

<!--en:2cb474b8-->
### Tek Bir Sönümlenen Sayı

<!--en:eb03fda8-->
Önceki değerinin sabit bir $a \in (0, 1)$ kesrini koruyan ve $x_t$ girdisini ekleyen skaler bir $h_t$ durumuyla başlayalım:

<!--en:2b4858d8-->
:eqref:`eq_lr-scalar` bağıntısını açmak, $h_t$ durumunu doğrudan geçmiş girdiler cinsinden ifade eder:

<!--en:734ee400-->
Her $h_t$, yarı ömrü $\ln 2 / \ln(1/a)$ adım ($a = 0.9$ için $\approx 7$ adım; $a = 0.999$ için $\approx 693$ adım) olan geçmiş girdilerin üstel ağırlıklı bir hareketli ortalamasıdır ve $\partial h_t / \partial x_s = a^{t-s}$ gradyanı da bire bir aynı hızda sönümlenir.

<!--en:c91506e0-->
### Girdiye Bağlı Sönümleme

<!--en:3f17df55-->
Girdiye bağlı eleman bazında $\mathbf{a}_t \in (0, 1)^d$ sönümlemesine ve $\mathbf{b}_t \in \mathbb{R}^d$ *yazma* vektörüne sahip bir $\mathbf{h}_t \in \mathbb{R}^d$ vektör durumuna genelleştirmek şu afin yinelemeyi verir:

<!--en:46afd3b3-->
:eqref:`eq_affine_recurrence` bağıntısını açmak, $a^{t-s}$ kuvvetini aradaki sönümlemelerin birikimli çarpımıyla değiştirir:

<!--en:87427059-->
$\mathbf{a}_t$ ve $\mathbf{b}_t$ yalnızca $\mathbf{x}_t$ girdisine bağlı olduğundan, yineleme çalışmadan önce tüm $T$ sönümleme ve yazma vektörü dizi boyunca paralel olarak hesaplanabilir. Ayrıca her $\mathbf{a}_r \in (0, 1)^d$ olduğundan, geçmiş yazmalar hiçbir zaman patlamadan seçici olarak korunabilir ($\mathbf{a}_r \approx \mathbf{1}$) veya temizlenebilir ($\mathbf{a}_r \approx \mathbf{0}$).

<!--en:f9fd904b-->
### Minimal GRU

<!--en:e67efe9d-->
:numref:`sec_gru` içindeki standart GRU mimarisinde önceki $\mathbf{h}_{t-1}$ durumunun girdiği üç yere bakalım:

<!--en:4f6d73de-->
bunu $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$ izler. İşaretli üç yinelemeli bağımlılığı kaldırmak ($\mathbf{r}_t$ sıfırlama geçidini tamamen ortadan kaldırır), :citet:`Feng.Tung.Ahmed.ea.2024` tarafından önerilen *minimal GRU* (*minGRU*) katmanını verir:

<!--en:cd1cdd19-->
Bu, $\mathbf{a}_t = \mathbf{z}_t$ sönümlemeli ve $\mathbf{b}_t = (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$ yazmalı bir :eqref:`eq_affine_recurrence` afin yinelemesidir ve katmanın parametre sayısını $6d^2$ değerinden $2d^2$ değerine indirir. Tek bir minGRU katmanı geçidini halihazırda $\mathbf{h}_{t-1}$ içinde bulunan bilgiye koşullandıramasa da, birden fazla minGRU bloğunu konum bazında MLP'lerle üst üste dizmek zaman boyunca paralel hesaplamadan ödün vermeden bu yeteneğin bir bölümünü geri kazandırır: her katmanın geçitleri alttaki katmanın durumlarını görür. Bu, bir GRU'nun her adımda sahip olduğu duruma bağlı geçitlemeden katman başına bir tur sağlar. :numref:`subsec_dn-state-tracking`, sabit sayıda turun neyi yapamayacağını ölçer.

<!--en:ab53b684-->
## Paralel Taramalar

<!--en:faccc20b-->
### Afin Adımları Birleştirme

<!--en:527f381a-->
Açılmış :eqref:`eq_lr-unrolled-gated` toplamını tüm $t = 1, \ldots, T$ için saf biçimde hesaplamak $O(T^2)$ işlem gerektirir. Bunun yerine fonksiyon bileşkesinin birleşme özelliğinden yararlanıyoruz. $t$ adımının $\mathbf{h} \mapsto \mathbf{a}_t \odot \mathbf{h} + \mathbf{b}_t$ afin dönüşümünü $(\mathbf{a}_t, \mathbf{b}_t)$ çiftiyle gösterelim. Adım 1 ve ardından adım 2 uygulandığında $\mathbf{a}_2 \odot (\mathbf{a}_1 \odot \mathbf{h} + \mathbf{b}_1) + \mathbf{b}_2$ elde edilir; bu da katsayıları şöyle olan bir başka afin dönüşümdür:

<!--en:9b2f721a-->
Fonksiyon bileşkesi birleşmeli olduğundan ve herhangi bir adım bloğunun bileşkesi yine aynı boyutta tek bir $(\mathbf{a}, \mathbf{b})$ çifti olduğundan, $\mathbf{h}_0 = \mathbf{0}$ başlangıcından $\mathbf{h}_1, \ldots, \mathbf{h}_T$ durumlarını hesaplamak $\bullet$ işlemi altında birleşmeli bir önek *taramasına* indirgenir ($\mathbf{h}_t$, $t$. önekin ikinci bileşeninden okunur).

<!--en:048b650e-->
### İkiye Katlama Çizelgesi

<!--en:9edab3e0-->
:numref:`fig_scan_tree`, :citet:`Hillis.Steele.1986` tarafından önerilen paralel ikiye katlama çizelgesini $T = 8$ adım üzerinde gösterir. $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$ turlarında her konum, kendisinden $2^r$ adım aralığı gerideki konumla birleşir. $\lceil \log_2 T \rceil$ turdan sonra her konum kendi tam önekini tutar.

<!--en:ea68843a-->
![Sekiz adım üzerinde paralel bir tarama. Her kutu değerinin hangi adımları birleştirdiğini gösterir; $(1{:}4)$ ifadesi 1 ile 4 arasındaki adımlar anlamına gelir. Her turda her konum sabit bir adım aralığı gerideki konumla mavi oklarla birleşir ve adım aralığı turdan tura ikiye katlanır; kesikli oklar bir değeri değiştirmeden kopyalar. Camgöbeği kutular tam önekleri tutar. $\log_2 8 = 3$ turdan sonra her konum tam öneke ulaşır.](../img/mdl-modernrnn-scan-tree.svg)

<!--en:c677c2e4-->
Hillis–Steele ikiye katlama çizelgesi $\lceil \log_2 T \rceil$ paralel tur boyunca $O(T \log_2 T)$ birleştirme yaparken, :citet:`Blelloch.1990` tarafından önerilen *iş açısından verimli* yukarı süpürme / aşağı süpürme ağaç çizelgesi daralan $2\lceil \log_2 T \rceil$ tur boyunca $\sim 2T$ birleştirme yapar.

<!--en:507bf689-->
Özlü ikiye katlama çizelgesini `associative_scan` olarak yazıyoruz.

<!--en:e4af7dfc-->
XLA'nın yerleşik, iş açısından verimli `jax.lax.associative_scan` fonksiyonunu çağırıyoruz.

<!--en:869d223f-->
### Gerçekleştirim

<!--en:f2035749-->
`linear_scan`, isteğe bağlı bir $\mathbf{h}_0$ başlangıç durumunu ilk yazmaya $\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$ biçiminde katarak zaman ekseni (eksen 1) boyunca :eqref:`eq_affine_recurrence` bağıntısının tüm $\mathbf{h}_1, \ldots, \mathbf{h}_T$ durumlarını hesaplar.

<!--en:5701493e-->
`linear_scan` fonksiyonunu ikinin kuvveti olmayan $T = 100$ uzunluğunda adım adım ilerleyen ardışık bir döngüye karşı doğrulayalım.

<!--en:1ecba678-->
Paralel tarama ve ardışık döngü float32 yuvarlama toleransına ($< 10^{-6}$) kadar uyuşur.

<!--en:f8151318-->
## Doğrusal Yinelemeli Bir Dil Modeli

<!--en:ac4e0e12-->
### Metin Üzerinde minGRU

<!--en:f66dc32e-->
`linear_scan` fonksiyonunu iki doğrusal izdüşümün ($\mathbf{W}_\textrm{z}$ ve $\mathbf{W}_\textrm{h}$) etrafına sarmak, `d2l.SeqLM` için doğrudan takılabilir bir dizi karıştırıcısı olarak `MinGRU` :eqref:`eq_mingru` katmanını gerçekleştirir.

<!--en:c39b4c56-->
Geçitlerden $\mathbf{h}_{t-1}$ durumunu çıkarmak bayt düzeyinde WikiText-103 üzerinde ne kadar modelleme kalitesine mal olur? :numref:`subsec_deep-rnn` ile bire bir aynı kurulumu kullanarak (`d2l.SeqLM` içinde 4 blok, 128 baytlık pencereler, 1000 adım), önce `text_model` fonksiyonunu ve üç karşılaştırma kolunu (`arms`) tanımlıyoruz: `GRU` ($d = 256$, $3.81\textrm{M}$ parametre), eşit genişlikte `minGRU` ($d = 256$, $2.76\textrm{M}$ parametre) ve eşit parametre sayısına genişletilmiş `minGRU` (`minGRU, d=302`, $3.81\textrm{M}$ parametre):

<!--en:516497af-->
128 baytlık `WikiText103` veri kümesini yüklüyor, üç kolun tamamında `d2l.text_table` çalıştırıyor ve incelemek üzere eğitilen ilk `minGRU` modelini saklıyoruz:

<!--en:78a5f29d-->
Eşit genişlikte ($d = 256$) `minGRU`, `GRU` modelinin $\sim 0.05$ nat/bayt gerisinde tamamlar ($1.35$ karşısında $1.30$); eşit parametre sayısında (`minGRU, d=302`) ise farkın yaklaşık beşte ikisini kapatarak ($\sim 1.33$) :numref:`subsec_deep-rnn` içindeki yalın $\tanh$ RNN modelinin hemen yanına yerleşir, dikkat temel çizgisini ($1.38$) geride bırakır ve ardışık bir döngü yerine paralel taramayla eğitilir.

<!--en:6f13ac1c-->
### Eğitilmiş Modelin İçi

<!--en:cd6d0c1b-->
`minGRU` modelinin yinelemeli durumuna ne kadar dayandığını denetlemek için, eğitilmiş $d = 256$ modelini her adımdan önce durumu sıfırlanmış olarak değerlendiriyoruz (`StateReset`; böylece $\mathbf{h}_t = \mathbf{b}_t$ yalnızca mevcut bayta bağlı olur).

<!--en:83eff573-->
Durumu sıfırlamak doğrulama kaybını $1.35$ düzeyinden $2.48$ nat/bayt düzeyine çıkarır (özünde :numref:`sec_gpt` içindeki $2.45$ nat/baytlık deneysel bayt-ikili temel çizgisi); bu da $1.1$ nat/bayttan fazlasının durumda taşınan bağlamdan geldiğini doğrular.

<!--en:5bfe6149-->
Eğitimden önce ve sonra ilk bloktaki $\mathbf{z}_t$ güncelleme geçidi sönümlemelerinin dağılımını da inceleyebiliriz. `d2l.SeqLM` sınıfına `first_mixer_input` metodunu eklemek, ilk karıştırıcıya beslenen normalleştirilmiş belirteç gömmelerini çıkarmamızı sağlar.

<!--en:4eaa1a18-->
Bir doğrulama mini yığınını hem eğitilmemiş bir `minGRU` hem de eğitilmiş `model` nesnemiz üzerinde `first_gates` içinden geçirmek, $0.5$, $0.9$ ve $0.99$ değerlerini aşan güncelleme geçitlerinin oranını tablolaştırır:

<!--en:09683d25-->
Eğitim, yarı ömrü $\ge 7$ bayt ($g > 0.9$) olan geçitlerin payını on kattan fazla artırarak ($\sim 1\%$ düzeyinden yaklaşık $18\%$ düzeyine) 128 baytlık pencereler üzerinde gereken sözcük düzeyindeki zaman ölçekleriyle eşleşir; buna karşılık sıfır ek girdili ilklemeden başlayan geçitlerin neredeyse hiçbiri $g > 0.99$ (yarı ömür 69 bayt) düzeyine ulaşamaz.

<!--en:bb396fe5-->
## Dikkate Karşı Maliyet

<!--en:3ea1e294-->
### İş, Derinlik ve Bellek

<!--en:7a20e199-->
:numref:`tab_linear-recurrence-cost`, $T$ belirteç boyunca $d$ genişliğindeki bir katmanın asimptotik eğitim işini, ardışık derinliğini ve otoregresif üretim durumunu karşılaştırır.

<!--en:c098b47f-->
:Sabit çarpanlara kadar $T$ belirteç üzerinde $d$ genişliğindeki bir katmanın maliyeti.

<!--en:ab2e7ff7-->
| Katman | Eğitim işi | Arka arkaya adım sayısı | Üretimde bellek |

<!--en:6c6b5287-->
| GRU, her seferinde bir adım | $T d^2$ | $T$ | $d$ |

<!--en:bdf03237-->
| minGRU, ikiye katlamalı tarama | $T d^2 + T d \log_2 T$ | $\log_2 T$ | $d$ |

<!--en:9229226f-->
| minGRU, iş açısından verimli tarama | $T d^2 + T d$ | $2 \log_2 T$ | $d$ |

<!--en:884ea703-->
| Nedensel dikkat | $T d^2 + T^2 d$ | birkaç matris çarpımı | $2 T d$ |

<!--en:65d996a9-->
Hem `GRU` hem de `minGRU` $O(Td^2)$ izdüşüm işi yapar ve kod çözme sırasında $O(d)$ boyutlu bir durum vektörü taşır; ancak `minGRU` ardışık eğitim derinliğini $T$ matris-vektör adımından $O(\log_2 T)$ eleman bazında tarama turuna indirir. Nedensel dikkat eğitim sırasında $O(1)$ ardışık derinliğe sahiptir; ancak dikkat puanı ve karıştırma işi $O(T^2 d)$ olarak karesel büyür ($8Td^2$ izdüşüm FLOP maliyetini $T \approx 4d$ civarında geçer) ve çıkarım KV önbelleği $2Td$ olarak doğrusal büyür.

<!--en:709e074b-->
### Ölçülen Maliyet

<!--en:388695b3-->
Bu ölçeklenme yasalarının gerçek donanım üzerinde nerede kesiştiğini görmek için, dizi uzunluğu $T$ değeri $512$ ile $16{,}384$ arasında taranırken yığın başına toplam belirteç sayısını $B \times T = 65{,}536$ değerinde sabit tutarak $d = 256$ genişliğinde float16 ile bir ileri artı geri geçişin süresini ölçüyoruz. Toplam belirteç sayısı sabitken maliyeti $T$ cinsinden kesin olarak doğrusal olan her katman düz bir eğriye sahip olacak, buna karşılık $O(T)$ ardışık adımın veya $O(T^2)$ ikili işin baskın olduğu bir katmanın çalışma süresi $T$ her ikiye katlandığında iki katına çıkacaktır.

<!--en:83efca2c-->
`time_call` fonksiyonunu $T \in \{512, 1024, 2048, 4096, 8192, 16384\}$ dizi uzunlukları boyunca taramak, log–log eksenlerde `GRU`, `minGRU` ve `attention` modellerinin gerçek çalışma sürelerini karşılaştırır:

<!--en:3024f70d-->
Deneysel ölçeklenme eğrileri :numref:`tab_linear-recurrence-cost` ile örtüşür:

<!--en:d00847cc-->
- **`GRU`:** her uzunlukta en yavaştır; $T$ ardışık adımı zaman boyunca paralelleştirilemediği için $T = 512$ ile $16{,}384$ arasında $15\times$ kattan fazla büyür.

<!--en:a2601424-->
- **`minGRU`:** dizi uzunluğundaki 32 katlık artışın tamamı boyunca neredeyse düzdür.

<!--en:9779167c-->
- **`attention`:** $O(Td^2)$ izdüşümlerin ve bellek trafiğinin baskın olduğu $T \approx 2{,}048$ uzunluğuna kadar neredeyse düzdür, ardından $O(T^2 d)$ dikkat terimi baskın hale geldiğinde her ikiye katlamada $2\times$ artışa doğru yukarı bükülür.

<!--en:76e47856-->
`minGRU` katmanının ikiye katlamalı taraması $50\%$ oranının altında büyür; kısa uzunluklarda daha hızlı olan `attention`, onu $T = 4{,}096$ yakınında geçer ve $T = 16{,}384$ uzunluğunda yaklaşık $2.5\times$ gerisinde kalır.

<!--en:96784ed1-->
`minGRU` katmanının iş açısından verimli taraması düz kalır ve her uzunlukta `attention` modelinden daha hızlıdır; $T = 16{,}384$ uzunluğunda yaklaşık $14\times$ daha hızlıdır.

<!--en:cff0613c-->
`minGRU` modelinde hâlâ eksik olan şey, çok zaman ölçekli bellekleri ilklemek ve denetlemek için yapılandırılmış bir yoldur; :numref:`sec_ssm` bu soruyu sürekli zamanlı durum uzayı modelleri aracılığıyla ele alır.

<!--en:30ac03ff-->
## Özet

<!--en:2cde00c0-->
Yinelemeli bir katmanın geçitlerinden önceki $\mathbf{h}_{t-1}$ durumunu çıkarmak, adımları $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$ kuralıyla birleşmeli olarak birleşen bir $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ afin yinelemesi verir. Birleşmeli bir tarama, kod çözme sırasında $O(1)$ durumlu ardışık güncellemeleri korurken eğitim sırasında tüm $T$ durumu $O(\log_2 T)$ paralel turda hesaplar. GRU mimarisine uygulandığında bu sadeleştirme `MinGRU` katmanını üretir; bu katman bayt düzeyinde WikiText-103 üzerinde parametre sayısı eşleştirilmiş yalın bir RNN ile eşleşirken (tam bir GRU'nun yaklaşık $0.03$ nat/bayt gerisinde), $16{,}384$ belirtece kadar belirteç başına neredeyse sabit sürede eğitilir; bu da uzun bağlamlarda ardışık bir GRU'dan on kattan fazla ve karesel dikkatten birkaç kat daha hızlıdır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:c6872e78-->
1. **Bileşke altında kapalılık.** Paralel bir tarama birleşme özelliğinden fazlasını gerektirir: herhangi bir ardışık adım dizisinin bileşkesi tek bir adımla aynı sayıda sayıyla tanımlanabilmelidir ki her birleştirme aynı maliyete sahip olsun.
    1. Her çarpımın çarpanlarını doğru sırada tutarak :eqref:`eq_scan_combine` bağıntısını yoğun $\mathbf{A}_t \in \mathbb{R}^{d \times d}$ matrislerine sahip $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$ yinelemesine genelleştirin. Bir birleştirmenin ve bir ardışık adımın çarpma-toplama işlemlerini sayın. $T = 4096$ ve $d = 64$ değerlerinde yaklaşık $T \log_2 T$ birleştirme yapan ikiye katlamalı taramanın toplam işini döngünün işiyle karşılaştırın. Bu karşılaştırma yoğun geçiş matrisleri hakkında ne düşündürür?
    1. $h \mapsto \tanh(w_t h + c_t)$ skaler adımı için $w_1, w_2 \neq 0$ olan iki adımın bileşkesinin hiçbir $w$ ve $c$ için $h \mapsto \tanh(w h + c)$ biçiminde olmadığını gösterin. Bir taramanın $k$ adımın bileşkesini temsil etmek için ne saklaması gerekirdi?

<!--en:2ffdb390-->
1. [code] **Doğrudan yol.** Skaler sönümlemeler için açılmış :eqref:`eq_lr-unrolled-gated` toplamı, bir tarama olmadan $P_t = a_1 a_2 \cdots a_t$ birikimli çarpımlarından ve tek bir birikimli toplamdan hesaplanabilir.
    1. $h_t = P_t \sum_{s=1}^{t} b_s / P_s$ olduğunu gösterin. Bunu kütüphanedeki `cumprod` ve `cumsum` ile gerçekleştirin ve 0.9 yakınından çekilen sönümlemeler üzerinde 32 bitlik kayan noktalı sayılarda `linear_scan` ile karşılaştırın. Hangi uzunlukta başarısız olur ve tarama orada neden başarısız olmaz?
    1. :citet:`Feng.Tung.Ahmed.ea.2024`, sönümlemelerin ve yazmaların logaritmalarıyla çalışıp toplamı birikimli bir log-sum-exp ile değiştirerek formülü onarır. Bu onarımı gerçekleştirin. Yazmaların işaretleri konusunda ne gerektirir ve yazarlar bunu nasıl düzenler?

<!--en:98fa5295-->
1. [code] **Adayın doğrusal olmaması.** `MinGRU`, $\tilde{\mathbf{h}}_t$ adayı üzerinde bir $\tanh$ korurken :citet:`Feng.Tung.Ahmed.ea.2024` doğrusal bir aday kullanır.
    1. $\mathbf{h}_0 = \mathbf{0}$ değerinden başlayarak $\mathbf{h}_t$ durumunun her koordinatını $\tilde{\mathbf{h}}_1, \ldots, \tilde{\mathbf{h}}_t$ adaylarının ağırlıklı bir toplamı olarak yazın. Ağırlıkların negatif olmadığını ve toplamlarının en fazla bir olduğunu gösterin; ardından $\tanh$ varken ve yokken her uzunlukta geçerli olan bir $|\mathbf{h}_t|$ sınırı türetin.
    1. $\tanh$ fonksiyonunu kaldırın, bu bölümün dil modelini `d2l.train_text` ile iki kez eğitin ve doğrulama kaybını `MinGRU` modelinin iki çalıştırmasıyla karşılaştırın. Fark, çalıştırmalar arasındaki yayılımdan daha büyük müdür? Gözlemlediklerinizi sınırınızla ilişkilendirin.

<!--en:8351519d-->
1. [code] **Durum aktarımı.** `linear_scan` bir başlangıç durumu kabul eder; böylece uzun bir dizi parçalar halinde işlenebilir.
    1. $T$ uzunluğundaki bir diziyi $\tau$ uzunluğunda parçalara bölün, her parçada bir öncekinin son durumundan başlayarak taramayı çalıştırın ve uç uca eklenen durumların tüm dizi üzerindeki tek bir çağrıyla eşleştiğini denetleyin.
    1. Şimdi her parça sınırında taşınan durum üzerinden geçen gradyanları durdurun. Durumlar değişmez. $t$ adımındaki kaybın gradyanına yapılan hangi katkılar ortadan kalkar ve eğitilmiş model metin üretirken hangi bağımlılıkları yine de kullanabilir? Zamanda kesilmiş geriye yayılımla (:numref:`sec_bptt`) karşılaştırın.

<!--en:23b396e6-->
1. [code] **İş açısından verimli taramalar.** ● Özyinelemeli bir çizelge ikiye katlama çizelgesinden daha az iş yapar: diziyi yarıya indiren bitişik çiftleri birleştirin; her ikinci öneki veren yarı uzunluktaki diziyi özyinelemeli olarak tarayın; ardından kalan her öneki bir birleştirme daha yaparak elde edin.
    1. $T = 2^k$ için her çizelgenin birleştirme sayısını ve birleştirme turu sayısını sayın ve her ikisini $T = 16384$ değerinde döngünün $T - 1$ adımıyla karşılaştırın.
    1. Her iki çizelgeyi dilimleme kullanarak gerçekleştirin, ikisini de `sequential_scan` ile denetleyin ve :numref:`subsec_linear-recurrence-cost` içindeki ölçüm uzunluklarında sürelerini ölçün. Sürelerin oranı birleştirmelerin oranını izler mi? Kısa uzunluklarda neden izlemeyebileceğini açıklayın.

<!--en:7b3a7b51-->
[Tartışmalar](https://d2l.discourse.group/t/36885)

<!--en:7ec304cd-->
Doğrusal yinelemeler ve paralel birleşmeli taramalar<br>**afin durum geçişleri · minimal GRU (minGRU) · birleşmeli önek taramaları · dikkat ile karmaşıklık karşılaştırması**

<!--en:1a0384ee-->
::: {.slide title="Doğrusal Olmayan Yinelemenin GPU Paralellik Darboğazı"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:b0232b52-->
- **Ardışık darboğaz:** $T = 4{,}096$ belirteçte doğrusal olmayan bir GRU, $t$ adımı $\tanh(\cdot)$ içindeki $\mathbf{h}_{t-1}$ durumunu beklediği için $4{,}096$ seri adım başlatır.

<!--en:807e44a0-->
- **Doğrusallaştırma atılımı:** Geçitlerden $\mathbf{h}_{t-1}$ bağımlılığını kaldırmak geçişi afin yapar ($\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$).

<!--en:9055e57b-->
- **Logaritmik derinlik:** Afin geçişler $\log_2 4{,}096 = 12$ paralel turda birleşmeli olarak birleşir.

<!--en:81c26246-->
::: {.slide title="Üstel Hareketli Toplam Olarak Skaler Doğrusal Yineleme"}

<!--en:1fc1aaf9-->
[Doğrusal Yineleme Temelleri]{.kicker}

<!--en:c805daee-->
- **Dürtü yanıtı:** $s=1$ adımındaki bir birim darbe, $\tau_{1/2} = \ln 2 / \ln(1/a)$ yarı ömrüyle $a^{t-1}$ olarak geometrik biçimde sönümlenir.

<!--en:37c7dca9-->
- **İleri–geri bakışımı:** Geriye doğru $\partial h_t / \partial x_s = a^{t-s}$ duyarlılığı, ileriye doğru koruma ağırlığıyla bire bir örtüşür.

<!--en:da9ffc0e-->
::: {.slide title="Girdiye Bağlı Afin Vektör Yinelemeleri"}

<!--en:ea2761b6-->
[Zamanla Değişen Sönümlemeler]{.kicker}

<!--en:1c2fa51f-->
- **Paralel ön hesaplama:** $\mathbf{a}_t, \mathbf{b}_t$ yalnızca $\mathbf{x}_t$ girdisine bağlı olduğundan, tüm $T$ geçit ve yazma tek bir yığınlanmış GEMM işleminde hesaplanır.

<!--en:0ad40049-->
- **Seçici saat geçitlemesi:** Önemli belirteçler yeni olgular yazmak için $a_{t,i} \approx 0$ ayarlarken, dolgu belirteçleri belleği sönümlemeden dondurmak için $a_{t,i} \approx 1$ ayarlar.

<!--en:c6648962-->
::: {.slide title="Standart GRU Mimarisinden Minimal GRU (minGRU) Türetimi"}

<!--en:aa03a86b-->
[minGRU Mimarisi]{.kicker}

<!--en:3e07d0a3-->
- **Yinelemeli geçit girdilerini bırakma:** Standart GRU'dan $\mathbf{W}_{\textrm{hz}}\mathbf{h}_{t-1}$, $\mathbf{W}_{\textrm{hr}}\mathbf{h}_{t-1}$ ve $\mathbf{W}_{\textrm{hh}}(\mathbf{r}_t \odot \mathbf{h}_{t-1})$ terimlerini çıkarır (Feng vd., 2024).

<!--en:6d936477-->
- **Tıkız ve taramaya hazır:** Parametreleri $3\times$ azaltır ($6d^2 \to 2d^2$) ve doğrudan $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ kalıbına uyar.

<!--en:e46e2bbc-->
::: {.slide title="Tek Doğrusal Katmanın Kaybettiği ve Derinliğin Geri Kazandırdığı"}

<!--en:141be7ae-->
[İfade Gücü Ödünleşimi]{.kicker}

<!--en:049372e0-->
- **Tek katman körlüğü:** $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$ ifadesi $\mathbf{h}_{t-1}$ durumunu inceleyemediğinden, 1 katmanlı bir `minGRU` bir bellek yuvasının halihazırda dolu olup olmadığını anlayamaz ve sonraki rakamlarda üzerine yazar.

<!--en:db3a8eda-->
- **Derinlik katman başına bir tur durum koşullandırması ekler:** 2 bloklu bir dizide Katman 1'in $\mathbf{h}_t^{(1)}$ durumu geçmişi özetler; böylece Katman 2'nin $\mathbf{z}_t^{(2)}$ geçidi paralel tarama eğitimini korurken yuvayı kilitleyebilir.

<!--en:090aa603-->
::: {.slide title="Afin Durum Geçişlerinin Birleşmeli Bileşkesi"}

<!--en:a33813a5-->
[Paralel Taramaların Cebiri]{.kicker}

<!--en:0cdb1536-->
- **Bileşke altında kapalılık:** İki afin adımı $f_2(f_1(\mathbf{h}))$ birleştirmek, $O(d)$ eleman bazında işle $d$ genişliğinde tek bir $(\mathbf{A}, \mathbf{B})$ afin çifti üretir.

<!--en:802bff53-->
- **Birleşmeli (değişmeli değil):** Gruplama sırası sonucu değiştirmez ve zaman boyunca paralel ağaç indirgemelerinin önünü açar.

<!--en:62fe75bb-->
::: {.slide title="Hillis–Steele Paralel İkiye Katlamalı Tarama Çizelgesi"}

<!--en:20cd62bf-->
[Paralel Önek Taraması]{.kicker}

<!--en:bfe69a5b-->
- **İkiye katlanan adım aralığı çizelgesi (Hillis ve Steele, 1986):** $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$ turlarında her $t > 2^r$ konumu, $t - 2^r$ konumuyla paralel olarak birleşir:
  $$\text{stride } s = 1 \to 2 \to 4 \to \cdots \to 2^{\lceil\log_2 T\rceil - 1}$$

<!--en:d4230553-->
- **İkiye katlama ve iş açısından verimli ağaçlar:** Hillis–Steele $\lceil \log_2 T \rceil$ tur boyunca $O(T \log_2 T)$ birleştirme yaparken, Blelloch'un yukarı süpürme / aşağı süpürme ağacı (Blelloch, 1990) $2\lceil \log_2 T \rceil$ tur boyunca $\sim 2T$ birleştirme yapar.

<!--en:5f503ad5-->
::: {.slide title="associative_scan ve linear_scan Gerçekleştirimi" only="pytorch"}

<!--en:48bd9be4-->
[Tarama Kodu Mimarisi]{.kicker}

<!--en:6c06d3df-->
`associative_scan`, ikiye katlanan $s = 1, 2, 4, \ldots$ adım aralıklarında `earlier = x[:, :-s]` ve `later = x[:, s:]` dilimlerini alır:

<!--en:4dcbf897-->
- **Başlangıç durumlarını işleme (`h0`):** `linear_scan(a, b, h0)`, önek taramasını başlatmadan önce sıfırdan farklı bir $\mathbf{h}_0$ başlangıç durumunu ilk adımın yazmasına ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) katarak parçadan parçaya durum aktarımını mümkün kılar.

<!--en:858f2de0-->
::: {.slide title="jax.lax.associative_scan ile linear_scan Gerçekleştirimi" only="jax"}

<!--en:48bd9be4-2-->
[Tarama Kodu Mimarisi]{.kicker}

<!--en:9f7af8cc-->
`linear_scan`, afin `combine` işlemini XLA'nın iş açısından verimli `jax.lax.associative_scan` fonksiyonuna devreder:

<!--en:4dcbf897-2-->
- **Başlangıç durumlarını işleme (`h0`):** `linear_scan(a, b, h0)`, önek taramasını başlatmadan önce sıfırdan farklı bir $\mathbf{h}_0$ başlangıç durumunu ilk adımın yazmasına ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) katarak parçadan parçaya durum aktarımını mümkün kılar.

<!--en:cb638701-->
::: {.slide title="Paralel Taramayı Ardışık Adımlamaya Karşı Doğrulama"}

<!--en:eb538359-->
[Tarama Gerçekleştirimi]{.kicker}

<!--en:c7a6206d-->
`linear_scan(a, b, h0)`, isteğe bağlı bir $\mathbf{h}_0$ başlangıç durumunu ilk yazmaya ($\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$) katar ve zaman ekseni boyunca birleşmeli önek taramasını çalıştırır:

<!--en:acd7ca6f-->
İkinin kuvveti olmayan bir uzunlukta ($T = 100$) bile paralel tarama ve ardışık döngü `float32` yuvarlama hatasına ($\sim 10^{-7}$) kadar uyuşur.

<!--en:4f904f63-->
::: {.slide title="Bayt Düzeyinde WikiText-103 Üzerinde minGRU Değerlendirmesi"}

<!--en:a94e4287-->
[Dil Modelleme Kıyaslaması]{.kicker}

<!--en:794a17d9-->
4 bloklu `SeqLM` kıyaslamamızı ($128$ baytlık pencereler, $1{,}000$ AdamW adımı) kullanarak `GRU` ($d = 256$), `minGRU` ($d = 256$) ve parametre sayısı eşleştirilmiş `minGRU, d=302` ($3.81\text{M}$ parametre) modellerini karşılaştırıyoruz:

<!--en:0b15c636-->
Eşit genişlikte ($2.76\text{M}$ karşısında $3.81\text{M}$ parametre) `minGRU`, `GRU` modelinin $\sim 0.05$ nat/bayt gerisinde kalır ($1.35$ karşısında $1.30$); parametre sayısını eşleştirmek (`minGRU, d=302`) dikkat temel çizgisini ($1.38$) geride bırakırken farkı $\sim 0.03$ nat/bayt düzeyine kapatır.

<!--en:a0640efe-->
::: {.slide title="Durum Yararını Sınama: Durum Sıfırlama Çıkarma Deneyi"}

<!--en:96625095-->
[Eğitilmiş Modelin İçi]{.kicker}

<!--en:161af61f-->
`minGRU` tahmin kalitesinin ne kadarı artık akışındaki mevcut belirteç özniteliklerine kıyasla $\mathbf{h}_{t-1}$ içinde taşınan bağlamdan gelir? Eğitilmiş modeli her adımda $\mathbf{h}_{t-1} = \mathbf{0}$ zorlanarak değerlendiriyoruz (`StateReset`, böylece $\mathbf{h}_t = \mathbf{b}_t$):

<!--en:6f59a5a9-->
- **Yinelemeli bellekten 1.1 nat/bayttan fazla kazanç:** Durumu sıfırlamak doğrulama kaybını **$1.35$** düzeyinden **$2.48$ nat/bayt** düzeyine düşürerek deneysel bayt-ikili temel çizgisine ($2.45$ nat/bayt) kadar geriletir.

<!--en:5a21db35-->
::: {.slide title="Eğitim Geçit Yarı Ömürlerinin Dağılımını Nasıl Kaydırır?"}

<!--en:600183bc-->
[Geçit Zaman Ölçeği Analizi]{.kicker}

<!--en:7744a306-->
$1{,}000$ eğitim adımından önce ve sonra bir doğrulama yığını üzerinde ilk `minGRU` bloğunun $\mathbf{z}_t \in (0, 1)^d$ güncelleme geçitlerinin incelenmesi:

<!--en:52dd5563-->
- **Sözcük ölçekli belleklerin ortaya çıkışı:** İlklemede ($\mathbf{b}_\textrm{z} = \mathbf{0}$) geçitlerin yalnızca $1\%$–$2\%$ kadarı $0.9$ değerini aşar (yarı ömür $\ge 7$ bayt); eğitim bu payı on kattan fazla genişleterek $\sim 18\%$ düzeyine çıkarır.

<!--en:e22d508e-->
- **Geçitlerin neredeyse hiçbiri neden $0.99$ (yarı ömür $69$ bayt) değerini aşmaz:** 128 baytlık pencerelerde kayba yerel sözcük ve öbek bağlamı baskındır ve sıfır ek girdili ilkleme $0.99$–$0.999$ rejiminden çok uzakta başlar; §{sec_ssm} doğrudan bu sınırlamayı ele alır.

<!--en:2eadb055-->
::: {.slide title="Asimptotik Karmaşıklık: GRU, Tarama ve Dikkat"}

<!--en:5c137d8c-->
[İş, Derinlik ve Bellek]{.kicker}

<!--en:dbe2df99-->
- **Ardışık `GRU`:** $\Theta(d)$ üretim durumuyla $\Theta(T)$ seri adım boyunca $\Theta(T d^2)$ FLOP.

<!--en:3a2801f0-->
- **Paralel `minGRU` taraması:** $\Theta(d)$ çıkarım durumunu korurken $\Theta(\log_2 T)$ derinlikte $\Theta(T d^2)$ izdüşüm FLOP'u.

<!--en:3e5f4fff-->
- **Nedensel dikkat kesişimi:** $\mathbf{T > 4d}$ olduğunda ikili dikkat puanları ($2T^2 d$), izdüşümleri ($8Td^2$) geride bırakır.

<!--en:587b593e-->
::: {.slide title="16 384 Uzunluğuna Kadar Dizi Uzunluklarında Süre Ölçeklenmesi"}

<!--en:0240f3fd-->
[Donanım Kıyaslaması]{.kicker}

<!--en:22e1273b-->
$T$ değeri $512$ ile $16{,}384$ arasında taranırken yığın başına toplam belirteç sayısı $B \times T = 65{,}536$ değerinde sabit tutularak $d = 256$ genişliğinde `float16` ileri + geri çalışma süresi (ms):

<!--en:65e987c8-->
::: {.slide title="İkiye Katlamalı Tarama Bellek Trafiği ve Karesel Dikkat" only="pytorch"}

<!--en:430cb597-->
[PyTorch Ölçeklenme Analizi]{.kicker}

<!--en:01a6b062-->
Toplam yığın belirteçleri $B \times T = 65{,}536$ değerinde sabit tutulduğunda ideal doğrusal zamanlı bir katmanın eğrisi tamamen yataydır:

<!--en:437c2a0c-->
- **Ardışık `GRU` ($O(T)$ derinlik):** Her uzunlukta en yavaştır ve $T = 512$ ile $16{,}384$ arasında $>15\times$ büyür; çünkü $T$ değerini ikiye katlamak bağımlı çekirdek adımlarının sayısını ikiye katlarken $B$ yığın paralelliğini yarıya indirir.

<!--en:b207bae8-->
- **Derlenmiş `minGRU` (ikiye katlamalı tarama):** $\lceil \log_2 T \rceil$ bellek geçişi yapar ($T = 512$ için $9$ turdan $T = 16{,}384$ için $14$ tura) ve dizi uzunluğundaki $32\times$ artış boyunca $50\%$ oranından daha az yükselir.

<!--en:8820fb37-->
- **Nedensel `attention` ($O(T^2 d)$ iş):** İzdüşümler ve sabit ek yükler baskınken $T = 2{,}048$ uzunluğuna kadar düz kalır, $T = 4{,}096$ yakınında ikiye katlamalı taramayla kesişir ve her ikiye katlamada $2\times$ artışa tırmanarak **$T = 16{,}384$ uzunluğunda `minGRU` modelinin $2.5\times$ gerisinde** kalır.

<!--en:aa6883e8-->
::: {.slide title="İş Açısından Verimli XLA Taraması ve Kaynaştırılmış cuDNN Dikkati" only="jax"}

<!--en:bb24bb81-->
[JAX Ölçeklenme Analizi]{.kicker}

<!--en:01a6b062-2-->
Toplam yığın belirteçleri $B \times T = 65{,}536$ değerinde sabit tutulduğunda ideal doğrusal zamanlı bir katmanın eğrisi tamamen yataydır:

<!--en:054a52bf-->
- **Ardışık `GRU` ($O(T)$ derinlik):** Her uzunlukta en yavaştır ve $T = 512$ ile $16{,}384$ arasında $>15\times$ büyür; çünkü $T$ değerini ikiye katlamak ardışık tarama adımlarının sayısını ikiye katlarken $B$ yığın boyutunu yarıya indirir.

<!--en:4fa8a54c-->
- **İş açısından verimli `minGRU` (`jax.lax.associative_scan`):** $T$ değerinden bağımsız olarak $\sim 2T$ eleman bazında birleştirme yapar, **dizi uzunluğundaki $32\times$ artış boyunca tamamen düz kalır ($\sim 1.2\text{ ms}$)** ve her uzunlukta dikkati geride bırakır.

<!--en:facb1f20-->
- **cuDNN `FusedAttention` ($O(T^2 d)$ iş):** $T = 2{,}048$ uzunluğuna kadar düz kalır, ardından karesel ikili karıştırma baskın hale geldiğinde her ikiye katlamada $2\times$ artışa doğru yukarı bükülerek **$T = 16{,}384$ uzunluğunda `minGRU` modelinin yaklaşık $14\times$ gerisinde** kalır.

<!--en:54e3744e-->
::: {.slide title="Kavram Kontrolü: Tarama Derinliği, Kapalılık ve Kesişim"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:bac06233-->
Doğrusal yinelemeler ve paralel taramalar hakkındaki şu üç soruyu yanıtlayın:

<!--en:403d9a05-->
1. $T = 16{,}384$ uzunluğundaki bir dizi için Hillis–Steele ikiye katlamalı taraması ardışık bir döngüye kıyasla kaç paralel tur sürer ve $(0.5, 1) \bullet (0.5, 2)$ ikili birleştirme işleminin sonucu nedir?

<!--en:dfa67805-->
2. Matris bileşkesi birleşmeli olduğu halde $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$ ($\mathbf{A}_t \in \mathbb{R}^{d \times d}$) yoğun matris geçişini $d = 256$ genişliğinde taramak neden aşırı maliyetli hale gelir?

<!--en:5918dffe-->
3. Sabit belirteçli kıyaslamamızda ($B \times T = 65{,}536$, $d = 256$), toplam $B T d^2$ FLOP sayısı sabit olduğu halde `GRU` çalışma süresi $T$ her ikiye katlandığında neden iki katına çıkar?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:efc0d2c6-->
1. $\log_2 16{,}384 = \mathbf{14\text{ rounds}}$ ($16{,}383$ ardışık adıma kıyasla); $(0.5, 1) \bullet (0.5, 2) = (0.5 \times 0.5,\; 0.5 \times 1 + 2) = \mathbf{(0.25, 2.5)}$.

<!--en:42982fcb-->
2. İki yoğun geçişi birleştirmek, $O(d)$ eleman bazında çarpma yerine $O(d^3)$ FLOP maliyetli bir $\mathbf{A}_2 \mathbf{A}_1$ matris-matris çarpımı gerektirir (birleştirme başına $d^2 = 65{,}536\times$ daha fazla iş).

<!--en:86ea1fb2-->
3. `GRU` katmanının her adımı $\mathbf{h}_{t-1}$ durumunu bekler ve sabit bir çekirdek / eşzamanlama gecikmesi öder; dolayısıyla $T$ değerini ikiye katlamak ardışık kritik yol gecikmesini iki katına çıkarır.

<!--en:a87e6336-->
::: {.slide title="Özet: Doğrusal Yinelemeler ve Birleşmeli Taramalar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:635ac7f1-->
| Mekanizma / model | Matematiksel tanım | Temel ölçeklenme ve modelleme özelliği |

<!--en:6918e6c9-->
| **Afin vektör yinelemesi** | $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ | $\sum_{s \le t} (\prod_{r=s+1}^t \mathbf{a}_r) \odot \mathbf{b}_s$ toplamına açılır; ileri sinyal ve gradyan aynı hızda sönümlenir |

<!--en:4c1e8020-->
| **Minimal GRU (`MinGRU`)** | $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$, $\mathbf{b}_t = (1-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t$ | Geçitlerden $\mathbf{h}_{t-1}$ durumunu çıkarır ($2d^2$ parametre); eşit boyutta GRU'nun $0.03$ nat/bayt gerisindedir |

<!--en:36fa3d1f-->
| **Birleşmeli birleştirme ($\bullet$)** | $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$ | Herhangi bir adım bloğunu $O(d)$ işle $d$ genişliğinde tek bir çifte sıkıştırır |

<!--en:031dfb5f-->
| **İkiye katlama ve ağaç taraması** | $\lceil \log_2 T \rceil$ karşısında $2\lceil \log_2 T \rceil$ paralel tur | $O(T \log T)$ karşısında $O(T)$ birleştirme; $T = 16{,}384$ uzunluğuna kadar düz gerçek çalışma süresi |

<!--en:d24f1f6b-->
| **Dikkat kesişimi** | $8Td^2$ izdüşüm karşısında $2T^2 d$ dikkat puanı | $T \gtrsim 4d$ olduğunda karesel dikkat maliyeti baskın hale gelir ve belirteç başına $T$ ile doğrusal büyür |
