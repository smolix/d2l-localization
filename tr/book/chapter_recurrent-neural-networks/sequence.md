<!--en:dc36ac7b-->
# Dizilerle Çalışma

<!--en:61354138-->
Bir e-posta istemcisi "Thank you for your" önekini gördüğünde doğal olarak "help" veya "time" gibi devamlar önerir. Benzer biçimde her saat sıcaklığı kaydeden bir meteoroloji servisi bir sonraki ölçümü öngörmek için yakın geçmişteki okumalara dayanır. Her iki durumda da iyi bir tahmin yalnızca daha önce neyin göründüğüne değil, aynı zamanda hangi sırayla göründüğüne bağlıdır: sözcükleri "your thank for you" biçiminde karıştırmak devamı tamamen değiştirir ve düşen bir sıcaklık eğrisi yükselen bir eğriden çok farklı bir öngörü gerektirir. Önceki bölümlerdeki modellerin hiçbiri bu yapıyı doğrudan yakalayamaz; çünkü sabit şekilli tek bir girdiyi, yani bir $\mathbf{x} \in \mathbb{R}^d$ vektörünü bir çıktıya eşler ve her örneği diğerlerinden bağımsız ele alırlar. Bir cümle, bir ses kaydı veya bir sensör ölçümü akışı ise bu iki varsayımı da ihlal eder: uzunluğu örnekten örneğe değişir ve elemanları birbirine güçlü biçimde bağımlıdır.

<!--en:8b55dc8b-->
Bu bölümde dizi modellemeyi zaten çözmeyi bildiğimiz bir problem olarak, yani regresyon olarak yeniden kurguluyoruz. İster en son gözlemlerden oluşan bir pencere tutarak ister şimdiye kadar görülen her şeyin akıp giden bir özetini sürdürerek büyüyen geçmişi sabit boyutlu bir girdiye indirgiyor ve her elemanı kendisinden önceki elemanlardan tahmin ediyoruz. Bu fikirleri tam gerçek yanıtı bildiğimiz bir ortamda sınamak için gürültülü bir sinüs dalgasına sabit pencere üzerinde doğrusal bir otoregresif model uyduruyoruz. Göreceğimiz üzere bir adım ilerisini tahmin etmek kolayken modele kendi tahminlerini geri besleyerek çok adım ilerisini tahmin etmek bir hayli zordur. Bölümün geri kalanı aynı ilkeleri metne taşır.

<!--en:f65a78d3-->
## Ardışık Veriler

<!--en:c68629c6-->
Bir *dizi* (sequence), $\mathbf{x}_1, \ldots, \mathbf{x}_T$ öznitelik vektörlerinin ya da skaler durumda $x_1, \ldots, x_T$ değerlerinin sıralı bir listesidir; burada $t \in \mathbb{Z}^+$ indisi *zaman adımını* gösterir ve $T$ uzunluğu bir diziden diğerine değişebilir. Tanıdık örnekler pek çoktur: metin bir karakter, alt sözcük veya sözcük dizisidir; ses (ister konuşma ister müzik olsun) bir dalga biçimi örnekleri veya spektrogram çerçeveleri dizisidir; hisse senedi fiyatları, sensör okumaları ve hasta yaşamsal bulguları gibi zaman serileri ise her seferinde bir ölçüm olarak gelir.

<!--en:a982c6e3-->
Eksiksiz belgeler veya tam hastane yatışları gibi *bütün* dizilerin, diziler üzerindeki tek bir altta yatan dağılımdan bağımsız çekildiğini varsaymayı sürdürsek de bir dizinin *içindeki* elemanların bağımsız olduğunu kesinlikle varsayamayız. Bir hastanın hastanede yatışının onuncu gününde aldığı ilaç, önceki dokuz gün boyunca yaşananlara sıkı sıkıya bağlıdır. Bu iç bağımlılık bir engel olmak şöyle dursun geçmişi bilgilendirici kılan şeyin ta kendisidir: ardışık elemanlar bağımsız olsaydı daha önceki gözlemlere koşullanmak bir sonraki hakkında hiçbir şey söylemezdi. Bir dizideki her konumun aynı marjinal dağılımı paylaştığını varsaymamıza da gerek yoktur; bir belge kapanış paragrafında açılış cümlesine göre genellikle çok farklı görünür ve bir hastanın durumu tedavi süresince iyileşmeye veya kötüleşmeye doğru evrilir.

<!--en:894ca335-->
Dizi tahmin görevleri birkaç farklı biçimde karşımıza çıkar. Bir dizinin tamamına tek bir etiket atamak (örneğin bir film yorumunun duygusunu sınıflandırmak), sabit bir girdiden bir dizi üretmek (örneğin bir görüntüye altyazı yazmak) ya da bir girdi dizisini bir çıktı dizisine eşlemek (örneğin bir cümleyi çevirmek veya konuşmayı yazıya dökmek) isteyebiliriz. Bununla birlikte herhangi bir gözetimli hedefi ele almadan önce $P(x_1, \ldots, x_T)$ ortak olasılığını tahmin ederek dizinin kendisini modellemek öğreticidir. Her eleman kendisinden önceki elemanlar için doğal bir hedef görevi gördüğünden bu dağılımı tahmin etmek hiçbir dış etiket gerektirmez. Üstelik dizilere olasılık atayan bir model hem yeni diziler üretebilir hem de rakip adayları sıralayabilir; örneğin aynı ses klibi için iki dökümden daha makul olanını seçebilir.

<!--en:e481b0b6-->
## Otoregresif Modeller

<!--en:578125aa-->
Bir borsa endeksi veya saatlik sıcaklık kaydı gibi sayısal bir seriyi ele alalım. Bir sonraki ölçüme göre nasıl hareket edeceğine karar veren bir öngörücü öncelikle şimdiye kadar görülen tüm gözlemler verildiğinde sıradaki değerin koşullu dağılımıyla ilgilenir:

<!--en:e8ba4994-->
$x_1, \ldots, x_{t-1}$ öneki bu bölüm boyunca karşımıza çıktığı için onu $x_{<t}$ olarak kısaltıyoruz. Tam koşullu dağılımı tahmin etmek zor olduğunda bile koşullu beklentisi $\mathbb{E}[x_t \mid x_{<t}]$ şimdiden yararlı bir özettir ve bunu doğrusal regresyonla (:numref:`sec_linear_regression`) uydurmayı deneyebiliriz. Hem öznitelikler hem de hedef aynı seriden geldiği için bir sinyali kendi geçmiş değerleri üzerine regrese eden her modele *otoregresif model* denir.

<!--en:63696e68-->
Ne var ki hemen karşımıza bir engel çıkar: $x_{<t}$ içindeki koşullama girdilerinin sayısı $t$ ile büyür; yani her zaman adımı farklı sayıda öznitelik sunar ve sabit girdili bir modele doğrudan beslenemez. İki genel strateji geçmişi sabit boyutlu bir temsile sıkıştırarak bu uyumsuzluğu çözer (:numref:`fig_ar-vs-latent`). İkisi de otoregresif kalır ve yalnızca geçmişin ne kadarını korudukları bakımından ayrılır.

<!--en:2b317836-->
### Sabit Pencereler

<!--en:fb800885-->
İlk strateji yalnızca en yakın $m$ gözleme, yani $x_{t-m}, \ldots, x_{t-1}$ değerlerine koşullanır ve daha eski tüm geçmişi atar. Her $t > m$ için her eğitim örneğinde tam olarak $m$ öznitelik vardır; böylece doğrusal veya derin herhangi bir sabit girdili mimari doğrudan uygulanabilir. Bu, otoregresyonun klasik biçimidir ve $m$ değerine *pencere uzunluğu* denir. Her tahmin serinin yalnızca kendi yerel dilimine bağlı olduğundan sabit pencereleri gerçekleştirmek basittir ve zaman adımları boyunca paralelleştirmek kolaydır. Eksik yönü ise keskin bir ufuktur: geçmişte $m$ adımdan daha geride kalan her şey model için tamamen görünmezdir.

<!--en:0be973ac-->
### Gizil Özetler

<!--en:632e477a-->
İkinci strateji, tüm $x_1, \ldots, x_t$ gözlemlerinin sabit boyutlu bir $\mathbf{h}_t$ akıcı özetini tutar; her yeni değer geldiğinde bu özeti $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$ üzerinden özyinelemeli olarak günceller ve sıradaki elemanı $\hat{x}_{t+1} = f(\mathbf{h}_t)$ ile bu özetten tahmin eder. $\mathbf{h}_t$ hiçbir zaman doğrudan gözlemlenmediği için böyle bir modele *gizil otoregresif model* denir. $\mathbf{h}_t$ durum vektörü dizi ne kadar uzarsa uzasın aynı sabit miktarda bellek kaplar ve modelin keyfi uzunluktaki bir geçmişi sınırlı bir alanda özetlemesine olanak tanır. Yinelemeli sinir ağları (:numref:`sec_rnn`), tıpkı :numref:`chap_modern_rnn` içindeki durum uzayı modelleri gibi öğrenilmiş bir $g$ geçiş fonksiyonuna sahip gizil otoregresif modellerdir. Gizli durumun neyi hatırlaması gerektiğine ve nasıl güvenilir biçimde güncelleneceğine karar vermek o bölümlerin temel tasarım sorularıdır.

<!--en:3e444837-->
![Bir dizi modeline sabit boyutlu girdi vermenin iki yolu. (sol) Sabit bir pencere son $m$ gözleme koşullanır ve geri kalanını atar. (sağ) Gizil bir özet tüm geçmişi sabit boyutta özetleyen bir $\mathbf{h}_t$ durumu taşır.](../img/mdl-rnn-ar-vs-latent.svg)

<!--en:56544633-->
### Koşullu Dağılımlardan Dizilere

<!--en:b2ebf13c-->
Hangi temsili seçersek seçelim tek adımlı koşullu dağılımlar tüm dizi üzerinde bir olasılık modelini eksiksiz belirler. *Olasılığın zincir kuralı* uyarınca her bileşik dağılım, her biri kendisinden önceki tüm elemanlara koşullanan zaman adımı başına birer koşullu dağılımın çarpımına ayrılır:

<!--en:da6c1542-->
$t = 1$ için $x_{<1}$ öneki boştur ve ilk çarpan yalnızca $P(x_1)$ olur. Bu özdeşlik diziler üzerindeki her bileşik dağılım için kesin olduğundan sıradaki elemanı modellemek matematiksel olarak tüm diziyi modellemeye eşdeğerdir. Örneğin üç sözcüklük bir ifade için:

<!--en:db4e2c4c-->
dolayısıyla bir model bu üç çarpana $0.05$, $0.01$ ve $0.2$ olasılıklarını atarsa cümle $10^{-4}$ ortak olasılığını alır. Uygulamada uzun dizilerde sayısal alttan taşmayı önlemek için koşullu olasılıkları doğrudan çarpmak yerine logaritmalarını toplayarak bir diziyi puanlarız. Yeni bir dizi üretmek içinse süreci tersine çeviririz: $x_1$ değerini örnekler, ardından $x_1$ verildiğinde $x_2$ değerini örnekler ve yeni çekilen her değeri bir sonraki koşullu dağılıma besleyerek devam ederiz.

<!--en:592d8204-->
:eqref:`eq_chain_rule` ifadesinin örtük bir sıralama tercihi yaptığına dikkat edin: diziyi soldan sağa çarpanlara ayırdık. İlke olarak indislerin her permütasyonu matematiksel açıdan geçerli bir çarpanlara ayırma verir. Ancak nedensel alanlarda ileri yönü modellemek genellikle çok daha kolaydır; çünkü bir sonucu nedenlerinden tahmin etmek süreci tersine çevirmekten çoğu zaman daha basittir :cite:`Peters.Janzing.Scholkopf.2017`. Uygulamada da istediğimiz şey geçmişten geleceği öngörmek olduğundan bu bölüm boyunca dizileri soldan sağa çarpanlara ayırıyoruz.

<!--en:1a1472de-->
Dizi elemanları ayrık belirteçler olduğunda her koşullu dağılım sözcük dağarcığı üzerinde bir sınıflandırıcıdır ve $P(x_1, \ldots, x_T)$ dağılımını tahmin etmek *dil modelleme* olarak bilinir (:numref:`sec_language-model`). Bu bölümün geri kalanında doğrudan otoregresif tahminin işleyişine odaklanabilmek için sürekli değerlerle devam ediyoruz.

<!--en:cd034ab6-->
## Markov Modelleri ve Durağanlık

<!--en:12aecfa3-->
Sabit bir pencere kullanmak örtük olarak daha eski gözlemlerin güvenle göz ardı edilebileceğini varsayarken, tüm zaman adımları boyunca tek bir model uydurmak altta yatan öngörü kuralının zamanla kaymadığını varsayar. Her iki varsayım da olasılık ve zaman serisi analizinin klasik kavramlarıdır.

<!--en:435b801b-->
### Markov Koşulu

<!--en:455884ce-->
En yakın $m$ adıma koşullanmak tüm geçmişe koşullanmak kadar öngörü gücü sağladığında dizinin bir *Markov koşulunu* sağladığını söyleriz: yakın geçmiş verildiğinde gelecek, uzak geçmişten koşullu bağımsızdır. $m = 1$ olduğunda süreç *birinci mertebeden* bir Markov modelidir; genel durumda ise $m^{\textrm{th}}$ mertebeden bir Markov modelidir. Birinci mertebe koşulu altında :eqref:`eq_chain_rule` içindeki her çarpan yalnızca hemen öncesindeki elemana bağlıdır ve bileşik olasılık bitişik çiftler üzerindeki bir çarpıma sadeleşir:

<!--en:0faf688e-->
Gerçek dünyadaki diziler Markov koşuluna nadiren tam olarak uyar. Doğal metinde bağlamı uzatmak, eklenen her belirteç için azalan getirilerle de olsa yararlı bilgi sunmayı sürdürür. Buna rağmen $m^{\textrm{th}}$ mertebeden bir Markov koşulu varsaymak çoğu kez pratik bir zorunluluktur; çünkü modeli hesaplanabilir ve sonlu veriden tahmin edilebilir tutar; modern büyük dil modelleri bile sonsuz bir geçmiş yerine sınırlı bir bağlam penceresi üzerinde çalışır. Ayrık dizilerde en basit Markov modeli, her ardılın her bağlamı ne sıklıkla izlediğini doğrudan sayarak $P(x_t \mid x_{t-1})$ dağılımını tahmin eder; :numref:`sec_language-model` içinde kurduğumuz $n$-gram dil modellerinin ardındaki tam ilke budur.

<!--en:93449f23-->
### Durağanlık

<!--en:26549769-->
Tüm zaman adımları boyunca tek bir tahminci uydurmak ikinci bir varsayıma dayanır: her elemanı öncüllerinden üreten *dinamiklerin* zamanla değişmediği varsayımına. Zamandan bağımsız dinamiklere sahip süreçlere *zamanda türdeş* ya da makine öğrenmesinde daha esnek ama çok daha yaygın biçimde *durağan* (stationary) denir. Gözlemlenen değerlerin kendisi yine geniş ölçüde dalgalanabilir; sabit kalan şey $P(x_t \mid x_{t-m}, \ldots, x_{t-1})$ koşullu dağılımıdır. Kritik bir nokta olarak sabit bir geçiş kuralı elemanların özdeş dağılımlı olmasını zorunlu kılmaz: bir belgenin sonu yine başından farklı davranır; çünkü aynı kural farklı bir bağlamda değerlendirilir. Tek bir dizinin farklı kısımlarından veya pek çok dizi genelinden örnekleri seri boyunca bir pencere kaydırıp tek bir ortak eğitim kümesinde birleştirmeyi meşru kılan şey durağanlıktır.

<!--en:53e956e5-->
## Gürültülü Sinüs Dalgasını Öngörme

<!--en:b18f8a64-->
Tam gerçek yanıtı bildiğimiz bir ortamda bu kavramları iş başında görmek için yapay verilere basit bir otoregresif model uyduralım ve bir adım ileri öngörüyü çok adımlı açılımlarla karşılaştıralım.

<!--en:b283db49-->
### Veri ve Model

<!--en:0bd5863f-->
Gürültülü bir sinüs dalgasından $T = 1000$ zaman adımlık bir seri üretiyoruz: $x_t = \sin(0.01\, t) + \epsilon_t$; burada $\epsilon_t \sim \mathcal{N}(0, 0.2^2)$ toplamsal gürültüsü her adımda bağımsız çekilir. Bu frekansta bir tam periyot $2\pi / 0.01 \approx 628$ adıma yayılır.

<!--en:78791433-->
`Data` sınıfını oluşturup `data.x` serisini `data.time` eksenine karşı çizmek gürültülü salınımın yaklaşık bir buçuk periyodunu gösterir.

<!--en:48f794ca-->
Bu seriyi gözetimli eğitim örneklerine dönüştürmek için $m$ pencere uzunluklu sabit pencere stratejisini uyguluyoruz: her örnek $(x_{t-m}, \ldots, x_{t-1})$ öznitelik vektörünü $y = x_t$ hedef etiketiyle eşleştirir. İlk $m$ eleman yeterli geçmişten yoksun olup doğrudan atıldığı için (sıfır dolgusu yaygın bir alternatiftir) toplamda $T - m$ örnek elde edilir. `lag_features` metodu her gecikmeye bir sütun düşecek biçimde tüm öznitelik matrisini tek seferde kurar ve veri yükleyici sinüs dalgasının bir tam periyodunun biraz altındaki ilk 600 örneği eğitim için kullanır. :numref:`fig_lag-matrix`, $m = 4$ ve $T = 1000$ ayarımız için ortaya çıkan tabloyu gösterir.

<!--en:536cd0d5-->
![$m = 4$ ve $T = 1000$ için gecikme öznitelikleri ve etiketler. $i$. satır $(x_i, \ldots, x_{i+3})$ biçimindeki dört değeri $x_{i+4}$ etiketiyle eşleştirir; böylece 996 satır $x_{1000}$ değerinde sona erer. İlk 600 satır eğitim, kalan 396 satır ise doğrulama için kullanılır.](../img/mdl-rnn-lag-matrix.svg)

<!--en:9540c9ec-->
Tahmincimiz için $m = 4$ gecikme özniteliği üzerinde sıradan doğrusal regresyon kullanıyoruz; bu, düşünülebilecek en basit otoregresif modeldir.

<!--en:34723083-->
### Bir Adım İleri Tahmin

<!--en:6ce4ef32-->
Kolay durumla başlıyoruz: her $t > m$ zaman adımında *gözlemlenen* önceki $m$ değerden $\hat{x}_t$ değerini tahmin etmek.

<!--en:2049d6a6-->
Tüm $T - m = 996$ zaman adımı boyunca `onestep_preds` tek adımlı tahminlerini gerçek `labels` değerlerinin üzerine çiziyoruz.

<!--en:69295ffa-->
Tek adımlı tahminler, modelin eğitim ayrımı dışındaki veriler üzerinde değerlendirildiği 600. adımın ötesinde bile altta yatan dalgayı yakından izler.

<!--en:679aecbc-->
### Çok Adımlı Açılım

<!--en:4e234952-->
Geleceğe doğru birden çok adımı öngörmek çok daha çetindir. Gözlemlerin $t$ zaman adımında durduğunu ve $\hat{x}_{t+5}$ değerini öngörmek istediğimizi varsayalım. $x_{t+1}, \ldots, x_{t+4}$ gözlemlenmediği için tek adımlı tahminciyi doğrudan değerlendiremeyiz. Bunun yerine modelin kendi tahminlerini sanki gerçek gözlemlermiş gibi geri besleyerek her seferinde bir zaman adımı ileri gideriz:

<!--en:f16e4a8a-->
Beşinci adımdan itibaren model yalnızca kendi önceki tahminlerine dayanır. $\hat{x}_{t+k}$ değerine *$k$ adım ileri tahmin*, tek adımlı tahminleri ileriye doğru zincirleme sürecine ise *açılım* (rollout) diyoruz. Aşağıdaki kod, doğrusal modeli eğitim ayrımının kullandığı son değer olan $t = 604$ adımından serinin sonuna kadar ileri açar.

<!--en:4b2d52cc-->
JAX içinde zaman adımları üzerindeki döngü bir `jax.lax.scan` çağrısıdır: pencereyi bir adımdan diğerine taşır ve tahminleri üst üste dizer.

<!--en:bcdfab8c-->
Açılım salınımı izlemekte tamamen başarısız olur: gözlemlenen son pencerenin düzeyi yakınından başlayarak gerçek dalga yükselip alçalmayı sürdürürken yavaşça bir sabite doğru kayar. Tek adımlı hatası bu kadar düşük bir model nasıl bu denli ağır biçimde çökebilir? Öğrenilen ağırlıkları incelemek bunun nedenini hemen açıklar.

<!--en:2f3d04a5-->
Dört ağırlığın tamamı $1/4$ değerine yakın oturur; yani model bir sonraki gözlemi önceki dördünün ortalaması olarak tahmin etmeyi öğrenmiştir. Tek adımlı tahmin için bu makul bir stratejidir: sinüs dalgası adım başına en fazla $0.01$ hareket ederken toplamsal gürültünün standart sapması $0.2$ düzeyindedir. Gürültülü dört ölçümün ortalamasını almak gürültü varyansını dörtte birine indirir ($0.04$ değerinden $0.01$ değerine), yavaş değişen eğriyi bir veya iki adım geriden izlemek ise ihmal edilebilir bir yanlılık doğurur. Ne var ki kendi çıktılarıyla beslendiğinde bir hareketli ortalama yalnızca mevcut düzeyini sürdürebilir ve ağırlıkların toplamı birden çok az küçük olduğundan bu düzey yavaşça açılımın $b / (1 - \sum_i w_i)$ sabit noktasına doğru sönümlenir; burada $b$ ek girdidir (iki küçük sayının oranı olduğundan tam asimptot çalıştırmadan çalıştırmaya değişir). Tek adımlı amaç bunu neredeyse hiç ödüllendirmediği için model sinüs dalgasının eğriliğini hiçbir zaman öğrenmemiştir ve uzun ufuklarda bu eksiklik hataya egemen olur. Önemli bir nokta olarak suçlu doğrusallığın kendisi değildir. Gürültü olmadığında bir sinüs dalgası $x_t = 2\cos(0.01)\, x_{t-1} - x_{t-2}$ tam ikinci mertebe yinelemesini sağlar; dolayısıyla $2$ ve $-1$ yakınındaki ağırlıklara sahip yalnızca iki gecikme salınımı sonsuza dek yeniden üretirdi. Ancak gürültü varlığında bu ağırlıklar gürültü varyansını beş kat büyüteceğinden tek adımlı karesel hatayı en aza indirmek modeli ortalama almaya iter (:exref:`ex_sequence-window-length` alıştırması).

<!--en:085ddbf8-->
### Ufukla Birlikte Hata Artışı

<!--en:405b0864-->
$k$ ufku büyüdükçe öngörünün ne kadar hızla bozulduğunu ölçmek için serideki geçerli her konumdan aynı anda başlayarak $k$ adım ileri tahminler hesaplıyoruz. `k_step_pred` yardımcı fonksiyonu her başlangıç indisi için bir elemanı bulunan bir sütunlar listesi tutar: gözlemlenen $m$ gecikmeyle başlar, ardından en son $m$ sütundan hesaplanan her tahmin turunu sona ekler ve $(j-1)^{\textrm{th}}$ elemanı $j$ adım ileri öngörüleri içeren bir liste döndürür.

<!--en:abe2f551-->
`k_step_pred` fonksiyonunu kullanarak eğitilmiş modeli `data.x` içindeki geçerli her başlangıç penceresinden $k = 64$ adım ileriye kadar açıyoruz.

<!--en:f731a3f8-->
Hataların ufuk uzunluğuyla nasıl biriktiğini görmek için şimdi `preds` içinden $k \in \{1, 4, 16, 64\}$ ufuklarındaki öngörü eğrilerini çiziyoruz.

<!--en:a76ee624-->
1 adımlı ve 4 adımlı öngörüler seriyi yakından izlerken, 16 adımlı öngörü gözle görülür biçimde geriden gelir ve 64 adımlı öngörü dalganın yaklaşık 64 adım kaydırılmış ve genliği belirgin biçimde sönümlenmiş bir kopyası gibi görünür (küçülme derecesi ağırlıklar toplamının birden ne kadar aşağıda kaldığına bağlıdır). Bu bozulmayı gözlemlenen değerlere karşı ortalama karesel hatayla nicelleştirebilir ve ortalamayı tahmin eden önemsiz bir sabit öngörünün hatası olan seri varyansını temel ölçüt olarak kullanabiliriz.

<!--en:53c3df48-->
Bir adım ileride ortalama karesel hata $0.05$ yakınındadır: $0.2^2 = 0.04$ indirgenemez gürültü varyansı artı dört gözlemin ortalamasında kalan $0.01$ gürültü varyansı. $k$ ile gerçekleşen sonraki artış neredeyse tamamen faz gecikmesiyle açıklanır. $k$ adımlı bir öngörü serinin kabaca $k$ adım önceki düzeyini yeniden ürettiğinden ek hatası sinüs dalgasının $k$ adım boyunca ne kadar hareket ettiğine eşittir. Dalganın $a$ fazı üzerinden ortalandığında bu karesel değişim şudur:

<!--en:7fbc9091-->
bu ifade $k = 4$ için $0.001$, $k = 16$ için $0.013$ ve $k = 64$ için $0.20$ değerini alır. $0.05$ temel tabanını eklemek yaklaşık $0.05$, $0.05$, $0.065$ ve $0.25$ öngörülen hatalarını verir ve ölçümlerimizle yakından örtüşür. 64 adım ileride hata tek adımlı hatanın dört ila altı katına çıkar ve şimdiden tüm seri varyansının yaklaşık yarısına ulaşır.

<!--en:77e3794b-->
Burada önemli bir incelik öne çıkar: bu hatanın hiçbir kısmı kontrolden çıkan bir birikimden kaynaklanmamıştır. Ortalama alan model kendisine geri beslenen her şeyi sönümlendirdiği için açılımı ıraksamak yerine pürüzsüzce bir sabite doğru sönümlenir; $k$ adımlı öngörü küçük hatalar üstel olarak katlandığı için değil, gerçek dalga yoluna devam ettiği için hedefi ıskalar. Daha geniş bir çerçevede yalnızca tek adımlı bir amaç üzerinde eğitilen bir model, yalnızca bir adım ilerisine yardımcı olan şeyi öğrenir. Çok adım boyunca açıldığında başarım gerçek altta yatan dinamikleri yakalamaya bağlıdır ve düşük bir tek adımlı kayıp bu dinamiklerin öğrenildiğine dair hiçbir güvence sunmaz.

<!--en:519dd121-->
Çok adımlı açılımlar, bu sönümlü doğrusal modelin sergilemediği ikinci ve daha ünlü bir hata kipiyle de karşı karşıyadır: her tahmin hatası sonraki tüm adımların girdisinin bir parçası haline geldiğinden sarsımları sönümlendirmek yerine büyüten bir model veri dağılımından giderek daha uzağa sürüklenebilir. Dil modellemede örneklenen birkaç talihsiz belirteç üreticiyi eğitim sırasında görülen hiçbir şeye benzemeyen yapay ifadelere yönlendirerek konudan sapmasına veya tekrarlı döngülere girmesine yol açabilir; öğrenilmiş fiziksel benzetimciler de büyük ölçüde aynı nedenle uzun yörüngelerde kararlılığını yitirir. Bu uyumsuzluğu hafifletmeye iki genel strateji yardımcı olur. Eğitim sırasında model gerçek geçmişlerin yanı sıra kendi tahminlerine de maruz bırakılabilir; böylece kusurlu önekler artık dağılım dışı kalmaz. Çıkarım zamanında ise tahmin edilen her dağılımı somut bir çıktıya dönüştüren kod çözme kuralı bir açılımı raydan çıkaran düşük olasılıklı seçimleri bastıracak biçimde tasarlanabilir; metin için bu konuya :numref:`sec_decoding` içinde geri döneceğiz. Ancak önce ham metni dizi modellerinin işleyebileceği bir temsile dönüştürmemiz gerekir.

<!--en:30ac03ff-->
## Özet

<!--en:042a4f01-->
Otoregresif modeller, ister en yakın $m$ gözlemden oluşan sabit bir pencereyi ($n$-gramların ardındaki ilke) ister tüm geçmişi özetleyen sınırlı boyutlu bir gizil durumu (yinelemeli ağların ardındaki ilke) kullanarak her elemanı öncüllerinden tahmin eder ve dizi modellemeyi gözetimli tahmin olarak kurgular. Olasılığın zincir kuralı uyarınca tek adımlı koşullu dağılımları çarpmak hem dizileri puanlayabilen hem de yeni diziler üretebilen eksiksiz bir olasılıksal dizi modeli verir. Tüm zaman adımları boyunca tek bir model uydurmak durağanlığa, yani her elemanı geçmişinden üreten koşullu kuralın zamanla değişmediği varsayımına dayanır. Son olarak yüksek tek adımlı doğruluk güçlü çok adımlı öngörüyü garanti etmez; çünkü tek adımlı eğitim yalnızca kısa menzilli öznitelikleri ödüllendirir: gürültülü sinüs dalgamızda ortalama alan doğrusal bir model tek adımlı gürültü tabanına yaklaşsa da hataları açılım sırasında büyüyen modelleri vuran katlanan kayma henüz devreye girmeden bile 64 adım ileride dört ila altı kat daha büyük hataya uğrar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:e17a120d-->
1. [code] **Pencere uzunluğu.** `Data` sınıfı `m=4` gecikme özniteliği sağlar ve `d2l.LinearRegression` bunları uydurur.
    1. `m` değerini artırıp modeli yeniden eğitin. Doğrulama hatasının iyileşmesi durmadan önce kaç geçmiş gözlem gerekir?
    1. `Data` içindeki gürültü terimini kaldırın ve `m=2` ile modeli uydurun. İki ağırlığı $2\cos(0.01)$ ve $-1$ ile karşılaştırın ve modeli ileri açın. Ardından $0.001$ ile $0.2$ arasındaki standart sapmalarda gürültüyü geri getirin. Hangi gürültü düzeyinde ağırlıklar eğrilikten vazgeçip ortalama almaya döner?
   :exlabel:`ex_sequence-window-length`

<!--en:c233aa95-->
1. [code] **Doğrusal olmayan otoregresör.** Aynı dört gecikme özniteliği üzerinde `d2l.LinearRegression` modelini küçük bir MLP ile değiştirin ve gerekirse daha fazla dönem boyunca yeniden eğitin. Tek adımlı ve çok adımlı tahminler nasıl değişir?

<!--en:738ab061-->
1. [code] **Ufukla birlikte hata artışı.** Her $k$ için `k_step_pred(model, data.x, data.m, k)` çağrısının döndürdüğü listenin son elemanı `data.x[data.m+k-1:]` serisinin $k$ adım ileri tahminlerini tutar.
    1. $k \in \{1, 2, 4, \ldots, 256\}$ için ortalama karesel $k$ adımlı hatayı logaritmik eksende $k$ değerine karşı çizin. Eğri nerede yukarı doğru bükülür ve bu bükülme 16 adımlı ile 64 adımlı öngörülerin sönümlenmesiyle nasıl ilişkilidir?
    1. Ortalama karesel $k$ adımlı hatanın seri varyansını aştığı en küçük $k$ değerini bulun. Bu ufkun ötesindeki bir öngörü sabit öngörüye kıyasla ne sunar?

<!--en:67a27f26-->
1. [code] **Seyrek aralıklı ve ortalanmış gecikmeler.** ● `d2l.LinearRegression` için dört özniteliği koruyun ama bunların daha geriye uzanmasını sağlayın: bir kez $x_{t-1}, x_{t-2}, x_{t-4}, x_{t-8}$ gecikmeleri olarak ve bir kez de $j = 1, \ldots, 4$ için $\frac{1}{4}\sum_{i=0}^{3} x_{t-4j+i}$ biçimindeki dört blok ortalaması olarak. Doğrulama hatalarını $m = 4$ ve $m = 16$ için elde edilenlerle karşılaştırın. Hangi yapı yardımcı olur ve neden?

<!--en:49cb9c6e-->
1. [code] **Rejim değişimi.** ● `Data` içindeki tek sinüs dalgasını her 200 zaman adımında bir $\sin(0.01\,t)$ ile $\sin(0.05\,t)$ arasında dönüşümlü değişen bir seriyle değiştirin ve toplamsal gürültüyü koruyun. Böylece her iki rejim de hem eğitim örnekleri hem de doğrulama örnekleri arasında yer alır. Değişen seri :numref:`subsec_stationarity` içindeki durağanlık varsayımını ihlal eder. Buna rağmen $m = 4$ ile tek bir doğrusal model her iki rejime de uyum sağlar mı ve neden? Her rejim için eğitim ve doğrulama hatasını ayrı ayrı raporlayın ve seri boyunca uyumun en kötü olduğu konumları belirleyin.

<!--en:c2442f26-->
[Tartışmalar](https://d2l.discourse.group/t/113)

<!--en:5e820f28-->
[Tartışmalar](https://d2l.discourse.group/t/114)

<!--en:215d9bd1-->
[Tartışmalar](https://d2l.discourse.group/t/1048)

<!--en:5fe44a9a-->
[Tartışmalar](https://d2l.discourse.group/t/18010)

<!--en:3b45919c-->
Dizilerle Çalışma<br>**otoregresyon · sabit pencereler ve gizil durum · zincir kuralı · Markov modelleri · durağanlık · çok adımlı açılım hatası**

<!--en:e638d5a8-->
::: {.slide title="Dizi Verileri Neden Bağımsız ve Özdeş Dağılım Varsayımını Bozar?"}

<!--en:687ed302-->
[Motivasyon ve Temel Zihinsel Model]{.kicker}

<!--en:98feba81-->
- **Değişken uzunluk ve katı zamansal sıra:** Bir belge, konuşma dalga biçimi veya yaşamsal bulgu akışının $T$ uzunluğu örnekten örneğe değişir ve sırayı değiştirmek (*"Thank you for your"* $\to$ *"your thank for you"*) anlamı yok eder.

<!--en:bdd78ab7-->
- **İç istatistiksel bağımlılık:** Ayrı yörüngeler bağımsız çekilebilse de bir dizinin *içindeki* ardışık $x_t$ elemanları kendi $x_{<t} = (x_1, \ldots, x_{t-1})$ öneklerine güçlü biçimde bağımlıdır.

<!--en:d1c851ad-->
- **Çok adımlı öngörü uçurumu:** $x_t = \sin(0.01t) + \epsilon_t$ üzerinde geçmiş 4 değere dayanan doğrusal bir model en iyiye yakın 1 adımlı MSE ($\approx 0.05$) elde eder ama 64 adım ileri açıldığında başarısız olur (MSE $\approx 0.25$).

<!--en:c7598575-->
::: {.slide title="Dizi Öğrenme Problemlerinin Sınıflandırması"}

<!--en:b245e065-->
[Problem Formülasyonu]{.kicker}

<!--en:830718db-->
- **Gözetimli dizi eşlemeleri:** Görevler değişken uzunluklu bir diziyi tek bir kategoriye eşleyebilir (**diziden etikete**), sabit bir girdiyi bir diziye genişletebilir (**sabitten diziye**) ya da bir $\mathbf{x}_{1:T}$ girdi dizisini hizasız bir $\mathbf{y}_{1:T'}$ hedef dizisine dönüştürebilir (**diziden diziye**).

<!--en:332639bb-->
- **Gözetimsiz yoğunluk tahmini:** $P(x_1, \ldots, x_T)$ ortak olasılığını modellemek **sıfır dış etiket** gerektirir; çünkü her $x_t$ elemanı kendi $x_{<t}$ öneki için gözetimli hedef görevi görür.

<!--en:788e499d-->
- **Çifte yarar:** Ortak bir dizi dağılımı hem aday olabilirlik sıralamasını (örneğin konuşma tanımada yeniden puanlama) hem de atasal üretimi destekler.

<!--en:710ee506-->
::: {.slide title="Otoregresif Öngörü ve Büyüyen Önekler"}

<!--en:2a007293-->
[Otoregresif Modeller]{.kicker}

<!--en:950f935f-->
- **Neden "otoregresif":** Hem $x_{<t}$ koşullama öznitelikleri hem de $x_t$ regresyon hedefi *bire bir aynı* altta yatan seriden gelir.

<!--en:6de9991f-->
- **Değişken boyut engeli:** $t = 2$ anında $x_{<2}$ içinde 1 öznitelik varken $t = 500$ anında $x_{<500}$ içinde 499 öznitelik vardır. Sabit girdili tahminciler sabit bir öznitelik boyutu gerektirir.

<!--en:aabfae73-->
- **İki sıkıştırma stratejisi:** Ya $x_{<t}$ önekini son $m$ adımdan oluşan sabit bir pencereye **kısaltın** ya da **özyinelemeli bir gizil durumu** $\mathbf{h}_{t-1}$ güncelleyin.

<!--en:db51337e-->
::: {.slide title="Sabit Pencereler ve Gizil Otoregresif Durum"}

<!--en:8b8c5735-->
[İki Sıkıştırma Stratejisi]{.kicker}

<!--en:4857d85a-->
Her iki strateji de dizi öngörüsünü sabit girdili tahmin olarak kurgular ve belleği sınırlama biçimleriyle ayrılır:

<!--en:3da4c77d-->
- **Strateji 1 (sabit $m$ adımlı pencere):** Yalnızca en yakın $m$ gözleme $(x_{t-m}, \ldots, x_{t-1})$ koşullanır ve $x_{\le t-m-1}$ geçmişini atar:
  $$\hat{x}_t = f(x_{t-m}, \ldots, x_{t-1})$$
  Basittir ve tüm $t$ adımları boyunca paralelleştirilebilir; ancak $m$ adımlık **keskin bir bellek ufku** dayatır ($n$-gram modellerinin temeli).

<!--en:d0dbbf59-->
- **Strateji 2 (gizil otoregresif özet):** Her adımda özyinelemeli güncellenen sabit boyutlu bir $\mathbf{h}_t \in \mathbb{R}^h$ vektörü tutar:
  $$\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$$
  Tahminler $\hat{x}_{t+1} = f(\mathbf{h}_t)$ çıktısını okuyarak keyfi uzunluktaki geçmişleri $O(1)$ alanda özetler (RNN'lerin ve durum uzayı modellerinin temeli).

<!--en:bf490b9c-->
::: {.slide title="Zincir Kuralı Ortak Dizi Olasılıklarını Çarpanlara Ayırır"}

<!--en:bbdb2912-->
[Olasılıksal Temel]{.kicker}

<!--en:fe68b496-->
- **Tam eşdeğerlik:** Tek adımlı $P(x_t \mid x_{<t})$ koşullu dağılımlarını modellemek tüm dizi üzerindeki ortak olasılığı eksiksiz belirler.

<!--en:3e497fd3-->
- **Logaritma uzayında puanlama:** $(0, 1)$ aralığındaki yüzlerce olasılığı çarpmak `float32` biçiminde alttan taşarak $0.0$ değerine düşer; bunun yerine $\sum_{t=1}^T \log P(x_t \mid x_{<t})$ log-olasılıklarını toplarız.

<!--en:b64a6cf9-->
- **Nedensel soldan sağa sıralama:** Zamanda ileriye doğru çarpanlara ayırmak fiziksel nedensellikle örtüşür ve adım adım atasal örneklemeyi mümkün kılar.

<!--en:a3ae875f-->
::: {.slide title="Markov Koşulu: Sınırlı Bellek Ufukları"}

<!--en:1964c03e-->
[İstatistiksel Varsayımlar]{.kicker}

<!--en:e4ff6f51-->
- **$m^\textrm{th}$ mertebeden Markov koşulu:** En yakın $m$ gözlem verildiğinde gelecekteki $x_t$ değeri uzak geçmiş $x_{\le t-m-1}$ değerlerinden koşullu bağımsızdır.

<!--en:9d2ab183-->
- **Birinci mertebe durumu ($m = 1$):** Her eleman yalnızca hemen öncesindeki elemana bağlıdır: $P(x_{1:T}) = P(x_1)\prod_{t=2}^T P(x_t \mid x_{t-1})$.

<!--en:feea4588-->
- **Yaklaşıklama ve hesaplanabilirlik:** Doğal dil hiçbir zaman tam anlamıyla Markov değildir; ancak sınırlı pencereler sayım tablolarını ve sonlu bağlamlı modelleri hesaplanabilir kılar.

<!--en:ab249fe0-->
::: {.slide title="Durağanlık: Zamanda Türdeş Geçiş Dinamikleri"}

<!--en:1964c03e-2-->
[İstatistiksel Varsayımlar]{.kicker}

<!--en:051b6129-->
- **Zamandan bağımsız koşullu yasa:** Tüm $t \in \{m+1, \ldots, T\}$ adımları boyunca paylaşılan *tek* bir $f$ tahmincisi uydurmak, $P(x_t \mid x_{t-m:t-1})$ geçiş dağılımının $t$ ile kaymadığını varsayar.

<!--en:66ff44fe-->
- **Durağan dinamikler ve evrilen değerler:** Sabit bir geçiş kuralı $P(x_t)$ marjinal dağılımını sabit kalmaya *zorlamaz*; aynı kural farklı bir bağlamda değerlendirildiği için bir romanın kapanış paragrafı açılış satırından farklıdır.

<!--en:9b988ba7-->
- **Kayan pencereleri birleştirme:** Durağanlık, $T$ uzunluğundaki tek bir yörüngeden $T - m$ adet eğitim çifti çıkarmayı meşru kılar.

<!--en:f6b56d59-->
::: {.slide title="Yapay Kıyaslama: Gürültülü Sinüs Dalgası"}

<!--en:49abe507-->
[Denetimli Gerçek Değer Deneyi]{.kicker}

<!--en:fea9fcac-->
Gerçek dinamiklerin analitik olarak bilindiği bir ortamda sabit pencereli otoregresyonu sınamak için periyodu $2\pi / 0.01 \approx 628$ adım olan gürültülü bir sinüs dalgasından $T = 1000$ adım üretiyoruz:

<!--en:4a2054ca-->
- **Veri üretme süreci:**
  $$x_t = \sin(0.01\,t) + \epsilon_t, \qquad \epsilon_t \stackrel{\textrm{i.i.d.}}{\sim} \mathcal{N}(0, 0.2^2)$$

<!--en:a840cb28-->
- **Sinyal-gürültü ölçeği:** Gürültüsüz dalga adım başına en fazla $0.01$ değişirken ($|\cos(0.01t)| \cdot 0.01 \le 0.01$), toplamsal beyaz gürültünün standart sapması $\sigma = 0.2$ (tek adımlık sinyal artışından $20\times$ büyük) ve indirgenemez varyansı $\sigma^2 = 0.04$ düzeyindedir.

<!--en:7594587e-->
- **Eğitim/doğrulama ayrımı:** İlk `num_train = 600` pencere (~1 tam periyot) eğitim kümesini oluşturur; kalan pencereler örneklem dışı öngörüyü sınar.

<!--en:052fda9f-->
::: {.slide title="Zaman Serisini Kayan Gecikme Pencerelerine Dönüştürme"}

<!--en:f04c6d25-->
[Gözetimli Öznitelik Oluşturma]{.kicker}

<!--en:da2c398e-->
- **Vektörleştirilmiş gecikme dizimi:** `self.x` serisinin kaydırılmış dört görünümünü dilimlemek, $\mathbf{y} \in \mathbb{R}^{996 \times 1}$ hedef sütunuyla eşleştirilmiş $(T - m) \times m = 996 \times 4$ boyutlu öznitelik matrisini kurar.

<!--en:3aad966d-->
- **Zamansal ayrım:** $1\text{--}600$ satırları ($t = 5\text{--}604$) modeli eğitir; $601\text{--}996$ satırları ($t = 605\text{--}1000$) örneklem dışı öngörüyü değerlendirir.

<!--en:b9f0c7f3-->
::: {.slide title="Dört Gecikme Üzerinde Doğrusal Otoregresör Eğitme"}

<!--en:2a3892d1-->
[Model ve Tek Adımlı Değerlendirme Kurulumu]{.kicker}

<!--en:523c29c2-->
5 dönemlik mini yığın SGD ($\eta = 0.01$, yığın boyutu $16$) boyunca 1 adımlı ortalama karesel hatayı en aza indirerek sıradan bir $\hat{x}_t = w_1 x_{t-4} + w_2 x_{t-3} + w_3 x_{t-2} + w_4 x_{t-1} + b$ doğrusal regresyon modeli uyduruyoruz:

<!--en:3a05e635-->
**Tek adımlı değerlendirme protokolü:** `onestep_preds = model(features)` çağrısında $t > 604$ doğrulama bölgesinde bile her $\hat{x}_t$ tahmini veri kümesindeki **gerçek gözlemlenen** dört değere $(x_{t-4}, x_{t-3}, x_{t-2}, x_{t-1})$ koşullanır.

<!--en:91b01761-->
::: {.slide title="Bir Adım İleri Öngörüler Gerçek Eğriyi İzler"}

<!--en:2677fb3c-->
[Bir Adım İleri Sonuçları]{.kicker}

<!--en:39032e4e-->
Her adımda önceki dört gerçek ölçüme koşullanan doğrusal model, hem eğitim hem de doğrulama ayrımları boyunca altta yatan sinüs dalgasını temiz biçimde izler:

<!--en:a8a43f4c-->
- **En iyiye yakın 1 adımlı gürültü giderme:** Tüm $t \in [5, 1000]$ yörüngesi boyunca 1 adımlı tahminler (eflatun kesikli eğri) $\sigma = 0.2$ Gauss dalgalanmalarını yumuşatır ve gerçek dalga fazını izler.

<!--en:f92da609-->
- **$t = 604$ ötesine genelleme:** Sinüs dalgasının geçiş dinamikleri durağan olduğundan ilk 600 adımda uydurulan doğrusal kural, gerçek gecikme pencereleri verildiği sürece $605\text{--}1000$ adımlarına sorunsuz aktarılır.

<!--en:77ea5e75-->
::: {.slide title="Çok Adımlı Açılım: Tahminleri Geri Besleme"}

<!--en:07de0500-->
[Otoregresif Açılım İşleyişi]{.kicker}

<!--en:220bbe27-->
Gerçek gözlemler $t = 604$ anında durduğunda $\hat{x}_{605}, \ldots, \hat{x}_{1000}$ değerlerini öngörmek, tahmin edilen her $\hat{x}_{t+k}$ değerini sonraki tüm adımlar için girdi penceresine yerleştiren otoregresif bir **açılım** gerektirir:

<!--en:af5894b8-->
- **Kendi çıktısına koşullanan ufuk:** $t + m + 1$ adımına gelindiğinde ($m = 4$ için $k = 5$), pencerede sıfır gerçek gözlem kalır; model tamamen kendi çıktıları üzerinde çalışır.

<!--en:2bcd2a8d-->
::: {.slide title="604. Adımın Ötesinde Yıkıcı Açılım Çöküşü"}

<!--en:075d484e-->
[Çok Adımlı Açılım Sonuçları]{.kicker}

<!--en:9fbe045a-->
Düşük 1 adımlı doğrulama hatasına rağmen bire bir aynı doğrusal modeli yeni gözlemler olmadan $t = 604$ adımından ileri açmak sinüs dalgasını yeniden üretmekte tamamen başarısız olur:

<!--en:0651c91c-->
- **Salınım yok:** Gözlemlenen son $(x_{601}, x_{602}, x_{603}, x_{604})$ penceresinin düzeyinden başlayan açılım eğrisi (eflatun eğri) dalgayla birlikte asla yukarı ya da aşağı dönmez.

<!--en:cef9d610-->
- **Sabit noktaya yavaş üstel sönüm:** Yörünge $628$ periyoduyla salınmak yerine anında düzleşir ve gerçek seri bir yarım çevrimi daha tamamlarken sabit bir asimptota doğru monoton biçimde kayar.

<!--en:c02ec21d-->
::: {.slide title="Tek Adımlı MSE Neden Bir Hareketli Ortalama Öğrenir?"}

<!--en:af04a726-->
[Başarısızlığın İstatistiksel Tanısı]{.kicker}

<!--en:dccbba4f-->
- **1 adımlı MSE gürültü ortalamayı ödüllendirir:** $w_i \approx 0.25$ ağırlıkları beyaz gürültü varyansını dörtte birine indirir ($\sigma^2/4 = 0.01$) ve ihmal edilebilir bir 1 adımlı faz yanlılığı ($\sim 10^{-4}$) doğurur.

<!--en:4781faeb-->
- **1 adımlı MSE neden gerçek salınıcıyı reddeder:** Gürültüsüz tam yineleme olan $x_t = 2\cos(0.01)x_{t-1} - x_{t-2}$ bağıntısı gürültü varyansını $5\times$ büyütür ($5\sigma^2 = 0.20$).

<!--en:552b06d7-->
- **Sabit noktaya açılım çöküşü:** Kendi çıktılarıyla beslenen bir hareketli ortalama salınamaz ve $x^* = b / (1 - \sum w_i)$ değerine doğru sönümlenir.

<!--en:193ff8de-->
::: {.slide title="Tüm Başlangıçlar Boyunca Vektörleştirilmiş k Adım İleri Açılım"}

<!--en:2e30c887-->
[Ufuklar Boyunca Bozulmayı Ölçme]{.kicker}

<!--en:b7c339bf-->
Öngörü kalitesini $k \in \{1, 4, 16, 64\}$ ileri bakış ufkunun bir fonksiyonu olarak ölçmek için `k_step_pred` modeli serideki geçerli her başlangıç indisinden aynı anda $k$ adım ileri açar:

<!--en:618dd095-->
- **Faz gecikmesi ve genlik sönümü:** $k = 1$ ve $k = 4$ değerlerinde öngörüler dalgaya yapışır; $k = 16$ ve $k = 64$ değerlerine gelindiğinde ise öngörü, serinin $\approx k$ zaman adımı gecikmiş ve genliği belirgin biçimde sönümlenmiş bir kopyasına dönüşür.

<!--en:5197faa4-->
::: {.slide title="k Ufkuyla Analitik Faz Gecikmesi Hatası Artışı"}

<!--en:a6dd649e-->
[Nicel Ufuk Analizi]{.kicker}

<!--en:735308f8-->
4 gecikmeli hareketli ortalama kabaca serinin $k$ adım önceki düzeyini tahmin ettiğinden ($\hat{x}_{t+k} \approx \sin(0.01\,t)$), $k$ adımlı MSE değeri 1 adımlı temel gürültü tabanına ($0.05$) sinüs dalgasının $k$ adım boyunca katettiği ortalama karesel mesafenin eklenmesine eşittir:

<!--en:9f022884-->
**İki farklı açılım hata kipi:**

<!--en:039a7e74-->
1. **Kısa ufuklu amaç uyumsuzluğu (burada görülen):** Ortalama alan model sarsımları *sönümlendirir* ($\sum w_i < 1$), dolayısıyla hatalar patlamaz; bunun yerine 1 adımlı eğitim $k = 64$ ufkunda gereken eğriliği öğrenmeyi hiç ödüllendirmemiştir.

<!--en:8d6e4f7c-->
2. **Katlanan açılım kayması (maruz kalma yanlılığı):** Sarsımları *büyüten* modellerde (otoregresif metin üreticileri veya fizik benzetimcileri gibi) her adımın tahmin hatası $t+1$ adımındaki girdi dağılımını kaydırarak uzun açılımlar boyunca hataların hızla katlanmasına yol açar.

<!--en:823b1d97-->
::: {.slide title="Kavram Kontrolü: Otoregresyon ve Açılım Dinamikleri"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:e2b5af37-->
Otoregresif çarpanlara ayırma ve açılım davranışına ilişkin kavrayışınızı doğrulamak için bu üç hesaplamayı yapın:

<!--en:e3b85cfc-->
1. **Zincir kuralı ve Markov çarpanlara ayırması:** (a) Genel zincir kuralı ve (b) $2^\textrm{nd}$ mertebeden bir Markov modeli ($m = 2$) altında $P(x_1, x_2, x_3, x_4)$ dağılımının tam 4 adımlı çarpanlara ayırmasını açıkça yazın. Hangi çarpan değişir?

<!--en:5d5545be-->
2. **Tam hareketli ortalama açılım limiti:** 4 gecikmeli doğrusal bir modelde tam olarak $w_1 = w_2 = w_3 = w_4 = 1/4$ ağırlıkları ve $b = 0$ ek girdisi bulunduğunu ve gözlemlenen son 4 değerin $(0.2, 0.4, 0.6, 0.8)$ olduğunu varsayın. 1 adımlı $\hat{x}_{t+1}$ tahmini nedir ve sonsuz açılım tam olarak hangi sabite yakınsar?

<!--en:b0efc6ac-->
3. **Gürültü ve eğrilik ödünleşimi:** Gürültü standart sapmasını $\sigma = 0.2$ düzeyinden $\sigma = 0$ düzeyine indirip $m = 2$ gecikme uydurursak doğrusal regresyon $(x_{t-2}, x_{t-1})$ üzerinde hangi $(w_1, w_2)$ ağırlıklarını öğrenir ve 400 adımlı açılımı nasıl davranır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:fbcd49f1-->
1. **(a)** $P(x_1)\,P(x_2 \mid x_1)\,P(x_3 \mid x_1, x_2)\,P(x_4 \mid x_1, x_2, x_3)$. **(b)** Yalnızca dördüncü çarpan değişir ve $x_1$ terimini düşürerek $P(x_4 \mid x_2, x_3)$ biçimini alır.

<!--en:4a1b7476-->
2. **$\hat{x}_{t+1} = 0.5$** (yukarı yönlü eğilimi anında tersine çevirir). $\hat{x}_t = \frac{1}{4}\sum_{i=1}^4 x_{t-i}$ kuralı altında $x_{t-3} + 2x_{t-2} + 3x_{t-1} + 4\hat{x}_t$ korunan bir değişmez olduğundan açılım $(1(0.2) + 2(0.4) + 3(0.6) + 4(0.8)) / 10 = 6.0 / 10 = 0.60$ değerine yakınsar.

<!--en:2c0b1dc6-->
3. **Tam salınıcı ağırlıkları:** $\sigma = 0$ olduğunda $w_1 = -1$ ($x_{t-2}$ üzerinde) ve $w_2 = 2\cos(0.01) \approx 1.9999$ ($x_{t-1}$ üzerinde) öğrenilerek sıfır 1 adımlı hata elde edilir ve açılım sırasında sonsuza dek kusursuz biçimde salınır.

<!--en:292a1eaf-->
::: {.slide title="Özet: Dizi Modellemede Temel Kavramlar"}

<!--en:408fcbdb-->
[Temel Çıkarımlar]{.kicker}

<!--en:aab36ff3-->
| Kavram | Matematiksel Biçim | Temel Özellik / Karmaşıklık | Pratik Tuzak |

<!--en:42240681-->
| **Zincir kuralı çarpanlara ayırması** | $P(x_{1:T}) = \prod_{t=1}^T P(x_t \mid x_{<t})$ | Her bileşik dağılım için kesindir; $\sum_t \log P(x_t \mid x_{<t})$ ile puanlanır | Doğrudan $\prod_t P(x_t \mid x_{<t})$ çarpımı uzun dizilerde `float32` alttan taşmasına uğrar |

<!--en:6d50482b-->
| **Sabit pencereli Markov AR** | $P(x_t \mid x_{<t}) = P(x_t \mid x_{t-m:t-1})$ | Sabit $m$ girdi genişliği; tüm $T - m$ pencere boyunca paralelleştirilebilir | Geçmişte $m$ adımdan ötedeki her bağımlılığa kesin körlük |

<!--en:7d934a30-->
| **Gizil otoregresif durum** | $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$, $\hat{x}_{t+1} = f(\mathbf{h}_t)$ | $O(1)$ boyutlu $h$ durumu sınırsız $x_{\le t}$ önekini özetler | $t$ boyunca ardışık güncelleme bağımlılığı; kayıplı durum darboğazı |

<!--en:de4e056b-->
| **Durağanlık (zamanda türdeşlik)** | $P(x_t \mid x_{t-m:t-1})$ dağılımı $t$'den bağımsızdır | Tüm $t$ adımlarından kayan pencereleri tek veri kümesinde birleştirmeyi meşrulaştırır | Geçiş dinamikleri zamanla kayarsa rejim değişimleri altında başarısız olur |

<!--en:db60c7d2-->
| **1 adımlı ve $k$ adımlı açılım** | $\hat{x}_{t+k} = f(\hat{x}_{t+k-m}, \ldots, \hat{x}_{t+k-1})$ | $k > m$ adımdan sonra tahminci tamamen kendi ürettiği girdilerle çalışır | Düşük 1 adımlı kayıp uzun menzilli dinamikler yerine yerel gürültü yumuşatmayı ödüllendirir |
