<!--en:27f116f9-->
# Görüntüler İçin Difüzyon

<!--en:9cb27159-->
:numref:`sec_diffusion-gaussian-paths` ve :numref:`sec_diffusion-integration` içindeki hız regresyonu, olasılık akışı ODE'si ve atasal zincir herhangi bir $d$ boyutunda geçerlidir. Düzlemden ($d = 2$) $28 \times 28$ boyutlu Fashion-MNIST görüntülerine ($d = 784$) ölçeklemek dört pratik bileşen getirir:

<!--en:25684d19-->
1. **Mimari:** Küresel görüntü yapısı için kaba bir $7 \times 7$ darboğazı ince uzamsal ayrıntılar için tam çözünürlüklü atlama bağlantılarıyla birleştiren, her artık blokta zaman ve sınıf gömmelerine koşullandırılmış çok çözünürlüklü bir U-Net (:cite:`Ronneberger.Fischer.Brox.2015,ho2020denoising`).

<!--en:1503cba9-->
2. **Eğitim tarifi:** Tek bir ağın hem koşullu hem de koşulsuz hız alanlarını öğrenmesi için model parametrelerinin üstel hareketli ortalaması (EMA) ve eğitim sırasında rastgele *etiket seyreltme*.

<!--en:b70055c9-->
3. **Değerlendirme:** Bir alan sınıflandırıcısının çıkardığı gerçek ve üretilmiş öznitelik dağılımları arasındaki, sonlu örneklemli referans tabanına göre kalibre edilmiş Fréchet uzaklığı (FD) (:cite:`Heusel.Ramsauer.Unterthiner.ea.2017`).

<!--en:579cb42d-->
4. **Kılavuzlama:** Örnek çeşitliliğini sınıf tipikliğiyle takas etmek amacıyla koşullu ve koşulsuz tahminler arasındaki fark boyunca dışdeğerleme yapan *sınıflandırıcısız kılavuzlama* (CFG) (:cite:`Dhariwal.Nichol.2021,Ho.Salimans.2022`).

<!--en:4b6d1696-->
Dört bileşenin tamamını tek bir GPU üzerinde eğitilebilen 1.2M parametreli bir U-Net kullanarak Fashion-MNIST üzerinde gerçekleştiriyor ve ölçüyoruz.

<!--en:eaad75ed-->
## Gürültü Giderici U-Net

<!--en:bddf861d-->
### Atlama Bağlantıları, Çözünürlükler ve Zaman Gömmesi

<!--en:d786d18b-->
:numref:`sec_diffusion-gaussian-paths` içindeki `TimeMLP` ağı bir nokta ve bir zaman alıp aynı boyutta bir nokta döndürüyordu. Bir görüntü ağı da bu sözleşmeyi korur: gürültülü bir $\mathbf{x}_t$ görüntüsü ve $t$ zamanı girdi olarak girer, aynı şekle sahip bir tahmin, burada hız, çıktı olarak çıkar. Evrişimler görüntülere uygundur; ancak tam çözünürlükte üst üste dizilmiş $3 \times 3$ boyutlu evrişimler her çıktı pikselini girdinin küçük bir penceresine bağımlı kılar, oysa yüksek gürültüde ağın bulanık bir lekenin ayakkabı mı yoksa çanta mı olduğuna görüntünün tamamına bakarak karar vermesi gerekir.

<!--en:ad467f8a-->
U-Net birkaç çözünürlükte birden çalışır. Bir kodlayıcı çözünürlüğü $28 \times 28$ boyutundan $14 \times 14$ ve $7 \times 7$ boyutuna iki kez yarıya indirir ve kanalları 64'ten 128'e bir kez iki katına çıkarır; böylece en alttaki $3 \times 3$ boyutlu bir evrişim görüntünün büyük kısmını görür, ardından bir kod çözücü çözünürlüğü yukarı örnekleyerek yeniden $28 \times 28$ boyutuna çıkarır. Darboğaz tek başına bir kol kenarı ya da spor ayakkabı üzerindeki çizgiler gibi ince ayrıntıları kaybederdi; bu yüzden her çözünürlükteki kod çözücü, kodlayıcının aynı çözünürlükteki özniteliklerini de kendi özniteliklerine eklenmiş olarak alır. Bu *atlama bağlantıları* ağa U biçimini kazandırır (:numref:`fig_diffusion-unet`). Ronneberger ve arkadaşları bu mimariyi mikroskop görüntülerindeki yapıları bölütlemek için tasarlamıştı; bu görev piksel başına tek bir etiket, yani hem görüntünün bütününe hem de her pikseldeki ayrıntıya dayanan girdi boyutunda bir çıktı ister. Bir gürültü giderici de aynı şeyi talep eder.

<!--en:74a12e60-->
![Bu bölümdeki U-Net mimarisi. İki aşağı örnekleme aşaması, $7 \times 7$ çözünürlükte bir darboğaz ve aynı çözünürlükteki kodlayıcı özniteliklerini kod çözücü özniteliklerine birleştiren atlama bağlantılarına sahip iki yukarı örnekleme aşaması. Zaman ve sınıf etiketi gömülür, küçük bir MLP'den geçirilir ve her bloğun içinde toplanır.](../img/mdl-diffusion-unet.svg)

<!--en:ffc3e4b4-->
Tek bir ağ her gürültü düzeyinde gürültü giderir ve en iyi tahmin düzeye göre değişir: $t = 0$ yakınında temiz görüntü neredeyse girdinin kendisidir, $t = 1$ anında ise ancak pek çok görüntünün ortalaması olarak tahmin edilebilir. Bu nedenle zaman bilgisi her bloğa girer. :numref:`sec_diffusion-denoising` içindeki `d2l.time_embedding`, $t$ zamanını birim zaman başına 1 ile 64 radyan arasında geometrik olarak aralıklı 64 frekansta sinüs ve kosinüslere eşler. Bu yapı, yakın gürültü düzeylerinin belirgin biçimde farklı öznitelikler alması için frekansların binlere varan konumlar yerine 0 ile 1 arasındaki zamanlara göre seçildiği :numref:`sec_positional-information` konumsal kodlamalarının kurulumudur. İki katmanlı bir MLP bunları tek bir vektöre dönüştürür ve her blok bu vektörün öğrenilmiş bir izdüşümünü kanal başına bir ek girdi olacak biçimde kendi öznitelik haritalarına ekler.

<!--en:02724180-->
Her blok grup normalleştirmeli iki adet $3 \times 3$ evrişim uygular, ikisinin arasına koşullama gömmesinin bir izdüşümünü ekler ve her ikisinin etrafında bir artık bağlantı tutar. Grup normalleştirmesi istatistiklerini tek bir görüntü içindeki kanal grupları üzerinden hesaplar; bu sayede yığın normalleştirmesinin aksine farklı gürültü düzeylerindeki görüntülerin istatistiklerini birbirine karıştırmaz.

<!--en:eb29fac0-->
`d2l.Conv`, Flax'in LeCun-normal ağırlıklar ve sıfır ek girdilerden oluşan varsayılanı yerine, yoğun katmanlar için `d2l.Linear` katmanının yaptığı gibi ağırlıkları ve ek girdileri $a = 1/\sqrt{\textrm{fan-in}}$ olmak üzere $U(-a, a)$ dağılımından çekilen `nnx.Conv` katmanıdır.

<!--en:bf715ecd-->
U-Net, adım aralığı 2 olan iki evrişimle $7 \times 7$ boyutuna iner ve en yakın komşu yukarı örneklemesiyle her atlama bağlantısının boyutuna geri çıkar.

<!--en:e36c3e4b-->
Böyle bir ağ parametrelerini nerede tutar ve hesaplamayı nerede yapar? $3 \times 3$ boyutlu bir evrişim her çözünürlükte aynı ağırlıklara sahiptir ama piksel başına bir kez çalışır; dolayısıyla aynı katman $28 \times 28$ çözünürlükte $7 \times 7$ çözünürlüğe göre on altı kat daha maliyetlidir. Ağı tam çözünürlükte 64 kanal ve on sınıfla kuruyor ve her çözünürlükte hem parametreleri hem de işlem sayısını sayıyoruz.

<!--en:5f11c1a9-->
Alt iki düzey parametrelerin beşte dördünü tutar ve aritmetiğin beşte ikisini harcar; tam çözünürlük düzeyi ise parametrelerin altıda birini tutar ve aritmetiğin yarısından fazlasını tüketir. $7 \times 7$ çözünürlükteki darboğaz, çarp-topla işlemlerinin %8'i karşılığında ağırlıkların %38'ini barındırır. Düşük çözünürlükte derinlik ucuzdur; U-Net'in en geniş katmanlarını en alta koymasının nedeni budur. Ağın tek bir değerlendirmesi yaklaşık çeyrek milyar çarp-topla işlemine mal olur; bir örneğin kaç değerlendirme gerektirdiğini sayarken akılda tutulması gereken bir sayıdır bu.

<!--en:7d6a41f2-->
Bu bilinçli olarak yalın tutulmuş bir U-Net'tir. 1.2 milyon parametresi, :citet:`ho2020denoising` tarafından kullanılan CIFAR-10 modelinin 35.7 milyon parametresinin otuzda biridir. O model her birinde iki artık blok bulunan dört çözünürlükte çalışır ve $16 \times 16$ çözünürlükte özdikkat ile seyreltme ekler; yayımlanan kodu ayrıca her bloğun başlangıçta kendi atlama yolu gibi davranması için her bloğun son evrişimini ilklemede sıfıra ayarlar. Biz bunların hiçbirini kullanmıyoruz ve yine de aşağıdaki örnekler tanınabilir giysilerdir. 2024'ten bu yana yeni büyük görüntü üreticilerinin çoğu U-Net'in yerine sıkıştırılmış bir görüntünün yamaları üzerinde çalışan ve bir sınıf yerine metin istemine koşullandırılan bir Transformer geçirmiştir (:numref:`sec_diffusion-latent`); bu bölümün geri kalanı ise hiç değişmeden geçerliliğini korur.

<!--en:8dbecdbc-->
### Bir Sınıfa Koşullama

<!--en:bdc05c46-->
Sınıf etiketi fazladan bir girdidir ve U-Net'te bu tür girdiler için zaten hazır bir yer vardır: her bloğun kendi özniteliklerine eklediği gömme vektörü. Sınıf başına öğrenilmiş bir vektör içeren bir tablo etiketin vektörünü sağlar ve bu vektör MLP öncesinde zaman özniteliklerine eklenir. Tabloda "hiçbir sınıf verilmedi" anlamına gelen $\varnothing$ *boş etiketi* için fazladan bir satır (burada indis 10) bulunur.

<!--en:c6f1203e-->
Eğitim sırasında her etiketi $0.1$ olasılıkla boş etiketle değiştiririz; bu adıma *etiket seyreltme* denir. Böylece tek bir ağ iki tahmin birden öğrenir: $c$ sınıfındaki görüntülerin hızı olan $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$ ve her on örnekten biri üzerinde eğitilen, tüm Fashion-MNIST'in hızı olan $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, \varnothing)$. Bir ağa kendisine verilen etiketi görmezden gelmeyi neden öğretelim? Bu bölümün sonundaki kılavuzlama (:numref:`subsec_diffusion-images-guided`), etiketli tahmin için bir dayanak çizgisi olarak etiketsiz tahmine ihtiyaç duyar ve etiket seyreltme bunu aynı ağ içinde neredeyse sıfır ek maliyetle sağlar. :citet:`Ho.Salimans.2022`, $0.1$ ve $0.2$ seyreltme oranlarının $0.5$ oranından daha iyi çalıştığını bulmuştur: bir dayanak çizgisi, hizmet ettiği tahminlerden daha az veriye ihtiyaç duyar.

<!--en:a9246ac1-->
Bir örnekleyici yalnızca $(\mathbf{x}, t)$ değişkenlerine bağlı bir alanı tümleştirir. `conditional` fonksiyonu bir yığının $c$ etiketlerini sabitler ve ağı $(\mathbf{x}, t) \mapsto \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, c)$ alanına dönüştürür.

<!--en:da03adbc-->
## Eğitim ve Örnekleme

<!--en:d3627ede-->
### Kayıp ve Maliyet

<!--en:675be86d-->
Kayıp fonksiyonu, noktalar yerine görüntülerin geçmesi dışında :numref:`sec_diffusion-gaussian-paths` içindeki kayıpla aynıdır. Etiketiyle birlikte $[-1, 1]$ aralığında temiz bir $\mathbf{x}_0$ görüntüsü, $[0, 1]$ üzerinde birörnek bir $t$ zamanı ve $\boldsymbol{\epsilon}$ gürültüsü çekiyor, ardından doğrusal yol üzerinde $\mathbf{x}_t = (1 - t)\, \mathbf{x}_0 + t\, \boldsymbol{\epsilon}$ noktasını oluşturuyoruz. Ağın çıktısı, karesel hatanın pikseller üzerinden ortalaması alınarak $\boldsymbol{\epsilon} - \mathbf{x}_0$ koşullu hızı üzerine regrese edilir. Tek ekleme, `batch_fn` fonksiyonunun 128 görüntülük her yığına uyguladığı etiket seyreltmedir.

<!--en:3a912870-->
:numref:`sec_diffusion-denoising` içindeki `d2l.train_regression` bu kayıp üzerinde Adam çalıştırır ve eğitilmiş ağı, ağırlıklarının bir hareketli ortalamasını ve kayıpları döndürür. 15 000 güncelleme boyunca $10^{-3}$ sabit öğrenme oranı kullanıyoruz; :citet:`ho2020denoising` ise elli kattan fazla olan 800 000 güncelleme boyunca $2 \cdot 10^{-4}$ ile eğitim yaptı.

<!--en:cc23ff34-->
Eğitim bu bölümün daha ucuz kısmıdır. Ağ üzerinden ileri ve geri yönde $15{,}000 \times 128
\approx 1.9$ milyon görüntü geçirir. Aşağıda bazıları biner adımlı olmak üzere çektiğimiz örnekler ise yaklaşık 20 milyon ağ değerlendirmesi gerektirir: bir geri geçişi iki ileri geçiş sayarsak eğitim aritmetiğinin üç buçuk katı. Bir difüzyon modelinden örnek çekmek, ona örnek çekmeyi öğretmekten daha pahalıya gelebilir ve bu bölümün geri kalanının büyük kısmı bu maliyeti düşürmekle ilgilidir. Bir RTX 4090 üzerinde bu bölüm bir saatten kısa sürede tamamlanır; bir CPU üzerinde ise saatler sürer. GPU erişimi olmayan bir okur 5000 yerine 1000 örneği puanlayabilir ve sonucu aşağıda hesapladığımız 1000 görüntüdeki referans değere karşı okuyabilir.

<!--en:b3078e83-->
100 güncellemeli bloklar üzerinden ortalaması alınan piksel başına kayıp, büyük bölümü ilk bin güncelleme içinde olmak üzere yaklaşık 0.5 düzeyinden yaklaşık 0.2 düzeyine düşer. Sıfırın oldukça üzerinde düzleşir; çünkü tabanı hız hedefinin koşullu varyansıdır (:numref:`sec_diffusion-gaussian-paths`): büyük $t$ değerlerinde pek çok temiz görüntü tek bir gürültülü görüntüyle tutarlıdır.

<!--en:04def3e0-->
### Örnekler ve Tahminler

<!--en:5662be3d-->
Örnekleme yapmak için :numref:`sec_diffusion-integration` içindeki `d2l.make_pred` bir alanı temiz görüntü ve gürültü tahmin edicisine dönüştürür; `d2l.ode_sample` ise olasılık akışı ODE'sini burada 50 Euler adımıyla $t = 1$ anından $t = 0$ anına tümleştirir. `generate` alanı bir argüman olarak alır; varsayılan değer `conditional` fonksiyonudur, kılavuzlama ise başka bir alan geçirecektir. Parçalar halinde, $i$. görüntü $i \bmod 10$ sınıfından olacak şekilde $n$ görüntü çeker. Başlangıç gürültüsü, aksi belirtilmedikçe 0 olan bir tohumdan gelir; böylece aynı tohumla yapılan iki çağrı yalnızca aralarında değiştirdiğimiz şey bakımından farklılaşır.

<!--en:124974fe-->
Her sütun tek bir sınıfa ait dört örnek taşır. Çoğu çeşitli şekil, desen ve tonlarla istenen sınıfın tanınabilir üyeleridir; bazıları bozuk biçimlidir ve gerçek görüntülerde olduğu gibi gömlek, kazak ve paltoları birbirinden ayırt etmek zordur.

<!--en:2edc7e6d-->
Bir örnekleyici ağa her gürültü düzeyinde aynı soruyu sorar: bu görüntünün arkasında hangi temiz görüntü yatıyor? Ağın her düzeyde hâlâ ne yanıt verebildiğini görmek için aşağıdaki ilk satır tek bir test görüntüsünü, bir bilek botunu, doğrusal yol üzerindeki altı zaman anında gürültülendirir. İkinci satır, etiket verildiğinde ağın bunların her birinde ima ettiği $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$ temiz görüntüsünü gösterir. İkinci satırın her iki ucunu da öngörebiliriz. $t = 0$ anında girdi görüntünün kendisidir. $t = 1$ anında ise girdi saf gürültüdür ve karesel hatayla eğitilmiş bir ağ geriye kalan tek bilgi olan etiket verildiğinde sonsal ortalamayı (:numref:`sec_diffusion-denoising`), yani sınıfın ortalama eğitim görüntüsünü tahmin eder. Yazdırılan ilk iki satır, her bir $\hat{\mathbf{x}}_0$ tahmininin görüntüden ve bu sınıf ortalamasından piksel başına karekök ortalama kare uzaklığını verir.

<!--en:b00d9f06-->
Üçüncü satır doğrudan örnekleyicinin kendisine döner. Taze gürültüden başlayarak bir bilek botuna doğru `euler50` örnekleyicisinin 50 Euler adımını atar ve yol boyunca $t = 1, 0.8, \ldots, 0.2$ anlarında ağın ima ettiği temiz görüntüyü kaydeder. $t = 0$ sütunu tamamlanmış örneği tutar ve yazdırılan son satır her tahminin bu son örneğe olan uzaklığını verir.

<!--en:ada20c17-->
Her iki uç da öngörüldüğü gibi çıkar: $t = 1$ anında tahmin ortalama bilek botuna 0.07 mesafede, gerçek görüntüden ise 0.4'ün üzerinde bir uzaklıktadır. Aradaki bölgede ağ gözlerimizden daha iyi görür. $t = 0.6$ anında gürültünün içinde botu seçmek zordur; buna rağmen tahmin hâlâ botun dış hatlarını taşır ve ortalama bota olan 0.4'ün üzerindeki uzaklığına karşılık bu bota 0.2'den daha yakındır. Önce ayrıntılar, en son dış hatlar kaybolur.

<!--en:0232c0a7-->
Bir örnekleyici düzeyleri ters sırada ziyaret eder ve üçüncü satır bu sıranın ne yaptığını gösterir. $t = 1$ anında tahmin, dönüşeceği örnekten 0.3 ile 0.4 kadar uzakta olan bulanık ortalama bottur. $t = 0.6$ anına gelindiğinde bu örneğe 0.12 ile 0.14 aralığında yaklaşmıştır ve nihai dış hatlarına şimdiden kavuşmuştur; oysa hesaplandığı görüntü hâlâ altıda altı yerine onda altı gürültü ve onda dört bot karışımıdır. Kalan adımlar kenarları keskinleştirir, gölgeleme ve doku ekler. Bir örnek şeklini erken, yüzeyini geç belirler; Alıştırma :exref:`ex_image-diffusion-guidance-interval` bu özelliği değerlendirir.

<!--en:16751782-->
### Hareketli Ortalama

<!--en:79b7a0c8-->
Örneklemeyi son güncellemenin ağırlıklarından değil, ağırlıkların bir hareketli ortalaması olan `ema` üzerinden yaptık. Sabit öğrenme oranıyla Adam yinelemeleri durulmaz: her güncelleme kendi mini yığınının gürültüsünü taşır, bu yüzden yinelemeler iyi bir bölgenin çevresinde bir bulut halinde dolaşır ve son yinelemelerin ortalaması bu bölgenin merkezine daha yakın durur (:cite:`Polyak.Juditsky.1992`). :numref:`sec_dcgan` içindeki `d2l.EMA` bir üstel hareketli ortalama tutar. Her güncellemeden sonra ortalamayı mevcut ağırlıklara doğru küçük bir adım yaklaştırır:

<!--en:7b84e9b9-->
böylece $n_{1/2}$ güncelleme önceki ağırlıklar mevcut ağırlıkların yarısı kadar ağırlık taşır; $n_{1/2}$ değerine *yarı ömür* denir. Her güncellemede farkın %0.07'sini kapatan $n_{1/2} = 1000$ değerini kullanıyoruz. Makaleler ve kütüphaneler bunun yerine $2^{-1/n_{1/2}}$ *sönüm* katsayısını, yani burada 0.9993 değerini belirtir; dolayısıyla ikisi arasında dönüşüm yapmak yararlıdır.

<!--en:cae34e39-->
Yarı ömür çalıştırmanın uzunluğuna uygun olmalıdır. Çok kısa seçilirse ortalama son adımların gürültüsünü korur; çok uzun seçilirse iyi bölgeden hâlâ uzak olan erken ağırlıklara kadar uzanır. :citet:`ho2020denoising`, 800 000 güncellemeli bir çalıştırmada yaklaşık 7000 güncellemelik bir yarı ömre karşılık gelen 0.9999 sönüm katsayısını kullanır. Ortalamanın ne kadar yardımcı olduğu, elimizde bir kalite ölçütü olur olmaz ölçeceğimiz ilk şeydir.

<!--en:9492db63-->
## Örnek Kalitesinin Ölçülmesi

<!--en:d4afab61-->
### Öğrenilmiş Özniteliklerde Fréchet Uzaklığı

<!--en:7f521943-->
Kırk örnekten oluşan bir ızgara örneklerin inandırıcı görünüp görünmediğini gösterir. Ne var ki bunlardan 5000 tanesinin doğru çeşitliliğe sahip olup olmadığını, çok fazla çanta ve çok az sandalet üretilip üretilmediğini ya da ikisi de göze iyi görünen iki modelden hangisinin daha üstün olduğunu söyleyemez. Bunun için örneklerin dağılımını gerçek görüntülerin dağılımıyla karşılaştıran sayısal bir ölçüte ihtiyacımız vardır.

<!--en:ea00bf76-->
Pikseller böyle bir karşılaştırma için yanlış uzaydır: bir spor ayakkabıyı iki piksel kaydırmak, ne gösterdiğini değiştirmeksizin görüntüyü Öklid uzaklığında çok uzağa taşır. Bu nedenle görüntüleri, benzer içerikli görüntülerin birbirine yakın düştüğü bir sınıflandırıcının öznitelik uzayında karşılaştırırız. :citet:`Heusel.Ramsauer.Unterthiner.ea.2017` tarafından tanımlanan *Fréchet uzaklığı* (FD), gerçek ve üretilmiş görüntülerin özniteliklerine $\mathcal{N}(\boldsymbol{\mu}_p, \boldsymbol{\Sigma}_p)$ ile $\mathcal{N}(\boldsymbol{\mu}_q, \boldsymbol{\Sigma}_q)$ Gauss dağılımlarını uydurur ve aralarındaki :numref:`sec_dcgan` içinde verilen karesel Wasserstein-2 uzaklığını bildirir:

<!--en:21a52f9e-->
İlk terim ortalama örnek ortalama gerçek görüntüden farklılaştığında, örneğin bir sınıf aşırı sık üretildiğinde büyür; ikinci terim ise yayılım farklılaştığında, örneğin üretilen tüm paltolar birbirine benzediğinde büyür. Her iki terim de ancak iki Gauss dağılımı çakıştığında sıfırlanır.

<!--en:1fdd92fe-->
FID adı verilen yayımlanmış puanlar ImageNet üzerinde eğitilmiş bir Inception ağının özniteliklerini kullanır. :numref:`sec_dcgan` içinde olduğu gibi biz bunun yerine kendi ağımızı eğitiyoruz: gri kanalın üç kez tekrarlanmasıyla Fashion-MNIST üzerinde 15 dönem eğitilen, 128 öznitelikli küçük bir evrişimli sınıflandırıcı olan `d2l.FeatureCNN` (:numref:`subsec_utils_feature_cnn`). Öznitelik ağı bize ait olduğundan puana FD adını veriyor ve onu yayımlanmış FID değerleriyle asla karşılaştırmıyoruz. `fashion_feature_cnn` bu ağı eğitir, `fd_features` ise her seferinde 1000 görüntü olmak üzere görüntülerin özniteliklerini hesaplar; ağın sınıflandırma başlığı da her görüntüye bir sınıf atar.

<!--en:97bde827-->
Öznitelik ağı test görüntülerinin yaklaşık %93'ünü doğru sınıflandırır; dolayısıyla öznitelikleri sınıfları birbirinden ayırır. `fd_and_agreement` bir örnek kümesinin referans özniteliklere karşı FD değerini ve bununla birlikte *sınıf uyumunu*, yani öznitelik ağının istenen sınıfa atadığı örnek oranını hesaplar. 5000 örneği ilk 5000 test görüntüsüne karşı puanlıyoruz.

<!--en:ee36f89d-->
Örnekler yaklaşık 0.8 düzeyinde bir FD puanı alır ve öznitelik ağı bunların yaklaşık %90'ını istenen sınıfa atar. Peki 0.8 FD değeri iyi midir? Bu sayı öznitelik ağına ve görüntü sayısına bağlıdır, tek başına hiçbir şey ifade etmez; bir sonraki alt bölüm gerekli ölçeği sağlar.

<!--en:826428ab-->
### Fréchet Uzaklığı İçin Bir Referans Değer

<!--en:b9b4ebcb-->
İki gerçek görüntü kümesinin de FD değeri pozitiftir. Örneklem ortalamaları ve kovaryansları şans eseri farklılaşır ve :eqref:`eq_diffusion-fd` yerine koyma tahmini, küme başına $n$ görüntü için çoğunlukla iz teriminde olmak üzere kabaca $1/n$ ile orantılı bir miktarda yukarı doğru yanlıdır. Bunun ne kadar büyük olduğunu görmek için gerçek eğitim görüntülerinden oluşan ayrık beş kümeyi, örneklerin referans kümesi olan ilk $n$ test görüntüsüne karşı $n = 1{,}000$ ve $n = 5{,}000$ boyutlarında puanlıyoruz. Sonuca söz konusu boyuttaki FD *referans değeri* adını veriyoruz. Yanlılık $1/n$ ile değişiyorsa 5000 görüntüdeki değer, 1000 görüntüdekinin yaklaşık beşte biri olmalıdır. Hemen yanına :citet:`Binkowski.Sutherland.Arbel.ea.2018` tarafından önerilen ve aynı öznitelikler üzerinde kübik çekirdekli karesel maksimum ortalama uyuşmazlığın yansız bir tahmini olan (:numref:`sec_dcgan`), iki gerçek görüntü kümesi için beklenen değeri her $n$ boyutunda sıfır olan çekirdek Inception uzaklığını (KID) yazdırıyoruz.

<!--en:cecc3788-->
Öngörü doğrulanır: referans değer 1000 görüntüde 0.9'un biraz altında, 5,000, yani beş kat daha küçük bir düzey olarak 5000 görüntüde yaklaşık 0.17 değerindedir. KID ölçütünün böyle bir yanlılığı yoktur ama gürültülüdür: 1000 görüntüde beş değeri sıfırın her iki yanında yüzde birkaçlık bir aralığa yayılır, dolayısıyla tek bir değer kendi başına pek az şey söyler; 5000 görüntüde ise binde birkaçlık bir aralığa yayılır. Makaleler FD bildirdiği için bu bölüm de FD bildirir ve yanlılığını formülle değil karşılaştırmayla düzeltir.

<!--en:3a84d934-->
Bölümün geri kalanı FD değerlerini yalnızca aynı görüntü sayısında ve aynı öznitelik ağıyla karşılaştırır. 5000 görüntülük iki FD değeri arasındaki fark gerçek beş kümenin yayılımı olan yaklaşık 0.05'ten küçükse bunları eşit kabul eder; 1000 görüntüde bu yayılım 0.15 ile 0.2 arasındadır. İlerleyen bölümler referans değeri kendi puanlarının yanına *taban*, yani kusursuz bir üreticinin ortalamada ulaşacağı puan olarak yazdırır.

<!--en:3fba772a-->
Yaklaşık 0.8 puan alan örneklerimiz, 5000 görüntüdeki referans değerin yaklaşık beş kat üzerindedir; aradaki fark modelimizin hatasıdır. Buna karşılık 1000 gerçek görüntüden oluşan iki küme de birbirine karşı yaklaşık bu kadar puan alır. Görüntü sayısı belirtilmeyen bir Fréchet uzaklığı anlamsızdır.

<!--en:21555037-->
Elimizde bir ölçek olduğuna göre artık hareketli ortalamanın ne kadar yardımcı olduğunu ve bin adımlı bir örnekleyicinin elli Euler adımını geçip geçmediğini sorabiliriz. Bin adımlı örnekleyici, :citet:`ho2020denoising` çalışmasının varyans koruyan yolu üzerinde çalıştırılan :numref:`sec_diffusion-integration` atasal zinciridir. Ağımız doğrusal yol üzerinde eğitilmişti ama bunun önemi yoktur: `make_pred` ağın kendi yolu üzerinde aynı sinyal-gürültü oranına sahip zamanı bulup yeniden ölçekler; böylece eğitilmiş herhangi bir ağ her yola hizmet eder. Karşılaştırma eşleştirilmiştir: üç örnekleyicinin tamamı aynı başlangıç gürültüsünden yola çıkar, dolayısıyla gürültü çekilişleri arasındaki farklar karşılaştırmaya karışmaz ve deneyi üç çekiliş için tekrarlarız.

<!--en:54aab2c8-->
Paylaşılan üç başlangıç gürültüsü tohumu boyunca şimdi `euler50` ile EMA ağırlıklarından, `euler50` ile ham son `net` ağırlıklarından ve `ancestral1000` ile EMA ağırlıklarından 5000 görüntü üretiyor, bunların `f_test[:5000]` kümesine karşı Fréchet uzaklıklarını karşılaştırıyoruz:

<!--en:942f7279-->
Bu ağ üzerinde son güncellemenin ağırlıkları her çekilişte ortalamalarından 0.4 ile 0.6 arasında daha kötüdür; ortalamanın FD değeri ise çekilişler arasında yalnızca yüzde birkaç oynar. Son ağırlıkların ne kadar kötü çıkacağı, son güncellemenin kendi bulutu içinde şans eseri nereye düştüğüne bağlıdır ve başka bir eğitim çalıştırması başka bir yere düşecektir. Son birkaç bin güncelleme üzerinden alınan bir ortalama bu tür şansa çok daha az bağımlıdır; örneklemenin ondan yapılmasının nedeni de budur. Bin adımlı zincir yine her çekilişte elli Euler adımından 0.1 ile 0.2 daha düşük puan alır. Bu zincir yolu, örnekleyiciyi ve adım sayısını aynı anda değiştirdiğinden üçünden tek birini değil birleşimlerini ölçer. Yirmi kat fazla ağ değerlendirmesi karşılığında mütevazı bir kazançtır bu; dolayısıyla buradan itibaren ölçümlerimizi elli Euler adımıyla yapacağız.

<!--en:07cf17f8-->
## Kılavuzlama

<!--en:0dcbe776-->
### Skorlar Üzerinde Bayes Kuralı

<!--en:67bec9f5-->
Koşullu örneklerimiz şimdiden yaklaşık %90 oranında kendi sınıflarına aittir. Bir kısmı ise değildir: gömlek, kazak ve paltoları ayırt etmek zordu. Girişteki kaydırıcı daha fazlasını, yani etikete eğitilmiş ağdan daha sıkı uyan bir örnekleyici ister. Böyle bir örnekleyicinin nereden gelebileceğini görmek için bir etiketin skora ne yaptığına bakalım. $t$ anında Bayes kuralı $p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\, p_t(c \mid \mathbf{x})
/ p(c)$ biçimindedir; burada $p_t(c \mid \mathbf{x})$, $t$ anındaki gürültülü bir $\mathbf{x}$ görüntüsünün $c$ sınıfından temiz bir görüntüden gelmiş olma olasılığıdır ve logaritmanın gradyanı alındığında $p(c)$ terimi düşer:

<!--en:ca5f46d7-->
Sınıfın skoru, tüm verinin skoru ile bir sınıflandırıcının log-olasılığının gradyanının toplamıdır. *Sınıflandırıcı kılavuzlaması* (:cite:`Dhariwal.Nichol.2021`) ikinci terimi ayrı bir $p_{\boldsymbol{\phi}}(c \mid \mathbf{x}, t)$ sınıflandırıcısıyla sağlar ve onu bir $\gamma$ *kılavuzlama ölçeği* ile çarpar:

<!--en:32135e85-->
$\gamma = 1$ için bu doğrudan Bayes kuralıdır; :citet:`Dhariwal.Nichol.2021`, $\gamma > 1$ seçildiğinde örneklerin kendi sınıflarıyla çok daha iyi eşleştiğini buldu. Örnekleyici sınıflandırıcının gradyanını $\mathbf{x}_t$ noktasında hesapladığından ve temiz görüntüler için eğitilmiş bir sınıflandırıcı orada anlamsız gradyanlar verdiğinden, sınıflandırıcı gürültülü görüntüler üzerinde eğitilmelidir. Ek bölüm bu kuralı tek boyutlu bir karışım üzerinde inceler (:numref:`sec_mdl-ddim-guidance`); Alıştırma :exref:`ex_image-diffusion-clean-classifier-guide` ise onu kendi görüntülerimiz üzerinde çalıştırır.

<!--en:22de41d2-->
### Sınıflandırıcısız Kılavuzlama

<!--en:89b3fdea-->
Sınıflandırıcı kılavuzlaması gürültülü görüntüler üzerinde eğitilmiş ve kendine özgü hatalar taşıyan ikinci bir ağa ihtiyaç duyar. :citet:`Ho.Salimans.2022` bunun yerine :eqref:`eq_diffusion-bayes-score` bağıntısını sağdan sola okur:

<!--en:b62c7d66-->
Sınıflandırıcının gradyanı koşullu skor ile koşulsuz skor arasındaki farktır ve etiket seyreltmeyle eğitilmiş bir ağ her ikisini de sağlar. Ağın $\mathbf{s}_c$ ve $\mathbf{s}_\varnothing$ skorlarını :eqref:`eq_diffusion-classifier-guidance` ifadesinde yerine koymak, sınıflandırıcının ağın içinde örtük olarak yer aldığı kılavuzlamalı $\tilde{\mathbf{s}} = \mathbf{s}_\varnothing + \gamma(\mathbf{s}_c -
\mathbf{s}_\varnothing)$ skorunu verir.

<!--en:32b2b65f-->
Ağımız skorları değil hızları tahmin eder; ancak sabit bir $(\mathbf{x}, t)$ noktasında hız, skorun afin bir fonksiyonudur. Doğrusal yol üzerinde :numref:`sec_diffusion-gaussian-paths` sözlüğü şu bağıntıyı verir:

<!--en:e4a1fedd-->
$-\mathbf{x}/(1-t)$ terimi etikete bağlı değildir ve $1 - \gamma$ ile $\gamma$ ağırlıklarının toplamı bire eşittir; bu nedenle söz konusu terim birleşimden değişmeden geçer ve kılavuzlamalı hız iki hızın aynı doğrusal birleşimi olur:

<!--en:c3eb457a-->
`cfg` bu kuralı hesaplar. Görüntüleri bir kez kendi etiketleriyle, bir kez de boş etiketle vererek ağı iki katına çıkarılmış tek bir yığın üzerinde değerlendirir; dolayısıyla kılavuzlamalı bir örnek adım başına iki ağ değerlendirmesine mal olur. $\gamma = 1$ değerinde kural koşullu alana indirgenir ve `cfg`, yığının ikinci yarısını hesaplamadan `conditional(net, c)` döndürür.

<!--en:6434549f-->
Afinlik argümanı sözlükteki her hedef için geçerlidir (Alıştırma :exref:`ex_image-diffusion-equivalent-guidance`). :citet:`Ho.Salimans.2022` kuralı $(1 + w)\, \mathbf{u}_c - w\, \mathbf{u}_\varnothing$ biçiminde yazar; dolayısıyla onların $w$ parametresi bizim $\gamma - 1$ değerimizdir. :numref:`fig_diffusion-guidance` bu kuralı ortak örneğimiz üzerinde çizer: $\gamma > 1$ için kılavuzlamalı tahmin, koşulsuz ve koşullu tahminlerden geçen doğru üzerinde koşullu tahminin ötesinde yer alır.

<!--en:9d8b1dd2-->
![Tek bir gürültü düzeyinde üç modlu karışım üzerinde sınıflandırıcısız kılavuzlama. Gürültülü bir $\mathbf{x}_t$ noktasından çıkan oklar sırasıyla tüm verinin $\hat{\mathbf{x}}_0^{\varnothing}$ sonsal ortalamasına, üst mod verildiğinde $\hat{\mathbf{x}}_0^{c}$ sonsal ortalamasına ve $\gamma = 2$ değerinde $\hat{\mathbf{x}}_0^{c}$ noktasının ötesine düşen $\hat{\mathbf{x}}_0^{\varnothing} + \gamma(\hat{\mathbf{x}}_0^{c} - \hat{\mathbf{x}}_0^{\varnothing})$ kılavuzlamalı tahminine işaret eder. Eşyükselti eğrileri gürültülendirilmiş toplam yoğunluğu ve üst modun gürültülendirilmiş yoğunluğunu gösterir.](../img/mdl-diffusion-guidance.svg)

<!--en:2677961d-->
$\gamma$ ölçeğinin örneklere ne yaptığını görmek için aynı başlangıç gürültüsünden yedi farklı ölçeğin her birinde 5000 örnek üretiyoruz. FD örneklerin gerçek görüntü dağılımını ne ölçüde kapsadığını, sınıf uyumu ise etiketlerine ne ölçüde sadık kaldıklarını ölçer.

<!--en:a6f3d16a-->
Sınıf koşullaması olmadığında ($\gamma = 0$), sınıf uyumu $10\%$ (şans düzeyi) olur ve FD değeri $2.7$–$2.8$ aralığına çıkarak $\gamma = 1$ noktasındaki koşullu FD değerinin (yaklaşık $90\%$ sınıf uyumuyla $\approx 0.8$) üç katını aşar. $\gamma = 0$ durumundaki FD artışının ne kadarının çarpık sınıf oranlarından, ne kadarının ise her sınıf içindeki görüntü kalitesi bozulmasından kaynaklandığını ayırmak için bir sonraki hücre :eqref:`eq_diffusion-fd` içindeki $\|\boldsymbol{\mu}_p - \boldsymbol{\mu}_q\|^2$ ortalama terimini karşılaştırır, üretilen sınıf histogramını inceler ve $\gamma = 0$ sınıf oranlarıyla eşleşecek biçimde yeniden örneklenmiş 5000 gerçek eğitim görüntüsünün FD değerini hesaplar.

<!--en:9db787f1-->
Koşulsuz örnekleyici kazakları aşırı üretip ($13\%$–$14\%$) sandaletleri eksik üretse de ($6\%$–$7\%$), aynı sınıf çarpıklığını gerçek görüntülere dayatmak FD değerini yalnızca $0.2$–$0.3$ artırır ($0.19$ değerinden $0.4$–$0.5$ aralığına); bu da $\gamma = 1$ ile $\gamma = 0$ arasındaki $1.9$ FD farkının altıda birinden azını açıklar. Geriye kalan fark, on sınıfın tamamı üzerinde mini yığınların yalnızca $10\%$ kadarında eğitilen $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ koşulsuz alanının daha fazla bozuk biçimli veya belirsiz giysi üretmesinden doğar. :eqref:`eq_diffusion-cfg` bağıntısı $\mathbf{u}_c + (\gamma - 1)(\mathbf{u}_c - \mathbf{u}_\varnothing)$ biçiminde yazılabildiğinden, $\mathbf{u}_\varnothing$ koşulsuz dayanak çizgisindeki her hata kılavuzlamalı örneklere $1 - \gamma$ ağırlığıyla girer.

<!--en:547a8e94-->
$\gamma$ ölçeğini $1$ değerinin üzerine çıkarmak çeşitlilik-tipiklik ödünleşimini gözler önüne serer. Hafif kılavuzlama ($\gamma = 1.25$), FD değerini çalıştırmalar arası gürültünün ötesinde artırmaksızın sınıf uyumunu yaklaşık beş yüzde puanı yükselterek ($93\%$–$94\%$ aralığına) çıkarır. $\gamma \ge 1.5$ için sınıf uyumu $96\%$ sınırını aşar ($\gamma = 3$ ve $4$ değerlerinde $99\%$ üzerine çıkarak sınıflandırıcının gerçek test görüntülerindeki doğruluğunu bile geçer); buna karşılık sınıf içi çeşitlilik yüksek karşıtlıklı tipik prototiplere çöktükçe FD değeri düzenli biçimde $5.5$–$6$ düzeyine yükselir:

<!--en:42aa12da-->
Uygulamada metinden görüntüye sistemler güçlü kılavuzlama ölçekleri kullanır; çünkü insan kullanıcı 5000 örneklik bir yığının kovaryansını değerlendirmek yerine tekil görüntüleri isteme bağlılık ve görsel netlik açısından değerlendirir.

<!--en:776ca69c-->
### Kılavuzlamalı Bir Örnekleyicinin İzlediği Dağılım

<!--en:005395f5-->
Örnekleyici $\gamma = 1$ değerinde ilgili sınıftan, $\gamma = 0$ değerinde ise tüm görüntülerden çekiliş yapar; diğer hiçbir ölçekte :eqref:`eq_diffusion-cfg` kuralı bir dağılımdan türetilmemiştir. Yine de böyle bir dağılım arayalım. Kılavuzlamalı $\nabla \log p_t(\mathbf{x}) + \gamma\, \nabla \log p_t(c \mid \mathbf{x})$ skoru, aşağıdaki *eğilmiş* yoğunluğun logaritmasının gradyanıdır:

<!--en:cc8fa6e1-->
$\gamma > 1$ için sınıflandırıcının olasılığı bir kuvvete yükseltilir ve bu durum olasılık kütlesini sınıflandırıcının en emin olduğu görüntülere doğru kaydırır; eşdeğer olarak koşulsuz yoğunluğun bir bölümü dışarı bölünür ve örnekler bu sınıfın diğer sınıflarla paylaştığı bölgelerden uzağa itilir.

<!--en:1a3ce173-->
Bu etki ne kadar büyüktür? En küçük durum soruyu kapalı biçimde yanıtlar. $c$ sınıfındaki görüntülerin $\mathcal{N}(\boldsymbol{\mu}_c, s^2\mathbf{I})$ dağılımına sahip olduğunu varsayalım ve tüm görüntüleri bir arada $S^2 > s^2$ olmak üzere daha geniş tek bir $\mathcal{N}(\mathbf{0}, S^2\mathbf{I})$ Gauss dağılımıyla karikatürize edelim. On sınıflı bir karışım bir Gauss dağılımı olmadığından bu bölümün en cüretkâr varsayımı budur; aynı zamanda her yanıtı tam kılan varsayım da budur. Bir Gauss dağılımının logaritması ikinci dereceden bir form olduğundan, temiz görüntülerin bir sabite kadar $\gamma \log p(\mathbf{x} \mid c) + (1 - \gamma) \log
p(\mathbf{x})$ olan eğilmiş biçimi de yine bir Gauss dağılımının logaritmasıdır. İkinci dereceden ve doğrusal terimleri bir araya toplamak $1/v$ ters varyansını ve ortalamayı verir:

<!--en:2cdbfb4e-->
Sınıfın ters varyansı $\gamma$ kez sayılır ve tüm görüntülerin ters varyansı $\gamma - 1$ kez çıkarılır. $\gamma > 1$ için sonuç $1/s^2$ değerini $(\gamma - 1)(1/s^2 - 1/S^2) > 0$ kadar aşar ve $\boldsymbol{\mu}_c$ önündeki çarpan birden büyük çıkar: kılavuzlama sınıfı daraltır ve onu tüm görüntülerin ortalamasından uzağa iter. Tek boyutta $\mu_c = 1$, $s = 0.5$ ve $S^2 = 2$ alındığında, $\gamma = 4$ ölçeği sınıfın standart sapmasını 0.5 değerinden 0.26 değerine küçültür ve ortalamasını 1 noktasından 1.10 noktasına taşır. Çeşitliliğin tipiklikle takas edilmesinin formül halindeki ifadesi budur.

<!--en:0fe954d4-->
Peki kılavuzlamalı örnekleyici en azından bu daralmış Gauss dağılımında mı son bulur? Hayır, üstelik aradaki fark büyüktür. Tek boyutta bu örneğin kılavuzlamalı hızı her $t$ anında $x$ cinsinden afindir; bu sayede olasılık akışı ODE'si bir Gauss dağılımını yine bir Gauss dağılımına taşır ve ortalamasıyla varyansı tam olarak tümleştirilebilir. Örnekleyicinin bizzat eğilmiş dağılımı da aştığı görülür: $\gamma = 4$ ölçeğinde saf gürültüden başlatıldığında 1.23 ortalama ve 0.02 standart sapmayla sona erer; sınıf yirmi kattan fazla küçülerek eğilmiş Gauss genişliğinin onda birinin de altına iner.

<!--en:01b6eb13-->
$t = 0$ anındaki eğilmiş dağılım örnekleyicinin izlediği dağılım değildir; çünkü $t > 0$ anlarındaki eğilmiş yoğunluklar ne onun ne de başka herhangi bir temiz dağılımın gürültülendirilmiş sürümleridir. $\sigma_t^2$ varyanslı Gauss gürültüsü eklenerek elde edilen bir yoğunluk bizzat gürültünün kendisinden daha keskin bükülemez: $-\nabla^2 \log p_t$ matrisinin hiçbir özdeğeri $1/\sigma_t^2$ sınırını aşamaz (ispatı :numref:`sec_mdl-denoising-score-matching` içindedir). Doğrusal yol üzerinde $\sigma_t = t$ olur ve iki Gauss dağılımı $(1 - t)^2 s^2 + t^2$ ile $(1 - t)^2 S^2 + t^2$ varyanslarıyla Gauss kalır. $t = 0$ anındakiyle aynı hesap, örneğimizde $8/7$ olan $\gamma > S^2/(S^2 - s^2)$ koşulu sağlandığı anda eğilmiş yoğunluğun $t = 1$ yakınında bu sınırı ihlal ettiğini gösterir. $\gamma = 1.5$ değerinde 0.47 üzerindeki her $t$ için, $\gamma = 4$ değerinde ise 0.24 üzerindeki her $t$ için sınır aşılır (Alıştırma :exref:`ex_image-diffusion-gaussian-guidance`). Kılavuzlamalı örnekleyici yolunun büyük bölümünde herhangi bir gürültülendirilmiş dağılımın çekebileceğinden daha sert çeken alanları izler ve bu çekiş adımdan adıma katlanır. Ek bölüm tek boyutta iki sınıf için de aynı sonuca ulaşır (:numref:`sec_mdl-ddim-guidance`).

<!--en:c4e169c6-->
Sorun yüksek gürültü bölgesinde yattığından, :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` orada kılavuzlamayı kapatır ve yalnızca orta gürültü düzeylerinden oluşan bir aralıkta kılavuzlama uygular; bu da sınıf uyumundaki kazancın büyük kısmını çok daha az çeşitlilik kaybıyla korur. Alıştırma :exref:`ex_image-diffusion-guidance-interval` bunu modelimiz üzerinde dener. :citet:`Karras.Aittala.Kynkaanniemi.ea.2024` ise dayanak çizgisini değiştirir: koşulsuz tahminin yerine koşullu modelin hataları yönlendirilen modelinkilere benzeyen daha küçük veya daha az eğitilmiş bir sürümünü koyarlar; böylece ondan uzağa doğru dışdeğerleme yapmak çeşitliliği değil hataları ayıklar.

<!--en:6c1f8028-->
Bütün bunlar pahalıdır. Yukarıdaki her kılavuzlamalı örnek iki katına çıkarılmış yığınla elli adımda yüz ağ değerlendirmesine mal oldu ve bin adımlı zincir elli adımdan yalnızca biraz daha iyi sonuç verdi. Ne kadar az değerlendirmenin yeterli olduğu :numref:`sec_diffusion-samplers` konusudur.

<!--en:30ac03ff-->
## Özet

<!--en:50d58468-->
Gürültü giderici bir U-Net, parametrelerin büyük kısmıyla ve aritmetiğin küçük bir kesriyle küresel bağlamı yakalayan düşük çözünürlüklü darboğaz katmanlarını keskin uzamsal kenarları koruyan tam çözünürlüklü atlama bağlantılarıyla eşleştirir; her artık bloğa zaman ve sınıf gömmeleri enjekte eder. Ağırlıkların üstel hareketli ortalamasından (EMA) örnekleme yapmak son Adam yinelemesini kullanmaya kıyasla Fréchet uzaklığını önemli ölçüde düşürür; öte yandan Fréchet uzaklığının kendisi pozitif bir $O(1/n)$ sonlu örneklem yanlılığı taşır ve her zaman aynı $n$ boyutundaki ayrık gerçek kümeler arasındaki referans tabanına göre okunmalıdır. Son olarak, rastgele etiket seyreltme koşullu ve koşulsuz alanları tek bir ağ içinde eğiterek $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ sınıflandırıcısız kılavuzlamasının üretimi kılavuzlamasını sağlar: hafif ölçekler ($\gamma \approx 1.25$) FD'ye zarar vermeden sınıf uyumunu artırırken, yüksek gürültüdeki eğilmiş skorlar varyansı Gauss evrişimli herhangi bir yoğunluktan daha keskin biçimde daralttığı için daha büyük ölçekler ($\gamma > 1.5$) örnek çeşitliliğini tipiklikle takas eder.

<!--en:2294243a-->
## Alıştırmalar

<!--en:09f1c585-->
1. **Eşdeğer kılavuzlama kuralları.** Ağın iki hızının tam olduğunu, dolayısıyla :numref:`sec_diffusion-gaussian-paths` sözlüğü uyarınca $\nabla \log p_t(\mathbf{x} \mid c)$ ve $\nabla \log p_t(\mathbf{x})$ skorlarının afin fonksiyonları olduklarını ve sınıflandırıcının gürültülü görüntülerin tam $p_t(c \mid \mathbf{x})$ sınıf sonsal olasılığı olduğunu varsayalım.
    1. $\gamma$ ölçeğinde :eqref:`eq_diffusion-classifier-guidance` sınıflandırıcı kılavuzlaması ile aynı $\gamma$ ölçeğinde :eqref:`eq_diffusion-cfg` sınıflandırıcısız kılavuzlamanın aynı kılavuzlamalı hızı ürettiğini gösterin.
    1. Sözlükteki her hedef (gürültü, temiz görüntü, skor, $\mathbf{v}$ ve hız) sabit bir $(\mathbf{x}, t)$ noktasında $\hat{\mathbf{x}}_0$ sonsal ortalamasının $a(\mathbf{x}, t) + b(t)\, \hat{\mathbf{x}}_0$ biçiminde afin bir fonksiyonudur. Kuralı herhangi bir hedefe uygulayıp dönüştürmenin diğer herhangi bir hedefe uygulamakla aynı kılavuzlamalı tahmini verdiğini gösterin. Bu argüman $1 - \gamma$ ve $\gamma$ ağırlıklarının hangi özelliğini kullanır?
    1. Bir ağ $[-1, 1]$ aralığına kırpılmış $\hat{\mathbf{x}}_0$ tahmini yapsaydı kural yine de her hedef için aynı kalır mıydı?
   :exlabel:`ex_image-diffusion-equivalent-guidance`

<!--en:a99b47e4-->
1. [code] **Yönlendirici olarak temiz sınıflandırıcı.** ● Sınıflandırıcı kılavuzlaması gürültülü görüntüler için bir sınıflandırıcı gerektirir; ancak ağın temiz görüntü tahminine uygulanan temiz görüntü sınıflandırıcısıyla da kılavuzlama yapılabilir.
    1. Doğrusal yolun $t \in \{0.25, 0.5, 0.75\}$ anlarında $\mathbf{x}_t$ düzeyine gürültülendirilmiş test görüntüleri üzerinde `cnn` öznitelik ağının doğruluğunu bildirin. Bu doğruluk değerleri metnin neden gürültülü görüntüler üzerinde eğitilmiş bir sınıflandırıcı istediğini nasıl açıklar?
    1. Bunun yerine sınıflandırıcının girdisi olarak koşulsuz tahminin (`cfg(ema, c, 0.0)`) verdiği $\hat{\mathbf{x}}_0(\mathbf{x}_t)$ sonsal ortalamasını kullanın ve koşulsuz skora $\gamma\, \nabla_{\mathbf{x}_t} \log p_{\textrm{cnn}}(c \mid \hat{\mathbf{x}}_0(\mathbf{x}_t))$ terimini ekleyip sözlükle hıza dönüştürün. $\gamma \in \{1, 3, 10\}$ ölçeklerinde 50 Euler adımıyla 1000 görüntü örnekleyin.
    1. Örnekleri `fd_and_agreement` ile puanlayın. Sınıf uyumunu şimdi örnekleyiciyi yönlendiren ağın kendisi ölçer. Başka bir tohumla ikinci bir `d2l.FeatureCNN` eğitin ve örnekleri onunla da puanlayın. Bu karşılaştırma bir sınıflandırıcıyı hem yönlendirmek hem de değerlendirmek için kullanmak hakkında ne söyler?
   :exlabel:`ex_image-diffusion-clean-classifier-guide`

<!--en:5d8c457d-->
1. [code] **Sınırlı bir aralıkta kılavuzlama.** :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` kılavuzlamayı yalnızca belirli bir gürültü düzeyi aralığında uygular ve bunun dışında $\gamma = 1$ kullanır. Gürültü düzeyini $\bar\sigma_t = \sigma_t / \alpha_t$ ile ölçmüş ve ImageNet modellerinden biri için en iyi aralığın $0.28 < \bar\sigma_t \leq 2.9$ olduğunu bulmuşlardır.
    1. Doğrusal yol üzerinde $\bar\sigma_t$ değerinin $0.28$ ve $2.9$ olduğu $t$ zamanlarını bulun.
    1. $\gamma$ ölçeğini yalnızca verilen bir aralıktaki $t$ değerleri için uygulayan bir `cfg` sürümü yazın. $\gamma = 4$ ölçeğinde yüksek gürültü aralığında, orta aralıkta ve düşük gürültü aralığında kılavuzlama için 5000 örneğin FD değerini ve sınıf uyumunu hesaplayın; sonuçları her adımda kılavuzlama ve $\gamma = 1$ durumuyla karşılaştırın.
    1. Sınıf uyumundaki kazancın büyük kısmından hangi aralık, FD artışının büyük kısmından hangi aralık sorumludur? Yanıtınızı bir örneğin sınıfına bağlandığı zamanla (:numref:`sec_diffusion-integration` içindeki Alıştırma :exref:`ex_gaussian-paths-commitment-time`) ve bu bölümdeki tahmin şeridinin üçüncü satırıyla ilişkilendirin. :numref:`sec_mdl-score-matching-diffusion-flow` içindeki Alıştırma :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels` aynı soruyu tek boyutta iki sınıf için sorar.
   :exlabel:`ex_image-diffusion-guidance-interval`

<!--en:b2ffc7b5-->
1. [code] **Atlama bağlantıları.** `up1` ve `up0` aşamalarının yalnızca yukarı örneklenmiş öznitelikleri aldığı, böylece girdi genişliklerinin `2 * ch` ve `ch` değerlerine düştüğü iki atlama bağlantısı olmayan bir `UNet` türevi yazın.
    1. Eğitimden önce atlama bağlantılarının hangi $t$ zamanlarında en çok önem taşıdığını ve hangi zamanlarda neredeyse hiç fark yaratmadığını öngörün.
    1. Her iki ağı da 5000 güncelleme boyunca eğitin. 1000 test görüntüsü için her ağın hızının ima ettiği $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \hat{\mathbf{u}}$ temiz görüntüsünün karesel hatasını $t \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$ anlarında hesaplayın ve her iki eğriyi çizin.
    1. Her iki ağdan alınan 5000 örneğin FD değerini karşılaştırın. (b) şıkkındaki hata eğrisi bu farkı öngörüyor mu?
   :exlabel:`ex_image-diffusion-skip-connections`

<!--en:556a8987-->
1. [code] **Tahmin edilen görüntüyü eşiklemek.** ● Kılavuzlamalı hız, doğrusal yol üzerinde $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \tilde{\mathbf{u}}$ temiz görüntüsünü ima eder. :citet:`saharia2022photorealistic`, büyük kılavuzlama ölçeklerindeki doygun örneklerin kaynağını veri aralığının dışına taşan $\hat{\mathbf{x}}_0$ tahminlerine dayandırır.
    1. $\gamma \in \{1, 4, 16\}$ için her Euler adımında $\hat{\mathbf{x}}_0$ piksellerinin $[-1, 1]$ aralığı dışında kalan oranını kaydedin ve $t$ değişkenine karşı çizin. Tahmin yolun neresinde aralık dışına çıkar ve $\gamma$ bunu nasıl değiştirir?
    1. *Statik eşikleme* adımdan önce $\hat{\mathbf{x}}_0$ tahminini $[-1, 1]$ aralığına kırpar; *dinamik eşikleme* ise her görüntü için $m$ değerini $1$ ile $|\hat{\mathbf{x}}_0|$ değerlerinin yüzde 99 buçukluk (%99.5) diliminden büyük olanına eşitler, $[-m, m]$ aralığına kırpar ve $m$ değerine böler. Hızı eşiklenmiş bir $\hat{\mathbf{x}}_0$ üzerinden oluşturacak biçimde Euler adımını yeniden yazın ve her iki yöntemi de gerçekleştirin.
    1. Bir görüntü kümesinin *doygunluğunu*, kırpma sonrasında $1$ değerine eşit olan piksellerinin oranı olarak tanımlayın. $\gamma \in \{4, 8, 16\}$ ölçeklerinde üç örnekleyicinin doygunluk, FD ve sınıf uyumu değerlerini karşılaştırın.
   :exlabel:`ex_image-diffusion-thresholding`

<!--en:0281106a-->
1. **Gauss sınıfları üzerinde kılavuzlama.** ● Bu bölümdeki doğrusal yol üzerinde gürültülendirilmiş Gauss sınıflarını ele alın: $S^2 > s^2$ olmak üzere $c$ sınıfı $\mathcal{N}(\boldsymbol{\mu}_c, s^2 \mathbf{I})$, tüm görüntüler ise $\mathcal{N}(\mathbf{0}, S^2 \mathbf{I})$ dağılımlı olsun.
    1. Metinde verilen $t = 0$ anındaki eğilmiş Gauss dağılımının ters varyansını ve ortalamasını türetin. Ardından her $t$ anında $\gamma \nabla \log p_t(\mathbf{x} \mid c) + (1 - \gamma) \nabla \log p_t(\mathbf{x})$ kılavuzlamalı skorunun bir Gauss dağılımının skoru olduğunu gösterin, varyansını bulun ve tam olarak $\gamma > S^2/(S^2 - s^2)$ olduğunda $t = 1$ yakınında $t^2$ değerinin altına düştüğünü gösterin.
    1. Tek boyutta $\mu_c = 1$, $s^2 = 0.25$ ve $S^2 = 2$ alındığında kılavuzlamalı hız her $t$ anında $x$ cinsinden afindir. Ortalama ve varyans için ODE'leri yazın, bunları $\gamma \in \{1, 2, 4\}$ için $t = 0.999$ anındaki $\mathcal{N}(0, 1)$ dağılımından $t = 0$ anına tümleştirin ve metnin $\gamma = 4$ uç noktasını (ortalama 1.23, standart sapma 0.02) doğrulayın. Her uç noktayı $t = 0$ anındaki eğilmiş Gauss ile karşılaştırın ve aradaki farkı metindeki sınır yardımıyla açıklayın.
    1. :numref:`sec_gan_conditional` içindeki Alıştırma :exref:`ex_conditional-biggan-s-truncation-trick` kapsamında ele alınan budama hilesinin $\boldsymbol{\mu}_c + s \mathbf{z}$ üreticisine uygulanması ve $T < 1$ sıcaklığında $p(\mathbf{x} \mid c)^{1/T}$ dağılımından örnekleme yapılması da sınıfı daraltır. Bu üç yöntemden hangisi aynı zamanda sınıf ortalamasını da kaydırır ve neden?
   :exlabel:`ex_image-diffusion-gaussian-guidance`

<!--en:9040a6a3-->
[Tartışmalar](https://d2l.discourse.group/t/36822)

<!--en:9e3bef89-->
Görüntü Difüzyon Mimarileri, Değerlendirme ve Kılavuzlama<br>**çok ölçekli U-Net · zaman ve sınıf koşullaması · EMA ağırlıkları · Fréchet uzaklığı ve 1/n tabanı · sınıflandırıcısız kılavuzlama (CFG)**

<!--en:25e570af-->
::: {.slide title="Difüzyonu 2B Düzlemden 784 Boyutlu Görüntülere Ölçekleme"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:22e08607-->
- **1. Çok çözünürlüklü U-Net:** Yüksek gürültüde ($t \to 1$) küresel $28 \times 28$ alıcı alan ve düşük gürültüde ($t \to 0$) tam çözünürlüklü atlama bağlantıları.

<!--en:7427e074-->
- **2. Ağırlık EMA'sı ve etiket seyreltme:** EMA mini yığın SGD gürültüsünü sönümler; rastgele $10\%$ etiket seyreltme koşullu ve koşulsuz alanları tek bir ağda eğitir.

<!--en:1c29789e-->
- **3. Kalibre edilmiş FD ve sınıflandırıcısız kılavuzlama (CFG):** $5{,}000$ örneği $1/n$ gerçek-gerçek tabanına karşı kıyaslayın ve $\gamma$ ölçeğinde $\mathbf{u}_\varnothing$ noktasından $\mathbf{u}_c$ yönüne dışdeğerleme yapın.

<!--en:36c69910-->
::: {.slide title="Zamana ve Sınıfa Koşullu Gürültü Giderici U-Net"}

<!--en:09abd9eb-->
[Çok Çözünürlüklü Omurga]{.kicker}

<!--en:86b2dd18-->
Tam çözünürlükte üst üste dizilmiş $3 \times 3$ evrişimlerin tek bir pikselin alıcı alanını $28$ piksele yayması için bile $14$ katman gerekirdi. **U-Net** (Ronneberger vd., 2015; Ho vd., 2020) kaba küresel bağlamı ince uzamsal atlama bağlantılarıyla birleştirir:

<!--en:bb4570c4-->
- **Kodlayıcı-kod çözücü hiyerarşisi:** Adım aralığı 2 olan iki evrişim kanalları iki katına çıkarırken ($64 \to 128$) çözünürlüğü iki kez yarıya indirir ($28 \times 28 \to 14 \times 14 \to 7 \times 7$); böylece darboğazdaki $3 \times 3$ boyutlu bir çekirdek görüntünün büyük bölümünü görür.

<!--en:38d191d7-->
- **Tam çözünürlüklü atlama bağlantıları:** Kodlayıcı öznitelik haritalarının kod çözücü aşamalarına birleştirilmesi, $7 \times 7$ darboğazının bulanıklaştıracağı keskin kenarları korur.

<!--en:55215043-->
- **Blok başına koşullama (`UNetBlock`):** GroupNorm (8 grup; gürültü düzeyleri arasında yığın karışmasını önler) + SiLU + $3 \times 3$ evrişim; zaman-artı-etiket gömmesinin doğrusal izdüşümünü kanal başına ek girdi olarak ekler.

<!--en:98d1d8d2-->
::: {.slide title="Parametrelerin Bulunduğu Yer ile FLOP Harcanan Yer" layout="tight"}

<!--en:4c8ebbdd-->
[U-Net Sistem Profili]{.kicker}

<!--en:10657333-->
- **Kapasiteyi düşük çözünürlük taşır:** $14 \times 14$ ve $7 \times 7$ aşamaları **$1.20\text{M}$ parametrenin $80\%$ kadarını** tutar (hesaplamanın yalnızca $8\%$ kadarı karşılığında $7 \times 7$ darboğazında $38\%$).

<!--en:0fe553bc-->
- **Aritmetiğe tam çözünürlük hâkimdir:** $28 \times 28$ blokları ağırlıkların $18\%$ kadarını tutar ama **$266\text{M}$ çarp-topla işleminin $57\%$ kadarını** tüketir ($7 \times 7$ düzeyine göre ağırlık başına yaklaşık $15\times$ daha fazla hesaplama).

<!--en:5df76a3a-->
::: {.slide title="Parametrelerin Bulunduğu Yer ile FLOP Harcanan Yer (Kod)" layout="tight"}

<!--en:4c8ebbdd-2-->
[U-Net Sistem Profili]{.kicker}

<!--en:98dd7f3c-->
::: {.slide title="Rastgele Etiket Seyreltme ile Ortak Koşullama"}

<!--en:0c4b2635-->
[Tek Ağ, İki Vektör Alanı]{.kicker}

<!--en:25d3f0c2-->
- **Boş etiket belirteci ($\varnothing = 10$):** $128$ görüntülük her mini yığında sınıf etiketlerinin $10\%$ kadarı rastgele biçimde $11 \times$ `emb_dim` boyutlu etiket gömme tablosunun 11. satırı olan $\varnothing = 10$ ile değiştirilir.

<!--en:f9592cff-->
- **Paylaşılan gösterim:** Tek bir U-Net, sıfır ek parametre maliyetiyle hem sınıfa koşullu $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$ hızını ($90\%$) hem de koşulsuz $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ hızını ($10\%$) öğrenir.

<!--en:6b50668d-->
::: {.slide title="Görüntü Difüzyonunda Eğitim Maliyeti ve Örnekleme Maliyeti"}

<!--en:7d5862c2-->
[Eğitim Dinamiği ve Hesaplama Bütçesi]{.kicker}

<!--en:fe621354-->
$1.2\text{M}$ parametreli U-Net ağı Adam ($\text{lr} = 10^{-3}$, yığın boyutu $128$, EMA yarı ömrü $1{,}000$) ile $15{,}000$ güncelleme boyunca eğitilir:

<!--en:7e73cb0f-->
- **Hız tabanına hızlı yakınsama:** Piksel başına hız ortalama karesel hatası ilk $1{,}000$ adım içinde $\approx 0.50$ değerinden $\approx 0.20$ değerine düşer ve koşullu varyans tabanında düzleşir.

<!--en:24926406-->
- **Örnekleme neden eğitimden daha maliyetli olabilir?** $15{,}000$ güncelleme $1.92\text{M}$ eğitim görüntüsünü işler ($\approx 5.8\text{M}$ ileri geçiş eşdeğeri); buna karşılık bu bölümdeki $5{,}000$ görüntülük değerlendirme kümelerini üretmek **$\approx 20\text{M}$ U-Net değerlendirmesi** gerektirir (eğitim aritmetiğinin $3.5\times$ katı).

<!--en:25db1b55-->
::: {.slide title="50 Adımda Sınıfa Koşullu Giysi Üretimi"}

<!--en:9f10895f-->
[Euler ODE Örnekleri]{.kicker}

<!--en:bf08903e-->
EMA U-Net hız alanını $50$ Euler adımıyla (doğrusal yol üzerinde `ode_sample`) tümleştirmek, sınıfa koşullu $40$ giysi üretir (sütun başına bir sınıf):

<!--en:70b9faee-->
::: {.slide title="Kabadan İnceye Yörünge: Önce Şekil, Sonra Ayrıntı"}

<!--en:8ab5eb2b-->
[Zaman Boyunca İma Edilen Temiz Görüntünün İncelenmesi]{.kicker}

<!--en:365fdf67-->
Hız tahmini, $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbf{x}_t - t\,\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$ temiz görüntü sonsal ortalamasını ima eder; ileri gürültülendirme (satır 1–2) ile 50 adımlı ters yörüngenin (satır 3) karşılaştırması yapının ne zaman oluştuğunu gösterir:

<!--en:cb3268f5-->
- **Saf gürültüde ($t = 1.0$):** Yalnızca *"Ankle boot"* etiketi bilindiğinden, MSE açısından en iyi $\hat{\mathbf{x}}_0$ tahmini bulanık sınıf ortalaması bottur (sınıf ortalamasından $\textrm{RMS} = 0.07$).

<!--en:e64aeea2-->
- **Dış hatlar $t = 0.6$ anına kadar netleşir:** $\mathbf{x}_{0.6}$ durumu $60\%$ Gauss gürültüsü içerdiğinde bile $\hat{\mathbf{x}}_0$ nihai örneğin silüetine şimdiden kilitlenmiştir (tamamlanmış $t = 0$ örneğinden $\textrm{RMS} \le 0.14$).

<!--en:f8ee7c61-->
- **Geç adımlar ($t < 0.4$):** Yüksek frekanslı kenarları, gölgelemeyi ve dokuyu inceltir.

<!--en:5de347cc-->
::: {.slide title="Model Ağırlıklarının Üstel Hareketli Ortalaması (EMA)"}

<!--en:98c991a7-->
[Stokastik Gradyan Yinelemelerini Kararlı Kılma]{.kicker}

<!--en:e5f7e7a0-->
- **Yarı ömür parametrelemesi ($n_{1/2} = 1{,}000$):** $1{,}000$ güncelleme önceki ağırlıklar mevcut yinelemenin yarısı kadar ağırlık taşır ($\beta_{\textrm{EMA}} \approx 0.9993$) ve rastgele mini yığın $(t, \boldsymbol\epsilon)$ titreşimlerini sönümler.

<!--en:18509400-->
- **$n_{1/2}$ değerini bütçeye göre seçmek:** Çok kısa seçmek SGD gürültüsünü korur; çok uzun seçmek eksik öğrenmiş erken ağırlıkları ortalamaya sürükler.

<!--en:31317eb0-->
::: {.slide title="Örnek Dağılımlarının Değerlendirilmesi: Fréchet Uzaklığı"}

<!--en:41fe8f78-->
[Sınıflandırıcı Özniteliklerinde Wasserstein-2 Uzaklığı]{.kicker}

<!--en:2fbbd520-->
Piksel uzayındaki Öklid uzaklığı algısal kaliteyi ölçmekte başarısız olur (bir spor ayakkabıyı 2 piksel kaydırmak devasa bir $L_2$ hatası üretir). **Fréchet uzaklığı (FD)** (Heusel vd., 2017), bir alan sınıflandırıcısının (`FeatureCNN`, yaklaşık $93\%$ test doğruluğu) çıkardığı $128$ boyutlu özniteliklere $\mathcal{N}(\boldsymbol\mu_p, \boldsymbol\Sigma_p)$ ve $\mathcal{N}(\boldsymbol\mu_q, \boldsymbol\Sigma_q)$ Gauss dağılımlarını uydurur:

<!--en:75b2886b-->
::: {.slide title="FD Kalibrasyonu: 1/n Sonlu Örneklem Tabanı" layout="tight"}

<!--en:3d3b2cd3-->
[Ham FD Sayıları Neden Bir Referans Ölçeği Gerektirir?]{.kicker}

<!--en:041cac57-->
- **Ayrık gerçek kümeler neden $> 0$ puan alır?** Örneklem kovaryansları $O(1/\sqrt{n})$ mertebesinde dalgalanır ve $(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2}$ terimi üzerinden yukarı yönlü bir $+O(1/n)$ yanlılığı yaratır.

<!--en:32be8d4e-->
- **İki temel kural:** (1) FD değerlerini asla farklı $n$ örneklem boyutları arasında karşılaştırmayın (gerçek taban $n = 1{,}000$ için $0.87$ değerinden $n = 5{,}000$ için $0.17$ değerine $5\times$ düşer); (2) çoklu tohum gürültü tabanından ($n = 5{,}000$ için $\pm 0.05$) küçük farkları dikkate almayın.

<!--en:e3c3ff6f-->
::: {.slide title="FD Kalibrasyonu: 1/n Sonlu Örneklem Tabanı (Kod)" layout="tight"}

<!--en:3d3b2cd3-2-->
[Ham FD Sayıları Neden Bir Referans Ölçeği Gerektirir?]{.kicker}

<!--en:06e62637-->
::: {.slide title="Eşleştirilmiş Ablasyon: EMA Ağırlıkları ve 1000 Adımlı Zincir"}

<!--en:998be979-->
[Paylaşılan Gürültü Üzerinde EMA ve Adım Sayısının Ölçülmesi]{.kicker}

<!--en:233c1a32-->
$5{,}000$ gürültü tensöründen oluşan paylaşılan üç çekiliş üzerinde: EMA ağırlıkları (`ema`) ve ham son yineleme (`net`) üzerinde 50 Euler adımı ile (`make_pred` üzerinden) 1000 atasal VP adımı:

<!--en:1b1b39f0-->
- **EMA büyük bir $\approx +0.5$ FD kazancı sağlar:** Her çekilişte ham son ağırlıklar $\approx 1.3$–$1.5$ puan alırken EMA $\approx 0.8$ puan alır; üstelik EMA gürültü tohumları arasında yalnızca $\pm 0.02$ değişir.

<!--en:5cb91fc9-->
- **1000 adımlı atasal zincir $\approx 0.15$ FD kazandırır:** 50 Euler adımının **$20\times$ hesaplama maliyetine** karşılık $\approx 0.65$ FD değerine ulaşır (§{sec_diffusion-samplers} içindeki hızlı yüksek mertebeli çözücüleri motive eder).

<!--en:f51c25ee-->
::: {.slide title="Skorlar Üzerinde Bayes Kuralı ve Sınıflandırıcı Kılavuzlaması"}

<!--en:1d6f8365-->
[Üretimi Bir Sınıfa Doğru Yönlendirme]{.kicker}

<!--en:e2747968-->
Örnekleri standart $p_t(\mathbf{x} \mid c)$ koşullu dağılımından daha güçlü bir biçimde $c$ sınıfına doğru nasıl itebiliriz? $t$ gürültü düzeyinde Bayes kuralını $p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\,p_t(c \mid \mathbf{x}) / p(c)$ biçiminde yazıp $\nabla_{\mathbf{x}} \log(\cdot)$ almak $p(c)$ önselini yok eder:

<!--en:1a255709-->
- **Sınıflandırıcı kılavuzlaması (Dhariwal ve Nichol, 2021):** Gürültüye duyarlı dışsal bir $p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$ sınıflandırıcısının log-olabilirlik gradyanını bir $\gamma \ge 0$ **kılavuzlama ölçeği** ile güçlendirir:
  $$\tilde{\mathbf{s}}(\mathbf{x}, t, c) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \gamma\,\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$$

<!--en:63c46422-->
- **Dışsal sınıflandırıcı kılavuzlamasının sakıncası:** Tüm $t \in [0, 1]$ değerleri boyunca ayrı bir gürültüye koşullu $p_{\boldsymbol\phi}(c \mid \mathbf{x}_t, t)$ sınıflandırıcısı eğitmeyi gerektirir ve $\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}$ yönünde tırmanmak çekişmeli sınıflandırıcı yönlerini istismar edebilir.

<!--en:4d6090d8-->
::: {.slide title="Sınıflandırıcısız Kılavuzlama (CFG): Örtük Sınıflandırıcı"}

<!--en:bc98af52-->
[Dışsal Sınıflandırıcıyı Ortadan Kaldırma]{.kicker}

<!--en:d5b0bfed-->
- **Örtük Bayes sınıflandırıcı gradyanı (Ho ve Salimans, 2022):** Bayes kuralını ters çevirerek $\nabla_{\mathbf{x}}\log p_t(c \mid \mathbf{x}) = \mathbf{s}_c(\mathbf{x}, t) - \mathbf{s}_\varnothing(\mathbf{x}, t)$ bağıntısını kurar.

<!--en:e3a4437b-->
- **Evrensel sözlük değişmezliği:** $(1 - \gamma) + \gamma = 1$ olduğundan, bire bir aynı doğrusal dışdeğerleme $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$, $\hat{\mathbf{v}}$, skor ve hız tahminlerinin tümüne özdeş biçimde uygulanır.

<!--en:4726b46f-->
::: {.slide title="CFG Geometrisi ve Yığınlanmış Gerçekleştirimi"}

<!--en:ae0c2513-->
[Koşullu Ortalamanın Ötesine Dışdeğerleme]{.kicker}

<!--en:0cb15296-->
$\gamma > 1$ için $\hat{\mathbf{x}}_0^\gamma = \hat{\mathbf{x}}_0^\varnothing + \gamma(\hat{\mathbf{x}}_0^c - \hat{\mathbf{x}}_0^\varnothing)$ sınıf sonsal ortalamasının ötesine dışdeğerleme yapar:

<!--en:bf8f983a-->
- **Adım başına iki kat yığın:** $\gamma \neq 1$ için `cfg`, $[\mathbf{x}, \mathbf{x}]$ girdilerini $[c, \varnothing]$ etiketleriyle birleştirerek adım başına hesaplamayı iki katına çıkarır ($50$ Euler adımı için $100$ U-Net geçişi).

<!--en:175d3d29-->
::: {.slide title="Kılavuzlama Ödünleşimi: Çeşitlilik ve Tipiklik"}

<!--en:960e6173-->
[Paylaşılan Gürültüyle Her γ Kılavuzlama Ölçeği İçin 5000 Örnek]{.kicker}

<!--en:31495441-->
Kılavuzlama dağılım kapsamını (FD) sınıfa bağlılıkla takas eder:

<!--en:d678f042-->
- **$\gamma = 0$:** Şans düzeyinde sınıf uyumu (%10), $2.7$ civarında FD.

<!--en:1f1e380d-->
- **$\gamma \approx 1$:** En düşük FD (yaklaşık $0.8$); gerçek test görüntülerindeki $93\%$ öznitelik ağı doğruluğuna yakın biçimde $90\%$ civarında sınıf uyumu.

<!--en:96589553-->
- **$\gamma \ge 3$:** $99\%$ üzerinde uyum, ancak örnekler sınıf prototiplerine çöktükçe FD $4$–$6$ aralığına yükselir.

<!--en:084d5e4a-->
::: {.slide title="Koşulsuz (γ = 0) ve Kılavuzlamalı (γ = 4) Üretimin Görselleştirilmesi" layout="tight"}

<!--en:41a539e2-->
[Kurallı Prototipler ve Belirsiz Örnekler]{.kicker}

<!--en:96ef21b9-->
$\gamma = 0$ (sol) ve $\gamma = 4$ (sağ) ölçeklerindeki aynı $40$ başlangıç gürültüsü, daha kötü FD puanına karşın insanların neden sıklıkla yüksek $\gamma$ tercih ettiğini gösterir:

<!--en:b5cc4ca2-->
::: {.slide title="Koşulsuz (γ = 0) FD Bozulmasının Tanısı" layout="code"}

<!--en:f267ca21-->
[Sınıf Çarpıklığı ve Sınıf İçi Örnek Kalitesi]{.kicker}

<!--en:6ba71050-->
Koşulsuz FD ($\gamma = 0$, $\mathrm{FD} \approx 2.75$) neden koşullu FD değerinin ($\gamma = 1$, $\mathrm{FD} \approx 0.82$) üç katından fazladır? Çarpık sınıf oranlarının bu farkı açıklayıp açıklamadığı sınanır:

<!--en:c773f584-->
- **Sınıf çarpıklığı farkın altıda birinden azını açıklar:** $\gamma = 0$ kazakları aşırı üretip ($13\%$–$14\%$) sandaletleri eksik üretse de ($6\%$–$7\%$), $5{,}000$ gerçek görüntüyü bu çarpık histograma göre yeniden örneklemek gerçek FD değerini yalnızca $0.2$–$0.3$ artırır ($0.19$ düzeyinden $0.4$–$0.5$ aralığına).

<!--en:4d2c2f69-->
- **Gerçek neden (farkın altıda beşinden fazlası):** Sınıf ipucu olmaksızın mini yığınların yalnızca $10\%$ kadarında eğitilen $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ daha belirsiz ve iç içe geçmiş giysiler üretir; üstelik hataları her kılavuzlamalı adıma $(1 - \gamma)$ ağırlığıyla girer.

<!--en:e7b6226a-->
::: {.slide title="Kuram: Kılavuzlamalı ODE Yörüngeleri Neden Eğilmiş Dağılımı Aşar?"}

<!--en:5394b5a0-->
[Gauss Sınıfları Üzerinde Tam Analiz]{.kicker}

<!--en:18771401-->
- **Statik eğilme ile dinamik ODE aşımı ($\mu_c = 1, s = 0.5, S^2 = 2, \gamma = 4$):**
  - Statik $t = 0$ eğilmiş yoğunluğu $\tilde{p}_0 \propto p_0^{1-\gamma}p_0(\cdot \mid c)^\gamma$ genişliği $2\times$ daraltır ($0.50 \to 0.26$) ve ortalamayı $1.10$ değerine kaydırır.
  - Kılavuzlamalı ODE'yi $t = 1 \to 0$ boyunca tümleştirmek genişliği **yaklaşık $23\times$ daraltarak $0.02$ değerine** indirir ve ortalamayı $1.23$ değerine kaydırır.

<!--en:14115144-->
::: {.slide title="Yüksek Gürültü Kılavuzlaması Neden Eğrilik Sınırını Bozar?"}

<!--en:b9009d37-->
[Yol Tutarsızlığı ve Güncel Çözümler]{.kicker}

<!--en:7561e99f-->
- **Gauss evrişimi eğrilik tavanı:** Geçerli her $p_t = p_0 * \mathcal{N}(\mathbf{0}, \sigma_t^2\mathbf{I})$ marjinal yoğunluğu $-\nabla^2\log p_t(\mathbf{x}) \preceq (1/\sigma_t^2)\mathbf{I}$ sınırına uyar.

<!--en:6dc208c6-->
- **Yüksek gürültüde ihlal:** $\gamma > S^2/(S^2 - s^2) = 8/7$ olduğunda kılavuzlamalı $1/v_t$ kesinliği $t = 1$ yakınında $1/t^2$ değerini aşar ($\gamma = 4$ için tüm $t \in (0.24, 1]$ boyunca sınırı ihlal eder).

<!--en:3920e360-->
- **Güncel çözümler:** $\gamma > 1$ ölçeğini yalnızca orta bir **kılavuzlama aralığında** uygulayın (Kynkäänniemi vd., 2024) ya da daha zayıf bir koşullu modele karşı **özyönlendirme** kullanın (Karras vd., 2024).

<!--en:7ce32aa6-->
::: {.slide title="Kavram Kontrolü: Alıcı Alanlar, FD Tabanları ve CFG"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:31f6717f-->
U-Net tasarımı, Fréchet uzaklığı kalibrasyonu ve sınıflandırıcısız kılavuzlama bilginizi sınayın:

<!--en:4574e17f-->
1. **U-Net aşağı örneklemesi ve alıcı alan:** Her $3 \times 3$ evrişim bir pikselin alıcı alanını $2$ piksel genişletir ($k$ katman sonra $1 + 2k$). Tam çözünürlükte ve $7 \times 7$ darboğazında $28$ pikseli kaplamak için kaç $k$ katmanı gerekir?

<!--en:f1e25516-->
2. **Farklı örneklem boyutlarında FD karşılaştırması:** Model A, $n = 1{,}000$ görüntü üzerinde $\mathrm{FD} = 0.85$; Model B ise (aynı `FeatureCNN` ile) $n = 5{,}000$ görüntü üzerinde $\mathrm{FD} = 0.80$ elde ediyor. Hangi model gerçek dağılıma daha yakındır?

<!--en:f5d5ea52-->
3. **Gauss kılavuzlama hesabı:** $\gamma = 2$ kılavuzlama ölçeğinde $\mathcal{N}(0, 2)$ içindeki $\mathcal{N}(1, 0.5^2)$ sınıfı için statik eğilmiş $v$ varyansı, $\sqrt{v}$ standart sapması ve ortalama nedir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:164913dd-->
1. $28 \times 28$ çözünürlükte $1 + 2k \ge 28 \implies \mathbf{k = 14}$ katman. Her konumun $4 \times 4$ boyutlu bir yamayı kapladığı $7 \times 7$ darboğazında ise $1 + 2k \ge 7 \implies \mathbf{k = 3}$ katman.

<!--en:86297328-->
2. **Model A çok daha iyidir:** $n = 1{,}000$ boyutunda gerçek-gerçek referans tabanı $\approx 0.87$ olduğundan Model A ($0.85$) gerçek veriden ayırt edilemez. $n = 5{,}000$ boyutunda gerçek taban $\approx 0.17$ olduğundan Model B ($0.80$) tabanın yaklaşık $5\times$ üzerindedir.

<!--en:5ca8b4f9-->
3. $1/v = \gamma/s^2 - (\gamma - 1)/S^2 = 2/0.25 - 1/2 = 7.5 \implies v = 2/15 \approx 0.133$ (**genişlik $\sqrt{v} \approx \mathbf{0.37} < 0.5$**) ve **$\text{mean} = \gamma v / s^2 = 2(2/15)/0.25 \approx \mathbf{1.07} > 1$**.

<!--en:3da1e225-->
::: {.slide title="Özet: Görüntü Difüzyonu, Değerlendirme ve Kılavuzlama"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:70902993-->
| Bileşen | Mekanizma / formül | Fashion-MNIST üzerindeki nicel bulgu | İyi uygulama ilkesi |

<!--en:335f1564-->
| **Gürültü giderici U-Net** | $28 \to 14 \to 7$ kodlayıcı-kod çözücü + atlamalar | Düşük çözünürlükte $80\%$ parametre; $28 \times 28$ düzeyinde $57\%$ MAC | Kanal kapasitesini düşük çözünürlüğe koyun; GroupNorm kullanın |

<!--en:01ea7032-->
| **Ağırlık EMA'sı** | $\bar{\boldsymbol\theta} \leftarrow \bar{\boldsymbol\theta} + (1 - 2^{-1/n_{1/2}})(\boldsymbol\theta - \bar{\boldsymbol\theta})$ | Son yinelemeye kıyasla FD değerini **$0.4$–$0.6$** düşürür | Her zaman EMA ağırlıklarından örnekleyin ($n_{1/2} \approx 10^3$–$10^4$) |

<!--en:b4ea6e86-->
| **Fréchet uzaklığı (FD)** | $\|\boldsymbol\mu_p - \boldsymbol\mu_q\|^2 + \operatorname{tr}(\boldsymbol\Sigma_p + \boldsymbol\Sigma_q - 2(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2})$ | Gerçek taban $0.87$ ($1\text{k}$) değerinden $0.17$ ($5\text{k}$) değerine $5\times$ düşer | Her zaman $n$ örneklem boyutunu ve gerçek-gerçek tabanını bildirin |

<!--en:6cf6f186-->
| **Etiket seyreltme** | $p_{\textrm{drop}} = 0.1$ ile $c \leftarrow \varnothing$ etiket değişimi | $\mathbf{u}_c$ ($90\%$) ve $\mathbf{u}_\varnothing$ ($10\%$) alanlarını ortaklaşa eğitir | Koşulsuz dayanak çizgisi için $p_{\textrm{drop}} \in [0.1, 0.2]$ yeterlidir |

<!--en:917d3a02-->
| **Sınıflandırıcısız kılavuzlama** | $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ | $\gamma = 1.25$ sabit FD ile sınıf uyumunu $89\% \to 94\%$ yapar | Dağılım FD'si için hafif $\gamma \approx 1.25$; tipiklik için $\gamma > 2$ |
