<!--en:1cfabb9f-->
# Giriş

<!--en:e76b887f-->
Yakın zamana kadar sıradan bir gün boyunca etkileşime girdiğiniz neredeyse her bilgisayar programı, nasıl davranması gerektiğini belirten katı bir kurallar dizisi olarak kodlanıyordu. Çevrim içi bir mağazayı çalıştırmak üzere bir uygulama yazmak istediğimizi düşünelim. Bir beyaz tahtanın etrafında birkaç saat kafa yorduktan sonra çalışan bir tasarımın ana hatlarında uzlaşabiliriz: kullanıcılar mağazayla bir tarayıcı veya mobil uygulama üzerinden etkileşime girer; bir veritabanı stokları, müşteri sepetlerini ve geçmiş siparişleri izler; sistemin kalbinde ise *iş mantığı*, öngörülen her olayı karşılık gelen eyleme eşleyen kuralları tek tek sıralar. Bir müşteri sepetine ürün eklemek için tıkladığında program, o kullanıcının kimliğini ürünün kimliğine bağlayan bir satır ekler. Uç durumları adım adım gözden geçirir (biri boş sepetle ödeme yapmaya çalışırsa ne olur?), test aşamasında birkaç hatayı düzeltir ve sistemi daha tek bir gerçek müşteri bile görmeden *önce* devreye alırız. Zamanın $100\%$ kadarında çalışan açık kurallar tasarlayabildiğinizde makine öğrenmesi için endişelenmenize gerek yoktur.

<!--en:55cc3f8d-->
Makine öğrenmesi topluluğu açısından ne mutlu ki otomatikleştirmeyi çok isteyeceğimiz pek çok görev insan zekâsına bu kadar kolay boyun eğmez. Aşağıdaki problemlerden herhangi birini çözmek üzere tanıdığınız en zeki programcılarla o beyaz tahtanın başına geri döndüğünüzü hayal edin:

<!--en:3ec5ac63-->
* Coğrafi bilgiler, uydu görüntüleri ve geçmiş gözlemlerden oluşan kayan bir pencere verildiğinde yarının hava durumunu tahmin eden bir program yazın.

<!--en:5996621b-->
* Serbest biçimli metin olarak verilen bir soruyu alıp doğru biçimde yanıtlayan, yanıt bir hesaplama gerektirdiğinde kod yazıp çalıştıran bir program yazın.

<!--en:9f64000b-->
* Bir sokak sahnesindeki her insanı ve aracı belirleyip her birinin etrafından dış hat çizen bir program yazın.

<!--en:733eb713-->
* Bir kullanıcının kendi başına asla karşılaşmayacağı milyonlarca aday arasından seveceği kitapları veya müzikleri öneren bir program yazın.

<!--en:6f5db7ca-->
* Yalnızca amino asit dizisinden yola çıkarak bir proteinin katlanacağı üç boyutlu yapıyı tahmin eden bir program yazın.

<!--en:f002efdf-->
Bu görevlerin her biri için en seçkin programcılar bile sıfırdan açık kurallar yazmakta zorlanır. Kimi zaman altta yatan örüntü zamanla kayar, bu yüzden başarılı herhangi bir sistemin sürekli uyum sağlaması gerekir. Çoğu zaman ise ister ham piksellerle nesne sınırları arasında ister amino asit dizileriyle katlanmış geometriler arasında olsun, girdiler ile çıktılar arasındaki ilişki kendi gözlerimiz ve kulaklarımız görevi zahmetsizce çözdüğünde bile kurallarını bilinçli olarak ifade edemediğimiz milyonlarca ince etkileşime dayanır.

<!--en:6691fdac-->
*Makine öğrenmesi*, genellikle gözlemsel veriler veya bir ortamla etkileşim biçimindeki deneyim yoluyla bir görevde kendisini geliştiren algoritmaların incelenmesidir. Kural tabanlı bir mağaza, bir geliştirici kodu yeniden yazana kadar milyonuncu müşterisinde de birinci müşterisindekiyle birebir aynı davranırken, bir makine öğrenmesi sistemi davranışını veriden arıtarak iyileştirir. Bu kitap; dil, görme, konuşma, bilim ve karar alma alanlarındaki modern ilerlemelere yön veren çok katmanlı öğrenme yöntemleri ailesi olan *derin öğrenmenin* temellerini ve uygulamasını öğretir.

<!--en:c49056db-->
## Motive Edici Bir Örnek

<!--en:b6eafc55-->
Bir arabaya bindiğinizi, *"Hey Siri"* diye seslendiğinizi ve en yakın kahve dükkânına yol tarifi istediğinizi varsayın. Bir iki saniye içinde telefon uyanır, isteğinizi yazıya döker, bir rota seçer ve varış sürenizi kestirir. Bu kısacık alışveriş bile şimdiden birkaç makine öğrenmesi modelini devreye sokar.

<!--en:212742dd-->
Yalnızca ilk adımı düşünün: *"Alexa"*, *"OK Google"* veya *"Hey Siri"* gibi bir *uyandırma sözcüğüne* yanıt vermek (:numref:`fig_wake_word`). İlk ilkelerden yola çıkarak bir uyandırma sözcüğü tanıyıcısı yazmak üzere yalnızca bir bilgisayar ve bir kod düzenleyiciyle sessiz bir odaya oturduğunuzu hayal edin. Bir telefon mikrofonu saniyede yaklaşık $16{,}000$ sayı (veya yoğun disk ses kaydında $44{,}100$) kaydeder ve bunların her biri bir andaki hava basıncı genliğini ölçer. Hangi açık kural, $16{,}000$ ham sayıdan oluşan bir saniyelik bir diziyi farklı sesler, aksanlar, odalar ve arka plan trafiği boyunca güvenilir biçimde $\{\textrm{yes}, \textrm{no}\}$ kümesine eşleyebilir? Takılıp kaldıysanız endişelenmeyin. Kimse bu kuralı elle nasıl yazacağını bilmiyor.

<!--en:67d44c1b-->
![Sesli bir isteğin arkasındaki iki model. Telefondaki küçük bir uyandırma sözcüğü modeli sürekli dinler ve evet ya da hayır yanıtını verir. Tetiklendiğinde veri merkezindeki büyük bir asistan modeli isteğin kendisini işler. Her ikisi de aynı tarifle eğitilir.](../img/wake-word.svg)

<!--en:75046faf-->
İşin püf noktası şudur. Ses dalgalarını sözcüklere eşleyen kuralı açıkça yazamasak da örnekleri kendimiz zahmetsizce etiketleyebiliriz. Bu sayede her bir kesitin uyandırma sözcüğünü içerip içermediğini belirten etiketlerle eşleştirilmiş binlerce ses kesitinden oluşan bir *veri kümesi* toplayabiliriz. Bir tanıyıcıyı sabit kurallarla kodlamak yerine, girdi–çıktı davranışı çevirebileceğimiz düğmeler gibi çalışan ayarlanabilir sayısal *parametrelerin* yönettiği esnek bir program yazarız. Parametreler sabitlendiğinde bu programa *model*, düğmeleri çevirerek ulaşılabilen tüm eşlemeler kümesine *model ailesi* ve veriyi kullanarak düğmeleri ayarlayan üst programa ise *öğrenme algoritması* adını veririz.

<!--en:8a6ee67e-->
İyi seçildiğinde aynı model ailesi, düğmelerinin bir ayarında *"Alexa"* sözcüğünü, başka bir ayarında ise *"Apricot"* sözcüğünü tanıyabilir. Rastgele düğme ayarlarıyla elbette ikisini de tanıyamaz. *Eğitim*, verinin düğmeleri yararlı değerlere doğru yönlendirdiği yinelemeli döngüdür (:numref:`fig_ml_loop`):

<!--en:00ab0fb7-->
1. Modelin hiçbir şey bilmeden başlaması için parametrelerini rastgele ilkleyin.

<!--en:af8386a3-->
1. Veri kümesinden örnekler çekin ($\{\textrm{yes}, \textrm{no}\}$ etiketleriyle eşleştirilmiş ses kesitleri).

<!--en:3d939e9d-->
1. Modelin tahminlerinin bu örneklerdeki etiketlerle daha iyi eşleşmesi için parametreleri küçük bir miktar ayarlayın.

<!--en:89b61ac8-->
1. Başarım iyileşmeyi bırakana kadar 2. ve 3. adımları tekrarlayın.

<!--en:3d381678-->
![Tipik bir eğitim süreci.](../img/ml-loop.svg)

<!--en:cb8cdf62-->
Bu paradigmayı *veriyle programlama* olarak düşünebilirsiniz. Çarpıcı biçimde :numref:`fig_wake_word` içine geri dönüp baktığımızda, birebir aynı tarif sesli isteğinizin her iki ucuna da güç verir: telefonda miliwatt düzeyinde güçle sürekli çalışan minik uyandırma sözcüğü algılayıcısı (yaklaşık yüz bin parametreli) ve açık uçlu soruları yanıtlayabilen, dilleri çevirebilen ya da yazılımlardaki hataları ayıklayabilen bir veri merkezindeki sohbet asistanı (yüz milyarlarca parametreli).

<!--en:a48d4684-->
## Temel Bileşenler

<!--en:d1d8ad46-->
Uyandırma sözcüğü algılamada olduğu gibi girdilerden bilinen etiketleri tahmin etmeye *gözetimli öğrenme* denir. Gözetimli öğrenmede ve bu kitaptaki diğer tüm paradigmalarda dört temel bileşen yinelenir:

<!--en:d284bd84-->
1. Kendisinden öğrenilecek **veri**.

<!--en:afe3a480-->
1. Girdilerin çıktılara nasıl dönüştürüldüğünü belirten bir **model**.

<!--en:51479f24-->
1. Modelin ne kadar iyi başarım gösterdiğini nicelleştiren bir **amaç fonksiyonu**.

<!--en:12867292-->
1. Amacı iyileştirmek üzere modelin parametrelerini ayarlayan bir **optimizasyon algoritması**.

<!--en:3e600d96-->
### Veri

<!--en:3140127f-->
Bir veri kümesi, *örneklerden* (*veri noktaları* veya *gözlemler* olarak da adlandırılır) oluşan bir derlemdir. Her örnek *öznitelikler* (veya *girdiler* / *ortak değişkenler*) adı verilen sayısal nitelikler ve gözetimli problemlerde *etiket* adı verilen belirlenmiş bir hedef taşır.

<!--en:29b09686-->
Kimi zaman her örnek aynı sayıda özniteliğe sahip olur ve uzunluğu girdinin *boyutluluğu* olan sabit uzunluklu bir vektör oluşturur. $200 \times 200$ boyutlarında renkli bir fotoğraf kırmızı, yeşil ve mavi kanallar boyunca $200 \times 200 \times 3 = 120{,}000$ parlaklık değeri tutar; bir hastane hastasının yatış kaydı 30 günlük sağkalımı tahmin etmek üzere yaşamsal bulgulardan, laboratuvar ölçümlerinden ve tanılardan oluşan sabit bir vektör toplayabilir. Sabit uzunluklu vektörler kullanışlıdır, ancak dünyanın büyük kısmı sabit bir kutuya düzgünce sığmayı reddeder. Web üzerindeki fotoğraflar her çözünürlükte ve en-boy oranında gelir, müşteri yorumları ise iki sözcükten (*"berbat!"*) birkaç sayfaya kadar uzanır. Uygulamada metni ayrık *belirteçlere* (sözcüklere veya alt sözcük parçalarına) böler ve her belgeyi değişken uzunluklu bir belirteç kimlikleri dizisi olarak temsil ederiz. Derin öğrenmenin ayırt edici güçlerinden biri, modern mimarilerin değişken uzunluklu görüntüleri, sesleri ve metinleri doğrudan ne kadar doğal biçimde işleyebildiğidir.

<!--en:499e4aaa-->
Verinin hem miktarı hem de kalitesi önemlidir. İfade gücü yüksek derin ağlar ölçekle gelişir: modern dil modelleri katı basitleştirici varsayımların yerini öğrenilmiş zengin yapıya bırakabildiği on trilyon ($10^{13}$) belirteç mertebesindeki derlemler üzerinde eğitilir. Ne var ki hacim, bozuk veya temsil edici olmayan veriyi hiçbir zaman kurtaramaz (*çöp girerse çöp çıkar*). Yalnızca açık ten üzerinde eğitilen bir cilt lezyonu sınıflandırıcısı koyu tende tehlikeli biçimde başarısız olur ve yanlı geçmiş işe alım kararları üzerinde eğitilen bir özgeçmiş tarayıcısı hiçbir mühendis bunu amaçlamasa bile geçmiş önyargıları farkında olmadan otomatikleştirir. Bir veri kümesinin neyi kapsadığını ve kimi dışarıda bıraktığını sormak, sonradan akla gelen bir ayrıntı değil sistem mühendisliğinin bir parçasıdır.

<!--en:768d2c33-->
### Modeller

<!--en:e6dd3c3e-->
Bir *model*, bir türdeki girdileri başka bir türdeki tahminlere dönüştüren parametrelendirilmiş hesaplamalı eşlemedir. Derin öğrenme modelleri aşağıdan yukarıya çok sayıda parametrelendirilmiş doğrusal ve doğrusal olmayan dönüşüm katmanını zincirleyerek *derin* öğrenmeye adını verir ve bir doğruyu belirten iki sayıdan öncü bir dil modelindeki yüz milyarlarca *ağırlığa* kadar uzanan ölçeklerde yer alır.

<!--en:b87496fa-->
### Amaç Fonksiyonları

<!--en:98becc78-->
"Deneyimle iyileşme" hakkında matematiksel olarak konuşabilmek için *amaç fonksiyonu* (veya geleneksel olarak daha küçük değerler daha iyi olduğu için *kayıp fonksiyonu*) adı verilen skaler bir hata ölçüsüne ihtiyaç duyarız. Sürekli sayısal hedefler için temel kayıp, tahmin ile gerçek değer arasındaki farkın karesi olan *karesel hatadır*. Sınıflandırmada ise nihai ilgimiz çoğu zaman hata oranıdır (yanlış sınıflandırılan örneklerin oranı); ancak bu oran parametreler değiştikçe süreksiz biçimde değişir ve dolayısıyla izlenecek pürüzsüz bir eğim sağlamaz. Bunun yerine pürüzsüz bir *vekil* kaybı, en yaygın olarak da model gerçek sınıfa düşük olasılık atadığı her durumda onu cezalandıran *çapraz entropiyi* en aza indiririz (:numref:`chap_mdl-information-theory`).

<!--en:c7585c80-->
Kritik olarak, düğmeleri ayarlamak için kullanılan örnekler üzerinde kaybı sıfıra indirmek yeni girdilerde doğruluğu garanti etmez. Bizim önemsediğimiz şey daha önce görülmemiş örneklere *genelleme* yapabilmektir. Tıpkı geçen yılın deneme sınavını ezberleyen bir öğrencinin taze sorular içeren dönem sonu sınavında yine de çuvallayabilmesi gibi, yüksek kapasiteli bir model de eğitim örneklerinin rastlantısal tuhaflıklarını ezberleyebilir; bu başarısızlığa *aşırı öğrenme* denir. Bu nedenle veriyi parametreleri uydurmak için kullanılan bir *eğitim kümesi* ile yalnızca öğrenilen modelin ne kadar iyi genelleme yaptığını ölçmek için kullanılan ayrılmış bir *test kümesine* (ve uygulamada model seçimi için bir *doğrulama kümesine*) böleriz.

<!--en:3167aa86-->
### Optimizasyon Algoritmaları

<!--en:12a2d45d-->
Veri, bir model ailesi ve bir kayıp fonksiyonu verildiğinde iyi parametre değerlerini arayacak bir algoritmaya ihtiyaç duyarız. Bu kitaptaki neredeyse her model *gradyan inişi* türevleriyle eğitilir: her adımda her bir parametreye uygulanacak minik bir dürtmenin kaybı nasıl değiştireceğini hesaplar ve yokuş aşağı yönde adım atarız. Bu hesabı adım başına milyonlarca veya trilyonlarca eğitim örneği üzerinden ortalamak aşırı yavaş olacağından, her güncellemede rastgele örneklenen küçük bir *mini yığın* üzerinde kestiririz. Bu algoritma, modern uyarlamalı akrabalarıyla (:numref:`chap_optimization`) karşılaşacağımız her derin ağı eğiten *stokastik gradyan inişidir* (SGD). Eğitim tamamlanıp ağırlıklar dondurulduktan sonra modeli yeni girdiler üzerinde ileri yönde çalıştırmaya *çıkarım* denir.

<!--en:0670d7f4-->
## Makine Öğrenmesi Problemlerinin Türleri

<!--en:9ea154fa-->
Bu dört bileşen elimizdeyken kitap boyunca karşılaşacağınız başlıca problem formülasyonlarını gözden geçirelim.

<!--en:5866c371-->
### Gözetimli Öğrenme

<!--en:aa1746c8-->
Gözetimli öğrenmede öznitelik–etiket çiftlerinden oluşan bir veri kümesi, bir öğrenme algoritmasına yeni girdileri tahmin edilen etiketlere eşleyen (:numref:`fig_supervised_learning`) ya da olasılıksal açıdan öznitelikler verildiğinde etiketin koşullu dağılımını kestiren bir model üretmeyi öğretir. BT taramalarında tümör tanılamadan gelecek saatin elektrik talebini öngörmeye kadar şaşırtıcı genişlikte bir uygulamalı karar yelpazesi bu kalıba uyar.

<!--en:3ff881f1-->
![Gözetimli öğrenme.](../img/supervised-learning.svg)

<!--en:03dbe744-->
#### Regresyon

<!--en:be771d9b-->
Hedef *ne kadar?* veya *kaç tane?* sorularını yanıtlayan sürekli bir sayı olduğunda görev *regresyondur*. Bir evin satış fiyatını `[square footage, bedrooms, bathrooms, walk-minutes to downtown]` vektöründen kestirmeyi düşünün: örneğin Manhattan'da `[600, 1, 1, 60]` iken Pittsburgh'da `[3000, 4, 3, 10]`. Hastanede kalış süresini, ameliyat süresini veya altı saatlik yağış miktarını tahmin etmek de aynı şablonu izler. Ölçülmeyen etkenler her zaman değişkenlik kattığı için tahminler hedefleri nadiren tam on ikiden vurur; karesel hatayı en aza indirmek, göreceğimiz üzere bu artıkları Gauss gürültüsü olarak modellemeye karşılık gelir.

<!--en:d01a300d-->
#### Sınıflandırma

<!--en:09a4e4fd-->
Hedef ayrık bir kategoriler kümesinden seçim yaparak *hangisi?* sorusunu yanıtladığında görev *sınıflandırmadır*: iki sınıf için *ikili* (`{cat, dog}` veya `{benign, malignant}`) ve daha fazlası için *çok sınıflı* (`{0, ..., 9}` rakamları gibi). Kırılgan bir kesin etiket üretmek yerine sınıflandırıcılar, sınıflar üzerinde çapraz entropiyle pürüzsüzce eğitilebilen kalibre edilmiş güveni ($90\%$ kedi, $10\%$ köpek) ifade eden bir olasılık dağılımı çıktısı verir.

<!--en:6064a337-->
Bununla birlikte olasılıklar henüz karar değildir; çünkü farklı hatalar çok farklı maliyetler taşır. Bahçenizde bir mantar gördüğünüzü (:numref:`fig_death_cap`) ve bir fotoğraf sınıflandırıcısının bunun ölümcül bir köygöçüren mantarı olma olasılığını $0.2$ olarak kestirdiğini ($80\%$ olasılıkla güvenli) varsayın.

<!--en:5d69aee3-->
![Köygöçüren mantarı: sakın yemeyin!](../img/death-cap.jpg)

<!--en:9eaef2d4-->
En olası sınıfı seçmek *"onu ye"* der ve bunu dinlemek büyük bir akılsızlık olur. Lezzetli bir akşam yemeği $20\%$ olasılıklı bir karaciğer yetmezliği riskine değmez: yemenin beklenen kaybı ($0.2 \times \infty + 0.8 \times 0 = \infty$), iyi bir mantarı çöpe atmanın küçük pişmanlığını ($0.8$) katbekat aşar. Akılcı kararlar, tahmin edilen olasılıkları bakışımsız eylem maliyetleriyle ağırlıklandırır. Burada bu ihtiyat hayatınızı kurtarır, çünkü :numref:`fig_death_cap` gerçekten de bir köygöçüren mantarıdır.

<!--en:3987a4fa-->
Çok sınıflı sınıflandırma devasa etiket kümelerine de ölçeklenir. Özünde modern bir *dil modeli*, yaklaşık $100{,}000$ belirteçlik bir sözcük dağarcığı üzerinde tek bir soruyu tekrar tekrar yanıtlayan çok sınıflı bir sınıflandırıcıdır: *şimdiye kadarki metin verildiğinde sırada hangi belirteç gelir?* (:numref:`fig_next_token`). Bu dağılımdan bir belirteç örneklemek, onu isteme eklemek ve işlemi tekrarlamak her seferinde bir belirteç olmak üzere tutarlı düzyazılar, denklemler veya kodlar üretir.

<!--en:5d3e8610-->
![Sınıflandırma olarak sonraki belirteç tahmini. Şimdiye kadarki metin verildiğinde model, sözcük dağarcığındaki her belirtece bir olasılık atar. Yaklaşık 100 000 sınıf arasından en olası beşi gösterilmiştir.](../img/intro-next-token.svg)

<!--en:04d35b6f-->
#### Algılama, Bölütleme ve Etiketleme

<!--en:453454ed-->
Tek etiketli sınıflandırma tek bir kategorinin tüm girdiyi betimlediğini varsayar. Kusursuza yakın bir kedi-köpek sınıflandırıcısı bile eşeğin sırtındaki köpeğin üstünde duran kedinin tepesine tünemiş bir horozu gösteren *Bremen Mızıkacıları* çizimi (:numref:`fig_stackedanimals`) verildiğinde zorlanır.

<!--en:a502972b-->
![Bir eşek, bir köpek, bir kedi ve bir horoz.](../img/stackedanimals.png)

<!--en:330dde0a-->
Karmaşık bir sahnede gerçekte nasıl bir çıktı isteriz? Konuma bakmaksızın yalnızca *hangi* kategorilerin göründüğüyle ilgileniyorsak *çok etiketli sınıflandırma* (veya *etiketleme*) her aday etiket (`donkey`, `dog`, `cat`, `rooster`) için bağımsız bir ikili olasılık tahmin eder. Bilgisayarla görmede (:numref:`chap_cv`) ise genellikle uzamsal yapıyı da isteriz: *nesne algılama* her bir hayvan için sınırlayıcı bir kutu ve kategori tahmin eder, *örnek bölütleme* bir hayvanın diğeriyle örtüştüğü yerlerde bile piksel hassasiyetinde maskeler çizer ve çok kipli görme-dil modelleri bunların dizilişini doğrudan doğal dilde betimler.

<!--en:ab022012-->
#### Arama, Sıralama ve Öneri

<!--en:d6f582f0-->
Arama ve bilgi erişiminde amaç, ister web sayfalarını sıralarken ister bir dil modelinin yanıtlarını temellendirebilmesi için belge derleminden referans parçalar getirirken olsun[\ (:numref:`chap_lm_encoders`)]{.content-visible when-profile="staging"}, adayları bir sorguya göre puanlayıp en ilgili öğeleri en üstte döndürmektir. *Öneri sistemleri* buna *kişiselleştirmeyi* ekler: hem açık geri bildirimi (yıldız puanları) hem de örtük sinyalleri (tıklamalar, izlenme süresi, atlanan parçalar) kullanarak milyonlarca filmi, şarkıyı veya ürünü bireysel beğenilerle eşleştirir.

<!--en:addcbf98-->
Saf tahmine dayalı öneri sistemleri ince tuzaklar barındırır. Geri bildirim *sansürlüdür*; çünkü insanlar bayıldıkları veya nefret ettikleri filmleri vasat olanlardan çok daha sık puanlar. Daha da kötüsü, devreye alınan öneriler kullanıcıların bir sonraki adımda ne göreceğini değiştirerek popüler öğelerin sırf gösterildikleri için tıklama topladığı, bunun da yeniden eğitilen bir modeli bu öğeleri daha da güçlü biçimde öne çıkarmaya ittiği *geri besleme döngüleri* yaratır.

<!--en:ba4ada25-->
#### Dizi Öğrenmesi

<!--en:13f22608-->
Regresyon ve görüntü sınıflandırma ardışık girdileri bağımsız ele alır: bir örnek puanlandıktan sonra model onu unutur. Oysa konuşma, metin, video ve yoğun bakım yaşamsal bulgu akışları, anlamı zamansal sırada ve uzun menzilli bağlamda yaşayan *değişken uzunluklu dizilerdir*. *Diziden diziye* problemler, bir girdi dizisini uzunluğu ve hizalaması çarpıcı biçimde farklılaşabilen bir çıktı dizisine eşler:

<!--en:6ca186f5-->
* **Otomatik konuşma tanıma ve bireşim.** Konuşulan bir ifadede (:numref:`fig_speech`) yalnızca bir avuç metin karakterine karşılık saniyede on binlerce ses örneği yer alır ve örneklerle harfler arasında bire bir hizalama yoktur; metinden konuşmaya bireşim ise bu eşlemeyi ters yönde çalıştırır.

<!--en:154c83e4-->
![Yoğun diskte olduğu gibi saniyede 44 100 kez örneklenmiş bir ses kaydı ve dökümü. Söylenen her sözcük binlerce genlik örneğine yayıldığından girdi ile çıktı arasında bire bir karşılık bulunmaz.](../img/intro-speech.svg)

<!--en:68973f62-->
* **Makine çevirisi ve dil görevleri.** Diller arasında çeviri yapmak yan cümlecikleri monoton olmayan biçimde yeniden sıralar. Örneğin Almanca, fiilleri yan cümleciğin sonuna yerleştirmesiyle ünlüdür:

<!--en:fcf027e4-->
On yıl önce konuşmayı yazıya dökme, çeviri, özetleme ve diyalog görevlerinin her biri kendine özgü bir iş hattı gerektirirken, modern dizi mimarileri (:numref:`chap_rnn` ile :numref:`chap_modern_rnn` arası) önceden eğitilmiş tek bir modelin bunların tamamını üstlenmesine olanak tanır.

<!--en:ea7fbd91-->
### Gözetimsiz ve Özgözetimli Öğrenme

<!--en:2eca5a1a-->
İnsan eliyle işlenmiş etiketler pahalıdır ve göreve özgüdür; ham metin, görüntü, ses ve bilimsel ölçümler ise bol miktarda bulunur. *Gözetimsiz öğrenme*, yalnızca etiketsiz veriden hangi yapıyı çıkarabileceğimizi sorar:

<!--en:cd243ed4-->
* **Kümeleme ve alt uzay kestirimi:** önceden tanımlanmış kategoriler olmaksızın fotoğrafları veya müşteri davranışlarını tutarlı kümeler halinde gruplamak ya da yüksek boyutlu gözlemlerin temel serbestlik derecelerini yakalayan düşük boyutlu koordinatları (*temel bileşenler analizi* ve doğrusal olmayan manifoldlar) bulmak.

<!--en:42c30caf-->
* **Gösterim öğrenmesi:** anlamsal ilişkilerin geometrik hale gelmesi için ayrık sembolleri veya çok kipli nesneleri Öklid uzayına gömmek; bu durum klasik olarak `"Rome"` $-$ `"Italy"` $+$ `"France"` $\approx$ `"Paris"` gibi vektör benzeşimleriyle örneklenir.

<!--en:0a544d15-->
* **Üretici modelleme:** *ayırt edici* bir model yüksek boyutlu veriyi bir etikete eşlerken (fotoğraf girer, `"cat"` çıkar), *üretici* bir model gerçekçi yeni örnekler bireşimleyebilecek kadar veri dağılımını iyi öğrenir (:numref:`fig_discriminative_generative`). *Varyasyonel otokodlayıcılar* :cite:`Kingma.Welling.2014,rezende2014stochastic`, *üretici çekişmeli ağlar* :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` ve *normalleştirici akışlar* :cite:`dinh2014nice,dinh2017density` ile elde edilen erken atılımların ardından, *difüzyon* ve akış eşleştirme modelleri :cite:`sohl2015deep,song2019generative,ho2020denoising,song2021score` artık rastgele gürültüyü adım adım yapılandırılmış veriye dönüştürmeyi öğrenerek yüksek çözünürlüklü görüntüler, sesler, videolar ve moleküler yapılar üretiyor.

<!--en:012ecf64-->
![Ayırt edici bir model veriyi bir etikete eşler; üretici bir model ise bir betimlemeyi veriye eşler.](../img/intro-generative.svg)

<!--en:33fede0b-->
Bunların arasında en etkili olanı, gözetim hedeflerini doğrudan etiketsiz veriden üreten *özgözetimli öğrenme* olmuştur: web metninde sonraki belirteci tahmin etmek, maskelenmiş sözcükleri doldurmak :cite:`Devlin.Chang.Lee.ea.2018` veya maskelenmiş görüntü yamalarını yeniden oluşturmak :cite:`he2022masked`. Trilyonlarca sözcük boyunca her sonraki belirteci tahmin etmek, tek bir el etiketine bile gerek duymadan tek bir ağı sözdizimini, dünya bilgisini, kod yapısını ve akıl yürütme örüntülerini içselleştirmeye zorlar. Böyle genel amaçlı bir *temel modeli* bir kez eğitmeye *ön eğitim* denir; sonrasında onu gözetimli *ince ayar*, insan tercihi hizalaması ve araç erişimi yoluyla uyarlamak, önceden eğitilmiş tek bir omurgayı bir sınıflandırıcıya, bir asistana veya özerk bir kodlama etmenine dönüştürür (:numref:`fig_pretrain_adapt`).

<!--en:ed1bdfea-->
![Bir kez ön eğitim yap, pek çok kez uyarla. Tek bir model hiçbir etiket olmadan sonraki belirteci tahmin ederek web metni üzerinde ön eğitimden geçirilir. Etiketli örnekler üzerinde ince ayar, insan tercihlerinden öğrenme ve araçlara erişim, ortaya çıkan temel modeli bir sınıflandırıcıya, asistana veya etmene dönüştürür.](../img/intro-pretrain-adapt.svg)

<!--en:000d2863-->
### Ortamla Etkileşim

<!--en:d74bea3c-->
Gözetimli ve özgözetimli ön eğitim *çevrim dışı* çalışır: veriler dünyadan bir kez toplanır ve öğrenme kapalı bir odanın içinde ilerler (:numref:`fig_data_collection`).

<!--en:93f15e40-->
![Bir ortamdan gözetimli öğrenme için veri toplama.](../img/data-collection.svg)

<!--en:7f91dc0a-->
Ne var ki bir model dünyaya devreye alındığı anda bu düzenli ayrım bozulur. Ortamlar zamanla doğal olarak değişir ve hasımlar ya da kullanıcılar modelin kendisine tepki verir. İstenmeyen e-posta göndericileri dünün süzgecinden sıyrılmak üzere özel olarak iletiler hazırlar ve eğitim verisi ile devreye alma verisi arasında *dağılım kayması* yaratır.

<!--en:9debc782-->
### Pekiştirmeli Öğrenme ve Etmenler

<!--en:7f5906fd-->
Bir sistem sonuçları dünyanın gelecekteki durumlarını değiştiren *eylemler* seçmek zorunda olduğunda *pekiştirmeli öğrenme* alanına gireriz (:numref:`fig_rl-environment`). Her adımda bir *etmen* bir *gözlem* alır, kendi *politikasına* göre bir *eylem* seçer ve ortam yeni bir duruma geçerken skaler bir *ödül* alır.

<!--en:0ead0ea0-->
![Pekiştirmeli öğrenme ile bir ortam arasındaki etkileşim.](../img/rl-environment.svg)

<!--en:a32a08ed-->
Derin pekiştirmeli öğrenme ilk olarak piksellerden Atari oyunlarında ustalaşarak :cite:`mnih2015human` ve Go oyununda insan dünya şampiyonunu yenerek :cite:`Silver.Huang.Maddison.ea.2016` kamuoyunun hayal gücünü yakaladı. Bugün aynı zamanda dil modellerinin eğitim sonrası aşamasının merkezinde yer alır: aday yanıtlar ya öğrenilmiş insan tercihi modelleriyle :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training` ya da birim testleri çalıştıran veya matematiksel kanıtları denetleyen otomatik doğrulayıcılarla :cite:`DeepSeekAI.2025` puanlanır. Çok turlu bir gözlem–eylem döngüsünde dış *araçlarla* (kabuk komutları çalıştırma, dosya okuma, arama motorlarını sorgulama) donatılan bir dil modeli özerk bir *etmene* dönüşür[\ (:numref:`chap_lm_agents`)]{.content-visible when-profile="staging"}.

<!--en:00bf9ce3-->
Pekiştirmeli öğrenme, standart gözetimli öğrenmede bulunmayan üç güçlükle yüzleşir: *katkı atama* (bir satranç oyunu 60 hamle sonra galibiyet veya yenilgiyle bittiğinde önceki hangi hamle övgüyü veya suçu hak etti?), *kısmi gözlemlenebilirlik* (gözlemler gerçek dünya durumunun bazı kısımlarını gizleyebilir) ve *sömürü* (bilinen en iyi stratejiden ödül toplama) ile *keşif* (daha iyi çıkabilecek tanıdık olmayan eylemleri deneme) arasındaki gerilim. Tam durum gözlemlendiğinde (*Markov karar süreçleri*), eylemler gelecekteki durumları değiştirmediğinde (*bağlamsal çok kollu haydutlar*) veya ortada hiçbir durum olmadığında (*çok kollu haydutlar*) yararlı özel durumlar ortaya çıkar.

<!--en:44c050db-->
## Derin Öğrenmeye Giden Yol

<!--en:ddfa0db6-->
Modern mimariler yakın tarihli olsa da gürültülü veriden öğrenmeye yönelik matematiksel dürtü bilimin derinliklerine uzanır: Bernoulli'nin olasılık hesabı, Legendre ve Gauss'un en küçük kareler yöntemi :cite:`Legendre.1805`, Shannon'ın bilgi teorisi, Turing'in 1950 tarihli makine zekâsı formülasyonu :cite:`Turing.1950` ve Hebb'in sinaptik pekiştirme hipotezi :cite:`Hebb.1949`. Biyolojik devrelerden gevşek biçimde esinlenen :cite:`McCulloch.Pitts.1943` erken dönem *sinir ağları* iki kalıcı temel direk kurdu: üst üste dizilmiş *katmanlar* boyunca doğrusal dönüşümleri eleman bazında doğrusal olmayan dönüşümlerle dönüşümlü olarak uygulamak ve *geri yayılım* olarak bilinen zincir kuralı aracılığıyla üst üste dizilmiş tüm katmanların uçtan uca türevini almak :cite:`Rumelhart.Hinton.Williams.ea.1988`.

<!--en:cf1c96dc-->
Ne var ki yaklaşık 1995 ile 2005 arasında sinir ağları, daha güçlü güvenceler sunan ve küçük veri kümeleri üzerinde güvenilir biçimde eğitilen çekirdek yöntemlerine, karar ağaçlarına ve çizgesel modellere karşı büyük ölçüde geride kaldı (Fisher'ın 1936 tarihli 150 Iris çiçeği makalelerde hâlâ düzenli olarak boy gösteriyor ve 60 000 MNIST rakamı "büyük" sayılıyordu). Bu hükmü tersine çeviren şey, başlangıçta video oyunları için üretilen GPU'lar üzerindeki paralel hesaplamayla birlikte Web ve ucuz algılayıcılardan gelen dijital verideki onlarca yıllık patlama oldu (:numref:`tab_intro_decade`). Hesaplama gücü bellek bant genişliğinden veya kapasitesinden çok daha hızlı büyüdüğü için, çok sayıda mini yığınlı SGD geçişiyle eğitilen parametre zengini sinir ağları donanım açısından tam isabetli noktayı yakalayarak evrişimli ağlar :cite:`LeCun.Bottou.Bengio.ea.1998`, kapılı yinelemeler :cite:`Hochreiter.Schmidhuber.1997` ve Q-öğrenmesi :cite:`Watkins.Dayan.1992` alanlarındaki temel fikirleri çok daha büyük ölçekte yeniden canlandırdı.

<!--en:f067db93-->
:Büyüklük mertebesine göre veri kümeleri, bunlar üzerinde eğitilen en büyük modeller ve tek bir eğitim çalıştırmasında harcanan hesaplama. Veri kümesi boyutları örnek (çiçek, rakam, görüntü) veya belirteç cinsindendir.

<!--en:fcb90698-->
|Yıl|Veri kümesi|Eğitilen en büyük model (parametre sayısı)|Eğitim çalıştırması başına hesaplama (kayan nokta işlemi)|

<!--en:08c499e6-->
|1970|Iris, $10^2$ çiçek|$10^1$|$10^5$|

<!--en:5c703224-->
|1998|MNIST, $10^5$ el yazısı rakam|$10^5$|$10^{13}$|

<!--en:f280313d-->
|2012|ImageNet, $10^6$ etiketli görüntü|$10^8$|$10^{18}$|

<!--en:f9bbba85-->
|2020|Web metni, $10^{11}$ belirteç|$10^{11}$|$10^{23}$|

<!--en:6470e9b6-->
|2025|Web metni, $10^{13}$ belirteç|$10^{12}$|$10^{26}$|

<!--en:e62ce758-->
Tek başına ham ölçek yeterli değildi; modern derin öğrenmenin kilidini birkaç algoritmik ve sistemsel atılım açtı:

<!--en:b8f6c47f-->
* **Uçtan uca görsel sıradüzenler.** 2012'de iki oyun GPU'su üzerinde eğitilen sekiz katmanlı bir evrişimli ağ olan AlexNet, ImageNet ilk-5 hata oranını yaklaşık $26\%$ düzeyinden $15\%$ düzeyine indirdi :cite:`Krizhevsky.Sutskever.Hinton.2012` (çok geçmeden bu oran $3\%$ altına çekildi :cite:`Hu.Shen.Sun.2018`). Doğrudan pikseller üzerinde eğitilen öğrenilmiş süzgeçler, *seyreltme* (dropout) :cite:`Bishop.1995,Srivastava.Hinton.Krizhevsky.ea.2014` gibi düzenlileştirme tekniklerinin de yardımıyla on yılların elle tasarlanmış görme iş hatlarını geride bıraktı.

<!--en:35007a73-->
* **Dikkat mekanizması ve Transformer.** *Dikkat mekanizmaları* :cite:`Bahdanau.Cho.Bengio.2014`, dizi modellerini keyfi uzunluktaki girdileri tek bir sabit boyutlu vektöre sıkıştırma zorunluluğundan kurtararak öğrenilebilir içerik tabanlı arama işlevi gördü. Tamamen dikkat mekanizması etrafında kurulan *Transformer* :cite:`Vaswani.Shazeer.Parmar.ea.2017`; dil :cite:`Devlin.Chang.Lee.ea.2018,brown2020language`, görme :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021,liu2021swin`, konuşma :cite:`gulati2020conformer` ve karar alma :cite:`chen2021decision` alanlarında modellemeyi birleştirdi.

<!--en:883d4d1b-->
* **Temel modeller, hizalama ve akıl yürütme.** Web ölçekli derlemler üzerinde sonraki belirteç ön eğitimi :cite:`brown2020language,hoffmann2022training`, ardından tercih hizalaması :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training` ile kod ve matematik doğrulayıcılarına karşı pekiştirmeli öğrenme :cite:`DeepSeekAI.2025`, dil modellerini genel amaçlı asistanlara ve çok adımlı akıl yürütme etmenlerine dönüştürdü.

<!--en:bad8b7bc-->
* **Derin üretici bireşim.** Çekişmeli eğitim :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` ve *difüzyon modelleri* :cite:`sohl2015deep,ho2020denoising,song2021score` aracılığıyla yinelemeli gürültü giderme; metin betimlemelerinden fotoğraf gerçekliğinde görüntü, ses ve video bireşimini sıradan hale getirdi :cite:`Rombach.Blattmann.Lorenz.ea.2022,ramesh2022hierarchical,saharia2022photorealistic`.

<!--en:d90bc2f3-->
* **Dağıtık sistemler ve açık çerçeveler.** Dağıtık eğitim algoritmaları artık tek bir çalıştırmada binlerce hızlandırıcıyı eşgüdümlüyor; otomatik türev ve derleme yeteneklerine sahip buyruklu NumPy benzeri çerçeveler (PyTorch, JAX ve TensorFlow) ise 2014'te Carnegie Mellon'da bir hafta süren bir doktora ödevini yarım düzine okunabilir Python satırına sıkıştırdı.

<!--en:1aadffc1-->
## Derin Öğrenmenin Özü

<!--en:c71bd424-->
Derin öğrenmeyi klasik iş hatlarından nihai olarak ayıran şey *uçtan uca gösterim öğrenmesidir*. 2012 öncesinde görme veya konuşmada uygulamalı makine öğrenmesi, Canny kenar algılayıcıları :cite:`Canny.1987` ya da SIFT betimleyicileri :cite:`Lowe.2004` gibi alana özgü öznitelik çıkarıcılarını elle tasarlamak için yıllar harcamak ve bunların sabit çıktılarını sığ bir sınıflandırıcıya beslemek anlamına geliyordu. Derin öğrenme tüm bu iş hattını nihai amaca yönelik olarak birlikte ayarlanan türevlenebilir katmanlarla değiştirir. Alana özgü öznitelik mühendisliğini ortadan kaldırmak alanları birbirinden ayıran duvarları da eritti: aynı çekirdek mimarilerin çeşitlemeleri artık konuşmaları çeviriyor :cite:`Xiong.Wu.Alleva.ea.2018`, on günlük küresel hava durumunu saniyeler içinde öngörüyor ve kataloglanmış iki yüz milyondan fazla protein için üç boyutlu yapıları tahmin ediyor; bu atılım 2024 Nobel Kimya Ödülü'nün yarısıyla taçlandırıldı.

<!--en:95e8fd9f-->
Aynı ölçüde çarpıcı olan bir diğer olgu *öngörülebilir ölçeklenmedir* (:numref:`fig_scaling_schematic`). Model boyutu, veri kümesi boyutu ve eğitim hesaplaması bir arada büyüdükçe çapraz entropi kaybı logaritmik eksenlerde pürüzsüz bir kuvvet yasası sınırını izler :cite:`kaplan2020scaling,hoffmann2022training`. Ölçeği büyütmek karanlıkta el yordamıyla ilerlemekten çıkıp nicel bir mühendislik disiplinine dönüştü ve Rich Sutton'ın (2019) *acı ders* olarak adlandırdığı ilkeyi gözler önüne serdi: hesaplamayla ölçeklenen genel öğrenme ve arama yöntemleri, elle kodlanmış insan sezgiselleri etrafında kurulan yaklaşımları tutarlı biçimde geride bırakır. Elbette ölçek kendi kendini tasarlamaz; belleği ve hesaplamayı verimli kullanan mimariler ile güvenilir davranışlar ortaya çıkaran amaçlar kurgulamak bu kitabın İleri Konular ve Dil Modelleri kısımlarına yön verir.

<!--en:93f9240c-->
![Bir ölçeklenme yasasının şeması. Artan boyuttaki modeller için logaritmik eksenlerde eğitim hesaplamasına karşı kayıp; her model bir düzeye yerleşir ve ailenin zarfı, yani her bütçe için en iyi model düz bir doğrudur. Şekil bir taslak olduğundan eksenler yalnızca onun kuvvetlerini taşır; ölçülmüş eğriler :numref:`sec_scaling-laws` içindedir.](../img/intro-scaling.svg)

<!--en:b1396687-->
Gerçek dünyada devreye alma yine de alçakgönüllülük gerektirir. Özerk araçlar birkaç şehirde ticari olarak çalışsa bile her yerde tam özerklik *uzun kuyruk* nedeniyle zorluğunu korur: eğitim kayıtlarında yakın bir benzeri bulunmayan, milyonda bir görülen nadir sokak senaryoları. Daha geniş anlamda yapay zekâ sistemleri ne sihirlidir ne de filizlenen bir bilince sahiptir; insanların topladığı sonlu veriler üzerinde yine insanların seçtiği amaçları optimize eden istatistiksel modellerdir. Modeller kredi başvurularını tararken, klinisyenlere yardımcı olurken veya rutin bilişsel işleri otomatikleştirirken asıl önemli sorular somuttur: *amacı kim seçti, eğitim verisi neyi kapsıyordu ve sistem kendi deneyiminin dışında bir girdiyle karşılaştığında nasıl davranıyor?*

<!--en:00317141-->
Başlangıcından bu yana derin öğrenmedeki ilerleme açık bir paylaşım kültürüyle hız kazandı: mimarileri yayımlamak, açık kaynaklı kütüphaneleri ve model ağırlıklarını paylaşmak ve yeniden üretilebilir kodu akademik ile endüstriyel sınırların ötesinde erişilebilir kılmak. Bu kitabın her bölümünün matematiksel temelleri doğrudan çalıştırılabilir not defterleriyle eşleştirmesi tam da bu ruhun ürünüdür. Başlayalım.

<!--en:30ac03ff-->
## Özet

<!--en:0fb64fe8-->
Makine öğrenmesi, davranışı elle yazılmış kurallar yerine veri ve etkileşim yoluyla iyileşen programlar kurar. Her formülasyon dört bileşeni bir araya getirir: veri, parametrelendirilmiş bir model, bir amaç (kayıp) fonksiyonu ve genellemeyi sınamak üzere ayrılmış veri üzerinde değerlendirilen bir optimizasyon algoritması (neredeyse her zaman stokastik gradyan inişinin mini yığınlı bir türevi). Gözetimli öğrenme (regresyon, sınıflandırma, yapılandırılmış uzamsal algı, sıralama ve dizi dönüşümü), gözetimsiz ve özgözetimli ön eğitim, üretici modelleme ve pekiştirmeli öğrenme boyunca derin öğrenme, çok katmanlı gösterimleri ham girdilerden *uçtan uca* öğrenmesiyle öne çıkar. Web ölçekli veri kümeleri, paralel GPU hesaplaması, öngörülebilir ölçeklenme yasaları ve açık kaynaklı otomatik türev çerçeveleriyle beslenen birleşik bir mimariler kümesi; bugün dil, görme, bilim ve özerk etmenler genelinde modern yapay zekâ sistemlerine güç veriyor.

<!--en:2294243a-->
## Alıştırmalar

<!--en:f0b0f7cd-->
1. **Kurallara karşı öğrenme.** Şu anda yazmakta olduğunuz kodun hangi kısımları "öğrenilebilir", yani kodunuzda yapılan tasarım seçimlerinin öğrenme yoluyla otomatik olarak belirlenmesiyle iyileştirilebilir? Kodunuz sezgisel tasarım seçimleri (elle ayarlanmış bir eşik veya öncelik kuralı gibi) içeriyor mu?
    1. Böyle bir kararı girdilerden çıktılara bir eşleme olarak ifade edin ve bu sezgisel kuralın başarısız olduğu bir girdiyi betimleyin.
    1. Bunun yerine istenen davranışı öğrenmek için hangi veri ve etiketleri toplayabileceğinizi, eğitim sırasında hangi amaç fonksiyonunu en aza indireceğinizi ve öğrenilen modeli sezgisel kurala karşı nasıl değerlendireceğinizi belirtin.

<!--en:65eafc15-->
1. **Problem formülasyonları.** Aşağıdaki görevlerin her birini bu bölümdeki formülasyonlardan birine (*regresyon*, *sınıflandırma*, *çok etiketli sınıflandırma*, *nesne algılama*, *diziden diziye öğrenme*, *kümeleme* veya *pekiştirmeli öğrenme*) atayın ve modelin bir etiketten mi, bir ödülden mi yoksa ikisinden de bağımsız olarak mı öğrendiğini belirtin:
    1. İkinci el bir otomobilin yeniden satış fiyatını yaşı, kilometresi ve modelinden kestirmek.
    1. Bir araç içi kamera karesindeki her trafik işaretinin etrafına sınırlayıcı bir kutu ve kategori etiketi çizmek.
    1. Gelen her destek e-postasına sabit bir listeden e-postanın ilgili olduğu tüm ürün alanlarını atamak.
    1. Bir haber makalesinin tek paragraflık özetini yazmak.
    1. Önceden hiçbir grup tanımlanmamışken genleri pek çok deney boyunca sergiledikleri ifade örüntülerine göre gruplamak.
    1. Odaları konforlu tutarken enerji kullanımını azaltmak için bir binanın ısıtmasını her on dakikada bir ayarlamak ve yalnızca her ayarlamayı izleyen enerji ölçümleri ile konfor şikâyetlerinden öğrenmek.

<!--en:b8824945-->
1. **Karar eşiği.** Bir sınıflandırıcı bir mantarın köygöçüren mantarı olma olasılığı $p$ değerini çıktı olarak üretiyor. Köygöçüren mantarını yemek $L > 0$ kaybına, yenilebilir bir mantarı çöpe atmak ise $1$ kaybına yol açıyor. Yenilebilir bir mantarı yemek ve köygöçüren mantarını çöpe atmak hiçbir kayıp doğurmuyor.
    1. Üzerinde mantarı çöpe atmanın yemekten daha düşük beklenen kayba sahip olduğu $p$ eşiğini $L$ cinsinden bir fonksiyon olarak türetin.
    1. $L = 1$ ve $L = 1000$ için eşiği hesaplayın ve her bir eşiği yalnızca daha olası sınıfı seçen kuralla karşılaştırın.

<!--en:2ae58ead-->
1. **Algoritmalar, veri ve hesaplama.** $n$ veri kümesi boyutu (örnek veya belirteç), $p$ en büyük modelin parametre sayısı ve $c$ kayan nokta işlemleri cinsinden tek bir eğitim çalıştırmasının hesaplama maliyeti olmak üzere :numref:`tab_intro_decade` verilerini kullanarak:
    1. Her satır için veri başına parametre $p/n$ ile parametre başına hesaplama $c/p$ oranlarını hesaplayın ve bu oranların 1970'ten 2025'e nasıl evrildiğini açıklayın.
    1. Her belirteci bir kez işleyen yoğun bir Transformer, belirteç başına yaklaşık $6p$ işlem (ileri geçişte $2p$ ve geri geçişte $4p$) ya da veri üzerindeki her geçişte yaklaşık $6pn$ işlem harcar. Bu kestirimi 2020 ve 2025 satırlarına karşı denetleyin ve neden 2012 ImageNet satırını (görüntüler üzerinden yaklaşık 90 geçişle eğitilen bir evrişimli ağ) birkaç büyüklük mertebesi eksik kestirdiğini açıklayın.
    1. Her eğitim örneği çiftini karşılaştıran bir yöntem (tam çekirdek yöntemlerinin yaptığı gibi) $n \times n$ boyutlu bir matris saklar ve $n^2$ mertebesinde işlem gerektirir. Her satır için eleman başına 4 bayt üzerinden bir $n \times n$ matrisi saklamak için gereken belleği hesaplayın, bu matrisin artık bir terabayta ($10^{12}$ bayt) sığmadığı ilk satırı bulun ve bu eğilimlerin neden derin sinir ağlarının lehine işlediğini açıklayın.

<!--en:e37e9ae4-->
1. **Uçtan uca eğitim.** Üç aşamalı bir sürücü destek sistemini ele alın: her kamera pikselini araç, yaya veya arka plan olarak etiketlemek üzere eğitilmiş bir algı ağı (yanlış etiketlenen piksellerin oranıyla puanlanan), ardından elle ayarlanmış bir hareket planlayıcısı ve denetleyici.
    1. Algı ağının yaptığı, yanlış etiketlenen piksellerin genel oranını neredeyse hiç değiştirmeyen ancak planlayıcının tehlikeli bir yörünge seçmesine yol açan bir piksel etiketleme hatasını betimleyin.
    1. Planlayıcı ve denetleyici de algı ağıyla birlikte uçtan uca ortaklaşa eğitilen sinir ağları olsaydı hangi veriye ve tekil amaca ihtiyaç duyulurdu ve mühendisler yine de neden modüler aşamaları korumayı tercih edebilir?

<!--en:5d56df07-->
1. **Sonraki belirteç tahmini ve ön eğitim.** Web metni üzerinde ön eğitimden geçirilmiş $100{,}000$ belirteçlik sözcük dağarcığına sahip bir dil modelini ele alın.
    1. Bu bölümün terminolojisiyle problem formülasyonunu, girdiyi, çıktıyı ve kayıp fonksiyonunu belirtin ve neden hiçbir elle etiketlemeye gerek duyulmadığını açıklayın.
    1. Modelin yalnızca ön eğitim sonrasında yerine getirebileceği bir görev ile sonrasında ince ayar veya tercih hizalaması gerektiren bir görev örneği verin.

<!--en:7a69672a-->
1. **Öneri sistemlerinde geri besleme döngüleri.** Bir öneri sisteminin geçen yılın tıklamaları üzerinde eğitildiğini, bir yıl boyunca devreye alındığını ve ardından devreye alma süresince toplanan tıklamalar üzerinde yeniden eğitildiğini varsayın.
    1. Yeni eğitim verisinin kullanıcı tercihlerinin yansız bir örnekleminden nasıl farklılaştığını, verinin olduğundan fazla göstereceği bir öğe ile olduğundan az göstereceği bir öğe örneği vererek açıklayın.
    1. Devreye alma yılı boyunca bu geri besleme döngüsünü saptayıp ölçecek çevrim içi bir deney önerin.

<!--en:50fa08d5-->
[Tartışmalar](https://d2l.discourse.group/t/22)
