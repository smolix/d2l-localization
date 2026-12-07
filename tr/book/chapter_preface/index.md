<!--en:3c0e38c7-->
# Önsöz

<!--en:468f88d3-->
## İkinci Baskıya Önsöz

<!--en:4cd42ef5-->
Geriye dönüp bakıldığında, ilk baskı bambaşka bir dünyada yazılmış gibi hissettiriyor. Metinler, görseller ve kodlar elle üretiliyor, biçem kılavuzları ortak yazarlarca büyük bir titizlikle uygulanıyor ve yeni bir çerçevenin eklenmesi uzmanların, bu örnekte Anirudh Dagar (PyTorch ve JAX) ile Yuan Tang'ın (TensorFlow) yetenekli ellerini gerektiriyordu. Kitap 1000 sayfayı aşıp yüzlerce GitHub hata kaydı, çekme isteği ve Discourse yorumu topladıkça tüm bunları güncel tutmak tam zamanlı bir işe dönüştü. Sonuç olarak yazarların hepsi farklı yerlere geçtiğinde kitap beş yıl boyunca olduğu gibi kaldı. Erişilebilir kod, örneklerle öğretim ve not defteri tabanlı biçim gibi temel dayanaklarının birçoğu zamana direndi. Bunlar 2020'de olduğu kadar bugün de tazeliğini koruyor. İçeriğin yaklaşık yarısı yıllara iyi direnirken, diğer kısımların yerini çok daha heyecan verici problemler, teknikler ve uygulamalar aldı. D2L kütüphane biçiminin ötesinde kodların çok azı bu süreci özellikle iyi atlatabildi; çünkü donanımda ve buna eşlik eden yazılım araçlarında muazzam bir ilerlemeye tanık olduk.

<!--en:5da87d86-->
2026'da yaşanan iki gelişme beni bu projeyi yeniden ele almaya ve D2L'in "yenilenip yenilenemeyeceğini" görmeye yöneltti. İlk olarak, Yunan bir yayıncıdan kitabın Yunancaya çevrilip basılmasına onay verip vermeyeceğimi soran bir talep aldım. Bu bana, son iyileştirmemizden beş yıl sonra bile kitabın gerçekten yeni bir baskısının yapılmasını isteyecek ölçüde değer taşıdığını gösterdi. İkinci olarak, etmen tabanlı yapay zekânın hızla ilerlemesiyle hepimizin gördüğü üzere, Anthropic, OpenAI ve Google tarafından geliştirilen araçlar daha önce altından kalkılamayacak geniş kapsamlı güncellemeleri ve onarımları çok daha kolay hale getirdi. Bu araçlar kodları modern çerçevelere göre güncellememi, bekleyen GitHub hata kayıtlarını ve çekme isteklerini içeriğe dahil etmemi, Discourse konularındaki hata bildirimlerini ve yorumları incelememi ve kod, dil, deney ile matematik tutarlılığını denetleyip düzeltmemi sağladı. Yayıncılık altyapısı da modernleştirildi: kitap artık [Quarto](https://quarto.org) ve [uv](https://docs.astral.sh/uv/) kullanıyor, tartışma forumları ise doğrudan [Discourse](https://d2l.discourse.group) sunucularında barındırılıyor. Etmenlerden yararlanmak, tüm çerçevelerin aynı problemlerde benzer başarım göstermesini de sağlamama olanak tanıdı; yani artık hatalı kullanılan JIT derlemesi, ilkleme farklılıkları, optimizasyon çizelgeleri veya "sihirli" rastgele tohum kullanımı yüzünden başarım gerilemeleri yaşanmıyor. Bu daha önce karşılayamayacağımız bir lükstü; yine de kitap boyunca her çerçeve için en iyi uygulamaları ortaya koyduğundan öğretim kalitesini önemli ölçüde artırdığına inanıyorum.

<!--en:5e8f780f-->
Bu altyapı güncellemelerinin yanı sıra içeriğin kendisi de önemli ölçüde gelişti. PDF olarak 3000 sayfayı aşan kitap tek bir cilde sığmayacak kadar büyüdü ve artık modüler kısımlar halinde düzenlendi. [Temeller](../chapter_basics/index.qmd), derin öğrenmenin ana dayanaklarını geliştirir ve bir giriş dersi için kendi içinde bütünlüklü bir kaynak olarak tasarlanmıştır. [İleri Konular](../chapter_advanced/index.qmd); [optimizasyon](../chapter_optimization/index.qmd), [durum uzayı modelleri](../chapter_recurrent-modern/index.qmd), [Transformer'lar](../chapter_transformers/index.qmd), [pekiştirmeli öğrenme](../chapter_reinforcement-learning/index.qmd), [GAN'lar](../chapter_generative-adversarial-networks/index.qmd) ve [difüzyon modelleri](../chapter_diffusion-models/index.qmd) dahil olmak üzere pek çok alanda herhangi birinde aşırı detaya girmeden sizi günümüzün en ileri düzeyine yaklaştırır. Bu alanların her birindeki bilgi patlaması göz önüne alındığında tüm ayrıntılara girmek olanaksız olurdu. [Derin Öğrenme İçin Matematik](../chapter_mathematics-for-deep-learning/index.qmd) kısmı; [difüzyon ve akışlar](../chapter_mdl-dynamics/index.qmd), [bilgi teorisi](../chapter_mdl-information-theory/index.qmd) ve [optimizasyon](../chapter_mdl-optimization/index.qmd) konularını daha geniş biçimde kapsayacak şekilde büyüdü. Bu kısım, alanda verilecek bir giriş matematiği dersi için ders kitabı olarak rahatlıkla kullanılabilir ve makaleleri (veya bu kitabın bazı bölümlerini) okurken çoğu zaman bilindiği varsayılan gerekli altyapıyı tamamlamaya yardımcı olur. Pekiştirmeli öğrenme ve difüzyon bölümlerine yaptığı katkılardan dolayı Rasool Fakoor'a minnettarım.

<!--en:2921bcf7-->
Yapılması gereken daha çok iş var. [Dil Modelleri](../chapter_language-models/index.qmd) kısmı henüz yazılmadı ve kitap henüz modern bilgisayarla görmeyi (Görüntü Modelleri kısmı ilk baskıdan taşınmıştır), bilgisayar grafiğini, ses ve konuşma işlemeyi ya da yarı gözetimli öğrenmeyi kapsamıyor; ayrıca etmenlerin ayrıntılı bir incelemesini de sunmuyor. Biraz zaman, bolca belirteç ve özenli bir derlemeyle ikincisi (etmenler) birincisini (kitabı) tamamlamamda bana yardımcı olacak. Bu süreç aynı zamanda yeni bilimsel keşifler yapıldıkça ve yeni teknikler geliştirildikçe kitabı güncel tutmaya da katkı sağlayacaktır.

<!--en:12544c61-->
*Alex Smola, Kasım 2026*

<!--en:f8105d57-->
## Birinci Baskıya Önsöz

<!--en:d55e23c5-->
Daha birkaç yıl öncesine kadar büyük şirketlerde ve girişimlerde akıllı ürünler ve hizmetler geliştiren derin öğrenme bilimcileri ordusu yoktu. Biz bu alana girdiğimizde makine öğrenmesi günlük gazetelerde manşetlere çıkmıyordu. Ailelerimizin makine öğrenmesinin ne olduğuna dair hiçbir fikri yoktu; tıp veya hukuk kariyeri yerine neden onu tercih edebileceğimizi ise hiç anlamıyorlardı. Makine öğrenmesi, endüstriyel önemi konuşma tanıma ve bilgisayarla görme dahil olmak üzere gerçek dünya uygulamalarının dar bir kümesiyle sınırlı, ufku açık akademik bir disiplindi. Üstelik bu uygulamaların birçoğu o kadar fazla alan bilgisi gerektiriyordu ki çoğu zaman makine öğrenmesinin yalnızca küçük bir bileşen olduğu tamamen ayrı alanlar olarak görülüyorlardı. O dönemde, bu kitapta odaklandığımız derin öğrenme yöntemlerinin öncülleri olan sinir ağları genellikle modası geçmiş kabul ediliyordu.

<!--en:477fd141-->
Ne var ki yalnızca birkaç yıl içinde derin öğrenme dünyayı şaşırtarak bilgisayarla görme, doğal dil işleme, otomatik konuşma tanıma, pekiştirmeli öğrenme ve biyomedikal bilişim gibi birbirinden çok farklı alanlarda hızlı ilerlemelere öncülük etti. Üstelik derin öğrenmenin pratik öneme sahip bu kadar çok görevdeki başarısı, kuramsal makine öğrenmesi ve istatistikteki gelişmeleri bile hızlandırdı. Elde edilen bu ilerlemelerle artık her zamankinden daha yüksek otonomiyle kendi kendine giden otomobiller (her ne kadar bazı şirketlerin sizi inandırmak isteyeceğinden daha az otonom olsalar da), açıklayıcı sorular sorarak kodlardaki hataları ayıklayan diyalog sistemleri ve bir zamanlar on yıllar uzakta olduğu düşünülen bir başarıya imza atarak Go gibi masa oyunlarında dünyanın en iyi insan oyuncularını yenen yazılım etmenleri geliştirebiliyoruz. Bu araçlar şimdiden endüstri ve toplum üzerinde giderek genişleyen bir etki yaratıyor; filmlerin yapım biçimini ve hastalıkların tanı yöntemlerini değiştiriyor, astrofizikten iklim modellemesine, hava durumu tahmininden biyomedikale kadar temel bilimlerde büyüyen bir rol oynuyor.

<!--en:7fd586dc-->
*Aston Zhang, Zach Lipton, Mu Li ve Alex Smola, 2021*

<!--en:c9dfe567-->
## Bu Kitap Hakkında

<!--en:6e4bdc5c-->
Bu kitap, size *kavramları*, *bağlamı* ve *kodu* tek bir yerde öğreterek derin öğrenmeyi erişilebilir kılma girişimimizdir.

<!--en:bc1c9331-->
### Kod, Matematik ve HTML'yi Birleştiren Tek Bir Ortam

<!--en:67f95cfd-->
Herhangi bir bilişim teknolojisinin tam etkisine ulaşabilmesi için iyi anlaşılması, iyi belgelenmesi ve olgun, bakımı iyi yapılan araçlarla desteklenmesi gerekir. Temel fikirler açıkça damıtılmalı ve yeni uygulayıcıların güncel düzeye gelmesi için gereken süre en aza indirilmelidir. Olgun kütüphaneler yaygın görevleri otomatikleştirmeli ve örnek kodlar uygulayıcıların standart modelleri kendi gereksinimlerine uyacak biçimde değiştirmesini, uygulamasını ve genişletmesini kolaylaştırmalıdır.

<!--en:d078b25b-->
Dinamik web uygulamaları bu duruma açık bir koşutluk sunar. Amazon gibi şirketler 1990'larda veri tabanı güdümlü başarılı web uygulamaları geliştirmiş olsa da bu teknolojinin yaratıcı girişimcilere yardımcı olma yönündeki daha geniş potansiyeli, ancak izleyen on yıl içinde güçlü ve iyi belgelenmiş web çerçeveleri ortaya çıktığında açığa kavuştu.

<!--en:765e3149-->
Derin öğrenmenin potansiyelini hayata geçirmek kendine özgü zorluklar barındırır; çünkü tek bir uygulama bile birçok disiplini bir araya getirir. Derin öğrenmeyi uygulamak eşzamanlı olarak şunları anlamayı gerektirir: (i) bir problemi belirli bir biçimde kurgulamanın arkasındaki motivasyonu; (ii) verilen bir modelin matematiksel biçimini; (iii) modeli veriye uyduran optimizasyon algoritmalarını; (iv) modellerimizin görülmemiş verilere ne zaman genelleme yapmasını beklememiz gerektiğini söyleyen istatistiksel ilkeler ile gerçekten genelleme yaptıklarını doğrulamaya yönelik pratik yöntemleri; ve (v) sayısal hesaplama tuzaklarını aşarak ve mevcut donanımdan en yüksek verimi alarak modelleri verimli biçimde eğitmek için gereken mühendislik tekniklerini. Problemleri formüle etmek için gereken eleştirel düşünme becerilerini, onları çözecek matematiği ve bu çözümleri gerçekleştirecek yazılım araçlarını tek bir yerde öğretmek çetin bir sınamadır. Bu kitaptaki amacımız, alanda ilerlemek isteyen uygulayıcıları hızla yetkinleştirecek bütünleşik bir kaynak sunmaktır.

<!--en:d3a46cea-->
Bu kitap projesine başladığımızda hiçbir kaynak aynı anda (i) güncelliğini korumuyor, (ii) modern makine öğrenmesinin genişliğini yeterli teknik derinlikle kapsamıyor ve (iii) bir ders kitabından beklenen titiz anlatımı uygulamalı bir eğitim rehberinden beklenen temiz ve çalıştırılabilir kodla harmanlamıyordu. Blog yazılarına ve GitHub depolarına dağılmış halde belirli bir derin öğrenme çerçevesinin nasıl kullanılacağını (örneğin TensorFlow içinde temel matris hesaplamalarını) veya belirli mimarilerin (LeNet, AlexNet ya da ResNet gibi) nasıl gerçekleştirileceğini gösteren bolca kod örneği bulduk. Ancak bu örnekler genellikle bir yöntemin *nasıl* gerçekleştirileceğini gösterirken belirli algoritmik tasarım tercihlerinin *neden* yapıldığını dışarıda bırakıyordu. [Distill](http://distill.pub) üzerinde veya kişisel bloglarda yayımlanan etkileşimli makaleler seçilmiş konuları görsel olarak inceliyor, ancak alanın yalnızca yalıtılmış köşelerini kapsıyor ve çoğu zaman eşlik eden koddan yoksun kalıyordu. Öte yandan ortaya çıkan derin öğrenme ders kitapları (örneğin derin öğrenmenin temellerini kapsamlı biçimde tarayan :citet:`Goodfellow.Bengio.Courville.2016`) matematiksel açıklamalarını çalışan gerçekleştirimlerle ilişkilendirmiyor, çoğu zaman okurları kuram ile kod arasındaki boşluğu nasıl kapatacakları konusunda belirsizlikte bırakıyordu. Üstelik pek çok öğrenme kaynağı ticari kurs sağlayıcılarının ödeme duvarları ardında kilitli kalıyordu.

<!--en:77f09e2d-->
(i) Herkesin ücretsiz erişebileceği; (ii) uygulamalı bir makine öğrenmesi bilimcisi olma yolunda sıçrama tahtası işlevi görecek kadar teknik derinlik sunan; (iii) okurlara pratikte problemlerin *nasıl* çözüleceğini gösteren çalıştırılabilir kodlar içeren; (iv) hem bizim hem de geniş topluluğun hızlı güncellemelerine olanak tanıyan; ve (v) teknik ayrıntılar ile açık sorular üzerinde etkileşimli fikir alışverişi için bir [tartışma forumu](https://d2l.discourse.group/c/5) ile tamamlanan bir kaynak oluşturmak üzere yola çıktık.

<!--en:2fdf61b3-->
Bu hedefler çoğu zaman birbiriyle çelişiyordu. Denklemler, teoremler ve atıflar en iyi LaTeX ile yazılır ve dizilir. Kod en doğal biçimde Python ile ifade edilir. Web sayfaları ise doğal olarak HTML ve JavaScript ortamında yaşar. Ayrıca içeriğin çalıştırılabilir not defterleri, basılı bir kitap, indirilebilir bir PDF ve etkileşimli bir web sitesi olarak eşit ölçüde erişilebilir olmasını istiyorduk. Mevcut hiçbir yayıncılık iş akışı tüm bu talepleri karşılamadığından kendi iş akışımızı bir araya getirdik (:numref:`sec_how_to_contribute`). Kaynak kodu barındırmak ve topluluk katkılarını eşgüdümlemek için GitHub; düz metin, denklem ve kodu harmanlayan ve içinden Jupyter not defterlerinin otomatik üretildiği tek kaynak biçimi olarak Markdown; derleme motorumuz olarak Quarto; tartışma platformumuz olarak ise Discourse üzerinde karar kıldık. Hiçbir sistem kusursuz olmasa da bu tercihler birbiriyle yarışan gereksinimler arasında etkili bir denge kurar. *Dive into Deep Learning* kitabının böylesine bütünleşik bir iş akışıyla yayımlanan ilk kitap olduğuna inanıyoruz.

<!--en:27b0d331-->
### Yaparak Öğrenme

<!--en:cdf06e42-->
Birçok ders kitabı kavramları katı bir sırayla sunar ve bir sonrakine geçmeden önce her konuyu en ince ayrıntısına kadar işler. Örneğin :citet:`Bishop.2006` imzalı klasik ders kitabı her konuyu öylesine kapsamlı ele alır ki yalnızca doğrusal regresyon bölümüne ulaşmak bile ciddi bir çaba yatırımı gerektirir. Uzmanlar bu kitaba tam da bu kapsamlılığı nedeniyle değer verse de söz konusu yapı yeni başlayanlar için bir giriş metni olarak erişilebilirliğini sınırlar.

<!--en:6dc8f980-->
Bu kitapta kavramların çoğunu *tam zamanında* öğretiyoruz. Başka bir deyişle, yeni fikirlerle tam da somut ve pratik bir hedefi gerçekleştirmek için onlara ihtiyaç duyulduğu anda karşılaşırsınız. Doğrusal cebir ve olasılık gibi temel ön bilgilere kısa bir açılış bölümü ayırsak ve daha derin çalışma için kapsamlı bir matematik eki sunsak da daha soyut kuramlar hakkında kaygılanmadan önce çalışan ilk modelinizi eğitmenin tatminini yaşamanızı istiyoruz.

<!--en:2c6f7130-->
Temel matematiksel altyapıda hızlandırılmış bir giriş sunan birkaç ön bilgi not defteri dışında, izleyen her bölüm gerçek veri kümeleri üzerinde kendi içinde bütünlüklü çalışan örneklerle birlikte yönetilebilir sayıda yeni kavram tanıtır. Bu yaklaşım organizasyonel bir güçlük doğurdu: bazı modeller mantıksal olarak tek bir not defterinde gruplanabilirken, diğer fikirler en iyi biçimde birkaç modeli art arda çalıştırarak öğretilir. Yine de *bir çalışan örnek, bir not defteri* ilkesine bağlı kalmak büyük bir pratik avantaj sunar: doğrudan kodumuzun üzerine inşa ederek kendi araştırma veya mühendislik projelerinizi başlatmanızı olabildiğince kolaylaştırır. Bir not defterini kopyalayıp değiştirmeye başlamanız yeterlidir.

<!--en:9e130586-->
Kitap boyunca çalıştırılabilir kodu gerektikçe kuramsal arka planla iç içe sunuyoruz. Kural olarak, bir aracın nasıl çalıştığına dair her ayrıntıyı açıklamadan önce o aracı elinize verme yönünde tercih kullanıyor ve onu çalışırken gördükten sonra daha derin arka planı tamamlıyoruz. Örneğin *stokastik gradyan inişi* yöntemini neden bu kadar etkili çalıştığını analiz etmeden çok önce ilk modelleri eğitmek için kullanıyoruz. Bu yaklaşım, yol boyunca pedagojik tercihlerimizin birkaçına güvenmenizi istemek gibi mütevazı bir bedel karşılığında uygulayıcılara problemleri hızla çözmek için ihtiyaç duydukları araçları sunar.

<!--en:9087e740-->
Ayrıca temel derin öğrenme kavramlarını sıfırdan öğretiyoruz. Çoğu zaman modern derin öğrenme çerçevelerinin normalde kullanıcılardan gizlediği ince model ayrıntılarına kaputun altına inerek bakıyoruz. Bu durum özellikle bir katmanın, bir kayıp fonksiyonunun veya bir optimize edicinin içinde olup biten her şeyi anlamanızı istediğimiz temel bölümlerde öne çıkar. Bu durumlarda düzenli olarak iki gerçekleştirimi yan yana sunarız: ilki yalnızca temel tensör işlemlerine ve otomatik türev almaya dayanan sıfırdan oluşturulmuş bir sürüm, ikincisi ise bir derin öğrenme çerçevesinin üst düzey API'leriyle yazılmış özlü bir sürüm. Bir bileşenin en temelden nasıl çalıştığını açıkladıktan sonra, izleyen bölümlerde onun üst düzey çerçeve gerçekleştirimine dayanırız.

<!--en:02bb71cd-->
### İçerik ve Yapı

<!--en:c15a8c5a-->
Kitap üç kısa giriş bölümüyle açılır: :numref:`chap_installation` kodu çalıştırmak için bir ortam kurulumunu adım adım anlatır, :numref:`chap_notation` matematiksel gösterim kurallarımızı özetler ve :numref:`chap_introduction` derin öğrenme alanının genel görünümünü inceler. Kitabın geri kalanı yedi kısım halinde düzenlenmiştir; Temeller ve İleri Konular adlı iki ana kısım ise :numref:`fig_book_org` içinde haritalanmıştır.

<!--en:eb0b5fab-->
![Kitabın yapısı. Bir bölümden diğerine giden ok, ikincisinin birincisi üzerine inşa edildiğini gösterir; Temeller kısmından İleri Konular kısmına giden ok ise her İleri Konular bölümünün Temeller üzerine kurulduğu anlamına gelir. Dil Modelleri, Görüntü Modelleri ve Arşiv kısımları gösterilmemiştir.](../img/front-book-org.svg)

<!--en:579bc886-->
![Kitabın yapısı. Bir bölümden diğerine giden ok, ikincisinin birincisi üzerine inşa edildiğini gösterir; Temeller kısmından İleri Konular kısmına giden ok ise her İleri Konular bölümünün Temeller üzerine kurulduğu anlamına gelir. Dil Modelleri, Görüntü Modelleri ve Arşiv kısımları gösterilmemiştir.](../img/front-book-org-staging.svg)

<!--en:8d86b3f8-->
* **Temeller**.
:numref:`chap_preliminaries` içinde uygulamalı derin öğrenmenin pratik ön koşullarını hızla kazandırıyoruz: veriyi tensörler olarak saklayıp işlemek, türevleri otomatik olarak hesaplamak ve olasılık ile belirsizlik üzerine akıl yürütmek. Ardından :numref:`chap_regression` ve :numref:`chap_classification`, doğrusal modelleri veriye uydurur ve bu kitaptaki hemen her yöntemin üç temel bileşenini tanıtır: parametreli bir model, modelin hatalarını ölçen bir kayıp fonksiyonu ve bu kaybı azaltan bir optimizasyon algoritması. :numref:`chap_perceptrons`, derin ağlar kurmak üzere gizli katmanlar ekler ve bu kadar çok parametreye sahip modellerin yeni verilere nasıl hâlâ genelleme yapabildiğini sorgular. :numref:`chap_computation` ise derin öğrenme yazılımlarının işleyişine döner: modellerin yeniden kullanılabilir modüllerden nasıl birleştirildiği, ilklendiği, kaydedildiği ve GPU'lar üzerinde hızlandırıldığı incelenir. Bu kısmın son üç bölümü alan yapısını doğrudan mimariye yerleştirir: :numref:`chap_cnn` ve :numref:`chap_modern_cnn` kapsamındaki evrişimli sinir ağları (CNN'ler) görüntülerin uzamsal simetrilerinden yararlanırken, :numref:`chap_rnn` içindeki yinelemeli dizi modelleri metin ve zaman serilerinin ardışık sırasını yakalar. İlk beş bölümün sırayla okunması en iyisidir; sonrasında görüntüler ve diziler üzerine olan bölümler birbirinden bağımsız olarak okunabilir.

<!--en:bd4cacde-->
* **İleri Konular**.
Bu bölümler, günümüzde alanın uç noktasında kullanılan mimarileri ve eğitim yöntemlerini geliştirmek üzere Temeller kısmının dayanakları üzerine inşa edilir. Bölümler arasındaki bağımlılıkları gösteren :numref:`fig_book_org` içindeki oklar doğrultusunda birkaç farklı sırayla okunabilirler. Temeller kısmı optimize edicileri, öğrenme oranı çizelgelerini ve yığın büyüklüklerini büyük ölçüde pratik tarifler olarak ele alırken, :numref:`chap_optimization` bunların neden işe yaradığını ve modeller ölçeklendikçe nasıl uyarlanmaları gerektiğini inceler. :numref:`chap_attention`, bir dizideki her konumun diğer herhangi bir konumdan doğrudan bilgi çekmesine olanak tanıyan *dikkat* mekanizmalarını tanıtır; :numref:`chap_transformers` ise bu katmanları modern büyük dil modellerine güç veren Transformer mimarileri halinde üst üste dizer. :numref:`chap_modern_rnn`, sabit boyutlu bir durumu korurken bir dizinin tüm konumları boyunca paralel eğitilebilen durum uzayı modelleri aracılığıyla yinelemeyi yeniden ele alır. :numref:`chap_performance`, çalışma örneği olarak bir Transformer kullanarak tek bir GPU üzerinde ve birden çok GPU genelinde bir eğitim adımının hızını nelerin sınırladığını araştırır. :numref:`chap_reinforcement_learning` ve :numref:`chap_deep_rl`, gözetimli öğrenmeden bir ortamla etkileşim yoluyla ödüllerden öğrenen etmenlere geçiş yapar; sinir ağlarıyla ölçeklendirmeden önce tam olarak çözülebilecek kadar küçük tablo tabanlı problemlerle başlar. Son olarak :numref:`chap_gans` ve :numref:`chap_diffusion` üretici modellemeyi ele alır: ya bir üretici ile bir ayırt edici arasındaki minimaks oyunu yoluyla ya da bir bozulma sürecini yinelemeli biçimde tersine çevirmeyi öğrenerek yeni veriler sentezler.

<!--en:75dc5fa1-->
* **Dil Modelleri ve Görüntü Modelleri**.
[Şu anda hazırlık aşamasında olan Dil Modelleri kısmı, İleri Konular kısmının yöntemlerini modern büyük dil modellerine genişletecektir. Bölümleri hazır olana dek ilk baskının iki doğal dil işleme bölümünü barındırır: sözcük gömmeleri ve BERT ön eğitimi (:numref:`chap_nlp_pretrain`) ile bunların duygu analizi ve doğal dil çıkarımına uygulanması (:numref:`chap_nlp_app`).]{.content-hidden when-profile="staging"}[Şu anda hazırlık aşamasında olan Dil Modelleri kısmı, İleri Konular kısmının yöntemlerini modern büyük dil modellerine genişletir: kodlayıcılar, gömmeler ve erişim (:numref:`chap_lm_encoders`), ön eğitim (:numref:`chap_lm_pretraining`), ince ayar (:numref:`chap_lm_finetuning`), tercihler ve doğrulanabilir ödüller yoluyla hizalama (:numref:`chap_lm_rl`), etmenler (:numref:`chap_lm_agents`) ve verimli sunum (:numref:`chap_lm_serving`).]{.content-visible when-profile="staging"} Görüntü Modelleri kısmı (:numref:`chap_cv`) nesne algılama, anlamsal bölütleme ve sinirsel biçem aktarımını kapsar; ilk baskıdan taşınmıştır ve yakında yeniden yazılması planlanıyor.

<!--en:2f126fdd-->
* **Derin Öğrenme İçin Matematik**.
Bu ek, ana metnin altında yatan matematiksel temelleri geliştirir. Ana bölümler her matematiksel sonucu sezgisel açıklamasıyla birlikte ortaya koyarken tam ispatlar, türetimler ve daha derin bağlam için buraya işaret eder. :numref:`chap_mdl-linear-algebra` geometrik izdüşümleri, özayrışımları ve tekil değer ayrışımını kapsar; :numref:`chap_mdl-calculus` çok değişkenli türevleri, gradyanları ve otomatik türev almanın işleyişini geliştirir. :numref:`chap_mdl-optimization`, eğriliğin öğrenme oranına neden bir üst sınır koyduğu gibi :numref:`chap_optimization` içinde gözlemlenen deneysel davranışların arkasındaki kuramsal güvenceleri sağlar. :numref:`chap_mdl-probability-statistics` istatistiksel tahmin, Bayesçi çıkarım ve genelleme sınırlarını ele alır; :numref:`chap_mdl-information-theory` çapraz entropinin neyi ölçtüğünü ve olasılık dağılımlarının ıraksamalar ile optimal taşıma yoluyla nasıl karşılaştırılabileceğini açıklar; :numref:`chap_mdl-dynamics` ise difüzyon ve akış tabanlı üretici modellerin arkasındaki diferansiyel denklemleri ve stokastik süreçleri geliştirir. Bir konuya halihazırda hâkim olan okurlar ilgili bölümü atlayabilir veya başvuru kaynağı olarak kullanabilir; diğer herkes için bu ek kendi içinde bütünlüklü bir giriş ders kitabı işlevi görecek şekilde tasarlanmıştır.

<!--en:344d1818-->
* **Derin Öğrenme İçin Araçlar**.
:numref:`chap_appendix_tools` pratik mühendislik iş akışlarını kapsar: kitabın not defterlerini yerel ortamda veya barındırılan bulut ortamlarında çalıştırmak, GPU donanımını seçip sağlamak, dağıtık eğitimi ölçeklendirmek, modelleri üretim ortamında sunmak ve bu kitaba katkıda bulunmak. Ayrıca `d2l` kütüphanesi için API başvuru kılavuzunu sunar (:numref:`sec_d2l`).

<!--en:3c985ab8-->
* **Arşiv**.
Son kısım, ilk baskıdan kalan ve bu baskıda artık aktif biçimde genişletilmeyen bölümleri koruyarak Gauss süreçlerini, hiperparametre optimizasyonunu ve öneri sistemlerini kapsar (:numref:`chap_gp` ile :numref:`chap_recsys` arası).

<!--en:96104f9f-->
### Kod

<!--en:b3a3b264-->
Bu kitabın çoğu bölümü çalıştırılabilir kod içerir. Derin öğrenmedeki birçok temel sezginin en iyi uygulamalı deneylerle, yani kodu küçük şekillerde değiştirip sonuçların nasıl değiştiğini gözlemleyerek geliştiğine inanıyoruz. İdeal olarak kapsayıcı bir matematiksel kuram her mimari veya hiperparametre ayarlamasının nasıl davranacağını bize önceden söylerdi. Ancak pratikte derin öğrenme uygulayıcıları çoğu zaman biçimsel kuramın önünde hareket etmek zorundadır. Hızlı ilerlemeye karşın pek çok tekniğin etkinliğine ilişkin eksiksiz kuramsal açıklamalar hâlâ tam olarak bulunabilmiş değildir: yüksek derecede doğrusal olmayan ağları nitelendirmek için gereken matematik çetindir, genelleme çoğu zaman basit biçimselleştirmeye direnen gerçek dünya verilerinin yapısal özelliklerine bağlıdır ve modern mimarilere yönelik sistematik kuramsal araştırmalar deneysel keşiflere henüz yetişmeye çalışıyor. Derin öğrenme kuramı olgunlaştıkça bu kitabın gelecek baskılarına daha derin biçimsel içgörüler katmayı sabırsızlıkla bekliyoruz.

<!--en:c86f10a2-->
Kodlarımız, her biri kendi etkileşimli sekmesinde sunulan en fazla dört derin öğrenme çerçevesinde sağlanır. Temeller kısmı ve Derin Öğrenme İçin Matematik eki PyTorch, JAX, TensorFlow ve MXNet ile gerçekleştirilirken, İleri Konular kısmı PyTorch ve JAX ile gerçekleştirilmiştir. :numref:`chap_installation` bir çerçeve seçmenize ve çalışma ortamı kurmanıza yardımcı olur. Her not defteri, :numref:`sec_preamble` içinde açıklanan ortak içe aktarımlardan oluşan standart bir hücreyle başlar. Metnin odağını korumak için bu başlangıç hücresini yalnızca orada bir kez gösteriyor ve sonraki bölümlerin doğrudan eldeki konuyla ilgili koda geçmesine olanak tanıyoruz.

<!--en:bb3d4b26-->
Bölümler arasında kalıp kodları tekrarlamaktan kaçınmak için yeniden kullanılabilir fonksiyonları ve sınıfları hafif `d2l` kütüphanesinde topluyoruz. Kitap boyunca `#@save` ile işaretlenen kod blokları (yardımcı fonksiyonlar, temel sınıflar veya standart içe aktarımlar gibi) metin içinde bir kez tanımlanıp açıklanır ve eşzamanlı olarak `d2l` paketine kaydedilir; böylece sonraki bölümler bunları doğrudan `d2l` üzerinden çağırabilir. Bu fonksiyon ve sınıfların tam listesi :numref:`sec_d2l` içinde yer alır. `d2l` kütüphanesinin çerçeveden bağımsız çekirdeği yalnızca aşağıdaki standart Python içe aktarımlarını gerektirir:

<!--en:4b9cff6b-->
Bu kitabın MXNet sürümünü okuyorsunuz. MXNet gerçekleştirimleri Temeller kısmı ve Derin Öğrenme İçin Matematik eki için mevcuttur. :numref:`chap_optimization` ile başlayan İleri Konular kısmı PyTorch ve JAX ile gerçekleştirilmiştir; dolayısıyla ileri düzey bölümleri okurken bu iki sekmeden birine geçebilirsiniz. MXNet kodunu, :numref:`chap_installation` içindeki ortam yapılandırmasında sabitlenen MXNet 2.0 derlemesini kullanarak çalıştırıyoruz; sürüm uyumsuzluklarıyla karşılaşırsanız lütfen bu sabitlenmiş ortamı kullanın. `d2l` kütüphanesinin MXNet arka ucu aşağıdaki içe aktarımları ekler:

<!--en:d3fadea1-->
Bu kitabın her bölümde gerçekleştirimler sunan PyTorch sürümünü okuyorsunuz. Kodu, :numref:`chap_installation` içindeki ortam yapılandırmasında sabitlenen PyTorch sürümünü kullanarak çalıştırıyoruz. Derin öğrenme çerçeveleri hızla geliştiğinden, daha yeni bir sürümle herhangi bir uyumsuzlukla karşılaşırsanız bu sabitlenmiş ortamı kullanmanızı öneririz. `d2l` kütüphanesinin PyTorch arka ucu aşağıdaki içe aktarımları ekler:

<!--en:6a407cc8-->
Bu kitabın TensorFlow sürümünü okuyorsunuz. TensorFlow gerçekleştirimleri Temeller kısmı ve Derin Öğrenme İçin Matematik eki için mevcuttur. :numref:`chap_optimization` ile başlayan İleri Konular kısmı PyTorch ve JAX ile gerçekleştirilmiştir; dolayısıyla ileri düzey bölümleri okurken bu iki sekmeden birine geçebilirsiniz. Kodu, :numref:`chap_installation` içindeki ortam yapılandırmasında sabitlenen TensorFlow sürümünü kullanarak çalıştırıyoruz; derin öğrenme çerçeveleri hızla geliştiğinden, daha yeni bir sürümle herhangi bir uyumsuzlukla karşılaşırsanız bu sabitlenmiş ortamı kullanmanızı öneririz. `d2l` kütüphanesinin TensorFlow arka ucu aşağıdaki içe aktarımları ekler:

<!--en:25e699d6-->
Bu kitabın Temeller kısmı, İleri Konular kısmı ve Derin Öğrenme İçin Matematik eki için gerçekleştirimler sunan JAX sürümünü okuyorsunuz. JAX, saf sayısal Python fonksiyonlarını dönüştürerek (otomatik türevlerini alarak, derleyerek ve vektörleştirerek) çalışır. Kitap boyunca sinir ağı modellerini Flax kütüphanesinin `nnx` modülünü kullanarak tanımlıyor ve Optax içindeki optimize edicilerle eğitiyoruz. Kodu, :numref:`chap_installation` içindeki ortam yapılandırmasında sabitlenen JAX ekosistemi sürümlerini kullanarak çalıştırıyoruz; bu kütüphaneler hızla geliştiğinden, daha yeni bir sürümle herhangi bir uyumsuzlukla karşılaşırsanız bu sabitlenmiş ortamı kullanmanızı öneririz. `d2l` kütüphanesinin JAX arka ucu aşağıdaki içe aktarımları ekler:

<!--en:3b7e757c-->
### Hedef Kitle

<!--en:3d43c720-->
Bu kitap, modern derin öğrenmeyi sağlam ve uygulamalı biçimde kavramak isteyen lisans ve lisansüstü öğrencileri, yazılım mühendisleri ve araştırmacılar için yazılmıştır. Her kavramı en temelden geliştirdiğimiz için derin öğrenme veya makine öğrenmesi konusunda önceden bir altyapı gerekmez. Derin öğrenme yöntemlerini eksiksiz açıklamak hem matematik hem de programlama gerektirir; ancak doğrusal cebir, kalkülüs, olasılık ve Python konularında yalnızca mütevazı bir temel varsayıyoruz. Matematiksel ön koşullardan herhangi birinde bilgilerinizi tazelemeye ihtiyaç duyarsanız ya da kuramı daha derinlemesine incelemek isterseniz [Derin Öğrenme İçin Matematik](../chapter_mathematics-for-deep-learning/index.qmd) eki bu kitapta kullanılan matematiğin neredeyse tamamını kapsar. Ana bölümlerde biçimsel matematiksel genellikten ziyade açık sezgiye ve temel fikirlere tutarlı biçimde öncelik veriyoruz.

<!--en:ab2899ee-->
Matematiksel temellerde daha da ileri gitmek isterseniz birkaç klasik eseri içtenlikle öneririz: :citet:`Bollobas.1999` imzalı *Linear Analysis* doğrusal cebir ve fonksiyonel analizi derinlemesine ele alır; *All of Statistics* :cite:`Wasserman.2013` istatistiksel çıkarıma özlü ve berrak bir giriş sunar; Joe Blitzstein'ın olasılık üzerine yazdığı [ders kitabı](https://www.amazon.com/Introduction-Probability-Chapman-Statistical-Science/dp/1138369918) ve [dersi](https://projects.iq.harvard.edu/stat110/home) ise birer pedagojik başyapıttır. Son olarak Python'da yeniyseniz koda dalmadan önce etkileşimli bir [Python eğitimini](http://learnpython.org/) tamamlamanızı öneririz.

<!--en:334b5836-->
### Not Defterleri, Web Sitesi, GitHub ve Forum

<!--en:1cb5fffd-->
Bu kitabın çalıştırılabilir tüm not defterleri [D2L.ai web sitesinden](https://d2l.ai) ve [GitHub depomuzdan](https://github.com/smolix/d2l-neu) indirilebilir. Ayrıca [d2l.discourse.group](https://d2l.discourse.group/c/5) adresinde etkin bir topluluk tartışma forumu barındırıyoruz; kitabın herhangi bir bölümü hakkında sorularınız olduğunda not defterinin en altında ilgili tartışma konusuna doğrudan bir bağlantı bulacaksınız.

<!--en:37aeb2c1-->
## Teşekkür

<!--en:2ea4ef65-->
Hem İngilizce hem de Çince baskılara katkıda bulunan yüzlerce kişiye minnettarız. İçeriğin iyileştirilmesine yardımcı oldular ve değerli geri bildirimler sundular. Bu kitap başlangıçta birincil çerçeve olarak MXNet ile gerçekleştirilmişti. Daha önceki MXNet kodunun büyük bir bölümünü sırasıyla PyTorch ve TensorFlow gerçekleştirimlerine uyarladıkları için Anirudh Dagar ve Yuan Tang'a teşekkür ederiz. Temmuz 2021'den bu yana bu kitabı birincil çerçeve olarak PyTorch'u seçerek PyTorch, MXNet ve TensorFlow ortamlarında yeniden tasarladık ve yeniden gerçekleştirdik. Daha güncel PyTorch kodunun büyük bölümünü JAX gerçekleştirimlerine uyarladığı için Anirudh Dagar'a teşekkür ederiz. Çince baskıda daha güncel PyTorch kodunun büyük bölümünü PaddlePaddle gerçekleştirimlerine uyarladıkları için Baidu ekibinden Gaosheng Wu, Liujun Hu, Ge Zhang ve Jiehang Xie'ye teşekkür ederiz. Yayınevinin LaTeX biçemini PDF derleme sürecine entegre ettiği için Shuai Zhang'a teşekkür ederiz.

<!--en:5a5a5764-->
GitHub üzerinde ilk baskıyı herkes için daha iyi hale getiren tüm katkıda bulunanlara teşekkür ederiz. GitHub kimlikleri veya adları (belirli bir sıra olmaksızın) şöyledir:
alxnorden, avinashingit, bowen0701, brettkoonce, Chaitanya Prakash Bapat,
cryptonaut, Davide Fiocco, edgarroman, gkutiel, John Mitro, Liang Pu,
Rahul Agarwal, Mohamed Ali Jamaoui, Michael (Stu) Stewart, Mike Müller,
NRauschmayr, Prakhar Srivastav, sad-, sfermigier, Sheng Zha, sundeepteki,
topecongiro, tpdi, vermicelli, Vishaal Kapoor, Vishwesh Ravi Shrimali, YaYaB, Yuhong Chen,
Evgeniy Smirnov, lgov, Simon Corston-Oliver, Igor Dzreyev, Ha Nguyen, pmuens,
Andrei Lukovenko, senorcinco, vfdev-5, dsweet, Mohammad Mahdi Rahimi, Abhishek Gupta,
uwsd, DomKM, Lisa Oakley, Bowen Li, Aarush Ahuja, Prasanth Buddareddygari, brianhendee,
mani2106, mtn, lkevinzc, caojilin, Lakshya, Fiete Lüer, Surbhi Vijayvargeeya,
Muhyun Kim, dennismalmgren, adursun, Anirudh Dagar, liqingnz, Pedro Larroy,
lgov, ati-ozgur, Jun Wu, Matthias Blume, Lin Yuan, geogunow, Josh Gardner,
Maximilian Böther, Rakib Islam, Leonard Lausen, Abhinav Upadhyay, rongruosong,
Steve Sedlmeyer, Ruslan Baratov, Rafael Schlatter, liusy182, Giannis Pappas,
ati-ozgur, qbaza, dchoi77, Adam Gerson, Phuc Le, Mark Atwood, christabella, vn09,
Haibin Lin, jjangga0214, RichyChen, noelo, hansent, Giel Dops, dvincent1337, WhiteD3vil,
Peter Kulits, codypenta, joseppinilla, ahmaurya, karolszk, heytitle, Peter Goetz, rigtorp,
Tiep Vu, sfilip, mlxd, Kale-ab Tessera, Sanjar Adilov, MatteoFerrara, hsneto,
Katarzyna Biesialska, Gregory Bruss, Duy–Thanh Doan, paulaurel, graytowne, Duc Pham,
sl7423, Jaedong Hwang, Yida Wang, cys4, clhm, Jean Kaddour, austinmw, trebeljahr, tbaums,
Cuong V. Nguyen, pavelkomarov, vzlamal, NotAnotherSystem, J-Arun-Mani, jancio, eldarkurtic,
the-great-shazbot, doctorcolossus, gducharme, cclauss, Daniel-Mietchen, hoonose, biagiom,
abhinavsp0730, jonathanhrandall, ysraell, Nodar Okroshiashvili, UgurKap, Jiyang Kang,
StevenJokes, Tomer Kaftan, liweiwp, netyster, ypandya, NishantTharani, heiligerl, SportsTHU,
Hoa Nguyen, manuel-arno-korfmann-webentwicklung, aterzis-personal, nxby, Xiaoting He, Josiah Yoder,
mathresearch, mzz2017, jroberayalas, iluu, ghejc, BSharmi, vkramdev, simonwardjones, LakshKD,
TalNeoran, djliden, Nikhil95, Oren Barkan, guoweis, haozhu233, pratikhack, Yue Ying, tayfununal,
steinsag, charleybeller, Andrew Lumsdaine, Jiekui Zhang, Deepak Pathak, Florian Donhauser, Tim Gates,
Adriaan Tijsseling, Ron Medina, Gaurav Saha, Murat Semerci, Lei Mao, Levi McClenny, Joshua Broyde,
jake221, jonbally, zyhazwraith, Brian Pulfer, Nick Tomasino, Lefan Zhang, Hongshen Yang, Vinney Cavallo,
yuntai, Yuanxiang Zhu, amarazov, pasricha, Ben Greenawald, Shivam Upadhyay, Quanshangze Du, Biswajit Sahoo,
Parthe Pandit, Ishan Kumar, HomunculusK, Lane Schwartz, varadgunjal, Jason Wiener, Armin Gholampoor,
Shreshtha13, eigen-arnav, Hyeonggyu Kim, EmilyOng, Bálint Mucsányi, Chase DuBois, Juntian Tao,
Wenxiang Xu, Lifu Huang, filevich, quake2005, nils-werner, Yiming Li, Marsel Khisamutdinov,
Francesco "Fuma" Fumagalli, Peilin Sun, Vincent Gurgul, qingfengtommy, Janmey Shukla, Mo Shan,
Kaan Sancak, regob, AlexSauer, Gopalakrishna Ramachandra, Tobias Uelwer, Chao Wang, Tian Cao,
Nicolas Corthorn, akash5474, kxxt, zxydi1992, Jacob Britton, Shuangchi He, zhmou, krahets, Jie-Han Chen,
Atishay Garg, Marcel Flygare, adtygan, Nik Vaessen, bolded, Louis Schlessinger, Balaji Varatharajan,
atgctg, Kaixin Li, Victor Barbaros, Riccardo Musto, Elizabeth Ho, azimjonn, Guilherme Miotto, Alessandro Finamore,
Joji Joseph, Anthony Biel, Zeming Zhao, shjustinbaek, gab-chen, nantekoto, Yutaro Nishiyama, Oren Amsalem,
Tian-MaoMao, Amin Allahyar, Gijs van Tulder, Mikhail Berkov, iamorphen, Matthew Caseres, Andrew Walsh,
pggPL, RohanKarthikeyan, Ryan Choi ve Likun Lei.

<!--en:0bec82b4-->
Bu kitabın yazımındaki cömert destekleri için başta Wen-Ming Ye, George Karypis, Swami Sivasubramanian, Peter DeSantis, Adam Selipsky ve Andrew Jassy olmak üzere Amazon Web Services ekibine teşekkür ederiz. Ayrılan zaman, kaynaklar, meslektaşlarla yapılan tartışmalar ve sürekli teşvik olmasaydı bu kitap ortaya çıkamazdı. Kitabın yayıma hazırlanması sürecinde Cambridge University Press mükemmel bir destek sundu. Görevlendirici editörümüz David Tranah'a yardımları ve profesyonelliği için teşekkür ederiz.

<!--en:dc84a00f-->
### İkinci Baskıya Katkıda Bulunanlar

<!--en:3945e89f-->
Ayrıca son dört yıl boyunca GitHub ve tartışma forumu üzerinden dizgi hatalarını bildiren, matematiksel ve pedagojik açıklamalar öneren, bozuk bağlantıları ve kod hatalarını düzelten veya çekme istekleriyle katkıda bulunan pek çok topluluk üyesine minnettarız; bunların arasında şu isimler yer alır: Abhishek Gupta (\@abhishek-gupta2707), Akshaya Bali (\@akshayabali), Alankrit (\@alankrit02), Alexhead (\@Alexhead), Amirhossein (\@amirhosein-mesbah), Andrey (\@v4lproik), Andrii Oriekhov (\@andriyor), Ankit Kumar Singh (\@ankitkumarsingh19091995), Ashwinpathak20 (\@ashwinpathak20), Avinash (\@avinashscs), Baptiste (\@baptiste-pasquier), Basti564 (\@Basti564), Berke (\@berkeoral), Bhavesh Laddagiri (\@bhaveshladdagiri), Bjoernenz (\@bjoernenz), Brian Bartoldson (\@bartoldson), Catalin (\@catalin-sipos), Chaitanya (\@chaitanyab2001), Cuong V. Nguyen (\@ncv), Daniel (\@dakenf), Daniel (\@dani2442), Danishjeet Singh (\@danishjeet), dark_master (\@Dark_Master), Dd3607 (\@Dd3607), Denis Kazakov (\@Denis-Kazakov), Dilip (\@DilipSCU), doc_karl (\@Doc_Karl), DomonkosNagy (\@DomonkosNagy), Dongryeol Lee (\@dongryeol-lee), Dr.rer.nat (\@Dr.rer.nat), Duc (\@nguyenduc1102), Ebad Sayed (\@ebadsayed), Elvis (\@elvisesp), Emmett (\@emmett9001), EnesBerkSak (\@EnesBerkSak), Eurus (\@Eurus-Holmes), Evan (\@evanmiller), Evgenii (\@kaiser179), Fardin (\@fardinabbasi), Fenilgandhi (\@fenilgandhi), Fredrick (\@FriskyFred), Fzyzcjy (\@fzyzcjy), Georgy (\@goshik92), Glenn (\@glennmatlin), GoodMan (\@GoodMan666), Hannes (\@hannesdornbusch), Haocong Wang (\@HaocongWang), HappyB1rd (\@HappyB1rd), Harsh (\@Harsh8604), HenryJia (\@HenryJia), Himanshu (\@himanshurawlani), HyeongjinKim (\@HyeongjinKim), Inaki (\@InakiLPP), James (\@james-Howard), Jayanth (\@jayanthjayanth), Jcbl1 (\@jcbl1), Jiawei He (\@h-jiawei), Jinyang (\@jinyangyuan), Joe (\@joekakone), Jon (\@jontonsoup4), Jonathan (\@JonathanRayner), Juanlu (\@Juanlu001), Juha (\@kamiju), kishan_kc (\@Kishan_KC), L. Jia (\@L.Jia), Legin (\@Legin2022), Lieven (\@lievengovaerts), Lin (\@Lin13579), Lockon (\@Lockon007), Lorenzoh (\@lorenzoh), Luohao (\@luohao-brian), Mahmood (\@mahmood-taghavi), Manimaran (\@Manimaran-T), Marc (\@MarcBresson), Mark (\@Mark1001), Martin (\@mjirik), Matthieu (\@matthieubulte), Mhamed (\@mhamedbenhadj), Michael (\@michael-fonder), Mieszko (\@Mieszko4), Minato (\@Minato-namikaze), Moises (\@moises-b2), MrDiver (\@MrDiver), Noam (\@noamgot), Notplus (\@notplus), OvO (\@OvO), Pan (\@pan-x-c), Phumtawan (\@Phumtawan), Piotrek (\@piotrek-k), prajwal_pitlehra (\@Prajwal_Pitlehra), Qaq (\@qaq), Ranis (\@ranisalt), Robert (\@robert-abc), Saketh (\@sakethram), Sam (\@SamFancher), Satvik (\@Satvik-Garg), Sepehr (\@sepehr-gh), Sepehr (\@sepehrnoey), Shichao (\@shichaoy), Shiva (\@shiva-sankaran), Smsxgz (\@smsxgz), Sravan (\@sravan-s), Stest2012 (\@stest2012), Tirth (\@Tirth27), Tushar (\@tusharmaurya), Verify (\@verify-code), Victor (\@victor-iyi), Wj (\@wj-Mcat), Xinyu (\@xinyu-dev) ve Yibo (\@yibotongxue).

<!--en:dcd4d01d-->
Forum ve kod deposundaki etkin katılımları, geri bildirimleri ve teknik tartışmaları için aşağıdaki okurlara da teşekkür ederiz:

<!--en:51702d68-->
Amritansh (\@Amritansh), Angad (\@Angad_Sandhu), anh_tuan_bui (\@Anh_Tuan_Bui), arijit_das (\@Arijit_Das), Artyom (\@artyompal), carlos_arriaga (\@Carlos_Arriaga), Daniel, David (\@d_c), Fan (\@Fan_Gu), Hanker (\@Hanker), Igor (\@igormorgado), Jeet (\@Jeet), Jonathan (\@jonathan-code-r), mahmoud_taha (\@Mahmoud_Taha), Marios (\@marios_g), Mark (\@Mark_Hall), max_ah (\@Max_Ah), Maxe (\@Maxe), Mugen (\@Mugen), Nishant (\@Nishant_Thakur), Porter (\@Porter), Raj (\@Raj), Rling (\@Rling) ve Sansui (\@Sansui).

<!--en:dda32b61-->
[Tartışmalar](https://d2l.discourse.group/t/18)

<!--en:db81ad28-->
[Tartışmalar](https://d2l.discourse.group/t/20)

<!--en:dedd2dcd-->
[Tartışmalar](https://d2l.discourse.group/t/186)

<!--en:ef35fe23-->
[Tartışmalar](https://d2l.discourse.group/t/17963)

<!--en:473ac740-->
::: {.slide title="D2L Kod Temeli"}

<!--en:e6227312-->
D2L not defterleri, `d2l` paketindeki ortak içe aktarımları ve yardımcı fonksiyonları kullanır. `#@save` ile işaretlenen bloklar bu pakete aktarılır; böylece sonraki not defterleri kurulum kodunu tekrarlamak yerine modellere odaklanabilir. Kütüphanenin başlığı, modülün `d2l` adına bağlandığı içe aktarımlardan ibarettir:

<!--en:2cd285c2-->
::: {.slide title="Çerçeveye Özgü İçe Aktarımlar"}

<!--en:c01956d1-->
Her arka uç sekmesi kitap boyunca kullanılan tensör kütüphanesini, sinir ağı katmanlarını, veri dönüşümlerini ve yardımcı araçları içe aktarır. Açık `d2l` ad alanı tutarlı kalırken gerçekleştirim sekmeye göre değişir.

<!--en:6a7286e9-->
::: {.slide title="Sonraki Not Defterleri Nasıl Okunur?"}

<!--en:7b48f6d3-->
- `#@save`, kodun yeniden kullanılabilir `d2l` kütüphanesinin bir parçası haline geldiği anlamına gelir.

<!--en:761e50f3-->
- `#@tab`, MXNet, PyTorch, TensorFlow veya JAX için arka uca özgü kodu işaretler.

<!--en:1af7d3e0-->
- Çoğu bölüm algoritmaları öğretir; bu önsöz ise ortak adların ve içe aktarımların nereden geldiğini açıklar.
