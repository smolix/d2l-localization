<!--en:b8374a83-->
# Donanım

<!--en:6865db47-->
Çoğu okur bu kitabın not defterlerini elinin altında hangi GPU varsa onda çalıştırır: bir dizüstü bilgisayar, barındırılan bir not defteri veya kiralık bir kart. Er ya da geç bir makine satın alıp almamayı ve hangisini alacağını sorar. Kendi belgeleriniz üzerinde 8 milyar parametreli bir dil modeline ince ayar yapmak istediğinizi varsayalım. Bir teknik özellik sayfası onlarca sayı sıralar ve en hızlı görünen kart her zaman modelinizi çalıştırabilecek bir kart değildir.

<!--en:0521de38-->
Böyle bir seçimin neredeyse tamamını üç büyüklük belirler: bellek kapasitesi, bellek bant genişliği ve hesaplama iş hacmi. :numref:`sec_hardware` bu üçünün bir makinenin davranışını nasıl biçimlendirdiğini açıklamıştı; bu bölüm ise ne satın alınması gerektiğini sorar. Yöntem, iş yükünüzü sınırlayan büyüklüğü bulup ondan daha fazlasını satın almaktır. Aşağıdaki makineler ve fiyatlar Kasım 2026 itibarıyla anlık bir görünümdür ve değişecektir; yöntem ise değişmez.

<!--en:a13c92f0-->
**Neyin çalışabileceğini kapasite belirler.** Eğitim; ağırlıkları, bunların gradyanlarını ve optimize edici durumunu bellekte tutar; bu da model boyutunun birkaç katıdır ve :numref:`sec_training_systems` içinde göreceğimiz üzere Dağıtık Veri Paralelliği (DDP) altında GPU'lar arasında kopyalanır ya da Tam Parçalanmış Veri Paralelliği (FSDP) ile Sıfır Yedeklilikli Optimize Edici (ZeRO) altında GPU'lar arasında parçalanır. Belleğe sığmayan bir model, kart ne kadar hızlı olursa olsun çalışamaz. **Bir modelin ne kadar hızlı metin üreteceğini bant genişliği belirler.** Üretilen her yeni belirteç, o belirtecin kullandığı tüm ağırlıkların yanı sıra dikkatin önceki tüm belirteçler için sakladığı anahtar ve değerlerden oluşan anahtar-değer (KV) önbelleğinin okunmasını gerektirir (:numref:`sec_kv-cache` ve sunum ölçeğinde :numref:`sec_model_serving`). Dolayısıyla

<!--en:c85d2288-->
8B modeline ince ayar yapılıp ağırlıkları 4 bite nicemlendiğinde, kısa bir bağlamda belirteç başına yaklaşık 4.5 GB okunur; bu yüzden saniyede 900 GB/s veri akışı sağlayan bir kart saniyede en fazla yaklaşık 200 belirteç üretir. İstemi işleme (*ön doldurma*) ve eğitim ise aynı anda çok sayıda belirteç üzerinde çalışır ve okuduğu her ağırlığı yeniden kullanır; bu nedenle onları sınırlayan şey hesaplama gücüdür. Makineler her eksende, çoğu zaman ters yönlerde olmak üzere bir büyüklük mertebesi farklılık gösterir; dolayısıyla en iyi makine iş yüküne bağlıdır.

<!--en:561b64dc-->
## İş Yükü Gereksinimleri

<!--en:74734a5c-->
Satın alma kararı karttan değil iş yükünden başlar. Eğitim için temel soru tepe belleğin (:numref:`fig_tools_memory_fit`) sığıp sığmadığıdır:

<!--en:d4d68ab5-->
![Adam ile BF16 biçiminde eğitilen 7B bir model için kabaca ölçekli tepe eğitim belleği: gradyanlar, optimize edici durumu ve aktivasyonlar parametrelerin üzerine biner ve toplamın ek pay bırakacak şekilde hızlandırıcı belleğine sığması gerekir.](../img/tools-memory-fit.svg)

<!--en:efd6cea3-->
7B bir modelin tam ince ayarı yaklaşık 86 GiB gerektirir; bu değer tüketici sınıfı herhangi bir kartın kapasitesinden fazladır. QLoRA :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` ağırlıkları dondurur, 4 bit olarak saklar ve yanlarında küçük bağdaştırıcı matrisler eğitir. Aynı işin eğitim durumunu 78 GiB düzeyinden yaklaşık 4 GiB düzeyine indirir; böylece bazı 7B bağdaştırıcı ince ayarları 16 GB'lık bir karta sığar. Çıkarım içinse bu bölümdeki her makineye kod çözme sınırını uyguluyoruz:

<!--en:4dc23cbd-->
Gerçekleşen hız çekirdeklere bağlıdır ancak bu sınır çoğu zaman sıralamayı doğru tahmin eder. DGX Spark ile bir Strix Halo kutusu neredeyse aynı bant genişliğine sahiptir ve benzer hızlarda kod çözer (:numref:`subsec_hardware-buyers-unified`); üstelik Spark yaklaşık iki kat daha pahalı olmasına ve çok daha fazla hesaplama gücüne sahip bulunmasına karşın durum böyledir.

<!--en:2df7f230-->
![Ayrık GPU'lar mütevazı kapasiteyi çok yüksek bant genişliğiyle eşleştirir; birleşik bellekli makineler bu ödünleşimi tersine çevirir. Kiralık bir veri merkezi GPU'su (H100) bant genişliği ekseninin zirvesinde yer alır; listedeki hiçbir seçenek hem kapasitenin hem de bant genişliğinin yüksek olduğu sağ üst köşeye ulaşamaz.](../img/tools-hardware-menu.svg)

<!--en:ec19b250-->
:numref:`fig_tools_hardware_menu` temsilci makineleri bu iki eksene yerleştirir. Makineler iki aile oluşturur: hızlı ama küçük ayrık GPU'lar ile büyük ama yavaş birleşik bellekli sistemler. İş istasyonu sınıfındaki RTX PRO 6000 yüksek bir fiyat karşılığında bu iki aileyi birleştirir.

<!--en:61b85b73-->
## Eğitim İçin Ayrık GPU'lar

<!--en:54a89667-->
Pek çok eğitim ve ince ayar iş yükü için ayrık bir NVIDIA GPU, yüksek bellek bant genişliğinin yanı sıra bu kitaptaki çerçeveleri, FlashAttention çekirdeklerini, nicemleme çekirdeklerini ve kiralık makinelerde yaygın olan CUDA yığınını kapsayan geniş bir yazılım desteği sunar.

<!--en:dbe0cef6-->
### RTX 5070 Ti ve İkinci El RTX 3090

<!--en:af18ceb5-->
İlk eğitim makinesi için alt sınırı bellek kapasitesi belirler. RTX 5070 Ti (896 GB/s hızında 16 GB GDDR7, 300 W) çıkışta 749 ABD doları liste fiyatıyla duyurulmuş ve Kasım 2026 itibarıyla yaklaşık 1100–1300 ABD dolarına satılmıştır. On altı gigabayt, en büyükleri 13 GiB yakınında tepe yapan bu kitaptaki tek GPU'lu tüm not defterlerini çalıştırır ve 7–8B modellerin QLoRA ince ayarlarını barındırır; 12 GB'lık bir kart ise çok daha fazla yapılandırmayı dışarıda bırakır. Bellek fiyatları masaüstü sistemin geri kalanını da şekillendirir: 64 GB DDR5 bellek ABD doları cinsinden yaklaşık 1000–1,200, yani neredeyse ekran kartı kadardır. İkinci el RTX 3090 (936 GB/s hızında 24 GB, yaklaşık 1250–1450 ABD doları) daha fazla belleğe ve benzer bant genişliğine sahiptir; ancak 350 W güç çeker, FP8 ve FP4 tensör çekirdeklerinden yoksundur, garantisi yoktur ve ikinci el fiyatı 2026 boyunca yükselmiştir.

<!--en:59ecdec3-->
### RTX 5090 İş İstasyonu

<!--en:234f8576-->
16 veya 24 GB yetersiz kaldığında masaüstündeki bir sonraki adım 32 GB düzeyidir. RTX 5090 (1.79 TB/s hızında 32 GB GDDR7, 575 W) 1999 ABD doları liste fiyatına sahipti ancak arzın kısıtlı olduğu Kasım 2026 itibarıyla sıfırı yaklaşık 6000–8000 ABD dolarına satılıyordu. En hızlı tüketici kartıdır: bir H100 kartının yaklaşık yarısı kadar bant genişliği, FP8 ve FP4 tensör çekirdekleri, yaklaşık 2B parametreye kadar tam ince ayarlara ve yaklaşık 30B parametreye kadar QLoRA ince ayarlarına yetecek bellek sunar. NVIDIA bu kart için 1000 W sistem gücü şart koşar; kasanın 575 W ısıyı uzaklaştırması ve elektrik hattının tüm sistemi taşıması gerekir. Dengeli bir kurulum (:numref:`fig_tools_workstation`) 16 çekirdekli bir CPU, 64–128 GB RAM ve hızlı NVMe depolama ekleyerek toplamda kabaca 8500–12 500 ABD dolarına ulaşır.

<!--en:540e2451-->
![Dengeli bir iş istasyonu GPU'yu besler, veri ve kontrol noktalarını depolar ve yük altında güç ile soğutmayı sürdürür.](../img/tools-workstation.svg)

<!--en:eccc9f6b-->
Çoğu zaman iki ila dört adet ikinci el 3090 ile kurulan çoklu GPU tüketici sistemleri toplam bellek kapasitesini artırır. Veri paralelliği PCIe üzerinden çalışır; ancak tüketici anakartları tek bir tam bant genişlikli yuva sunduğundan sistem toplayanlar PCIe hatları için Threadripper veya EPYC platformlarını kullanır ve çift güç kaynağı yaygındır. 3090 modelinden bu yana hiçbir tüketici kartında NVLink bulunmadığından iletişim yoğun tensör paralelliği zayıf ölçeklenir. Satın almadan önce çoklu GPU düğümünü kısa süreliğine kiralamak (:numref:`sec_cloud_instances`), ara bağlantı bant genişliğinin iş yükünüzü sınırlayıp sınırlamadığını gösterir.

<!--en:2fa5a551-->
## Çıkarım İçin Birleşik Bellekli Makineler

<!--en:fce9a3be-->
![Ayrık GPU'lar sistem RAM'i ile VRAM arasında kopyalama yapar; birleşik bellekli sistemler tek bir adres uzayını paylaşır ancak kapasite ve bant genişliği birbirinden ayrı kısıtlar olmayı sürdürür.](../img/tools-memory-path.svg)

<!--en:19b5f8b7-->
İkinci bir makine ailesi farklı bir soruya yanıt verir: ne kadar hızlı eğitim yapabileceğinize değil, evde ne kadar büyük bir modeli *çalıştırabileceğinize*. Bu sistemler GPU'ya, dizüstü bilgisayarların ve telefonların belleği olan geniş bir LPDDR5X havuzuna doğrudan erişim verir; bu bellek GDDR7 veya HBM bant genişliğinin küçük bir kesri karşılığında yüksek kapasite sunar (:numref:`fig_tools_memory_path`). Kod çözme sınırı bu ödünleşimi öngörür: büyük modeller belleğe sığar ama yavaş kod çözer. Bir uzman karışımı (MoE) modeli her belirteç için uzman ağlarının yalnızca birkaçını çalıştırdığından yalnızca etkin parametrelerini okur ve benzer toplam boyuttaki yoğun bir modelden daha hızlı kod çözer.

<!--en:a22622f7-->
:Yerel çıkarım için birleşik bellekli makineler (Kasım 2026 itibarıyla)

<!--en:ea79714a-->
| Makine | Bellek | Bant genişliği | ≈ Fiyat | Notlar |

<!--en:f6e4ab01-->
| AMD Strix Halo mini-PC (Ryzen AI Max+ 395) | 128 GB | 256 GB/s | 3400–4400 ABD doları | Framework, GMKtec, Minisforum, Beelink ve diğerleri; Linux üzerinde ROCm veya Vulkan |

<!--en:9908d388-->
| NVIDIA DGX Spark (GB10) | 64 veya 128 GB | 273 GB/s | 5000 ABD doları (64 GB, OEM iş ortaklarından), 6950 ABD doları (128 GB) | Doğal CUDA destekli Blackwell; güçlü ön doldurma; ConnectX-7 üzerinden dörde kadar ünite kümelenebilir |

<!--en:b1f0ea9e-->
| Mac Studio M5 Max | 128 GB'a kadar | 614 GB/s | 2500 ABD dolarından | MLX ekosistemi; temel modelde 460 GB/s hızında 36 GB bulunur |

<!--en:59009e0d-->
| Mac Studio M5 Ultra | 96–512 GB | 1.2 TB/s | 5500 ABD dolarından | bu sınıftaki en yüksek bellek ve bant genişliği |

<!--en:d759fe36-->
| MacBook Pro M5 Max | 128 GB'a kadar | 614 GB/s | 3600 ABD dolarından | dizüstü kasasında M5 Max; temel modelde 460 GB/s hızında 36 GB bulunur |

<!--en:3d4ba3ed-->
Topluluk ölçümleri kabaca bant genişliği sıralamasını izler. MoE modeli gpt-oss-120b toplam 117B parametreye sahiptir ancak belirteç başına bunların yaklaşık 5B kadarını kullanır. llama.cpp kıyaslamalarında bir DGX Spark üzerinde saniyede yaklaşık 60 belirteç, Strix Halo üzerinde yaklaşık 50 belirteç üretir; M5 Ultra incelemecileri ise Ollama ve MLX ile saniyede yaklaşık 115–120 belirteç bildiriyor. 4 bitlik yoğun bir 70B modeli belirteç başına yaklaşık 40 GB okur; dolayısıyla yalnızca bant genişliği sınırı bile onu Spark ve Strix Halo üzerinde saniyede 7 belirtecin, M5 Ultra üzerinde ise saniyede 30 belirtecin altında tutar. Makineler ön doldurma aşamasında daha belirgin ayrışır: aynı llama.cpp kıyaslamalarında Spark'ın Tensor Core birimleri 2048 belirteçlik bir istemi Strix Halo'dan yaklaşık iki buçuk kat daha hızlı işler. Yazılım yığını da önemlidir (Spark üzerinde CUDA, Strix Halo üzerinde ROCm veya Vulkan, Apple makinelerinde MLX); bu nedenle kendi önemsediğiniz modelleri ölçün.

<!--en:bcf8a85c-->
## İş İstasyonu GPU'ları

<!--en:784737af-->
Örneğin evde 70B parametreli bir modele ince ayar yapmak üzere hem kapasiteye hem de bant genişliğine ihtiyaç duyan bir alıcı iş istasyonu sınıfına ulaşır. RTX PRO 6000 Blackwell, 5090 kartının 1.79 TB/s bant genişliğinde 96 GB GDDR7 bellek barındırır. 2025 yılında ABD doları cinsinden 8,565, Kasım 2026 itibarıyla ise NVIDIA mağazasında 16 000 ABD doları fiyatla listelendi. Aynı belleğe sahip 300 W Max-Q türevi dört kartın tek bir kasayı paylaşmasına olanak tanır. İki kart 192 GB tutar; bu da nicemlenmemiş 70B çıkarımına ve 70B LoRA ince ayarlarına yeter. Dört kart ise 384 GB tutar ve birkaç yüz milyar parametreli MoE modellerini 4 bit hassasiyette çalıştırmaya olanak verir. İş istasyonu kartları Ampere neslinden sonra NVLink desteğini yitirdiğinden kartlar arası trafik PCIe 5.0 üzerinden yön başına yaklaşık 64 GB/s hızla, yani her kartın kendi belleğinden neredeyse otuz kat daha yavaş akar. Veri paralel ve ardışık düzen paralel iş yükleri buna katlanabilirken tensör paralelliği yavaşlar.

<!--en:5a61beab-->
Böyle bir bütçe karşısında alternatifin fiyatını hesaplayın. Dört kartın 64 000 ABD dolarlık maliyeti, saati 2 ABD doları olan pazar yeri tarifesinden yaklaşık 32 000 H100-saat kiralar (:numref:`tab_cloud_prices`). Satın alma işlemi, kira karşılığı satın alma fiyatına eşit olan üretken çalışma saati sayısına ulaşıldığında başabaş noktasına gelir:

<!--en:b6d80708-->
Günde sekiz üretken saat üzerinden 5250 saat yaklaşık 1.8 yıl sürer ve evdeki bir makine sahibinin beklediğinden çok daha fazla boşta kalır. Elektrik gideri, ikinci el satış değeri ve makineler arasındaki hız farkı bu hesabı değiştirir (:exref:`ex_hardware-break-even`). Terazinin diğer kefesinde ise gizlilik, sıra beklememe ve söküp inceleyebileceğiniz bir donanıma sahip olmanın değeri yer alır.

<!--en:bfd3061c-->
## Güncel Sayılar İçin Kaynaklar

<!--en:58cb0dc5-->
Yukarıdaki fiyatlar değişecektir ve yeni ölçümlerin de çapraz kontrol edilmesi gerekir. Sistem toplama önerileri ve piyasa fiyatları için [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) (donanım ana başlıkları) ve [Level1Techs forumuna](https://forum.level1techs.com/) (çoklu GPU kurulum günlükleri, Strix Halo notları); Strix Halo kutularının, DGX Spark'ın ve ikinci el sunucuların incelemeleri için [ServeTheHome](https://www.servethehome.com/) sitesine; karşılaştırılabilir sayılar içinse aynı model dosyaları üzerinde pek çok makinede `llama-bench` çalıştıran [llama.cpp tartışmalarındaki](https://github.com/ggml-org/llama.cpp/discussions) kıyaslama başlıklarına bakın. Tim Dettmers'ın en son 2023'te güncellenen [rehberi](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/), güncel parça önerilerinden ziyade iş yüküne dayalı bir yöntem sunar. GPU sorularına ilişkin pek çok arama sonucu, tahmini veya uydurma kıyaslama sayıları aktaran makine üretimi sayfalardır. Veri sayfalarına, adı bilinen incelemecilere ve kod çözme sınırı denetimini geçen sayılara güvenin.

<!--en:30ac03ff-->
## Özet

<!--en:52a27664-->
Donanım seçimi bağlayıcı fiziksel kısıttan başlar: neyin çalışabileceğini bellek kapasitesi belirler, otoregresif kod çözme hızını bellek bant genişliği koyar (belirteç üretimini iki katlık bir pay içinde tahmin eder) ve eğitim ile istem ön doldurma hızını hesaplama iş hacmi tayin eder. Kasım 2026 itibarıyla 16 GB RTX 5070 Ti (yaklaşık 1100–1300 ABD doları) giriş seviyesi ayrık eğitim kartı işlevi görür, 32 GB RTX 5090 (yaklaşık 6000–8000 ABD doları) ciddi güç ve soğutma talepleriyle üst düzey bir masaüstü sistemin temelini oluşturur ve ikinci el RTX 3090 kartları garanti ile yeni tensör biçimleri yerine 24 GB kapasite sunar. Birleşik bellekli sistemler (Strix Halo, DGX Spark ve Apple Silicon) daha düşük bant genişliğinde yüksek kapasite sunarak bu ödünleşimi tersine çevirir; bu durum seyrek uzman karışımı modellerini özellikle cazip kılarken benzer bant genişliğine sahip makineleri istem ön doldurma hızı birbirinden ayırır. 96 GB RTX PRO 6000 sınıfındaki iş istasyonu kartları beş haneli fiyatlarla her iki aileyi birleştirir ve bu maliyet her zaman eşdeğer kiralık bulut saatleriyle tartılmalıdır. Dayandığınız her fiyata tarih düşün ve deneysel sayıları sentetik arama sayfaları yerine veri sayfaları ve birincil topluluk kıyaslamalarıyla çapraz doğrulayın.

<!--en:2294243a-->
## Alıştırmalar

<!--en:efe6896b-->
1. [code] **Eğitim belleği.** `training_memory_gib` fonksiyonu parametre başına ağırlıklar için 2 bayt, gradyanlar için 2 bayt ve optimize edici durumu için 8 bayt yazar; bunun üzerine aktivasyonlar ve çalışma alanı için sabit tutarlar ekler.
    1. :citet:`Rajbhandari.Rasley.Ruwase.ea.2020` tarafından sayıldığı şekliyle Adam ile karma hassasiyetli eğitim parametre başına 16 bayt tutar. `training_memory_gib` varsayılanları hangi tensörü dışarıda bırakır ve bunu eklemek 7B modeli için tahmini nasıl değiştirir? Kartın GB değerini GiB kabul ederek her iki sayıma göre 16, 24, 32 ve 96 GB kartlara tam ince ayarı sığan en büyük modeli bulun.
    1. LoRA :cite:`Hu.Shen.Wallis.ea.2021` önceden eğitilmiş ağırlıkları dondurur ve yanlarında küçük bağdaştırıcı matrisler eğitir. QLoRA :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` ise dondurulmuş ağırlıkları ayrıca 4 bit olarak ve parametre başına 0.127 bit nicemleme sabitiyle saklar. `training_memory_gib` fonksiyonuna eğitilebilir parametre kesri için bir argüman ekleyin: dondurulmuş bir parametre yalnızca saklanan baytları kadar yer tutarken, eğitilebilir bir parametre daha önceki gibi ağırlık, gradyan ve optimize edici durumu maliyeti taşır. Varsayılan aktivasyon ve çalışma alanı terimleriyle %1 eğitilebilir parametreye sahip bir 8B modeli için fonksiyonu bir kez dondurulmuş bf16 ağırlıklı LoRA, bir kez de QLoRA için hesaplayın. İki ince ayardan hangisi 16 GB karta sığar? Sığan seçenekte en büyük terim hangisidir?
    1. Aktivasyon terimi sabit değildir; adımdaki belirteç sayısıyla büyür. Blok bazında aktivasyon kontrol noktasıyla (:numref:`subsec_mp-checkpointing`) bir model her bloğun yalnızca girdisini, yani belirteç başına $d$ adet bf16 değerini ve yeniden hesaplama sırasında bu alt problemin ihmal ettiği tek bir bloğun aktivasyonlarını saklar. İkinci alt problemdeki QLoRA ince ayarına Llama 3.1 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` boyutlarını verin: $d = 4096$ genişliğinde 32 blok ve 128 256 belirteçlik sözcük dağarcığı. 16 GB kartın aktivasyonlar için bıraktığı belleğe adımda kaç belirteç sığar?
    1. Çıktı katmanı ayrıca kayıp hesabı için her sözcük dağarcığı öğesi ve her belirteç başına bir bf16 logit tutar. Logitler de hesaba katıldığında adımda kaç belirteç sığar? Belirteç başına logit baytlarını belirteç başına blok girdisi baytlarıyla karşılaştırın.
   :exlabel:`ex_hardware-training-memory`

<!--en:d7cc792f-->
1. **Bağlam uzunluğu ve kod çözme.** Her kod çözme adımı ağırlıkların yanı sıra önceki tüm belirteçlerin KV önbelleğini de okur; `bandwidth_gbs` tanımlayan kodun 4 bitlik bir 8B modele belirteç başına `active_gb = 4.5` GB yazmasının nedeni budur. $L$ katmana ve $d_h$ boyutlu $H_\textrm{kv}$ anahtar-değer başına sahip bir model, her baş ve katman için bir anahtar ve bir değer olmak üzere bağlamdaki her belirteç başına $2 L H_\textrm{kv} d_h$ değer saklar (:numref:`sec_kv-cache`). Llama 3.1 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` modeli 32 katmana ve 128 boyutlu 8 anahtar-değer başına sahiptir ve önbelleğini bf16 biçiminde tutar.
    1. Belirteç başına önbellek bayt sayısını hesaplayın. `active_gb` içindeki 0.5 GB önbellek trafiği hangi bağlam uzunluğuna karşılık gelir?
    1. 4K, 32K ve 128K belirteçlik bağlamlarda RTX 5070 Ti ve M5 Ultra üzerindeki kod çözme hızına üst sınır koyun ve belirteç başına okunan baytlar içinde önbelleğin payını verin. Bu bağlamların hangilerinde ağırlıklar ve önbellek 16 GB karta hâlâ sığar?
    1. Ağırlıkları bf16 biçiminden 4 bite nicemlemek bayt sayısını 4'e böler. Bu işlem kod çözme sınırını 4K belirteçte kaç kat, 128K belirteçte kaç kat yükseltir? İş yükü uzun bağlamlar kullanan bir alıcı için bu durum ne anlama gelir?
   :exlabel:`ex_hardware-context-decode`

<!--en:e7e0de89-->
1. **Uzman karışımı ile kod çözme.** Bir uzman karışımı (MoE) modeli çok sayıda uzman ağ saklar ama her belirteç için bunların yalnızca birkaçını çalıştırır; bu yüzden bir kod çözme adımı yalnızca *etkin* parametreleri okur. Her ikisi de 4 bit ağırlıklı olmak üzere, 30 milyar parametresinin belirteç başına 3 milyarı etkin olan bir 30B-A3B modeli ile yoğun bir 30B modelini ele alın. KV önbelleğini ihmal edin.
    1. :numref:`tab_unified_memory` içindeki her makinede her iki modelin kod çözme hızını sınırlamak için :eqref:`eq_hardware-buyers-decode` ifadesini kullanın. Etkileşimli kullanım için yaygın bir eşik olan saniyede 20 belirteçten daha hızlı kod çözen makineler her bir model için hangileridir?
    1. 4 bitlik yoğun bir 3B modeli belirteç başına MoE modeliyle aynı sayıda bayt okur. MoE modeli bir alıcıya yoğun 3B modelinin yüklemediği hangi maliyeti yükler? `bandwidth_gbs` içindeki hangi kartlar bu MoE modelini çalıştırabilir?
    1. gpt-oss-120b model kartı :cite:`OpenAI.2025`; 36 MoE katmanının uzmanlarında 114.71B parametre, 0.96B dikkat parametresi ve eşit boyutlu bağlanmamış gömme ile çıktı matrislerinde 1.16B parametre sayar. Her katmanda 128 uzman vardır ve bir belirteç bunların 4 tanesini kullanır. Uzmanlar parametre başına 4.25 bit ile MXFP4 biçiminde, diğer tüm ağırlıklar ise bf16 biçiminde saklanır. Gömme aramasının tek bir satır okuduğunu dikkate alarak bir kod çözme adımının okuduğu bayt sayısını hesaplayın. DGX Spark ve Strix Halo üzerindeki kod çözme hızını sınırlayın ve bulduğunuz sınırları :numref:`subsec_hardware-buyers-unified` içinde bildirilen llama.cpp hızlarıyla karşılaştırın.
    1. DGX Spark üzerinde ölçülen hız bulduğunuz sınırı aşar. Bunun arkasındaki llama.cpp model dosyası 116.83B parametre için 59.02 GiB yer tutar. Dosya boyutu, uzmanlar dışındaki ağırlıkların biçimi hakkında ne ima eder? Kod çözme adımı başına bayt sayısını ve ölçülen hızların her bir sınırın hangi kesrine ulaştığını yeniden hesaplayın. DGX Spark ile Strix Halo arasındaki karşılaştırma, kod çözme hızının bir göstergesi olarak bant genişliği hakkında ne söyler?
   :exlabel:`ex_hardware-moe-decode`

<!--en:6ec7db4d-->
1. [code] **İşletme maliyetleriyle başabaş analizi.** Başabaş noktasını hesaplayan kod, `purchase` değerini sahip olunan makinenin bir üretken saatte yaptığı işin kira karşılığı olan `rental_per_productive_hour` değerine böler.
    1. Sahip olunan bir makine her üretken saatte elektrik de tüketir ve daha sonra ikinci el olarak satılabilir. Satın alma fiyatı $C$, ikinci el satış değeri $R$, yük altında prizden çekilen güç $p$, kWh başına elektrik fiyatı $e$ ve üretken saat başına kira fiyatı $r$ için başabaş koşulunu yazın ve üretken saat sayısı $H$ için çözün.
    1. :numref:`subsec_hardware-buyers-training` içindeki RTX 5070 Ti masaüstü sistemi için satın alma fiyatı ABD doları cinsinden 3,000, üç yıl sonundaki ikinci el değeri 800 ABD doları ve prizde 450 W güç tüketimiyle, :numref:`tab_cloud_prices` içindeki saati 0.35 ABD doları olan pazar yeri RTX 4090 kartına karşı kWh başına 0.20 ABD doları elektrik fiyatıyla $H$ değerini hesaplayın. 5070 Ti kartının bir saatte 4090 işinin %70'ini tamamladığını varsayın. Günde sekiz üretken saat üzerinden $H$ kaç yıl sürer?
    1. Kod, bir 5090 kutusunu H100 sınıfı bir kira fiyatıyla karşılaştırırken her iki makinedeki bir saati aynı miktarda iş sayar. Hesaplama sınırlı eğitimde ve bant genişliği sınırlı kod çözmede bir H100 kartının saatte ne kadar daha fazla iş yaptığını tahmin etmek için :numref:`tab_gpu_specs` verilerini kullanın. :numref:`subsec_hardware-buyers-training` içindeki 5090 kurulumunun fiyat aralığının orta noktasında, ikinci el satış değeri olmadan ve prizde 900 W güç tüketimiyle her iki iş yükü için $H$ değerini yeniden hesaplayın.
   :exlabel:`ex_hardware-break-even`

<!--en:f9e8b1f3-->
1. **Ön doldurma ve kod çözme.** ● Bir istek önce istemini işler (ön doldurma), ardından yanıtını belirteç belirteç üretir (kod çözme). :numref:`subsec_hardware-buyers-unified`, gpt-oss-120b modelinin DGX Spark üzerinde saniyede yaklaşık 60 belirteç, Strix Halo üzerinde ise saniyede yaklaşık 50 belirteç hızında kod çözdüğünü bildirir. Ön doldurmanın DGX Spark üzerinde saniyede 2400 istem belirteci, Strix Halo üzerinde saniyede 1000 istem belirteci hızında çalıştığını ve her yanıtın 500 belirteç uzunluğunda olduğunu varsayın.
    1. Her iki makinede 500 belirteçlik isteme sahip bir sohbet isteği ile 30 000 belirteçlik isteme sahip bir kodlama etmeni isteği için ilk belirtece kadar geçen süreyi ve toplam süreyi hesaplayın. Her bir istekte DGX Spark kaç kat daha hızlıdır? 128 GB Spark, bir Strix Halo kutusunun yaklaşık iki katı fiyatındadır (:numref:`tab_unified_memory`). Daha yüksek fiyatı hangi iş yükünde haklı çıkarmak daha kolaydır?
    1. gpt-oss-120b :cite:`OpenAI.2025` modelinin 5.13B etkin parametresi için etkin parametre ve belirteç başına 2 FLOP sayın ve dikkat puanlarının FLOP maliyetini ihmal edin. Her iki ön doldurma hızını sürekli FLOP/s değerine dönüştürün.
    1. İstemini 512 belirteçlik parçalar halinde işleyen bir ön doldurma, parçadaki herhangi bir belirtecin kullandığı her ağırlığı parça başına bir kez okur. Her belirtecin bir katmandaki 4 uzmanını diğer belirteçlerden bağımsız olarak 128 uzman arasından düzgün rastgele seçtiğini varsayın. Bir parça bir katmanda ortalama kaç farklı uzman okur? Bir parçanın okuduğu bayt sayısını hesaplamak için :exref:`ex_hardware-moe-decode`c alıştırmasındaki muhasebeyi kullanın ve her makinenin ön doldurma hızını kendi bant genişliğiyle sınırlayın. 512 belirteçlik parçalarla hangi makine varsayılan ön doldurma hızına ulaşabilir? Bu durum DGX Spark ölçümünün parça boyutu hakkında ne ima eder?
    1. 2048 belirteçlik parçalar kullanıldığında DGX Spark ön doldurmasının bant genişliği sınırı nasıl değişir? Bir MoE modelinin ön doldurmasının hesaplama sınırlı hale gelmesi için neden aynı etkin parametre sayısına sahip yoğun bir modelden daha uzun parçalara ihtiyaç vardır?

<!--en:128d9e88-->
1. [extended] **Kod çözme sınırını kalibre etme.** ●● Özet bölümü, :eqref:`eq_hardware-buyers-decode` ifadesinin üretim hızını iki katlık bir pay içinde tahmin ettiğini belirtir. Bu iddiayı erişebildiğiniz bir donanımda sınayın ve sınırı kalibre edilmiş bir modelle değiştirin. llama.cpp CPU üzerinde de çalıştığı için bir dizüstü bilgisayar CPU'su yeterlidir.
    1. Makinenizin büyük bir akışlı kopyalama işleminde sürdürdüğü bant genişliğini ölçün ve bunu veri sayfasındaki bant genişliğiyle karşılaştırın.
    1. Model boyutunu ve ağırlık biçimini tarayan en az altı yapılandırmanın (örneğin 4 ve 8 bitte 1B, 3B ve 8B parametreli yoğun modeller ile bir MoE modeli) kod çözme hızını ölçmek için llama.cpp içindeki `llama-bench` aracını kullanın. Her yapılandırmanın parametre sayısından ve biçiminden belirteç başına okuduğu baytları hesaplayın ve ölçülen hızları sınıra karşı çizdirin.
    1. $\beta$ ilk alt problemdeki bant genişliği olmak üzere, kod çözmenin ulaştığı bant genişliği kesri $\eta$ ile belirteç başına sabit süre $t_0$ değerini tahmin etmek için $1/\textrm{rate} = t_0 + \textrm{bytes}/(\eta \beta)$ modelini uydurun. Uyumdan en çok hangi yapılandırmalar sapar ve neden?
    1. Uydurma işleminde kullanılmayan bir yapılandırmanın ve :exref:`ex_hardware-context-decode` alıştırmasındaki önbellek baytlarını ekleyerek 16K belirteçlik bağlamdaki bir yapılandırmanın kod çözme hızını tahmin edin. Her ikisini de ölçün ve tahmin hatalarınızı özetteki iki katlık payla ve :numref:`subsec_hardware-buyers-current` kaynaklarında donanımınız için yayımlanmış bir sayıyla karşılaştırın.

<!--en:7c8acad0-->
[Tartışmalar](https://d2l.discourse.group/t/36844)

<!--en:8b88de19-->
Donanım: bellek kapasitesi, bant genişliği sınırları, birleşik bellek ve toplam sahip olma maliyeti<br>**eğitim bellek bütçesi · kod çözme bant genişliği sınırı · ayrık GDDR7 GPU'lar · birleşik LPDDR5X · MoE aritmetiği · kirala-satın al başabaş noktası**

<!--en:0d20903d-->
::: {.slide title="Her Donanım Satın Alımını Belirleyen Üç Büyüklük"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:3ed8c491-->
- **1. Bellek kapasitesi (GB / GiB):** **Neyin çalışabileceğini** belirler; $16N$ eğitim durumu veya çıkarım ağırlıkları + KV önbelleği RAM/VRAM kapasitesini aşarsa FLOP/s değerinin önemi kalmaz.

<!--en:7af44f31-->
- **2. Bellek bant genişliği (GB/s veya TB/s):** **Bir modelin ne kadar hızlı belirteç üreteceğini** belirler ($\text{tok/s} \lesssim \beta / B_{\text{active}}$).

<!--en:697327ff-->
- **3. Hesaplama iş hacmi (TFLOP/s):** Ağırlıkların yüzlerce belirteç boyunca yeniden kullanıldığı **eğitim ve istem ön doldurma hızını** belirler.

<!--en:73de1c3a-->
::: {.slide title="Eğitimde Bellek Kapasitesi Kısıtı"}

<!--en:2167a76e-->
[Kapasite Bütçesi]{.kicker}

<!--en:d8aa6b42-->
Eğitim veya tam ince ayar, aynı modeli çıkarım için yüklemekten neden $4\times\text{--}8\times$ daha fazla bellek gerektirir?

<!--en:7c43d2bf-->
- **Karma hassasiyetli Adam durumu ($16\text{ B/param}$):**
  - BF16 parametreleri ($2\text{ B}$) + BF16 gradyanları ($2\text{ B}$).
  - FP32 ana ağırlıkları ($4\text{ B}$) + iki adet FP32 Adam momenti $m, v$ ($8\text{ B}$).
  - Ayrı bir ana kopya olmasa bile ($12\text{ B/param}$), yalnızca durum belleği BF16 model boyutunun $6\times$ katıdır.

<!--en:0b2a764d-->
- **Aktivasyonlar ve çalışma alanı:** Geri yayılım için saklanan ileri yön aktivasyonları (yığın $\times$ dizi uzunluğu ile ölçeklenir) ve cuBLAS/cuDNN geçici çalışma alanı bunun üzerine birkaç GiB daha ekler.

<!--en:c34d77f9-->
::: {.slide title="Model Ölçeğine Göre Tepe Eğitim Belleğini Tahmin Etme"}

<!--en:7c223d15-->
[Tam İnce Ayar ve QLoRA]{.kicker}

<!--en:c7d52f78-->
Boyutlandırma fonksiyonumuz parametre durumunu (ana ağırlıklar olmadan $12\text{ B/param}$ veya onlarla birlikte $16\text{ B/param}$) aktivasyon ve çalışma alanı ek yüküyle toplar:

<!--en:8264dac2-->
- **Tam 7B ince ayarı ($\approx 86\text{--}112\text{ GiB}$):** Tüketici sınıfı tüm masaüstü GPU'ları ($16\text{--}32\text{ GB}$) aşar.

<!--en:2c439d6f-->
- **QLoRA 7B–8B modelini 16 GB karta nasıl sığdırır?**
  - Temel ağırlıkları 4 bit NormalFloat biçiminde dondurur (8B için $\sim 0.52\text{ B/param} \approx 4\text{ GiB}$).
  - Parametrelerin $\sim 1\%$ kadarı üzerinde düşük kerteli bağdaştırıcılar eğitir ($\approx 0.08\text{B} \times 12\text{ B} \approx 1\text{ GiB}$) ve aktivasyonlar ile logitler için $\sim 11\text{ GiB}$ boş yer bırakır.

<!--en:c9d41ea0-->
::: {.slide title="Otoregresif Kod Çözme Bant Genişliği Sınırı"}

<!--en:f7af5858-->
[Çıkarım Çatı Çizgisi]{.kicker}

<!--en:4beaeab1-->
- **Çözümlü örnek (4 bitte 8B yoğun model):** $B_w = 4.0\text{ GB}$ ağırlık ile birlikte $B_{\text{kv}} \approx 0.5\text{ GB}$ boyutunda 4K BF16 KV önbelleği (toplam $4.5\text{ GB/token}$) okur.

<!--en:8eac1c58-->
- **Hesaplama birimleri neden boşta kalır?** $4.5\text{ GB}$ veri üzerinde $16\text{ GFLOPs}$ yürütmek $I \approx 3.5\text{ FLOP/B}$ aritmetik yoğunluk verir; bu değer GPU sırt noktasının $40\times\text{--}85\times$ altındadır.

<!--en:11107663-->
::: {.slide title="Kod Çözme Bant Genişliği Sınırına Göre Donanım Sıralaması"}

<!--en:4364a2e8-->
[Bant Genişliği Sıralaması]{.kicker}

<!--en:76672644-->
Tüketici sınıfı ayrık kartlara, birleşik bellekli kutulara ve veri merkezi H100 kartına $\beta / (4.5\text{ GB})$ bağıntısını uygulamak üretim hızını iki katlık bir hata payı içinde tahmin eder:

<!--en:d14e3189-->
- **Üst sınırı bant genişliği belirler:**
  - Bir H100 SXM ($3{,}350\text{ GB/s}$) kod çözmeyi $\le 744\text{ tok/s}$ ile sınırlar.
  - Bir RTX 5090 veya PRO 6000 ($1{,}792\text{ GB/s}$) $\le 398\text{ tok/s}$ değerine ulaşır.
  - DGX Spark ($273\text{ GB/s}$) ve Strix Halo ($256\text{ GB/s}$), Spark iki kat pahalı ve çok daha yüksek hesaplama gücüne sahip olsa da $\le 57\text{--}61\text{ tok/s}$ civarında tavana çarpar.

<!--en:efe33c47-->
::: {.slide title="Uzun Bağlamlar Darboğazı KV Önbelleğine Nasıl Kaydırır?"}

<!--en:1053cc5f-->
[Uzun Bağlam Aritmetiği]{.kicker}

<!--en:17d55b40-->
- **Llama 3.1 8B ($128\text{ KiB/token}$):** KV önbelleği $4\text{K}$ bağlamda $0.5\text{ GB}$ (trafiğin $11\%$ kadarı) iken $32\text{K}$ bağlamda $4.0\text{ GB}$ ($50\%$) ve **$128\text{K}$ bağlamda $16.0\text{ GB}$** (trafiğin $80\%$ kadarı; 16 GB kartı taşırır) seviyesine çıkar.

<!--en:87c1bf1a-->
- **Yalnızca ağırlık nicemlemesinin azalan getirisi:** 4 bit ağırlıklar kod çözmeyi $4\text{K}$ bağlamda $3.6\times$ hızlandırırken, KV önbelleği de nicemlenmediği sürece $128\text{K}$ bağlamda yalnızca $1.6\times$ hızlandırır.

<!--en:e850e799-->
::: {.slide title="Yerel Donanımın İki Ailesi"}

<!--en:acf23fe9-->
[Donanım Manzarası]{.kicker}

<!--en:90a6d62c-->
Makineleri yatay eksende **bellek kapasitesi**, dikey eksende **bellek bant genişliği** olacak biçimde çizdirmek keskin bir mimari ayrımı ortaya koyar:

<!--en:e2215859-->
- **Ayrık tüketici GPU'ları (sol üst):** Çok hızlı GDDR6X/GDDR7 belleği ($896\text{--}1792\text{ GB/s}$) mütevazı kapasiteyle ($16\text{--}32\text{ GB}$) eşleştirir. Eğitim ve küçük/orta ölçekli modeller için hızlıdır.

<!--en:5af0f79e-->
- **Birleşik bellekli sistemler (sağ alt):** Devasa LPDDR5X kapasitesini ($64\text{--}512\text{ GB}$) daha düşük bant genişliğiyle ($256\text{--}1200\text{ GB/s}$) eşleştirir. Çok büyük modelleri yerel ortamda daha düşük belirteç hızlarında çalıştırır.

<!--en:a688785d-->
- **İş istasyonu ve veri merkezi kartları (bant genişliği ekseninin tepesi):** RTX PRO 6000 ($96\text{ GB}$, $1.79\text{ TB/s}$) ve kiralık H100 ($80\text{ GB}$, $3.35\text{ TB/s}$) beş haneli fiyatlarla orta kapasitede en hızlı seçeneklerdir; hiçbir makine sağ üst köşeye ulaşamaz.

<!--en:fd446b99-->
::: {.slide title="Giriş Seviyesi Ayrık Eğitim GPU'ları: 5070 Ti ve İkinci El 3090"}

<!--en:4823fc5d-->
[16 GB İla 24 GB Masaüstü Kartları]{.kicker}

<!--en:a7389bae-->
- **Yeni RTX 5070 Ti (16 GB GDDR7, $896\text{ GB/s}$):** Tek GPU'lu her D2L not defterini ($< 13\text{ GiB}$), 7B–8B QLoRA işlerini ve doğal Blackwell **FP8/FP4** Tensor Core birimlerini $300\text{ W}$ güçte perakende garantisiyle çalıştırır.

<!--en:1c8e3ef7-->
- **İkinci el RTX 3090 (24 GB GDDR6X, $936\text{ GB/s}$):** Benzer piyasa fiyatında ($\sim\$1{,}250\text{--}1{,}450$) yeni FP8/FP4 desteği ve garantiden vazgeçerek karşılığında **$+8\text{ GB}$ ek VRAM** sunar.

<!--en:8dc096e7-->
::: {.slide title="Üst Düzey Masaüstü Eğitimi: RTX 5090 İş İstasyonu"}

<!--en:189c7d54-->
[Dengeli Sistem Tasarımı]{.kicker}

<!--en:f5392d9f-->
**$1.79\text{ TB/s}$ hızında 32 GB GDDR7** seviyesine çıkmak (RTX 5090, Kasım 2026 piyasa fiyatı $\approx \$6{,}000\text{--}8{,}000$), $\sim 2\text{B}$ parametreye kadar tam ince ayarları ve $\sim 30\text{B}$ parametreye kadar QLoRA ince ayarlarını destekler:

<!--en:2f2789f5-->
- **Isıl ve elektriksel zarf:** GPU tek başına **$575\text{ W}$** ısı yayar; NVIDIA **$1000\text{ W}$** güç kaynağı, yüksek hava akışlı kasa ve yeterli duvar hattı kapasitesi şart koşar.

<!--en:410119ce-->
- **GPU'yu beslemek (toplam sistem $\approx \$8{,}500\text{--}12{,}500$):** Veri yükleme ve kontrol noktası yazmanın hesaplamayı darboğaza sokmaması için 16 çekirdekli bir CPU, $64\text{--}128\text{ GB}$ DDR5 RAM ve hızlı PCIe Gen4/5 NVMe SSD'lerle eşleştirin.

<!--en:6704ccdd-->
- **Çoklu GPU tüketici sınırları:** 3090 modelinden beri hiçbir tüketici kartında NVLink yoktur ve masaüstü anakartlar Threadripper/EPYC platformları olmadan nadiren birden fazla tam x16 PCIe hattı sunar.

<!--en:b8f5cfba-->
::: {.slide title="Birleşik Bellek Mimarisi: Bant Genişliği Yerine Kapasite"}

<!--en:b2910723-->
[Yerel Büyük Model Çıkarımı]{.kicker}

<!--en:01d75594-->
Bir mini-PC veya Mac Studio, RTX 5090 kartına sığmayan 70B veya 120B parametreli bir dil modelini nasıl çalıştırabilir?

<!--en:1819b934-->
- **PCIe kopyalama darboğazını ortadan kaldırmak:** Ayrık GPU'lar tensörleri ana bilgisayar DDR5 belleği ile lehimli küçük GDDR7 VRAM havuzu arasında PCIe üzerinden kopyalar.

<!--en:24113e35-->
- **Paylaşımlı LPDDR5X bellek havuzu:** Birleşik bellekli sistemler hem CPU hem de GPU çekirdeklerini geniş veri yollu tek bir büyük LPDDR5X havuzuna ($64\text{--}512\text{ GB}$) doğrudan bağlar.

<!--en:f705c159-->
- **Fiziksel ödünleşim:** Bir RTX 5090 bellek bant genişliğinin $15\%\text{--}65\%$ kadarı karşılığında masaüstü GPU'dan $4\times\text{--}16\times$ daha fazla bellek kapasitesi kazanırsınız.

<!--en:45184d67-->
::: {.slide title="Birleşik Bellekli Sistemlerin Karşılaştırılması (Kasım 2026)"}

<!--en:50b6ea44-->
[Birleşik Bellek Seçenekleri]{.kicker}

<!--en:59b11367-->
- **$256\text{--}273\text{ GB/s}$ katmanı (128 GB):** AMD Strix Halo ($\sim\$3.4\text{K--}4.4\text{K}$) en düşük maliyetli 128 GB kutuyu sunarken, NVIDIA DGX Spark ($\$5\text{K--}7\text{K}$) doğal CUDA desteğini ve $2.4\times$ daha hızlı istem ön doldurmayı ekler.

<!--en:86065120-->
- **$614\text{--}1{,}200\text{ GB/s}$ katmanı (Apple Silicon):** Mac Studio / MacBook Pro M5 Max ($128\text{ GB}$, $614\text{ GB/s}$) ve M5 Ultra ($512\text{ GB}$ kapasiteye kadar, $1.2\text{ TB/s}$) birleşik bellek kod çözme bant genişliğini iki veya dört katına çıkarır.

<!--en:b990f493-->
::: {.slide title="Uzman Karışımı (MoE) Birleşik Bellekte Neden Parlar?"}

<!--en:5e8101e3-->
[Yoğun ve Seyrek Kod Çözme]{.kicker}

<!--en:1318e589-->
- **Yoğun 70B (4 bit, belirteç başına $\sim 40\text{ GB}$ okuma):** 128 GB birleşik belleğe sığar; ancak belirteç başına $40\text{ GB}$ okumak Strix Halo / Spark ($256\text{--}273\text{ GB/s}$) üzerinde $< 7\text{ tok/s}$ hızında sürünür.

<!--en:1a0f7bca-->
- **MoE `gpt-oss-120b` (117B toplam, belirteç başına 5.1B etkin):** Tüm uzmanları tutmak için $\sim 59\text{ GiB}$ kapasiteye ihtiyaç duyar ama yalnızca **$\sim 3\text{--}3.5\text{ GB/token}$** okur; böylece Strix/Spark üzerinde **$50\text{--}60\text{ tok/s}$**, M5 Ultra üzerinde ise **$115\text{--}120\text{ tok/s}$** hızında kod çözer.

<!--en:aaa00cd1-->
::: {.slide title="Ön Doldurma Hesaplaması Eşit Bant Genişlikli Makineleri Ayırır"}

<!--en:7e7ae4eb-->
[İstem İşleme ve Kod Çözme]{.kicker}

<!--en:bedef404-->
- **Kısa sohbet (500 belirteçlik istem + 500 belirteçlik yanıt):** Kod çözme bant genişliği baskındır; bu nedenle DGX Spark ($273\text{ GB/s}$) ile Strix Halo ($256\text{ GB/s}$) birbirine yakın sürede tamamlar ($8.5\text{ s}$ ile $10.5\text{ s}$).

<!--en:076e1300-->
- **30 000 belirteçlik kodlama etmeni istemi:** Ön doldurma hesaplama sınırlıdır; Spark'ın Blackwell Tensör Çekirdekleri $1{,}000\text{ tok/s}$ karşısında $2{,}400\text{ tok/s}$ hızla ön doldurma yaparak ilk belirtece kadar geçen süreyi **$30.0\text{ s} \to 12.5\text{ s}$** düzeyine indirir ($2.4\times$ daha hızlı).

<!--en:71468c60-->
::: {.slide title="İş İstasyonu GPU'ları ve Kirala-Satın Al Başabaş Noktası"}

<!--en:ffcf5006-->
[Toplam Sahip Olma Maliyeti]{.kicker}

<!--en:db9875b4-->
**RTX PRO 6000 Blackwell**, **$1.79\text{ TB/s}$ hızında 96 GB GDDR7** bellek sunar ($\$16{,}000$, Kasım 2026); dört adet 300 W Max-Q kartı $64\text{ GB/s}$ PCIe 5.0 ile bağlanarak $\$64{,}000$ karşılığında tek kasaya $384\text{ GB}$ sığdırır. Satın almak kiralamayı ne zaman geçer?

<!--en:b7e20bcd-->
- **Basit başabaş hesabı:** $\$10{,}500$ tutarındaki bir RTX 5090 iş istasyonunu $\$2.00/\text{hr}$ pazar yeri H100 tarifesine bölmek **$5{,}250$ üretken saat** verir (her gün $8\text{ hr/day}$ çalışmayla $\approx 1.8\text{ years}$).

<!--en:7c4810de-->
- **Güç tüketimi, ikinci el değeri ve göreli hız $s$ ile tam TCO başabaş noktası:**
  $$H = \frac{C_{\text{buy}} - R_{\text{resale}}}{s \cdot r_{\text{cloud}} - p_{\text{kW}} \cdot e_{\text{kWh}}}$$
  Bir H100 kartının saatte yaklaşık $1.9\times$ (bant genişliği sınırlı kod çözme) ila $4.7\times$ (hesaplama sınırlı eğitim) daha fazla iş yaptığı ve $0.9\text{ kW} \times \$0.20/\text{kWh}$ elektrik tükettiği hesaba katıldığında başabaş süresi $8\text{ hr/day}$ kullanımda **yaklaşık 4 yıla** (kod çözme) veya **yaklaşık 15 yıla** (eğitim) uzar. Gizlilik, anında erişim ve donanımla uğraşmak için satın alın; ani ölçek ihtiyaçları için kiralayın.

<!--en:761c46b2-->
::: {.slide title="Kıyaslamaları Doğrulama ve Sentetik Gürültüyü Eleme"}

<!--en:1b250133-->
[Kanıt Disiplini]{.kicker}

<!--en:6e8addc1-->
- **Fiziksel tutarlılık kontrolü:** $900\text{ GB/s}$ bant genişlikli bir kartın yoğun $35\text{ GB}$ boyutlu bir modeli $45\text{ tok/s}$ hızla çözdüğünü iddia eden herhangi bir yazı ($1{,}575\text{ GB/s} > 900\text{ GB/s}$) bant genişliği sınırını ihlal eder.

<!--en:af83594b-->
- **Kalibre edilmiş afin model ve birincil kaynaklar:** Standartlaştırılmış `llama-bench` tartışmaları, ServeTheHome/Level1Techs incelemeleri ve `r/LocalLLaMA` kayıtlarından belirteç başına sabit gecikme $t_0$ ile veri yolu verimliliği $\eta \in [0.6, 0.85]$ değerlerini uydurun.

<!--en:5ea85b37-->
::: {.slide title="Kavram Kontrolü: Donanım Boyutlandırma ve Çatı Çizgisi Sınırları"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:a1144914-->
Şu üç donanım boyutlandırma hesabını yapın:

<!--en:ad4fd1ba-->
1. **16 GB RTX 5070 Ti** üzerinde LoRA ($1\%$ eğitilebilir parametre, $6\text{ GiB}$ aktivasyon, $2\text{ GiB}$ çalışma alanı) kullanarak Llama 3.1 8B modeline ince ayar yapmak istiyorsunuz. Standart LoRA (dondurulmuş BF16 temel ağırlıklar) sığar mı, yoksa QLoRA (dondurulmuş 4 bit temel ağırlıklar) mı gerekir?

<!--en:6b048553-->
2. Her ikisi de 4 bite ($0.5\text{ B/param}$) nicemlenmiş yoğun bir 30B model ile bir **30B-A3B MoE** modelini ($30\text{B}$ toplam parametre, belirteç başına $3\text{B}$ etkin) karşılaştırın. KV önbelleğini ihmal edersek Mac Studio M5 Max ($614\text{ GB/s}$) üzerindeki kod çözme bant genişliği sınırı nedir?

<!--en:825e5e16-->
3. 30B-A3B MoE modeli belirteç başına yalnızca $1.5\text{ GB}$ ağırlık okuduğu halde neden 16 GB RTX 5070 Ti üzerinde çalışamaz?

<!--en:98b6bc76-->
::: {.slide title="Kavram Kontrolü: Donanım Boyutlandırma ve Çatı Çizgisi Sınırları (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:b3c730e5-->
1. **Standart BF16 LoRA sığmaz:** Yalnızca dondurulmuş BF16 ağırlıkları $8\text{B} \times 2\text{ B} \approx 14.9\text{ GiB}$ tutar; buna $1\text{ GiB}$ bağdaştırıcı durumu $+ 8\text{ GiB}$ aktivasyon/çalışma alanı eklendiğinde $\approx 23.9\text{ GiB} > 16\text{ GB}$ olur. **QLoRA rahatça sığar:** 4 bit temel ağırlıklar $\approx 3.9\text{ GiB} + 0.9\text{ GiB}$ bağdaştırıcılar $+ 8\text{ GiB} \approx 12.8\text{ GiB} < 16\text{ GB}$ yer kaplar.

<!--en:abdc26da-->
2. **Yoğun 30B** model $15\text{ GB/tok}$ okur $\implies$ $614 / 15 \approx \mathbf{41\text{ tok/s}}$. **30B-A3B MoE** modeli ise $1.5\text{ GB/tok}$ okur $\implies$ $614 / 1.5 \approx \mathbf{409\text{ tok/s}}$ ($10\times$ daha hızlı).

<!--en:9896874a-->
3. **Kapasite ve bant genişliği farkı:** Bir sonraki belirteçte herhangi bir uzmana yönlendirme yapılabileceği için $30\text{B}$ parametrenin tamamı ($\approx 15\text{ GB}$ artı KV önbelleği ve çalışma zamanı tamponları $> 16\text{ GB}$) bellekte yerleşik kalmak zorundadır.

<!--en:798707f1-->
::: {.slide title="Özet: İş Yükü Odaklı Donanım Seçimi"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:fcfb914c-->
| İş yükü profili | Bağlayıcı fiziksel kısıt | Önerilen donanım sınıfı (Kasım 2026) |

<!--en:84b18e79-->
| **D2L not defterleri ve 7B–8B QLoRA** | $\ge 16\text{ GB}$ VRAM + CUDA yazılım yığını | **RTX 5070 Ti (16 GB)** veya **ikinci el RTX 3090 (24 GB)** |

<!--en:debe0365-->
| **Masaüstü eğitim ve 30B QLoRA** | $32\text{ GB}$ VRAM + yüksek GDDR7 bant genişliği ($1.79\text{ TB/s}$) | **RTX 5090 İş İstasyonu** ($1000\text{ W}$ PSU, 64–128 GB RAM) |

<!--en:13b6df5b-->
| **Yerel 70B–120B MoE çıkarımı (sohbet amaçlı)** | Düşük satın alma fiyatında $64\text{--}128\text{ GB}$ kapasite | **AMD Strix Halo (128 GB)** veya **Mac Studio M5 Max** |

<!--en:2d99ba16-->
| **Yerel 70B–120B MoE + uzun istemli etmenler** | $128\text{ GB+}$ kapasite + hızlı ön doldurma / daha yüksek bant genişliği | **NVIDIA DGX Spark (128 GB)** veya **Mac Studio M5 Ultra (512 GB'a kadar)** |

<!--en:e5621b75-->
| **Yerel 70B LoRA / nicemlenmemiş 70B** | Tam $1.79\text{ TB/s}$ bant genişliğinde $96\text{--}384\text{ GB}$ | **1–4$\times$ RTX PRO 6000 (96 GB)** (önce kiralık H100 saatleriyle karşılaştırın) |

<!--en:2d28f0ee-->
| **Çoklu GPU tensör paralel eğitim** | Yüksek hızlı GPU'lar arası ara bağlantı ($450+\text{ GB/s}$) | **NVLink bulut düğümleri kiralayın** (tüketici/iş istasyonu kartları $64\text{ GB/s}$ PCIe kullanır) |
