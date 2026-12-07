<!--en:48166296-->
# Bulut Bilişim

<!--en:f354a725-->
Çoğu okur bu kitabın not defterlerini bir dizüstü bilgisayarda, masaüstü bir GPU'da veya Colab gibi barındırılan bir hizmette çalıştırır (:numref:`sec_hosted_notebooks`). Er ya da geç bir proje bu üç seçeneği de aşar: ön işleme barındırılan bir oturumun süresinden daha uzun sürer, model 80 GB hızlandırıcı belleğine ihtiyaç duyar veya bir deney aynı anda birkaç GPU gerektirir. Olağan çözüm saatlik bir makine kiralamaktır; bu da iki soruyu gündeme getirir. Hangi makineyi kiralamalıyız ve tamamlanmış bir sonucun maliyeti ne olur? Ayrıca her an ortadan kaybolabilecek bir makinede nasıl çalışırız?

<!--en:e15a7879-->
Fiyatlar her ay değiştiğinden aşağıdaki sayılar bir katalog değil, tarihli örneklerdir. İki temel fikir ise güncelliğini korur. Bir makine saatlik fiyatına göre değil, tamamlanan sonuç başına maliyetine göre seçilir; kiralanan bir sanal makine ise tek kullanımlık kabul edilir ve silinmeden önce önemli olan her şey kalıcı depolamaya kopyalanır. Kitabın kendi not defterleri mütevazı donanımlarla yetinir: 24 GB RTX 4090 kartlarında çalıştırılmışlardır ve çoğu 8 GB'tan az bellek kullanır; dolayısıyla 24 GB'lık bir kiralık kart tek GPU'lu tüm not defterlerini çalıştırır. Yalnızca :numref:`chap_performance` içindeki çoklu GPU alt bölümleri birden fazla karta ihtiyaç duyar.

<!--en:0b494136-->
## Kiralama Pazarı

<!--en:039d70c2-->
### Üç Sağlayıcı Katmanı

<!--en:30316478-->
GPU kiralama hizmetini, donanımın kendisinden ziyade onu çevreleyen hizmetler ve kimin işlettiği bakımından ayrışan üç tür şirket sunar (:numref:`fig_tools_cloud_spectrum`).

<!--en:f33c04bb-->
![Bulut seçenekleri, yönetilen bütünleştirme ve yönetişim ile fiyat dağılımı ve operasyonel sorumluluk arasında ödünleşim kurar.](../img/tools-cloud-spectrum.svg)

<!--en:6c780629-->
* AWS, Google Cloud ve Microsoft Azure gibi **hiper ölçekleyiciler**, GPU'ları tam kapsamlı bir bulutun içinde satar: kimlik yönetimi, sanal ağlar, yönetilen depolama ve diğer tüm yan hizmetler buna dahildir. İsteğe bağlı GPU fiyatları en yüksek seviyededir ve en büyük bulut örnekleri çoğu zaman kota talebi veya satış ekibiyle iletişim gerektirir. Verisi halihazırda o bulutta bulunan işler, uyumluluk gereksinimleri altındaki çalışmalar ve daha büyük bir yönetilen sistemin parçası olan eğitimler için uygundurlar. Google ayrıca bu kitaptaki JAX kodunu çalıştıran TPU'ları da kiralar; Kasım 2026 itibarıyla bir v5e yongasının saatlik ücreti 1.20 ABD dolarıdır.

<!--en:0444c838-->
* Lambda, Nebius, Voltage Park ve CoreWeave gibi **GPU uzmanları**, hızlı ara bağlantıya ve hazır makine öğrenmesi kalıplarına sahip hızlandırıcılar kiralar; bunun dışında çok az ek hizmet sunar. Kasım 2026 itibarıyla bu katmanda bir H100, GPU-saat başına yaklaşık 2–6 ABD dolarıdır ve Lambda, Nebius ile Voltage Park yeni bir hesabın satış ekibiyle görüşmeden makine başlatmasına izin verir. Bu katman, bir hiper ölçekleyicinin diğer hizmetlerine ihtiyaç duymayan kapsamlı eğitim çalışmalarına uygundur.

<!--en:821cbf86-->
* Vast.ai ve RunPod gibi **pazar yerleri**, büyük bulutların sunmadığı tüketici sınıfı GPU'lar da dahil olmak üzere pek çok bağımsız işletmecinin makinelerini bir araya getirir. En düşük saatlik fiyatları listelerler: Kasım 2026 itibarıyla bir RTX 4090 saatte 0.30–0.50 ABD dolarına, bir H100 ise yaklaşık 1.80 ABD dolarından başlayan fiyatlarla kiralanabilir. Kalite ilana göre değişir. Ana makine güvenilirliği, disk hızı ve ağ kalitesi işletmeciden işletmeciye farklılık gösterir ve kod tanımadığınız birinin makinesinde çalışır. Bu durum ders ödevleri ve herkese açık veriler için sorun yaratmaz; ancak iş RunPod Secure Cloud gibi denetlenmiş bir veri merkezi katmanında çalışmadığı sürece hassas veriler için uygun değildir.

<!--en:e7ccf5d8-->
### Tarihli Fiyat Görünümü

<!--en:2a678855-->
Fiyatlar bölgeye, erişilebilirliğe, taahhüt süresine ve sunucuya göre değişir. :numref:`tab_cloud_prices` katmanlar arasındaki fiyat aralığını örnekler; satın almadan önce güncel fiyatları kontrol edin.

<!--en:6a1855b9-->
:GPU kiralama anlık görünümü, isteğe bağlı, GPU başına (Kasım 2026)

<!--en:03395bfe-->
| Sağlayıcı (düzey) | Uygun fiyatlı GPU seçeneği | ≈ ABD doları/saat | 1× H100 80 GB ≈ ABD doları/saat |

<!--en:abed5e1b-->
| Vast.ai | RTX 4090 24 GB | 0.30–0.50 | 1.80–2.40 |

<!--en:55559b2c-->
| RunPod | RTX 4090 24 GB | 0.34–0.89 | 1.99–3.99 |

<!--en:a5ceef48-->
| Lambda | A100 40 GB | 1.99 | 3.29–4.29 |

<!--en:59e0af8d-->
| Nebius | RTX PRO 6000 96 GB | 1.80 | 4.50 |

<!--en:cd8e0177-->
| Voltage Park | H100 80 GB (listelenen tek fiyat) | 1.99 | 1.99 |

<!--en:364ebbcb-->
| AWS (Hiper Ölçekleyici) | L4 24 GB (g6.xlarge) | 0.80 | 6.88 (p5) |

<!--en:14e4eafc-->
| Azure (Hiper Ölçekleyici) | T4 16 GB (NC4as T4 v3) | 0.53 | 6.98 (NC40ads H100 v5, 94 GB) |

<!--en:90ef12ac-->
| Google Cloud (Hiper Ölçekleyici) | L4 24 GB (g2-standard-4) | 0.71 | ≈ 11 (8 GPU'lu A3) |

<!--en:4e94d595-->
RunPod fiyat aralıkları topluluk sunucularından veri merkezi katmanına kadar uzanır. Azure'un tek GPU'lu H100 makinesi 94 GB H100 NVL taşır. Google Cloud ise H100 kartını isteğe bağlı olarak yalnızca 8 GPU'lu makine halinde satar ve tabloda GPU başına birim fiyat verilmiştir.

<!--en:a6cce338-->
İki çekince önemlidir. Birincisi, çoklu GPU düğümleri GPU başına kabaca doğrusal fiyatlandırılır ama ara bağlantı öyle değildir: NVLink bağlantılı bir 8×H100 makine, sekiz adet PCIe kartından bambaşka bir araçtır ve iletişim yoğun eğitim (:numref:`sec_training_systems`) bu farkı açıkça ortaya koyar. İkincisi, daha yeni donanım birim iş başına her zaman daha ucuz değildir. B200 bulut örnekleri Kasım 2026 itibarıyla GPU-saat başına yaklaşık 7–14 ABD dolarıdır ve yalnızca daha yüksek bellekleri ile FP8/FP4 iş hacimlerinden yararlanan işlerde karşılığını verir.

<!--en:3b626a76-->
### Tamamlanan Sonuç Başına Maliyet

<!--en:af6755f3-->
Saatlik fiyat; kurulum süresini, hata ayıklarken geçen boşta kalma süresini, çalıştırma bittikten sonra da ücretlendirilmeye devam eden depolamayı, dışarı veri çıkışını ve mühendislik zamanını içeren daha büyük bir toplamın yalnızca en görünür kalemidir. Bu nedenle daha hızlı ve daha pahalı bir GPU, *tamamlanmış* bir deneyin toplam maliyetini düşürebilir. Aşağıdaki model, en yavaş kartta sekiz saat süren bir işi üç pazar yeri GPU'sundan hangisinin en ucuza tamamladığını hesaplar. Kendi varsayımlarınızla yeniden çalıştırın:

<!--en:d4185e1b-->
Faturalar 5.40, 8.60 ve 9.92 ABD doları tutar; dolayısıyla çıplak fatura ucuz kartı öne çıkarır. Yarım saatlik mühendislik zamanı eklendiğinde toplamlar 35.40, 38.60 ve 39.92 ABD dolarına yükselir; değerler birbirine çok yaklaşsa da sıralama değişmez. Ancak yavaş kart hızlı olana kıyasla yarım saatlik tek bir ek hata ayıklama turuna ihtiyaç duyarsa toplam maliyeti 65 ABD dolarının üzerine çıkar ve sıralama tersine döner; yani hata ayıklama turlarının sayısı da en az saatlik fiyat kadar maliyet modelinin bir parçasıdır. İş yükünün büyüklüğü ise daha da belirleyicidir: 7B parametreli bir modelin LoRA ince ayarı tek bir tüketici GPU'sunda birkaç saat sürebilirken, küçük bir dil modelinin ön eğitimi binlerce GPU-saat alabilir. Saatlik fiyattaki küçük farkları karşılaştırmadan önce iş yükünü tahmin edin.

<!--en:89cb8cd2-->
İki maliyet kalemi kolayca gözden kaçar:

<!--en:870a1ee4-->
* **Spot ve kesilebilir kapasite** çoğu zaman yarı yarıya veya daha fazla indirimlidir; etkileşimli oturumlara ya da kontrol noktası alınmayan çalıştırmalara değil, düzenli kontrol noktası alıp temiz biçimde kaldığı yerden devam edebilen işlere uygundur (:numref:`sec_training_systems`). AWS iki dakika önceden uyarır, Google Cloud varsayılan olarak en fazla 30 saniyelik bir kapanma süresi tanır ve Vast.ai üzerindeki kesilebilir bir bulut örneği daha yüksek teklif geldiği anda süreçlerini sonlandırarak durur. Kurtarma mekanizmasını uzun çalıştırma sırasında değil, öncesinde sınayın.

<!--en:4031bbf8-->
* **Veri çıkış ücretleri.** Kasım 2026 itibarıyla AWS ve Azure, ayda ilk 100 GB sonrasındaki internet yönlü veri gönderimi için GB başına yaklaşık 0.09 ABD doları ücret alır. Bir ay boyunca her gün 140 GB'lık bir kontrol noktasını indirmek yaklaşık 370 ABD doları tutar; bu tutar bir pazar yeri RTX 4090 kartını ay boyunca aralıksız çalıştırmaktan (saati 0.44 ABD dolarından 720 saat, yaklaşık 320 ABD doları) daha pahalıdır. Veri ile hesaplamayı aynı bölgede tutun ve iş akışınız büyük çıktıları sık sık taşıyorsa RunPod gibi veri çıkış ücreti almayan sağlayıcıları tercih edin.

<!--en:a45e3f3e-->
## Kiralık Makinede Çalışma

<!--en:181ce5c9-->
### Bulut Örneği Kurulumu ve Denetimler

<!--en:444ebe16-->
Yeni başlatılan bir bulut örneği bilinmeyen bir makinedir ve üzerindeki ilk dakikalar uzun bir çalıştırmaya güvenilip güvenilemeyeceğini belirler. İşe sağlayıcının sürücüler, CUDA ve kapsayıcı çalışma ortamı önceden kurulmuş güncel derin öğrenme kalıbıyla başlayın; çıplak bir işletim sistemi kalıbı daha sonra yeniden üretilmesi gereken ek kurulum adımları çıkarır. Her sağlayıcıda aynı şekilde çalışan :numref:`sec_interactive_development` içindeki SSH tüneliyle veya VS Code Remote SSH ile bağlanın. SSH bağlantısı koptuğunda eğitimin sonlanmaması için uzun işleri `tmux` altında yürütün ve önce makineyi denetleyin:

<!--en:501c4493-->
Modelden tek bir yığın geçiren ve bir kontrol noktasını yazıp geri okuyan kısa bir duman testi, sağlayıcının sağlık göstergelerinin kaçırdığı sorunları yakalar: bozuk sürücüler, dolu diskler, salt okunur bağlama noktaları ve GPU'yu meşgul tutamayacak kadar yavaş akan veri kümeleri.

<!--en:3be3f75a-->
### Tek Kullanımlık Bulut Örnekleri, Kalıcı Sonuçlar

<!--en:58d2e1d2-->
Kiralanan bir bulut örneği geri alınabilir, çökebilir veya yanlışlıkla silinebilir; üzerindeki çalışmanın bu üç durumdan da sağ çıkması gerekir.

<!--en:3c76535a-->
![Hesaplama kaynağını başlatın, güvenli biçimde bağlanın, kontrol noktalarını kalıcı depolamaya yazın ve sanal makineyi silin; yedek bir makinede bu depolamadan kaldığınız yerden devam edin.](../img/tools-cloud-lifecycle.svg)

<!--en:1d06494e-->
:numref:`fig_tools_cloud_lifecycle` içindeki iş akışı makinenin ömrünü çalışmanın ömründen ayırır. Kod Git üzerinde tutulur ve bulut örneğine klonlanır. Veri ile kontrol noktaları, işin kendi belirlediği bir takvimle kalıcı nesne depolamaya (S3, GCS veya sağlayıcının disk birimi ürünü) kopyalanır. Böylece bulut örneğini kaybetmek en fazla son kontrol noktasından beri yapılan işi kaybettirir ve yeni bir makine depolamadan kaldığı yerden devam eder.

<!--en:a4f4c885-->
Deney bittiğinde fatura yazan her şeyi silin: bulut örneğini, disklerini ve anlık görüntülerini, ayrılmış IP adreslerini ve artık kullanılmayan depolama kovalarını. İlk günden bir fatura uyarısı kurun. Boşta duran bir GPU da çalışan bir GPU ile aynı tarifeden ücretlendirilir. Uyarılar kullanımın gerisinden geldiği için, sızdırılan bir kimlik bilgisinin yol açacağı zararı sınırlayan asıl güvence hesabın GPU kotasıdır.

<!--en:ace9a186-->
Artık kiralık bir makineyi tamamlanan sonuç maliyetine göre seçebilir ve makine arızalandığında çalışmamızı güvende tutabiliriz. Yılın çoğu gününde meşgul olan bir GPU'yu kiralamak sonunda satın almaktan daha pahalıya gelir; :numref:`sec_hardware_buyers` hangi donanımın satın alınması gerektiğini inceler.

<!--en:30ac03ff-->
## Özet

<!--en:822c7fbc-->
Kitaptaki not defterlerinin çoğu 8 GB'tan az GPU belleği gerektirir ve tek GPU'lu her not defteri 24 GB'lık bir karta sığar; dolayısıyla yüksek kiralama faturaları ağırlıklı olarak dil modeli ölçeğinde ortaya çıkar. Bulut GPU pazarı hiper ölçekleyicileri, GPU uzmanlarını ve pazar yerlerini kapsar; aynı silisyum için birkaç katlık fiyat farkının yanı sıra çok farklı düzeylerde yönetilen bütünleştirme, güvenilirlik ve operasyonel güven sunar. Makineleri her zaman saatlik etiket fiyatı yerine kurulum, hata ayıklama turları, kalıcı depolama, veri çıkışı ve mühendislik zamanını hesaba katan tamamlanan sonuç başına toplam maliyete göre karşılaştırın. Spot kapasite, kontrol noktası alan ve yeniden başlatılabilir işlerde hesaplama faturasını düşürürken etkileşimli veya kontrol noktası olmayan çalışmalar için uygun değildir; bulutlar arası veri çıkış ücretleri ise büyük kontrol noktalarının tekrarlı aktarımını hızla cezalandırır. Kiralanan her bulut örneğine tek kullanımlık davranın: hazır bir kalıptan başlatın, `tmux` altında SSH tüneliyle bağlanın, kontrol noktalarını kalıcı depolamaya aktarın ve çalıştırma biter bitmez ücretlendirilen tüm kaynakları silin.

<!--en:2294243a-->
## Alıştırmalar

<!--en:c409e02e-->
1. [code] **Tepe bellek ve yığın boyutu.** Kitaptaki not defterlerinin çoğu 8 GB GPU belleğinin altında kalır; bu nedenle :numref:`tab_cloud_prices` içindeki 24 GB'lık bir kart daha büyük bir yığın için alan bırakır. [:numref:`sec_natural-language-inference-bert`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_bert`]{.content-visible when-profile="staging"} içindeki kodlayıcı ince ayarını bir GPU üzerinde, örneğin barındırılan bir not defterinde (:numref:`sec_hosted_notebooks`), bir kez kendi yığın boyutuyla ve bir kez de bunun yarısıyla çalıştırın. Her iki çalıştırma için :numref:`fig_bg_allocator` içindeki üç GPU belleği görünümünün tepe değerlerini kaydedin.
    1. Bu üç görünümden hangisi çalıştırmanın karta sığıp sığmayacağını belirler ve neden?
    1. Söz konusu görünümün tepe değerini yığın boyutunun doğrusal bir fonksiyonu olarak uydurun ve 24 GB'lık bir kart ile 80 GB'lık bir karta sığacak en büyük yığını tahmin edin. Kesim noktası belleğin hangi kısmını temsil eder?
    1. İki çalıştırmanızın arasında kalan bir yığın boyutunu veya böyle bir kart mevcutsa 24 GB tahminini çalıştırın ve ölçülen tepe değerini doğrusal tahminle karşılaştırın.
   :exlabel:`ex_cloud-instances-peak-memory`

<!--en:b16ce611-->
1. **Güven sınırı.** Bir ince ayar işi, eğitim verisini makine üzerinde saklanan bir erişim anahtarıyla nesne depolamadan okuyor ve kontrol noktalarını makinenin yerel diskine yazıyor.
    1. Veri herkese açık bir veri kümesidir ve iş bir pazar yeri sunucusunda çalışıyor. Veri kümesinin yanı sıra iş çalışırken sunucu işletmecisi neleri okuyabilir veya değiştirebilir? Veri herkese açık olduğu halde bu öğelerden hangileri yine de önem taşır? Makine diskini şifrelemek bunları sunucu işletmecisinden neden korumaz?
    1. Veri bir hastanenin tıbbi kayıtlarıdır ve iş bir hiper ölçekleyiciye taşınmıştır. İş çalışırken veriyi ve kontrol noktalarını hâlâ hangi taraflar okuyabilir? Teknik denetimlerin yanı sıra kayıtlar yüklenmeden önce nelerin yürürlükte olması gerekir?

<!--en:95619864-->
1. [code] **Maliyet modelinde mühendislik zamanı.** `#cloud-instances-cost-model` içinde `complete` sütunu faturaya `setup_hours * engineer_per_hour` terimini ekler.
    1. `setup_hours` değeri üç GPU için de aynı olduğu sürece `engineer_per_hour` değeri ne olursa olsun bu terimin hangi GPU'nun en ucuz olduğunu neden değiştiremeyeceğini açıklayın.
    1. Sonuçları bekleyen veya çalıştırmayı kontrol eden bir mühendis, `wall_hours` süresinin $f$ kadarlık bir kesrini bu işe harcar. Bu süreyi `engineer_per_hour` ücretiyle `complete` sütununa ekleyin ve H100 ile RTX 4090 seçeneklerinin aynı maliyete geldiği $f$ değerini bulun. Bu değer, RTX 4090 üzerindeki 8 saatlik çalıştırma boyunca kaç dakikalık dikkate karşılık gelir?
    1. Her iki mühendislik terimini de dışarıda bırakın. Yalnızca fatura bazında RTX 4090 ile başabaş gelmek için H100 kartının hangi `relative_speed` değerine ihtiyacı vardır?
    1. :numref:`tab_cloud_prices` içindeki pazar yerlerinden birinden üç GPU'nun bugünkü isteğe bağlı fiyatlarını alın, tarihi not edin ve başabaş kesri olan $f$ değerini yeniden hesaplayın. Değer iki kattan fazla değişiyor mu?
   :exlabel:`ex_cloud-instances-engineering-time`

<!--en:47408d3e-->
1. [code] **Duman testi betiği.** Kiralık bir makinenin uzun bir çalıştırmadan önce geçmesi gereken bir betik yazın. Betik, seçeceğiniz küçük bir modeli `d2l.FashionMNIST` üzerinde eğitmeli ve başarısız olan ilk denetimde açıklayıcı bir iletiyle sonlanmalıdır.
    1. Dört denetim gerçekleştirin: komut satırında adı verilen hızlandırıcı görünür olmalı; kontrol noktası dizininde belirtilen sayıda boş bayt bulunmalı; hızlandırıcı üzerinde bir eğitim adımı çalışmalı; `d2l.save_checkpoint` ile yazılıp `d2l.load_checkpoint` ile geri okunan bir kontrol noktası tüm parametre ve optimize edici tensörlerini bire bir yeniden üretmelidir.
    1. Veri yineleyicisinin saniyede sağladığı yığın sayısı ile modelin halihazırda cihazda bulunan bir yığın üzerinde sürdürdüğü saniyedeki eğitim adımı sayısını karşılaştıran beşinci bir denetim ekleyin. Bu iki hızın neden ayrı ayrı ölçülmesi gerekir?
    1. Her hata durumunu kendi makinenizde yapay olarak tetikleyin. Diskte bulunandan daha fazla boş alan isteyin, kontrol noktası dizinini salt okunur yapın ve yineleyiciyi her yığında `time.sleep` ile yavaşlatın. Kök kullanıcı dizin izinlerini yok saydığı için salt okunur testini kök olmayan bir kullanıcıyla çalıştırın. Betik olmasaydı, her saat bir kontrol noktası yazan 8 saatlik bir çalıştırmada bu hataların her biri ne zaman ortaya çıkardı? Hangisi çalıştırmayı hiçbir zaman durdurmazdı?
   :exlabel:`ex_cloud-instances-smoke-test`

<!--en:c4992092-->
1. **NVLink veya PCIe.** ● İki sağlayıcı GPU-saat başına aynı fiyata sekiz adet H100 sunuyor. Düğümlerden biri GPU'ları NVLink ile, diğeri yalnızca PCIe 5.0 üzerinden bağlıyor. Veri paralel bir iş, $N$ parametreli ve BF16 gradyanlı bir Transformer eğitiyor; böylece iletişim süresine $S = 2N$ bayt giriyor (:numref:`sec_multi_gpu`). Her GPU adımda $b$ belirteç işliyor ve bu işlem $6Nb$ FLOP gerektiriyor (:numref:`sec_scaling-laws`). Veri yolu bant genişliği $1/\beta_\textrm{link}$ değerini yön başına anma hızı olarak NVLink için 450 GB/s ve PCIe için 64 GB/s alın; her iki düğümün de H100 kartının 989 TFLOPS yoğun BF16 hesaplama gücünün %40'ını sürdürdüğünü kabul edin. İletişimin hesaplamayla örtüşmediğini varsayın.
    1. $N = 1.3 \times 10^9$ için $b = 16{,}384$ ve $b = 4{,}096$ değerlerinde her iki düğümdeki adım süresini hesaplayın. Belirteç başına maliyette NVLink düğümünü yakalamak için PCIe fiyatının hangi oranda düşmesi gerekir?
    1. İletişim süresinin hesaplama süresine oranı $N$ değerine bağlı değildir; çünkü her iki süre de onunla doğru orantılı büyür (:numref:`sec_hardware`). Her düğümde iletişimin hesaplama kadar sürdüğü GPU ve adım başına belirteç sayısını bulun.
    1. Gradyan biriktirme (:numref:`subsec_mp-accumulation`), her $N_{\textrm{accumulation}}$ mikro yığında bir iletişim kurar. Bu yöntem bulduğunuz eşiği nasıl değiştirir ve eğitim açısından neyi değiştirir?

<!--en:5e51df06-->
1. **Spot kapasitede yeniden başlatmalar.** ● Bir iş $T$ saatlik hesaplama gerektiriyor. Spot kapasitede kesintiler, aralarındaki ortalama süre $M$ olan bir Poisson süreci olarak geliyor. Her kesintiden sonra yedek bulut örneğinin başlaması $R$ saat sürüyor ve iş sıfırdan yeniden başlıyor. Spot kapasite isteğe bağlı fiyatın $q$ kesri kadar maliyetlidir ve yeniden başlatma süresi de ücretlendirilir. Yedek bulut örneği başlarken kesinti gelmediğine göre işi bitirmek için beklenen duvar saati süresi şöyledir:

   $$\mathbb{E}[T_{\textrm{wall}}] = \left(e^{T/M} - 1\right)(M + R).$$

   :numref:`sec_hosted_notebooks` içindeki :exref:`ex_hosted-notebooks-checkpoint-interval`b alıştırması, geri yükleme sırasında da kesinti gelebilen durum için karşılık gelen formülü türetir. Orada $M + R$ çarpanı $M e^{R/M}$ halini alır.
    1. $T = 8$ saat, $R = 0.25$ saat ve $q = 0.5$ için $M = 24$, $8$ ve $4$ saat değerlerinde beklenen spot maliyetini isteğe bağlı maliyetin bir kesri olarak hesaplayın.
    1. $R \ll M$ ve $q = 0.5$ olsun. Beklenti anlamında spot kapasitenin tam olarak $T$ süresi $M$ değerinin sabit bir katının altında kaldığında daha ucuz olduğunu gösterin ve bu katı hesaplayın.
    1. Şimdi işin, :citet:`Young.1974` çalışmasının :exref:`ex_hosted-notebooks-checkpoint-interval`a alıştırmasındaki aralığı uyarınca her $\tau = \sqrt{2 \delta
       M}$ saatlik hesaplamadan sonra bir kontrol noktası yazdığını ve her yazma işleminin $\delta$ saat sürdüğünü varsayın. Bir kesinti yalnızca son kontrol noktasından bu yana yapılan işi kaybettirir. $\mathbb{E}[T_{\textrm{wall}}]$ formülünü $\tau + \delta$ uzunluğundaki tek bir bölüte uygulayın ve $\delta = 2$ dakika, $R = 0.25$ saat ile $M = 24$, $8$, $4$, $2$ ve $1$ saat için spot kapasitenin beklenti anlamında daha ucuz kaldığı en büyük $q$ değerini bulun.
   :exlabel:`ex_cloud-instances-spot-restart`

<!--en:6f2f5d3a-->
[Tartışmalar](https://d2l.discourse.group/t/36843)

<!--en:f2f65b97-->
Bulut bilişim: GPU kiralama katmanları, tamamlanan sonuç başına maliyet ve spot dayanıklılığı<br>**hiper ölçekleyiciler, uzmanlar ve pazar yerleri · sonuç başına maliyet · NVLink ve PCIe · spot yeniden başlatmalar · veri çıkış ücretleri · tek kullanımlık sanal makineler**

<!--en:de0a669e-->
::: {.slide title="Bir Proje Yerel ve Barındırılan Çalışma Ortamlarını Aştığında"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:734e2594-->
- **Bulut kiralamayı zorunlu kılan üç duvar:** (1) Eğitimin 12 saatlik barındırılan oturum sınırlarını veya kotaları aşması; (2) tam ince ayarların veya uzun bağlamların $80\text{--}96\text{ GB}$ HBM gerektirmesi; (3) çoklu GPU ölçeklemesinin $450\text{--}900\text{ GB/s}$ NVLink gerektirmesi.

<!--en:e804ab1e-->
- **Kalıcı iki bulut kuralı:** Bulut örneklerini (yalnızca saatlik etiket fiyatına göre değil) **tamamlanan sonuç başına toplam maliyete** göre seçin ve kiralanan her sanal makineye **tek kullanımlık** gözüyle bakın.

<!--en:d723510d-->
::: {.slide title="Üç Bulut Hızlandırıcı Sağlayıcı Katmanı"}

<!--en:e2ad9d75-->
[Kiralama Pazarı]{.kicker}

<!--en:dd8c7c00-->
GPU kiralama sağlayıcıları, silisyumdan ziyade onu çevreleyen yönetilen hizmetler, fiyat dağılımı ve operasyonel güven sınırı bakımından ayrışır:

<!--en:e8ac7f97-->
- **Hiper ölçekleyiciler (AWS, GCP, Azure):** Tam kurumsal bulut (IAM, VPC'ler, uyumluluk, yönetilen depolama, v5e için $\sim\$1.20/\text{hr}$ düzeyinde GCP TPU'lar); en yüksek isteğe bağlı GPU fiyatları ve kota onay süreçleri.

<!--en:b59ef5fb-->
- **GPU uzmanları (Lambda, Nebius, Voltage Park, CoreWeave):** Hızlı çoklu GPU ara bağlantısı ve hazır makine öğrenmesi kalıplarıyla anında self-servis başlatma (H100 başına $\sim\$2\text{--}6/\text{hr}$).

<!--en:6c93e948-->
- **Pazar yerleri (Vast.ai, RunPod):** Tüketici sınıfı RTX 4090 kartları ($\sim\$0.30\text{--}0.89/\text{hr}$) ve $\sim\$1.80/\text{hr}$ seviyesinden başlayan H100 kartları dahil veri merkezi ve topluluk sunucularını bir araya getirir.

<!--en:10c7c72f-->
::: {.slide title="Güven Sınırları, Uyumluluk ve Sunucu Yalıtımı"}

<!--en:601ce421-->
[Güvenlik Mimarisi]{.kicker}

<!--en:7ecdfc55-->
- **Topluluk pazar yeri sunucuları:** Üçüncü taraf işletmeciler fiziksel erişime ve hipervizör kök yetkisine sahiptir; disk şifrelemesi, yürütme sırasında açık metin olarak RAM/VRAM içinde durmak zorunda olan anahtarları veya ağırlıkları gizleyemez.

<!--en:a6d9c34a-->
- **Denetlenmiş veri merkezleri ve hiper ölçekleyiciler:** Özel ağırlıklar için denetlenmiş katmanları ve kısa ömürlü kapsamlı belirteçleri kullanın; düzenlemeye tabi verileri (HIPAA) yüklemeden önce imzalı yasal **BAA** sözleşmesi (ve VPC/KMS denetimleri) şart koşun.

<!--en:0373268b-->
::: {.slide title="Tarihli İsteğe Bağlı GPU Fiyat Görünümü (Kasım 2026)"}

<!--en:bfe6f3da-->
[Pazar Fiyat Dağılımı]{.kicker}

<!--en:fb0600b7-->
- **Aynı silisyum için $3\times\text{--}5\times$ fiyat dağılımı:** 80 GB'lık bir H100 pazar yerlerinde $\$1.80\text{--}3.99/\text{hr}$, GPU uzmanlarında $\$1.99\text{--}4.50/\text{hr}$ ve hiper ölçekleyicilerde $\$6.88\text{--}11.00/\text{hr}$ fiyatla kiralanır.

<!--en:241a3eaf-->
- **Giriş seviyesi 24 GB katmanı:** Pazar yeri RTX 4090 kartları ($\$0.30\text{--}0.89/\text{hr}$) ve hiper ölçekleyici L4 kartları ($\$0.71\text{--}0.80/\text{hr}$), tek GPU'lu ince ayar ve değerlendirme işlerini en düşük fatura maliyetiyle karşılar.

<!--en:e379b70b-->
::: {.slide title="Çoklu GPU Ara Bağlantıları Neden Doğrusal Fiyatlandırılmaz?"}

<!--en:0090f05f-->
[Ara Bağlantı Aritmetiği]{.kicker}

<!--en:62986f88-->
- **$8\times\text{H100}$ üzerinde NVLink ($450\text{ GB/s}$) ve PCIe 5.0 ($64\text{ GB/s}$):** Sürekli $395.6\text{ TFLOP/s}$ hızda, iletişim süresi hesaplama süresine NVLink üzerinde $b_{\text{balance}} \approx 513$ belirteç/GPU değerinde, PCIe üzerinde ise $3{,}606$ belirteç/GPU değerinde eşitlenir ($W = 8$).

<!--en:a0b439f4-->
- **$b = 4{,}096$ belirteç/GPU düzeyinde etki:** NVLink yalnızca $\sim 13\%$ ek yük getirirken, PCIe gradyan biriktirme ile amorti edilmediği sürece **$88\%$ ek yük** bindirir.

<!--en:5101a0ef-->
::: {.slide title="Tamamlanan Sonuç Başına Toplam Maliyet ve Saatlik Fiyat"}

<!--en:1bd8ba3a-->
[Deney Ekonomisi]{.kicker}

<!--en:448750b8-->
- **Doğrudan bulut faturası:** Yürütme duvar saati süresini $T_{\text{wall}}$, kurulum saatlerini $T_{\text{setup}}$, kalıcı depolamayı $C_{\text{store}}$ (makine durdurulmuşken bile ücretlendirilir) ve dışarı veri çıkışını $C_{\text{egress}}$ kapsar.

<!--en:99a068aa-->
- **Mühendis zamanı ($p_{\text{eng}}$):** Kurulum ve hata ayıklama turları ile bekleme sırasındaki kısmi dikkat süresi $f \cdot T_{\text{wall}}$, çoğu zaman ham GPU faturasından daha ağır basar.

<!--en:58f05932-->
::: {.slide title="GPU Katmanları Arasında Deney Maliyetini Modelleme" layout="tight"}

<!--en:0553b36a-->
[Çalıştırılabilir Maliyet Modeli]{.kicker}

<!--en:0a3ed353-->
RTX 4090 üzerinde 8 saat süren bir işte pazar yeri RTX 4090 ($\$0.40/\text{hr}$), A100 80 GB ($\$1.20/\text{hr}$) ve H100 ($\$2.50/\text{hr}$) seçeneklerini karşılaştıralım:

<!--en:f724decc-->
- **Yalnızca fatura:** 4090 kazanır ($\$5.40$ karşısında $\$8.60$ ve $\$9.92$); çünkü $6.25\times$ daha düşük saatlik fiyatı, H100 kartının $3\times$ hızlanmasına üstün gelir.

<!--en:ff31fbf0-->
- **Saati $\$60/\text{hr}$ üzerinden 0.5 saat kurulumla:** Toplam maliyetler **$\$35.40$, $\$38.60$ ve $\$39.92$** değerlerine yakınsar; sabit kurulum maliyeti her üçünü eşit kaydırarak farkı $\$5$ altına indirir.

<!--en:7b5ccff9-->
::: {.slide title="GPU Katmanları Arasında Deney Maliyetini Modelleme (Kod)" layout="tight"}

<!--en:0553b36a-2-->
[Çalıştırılabilir Maliyet Modeli]{.kicker}

<!--en:4cb1c5cb-->
::: {.slide title="Daha Pahalı Bir GPU Toplamda Ne Zaman Daha Ucuzdur?"}

<!--en:304bac5c-->
[Başabaş Analizi]{.kicker}

<!--en:7ed72f16-->
- **1. Fazladan bir 30 dakikalık hata ayıklama turu ($\$30+$):** 8 saatlik RTX 4090 çalıştırmasını $\$35.40$ düzeyinden $\$65$ üzerine çıkarır ve 2.67 saatlik H100 seçeneğini ($\$39.92$) çok daha ucuz hale getirir.

<!--en:8d7bb770-->
- **2. 7 dakikalık dikkat eşiği ($f \approx 1.4\%$):** H100 faturada yalnızca $\$4.52$ ek ücret karşılığında $5.33\text{ hours}$ duvar saati süresi kazandırdığından, 8 saatlik çalıştırmayı beklemek saati $\$60/\text{hr}$ üzerinden mühendisin **$6.8\text{ minutes}$** dikkatini bile tüketse H100 öne geçer.

<!--en:5e0c7e77-->
::: {.slide title="Spot ve Kesilebilir Kapasite Ekonomisi"}

<!--en:125427aa-->
[Kesilebilir Hesaplama]{.kicker}

<!--en:62cdd198-->
- **Kontrol noktası olmadan üstel patlama:** $8\text{ h}$ süreli bir iş Poisson kesintilerinden ($M = 4\text{ h}$, $R = 0.25\text{ h}$) sonra sıfırdan başlarsa beklenen duvar saati süresi $27.2\text{ h}$ değerine ulaşır; bu da $50\%$ spot indiriminde bile isteğe bağlı kiralamadan **$1.70\times$ daha pahalıdır**.

<!--en:99e13f47-->
- **Kontrol noktası olmayan işleri veya canlı etkileşimli oturumları asla spot sanal makinelerde çalıştırmayın.**

<!--en:e23b326e-->
::: {.slide title="Kontrol Noktası Alma Spot Kapasiteyi Nasıl Kârlı Kılar?"}

<!--en:1616a06c-->
[Dayanıklı Spot Çalıştırmalar]{.kicker}

<!--en:2821b1ff-->
Bir eğitim betiği her $\tau^* = \sqrt{2\delta M}$ saatte bir $\delta$ süreli kalıcı bir kontrol noktası kaydettiğinde, her kesinti tüm çalıştırma yerine en fazla $\tau^*$ kadar ilerleme kaybettirir:

<!--en:f9c3bf53-->
- **Bölüt duvar saati beklentisi:** Uzunluğu $\tau^* + \delta$ olan her bölüt şu beklenen duvar saati süresinde tamamlanır:
  $$\mathbb{E}[T_{\text{seg}}] = \left(e^{(\tau^* + \delta)/M} - 1\right)(M + R)$$

<!--en:b419726d-->
- $(\tau^* + \delta) / M \ll 1$ olduğundan üstel patlama ortadan kalkar ($e^x - 1 \approx x + x^2/2$).

<!--en:ee9f3aaf-->
- **Somut etki ($T = 8\text{ h}$, $\delta = 2\text{ min}$, $R = 15\text{ min}$):**
  - Kesintiler ortalama her $M = 4\text{ hours}$ sürede bir gerçekleşse bile her $\tau^* \approx 31\text{ minutes}$ aralıkla kontrol noktası almak toplam ek yükü küçük tutar; böylece $q \lesssim 0.80$ olan her fiyat oranında spot bulut örnekleri isteğe bağlı örneklerden daha ucuz kalır.

<!--en:3159c391-->
::: {.slide title="Gizli Fatura: Veri Çıkışı ve Boşta Duran Depolama"}

<!--en:ec6c7757-->
[Depolama ve Ağ Maliyetleri]{.kicker}

<!--en:e51e2639-->
- **Veri çıkış ücreti şoku ($\sim\$0.09/\text{GB}$):** $140\text{ GB}$ boyutunda bir kontrol noktasını 30 gün boyunca günde bir kez indirmek ($4.2\text{ TB}$), **veri çıkış ücreti olarak $\approx\$370$** tutar; bu da tüm ay boyunca 24/7 bir pazar yeri RTX 4090 kartı kiralamaktan daha fazladır.

<!--en:6682e559-->
- **Üç savunma kuralı:** Hesaplama ile nesne depolamayı aynı bulut bölgesinde konumlandırın, bulutlar arası iş akışlarında sıfır çıkış ücretli depolama (örneğin R2 / RunPod) kullanın ve bağlı olmayan NVMe disk birimlerini hemen silin.

<!--en:95fc5039-->
::: {.slide title="İlk Dakika Doğrulaması ve Duman Testi"}

<!--en:7012bfd8-->
[Bulut Örneği Başlatma Denetimi]{.kicker}

<!--en:b73e2bc2-->
- **Açılış ve kabuk kontrolü:** Uzun işleri başlatmadan önce `tmux new -s train` içinde çalışmaya başlayın, `nvidia-smi` ve `df -h` komutlarını çalıştırın ve çerçevenin CUDA görünürlüğünü doğrulayın.

<!--en:e6f83c1b-->
- **60 saniyelik otomatik duman testi:** (1) Boş GPU VRAM miktarını, (2) yazılabilir kontrol noktası bağlama noktasını (salt okunur diskleri 1. saatten önce yakalar), (3) 1 ileri/geri adımı + bit düzeyinde kontrol noktası yazma/okuma döngüsünü ve (4) veri yükleyici yığın/s hızının $>$ GPU adım/s hızından büyük olduğunu doğrulayın.

<!--en:e96e2fdf-->
::: {.slide title="Tek Kullanımlık Hesaplama, Kalıcı Çıktılar"}

<!--en:9ff61899-->
[Operasyonel Yaşam Döngüsü]{.kicker}

<!--en:d0c050b9-->
Araştırmanızın yaşam süresini tek bir sanal makinenin yaşam süresinden ayırın:

<!--en:bce3864c-->
- **Hazırlama ve klonlama:** Standart bir derin öğrenme kalıbından başlatın, SSH tüneliyle bağlanın ve deponuzu `git clone` ile çekin.

<!--en:2546d4b7-->
- **Kontrol noktalarını makine dışına eşitleme:** Kontrol noktalarını ve günlükleri düzenli aralıklarla kalıcı nesne depolamaya (S3, GCS, R2) gönderin; böylece sanal makineyi kaybetmek en fazla bir kontrol noktası aralığı kaybettirir.

<!--en:c36f99b1-->
- **Kapatma ve koruma sınırları:** İş biter bitmez sanal makineyi, geçici diskleri, anlık görüntüleri ve ayrılmış IP adreslerini silin. İlk günden bir **fatura uyarısı** tanımlayın ve sızdırılan bir API anahtarının bir gecede 100 GPU başlatamaması için **hesap GPU kotalarını** sıkı tutun.

<!--en:06f5b97a-->
::: {.slide title="Kavram Kontrolü: Bulut Ekonomisi ve Güvenilirlik"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:cd25949f-->
Bulut sistemleri muhakemenizi şu üç problem üzerinde sınayın:

<!--en:73127adc-->
1. Farklı yığın boyutlarında yapılan BERT ince ayarının bellek profillemesinde tepe etkin bellek $M(B) = 1.8\text{ GiB} + 0.15\text{ GiB} \cdot B$ bağıntısını izlerken, önbellekleme ayırıcısının ayrılmış havuzu bundan $10\%$ daha yüksektir. Buradaki $1.8\text{ GiB}$ kesim noktası neyi temsil eder ve 24 GB'lık bir kartta bellek yetersizliği (OOM) yaşanıp yaşanmayacağını hangi bellek ölçütü belirler?

<!--en:11def560-->
2. Çalıştırma öncesi duman testi yapılmazsa, her saat kayıt alan 8 saatlik bir eğitim sırasında salt okunur bir kontrol noktası dizini (`/mnt/ckpt`) ne zaman ortaya çıkar? Saniyede 10 adım işleyebilen bir GPU'yu saniyede 2 yığınla besleyen yavaş bir ağ diski için durum nedir?

<!--en:bb8a30fa-->
3. Mühendislik zamanı hariç tutulduğunda, `#cloud-instances-cost-model` içinde H100 kartının ($\$2.50/\text{hr}$) yalnızca bulut faturası bazında RTX 4090 kartıyla ($\$0.40/\text{hr}$) başabaş gelmesi için hangi `relative_speed` değerine ulaşması gerekir?

<!--en:7babdaf6-->
::: {.slide title="Kavram Kontrolü: Bulut Ekonomisi ve Güvenilirlik (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:7b95968f-->
1. **$1.8\text{ GiB}$ kesim noktası**, yığından bağımsız bellektir (parametreler, gradyanlar, optimize edici durumları ve CUDA bağlamı). Bellek yetersizliği hatasını **fiziksel VRAM karşısında ayırıcının ayırdığı / tepe tahsis edilen bellek** belirler.

<!--en:45812d13-->
2. Salt okunur dizin **çalıştırmanın 1. saatinde**, ilk kaydetme anında çöker (bir saatlik hesaplamayı boşa harcar). Yavaş veri yükleyici ise **hiçbir zaman hata vermez**; GPU'yu $20\%$ kullanım oranında sessizce aç bırakarak maliyeti $5\times$ katına çıkarır.

<!--en:068a3a0f-->
3. 4090 kartının $\$5.40$ tutarındaki faturasını ($\$2.00$ depolama/çıkış düşüldükten sonra $\$3.40$ GPU hesaplaması) yakalamak için $(8.0 / s + 0.5) \times 2.50 = 3.40$ $\implies$ $8.0 / s = 0.86$ $\implies$ **`relative_speed` $\approx 9.3\times$** gerekir.

<!--en:7b4c9b7d-->
::: {.slide title="Özet: Bulut Hızlandırıcı Mühendisliği"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:42251f8e-->
| Karar alanı | Naif yaklaşım | Sistem mühendisliği uygulaması |

<!--en:ad38497f-->
| **Sağlayıcı katmanı seçimi** | Her zaman en düşük $\$/\text{hr}$ ilanı seçmek | Katmanı güven sınırıyla eşleştirmek: açık veri için pazar yerleri, özel/düzenlemeye tabi veri için uzmanlar ve hiper ölçekleyiciler |

<!--en:5bfd6b42-->
| **Çoklu GPU düğümü seçimi** | NVLink ile aynı fiyata PCIe üzerinde $8\times\text{H100}$ kiralamak | Ara bağlantı bant genişliğini ($450\text{ GB/s}$ NVLink ile $64\text{ GB/s}$ PCIe) adım başına belirteç yığını $b$ karşısında doğrulamak |

<!--en:15399a0b-->
| **Maliyet karşılaştırması** | Saatlik GPU kira fiyatını $p_{\text{gpu}}$ karşılaştırmak | Duvar saati süresi, kurulum/hata ayıklama turları, depolama, veri çıkışı ve mühendis zamanı dahil **tamamlanan sonuç başına maliyeti** karşılaştırmak |

<!--en:2db76214-->
| **Spot / kesilebilir makineler** | Uzun işleri veya etkileşimli oturumları kontrol noktası olmadan çalıştırmak | Spot kapasiteyi yalnızca otomatik kontrol noktası alma ($\tau^* = \sqrt{2\delta M}$) ve sınanmış geri yükleme betikleriyle kullanmak |

<!--en:73eb592a-->
| **Veri ve kontrol noktası aktarımı** | Bulutlar arasında tekrar tekrar 100+ GB kontrol noktası indirmek | Hesaplama ve depolamayı tek bölgede buluşturmak veya sıfır çıkış ücretli sağlayıcılar kullanmak |

<!--en:ca8e9552-->
| **Bulut örneği yaşam döngüsü** | Kodu ve tek kontrol noktası kopyasını sanal makinenin yerel diskinde tutmak | Sanal makinelere tek kullanımlık davranmak: kod için Git, açılışta `tmux` + duman testi, nesne depolamaya eşitleme, tüm kaynakları silme |
