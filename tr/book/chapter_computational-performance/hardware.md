<!--en:b8374a83-->
# Donanım

<!--en:036ff085-->
Önceki bölüm bir GPU'yu iki sabitle, yani $P$ tepe aritmetik hızı ve $\beta$ bellek bant genişliğiyle karakterize etti ve bayt başına $I$ FLOP gerçekleştiren bir işlemin en fazla $\min(P, I\beta)$ hızında çalıştığını gösterdi. RTX 4090 üzerinde bf16 matris çarpımları için $P = 165$ TFLOP/s ve $\beta \approx 1$ TB/s değerindedir: kartın bellekten tek bir bayt okuduğu sürede 165 kayan nokta işlemi yürütebilir. Bu iki sayı nereden gelir ve bir baytı taşımak bir FLOP yürütmekten neden bu kadar uzun sürer?

<!--en:8c1d525f-->
1B parametreli bir GPT (:numref:`sec_kv-cache`) ile her seferinde tek bir belirteç üreterek metin oluşturmayı düşünün. bf16 biçiminde ağırlıkları 2 GB yer kaplar ve üretilen her belirteç bunların tamamını okur. Bir belirteç için gereken aritmetik ($2 \times 10^9$ FLOP) tensör çekirdeklerinde 12 µs sürerken, ulaşılan 0.9 TB/s hızda 2 GB ağırlığı okumak 2.2 ms alır. Bu nedenle tek bir akış saniyede en fazla yaklaşık 450 belirteç çözebilir ve aritmetik birimlerini sürenin %99'undan fazlasında boşta bırakır.

<!--en:e523b495-->
Bu uçurumu üç fiziksel olgu açıklar: verinin yongalar arasındaki sınırları aşması gerekir, yonga dışı hatlar yonga üstü transistörlerden daha yavaş ölçeklenir ve bir baytı taşımak onunla hesap yapmaktan büyüklük mertebeleri boyunca daha fazla enerji tüketir. Bunlar birlikte $P/\beta$ sırt noktasının neden yüzler mertebesinde olduğunu ve donanım kuşakları boyunca neden yükseldiğini açıklar. Çözümlü örneğimiz bu kitabın not defterlerini çalıştıran iş istasyonudur (dört adet RTX 4090 GPU, 2026 sonu); :citet:`Hennessy.Patterson.2011` bilgisayar mimarisini derinlemesine inceler, :numref:`sec_hardware_buyers` ise donanım seçimini tartışır.

<!--en:e4c07350-->
## Bellek Hiyerarşisi

<!--en:27b5060f-->
Bir programın dokunduğu her bayt, kapasite ile hız arasında ödünleşim kuran bir bellek hiyerarşisinde yaşar (:numref:`fig_memory_hierarchy`). Yonga üstü yazmaçlar ve SRAM önbellekler yaklaşık 0.1 GB tutar ve onlarca TB/s hız sunar. GPU'nun yonga dışı DRAM belleği (veri merkezi kartlarında *yüksek bant genişlikli bellek* HBM veya tüketici kartlarında GDDR) 1–8 TB/s hızda onlarca ila yüzlerce GB tutar. Ana bilgisayar DRAM belleği CPU soketi başına yaklaşık 0.5 TB/s hızda yüzlerce GB tutar, NVMe flaş bellek yaklaşık 14 GB/s hızda terabaytlar saklar ve ağ depolaması daha da uzakta yer alır.

<!--en:c4043676-->
![2026 sonunda bellek hiyerarşisi. Aşağı inen her düzey büyüklük mertebeleri boyunca daha fazla bayt tutar ve saniyede büyüklük mertebeleri boyunca daha az bayt aktarır.](../img/mdl-perf-memory-hierarchy.svg)

<!--en:2a80943d-->
### Bant Genişliği ve Gecikme

<!--en:46abf130-->
:numref:`fig_bandwidth_ladder`, bir eğitim işinin veri yollarını 14 GB/s (NVMe) ile 8 TB/s (NVIDIA B200 HBM) arasında neredeyse üç büyüklük mertebesi boyunca sıralar. Her basamağı tek bir kural açıklar: **bant genişliği, veri hattı sayısı çarpı hat başına bit hızına eşittir**. RTX 4090, GDDR6X belleğine her biri 21 Gb/s hızında 384 hat üzerinden (yaklaşık 1 TB/s) erişirken PCIe 4.0 ×16 yuvası yön başına her biri 16 Gb/s hızında 16 şeride (32 GB/s) sahiptir: hat başına hız neredeyse aynıdır, ancak hat sayısı $24\times$ daha azdır.

<!--en:7e21786d-->
Hat sayısını mesafe belirler. HBM yığınları GPU paketinin içinde yongadan birkaç milimetre uzakta oturur ve binlerce kısa hatla bağlanır; anakart izleri yüzlerce hattı, yuvalar veya kablolar ise birkaç düzine şeridi destekler. **Yongadan uzaklaşan her adım hat sayısını ve onunla birlikte bant genişliğini yaklaşık bir büyüklük mertebesi azaltır.** Bir B200 HBM belleği 8 TB/s hızda okur, eş GPU'lara NVLink 5 üzerinden 0.9 TB/s hızda (her biri 200 Gb/s hızında yaklaşık 36 şerit kullanarak) ve ana bilgisayara PCIe 5.0 üzerinden 64 GB/s hızda ulaşır.

<!--en:3450b9d9-->
![Bir eğitim işinin kullandığı veri yollarının bant genişliği, 2026 sonu. Bağlantılar tek yönü sayar. Makinemizin bellek ve ana bilgisayar bağlantısı turuncuyla gösterilmiştir.](../img/mdl-perf-bandwidth-ladder.svg)

<!--en:48e46416-->
Bant genişliği kararlı durum akışını yönetir; *gecikme* ise ilk baytın ulaşması için geçen süredir (:numref:`fig_latency_ladder`, :citet:`Luo.Fan.Li.ea.2024` çalışmasından RTX 4090 mikro kıyaslamalarıyla). Python'dan sevk edilen tek bir anında işlem 10–100 µs ana bilgisayar süresi alır (bunun içinde donanım çekirdek başlatması 1–5 µs tutar). 10 µs içinde RTX 4090 10 MB veri akıtabilir; küçük işlemlere bellek veya hesaplama yerine sevk ek yükünün egemen olmasının nedeni budur.

<!--en:55464b1b-->
![Logaritmik ölçekte gecikmeler. Vurgulanan girdi, çekirdek başlatmanın da bir parçasını oluşturduğu Python'dan sevk edilen bir çerçeve işleminin ana bilgisayar süresidir.](../img/mdl-perf-latency-ladder.svg)

<!--en:72a70315-->
Gecikme ve bant genişliği *erişim örüntüsü* üzerinden etkileşir. DRAM anma bant genişliğine yalnızca ardışık adreslerde ulaşır. 1 GiB büyüklüğünde bir fp32 `x[idx]` vektörünü bir kez `idx` birim permütasyona eşitken, bir kez de rastgele bir permütasyonla toplayalım. GPU belleği veriyi 32 baytlık *sektörler* halinde aktarır; dolayısıyla rastgele her 4 baytlık okuma tam bir 32 baytlık sektör getirirken dizin ve çıktı vektörleri ardışık akmayı sürdürür (toplamda yaklaşık $3\times$ daha fazla bayt taşınır).

<!--en:9e6597e0-->
Birim permütasyonla toplama yaklaşık 0.9 TB/s hızda akarken rastgele toplama yaklaşık 37 ms sürer ($8\text{--}11\times$ daha yavaş) ve okuma başına tam 32 baytlık sektör kredi verilse bile tepe bant genişliğinin yalnızca üçte birine ulaşır. 32 baytlık sektörlerin ötesinde DRAM veriyi birkaç kilobaytlık açık *satırlardan* sunar; ardışık adresler açık bir satırı paylaşırken rastgele adresler tekrar tekrar yeni bir satır açma gecikmesini öder (ve adres çeviri önbelleklerini ıskalar).

<!--en:3d6edfdb-->
Yoğun matris çarpımları ve gömme aramaları (belirteç başına binlerce baytlık bitişik satırlar okur) verimli biçimde akar. Buna karşılık ince taneli rastgele erişimler (seyrek matrisler, çizge dolaşımları, karma tabloları) $\beta$ hızının küçük bir kesrinde çalışır. Daha genel olarak $\alpha$ başlangıç gecikmesiyle $n$ baytlık bitişik bir bloğu aktarmak $t(n) = \alpha + n/\beta$ sürer ve tepe bant genişliğinin yarısına $n_{1/2} = \alpha\beta$ noktasında ulaşır :cite:`Hockney.1994`. Bir NVMe sürücü için ($\alpha \approx 50\text{--}100$ µs, $\beta = 14$ GB/s) $n_{1/2} \approx 1$ MB olur; diskteki veri kümelerinin tekil örnekler yerine megabayt ölçekli parçalar halinde karıştırılmasının nedeni budur.

<!--en:bb94955d-->
## Hesaplama ve Bellek Bant Genişliği

<!--en:da2b5f00-->
### Alan ve Çevre

<!--en:8aba480d-->
Aritmetik birimleri bir silisyum yonganın iç bölgesini doldururken (alanla ölçeklenir, $O(n^2)$), G/Ç yastıkları çevre, yani *kıyı şeridi* boyunca dizilir (kenar uzunluğuyla ölçeklenir, $O(n)$, :numref:`fig_shoreline`). Transistörleri küçültmek de aynı etkiyi yaratır: üretim boyutu yarıya indiğinde mantık yoğunluğu dört katına çıkarken yonga kenarındaki lehim çıkıntısı aralığı çok daha yavaş küçülür.

<!--en:8e1beade-->
![Hesaplama alandır, G/Ç çevredir. Bir yonganın kenarını iki katına çıkarmak hesaplama gücünü dört katına çıkarır, ancak G/Ç için ayrılan yeri yalnızca iki katına çıkarır.](../img/mdl-perf-shoreline.svg)

<!--en:930c1ef2-->
Mimarlar kıyı şeridi darboğazını iki yolla hafifletir:

<!--en:47d2f167-->
1. **Silisyum ara katman üzerinde HBM:** DRAM yongalarını GPU yongasının hemen yanında dikey olarak istiflemek birkaç yüz anakart izini binlerce kısa, yoğun ara katman hattıyla değiştirir (bir CPU soketi için yaklaşık 0.5 TB/s karşısında B200'e 8 TB/s kazandırır).

<!--en:eca8a252-->
2. **Çok yongalı paketler:** Litografi tek yonga alanını *retikül sınırında* (yaklaşık $858\,\textrm{mm}^2$) tavanladığı için B200 gibi amiral gemisi hızlandırıcılar tek pakette iki retikül sınırlı yongayı birleştirerek sekiz HBM yığınını sığdırmak üzere çevreyi iki katına çıkarır.

<!--en:4fadae63-->
### Kuşaklar Arası Eğilimler

<!--en:5a052362-->
NVIDIA'nın V100 (2017) modelinden A100 ve H100 üzerinden B200 (2024) modeline uzanan veri merkezi kuşakları boyunca yoğun 16 bit FLOP/s kuşak başına yaklaşık $2.6\times$, bellek bant genişliği yaklaşık $2.0\times$ ve kapasite yaklaşık $1.8\times$ büyüdü :cite:`Gholami.Yao.Kim.ea.2024`. Sonuç olarak sırt noktası V100 üzerindeki 139 FLOP/bayt değerinden H100 üzerinde 295 değerine (B200 üzerinde 281) iki katına çıktı: 200 FLOP/bayt yoğunluklu bir işlem V100 üzerinde hesaplama sınırlıyken H100 veya B200 üzerinde bant genişliği sınırlıdır.

<!--en:56e34a57-->
### İşlem Başına Enerji

<!--en:8a2d8354-->
Güç tüketimi bant genişliğine ikinci bir sert sınır koyar. 45 nm CMOS sürecinde (:numref:`fig_energy_ladder`, :citet:`Horowitz.2014`) bir fp32 çarpımı 3.7 pJ ve 8 bit tamsayı toplaması 0.03 pJ harcarken yonga dışı DRAM'den 64 bit okumak 1.3–2.6 nJ, yani yaklaşık **500 fp32 çarpımının** enerjisini harcar. Yonga üstü SRAM okumaları ikisinin arasında yer alır (mesafeye bağlı olarak 10–100 pJ). Modern üretim düğümleri tüm sayıları aşağı çekse de hiyerarşi değişmeden kalır: veriyi taşımak onun üzerinde hesap yapmaktan çok daha fazla enerji harcar. Çekirdek kaynaştırma, daha dar sayı biçimleri ve aktivasyon yeniden hesaplama zaman kazandırdıkları fiziksel nedenin bire bir aynısıyla güçten de tasarruf sağlar.

<!--en:f095d206-->
![45 nm sürecinde işlem başına enerji. Tek bir 64 bit DRAM okuması yaklaşık 500 fp32 çarpımı kadar enerji harcar.](../img/mdl-perf-energy-ladder.svg)

<!--en:cbaa3d48-->
## GPU Mimarisi

<!--en:7a32f066-->
### Akış Çoklu İşlemcileri

<!--en:a146d685-->
Bir GPU yonga alanını *akış çoklu işlemcileri* (SM; RTX 4090 üzerinde 128 adet) halinde düzenlenmiş binlerce aritmetik birime ayırır. Her SM iş parçacıklarını *demet* adı verilen 32'lik eşadımlı gruplar halinde yürütür. Bir SM, DRAM gecikmesini gizlemek için devasa önbelleklere güvenmek yerine her çevrimde demet değiştirir; böylece duraksayan demetler belleği beklerken diğer demetler hesap yapmayı sürdürür.

<!--en:3d5148b0-->
Little yasası :cite:`Little.1961` uyarınca 250 ns gecikme boyunca $\beta = 1.0$ TB/s bant genişlikli bir bellek hattını dolu tutmak her an uçuşta $1.0\,\textrm{TB/s} \times 250\,\textrm{ns} \approx 250$ KB veri bulunmasını gerektirir (SM başına yaklaşık 2 KB veya her biri iş parçacığı başına 4 baytlık yükleme bekleyen SM başına 16 demet). Uçuşta 250 KB tutmaya yetecek paralellik sunmayan çekirdekler bant genişliği sınırlı değil, gecikme sınırlı hale gelir.

<!--en:055566b3-->
### Tensor Core Birimleri ve Sayı Biçimleri

<!--en:ae6bb8ee-->
*Tensor Core birimleri* küçük matris karolarını tek bir buyrukta çarpıp biriktirerek tıpkı bir TPU sistolik dizisi :cite:`Kung.1988,Jouppi.Young.Patil.ea.2017` gibi buyruk getirme ve çözme maliyetini tüm karoya amorti eder. Bir H100 üzerinde bf16 Tensor Core birimleri skaler fp32 için 67 TFLOP/s karşısında 989 TFLOP/s ($15\times$) sunar; tüketici sınıfı RTX 4090 üzerinde bu oran $2\times$ düzeyindedir.

<!--en:9ac905a3-->
RTX 4090 kartının tepe iş hacmini doğrudan teknik özelliklerinden türetebiliriz: 128 SM $\times$ 128 fp32 birimi $= 16{,}384$ birim; her biri 2.52 GHz artırma saatinde çevrim başına bir kaynaştırılmış çarpma-toplama (2 FLOP) yürütür:

<!--en:2e904c80-->
Tensor Core birimleri tf32 kipini aynı 82.6 TFLOP/s hızında, bf16 biçimini (fp32 biriktirmeyle) $2\times = 165.2$ TFLOP/s hızında ve fp8 biçimini anma değeri olarak $4\times = 330.4$ TFLOP/s hızında çalıştırır. Bu bölümde tf32 ve bf16 hızlarını ölçüyoruz; fp8 hızı kodumuzun hiçbir yerde sınamadığı bir anma değeridir.

<!--en:a4e9d5bf-->
![Bit bit çizilmiş kayan nokta biçimleri. fp32, tf32 ve bf16 8 bitlik üssü ve dolayısıyla aralığı paylaşır. tf32, değerleri 32 bitte saklanan bir Tensor Core hesaplama kipidir; aşağı inen diğer her basamak değer başına bayt sayısını yarıya indirir.](../img/mdl-perf-float-formats.svg)

<!--en:4632738e-->
:numref:`fig_float_formats` içinde gösterildiği gibi biçimi daraltmanın iki çatı çizgisi etkisi vardır:

<!--en:4684f3ff-->
1. **Genişliği yarıya indirmek taşınan baytları yarıya indirir** (bant genişliği sınırlı çekirdekleri $2\times$ değerine kadar hızlandırır ve ağırlık depolamasını yarıya indirir); tek istisna, Tensor Core birimleri içinde 19 bitlik değerler (10 bitlik mantis) üzerinde hesap yapan ama bellekte yine 32 bitlik kayan nokta sayıları saklayan tf32 kipidir.

<!--en:710b060c-->
2. **Genişliği yarıya indirmek çoğunlukla Tensor Core hesaplama çatısı $P$ değerini iki katına çıkarır.**

<!--en:227b7338-->
8 bit veya daha dar biçimler açık ölçek çarpanları gerektirir. fp8, tensör başına veya blok başına ölçeklerle ileri aktivasyonlar/ağırlıklar için E4M3 ve gradyanlar için E5M2 kullanır :cite:`Micikevicius.Stosic.Burgess.ea.2022`. 4 bitte (yalnızca $-6$ ile $6$ arasındaki 15 değeri kodlayan fp4 / E2M1) tensör başına ölçekleme aykırı değerlerde başarısız olur; bu nedenle donanım 16 (NVFP4) veya 32 (OCP MX) elemanlık her blok için ortak bir ölçek kullanan *mikro ölçeklemeyi* uygular :cite:`Rouhani.Zhao.More.ea.2023`.

<!--en:6cb67747-->
### Hızlandırıcı Özellikleri

<!--en:d14e0128-->
:numref:`tab_gpu_specs` iki veri merkezi GPU'sunu ve iki tüketici kartını karşılaştırır.

<!--en:03b7cff0-->
:Yaygın biçimde kullanılan dört GPU. Artırma saatinde fp32 biriktirmeli yoğun Tensor Core iş hacmi, TFLOP/s (TF) cinsinden. İki tüketici kartının fp8 ve fp4 girdileri anma değerleridir: fp8, bf16 hızının iki katıdır ve RTX 5090 kartının fp4 girdisi bir ölçümden değil üreticinin manşet değerinden alınmıştır. Bağlantılar tek yönü sayar.

<!--en:e2ddb403-->
| | H100 SXM | B200 | RTX 4090 (bizim kartımız) | RTX 5090 |

<!--en:5048ecd2-->
| bellek $C$ | 80 GB HBM3 | 180 GB HBM3e | 24 GB GDDR6X | 32 GB GDDR7 |

<!--en:cc557107-->
| bellek bant genişliği $\beta$ | 3.35 TB/s | 8 TB/s | 1.0 TB/s | 1.8 TB/s |

<!--en:1551fc5e-->
| bf16 | 989 TF | 2250 TF | 165 TF | 210 TF |

<!--en:943efba4-->
| fp8 | 1979 TF | 4500 TF | 330 TF | 419 TF |

<!--en:a2858d50-->
| fp4 | – | 9000 TF | – | 1676 TF |

<!--en:b34b5278-->
| sırt noktası (bf16) | 295 FLOP/B | 281 FLOP/B | 164 FLOP/B | 117 FLOP/B |

<!--en:a65c09fa-->
| diğer GPU'lara bağlantı | NVLink 4, 450 GB/s | NVLink 5, 900 GB/s | ana bilgisayar üzerinden PCIe 4.0 ×16, $\le 32$ GB/s | ana bilgisayar üzerinden PCIe 5.0 ×16, $\le 64$ GB/s |

<!--en:4d30628a-->
| güç | 700 W | 1000 W | 450 W | 575 W |

<!--en:9c5cd8ef-->
## GPU Dışındaki Veri Yolları

<!--en:f4e34623-->
### Ana Bilgisayar

<!--en:766b1cca-->
GPU aritmetiği yürütürken ana bilgisayar CPU'su hâlâ eğitimi darboğaza sokabilen üç görev gerçekleştirir: çekirdekleri sevk etmek (çağrı başına $h$), veri yükleme ve ön işleme hattını çalıştırmak ve PCIe üzerinden ana bilgisayardan cihaza aktarımları aşamalandırmak.

<!--en:8d1e251e-->
GPU'nun DMA *kopyalama motoru*, veriyi PCIe üzerinden SM hesaplamasıyla eşzamanlı olarak yalnızca sayfa kilitli (*sabitlenmiş*) ana bilgisayar belleğinden aktarabilir. Sıradan *sayfalanabilir* bellekten yapılan aktarımların önce CPU tarafından içerideki sabitlenmiş bir aşamalandırma tamponuna kopyalanması gerekir. 256 MiB büyüklüğünde bir dizi için sayfalanabilir ve sabitlenmiş aktarım hızlarını karşılaştıralım.

<!--en:d65690a3-->
Sabitlenmiş aktarım yaklaşık 23 GB/s hızına ulaşırken (PCIe 4.0 ×16 bağlantısının 32 GB/s kuramsal tavanının yaklaşık dörtte üçü ve GPU belleğinden $40\times$ daha yavaş), sayfalanabilir aktarım ek ana bilgisayar belleği kopyası nedeniyle daha yavaştır. GPU belleğine sığan veri kümeleri cihaz üzerinde kalmalı; ana bilgisayardan akıtılan mini yığınlar ise hesaplamayla örtüştürülmüş sabitlenmiş ana bilgisayar belleği kullanmalıdır.

<!--en:db32fa18-->
`pin_memory=True` ayarlı bir `DataLoader`, mini yığınlarını sabitlenmiş bellekte aşamalandırır.

<!--en:b46f1c32-->
`'pinned_host'` bellek türüyle yerleştirilen diziler sabitlenmiş bellekte yaşar.

<!--en:22a7fd3a-->
### GPU'lar Arasındaki Bağlantılar

<!--en:369927ea-->
Veri merkezi GPU'ları özel NVLink ağları üzerinden haberleşir (H100 üzerinde yön başına 450 GB/s, B200 üzerinde 900 GB/s). Tüketici sınıfı RTX 4090 kartlarında hem NVLink hem de PCIe eşler arası (P2P) erişim yoktur: :numref:`fig_pcie_topology` gösterdiği üzere dört GPU'lu iş istasyonumuzda GPU'lar arasındaki her bayt bir PCIe 4.0 bağlantısından yukarı çıkıp ana bilgisayar DRAM belleğinden geçmek ve bir diğerinden aşağı inmek zorundadır; bu da GPU'dan GPU'ya aktarımları yaklaşık 23 GB/s sabitlenmiş kopya hızıyla sınırlar (NVLink 5 hızından $40\times$ daha yavaş).

<!--en:6391251c-->
![`nvidia-smi topo` çıktısına göre makinemiz: iki PCIe ana bilgisayar köprüsünün arkasında çiftler halinde dört RTX 4090; ne eşler arası erişim ne de NVLink vardır. Vurgulanan yol her baytın bir GPU'dan diğerine izlediği rotadır.](../img/mdl-perf-pcie-topology.svg)

<!--en:878b1873-->
1B parametreli GPT modelimiz için ($S = 4$ GB fp32 gradyanı), gradyanları 23 GB/s hızda bir kez taşımak NVLink 5 üzerindeki < 5 ms karşısında iş istasyonumuzda en az 0.17 s sürer; bu da tepe bf16 iş hacminde 8192 belirteçlik bir adımın 0.3 s hesaplama süresinin yarısından fazladır.

<!--en:9c20bb79-->
## Çatı Çizgisi Üzerinde İş Yükleri

<!--en:9eaa867a-->
Dil modeli çıkarımı iki rejime yayılır (:numref:`subsec_kv-cache-prefill-decode`). *Ön doldurma* $n$ belirteçlik bir istemi paralel işleyerek $I \approx n$ yoğunluğuna (katman genişliğine kadar) ulaşır ve hesaplama çatısında çalışır. *Kod çözme* adım başına bir belirteç üreterek $2N$ baytlık bf16 ağırlıklarının tamamını artı KV önbelleğini okur ve $I \approx 1$ FLOP/bayt yoğunluğunda kalır.

<!--en:cda2d309-->
### Tek Akışlı ve Yığınlı Kod Çözme

<!--en:a6d22476-->
Tek akışlı kod çözme bant genişliği sınırlı olduğundan belirteç hızı şu üst sınırla kısıtlanır:

<!--en:c819778b-->
Bir modelin ağırlıkları kartın $C$ bellek kapasitesini doldurduğunda en yüksek tek akışlı kod çözme hızı, $C/\beta$ *bellek süpürme süresinin*, yani GPU DRAM belleğindeki her baytı bir kez okumak için gereken sürenin tersidir. :numref:`tab_gpu_specs` içindeki dört GPU genelinde kapasite ve bant genişliği $7\text{--}8\times$ değişse de $C/\beta$ oranı **20 ms** yakınında kalır (H100 ve RTX 4090 üzerinde 24 ms, B200 üzerinde 22.5 ms, RTX 5090 üzerinde 18 ms). Bu nedenle GPU belleğini dolduran herhangi bir yoğun model, ister tüketici kartında ister amiral gemisi bir veri merkezi GPU'sunda olsun tek bir akışı saniyede yaklaşık 40–55 belirteç hızında çözer. Bu sınır her belirtecin her ağırlığı okuduğunu varsayar. Bir uzmanlar karışımı modeli (:numref:`sec_moe`) ise bir belirteç için yalnızca yönlendiricisinin seçtiği uzmanları okur; dolayısıyla $C/\beta$ oranının işaret ettiğinden daha hızlı kod çözer.

<!--en:7695a731-->
Eşzamanlı $B$ diziyi yığınlamak ağırlık okumalarını $B$ belirteç üzerine amorti ederek $B$ sırt noktasına ulaşana dek ağırlık yoğunluğunu $I \approx B$ FLOP/bayt düzeyine yükseltir (:numref:`subsec_perf-roofline-test` içinde ölçüldüğü gibi); ancak her dizi kendi KV önbelleğini okumayı sürdürür (:numref:`subsec_kv-cache-batching`).

<!--en:0d18d98a-->
### Pratik Kurallar

<!--en:6ddc5a12-->
:numref:`tab_rules_of_thumb`, bu bölümün geri kalanı boyunca kullanılan temel donanım sabitlerini özetler.

<!--en:a97066dd-->
:Pratik kurallar: :numref:`tab_gpu_specs` içindeki yaygın GPU'lar boyunca karakteristik büyüklükler (en yeni veri merkezi yongaları üst uçları aşar), makinemizdeki değerleri (eşler arası erişimi olmayan dört RTX 4090) ve her birinin neden önemli olduğu.

<!--en:4c142f60-->
| büyüklük | tipik mertebe | makinemiz | neden önemlidir |

<!--en:4194e0ec-->
| çağrı başına ana bilgisayar süresi, $h$ | 10 µs ila 0.1 ms | 13–100 µs (:numref:`sec_perf_model`) | küçük işlemler GPU'yu meşgul tutamaz |

<!--en:b7ce8508-->
| tepe bf16 hızı, $P$ | 0.17–2.3 PFLOP/s | 165 TFLOP/s | büyük matris çarpımlarının hız sınırı |

<!--en:6548fdf7-->
| GPU bellek bant genişliği, $\beta$ | 1–8 TB/s | ~0.9 TB/s (1.0 anma) | eleman bazlı işlemlerin ve kod çözmenin hız sınırı |

<!--en:9b4c845f-->
| sırt noktası, $P/\beta$ | 120–300 FLOP/bayt | 164 FLOP/bayt | altında süreyi bellek bant genişliği belirler |

<!--en:6f1cf57e-->
| süpürme süresi, $C/\beta$ | ~20 ms | 24 ms | sığan en büyük yoğun model 1 akışı ~40–55 bel./s çözer |

<!--en:e5f16b92-->
| ana bilgisayardan cihaza, sabitlenmiş | 32–64 GB/s (PCIe 4/5) | ~23 GB/s | eğitim verisini cihazda veya sabitlenmiş bellekte tutun |

<!--en:98d11524-->
| GPU'dan GPU'ya | 450–900 GB/s (NVLink) | ana bilgisayar üzerinden $\le 23$ GB/s (:numref:`sec_multi_gpu`) | her gradyan alışverişinin süresini belirler |

<!--en:f1c3dc0f-->
| parametre başına bayt (Adam) | 16 (fp32), 18 (karma biçim) | 16–18 | hangi model boyutunun sığacağını belirler (:numref:`sec_memory_precision`) |

<!--en:a653e3ca-->
| belirteç başına bayt, kod çözme | $2N$ + KV önbelleği (bf16) | | bel./s $\lesssim \beta / \textrm{bytes per token}$ |

<!--en:30ac03ff-->
## Özet

<!--en:b1f04222-->
Bant genişliği, hat sayısı çarpı hat başına hızdır. Hatlar bir yongadan çevresi boyunca çıkarken aritmetik birimleri yonganın alanını doldurduğu ve yonga dışı veri hareketi aritmetikten yüzlerce kat daha fazla enerji harcadığı için $P/\beta$ sırt noktası yüzlerce FLOP/bayt düzeyindedir ve donanım kuşakları boyunca yükselmiştir. Bellek açık DRAM satırlarından 32 baytlık sektörler aktarır; dolayısıyla ince taneli rastgele okumalar $\beta$ hızının yalnızca bir kesrine ulaşır ve $\beta$ değerini doyurmak demetler genelinde uçuşta $\beta \times \textrm{latency}$ bayt gerektirir. Daha dar sayı biçimleri bellek trafiğini yarıya indirir ve çoğunlukla $P$ değerini iki katına çıkarır. Son olarak tek akışlı kod çözme $\beta / (2N + \textrm{KV bytes})$ ile sınırlanır ve $C/\beta$ bellek süpürme süresi modern GPU'lar boyunca yaklaşık 20 ms olduğundan herhangi bir karta sığan en büyük yoğun model tek bir akışı saniyede yaklaşık 40–55 belirteç hızında çözer.

<!--en:2294243a-->
## Alıştırmalar

<!--en:2c201d4b-->
1. [code] **Ölçülen gecikme ve bant genişliği.** ● $n_{1/2} = \alpha\beta$ ile $t(n) = \alpha + n/\beta$ blok aktarım modeli (:numref:`subsec_hw-bytes`) tek bir eşzamanlı çağrıyı betimler.
    1. :numref:`sec_perf_model` içindeki ölçümlerinizden $\alpha = h$ ve $\beta$ değerlerini alarak :numref:`subsec_perf-regimes` içindeki `x * 1.5` eleman bazlı çarpımı için $n_{1/2}$ değerini öngörün.
    1. 1 MB ile 2 GB arasındaki tensör boyutları için `x * 1.5` süresini ölçün, ulaşılan bant genişliğini log–log eksenlerde boyuta karşı çizin ve rejim geçişlerini :numref:`fig_latency_ladder` ile :numref:`fig_memory_hierarchy` içindeki yonga üstü L2 önbellek kapasitesiyle ilişkilendirin.
    1. 4 KB ile 256 MB arasındaki aktarımlar için :numref:`subsec_hw-cpu` içindeki ana bilgisayardan cihaza ölçümünü tekrarlayın; $\alpha$ ve asimptotik bant genişliği değerlerini oturtun.

<!--en:a983328c-->
2. **Hatlar ve hızlar.** :numref:`subsec_hw-bytes` bant genişliğini hat sayısı çarpı hat başına hız olarak yazar.
    1. Bir DDR5-6400 DIMM modülünün her biri 6.4 Gb/s hızında 64 veri hattı vardır. Bir HBM3e yığınının 1024 veri hattı vardır ve bir B200 sekiz yığın taşır. Tek bir DIMM modülünün bant genişliğini, 0.5 TB/s bir CPU soketi için gereken DIMM sayısını ve :numref:`tab_gpu_specs` içindeki B200'ün 8 TB/s değerinin ima ettiği hat başına veri hızını hesaplayın. CPU soketi ile B200 arasındaki farkı hangi etken açıklar?
    1. Bir B200 üzerindeki iki yonganın her biri sekiz HBM yığınının dördünün yanında oturur. Her yongadaki SM birimleri belleğin her iki yarısını toplam 8 TB/s hızda eşit sıklıkta okursa paket üstü köprünün her yönde ne kadar bant genişliği taşıması gerekir?

<!--en:5079d506-->
3. **Aç kalan girdi hattı.** Bir eğitim işinin GPU hesaplamasının saniyede 2 GB çözülmüş görüntü işleyebildiğini varsayalım. Her CPU işçisi iki ardışık aşama çalıştırır: sıkıştırılmış JPEG dosyalarını NVMe üzerinden 1 GB/s (sıkıştırılmış) hızda okumak ve tek bir CPU çekirdeğinde 0.3 GB/s (çözülmüş çıktı, $8\times$ boyut genişlemesi) hızda kodlarını çözmek. Ardından eğitim döngüsü hesaplamadan önce çözülmüş her yığını sayfalanabilir ana bilgisayar belleğinden GPU'ya 12 GB/s hızda eşzamanlı olarak kopyalar.
    1. Bir işçi yığınları hangi hızda (çözülmüş bayt/s cinsinden) teslim eder ve hangi aşama sınırlayıcıdır?
    1. GPU'yu beslemeye devam etmek için kaç paralel işçi süreci gerekir?
    1. Eşzamanlı sayfalanabilir kopya her adımı hangi kesir oranında uzatır ve 24 GB/s hızında eşzamansız sabitlenmiş bellek kopyalarına geçmek bunu nasıl değiştirir?

<!--en:22ca7d18-->
4. **Bir bağlantının sırt noktası.** $P/\beta$ sırt noktası, bir bayt yolu geçerken cihazın yürütebileceği FLOP sayısını ölçerek $\beta$ bant genişlikli her veri yoluna uygulanır.
    1. Bir RTX 4090 için kendi DRAM belleğine ve 23 GB/s ana bilgisayar aşamalı GPU'dan GPU'ya yoluna karşı, bir B200 içinse kendi HBM belleğine ve NVLink 5 bağlantısının tek yönüne (900 GB/s) karşı bf16 içinde $P/\beta$ oranını hesaplayın.
    1. Veri paralel eğitimde (:numref:`sec_multi_gpu`), her GPU $N$ parametreli bir modeli tutar, adım başına belirteç başına yaklaşık $6N$ FLOP ile $T$ belirteç işler ve GPU başına yaklaşık $4N$ bayt gönderen bir tüm-indirgemeyle bf16 gradyanlarını toplar. Örtüşme olmadan iletişimin hesaplamadan uzun sürmemesinin ancak ve ancak $T$ değerinin $N$ sayısından bağımsız olarak bağlantının sırt noktasıyla orantılı bir eşiği aşmasıyla sağlandığını gösterin.
    1. Bu belirteç eşiğini NVLink 5, 23 GB/s sabitlenmiş kopya hızı ve iş istasyonumuzda varsayılan ana bilgisayar aşamalı NCCL'nin ulaştığı 2.4 GB/s hızı (:numref:`sec_multi_gpu_concise`) için hesaplayın.

<!--en:de47107f-->
5. **Başlatma sınırlı kod çözme.** Anında tek akışlı kod çözmede GPU bloğun ağırlıklarını okurken CPU her bloğun her çekirdeğini başlatır. $d$ genişliğindeki $L$ bloğun her birinin $12d^2$ adet bf16 ağırlığı tuttuğunu ve çekirdek başına $h = 8$ µs ana bilgisayar süresiyle belirteç başına $K = 12$ çekirdek başlattığını varsayalım.
    1. Ana bilgisayar başlatma süresinin mi yoksa ağırlık okuma süresinin mi sınırlayıcı olduğunun $L$ derinliğinden bağımsız olduğunu gösterin ve RTX 4090 ile B200 üzerindeki $d^*$ kesişim genişliğini bulun.
    1. RTX 4090 üzerinde GPT-2 Small ($d = 768$, $L = 12$) için her iki sınırı da hesaplayın. Hangi sınır bağlayıcıdır?
    1. $d^*$ değerinin RTX 4090'dan B200'e kayması, daha hızlı GPU'larda CUDA çizgesi yakalama ve yeniden oynatmanın (:numref:`sec_compilation`) önemi açısından ne ifade eder?

<!--en:da2d37bc-->
6. [code] **Blok karıştırmalı toplama.** ● :numref:`subsec_hw-bytes` içindeki toplama kıyaslamasını tekrarlayın, ancak tekil elemanlar yerine $k \in \{1, 2, 4, \ldots, 1024\}$ için $k$ elemanlık bitişik blokların permütasyonunu alın. Ulaşılan bant genişliğini bayt cinsinden blok boyutuna karşı çizin ve kesişim boyutunu 32 baytlık sektör boyutu ile bir DRAM satırının kilobayt ölçeğiyle karşılaştırın.

<!--en:eed363c8-->
7. **Gecikme gizleme.** ● Bellek gecikmesi gizlemeye Little yasasını (:numref:`subsec_hw-gpu`) uygulayın:
    1. 250 ns gecikmede B200 kartının 8 TB/s HBM belleğini doyurmak için uçuşta gereken bayt sayısını hesaplayın ve RTX 4090 kartının 250 KB değeriyle karşılaştırın. Neredeyse sabit DRAM gecikmesinde bant genişliğinin kuşaklar arası yaklaşık $2\times$ büyümesi çekirdeklerin sunması gereken paralellik açısından ne ifade eder?
    1. İşaretçi takibinde her yüklemenin adresi bir önceki yüklemeye bağlıdır ve zincir başına uçuşta yalnızca tek bir isteğe izin verir. 90 ns DDR5 gecikmesine ve 64 baytlık önbellek satırlarına sahip bir CPU üzerinde tek bir zincirin bant genişliğini ve 0.5 TB/s bir soketi doyurmak için gereken bağımsız zincir sayısını hesaplayın.

<!--en:8886704a-->
[Tartışmalar](https://d2l.discourse.group/t/36788)

<!--en:4eea747b-->
Donanım anatomisi: CPU'lar, GPU'lar, Tensor Core birimleri ve bellek hiyerarşisi<br>**bellek hiyerarşisi · hat sayısı ve kıyı şeridi · sektör erişimi · SM'ler ve Tensor Core birimleri · PCIe ve NVLink · kod çözme süpürme süresi**

<!--en:9faf768d-->
::: {.slide title="165 TFLOP/s Bir GPU Neden Saniyede Yalnızca 450 Belirteç Çözer?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:e9ec4f16-->
- **Aritmetik süresi ($12\,\mu\text{s}$):** 1B bir GPT üzerinde belirteç başına $2N = 2 \times 10^9\text{ FLOPs}$ yürütmek $165\text{ TFLOP/s}$ hızda $12\,\mu\text{s}$ sürer.

<!--en:8349ac13-->
- **Bellek aktarım süresi ($2.2\text{ ms}$):** $2\text{ GB}$ boyutundaki tüm `bf16` ağırlıklarını GDDR6X bellekten $0.9\text{ TB/s}$ hızda akıtmak $2.2\text{ ms}$, yani neredeyse **$200\times$ daha uzun** sürer.

<!--en:646fa542-->
- **İş hacmi tavanı ($\sim 450\text{ tok/s}$):** Tek akışlı kod çözme Tensor Core birimlerini sürenin $99\%$ kadarı üzerinde boşta bırakır.

<!--en:ceff8f2d-->
::: {.slide title="Bellek Hiyerarşisi: Bant Genişliği İçin Kapasite Ödünleşimi"}

<!--en:9a868bb7-->
[Bellek Hiyerarşisi]{.kicker}

<!--en:ac361101-->
- **Yonga üstü yazmaçlar ve SRAM ($L_1$/paylaşılan, $L_2$):** ALU birimlerinden birkaç milimetre uzakta $\sim 0.1\text{ GB}$ tutar ve onlarca $\text{TB/s}$ sunar.

<!--en:7c70234a-->
- **Yonga dışı GPU DRAM (GDDR6X / HBM3e) ve ötesi:** Kapasite büyüklük mertebeleri boyunca büyürken ($24\text{--}180\text{ GB}$ DRAM $\to$ yüzlerce $\text{GB}$ ana bilgisayar RAM'i $\to$ $\text{TB}$ NVMe), bant genişliği her sınırda büyüklük mertebeleri boyunca düşer.

<!--en:8acc2b43-->
::: {.slide title="Bant Genişliği Hat Sayısı Çarpı Hat Başına Bit Hızına Eşittir"}

<!--en:4b6b3fdf-->
[Fiziksel Bant Genişliği]{.kicker}

<!--en:2597bfe4-->
- **Hat yasası:** $\text{BW} = N_{\text{wires}} \times r_{\text{wire}}$ (veri hattı sayısı çarpı hat başına bit hızı).

<!--en:64fb383f-->
- **RTX 4090 GDDR6X ve PCIe 4.0 $\times 16$:** Bellek $384\text{ wires} \times 21\text{ Gb/s} \approx 1.0\text{ TB/s}$ kullanır; PCIe yön başına $16\text{ lanes} \times 16\text{ Gb/s} = 32\text{ GB/s}$ kullanır; hat başına hız benzerdir ama **hat sayısı $24\times$ daha azdır**.

<!--en:7b5ca0d2-->
- **Mesafe hat sayısını belirler:** Silisyum yongadan uzaklaşan her adım (HBM ara katmanı $\to$ PCB izleri $\to$ PCIe yuvası/kablolar) hat yoğunluğunu ve bant genişliğini yaklaşık $10\times$ azaltır.

<!--en:1db0205f-->
::: {.slide title="Gecikme Merdiveni: Yazmaç Çevrimlerinden Python'a"}

<!--en:e0e9d590-->
[Erişim Gecikmesi]{.kicker}

<!--en:669a3c23-->
- **Bant genişliği ve gecikme:** Bant genişliği kararlı durum akışını belirler; $\alpha$ gecikmesi ilk bayt ulaşana kadar geçen bekleme süresidir.

<!--en:e33038c7-->
- **Yonga üstü ve yonga dışı:** Yazmaç/SRAM okumaları nanosaniyeler ($10\text{--}30\text{ ns}$), yonga dışı GPU DRAM ise $\sim 250\text{ ns}$ alır.

<!--en:211bd83a-->
- **Python sevki ($10\text{--}100\,\mu\text{s}$):** Python'dan tek bir anında işlem başlatmak bir DRAM okumasından $40\text{--}400\times$ daha uzun sürer; bu süre RTX 4090 kartının $10\text{ MB}$ veri akıtmasına yeter.

<!--en:1236efd3-->
::: {.slide title="Ardışık Akış ve Rastgele 32 Baytlık Sektör Okumaları"}

<!--en:861ebe13-->
[Erişim Örüntüleri]{.kicker}

<!--en:5fbe5e09-->
GPU DRAM anma $\beta$ bant genişliğine yalnızca ardışık, birleştirilmiş adreslerde ulaşır. Aşağıda birim permütasyon ile rastgele permütasyon kullanarak $1\text{ GiB}$ boyutunda bir `float32` `x[idx]` dizisini topluyoruz:

<!--en:12e94181-->
**Rastgele toplamalar neden $8\text{--}10\times$ hız kaybeder:** Bellek işlemleri **32 baytlık sektörler** getirir (rastgele her 4 baytlık okumada $32\text{ B}$ verinin $28$ baytı boşa gider) ve rastgele adresler açık **kilobayt ölçekli DRAM satırlarını** ile adres çeviri önbelleklerini sürekli ıskalar.

<!--en:3253bb5b-->
::: {.slide title="Blok Aktarımları ve Yarı Bant Genişliği Boyutu n_1/2"}

<!--en:a9e4506f-->
[Hockney Aktarım Modeli]{.kicker}

<!--en:4d6b3c77-->
- **Yarı başarım boyutu ($n_{1/2} = \alpha\beta$):** $n/\beta$ aktarım süresinin $\alpha$ başlangıç gecikmesine eşit olduğu ve $\frac{1}{2}\beta$ hızına ulaşan yük boyutudur.

<!--en:4d490071-->
- **NVMe disk karıştırması ($\alpha \approx 70\,\mu\text{s}$, $\beta = 14\text{ GB/s}$):** $n_{1/2} \approx \mathbf{1\text{ MB}}$; rastgele $4\text{ KB}$ okumalar sürücü bant genişliğinin $>99\%$ kadarını boşa harcar, bu nedenle veri kümeleri megabaytlık parçalar halinde saklanmalıdır.

<!--en:2ca8ab27-->
::: {.slide title="Kıyı Şeridi Darboğazı: Hesaplama Alandır, G/Ç Kenardır"}

<!--en:88086dce-->
[Silisyum Geometrisi]{.kicker}

<!--en:b226c581-->
- **Alan ve çevre ölçeklemesi:** Mantık transistörleri yonganın içini doldururken ($O(L^2)$), yonga dışı G/Ç yastıkları yonga çevresi veya *kıyı şeridi* boyunca dizilir ($O(L)$).

<!--en:92b35be2-->
- **Silisyum ara katman üzerinde HBM:** DRAM yongalarını binlerce mikron ölçekli ara katman hattı üzerinden GPU'nun yanında dikey olarak istiflemek B200'e $8\text{ TB/s}$ verir (CPU DDR5 kanallarındaki $\sim 0.5\text{ TB/s}$ karşısında).

<!--en:627a28cc-->
- **Çok yongalı paketler:** İki retikül sınırlı yongayı (her biri $\sim 858\text{ mm}^2$) birleştirmek sekiz HBM yığınını sığdırmak üzere kıyı şeridini iki katına çıkarır.

<!--en:50e9371a-->
::: {.slide title="Kuşaklar Arası Ölçekleme: Hesaplama Bant Genişliğini Aşar"}

<!--en:da7e4482-->
[Donanım Eğilimleri]{.kicker}

<!--en:afe26494-->
- **Orantısız ölçekleme (2017–2024):** V100 $\to$ A100 $\to$ H100 $\to$ B200 boyunca 16 bit Tensor Core tepe hızı $P$ $18\times$ büyürken HBM bant genişliği $\beta$ $8.9\times$ büyüdü.

<!--en:770f9622-->
- **İkiye katlanan sırt noktası ($I^* = P/\beta$):** Hesaplamayı doyurmak için gereken eşik yoğunluk $139\text{ FLOP/B}$ (V100) değerinden $281\text{--}295\text{ FLOP/B}$ (B200/H100) değerine yükseldi.

<!--en:7ade6fe2-->
- **Sistem sonucu:** V100 üzerinde hesaplama sınırlı olan $I = 200\text{ FLOP/B}$ yoğunluklu bir işlem H100 ve B200 üzerinde **bant genişliği sınırlıdır**.

<!--en:575c0de0-->
::: {.slide title="Bayt Taşımanın ve Aritmetiğin Enerji Maliyeti"}

<!--en:b01d7338-->
[Güç ve Enerji]{.kicker}

<!--en:1149fd5a-->
- **Yonga dışı bellek güce egemendir:** $45\text{ nm}$ CMOS sürecinde (Horowitz, 2014) bir `fp32` çarpımı $3.7\text{ pJ}$ harcarken yonga dışı DRAM'den $64\text{ bits}$ okumak $1.3\text{--}2.6\text{ nJ}$, yani yaklaşık **500 `fp32` çarpımı** kadar enerji harcar.

<!--en:12144c91-->
- **Yonga üstü SRAM $20\text{--}100\times$ daha ucuzdur** ($10\text{--}100\text{ pJ}$).

<!--en:344e9dd4-->
- **Güç bant genişliğini sınırlar:** Bellek trafiğinden tasarruf sağlayan her teknik (operatör kaynaştırma, daha dar biçimler, yonga üstü karolama) milisaniye kazandırdığı fiziksel nedenin bire bir aynısıyla watt tasarrufu da sağlar.

<!--en:b2e6fbc2-->
::: {.slide title="Akış Çoklu İşlemcileri ve Gecikme Gizleme"}

<!--en:58dec86e-->
[GPU Yürütme Modeli]{.kicker}

<!--en:afaf00b8-->
- **Sıfır ek yüklü demet değiştirme:** $128$ SM biriminin her biri iş parçacıklarını 32 iş parçacıklı **demetler** halinde yürütür ve biri $250\text{ ns}$ DRAM yüklemesinde duraksadığında her çevrimde yerleşik demetleri değiştirir.

<!--en:36818245-->
- **Little yasası doluluk tabanı:** $1.0\text{ TB/s}$ hızı sürdürmek uçuşta $\ge 250\text{ KB}$ veri gerektirir (SM başına 4 baytlık yüklemeler çıkaran $\sim 16$ etkin demet); çok küçük ızgaralar DRAM gecikmesini gizleyemez.

<!--en:6096c028-->
::: {.slide title="SM Sayısı, Saat Hızı ve Tensor Core Birimlerinden Tepe FLOP/s Türetme"}

<!--en:f9421e0b-->
[Tensor Core Birimleri]{.kicker}

<!--en:2697ce8b-->
- **Sistolik karo çarpıcıları:** Tensor Core birimleri `fp32` biriktirmeli tek bir buyrukta buyruk getirme ve yazmaç erişimini matris karoları boyunca amorti eder.

<!--en:3b6e2834-->
- **Hassasiyete göre iş hacmi ölçeklemesi:** `tf32` $82.6\text{ TFLOP/s}$ ($1\times$) hızına ulaşır, `bf16`/`fp16` ikiye katlanarak $165.2\text{ TFLOP/s}$ ($2\times$) olur ve `fp8` dörde katlanarak $330.4\text{ TFLOP/s}$ ($4\times$) değerine çıkar.

<!--en:cd2f677f-->
::: {.slide title="Kayan Nokta Biçimleri: Üs Aralığı ve Hassasiyet"}

<!--en:024af3ca-->
[Sayı Biçimleri]{.kicker}

<!--en:c8e7c385-->
- **Eğitimde `bfloat16` neden `float16` biçiminin yerini aldı:** `fp32`, `tf32` ve `bf16` biçimlerinin tümü **8 bitlik üs** paylaşır (dinamik aralık $\sim 10^{\pm 38}$); bu nedenle `bf16` kayıp ölçekleme gerektirmez.

<!--en:48dc42ec-->
- **İki yönlü çatı çizgisi yararı:** Bit genişliğinde bir basamak aşağı inmek (DRAM'de 32 bit `fp32` olarak saklanan `tf32` hariç) hem **taşınan bellek baytlarını yarıya indirir** hem de **Tensor Core $P$ tepe hızını iki katına çıkarır**. 8 bit altı biçimler (`fp8`, `fp4`) tensör başına veya blok başına (16–32 eleman) mikro ölçekleme gerektirir.

<!--en:37ffb105-->
::: {.slide title="Veri Merkezi ve Tüketici GPU Özellikleri"}

<!--en:4c4e1fe3-->
[Hızlandırıcı Karşılaştırması]{.kicker}

<!--en:233e6669-->
İki amiral gemisi veri merkezi GPU'sunu iki tüketici kartıyla karşılaştırmak tüketici kartlarının kapasite, bant genişliği ve çoklu GPU ara bağlantılarından nerede ödün verdiğini vurgular:

<!--en:6fbf18ae-->
| Özellik | H100 SXM | B200 | RTX 4090 | RTX 5090 |

<!--en:698f600d-->
| **Bellek kapasitesi ($C$)** | $80\text{ GB HBM3}$ | $180\text{ GB HBM3e}$ | $24\text{ GB GDDR6X}$ | $32\text{ GB GDDR7}$ |

<!--en:95c2cfb4-->
| **Bellek bant genişliği ($\beta$)** | $3.35\text{ TB/s}$ | $8.0\text{ TB/s}$ | $1.01\text{ TB/s}$ | $1.79\text{ TB/s}$ |

<!--en:ae6ba066-->
| **`bfloat16` Tensor Core ($P$)** | $989\text{ TFLOP/s}$ | $2{,}250\text{ TFLOP/s}$ | $165.2\text{ TFLOP/s}$ | $209.5\text{ TFLOP/s}$ |

<!--en:b06ec2af-->
| **`fp8` / `fp4` Tensor Core** | $1{,}979$ / – | $4{,}500$ / $9{,}000$ | $330.4$ / – | $419$ / $1{,}676$ |

<!--en:3e9fbb60-->
| **Sırt noktası ($I^*$, `bf16`)** | $295\text{ FLOP/B}$ | $281\text{ FLOP/B}$ | $164\text{ FLOP/B}$ | $117\text{ FLOP/B}$ |

<!--en:47d2578c-->
| **GPU'lar arası bağlantı (1 yönlü)** | NVLink 4 ($450\text{ GB/s}$) | NVLink 5 ($900\text{ GB/s}$) | PCIe 4.0 ($\le 32\text{ GB/s}$) | PCIe 5.0 ($\le 64\text{ GB/s}$) |

<!--en:4b9de433-->
::: {.slide title="Ana Bilgisayardan Cihaza Aktarımlar: Sayfalanabilir ve Sabitlenmiş Bellek"}

<!--en:59dc1eb4-->
[Ana Bilgisayar Veri Yolları]{.kicker}

<!--en:7fe7216f-->
GPU'nun DMA kopyalama motorları mini yığınları PCIe üzerinden SM yürütmesiyle eşzamanlı olarak yalnızca kaynak tampon sayfa kilitli (**sabitlenmiş**) ana bilgisayar RAM belleğinde durduğunda akıtabilir:

<!--en:98d38aee-->
- **Sayfalanabilir bellek neden daha yavaştır:** İşletim sistemi sayfalanabilir sayfaları her an takas alanına taşıyabilir; bu durum sürücüyü DMA başlamadan önce sayfalanabilir dizileri CPU üzerinde özel bir sabitlenmiş aşamalandırma tamponuna kopyalamaya zorlar.

<!--en:fdbf2ad1-->
- **Sistem kuralı:** Küçük veri kümelerini GPU DRAM içinde yerleşik tutun; akıtılan veri kümelerinde ana bilgisayar yığınlarını sabitlenmiş bellekte ayırın (`pin_memory=True` /
  `'pinned_host'`) ve eşzamansız kopyalayın (`non_blocking=True`).

<!--en:017b8b3c-->
::: {.slide title="GPU'lar Arası Bağlantılar: NVLink Ağları ve Ana Bilgisayar Aşamalı PCIe"}

<!--en:6827c9e1-->
[Çoklu GPU Topolojisi]{.kicker}

<!--en:f0aa8e1a-->
- **NVLink veya PCIe eşler arası (P2P) erişim yok:** `nvidia-smi topo` çıktısının gösterdiği gibi iş istasyonumuzda GPU'lar arasında alınıp verilen her bayt bir PCIe 4.0 $\times 16$ bağlantısından yukarı çıkar, ana bilgisayar DRAM belleğinden geçer ve bir diğerinden aşağı iner ($\le 23\text{ GB/s}$, NVLink 5 bağlantısının $900\text{ GB/s}$ hızından neredeyse **$40\times$ daha yavaş**).

<!--en:6c670de2-->
- **1B GPT modelimize etkisi ($4\text{ GB}$ `fp32` gradyanı):** Tek bir gradyan aktarımı NVLink 5 üzerindeki $< 5\text{ ms}$ karşısında ana bilgisayar aşamalı PCIe üzerinden $\ge 0.17\text{ s}$ sürer.

<!--en:c434f3fb-->
::: {.slide title="Çatı Çizgisinde LLM Çıkarımı: Ön Doldurma ve Kod Çözme"}

<!--en:2881e5bb-->
[İş Yükü Çözümlemesi]{.kicker}

<!--en:4cb24938-->
Otoregresif dil modeli sunumu, `bfloat16` içinde saklanan $N$ parametreli ($2N$ bayt) bir model için iki ayrı çatı çizgisi rejimine ayrılır:

<!--en:b668aa7a-->
- **Tek akışlı kod çözme sınırı:** Tek bir belirteç üretmek $I \approx 1 \ll I^*$ yoğunluğunda $2N$ ağırlık baytının tamamını artı KV önbelleğini okuduğu için belirteç üretim hızını doğrudan $\beta$ bellek bant genişliği belirler:
  $$\textrm{tokens/s} \;\lesssim\; \frac{\beta}{\textrm{bytes moved per token}} \;=\; \frac{\beta}{2N + \textrm{KV bytes}}$$

<!--en:445aee07-->
- **RTX 4090 üzerinde 1B GPT ($\beta \approx 0.9\text{ TB/s}$, $2N = 2\text{ GB}$):** Kısa bağlam uzunluklarında $\textrm{tokens/s} \lesssim \frac{900\text{ GB/s}}{2\text{ GB}} \approx \mathbf{450\text{ tokens/s}}$ olur.

<!--en:21c5f513-->
::: {.slide title="20 ms Bellek Süpürme Süresi ve Yığınlı Kod Çözme"}

<!--en:ffecd950-->
[Kapasite ve Süpürme Süresi]{.kicker}

<!--en:353a2c75-->
- **Evrensel $\sim 20\text{ ms}$ süpürme değişmezi ($C/\beta$):** Tam dolu bir GPU DRAM belleğini bir kez okumak RTX 4090, RTX 5090, H100 ve B200 genelinde benzer biçimde $18\text{--}24\text{ ms}$ sürer.

<!--en:ce62d29d-->
- **Tam kart 1 akış tavanı:** Ağırlıkları kartını dolduran her model tek bir diziyi $\beta/C \approx \mathbf{42\text{--}56\text{ tokens/s}}$ hızında çözer.

<!--en:04c98d60-->
- **Yığınlı kod çözme ($B$ akış):** Her ağırlık okumasını $B$ belirteç arasında paylaşarak ($I \approx B$) toplam iş hacmini $B \approx I^*$ olana dek doğrusal olarak çarpar.

<!--en:9809da66-->
::: {.slide title="Kavram Kontrolü: Donanım Bant Genişliği, Biçimler ve Kod Çözme"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:394a8301-->
RTX 4090 üzerinde ($\beta_{\textrm{achieved}} \approx 0.9\text{ TB/s}$, `bf16` tepe hızı $P = 165\text{ TFLOP/s}$, `fp8` tepe hızı $330\text{ TFLOP/s}$, sırt noktası $I^* = 164\text{ FLOP/byte}$) aşağıdaki donanım tahminlerini hesaplayın:

<!--en:d82f2004-->
1. (a) $I = 0.25\text{ FLOP/B}$ yoğunluklu eleman bazlı bir çekirdek ve (b) $I = 1{,}000\text{ FLOP/B}$ yoğunluklu büyük bir matris çarpımı için `bfloat16` biçiminden `fp8` biçimine geçiyoruz. Her biri ne kadar hızlanır ve neden ikisi de $4\times$ hızlanmaz?

<!--en:d62d1ae2-->
2. `bfloat16` biçiminde 8B parametreli bir model ($16\text{ GB}$ ağırlık, KV önbelleği ihmal ediliyor) RTX 4090 üzerinde çalışıyor. **1 akış** ($B = 1$) için ve **eşzamanlı 64 akış** ($B = 64$) genelinde en yüksek belirteç iş hacmi nedir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:034b037c-->
1. **(a) $2\times$ daha hızlı** (bant genişliği sınırlı: taşınan baytları yarıya indirir); **(b) $2\times$ daha hızlı** (hesaplama sınırlı: Tensor Core $P$ tepe hızını $165 \to 330\text{ TFLOP/s}$ düzeyine iki katına çıkarır). Her seferinde yalnızca tek bir çatı sınırlayıcı olduğundan ikisi de $4\times$ kazanmaz.

<!--en:811a5b39-->
2. **1 akış ($B = 1$):** $0.9\text{ TB/s}$ hızda $16\text{ GB}$ akıtmak $17.8\text{ ms/step}$ sürer $\to$ **$\approx 56\text{ tokens/s}$**. **Yığın $B = 64$:** Hâlâ bant genişliği sınırlıdır ($I \approx 64 < 164$); dolayısıyla her adım yine $\sim 17.8\text{ ms}$ sürer $\to$ toplam **$64 \times 56 \approx 3{,}600\text{ tokens/s}$**.

<!--en:a5e27904-->
::: {.slide title="Özet: Donanım Yasaları ve Karakteristik Büyüklükler"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:d1a2ffc6-->
| Donanım ilkesi / metrik | Kural / formül | RTX 4090 / iş istasyonu | Pratik sistem sonucu |

<!--en:e4f0c827-->
| **Hat bant genişliği yasası** | $\beta = \textrm{wires} \times \textrm{rate/wire}$ | $1.0\text{ TB/s}$ DRAM ve $23\text{ GB/s}$ PCIe | Yonga dışına her sıçrama hat sayısını ve bant genişliğini $\sim 10\text{--}40\times$ azaltır |

<!--en:f3d02f2e-->
| **Kıyı şeridi ve enerji** | Hesaplama $\propto L^2$, G/Ç $\propto L$ | $1\text{ DRAM read} \approx 500\text{ FLOPs}$ | Sırt noktaları ($117\text{--}295\text{ FLOP/B}$) kuşaklar boyunca yükselir |

<!--en:140ff3fb-->
| **Sektör ve satır erişimi** | $t(n) = \alpha + n/\beta$, 32 B sektörler | Rastgele toplama $\sim 10\times$ daha yavaş | Bellek okumalarını birleştirin; disk verisini $\ge 1\text{ MB}$ bloklarda karıştırın |

<!--en:4d57db85-->
| **Little yasası (SM'ler)** | $\textrm{In-flight} = \beta \times \textrm{latency}$ | $\approx 250\text{ KB}$ ($128$ SM) | Çekirdekler $250\text{ ns}$ DRAM gecikmesini gizleyecek kadar demet sunmalıdır |

<!--en:ebf9d672-->
| **Hassasiyet daraltma** | $\textrm{Bytes} \div 2$, Tensor Core $P \times 2$ | `tf32` $83\text{ TF/s} \to$ `bf16` $165\text{ TF/s}$ | Hem bant genişliği sınırlı hem de hesaplama sınırlı çekirdekleri hızlandırır |

<!--en:33127d6d-->
| **Kod çözme ve süpürme süresi** | $\textrm{tok/s} \lesssim \beta / (2N + \textrm{KV})$ | $C/\beta \approx 24\text{ ms}$ (dolu kartta $\sim 42\text{ tok/s}$) | Tek akışlı kod çözme bellek sınırlıdır; yığınlama $I \approx B$ yükseltir |
