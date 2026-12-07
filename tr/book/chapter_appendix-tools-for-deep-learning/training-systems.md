<!--en:c310ce27-->
# Dağıtık Model Eğitimi

<!--en:31fbbddd-->
:numref:`chap_performance` içindeki çoklu GPU alt bölümleri her GPU'ya modelin bir kopyasını vererek tek bir makinenin dört GPU'su üzerinde bir ResNet ve bir GPT eğitti; ardından eğitim durumunu GPU'lar arasında bölmenin tek bir GPU'nun tutamayacağı bir model için nasıl yer açtığını türetti. İnsanların gerçek işler için ince ayar yaptığı modeller çoğu zaman bundan da büyüktür. Adam ile eğitilen 7 milyar parametreli bir dil modeli, daha tek bir aktivasyon saklamadan ağırlıkları, gradyanları ve optimize edici durumu için yaklaşık 112 GB belleğe ihtiyaç duyar. Bu değer bir H100 kartının 80 GB kapasitesinden fazladır ve böyle bir modeli tek bir GPU üzerinde sıfırdan eğitmek yıllar sürer.

<!--en:b56d6631-->
Tek bir eğitim çalıştırmasının durumunu ve işini, aynı sonucu daha kısa sürede hesaplayacak biçimde birden fazla makineye yayılmış çok sayıda hızlandırıcıya nasıl dağıtırız? Her yanıt bir şeyi parçalar: yığını, eğitim durumunu, katmanları veya diziyi. Her parçalama iletişim ekler ve eklenen her işçi çalıştırmanın arızalanabileceği bir nokta daha yaratır. Bu nedenle ölçülmüş tek cihazlı bir taban çizgisinden başlar ve gözlemlenen bir bellek veya iş hacmi sınırını kaldıran en yalın tekniği ekleriz. Teknikleri kaldırdıkları sınıra göre sıralıyor, Kasım 2026 itibarıyla bunları gerçekleştiren kütüphanelere eşliyor ve haftalar süren bir çalıştırmayı ayakta tutan uygulamalarla bölümü tamamlıyoruz.

<!--en:088b5d9f-->
## Paralellik Biçimleri

<!--en:0ff34f78-->
### Ölçekleme Merdiveni

<!--en:d7bd8d9e-->
Aşağıdaki her teknik bir öncekinin bir sınırını kaldırır ve karşılığında iletişim ekler; bu yüzden bunları bir *ölçekleme merdiveninin* basamakları gibi sırayla benimseriz (:numref:`fig_tools_training_ladder`).

<!--en:55fbf3be-->
![Uygulamalı bir ölçekleme merdiveni tek hızlandırıcıdan kopyalamaya, parçalamaya ve birleşik paralelliğe doğru ilerler.](../img/tools-training-ladder.svg)

<!--en:19311187-->
1. **Tek hızlandırıcı** başvuru noktasını kurar: kayıp eğrisi, saniyedeki belirteç veya örnek sayısı, tepe bellek ve güvenebileceğiniz bir kontrol noktası.

<!--en:385fa20b-->
1. **Veri paralelliği (DDP)** modeli her GPU üzerinde kopyalar, her birine yığının farklı bir dilimini verir ve her geri geçişten sonra gradyanların ortalamasını alır. Model, gradyanlar ve optimize edici durumu tek bir cihaza sığdığı sürece doğru seçimdir.

<!--en:e2839387-->
1. ZeRO ailesinin 3. aşaması olan **tam parçalanmış veri paralelliği (FSDP)**; parametreleri, gradyanları ve optimize edici durumunu GPU'lar arasında parçalar ve her katmanı yalnızca kullanıldığı sırada bir araya toplar (:numref:`subsec_mgp-fsdp`). Cihaz başına durum belleğini GPU sayısına böler ve DDP'nin yaklaşık 1.5 katı kadar iletişim yapar.

<!--en:2d06d5b3-->
1. **Tensör, ardışık düzen, bağlam ve uzman paralelliği** sırasıyla tekil katmanları, ardışık katman gruplarını, dizi boyutunu ve bir uzman karışımının uzmanlarını (:numref:`sec_moe`) böler. Tek bir eksen kendi başına yeterince uzağa ölçeklenemediği için büyük sistemler bunların birkaçını birlikte kullanır.

<!--en:6c259180-->
PyTorch içinde DDP ve FSDP bir başlatıcıya ve bir sarmalayıcıya ihtiyaç duyar:

<!--en:4d947696-->
`train.py` içinde `DistributedDataParallel(model)` DDP uygular; `torch.distributed.fsdp` altındaki `fully_shard(model)` ise FSDP uygular. FSDP2 olarak bilinen bu API parçalanmış her parametreyi bir `DTensor` olarak saklar ve PyTorch eski `FullyShardedDataParallel` sarmalayıcısı yerine bunu önerir. JAX tarafında diziler bir cihaz örgüsü üzerinde `NamedSharding` taşır ve `jax.jit` bu yerleşimlerin gerektirdiği toplu iletişim işlemlerini derler (:numref:`sec_multi_gpu_concise`).

<!--en:9ffe9991-->
Tensör paralelliği aktivasyonları her katmanın içinde karşılıklı değiştirirken, ardışık düzen paralelliği aktivasyonları yalnızca aşama sınırlarında gönderir. 512 GPU'ya kadar yapılan 4000'den fazla çalıştırmaya dayanan Hugging Face *Ultra-Scale Playbook* verilerine göre, tensör paralelliğini tek bir 8 GPU'lu düğümden iki düğüme yaymak tipik olarak iş hacminin yaklaşık %43'ünü kaybettirirken, ardışık düzen paralelliğini aynı biçimde yaymak adımda az sayıda mikro yığın olduğunda yalnızca %14 kayba yol açmıştır. Tensör paralelliğini trafiğini NVLink bağlantısının taşıdığı tek bir düğüm içinde tutun ve en yüksek hacimli toplu iletişimleri en hızlı bağlantılara eşleyin.

<!--en:a82e512b-->
Her basamakta tek bir özdeşlik geçerlidir. Optimize edicinin gördüğü yığın boyutu şöyledir:

<!--en:00a1b670-->
yani cihaz başına yığın çarpı veri paralel sıra sayısı çarpı optimize edici adımı başına biriktirilen mikro yığın sayısıdır. Dolayısıyla cihaz başına yığın boyutunu veya öğrenme oranını ayarlamadan GPU sayısını değiştirmek optimizasyon problemini değiştirir. Veriye ilişkin iki kural daha vardır: dağıtık örnekleyiciler örnekleri çoğaltmamalı ve değerlendirme aşaması ölçütleri doğru paydalarla birleştirmelidir. Bu ikisinden birinin ihlali, çoklu GPU çalıştırmasının farklı bir doğruluk raporlamasının en yaygın nedenidir.

<!--en:1b9865b8-->
### Eğitim Belleği

<!--en:567a9a13-->
Çoğu iş eğitim durumu sığmadığı için tek bir GPU'yu aşar; bu yüzden ilk hesap bir bellek bütçesidir (:numref:`fig_tools_training_memory`).

<!--en:1d117875-->
![Parçalama, kontrol noktası alma, gradyan biriktirme ve bellek boşaltma farklı bellek terimlerini küçültür ve farklı maliyetler getirir.](../img/tools-training-memory.svg)

<!--en:d6d93568-->
Tepe eğitim belleği; parametrelerin, gradyanların, optimize edici durumunun, aktivasyonların, iletişim tamponlarının ve ayırıcı ek yükünün toplamıdır. Adam ile BF16 biçiminde eğitilen 7 milyar parametreli bir modelde parametreler ve gradyanlar 14'er GB, Adam'ın iki FP32 momenti ise 56 GB yer tutar. Karma hassasiyetli eğitimin sakladığı FP32 ana parametre kopyası 28 GB daha ekleyerek toplamı 112 GB'a, yani parametre başına 16 bayta çıkarır. Aşağıdaki oyuncak model bu 28 GB'lık ana kopyayı dışarıda bırakır (GB rakamlarını GiB olarak yeniden kullandığımızda $14 + 14 + 56 = 84\text{ GiB}$ model durumu kalır) ve üzerine 18 GiB aktivasyon ile 5 GiB geçici tampon ekler (toplamda $107\text{ GiB}$). Kaba bir modeldir ama stratejileri doğru sıralar ve çalışmak için GPU gerektirmez:

<!--en:c47bf712-->
Yalın eğitim 107 GiB ister; bu değer 80 GB'lık bir H100 kartının kapasitesini aşar. Aktivasyon kontrol noktalı DDP yine her GPU üzerinde 95 GiB ister: 84 GiB durumu her kartta kopyalar ve yalnızca aktivasyonlar küçülür. Sekiz GPU üzerinde kontrol noktalı FSDP ise durumu sekize böler ve cihaz başına 22 GiB ile yetinir.

<!--en:f52d10b5-->
Standart bellek tekniklerinin her biri toplamın farklı bir terimini farklı bir maliyet karşılığında değiştirir. **Karma hassasiyet**, seçilen tensörlerin ve işlemlerin kullandığı bayt sayısını düşürür. **Gradyan biriktirme**, :eqref:`eq_global_batch` ile verilen küresel yığını korurken adımda daha küçük bir mikro yığın çalıştırır; bu işlem aktivasyon belleğini azaltır ama model durumunu küçültmez. **Aktivasyon kontrol noktası**, geri yayılım sırasında seçili aktivasyonları yeniden hesaplar; sağladığı bellek tasarrufu ve hesaplama ek yükü hangi aktivasyonları sakladığına bağlıdır. DeepSpeed'in ZeRO-Offload yöntemi gibi **CPU veya NVMe boşaltma** teknikleri durumu cihaz belleğinin dışına taşır ve her adıma ana bilgisayar ile cihaz arasında aktarım ekler. **LoRA ve QLoRA** tüm ağırlıklar yerine küçük düşük kerteli bağdaştırıcılar eğiterek gradyanların ve optimize edici durumunun büyük kısmını ortadan kaldırır; QLoRA ayrıca dondurulmuş ağırlıkları 4 bit olarak saklar ve böylece 7B bir modele tek bir 16 GB kart üzerinde ince ayar yapılabilir. Teknikleri bilinçli birleştirin: tek başına mantıklı görünen iyileştirmeler derleme, örtüştürme veya sayısal kararlılıkla çatışabilir.

<!--en:259e3520-->
## Yazılım Kütüphaneleri

<!--en:7d406ca9-->
Tek bir düğümün ötesinde bu teknikleri çok az kişi sıfırdan elle yazar. Kütüphaneler bunları hazır gerçekleştirir ve aralarındaki seçim çoğunlukla işin ölçeğinden doğar. Aşağıdaki projeler Kasım 2026 itibarıyla bakımı sürdürülen ve yaygın kullanılan araçlardır; bu katman hızla değiştiği için benimsemeden önce projenin son sürümlerini kontrol edin.

<!--en:33f5f6db-->
**PyTorch yerleşik araçları.** PyTorch, DDP ve FSDP2 dışında `DTensor` üzerine kurulu tensör ve bağlam paralel API'lere ve `torch.distributed.pipelining` adlı bir ardışık düzen paralel API'ye sahiptir. Belgeleri bunları hâlâ deneysel veya alfa aşamasında işaretler. Aşağıdaki üst düzey araçların çoğu bu temel yapı taşlarına çağrılar üretir.

<!--en:fe24493f-->
**Hugging Face yığını.** `accelerate`, aynı betiği kod değişikliği yerine bir yapılandırma dosyasıyla seçilen DDP, FSDP2 veya DeepSpeed üzerinde başlatır; `transformers.Trainer` bunun üzerine oturur; `peft`, LoRA ve QLoRA yöntemlerini gerçekleştirir; `trl` ise gözetimli ince ayar, DPO ve GRPO tarzı pekiştirmeli öğrenme için eğiticiler sağlar. Bu yığın tek bir düğüm veya küçük bir küme üzerindeki ince ayar işlerinin çoğunu kapsar.

<!--en:073dadb5-->
**DeepSpeed.** ZeRO aşama 1–3 (önce optimize edici durumunu, ardından gradyanları, ardından parametreleri parçalama) ile birlikte CPU ve NVMe boşaltma desteği sunar. ZeRO, bugün FSDP2'nin doğal olarak sağladığı parçalamayı ilk tanıtan yapıdır ve FSDP2 de durumu CPU belleğine boşaltabilir. Bir iş NVMe üzerine boşaltma yaptığında veya başka bir çerçeve onun üzerine inşa edildiğinde DeepSpeed olağan seçim olmayı sürdürür.

<!--en:3ffc5da7-->
**Megatron Core ve TorchTitan.** Büyük ölçekli ön eğitim kütüphaneleridir. NVIDIA'nın Megatron Core kütüphanesi FP8 ve FP4 eğitimiyle birlikte tensör, ardışık düzen, bağlam ve uzman paralelliğini gerçekleştirir; Megatron-LM ise onun başvuru eğitim yığınıdır. TorchTitan bunun doğal PyTorch karşılığıdır: FSDP2'yi tensör, ardışık düzen, bağlam ve uzman paralelliğiyle birleştiren, Llama 3 (405B) ve DeepSeek-V3 dahil model tanımları ve 512 GPU'ya kadar yayımlanmış ölçümleri bulunan derli toplu bir başvuru yığınıdır. Her ikisi de aynı anda birkaç paralellik biçimine ihtiyaç duyan modellere uygundur.

<!--en:55007933-->
**İnce ayar ön yüzleri.** Unsloth kaynaştırılmış çekirdekler aracılığıyla hızlı tek GPU LoRA ve QLoRA ile başladı; bugün tam ince ayarı, GRPO'yu ve çoklu GPU'yu da kapsar ve sağladığı kazanç modele, dizi uzunluğuna ve donanıma bağlıdır. Axolotl, FSDP2 ve DeepSpeed arka uçlarıyla tek bir YAML dosyasından bir veya birkaç düğüm üzerinde tam ve parametre verimli ince ayarları yönetir. LLaMA-Factory benzer bir yelpazeyi web arayüzüyle sunar. PyTorch ekibinin `torchtune` projesi 2025 yılında etkin geliştirmeyi durdurmuştur.

<!--en:dc2faa5a-->
**JAX.** MaxText, TPU ve GPU'lar üzerinde ön eğitim ve eğitim sonrası aşamalar için başvuru yığınıdır. Levanter ile eğitim yapan Marin ise başarısız deneyler de dahil eğitim çalıştırmalarını ham veriden son modele kadar kaydeder ve başkalarının yeniden üretebilmesi için kodu, veri hatlarını ve günlükleri açık yayımlar.

<!--en:7c97c656-->
**Pekiştirmeli öğrenme ile eğitim sonrası.** veRL; FSDP, FSDP2 veya Megatron eğitimini yörünge üretimi için vLLM veya SGLang ile birleştirir. OpenRLHF ise Ray, DeepSpeed ve vLLM üzerine kuruludur.

<!--en:d0d1298e-->
### Ölçeğe Göre Araçlar

<!--en:9ff3d72f-->
:Ölçeğe göre eğitim araçları (Kasım 2026 itibarıyla)

<!--en:a4983b78-->
| Ölçek | Tipik iş | Başvurulacak araç |

<!--en:c8af2005-->
| 1 GPU, ≥ 8 GB | ≤ 8B LoRA/QLoRA ince ayarı | Unsloth veya PEFT + Trainer |

<!--en:991f291b-->
| 1 düğüm, 2–8 GPU | ~30B'ye kadar tam ince ayar, DDP/FSDP2 | Accelerate veya Axolotl |

<!--en:0a41747f-->
| birkaç düğüm | büyük ince ayar, küçük ön eğitim | FSDP2 + torchrun, DeepSpeed |

<!--en:ae7e196c-->
| çok sayıda düğüm | büyük ölçekli ön eğitim, MoE | Megatron Core, TorchTitan, MaxText |

<!--en:9bb29cd5-->
| Pekiştirmeli öğrenme eğitim sonrası | GRPO/DPO hatları | TRL (küçük ölçek), veRL/OpenRLHF (büyük ölçek) |

<!--en:25d603b1-->
Model boyutları tam ince ayarın parametre başına 16 bayt hesabından çıkar: sekiz adet 80 GB GPU, aktivasyonlara da yer bırakarak yaklaşık 30B parametrenin durumunu tutar. Tablonun alt satırları daha fazla yapılandırma gerektirdiğinden ölçülen kısıtları karşılayan en yalın satırı kullanın.

<!--en:d6d63535-->
## Uzun Çalıştırmalarda Hata Toleransı

<!--en:154ed00e-->
Onuncu günde çöken ve kaldığı yerden devam edemeyen bir çalıştırma hiçbir şey üretmemiş demektir. İşçi sayısı ve işin süresi büyüdükçe donanım, ağ ve yazılım arızaları sıradanlaşır; bu nedenle kurtarma süreci de eğitimin geri kalanı gibi tasarlanıp sınanmalıdır.

<!--en:4e6556dd-->
* **Eksiksiz ve atomik kontrol noktası alın.** Kaldığı yerden devam edebilir bir kontrol noktası; model ve optimize edici durumunu, öğrenme oranı çizelgesini ve adım sayısını, veri yükleyici konumunu ve RNG durumunu barındırır. Yazma ortasında eğitim sürecinin çökmesi önceki kontrol noktasını bozmasın diye önce geçici bir yola yazıp tamamlandığında yeniden adlandırın; geri yükleme test edilene dek birden fazla kopya saklayın. Parçalanmış (sıra bazlı) kontrol noktaları, tek bir ana bilgisayarın belleğinden daha büyük bir modeli tek yerde toplama zorunluluğunu ortadan kaldırır.

<!--en:f24f9752-->
* **Kurtarma tatbikatı yapın.** İşi bilerek sonlandırın, temiz işçiler üzerinde geri yükleyin ve kaybın, adım sayısının ve veri konumunun hiçbir şey olmamış gibi devam ettiğini kontrol edin. Tasarrufu her kesintiden sonra kaldığı yerden devam etmeye dayanan spot fiyatlı makinelere (:numref:`sec_cloud_instances`) güvenmeden önce kurtarmayı mutlaka sınayın.

<!--en:99bf43c1-->
* **Hızlandırıcıları veriyle beslemeye devam edin.** Veri yüklemeyi hesaplamadan ayrı profilleyin: depolama okumaları, kod çözme ve veri çoğaltma, belirteçleme ve ana bilgisayardan cihaza aktarım. Girdi bekleyen bir GPU düşük iş hacmi verir ve veri sınırlı bir işe GPU eklemek hızı artırmadan yalnızca çekişmeyi büyütür.

<!--en:7ec275cf-->
* **Hızın yanında yakınsamayı da izleyin.** Yüksek belirteç hızı kayıp hakkında hiçbir şey söylemez. Her ikisini ve buna ek olarak toplu iletişimlerde ve kontrol noktası yazmada harcanan zamanı günlüğe kaydedin. Dağıtık hataları her günlük satırında sıra numarası ve sunucu adıyla önce tek bir süreçte, sonra tek bir düğümde, ardından çok sayıda düğümde yeniden üreterek ayıklayın.

<!--en:2ec91de0-->
Bu uygulamalar bir çalıştırmayı yeniden başlatılabilir kılar ama her kontrol noktası ve yeniden başlatma yine de zaman harcar; aşağıdaki alıştırmalar verilen bir arıza hızında bu maliyetin en iyi kontrol noktası aralığını nasıl belirlediğini hesaplar.

<!--en:30ac03ff-->
## Özet

<!--en:dffc5f25-->
Dağıtık eğitim; yığını, eğitim durumunu, katmanları veya diziyi işçiler arasında bölüştürür. Ölçülmüş tek GPU'lu bir taban çizgisinden başlayarak model durumu belleğe sığdığı sürece DDP kullanın, sığmadığında FSDP veya ZeRO'ya geçin ve iletişim yoğun tensör paralelliğini bir NVLink düğümü içinde tutarak yalnızca model ölçeği zorunlu kıldığında tensör, ardışık düzen, bağlam veya uzman paralelliği ekleyin. Tepe bellek birbirinden ayrı terimlerin toplamı olduğundan; parçalama, aktivasyon kontrol noktası, gradyan biriktirme, ana belleğe boşaltma ve LoRA yöntemlerinin her biri iletişim, yeniden hesaplama veya aktarım süresinde öngörülebilir bir maliyet karşılığında belirli bir terimi küçültür. Kasım 2026 itibarıyla yaygın seçimler tek GPU üzerinde Unsloth veya PEFT, tek düğümde FSDP2 ile Accelerate veya Axolotl, çok düğümlü ön eğitimde Megatron Core, TorchTitan veya MaxText ve pekiştirmeli öğrenme eğitim sonrasında TRL veya veRL şeklindedir. Haftalar süren çalıştırmalar; kontrol noktaları eksiksiz ve atomik yazıldığında, kurtarma önceden tatbik edildiğinde, veri hatları hesaplamaya ayak uydurduğunda ve iş hacminin yanında yakınsama da kaydedildiğinde güvenilir biçimde tamamlanır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:2c003954-->
1. **Küresel yığın boyutu.** Bir ön eğitim işi 4096 belirteçlik diziler ve $2^{22} \approx 4.2$ milyon belirteçlik bir küresel yığın, yani optimize edici adımı başına 1024 dizi kullanıyor. Her GPU mikro yığın başına en fazla 4 dizi tutabiliyor.
    1. $N_{\textrm{ranks}} \in \{32, 64, 128, 256\}$ için küresel yığın mümkün olan en az biriktirme adımıyla 1024 dizide kalacak biçimde :eqref:`eq_global_batch` içindeki $B_{\textrm{device}}$ ve $N_{\textrm{accumulation}}$ değerlerini seçin. Yalnızca veri paralelliği altında bu küresel yığınla eğitim yapabilecek en büyük dünya boyutu nedir?
    1. 4 dizilik bir mikro yığının $t_{\textrm{mb}}$ süre ve her optimize edici adımının sonundaki gradyan all-reduce işleminin örtüşme olmadan $t_{\textrm{ar}}$ süre aldığını varsayın. Optimize edici adımı başına süreyi ve GPU başına saniyedeki belirteç sayısını $N_{\textrm{ranks}}$ cinsinden yazın. $t_{\textrm{ar}} = 2t_{\textrm{mb}}$ için dünya boyutu 32'den 64'e ve 128'den 256'ya iki katına çıktığında sabit sayıda belirteç üzerinde eğitim süresi hangi çarpanla küçülür? Dünya boyutu büyüdükçe hızlanmayı ne sınırlar?
    1. Bir iş arkadaşınız işi 64 GPU'dan 128 GPU'ya taşıyor ve $B_{\textrm{device}}$ ile $N_{\textrm{accumulation}}$ değerlerini aynı bırakıyor. Sabit sayıda belirteç için küresel yığın ve optimize edici adımı sayısı nasıl değişir? Adam gibi uyarlamalı yöntemler için :numref:`sec_batch_size`, $\eta_0$ değeri $b_0$ yığın boyutunda ayarlanmış olmak üzere öğrenme oranını yığının kareköküyle ölçekler: $\eta(b) = \sqrt{b/b_0}\,\eta_0$. Daha büyük yığın korunursa bu kural hangi öğrenme oranını önerir ve adım cinsinden tanımlanmış bir ısınmaya ne olur?
   :exlabel:`ex_training-systems-global-batch`

<!--en:8a871c5d-->
1. [code] **Dolgulu değerlendirme parçaları.** 10 001 örnekten oluşan bir değerlendirme kümesi 8 sıra üzerinde değerlendiriliyor ve $r$ sırası `DistributedSampler(dataset, num_replicas=8, rank=r, shuffle=False)` üzerinde döngü kuruyor. `num_replicas` ve `rank` açıkça verildiği için tek bir süreç herhangi bir süreç grubu başlatmadan tüm sıraların örnekleyicilerini oluşturabilir.
    1. `dataset = list(range(10001))` için 8 örnekleyicinin tüm indislerini toplayın. Toplam kaç indis vardır, hangi örnekler iki kez geçer ve kopyalar ölçülen doğruluğu en fazla kaç yüzde puanı kaydırabilir?
    1. İşlemi `drop_last=True` ile tekrarlayın. Hangi örnekler hiçbir zaman değerlendirilmez?
    1. Sıraların 10 001 örneği dolgusuz paylaştığı, her sıranın kendi doğru tahminlerini ve örnek sayısını saydığı ve sıraların bu sayıları `torch.distributed.all_reduce` ile birleştirdiği kesin bir değerlendirme yazın. Rastgele tahminlerle 8 sırayı benzetimleyip all-reduce yerine sıralar üzerinden toplam alarak indirgemeyi tek süreçte sınayın. Bu parçalarda sıra bazındaki 8 doğruluğun ortalaması neden tam sonucu vermez?
   :exlabel:`ex_training-systems-padded-evaluation`

<!--en:eb54014a-->
1. [code] **Kaldığı yerden devam etme eşliği.** Kaldığı yerden devam eden bir çalıştırma, kesintisiz çalıştırmayla aynı parametreleri hesapladığında doğrudur. CPU üzerinde küçük bir deney kurun: `LambdaLR` ısınma çizelgeli Adam ile 20 öznitelikli 1024 rastgele örnek üzerinde eğitilen seyreltmeli iki katmanlı bir MLP. Örnekler, karıştırma işlemi her dönemde kendine ait bir `torch.Generator` tarafından tohumlanan 32 yığın boyutlu ve `shuffle=True` ayarlı bir `DataLoader` üzerinden gelsin.
    1. Kesintisiz 64 adım eğitin. İkinci bir çalıştırmada 40 adım eğitin, kontrol noktası kaydedin, modeli, optimize ediciyi, çizelgeleyiciyi ve veri yükleyiciyi farklı bir tohumla yeniden kurun, kontrol noktasını geri yükleyin ve kalan 24 adımı eğitin. Her iki çalıştırmanın son parametrelerini bit düzeyinde özdeş kılın. Bu deneyde :numref:`subsec_training_long_run` içinde sıralanan her bir durum parçasını hangi nesne tutar ve geri yükleme veri yükleyiciyi dönemin tam ortasından nasıl devam ettirir?
    1. Geri yüklemeden her durum parçasını sırayla çıkarın ve 64 adım sonundaki en büyük parametre farkını raporlayın. Hangi eksiklikler kayıp eğrisinde görünür, hangileri fark edilmeden kalır?
    1. Kontrol noktası baytlarının yalnızca ilk yarısını nihai yola yazıp dosyayı yükleyerek `torch.save` sırasında bir çökmeyi benzetimleyin. Ardından her kontrol noktasını aynı dizindeki geçici bir dosyaya yazıp `os.replace` ile yerine taşıyın. Eğitim süreci ikinci yordam sırasında çöktüğünde nihai yol neden her zaman ya önceki ya da yeni olan eksiksiz bir kontrol noktasını tutar? Elektrik kesintisi dosya içeriğinden önce yeniden adlandırmayı diske bırakabilir. Yordamın elektrik kesintisinden de sağ çıkması için hangi sistem çağrılarına ihtiyacı vardır?
   :exlabel:`ex_training-systems-resume-parity`

<!--en:e5fa1b8d-->
1. **Optimize edici boşaltma.** ● ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` ileri ve geri geçişler için 16 bit parametreleri GPU'da tutarken, FP32 ana parametreleri ve Adam'ın iki momentini CPU'nun güncellemeyi yaptığı ana bilgisayar belleğinde tutar. Her adım 16 bit gradyanları ana bilgisayara ve güncellenen 16 bit parametreleri geri GPU'ya gönderir. Makale BF16 ile aynı boyutta olan FP16 kullanır. Her yönde 50 GB/s hızında PCIe üzerinden belleği 200 GB/s sağlayan bir ana bilgisayara bağlı, sürekli 400 TFLOP/s üreten tek bir GPU üzerindeki 7B modeli ele alın.
    1. Arka arkaya çalıştırılan bu iki aktarımın adım başına süresini hesaplayın.
    1. CPU üzerindeki güncelleme bellek trafiğiyle sınırlıdır. Bu düzende bir Adam güncellemesinin parametre başına okuduğu ve yazdığı baytları sayın ve güncelleme süresini tahmin edin.
    1. $N$ parametreli bir modelde ileri ve geri geçiş belirteç başına yaklaşık $6N$ FLOP gerektirir (:numref:`sec_scaling-laws`). Hiçbir işlem örtüşmediğinde aktarımların ve güncellemenin adım süresinin %20'sinden az sürmesi için bir adımın kaç belirteç içermesi gerekir?
    1. ZeRO-Offload yönteminin bir adım gecikmeli parametre güncellemesi, GPU $k - 1$ adımının gradyanlarının ürettiği parametrelerle $k + 1$ adımının ileri ve geri geçişlerini çalıştırırken CPU üzerinde $k$ adımının gradyanlarından güncellemeyi hesaplar. Hangi koşul altında güncelleme hiçbir ek süre harcamaz? Bu gecikme optimizasyon açısından neyi değiştirir?
   :exlabel:`ex_training-systems-optimizer-offload`

<!--en:468cec61-->
1. **Daha az işçide kaldığı yerden devam etme.** ● Bir iş $B_{\textrm{device}} = 4$ dizi ve $N_{\textrm{accumulation}} = 4$ ile 64 sıra üzerinde FSDP ile eğitiliyor, parçalanmış kontrol noktaları yazıyor ve iki düğüm kaybedildikten sonra 48 sıra üzerinde devam etmek zorunda kalıyor.
    1. :numref:`subsec_training_long_run` içinde listelenen kaldığı yerden devam edebilir kontrol noktası içeriğini her sırada aynı olan durum ve sıralar arasında farklılaşan durum olarak ikiye ayırın. Sıra bazındaki her öğe için sıra sayısı değiştiğinde geri yüklemenin ne yapması gerektiğini belirtin.
    1. 48 sıra üzerinde hiçbir $B_{\textrm{device}}$ ve $N_{\textrm{accumulation}}$ seçiminin 1024 dizilik küresel yığını bire bir yeniden üretemediğini gösterin. Farklı bir küresel yığın kullanmak ve sıralar arasında eşit olmayan mikro yığınlar kullanmak şeklindeki iki çözümü, optimizasyonda neyi değiştirdikleri ve kayıp normalleştirmesinden ne istedikleri bakımından karşılaştırın.
    1. Herhangi bir sıra sayısı için kaldığı yerden devam eden çalıştırmanın dönemin kalan her örneğini tam olarak bir kez görmesini sağlayan bir veri sıralaması tasarlayın. Her sıranın kendi konumunu kendi parçasında saklamak neden yetersizdir?
   :exlabel:`ex_training-systems-elastic-resume`

<!--en:1f7c36d7-->
1. [extended] **Ardışık düzen çizelgeleri.** ●● $p$ aşamalı bir ardışık düzen optimize edici adımı başına $m$ mikro yığın üzerinde eğitim yapıyor. Bir mikro yığının bir aşamadan ileri geçişi $t_f$, geri geçişi ise $t_b = 2t_f$ süre alıyor. Bir aşama, önceki aşama bitirdiğinde $j$ mikro yığınının ileri geçişini, sonraki aşama $j$ mikro yığınının geri geçişini bitirdiğinde ise $j$ mikro yığınının geri geçişini çalıştırabilir. Aşama, $j$ mikro yığınının aktivasyonlarını ileri geçişinden geri geçişine kadar bellekte tutar. GPipe :cite:`Huang.Cheng.Bapna.ea.2019` tüm geri geçişlerden önce tüm ileri geçişleri çalıştırırken, :citet:`Narayanan.Shoeybi.Casper.ea.2021` çalışmasının 1F1B çizelgesi birkaç ısınma ileri geçişinin ardından bir ileri ve bir geri geçişi dönüşümlü çalıştırır. Bir çizelgenin baloncuk oranı, adım süresinden $m(t_f + t_b)$ ideal süresinin çıkarılıp ideal süreye bölünmesidir.
    1. Her aşamadaki işlemlerin sırasını alan, aşaması boşalır boşalmaz ve girdileri hazır olur olmaz her işlemi çalıştıran ve adım süresiyle birlikte her aşamanın aynı anda aktivasyonunu tuttuğu en büyük mikro yığın sayısını döndüren bir benzetimci yazın.
    1. 1F1B'nin her aşamasının ihtiyaç duyduğu ısınma ileri geçiş sayısını türeterek herhangi bir $p$ ve $m$ için GPipe ve 1F1B sıralarını üretin. Bunları $p \in \{2, 4, 8\}$ ve $m \in \{1, 4, 8, 32\}$ için çalıştırın. Sonuçlardan her çizelgenin baloncuk oranını ve aktivasyon belleğini $p$ ve $m$ fonksiyonu olarak türetin.
    1. :citet:`Narayanan.Shoeybi.Casper.ea.2021` çalışmasının serpiştirilmiş atamasında her cihaz ardışık olmayan $v$ katman parçası tutar. Böylece bir mikro yığın $pv$ aşamadan geçer ve her cihazı her biri $1/v$ maliyetle $v$ kez ziyaret eder. Önce tüm ileri geçişler çalışacak şekilde bunu $v \in \{1, 2, 4\}$ için benzetimleyin. Baloncuk oranı ve adım başına noktadan noktaya aktarım sayısı $v$ değerine nasıl bağlıdır?
    1. Ardışık düzenin etrafında $d$ dereceli veri paralelliği ve $b$ dizilik mikro yığınlar kullanıldığında :exref:`ex_training-systems-global-batch` alıştırmasındaki 1024 dizilik küresel yığın $m = 1024/(db)$ verir. $p = 8$ ve $b = 1$ için $d = 8$, 16 ve 64 noktalarında 1F1B baloncuk oranını hesaplayın. Sabit bir küresel yığında ardışık düzenli bir işin veri paralelliği derecesini ne sınırlar?
   :exlabel:`ex_training-systems-pipeline-schedules`

<!--en:27107f33-->
[Tartışmalar](https://d2l.discourse.group/t/36846)

<!--en:4b9e61de-->
Dağıtık model eğitimi: DDP, FSDP/ZeRO, 3B paralellik ve hata toleransı<br>**ölçekleme merdiveni · DDP ve FSDP2 · tensör ve ardışık düzen paralelliği · küresel yığın değişmezi · bellek parçalama · ZeRO-Offload · atomik kontrol noktaları**

<!--en:4333579a-->
::: {.slide title="Tek Hızlandırıcılı Eğitim Neden Duvara Çarpar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:a10504d6-->
- **7B tek GPU bellek duvarı ($112\text{ GB}$):** Karma hassasiyetli Adam; BF16 ağırlıklarını ($14\text{ GB}$), BF16 gradyanlarını ($14\text{ GB}$), FP32 ana ağırlıklarını ($28\text{ GB}$) ve FP32 Adam $m, v$ momentlerini ($56\text{ GB}$) tutar; daha hiçbir aktivasyon eklenmeden $80\text{ GB}$ H100 sınırını aşar.

<!--en:010aba3a-->
- **Dört parçalama ekseni:** Yığını (DDP), eğitim durumunu (FSDP/ZeRO), katman matrislerini/aşamalarını (TP/PP) veya diziyi/uzmanları (CP/EP) bölün.

<!--en:12aa0b35-->
- **Altın kural:** Doğrulanmış 1 GPU'lu taban çizgisinden başlayın ve her seferinde bir basamak tırmanın.

<!--en:7b517e9c-->
::: {.slide title="Dağıtık Ölçekleme Merdiveni"}

<!--en:30faf367-->
[Aşamalı Ölçekleme]{.kicker}

<!--en:a69f9ac3-->
Ölçekleme merdivenini artan iletişim hacmi ve mühendislik karmaşıklığı sırasına sıkı sıkıya uyarak tırmanın:

<!--en:bdd325e9-->
1. **Tek hızlandırıcı taban çizgisi:** Kayıp yakınsamasını, belirteç/s iş hacmini, tepe belleği ve kontrol noktası geri yüklemesini doğrulayın.

<!--en:049fa70e-->
2. **Veri paralelliği (DDP):** Modeli her GPU üzerinde kopyalayın, yığını bölün ve adımda bir kez gradyanlara `all_reduce` uygulayın. Durum tek GPU'ya sığdığı sürece her zaman DDP kullanın.

<!--en:021cf049-->
3. **Tam parçalanmış veri paralelliği (FSDP / ZeRO-3):** Parametreleri, gradyanları ve optimize edici durumlarını $W$ GPU arasında parçalayın; katmanları anlık olarak `all_gather` ile toplayın ($\sim 1.5\times$ DDP trafiği).

<!--en:e65169f9-->
4. **Birleşik 3B/4B paralellik (TP / PP / CP / EP):** Tek bir katman veya aktivasyon cihaz kapasitesini aştığında tekil katmanları, katman aşamalarını, dizileri veya uzmanları bölün.

<!--en:7a5961de-->
::: {.slide title="Veri Paralelliği (DDP) ve FSDP2 / NamedSharding"}

<!--en:4fe76198-->
[2. ve 3. Basamaklar]{.kicker}

<!--en:2b492f7e-->
- **2. basamak: DDP (`DistributedDataParallel`):** Tüm $16N$ durumu her GPU üzerinde kopyalar ve kovalanmış gradyanların `all_reduce` ile ortalamasını alır ($\approx 2S$ trafik); durum belleğe sığdığında en iyi seçimdir.

<!--en:8969e8c6-->
- **3. basamak: FSDP2 (`fully_shard` / `DTensor` ve JAX `NamedSharding`):** Parametreleri, gradyanları ve Adam momentlerini $W$ değerine böler ($16N/W$); katman bazında `all_gather` ve `reduce_scatter` işlemlerini hesaplamayla örtüştürür ($\approx 3S = 1.5\times$ DDP trafiği).

<!--en:feb12591-->
::: {.slide title="Tensör, Ardışık Düzen, Bağlam ve Uzman Paralelliği"}

<!--en:bc8ffa14-->
[4. Basamak: Model ve Dizi Eksenleri]{.kicker}

<!--en:7dd7bf96-->
- **Katman içi ve katmanlar arası bölme:** Tensör paralelliği (TP) her bloğun içindeki matrisleri böler (kritik yolda katman başına 2 toplu iletişim), buna karşılık ardışık düzen paralelliği (PP) aktivasyonları aşama sınırlarında noktadan noktaya aktarır.

<!--en:5faef273-->
- **Donanım topolojisi kuralı (*Ultra-Scale Playbook*):** Yüksek frekanslı **TP iletişimini 8 GPU'lu bir NVLink düğümü içinde tutun** ($450\text{--}900\text{ GB/s}$; TP'yi düğümler arasına yaymak $-43\%$ kaybettirir) ve düğümler arasında **PP + FSDP/DDP** ölçekleyin.

<!--en:83d4d72a-->
::: {.slide title="Ardışık Düzen Çizelgeleri: GPipe ve 1F1B Baloncuğu ile Bellek"}

<!--en:b208fad1-->
[Ardışık Düzen Mekaniği]{.kicker}

<!--en:a9bf4ba1-->
- **GPipe (önce tüm $m$ ileri geçiş, sonra tüm $m$ geri geçiş):** Baloncuğu küçültmek için $m \gg p$ ister; bu da 1. aşamayı **tüm $m$ mikro yığın aktivasyonunu aynı anda** tutmaya zorlar ($O(m)$ bellek).

<!--en:1d99dac9-->
- **1F1B çizelgesi:** Isınmadan sonra 1 ileri ve 1 geri geçişi dönüşümlü çalıştırır; aynı $(p-1)/m$ baloncuğunu korurken canlı aktivasyonları **$\le p$ mikro yığınla** sınırlar.

<!--en:3ce7aa9b-->
::: {.slide title="Her Basamakta Geçerli Küresel Yığın Boyutu Değişmezi"}

<!--en:b7775888-->
[Optimizasyon Anlamı]{.kicker}

<!--en:d909aaf0-->
- **Optimizasyon dinamiğini korumak:** $N_{\text{accumulation}}$ değerini yarıya indirmeden $N_{\text{ranks}}$ sayısını $64 \to 128$ katına çıkarmak sessizce **$B_{\text{global}}$ boyutunu ikiye katlar** ve optimize edici adım sayısını yarıya düşürür.

<!--en:bcd952de-->
- **$B_{\text{global}}$ büyüdüğünde:** Adam öğrenme oranını $\sqrt{B/B_0}$ ile ölçekleyin ve ısınmayı adım yerine **belirteç** cinsinden tanımlayın.

<!--en:982da7b6-->
::: {.slide title="Dağıtık Örnekleyiciler ve Kesin Ölçüt Birleştirme"}

<!--en:ee33801a-->
[Doğruluk Tuzakları]{.kicker}

<!--en:b2201c61-->
- **Dolgulu `DistributedSampler` hatası:** Varsayılan dolgu her sıranın $\lceil N/W \rceil$ öğe alması için baştaki örnekleri tekrarlar ve doğrulama ölçütlerini çarpıtır.

<!--en:d74770ad-->
- **Kesin dağıtık değerlendirme:** Örnekleri dolgusuz bölün, yerel `(correct_r, count_r)` tamsayılarını sayın ve pay ile paydayı bir kez `all_reduce(SUM)` ile toplayın.

<!--en:8b290817-->
::: {.slide title="Tepe Eğitim Belleğinin Anatomisi"}

<!--en:0531592f-->
[Bellek Bütçesi]{.kicker}

<!--en:5cbb6d02-->
GPU başına tepe bellek; model durumu, saklanan aktivasyonlar, geçici iletişim tamponları ve ayırıcı parçalanmasının toplamıdır:

<!--en:c26dbe97-->
- **7B bir model için karma hassasiyetli Adam durumu ($16\text{ B/param} = 112\text{ GB}$):**
  - BF16 parametreleri: $2N = 14\text{ GB}$;
  - BF16 gradyanları: $2N = 14\text{ GB}$;
  - FP32 ana parametreleri: $4N = 28\text{ GB}$;
  - FP32 Adam birinci ve ikinci momentleri ($m, v$): $8N = 56\text{ GB}$.

<!--en:f825af10-->
- **Dinamik terimler:** Aktivasyonlar $B_{\text{device}} \times T$ ile doğrusal büyürken toplu iletişim hazırlık tamponları $4\text{--}8\text{ GiB}$ ekler.

<!--en:966b2c09-->
::: {.slide title="Cihaz Başına Belleği Modelleme: DDP ve FSDP" layout="tight"}

<!--en:866d757c-->
[Çalıştırılabilir Bellek Modeli]{.kicker}

<!--en:2786e9c1-->
$28\text{ GB}$ ana ağırlık kopyası dışarıda bırakıldığında bile ($84\text{ GiB}$ durum $+ 18\text{ GiB}$ aktivasyon $+ 5\text{ GiB}$ geçici tampon), boyutlandırma betiğimiz DDP'nin 7B tam ince ayarını 80 GB GPU'lara neden sığdıramadığını gösterir:

<!--en:5c1dbd2b-->
- **1 GPU yalın ($107.0\text{ GiB}$):** $80\text{ GB}$ H100 kapasitesini aşar.

<!--en:61b01a6c-->
- **8 GPU DDP + aktivasyon kontrol noktası ($95.3\text{ GiB/GPU}$):** Kontrol noktası alma aktivasyonları $18\text{ GiB}$ düzeyinden $6.3\text{ GiB}$ düzeyine indirir, ancak DDP **$84\text{ GiB}$ model durumunun tamamını** her GPU'da kopyalar; yine bellek yetersizliği oluşur.

<!--en:fb57d3ee-->
- **8 GPU FSDP + aktivasyon kontrol noktası ($21.8\text{ GiB/GPU}$):** Durumu $8$ parçaya bölmek GPU başına durumu $10.5\text{ GiB}$ düzeyine düşürür ve daha büyük mikro yığınlar için yaklaşık $60\text{ GiB}$ boş alan bırakır.

<!--en:858b6f84-->
::: {.slide title="Cihaz Başına Belleği Modelleme: DDP ve FSDP (Kod)" layout="tight"}

<!--en:866d757c-2-->
[Çalıştırılabilir Bellek Modeli]{.kicker}

<!--en:ed77d72f-->
::: {.slide title="Birbirine Dik Beş Bellek Azaltma Tekniği"}

<!--en:8e48918b-->
[Bellek Optimizasyonu Ödünleşimleri]{.kicker}

<!--en:ba6c0ae5-->
- **Parçalama ve kontrol noktası alma:** FSDP2/ZeRO $16N$ durumu $W$ sayısına böler ($\sim 1.5\times$ iletişim); aktivasyon kontrol noktası ise her bloğun yalnızca girdisini tutmak için $+25\text{--}33\%$ FLOP ödünleşimi yapar (hâlâ $O(L)$ mertebesindedir ama blok ve belirteç başına yalnızca $d$ değer tutar).

<!--en:b62044f9-->
- **Biriktirme, boşaltma ve bağdaştırıcılar:** Gradyan biriktirme $B_{\text{device}}$ mikro yığınını küçültür, CPU boşaltma ana ağırlıkları/Adam durumunu PCIe üzerinden taşır ve LoRA/QLoRA temel ağırlıkları dondurarak gradyan/optimize edici durumunun $>98\%$ kadarını ortadan kaldırır.

<!--en:1278d0c7-->
::: {.slide title="CPU Optimize Edici Boşaltma Aritmetiği (ZeRO-Offload)"}

<!--en:3ab8c8de-->
[Ana Bilgisayar-Cihaz Çatı Çizgisi]{.kicker}

<!--en:64d40f17-->
- **Adım başına boşaltma maliyeti (7B için $1.54\text{ s}$):** $50\text{ GB/s}$ PCIe üzerinden $14\text{ GB}$ BF16 gradyan göndermek ve $14\text{ GB}$ BF16 ağırlık almak $0.56\text{ s}$ sürer; buna $200\text{ GB/s}$ CPU DDR belleğinden $196\text{ GB}$ ($28\text{ B/param}$) akıtmanın $0.98\text{ s}$ süresi eklenir.

<!--en:0fb8ac44-->
- **Amorti etme ve gecikmeli güncelleme:** $400\text{ TFLOP/s}$ hızda boşaltma süresini adım süresinin $< 20\%$ altında tutmak için adımda $\ge 58{,}700\text{ tok/step}$ (veya 1 adım gecikmeli CPU güncellemesi) gerekir.

<!--en:04ff772f-->
::: {.slide title="Ölçeğiniz İçin En Yalın Aracı Seçme (Kasım 2026)"}

<!--en:71e8c4d2-->
[Yazılım Ekosistemi]{.kicker}

<!--en:f3656b79-->
- **1 GPU'dan 1 düğüme (2–8 GPU):** Tek GPU LoRA/QLoRA için **Unsloth** veya **HF PEFT**; tek düğüm DDP/FSDP2 için **HF Accelerate**, **Axolotl** veya **LLaMA-Factory** kullanın.

<!--en:fe21b2ca-->
- **Çoklu düğüm ve pekiştirmeli öğrenme eğitim sonrası:** Birkaç düğümde **PyTorch FSDP2 (`fully_shard`)** veya **DeepSpeed**; 64–512+ GPU ölçeğinde **TorchTitan / Megatron Core / MaxText**; DPO/GRPO içinse **TRL / veRL / OpenRLHF** kullanın.

<!--en:27fd5c3f-->
::: {.slide title="Hata Toleransı: Eksiksiz ve Atomik Kontrol Noktası Alma"}

<!--en:9ae90677-->
[Donanım Arızalarından Sağ Çıkma]{.kicker}

<!--en:99fcbc1a-->
- **Bit düzeyinde eksiksiz kontrol noktası paketi:** Parçalanmış model ağırlıklarını, Adam momentlerini, **öğrenme oranı çizelgeleyici durumunu**, adım/belirteç sayaçlarını, belirlenimci **veri imlecini** ve sıra bazında **PRNG durumlarını** birlikte kaydedin.

<!--en:79d99a8b-->
- **Çökmeye dayanıklı atomik yeniden adlandırma:** `ckpt` üzerine asla doğrudan yazmayın; `ckpt.tmp` dosyasına yazın, `f.flush()` + `os.fsync()` çağırın, **`os.replace("ckpt.tmp", "ckpt")`** ile atomik değiştirin ve dizine `fsync` uygulayın.

<!--en:4e319fc5-->
::: {.slide title="Uzun Dağıtık Çalıştırmalar İçin İşletim Disiplini"}

<!--en:07746822-->
[Üretim İşletimi]{.kicker}

<!--en:34318867-->
Haftalar süren eğitim çalıştırmalarında bitiş çizgisine ulaşanları takılı kalan veya sessizce ıraksayanlardan dört işletim alışkanlığı ayırır:

<!--en:a5c1c392-->
- **1. İlk günden önce kurtarma tatbikatı yapın:**
  - Eğitim işini 40. adımda bilerek sonlandırın, temiz işçilerde geri yükleyin ve 41. adımın kaybının, gradyan normunun ve veri yığınının kesintisiz çalıştırmayla bit düzeyinde örtüştüğünü doğrulayın.
  - İki adet 8 GPU'lu düğümü kaybettikten sonra 48 GPU üzerinde devam etmek zorunda kalsanız bile **esnek kaldığı yerden devam etmenin** çalışması için veri sırasını küresel örnek indisine göre tasarlayın.

<!--en:ebca2309-->
- **2. Girdi hatlarını GPU hesaplamasından ayrı profilleyin:**
  - Depolama okumalarını, görüntü/metin kod çözmeyi ve ana bilgisayardan cihaza kopyalama hızlarını bağımsız ölçün; G/Ç sınırlı bir işe GPU eklemek yalnızca depolama çekişmesini artırır.

<!--en:d4c6663d-->
- **3. Sistem iş hacminin yanında yakınsamayı da izleyin:**
  - Her günlük satırında **sıra numarası ve sunucu adıyla** birlikte `(step, loss, grad_norm, tok/s, collective_ms, ckpt_ms)` kaydedin; hataları $1\text{ process}$ $\to$ $1\text{ node}$ $\to$ $N\text{ nodes}$ sırasıyla yalıtın.

<!--en:0cbe457f-->
::: {.slide title="Kavram Kontrolü: Parçalama, Yığın Değişmezleri ve Kurtarma"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:82bb2da5-->
Şu üç dağıtık eğitim senaryosunu inceleyin:

<!--en:5cf54973-->
1. Bir ön eğitim işi $B_{\text{global}} = 1{,}024$ dizilik sabit bir küresel yığını koruyor (her biri 4096 belirteç $\approx 4.2\text{M}$ belirteç) ve her GPU mikro yığın başına en fazla $B_{\text{device}} = 4$ dizi tutabiliyor. $N_{\text{ranks}} = 64$ GPU üzerinde en küçük gradyan biriktirme sayısı $N_{\text{accumulation}}$ nedir ve bu küresel yığını yalnızca veri paralelliğiyle eğitebilecek en büyük dünya boyutu kaçtır?

<!--en:a990bf3a-->
2. Kontrol noktası geri yüklemesi sırasında bir iş arkadaşınız model ağırlıklarını, Adam momentlerini ve veri yükleyici konumunu geri yüklüyor ama `LambdaLR` çizelgeleyici durumunu geri yüklemeyi unutuyor. Eğitim çalıştırmasına ne olur ve bir istisna fırlatılır mı?

<!--en:4d68d2ac-->
3. FSDP2 adım başına neden DDP'nin yaklaşık $1.5\times$ katı kadar veri iletişimi yapar?

<!--en:ea89a84b-->
::: {.slide title="Kavram Kontrolü: Parçalama, Yığın Değişmezleri ve Kurtarma (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:9cf4ce3b-->
1. $B_{\text{device}} = 4$ ile 64 GPU üzerinde $N_{\text{accumulation}} = 1024 / (64 \times 4) = \mathbf{4}$ olur. Saf veri paralel en büyük dünya boyutu ($B_{\text{device}} = 1, N_{\text{accumulation}} = 1$ noktasında) **$N_{\text{ranks}} = 1{,}024$ GPU** (veya $B_{\text{device}} = 4$ korunursa $256$ GPU) değeridir.

<!--en:228b99e7-->
2. **Hiçbir zaman istisna fırlatmaz**; ancak öğrenme oranı 0. adıma sıfırlanır (ısınmayı baştan çalıştırır veya tepe $\eta_{\max}$ değerine geri sıçrar) ve **ani bir kayıp sıçramasına ya da sessiz doğruluk düşüşüne yol açar**.

<!--en:f3292fb3-->
3. $S = 2N$ bayt boyutundaki $N$ parametre için DDP gradyanlar üzerinde tek bir `all_reduce` çalıştırır (GPU başına gönderilen/alınan $\approx 2S$ bayt). FSDP ise ileri geçişte ağırlıklar için bir `all_gather` ($S$), geri geçişte ağırlıklar için bir `all_gather` daha ($S$) ve gradyanlar için bir `reduce_scatter` ($S$) çalıştırarak toplamda **$3S$ bayt ($1.5\times$ DDP)** aktarır.

<!--en:5074c86a-->
::: {.slide title="Özet: Çoklu GPU ve Dağıtık Eğitim Sistemleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:c9292749-->
| Sistem boyutu | Temel kural / denklem | Uygulamalı mühendislik ilkesi |

<!--en:69072e13-->
| **Ölçekleme merdiveni** | 1 GPU $\to$ DDP $\to$ FSDP2 $\to$ TP + PP + CP/EP | Durum sığarken DDP kullanın; sığmadığında FSDP2 ile parçalayın; TP'yi NVLink düğümü içinde tutun |

<!--en:af500e38-->
| **Küresel yığın boyutu** | $B_{\text{global}} = B_{\text{device}} \cdot N_{\text{ranks}} \cdot N_{\text{accumulation}}$ | GPU sayısı her değiştiğinde optimizasyon dinamiğinin değişmez kalması için $N_{\text{accumulation}}$ veya $\eta(B)$ değerini ayarlayın |

<!--en:7e8b7a09-->
| **Bellek muhasebesi** | $M_{\text{state}} = 16N\text{ B}$ (BF16 ağırlık/gradyan + FP32 ana/Adam) | Hedef VRAM içine sığmak için FSDP ($\div W$), aktivasyon kontrol noktası ve LoRA/QLoRA tekniklerini bilinçli birleştirin |

<!--en:02391c7e-->
| **Ardışık düzen zamanlaması** | Baloncuk oranı $= (p - 1)/m$ | Uçuş halindeki aktivasyon belleğini $p$ mikro yığınla sınırlamak için GPipe yerine **1F1B** kullanın |

<!--en:85329bb7-->
| **Dağıtık değerlendirme** | $\text{Acc} = (\sum_r c_r) / (\sum_r n_r)$ | Değerlendirme kümelerinde dolgulu örnekleyici tekrarlarından kaçının; pay ve payda sayılarını ayrı ayrı `all_reduce` ile toplayın |

<!--en:781c7364-->
| **Hata toleransı** | Atomik yazma: `tmp` $\to$ `fsync` $\to$ `os.replace` | Model, optimize edici, çizelgeleyici, veri imleci ve RNG durumunu kaydedin; uzun veya spot çalıştırmalardan önce kurtarma tatbikatı yapın |
