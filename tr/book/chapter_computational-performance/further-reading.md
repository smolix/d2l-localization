<!--en:7902ddfd-->
# İleri Okuma

<!--en:cfd5025b-->
Bu bölümün alt konuları her fikrin birer temsilcisini öğretir: tek bellek bant genişliğine sahip bir çatı çizgisi, bir GPU ve bağlantıları, çerçeve başına bir derleyici, tek kartta bellek tasarrufu yapmanın üç yolu, bir toplu iletişim algoritması, bir modelin durumunu GPU'lar arasında bölmenin bir yolu ve tek makinede hızlandırılan bir Transformer. İki açık erişimli kitap tüm bölüme doğal birer eşlikçi oluşturur: [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) (Austin vd., 2025) TPU'lar ve GPU'lar için çatı çizgilerini, parçalama gösterimini ve toplu iletişim maliyetlerini ayrıntılarıyla çözer; [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Hugging Face, 2025) ise bellek bütçelerini, veri paralelliğini, ZeRO yaklaşımını ve çok düğümlü paralelliği deneysel ölçümlerle inceler. :numref:`sec_perf_model` içindeki üç rejime hızlı bir giriş için Horace He'nin yazısına :cite:`He.2022` bakabilirsiniz.

<!--en:300df661-->
## Ölçüm ve Modelleme

<!--en:f256a612-->
### Daha İnce Performans Modelleri

<!--en:896b73c9-->
:numref:`sec_perf_model` içindeki çatı çizgisi :cite:`Williams.Waterman.Patterson.2009` her iki yönde de hata yapar. Bazı çekirdekler bant genişliği çatısının üzerinde çalışır, çünkü 72 MB L2 önbelleğe veya paylaşılan belleğe sığan tensörler $\beta$ hızından daha çabuk ulaşır. Önbellek duyarlı çatı çizgisi :cite:`Ilic.Pratas.Sousa.2014` bellek hiyerarşisinin her düzeyi için ayrı bir bant genişliği çatısı çizer ve :citet:`Yang.Wang.Farrell.ea.2020` derin öğrenme çekirdekleri için düzey başına bu baytları donanım sayaçlarından okur. Başka çekirdekler ise aynı anda uçuşta çok az bayt tuttukları için çatının altında kalır (Little yasası, :numref:`subsec_hw-gpu`). :citet:`Volkov.2016`, tek bir iş parçacığı içindeki bağımsız buyrukların ek demetlerin yerini tutabildiğini ve daha eski GPU performans modellerinin Little yasasını yanlış uygulayarak iş hacmini 1.7 kata kadar hatalı öngördüğünü gösterir.

<!--en:12f50225-->
### Cihaz Zamanlayıcıları ve Sistem Profilleyicileri

<!--en:977e410a-->
`d2l.Benchmark` (:numref:`sec_perf_model`) saati okumadan önce kuyruğu boşaltır; bu ise canlı bir eğitim döngüsünü yavaşlatır. CUDA olayları (`torch.cuda.Event`), kuyruğu boşaltmadan GPU akışı üzerinde zaman damgaları alır; ancak ölçtükleri aralık GPU'nun ana bilgisayarı beklediği boşlukları da içerir. :numref:`subsec_perf-profiler` içindeki profilleyici tek bir süreç için meşgul süreyi boşta kalma süresinden ayırır ve Perfetto için izler dışa aktarır. NVIDIA Nsight Systems tüm süreçler boyunca işletim sistemi iş parçacıklarını, bellek kopyalarını ve NCCL çağrılarını tek bir zaman çizelgesine yerleştirirken, Nsight Compute tek bir çekirdeği her iki çatıya karşı ölçer.

<!--en:e288fbfc-->
### Girdi Hattı

<!--en:e06cf234-->
Görüntü veya ses üzerinde eğitim yapan okurlar çoğu zaman Python ek yükünden önce aç kalan bir veri yükleyiciyle karşılaşır: CPU bir sonraki mini yığının kodunu çözüp çoğaltırken GPU bekler. Ana bilgisayarda GPU'nun ihtiyaç duyduğundan daha az boş çekirdek olduğunda (:numref:`subsec_hw-cpu`) kod çözme GPU'ya taşınabilir (örneğin NVIDIA DALI aracılığıyla). :citet:`Mohan.Phanishayee.Raniwala.ea.2021` eğitim işleri genelinde veri duraksamalarını çözümler ve eğitime duyarlı önbellek ile hiperparametre taramaları arasında paylaşılan ön işlemeyle duraksama süresinin büyük bölümünü kaldırır.

<!--en:62ae0657-->
### Kullanım Oranı ve Hedef Kayba Ulaşma Süresi

<!--en:f311bb68-->
Vaka çalışmasını sonlandıran çekirdek dökümü (:numref:`subsec_ft-account`), matris çarpımları arasındaki bant genişliği sınırlı çekirdekleri kaynaştırarak bir kodlayıcı katmanını $1.3\times$ hızlandıran :citet:`Ivanov.Dryden.Ben-Nun.ea.2021` tarafından BERT için gerçekleştirildi. Vaka çalışmasının `MFU` sütunu büyük eğitim çalıştırmaları için raporlanan standart metriktir :cite:`chowdhery2022palm`. *Donanım FLOP kullanım oranı* (HFU) yeniden hesaplanan FLOP sayısını da katar, bu yüzden aktivasyon kontrol noktası alma altında MFU değerini aşar :cite:`Korthikanti.Casper.Lym.ea.2022`; yalnızca modelin gerektirdiği işe kredi verdiği için sistemleri adil biçimde karşılaştıran tek ölçüt MFU değeridir.

<!--en:7ebe969a-->
Saniye başına belirteç cinsinden iş hacmi, yakınsamak için daha fazla adım gerektirse bile adımı kısaltan her değişikliği ödüllendirir. Bu nedenle modded-nanoGPT hız yarışı :cite:`Jordan.2024`, derlenmiş çekirdekleri ve düşük hassasiyetli biçimleri Muon optimize edicisiyle (:numref:`sec_muon`) eşleştirerek değişiklikleri sekiz GPU üzerinde bir GPT modelini sabit bir doğrulama kaybına eğitmek için gereken gerçek süreye göre sıralar.

<!--en:a2dc8fea-->
## Donanım ve Sayı Biçimleri

<!--en:a8b82c6f-->
### Diğer Hızlandırıcılar

<!--en:7cc73e82-->
Çatı çizgisi çözümlemesi :numref:`tab_gpu_specs` ötesindeki hızlandırıcılara da değişmeden uygulanır. AMD Instinct MI355X, Google TPU7x, Intel Gaudi 3 ve AWS Trainium2 yongalarının tümü istiflenmiş HBM belleği matris birimleriyle eşleştirir. bf16 sırt noktaları yaklaşık 230 FLOP/bayt (Trainium2) ile 450'nin üzeri (Gaudi 3) arasında değişerek RTX 4090 kartımızın 164 FLOP/bayt değerinin $1.4\times$ ila $3\times$ katına çıkar; bu da kaynaştırmayı ve dar biçimleri daha da önemli hale getirir.

<!--en:11d5e0c1-->
### Birleşik Bellek

<!--en:261372a5-->
Tek akışlı kod çözme, ağırlıklar belleğe sığdığı sürece bellek bant genişliğinin ağırlık baytlarına bölümünden daha hızlı çalışamaz (:numref:`subsec_hw-two-workloads`). Apple M3 Ultra, CPU ile GPU arasında 819 GB/s hızında 512 GB'a kadar belleği paylaşır. 8 bitte 70B bir model (yaklaşık 70 GB) 24 GB'lık bir karta sığmazken M3 Ultra üzerinde bant genişliği sınırı saniyede yaklaşık bir düzine belirtece olanak tanır. Bu tür birleşik bellekli makineler daha düşük hesaplama çatısı karşılığında yüksek kapasite sunarak eğitimden çok tek akışlı çıkarıma uyar.

<!--en:12a312f2-->
### Ayrıntılı Blok Ölçekli Biçimler

<!--en:9ca89418-->
:numref:`subsec_hw-gpu` içindeki blok ölçekleri küçük bir bit ek yükü getirir. OCP mikro ölçekleme biçimlerinde :cite:`Rouhani.Zhao.More.ea.2023`, 32 değerin paylaştığı 8 bitlik ikinin kuvveti ölçeği değer başına 0.25 bit ekler. NVIDIA NVFP4 ise 16 değer arasında paylaşılan bir fp8 ölçeği (değer başına 0.5 bit) artı tensör başına bir fp32 ölçeği kullanarak her bloğun en büyük değerinin yalnızca iki katlık bir aralık yerine 6 yakınına (fp4 aralığının tepe noktası) eşlenmesini sağlar. Her iki durumda da 4 bitlik bir ağırlık veya aktivasyon en fazla 4.5 bite mal olur.

<!--en:4234eebd-->
## Derleyiciler ve Çekirdekler

<!--en:4246a638-->
### Kaynaştırılmış Çekirdek Yazma

<!--en:342bd9f6-->
:numref:`sec_compilation` içindeki derleyiciler eleman bazlı zincirleri ve indirgemeleri kaynaştırır (PyTorch 2 için :cite:`Ansel.Yang.He.ea.2024`), ancak FlashAttention gibi karolu algoritmik yeniden yazımları keşfetmez. Triton :cite:`Tillet.Kung.Cox.2019` (ve JAX Pallas) programlama birimini bir tensör karosu yapar: yazar karolamayı ve yonga üstü tamponlamayı belirtirken derleyici iş parçacıklarını, vektör buyruklarını ve paylaşılan belleği yönetir. FlashAttention-2 :cite:`Dao.2024` sorgu karoları boyunca paralelleştirme yapar, FlashAttention-3 :cite:`Shah.Bikshandi.Zhang.ea.2024` ise fp8 desteği eklerken Hopper GPU'larda veri hareketini tensör çekirdeği çarpımları ve üstel işlemlerle örtüştürür.

<!--en:090623ed-->
### Büyük Ölçekte Derleme Süresi

<!--en:d17843bc-->
Küçük bir adımı derlemek (:numref:`subsec_comp-wholestep`) saniyeler sürerken büyük bir modeli derlemek süreç ve şekil başına dakikalar alabilir. Bölgesel derleme tekrarlanan bir bloğu (bir Transformer katmanı gibi) tüm kopyaları için tek seferde derler (`torch.compiler.nested_compile_region`) ve kalıcı önbellekler derlenmiş çıktıları süreçler arasında paylaşır (`torch.compiler.save_cache_artifacts`, `jax_compilation_cache_dir`). Otomatik ayarlama (PyTorch içinde `mode='max-autotune'`; XLA içinde yerleşiktir) derleme zamanında birden fazla matris çarpımı karolamasını kıyaslayarak daha uzun başlangıç derlemesi karşılığında daha hızlı adımlar elde eder (:numref:`subsec_comp-wholestep`).

<!--en:6f6ab4d5-->
### Eğitimde Çekirdek Yeniden Oynatma

<!--en:578fa2da-->
Kaydedilmiş bir CUDA çizgesi şekilleri ve bellek adreslerini sabitler (:numref:`subsec_comp-overhead`). `mode='reduce-overhead'` arkasındaki CUDA çizge ağaçları paylaşılan bir bellek havuzunda şekil başına ileri ve geri geçişleri bir kez kaydeder. Adımlar arasında tutulan tensörlerin (günlüğe kaydedilen bir kayıp gibi) kopyalanmadığı sürece bir sonraki yeniden oynatmada üzerine yazılır ve çalışma zamanı bir adım sınırını otomatik olarak algılayamadığında `torch.compiler.cudagraph_mark_step_begin` bunu açıkça işaretler.

<!--en:f418163a-->
### Dışa Aktarma ve Daha Eski Çizge Tasarımları

<!--en:5ae5488c-->
Yakalanan bir çizge Python dışında da çalışabilir: `torch.export` hiçbir çizge kesmesi olmadan tam bir çizgeyi katı biçimde yakalar ve derlenmiş bir JAX fonksiyonu mobil, web ve sunum çalışma ortamlarında devreye alınmak üzere StableHLO biçimine indirgenir. Theano :cite:`Bergstra.Breuleux.Bastien.ea.2010` ve TensorFlow 1 :cite:`Abadi.Barham.Chen.ea.2016` gibi daha eski çerçeveler kullanıcıların durağan sembolik çizgeleri açıkça kurmasını gerektiriyordu; izleyici derleyiciler ise aynı tam program çizgesini sıradan anında koddan geri kazanır :cite:`Frostig.Johnson.Leary.2018`.

<!--en:243c0297-->
## Bellek

<!--en:ea815006-->
### Daha Küçük Optimize Edici Durumu

<!--en:5899876d-->
Adam'ın iki moment tahmini :numref:`subsec_mp-anatomy` içindeki parametre başına 16 baytın 8 baytını kaplar. Bunları GPU'lar arasında parçalamak (:numref:`sec_sharding`) yerine 8 bit Adam :cite:`Dettmers.Lewis.Shleifer.ea.2022` doğruluk kaybı olmadan her iki momenti blok blok parametre başına 2 bayta nicemlerken, Adafactor :cite:`Shazeer.Stern.2018` birinci momenti atlar ve ikinci momenti satır ile sütun toplamlarına çarpanlarına ayırır.

<!--en:ed1ab25e-->
### Ana Bilgisayar Belleğine ve Diske Boşaltma

<!--en:11df9f73-->
Ana bilgisayar DRAM belleği GPU belleğinden bir büyüklük mertebesi daha geniş ve daha ucuzdur. ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` fp32 ana ağırlıklarını ve Adam momentlerini ana bilgisayar belleğinde tutar ve optimize edici güncellemesini CPU üzerinde çalıştırarak GPU üzerinde yalnızca 16 bit ağırlıkları ve gradyanları bırakır; ZeRO-Infinity :cite:`Rajbhandari.Ruwase.Rasley.ea.2021` ise boşaltmayı NVMe sürücülere genişletir.

<!--en:f5658cf5-->
### Neyin Yeniden Hesaplanacağını Seçme

<!--en:33201ec9-->
Yalnızca blok girdilerini saklamak (:numref:`subsec_mp-checkpointing`, :cite:`Chen.Xu.Zhang.ea.2016`) bir ödünleşim eğrisi üzerindeki tek bir noktadır. Binom kontrol noktası alma :cite:`Griewank.Walther.2008` bir zincirde saklanan sabit sayıda durum için yeniden hesaplamayı en aza indirir ve Checkmate :cite:`Jain.Jain.Nrusimha.ea.2020` genel hesaplama çizgelerini tamsayılı doğrusal programlamayla çözer. Modern derleyiciler de seçici yeniden hesaplamayı otomatik olarak (PyTorch içinde AOTAutograd minimum kesim bölümleyicisi) veya açık politikalar aracılığıyla (JAX içinde `jax.checkpoint_policies`) uygular.

<!--en:3062a30b-->
### Parçalanma ve Ön Ayırma

<!--en:ef607908-->
Tensör şekilleri adımlar arasında değiştiğinde PyTorch'un önbellekli ayırıcısı boş belleği bitişik olmayan parçalara ("ayrılmış ama tahsis edilmemiş") bölebilir; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` ayarlamak bölümlerin yerinde büyümesine izin verir. JAX'te varsayılan ayırıcı başlangıçta GPU belleğinin %75'ini önceden ayırır (`XLA_PYTHON_CLIENT_PREALLOCATE=false` ön ayırmayı devre dışı bırakır ve `XLA_PYTHON_CLIENT_ALLOCATOR=vmm` CUDA sanal bellek yönetimini kullanır).

<!--en:afbbe1cd-->
## İletişim ve Ölçek

<!--en:850e4cd9-->
### Halkanın Ötesindeki Toplu İletişim Algoritmaları

<!--en:7e0cc107-->
Halka tüm-indirgeme (:numref:`subsec_mg-ring`) taşınan toplam baytı en aza indirir, ancak $2(k-1)$ ardışık sıçrama alır. Ağaç algoritmaları sıçrama sayısını $\log_2 k$ ile ölçekler ve NCCL her cihaz birinde yaprak, diğerinde iç düğüm olacak biçimde tamamlayıcı iki ikili ağacı eşleştirir. $k$ ikinin bir kuvveti olduğunda özyinelemeli yarıya bölme ve ikiye katlama $2\log_2 k$ adımda halkanın bayt hacmine ulaşır :cite:`Thakur.Rabenseifner.Gropp.2005`.

<!--en:5f7128b4-->
### Parametre Sunucuları ve Eşzamansız Güncellemeler

<!--en:20c318c1-->
Toplu iletişim kütüphaneleri standart hale gelmeden önce dağıtık eğitim, eşzamansız güncellemeleri ve yerel SGD'yi :cite:`Stich.2019` destekleyerek parametre sunucuları :cite:`Dean.Corrado.Monga.ea.2012,Li.Andersen.Park.ea.2014` üzerinde gradyanları topluyordu. Bayat gradyanlar optimizasyon dinamiklerini değiştirdiği için yoğun modellerde artık eşzamanlı tüm-indirgeme/ZeRO (:cite:`Li.Zhao.Varma.ea.2020,Rajbhandari.Rasley.Ruwase.ea.2020`) standarttır; parametre sunucuları ise devasa seyrek öneri tablolarında yaygın olmayı sürdürür (:numref:`chap_recsys`).

<!--en:8defd137-->
### Paralellik Arayüzleri ve Tek Makinenin Ötesi

<!--en:186506b2-->
PyTorch her paralellik stratejisini bir cihaz ağı üzerinde birleştirilebilir bir API (`DistributedDataParallel`, `fully_shard`, `torch.distributed.tensor.parallel`, `torch.distributed.pipelining`) aracılığıyla sunarken, JAX bunların tümünü GSPMD / Shardy :cite:`Xu.Lee.Chen.ea.2021` ile derlenen adlandırılmış bir ağ üzerindeki dizi yerleşimleriyle bildirimsel olarak ifade eder. Çok düğümlü tensör, ardışık düzen ve uzman paralelliği [(:numref:`chap_lm_parallelism`)]{.content-visible when-profile="staging"} :cite:`shoeybi2019megatron,Narayanan.Shoeybi.Casper.ea.2021,Lepikhin.Lee.Xu.ea.2021`, fp8 eğitimi [(:numref:`sec_lm_low_precision`)]{.content-visible when-profile="staging"} :cite:`Micikevicius.Stosic.Burgess.ea.2022,Liu.Feng.Xue.ea.2024`, sürekli yığınlama ve PagedAttention [(:numref:`chap_lm_serving`)]{.content-visible when-profile="staging"} :cite:`Yu.Jeong.Kim.ea.2022,Kwon.Li.Zhuang.ea.2023` ile ağırlık nicemleme [(:numref:`chap_lm_compression`)]{.content-visible when-profile="staging"} konuları [şu anda hazırlık aşamasında olan Dil Modelleri kısmının konusudur]{.content-hidden when-profile="staging"}[Dil Modelleri kısmında geliştirilir]{.content-visible when-profile="staging"}.

<!--en:191246a0-->
[Tartışmalar](https://d2l.discourse.group/t/36854)
