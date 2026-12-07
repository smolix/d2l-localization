<!--en:412e09c0-->
# Uygulamada Veri Paralelliği

<!--en:0ee7f281-->
:numref:`sec_multi_gpu` içinde elle yazdığımız veri paralel döngü, LeNet modelini iki GPU üzerinde iki nedenden ötürü yavaşlatmıştı: Tek bir Python iş parçacığı çekirdekleri her iki GPU'ya sırayla sevk ediyordu ve son katmanların gradyanları çok daha erken hazır olmasına rağmen tüm-indirgeme işlemi bütün geri geçiş bitene kadar bekliyordu.

<!--en:b84b4541-->
Üretim düzeyindeki veri paralel araçlar bu iki darboğazı da ortadan kaldırır: Ya GPU başına bir ana bilgisayar süreci çalıştırır ya da tüm GPU'lar üzerinde parçalanmış tek bir program derler; ayrıca gradyanları *kovalar* (buckets) halinde gruplayarak geri geçiş sırasında her kova dolar dolmaz onun tüm-indirgeme işlemini başlatır. Gradyan alışverişinin ne kadarının geri geçiş hesaplamasının arkasına gizlenebileceğini sınamak için LeNet'ten $64 \times 64$ boyutlu Fashion-MNIST görüntüleri üzerindeki ResNet-18 modeline geçiyoruz (görüntü başına 2.2G çarp-topla, 45 MB boyutundaki gradyanının baytı başına ~300 eğitim FLOP'u; bu yük 256 görüntülük adım başına bir RTX 4090 kartını ~100 ms meşgul tutar). Paralel adımın ne hesapladığını tek adımlık bir kontrolle doğruluyor ve bir, iki ve dört GPU üzerindeki zayıf ile güçlü ölçeklemeyi maliyet modelimize karşı ölçüyoruz.

<!--en:607aceb6-->
## Üretim Düzeyinde Veri Paralelliği

<!--en:c7dc4357-->
### Yürütme Modeli

<!--en:ea6097a1-->
Modern her çerçeve, $k$ adet GPU'yu iki *tek program, çoklu veri* (SPMD) tasarımından biriyle sürer:

<!--en:88ca6568-->
1. **Çoklu süreç ($k$ kopya + toplu iletişim kütüphanesi):** Bir başlatıcı, her GPU için bir tane olmak üzere $\{0, \ldots, k-1\}$ kümesinde kendi sıra numarasına ve kendi CPU iş parçacığına sahip $k$ bağımsız Python süreci başlatır; bu süreçler gradyanları NCCL üzerinden eşzamanlar. Her sürecin içinde herhangi bir Python kodu çalışabilir.

<!--en:491cd6bd-->
2. **Derleyici bölümlü tek program:** Kullanıcı tek aygıtlık bir adım yazar ve girdilerinin bir aygıt örgüsü üzerindeki parçalanmasını belirtir; derleyici hesaplamayı bölümler, toplu iletişim işlemlerini kendiliğinden ekler ve zamanlar :cite:`Xu.Lee.Chen.ea.2021`.

<!--en:ced4e3e3-->
PyTorch çoklu süreç tasarımını kullanır: `torchrun` aracı $k$ süreç başlatır ve `DistributedDataParallel` (DDP) modeli sarar. Bir not defteri tek bir süreç olduğundan `torchrun` yardımcımız bağımsız bir betiği geçici bir dosyaya yazar, `torchrun --standalone --nproc-per-node=k` komutunu çalıştırır ve her sıranın JSON çıktısını ayrıştırır.

<!--en:db9b0d11-->
JAX derleyici bölümlü tasarımı kullanır: `nnx.jit` tek aygıtlık bir eğitim adımını derler ve çoğaltılmış parametreleri (`P()`) yığın ekseninde parçalanmış bir girdiyle (`P('data')`) yan yana koymak, Shardy/GSPMD bölümleyicisinin gradyan tüm-indirgeme işlemini otomatik olarak eklemesini sağlar.

<!--en:f7aad6d2-->
### İletişimi Geri Geçişle Örtüştürme

<!--en:d27667dd-->
Üretim çerçeveleri gradyanları ters katman sırasıyla (geri yayılımın ürettiği sırayla) birkaç on megabaytlık *kovalara* doldurur ve her kovanın son gradyanı hazır olur olmaz eşzamansız tüm-indirgeme işlemini başlatır :cite:`Li.Zhao.Varma.ea.2020` (:numref:`fig_ddp_overlap`).

<!--en:363b5d96-->
![Üstte: Tüm-indirgeme bütün geri geçişin bitmesini bekler. Altta: Gradyanlar kovalar halinde gruplanır ve geri geçiş her kovayı üretir üretmez o kovanın tüm-indirgeme işlemi başlar. Geri geçiş bittikten sonra yalnızca son kova çalışır; önceki kovalar ancak her tüm-indirgeme işlemi geri geçiş hâlâ sürerken tamamlanırsa gizlenir.](../img/mdl-perf-ddp-overlap.svg)

<!--en:05f02a8e-->
Kova boyutu, çağrı başına gecikme $\alpha$ ile örtüşme arasında bir ödünleşim kurar: Çok küçük kovalar $\alpha$ bedelini defalarca öderken tek bir dev kova geri geçiş bitene kadar başlayamaz. İdeal örtüşme *kova modeli* altında, GPU'lar arası bağlantıların bir sonraki kova dolmadan her kovayı bitirecek kadar hızlı olduğu ve iletişimin eşzamanlı çalışan geri geçiş çekirdeklerini yavaşlatmadığı varsayıldığında, sonuncusu hariç her kova geri geçişin arkasına gizlenir.

<!--en:7d28b52b-->
DDP ilk kovayı 1 MiB sınırında, sonraki kovaları ise 25 MiB sınırında (`bucket_cap_mb`) kapatır. ResNet-18 modelinin 45 MB büyüklüğündeki gradyanları için DDP ~9, 26 ve 9 MB boyutlarında üç kova oluşturur (son 9 MB kova en son hesaplanan ilk katmanları tutar).

<!--en:3af6d37e-->
XLA, gradyan tüm-indirgemelerini 30 MiB eşiğine (`--xla_gpu_all_reduce_combine_threshold_bytes`) kadar birleştirir ve ResNet-18 modelinin 45 MB gradyanını geri geçiş hesaplamasıyla eşzamanlı zamanlanan iki adet eşzamansız `all-reduce-start` / `all-reduce-done` çifti halinde paketler.

<!--en:c6d66c16-->
### Eğitim Adımı

<!--en:98c1ff7a-->
:numref:`sec_resnet` içindeki küçük görüntülü ResNet-18 modelini (:numref:`chap_cv` için `#@save` ile kaydedilmiştir) tanımlıyor ve $S$ gradyan baytlarını (fp32 biçiminde 45 MB) sayıyoruz:

<!--en:c4b82ea0-->
Ardından Fashion-MNIST veri kümesini yüklüyor ve ResNet-18 modelinin `num_params` parametre sayısını ve fp32 gradyan hacmi olan `S` değerini hesaplıyoruz:

<!--en:3b6eb283-->
Ayrıca DDP'nin tüm-indirgemeleri başlatmadan önce paketlediği ters sıralı 1 MiB ve 25 MiB gradyan kovalarını (`buckets`) hesaplıyoruz.

<!--en:2a8c1699-->
Şimdi $64 \times 64$ boyutlu Fashion-MNIST görüntüleri üzerindeki veri paralel eğitim adımını tanımlıyoruz:

<!--en:bbdb1767-->
`TRAIN_DDP`, `resnet18` modelini `DDP` ile sarar ve süreçler genelinde `train_step` süresini ölçer (isteğe bağlı `model.no_sync()` ve çekirdek profillemeyle).

<!--en:45b09c1b-->
`setup`, modeli ve veri kümesini
`'data'` örgüsü boyunca çoğaltır; `train_step` ise parçalanmış `idx` mini yığın indisleri üzerinde JIT ile derlenmiş bir SGD güncellemesi çalıştırır.

<!--en:6b9ff784-->
### Tek Adımlık Kontrol

<!--en:9588c6d3-->
LeNet'in aksine ResNet-18, her kanalı kendi mini yığın ortalaması ve varyansıyla normalleştiren yığın normalleştirme (:numref:`sec_batch_norm`) içerir. 256 örneklik bir mini yığın iki GPU arasında bölündüğünde her GPU kendi 128 örneklik parça istatistikleriyle mi normalleştirme yapar (tek GPU üzerinde iki adet 128 örneklik mikro yığında gradyan biriktirmeyle eşleşerek), yoksa GPU'lar kartlar arasında küresel 256 örneklik istatistikleri mi eşzamanlar? İki GPU'lu güncellemeyi her iki tek GPU referansına karşı sınayalım.

<!--en:3f4081f7-->
Varsayılan olarak PyTorch DDP, her GPU'nun parçasını yerel parça bazlı istatistiklerle normalleştirir; biriktirilmiş iki yarım yığınla ~$10^{-7}$ mertebesinde eşleşirken tam yığın istatistiklerinden yüzde birkaç oranında ayrılır (`nn.SyncBatchNorm` yapısına dönüştürmek ek toplu iletişimler pahasına küresel istatistikleri eşzamanlar; Alıştırma :exref:`ex_mgp-syncbn`).

<!--en:e698ab3f-->
Yığın ekseni `Auto` modunda
`'data'` örgü ekseni boyunca parçalandığından XLA bölümleyicisi yığın normalleştirme ortalama ve varyanslarını tüm mini yığın genelinde küresel olarak hesaplar; böylece tek GPU'lu 256 örneklik adımla eşleşir ve iki büyük gradyan arabelleğinin yanına kanal bazlı yığın normalleştirme istatistikleri için küçük tüm-indirgemeler ekler:

<!--en:18691108-->
`train_step` fonksiyonunu çoklu GPU örgüsü üzerinde derleyip `allreduce_megabytes` uygulamak, kanal bazlı küçük yığın normalleştirme tüm-indirgemelerinin yanında iki büyük gradyan tüm-indirgemesini (`big`, son arabellek `last_bucket` olarak kaydedilir) ortaya çıkarır:

<!--en:f42cdf9b-->
## Dört GPU Üzerinde Ölçekleme

<!--en:273845bf-->
Şimdi $k \in \{1, 2, 4\}$ GPU boyunca zayıf ölçeklemeyi (GPU başına 256 örnek) ve güçlü ölçeklemeyi (küresel olarak 512 örnek) ölçüyoruz.

<!--en:f437de37-->
Önce NCCL üzerinden yalın bir 256 MB tüm-indirgeme üzerinde $\beta_\textrm{link}$ değerini ölçüyor ve zayıf ölçekleme altında açıkta kalan iletişim süresi $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ için iki tahmini karşılaştırıyoruz:

<!--en:e9dfabbd-->
1. **Örtüşmesiz:** $S = 45$ MB boyutundaki halka tüm-indirgemenin tamamı açıkta kalır ($\frac{2(k-1)}{k} S \beta_\textrm{link}$).

<!--en:0fb0c95f-->
2. **Tam kova örtüşmesi:** Geri geçiş bittikten sonra yalnızca son kova/arabellek ($last\_bucket$) açıkta kalır.

<!--en:bf36961e-->
`allreduce_beta()` çağrısı ölçülen bağlantı maliyeti `beta_link` değerini verir; buradan hem örtüşmesiz ($2(k-1)S\beta_\textrm{link}/k$) hem de tam örtüşmeli (`last_bucket`) modeller altında $k \in \{2, 4\}$ GPU için `exposed[k]` süresini hesaplıyoruz:

<!--en:b6403425-->
Şimdi $k \in \{1, 2, 4\}$ GPU boyunca GPU başına 256 örnekte (`step_time(k, 256)`) zayıf ölçeklemeyi kıyaslıyor ve ölçülen iş hacmini, ölçekleme verimliliğini ve açıkta kalan `weak[k] - weak[1]` ek yükünü her iki tahminle karşılaştırıyoruz:

<!--en:fabf84c6-->
~2.4 GB/s veri yolu bant genişliğinde 45 MB boyutundaki örtüşmesiz bir tüm-indirgeme iki GPU üzerinde ~18 ms, dört GPU üzerinde ~28 ms sürer. Zayıf ölçekleme ölçümlerimizde dört GPU, tek bir GPU'nun iş hacminin $3.1\text{--}3.3\times$ katına ulaşır (%77–83 ölçekleme verimliliği); bu sonuç *örtüşmesiz* tahminle yakından uyuşurken tam örtüşmeli kova tahmininin oldukça gerisinde kalır.

<!--en:8c2f51ca-->
Güçlü ölçekleme altında (512 örneklik sabit küresel yığın; iletişim hacmi sabit kalırken $k$ adet GPU'nun her biri $512/k$ örnek işler) verimlilik $k = 4$ düzeyinde daha da düşer:

<!--en:b5d509d0-->
### Kova Modelinin Varsayımları

<!--en:4ca093b8-->
Örtüşme neden iletişimin bu kadar azını gizleyebildi? Kova modeli şu üç varsayıma dayanır: (1) Her kovanın tüm-indirgeme işlemi geri geçiş sırasında başlar, (2) NCCL yalın kıyaslama hızında çalışır ve (3) NCCL yanlarında çalışırken geri geçiş hesaplama çekirdekleri yavaşlamaz. GPU 0 aygıtını üç yapılandırmada (1 GPU, iletişimsiz 2 GPU ve iletişimli 2 GPU) profillemek bu üç varsayımı da sınar:

<!--en:beb7c03b-->
`profile_step` fonksiyonunu GPU başına $b = 256$ örnekte bu üç yapılandırma (tek GPU, gradyan eşzamanlamasız iki GPU ve tüm-indirgemeli iki GPU) boyunca çalıştırmak, duvar saati adım süresini aygıt hesaplama süresi ile NCCL çekirdek süresine ayırır:

<!--en:6292a865-->
İletişimsiz iki GPU, tek bir GPU ile bire bir aynı hızda adım atar ve NCCL çekirdekleri 20–22 ms boyunca çalışır (18 ms yalın kıyaslamayla uyumludur). Çöken şey üçüncü varsayımdır: **NCCL geri geçişle eşzamanlı çalıştığında hesaplama çekirdeklerinin kendileri 8–13 ms yavaşlar**. Eşler arası (peer-to-peer) erişimi olmayan GPU'larda NCCL, verileri kendi GPU SM çekirdeklerini kullanarak ana bilgisayar belleği üzerinden kopyalar; bu çekirdekler, aksi halde geri geçişin kullanacağı akış çoklu işlemcilerini (SM) ve bellek bant genişliğini işgal eder.

<!--en:44901085-->
Belgelenmemiş bir NCCL bayrağı (`NCCL_SHM_USE_CUDA_MEMCPY=1`, NCCL 2.28–2.30 sürümlerinde mevcuttur) yalın mikro kıyaslamalarda bu ana bilgisayar belleği kopyalarını GPU'nun DMA kopyalama motorlarına devredebilir:

<!--en:deda2485-->
Aynı bayrak, tüm-indirgemeler geri geçiş hesaplamasıyla örtüştüğünde DDP'yi kilitlenmeye (deadlock) sokar.

<!--en:e5ef6ff2-->
NVLink ile bağlı veri merkezi GPU'larında (yön başına 450–900 GB/s, :numref:`subsec_hw-interconnects`), ResNet-18 modelinin 45 MB tüm-indirgemesi bir milisaniyenin çok altında tamamlanır ve doğrusala yakın ölçekleme sağlar. Bununla birlikte ideal ölçeklemede dahi veri paralelliği $16N$ baytlık parametre ve optimize edici durumunun tamamını her kartta çoğaltır; :numref:`sec_sharding` bu durumu GPU'lar arasında bölümler.

<!--en:30ac03ff-->
## Özet

<!--en:36948aa3-->
Üretim düzeyinde veri paralelliği, gradyanları 25–30 MiB boyutlu kovalar halinde gruplayıp tüm-indirgemeleri geri geçişle örtüştürerek $k$ adet GPU'yu ya NCCL üzerinden eşzamanlanan $k$ bağımsız süreçle ya da derleyici bölümlü tek bir programla sürer. Tek GPU referanslarına karşı yapılan tek adımlık kontrol, yığın normalleştirmenin parça bazlı istatistikleri mi yoksa ek toplu iletişimler aracılığıyla küresel istatistikleri mi kullandığını ortaya çıkarır. Dört RTX 4090 kartımızda (2.4 GB/s veri yolu bant genişliğinde ana bilgisayar belleği üzerinden iletişim kurarak) dört GPU, zayıf ölçekleme altında tek GPU iş hacminin $3.1\text{--}3.3\times$ katını sunar ve çekirdek profilleme, ana bilgisayar aşamalı NCCL çekirdeklerinden kaynaklanan SM çekişmesinin iletişimi geri geçiş hesaplamasıyla örtüştürmekten kazanılan sürenin büyük bölümünü geri aldığını gösterir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:7e19e56e-->
1. [code] **Veriyi bölme.** `TRAIN_DDP` içinde sıra $r$, paylaşımlı bir rastgele permütasyondan $s$ adımında $(sk + r)b$ konumundan başlayan dilimi alır.
    1. Her sürecin aynı $b$ örneği alması için bu kaymadan `rank` terimini çıkarın. $k = 2$ durumunda `step_time` süresinin ve ortalaması alınmış gradyanın nasıl davranacağını tahmin edin ve her sırada bir mini yığın sağlama toplamı yazdırarak doğrulayın.
    1. Kaymayı geri yükleyin fakat her sıraya farklı bir rastgele tohum verin. Mini yığın bölünmesinin hangi özelliği kaybolur?
    1. İlk adımda sıralar arasındaki özdeş veri parçalarını yakalayan hafif bir çalışma zamanı doğrulaması önerin.

<!--en:3de9337c-->
1. [code] **Veriyi bölme.** `minibatches` içinde indisler `P('data')` ile yerleştirilir.
    1. Her GPU'nun tüm indisleri alması için bunları bunun yerine `P()` ile yerleştirin. Derlenmiş `train_step` fonksiyonunun hangi toplu iletişimleri içereceğini ve `step_time(2, 256)` ile `step_time(1, 256)` değerlerinin nasıl karşılaştırılacağını tahmin edin, ardından ikisini de kontrol edin.
    1. `P('data')` yerleşimini geri yükleyin ve görüntü yüksekliğini GPU'lar arasında bölmek üzere `train_step` içinde `X[idx]` ifadesini
       `NamedSharding(mesh, P(None, 'data'))` ile kısıtlayın. $3 \times 3$ boyutlu bir evrişim için komşu GPU'lar hangi sınır değerlerini alışveriş etmelidir ve derlenmiş HLO içinde hangi toplu iletişim görünür?

<!--en:77f4c861-->
2. **Zayıf ölçekleme dışdeğerlemesi.** $k$ GPU üzerindeki bir adımın tek GPU süresi $t_1$ artı $2(k-1)S/k$ halka trafiğiyle orantılı açıkta kalan iletişim kadar sürdüğünü varsayın.
    1. Zayıf ölçekleme verimliliği $E(k) = t_1 / t_{\textrm{step}}(k)$ ifadesini tek bir sabit cinsinden yazın, ölçülen $E(2)$ üzerinde kalibre edin ve $E(4)$ tahminini :numref:`subsec_mgp-scaling` içindeki ölçülen değerle karşılaştırın.
    1. GPU başına 256 örneklik $a$ mikro yığın üzerinde gradyan biriktirme yapıldığında (yalnızca son mikro yığında iletişim kurularak), $E(4)$ değerini %95 seviyesine çıkaran en küçük $a$ tam sayısını bulun ve küresel yığın boyutunun nasıl değiştiğini belirtin.

<!--en:553c3576-->
3. [code] **Kova boyutu.** ● Süresi $t_b$ olan bir geri geçişin $n$ eşit kovayı $i\,t_b/n$ ($i = 1, \ldots, n$) anlarında serbest bıraktığını ve $\tau = S\,\beta_\textrm{link}$ olmak üzere her kovanın tüm-indirgeme işleminin ardışık olarak $\alpha + \tau/n$ sürdüğünü varsayarak kova örtüşmesini (:numref:`fig_ddp_overlap`) modelleyin.
    1. Geri geçiş bittikten sonra açıkta kalan iletişimin
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       olduğunu gösterin ve $\tau < t_b$ ile $\tau > t_b$ durumlarında en uygun $n$ değerini bulun.
    1. $k = 2$ durumunda `DDP` içindeki `bucket_cap_mb` değerini 1 MB ile 100 MB arasında tarayın ve ölçülen açıkta kalan iletişimi modelle karşılaştırın.
   :exlabel:`ex_mgp-buckets`

<!--en:bf6b432e-->
4. [code] **Eşzamanlı yığın normalleştirme.** ● :numref:`subsec_mgp-production` içindeki tek adımlık kontrol, DDP'nin varsayılan olarak her parçayı yerel istatistiklerle normalleştirdiğini göstermişti.
    1. `CHECK_DDP` içindeki `model` nesnesini `DDP` ile sarmadan önce `nn.SyncBatchNorm.convert_sync_batchnorm` ile dönüştürün ve kontrolü tekrarlayın. Artık hangi tek GPU referansıyla eşleşiyor?
    1. `SyncBatchNorm` katmanının adım başına eklediği fazladan toplu iletişimleri sayın, $k = 2$ ve $k = 4$ için `step_time` süresini ölçün ve bunların süresinin neden bayt hacimleri çarpı $\beta_\textrm{link}$ değerini aştığını açıklayın.
   :exlabel:`ex_mgp-syncbn`

<!--en:8e21cfd8-->
3. [code] **Kova boyutu.** ● Süresi $t_b$ olan bir geri geçişin $n$ eşit kovayı $i\,t_b/n$ ($i = 1, \ldots, n$) anlarında serbest bıraktığını ve $\tau = S\,\beta_\textrm{link}$ olmak üzere her kovanın tüm-indirgeme işleminin ardışık olarak $\alpha + \tau/n$ sürdüğünü varsayarak kova örtüşmesini (:numref:`fig_ddp_overlap`) modelleyin.
    1. Geri geçiş bittikten sonra açıkta kalan iletişimin
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       olduğunu gösterin ve $\tau < t_b$ ile $\tau > t_b$ durumlarında en uygun $n$ değerini bulun.
    1. Temiz süreçlerde `--xla_gpu_all_reduce_combine_threshold_bytes` bayrağını 1 MB ile 100 MB arasında tarayın, oluşan gradyan tüm-indirgemelerini sayın ve ölçülen açıkta kalan iletişimi modelle karşılaştırın.
   :exlabel:`ex_mgp-buckets`

<!--en:20d756af-->
4. [code] **Yığın normalleştirme istatistikleri.** ● `Auto` örgü eksenleriyle `nnx.jit` altında yığın normalleştirme tüm GPU'lar genelinde küresel istatistikler hesaplar.
    1. `allreduce_megabytes(compiled)` çıktısındaki 74 küçük tüm-indirgemeyi `resnet18` içindeki `BatchNorm` katmanı sayısından ve ileri ile geri geçişlerden yola çıkarak açıklayın.
    1. `BatchNorm` katmanının yığın istatistikleri yerine hareketli ortalamaları kullanması için derlemeden önce `model.eval()` çağırın, küçük tüm-indirgemelerin kaybolduğunu doğrulayın ve $k = 1, 2, 4$ için ne kadar adım süresi harcadıklarını ölçün.
   :exlabel:`ex_mgp-syncbn`

<!--en:423a7b67-->
[Tartışmalar](https://d2l.discourse.group/t/36792)

<!--en:3f48dac5-->
Uygulamada dağıtık veri paralelliği (DDP): kovalama ve örtüşme<br>**çoklu süreç ve derleyici SPMD · gradyan kovalama · geri geçiş örtüşmesi · BatchNorm semantiği · ölçekleme ve SM çekişmesi**

<!--en:c39f4f82-->
::: {.slide title="Küçük LeNet'ten Hesaplama Yoğun ResNet-18'e" only="pytorch"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:26271afe-->
- **LeNet §{sec_multi_gpu} içinde neden takıldı:** Tek bir Python iş parçacığı her iki GPU'ya sırayla sevk yaptı ($k \cdot h_{\textrm{step}}$) ve tüm-indirgeme `backward()` bitene kadar bekledi.

<!--en:766d3bf2-->
- **Üretim DDP çözümleri:** **GPU başına 1 süreç** (`torchrun`) başlatır ve kovalanmış tüm-indirgemeleri `backward()` *sırasında* ateşler.

<!--en:6fb6c76f-->
- **ResNet-18 kıyaslaması ($64 \times 64$, $b=256$):** $11.2\text{M}$ parametre ($S = 45\text{ MB}$) boyunca her RTX 4090 kartını $\sim 100\text{ ms/step}$ meşgul tutarak gerçek iletişim örtüşmesini açığa çıkarır.

<!--en:baf56e1b-->
::: {.slide title="Küçük LeNet'ten Hesaplama Yoğun ResNet-18'e" only="jax"}

<!--en:e02fdbdc-2-->
[Motivasyon]{.kicker}

<!--en:26271afe-2-->
- **LeNet §{sec_multi_gpu} içinde neden takıldı:** Tek bir Python iş parçacığı her iki GPU'ya sırayla sevk yaptı ($k \cdot h_{\textrm{step}}$) ve tüm-indirgeme `backward()` bitene kadar bekledi.

<!--en:01ea7f28-->
- **Derlenmiş veri paralel çözüm:** XLA'nın eklediği tüm-indirgemeleri geri geçiş *sırasında* çalışan **1 çoklu GPU programı** (`jax.jit`) derler.

<!--en:6fb6c76f-2-->
- **ResNet-18 kıyaslaması ($64 \times 64$, $b=256$):** $11.2\text{M}$ parametre ($S = 45\text{ MB}$) boyunca her RTX 4090 kartını $\sim 100\text{ ms/step}$ meşgul tutarak gerçek iletişim örtüşmesini açığa çıkarır.

<!--en:b26faf98-->
::: {.slide title="Çoklu Süreçli SPMD: GPU Başına Bir Python Süreci" only="pytorch"}

<!--en:728ab2d9-->
[Yürütme Modelleri]{.kicker}

<!--en:e8d87c33-->
- **Çoklu süreçli SPMD (`torchrun` + `DDP`):** $k$ bağımsız Python süreci (GPU başına 1 süreç) başlatır; autograd kancaları `backward()` sırasında eşzamansız NCCL kova tüm-indirgemelerini ateşler.

<!--en:39fdb034-->
::: {.slide title="Derleyici Bölümlü SPMD: k GPU İçin Tek Program" only="jax"}

<!--en:728ab2d9-2-->
[Yürütme Modelleri]{.kicker}

<!--en:104e3863-->
- **Derleyici bölümlü SPMD (`jax.jit` + `Mesh`):** Tek bir süreç `NamedSharding` ile etiketlenmiş tek aygıtlık bir fonksiyonu izler; XLA (GSPMD/Shardy), HLO içinde NCCL toplu iletişimlerini ekler ve örtüştürür.

<!--en:d99e3656-->
::: {.slide title="Üretim DDP'si Elle Yazılan Döngüyü Nasıl Düzeltir?" only="pytorch"}

<!--en:88567b84-->
[PyTorch DDP]{.kicker}

<!--en:12285187-->
- **Paralel ana bilgisayar sevki ($1 \cdot h_{\textrm{step}}$):** $k$ adet `torchrun` sırasının her biri kendi GPU'sunu eşzamanlı sürerek $k \cdot h_{\textrm{step}}$ tek iş parçacığı darboğazını ortadan kaldırır.

<!--en:5ef8f6b9-->
- **Halka/ağaç NCCL toplu iletişimleri:** Merkez darboğazlı $O(kS)$ yıldız topla/dağıt yapısını bant genişliği açısından en uygun $\frac{2(k-1)}{k}S$ NCCL toplu iletişimleriyle değiştirir.

<!--en:24610f06-->
- **Ardışık düzenli geri geçiş kancaları:** Önceki katmanlar hâlâ geri yayılım yaparken $25\text{ MiB}$ ters sıralı kovalar üzerinde eşzamansız tüm-indirgemeler başlatır.

<!--en:227417f6-->
::: {.slide title="Derleyici Bölümlemesi Veri Paralelliğini Nasıl Otomatikleştirir?" only="jax"}

<!--en:d7ab51d6-->
[JAX Parçalı JIT]{.kicker}

<!--en:f007d007-->
- **Tek aygıtlık kullanıcı kodu:** Elle `shard_map`, `ravel_pytree` veya `lax.psum` yazmadan standart bir `train_step(model, opt, X, y, idx)` fonksiyonu yazarsınız.

<!--en:02f501bb-->
- **Otomatik toplu iletişim sentezi:** Ağırlıkları çoğaltılmış (`P()`) ve yığın indislerini parçalanmış (`P('data')`) olarak işaretlemek, XLA'ya gradyan tüm-indirgemelerini kendiliğinden eklemesini söyler.

<!--en:24644b2a-->
- **30 MiB eşzamansız birleştirme:** XLA, tüm-indirgemeleri $30\text{ MiB}$ sınırına kadar birleştirir ve geri geçiş hesaplamasını `all-reduce-start` ile `all-reduce-done` arasına zamanlar.

<!--en:51ec55b7-->
::: {.slide title="torchrun ve DDP ile GPU Başına Bir Süreç" only="pytorch"}

<!--en:923104f1-->
[Çoklu Süreç İş Akışı]{.kicker}

<!--en:dd16d8cb-->
`torchrun --standalone --nproc-per-node=k` komutu $k$ süreç başlatır; her biri `LOCAL_RANK` üzerinden kendi GPU'suna bağlanır ve modeli `DDP` ile sarar:

<!--en:43426f53-->
DDP, kurulum anında başlangıç parametrelerini ve arabelleklerini sıra $0$ üzerinden yayınlar ve `backward()` sırasında kovalanmış NCCL tüm-indirgemelerini ateşlemek üzere her parametreye autograd kancaları kaydeder.

<!--en:627c56f7-->
::: {.slide title="NamedSharding ile Bildirimsel Örgü Yerleşimi" only="jax"}

<!--en:081419f0-->
[Örgü Parçalama İş Akışı]{.kicker}

<!--en:966ce62e-->
JAX içinde `train_step` fonksiyonunu tek bir GPU için yazar gibi yazar, modeli çoğaltır (`P()`) ve mini yığın indislerini (`P('data')`) bir `Auto` örgüsü boyunca parçalarız:

<!--en:ae45aa85-->
`model` çoğaltılmış (`P()`) ve `idx` parçalanmış (`P('data')`) olduğundan ortalama kaybın
`'data'` üzerinden türevini almak, güncellenen parametreleri çoğaltılmış halde tutmak için
`'data'` boyunca otomatik olarak bir tüm-indirgeme gerektirir.

<!--en:fe5a93a6-->
::: {.slide title="Kovalanmış Tüm-İndirgemeleri Geri Yayılımla Örtüştürme"}

<!--en:be09af21-->
[İletişim Örtüşmesi]{.kicker}

<!--en:6fbdd9fc-->
- **Ters sıralı gradyan üretimi:** Geri yayılım, gradyanları son çıktı katmanından ilk girdi katmanına doğru hesaplar.

<!--en:49953467-->
- **İletişim ve hesaplamayı ardışık düzene sokma:** Gradyanları ters parametre sırasıyla $25\text{--}30\text{ MiB}$ boyutlu **kovalara** doldurmak, önceki katmanlar hâlâ geri yayılım yaparken her kovanın tüm-indirgeme işleminin ayrı bir iletişim akışında çalışmasını sağlar.

<!--en:5efbf928-->
::: {.slide title="Kova Boyutu Ödünleşimi ve İdeal Kova Modeli"}

<!--en:e65677b7-->
[Kova Modeli]{.kicker}

<!--en:d9fba47b-->
- **Çok küçük kovalar ($c \gg 1$) ve 1 dev kova ($c = 1$):** Çok küçük kovalar $c\alpha$ gecikmesini onlarca kez öder; tek bir dev kova ise bütün geri geçiş bitene kadar bekler.

<!--en:1253f937-->
- **25–30 MiB en uygun nokta:** İdeal örtüşme altında (hızlı bağlantılar, sıfır SM çekişmesi), son kova $S_{\textrm{last}}$ dışındaki her kova geri yayılımın arkasına gizlenir.

<!--en:0ca0117e-->
::: {.slide title="PyTorch DDP İçinde Ters Sıralı Kovalama (1 ve 25 MiB)" only="pytorch"}

<!--en:976c295c-->
[DDP Kovaları]{.kicker}

<!--en:1a6f49c1-->
PyTorch DDP ilk kovayı $1\text{ MiB}$ sınırında (böylece iletişim neredeyse anında başlar) ve sonraki kovaları `bucket_cap_mb = 25` ($25\text{ MiB} = 26.2\text{ MB}$) sınırında kapatır:

<!--en:d6d59017-->
- **ResNet-18 kova yerleşimi (toplam $S = 44.7\text{ MB}$):** `reversed(list(net.parameters()))` üzerinde yürümek **$9.5\text{ MB}$, $26.5\text{ MB}$ ve $8.7\text{ MB}$** boyutlarında üç kova oluşturur ($9.4\text{ MB}$ boyutundaki tek bir son aşama `Conv2d` ağırlık tensörü ilk $1\text{ MiB}$ sınırını tek başına aşar).

<!--en:713a9638-->
- **İdeal örtüşme tahmini:** İlk iki kova ($9.5$ ve $26.5\text{ MB}$) geri yayılımın arkasında biterse yalnızca en son hesaplanan ilk katmanları tutan son **$S_{\textrm{last}} = 8.7\text{ MB}$** kova açıkta kalır ve açıkta kalan iletişimi **$5\times$** azaltır.

<!--en:d6ce97df-->
::: {.slide title="XLA İçinde Eşzamansız Tüm-İndirgeme Birleştirme (30 MiB)" only="jax"}

<!--en:d3936478-->
[XLA Toplu İletişim Birleştirme]{.kicker}

<!--en:22148851-->
JAX içinde XLA derleyicisinin `all-reduce-combiner` geçişi, gradyan tüm-indirgemelerini $30\text{ MiB}$ eşiğine (`--xla_gpu_all_reduce_combine_threshold_bytes`) kadar birleştirir:

<!--en:5c9d7cd5-->
- **ResNet-18 arabellek yerleşimi (toplam $S = 44.7\text{ MB}$):** XLA, parametre gradyanlarını **$25.8\text{ MB}$** ve **$18.9\text{ MB}$** büyüklüğünde iki eşzamansız `all-reduce-start` / `all-reduce-done` çiftine paketler ve geri geçiş evrişimlerini `start` ile `done` arasına zamanlar.

<!--en:3db25691-->
- **İdeal örtüşme tahmini:** İlk $25.8\text{ MB}$ arabellek önceki katmanlar geri yayılım yaparken tamamlanırsa geri geçiş hesaplaması bittikten sonra yalnızca son **$S_{\textrm{last}} = 18.9\text{ MB}$** arabellek açıkta kalır.

<!--en:95737bc5-->
::: {.slide title="Tek Adımlık Kontrol: PyTorch DDP İçinde Parça Bazlı BatchNorm" only="pytorch"}

<!--en:f43a71ed-->
[BatchNorm Semantiği]{.kicker}

<!--en:59d1fba6-->
LeNet'in aksine ResNet-18, `BatchNorm2d` katmanları içerir. $256$ görüntü üzerindeki tek bir 2 GPU'lu DDP adımını (a) $256$ görüntünün tamamı üzerinde tek GPU ve (b) $128$ görüntülük iki yarıyı biriktiren tek GPU ile karşılaştırmak `BatchNorm2d` katmanının ne hesapladığını gösterir:

<!--en:2ee742e6-->
- **Varsayılan olarak yerel parça bazlı istatistikler:** PyTorch DDP her GPU'nun $128$ görüntülük parçasını **kendi yerel ortalama ve varyansıyla** normalleştirir; biriktirilmiş iki yarım yığınla $10^{-7}$ hassasiyetle eşleşirken küresel 256 görüntülük BatchNorm hesabından güncellemenin $\sim 6\%$ kadarı sapar.

<!--en:fda4ab83-->
::: {.slide title="Tek Adımlık Kontrol: JAX Auto Örgüsünde Küresel BatchNorm" only="jax"}

<!--en:f43a71ed-2-->
[BatchNorm Semantiği]{.kicker}

<!--en:fdb3a971-->
$256$ görüntü üzerindeki tek bir 2 GPU'lu `nnx.jit` adımını (a) $256$ görüntünün tamamı üzerinde tek GPU ve (b) $128$ görüntülük iki yarıyı biriktiren tek GPU ile karşılaştırmak BatchNorm katmanının hangi istatistikleri kullandığını gösterir:

<!--en:fcdbcc9f-->
- **`Auto` parçalama altında küresel yığın istatistikleri:** Yığın boyutu `AxisType.Auto` modunda
  `'data'` boyunca parçalandığından XLA, BatchNorm ortalama ve varyans indirgemelerini **küresel olarak tüm GPU'lar** genelinde bölümler ve tek GPU'lu 256 görüntü güncellemesiyle yakından eşleşir (iki bağımsız yarıya karşı $1.7 \times 10^{-2}$ iken burada $\sim 10^{-5}$).

<!--en:8271517a-->
::: {.slide title="Yerel BatchNorm ve SyncBatchNorm Ödünleşimleri" only="pytorch"}

<!--en:6e5c7db9-->
[İstatistikleri Eşzamanlama]{.kicker}

<!--en:42b5f2ad-->
Parça bazlı BatchNorm ne zaman önem kazanır ve onu eşzamanlamanın maliyeti nedir?

<!--en:75a578c3-->
- **Yerel BatchNorm ne zaman iyi çalışır:** GPU başına parça boyutu $b = B/k$ büyük olduğunda ($b \ge 32\text{--}64$ görüntü/GPU), parça bazlı ortalama ve varyanslar düşük varyanslı tahminlerdir ve ileri geçişte iletişim engelinden kaçınır.

<!--en:c08b1a43-->
- **`nn.SyncBatchNorm` ne zaman gerekir:** Çok küçük GPU başı yığınlarla ($b = 1\text{--}4$ yüksek çözünürlüklü görüntü/GPU) yapılan nesne algılama veya bölütlemede yerel istatistikler aşırı gürültülüdür; `nn.SyncBatchNorm.convert_sync_batchnorm(model)` ileri ve geri geçişler sırasında **her BatchNorm katmanına** bir tüm-indirgeme ekler (gecikme sınırlı onlarca $\alpha$ eşzamanlama noktası getirir).

<!--en:4ce2697d-->
::: {.slide title="Derlenmiş HLO İçinde Üretilen Toplu İletişimleri İnceleme" only="jax"}

<!--en:8b56306d-->
[Derleyici Toplu İletişimleri]{.kicker}

<!--en:60128aae-->
Derlenmiş HLO metnini (`compiled.as_text()`) `allreduce_megabytes` ile ayrıştırmak hem birleştirilmiş iki gradyan arabelleğini hem de küresel BatchNorm indirgemelerini doğrular:

<!--en:fa62ed27-->
- **İki büyük arabellek + 74 küçük çağrı:** İki büyük tüm-indirgeme ($25.8\text{ MB}$ ve $18.9\text{ MB}$), $44.7\text{ MB}$ parametre gradyanını taşır; $74$ küçük tüm-indirgeme ise (toplam $0.10\text{ MB}$) ileri ve geri geçişlerdeki 20 BatchNorm katmanının tamamında kanal bazlı BatchNorm ortalamalarını, varyanslarını ve aktivasyon gradyanlarını eşzamanlar.

<!--en:535d16b0-->
::: {.slide title="Dağıtık Eğitimde Sessiz Veri Parçalama Hataları"}

<!--en:aa8e1c30-->
[Uygulama Tuzakları]{.kicker}

<!--en:155555e4-->
- **Hata 1 (sıralar arasında özdeş parçalar):** Dilim kaymasında `rank` değerini unutmak (veya indisleri `P()` ile yerleştirmek), $k$ adet GPU'nun tamamının bire bir aynı $b$ örnek üzerinde hesap yapmasına yol açarak $k-1$ GPU'yu boşa harcar.

<!--en:877cda21-->
- **Hata 2 (tohumlanmamış sıra bazlı karıştırmalar):** Bağımsız rastgele permütasyonlar dönemi bölümlemek yerine sıralar arasında örnekleri *yerine koyarak* örnekler.

<!--en:1c7303e5-->
- **Adım 1 savunması:** Dönem tohumunu paylaşırken mini yığın sağlama toplamlarının sıralar arasında farklı olduğunu doğrulayın.

<!--en:f9b47f8f-->
::: {.slide title="Açıkta Kalan İletişimi Sınırlama: Örtüşmesiz ve Kovalı"}

<!--en:f71d221d-->
[Kağıt Üzeri Tahminler]{.kicker}

<!--en:ac235475-->
Önce yalın bir $256\text{ MB}$ NCCL tüm-indirgemesi üzerinde $\beta_{\textrm{link}}$ değerini ölçüyoruz ($\sim 2.4\text{ GB/s}$ veri yolu bant genişliği veya $\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$) ve zayıf ölçekleme altında açıkta kalan iletişim süresi $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ için iki kuramsal sınırımızı hesaplıyoruz:

<!--en:d5005e2e-->
- **İki net tahmin:** Örtüşme olmadan açıkta kalan iletişim **$\sim 18\text{ ms}$** ($k=2$) ve **$\sim 28\text{ ms}$** ($k=4$) olmalıdır; ideal kova örtüşmesiyle yalnızca son kova/arabellek açıkta kalmalıdır ($k=2$ için **$4\text{--}8\text{ ms}$**, $k=4$ için **$5\text{--}12\text{ ms}$**).

<!--en:ff262940-->
::: {.slide title="Dört GPU Üzerinde Zayıf Ölçekleme: 3.1–3.3× İş Hacmi"}

<!--en:71a06e07-->
[Ölçülen Zayıf Ölçekleme]{.kicker}

<!--en:0b28927f-->
$k \in \{1, 2, 4\}$ GPU boyunca GPU başına yığın boyutunu $b = 256$ görüntü/GPU düzeyinde sabitlemek zayıf ölçekleme iş hacmini ve açıkta kalan $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ iletişimini ölçer:

<!--en:1a5b0948-->
Dört GPU **tek GPU iş hacminin $3.1\text{--}3.3\times$ katına** ulaşır ($77\text{--}83\%$ ölçekleme verimliliği) ve ölçülen açıkta kalan iletişim süresi ideal kova modeli yerine **örtüşmesiz tahminle** ($k=2$ için $\sim 18\text{ ms}$, $k=4$ için $\sim 28\text{ ms}$) örtüşür.

<!--en:c8950dcf-->
::: {.slide title="Dört GPU Üzerinde Güçlü Ölçekleme: Küçülen Hesaplama Payı"}

<!--en:e9389891-->
[Ölçülen Güçlü Ölçekleme]{.kicker}

<!--en:d16540a6-->
Sabit $B = 512$ küresel yığında (GPU başına $b = 512/k$), $k \in \{1, 2, 4\}$ için güçlü ölçekleme:

<!--en:d325cd8d-->
- **Güçlü ölçekleme $k = 4$ noktasında neden daha hızlı düşer:** $k = 4$ olduğunda her GPU yalnızca $128$ görüntü işler ($b = 256$ durumuna kıyasla yerel geri geçiş hesaplama süresini yarıya indirir); buna karşılık $45\text{ MB}$ gradyan tüm-indirgeme hacmi $\frac{2(k-1)}{k}S = 1.5\,S$ tam boyutta kalır.

<!--en:b794134a-->
::: {.slide title="Örtüşme Neden Bu Kadar Az Gizledi? GPU 0 Profili"}

<!--en:c7cfc960-->
[Kova Varsayımlarını Sınama]{.kicker}

<!--en:a25d5f46-->
Kovalar `backward()` sırasında başlatıldığı halde açıkta kalan iletişimin neden örtüşmesiz formülle eşleştiğini bulmak için GPU 0 aygıtını üç çalıştırmada profilliyoruz: (1) 1 GPU, (2) iletişimsiz 2 GPU (`no_sync` / `shard_map`) ve (3) tam iletişimli 2 GPU:

<!--en:b7bbd273-->
**Kova modelinin 3 numaralı varsayımı çöktü:** NCCL iletişim çekirdekleri geri yayılımla zamanda örtüşse de **NCCL ile yan yana çalışan geri geçiş hesaplama çekirdekleri $8\text{--}13\text{ ms}$ yavaşlar** ve örtüşmenin kazandırdığı sürenin çoğunu geri alır.

<!--en:a6a406dd-->
::: {.slide title="Ana Bilgisayar Aşamalı NCCL Kopya Çekirdeklerinden SM Çekişmesi" only="pytorch"}

<!--en:f08d41f0-->
[Aktarım Darboğazı]{.kicker}

<!--en:338f8c3e-->
İş istasyonumuzda bir NCCL tüm-indirgemesi çalıştırmak eşzamanlı evrişim çekirdeklerini neden yavaşlatır?

<!--en:2927e363-->
- **NCCL eşler arası (P2P) erişim olmadan veriyi nasıl taşır:** Tüketici sınıfı RTX 4090 kartlarımızda NVLink ve PCIe P2P bulunmadığından NCCL, PCIe üzerinden okuma/yazma yapan ve parçaları SM birimleri üzerinde toplayan **adanmış GPU SM çekirdekleri** çalıştırarak her parçayı paylaşımlı ana bilgisayar DRAM belleği (`SHM`) üzerinden aşamalandırır.

<!--en:b29c6dd8-->
- **Kaynak çekişmesi:** Bu NCCL SM çekirdekleri, **akış çoklu işlemcileri (SM)** ve **DRAM bellek bant genişliği** için geri geçiş evrişim ve GEMM çekirdekleriyle doğrudan yarışır.

<!--en:5f0a1604-->
Ana bilgisayar aşamalı kopyaları DMA kopyalama motorlarına devretmek (`NCCL_SHM_USE_CUDA_MEMCPY=1`) yalın tüm-indirgeme bant genişliğini $4\text{--}5\times$ artırır ama geri geçiş hesaplamasıyla örtüştüğünde PyTorch DDP'yi kilitler; aktarım bayraklarını daima gerçek eğitim döngüsü üzerinde doğrulayın.

<!--en:ca762d90-->
::: {.slide title="Ana Bilgisayar Aşamalı NCCL Kopya Çekirdeklerinden SM Çekişmesi" only="jax"}

<!--en:f08d41f0-2-->
[Aktarım Darboğazı]{.kicker}

<!--en:338f8c3e-2-->
İş istasyonumuzda bir NCCL tüm-indirgemesi çalıştırmak eşzamanlı evrişim çekirdeklerini neden yavaşlatır?

<!--en:2927e363-2-->
- **NCCL eşler arası (P2P) erişim olmadan veriyi nasıl taşır:** Tüketici sınıfı RTX 4090 kartlarımızda NVLink ve PCIe P2P bulunmadığından NCCL, PCIe üzerinden okuma/yazma yapan ve parçaları SM birimleri üzerinde toplayan **adanmış GPU SM çekirdekleri** çalıştırarak her parçayı paylaşımlı ana bilgisayar DRAM belleği (`SHM`) üzerinden aşamalandırır.

<!--en:b29c6dd8-2-->
- **Kaynak çekişmesi:** Bu NCCL SM çekirdekleri, **akış çoklu işlemcileri (SM)** ve **DRAM bellek bant genişliği** için geri geçiş evrişim ve GEMM çekirdekleriyle doğrudan yarışır.

<!--en:75df2a19-->
Ana bilgisayar aşamalı kopyaları DMA kopyalama motorlarına devretmek (`NCCL_SHM_USE_CUDA_MEMCPY=1`) yalın tüm-indirgeme bant genişliğini $4\text{--}5\times$ artırır; oysa yalın bir mikro kıyaslama örtüşmeli eğitim döngüsü hakkında hiçbir şey söylemez, aktarım bayraklarını daima gerçek eğitim döngüsü üzerinde doğrulayın.

<!--en:f2f2fd7e-->
::: {.slide title="PCIe Ana Bilgisayar Aşamalandırması ve NVLink Ağları"}

<!--en:0c8a12a8-->
[Ara Bağlantı Etkisi]{.kicker}

<!--en:b31cad40-->
- **Ana bilgisayar DRAM belleği üzerinden tüketici PCIe 4.0 ($\sim 2.4\text{ GB/s}$ veri yolu):** $k=4$ düzeyinde $45\text{ MB}$ boyutlu bir tüm-indirgeme $\sim 28\text{ ms}$ sürer ve SM birimleri için yarışarak $77\text{--}83\%$ zayıf ölçekleme verimliliği ($3.1\text{--}3.3\times$) verir.

<!--en:9e6c2e94-->
- **Veri merkezi NVLink 4/5 ($450\text{--}900\text{ GB/s}$):** Aynı $45\text{ MB}$ tüm-indirgeme adanmış ağ motorları üzerinden $< 0.2\text{ ms}$ içinde tamamlanır ve $>99\%$ ölçekleme verimliliğine ($\approx 4.0\times$) ulaşır.

<!--en:7a261daa-->
- **Sıradaki duvar:** NVLink üzerinde bile DDP, $16N$ baytlık durumun tamamını her GPU'da çoğaltır (§{sec_sharding}).

<!--en:94b9cc06-->
::: {.slide title="Kavram Kontrolü: Kovalama, BatchNorm ve Ölçekleme" only="pytorch"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:1ee91468-->
Üretim düzeyinde veri paralelliği anlayışınızı üç tanılayıcı soruyla sınayın:

<!--en:7284b3af-->
1. DDP gradyanları hangi parametre sırasıyla kovalara doldurur ve bunları ileri katman sırasıyla ($1, 2, \ldots, L$) doldurmak iletişim örtüşmesini neden boşa çıkarır?

<!--en:4b6706f7-->
2. Dört RTX 4090 kartımızda $b = 256$ görüntü/GPU ile zayıf ölçekleme $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$ verimlilik verdi ($t_1 \approx 100\text{ ms}$ hesaplama + $28\text{ ms}$ açıkta kalan tüm-indirgeme). Tüm-indirgemeyi çalıştırmadan önce GPU başına $256$ görüntülük $a = 5$ mikro yığın boyunca gradyan biriktirirsek (ilk $4$ mikro yığında `model.no_sync()`) zayıf ölçekleme verimliliği $E(4)$ ne olur?

<!--en:df806d12-->
3. `BatchNorm` içeren bir ağda 2 GPU'lu eğitimi 1 GPU'lu eğitimle karşılaştıran tek adımlık bir kontrol çalıştırdığınızda varsayılan `DDP` hangi tek GPU referansıyla eşleşir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:71f82d96-->
1. **Ters parametre sırası ($L, L-1, \ldots, 1$):** Çünkü `backward()`, gradyanları $L$ katmanından $1$ katmanına doğru üretir. $1$ numaralı katmanı içeren ileri sıralı bir kova `backward()` çağrısının en sonuna kadar başlatılamazdı.

<!--en:518d6017-->
2. **$\mathbf{E(4) \approx 95\%}$:** Yerel hesaplama $5\times$ büyüyerek $5 \times 100 = 500\text{ ms}$ olurken tekil tüm-indirgeme $28\text{ ms}$ düzeyinde kalır ve ($5\times$ daha büyük $B = 5 \times 4 \times 256 = 5{,}120$ küresel yığını pahasına) $E(4) = \frac{500}{500 + 28} \approx 94.7\%$ verir.

<!--en:eaf3cd9c-->
3. **`DDP`** varsayılan olarak parça bazlı istatistikler kullanır (**iki $B/2$ yarıyı biriktiren 1 GPU** ile eşleşir).

<!--en:2de9da18-->
::: {.slide title="Kavram Kontrolü: Kovalama, BatchNorm ve Ölçekleme" only="jax"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:1ee91468-2-->
Üretim düzeyinde veri paralelliği anlayışınızı üç tanılayıcı soruyla sınayın:

<!--en:e624febf-->
1. Gradyanlar hangi parametre sırasıyla kovalara doldurulmalıdır ve bunları ileri katman sırasıyla ($1, 2, \ldots, L$) doldurmak iletişim örtüşmesini neden boşa çıkarır?

<!--en:a1825221-->
2. Dört RTX 4090 kartımızda $b = 256$ görüntü/GPU ile zayıf ölçekleme $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$ verimlilik verdi ($t_1 \approx 100\text{ ms}$ hesaplama + $28\text{ ms}$ açıkta kalan tüm-indirgeme). Tüm-indirgemeyi çalıştırmadan önce GPU başına $256$ görüntülük $a = 5$ mikro yığın boyunca gradyan biriktirirsek zayıf ölçekleme verimliliği $E(4)$ ne olur?

<!--en:d91f24c3-->
3. `BatchNorm` içeren bir ağda 2 GPU'lu eğitimi 1 GPU'lu eğitimle karşılaştıran tek adımlık bir kontrol çalıştırdığınızda `Auto` parçalama hangi tek GPU referansıyla eşleşir?

<!--en:557b98b6-2-->
**Yanıtlar:**

<!--en:71f82d96-2-->
1. **Ters parametre sırası ($L, L-1, \ldots, 1$):** Çünkü `backward()`, gradyanları $L$ katmanından $1$ katmanına doğru üretir. $1$ numaralı katmanı içeren ileri sıralı bir kova `backward()` çağrısının en sonuna kadar başlatılamazdı.

<!--en:518d6017-2-->
2. **$\mathbf{E(4) \approx 95\%}$:** Yerel hesaplama $5\times$ büyüyerek $5 \times 100 = 500\text{ ms}$ olurken tekil tüm-indirgeme $28\text{ ms}$ düzeyinde kalır ve ($5\times$ daha büyük $B = 5 \times 4 \times 256 = 5{,}120$ küresel yığını pahasına) $E(4) = \frac{500}{500 + 28} \approx 94.7\%$ verir.

<!--en:a2264ab8-->
3. **`Auto` parçalama**, BatchNorm istatistikleri için GPU'lar arası indirgemeler ekler (**tam $B$ yığını üzerindeki 1 GPU** ile eşleşir).

<!--en:41573c56-->
::: {.slide title="Özet: Üretim Düzeyinde Veri Paralelliği ve Örtüşme" only="pytorch"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:245fd9ed-->
- **SPMD yürütmesi:** `torchrun` + `DDP` ($k$ süreç), tek iş parçacıklı $k \cdot h_{\textrm{step}}$ darboğazını ortadan kaldırır.

<!--en:6de04781-->
- **Ters sıralı kovalama:** Gradyanları $25\text{--}30\text{ MiB}$ ters sıralı kovalara doldurmak NCCL tüm-indirgemelerini geri yayılımla ardışık düzende çalıştırır.

<!--en:8854fcb2-->
- **Doğrulama ve çekişme:** Daima 1 adımlık bir kontrol çalıştırın (BatchNorm ve parçalama hatalarını yakalar) ve ana bilgisayar aşamalı PCIe bağlantılarında SM çekişmesini profilleyin.

<!--en:d278285f-->
::: {.slide title="Özet: Üretim Düzeyinde Veri Paralelliği ve Örtüşme" only="jax"}

<!--en:c5a222f8-2-->
[Temel Çıkarımlar]{.kicker}

<!--en:92c2b61f-->
- **SPMD yürütmesi:** `jax.jit` + `NamedSharding` (1 derlenmiş program), tek iş parçacıklı $k \cdot h_{\textrm{step}}$ darboğazını ortadan kaldırır.

<!--en:6de04781-2-->
- **Ters sıralı kovalama:** Gradyanları $25\text{--}30\text{ MiB}$ ters sıralı kovalara doldurmak NCCL tüm-indirgemelerini geri yayılımla ardışık düzende çalıştırır.

<!--en:8854fcb2-2-->
- **Doğrulama ve çekişme:** Daima 1 adımlık bir kontrol çalıştırın (BatchNorm ve parçalama hatalarını yakalar) ve ana bilgisayar aşamalı PCIe bağlantılarında SM çekişmesini profilleyin.
