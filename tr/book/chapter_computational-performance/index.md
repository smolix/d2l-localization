<!--en:89775820-->
# Hesaplama Performansı

<!--en:549c6289-->
Şimdiye kadar her modeli ağı yazıp eğitim döngüsünü başlatarak ve adım süresi ile belleği verili kabul edip bekleyerek eğittik. Bir çalıştırma günler sürdüğünde, model karta sığmadığında veya ikinci bir GPU eğitimi yavaşlattığında bu yaklaşım işlevsiz kalır. GPU'ya daha fazla iş vermek üzere iki kat genişletilmiş :numref:`sec_gpt` içindeki GPT modelini ele alalım. Tek bir eğitim adımının aritmetik işlem sayısını GPU'nun tepe hızına böldüğümüzde adımın alabileceği en kısa süreyi buluruz; oysa ölçülen adım bundan birkaç kat daha uzun sürer. Geri kalan zaman nereye gider?

<!--en:9065c484-->
Bilgisayar mimarları bu soruyla derin öğrenmeden çok önce karşılaşmıştı. 1990'lara gelindiğinde işlemciler belleklerini o kadar geride bırakmıştı ki pek çok program zamanının çoğunu veri bekleyerek geçiriyordu. 2009 yılında Williams, Waterman ve Patterson bunun sonucunu *çatı çizgisi* (roofline) modelinde özetledi :cite:`Williams.Waterman.Patterson.2009`: Bir program aritmetik birimlerinin izin verdiğinden ve belleğin ihtiyaç duyulan baytları ulaştırabildiğinden daha hızlı çalışamaz. Python üzerinden sürülen bir GPU buna üçüncü bir sınır ekler: her bir işlemi sevk etmenin ana bilgisayar maliyeti. Bir adımı bu üç sınırdan hangisinin yavaşlattığı, hangi değişikliğin onu hızlandıracağını belirler. Bu bakış açısı, önceki bölümlerde yaptığımız büyük mini yığınlar ve 16 bitlik sayılar (:numref:`sec_numerics`) gibi tercihleri açıklar ve bize bir yöntem sunar: Bir adımın aritmetik işlemlerini ve baytlarını sayın, süresini tahmin edin, ölçün ve aradaki farkı açıklayın.

<!--en:c6fc2e2b-->
Her şey, *aritmetik yoğunluğu* (bir işlemin taşıdığı bayt başına yaptığı FLOP sayısını) tanıtan ve bu yöntemi uygulamaya koyan :numref:`sec_perf_model` üzerine kuruludur. Donanım (:numref:`sec_hardware`), tepe aritmetik hızının ve bant genişliğinin nereden geldiğini açıklar. Derleme (:numref:`sec_compilation`) ve :numref:`sec_memory_precision` içindeki bellek teknikleri, uygulayıcıların her gün kullandığı tek GPU'lu araçlardır. Ardından üç bölüm sisteme yeni GPU'lar ekler: İlk ilkelerden (:numref:`sec_multi_gpu`) ve uygulamada (:numref:`sec_multi_gpu_concise`) veri paralelliği, ardından tek bir GPU'dan daha büyük modellerin eğitilebilmesi için ağırlıkların, gradyanların ve optimize edici durumunun kartlar arasında parçalanması (:numref:`sec_sharding`). Son olarak vaka çalışması (:numref:`sec_fast_transformer`), yukarıdaki GPT modeline bir ve dört GPU üzerinde geri dönerek adım süresini milisaniye bazında açıklar.

<!--en:db7377ea-->
GPU kodunun süresini ölçüp tepe belleğini okuyabildiğinizi (:numref:`sec_use_gpu`), bf16 ile tf32 biçimlerini bildiğinizi (:numref:`sec_numerics`) ve GPT modeli ile anahtar-değer önbelleğiyle tanıştığınızı (:numref:`sec_gpt`, :numref:`sec_kv-cache`) varsayıyoruz. Tüm ölçümler dört adet RTX 4090 kartı, PyTorch 2.11 ve JAX 0.12 barındıran tek bir ana bilgisayardan alınmıştır. Kendi makinenizde süreler farklı çıkacaktır; ancak FLOP ve bayt sayıları ile bunları tahmine dönüştüren yöntem değişmeyecektir.

<!--en:d3fc9c8f-->
Hesaplama performansı: çatı çizgisi modelleri, donanım, derleyiciler ve çoklu GPU ölçekleme<br>**aritmetik yoğunluk · çatı çizgisi ve sevk sınırları · bellek ve hassasiyet · kaynaştırma ve CUDA çizgeleri · toplu iletişim ve FSDP**

<!--en:9cfc653f-->
::: {.slide title="Eğitim Süresini ve Kapasiteyi Yöneten Dört Darboğaz"}

<!--en:acc8203e-->
[Temel Problem]{.kicker}

<!--en:83f99cd3-->
- **Hesaplama ($P$) ve bant genişliği ($\beta$):** Büyük $8192^2$ boyutlu `bf16` GEMM işlemleri Tensor Core birimlerini $165\text{ TFLOP/s}$ civarında doyururken eleman bazlı toplamalar ($I = 0.25$) $0.25\text{ TFLOP/s}$ düzeyinde takılı kalır.

<!--en:c1bba8c6-->
- **Ana bilgisayar sevki ($h$):** Python üzerinden hevesli çekirdekler başlatmak işlem başına $10\text{--}100\,\mu\text{s}$ tutar ve mikrosaniyelik çağrılar arasında GPU'yu boşta bırakır.

<!--en:98072254-->
- **Bellek kapasitesi ($C$):** `fp32` Adam ile eğitilen 1 milyar parametreli bir GPT, daha tek bir belirtecin aktivasyonunu saklamadan $24\text{ GiB}$ kapasiteli kartın $16N \approx 15.1\text{ GiB}$ kadarını tüketir.

<!--en:d4347d14-->
::: {.slide title="Üç Tabanlı Süre Modeli ve Çatı Çizgisi Sırt Noktası"}

<!--en:fdea0be7-->
[Birleştirici Analitik Model]{.kicker}

<!--en:37d5a07f-->
- **Aritmetik yoğunluk ($I = \textrm{FLOPs}/\textrm{bytes}$):** Yonga dışı DRAM ile yonga içi yazmaçlar/SRAM arasında taşınan bayt başına yapılan işlem sayısını ölçer.

<!--en:f13f4db5-->
- **Sırt noktası ($I^* = P/\beta$):** Bant genişliği çatısı $I\beta$ değerinin hesaplama çatısı $P$ ile kesiştiği noktadır (RTX 4090 üzerinde `bf16` için $I^* \approx 164\text{ FLOP/B}$; H100 üzerinde $\sim 295$).

<!--en:81da9a50-->
- **Çoklu GPU ölçekleme:** İşi $k$ adet GPU'ya dağıtmak toplu iletişim gecikmesi ve aktarım süresi olan $\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$ terimini ekler.

<!--en:f822e7b2-->
::: {.slide title="Kıyaslama Makinesini Niteleyen Beş Donanım Sabiti" only="pytorch"}

<!--en:58ad8689-->
[Referans Makine]{.kicker}

<!--en:64333825-->
- **Hesaplama ve bant genişliği ($P, \beta, I^*$):** Dört adet $24\text{ GiB}$ RTX 4090 kartı $P = 165.2\text{ TFLOP/s}$ (`bf16`) ve $\beta = 1.01\text{ TB/s}$ DRAM bant genişliği sunar ($I^* \approx 164\text{ FLOP/B}$).

<!--en:aa13136d-->
- **Ana bilgisayar başlatma ($h$):** Tek işlemlik sevk maliyeti $\sim 13\,\mu\text{s}$ düzeyindedir.

<!--en:c64da95f-->
- **GPU'lar arası bağlantı ($\beta_{\textrm{link}}$):** Ana bilgisayar belleği üzerinden aşamalı PCIe 4.0 tüm-indirgeme işlemleri $\sim 2.4\text{ GB/s}$ veri yolu bant genişliğinde ($0.42\text{ ns/B}$) çalışır.

<!--en:07e28794-->
::: {.slide title="Kıyaslama Makinesini Niteleyen Beş Donanım Sabiti" only="jax"}

<!--en:58ad8689-2-->
[Referans Makine]{.kicker}

<!--en:64333825-2-->
- **Hesaplama ve bant genişliği ($P, \beta, I^*$):** Dört adet $24\text{ GiB}$ RTX 4090 kartı $P = 165.2\text{ TFLOP/s}$ (`bf16`) ve $\beta = 1.01\text{ TB/s}$ DRAM bant genişliği sunar ($I^* \approx 164\text{ FLOP/B}$).

<!--en:8931d8c6-->
- **Ana bilgisayar başlatma ($h$):** JIT derlemesiz tek işlemlik sevk maliyeti $50\text{--}100\,\mu\text{s}$ düzeyindedir.

<!--en:c64da95f-2-->
- **GPU'lar arası bağlantı ($\beta_{\textrm{link}}$):** Ana bilgisayar belleği üzerinden aşamalı PCIe 4.0 tüm-indirgeme işlemleri $\sim 2.4\text{ GB/s}$ veri yolu bant genişliğinde ($0.42\text{ ns/B}$) çalışır.

<!--en:84b25b7f-->
::: {.slide title="§{num:chap_performance} Mimari Yol Haritası"}

<!--en:ddfd1d8f-->
[Bölüm Yapısı]{.kicker}

<!--en:044ce76f-->
- **§{sec_perf_model}–§{num:sec_hardware} Çatı çizgisi ve donanım:** Aritmetik yoğunluk, eşzamanlı süre ölçümü, bellek hiyerarşisi, SM birimleri, Tensor Core birimleri ve $20\text{ ms}$ tarama değişmezi.

<!--en:c521751c-->
- **§{sec_compilation}–§{num:sec_memory_precision} Derleyiciler ve bellek:** Sembolik izleme, operatör kaynaştırma ($9\times$), CUDA çizgeleri, $16N$ Adam durumu, `bf16`, yeniden hesaplama ve gradyan biriktirme.

<!--en:cfd0074a-->
- **§{sec_multi_gpu}–§{num:sec_fast_transformer} Çoklu GPU ve vaka çalışması:** Halka tüm-indirgeme, DDP kovalama, ZeRO/FSDP parçalama ve adım adım $6\times$ GPT hızlanması.

<!--en:83b000ef-->
::: {.slide title="Bu Bölüm Nasıl Çalışılmalı?"}

<!--en:123f19cf-->
[Çalışma Rehberi]{.kicker}

<!--en:e740867f-->
- **Ölçmeden önce daima tahmin edin:** Herhangi bir kıyaslama hücresini çalıştırmadan önce FLOP sayısını, taşınan baytları ve beklenen alt sınır $\max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$ değerini kağıt üzerinde yazın. Ölçüm tahminden saptığında aradaki fark sayılmamış bir bellek aktarımını, gizli bir ana bilgisayar engelini veya SM çekişmesini açığa çıkarır.

<!--en:51ab4ecd-->
- **Önce sayısal eşdeğerliği doğrulayın:** Gradyanları, yığın normalleştirme istatistiklerini veya nedensel maskelemeyi sessizce değiştiren bir optimizasyon hızlandırma değil hatadır. Her bölüm süre kıyaslamalarını tek adımlık gradyan kontrolleri (`allclose`) ve uçtan uca doğrulama kaybı eşikleriyle eşleştirir.

<!--en:6ba34608-->
**Sırada (§{sec_perf_model} Performans Modeli):** Aritmetik yoğunluğu tanımlama, çatı çizgisi sınırını kurma, eşzamansız süre ölçümü tuzaklarından kaçınma ve eksiksiz bir MLP eğitim adımının profilini çıkarma.
