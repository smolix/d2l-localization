<!--en:bd41d179-->
# Eğitim Durumunu Parçalama

<!--en:4cf89bb8-->
:numref:`sec_memory_precision` içinde fp32 biçiminde Adam ile eğitimin parametre başına 16 bayt (ağırlık, gradyanı ve Adam optimize edicisinin iki moment tahmini için dörder bayt) sakladığını görmüştük. 18 blokluk ve 1 milyar parametreli GPT modelimiz için bu sabit durum daha tek bir belirteç okumadan 24 GiB kapasiteli bir kartın 15.1 GiB kadarını doldurur ve veri paralelliği (:numref:`sec_multi_gpu`, :numref:`sec_multi_gpu_concise`) bu 16 baytın tamamını her GPU üzerinde çoğaltır. GPT modelimizin derinliğini iki katına çıkarıp 36 bloğa (1.92B parametre, 28.6 GiB durum) taşırsak dört adet 24 GiB GPU üzerinde veri paralelliği de bu modeli tıpkı tek bir GPU gibi eğitemez.

<!--en:f94066ad-->
$k$ adet GPU tek başına hiçbir kartın tutamayacağı bir modeli eğitebilir mi? Eğitebilir; çünkü bir GPU bir bloğun tam ağırlıklarına yalnızca o bloğun ileri veya geri geçişini hesaplarken ihtiyaç duyar, tam gradyana veya tam optimize edici durumuna ise hiçbir zaman ihtiyaç duymaz. Dolayısıyla $k$ adet GPU'nun her biri ağırlıkların, gradyanların ve optimize edici momentlerinin $1/k$ kadarını saklayabilir, her bloğun ağırlıklarını blok çalışmadan hemen önce anında bir araya getirebilir ve her bloğun gradyanlarını üretilir üretilmez indirge-dağıt işlemiyle dağıtabilir.

<!--en:8cc4f943-->
Önce yalnızca şekil tutan bir meta aygıt üzerinde 36 blokluk GPT modelinin $16N$ baytlık eğitim durumunun tek bir RTX 4090 kartının 24 GiB kapasitesini aştığını doğruluyoruz:

<!--en:4617892b-->
## Optimize Edici Durumu, Gradyanlar ve Ağırlıkları Bölümleme

<!--en:b6eaf86a-->
Standart veri paralelliğinde $k$ adet GPU'nun tamamı Adam moment tahminlerinin özdeş kopyalarını tutar ve özdeş optimize edici güncellemeleri yapar. *ZeRO* (*Zero Redundancy Optimizer*) ailesi :cite:`Rajbhandari.Rasley.Ruwase.ea.2020`, bu fazlalığı birikimli üç aşamada ortadan kaldırır (:numref:`tab_mgp-zero`):

<!--en:c943fe60-->
* **ZeRO Aşama 1** yalnızca optimize edici durumunu bölümler: Her GPU parametrelerin $1/k$ kadarı için Adam'ın iki momentini tutar (parametre başına $8 + 8/k$ bayt). Tüm-indirgeme ($=\text{reduce-scatter} + \text{all-gather}$, :numref:`subsec_mg-ring`) yerine GPU'lar gradyanları indirge-dağıt işleminden geçirir; böylece her GPU kendi $1/k$ parçası için toplanmış gradyanı alır, kendi parametrelerini günceller ve güncellenen ağırlıkları tüm-topla ile birleştirerek veri paralelliğiyle bire bir aynı bayt sayısını taşır.

<!--en:2371aa8f-->
* **ZeRO Aşama 2** gradyanları da bölümler (parametre başına $4 + 12/k$ bayt): Geri geçiş sırasında her gradyan kovası dolar dolmaz hemen indirge-dağıt işleminden geçirilir ve o GPU'ya ait olmayan $1 - 1/k$ gradyan parçaları serbest bırakılır; üstelik yine veri paralelliğine göre sıfır ek bayt maliyetiyle.

<!--en:146dff2a-->
* **ZeRO Aşama 3** veya *Tam Parçalı Veri Paralelliği* (FSDP) :cite:`Zhao.Gu.Varma.ea.2023`, ağırlıkları da parçalar (parametre başına $16/k$ bayt). İleri veya geri geçişte bir blok çalışmadan önce bir tüm-topla işlemi bloğun tam ağırlıklarını bir araya getirir; blok biter bitmez o GPU'ya ait olmayan ağırlık parçaları serbest bırakılır ve bloğun gradyanları indirge-dağıt işleminden geçirilir (:numref:`fig_fsdp_lifecycle`).

<!--en:d07e7ede-->
:$k$ adet GPU üzerinde fp32 Adam ile ve $k = 2$ üzerinde 36 bloklu, 1.92 milyar parametreli GPT için geri geçiş sonunda GPU başına eğitim durumu.

<!--en:f160e345-->
| Her GPU'nun tuttuğu | Ağırlıklar | Gradyanlar | Adam durumu | Parametre başına bayt | GPT, $k = 2$ |

<!--en:4978c5e7-->
| Veri paralelliği | Tümü | Tümü | Tümü | 16 | 28.6 GiB |

<!--en:6fb3025f-->
| ZeRO aşama 1 | Tümü | Tümü | $1/k$ | $8 + 8/k$ | 21.4 GiB |

<!--en:654ca3e8-->
| ZeRO aşama 2 | Tümü | $1/k$ | $1/k$ | $4 + 12/k$ | 17.9 GiB |

<!--en:6891dea4-->
| ZeRO aşama 3 (FSDP) | $1/k$ | $1/k$ | $1/k$ | $16/k$ | 14.3 GiB |

<!--en:b6fcf1f3-->
![Tek bir GPU üzerinde FSDP altında bir bloğun ağırlıklarının yaşam döngüsü. Kullanımlar arasında blok parçalıdır ve her GPU bunun $1/k$ kadarını tutar; diğer bloklar tüm süreç boyunca parçalı kalır. Bir tüm-topla işlemi ileri geçiş için bloğun tamamını bir araya getirir ve ardından blok serbest bırakılır. İkinci bir tüm-topla onu geri geçiş için yeniden bir araya getirir, sonrasında ağırlıklar tekrar serbest bırakılır ve bir indirge-dağıt işlemi her GPU'da gradyanların kendi payını bırakır.](../img/mdl-perf-fsdp-lifecycle.svg)

<!--en:da477b88-->
FSDP her adımda $S = 4N$ bayt üzerinde iki tüm-topla (ileri ve geri geçiş) ile bir indirge-dağıt yaptığından, halka tüm-indirgemenin iki evre çalıştırdığı yerde üç toplu iletişim evresi çalıştırır ve **veri paralelliğinin iletişim hacminin $1.5\times$ katını** taşır. :numref:`tab_collectives`, paralel eğitim genelinde kullanılan dört ana toplu iletişim işlemini özetler ve :numref:`fig_collectives` her birinin iki GPU arasında neleri taşıdığını gösterir.

<!--en:51637ac0-->
![Öncesi ve sonrasıyla iki GPU arasındaki veri hareketi olarak dört toplu iletişim işlemi. GPU 0 aygıtı $a_0, a_1$ parçalarıyla, GPU 1 aygıtı $b_0, b_1$ parçalarıyla başlar; tüm-topla işleminde ise GPU $g$ yalnızca kendi parçasıyla, yani $g$ parçasıyla başlar. Ham parçalar mavi, toplamlar yeşildir.](../img/mdl-perf-collectives.svg)

<!--en:48924402-->
:Veri paralel ve parçalı eğitimin arkasındaki toplu iletişim işlemleri.

<!--en:cf05ac75-->
| Toplu iletişim | Her GPU'da kalan sonuç | Nerede karşımıza çıkar |

<!--en:e0ced2ce-->
| Tüm-indirgeme | Tam toplam | Veri paralelliğinde gradyanlar |

<!--en:3aa03358-->
| İndirge-dağıt | Toplamın tek bir $1/k$ parçası | ZeRO ve FSDP içinde gradyanlar |

<!--en:3fbf4ab3-->
| Tüm-topla | Uç uca birleştirilmiş tüm parçalar | ZeRO ve FSDP içinde ağırlıklar |

<!--en:d1e3cb62-->
| Tümden-tüme | Her GPU'dan farklı bir dilim | Uzman karışımlarında belirteç yönlendirme (:numref:`sec_moe`) |

<!--en:8c105a55-->
## Bellek ve İletişim

<!--en:4706d640-->
GPU başına 1024 belirteçlik 2 dizi ve blok bazlı aktivasyon kontrol noktasıyla (:numref:`subsec_mp-checkpointing`) $k = 2$ GPU üzerinde FSDP altında 36 blokluk GPT modelimizin tepe belleğini ve adım süresini tahmin edelim.

<!--en:3b593ca0-->
* **Bellek:** Parçalanmış eğitim durumu GPU başına $16N/2 = 14.3$ GiB yer tutar. Kontrol noktalı aktivasyonlar ~1 MiB/belirteç (2048 belirteç için ~2 GiB) alır ve o anda toplanmış bir veya iki blok (her biri ~0.2 GB) tepe belleği GPU başına en fazla **~17 GiB** düzeyine taşır ki bu da 24 GiB sınırının rahatça altındadır.

<!--en:fa979f07-->
* **İletişim:** Üç toplu iletişim evresinin her biri GPU başına $(k-1)S/k$ bayt gönderir ve toplam iletişim süresi şöyle olur:

  $$
  t_\textrm{comm} = \frac{3(k-1)}{k}\,S\,\beta_\textrm{link}.
  $$
  :eqlabel:`eq_fsdp_comm`

  FSDP'nin temel ölçekleme özelliğine dikkat edin: **Daha fazla GPU eklemek GPU başına durum belleğini $k$ değerine böler; ancak her GPU'nun adım başına gönderdiği bayt sayısı $1.5S$ ($k = 2$ için) değerinden $3S$ (büyük $k$ için) değerine doğru büyür**. Bir adımdaki iletişim payını yalnızca GPU başına daha fazla belirteç işlemek veya daha hızlı bir ara bağlantı kullanmak küçültür.

<!--en:c38baa04-->
Önce $k = 2$ GPU arasında 256 MiB boyutlu bir tüm-topla işlemi için $\beta_\textrm{link}$ değerini ölçüyoruz:

<!--en:e71ed503-->
Ölçülen $\beta_\textrm{link}$ ve RTX 4090 kartının 82.6 TFLOP/s tf32 tepesini (`peak_flops`) kullanarak GPU başı durum belleği ($16N/k$), iletişim süresi ($3(k-1)S\beta_\textrm{link}/k$) ve kontrol noktalı hesaplama süresi ($8NbT/P$) için kağıt üzeri tahminlerimizi hesaplayabiliriz:

<!--en:d8e4559b-->
Ana bilgisayar belleği üzerinden ~2.2 GB/s veri yolu bant genişliğinde adım başına $1.5S = 11.5$ GB taşımak ~5 s sürerken 2048 belirteçlik aritmetik yalnızca ~0.4 s alır. 0.4 s süren hesaplama 5 s süren iletişimi gizleyemeyeceğinden adım ~5 s sürmelidir.

<!--en:ccdcccea-->
## İki GPU Üzerinde Parçalı Eğitim

<!--en:33e0eb2b-->
Şimdi hiçbir tekil GPU tam 28.6 GiB durumu aynı anda bellekte somutlaştırmayacak biçimde modeli kurarak parçalanmış 36 blokluk GPT adımını iki GPU üzerinde çalıştırıyoruz.

<!--en:104ab75c-->
PyTorch içinde modeli `'meta'` aygıtında kuruyor, kontrol noktalı her bloğu ve üst düzey modeli `torch.distributed.fsdp` içinden `fully_shard` ile sarıyor, `model.to_empty(device=device)` aracılığıyla yalnızca bu sıranın parçalarını oluşturuyor ve yerinde ilkliyoruz.

<!--en:982e1a82-->
Şimdi `d2l.torchrun` ile $k$ süreç boyunca `TRAIN_FSDP` çalıştırıyor ve sıra 0 üzerinden ayrılan tepe belleği (`peak_bytes`), adım sürelerini (`times`) ve NCCL iletişim süresini (`comm`) topluyoruz:

<!--en:b010f490-->
JAX içinde `fsdp_sharding`, her parametre tensörünü $k$ değerine bölünebilen ilk ekseni boyunca parçalar (`P('data')`) ve `create` fonksiyonu her GPU'nun `model` ile `opt` nesnelerinin yalnızca kendi parçalarını ilklemesi için bu parçalama kısıtını uygular:

<!--en:f2a1ce6c-->
Ardından aktivasyon kontrol noktası için her bloğu `nnx.remat` ile sarıyor, XLA'nın FSDP tüm-topla ve indirge-dağıt işlemlerini otomatik üretmesi için `loss_fn` içinde her bloğun aktivasyon çıktısını yığın parçalı (`data`) kalacak biçimde kısıtlıyor ve güncellenen durumun eski parçaların üzerine yerinde yazılması için `train_step` içinde `model` ile `opt` nesnelerini bağışlıyoruz:

<!--en:abe6c0d1-->
Adımı çalıştırmadan önce $(kb, T)$ şekilli yığın parçalı bir `X` belirteç yığını üzerinde `train_step` fonksiyonunu derliyor ve bağışlanan durum ile geçici arabelleklerin GPU başı ayak izini kontrol etmek için `compiled.memory_analysis()` sorguluyoruz:

<!--en:e7939c2f-->
XLA'nın beklenen FSDP toplu iletişimlerini ürettiğini doğrulamak için `collective_megabytes`, derlenmiş HLO metnini ayrıştırır ve GPU başına her toplu iletişim işleminin sonuç baytlarını toplar:

<!--en:273274b6-->
`compiled` içindeki toplu iletişimleri saymak, `all-gather` (adım başına iki kez) ve `reduce-scatter` (adım başına bir kez) işlemlerinin öngörülen bayt hacimlerini taşıdığını doğrular:

<!--en:166f61d5-->
Şimdi `train_step` fonksiyonunu ısıtıyor, üç tekrarın süresini ölçüyor ve NCCL iletişim süresini (`comm`) ile tepe aygıt belleğini (`peak_bytes`) kaydetmek üzere adımın profilini çıkarıyoruz:

<!--en:1148a2a5-->
Son olarak ölçülen GPU başı tepe belleği, ortanca adım süresini ve GPU 0 üzerinde NCCL iletişim çekirdeklerinde harcanan süreyi raporluyoruz:

<!--en:a083b8f3-->
Her iki GPU da 36 blokluk modeli kart başına ~16 GiB tepe bellekte tutar (17 GiB sınırımızın altında) ve GPU 0 adımın %90'ından fazlasını NCCL iletişim çekirdeklerinde geçirerek her adım ~5.5 s sürer; bu da 5 s kağıt üzeri tahminimizin altıda biri yakınındadır. NVLink 5 (yön başına 900 GB/s) üzerinde aynı 11.5 GB toplu iletişim yalnızca ~13 ms, yani 0.4 s hesaplama süresinin otuzda birinden az sürer.

<!--en:57aba994-->
Bu karşılaştırma *ne zaman* parçalama yapılacağını da gösterir: Eğitim durumu makul bir mikro yığınla birlikte tek bir GPU'ya sığan bir model (18 blokluk GPT modelimiz gibi), PCIe üzerinden çalışan FSDP'ye (her mikro yığında ağırlıkları iki kez yeniden toplar) kıyasla veri paralelliği ve gradyan biriktirmeyle (küresel adım başına bir kez iletişim kurar) çok daha hızlı eğitilir.

<!--en:30ac03ff-->
## Özet

<!--en:d634531c-->
Veri paralelliği $16N$ baytlık fp32 Adam durumunun tamamını her GPU üzerinde çoğaltır. ZeRO bu durumu $k$ GPU arasında bölümler: Aşama 1 optimize edici momentlerini parçalar (parametre başına $8 + 8/k$ bayt) ve Aşama 2 gradyanları da parçalar (parametre başına $4 + 12/k$ bayt); her ikisi de adım başına halka tüm-indirgemeyle bire bir aynı $2(k-1)S/k$ baytı taşır. Aşama 3 (FSDP) ağırlıkları da parçalayarak (parametre başına $16/k$ bayt) ileri ve geri geçiş için her bloğun ağırlıklarını toplar ve veri paralelliğinin $1.5\times$ iletişim hacminde (GPU başına $3(k-1)S/k$ bayt) gradyanları indirge-dağıt işleminden geçirir. Parçalama, 28.6 GiB durumu tek başına hiçbir karta sığmayan 36 blokluk bir GPT modelini iki adet 24 GiB GPU'nun eğitmesini mümkün kılar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:93e21771-->
1. **Parçalamanın maliyeti.** ● GPU ve adım başına iletişimi, tam bir fp32 ağırlık veya gradyan kümesinin bayt sayısı olan $S = 4N$ biriminden sayın.
    1. ZeRO Aşama 3'ün bir türevi, toplanan her bloğu kendi ileri geçişinden geri geçişi bitene kadar bellekte tutar. Bu tercih hangi toplu iletişimi ortadan kaldırır ve :numref:`tab_mgp-zero` içindeki bellek tasarrufunun ne kadarından vazgeçer?
    1. Karma hassasiyetli FSDP, her GPU'nun ana ağırlık ve Adam parçalarını fp32 biçiminde tutarken ağırlıkları bf16 biçiminde tüm-topla ile birleştirir ve gradyanları bf16 biçiminde indirge-dağıt işleminden geçirir. Adım başına aktardığı baytları fp32 veri paralelliğiyle, parametre başına belleğini ise :numref:`tab_mgp-zero` son satırıyla karşılaştırın.
    1. Ölçülen $\beta_\textrm{link}$ hızında $k = 2$ GPU üzerindeki 36 blokluk GPT için kontrol noktalı hesaplamanın (83 TFLOP/s hızda belirteç başına $8N$ FLOP) :eqref:`eq_fsdp_comm` ile verilen iletişim süresine yetişmesi adına bir adımın GPU başına kaç belirtece ihtiyacı olur? Bu aktivasyonlar karta sığar mı ve FSDP her mikro yığında ağırlıkları yeniden topladığında gradyan biriktirme neden yardımcı olmaz?

<!--en:1f9dc34e-->
2. [extended] **Parçalanmış optimize edici durumu.** ● `torch.optim.Adam` ile `TRAIN_DDP` (:numref:`sec_multi_gpu_concise`) üzerinden başlayarak ZeRO Aşama 1'i :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` elle gerçekleştirin.
    1. Her sıranın parametrelerin yaklaşık $1/k$ kadarına sahip olması ve Adam'ı yalnızca sahip olduğu tensörler üzerinde çalıştırması için parametre tensörlerini sıralar arasında bölümleyin, ardından güncellenen her tensörü sahibinden `dist.broadcast` ile yayınlayın. Birkaç adımdan sonra parametrelerin tam DDP Adam ile eşleştiğini doğrulayın ve `torch.distributed.optim.ZeroRedundancyOptimizer` ile karşılaştırın.
    1. Parçalamalı ve parçalamasız olarak $k = 2$ ve $k = 4$ düzeylerinde ayrılan ve tepe GPU belleğini ölçün; DDP tüm-indirgeme artı sahip yayınlarının gönderdiği toplam baytları Aşama 1'in indirge-dağıt artı tüm-topla toplamıyla karşılaştırın.

<!--en:d13a5945-->
3. [code] **Tensör paralelliği ve veri paralelliği karşılaştırması.** ● $k$ aygıt üzerinde $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$ ve $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$ ile $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$ MLP bloğunu ele alın. Tensör paralelliği (:numref:`fig_splitting`, :cite:`shoeybi2019megatron`), $\mathbf{W}_1$ matrisini sütun bazında ve $\mathbf{W}_2$ matrisini satır bazında böler.
    1. Her aygıtın iletişim kurmadan kısmi bir $n \times d$ çıktı hesaplayabildiğini ve $k$ kısmi çıktıyı toplamanın $\mathbf{Y}$ sonucunu verdiğini gösterin. İleri geçiş hangi toplu iletişime, geri geçiş ise $\nabla_{\mathbf{X}}$ için hangisine ihtiyaç duyar?
    1. Tensör paralelliği ile veri paralelliği altında aygıt ve adım başına gönderilen değerleri karşılaştırın ve altında tensör paralelliğinin daha az veri gönderdiği $n$ belirteç sayısını bulun. Buna rağmen tensör paralelliği neden hızlı düğüm içi NVLink alanlarıyla sınırlıdır?
    1. Tek boyutlu bir `DeviceMesh` üzerinde `ColwiseParallel()` ve `RowwiseParallel()` ile `parallelize_module` kullanarak `CommDebugMode` aracılığıyla ileri ve geri toplu iletişimleri sayın.
   :exlabel:`ex_mgp-tensor`

<!--en:8f3c0a63-->
2. [extended] **Parçalanmış optimize edici durumu.** ● `optax.adam` ile `train_step` (:numref:`sec_multi_gpu_concise`) üzerinden başlayarak ZeRO Aşama 1'i :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` bildirimsel olarak gerçekleştirin. Model parametrelerini çoğaltılmış (`P()`) tutun ve `nnx.state(opt)` yapraklarını `fsdp_sharding` ile yerleştirin.
    1. Gerekirse `jax.sharding.reshard` aracılığıyla `train_step` sonunda parametrelerin çoğaltılmış kalmasını sağlayın ve çok adımlı parametre güncellemelerinin çoğaltılmış Adam ile eşleştiğini doğrulayın.
    1. Derlenmiş adımı `collective_megabytes` ile inceleyin ve $k = 2$ ile $k = 4$ düzeylerindeki toplu iletişimlerini ve canlı/tepe belleğini :numref:`tab_mgp-zero` ile karşılaştırın.

<!--en:7d3b57ef-->
3. [code] **Tensör paralelliği ve veri paralelliği karşılaştırması.** ● $k$ aygıt üzerinde $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$ ve $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$ ile $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$ MLP bloğunu ele alın. Tensör paralelliği (:numref:`fig_splitting`, :cite:`shoeybi2019megatron`), $\mathbf{W}_1$ matrisini sütun bazında (`P(None, 'data')`) ve $\mathbf{W}_2$ matrisini satır bazında (`P('data', None)`) böler.
    1. Her aygıtın iletişim kurmadan kısmi bir $n \times d$ çıktı hesaplayabildiğini ve $k$ kısmi çıktıyı toplamanın $\mathbf{Y}$ sonucunu verdiğini gösterin. İleri geçiş hangi toplu iletişime, geri geçiş ise $\nabla_{\mathbf{X}}$ için hangisine ihtiyaç duyar?
    1. Tensör paralelliği ile veri paralelliği altında aygıt ve adım başına gönderilen değerleri karşılaştırın ve altında tensör paralelliğinin daha az veri gönderdiği $n$ belirteç sayısını bulun. Buna rağmen tensör paralelliği neden hızlı düğüm içi NVLink alanlarıyla sınırlıdır?
    1. Bir `Auto` örgüsü üzerinde $\mathbf{W}_1$ matrisini `P(None, 'data')`, $\mathbf{W}_2$ matrisini `P('data', None)` ve $\mathbf{X}$ girdisini çoğaltılmış olarak yerleştirin, ileri ve geri geçişi JIT ile derleyin ve üretilen toplu iletişimleri inceleyin.
   :exlabel:`ex_mgp-tensor`

<!--en:f98d8942-->
4. **Bir sonraki bloğu önceden getirme.** FSDP altında ileri geçişte bir bloğun tüm-topla süresi $g$ ve hesaplama süresi $c$ olsun. Örtüşme olmadan $L$ blok $L(g + c)$ sürer; önceden getirme ise $l$ bloğu hesaplanırken $l + 1$ bloğunun tüm-topla işlemini başlatır.
    1. Önceden getirmenin ileri geçiş süresini $g + (L-1)\max(g, c) + c$ değerine indirdiğini gösterin ve hiçbir çizelgenin neden $L\max(g, c)$ sınırından daha iyisini yapamayacağını açıklayın.
    1. 36 blokluk GPT'nin tek bir bloğu ($50$ milyon parametre, 2048 belirteç/GPU, 83 TFLOP/s) için PCIe bağlantımız ile NVLink 5 (900 GB/s) üzerinde $g$ ve $c$ sürelerini hesaplayın ve her ara bağlantıda önceden getirmenin ne kadar tasarruf sağladığını belirtin.

<!--en:3ee51ae5-->
[Tartışmalar](https://d2l.discourse.group/t/36886)

<!--en:214c5972-->
ZeRO ve tam parçalı veri paralelliği (FSDP)<br>**16N durum darboğazı · ZeRO aşama 1–3 · tüm-topla ve indirge-dağıt · FSDP yaşam döngüsü · iletişim ve bellek**

<!--en:39dbafcc-->
::: {.slide title="16N Parametre Durumu Tek Başına GPU Belleğini Aştığında"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:974ac1de-->
1 milyar parametreli GPT modelimizi $18$ bloktan $36$ bloğa ($d = 2048$ genişliğinde) iki katına çıkarmak, `float32` Adam durumu ($16N$ bayt) artık $24\text{ GiB}$ RTX 4090 üzerine sığmayan $1.92\text{B}$ parametreli bir model üretir:

<!--en:842c633b-->
- **Veri paralelliği neden yardımcı olamaz:** Standart DDP, $16\text{ B/param}$ ($28.6\text{ GiB}$) durumunun tamamını her GPU'da çoğaltır; bu yüzden dört adet $24\text{ GiB}$ kart da tıpkı tek bir kart gibi daha tek bir belirteç işlemeden belleği tüketir.

<!--en:05f1f61d-->
::: {.slide title="Durumu k GPU Arasında Çoğaltmak Neden Gereksizdir?"}

<!--en:5e1073f6-->
[Temel İçgörü]{.kicker}

<!--en:9cd5c2c2-->
- **Ağırlıklar ($\mathbf{W}_\ell$, $4\text{ B/param}$):** Yalnızca $\ell$ bloğu kendi ileri veya geri geçişini yürütürken gereklidir.

<!--en:e8f295e3-->
- **Gradyanlar ($\nabla\mathbf{W}_\ell$, $4\text{ B/param}$):** Yalnızca $\ell$ bloğunun geri geçişinden optimize edici adımına kadar gereklidir.

<!--en:534d7df8-->
- **Adam momentleri ($\mathbf{m}, \mathbf{v}$, $8\text{ B/param}$):** **Yalnızca adım sonundaki eleman bazlı Adam güncellemesi içinde** kullanılır; $k$ adet GPU'nun her birinin parametrelerin yalnızca $1/k$ kadarına sahip olup onları güncellemesi yeterlidir.

<!--en:5d82e95a-->
::: {.slide title="Üç ZeRO Aşaması: Aşamaya Göre GPU Başına Bellek"}

<!--en:8c793f18-->
[ZeRO Sınıflandırması]{.kicker}

<!--en:fc8e69f6-->
- **ZeRO-1 ($8 + 8/k\text{ B/param}$):** Adam momentleri $\mathbf{m}, \mathbf{v}$ dizilerini $k$ GPU arasında parçalar ($1.92\text{B}$ GPT modelimiz için $k=2$ düzeyinde $21.4\text{ GiB}$).

<!--en:2f13cd68-->
- **ZeRO-2 ($4 + 12/k\text{ B/param}$):** DDP ile aynı $2\,\frac{k-1}{k}S$ iletişim hacminde momentleri + gradyanları parçalar ($k=2$ düzeyinde $17.9\text{ GiB}$).

<!--en:cf1ff427-->
- **ZeRO-3 / FSDP ($16/k\text{ B/param}$):** Ağırlıkları, gradyanları ve momentleri parçalar ($k=2$ düzeyinde $14.3\text{ GiB}$, aktivasyonlara $\sim 10\text{ GiB}$ bırakır).

<!--en:40665bcf-->
::: {.slide title="Parçalı Eğitimin Arkasındaki Toplu İletişim İlkelleri"}

<!--en:67dff45d-->
[Toplu İletişim İşlemleri]{.kicker}

<!--en:66919a60-->
- **Halka tüm-indirgeme = indirge-dağıt + tüm-topla:** $\frac{2(k-1)}{k}S$ toplamını her biri $\frac{k-1}{k}S$ baytlık iki yarım toplu iletişime ayırır.

<!--en:cdd8936a-->
- **İndirge-dağıt ($\text{Full } S \to \text{Summed } S/k$):** GPU'lar arasında gradyanları toplar ve $j$ parçasını sahibi olan GPU $j$ aygıtına teslim eder.

<!--en:0cf1cef3-->
- **Tüm-topla ($\text{Shard } S/k \to \text{Full } S$):** Bir katman için tam zamanında veya parçalı optimize edici güncellemesinden sonra GPU'lar genelinde tam ağırlıkları yeniden kurar.

<!--en:218963e7-->
::: {.slide title="ZeRO Aşama 1: Ek İletişimsiz Optimize Edici Momenti Parçalama"}

<!--en:f2456114-->
[ZeRO Aşama 1]{.kicker}

<!--en:ae23fc50-->
- **Tüm-indirgemenin iki yarısı arasına Adam yerleştirin:** (1) Gradyanları indirge-dağıt işleminden geçirin ($\frac{k-1}{k}S$), (2) sahip olunan $1/k$ ağırlığı sahip olunan $1/k$ Adam momentleriyle güncelleyin, (3) güncellenen ağırlıkları tüm-topla ile birleştirin ($\frac{k-1}{k}S$).

<!--en:cea32378-->
- **Sıfır ek iletişim baytı:** GPU başına toplam trafik $\frac{2(k-1)}{k}S$ olup standart DDP ile özdeştir ve Adam durum belleğini $k\times$ azaltır.

<!--en:f2093eb9-->
::: {.slide title="ZeRO Aşama 2: Gradyanların Akışlı İndirge-Dağıt İşlemi"}

<!--en:8d7acada-->
[ZeRO Aşama 2]{.kicker}

<!--en:6c2247a7-->
Her GPU parametrelerin yalnızca $1/k$ kadarını güncelliyorsa neden $4N$ baytlık gradyanların tamamını geri geçişin sonuna dek tutalım? **ZeRO Aşama 2**, gradyan serbest bırakmayı geri geçişin içine kaynaştırır:

<!--en:f90afe4c-->
- **`backward()` sırasında kovalanmış indirge-dağıt:** Geri yayılım bir blok veya kova için gradyan hesabını bitirir bitirmez GPU'lar o kova üzerinde anında bir **indirge-dağıt** başlatır.

<!--en:9c3b5f14-->
- **Sahip olunmayan parçaların anında serbest bırakılması:** Her GPU yalnızca kendisine ait toplanmış $1/k$ gradyan dilimini tutar ve bir sonraki geri geçiş bloğu çalışmadan önce diğer $(k-1)/k$ gradyan dilimlerini hemen serbest bırakır.

<!--en:27e2a04b-->
- **DDP ile aynı iletişim hacmi:** Tüm geri geçiş ve adım sonrası ağırlık tüm-topla işlemi boyunca her GPU toplamda yine $\frac{2(k-1)}{k}S$ bayt iletirken tam $4N$ gradyan tensörünü hiçbir zaman aynı anda bellekte somutlaştırmaz.

<!--en:f3e5680d-->
::: {.slide title="ZeRO Aşama 3 (FSDP): Blok Ağırlıklarını Toplama ve Bırakma"}

<!--en:939754cb-->
[Tam Parçalı Veri Paralelliği]{.kicker}

<!--en:8f34fb2e-->
- **Ağırlıkları parçalama ($16N/k$ toplam durum):** Kullanımlar arasında her GPU, her bloğun ağırlıklarının yalnızca $1/k$ kadarını saklar.

<!--en:ecf1f68b-->
- **Blok bazlı yaşam döngüsü:** **İleri geçişte** $\ell$ bloğu çalışmadan önce bir **tüm-topla** işlemi bloğun tam ağırlıklarını geçici bir arabellekte birleştirir ve $\ell$ bloğu biter bitmez bu arabellek serbest bırakılır. **Geri geçişte** ikinci bir **tüm-topla** işlemi $\ell$ bloğunun ağırlıklarını yeniden birleştirir; ardından $\ell$ bloğunun gradyanlarına **indirge-dağıt** uygulanır ve ağırlıklar anında bırakılır.

<!--en:f3069360-->
::: {.slide title="FSDP İletişim Maliyeti: Veri Paralel Hacmin 1.5× Katı"}

<!--en:cd44412f-->
[İletişim Modeli]{.kicker}

<!--en:84b3ef16-->
- **$1.5\times$ DDP trafiği:** FSDP toplanan ağırlıkları ileri geçişten sonra serbest bıraktığı için geri geçişte fazladan bir tüm-topla öder ($2$ yerine $3$ toplu iletişim evresi).

<!--en:bd6d5aef-->
- **$k$ büyürken ölçekleme yasası:** GPU eklemek kararlı durum belleğini bölerken ($16N/k \downarrow$), GPU başı iletişim $1.5\,S$ ($k=2$) düzeyinden $3S$ ($k \to \infty$) düzeyine doğru yükselir.

<!--en:d3dd03aa-->
::: {.slide title="İki RTX 4090 Üzerinde Tüm-Topla Bant Genişliği Ölçümü"}

<!--en:37794ebb-->
[Bağlantı Kalibrasyonu]{.kicker}

<!--en:60816398-->
36 blokluk GPT modelimizi $k = 2$ GPU üzerinde çalıştırmadan önce iki RTX 4090 arasında $256\text{ MiB}$ boyutlu bir tüm-topla için $\beta_{\textrm{link}}$ değerini kalibre ediyoruz:

<!--en:af7e39d8-->
- **Tutarlı ana bilgisayar aşamalı bağlantı hızı:** Her GPU, $256\text{ MiB}$ çıktının $(k-1)/k = 1/2$ kadarını ($128\text{ MiB}$) $\sim 2.2\text{--}2.3\text{ GB/s}$ veri yolu bant genişliğinde ($\beta_{\textrm{link}} \approx 0.43\text{--}0.45\text{ ns/B}$) gönderir ve §{sec_multi_gpu_concise} içindeki yalın tüm-indirgeme bağlantı hızıyla eşleşir.

<!--en:378ce7de-->
::: {.slide title="1.9B GPT İçin Bellek, İletişim ve Hesaplama Tahmini"}

<!--en:649eb15a-->
[Adım Tahmini]{.kicker}

<!--en:d0078a9c-->
Şimdi GPU başına $T = 1{,}024$ belirteçlik $b = 2$ dizi ve blok bazlı aktivasyon kontrol noktasıyla $k = 2$ GPU üzerinde 36 blokluk, $1.92\text{B}$ parametreli GPT modelimizin ($S = 4N = 7.7\text{ GB}$) tek bir FSDP adımının tepe belleğini, iletişim süresini ve hesaplama süresini tahmin ediyoruz:

<!--en:ffae7134-->
- **Bellek tahmini ($\le 17\text{ GiB} < 24\text{ GiB}$):** Parçalanmış durum $16N/2 = 14.3\text{ GiB}$ + kontrol noktalı aktivasyonlar ($\sim 1\text{ MiB/token} \times 2{,}048 \approx 2\text{ GiB}$) + 1–2 canlı toplanmış blok ($\sim 0.4\text{ GiB}$) $\approx 16.7\text{ GiB}$.

<!--en:061ae86e-->
- **Süre tahmini ($0.4\text{ s}$ hesaplamaya karşı $\sim 5\text{ s}$ iletişim):** $k = 2$ düzeyinde her GPU $2.2\text{ GB/s}$ PCIe bağlantısı üzerinden $1.5\,S = 11.5\text{ GB}$ iletir ($\sim 5.0\text{ s}$) ve $0.4\text{ s}$ tutan `tf32` aritmetiğini (kontrol noktası almayla belirteç başına $8N$ FLOP) gölgede bırakır.

<!--en:297a373a-->
::: {.slide title="PyTorch İçinde Meta Aygıt İlklemesi ve fully_shard" only="pytorch"}

<!--en:98bce545-->
[PyTorch İçinde FSDP]{.kicker}

<!--en:43f4b79d-->
Başlangıçta hiçbir tekil GPU üzerinde tam $28.6\text{ GiB}$ durumu ayırmamak için modeli sıfır bellekli `'meta'` aygıtında kuruyor, her bloğu `fully_shard` ile parçalıyor ve `to_empty` aracılığıyla yalnızca yerel parçaları bellekte oluşturuyoruz:

<!--en:9a4fa79a-->
- **`fully_shard` neden her bloğu ayrı ayrı sarar:** Blok sınırında sarmak, $1.92\text{B}$ parametreli modelin tamamı yerine her seferinde yalnızca tek bir $50\text{M}$ parametreli bloğun ($\sim 200\text{ MB}$) tüm-topla ile birleştirilmesini güvence altına alır.

<!--en:a01b2fe4-->
::: {.slide title="Çoklu Süreç FSDP Başlangıcında Ana Bilgisayar OOM Önleme" only="pytorch"}

<!--en:081c51a0-->
[İlkleme Disiplini]{.kicker}

<!--en:e6288fc8-->
`torchrun` tek bir ana makinede $k$ işçi süreci başlattığında saf model ilklemesi daha FSDP başlamadan ana bilgisayar RAM belleğini veya GPU VRAM belleğini çökertebilir:

<!--en:d6b2012a-->
- **Tuzak 1 (`fully_shard` öncesinde GPU üzerinde oluşturma):** `fully_shard` öncesinde `d2l.GPT(**config).to(device)` çağırmak kartta $4N = 7.7\text{ GB}$ ayırır; daha büyük modellerde ($7\text{B+}$) bu hemen CUDA OOM hatası tetikler.

<!--en:25bbfbd2-->
- **Tuzak 2 (ana bilgisayar RAM belleğinde $k$ kopya):** $k = 8$ sürecin tamamı $30\text{ GB}$ boyutlu bir modeli aynı anda CPU RAM belleğinde kurup ilklerse $8 \times 30 = 240\text{ GB}$ ana bilgisayar DRAM belleği tüketirler.

<!--en:9474ff4b-->
- **Üretim kalıbı:** `torch.device('meta')` üzerinde kurun $\to$ blok başına `fully_shard` uygulayın $\to$ `model.to_empty(device=device)` ile yerel $1/k$ GPU depolamasını ayırın $\to$ doğrudan parçalanmış `DTensor` nesnelerinin içine ilkleyin veya kontrol noktalarını akıtın.

<!--en:bdf836d1-->
::: {.slide title="JAX İçinde Bildirimsel Parametre ve Aktivasyon Parçalama" only="jax"}

<!--en:4307d10f-->
[JAX İçinde FSDP]{.kicker}

<!--en:9256a6b5-->
JAX içinde FSDP sıfır elle tüm-topla veya indirge-dağıt kodu gerektirir: Her parametre tensörünü $k$ değerine bölünebilen ilk ekseni boyunca parçalarız (`fsdp_sharding`) ve her bloğun aktivasyon çıktısını yığın parçalı (`P('data')`) kalmaya zorlarız:

<!--en:d7362e20-->
- Blok ağırlıkları `'data'` üzerinde parçalandığından ve blok aktivasyonları da
  `'data'` üzerinde parçalandığından XLA, matris çarpımından önce her bloğun ağırlıkları için otomatik olarak bir tüm-topla ve geri geçişte ağırlık gradyanları için bir indirge-dağıt üretir.

<!--en:b42d90d7-->
- **Tam trafik uyumu:** HLO sonuç boyutlarında ($k=2$ için gönderilen baytın $2 \times$ katı), tüm-topla $2S \approx 15.0\text{ GB}$ (gönderilen $S = 7.5\text{ GB}$) ve indirge-dağıt $S/2 \approx 3.8\text{ GB}$ (gönderilen $3.8\text{ GB}$) üretir; toplamda $11.3\text{ GB} \approx 1.5\,S$ eder.

<!--en:c803ae9c-->
::: {.slide title="XLA'nın Planlanan GPU Başı Belleğini ve Bağışını İnceleme" only="jax"}

<!--en:6be3765f-->
[Derleyici Bellek Planı]{.kicker}

<!--en:4b51524b-->
Tek bir adım bile çalıştırmadan `compiled.memory_analysis()` sorgulamak, XLA statik bellek planının GPU başına $24\text{ GiB}$ içine rahatça sığdığını doğrular:

<!--en:30c55f2f-->
- **Arabellek bağışı (`donate_argnums=(0, 1)`):** Eski parçalanmış ağırlık ve Adam moment arabelleklerini ($10.7\text{ GiB} = 12N/2$) güncellenen durum için yerinde yeniden kullanılabilir olarak işaretler; arabellek bağışı olmasaydı optimize edici güncellemesi sırasında eski ve yeni durumları aynı anda tutmak $2 \times 10.7 = 21.4\text{ GiB}$ gerektirir ve OOM hatası tetiklerdi.

<!--en:f7c44630-->
::: {.slide title="Ölçülen FSDP Adımı: 16 GiB Tepe Bellek, %90 İletişim"}

<!--en:dbb2c465-->
[Deneysel Doğrulama]{.kicker}

<!--en:c62bb76c-->
36 blokluk ve $1.92\text{B}$ parametreli GPT adımımızı iki adet $24\text{ GiB}$ RTX 4090 üzerinde çalıştırmak hem bellek hem de süre tahminlerimizi doğrular:

<!--en:02b7140a-->
- **Bellek rahatça sığar:** Her GPU **$\sim 16\text{ GiB}$** düzeyinde tepe yapar ($17\text{ GiB}$ sınırımızın altında) ve hiçbir kartın tek başına tutamayacağı $28.6\text{ GiB}$ durumlu bir modeli eğitir.

<!--en:8f6ea900-->
- **PCIe üzerinde iletişim baskındır:** Her adım **$\sim 5.5\text{ s}$** sürer; GPU 0 **adımın $90\%$ üzerindeki kısmını ($\sim 5.0\text{ s}$) NCCL iletişim çekirdeklerinde** ve yalnızca $\sim 0.4\text{ s}$ kadarını aritmetikte geçirir.

<!--en:b31c925b-->
::: {.slide title="Ana Bilgisayar Aşamalı PCIe ve NVLink 5 Ağlarında FSDP"}

<!--en:1c7e2089-->
[Ara Bağlantı Duyarlılığı]{.kicker}

<!--en:92c65c19-->
- **Ana bilgisayar aşamalı PCIe 4.0 ($\sim 2.2\text{ GB/s}$):** $1.5\,S = 11.5\text{ GB}$ taşımak $0.40\text{ s}$ hesaplamaya karşı $\sim 5.0\text{ s}$ sürer ve adımı derinden bağlantı sınırlı bırakır ($\sim 7\%$ hesaplama payı).

<!--en:580b942d-->
- **NVLink 4/5 ($450\text{--}900\text{ GB/s}$):** Aynı $11.5\text{ GB}$ veri $13\text{--}26\text{ ms}$ içinde, yani o GPU'lardaki tüm adımın hesaplama süresinin altında (B200/H100 `bf16` tepesinde $14\text{--}32\text{ ms}$) tamamlanır.

<!--en:5f61af62-->
- **Blok önceden getirme:** $\ell+1$ bloğunun tüm-topla işlemini $\ell$ bloğunun hesaplamasıyla örtüştürmek $g \le c$ olduğunda iletişimi tamamen gizler.

<!--en:bd7a3f83-->
::: {.slide title="Ne Zaman Parçalamalı, Ne Zaman Biriktirmeyle Çoğaltmalı?"}

<!--en:69e9d074-->
[Karar Rehberi]{.kicker}

<!--en:4c286512-->
- **$16N$ sığdığında (örneğin $24\text{ GiB}$ üzerinde 1 milyar GPT):** **DDP + gradyan biriktirme** kullanın; GPU'lar $m$ mikro yığının tamamı bittikten sonra **küresel adım başına yalnızca bir kez** iletişim kurar.

<!--en:9c457b05-->
- **FSDP biriktirmeli adımlarda PCIe üzerinde neden kaybeder:** FSDP her bloktan sonra ağırlıkları serbest bıraktığından **her bir mikro yığında tüm ağırlıkları iki kez** yeniden toplamak zorunda kalır ($2m\times$ ek PCIe trafiği).

<!--en:a9e82535-->
- **Yükseltme merdiveni:** Yalnızca bellek gereksinimleri zorladıkça DDP $\to$ ZeRO-1/2 $\to$ ZeRO-3 (FSDP) basamaklarını tırmanın.

<!--en:82d02841-->
::: {.slide title="Kavram Kontrolü: ZeRO Belleği, FSDP Trafiği ve Bağlantılar"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:dedd14db-->
Üç parçalama senaryosunu çözün ($S = 4N$: ağırlıkların veya gradyanların tam bir `float32` kopyasının bayt sayısı):

<!--en:f15dc987-->
1. $k = 4$ GPU üzerinde $N = 4 \times 10^9$ parametre ($16N = 64\text{ GB}$ `float32` Adam durumu): Geri geçişten sonra **DDP**, **ZeRO-1**, **ZeRO-2** ve **ZeRO-3 (FSDP)** altında her GPU kaç GB durum tutar?

<!--en:f7419112-->
2. Karma hassasiyetli FSDP kendi `float32` parçalarını korur ama ağırlıkları tüm-topla ile birleştirme ve gradyanları indirge-dağıt işlemlerini `bfloat16` ($2\text{ B}$) biçiminde yapar. `float32` DDP'ye kıyasla adım ve GPU başına kaç bayt iletir?

<!--en:a2522324-->
3. FSDP'yi $k = 2$ GPU'dan $k = 64$ GPU'ya ölçeklediğinizde GPU başı durum belleği hangi çarpanla ve adım başına GPU başı iletişim hacmi hangi çarpanla değişir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:3da1bef2-->
1. GPU başına **DDP ($16N$):** $\mathbf{64\text{ GB}}$; **ZeRO-1 ($(8 + 8/k)N = 10N$):** $\mathbf{40\text{ GB}}$; **ZeRO-2 ($(4 + 12/k)N = 7N$):** $\mathbf{28\text{ GB}}$; **ZeRO-3 / FSDP ($16N/k = 4N$):** $\mathbf{16\text{ GB}}$.

<!--en:c582273f-->
2. **`float32` DDP'den daha az trafik:** Toplu iletişim veri türünü `bfloat16` biçimine yarılamak $S_{\textrm{comm}}$ hacmini $4N \to 2N = S/2$ düzeyine indirir; böylece 3 FSDP evresi $\frac{3(k-1)}{k} \frac{S}{2} = \mathbf{1.5\,\frac{k-1}{k}S}$ bayt taşır (`float32` DDP'nin $\frac{2(k-1)}{k}S$ trafiğinden $25\%$ *daha az* bayt).

<!--en:89b4cc07-->
3. **Bellek $32\times$ azalır** ($16N/2 \to 16N/64$); buna karşılık **GPU başına iletişim neredeyse $2\times$ artar** ($k=2$ için $3(1/2)S = 1.5\,S$ iken $k=64$ için $3(63/64)S \approx 2.95\,S$).

<!--en:9a53155d-->
::: {.slide title="Özet: ZeRO Aşama 1–3 ve FSDP Ödünleşimleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:d851a9dd-->
| Strateji | $k$ GPU arasında parçalanan | Bellek / param (`fp32` Adam) | Adım başına toplu iletişim | Gönderilen bayt / GPU ($S = 4N$) |

<!--en:2e6299c4-->
| **Standart DDP** | Yalnızca mini yığın | $16\text{ B}$ | 1 tüm-indirgeme | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:7123e5aa-->
| **ZeRO Aşama 1** | Optimize edici momentleri ($\mathbf{m}, \mathbf{v}$) | $8 + \frac{8}{k}\text{ B}$ | 1 indirge-dağıt + 1 tüm-topla | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:62977595-->
| **ZeRO Aşama 2** | Momentler + gradyanlar ($\nabla \mathbf{W}$) | $4 + \frac{12}{k}\text{ B}$ | Kovalanmış indirge-dağıt + 1 tüm-topla | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:4432a1a5-->
| **ZeRO Aşama 3 (FSDP)** | Momentler + gradyanlar + ağırlıklar ($\mathbf{W}$) | **$\frac{16}{k}\text{ B}$** | 2 tüm-topla + 1 indirge-dağıt | **$\frac{3(k-1)}{k}S < 3S$** |

<!--en:7014f3c6-->
| **`bf16` iletişimli FSDP** | Tüm durum (ana parçalar `fp32`) | $\frac{16}{k}\text{ B}$ (+ canlı blok) | 2 `bf16` tüm-topla + 1 `bf16` İD | $\frac{1.5(k-1)}{k}S < 1.5S$ |
