<!--en:2e3dfeff-->
# Yinelemeli Sinir Ağları

<!--en:9010c297-->
:numref:`sec_language-model` içindeki sayıma dayalı dil modelleri her belirteci hemen öncesindeki kısa bir öncül penceresinden tahmin eder. Bir trigram modeli yalnızca önceki iki belirtece koşullanır; belgede daha önce geçen hiçbir şeyin tahmin üzerinde en ufak bir etkisi yoktur. Pencereyi doğrudan genişletmek hızla duvara toslar: 20 BPE belirtecini kapsayan bir sayım tablosunun $1024^{20} \approx
10^{60}$ bağlamı izlemesi gerekir; uç uca eklenmiş $m$ adet belirteç gömmesinden oluşan sabit bir pencereyi okuyan bir sinir ağı bile :cite:`Bengio.Ducharme.Vincent.ea.2003` parametre sayısı $m$ ile doğrusal büyürken $m + 1$ adım gerideki her belirtece kör kalır.

<!--en:c144152d-->
:numref:`sec_sequence` içinde kökten farklı bir yaklaşım tanıtmıştık: tüm geçmişi sabit boyutlu bir $\mathbf{h}_{t-1}$ *gizli durum* vektörüne sıkıştıran ve sıradaki belirteci bu özetten tahmin eden *gizil* bir otoregresif model,

<!--en:41496a8b-->
Bu yineleme altında önek ne kadar uzarsa uzasın adım başına hesaplama maliyeti sabit kalır. Bir *yinelemeli sinir ağı* (RNN), $g$ geçiş fonksiyonunu ağırlıkları tüm zaman adımları boyunca paylaşılan bir sinir ağı katmanıyla parametreleştirir :cite:`elman1990finding`. (Zaman adımları boyunca taşınan bir *gizli durum*, tek bir adım içinde girdi ile çıktı arasında oturan ileri beslemeli bir *gizli katmandan* farklıdır.) Bu bölümde RNN dil modelini formüle ediyor, parametrelerini ve hesaplama yükünü sayıyor ve *The Time Machine* üzerinde hem sıfırdan hem de üst düzey çerçeve katmanlarıyla gerçekleştiriyoruz.

<!--en:f018dd4c-->
## Gizli Durumlu Yinelemeli Sinir Ağları

<!--en:12c00de7-->
Bir RNN'yi anlamanın en kolay yolu tek gizli katmanlı bir MLP'den (:numref:`sec_mlp`) başlayıp bir yinelemeli bağlantı eklemektir. Her biri $d$ öznitelikli $b$ örnekten oluşan bir $\mathbf{X} \in \mathbb{R}^{b \times d}$ mini yığını verildiğinde ($n$ simgesi $n$-gram mertebesini gösterdiği için bu bölüm boyunca yığın boyutu için $b$ kullanıyoruz), $\phi$ aktivasyon fonksiyonuna sahip sıradan bir gizli katman şunu hesaplar:

<!--en:cf3f1e54-->
burada $\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ ve $\mathbf{b}_\textrm{h} \in \mathbb{R}^{1 \times h}$ olup ardından $q$ adet logite izdüşüm yapan $\mathbf{O} = \mathbf{H} \mathbf{W}_{\textrm{hq}} +
\mathbf{b}_\textrm{q}$ çıktı katmanı gelir.

<!--en:84910a69-->
Şimdi $t$ zaman adımıyla indislenen bir $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ mini yığın girdileri dizisi aldığımızı varsayalım. Gizli temsilin önceki adımları hatırlayabilmesi için önceki gizli durumu $\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ bir $\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$ yinelemeli ağırlık matrisi aracılığıyla katmana geri besleriz:

<!--en:fffc2b34-->
Aynı beş parametre tensörü (yinelemeli katmandaki $\mathbf{W}_{\textrm{xh}}$, $\mathbf{W}_{\textrm{hh}}$, $\mathbf{b}_\textrm{h}$ ile çıktı katmanındaki $\mathbf{W}_{\textrm{hq}}$, $\mathbf{b}_\textrm{q}$) her adımda ($\mathbf{H}_0 = \mathbf{0}$ durumundan başlayarak) yeniden kullanıldığından parametre sayısı dizi uzunluğundan tamamen bağımsızdır (:numref:`fig_rnn`). Zamanda açılmış biçimiyle bakıldığında $T$ adım boyunca çalışan bir RNN, tüm katmanları aynı ağırlıkları paylaşan $T$ katmanlı ileri beslemeli bir ağdır.

<!--en:f8fdb8bc-->
![Ardışık üç zaman adımı boyunca açılmış gizli durumlu bir RNN. Her adımda aynı ağırlıklar yeniden kullanılır.](../img/mdl-rnn-unfolded.svg)

<!--en:fbe99ae0-->
:eqref:`rnn_h_with_state` içindeki iki matris çarpımının, yatay olarak uç uca eklenmiş girdiler ile dikey olarak üst üste dizilmiş ağırlıkların tek bir çarpımına eşit olduğuna dikkat edin:

<!--en:cc9a3656-->
Buna karşın kütüphaneler bu iki çarpımı ayrı tutar; çünkü eğitim sırasında tüm $\mathbf{X}_1, \ldots, \mathbf{X}_T$ girdileri baştan bilinir ve bu sayede tüm $T$ adım boyunca $\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ çarpımları ardışık zaman döngüsünün dışında topluca hesaplanabilir (:exref:`ex_rnn-input-product` alıştırması).

<!--en:6077e457-->
Dahası yinelemeli bir durum, bir bit akışındaki birlerin birikimli sayısının çift mi yoksa tek mi olduğunu (eşlik) her adımda bildirmek gibi *hiçbir* sabit pencereli modelin çözemeyeceği görevleri çözebilir: sabit herhangi bir $m$ penceresinden daha eski bir biti ters çevirmek son $m$ biti değiştirmeden gerçek eşliği tersine çevirirken, iki birimli bir yinelemeli durum keyfi uzunluklar boyunca eşliği izler.

<!--en:b147e31d-->
### Adım Başına Sabit Bellek

<!--en:429d7ff0-->
$\mathbf{H}_t$ durumunu hesaplamak yalnızca $\mathbf{H}_{t-1}$ ve $\mathbf{X}_t$ tensörlerini gerektirdiğinden adım başına hem bellek hem de hesaplama dizi uzunluğundan bağımsız olarak sabit kalır: $h = 128$ adet `float32` gizli birimle bir dizinin durumu, model ister on belirteç ister bir milyon belirteç okumuş olsun yalnızca 512 bayt yer kaplar. Bu sabit bellek ayak izi aynı zamanda doğası gereği *kayıplı* bir darboğazdır: geçmişteki her belirtecin temsilini dizi uzunluğuyla büyüyen bir maliyet karşılığında saklayan *dikkat* mekanizmasının (:numref:`chap_attention`) aksine önekten hatırlanan her ayrıntı bu 512 bayttan geçmek zorundadır.

<!--en:4279b8d5-->
### RNN Dil Modelleri ve Öğretici Zorlama

<!--en:3389c387-->
Bir RNN dil modeli her adımda bir belirteç kimliği tüketir ve sözcük dağarcığındaki tüm $q = |\mathcal{V}|$ eleman üzerinde sıradaki belirteç için bir dağılım tahmin eder (:numref:`fig_rnn_train`). $t$ adımında mini yığındaki $b$ adet belirteç kimliği, $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ oluşturmak üzere öğrenilmiş bir $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ gömme tablosundan karşılık gelen satırları çeker (bu işlem, sıfırları bellekte oluşturmadan veya sıfırlarla çarpma yapmadan $b \times |\mathcal{V}|$ boyutlu bir one-hot matrisini $\mathbf{E}$ ile çarpmaya matematiksel olarak özdeştir). Yinelemeli katman $\mathbf{H}_t$ durumunu günceller ve $\textrm{softmax}(\mathbf{O}_t)$ çıktısı $P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$ zincir kuralı çarpanlara ayırmasındaki $P(x_{t+1} \mid x_{\leq t})$ dağılımını tanımlar (:numref:`sec_language-model`).

<!--en:b0e9b03b-->
![*The Time Machine* metninin BPE belirteçleri üzerinde öğretici zorlamayla eğitilen bir RNN dil modeli. Hedef dizisi girdinin bir belirteç ileri kaydırılmış halidir; böylece her adım sıradaki belirteci tahmin edecek biçimde eğitilir.](../img/mdl-rnn-lm-shift.svg)

<!--en:203596c9-->
Parametreler ve FLOP'lar nerede toplanır? $|\mathcal{V}| = 1{,}027$ kimlikten oluşan BPE sözcük dağarcığımız (1024 BPE belirteci artı üç özel belirteç), $d = 64$ gömme genişliği ve $h = 128$ gizli boyutu için tablo şöyledir:

<!--en:807410e2-->
| kısım | şekil | parametre sayısı |

<!--en:9e14a303-->
| gömme tablosu $\mathbf{E}$ | $1{,}027 \times 64$ | 65 728 |

<!--en:d1984a18-->
| girdi ağırlığı $\mathbf{W}_\textrm{xh}$ | $64 \times 128$ | 8192 |

<!--en:85ba896f-->
| yinelemeli ağırlık $\mathbf{W}_\textrm{hh}$ | $128 \times 128$ | 16 384 |

<!--en:2d30135b-->
| gizli ek girdi $\mathbf{b}_\textrm{h}$ | $128$ | 128 |

<!--en:ce6928fb-->
| çıktı ağırlığı $\mathbf{W}_\textrm{hq}$ | $128 \times 1{,}027$ | 131 456 |

<!--en:6f1afec4-->
| çıktı ek girdisi $\mathbf{b}_\textrm{q}$ | $1{,}027$ | 1027 |

<!--en:d15b68cc-->
| toplam | | 222 915 |

<!--en:0b77848c-->
Yinelemeli katman yalnızca 24 704 parametreye (modelin %11'i) ve belirteç başına $24{,}576$ çarpma-toplama işlemine karşılık gelirken, sözcük dağarcığı boyutundaki gömme ve çıktı katmanları parametrelerin %89'unu barındırır ve tek başına çıktı izdüşümü $128 \cdot 1{,}027 = 131{,}456$ çarpma-toplama işlemine mal olur.

<!--en:7d5acca7-->
Eğitim sırasında her adımdaki girdi, modelin bir önceki adımda ne tahmin ettiğine bakılmaksızın derlemdeki *gerçek* belirteçtir; bu düzene *öğretici zorlama* (teacher forcing) denir. Bir penceredeki tüm gerçek girdiler baştan bilindiği için tüm pencerenin çapraz entropi kaybı (şaşkınlığın logaritması) tek bir ileri geçişte hesaplanır. Üretim sırasında ise örneklenen ya da açgözlü seçilen her belirteç bir sonraki girdi olarak geri beslenir; bu da tıpkı :numref:`sec_sequence` içindeki çok adımlı sinüs dalgası öngörümüzde olduğu gibi açılımı kendi hatalarına maruz bırakır.

<!--en:6e98ae08-->
## Sıfırdan RNN Dil Modeli

<!--en:8dfc2025-->
Şimdi bu dil modelinin üç bileşenini (yinelemeli hücre, gömme arama ve çıktı katmanı) sıfırdan gerçekleştiriyoruz.

<!--en:a5af1e41-->
### Yinelemeli Hücre

<!--en:d8506adb-->
`RNNScratch` sınıfı, $\phi = \tanh$ ile :eqref:`rnn_h_with_state` parametrelerini saklar. $\mathbf{W}_{\textrm{xh}}$ ve $\mathbf{W}_{\textrm{hh}}$ ağırlıklarını $\sigma = 0.01$ ile $\mathcal{N}(0, \sigma^2)$ dağılımından çekiyor ve $\mathbf{b}_\textrm{h}$ ek girdisini sıfırla ilkliyoruz. Bu ölçekte $\mathbf{W}_{\textrm{hh}}$ matrisinin spektral yarıçapı yaklaşık $\sigma\sqrt{h} \approx 0.11$ olur; dolayısıyla eğitilmemiş bir hücre geçmiş durumunu hızla sönümlendirir ve gerektiğinde yinelemeli ağırlıkları büyütme işini eğitime bırakır.

<!--en:cc37ae95-->
Her ağırlık kendi ilkleyici nesnesini alır. Sabit tohum verilmemiş bir Keras ilkleyicisi her çağrıldığında aynı değerleri döndürür; bu yüzden tek bir paylaşımlı ilkleyici kullanmak $\mathbf{W}_{\textrm{hh}}$ matrisinin ilk satırlarını $\mathbf{W}_{\textrm{xh}}$ matrisinin bir kopyası haline getirirdi.

<!--en:5dff0e62-->
İleri geçiş, (`num_steps`, `batch_size`, `num_inputs`) şekilli `inputs` tensörünün baştaki zaman ekseni üzerinde döngü kurar; dışarıdan bir durum verilmediğinde gizli durumu sıfırlarla ilkler ve son durumla birlikte adım başına tüm gizli durumların listesini döndürür.

<!--en:243cb09c-->
MXNet sürümü hem burada hem de aşağıdaki dil modelinde parametre değerlerini `data()` ile okur.

<!--en:e8fdd30b-->
Eğitim adımı derlendiğinde Python döngüsü her zaman adımı için hücrenin bir kopyası olacak biçimde açılır; dolayısıyla derleme süresi adım sayısıyla büyür. Bu bölümün sonundaki özlü gerçekleştirim, hücreyi `jax.lax.scan` altında çalıştıran ve yalnızca bir kez derleyen `nnx.RNN` katmanını kullanır.

<!--en:90fb5dcf-->
Yinelemeli hücrenin boyutlarını doğrulamak için önce `RNNScratch` sınıfını `(num_steps, batch_size, num_inputs)` şekilli yapay bir `X` mini yığını üzerinde ileri yönde çalıştırıyoruz.

<!--en:0690ee4a-->
Şimdi `outputs` çıktısını üst üste dizmenin `(num_steps, batch_size, num_hiddens)` ürettiğini ve `state` durumunun şeklinin `(batch_size, num_hiddens)` olduğunu doğrulamak üzere (ilerleyen bölümler boyunca yeniden kullanılacak) bir `check_shape` yardımcı fonksiyonu tanımlıyoruz.

<!--en:6cc5196a-->
### Gömme ve Çıktı Katmanları

<!--en:4bf033dd-->
`RNNLMScratch`, bir `rnn` yinelemeli hücresini bir `E` gömme tablosu, bir çıktı izdüşümü (`W_hq`, `b_q`) ve gömmeler ile gizli durumlar üzerindeki isteğe bağlı seyreltme oranlarıyla sarar. Gömme satırları $\mathcal{N}(0, 1)$ dağılımından ilklenirken (birim ölçekli one-hot girdilerle uyumlu olacak biçimde), çıktı ağırlıkları sıfır ek girdi ve $\sigma = 0.01$ ölçeğini kullanır; böylece eğitilmemiş bir model sıfıra yakın logitler ve $|\mathcal{V}|$ değerine yakın bir başlangıç şaşkınlığı üretir. `d2l.Classifier` sınıfından türetme yapmak ortalama çapraz entropi kaybını sağlar ve `validation_step` metodunu ezmek bu kaybı doğrudan kaydederek üstelinin doğrulama şaşkınlığını vermesini mümkün kılar.

<!--en:3dc8aab1-->
Veri yükleyici (`batch_size`, `num_steps`) şekilli mini yığınlar ürettiği için `embedding` metodu `E` tablosunu indislemeden önce belirteç kimliklerinin devriğini alır ve baştaki ekseni zaman olan (`num_steps`, `batch_size`, `num_inputs`) şekilli bir tensör döndürür.

<!--en:53e82fb3-->
`output_layer` metodu adım başına durumları (`batch_size`, `num_steps`, `num_hiddens`) şeklinde üst üste dizer ve paylaşımlı çıktı izdüşümünü tek bir yığınlanmış matris çarpımıyla uygular; `forward` ise gömme arama, seyreltme, yinelemeli hücre ve çıktı izdüşümünü art arda zincirler.

<!--en:5a7fd894-->
`(batch_size, num_steps)` şekilli yapay bir belirteç indisleri mini yığınını `RNNLMScratch` içinden geçirmek, döndürülen `outputs` logit tensörünün `(batch_size, num_steps, vocab_size)` şeklinde olduğunu doğrular.

<!--en:603cdb6a-->
## Gradyan Kırpma

<!--en:22d48032-->
Açılmış bir RNN $T$ adım boyunca aynı geçiş Jacobi matrisini uyguladığından gradyanlar $T$ ile üstel olarak küçülebilir veya büyüyebilir (:numref:`sec_bptt`). Ani bir gradyan sıçraması parametreleri $\eta\|\mathbf{g}\|$ Öklid uzaklığı kadar hareket ettirerek birinci mertebe Taylor yaklaşıklamasının geçerli olduğu yerel bölgeyi aşar ve onlarca güncellemeyi tek adımda boşa çıkarır. $\eta$ öğrenme oranını baştan sona küçültmek yerine *gradyan kırpma*, $\mathbf{g}$ vektörünü $\theta$ yarıçaplı küre üzerine izdüşürerek genel gradyan normunu (tüm model parametreleri üzerinden ortaklaşa hesaplanır) bir $\theta$ eşiğiyle sınırlar:

<!--en:39f3c49c-->
Uzunluğu $\theta$ değerini aşan bir gradyan yönü değiştirilmeden $\theta$ uzunluğuna geri ölçeklenir; daha kısa bir gradyana ise dokunulmaz (:numref:`fig_grad-clipping`).

<!--en:4b7d5c77-->
![$\theta$ yarıçaplı küre üzerine bir izdüşüm olarak gradyan kırpma. Uzun $\mathbf{g}$ gradyanı kendi yönü boyunca $\theta$ uzunluğuna yeniden ölçeklenirken kürenin içindeki $\mathbf{g}'$ gradyanı olduğu gibi bırakılır.](../img/mdl-rnn-grad-clipping.svg)

<!--en:456e09f6-->
`gradient_clip_val` pozitif olduğu her durumda `d2l.Trainer` (:numref:`sec_oo-design`), geri yayılımın hemen ardından ve optimize edici adımından önce :eqref:`eq_grad_clipping` işlemini uygular.

<!--en:3b9ad0e3-->
Aşağıdaki metot her parametrenin gradyanını yerinde yeniden ölçekler.

<!--en:e02a2032-->
Aşağıdaki metot (gerektiğinde yeniden ölçeklenmiş) gradyanları döndürür ve derlenmiş eğitim adımı bunları optimize ediciye iletir.

<!--en:d1945d90-->
JAX eğitici sınıfı derlenmiş eğitim adımının içinde bir optax dönüşümüyle parametreleri güncellediğinden kırpma işlemi de oraya yerleşir: `prepare_optimizer`, `clip_gradients` fonksiyonunu bir optax dönüşümüne çevirir ve modelin optimize edicisinin önüne zincirler.

<!--en:e1f67b84-->
## Eğitim ve Değerlendirme

<!--en:cfd7668e-->
`d2l.TimeMachine` (:numref:`sec_language-model`) kısa romanın 65 741 BPE belirtecini kodlar ve hiçbir doğrulama belirtecinin eğitim hedefi olarak görünmemesi için aralarında 32 pencerelik bir boşluk bırakılmış 50 000 eğitim ve 5000 doğrulama penceresinden oluşan $T = 32$ uzunluklu örtüşen pencere mini yığınları üretir. Her pencere $\mathbf{H}_0 = \mathbf{0}$ durumundan başladığı için geri yayılım 32 adımla *kısaltılmış* olur (:numref:`sec_bptt`).

<!--en:f721ac6e-->
### Yalın Model ve Kırpmanın Rolü

<!--en:c57174fa-->
İlk olarak 222 915 parametreli temel modelimizi ($d = 64$, $h = 128$, seyreltmesiz) $\eta = 4$ SGD öğrenme oranıyla oluşturuyoruz.

<!--en:ee526c68-->
Eğitim başlamadan önce SGD'nin onu ne kadar hareket ettirdiğini ölçebilmek için `model.E` rastgele başlangıç gömme matrisinin bir NumPy kopyasını `E_init` içinde saklıyoruz.

<!--en:5d567f25-->
Ardından eğitilmemiş modelin `ppl_init` başlangıç doğrulama şaşkınlığını hesaplıyor ve `gradient_clip_val=1` gradyan kırpma ayarıyla `model` nesnesini 10 dönem boyunca eğitiyoruz.

<!--en:949ad032-->
Son doğrulama çapraz entropi kaybı olan `trainer.history['val_loss'][-1]` değerinin üstelini almak eğitilmiş temel modelin `ppl_plain` doğrulama şaşkınlığını verir.

<!--en:24a5e874-->
Başlangıç doğrulama şaşkınlığı $|\mathcal{V}| = 1{,}027$ yakınındadır ve kaybı ilk dönem sırasında çoğu kez başlangıç değerinin epey üzerine sıçrasa da on dönemin sonunda kırpılmış model yaklaşık 85 ile 100 arasında bir doğrulama şaşkınlığına ulaşır (bu sırada 222 915 parametre 50 000 eğitim belirtecine aşırı öğrenmeye başladıkça eğitim şaşkınlığı bu değerin yarısının altına iner).

<!--en:ec1de8a8-->
$\eta = 4$ değerinde gradyan kırpmanın neden vazgeçilmez olduğunu görmek için bire bir aynı mimariye ve öğrenme oranına sahip yeni bir temel model örneği kuran `unclipped_model()` yardımcı fonksiyonunu tanımlıyoruz.

<!--en:f550ae6b-->
Şimdi sabit tohum verilmemiş üç bağımsız örneği gradyan kırpma olmadan eğitiyor, her çalıştırmanın dönem dönem doğrulama şaşkınlıklarını `ppl_runs` içine kaydediyor ve tepe ile son değerlerini raporluyoruz.

<!--en:f22ae1c6-->
`ppl_runs` içindeki üç kırpılmamış yörüngeyi kırpılmış `ppl_clipped` temel modeliyle karşılaştırmalı olarak logaritmik eksende çizmek kararsızlığı açıkça gözler önüne serer.

<!--en:0a3bc933-->
Kırpma olmadığında gradyan sıçramaları doğrulama şaşkınlığını kimi zaman eğitilmemiş temel düzey olan 1,027, hatta çok daha yüksek değerlere fırlatacak biçimde şiddetle zıplatır ve çalıştırmaların çoğu kırpılmış modelin iki katından yüksek bir şaşkınlıkla sona erer. Kırpılmış doğrulama şaşkınlığımızı bayt başına bite (:numref:`subsec_bits-per-byte`) dönüştürmek için $\log_2 \textrm{ppl}$ değerini BPE belirteci başına ortalama UTF-8 bayt sayısına ($\approx 2.8$) böleriz:

<!--en:f07d3772-->
### SGD Altında Gömmeler ve Seyreltmeli Daha Geniş Model

<!--en:a1eb4ecc-->
On dönemlik SGD boyunca $\mathbf{E}$ tablosunun her bir satırının ne kadar yer değiştirdiğini incelemek ikinci bir darboğazı açığa çıkarır. Önce eğitilmiş gömme tablosunu `E_final` adlı bir NumPy dizisine çıkarıyoruz.

<!--en:1fa5b557-->
Tüm sözcük dağarcığı satırları boyunca `E_final` ile `E_init` arasındaki bağıl Öklid yer değiştirmesi olan `change` büyüklüğünü hesaplamak her belirteç vektörünün ne kadar az hareket ettiğini ortaya koyar.

<!--en:4e7ea808-->
$i$ satırı yalnızca $i$ belirtecinin geçtiği konumlardan gradyan aldığı ve kayıp bir mini yığındaki tüm $1{,}024 \times 32 = 32{,}768$ belirteç üzerinden ortalandığı için nadir veya orta sıklıktaki belirteçler tekbiçimli bir SGD öğrenme oranı altında çok küçük gradyanlar alır ve $\mathbf{E}$ neredeyse donmuş halde kalır. Adam (:numref:`sec_adam`) gibi uyarlamalı optimize ediciler gömmeleri çok daha uzağa taşımak üzere koordinat başına adım büyüklüklerini yeniden ölçeklese de (alıştırmalarda inceleniyor), bu sorunu doğrudan SGD içinde de çözebiliriz: gömmeyi $d = 64$ değerinden $d = 512$ değerine genişletmek yoğun biçimde güncellenen $\mathbf{W}_{\textrm{xh}}$ girdi matrisine çok daha zengin bir rastgele öznitelik tabanı sunarken, seyreltme eklemek (gömmelerde 0.1, gizli durumlarda 0.5) aşırı öğrenmeyi dizginler.

<!--en:46865f07-->
Bu daha geniş ve düzenlileştirilmiş modeli aynı `lr=4` öğrenme oranı ve `gradient_clip_val=1` kırpma eşiğiyle 10 dönem boyunca eğitiyoruz.

<!--en:58e26265-->
Son doğrulama kaybından hem `ppl_scratch` doğrulama şaşkınlığını hem de buna karşılık gelen bayt başına bit cinsinden sıkıştırma oranını hesaplıyoruz.

<!--en:dc7aad2b-->
Doğrulama şaşkınlığı 85–100 aralığından yaklaşık 60 düzeyine düşerek bayt başına bit değerini 2.3–2.4 aralığından yaklaşık 2.1 düzeyine indirir.

<!--en:62e01890-->
### Kneser–Ney ile Karşılaştırma ve Etkin Bağlam Ufku

<!--en:a77bfe1a-->
Bayt başına 2.1 bit değeri aradeğerlemeli Kneser–Ney düzgünleştirmesiyle (:numref:`subsec_kneser-ney`) karşılaştırıldığında nasıl bir yerde durur? Kneser–Ney trigramının :numref:`sec_language-model` içinde ulaştığı bayt başına $1.9$ bit ölçüt olarak alınamaz: o sayı yalnızca harflere ve boşluklara indirgenmiş küçük harfli metin üzerinde ölçülmüştü; bu bölüm ise büyük harfleri, noktalama işaretleri ve satır sonlarıyla ham kısa romanı modeller. Bu nedenle bire bir aynı 50 000 BPE eğitim belirteci üzerinde Kneser–Ney $n$-gramlarını ($n = 2, 3, 4$) kuruyor ve bunları her belirtecin 32 belirteçlik doğrulama penceresinin son hedefi olarak puanlandığı `val[32:]` üzerinde değerlendiriyoruz.

<!--en:dff26740-->
Eğitilmiş RNN modelimizi bire bir aynı ayrılmış `val[32:]` belirteçleri üzerinde puanlamak için son hedefi `val[32:]` aralığını kapsayan `[start:stop]` doğrulama pencereleri dilimini seçiyoruz.

<!--en:576dfbc0-->
`model` nesnesini değerlendirme kipinde `data.X[start:stop]` üzerinde 1024 pencerelik yığınlar halinde çalıştırmak, pencerenin tüm 32 adımı boyunca konuma göre hedef log-olasılıklarını tutan `logp` matrisini toplar.

<!--en:dedd5c8c-->
RNN ile trigram neredeyse aynı ortalamaya ulaşır. Peki aynı tahminleri mi yaparlar? `logp` matrisinin son sütunu `lp_kn` ile aynı `val[32:]` belirteçlerini puanladığı için iki modeli belirteç belirteç karşılaştırabiliriz. Ayrıca sinirsel bir dil modelini sayıma dayalı bir modelle birleştirmenin olağan yolu olan $0.5\, P_\textrm{RNN} + 0.5\, P_\textrm{KN}$ eşit karışımını da puanlıyoruz :cite:`Mikolov.Kombrink.Burget.ea.2011`.

<!--en:5cbd35b8-->
İki model ortalamada berabere kalır ama belirteç bazında aynı değildir. RNN belirteçlerin yaklaşık yarısında, trigram ise diğer yarısında daha yüksek olasılık atar ve karışım modeli trigramın bayt başına yaklaşık 0.06 bit altına inerek her iki bileşenini de geride bırakır.

<!--en:7b751c7f-->
Bir karışım yalnızca bileşenlerinin uyuşmadığı yerlerde kazanç sağlayabileceğinden bu iki model metin hakkında kısmen farklı şeyler öğrenmiştir. Bu durum beraberliği daha az değil, daha çok şaşırtıcı kılar. Geçmişten 32 belirteç okuyan yinelemeli bir ağ, neden yalnızca iki belirteç geriye bakan bir Kneser–Ney trigramıyla hemen hemen aynı $\approx 2.1$ bayt başına bit değerine iner? Eğitilmiş RNN'nin gerçekte ne kadar bağlam kullandığını görmek için $1, \ldots, 32$ pencere konumlarının her birindeki ortalama doğrulama bayt başına bit değerini Kneser–Ney trigram temel çizgisine karşı çiziyoruz.

<!--en:4c72dc90-->
Tanı eğrisi bu beraberliği açıklar. Kazancın neredeyse tamamı kaybı yaklaşık 0.15 azaltarak bayt başına yaklaşık 2.3 bitten 2.14 bite indiren ikinci bağlam belirteciyle gelir. Üçüncü belirteç yüzde bir ya da iki ekler; 4. konumdan 32. konuma kadar ise eğri dümdüzdür. Gizli durum ileri geçişte 32 belirtecin tümüne bağlı *olabilse* de eğitilmiş model yalnızca son iki veya üç belirteçten yararlanır.

<!--en:d949a1e6-->
Neden bu kadar az? Açıklamalardan biri optimizasyondur: hücreye uzak bir belirteci kullanmayı öğretecek gradyan, :numref:`sec_bptt` içinde ölçeceğimiz üzere geriye dönüş yolundaki her adımda küçülür. Diğer açıklama ise veridir: 50 000 eğitim belirteci, bir belirteç hakkında iki veya üç konumdan daha önceki belirteçlerden öğrenilebilecek pek az sinyal barındırıyor olabilir. Yukarıda yazdırılan Kneser–Ney modelleri ikinci açıklamayı destekler. Sönümlenebilecek hiçbir gradyan olmaksızın sayımla kurulurlar ve aynı noktada doyuma ulaşırlar: trigram bigramı bayt başına 0.15 bit iyileştirirken 4-gram trigramı yalnızca 0.01 iyileştirir. Deneyimiz bu iki açıklamayı birbirinden ayıramaz. Temiz bir sınama, aynı belirteçler üzerinde eğitilen ve gradyanları uzun gecikmeler boyunca hayatta kalan bir model gerektirir; :numref:`chap_modern_rnn` bu tür modelleri kurar.

<!--en:6aa8a5c8-->
## Metin Üretimi

<!--en:b410e663-->
Dil modelimiz eğitildikten sonra `predict` aracılığıyla otoregresif biçimde metin üretir: önce kullanıcının önek belirteçleri üzerinde gizli durumu ısıtır, ardından seçilen her belirteci bir sonraki girdi olarak geri besleyerek `num_tokens` adet devam belirteci üretir (`temperature=0.0` olduğunda açgözlü argmax kullanarak, aksi durumda ise sıcaklıkla ölçeklenmiş softmax dağılımından örnekleyerek; bkz. :numref:`sec_decoding`).

<!--en:d510cc22-->
`'The Time Traveller'` isteminden 50 belirteçlik bir devam metni üreterek `model.predict` metodunu açgözlü kod çözmeyle (`temperature=0.0`) sınayalım.

<!--en:d85ce0df-->
Açgözlü kod çözme deterministik olduğundan gizli durum yakın geçmişteki bir ifadeyi yeniden ziyaret ettiği anda bu döngünün içinde sonsuza dek dönüp durur; bu hata kipini :numref:`sec_decoding` içinde inceliyor ve düzeltiyoruz.

<!--en:d52bb9d8-->
## Özlü Gerçekleştirim

<!--en:682f888a-->
Çerçevelerin sunduğu yinelemeli katmanlar, yinelemeli adımı ve zaman döngüsünü optimize edilmiş alt düzey çekirdeklerde kaynaştırır. Aşağıdaki `RNN` modülü `RNNScratch` sınıfının arayüzüyle ve ilklemesiyle eşleşir; `RNNLM` ise yerleşik gömme ve doğrusal katmanları takarak `RNNLMScratch` sınıfından türetilir.

<!--en:609d0f40-->
Gluon kütüphanesinin yinelemeli katmanı biri girdi terimi, diğeri yinelemeli terim için olmak üzere iki ek girdi vektörü tutar. Bunların toplamı $\mathbf{b}_\textrm{h}$ rolünü üstlenir ve ikisi de sıfırdan başlar. Gluon'un varsayılan aktivasyonu ReLU olduğundan açıkça tanh istiyoruz.

<!--en:ad602df2-->
`nn.RNN` katmanı biri girdi terimi, diğeri yinelemeli terim için olmak üzere iki ek girdi vektörü tutar. Bunların toplamı $\mathbf{b}_\textrm{h}$ rolünü üstlenir ve ikisi de sıfırdan başlar.

<!--en:db30b25a-->
`SimpleRNN` yığın öncelikli girdiler alır; bu nedenle `forward` girişte ve çıkışta devrik alır. `RNNScratch` içinde olduğu gibi her ağırlık kendi ilkleyici nesnesini alır.

<!--en:33109d39-->
Flax NNX, yalın bir yinelemeli hücre için `SimpleCell` sınıfını sunar. Bu hücre tek bir zaman adımını ve açık bir gizli durumu tüketir; `nnx.RNN` ise onu girdi dizisi boyunca tarar. Hücrenin girdi izdüşümü ek girdiyi taşırken yinelemeli izdüşümünde ek girdi yoktur; dolayısıyla tıpkı `RNNScratch` gibi hücrede tek bir ek girdi vektörü bulunur.

<!--en:2a748ce1-->
`nn.Embedding` satırlarını varsayılan olarak $\mathcal{N}(0, 1)$ dağılımından çeker; `nn.Linear` ağırlıkları ise açıkça ayarlanır.

<!--en:0cf1b81e-->
Üst düzey gerçekleştirimimizi doğrulamak için `RNN` ve `RNNLM` sınıflarını aynı hiperparametrelerle ($d = 512$, $h = 128$ ve seyreltme) oluşturuyoruz.

<!--en:814872c1-->
Şimdi kaynaştırılmış yinelemeli çekirdeği sıfırdan gerçekleştirimin gerçek çalışma süresinin çok küçük bir kesrinde çalıştırarak `RNNLM` modelini `gradient_clip_val=1` ile 10 dönem boyunca eğitiyoruz.

<!--en:c5c17e00-->
Son olarak `'The Time Traveller'` isteminden üretilen 30 belirteçlik açgözlü devam metniyle birlikte özlü modelin `ppl_concise` doğrulama şaşkınlığını raporluyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:3a785703-->
Yinelemeli bir sinir ağı, tüm zaman adımları boyunca paylaşılan ağırlıkları kullanarak sabit boyutlu bir gizli durumu mevcut girdiden ve önceki durumdan günceller; geçmişi kayıplı bir durum vektörüne sıkıştırma pahasına adım başına sabit bellek ve sabit hesaplama elde eder. Bir RNN dil modeli; bir gömme tablosunu, bir $\tanh$ yinelemeli hücresini ve sözcük dağarcığı boyutunda bir çıktı izdüşümünü (temel modelimizin parametrelerinin %89'u burada bulunur) eşleştirir ve belirteç başına çapraz entropiyi en aza indirmek üzere öğretici zorlamayla eğitilir. Genel gradyan kırpma (:eqref:`eq_grad_clipping`), yüksek öğrenme oranlarında patlayan gradyan sıçramalarının eğitimi raydan çıkarmasını önler. *The Time Machine* üzerinde seyreltmeli daha geniş bir gömme, SGD ile eğitilen RNN modelini bayt başına $\approx 2.1$ bit düzeyine getirerek aradeğerlemeli bir Kneser–Ney trigramıyla berabere bırakır: eğitilmiş yalın RNN fiilen bağlamın yalnızca son iki veya üç belirtecinden yararlanır. :numref:`sec_bptt` gradyanlarının ne kadar uzağa eriştiğini ölçer.

<!--en:2294243a-->
## Alıştırmalar

<!--en:fe189bae-->
1. **Girdi çarpımını ayırma.** :eqref:`rnn_h_with_state` içindeki girdi ve durum sırasıyla $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ ve $\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ olsun.
    1. Eğitim sırasında bir pencerenin $\mathbf{X}_1, \ldots, \mathbf{X}_T$ girdilerinin tamamı ilk zaman adımı hesaplanmadan önce bilinir. $\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ ve $\mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}}$ çarpımlarından hangisi tüm $T$ adım için tek bir matris çarpımıyla hesaplanabilir ve çarpanlarının şekilleri nedir? Hangi çarpım zaman adımları üzerindeki ardışık döngünün içinde kalmalıdır ve neden?
    1. Döngü içinde kalan adım başına iş yükünü uç uca eklenmiş $[\mathbf{X}_t, \mathbf{H}_{t-1}]$ biçiminin adım başına iş yüküyle karşılaştırın. Üretim sırasında $t$ adımındaki girdi, $t-1$ adımında üretilen belirteçtir. Ayrı biçimin üstünlüğü orada da sürer mi?
   :exlabel:`ex_rnn-input-product`

<!--en:f74cda98-->
1. **Maruz kalma yanlılığı.** Öğretici zorlama (:numref:`subsec_teacher-forcing`) her eğitim adımını gerçek öneke koşullarken üretim aşaması her adımı modelin daha önceki kendi çıktılarına koşullar. Ortaya çıkan bu uyumsuzluğa *maruz kalma yanlılığı* denir :cite:`Ranzato.Chopra.Auli.ea.2016`.
    1. Üretim aşamasının her belirteci modelin sonraki belirteç dağılımından örneklediğini ve öneki doğru olduğu her durumda modelin doğru sonraki belirtece $1 - \epsilon$ olasılık atadığını varsayın. Üretilen $T$ belirtecin hiç hata içermeme olasılığı nedir? Bunu $\epsilon = 0.01$ ve $T = 100$ için hesaplayın.
    1. *Planlı örnekleme* :cite:`Bengio.Vinyals.Jaitly.ea.2015` eğitim sırasında modeli kendi çıktılarına maruz bırakır: her adımda belirli bir olasılıkla girdi gerçek belirteç yerine bir önceki adımda modelin tahmininden örneklenen bir belirteç olur. Bu yaklaşım :numref:`subsec_teacher-forcing` tartışmasının dayandığı öğretici zorlamanın hangi özelliğinden vazgeçer ve bir eğitim penceresinin hesaplanmasını nasıl değiştirir?

<!--en:33a7f09f-->
1. **Yineleme içinde pencere.** Sinirsel $n$-gram son $m$ girdi gömmesinden oluşan sabit bir pencereyi okur. :eqref:`rnn_h_with_state` içinde $\phi$ fonksiyonunu birim dönüşüm ve $\mathbf{b}_\textrm{h} = \mathbf{0}$ alın; duruma $h = md$ birim verin.
    1. $\mathbf{H}_0 = \mathbf{0}$ durumundan başlayarak her $t \geq m$ için durumun $\mathbf{H}_t = [\mathbf{X}_t, \mathbf{X}_{t-1}, \ldots, \mathbf{X}_{t-m+1}]$ uç uca eklemesi olmasını sağlayacak biçimde $\mathbf{W}_{\textrm{xh}}$ ve $\mathbf{W}_{\textrm{hh}}$ matrislerini seçin.
    1. $\mathbf{W}_{\textrm{hh}}^m = \mathbf{0}$ olduğunu gösterin ve bunun neden $m$ adımdan daha eski hiçbir girdinin $\mathbf{H}_t$ durumunu etkilemediği anlamına geldiğini açıklayın.
    1. $d = 256$ ve $m = 20$ için bu yapı kaç durum birimine ihtiyaç duyar? Durumu yalnızca 256 birimli olan bir RNN'nin pencereyi saklamak yerine ne yapması gerektiğini açıklayın.

<!--en:39513a7a-->
1. [code] **Bir çarpım olarak gömme arama.** $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ bir gömme tablosu olsun ve $\mathbf{x}$, $b$ belirteçlik bir mini yığının belirteç kimliklerini tutsun.
    1. Girdileri bir kez $\mathbf{x}$ vektörünün indislediği $\mathbf{E}$ satırlarını seçerek, bir kez de $\mathbf{x}$ vektörünün $b \times |\mathcal{V}|$ boyutlu one-hot matrisi ile $\mathbf{E}$ çarpımı olarak hesaplayın ve iki sonucun uyuştuğunu doğrulayın. $d = b = 256$ ile $|\mathcal{V}| \in \{10^3, 10^4, 10^5\}$ için ikisinin de süresini ölçün ve her birinin çalışma süresinin $|\mathcal{V}|$ ile nasıl büyüdüğünü belirtin.
    1. Seçilen satırların tüm elemanlarının toplamının otomatik türev almayla $\mathbf{E}$ matrisine göre türevini alın. Gradyanın hangi satırları sıfırdan farklıdır ve belirteci mini yığında birkaç kez geçtiğinde ilgili satır ne içerir? Rastgele birörnek çekilen $b = 256$ kimlik ve $|\mathcal{V}| = 10^4$ için sıfırdan farklı gradyan alan satırların oranını tahmin edin.

<!--en:4d502de9-->
1. **Her pencerenin ötesinde eşlik.** ● $x_1, x_2, \ldots$ bir bit dizisi ve $t$ adımında istenen çıktı $x_1 + \cdots + x_t$ toplamının eşliği olsun.
    1. Sonlu $m$ ne olursa olsun yalnızca son $m$ girdiyi okuyan hiçbir modelin $m$ uzunluğunu aşan bir dizinin her adımında doğru çıktıyı üretemeyeceğini gösterin.
    1. $\phi$ bir eşik aktivasyonu olsun. İki gizli birime sahip ve çıktısı her dizi uzunluğu için her adımda eşliğe eşit olan :eqref:`rnn_h_with_state` biçiminde bir RNN kurun. Ağırlıkları verin ve tek bir gizli birimin yeterli olmadığını gösterin.
    1. Daha sonraki tüm adımlardaki çıktıların doğru olabilmesi için gizli durumun $x_1, \ldots, x_t$ hakkında kaç bitlik bilgi tutması gerekir? Bunu :numref:`subsec_rnn-constant-memory` içinde durumun kayıplı sabit boyutlu bir özet olarak betimlenmesiyle ilişkilendirin.

<!--en:b449ffe5-->
1. [code] **Gradyan kırpma ablasyonu.** `d2l.Trainer`, `gradient_clip_val` pozitif olduğu her durumda :eqref:`eq_grad_clipping` izdüşümünü uygular.
    1. İlk dönemin her güncellemesinde kırpma öncesindeki gradyan normunu kaydedin ve çizin. Kırpma ne sıklıkla ve ne zaman devreye girer?
    1. Bu bölümdeki kırpılmamış çalıştırmaların çoğu `lr=4` değerinde sıçrama yaptı. Arka arkaya üç kırpılmamış çalıştırma doğrulama şaşkınlığında sıçrama olmadan eğitilene kadar öğrenme oranını yarıya indirin. On dönem sonundaki doğrulama şaşkınlıkları `lr=4` düzeyindeki kırpılmış çalıştırmayla karşılaştırıldığında nasıldır? Öyleyse kırpma neyi mümkün kılar?
    1. `RNNScratch` içinde $\tanh$ yerine ReLU koyun ve kırpmalı ve kırpmasız olarak yeniden eğitin. Kırpma hâlâ gerekli midir? Gizli durumun değer aralığı açısından $\tanh$ hücresinden farkını açıklayın.

<!--en:cc145ae6-->
1. [code] **Kullanılabilir geçmiş.** Her eğitim penceresi sıfır durumundan başladığı için model hiçbir zaman `num_steps` belirteçten daha fazla bağlam kullanmak üzere eğitilmez ve konuma göre kayıp eğrisi bundan çok daha azını kullandığını göstermişti. Buna karşılık `predict` durumu tüm önek ve üretilen her belirteç boyunca taşır. Eğitilmiş modeli ardışık 512 doğrulama belirteci üzerinde iki şekilde değerlendirin: eğitimdeki gibi her 32 belirteçte bir durumu sıfırlayarak ve durumu tüm 512 belirteç boyunca taşıyarak. İkisinin ortalama çapraz entropisini karşılaştırın. Taşınan durum yardımcı mı olur, zarar mı verir yoksa fark yaratmaz mı; bu yanıt modelin eğitim ufkunun ötesinde ulaştığı durumlar hakkında ne söyler?

<!--en:afee1e6d-->
1. [code] **Adam.** Daha geniş gömmeli modeli SGD yerine :numref:`sec_adam` içindeki Adam optimize edicisiyle eğitin: `RNNLMScratch` sınıfından alt sınıf türetin, 0.003 öğrenme oranlı Adam döndürmek üzere `configure_optimizers` metodunu ezin ve kırpmayı 1 değerinde tutun.
    1. `emb_dropout=0.2` ile `val[32:]` belirteçlerini yukarıdaki karşılaştırmada olduğu gibi puanlayın ve bayt başına bit değerini SGD modeli, Kneser–Ney trigramı ve 4-gramı ile $\lambda = 0.5$ düzeyindeki RNN ve trigram karışımıyla karşılaştırın.
    1. `emb_dropout=0.1` ve 0.2 ile her dönemden sonra doğrulama kaybını kaydedin. Hangi dönemde en düşüktür ve sonrasında ne olur?
    1. Eğitim sırasında gömme satırlarının ne kadar yer değiştirdiğini yeniden ölçün. Adam bunları neden SGD'den daha uzağa taşır?

<!--en:03c85530-->
1. [code] **Sözcük dağarcığı boyutu ve bayt başına bit.** ● Daha geniş gömmeli modeli `d2l.TimeMachine` içinde 512, 1,024, 2,048, ayrıca 4096 `vocab_size` değerleri için yeniden eğitin. Pencere sayısı sözcük dağarcığı boyutuna bağlı olduğundan orana göre bölün: `n = len(data.X)` değerini okumak için her veri kümesini bir kez kurun, ardından `num_train=int(0.8 * n)` ve `num_val=n - int(0.8 * n)` ile yeniden kurun. (`data.num_train` özniteliğini sonradan atamak, doğrulama belirteçlerini eğitim hedeflerinin dışında tutan adımı atlardı.) Böylece her model metnin yaklaşık aynı aralığı üzerinde eğitilir ve doğrulanır. Belirteç başına şaşkınlıkları karşılaştırılabilir olmadığından modelleri bayt başına bit ölçütüyle karşılaştırın.
    1. Hangi sözcük dağarcığı boyutu en düşük bayt başına bit değerini verir?
    1. Gömme tablosunun ve çıktı katmanının parametre sayıları ile derlemin belirteç cinsinden uzunluğu sözcük dağarcığı boyutuyla nasıl değişir? Ölçtüğünüz eğilimi bu etkilerden hangisi en iyi açıklar?

<!--en:3b35e499-->
1. [code] **Kitaplar arası genelleme.** ● `d2l.TimeMachine` sınıfından alt sınıf türetin ve *The War of the Worlds* (Project Gutenberg e-kitap 36) gibi farklı bir H. G. Wells romanının metnini döndürmek üzere `_download` metodunu ezin. Belirteçleyiciyi ve modeli bu metin üzerinde eğitin.
    1. İkisini de yeni romanın belirteçleyicisiyle kodlayarak modeli kendi romanının ayrılmış metni ve *The Time Machine* üzerinde değerlendirin. Her ikisi için de şaşkınlığı ve bayt başına bit değerini raporlayın.
    1. Değerlendirilen bir metnin belirteç başına sürpriz değeri için $s = \log_2(\textrm{ppl})$ ve belirteç başına bayt sayısı için $b$ yazın; böylece bayt başına bit $s / b$ olur. *The Time Machine* (TM) üzerindeki bayt başına bit değerinin yeni romanın ayrılmış metni (own) üzerindeki bayt başına bit değerine oranı şöyle çarpanlara ayrılır:
       $$\frac{s_\textrm{TM}}{s_\textrm{own}} \cdot \frac{b_\textrm{own}}{b_\textrm{TM}}.$$
       İlk çarpan modelin tahminlerini, ikincisi ise belirteçleyicinin sıkıştırmasını yansıtır. Her iki çarpanı da ölçün. Hangisi birden daha uzaktadır?

<!--en:f1f28c08-->
[Tartışmalar](https://d2l.discourse.group/t/336)

<!--en:f55f9823-->
[Tartışmalar](https://d2l.discourse.group/t/486)

<!--en:a25c74e6-->
[Tartışmalar](https://d2l.discourse.group/t/1052)

<!--en:63d2c5d7-->
[Tartışmalar](https://d2l.discourse.group/t/18014)

<!--en:6096a66f-->
Yinelemeli Sinir Ağları<br>**gizli durum yinelemesi · ağırlık paylaşımı · sabit bellek · öğretici zorlama · gradyan kırpma · Kneser–Ney karşılaştırması · çerçeve API'leri**

<!--en:c90cea75-->
::: {.slide title="Sabit Pencereli Sinirsel Modeller Neden Ufuk Duvarına Çarpar?"}

<!--en:726403da-->
[Motivasyon ve Gizil Otoregresif Durum]{.kicker}

<!--en:9ad13ba0-->
- **Doğrusal parametre artışı ve keskin sınır:** $d$ genişliğindeki $m$ gömmeyi uç uca eklemek gecikme başına $d \times h$ ağırlık eklerken ($d=64, h=128$ için $+8{,}192$) $t - m - 1$ adımındaki belirtece kör kalır.

<!--en:a79209c3-->
- **Paylaşımlı ağırlıklı yinelemeli durum:** Bir **RNN**, öneki her adımda paylaşımlı ağırlıklarla güncellenen sabit boyutlu bir $\mathbf{h}_t \in \mathbb{R}^h$ vektörüne sıkıştırarak her $T$ uzunluğunda parametre sayısını ve adım başına hesaplamayı $O(1)$ düzeyinde tutar.

<!--en:1a8e05db-->
::: {.slide title="MLP Gizli Katmanından Yinelemeli Duruma"}

<!--en:bac143a7-->
[Yinelemeli Katman Formülasyonu]{.kicker}

<!--en:6cfe2fa3-->
- **Mini yığın gösterimleri:** Yığın boyutu $b$, gömme genişliği $d$, gizli durum boyutu $h$, sözcük dağarcığı boyutu $q = |\mathcal{V}|$ ve doğrusal olmayan dönüşüm $\phi = \tanh$.

<!--en:53298d65-->
- **Beş paylaşımlı parametre tensörü:** $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}}, \mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ tensörleri $\mathbf{H}_0 = \mathbf{0}$ durumundan başlayarak her zaman adımında yeniden kullanılır.

<!--en:c1c8cb39-->
::: {.slide title="Paylaşımlı Ağırlıklarla Bir RNN'yi Zaman Boyunca Açma"}

<!--en:73cb4c60-->
[Zamansal Açılım ve Durum Kalıcılığı]{.kicker}

<!--en:6b010e92-->
$T$ zaman adımı boyunca açıldığında bir RNN, her katmanının özdeş $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}})$ ağırlıklarını paylaştığı $T$ katmanlı derin bir ileri beslemeli ağdır:

<!--en:4cdc5a39-->
- **1B skaler dürtü izi:** $h_0 = 0$ ve $(x_1, x_2, x_3) = (1, 0, 0)$ dürtüsüyle $h_t = \tanh(x_t + 0.5\,h_{t-1})$ bağıntısını ele alalım:
  * $t = 1$: $h_1 = \tanh(1 + 0) = 0.76$
  * $t = 2$: $h_2 = \tanh(0 + 0.5 \times 0.76) = 0.36$
  * $t = 3$: $h_3 = \tanh(0 + 0.5 \times 0.36) = 0.18$

<!--en:ab60d366-->
- **Yinelemeli bellek kalıcılığı:** Girdi $0$ değerine döndükten sonra bile başlangıç dürtüsü zaman boyunca varlığını sürdürür ve $\mathbf{W}_{\textrm{hh}}$ matrisinin belirlediği bir hızla sönümlenir.

<!--en:49847cd2-->
::: {.slide title="Uç Uca Eklenmiş Girdiler ve Yığınlanmış Girdi İzdüşümleri"}

<!--en:951915fb-->
[Doğrusal Cebir ve Sistem Optimizasyonu]{.kicker}

<!--en:63e0fdcd-->
- **İki çarpım neden ayrı tutulur:** Öğretici zorlamalı eğitim sırasında penceredeki tüm $T$ adet $\mathbf{X}_1, \ldots, \mathbf{X}_T$ girdisi baştan bilinir.

<!--en:9f36cd84-->
- **$\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$ çarpımını döngü dışına taşıma:** Çerçeveler $T$ girdi izdüşümünün tamamını tek bir $(Tb \times d) \times (d \times h)$ GPU GEMM işleminde yığınlayarak $t$ üzerindeki ardışık döngü içinde yalnızca $\mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$ çarpımını bırakır.

<!--en:d3a520fb-->
::: {.slide title="İfade Gücü ve 512 Baytlık Durum Darboğazı"}

<!--en:777f701a-->
[Kuramsal Güç ve Sistem Darboğazı]{.kicker}

<!--en:9f931c92-->
Sonlu bir pencereyi özyinelemeli bir gizli durumla değiştirmek, **sınırsız ufuk erişimi** ile **sonlu durum bant genişliği** arasında temel bir ödünleşim yaratır:

<!--en:3843e6a1-->
- **Sonlu hiçbir $m$ penceresinin çözemeyeceği görevler (eşlik):** Bir modelin her $t$ adımında $x_1 + \cdots + x_t$ birikimli bit toplamının çift mi yoksa tek mi olduğunu üretmesi gerektiğini varsayalım. $x_{t-m}$ bitini çevirmek son $m$ biti $(x_{t-m+1}, \ldots, x_t)$ değiştirmeden $t$ adımındaki gerçek eşliği tersine çevirir; dolayısıyla *her* $m$ pencereli model $T > m$ uzunluğundaki dizilerde başarısız olur. Oysa 2 birimli eşikli bir RNN eşlik görevini keyfi $T$ uzunlukları için çözer.

<!--en:3e085b58-->
- **Sabit 512 baytlık bellek ayak izi:** $\mathbf{H}_t$ yalnızca $(\mathbf{H}_{t-1}, \mathbf{X}_t)$ çiftine bağlı olduğundan çıkarım sırasında daha eski aktivasyonlar atılabilir. $h = 128$ adet `float32` birimle bir dizinin tüm durumu, önek ister 10 belirteç ister $10^6$ belirteç içersin **$128 \times 4 = 512$ bayt** yer kaplar.

<!--en:a36e095e-->
- **Kayıplı sıkıştırma darboğazı:** Tüm geçmişten hatırlanan her ayrıntı bu 512 baytın içinden sıkışarak geçmek zorundadır; yeni bilgiyi kaydetmek kaçınılmaz olarak daha eski durum boyutlarının üzerine yazar (KV önbelleği $O(T)$ olarak büyüyen dikkatin aksine).

<!--en:932be8f3-->
::: {.slide title="RNN Dil Modeli Mimarisi ve Öğretici Zorlama"}

<!--en:0f5dca6b-->
[Uçtan Uca Dil Modeli Hattı]{.kicker}

<!--en:46e1b6a8-->
Bir RNN dil modeli, yinelemeli hücreyi bir $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ girdi gömme tablosu ile sözcük dağarcığı boyutunda bir $(\mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ çıktı katmanı arasına sarar:

<!--en:7b93c8b3-->
- **Adım adım ileri geçiş hattı:**
  1. **Gömme arama:** $\mathbf{x}_t \in \{0, \ldots, |\mathcal{V}|-1\}^b$ belirteç kimlikleri $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] \in \mathbb{R}^{b \times d}$ satırlarını seçer (sıfırlarla çarpma yapmadan $O(1)$ karmaşıklıkta $\textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$ one-hot çarpımına eşdeğerdir).
  2. **Yinelemeli durum güncellemesi:** $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}) \in \mathbb{R}^{b \times h}$.
  3. **Sonraki belirteç dağılımı:** $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}) \in \mathbb{R}^{b \times |\mathcal{V}|}$.

<!--en:517d60a2-->
- **Öğretici zorlama:** Eğitim sırasında $t$ adımı derlemden her zaman **gerçek belirteci** $x_t$ alır; bu da bir penceredeki tüm $T$ çapraz entropi kaybının tek geçişte hesaplanmasını sağlar.

<!--en:31bbf4e0-->
::: {.slide title="Parametreler ve FLOP'lar Gerçekte Nerede Toplanır?"}

<!--en:e96758c3-->
[Parametre ve Hesaplama Muhasebesi]{.kicker}

<!--en:19362e71-->
- **Temel model ($|\mathcal{V}| = 1{,}027, d = 64, h = 128$):** Toplam $222{,}915$ parametre ve belirteç başına $156{,}032$ çarpma-toplama (MAC) işlemi.

<!--en:6698858e-->
- **Yinelemeli hücre çok küçüktür (parametrelerin $11.1\%$ kadarı):** $\mathbf{W}_{\textrm{xh}}$ ($8{,}192$) ve $\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}$ ($16{,}512$) yalnızca $24{,}704$ parametreye ve hesaplamanın $15.8\%$ kadarına karşılık gelir.

<!--en:7e7dfc01-->
- **Sözcük dağarcığı katmanları baskındır (parametrelerin $88.9\%$ kadarı):** $\mathbf{E}$ gömmesi ($65{,}728$ parametre, $O(1)$ toplama) ve $\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$ çıktı izdüşümü ($132{,}483$ parametre, FLOP'ların $84.2\%$ kadarı) bütçeye egemendir.

<!--en:ffed11ca-->
::: {.slide title="Yinelemeli Hücreyi Sıfırdan Gerçekleştirme"}

<!--en:c8bf2621-->
[Sıfırdan Gerçekleştirim]{.kicker}

<!--en:9115e713-->
`RNNScratch`, $\sigma = 0.01$ ile $\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}} \sim \mathcal{N}(0, \sigma^2)$ ağırlıklarını ilkler (böylece başlangıç spektral yarıçapı $\rho(\mathbf{W}_{\textrm{hh}}) \approx \sigma\sqrt{h} \approx 0.11$ olur ve kararlı başlangıç sönümü sağlanır) ve `(num_steps, batch_size, num_inputs)` şekilli `inputs` tensörünün baştaki zaman ekseni üzerinde döngü kurar:

<!--en:70f8ce36-->
::: {.slide title="Yinelemeli Hücreyi Sıfırdan Gerçekleştirme (Devamı)"}

<!--en:c8bf2621-2-->
[Sıfırdan Gerçekleştirim]{.kicker}

<!--en:e10119c5-->
::: {.slide title="Gömme Arama ve Yığınlanmış Çıktı İzdüşümü"}

<!--en:e1ca47f7-->
[Sıfırdan Dil Modeli Sarmalayıcısı]{.kicker}

<!--en:d7067204-->
`RNNLMScratch`, yığın öncelikli `(b, T)` şekilli `X` belirteç kimliklerini `self.E` ($\mathcal{N}(0, 1)$) tablosunu indislemeden önce zaman öncelikli `(T, b)` şekline devirir, `self.rnn` katmanını çalıştırır ve üst üste dizilmiş tüm `(b, T, h)` gizli durumlarını tek bir yığınlanmış matris çarpımında `(b, T, |V|)` logitlerine izdüşürür:

<!--en:21d77543-->
::: {.slide title="Gömme Arama ve Yığınlanmış Çıktı İzdüşümü (Devamı)"}

<!--en:e1ca47f7-2-->
[Sıfırdan Dil Modeli Sarmalayıcısı]{.kicker}

<!--en:c9f625f4-->
**Başlangıç şaşkınlığı sağlamlık kontrolü:** $\mathbf{W}_{\textrm{hq}} \sim \mathcal{N}(0, 0.01^2)$ ve $\mathbf{b}_{\textrm{q}} = \mathbf{0}$ olduğundan eğitilmemiş bir model sıfıra yakın logitler üretir; bu da $1/|\mathcal{V}|$ birörnek olasılıklarını, $\approx \log(1{,}027) = 6.93$ nat çapraz entropiyi ve $\approx 1{,}027$ başlangıç şaşkınlığını verir.

<!--en:0b186194-->
::: {.slide title="Genel Gradyan Normu Kırpma Güncellemeleri Kararlı Kılar"}

<!--en:757b4dd3-->
[Optimizasyon Güvencesi]{.kicker}

<!--en:2d773ca4-->
- **Yarıçapsal küre izdüşümü:** Güncelleme yönünü bozmadan genel Öklid gradyan normunu $\|\mathbf{g}\|$ $\theta$ değerinde sınırlar ve nadir Jacobi sıçramalarının ağırlıkları çukurun dışına fırlatmasını önler.

<!--en:5aa28271-->
::: {.slide title="Yalın RNN Temel Modelini Kırpma ile Eğitme"}

<!--en:8bdc3a27-->
[Temel Model Eğitimi ve Bayt Başına Bit Değerlendirmesi]{.kicker}

<!--en:1acf68fb-->
222 915 parametreli temel modeli ($d = 64, h = 128$, seyreltmesiz) örtüşen $50{,}000$ adet 32 belirteçlik pencere üzerinde (`batch_size = 1024`) $\theta = 1$ genel gradyan kırpması ve $\eta = 4$ öğrenme oranıyla 10 dönem SGD kullanarak eğitiyoruz:

<!--en:0f733eff-->
- **Kısaltılmış pencere durumları:** Her 32 belirteçlik pencere $\mathbf{H}_0 = \mathbf{0}$ ile ilklenerek geri yayılımı 32 adımla sınırlar.

<!--en:16056a85-->
- **Yakınsama:** Doğrulama şaşkınlığı çalkantılı bir ilk dönemin ardından $1{,}027$ düzeyinden yaklaşık $85$–$100$ aralığına düşer; $95$ şaşkınlık değeri bayt başına $\log_2(95) / 2.78 \approx 2.36$ bite karşılık gelir (bu sırada 223 bin parametre 50 bin belirtece aşırı öğrendikçe eğitim kaybı daha hızlı düşer).

<!--en:dd764c09-->
::: {.slide title="Ablasyon: Kırpma Olmadan Yıkıcı Kararsızlık"}

<!--en:041e3e39-->
[Gradyan Kırpma Neden Vazgeçilmezdir?]{.kicker}

<!--en:fcd810ea-->
Gradyan kırpmanın etkisini yalıtmak için bire bir aynı modelin kırpılmamış üç yeni örneğini $\eta = 4$ ile eğitiyor ve doğrulama şaşkınlığı yörüngelerini kırpılmış temel modele karşı çiziyoruz:

<!--en:7da81cf4-->
- **Şiddetli sıçramalar:** $\theta = 1$ kırpması olmadığında patlayan gradyan adımları parametreleri çukurun dışına savurur ve bazı çalıştırmalarda doğrulama şaşkınlığını $1{,}027$ olan eğitilmemiş düzeyin çok ötesine fırlatır.

<!--en:da3e44c7-->
- **Güvenilmez son yakınsama:** $\eta = 4$ düzeyindeki kırpılmamış çalıştırmaların çoğu kırpılmış model şaşkınlığının iki katının üzerinde sona erer.

<!--en:0d4aa0ef-->
::: {.slide title="Seyrek Gömme Satırları SGD Altında Neden Neredeyse Hiç Kıpırdamaz?"}

<!--en:d4759d1a-->
[SGD Gömme Darboğazını Tanılama]{.kicker}

<!--en:03bb7cbf-->
10 dönemlik SGD sonrasında $\mathbf{E}$ tablosunun tüm 1027 satırı boyunca $\|\mathbf{E}_{i,\textrm{final}} - \mathbf{E}_{i,\textrm{init}}\| / \|\mathbf{E}_{i,\textrm{init}}\|$ bağıl Öklid uzaklığını ölçmek çarpıcı bir optimizasyon darboğazını ortaya çıkarır:

<!--en:988550c2-->
- **Seyrek ve yoğun gradyan birikimi:** Yoğun ağırlıklar $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{W}_{\textrm{hq}})$ bir mini yığındaki tüm $b \times T = 1{,}024 \times 32 = 32{,}768$ belirteç konumundan gradyan katkısı biriktirirken, $\mathbf{E}_i$ gömme satırı *yalnızca* $i$ belirtecinin göründüğü az sayıdaki konumdan gradyan alır.

<!--en:2d97b70a-->
- **Tekbiçimli adımlı SGD neden $\mathbf{E}$ üzerinde duraksar:** $32{,}768$ değerine bölmek nadir ve orta sıklıktaki belirteç satırlarına çok küçük güncellemeler bırakır (ortalama bir satır 10 dönemde uzunluğunun yaklaşık $4\%$ kadarı hareket eder); bu yüzden $\mathbf{E}$ büyük ölçüde donmuş bir rastgele izdüşüm gibi davranır (Adam gibi uyarlamalı optimize ediciler $\mathbf{E}$ tablosunu hızla hareket ettirmek için koordinat başına varyansı yeniden ölçekler).

<!--en:f86eaf3c-->
- **SGD çözümü:** $\mathbf{W}_{\textrm{xh}}$ matrisinin okuyabileceği $8\times$ daha zengin öznitelikler sağlamak için rastgele gömme tabanını $d = 64 \to 512$ olacak biçimde genişletin ve aşırı öğrenmeyi dizginlemek için seyreltme (`emb_dropout = 0.1`, `dropout = 0.5`) ekleyin.

<!--en:fdbb9a50-->
::: {.slide title="Daha Geniş Gömmeler + Seyreltme ~2.1 Bit/Bayt Düzeyine Ulaşır"}

<!--en:7263ceb7-->
[Düzenlileştirilmiş Daha Geniş Model]{.kicker}

<!--en:56062106-->
`RNNLMScratch` modelini $d = 512$, $h = 128$, `emb_dropout = 0.1` ve `dropout = 0.5` ($740{,}355$ parametre) ile bire bir aynı SGD takvimi ($\eta = 4, \theta = 1$, 10 dönem) altında eğitmek doğrulama şaşkınlığını üçte bir oranında azaltır:

<!--en:8b74c607-->
- **Aşırı öğrenmenin bastırılması:** Düzenlileştirilmemiş $d = 64$ temel modelinin aksine seyreltme eğitim ve doğrulama eğrilerini birbirine yakın tutar: 10 dönem sonunda kayıplar yaklaşık $1$ yerine yaklaşık $0.3$ nat farklılaşır.

<!--en:6a0ce83a-->
- **Doğrulama iyileşmesi:** Doğrulama şaşkınlığı $85\text{--}100$ aralığından $\sim 60$ düzeyine inerek bayt başına bit değerini $2.3\text{--}2.4$ aralığından $\mathbf{\approx 2.1\text{ bpb}}$ düzeyine düşürür.

<!--en:f5b49679-->
::: {.slide title="RNN Modelini Kneser–Ney n-Gramlarıyla Kıyaslama"}

<!--en:eb709ea0-->
[Sinirsel ve Klasik Sayım Temel Modelleri]{.kicker}

<!--en:7cd6c4d9-->
Eğitilmiş RNN modelimiz ($\approx 2.1$ bpb), bire bir aynı 50 000 BPE belirteci üzerinde eğitilen ve `val[32:]` üzerinde değerlendirilen aradeğerlemeli Kneser–Ney $n$-gramlarıyla ($n = 2, 3, 4$) karşılaştırıldığında nasıl sonuç verir?

<!--en:9bbd125c-->
- **$\approx 2.1$ bpb düzeyinde neredeyse tam beraberlik:** 32 belirteç pencereli RNN, yalnızca 2 veya 3 belirteç geriye bakan Kneser–Ney trigramının ($2.09$ bpb) ve 4-gramının ($2.08$ bpb) hemen yanına yerleşir.

<!--en:869ade2a-->
- **Tamamlayıcı hatalar (Mikolov vd., 2011):** Neredeyse eşit genel bpb düzeyinde bile RNN (sürekli anlamsal temsiller) ve Kneser–Ney (tam sözcüksel özgüllük) doğrulama belirteçlerinin $\approx 50\%$ kadarında birbirini geçer; $50/50$ oranındaki $0.5\,P_{\textrm{RNN}} + 0.5\,P_{\textrm{KN}}$ karışımı tek başına trigramı $\approx 0.06$ bpb iyileştirir.

<!--en:3429193f-->
::: {.slide title="RNN'nin Etkin Bağlam Ufkunu Tanılama"}

<!--en:73a61aa9-->
[RNN Neden Trigramla Berabere Kaldı?]{.kicker}

<!--en:e5c35f8b-->
Geçmişten 32 belirteçle beslenen yinelemeli bir ağın neden bir 3-gramın önüne geçemediğini ortaya çıkarmak için her $k \in \{1, \ldots, 32\}$ pencere konumunda ($k$ konumu $k$ bağlam belirtecine koşullanır) doğrulama bayt başına bit değerini ayrı ayrı çiziyoruz:

<!--en:583234c1-->
- **$k = 1 \to 2$ geçişinde sert düşüş, ardından düzleşme:** Doğrulama kaybı 1 bağlam belirtecinde $\approx 2.3$ bpb düzeyinden 2 belirteçte $\approx 2.14$ bpb düzeyine düşer, 3 belirteçte $0.01$–$0.02$ daha kazanır ve ardından **4. konumdan 32. konuma kadar $\approx 2.12$ bpb düzeyinde sabit kalır**.

<!--en:f6962e48-->
- **Burada ayrıştırılmayan iki aday neden:** *Optimizasyon*: geriye doğru her adımda gradyanlar zayıflar (§{sec_bptt}); *veri*: hiç gradyan kullanmayan Kneser–Ney sayımları da aynı yerde doyuma ulaşır ($n = 2, 3, 4$ için $2.24 \to 2.09 \to 2.08$ bpb), dolayısıyla 50 000 belirteç uzun menzilli pek az sinyal barındırıyor olabilir.

<!--en:16b90f70-->
::: {.slide title="Otoregresif Metin Üretimi ve Açgözlü Döngüler"}

<!--en:7ef1b2c5-->
[Çıkarım ve Açılım Davranışı]{.kicker}

<!--en:fda9e23c-->
`predict` metodu önce kullanıcının istem belirteçlerini tek tek besleyerek $\mathbf{H}_t$ durumunu kuran bir **önek ısıtma döngüsü**, ardından yeni seçilen her belirteci bir sonraki adımın girdisi olarak geri besleyen bir **otoregresif üretim döngüsü** çalıştırır:

<!--en:59633459-->
::: {.slide title="Otoregresif Metin Üretimi ve Açgözlü Döngüler (Devamı)"}

<!--en:7ef1b2c5-2-->
[Çıkarım ve Açılım Davranışı]{.kicker}

<!--en:ed338989-->
**Açgözlü kod çözme (`temperature=0.0`) neden döngüye girer:** Hem yinelemeli güncelleme hem de $\operatorname*{argmax}_i o_i$ deterministik fonksiyonlar olduğundan, $\mathbf{H}_t$ gizli durumu daha önceki bir ifadeye yakın bir durumu yeniden ziyaret ettiği anda yörünge sonsuz bir periyodik çevrime kilitlenir (§{sec_decoding}).

<!--en:1bfd8d04-->
::: {.slide title="Çerçeve RNN Çekirdekleriyle Özlü Gerçekleştirim"}

<!--en:c8e3e606-->
[Üst Düzey Çerçeve API'leri]{.kicker}

<!--en:951e58f9-->
Çerçevenin yerleşik RNN katmanı Python'daki `for X in inputs:` döngümüzü kaynaştırılmış bir çekirdekle değiştirir:

<!--en:aca3e9b6-->
::: {.slide title="Çerçeve RNN Çekirdekleriyle Özlü Gerçekleştirim (Devamı)"}

<!--en:c8e3e606-2-->
[Üst Düzey Çerçeve API'leri]{.kicker}

<!--en:6239515a-->
`RNNLM` yerleşik gömme ve yoğun katmanları devreye sokar:

<!--en:734a4434-->
::: {.slide title="Özlü RNNLM Eğitimini ve Şaşkınlığını Doğrulama"}

<!--en:748522a6-->
[Eşdeğerlik ve Hızlanma]{.kicker}

<!--en:c98e6cbc-->
Ağırlık ilklemelerini eşleştirmek (hücre ve çıktı ağırlıkları için $\mathcal{N}(0, 0.01^2)$, gömmeler için $\mathcal{N}(0, 1)$) doğrulama şaşkınlığını ($\sim 60$) ve döngüye giren açgözlü açılımı Python döngüsü çalışma süresinin çok küçük bir kesrinde yeniden üretir:

<!--en:371888f4-->
::: {.slide title="Kavram Kontrolü: Şekiller, Ölçekleme ve Bağlam Ufku"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:4c864519-->
RNN parametre ölçeklemesi, yığınlanmış izdüşümler ve model toplulukları konusundaki kavrayışınızı sınayın:

<!--en:c7ca82ea-->
1. **Gizli durum boyutunu iki katına çıkarma ($h: 128 \to 256$):** $d = 64$ ve $|\mathcal{V}| = 1{,}027$ sabit tutulurken $h$ boyutu $128$ değerinden $256$ değerine iki katına çıkarılırsa (a) $\mathbf{E}$, (b) $\mathbf{W}_{\textrm{xh}}$ ve $\mathbf{W}_{\textrm{hq}}$ ile (c) $\mathbf{W}_{\textrm{hh}}$ parametre sayıları tam olarak hangi çarpanla ($1\times, 2\times, 4\times$) ölçeklenir?

<!--en:c37d0441-->
2. **Eğitimde ve çıkarımda yığınlanmış girdi izdüşümü:** $T = 32$ adımlık bir pencere üzerinde öğretici zorlamalı eğitim sırasında tüm 32 adım için $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$ çarpımını zaman döngüsünden önce tek bir matris çarpımında hesaplayabiliyoruz. Bu optimizasyon 32 adımlık otoregresif metin üretimi sırasında neden *uygulanamaz*?

<!--en:197be394-->
3. **50/50 olasılık karışımı neden sürpriz değerini sınırlar:** $A$ belirtecinde $P_{\textrm{RNN}}(A) = 0.50$ ve $P_{\textrm{KN}}(A) = 0.02$, $B$ belirtecinde ise $P_{\textrm{RNN}}(B) = 0.02$ ve $P_{\textrm{KN}}(B) = 0.50$ olduğunu varsayın. Tek başına her iki modelin toplam bit cinsinden sürpriz değerini $-\log_2 P(A) - \log_2 P(B)$, doğrusal karışımları $P_{\textrm{mix}} = \frac{1}{2}P_{\textrm{RNN}} + \frac{1}{2}P_{\textrm{KN}}$ ile karşılaştırın.

<!--en:3e03515d-->
::: {.slide title="Kavram Kontrolü: Şekiller, Ölçekleme ve Bağlam Ufku (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:5d07996c-->
1. **(a) $1\times$** ($\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ tablosu $h$'den bağımsızdır); **(b) $2\times$** ($\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ ve $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$ matrisleri $h$ ile doğrusal ölçeklenir); **(c) $4\times$** ($\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$ matrisi $h^2$ olarak karesel ölçeklenir: $16{,}384 \to 65{,}536$).

<!--en:41ccc705-->
2. **Ardışık nedensel bağımlılık:** Üretim sırasında $t$ adımı $\mathbf{H}_t$ hesaplamasını, $\mathbf{O}_t$ izdüşümünü ve $x_{t+1}$ örneklemesini bitirene kadar $x_{t+1}$ girdi belirteci bilinmez.

<!--en:201bf774-->
3. **Tek başına modeller:** Her model için $-\log_2(0.50) - \log_2(0.02) \approx 1.00 + 5.64 = 6.64\text{ bits}$. **Karışım:** $P_{\textrm{mix}}(A) = P_{\textrm{mix}}(B) = 0.26$ olup maliyet $2 \times (-\log_2 0.26) \approx 3.89\text{ bits}$ olur ($2.75$ bit tasarruf edilir; çünkü $\frac{1}{2}(p+q) \ge \frac{1}{2}\max(p,q)$ eşitsizliği daha iyi uzmana kıyasla hiçbir zaman $1$ bitten fazla ek bedel ödemez).

<!--en:a7226355-->
::: {.slide title="Özet: Bir Bakışta RNN Dil Modelleri"}

<!--en:408fcbdb-->
[Temel Çıkarımlar]{.kicker}

<!--en:85e4e35f-->
| Bileşen / Mekanizma | Matematiksel Biçim | Şekiller ($b, T, d, h, \lvert\mathcal{V}\rvert$) | Temel Sistem ve İstatistik İçgörüsü |

<!--en:6420688d-->
| **Gömme arama** | $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] = \textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$ | $\mathbf{E}: (\lvert\mathcal{V}\rvert, d)$, $\mathbf{X}: (T, b, d)$ | $O(1)$ satır toplama; SGD altındaki seyrek gradyanlar nadir satırları yavaş hareket ettirir |

<!--en:a53d8398-->
| **Yinelemeli durum güncellemesi** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{W}_{\textrm{xh}}: (d, h)$, $\mathbf{W}_{\textrm{hh}}: (h, h)$, $\mathbf{H}_t: (b, h)$ | Temel parametrelerin $11\%$ kadarı; her $T$ uzunluğunda dizi başına $512$ bayt durum |

<!--en:d2353111-->
| **Çıktı izdüşümü** | $\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$, $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{O}_t)$ | $\mathbf{W}_{\textrm{hq}}: (h, \lvert\mathcal{V}\rvert)$, $\mathbf{O}: (b, T, \lvert\mathcal{V}\rvert)$ | Temel parametrelerin $59\%$ kadarı ve belirteç başına MAC işlemlerinin $84\%$ kadarı $\lvert\mathcal{V}\rvert$ ile ölçeklenir |

<!--en:fc9ff7c6-->
| **Genel gradyan kırpma** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | Tüm $\Theta$ üzerinde genel $\|\mathbf{g}\|$ normu | $\eta = 4$ değerinde patlayan Jacobi sıçramalarının ağırlıkları bozmasını önler |

<!--en:89b1cd36-->
| **Etkin bağlam ufku** | $k \in \{1, \ldots, 32\}$ pencere konumundaki kayıp | $k \ge 4$ için $\approx 2.12$ bpb düzeyinde düz | Yalın $\tanh$ RNN, Kneser–Ney 3-gramıyla berabere kalır: yalnızca son 2–3 belirteci kullanır (zayıflayan gradyanlar, sınırlı veri ya da her ikisi) |
