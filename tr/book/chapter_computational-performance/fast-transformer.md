<!--en:919572c4-->
# Vaka Çalışması: Transformer Optimizasyonu

<!--en:10bac504-->
Bu bölümün her alt konusu yavaş bir eğitim adımının tek bir nedenini ve onu ortadan kaldıran değişikliği ayrı ayrı ele aldı: ana bilgisayar sevk ek yükü, küçük çekirdeklerden kaynaklanan bellek trafiği, geniş sayı biçimleri ve tek GPU sınırları. Gerçek bir eğitim adımı bunların birkaçından aynı anda muzdariptir ve birini ortadan kaldırmak darboğazı diğerlerine kaydırır. Burada bir uygulayıcının yapacağı gibi tek bir modeli ele alıyor, eğitim adımının ne kadar hızlanabileceğini ve değişikliklerin hangi sırayla uygulanması gerektiğini soruyoruz.

<!--en:5f655c8f-->
Model, genişliği iki katına çıkarılarak 512 yapılmış :numref:`sec_gpt` içindeki GPT modelidir (19 milyon parametre). 128 baytlık 64 pencere ($8{,}192$ belirteç) üzerindeki tek bir eğitim adımı yaklaşık $6 \times 1.9 \times 10^{7} \times 8{,}192 \approx 9 \times 10^{11}$ FLOP gerçekleştirir: ileri geçişte parametre ve belirteç başına iki, geri geçişte dört işlem. Bir RTX 4090 üzerinde (bf16 biçiminde $165\text{ TFLOP/s}$) bu aritmetik $6\text{ ms}$ altındadır. AdamW ile düz bir fp32 adımı yaklaşık $25\text{ ms}$ sürer. Bu $19\text{ ms}$ boşluğun yaklaşık $6\text{ ms}$ kadarı tek başına sayı biçiminden kaynaklanır (tf32 tensör çekirdekleri bf16 hızının yarısında çalışarak $11\text{ ms}$ gerektirir); kalan yaklaşık $13\text{ ms}$ ise tensör çekirdeklerinin tepe hızın altında çalıştığı veya boşta beklediği süredir.

<!--en:372e98c0-->
:numref:`sec_perf_model` içindeki yöntemi izliyoruz: sayın, öngörün, ölçün ve farkı açıklayın. Her değişiklikten önce bir önceki adımın profili değişikliğin sağlayabileceği kazancı sınırlar; sonrasında ise karşılaştırma yaparız. Her değişiklik öncekilerin üzerine birikimli olarak ölçülür. Bölüm, en hızlı adımın modeli hâlâ eğittiğini kontrol ederek ve kalan süresinin nereye gittiğinin muhasebesini yaparak kapanır.

<!--en:b189bb62-->
## Deney Düzeni

<!--en:e48e6dae-->
Bu bölümdeki her değişiklik aynı ölçümle değerlendirilir; bu nedenle model, veri ve iş hacmi kıyaslaması baştan sona sabit kalır.

<!--en:7cd743b6-->
### Model ve Veri

<!--en:22c84e42-->
`d2l.GPT` (:numref:`sec_gpt`) modelini eğitiyoruz: her biri sekiz dikkat başlıklı altı ön normalleştirmeli blok, döner konum gömmeleri, RMSNorm, SwiGLU ve çıktı katmanına bağlı bir girdi gömmesi. Veriler, 256 baytlık sözcük dağarcığı üzerinden rastgele konumlarda çekilen 128 baytlık WikiText-103 pencereleridir (`d2l.WikiText103`, :numref:`sec_test_models`).

<!--en:b619a793-->
Matris çarpımları hesaplama sınırlı rejime rahatça otursun diye genişliği 256 değerinden 512 değerine iki katına çıkarıyoruz (:numref:`sec_perf_model`). $n \times d$ boyutlu bir aktivasyon matrisini $d \times d'$ boyutlu bir ağırlık matrisiyle çarpmak $2ndd'$ FLOP gerçekleştirir ve $b(nd + dd' + nd')$ bayt taşır (eleman başına $b$ bayt). $d = 512$ genişliğinde $n = 8{,}192$ belirteç için blok izdüşümleri tf32 içinde ($b = 4$) $125\text{--}185\text{ FLOP/byte}$ ve bf16 içinde ($b = 2$) $250\text{--}370\text{ FLOP/byte}$ yoğunluğuna ulaşarak RTX 4090 sırt noktalarının (tf32 için $82\text{ FLOP/byte}$ ve bf16 için $164\text{ FLOP/byte}$) oldukça üzerine çıkar. Daha hızlı bir sayı biçimi bu nedenle bu çarpımları doğrudan kısaltır. 256 genişliğinde ise bu çarpımlar tam sırt noktasının iki yanına yayılır (Alıştırma :exref:`ex_ft-width`).

<!--en:88dd9141-->
270 MB boyutundaki eğitim derlemi düz bir bayt dizisi olarak GPU belleğine sığar. Bir sonraki hücre onu GPU üzerine yerleştirir, ana bilgisayar aktarımı olmadan doğrudan cihaz üzerinde mini yığın örneklemek için `windows` fonksiyonunu tanımlar ve modeli kurar.

<!--en:d3da2a04-->
Parametre başına 16 baytla (ağırlık, gradyan ve iki Adam momenti) 19M parametreli eğitim durumu yalnızca $0.3\text{ GiB}$ yer kaplar; ne gradyan biriktirme ne de parçalama gerektirir (:numref:`sec_memory_precision`, :numref:`sec_sharding`). Derlemi GPU üzerinde tutmak eğitim adımını girdi hattından da yalıtır (:numref:`sec_hardware`).

<!--en:48bb432b-->
### İş Hacmi Ölçümü

<!--en:f2f7d6b5-->
Mini yığın örnekleme, ileri ve geri geçişler ile optimize edici güncellemesi dahil uçtan uca eğitim iş hacmini saniye başına belirteç cinsinden ölçüyoruz:

<!--en:dc883e31-->
| ayar | değer |

<!--en:8ce23b56-->
| donanım | 4 adet RTX 4090 GPU'dan 1 tanesi (veri paralelliği için 2 ve 4) |

<!--en:23c950f8-->
| model | `d2l.GPT`: 6 blok, genişlik 512, 8 başlık, bayt sözcük dağarcığı, bağlam 128 |

<!--en:286470b8-->
| veri | her adımda GPU üzerinde çekilen rastgele 128 baytlık WikiText-103 pencereleri |

<!--en:cb5dd6bc-->
| optimize edici | AdamW ($\text{lr} = 10^{-3}$, ağırlık sönümü $0.01$) |

<!--en:c1181ceb-->
| hassasiyet | bf16 tanıtılana kadar tf32 matris çarpımlı fp32 |

<!--en:db43d119-->
| zamanlama | `d2l.Benchmark`: 20 ısınma adımı, ardından cihaz eşzamanlamaları arasında 50 adımlık 3 pencere |

<!--en:563919d3-->
| sonuç | 3 pencere üzerinden ortanca belirteç/s, korunan önceki yapılandırmaya oran ve bağıl pencere yayılımı |

<!--en:ba0fd0f2-->
`tokens_per_second`, `d2l.Benchmark` (:numref:`sec_perf_model`) aracılığıyla bu kuralları uygular. `record` her sonucu saklar ve korunan bir önceki yapılandırmaya göre hızlanmasını üç ölçüm penceresi üzerindeki bağıl yayılımla ($\text{range} / \text{median}$) birlikte yazdırır. `kept=False` ile geçirilen yapılandırmalar, sonraki yapılandırmaların üzerine inşa edilmediği yan dallar olarak saklanır.

<!--en:0edb1c45-->
Önemli miktarda ana bilgisayar işi yapan adımlar arka plandaki ana bilgisayar etkinliğine duyarlıdır ve derlenmiş veya çizgesi yakalanmış adımlara göre daha geniş bir pencere yayılımı gösterir. Günden güne ana bilgisayar yükü tek bir çalıştırmadaki ardışık pencerelerden daha fazla değiştiği için hızlanma oranlarını tek ondalık basamakla okuyor ve yüzde birkaçlık küçük kazançlara yalnızca profil onları öngördüğünde güveniyoruz.

<!--en:64e136d2-->
## Tek GPU

<!--en:ac4893f1-->
Önce :numref:`sec_gpt` içindeki temel çizgi gerçekleştiriminden başlayarak tek bir GPU üzerinde her seferinde tek bir değişiklikle eğitim adımını eniyiliyoruz.

<!--en:004cc0c6-->
### Temel Çizgi

<!--en:e2521df9-->
Temel çizgi, AdamW kullanan :numref:`sec_gpt` içindeki standart eğitim adımıdır: ileri geçiş, çapraz entropi kaybı, geri geçiş ve parametre güncellemesi.

<!--en:0cb5b086-->
Adım anında kipinde çalışır: Python ve otomatik türev her ileri ve geri işlemi ayrı çekirdek başlatmaları olarak sevk ederken AdamW (`fused=True`) tüm parametreleri ve momentleri birkaç kaynaştırılmış çekirdekte günceller. `make_step` eğitim adımını paketler; `forward` ve `bf16` argümanları ilerleyen alt bölümlerdeki değişiklikleri destekler.

<!--en:ca239df1-->
`train_step`, `d2l.train_steps` (:numref:`sec_test_models`) içinde olduğu gibi `nnx.jit` ile derlenir. Modeli ve optimize ediciyi argüman olarak alır ve fp32 logitlerinden çapraz entropi kaybını hesaplar.

<!--en:add6011f-->
Beklendiği üzere temel çizgi pencereleri, adım başına ana bilgisayar işinden dolayı sonraki yapılandırmalara göre yaklaşık on kat daha geniş yayılır. Adımın zamanını nerede harcadığını görmek için `profile`, `d2l.kernel_times` ile beş adımı kaydeder, `d2l.show_profile` (:numref:`subsec_perf-profiler`) ile dökümü görüntüler (gerçek adım süresine karşı toplam cihaz çekirdek süresi, kaynaştırılmış dikkat çekirdekleri dahil matris çarpımlarının aldığı pay ve en maliyetli çekirdekler) ve son muhasebemiz için profili saklar.

<!--en:e7b580e3-->
Cihaz neredeyse tüm adım boyunca çekirdek çalıştırır ve matris çarpımları sürenin yaklaşık üçte ikisini alır. Ana bilgisayar çoğunlukla yetişebildiği için adım cihaz işiyle darboğaza girer.

<!--en:4ee7e692-->
Matris çarpımlarının dışındaki kalan üçte birlik süre, her biri cihaz belleğinden okuma ve yazma yapan, dolayısıyla bellek bant genişliğiyle sınırlanan (:numref:`subsec_comp-fusion`) çok sayıda kısa çekirdeğe (SwiGLU, döner gömmeler, artık toplamalar ve RMSNorm) bölünmüştür.

<!--en:4ffed5a8-->
`nnx.jit` tüm adımı derlediği için XLA eleman bazlı işlemleri çevredeki çekirdeklerin içine zaten kaynaştırmıştır. Matris çarpımlarının dışındaki üçte birlik cihaz süresi, taşıdıkları bayt miktarıyla sınırlı kalmaya devam eden bu kaynaştırılmış çekirdeklere gider.

<!--en:6e21ac95-->
### Ana Bilgisayar Ek Yükü ve Küçük Çekirdekler

<!--en:64ec4c6f-->
Matris çarpımlarının dışında harcanan süreyi iki çözüm hedefler ve profil her birinin ne kazanabileceğini sınırlar. Bu sınır *Amdahl yasasıdır* :cite:`Amdahl.1967`: bir değişiklik adımın $f$ kesrini $s$ çarpanıyla hızlandırırsa adım bir bütün olarak $1/(1 - f + f/s)$ oranında hızlanır ve $s$ ne kadar büyürse büyüsün bu değer $1/(1 - f)$ sınırının altında kalır. İki çözüme uygulandığında:

<!--en:e9d55357-->
1. *Ana bilgisayar ek yükünü azaltmak*, cihazın ana bilgisayarı beklediği boşta kalma aralıklarını hedefler (:numref:`sec_perf_model`); hızlanması adımın boşta kalma kesriyle sınırlıdır.

<!--en:b48edb4d-->
2. *Çekirdek kaynaştırma*, ara diziler yonga üzerinde kalsın diye bant genişliği sınırlı eleman bazlı çekirdek zincirlerini birleştirir; hızlanması matris çarpımı dışındaki cihaz süresiyle sınırlıdır.

<!--en:50679eec-->
Temel çizgimiz ikinci rejimdedir: GPU adımın yalnızca yüzde birkaçı boyunca boştayken matris çarpımı dışındaki çekirdekler $24.5\text{ ms}$ cihaz süresinin $8.8\text{ ms}$ kadarını tüketir. Derleme tüm matris çarpımı dışı çekirdekleri ve boşta kalma aralıklarını ortadan kaldırsa bile adım en fazla $15.6\text{ ms}$ tutan matris çarpımlarına, yani en çok $1.6\times$ hızlanmaya iner. `torch.compile` (:numref:`sec_compilation`), matris çarpımlarına ve kaynaştırılmış optimize edici güncellemesine dokunmadan ileri ve geri geçişler boyunca eleman bazlı işlemleri kaynaştırır. `mode='reduce-overhead'` ve `dynamic=False` vermek durağan şekilli CUDA çizgelerini de yakalayarak (:numref:`subsec_comp-overhead`) şimdiki yüzde birkaçlık ana bilgisayar boşta kalma süresini ortadan kaldırır ve daha sonra cihaz yürütmesi kısaldığında ana bilgisayar sevkinin darboğaz haline gelmesini önler. Önce derlenmiş modelin anında çalıştırma logitleriyle eşleştiğini doğruluyoruz.

<!--en:95653a90-->
XLA adımımızı zaten kaynaştırmıştır ve GPU adımın yalnızca %2'sinde bekler; bu nedenle ana bilgisayar işini azaltmak şu anda en fazla %2 kazandırabilir. Yine de bu maliyeti kaldırıyoruz, çünkü sonraki optimizasyonlar cihaz yürütmesini kısalttığında yüzeye çıkacak sabit bir adım başı maliyettir. Her çağrıda `nnx.jit`, dizilerini çıkarmak ve güncellemek için Python model ve optimize edici nesnelerini dolaşır. Aşağıda düz `nnx.jit`, `nnx.jit(..., graph=False)` (ağaç kipi) ve `nnx.jit_partial(..., graph=False)` (her adımın yalnızca mini yığını geçirmesi için model ve optimize edici durumunu bir kez bağlar) kullanarak boş bir fonksiyon üzerinde bu dolaşım ek yükünü kıyaslıyoruz.

<!--en:efbe0e70-->
Derlenmiş logitler dört anlamlı basamağa kadar eşleşir (küçük farklar kaynaştırılmış çekirdeklerin içindeki yeniden sıralanmış fp32 yuvarlamalarının tf32 matris çarpımlarıyla büyümesinden kaynaklanır). İş hacmi $1.6\times$ üst sınırının rahatça içinde kalarak %10'un üzerinde artar.

<!--en:ef5be11b-->
`nnx.jit` üzerinden yapılan boş bir çağrı neredeyse $9\text{ ms}$ ana bilgisayar süresi, yani adımın cihaz süresinin üçte birinden fazlasını alır. Bu maliyet yalnızca ana bilgisayar cihazın önünde kaldığı sürece gizlenir; ağaç dolaşımına geçmek bunun çoğunu kaldırır ve `nnx.jit_partial` ile bağlamak kalan kısmın neredeyse tamamını ortadan kaldırır. Ardından `nnx.jit_partial` çağrısının `nnx.jit` ile özdeş kayıp ve ağırlık güncellemeleri ürettiğini doğruluyoruz.

<!--en:806378e2-->
Güncellenen ağırlıklar tam olarak uyuşur ve iş hacmi %2 sınırı ile temel çizgi gürültü yayılımı içinde kalarak yaklaşık %1 artar.

<!--en:31c0eecb-->
İkinci bir profil adımın nasıl değiştiğini gösterir:

<!--en:a3c71f7b-->
Cihaz neredeyse tüm adım boyunca meşgul kalmayı sürdürür ve matris çarpımları artık cihaz süresinin yaklaşık üçte ikisini veya daha fazlasını oluşturur.

<!--en:9b24db13-->
Adım başına cihaz süresi $24.5\text{ ms}$ değerinden $22.3\text{ ms}$ değerine düştü ve çekirdekler arası boşluklar yok oldu: Inductor kaynaştırması $2.2\text{ ms}$ (matris çarpımı dışı sürenin dörtte biri) tıraşlarken CUDA çizgesi yeniden oynatma yaklaşık $1\text{ ms}$ ana bilgisayar başlatma boşluğunu kapattı.

<!--en:87e85438-->
`nnx.jit_partial` yalnızca ana bilgisayar tarafındaki sevk ek yükünü azalttığı için cihaz çekirdek süreleri değişmemiştir.

<!--en:71b3041c-->
### Azaltılmış Hassasiyet

<!--en:7b0effe6-->
GPU meşgulken ve matris çarpımları cihaz süresine egemenken sıradaki adım matris çarpımlarını hızlandırmaktır. tf32 kipinden bf16 biçimine geçmek RTX 4090 tensör çekirdeği tepe iş hacmini iki katına çıkararak $165\text{ TFLOP/s}$ değerine yükseltir ve bf16 aktivasyonlarının bellek ayak izini yarıya indirir (:numref:`sec_memory_precision`). Matris çarpımları adımın $f \in [2/3, 0.7]$ kesrini alıyorsa ve yalnızca onların hızı iki katına çıkarsa adım süresi $1 - f/2$ oranına iner; bu da yaklaşık $1.5\times$ hızlanma demektir (matris çarpımı dışı çekirdekler de yarı yarıya daha az bayt taşırsa $2\times$ değerine yaklaşır).

<!--en:42c8a73f-->
:numref:`subsec_mp-mixed` içindeki karma hassasiyet tarifini uyguluyoruz: matris çarpımları (dikkat dahil) ve ara eleman bazlı işlemler bf16 içinde çalışırken ana ağırlıklar, gradyanlar, Adam momentleri, normalleştirmeler, kayıp ve artık akış fp32 içinde kalır (artık akışı fp32 biçiminde tutmak küçük blok güncellemelerinin bf16 biçiminin 8 bitlik anlamlı kısmında yuvarlanıp kaybolmasını önler). bf16, fp32 biçiminin üs aralığıyla eşleştiği için kayıp ölçeklemeye gerek yoktur. Süre ölçümünden önce bf16 ileri geçişinin fp32 logitleriyle bf16 hassasiyeti içinde (yaklaşık %1) eşleştiğini doğruluyoruz.

<!--en:257a48f7-->
`torch.autocast` işlem başına karma hassasiyet uygular (:numref:`sec_numerics`); gömmeleri, normalleştirmeleri, artık akışı ve kayıp softmax hesabını fp32 içinde tutarken matris çarpımlarını ve dikkat girdilerini bf16 biçimine dönüştürür.

<!--en:15fe7903-->
`d2l.to_bf16` (:numref:`subsec_mp-mixed`), `param_dtype` ayarını ve diğer tüm katmanları (gömmeler, normalleştirmeler ve bağlı çıktı izdüşümü) fp32 içinde bırakırken doğrusal katmanlarda `dtype=jnp.bfloat16` ayarlar.

<!--en:b3a4b55f-->
bf16 logitleri fp32 ile %1 içinde uyuşur.

<!--en:30c686b4-->
İş hacmi yaklaşık $1.75\times$ artar ve yalnızca %71 matris çarpımı payını yarıya indirmekten öngörülen $1.55\times$ değerini aşar; çünkü bf16 GEMM işlemleri tf32 kipinden daha yüksek kullanım oranıyla çalışır ve kaynaştırılmış ara çekirdekler 4 baytlık kayan nokta sayıları yerine 2 baytlık bf16 aktivasyonları taşır. `F.scaled_dot_product_attention` çağrısının daha temel çizgiden beri kaynaştırılmış bir FlashAttention çekirdeği kullandığına dikkat edin.

<!--en:1e5b2b97-->
İş hacmi $1.45\times$ artarak yalnızca %65 matris çarpımı payını yarıya indirmekten öngörülen $1.48\times$ değerinin hemen altında kalır; bu da matris çarpımı dışı çekirdeklerin hızlanmadığını gösterir. Suçlulardan biri dikkattir: varsayılan olarak `jax.nn.dot_product_attention`, tam dikkat matrisini cihaz belleğinde somutlaştıran XLA gerçekleştirimini kullanır (:numref:`sec_attention-at-scale`). Aktivasyonlar artık 16 bit hassasiyette olduğuna göre dikkat puanlarını yonga üzerinde tutan cuDNN kaynaştırılmış FlashAttention çekirdeğine (`implementation='cudnn'`) geçebiliriz.

<!--en:999eb9ad-->
bf16 biçimine dönüştürülmüş aynı parametrelerle `FusedGPT` üzerinden `model16` örneğini oluşturuyor, logitlerinin fp32 referansı `high` ile hâlâ %1 içinde eşleştiğini doğruluyor ve eğitim adımını kıyaslıyoruz:

<!--en:a19098d0-->
cuDNN kaynaştırılmış dikkate geçmek %1 logit uyumunu korurken iş hacmini üçte bir oranında daha artırır ve birleşik bf16 + kaynaştırılmış dikkat hızlanmasını $2\times$ düzeyine yaklaştırır.

<!--en:6b78e7c5-->
### Daha Büyük Mini Yığınlar

<!--en:ec0b5f63-->
Mini yığın büyüklüğünü artırmak adım başına sabit maliyetleri daha fazla belirteç üzerine amorti eder. Cihaz adım boyunca zaten meşgul olduğundan yalnızca belirteç sayısı yerine parametre sayısıyla ölçeklenen cihaz işi amorti edilebilir:

<!--en:a2b4f68a-->
- AdamW ağırlıkları, gradyanları ve iki momenti okur; ağırlıkları ve iki momenti yazar (fp32 içinde $28\text{ bytes/param}$).

<!--en:811c3291-->
- Karma hassasiyet ileri geçişte fp32 ana ağırlıklarını bf16 biçimine, geri geçişte ise bf16 ağırlık gradyanlarını tekrar fp32 biçimine dönüştürür ($12\text{ bytes/param}$).

<!--en:0daa2ff8-->
Bunlar birlikte $40\text{ bytes/param}$, yani $0.76\text{ GB/step}$ veri taşır. $1.0\text{ TB/s}$ bellek bant genişliğinde bu sabit iş yaklaşık $0.75\text{ ms}$ sürer; bu da 64 yığın büyüklüğündeki $12\text{--}13\text{ ms}$ bf16 adımının yaklaşık $1/16$ kadarıdır. Mini yığını 64 pencereden 512 pencereye ($65{,}536$ belirteç) $8\times$ büyütmek bu sabit maliyetin $7/8$ kadarını amorti ederek yaklaşık %5 iş hacmi artışı öngörür.

<!--en:e03485ba-->
Tek GPU üzerindeki mütevazı bir kazanç bile değerlidir, çünkü veri paralelliği ancak GPU başına adım süresi gradyan tüm-indirgeme süresinden çok daha uzun olduğunda iyi ölçeklenir (:numref:`subsec_ft-dp`). Yine de yığın büyüklüğü kritik yığın büyüklüğünü aştığında daha büyük yığınların örnek verimliliğini düşürdüğünü unutmayın (:numref:`sec_batch_size`, Alıştırma :exref:`ex_ft-target`). Aktivasyon belleği yığın büyüklüğüyle doğrusal büyüdüğünden ağırlıklar ve optimize edici durumunun ötesindeki tepe belleği de kaydediyoruz (:numref:`subsec_mp-measuring`).

<!--en:a236c7f5-->
512 yığın büyüklüğünde aktivasyon belleği GPU'nun $24\text{ GiB}$ belleğinin yaklaşık üçte birini kullanır ve iş hacmi yüzde birkaç artar (Alıştırma :exref:`ex_ft-fixed` yığın büyüklükleri boyunca adım başına sabit maliyeti belirteç başına maliyetten ayırır). Üçüncü bir profil 512 yığın büyüklüğündeki dökümü gösterir:

<!--en:08549914-->
Cihaz tüm adım boyunca meşguldür: matris çarpımları (kaynaştırılmış dikkat dahil) sürenin %60'ının hemen altını alırken RMSNorm, SwiGLU, döner gömmeler ve fp32/bf16 dönüşümleri için kaynaştırılmış bant genişliği sınırlı çekirdekler geri kalanını alır.

<!--en:d3e5e3e9-->
### Aktivasyon Kontrol Noktası

<!--en:388405c0-->
Aktivasyon kontrol noktası alma (:numref:`subsec_mp-checkpointing`), ileri geçiş sırasında her bloğun yalnızca girdisini saklayıp iç aktivasyonlarını geri geçiş sırasında yeniden hesaplayarak bellekten tasarruf sağlar. 512 yığın büyüklüğü GPU belleğinin yalnızca üçte birini kullandığından burada kontrol noktası alma gereksizdir ve adımı yalnızca yavaşlatabilir. Bu yavaşlamayı iki yolla öngörebiliriz:

<!--en:3a5cc03e-->
1. *FLOP sayısına göre*: ileri geçişi yeniden hesaplamak belirteç başına blok aritmetiğini $6$ değerinden $8\text{ FLOPs/param}$ değerine çıkarır ve kontrol noktasız iş hacminin $6/8 = 0.75$ kadarını öngörür.

<!--en:aafccd39-->
2. *İleri geçiş süresini ölçerek*: aşağıda 512 yığın büyüklüğünde tek başına bir $t_{\text{fwd}}$ ileri geçiş süresini ölçüyor ve $1 / (1 + t_{\text{fwd}} / t_{\text{step}})$ değerini hesaplıyoruz.

<!--en:37418439-->
512 yığın büyüklüğünde `t_forward` süresini tam adım süresi `t_step` ile karşılaştırmak, her bloğun ileri geçişi tekrarlandığında korunan `1 / (1 + t_forward / t_step)` iş hacmi kesrini öngörür:

<!--en:280ca79a-->
Her iki tahmin de uyuşur: ileri geçiş adımın yaklaşık üçte birini alır; dolayısıyla onu tekrarlamak iş hacminin en az dörtte üçünü korumalıdır (gömmeler ve çıktı izdüşümü kontrol noktasına alınmadığı için biraz daha fazlasını). Şimdi her bloğu `Checkpointed` içine sarıyor, logit eşitliğini doğruluyor ve hem iş hacmini (`kept=False`) hem de aktivasyon belleğini ölçüyoruz.

<!--en:218b5197-->
`Checkpointed`, `torch.utils.checkpoint.checkpoint` çağrısını yapar.

<!--en:62cdf357-->
`Checkpointed`, `nnx.remat` çağrısını yapar.

<!--en:de8f8c35-->
Kontrol noktası alma, tek başına ileri geçiş süresinin öngördüğünden daha fazla iş hacmini korurken aktivasyon belleğini yaklaşık üçte iki oranında azaltır.

<!--en:e5cedc44-->
İş hacmi $0.85\times$ düzeyine düşer ($0.77\times$ sınırının üzerinde). Çekirdek ayrımının ortaya koyduğu üzere blok matris çarpımlarını yeniden hesaplamak $14\text{ ms}$ eklerken (çıktı izdüşümü dahil tüm ileri çarpımların $17\text{ ms}$ süresine yakın), matris çarpımı dışı çekirdekleri yeniden hesaplamak $13\text{ ms}$ yerine yalnızca $3\text{ ms}$ ekler: Inductor yeniden hesaplanan eleman bazlı işlemleri doğrudan onları tüketen geri çekirdeklerin içine kaynaştırarak yeniden hesaplanmalarını bellek trafiği bakımından neredeyse bedavaya getirir.

<!--en:89a12121-->
XLA da benzer biçimde yeniden hesaplanan eleman bazlı işi geri geçişin içine kaynaştırdığı için iş hacmi $0.79\times$ düzeyine ($0.76\times$ sınırının üzerinde) düşer (Alıştırma :exref:`ex_ft-remat`).

<!--en:42d40006-->
Kontrol noktası alma, bir model veya yığın büyüklüğü aksi takdirde cihaz belleğini aşacağı zaman vazgeçilmezdir; ancak burada bellek bol olduğundan izleyen yapılandırmalarda onu dışarıda bırakıyoruz.

<!--en:51b150e0-->
## Veri Paralelliği

<!--en:2a9c3ff4-->
En hızlı tek GPU adımımız makinedeki dört RTX 4090 kartından üçünü boşta bırakır. Birden fazla GPU üzerinde çalıştırmadan önce veri paralel hızlanmayı öngörmek için :numref:`subsec_mg-accounting` içindeki maliyet modelini kullanıyoruz.

<!--en:88d16aaa-->
### Öngörülen Hızlanma

<!--en:bde51d0f-->
Veri paralelliğinde (:numref:`sec_multi_gpu`), $k$ adet GPU'nun her biri modelin bir kopyasını tutar, kendi mini yığını üzerinde gradyanları hesaplar ve $c$ kovada $S$ bayt büyüklüğünde bir tüm-indirgeme işlemiyle gradyanları toplar:

<!--en:aed69938-->
Eşler arası erişimi bulunmayan PCIe makinemizde GPU aktarımları yaklaşık $2.4\text{ GB/s}$ veri yolu bant genişliğiyle (:numref:`sec_multi_gpu_concise`), yani $\beta_{\textrm{link}} \approx 0.42\text{ ns/byte}$ ile ana bilgisayar belleği üzerinden aşamalandırılır. Zayıf ölçekleme altında (GPU başına sabit yığın büyüklüğü), kova başına $c\,\alpha$ gecikmesi bir milisaniyenin altındadır ve onlarca milisaniyelik adım süresinin yanında ihmal edilebilir düzeydedir; bu da örtüşmesiz adım süresini şu ifadeye sadeleştirir:

<!--en:55ffa62c-->
buradan iş hacmi çarpanı $k\, t_{\textrm{step}}(1) / (t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k))$ olur. İkinci bir GPU eklemek ancak $t_{\textrm{allreduce}}(2) < t_{\textrm{step}}(1)$ olduğunda iş hacmini artırır.

<!--en:1ec601a0-->
19M parametreli GPT modelimiz için fp32 gradyanları $S = 76\text{ MB}$ yer kaplar; bu da iki GPU üzerinde $t_{\textrm{allreduce}}(2) \approx S\beta_{\textrm{link}} \approx 31\text{ ms}$ ve dört GPU üzerinde $t_{\textrm{allreduce}}(4) \approx 1.5\,S\beta_{\textrm{link}} \approx 47\text{ ms}$ verir:

<!--en:213a189d-->
- *GPU başına 64 yığınla derlenmiş fp32* ($t_{\textrm{step}}(1) \approx 22\text{ ms}$): tüm-indirgeme adımın kendisinden daha uzun sürer. :eqref:`eq_ft-dp` ile verilen ifade 2 GPU üzerinde *yavaşlama* ($\sim 0.85\times$) ve 4 GPU üzerinde yalnızca $\sim 1.3\times$ hızlanma öngörür.

<!--en:6a721c0d-->
- *GPU başına 512 yığınla derlenmiş bf16* ($t_{\textrm{step}}(1) \approx 90\text{--}100\text{ ms}$): adım tüm-indirgemeden çok daha uzundur; 2 GPU üzerinde $\sim 1.5\times$ ve 4 GPU üzerinde $2.6\text{--}2.7\times$ hızlanma öngörür.

<!--en:fce541e2-->
Çerçeveler gradyan tüm-indirgeme kovalarını geri geçişle örtüştürdüğü için (:numref:`fig_ddp_overlap`), :eqref:`eq_ft-dp` çoğunlukla hızlanma için bir alt sınırdır ve üzerindeki fark ne kadar iletişimin geri hesaplama arkasına gizlendiğini ölçer. Ancak bu kesin bir garanti değildir: NCCL'nin kopyalama çekirdekleri aynı GPU için geri geçişle yarışır (:numref:`subsec_mgp-scaling`) ve bu çekişme aradaki payı eritebilir.

<!--en:6d8d56d0-->
### Ölçülen Hızlanma

<!--en:c0f81e82-->
`data_parallel(k, bf16, batch_size)`, aynı GPU'lar üzerindeki $76\text{ MB}$ gradyan tamponunun tek başına tüm-indirgeme süresiyle birlikte $k$ adet GPU üzerinde eğitim iş hacmini ölçer.

<!--en:602ec740-->
`DistributedDataParallel`, `d2l.torchrun` (:numref:`sec_multi_gpu_concise`) aracılığıyla GPU başına bir süreç çalıştırarak kovalanmış tüm-indirgemeleri geri geçişle örtüştürür. CUDA çizgeleri olmadan derler (cihaz yürütmesi ana bilgisayar sevkini gizleyecek kadar uzundur) ve özdeş koşullar altında $k = 1$ durumunu kıyaslar.

<!--en:e596b4bf-->
JAX, $k$ adet GPU'nun tamamını tek bir süreçten sürer (:numref:`sec_multi_gpu_concise`); her $k \times \text{batch\_size}$ mini yığınını
`'data'` ekseni boyunca parçalarken modeli, optimize ediciyi ve derlemi bir `Auto` ağı boyunca kopyalar. XLA gradyan tüm-indirgemesini otomatik olarak ekler ve ilk hücrede etkinleştirilen gecikme gizleyici zamanlayıcı aracılığıyla geri geçişle örtüştürür.

<!--en:be9d7406-->
Şimdi $k \in \{1, 2, 4\}$ GPU boyunca hem kısa fp32 adımı (`batch_size=64`) hem de uzun bf16 adımı (`batch_size=512`) için `data_parallel` fonksiyonunu çalıştırıyor, örtüşmesiz :eqref:`eq_ft-dp` öngörüsünü ölçülen hızlanmayla karşılaştırıyoruz:

<!--en:63110679-->
Tek başına tüm-indirgeme 2 GPU üzerinde $31\text{ ms}$ ve 4 GPU üzerinde $48\text{ ms}$ sürerek bağlantı hızı tahminimizle bir milisaniye içinde eşleşir. Zıt yönlü her iki öngörü de doğrulanır: 64 yığınında 2 GPU, 1 GPU'dan daha yavaştır ve 4 GPU $1.5\times$ değerinden az kazandırır; bf16 içinde 512 yığınında ise 4 GPU tek GPU iş hacminin yaklaşık $3\times$ katına ulaşır (bu bölümdeki tek bir değişiklikten gelen en büyük hızlanma) ve iletişim örtüşmesi ölçülen hızlanmayı örtüşmesiz :eqref:`eq_ft-dp` tabanının üzerine taşır. (Yön başına $900\text{ GB/s}$ sunan bir NVLink makinesinde $76\text{ MB}$ tüm-indirgeme milisaniyenin kesri kadar sürer ve 64 yığınında bile neredeyse doğrusal ölçeklenir.)

<!--en:003645d0-->
## Sonuçlar

<!--en:252c39a3-->
Şimdi tüm tek GPU optimizasyonlarını yan yana özetliyor, son adımın modeli hâlâ düzgün biçimde eğittiğini doğruluyor ve kalan süresinin nereye gittiğinin muhasebesini yapıyoruz.

<!--en:2027c912-->
### Birikimli Karşılaştırma

<!--en:3e1a2793-->
Aşağıdaki tablo tek GPU yapılandırmalarını sırasıyla listeler. Her `step` oranı hemen üzerindeki satıra göre ölçülür, `total` temel çizgiye göre birikimli hızlanmadır ve kontrol noktası alma çizginin altında korunmayan bir yan dal olarak görünür. `TFLOP/s`, parametre ve belirteç başına $6\text{ FLOPs}$ üzerinden iş hacmini aritmetik hıza dönüştürür; `MFU` ise bu değeri RTX 4090 kartının $165.2\text{ TFLOP/s}$ bf16 tepe hızına böler (*model FLOP kullanım oranı*, :citet:`chowdhery2022palm`; Alıştırma :exref:`ex_ft-mfu` dikkat puanı FLOP sayısını da ekler).

<!--en:45c016b6-->
Birikimli olarak tek GPU optimizasyonları eğitim iş hacmini iki katına çıkararak RTX 4090 kartının bf16 tepe hızının yaklaşık %50'sine ulaşır. Kazancın neredeyse tamamı matris çarpımlarını hızlandırmaktan (bf16) ve çevrelerindeki bellek trafiğini azaltmaktan (çekirdek kaynaştırma) gelirken, ana bilgisayar ek yükünü kaldırmak ve mini yığını büyütmek tıpkı profillerin öngördüğü gibi yalnızca yüzde birkaç katkı sağlar.

<!--en:2913e8a1-->
Her hızlanma oranının dizideki konumuna (Alıştırma :exref:`ex_ft-order`) ve donanım dengesine bağlı olduğuna dikkat edin: daha hızlı bir GPU üzerinde (veya daha küçük bir modelle) cihaz yürütmesi daha kısadır ve bu durum ana bilgisayar sevkinin kaldırılmasını çok daha etkili kılar.

<!--en:e4b7c04f-->
### Eğitim Kontrolü

<!--en:9b5dbffe-->
Bir optimizasyon eğitimi sessizce bozuyorsa yüksek iş hacminin hiçbir yararı yoktur. Geç aşama AdamW kayıp sıçramalarını önlemek üzere 50 adımlık doğrusal öğrenme oranı ısınması kullanarak (:numref:`sec_gpt`), aynı 512 pencereli 200 mini yığın ($\sim 13\text{M}$ belirteç) üzerinde özdeş biçimde ilklenmiş iki modeli (biri temel çizgi adımıyla, diğeri son derlenmiş bf16 adımıyla) eğiterek doğruluğu sınıyoruz. Her iki modelin son 20 adımın ortalama kaybında ve doğrulama kaybında (`d2l.lm_perplexity`, :numref:`sec_test_models`) $0.15\text{ nats/byte}$ içinde uyuştuğunu ve ikisinin de :numref:`sec_gpt` içindeki $2.45\text{ nats/byte}$ ikili harf temel çizgisini geçtiğini kontrol ediyoruz.

<!--en:f5256a3c-->
Şimdi son 20 adım ortalaması (`late`) ve doğrulama log şaşkınlığı (`validation`) ile birlikte 1, 50, 100 ve 200 numaralı adımlardaki eğitim kaybı yörüngelerini karşılaştırıyor; her iki çalıştırmanın $2.45\text{ nats/byte}$ ikili harf eşiğini geçtiğini ve $0.15\text{ nats/byte}$ içinde uyuştuğunu doğruluyoruz:

<!--en:93c33b05-->
Her iki eğri de $\log 256 \approx 5.55$ değerinden başlar, 200 adımın tamamı boyunca birbirini yakından izler ve ikili harf eşiğinin oldukça altında neredeyse özdeş doğrulama kayıplarına ulaşır. Ancak 512 yığın büyüklüğündeki 200 adımın ($13\text{M}$ belirteç), :numref:`sec_gpt` içindeki 64 yığın büyüklüğünde kosinüs sönümlü 1000 adımdan ($8\text{M}$ belirteç) daha yüksek bir kayıpta bittiğine dikkat edin: ham belirteç iş hacmi, hedef kayba ulaşma süresiyle aynı şey değildir (Alıştırma :exref:`ex_ft-target`).

<!--en:cc8329d4-->
### Son Adımın Muhasebesi

<!--en:0ea6bf23-->
Son olarak `account`, temel çizgi ve son adım profillerini $8{,}192$ belirteç başına milisaniyeye normalleştirerek toplam gerçek süreyi ideal tepe aritmetik süresi, gerçekleşen matris çarpımı çekirdek süresi ve matris çarpımı dışı çekirdek süresiyle karşılaştırır.

<!--en:4eba1428-->
$8{,}192$ belirteç başına son adım matris çarpımlarında yaklaşık $7\text{ ms}$ ($5.7\text{ ms}$ bf16 idealinin %80'inin üzerinde çalışarak) ve aralarındaki bant genişliği sınırlı çekirdeklerde $5\text{ ms}$ harcar; bu, daralmaların FLOP sayısının %99'undan fazlasını gerçekleştirdiği ama sürenin yaklaşık %60'ını aldığı klasik bir çatı çizgisi bölünmesidir :cite:`Ivanov.Dryden.Ben-Nun.ea.2021`. Ne tek başına daha hızlı aritmetik (örneğin fp8) ne de tek başına matris çarpımı dışı bellek trafiğini kaldırmak $7\text{ ms}$ ile $5\text{ ms}$ olarak bölünmüş bir adımı yarıya indirebileceğinden, bir $2\times$ hızlanma daha elde etmek her ikisini birden gerektirir.

<!--en:30ac03ff-->
## Özet

<!--en:95040ba4-->
Bir çekirdek profili eğitim adımının darboğazını sınıflandırır ve her aday optimizasyonun kazancını daha uygulanmadan sınırlar: ana bilgisayar sevkini azaltmak en fazla cihaz boşta kalma süresi kadar, çekirdek kaynaştırma en fazla matris çarpımı dışı cihaz süresi kadar tasarruf sağlar ve matris çarpımları adımın $f$ kesrini kapladığında tensör çekirdeği hassasiyet iş hacmini iki katına çıkarmak $1/(1 - f/2)$ ile $2$ arasında bir hızlanma verir. Bir darboğazı kaldırmak adımın kalan paylarını kaydırdığı için optimizasyonlar sayısal eşdeğerlik açısından doğrulanmalı ve birikimli olarak ölçülmelidir. Tek bir RTX 4090 üzerinde 19M parametreli GPT adımımız neredeyse tamamen bf16 matris çarpımları ve çekirdek kaynaştırmanın etkisiyle iki kat hızlanarak %45–50 MFU düzeyine ulaştı ve tepe hıza yakın matris daralmaları ile bant genişliği sınırlı çekirdekler arasında yaklaşık 60/40 oranında bölünmüş bir son adım bıraktı. Son olarak $t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k)$ veri paralel maliyet modeli hem kısa fp32 adımında iki GPU üzerindeki yavaşlamayı ($31\text{ ms}$ PCIe tüm-indirgemesine karşı $22\text{ ms}$ adım) hem de 512 yığınlı bf16 adımında dört GPU üzerindeki yaklaşık $3\times$ hızlanmayı ($48\text{ ms}$ tüm-indirgemeye karşı $90\text{--}100\text{ ms}$ adım) doğru öngördü.

<!--en:2294243a-->
## Alıştırmalar

<!--en:94c0ab12-->
1. [code] **Model FLOP kullanım oranı.** :numref:`subsec_ft-subject` içindeki GPT modelinin $d = 512$ genişliğinde $L = 6$ bloğu ve $T = 128$ bağlam uzunluğu vardır. SwiGLU yuvarlamasına kadar her blok matris çarpımlarında $12d^2$ ağırlık tutar ve eğitim ağırlık ve belirteç başına yaklaşık $6\text{ FLOPs}$ gerektirir.
    1. $\mathbf{Q}\mathbf{K}^\top$ dikkat puanı çarpımı ve değer toplama ağırlıksız matris çarpımlarıdır. Belirteç ve blok başına eğitim FLOP sayılarını hesaplayın (geri geçişi ileri geçişin iki katı alın ve maskelenmiş elemanları dahil edin). Ağırlık FLOP sayısına oranlarının $T/(6d)$ olduğunu gösterin ve bu oranı $T = 128$ ile $T = 1{,}024$ için hesaplayın.
    1. Birikimli tablonun `TFLOP/s` ve `MFU` sütunlarını dikkat FLOP sayısı dahil edilmiş olarak ve her yapılandırmanın kendi doğal biçim tepe hızına oranıyla (bf16 içinde $165\text{ TFLOP/s}$, tf32 içinde $83\text{ TFLOP/s}$) birlikte yeniden hesaplayın.
    1. :numref:`subsec_ft-rungs` içinde kuramsal model FLOP sayısının donanımda yürütülen FLOP sayısından farklılaştığı iki yapılandırma veya çekirdek adı verin ve her farkın yönünü belirtin.
   :exlabel:`ex_ft-mfu`

<!--en:060568ca-->
1. [code] **Bir adımın sabit maliyeti.** $B$ pencere yığın büyüklüğündeki bf16 adım süresini, adım başına sabit maliyet $a$ ve pencere başına maliyet $b$ olmak üzere $t(B) = a + bB$ olarak modelleyin.
    1. $B = 32, 64, 128, 256, 512$ değerlerinde adım süresini ölçün, en küçük karelerle $a$ ve $b$ değerlerini oturtun ve $B = 64$ adımının ne kadarlık kesrinin $a$ tarafından açıklandığını raporlayın.
    1. Metin, AdamW güncellemelerini ve fp32/bf16 ağırlık dönüşümlerini $\sim 0.75\text{ ms/step}$ olarak tahmin etmişti. Bu miktar $a$ sabitinin hangi kesrini açıklar? $B$ değerinden bağımsız diğer işleri saptayın ve $B = 32$ noktasındaki bir profille kontrol edin.
    1. Doğrusal uyumunuzu kullanarak $B = 1{,}024$ ve $B = 2{,}048$ noktalarında iş hacmini öngörün, $24\text{ GiB}$ GPU belleğine sığıp sığmadıklarını kontrol edin ve sığanları ölçün.
   :exlabel:`ex_ft-fixed`

<!--en:04793dfa-->
1. [code] **Yeniden hesaplamanın maliyeti.** :numref:`subsec_ft-rungs` içindeki aktivasyon kontrol noktası alma hem FLOP sayısı tahminini hem de tek başına ileri geçiş süresi tahminini geride bıraktı.
    1. Tek başına ileri geçişin ve kontrol noktalı adımın `d2l.kernel_times` ile profilini çıkarın. Kontrol noktası almanın eklediği çekirdekleri tek başına ileri geçiş çekirdekleriyle eşleştirin: hangileri değişmeden yeniden görünür ve hangileri geri çekirdeklerin içine kaynaştırılır?
    1. Yalnızca altı bloğun ileri geçiş süresini (gömmeler ve çıktı katmanı hariç) ölçün ve iş hacmi alt sınırını yeniden hesaplayın.
    1. Yalnızca her iki bloktan birini kontrol noktasına alın: çalıştırmadan önce ölçümlerinizden iş hacmini ve belleği öngörün, ardından ölçüp karşılaştırın.
   :exlabel:`ex_ft-remat`

<!--en:83fc8f10-->
1. [code] **Nedensellik kapısı.** Kusurlu bir dikkat çekirdeğinin nedensel maskeyi sessizce yok saydığını varsayalım.
    1. Hem temel çizgi hem de öğrenici kusurlu çekirdeği kullansaydı :numref:`subsec_ft-waterfall` içindeki eğitim kaybının, doğrulama penceresi kaybının ve $2.45\text{ nats/byte}$ ikili harf eşiğinin neden bu kusuru yakalayamayacağını açıklayın.
    1. Bir mini yığındaki her dizinin son girdi belirtecini bozan ve daha önceki tüm konumlardaki logitlerin sayısal tolerans içinde değişmeden kaldığını doğrulayan bir sınama yazın. Bunu `learner` üzerinde ve dikkati nedensel maskeyi atlayan bir kopya üzerinde çalıştırın.

<!--en:e4357aea-->
1. **İş hacmi ve hedefe ulaşma süresi.** :numref:`sec_batch_size` içindeki model, $b$ yığın büyüklüğünde eğitimin bir hedef kayba ulaşmak için $E(b) = E_{\min}(1 + b / b_{\textrm{noise}})$ eğitim örneği gerektirdiğini tahmin eder; burada $b_{\textrm{noise}}$ gradyan gürültü ölçeğidir.
    1. $\rho > 1$, 512 yığınının 64 yığınına iş hacmi oranı olsun. 512 yığınının hedef kayba daha kısa gerçek sürede ulaşmasının ancak ve ancak
       $$b_{\textrm{noise}} > \frac{512 - 64\rho}{\rho - 1},$$
       olduğunda sağlandığını gösterin ve bu eşiği $\rho = 1.2$, $\rho = 1.7$ ve :numref:`subsec_ft-waterfall` içindeki ölçülen $\rho$ için hesaplayın.
    1. :numref:`subsec_ft-rungs` içindeki her değişikliği, zayıf ölçeklemeli veri paralelliğini ve Muon optimize edicisine (:numref:`sec_muon`) geçişi $E(b)$ değerini mi, belirteç iş hacmini mi yoksa her ikisini birden mi değiştirdiğine göre sınıflandırın.
   :exlabel:`ex_ft-target`

<!--en:e2ef6486-->
1. [code] **256 genişliği.** `num_hiddens=256` değerinde `d2l.GPT`, :numref:`sec_gpt` içinde eğitilen mimariyle eşleşir.
    1. $8{,}192 \times 256$ ile $256 \times 256$ boyutlu $\mathbf{W}_o$ çıktı izdüşümü için 4 baytlık tf32 ve 2 baytlık bf16 içinde aritmetik yoğunluğu hesaplayın, her ikisini RTX 4090 çatı çizgisine (:numref:`fig_roofline`) yerleştirin ve bu çarpım için bf16 hızlanmasını öngörün.
    1. `num_hiddens=256` değerinde temel çizgiyi ve :numref:`subsec_ft-rungs` içindeki ilk iki optimizasyonu çalıştırın, `profile` ve `account` ile profillerini çıkarın ve ölçülen matris çarpımı hızlanmasını çatı çizgisi öngörünüzle karşılaştırın.
   :exlabel:`ex_ft-width`

<!--en:dcf15536-->
1. [code] **Değişikliklerin sırası.** Birikimli tablodaki her hızlanma oranı kendisinden önce uygulanan optimizasyonlara bağlıdır.
    1. Temel çizgi profilini ve :numref:`subsec_ft-precision` içindeki sınırı kullanarak derlenmemiş temel çizgiye doğrudan bf16 uygulamanın hızlanmasını öngörün.
    1. Bu hızlanmayı ölçün ve hem öngörünüzle hem de birikimli tablodaki `+ bf16` satırıyla karşılaştırın. Ardından bf16 üzerine derlemeyi (tablonun ikinci satırı) uygulayın ve çekirdek profillerini kullanarak her iki oranın nasıl kaydığını açıklayın.
   :exlabel:`ex_ft-order`

<!--en:3fecd44e-->
[Tartışmalar](https://d2l.discourse.group/t/36793)

<!--en:6367036c-->
Vaka çalışması: Transformer modelini adım adım hızlandırma<br>**profil güdümlü Amdahl sınırları · kaynaştırma ve CUDA çizgeleri · bf16 ve FlashAttention · yığın boyutlandırma · çoklu GPU ölçekleme · MFU**

<!--en:4942df79-->
::: {.slide title="Bir GPT Adımı 6 ms Matematik İster Ama 25 ms Sürer"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:d8e61ac9-->
- **Donanım hız sınırı ($5.7\text{ ms}$):** 6 bloklu, 512 genişlikli GPT modelimizin ($N = 19\text{M}$, $n = 8{,}192$ belirteç) bir adımı $6Nn \approx 0.93\text{ TFLOP}$ gerçekleştirir ve $165.2\text{ TFLOP/s}$ (`bf16`) hızda yalnızca $5.7\text{ ms}$ gerektirir.

<!--en:5f6a1f28-->
- **Ölçülen `fp32` temel çizgisi ($\sim 25\text{ ms}$):** `bf16` hesaplama tabanından $> 4\times$ daha yavaş çalışır ($\sim 23\%$ MFU).

<!--en:f5812e3c-->
- **$19\text{ ms}$ boşluğun ayrıştırılması:** Yaklaşık $6\text{ ms}$ `tf32` ile `bf16` Tensor Core hız farkından gelir; kalan $\sim 13\text{ ms}$ ise kaynaştırılmamış bant genişliği sınırlı çekirdeklerden ve sevk boşluklarından gelir.

<!--en:83e754d7-->
::: {.slide title="Model Genişliğini 512 Seçme: Matris Çarpımlarını I* Üzerine Taşıma"}

<!--en:b5d4a230-->
[Çatı Çizgisi Konumlandırması]{.kicker}

<!--en:dc7dce8d-->
- **Sırt noktasını aşmak:** $d = 512$ ve $n = 8{,}192$ belirteçte blok izdüşümleri `tf32` içinde $I = 125\text{--}185\text{ FLOP/B}$ ($> I^* = 82$) ve `bf16` içinde $250\text{--}370\text{ FLOP/B}$ ($> I^* = 164$) düzeyine ulaşır.

<!--en:9f2dd1c3-->
- **512 genişliği neden önemlidir:** Her GEMM hesaplama çatısına sağlam biçimde oturduğundan Tensor Core $P$ hızını `tf32` kipinden `bf16` biçimine iki katına çıkarmak GEMM süresini doğrudan yarıya indirir.

<!--en:7326e33b-->
::: {.slide title="Uçtan Uca Deney Düzeni ve Zamanlama Protokolü"}

<!--en:8bf89114-->
[Kıyaslama Disiplini]{.kicker}

<!--en:f8177a47-->
Her optimizasyonun eşit koşullarda değerlendirilmesini sağlamak için kıyaslamamız tüm basamaklar boyunca modeli, veri hattını ve zamanlama protokolünü sabit tutar:

<!--en:9e4b131a-->
- **Sıfır ana bilgisayar aktarım gürültüsü:** $270\text{ MB}$ WikiText-103 bayt derleminin tamamı GPU DRAM içinde durur; her adım rastgele $128$ baytlık pencereleri doğrudan cihaz üzerinde örnekler.

<!--en:8680a8c1-->
- **Derli toplu parametre durumu:** $16\text{ B/param}$ ile $19\text{M}$ parametreli AdamW durumu yalnızca $0.3\text{ GiB}$ yer kaplar; ne gradyan biriktirme ne de FSDP parçalaması gerektirir.

<!--en:d5793cd5-->
- **Eşzamanlı çok pencereli ölçüm (`tokens_per_second`):** $20$ ısınma adımının ardından cihaz bariyerleri arasında $50$ adımlık $3$ zamanlanmış pencere çalıştırarak ortanca $\text{tokens/s}$, artımlı hızlanma ve pencere yayılımını ($\textrm{range}/\textrm{median}$) raporlar.

<!--en:685a067c-->
- **Zamanlama öncesi doğruluk kapısı:** Her basamak kıyaslamaya girmeden önce sayısal uyumu (logitler veya ağırlık güncellemeleri üzerinde `allclose`) doğrular.

<!--en:146c8788-->
::: {.slide title="Sonraki Hızlanmayı Sınırlamak İçin Önceki Profili Kullanma"}

<!--en:82dd7802-->
[Öngörücü Yöntem]{.kicker}

<!--en:bbba3651-->
- **Ana bilgisayar sevki ve kaynaştırma sınırları:** Boşta başlatma aralıklarını kaldırmak hızlanmayı $t_{\textrm{step}}/t_{\textrm{busy}}$ ile sınırlarken, matris çarpımı dışı çekirdekleri ($t_{\textrm{other}}$) kaynaştırmak hızlanmayı $t_{\textrm{step}}/t_{\textrm{products}}$ ile sınırlar.

<!--en:81b2f320-->
- **Hassasiyet (`tf32` $\to$ `bf16`):** GEMM işlemleri adımın $f$ payını aldığında GEMM hızını ikiye katlamak $\ge \frac{1}{1 - f/2}$ kazandırır (aktivasyon trafiği de yarıya indikçe $2.0\times$ değerine kadar çıkar).

<!--en:28ab3e72-->
- **Yığın boyutlandırma ve yeniden hesaplama:** $B \to 8B$ büyütmek yalnızca sabit $40\text{ B/param}$ işini amorti eder ($\le 1.05\times$), yeniden hesaplama ise $+2N\text{ FLOPs/tok}$ maliyeti getirir ($\ge 0.75\times$).

<!--en:fc6fa6e9-->
::: {.slide title="Basamak 0 (Temel Çizgi): Anında fp32 Adımının Profili" only="pytorch"}

<!--en:0605a104-->
[Temel Çizgi Profili]{.kicker}

<!--en:dda1a5a5-->
$64$ yığın büyüklüğünde ($8{,}192$ belirteç/adım) anında `float32` temel çizgisinin (`tf32` matris çarpımları, kaynaştırılmış AdamW) profilini çıkarmak $\sim 25\text{ ms}$ sürenin nereye gittiğini ortaya koyar:

<!--en:7fb32258-->
- **Tanı:** GPU, $25\text{ ms}$ adımın neredeyse $100\%$ kadarında meşguldür (ek yük sınırlı değildir); matris çarpımları $\sim 64\%$ ($15.6\text{ ms}$) ve kısa bant genişliği sınırlı eleman bazlı/norm çekirdekleri kalan $\sim 36\%$ ($8.8\text{ ms}$) payı alır.

<!--en:a4a97a53-->
- **Derleme için Amdahl sınırı:** Kaynaştırma ve CUDA çizgeleri matris çarpımı dışı *tüm* çekirdekleri ve başlatma boşluklarını ortadan kaldırsa bile adım en fazla $25\text{ ms} \to 15.6\text{ ms}$ düzeyine inebilir (**$\le 1.6\times$ hızlanma**).

<!--en:a3489b5a-->
::: {.slide title="Basamak 0 (Temel Çizgi): Derlenmiş fp32 Adımının Profili" only="jax"}

<!--en:0605a104-2-->
[Temel Çizgi Profili]{.kicker}

<!--en:91fc2468-->
JAX'te temel çizgi `train_step` fonksiyonumuz zaten `nnx.jit` ile derlenmiştir; dolayısıyla XLA eleman bazlı zincirleri şimdiden kaynaştırmıştır:

<!--en:7e984dcb-->
- **Tanı:** GPU, $\sim 24\text{ ms}$ adımın $98\%$ kadarında meşguldür; matris çarpımları $\sim 65\%$ pay alırken XLA'nın kaynaştırılmış çekirdekleri (ve kaynaştırılmamış XLA dikkati) $\sim 35\%$ pay alır.

<!--en:53786ec2-->
- **Ana bilgisayar ek yükünü kaldırma için Amdahl sınırı:** Cihaz şu anda adımın yalnızca $2\%$ kadarında ana bilgisayarı beklediğinden Python sevk işini azaltmak bu basamakta **en fazla $2\%$** kazandırabilir; yine de bunu kaldırmak daha sonra cihaz süresi kısaldığında ana bilgisayar sevkinin sonraki basamakları tıkamasını önler.

<!--en:bab59cb4-->
::: {.slide title="Basamak 1: Inductor Kaynaştırması ve CUDA Çizgesi Oynatma" only="pytorch"}

<!--en:30e3014a-->
[Derleyici ve Yeniden Oynatma]{.kicker}

<!--en:c5f8198c-->
Inductor operatör kaynaştırmasını durağan şekilli CUDA çizgesi yeniden oynatmayla birleştirerek modeli `torch.compile(model, dynamic=False, mode='reduce-overhead')` ile derliyoruz:

<!--en:b54fa128-->
- **Sonuç ($1.16\times$ hızlanma):** Logitler $1.5 \times 10^{-5}$ hassasiyetle eşleşir; kaynaştırma matris çarpımı dışı çekirdeklerden $2.2\text{ ms}$ tıraşlar ($24.5 \to 22.3\text{ ms}$) ve CUDA çizgeleri çekirdekler arası $\sim 1\text{ ms}$ başlatma boşluğunu kapatır.

<!--en:10160fb3-->
::: {.slide title="Basamak 1: jit_partial ile PyTree Dolaşımını Kaldırma" only="jax"}

<!--en:3110f490-->
[Ana Bilgisayar Sevkini Kaldırma]{.kicker}

<!--en:6cffac25-->
`nnx.jit` üzerinden boş bir çağrının süresini ölçmek, Python `nnx.Module` ve `nnx.Optimizer` başvuru çizgesini dolaşmanın **adım başına neredeyse $9\text{ ms}$ CPU süresi** aldığını ortaya koyar; bu maliyet yalnızca GPU adımı $24\text{ ms}$ sürdüğü için gizlenir:

<!--en:768fbf32-->
- **`nnx.jit_partial(..., graph=False)`:** Her adımın yalnızca `(X, Y)` mini yığınını geçirmesi için model ve optimize edici durumunu ağaç kipinde bir kez bağlayarak ana bilgisayar sevkini $\sim 9\text{ ms}$ düzeyinden $0.23\text{ ms}$ düzeyine indirir (şimdi $\sim 1\%$ iş hacmi kazandırır ve sonraki tüm basamaklar için $9\text{ ms}$ ana bilgisayar tabanını kaldırır).

<!--en:356278b0-->
::: {.slide title="Basamak 1 Sonrası Profil: Matris Çarpımları Üçte İki Pay Alır"}

<!--en:9dbfbf5d-->
[İkinci Profil]{.kicker}

<!--en:9360717d-->
Basamak 1 sonrasında adımın profilini çıkarmak GPU'nun adımın $99\text{--}100\%$ kadarında meşgul olduğunu ve matris çarpımlarının cihaz süresinin $f \approx 65\text{--}71\%$ kadarını tükettiğini gösterir:

<!--en:cc2e20e9-->
- **Basamak 2 öngörüsü (`bfloat16` karma hassasiyet):** Tensor Core GEMM işlemlerini `tf32` ($82.6\text{ TFLOP/s}$) kipinden `bfloat16` ($165.2\text{ TFLOP/s}$) biçimine geçirmek matris çarpımı süresini yarıya indirir.

<!--en:6ef42472-->
- **Kuramsal sınırlar:** *Yalnızca* matris çarpımlarının ($f \approx 0.68$) hızı iki katına çıkarsa hızlanma $\frac{1}{1 - f/2} \approx \mathbf{1.52\times}$ olur; matris çarpımı dışı çekirdekler de 2 baytlık aktivasyonlar taşıyarak bellek trafiğini yarıya indirirse hızlanma **$2.0\times$** değerine yaklaşır.

<!--en:150996e3-->
::: {.slide title="Basamak 2: Karma Hassasiyetli bf16 Adımı 1.75× Hızlandırır" only="pytorch"}

<!--en:cdef7d8b-->
[Azaltılmış Hassasiyet]{.kicker}

<!--en:33aebc4e-->
`torch.autocast('cuda', torch.bfloat16)` etkinleştirmek; ana ağırlıkları, normları, artık akışı ve kaybı `float32` içinde tutarken doğrusal katmanları ve kaynaştırılmış FlashAttention (`F.scaled_dot_product_attention`) hesabını `bfloat16` içinde çalıştırır:

<!--en:191eb09d-->
- **$1.74\times$ neden $[1.55\times, 2.0\times]$ aralığına temiz biçimde oturur:** Logitler $0.2\%$ içinde ($< 1\%$ kapısı) uyuşur. Hızlanma, yalnızca matris çarpımına dayalı $1.55\times$ sınırını aşar; çünkü `bfloat16` GEMM işlemleri `tf32` kipinden daha yüksek Tensor Core verimliliğine ulaşır ve kaynaştırılmış ara çekirdekler 4 baytlık `float32` tensörleri yerine 2 baytlık `bfloat16` tensörleri taşır.

<!--en:ef455a2d-->
::: {.slide title="bf16 Neden Yalnızca Matris Çarpımlı Amdahl Sınırını Aştı?" only="pytorch"}

<!--en:1b42d278-->
[Hassasiyet ve Bant Genişliği]{.kicker}

<!--en:b257f906-->
`torch.autocast('cuda', torch.bfloat16)` kaynaklı $1.75\times$ hızlanmayı ayrıştırmak, azaltılmış hassasiyetin her iki çatı çizgisi rejimini aynı anda nasıl hızlandırdığını vurgular:

<!--en:f8ce5e5f-->
- **Hesaplama sınırlı çekirdekler (GEMM ve FlashAttention):** Tensor Core tepe iş hacmi $82.6 \to 165.2\text{ TFLOP/s}$ düzeyine iki katına çıkar ve daha küçük 16 bit işlenenler yazmaç öbeği baskısını ve paylaşılan bellek banka çakışmalarını azaltır.

<!--en:98cdb17f-->
- **Bant genişliği sınırlı çekirdekler (SwiGLU, döner gömmeler, görünümler):** Aktivasyon eleman boyutunu $4\text{ B} \to 2\text{ B}$ düzeyine yarıya indirmek doğrusal izdüşümler arasındaki her ara tensör için DRAM okuma/yazma trafiğini yarıya indirir.

<!--en:31c9f879-->
- **`float32` içinde kalanlar (tam $2.0\times$ hızlanmayı önleyenler):** Ana ağırlıklar, gradyanlar, AdamW momentleri ($28\text{ B/param}$), RMSNorm indirgemeleri, artık akış toplamaları ve çapraz entropi log olasılıkları sayısal kararlılık için 32 bitte kalır.

<!--en:b5d11595-->
::: {.slide title="Basamak 2a: Karma Hassasiyetli bf16 Matris Çarpımlarını 1.45× Hızlandırır" only="jax"}

<!--en:cdef7d8b-2-->
[Azaltılmış Hassasiyet]{.kicker}

<!--en:d3d90e17-->
`d2l.to_bf16` uygulamak; ana parametreleri, normları, gömmeleri ve artık akışı `float32` içinde tutarken tüm doğrusal izdüşümlerde `dtype=jnp.bfloat16` ayarlar:

<!--en:cac5dbca-->
- **Tek başına `bf16` neden $1.45\times$ verdi ($1.48\times$ matris çarpımı sınırıyla uyumlu):** Varsayılan `jax.nn.dot_product_attention`, DRAM'de tam $T \times T$ dikkat matrisini somutlaştıran bir XLA gerçekleştirimini kullanır.

<!--en:0815153d-->
::: {.slide title="Basamak 2b: cuDNN Kaynaştırılmış FlashAttention 1.35× Daha Ekler" only="jax"}

<!--en:a672c839-->
[Yonga Üstü Dikkat]{.kicker}

<!--en:6cf45914-->
Q, K ve V artık 16 bit `bfloat16` biçiminde olduğuna göre `jax.nn.dot_product_attention` çağrısını $T \times T$ puan matrisini DRAM'e yazmadan dikkati yonga üstü SRAM'de karolayan cuDNN kaynaştırılmış FlashAttention çekirdeğine (`implementation='cudnn'`) geçirebiliriz:

<!--en:d7abde49-->
- **Birleşik `bf16` + FlashAttention kazancı ($\approx 1.96\times$):** Yonga dışı dikkat matrisi trafiğini ortadan kaldırmak adımı **$1.35\times$** daha hızlandırarak birikimli hassasiyet + dikkat hızlanmasını neredeyse $2\times$ düzeyine taşır.

<!--en:25a9ab6c-->
::: {.slide title="Basamak 3: Mini Yığını 512 Pencereye Büyütme"}

<!--en:05d74ae3-->
[Sabit İşi Amorti Etme]{.kicker}

<!--en:baa2b45f-->
GPU zaten $100\%$ meşgul olduğundan yığını $64 \to 512$ pencereye ($65{,}536$ belirteç/adım) $8\times$ büyütmek yalnızca $n$ belirteç sayısı yerine $N = 19\text{M}$ parametre sayısıyla ölçeklenen cihaz işini amorti edebilir:

<!--en:b31a5396-->
- **Adım başına sabit bellek trafiği ($40\text{ B/param} = 0.76\text{ GB}$):** Kaynaştırılmış AdamW $28\text{ B/param}$ (`fp32` ağırlık, gradyan, iki moment) okur/yazar ve karma hassasiyet ağırlıkları/gradyanları `fp32` ile `bf16` arasında dönüştürür ($12\text{ B/param}$); bu işlem $1\text{ TB/s}$ hızda $\sim 0.75\text{ ms}$ sürer ($12.5\text{ ms}$ süren 64 yığınlı adımın $\sim 6\%$ kadarı).

<!--en:9f9bf690-->
- **Öngörü ($\le 5\%$ kazanç):** $0.75\text{ ms}$ sürenin $7/8$ kadarını amorti etmek yüzde birkaç iş hacmi kazancı öngörürken, çoklu GPU tüm-indirgeme ölçeklenebilsin diye adımı $\sim 95\text{ ms}$ düzeyine uzatır.

<!--en:9c4a6f4d-->
::: {.slide title="Yığın 512 Profili: %60 Matris Çarpımı, %40 Bellek Trafiği"}

<!--en:8f9e500b-->
[Üçüncü Profil]{.kicker}

<!--en:d35547f2-->
$512$ yığın büyüklüğünde aktivasyon belleği $\sim 8\text{ GiB}$ tüketir ($24\text{ GiB}$ GPU'nun üçte ikisini boş bırakır) ve profil adımın son tek GPU dengesini gösterir:

<!--en:13bde0bc-->
- **Zamanın gittiği yer:** GPU, $\sim 91\text{--}100\text{ ms}$ adımın $100\%$ kadarında meşguldür; matris çarpımları ve kaynaştırılmış dikkat adımın **$\sim 57\text{--}60\%$** kadarını alırken kaynaştırılmış bant genişliği sınırlı çekirdekler (RMSNorm, SwiGLU, RoPE ve `fp32`/`bf16` dönüşümleri) kalan **$\sim 40\%$** payı alır.

<!--en:eb46cc5a-->
::: {.slide title="Dal Testi: Aktivasyon Kontrol Noktası Maliyetini Öngörme"}

<!--en:af7c9de0-->
[Kontrol Noktası Öngörüsü]{.kicker}

<!--en:747a1da8-->
$512$ yığın büyüklüğü $24\text{ GiB}$ içine kolayca sığsa da blok başına aktivasyon kontrol noktası almayı (`kept=False` dalı) açarsak ne olur? Korunan iş hacmini iki yolla sınırlayabiliriz:

<!--en:bb2f7699-->
1. **FLOP sayısına göre:** Geri yayılım sırasında her bloğun ileri geçişini yeniden hesaplamak blok aritmetiğini $6N \to 8N\text{ FLOPs/token}$ düzeyine çıkarır ve $6/8 = \mathbf{0.75\times}$ iş hacmi öngörür.

<!--en:1ec3079a-->
2. **Tek başına ileri geçiş süresine ($t_{\textrm{fwd}}$) göre:** Yalnızca ileri geçişin süresini ölçmek $\frac{1}{1 + t_{\textrm{fwd}} / t_{\textrm{step}}} \approx \mathbf{0.76\text{--}0.77\times}$ iş hacmi öngörür.

<!--en:5ddd43a2-->
::: {.slide title="Kontrol Noktası Ölçümü: Kaynaştırılmış Yeniden Hesaplama Tabanı Aşar"}

<!--en:4e066523-->
[Kontrol Noktası Ölçümü]{.kicker}

<!--en:a8256335-->
6 Transformer bloğunun tamamını `Checkpointed` içine sarmak, hem $0.75\times$ FLOP sınırını hem de $0.77\times$ ileri zamanlama sınırını aşarak iş hacminin **$0.79\text{--}0.85\times$** kadarını korurken aktivasyon belleğini üçte iki oranında azaltır ($7\text{--}9\text{ GiB} \to 2.6\text{--}3.2\text{ GiB}$):

<!--en:8560b614-->
- **Yeniden hesaplama neden tek başına ileri geçişten daha ucuza gelir:** Blok matris çarpımlarının tam olarak yeniden yürütülmesi gerekirken ($+14\text{ ms}$), derleyici yeniden hesaplanan eleman bazlı çekirdekleri (SwiGLU, RoPE, normlar) doğrudan onları tüketen geri çekirdeklerin içine kaynaştırır ve $13\text{ ms}$ tekil DRAM trafiğinin büyük bölümünden tasarruf eder.

<!--en:9f9d86d2-->
::: {.slide title="Birikimli Tek GPU Şelalesi: ~2× Hızlanma, %45–50 MFU"}

<!--en:432b13ec-->
[Tek GPU Sonuçları]{.kicker}

<!--en:9b18928c-->
Tüm tek GPU basamaklarını yan yana özetlemek, belirteç iş hacmini ulaşılan `TFLOP/s` ($6N\text{ FLOPs/token}$) ve **model FLOP kullanım oranı** ($\textrm{MFU} = \textrm{achieved FLOP/s} / 165.2\text{ TFLOP/s}$) değerlerine dönüştürür:

<!--en:3188afaf-->
- **Çıkarım:** Birikimli tek GPU optimizasyonları büyük ölçüde `bfloat16` Tensor Core birimleri ve operatör/dikkat kaynaştırmasının etkisiyle **iş hacmini iki katına çıkarır ($\sim 2.0\text{--}2.1\times$)** ve RTX 4090 üzerinde **$\sim 45\text{--}50\%$ MFU** düzeyine ulaşır.

<!--en:cc46e389-->
::: {.slide title="Adım ve Bağlantı Sürelerinden Çoklu GPU Ölçeklemeyi Öngörme"}

<!--en:d023c261-->
[Veri Paralel Maliyet Modeli]{.kicker}

<!--en:fd3e0741-->
- **Sabit $76\text{ MB}$ tüm-indirgeme maliyeti:** Ana bilgisayar aşamalı PCIe üzerinden ($\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$), $19\text{M}$ adet `fp32` gradyanını eşzamanlamak $31\text{ ms}$ ($k=2$) ve $47\text{ ms}$ ($k=4$) sürer.

<!--en:06b282ed-->
- **Zıt yönlü iki öngörü:** $64$ yığınında ($t_{\textrm{step}}(1) \approx 22\text{ ms} < 31\text{ ms}$) $k=2$ **yavaşlar** ($\sim 0.85\times$); $512$ yığınında ($t_{\textrm{step}}(1) \approx 95\text{ ms}$) ise $k=4$ **$\approx 2.6\text{--}2.7\times$** hıza ulaşır.

<!--en:13e31eb0-->
::: {.slide title="Ölçülen Ölçekleme: Yığın 64 Kaybeder, Yığın 512 3× Yakalar"}

<!--en:f5d70ecf-->
[Çoklu GPU Ölçümü]{.kicker}

<!--en:de0b14f3-->
$k = 1, 2, 4$ GPU üzerinde üretim düzeyi veri paralelliği çalıştırmak zıt işaretli her iki öngörüyü de sınar:

<!--en:c787a631-->
**Her iki öngörü de doğrulanır:** Tek başına $76\text{ MB}$ tüm-indirgeme $31\text{ ms}$ ($k=2$) ve $48\text{ ms}$ ($k=4$) ölçülür. $64$ yığınında ikinci bir GPU eklemek eğitimi yavaşlatır ($\sim 0.85\text{--}0.95\times$); `bfloat16` biçiminde $512$ yığınında ise $4$ GPU **tek GPU iş hacminin $\sim 2.9\text{--}3.2\times$ katına** ulaşır ($\sim 1.9\text{--}2.3\text{M tokens/s}$, yani **tek GPU temel çizgimizin $6\text{--}7\times$ katı**) ve geri geçiş kova örtüşmesi örtüşmesiz tabanın üzerindeki ek kazancı sağlar.

<!--en:31f4b0f0-->
::: {.slide title="Uçtan Uca Eğitim Kapısı: Temel Çizgi Yakınsamasını Yakalama"}

<!--en:1b718c47-->
[Sayısal Doğrulama]{.kicker}

<!--en:b3724792-->
$2\times$ daha hızlı bir tek GPU adımı ancak `float32` temel çizgisiyle aynı gösterimi öğreniyorsa geçerlidir. Özdeş biçimde ilklenmiş iki modeli (biri `baseline`, diğeri `bf16` içinde `+ batch 512` olan `final`) bire bir aynı $512$ pencereli $200$ mini yığın ($\sim 13\text{M}$ belirteç, 50 adımlık doğrusal öğrenme oranı ısınmasıyla) üzerinde eğitiyoruz:

<!--en:cc303f68-->
- **Kapı geçildi:** Her iki eğri de $\ln 256 \approx 5.55$ değerinden başlar, $200$ adımın tamamı boyunca $0.05\text{ nats/byte}$ içinde birbirini izler ve aynı doğrulama kaybına ulaşır ($2.45$ ikili harf eşiğinin oldukça altında $1.5\text{--}1.6$).

<!--en:f8e15f48-->
::: {.slide title="İş Hacmi ve Hedef Kayba Ulaşma Süresi"}

<!--en:0724e344-->
[Optimizasyon Uyarısı]{.kicker}

<!--en:1b2049e1-->
- **Kritik yığın büyüklüğü ($b_{\textrm{noise}}$):** $b$ yığın büyüklüğünde eğitim, hedef doğrulama kaybına ulaşmak için toplam $E(b) = E_{\min}(1 + b/b_{\textrm{noise}})$ belirteç gerektirir.

<!--en:5c9e839a-->
- **$b_{\textrm{noise}}$ ötesinde azalan getiri:** $b \gg b_{\textrm{noise}}$ olduğunda daha temiz gradyan tahminleri adım başına daha küçük yığınlarla neredeyse aynı parametre ilerlemesini sağlayarak toplamda daha fazla belirteç gerektirir.

<!--en:439dbb09-->
- **Sistem kuralı:** Yığını koruyan hızlanmalar (`compile`, `bf16`, FlashAttention, güçlü ölçeklemeli veri paralelliği) hedef kayba ulaşma süresini her zaman kısaltır; yığını büyüten değişiklikler ise yalnızca $b \lesssim b_{\textrm{noise}}$ iken yardımcı olur.

<!--en:996ef7e6-->
::: {.slide title="Son Adımın Milisaniye Muhasebesi"}

<!--en:3f4b8d66-->
[Son Muhasebe]{.kicker}

<!--en:3d782c87-->
Çekirdek profillerimizi $8{,}192$ belirteç başına milisaniyeye normalleştirmek, temel çizgi ve son adımların her milisaniyesini ideal Tensor Core tepe süresine (`bf16` içinde $5.7\text{ ms}$, `tf32` içinde $11.3\text{ ms}$) karşı açıklar:

<!--en:b86ac196-->
- **Son adım neden $\sim 45\text{--}50\%$ MFU ile çalışır ($5.7\text{ ms}$ ideale karşı $11.4\text{--}12.5\text{ ms}$):**
  - **Matris çarpımları ($\sim 7\text{ ms}$):** Tüm aritmetiğin $> 99\%$ kadarını gerçekleştirirken **$5.7\text{ ms}$ donanım tepesinin $> 80\%$ oranında** çalışır.
  - **Bant genişliği sınırlı çekirdekler ($\sim 5\text{ ms}$):** Normlar, SwiGLU, RoPE, tip dönüşümleri ve AdamW, FLOP sayısının $< 1\%$ kadarını yapar ama DRAM üzerinden bayt taşırken **adım süresinin $\sim 40\%$ kadarını** tüketir.

<!--en:a2c01b60-->
::: {.slide title="Kavram Kontrolü: Amdahl Sınırları, Ölçekleme ve Sonraki Adımlar"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:fca6ba74-->
Üç soruyu yanıtlamak için son milisaniye muhasebesini kullanın (`bf16` tepesine yakın matris çarpımlarında $7\text{ ms}$ + bant genişliği sınırlı matris çarpımı dışı çekirdeklerde $5\text{ ms}$ $8{,}192$ belirteç başına $= 12\text{ ms}$):

<!--en:79c0bc38-->
1. Matris çarpımlarını `bfloat16` ($165\text{ TFLOP/s}$) biçiminden `fp8` ($330\text{ TFLOP/s}$) biçimine geçirerek $5\text{ ms}$ matris çarpımı dışı çekirdeklere dokunmadan matris çarpımı süresini $7\text{ ms} \to 3.5\text{ ms}$ düzeyine yarıya indirdiğimizi varsayalım. Adım hızlanması nedir?

<!--en:1e38a92b-->
2. Tersine, `bfloat16` matris çarpımları $7\text{ ms}$ düzeyinde kalırken elle yazılmış özel dev çekirdeklerin $5\text{ ms}$ matris çarpımı dışı bellek trafiğinin *tamamını* kaynaştırıp yok ettiğini varsayalım. Adım hızlanması nedir?

<!--en:3beb5653-->
3. Tek GPU üzerinde bir **$2\times$ hızlanma daha** ($12\text{ ms} \to 6\text{ ms}$) elde etmek ne gerektirir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:8315a2cc-->
1. **Yalnızca `fp8` matris çarpımları:** Adım süresi $12\text{ ms} \to 3.5 + 5.0 = 8.5\text{ ms}$ düzeyine düşer; hızlanma **$12 / 8.5 \approx 1.41\times$** olur ($2\times$ değerinin oldukça altında).

<!--en:2c0988c6-->
2. **Yalnızca tüm matris çarpımı dışı çekirdekleri kaldırmak:** Adım süresi $12\text{ ms} \to 7.0\text{ ms}$ düzeyine düşer; hızlanma **$12 / 7.0 \approx 1.71\times$** olur (yine $2\times$ altında).

<!--en:ef94fe5f-->
3. **Her ikisi aynı anda gereklidir:** $12\text{ ms}$ adım $58\%$ hesaplama sınırlı ($7\text{ ms}$) ve $42\%$ bant genişliği sınırlı ($5\text{ ms}$) olarak bölündüğünden onu $6\text{ ms}$ düzeyine yarıya indirmek **hem** daha hızlı `fp8` matris çarpımlarını ($7 \to 3.5\text{ ms}$) **hem de** daha dar/kaynaştırılmış aktivasyon bellek trafiğini ($5 \to 2.5\text{ ms}$) gerektirir.

<!--en:b533abd1-->
::: {.slide title="Özet: Adım Adım Transformer Optimizasyonu" only="pytorch"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:4490ca8b-->
| Optimizasyon basamağı | Hedeflenen darboğaz | Amdahl öngörüsü | Ölçülen kazanç | Birikimli hızlanma / MFU |

<!--en:ae2491a1-->
| **0. Temel çizgi (`fp32`/`tf32`)** | Referans ($26\text{ ms}$ / $8192$ bel.) | – | $1.00\times$ | $1.00\times$ ($\sim 22\%$ MFU) |

<!--en:cc89345a-->
| **1. `torch.compile`** | Matris çarpımı dışı trafik ve ana bilgisayar sevki | $\le 1.6\times$ | $1.16\times$ | $1.16\times$ ($\sim 25\%$ MFU) |

<!--en:b0f8332c-->
| **2. `bf16` (FlashAttention zaten açık)** | Tensor Core GEMM işlemleri | $1.5\text{--}2.0\times$ | $1.74\times$ | $\approx 2.0\times$ ($\sim 44\%$ MFU) |

<!--en:e2f24d11-->
| **3. Yığın $64 \to 512$** | Sabit $40\text{ B/param}$ adım işi ($0.75\text{ ms}$) | $\approx 1.05\times$ | $1.02\times$ | **$\approx 2.1\times$ ($\sim 45\%$ MFU)** |

<!--en:79ab3dbb-->
| **Dal: Kontrol noktası alma** | Aktivasyon belleği ($8.6 \to 3.2\text{ GiB}$) | $\ge 0.77\times$ | $0.85\times$ | Bellek tasarrufu (korunmadı) |

<!--en:d097122b-->
| **4. 4 GPU veri paralelliği** | Tek GPU tavanı ($48\text{ ms}$ tüm-indirgeme) | $\approx 2.7\times$ (yığın 512) | 1 GPU'ya göre **$\approx 2.9\times$** | **1 GPU temel çizgisine göre $\approx 6\times$** |

<!--en:d26f54f7-->
::: {.slide title="Özet: Adım Adım Transformer Optimizasyonu" only="jax"}

<!--en:c5a222f8-2-->
[Temel Çıkarımlar]{.kicker}

<!--en:4490ca8b-2-->
| Optimizasyon basamağı | Hedeflenen darboğaz | Amdahl öngörüsü | Ölçülen kazanç | Birikimli hızlanma / MFU |

<!--en:6ff94da4-->
| **0. Temel çizgi (`fp32`/`tf32`)** | Referans ($24\text{ ms}$ / $8192$ bel.) | – | $1.00\times$ | $1.00\times$ ($\sim 23\%$ MFU) |

<!--en:b76bb8c8-->
| **1. `jit_partial`** | Ana bilgisayar sevki | $1.02\times$ | $1.01\times$ | $1.01\times$ ($\sim 24\%$ MFU) |

<!--en:df8dda23-->
| **2. `bf16` + kaynaştırılmış dikkat** | Tensor Core GEMM ve $T \times T$ dikkat | $1.5\text{--}2.0\times$ | $1.45\times$, sonra $1.35\times$ | $\approx 2.0\times$ ($\sim 47\%$ MFU) |

<!--en:6c871822-->
| **3. Yığın $64 \to 512$** | Sabit $40\text{ B/param}$ adım işi ($0.75\text{ ms}$) | $\approx 1.05\times$ | $1.06\times$ | **$\approx 2.1\times$ ($\sim 50\%$ MFU)** |

<!--en:634cb76f-->
| **Dal: Kontrol noktası alma** | Aktivasyon belleği ($7.4 \to 2.6\text{ GiB}$) | $\ge 0.76\times$ | $0.79\times$ | Bellek tasarrufu (korunmadı) |

<!--en:37d80bd8-->
| **4. 4 GPU veri paralelliği** | Tek GPU tavanı ($48\text{ ms}$ tüm-indirgeme) | $\approx 2.6\times$ (yığın 512) | 1 GPU'ya göre **$\approx 3.2\times$** | **1 GPU temel çizgisine göre $\approx 7\times$** |
