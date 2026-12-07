<!--en:24d92728-->
# Parametreler, Durum ve Bellek

<!--en:7cb5c687-->
Önceki bölümde çerçevelerin her parametreyi otomatik olarak bulabilmesi için modelleri modül ağaçları olarak düzenledik. Şimdiye kadar bir modelin başka neleri tuttuğunu veya eğitimin ne kadar bellek gerektirdiğini sormadan bu tensörleri arka planda çerçevenin yönetmesine izin verebildik. Küçük ölçekte bu ayrıntılar nadiren sorun çıkarır. Büyük ölçekte ise her mühendislik kararına yön verir. :numref:`sec_model_construction` içindeki Llama 3 modeli gibi 8 milyar parametreli bir modeli düşünün. Ağırlıklarını 32 bit kayan nokta biçiminde saklamak 32 GB tutar, ancak onu *eğitmek* daha tek bir örneği bile işlemeden dört katı (128 GB) bellek gerektirir: her parametrenin eşleşen bir gradyana ihtiyacı vardır ve Adam optimize edicisi (:numref:`sec_adam`) gradyanların ve gradyan karelerinin hareketli ortalamaları için aynı boyutta iki ek tensör tutar. Bu miktar şimdiden 80 GB'lık bir GPU'nun belleğini aşar.

<!--en:dbc26eb2-->
Bu tür bütçeleri doğru hesaplamak, bir modelin barındırdığı her tensörü ve her birinin oynadığı rolü bilmeyi gerektirir. Günlük iş akışları da bire bir aynı envantere dayanır: kontrol noktaları ileri geçişin bağlı olduğu her kalıcı tensörü yakalamalı, GPU aktarımları bunların tümünü birlikte taşımalı ve ince ayar hangi tensörleri optimize edicinin güncelleyebileceğini net biçimde belirtmelidir.

<!--en:34b9b7d8-->
Çerçeveler bu işlemlerin tamamını *kayıt* (:numref:`sec_model_construction`) yoluyla birleştirir: her katman tensörlerini yapılandırılmış adlar altında modül ağacına kaydeder; böylece optimize ediciler, kontrol noktası kaydediciler ve aygıt aktarım yordamları bu tek ağacı dolaşabilir. Bu bölüm bu durum ağacını üç kısımda inceler. İlk olarak eğitilebilir *parametreleri* eğitilemeyen *tamponlardan* ayırıyoruz. İkinci olarak eğitim belleğini parametre başına bayt cinsinden hesaplıyor ve depolama ayırmadan parametrelerin nasıl sayılacağını gösteriyoruz. Üçüncü olarak dil modelleme ve aktarımlı öğrenme boyunca kullanılan iki yaygın parametre örüntüsünü, ağırlık bağlamayı ve parametre dondurmayı ele alıyoruz.

<!--en:330a3214-->
## Durum Ağacı

<!--en:311b5f0f-->
### Yolla Erişim

<!--en:02979e9b-->
Süregelen örneğimiz derli toplu bir artık MLP modelidir: 20 özniteliği 64 gizli birime izdüşüren bir girdi katmanı, 64 genişliğinde iki artık blok ve 10 birimli bir çıktı katmanı. Not defterinin kendi başına çalışabilmesi için :numref:`sec_model_construction` içindeki `ResidualBlock` sınıfını burada yeniden tanımlıyoruz: her blok iki katmanlı bir *gövdenin* çıktısını doğrudan girdisine ekler.

<!--en:3564ac78-->
Parametreler modül ağacının yapraklarında oturur. Herhangi bir yaprağa giden noktalı yol (:numref:`fig_blocks`), Python'da ona nasıl dizinlediğimizi yansıtır; bu da hata ayıklama sırasında tek bir katmanı incelerken kullanışlıdır. Ancak optimize ediciler ve kontrol noktası yazıcıları *her* yaprağa aynı anda ihtiyaç duyar; bu nedenle her çerçeve tüm parametreleri yollarıyla birlikte üreten bir tam ağaç dolaşımı sunar.

<!--en:bf2c2cc9-->
Gluon'da bu, yolla anahtarlanmış bir sözlük olan `collect_params()` çağrısıdır. Her değer, `.data()` dizisini geri yayılım yazana kadar sıfır tutan `.grad()` gradyanıyla bir araya getiren bir `Parameter` nesnesidir.

<!--en:97108842-->
PyTorch'ta bu `named_parameters()` çağrısıdır. Her parametre kendisini modül sistemine eğitilebilir olarak kaydeden bir `nn.Parameter` tensörüdür ve `.grad` gradyanı geri yayılım doldurana kadar `None` kalır.

<!--en:e34e1123-->
Keras'ta bu, her biri kendi yolunu taşıyan bir değişken listesi olan `net.weights` özniteliğidir. Değişkenler gradyanlarını saklamaz: bir `tf.GradientTape` bunları değişkenlere paralel ikinci bir liste olarak döndürür.

<!--en:9bc10387-->
NNX'te bu, düz görünümü her diziyi kendi yoluyla birlikte üreten `nnx.state(net, nnx.Param)` çağrısıdır. Parametreler gradyanlarını saklamaz: `nnx.grad` bunları aynı yollara sahip ikinci bir durum ağacı olarak döndürür.

<!--en:86982b1a-->
Bu artık MLP toplamda 12 parametre tensörü içerir. Aşağıda ilk artık bloğa ait dört tensörle birlikte toplam sayıyı inceliyoruz:

<!--en:43c38c68-->
`1.body.0.weight` gibi bir ad, `net` modülünün `1` numaralı alt modülünden (ilk artık blok) `body` ve onun ilk katmanı `0` üzerinden `weight` yaprağına giden yolu izler (`net[1].body[0].weight`). Gluon'da `grad_req == 'write'` eğitilebilir parametreleri işaretler; PyTorch'ta ise modelde hiç tampon olmadığında `state_dict()` anahtarları `named_parameters()` ile eşleşir:

<!--en:cfd24575-->
`sequential_2/residual_block/sequential/dense_1/kernel` gibi bir yol katman adlarını `kernel` yaprağına kadar izler (`net.layers[1].body.layers[0].kernel`). Varsayılan katman adları bir oluşturma sayacı içerdiğinden, yolların betikler arasında eşleşmesi gerektiğinde açık `name=` argümanları verin. Hiç tampon bulunmadığında `net.weights` ile `net.trainable_weights` birbirine eşittir:

<!--en:5b687299-->
`('layers', 1, 'body', 'layers', 0, 'kernel')` gibi bir yol demeti `net.layers[1].body.layers[0].kernel` ifadesini yansıtır. Yalnızca eğitilebilir parametreler bulunduğunda `nnx.state(net)` ile `nnx.state(net, nnx.Param)` eşleşir:

<!--en:1e3501e8-->
Her çerçeve aracı aynı durum ağacını bu yollar altında dolaşır. Yukarıdaki eşitlik yalnızca artık MLP modelimizdeki her tensörün eğitilebilir olması nedeniyle geçerlidir; bu durum tüm katmanlar için doğru değildir.

<!--en:3cef9221-->
### Parametreler ve Tamponlar

<!--en:d6a5287e-->
Bir modelin, eğitim kümesinden bir kez hesaplanan öznitelik bazlı ortalama ve standart sapmayı kullanarak girdilerini standartlaştırdığını varsayalım. Bu istatistiklerin kontrol noktalarının içine kaydedilmesi (onlar olmadan çıkarım zamanındaki tahminler yanlış olur) ve ağırlıklarla birlikte GPU'ya taşınması gerekir; ancak bunlar öğrenilen ağırlıklar değil veri istatistikleri olduğundan optimize edici onları gradyan inişiyle *asla* güncellememelidir. Bunları düz Python öznitelikleri olarak saklamak işe yaramaz, çünkü modül dolaşımları düz öznitelikleri yok sayar (:numref:`sec_model_construction`). Yığın normalleştirme (:numref:`sec_batch_norm`, :cite:`Ioffe.Szegedy.2015`) bire bir aynı durum kategorisine dayanır: eğitim ileri geçişleri sırasında güncellenen ve çıkarım sırasında uygulanan hareketli ortalamalar ile varyanslar.

<!--en:506c29b7-->
Bu tür kalıcı, eğitilemeyen tensörlere yaygın olarak *tampon* adı verilir ve her çerçeve optimize ediciler onları atlarken kontrol noktaları ile aygıt taşımalarının onları kapsaması için bunları kaydetmemize olanak tanır. Bu da bir katman içindeki her tensör için basit bir üçlü kural ortaya koyar: optimize edicinin güncellemesi gerekiyorsa *parametre* olarak kaydedin, gradyan olmadan kontrol noktaları ve aygıt aktarımları ihtiyaç duyuyorsa *tampon* olarak kaydedin ve yalnızca tek bir ileri/geri geçiş boyunca yaşıyorsa (:numref:`sec_backprop` içinde geri yayılımın önbelleğe aldığı ara aktivasyonlar gibi) sıradan bir yerel değişken olarak tutun. Katman genişlikleri gibi mimari sabitler düz Python öznitelikleri olarak kalır. :numref:`tab_bg_tensor_kinds` ileride başvurmak üzere bu kuralları bir araya getirir.

<!--en:b2e86ac2-->
:Bir katmandaki dört değer türü ve optimize edicinin, kontrol noktasının ve aygıt taşımasının her biriyle ne yaptığı.

<!--en:60ea31b7-->
| Tür | Örnek | Optimize edici günceller | Kontrol noktasına kaydedilir | Modelle taşınır |

<!--en:4fbfdd09-->
| parametre | ağırlıklar, ek girdiler | evet | evet | evet |

<!--en:0459e847-->
| tampon | girdi istatistikleri, BatchNorm hareketli ortalamaları | hayır | evet | evet |

<!--en:47a5e7b8-->
| düz öznitelik | katman genişlikleri | hayır | hayır | hayır |

<!--en:cc581807-->
| yerel değişken | ara aktivasyonlar | hayır | hayır | hayır |

<!--en:c8a72812-->
Bunu örneklemek için doğrusal bir katman uygulamadan önce girdilerini önceden hesaplanmış öznitelik başına ortalama ve standart sapmayla normalleştiren bir `Standardizer` modülü kuruyoruz.

<!--en:406e90ea-->
`gluon.Constant`, `grad_req='null'` ile bir `Parameter` kaydeder.

<!--en:e22e9762-->
`self.register_buffer(name, tensor)` eğitilemeyen bir tampon kaydeder.

<!--en:0341451a-->
`self.add_weight(..., trainable=False)` eğitilemeyen bir değişken kaydeder.

<!--en:e716533b-->
`nnx.Variable` sınıfından alt sınıf türetmek (burada `class Buffer(nnx.Variable)`), tamponları `nnx.Param` türünden ayırır.

<!--en:a1f62349-->
Eğitilebilir ve eğitilemeyen durumu incelemek, kontrol noktalarının dört tensörün tamamını görürken optimize edicilerin yalnızca doğrusal katmanın ağırlığını ve ek girdisini gördüğünü doğrular:

<!--en:6a84e3c8-->
Kayıt mekanizması yalnızca kontrol noktası almayı ve optimizasyonu yönetmekle kalmaz: veri tipi dönüşümü (:numref:`sec_numerics`) ve GPU aktarımları (:numref:`sec_use_gpu`) gibi tüm modeli kapsayan işlemler de bire bir aynı durum ağacını dolaşarak kayıtsız düz öznitelikleri geride bırakırken parametreleri ve tamponları birlikte taşır.

<!--en:bb77a0cb-->
## Eğitim Belleği

<!--en:bfae2228-->
### Parametre Başına Bayt

<!--en:d092542b-->
Artık MLP modelimizi eğitmek ne kadar bellek gerektirir? Yalnızca model ve optimize edici durumuna odaklandığımızda bellek parametre başına üç bileşenle ölçeklenir: parametrenin kendisi, gradyanı ve parametre başına optimize edici durumu. Düz mini yığın SGD hiçbir durum tutmaz; dolayısıyla 32 bit kayan nokta biçiminde (fp32, sayı başına 4 bayt) parametre başına 8 bayt tüketir. Adam parametre başına iki fp32 tensörü ekler: gradyanın ve gradyan karesinin üstel hareketli ortalamaları. Büyük ölçekli eğitim çalıştırmalarının neredeyse tamamı Adam veya yakın bir türevini kullandığından bu 16 baytlık değer pratik temel çizgidir:

<!--en:86093fbf-->
| Eğitim durumu                        | Hassasiyet | Parametre başına bayt |

<!--en:39040850-->
| Ağırlıklar                           | fp32       | 4                     |

<!--en:70fae526-->
| Gradyanlar                           | fp32       | 4                     |

<!--en:409651a0-->
| Adam gradyan ortalaması              | fp32       | 4                     |

<!--en:f1717012-->
| Adam gradyan karesi ortalaması       | fp32       | 4                     |

<!--en:21a418b7-->
| Toplam                               |            | 16                    |

<!--en:aaf2653c-->
Parametre başına bu 16 bayt kesin bir alt sınırdır. Geri yayılım için ileri geçiş sırasında saklanan ara *aktivasyonları* (yığın büyüklüğü ve dizi uzunluğuyla büyür), geçici çekirdek çalışma alanlarını ve ayırıcı parçalanmasını dışarıda bırakır; bunların tümünü :numref:`sec_use_gpu` içinde doğrudan bir GPU üzerinde ölçüyoruz. Artık MLP modelimiz için bu temel çizgi şu değere karşılık gelir:

<!--en:e83de5d8-->
Bu sayımı elle doğrulayabiliriz: girdi katmanı $20 \times 64 + 64 = 1344$ parametre, her artık blok $2 \times (64 \times 64 + 64) = 8320$ parametre ve çıktı katmanı $64 \times 10 + 10 = 650$ parametre katarak toplamda 18 634 parametre verir. Adam'ın optimize edici durumu tablodaki kuramsal bir satırdan ibaret değildir: modelin iki tam kopyasını ekleyerek tensör tensör ayrılan gerçek bellektir:

<!--en:496fc5b7-->
Gluon'un `Trainer` sınıfı bu durumu kendi içinde tutar ve onun üzerinde genel bir dolaşım sunmaz: her parametrenin ilk güncellemesinde güncelleyicisi ağırlıkla aynı şekilde iki sıfır dizisi oluşturur. Buna karşılık bu durumu serileştiren `save_states` metodunu sunar; dolayısıyla küçük bir paketleme ek yükü dışında dosya Adam'ın iki hareketli ortalamasını tutar: parametre başına 8 bayt, yani modelin iki ek kopyası.

<!--en:e77e1c59-->
`Adam`, ilk `step()` çağrısında her parametrenin iki momentini ayırır.

<!--en:94e00082-->
Keras'ın `Adam` sınıfı, ilk `apply_gradients` çağrısında her ağırlığın iki momentini ayırır.

<!--en:9772a5b2-->
`nnx.Optimizer`, henüz hiçbir güncelleme yapılmadan kurulum anında her iki momenti de ayırır.

<!--en:9d83423d-->
Küçük MLP modelimiz için bu temel çizgi ihmal edilebilir düzeyde 0.28 MiB'dir; önceki bölümlerde belleğin aklımıza bile gelmemesinin nedeni budur. Ancak bire bir aynı aritmetiği 8 milyar parametreli bir modele ölçeklediğinizde yığın büyüklüğünden bağımsız olarak anında 128 GB sınırına çarparsınız. 16 bit *karma hassasiyetli* eğitimin (:numref:`sec_numerics`) bu durağan tabanı yarıya indireceğini umabilirsiniz. Şaşırtıcı biçimde indirmez: karma hassasiyet, çok küçük güncellemeler yuvarlama altında yok olmasın diye ağırlıkların fp32 ana kopyalarını ve fp32 Adam momentlerini tutar :cite:`Micikevicius.Narang.Alben.ea.2018` ve ileri geçişin kullandığı 16 bitlik değerler bunlardan dönüştürülür.

<!--en:fcc3daab-->
### Bellek Ayırmadan Sayma

<!--en:1d1d7bd4-->
Yukarıdaki her parametre sayımı önceden ayrılmış tensörleri inceledi. 8B ölçekli bir model için bu sıralama terstir: 32 GB ağırlığın RAM'e sığıp sığmadığını kontrol etmek önce 32 GB ayırmayı gerektirmemelidir. Neyse ki parametre saymak yalnızca şekilleri ve veri tiplerini gerektirir; her ikisi de tamamen yapıcı argümanlarıyla belirlenir. Llama 3 8B modelinin 4096 boyutlu bir gizli durumu 128 256 sözcük dağarcığı *belirteci* üzerindeki logitlere eşleyen çıktı izdüşümünü düşünün. Ağırlık matrisi $4096 \times 128{,}256 = 525{,}336{,}576$ eleman içerir (fp32 içinde 2.1 GB). Aşağıda depolama alanı ayırmadan bu katmanı örnekliyor ve parametrelerini sayıyoruz.

<!--en:d8fe077c-->
`in_units` ile kurulan bir `Dense` katmanı parametre şekillerini hemen kaydeder, ancak `initialize()` çalışana kadar bellek ayırmaz:

<!--en:0a21df63-->
`with torch.device('meta'):` bloğu içinde bir modül kurmak, depolama ayırmadan şekil ve veri tipi taşıyan *meta* tensörler oluşturur:

<!--en:32b688e3-->
Kurulmamış bir `Dense` katmanı hiç değişken ayırmaz; `(inputs, units)` çekirdek şekli doğrudan girdi genişliğinden ve `head.units` değerinden çıkar:

<!--en:c7b5488b-->
`nnx.eval_shape` yapıcıyı soyut biçimde izleyerek sıfır ayrılmış diziyle yalnızca şekil ve veri tipi taşıyan `jax.ShapeDtypeStruct` yaprakları döndürür:

<!--en:fe93aee7-->
Bir kontrol noktası yüklemeden önce rastgele ilklemeyle zaman harcamadan bir meta aygıt modelini somutlaştırmak için `to_empty(device=...)` ve ardından `load_state_dict` çağrısını yapın:

<!--en:ee1b0f35-->
Bir 8B modelin her katmanı boyunca aynı soyut incelemeyi çalıştırmak, tek bir bayt tensör belleği ayırmadan tam 8 milyarlık parametre sayısını ve 128 GB eğitim tabanını verir.

<!--en:a842436e-->
## Paylaşılan ve Dondurulmuş Parametreler

<!--en:e7b27be3-->
### Bağlı Parametreler

<!--en:e080ed5f-->
Tek bir parametre tensörü bir ağ içinde birden fazla rol oynayabilir. Klasik örnek, bir modelin $V$ sözcük dağarcığından belirteçler okuyup bir sonraki belirteci tahmin ettiği dil modellemeden (:numref:`sec_language-model`) gelir. Modelin girdi *gömmesi* (embedding), $v^\textrm{th}$ satırı $v$ belirtecinin $d$ boyutlu gösterimi olan $|V| \times d$ boyutlu bir arama tablosudur; çıktı başlığı ise $d$ boyutlu bir gizli durumu tekrar $|V|$ belirteç logitine izdüşürür: bire bir aynı geometriye ve anlamsal karşılığa sahip bir başka $|V| \times d$ tablosu. Her iki katmanı tek bir paylaşılan ağırlık matrisine *bağlamak* $|V| \times d$ parametreyi ortadan kaldırır ve çoğu zaman genellemeyi iyileştirir :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`: girdi olarak birbirinin yerine geçebilen belirteçler doğal olarak çıktı olarak da benzer puanları hak eder ve ağırlık bağlama birleşik tek bir belirteç geometrisini dayatır. Bellek tasarrufu çarpıcı olabilir: GPT-2 small :cite:`Radford.Wu.Child.ea.2019` içinde bağlı $50257 \times 768$ tablosu, modelin 124 milyon parametresinin yaklaşık 38.6 milyonunu, yani tüm ağın neredeyse üçte birini oluşturur.

<!--en:28cd6960-->
![Tek ağırlık matrisi W, iki çağrı noktası: gömme katmanı belirteç kimliğiyle bir satır arar, çıktı başlığı logit üretmek için devriğiyle çarpar. Bağlama her ikisinin de aynı tensörü göstermesi demektir; böylece her iki kullanımdan gelen gradyanlar tek yerde toplanır.](../img/bg-weight-tying.svg)

<!--en:cb8eb939-->
:numref:`fig_bg_weight-tying` bu iki çağrı noktasını gösterir. İşleyişi 100 belirteçli sözcük dağarcığına ve $d = 16$ gizli genişliğine sahip küçültülmüş bir dil modeli olan `ToyLM` üzerinde doğruluyoruz.

<!--en:0e2a3b98-->
Gluon `Dense` ağırlıklarını `(outputs, inputs)` biçiminde sakladığı için `head` ve `emb` bire bir aynı $(|V|, d)$ şeklini paylaşır ve `share_parameters` bunları tek bir `Parameter` nesnesine eşadlı kılar:

<!--en:75eb7faf-->
`self.head.weight = self.emb.weight` ataması her iki katmanı aynı `nn.Parameter` tensörüne eşadlı kılar:

<!--en:40bf8159-->
Hafif bir `TiedHead` katmanı ikinci bir değişken oluşturmadan gizli durumları `tf.transpose(self.emb.embeddings)` ile çarpar:

<!--en:b702d691-->
`nnx.Embed.attend(h)`, `self.emb` gömme tablosunun devriğini doğrudan kullanarak gizli durumları izdüşürür:

<!--en:52edd459-->
Paylaşılan matris bir kez mi yoksa iki kez mi sayılır? Bağlı modeli bağlı olmayan karşılığıyla kıyaslıyoruz.

<!--en:48908716-->
`collect_params()` aynı `Parameter` nesnesini gösteren her iki adı da listeler; dolayısıyla (`Trainer` sınıfının içeride yaptığı gibi) `id(p)` ile tekilleştirmek tabloyu bir kez sayar:

<!--en:fdb45b9a-->
Bağlı model $1600 + 272 = 1872$ parametre (bir gömme tablosu artı gövde katmanı) içerirken, bağlı olmayan sürüm ikinci bir $100 \times 16$ tablosu ekleyerek toplamda 3472 parametreye ulaşır.

<!--en:e6c3ce55-->
Hem `collect_params()` hem de `state_dict()`, paylaşılan depolamayı gösteren her iki anahtarı (`emb.weight` ve `head.weight`) korur (aşağıda yazdırılan PyTorch `named_parameters()` çıktısı ise paylaşılan tensörü yalnızca bir kez listeler):

<!--en:be63bf18-->
Bir tensör iki kez kullanıldığında geri yayılım sırasında ne olur? Çok değişkenli zincir kuralı gereği her çağrı noktası kendi gradyan terimini katar ve her iki katkı paylaşılan tensörün gradyanında toplanır. Bağlı olmayan modelin, bağlı $\mathbf{W}$ matrisiyle aynı değerlere ilklenen iki tablosunu $\mathbf{W}_\textrm{emb}$ ve $\mathbf{W}_\textrm{head}$ ile gösterirsek iki model bire bir aynı fonksiyonu hesaplar ve şu bağıntıyı sağlar:

<!--en:e69cbd33-->
Bağlı ağırlıkları bağlı olmayan modele kopyalayıp aynı yığın üzerindeki gradyanları karşılaştırarak bu özdeşliği sayısal olarak doğruluyoruz:

<!--en:47020512-->
### Dondurulmuş Parametreler

<!--en:98d5332c-->
Önceden eğitilmiş bir ağa yeni bir görev üzerinde ince ayar yaparken (:numref:`sec_fine_tuning`) yaygın bir strateji, önceden eğitilmiş omurgayı sabit tutup yalnızca yeni bir çıktı başlığını eğiterek hem veri gereksinimini hem de optimize edici belleğini büyük ölçüde azaltmaktır. Parametreleri gradyan güncellemelerine karşı kilitlemeye *dondurma* denir. Aşağıda yeni bir artık MLP'nin çıktı başlığı dışındaki tüm katmanlarını dondurarak 18 634 parametresinin yalnızca 650 tanesini eğitilebilir bırakıyoruz.

<!--en:e6889522-->
`finetune[:-1].setattr('grad_req', 'null')` omurga alt ağacı boyunca gradyan hesaplamasını devre dışı bırakır:

<!--en:9c44c289-->
Omurga parametrelerinde `p.requires_grad = False` ayarını yapmak bunları gradyan birikiminden dışlar:

<!--en:75c4e510-->
`layer.trainable = False` ayarını yapmak katmanın değişkenlerini `trainable_weights` listesinden `non_trainable_weights` listesine taşır:

<!--en:6c733ce8-->
NNX'te bir `trainable` süzgeci çıktı başlığını (`layers[3]`) seçer ve hem `nnx.grad` hem de `nnx.Optimizer(..., wrt=trainable)` çağrılarına geçirilir:

<!--en:bcc5d4e7-->
Tek bir Adam adımı atmak artık önceki tüm katmanlara dokunmadan yalnızca çıktı başlığını güncellemelidir. Adımdan önce ve sonra her parametreyi kontrol ediyoruz.

<!--en:155034f3-->
Yalnızca çıktı başlığının ağırlığı ve ek girdisi değişti ve optimize edici yalnızca bu 650 eğitilebilir parametre için Adam momentleri ayırdı. Dondurma, ikisi de hata üretmeyen iki ince tuzakla birlikte gelir. Birincisi, bir parametreyi dondurmak önceden ayrılmış optimize edici durumunu *geri kazanmaz*. Bir Adam optimize edicisi tüm parametreler üzerinde kurulmuş ve zaten adım atmışsa, daha sonra dondurulan katmanlar için bile parametre başına 8 baytlık hareketli momentleri tutmayı sürdürür: 18 634 parametre için zararsızdır, ancak 8 milyar parametre ölçeğinde maliyetlidir (alıştırmalarda incelenir).

<!--en:91a3b37f-->
İkinci tuzağı gözden kaçırmak daha da kolaydır: dondurma gradyanları engeller, ancak bazı katman durumları gradyan *olmadan* değişir. Özellikle yığın normalleştirme (:numref:`sec_batch_norm`), katman eğitim kipinde çalıştığı sürece optimize ediciyi tamamen atlayarak *ileri geçiş* sırasında hareketli ortalama ve varyansını günceller. Bu nedenle bir BatchNorm katmanının eğitilebilir ağırlıklarını dondurmanın hareketli istatistiklerini de kilitleyip kilitlemediği çerçeveye bağlıdır. Aşağıda hiç optimize edici adımı atmadan, eğitim kipindeki dondurulmuş bir BatchNorm katmanından kaydırılmış bir yığın geçiriyor ve hareketli ortalamasının kayıp kaymadığını kontrol ediyoruz.

<!--en:a5d3cf4b-->
Hareketli ortalama değişti. Parametre gradyanlarını dondurmak (`grad_req='null'`), katmanı değerlendirme kipine geçirmekten (`use_global_stats=True`) ayrıdır. İnce ayar sırasında bir BatchNorm katmanını kilitlemek her ikisinin de ayarlanmasını gerektirir.

<!--en:3635bd34-->
Hareketli ortalama değişti. Parametre gradyanlarını dondurmak (`requires_grad=False`), katmanı değerlendirme kipine geçirmekten (`bn.eval()`) ayrıdır. İnce ayar sırasında bir BatchNorm katmanını kilitlemek her ikisinin de ayarlanmasını gerektirir.

<!--en:e9f18f51-->
Hareketli ortalama değişti. Parametre gradyanlarını dondurmak (bir `nnx.Param` süzgeci), katmanı değerlendirme kipine geçirmekten (`use_running_average=True`) ayrıdır. İnce ayar sırasında bir BatchNorm katmanını kilitlemek her ikisinin de ayarlanmasını gerektirir.

<!--en:b8eb9763-->
Keras, `BatchNormalization` katmanını `bn.trainable = False` ayarının hareketli istatistikler üzerinde çıkarım kipini de zorladığı özel bir durum olarak ele alır; ancak durum tutan diğer katmanlarda (seyreltme gibi) `trainable` ile `training=False` birbirinden bağımsız anahtarlar olarak kalır.

<!--en:45cd7ff3-->
Bu bölümde incelediğimiz her parametre (bağlı, dondurulmuş veya ortalanmış) çerçevenin sağladığı başlangıç değerlerinden yola çıktı. Bir sonraki bölümde bu başlangıç değerlerinin nasıl seçildiğini ve tüm modül ağacı boyunca ilklemenin nasıl denetleneceğini inceliyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:3f7df26c-->
Bir modelin kalıcı durumu adlandırılmış tensörlerden oluşan bir ağaç kurar ve her tensörü hangi çerçeve işlemlerinin göreceğini kayıt mekanizması belirler: optimize ediciler *parametreleri* güncellerken kontrol noktaları ve aygıt aktarımları *tamponları* (hareketli istatistikler gibi gradyansız kalıcı tensörler) da kapsar; kayıtsız öznitelikler ise sessizce atlanır. fp32 içinde Adam ile eğitim, aktivasyonlar hesaba katılmadan önce parametre başına 16 baytlık bir taban gerektirir (ağırlıklar, gradyanlar ve iki Adam momenti; 8B model için 128 GB) ve soyut şekil incelemesi bellek ayırmadan bu bütçeleri hesaplamamıza olanak tanır. Ağırlık bağlama tek bir tensörü birden fazla rolde eşadlı kılar; böylece tensör bir kez sayılır ve tüm çağrı noktalarından gelen gradyanların toplamını alır. Dondurma ise gradyan güncellemelerini durdurur ancak mevcut optimize edici durumunu serbest bırakmaz ve BatchNorm hareketli istatistiklerine yapılan ileri geçiş güncellemelerini tek başına durdurması gerekmez.

<!--en:2294243a-->
## Alıştırmalar

<!--en:9935faae-->
1. [code] **Hareketli istatistikler.** Bu soru :numref:`sec_batch_norm` içindeki yığın normalleştirme katmanı hakkında yalnızca tek bir bilgiye, aşağıdaki güncellemeye ihtiyaç duyar. Eğitim kipinde katman, $\hat{\boldsymbol{\mu}}_\mathcal{B}$ mini yığın ortalaması ve varyansıyla normalleştirme yapar ve her eğitim adımı $\bar{\boldsymbol{\mu}}$ hareketli ortalamasını şu bağıntıyla günceller:

   $$\bar{\boldsymbol{\mu}} \leftarrow \rho\, \bar{\boldsymbol{\mu}} + (1 - \rho)\, \hat{\boldsymbol{\mu}}_\mathcal{B}.$$

    1. Yeni bir katman $\bar{\boldsymbol{\mu}} = \mathbf{0}$ değerinden başlar. Katman eğitim kipinde her birinin her öznitelikte mini yığın ortalaması 3 olan $k$ yığın işledikten sonraki $\bar{\boldsymbol{\mu}}$ değerini öngörün. Hiç optimize edici adımı atmadan 4 öznitelik üzerindeki yeni bir katmanda $k = 1, 5, 20$ için bu öngörüyü kontrol edin ve katmanın varsayılan olarak kullandığı $\rho$ değerini okuyun.
    1. $\bar{\boldsymbol{\mu}}$ tensörünü eğitilebilir bir parametre olarak kaydettiğinizi ve yukarıdaki güncellemeyi kaldırdığınızı varsayalım. Eğitim kaybı $\bar{\boldsymbol{\mu}}$ parametresine hangi gradyanı gönderir? Bu durumda eğitim kaybı ve değerlendirme doğruluğu değiştirilmemiş bir modelinkilerle karşılaştırıldığında nasıl olur?
    1. Her mini yığın üzerinde $\eta$ öğrenme oranlı gradyan adımı kaldırılan güncellemeyi yeniden üreten, yalnızca $\bar{\boldsymbol{\mu}}$ cinsinden bir kayıp fonksiyonu bulun ve $\rho$ ile eşleşen $\eta$ değerini belirtin.

<!--en:525b1351-->
2. [code] **Bellek ayak izi.** `net` içindeki her üst düzey blok için durum elemanı sayısını ve tüm parametrelerin eğitildiği fp32 Adam eğitimi altındaki bayt miktarını raporlayan bir yardımcı fonksiyon yazın.
    1. Hangi blok baskındır? Çıktı katmanı hangi çıktı genişliğinde bir artık bloğu geride bırakır?
    1. İki artık bloğun arasına 64 gizli öznitelik üzerinde bir yığın normalleştirme katmanı ekleyin. Yardımcı fonksiyonu katmanın hareketli istatistiklerinin maliyetini doğru hesaplayacak biçimde genişletin ve her bloğun eleman başına bayt değerini raporlayın. Hangi bloklarda toplam bayt payı toplam eleman payından daha büyüktür, hangilerinde daha küçüktür? Her iki yönü de açıklayın.

<!--en:31348f9f-->
3. [code] **Bağlama ve dondurma.** Bu bölümdeki bağlı `ToyLM` modelini ele alın.
    1. `lm.emb.weight.grad_req = 'null'` ayarını yapın. Başlığa ne oldu ve geriye kaç eğitilebilir parametre kaldı? Bu durum bağlama ile dondurma arasındaki etkileşim hakkında ne gösterir?
    1. `lm` değerlerinden başlayarak gömmesi sabit kalırken başlığı uyum sağlayan bir model kurun ve tek bir optimize edici adımından sonra her iki özelliği de doğrulayın. Tamamen eğitilebilir bir `lm` ile karşılaştırıldığında kaç parametre saklar ve kaç parametre eğitir?

<!--en:17323102-->
3. [code] **Bağlama ve dondurma.** Bu bölümdeki bağlı `ToyLM` modelini ele alın.
    1. `lm.emb.weight` parametresini dondurun ama `lm.head` katmanına dokunmayın. Geriye kaç eğitilebilir parametre kalır ve bu durum bağlama ile dondurma arasındaki etkileşim hakkında ne gösterir?
    1. `lm` değerlerinden başlayarak gömmesi sabit kalırken başlığı uyum sağlayan bir model kurun ve tek bir optimize edici adımından sonra her iki özelliği de doğrulayın. Tamamen eğitilebilir bir `lm` ile karşılaştırıldığında kaç parametre saklar ve kaç parametre eğitir?

<!--en:8a32b50c-->
3. [code] **Bağlama ve dondurma.** Bu bölümdeki bağlı `ToyLM` modelini ele alın.
    1. `lm.emb.trainable = False` ayarını yapın ama `lm.head` katmanına dokunmayın. Geriye kaç eğitilebilir parametre kalır ve başlık hâlâ uyum sağlayabilir mi? Bu durum bağlama ile dondurma arasındaki etkileşim hakkında ne gösterir?
    1. `lm` değerlerinden başlayarak gömmesi sabit kalırken başlığı uyum sağlayan bir model kurun ve tek bir optimize edici adımından sonra her iki özelliği de doğrulayın. Tamamen eğitilebilir bir `lm` ile karşılaştırıldığında kaç parametre saklar ve kaç parametre eğitir?

<!--en:e0ec51bf-->
3. [code] **Bağlama ve dondurma.** Bu bölümdeki bağlı `ToyLM` modelini ele alın.
    1. Örneğin `nnx.All(nnx.Param, nnx.Not(nnx.PathContains('emb')))` ile gömme tablosunu eğitilebilir süzgecin dışında bırakın ve bu süzgeci `nnx.grad` ile `nnx.Optimizer` çağrılarına verin. Kaç parametre eğitilir ve başlık hâlâ uyum sağlayabilir mi? Bu durum bağlama ile dondurma arasındaki etkileşim hakkında ne gösterir?
    1. `lm` değerlerinden başlayarak gömmesi sabit kalırken başlığı uyum sağlayan bir model kurun ve tek bir güncellemeden sonra her iki özelliği de doğrulayın. Tamamen eğitilebilir bir `lm` ile karşılaştırıldığında kaç parametre saklar ve kaç parametre eğitir?

<!--en:10da8964-->
4. **İnce ayar belleği.** Bir dil modelinin 8 milyar parametresi vardır. Çıktı katmanı, gömmeye bağlı olmayan $4096 \times 128{,}256$ boyutlu bir matristir. Tüm durum fp32 biçimindedir ve optimize edici Adam'dır.
    1. Her parametre eğitildiğinde ağırlıklar, gradyanlar ve Adam'ın hareketli ortalamaları kaç bayt yer kaplar? Yalnızca bu durum kaç adet 80 GB GPU doldurur?
    1. Çıktı katmanı dışındaki her şeyi dondurun ve optimize ediciyi yalnızca çıktı katmanı üzerinde kurun. Kalıcı durum şimdi kaç bayt yer kaplar ve tek bir 80 GB GPU'ya sığar mı?
    1. Bunun yerine tüm parametreler üzerinde kurulan bir optimize edicinin dondurma öncesinde bir adım attığını ve sonrasında korunduğunu varsayalım. Kaç bayt ayrılmış olarak kalır ve durum hâlâ sığar mı?

<!--en:933ea121-->
[Tartışmalar](https://d2l.discourse.group/t/36753)

<!--en:05d8b31f-->
Parametreler, Durum ve Bellek<br>**durum ağacı · eğitilebilir parametreler ve tamponlar · 16 B/param Adam tabanı · ağırlık bağlama · dondurma**

<!--en:eed1a964-->
::: {.slide title="8B Bir Model Yığın Büyüklüğü 1 Öncesinde Neden 128 GB İster?"}

<!--en:bb0d7688-->
[Sistem Bellek Bütçesi]{.kicker}

<!--en:131071cd-->
- **Dört tam hassasiyetli kopya ($16\text{ B/param}$):** `fp32` Adam; $\mathbf{w}$ ağırlıklarını ($4\text{ B}$), $\mathbf{g}$ gradyanlarını ($4\text{ B}$), $\mathbf{m}$ birinci momentini ($4\text{ B}$) ve $\mathbf{v}$ ikinci momentini ($4\text{ B}$) saklar.

<!--en:9050b697-->
- **8B parametreli durağan taban:** $8 \times 10^9 \times 16\text{ B} = 128\text{ GB}$, daha tek bir girdi yığını yüklemeden `80 GB` bir GPU'yu aşar.

<!--en:1412900b-->
- **Durum ağacı okuryazarlığı neden önemlidir:** Bellek bütçelemek, kontrol noktası kaydetmek ve katman dondurmak durum ağacındaki her tensörü izlemeyi gerektirir.

<!--en:878e63b4-->
::: {.slide title="Süregelen Örnek: İki Bloklu Artık MLP"}

<!--en:3332c652-->
[Durum Ağacını Kurma]{.kicker}

<!--en:fc97bf03-->
- Durum dolaşımını 6 doğrusal katman ve 12 parametre tensörü içeren derli toplu bir artık MLP ($20 \to 64 \to \text{ two } 64\text{-wide residual blocks } \to 10$) üzerinde inceliyoruz:

<!--en:6b8d577e-->
::: {.slide title="Durum Ağacındaki Yollarıyla Parametrelere Erişme" except="tensorflow"}

<!--en:6a04f6f8-->
[Ağaç Dolaşımı]{.kicker}

<!--en:a0b8cca7-->
- Tam ağaç yineleyicisi her yaprağı ağaçtaki yoluyla birlikte üretir:

<!--en:4b5543d5-->
::: {.slide title="Durum Ağacındaki Yollarıyla Parametrelere Erişme" only="tensorflow"}

<!--en:6a04f6f8-2-->
[Ağaç Dolaşımı]{.kicker}

<!--en:a0b8cca7-2-->
- Tam ağaç yineleyicisi her yaprağı ağaçtaki yoluyla birlikte üretir:

<!--en:0fe480ac-->
::: {.slide title="Katmandaki Tensörlerin Üçlü Sınıflandırması"}

<!--en:a7113e9f-->
[Parametreler ve Tamponlar]{.kicker}

<!--en:5f95cc59-->
- **Parametreler:** Optimize edici günceller, kontrol noktalarına kaydedilir ve GPU'lara taşınır ($\mathbf{W}, \mathbf{b}, \mathbf{g}$).

<!--en:352f0bd8-->
- **Kayıtlı tamponlar:** Optimize edici atlar, ancak kontrol noktalarına kaydedilir ve modelle birlikte taşınır/dönüştürülür (öznitelik $\boldsymbol{\mu}, \boldsymbol{\sigma}$ değerleri, BatchNorm hareketli istatistikleri).

<!--en:6fcd6476-->
- **Düz öznitelikler:** Kontrol noktaları ve aygıt taşımaları için görünmezdir; kalıcı tensörleri asla düz Python öznitelikleri olarak saklamayın.

<!--en:58e03158-->
::: {.slide title="Standardizer İçinde Eğitilemeyen Tamponları Kaydetme"}

<!--en:02fa69c4-->
[Kodda Tamponlar]{.kicker}

<!--en:b898cd1a-->
- Bir `Standardizer` katmanı, eğitim kümesi istatistikleri olan $\boldsymbol{\mu}$ ve $\boldsymbol{\sigma}$ tensörlerini eğitilemeyen tamponlar olarak kaydeder.

<!--en:01fa7488-->
::: {.slide title="İki Tamponlu Standardizer Katmanı"}

<!--en:02fa69c4-2-->
[Kodda Tamponlar]{.kicker}

<!--en:75c2624b-->
::: {.slide title="Kontrol Noktaları Tamponları İçerir; Optimize Ediciler Atlar"}

<!--en:45954bfc-->
[Durum Ağacını Süzme]{.kicker}

<!--en:b6a4ccbc-->
- Tam durum ağacını eğitilebilir parametrelerle karşılaştırmak, optimize edici yalnızca `weight` ve `bias` tensörlerini güncellerken `mean` ve `std` tamponlarının diske ve GPU'ya taşındığını doğrular:

<!--en:accf2b96-->
::: {.slide title="Artık MLP İçinde Parametre ve Bayt Hesabı"}

<!--en:692a63b4-->
[Bellek Aritmetiği]{.kicker}

<!--en:ee8c291c-->
Artık MLP modelimizin parametre sayısını analitik olarak doğrulayabilir ve parametre başına 16 baytlık `fp32` Adam kuralı altında bayta dönüştürebiliriz:

<!--en:07c7fb3a-->
| Katman grubu | Parametre formülü ($W + b$) | Parametre sayısı | `fp32` Adam durumu ($16\text{ B/param}$) |

<!--en:50543dff-->
| **Girdi katmanı (`0`)** | $20 \times 64 + 64$ | $1{,}344$ | $21{,}504\text{ B}$ |

<!--en:3411905a-->
| **Artık bloklar (`1`, `2`)** | $2 \times [2 \times (64 \times 64 + 64)]$ | $16{,}640$ | $266{,}240\text{ B}$ |

<!--en:efe3eef9-->
| **Çıktı başlığı (`3`)** | $64 \times 10 + 10$ | $650$ | $10{,}400\text{ B}$ |

<!--en:b3fdb72e-->
| **Toplam ağ** | **12 parametre tensörü** | **$18{,}634$** | **$298{,}144\text{ B}$ ($0.28\text{ MiB}$)** |

<!--en:4415c3c7-->
::: {.slide title="Adam Optimize Edicisinin İki Tam Model Kopyası Ayırdığını Doğrulama" except="jax"}

<!--en:fb200a8b-->
[Optimize Edici Durumu Ayırma]{.kicker}

<!--en:b95f62bf-->
- Adam her parametre için hareketli birinci ve ikinci momentleri ($\mathbf{m}$ ve $\mathbf{v}$) tutarak $2 \times 18{,}634 = 37{,}268$ kayan nokta sayısı ($8\text{ B/param}$) ekler:

<!--en:815a4e91-->
::: {.slide title="Adam Optimize Edicisinin İki Tam Model Kopyası Ayırdığını Doğrulama" only="jax"}

<!--en:fb200a8b-2-->
[Optimize Edici Durumu Ayırma]{.kicker}

<!--en:b95f62bf-2-->
- Adam her parametre için hareketli birinci ve ikinci momentleri ($\mathbf{m}$ ve $\mathbf{v}$) tutarak $2 \times 18{,}634 = 37{,}268$ kayan nokta sayısı ($8\text{ B/param}$) ekler:

<!--en:72fd9a33-->
::: {.slide title="RAM Ayırmadan Soyut Biçimde Parametre Sayma"}

<!--en:73057fa5-->
[Meta Aygıtlar ve Şekil İzleme]{.kicker}

<!--en:b2739b17-->
- Çerçeveler yalnızca şekil ve veri tiplerini kullanarak yapıcıları soyut biçimde izler; Llama 3 8B modelinin $525.3\text{M}$ parametreli (`2.1 GB`) çıktı başlığını **sıfır bayt** ayırarak denetler:

<!--en:c08dfb44-->
::: {.slide title="Meta Aygıt Modelini Hedef Donanımda Somutlaştırma" only="pytorch"}

<!--en:b570816f-->
[İsrafsız Kontrol Noktası Yükleme]{.kicker}

<!--en:3c50e318-->
- `torch.device('meta')` üzerinde kurulum yapıp `load_state_dict` öncesinde `to_empty(device=...)` çağırmak gereksiz CPU rastgele ilklemesini atlar:

<!--en:d92628dd-->
::: {.slide title="Ağırlık Bağlama: Birden Fazla Rolde Tek Parametre Tensörü"}

<!--en:9b492fef-->
[Paylaşılan Parametreler]{.kicker}

<!--en:46d7d2f9-->
Dil modelleri girdi belirteç kimliklerini $|V| \times d$ boyutlu bir gömme tablosuyla $d$ boyutlu vektörlere eşler ve son $d$ boyutlu vektörleri $|V| \times d$ boyutlu bir çıktı başlığıyla tekrar $|V|$ belirteç logitine izdüşürür:

<!--en:905abeda-->
- **Paylaşılan anlamsal geometri:** Her iki katmanı **bire bir aynı** $|V| \times d$ tensörüne bağlamak birleşik bir belirteç gösterimini dayatır ve $|V| \times d$ parametreyi ortadan kaldırır.

<!--en:aa609e04-->
- **Büyük bellek tasarrufu:** GPT-2 small ($|V|=50{,}257, d=768$) içinde bağlı tablo $124\text{M}$ parametrenin $38.6\text{M}$ kadarını (tüm ağın $31\%$ payını) oluşturur.

<!--en:63509aeb-->
::: {.slide title="Küçültülmüş Bir Dil Modelinde Ağırlık Bağlamayı Gerçekleştirme"}

<!--en:bd586db3-->
[Kodda Bağlama]{.kicker}

<!--en:b4f21f95-->
- `ToyLM` ($|V| = 100, d = 16$) içinde çıktı izdüşümü girdi gömme tablosunun bir eşadıdır; dolayısıyla tablo bir kez saklanır:

<!--en:8c5021cd-->
::: {.slide title="Bağlı Tensörler Tekilleştirilir ve Bir Kez Sayılır"}

<!--en:9616e62c-->
[Parametre Tekilleştirme]{.kicker}

<!--en:7645d4f3-->
- Ağaç dolaşıcıları paylaşılan depolamayı tekilleştirir; böylece $100 \times 16 = 1{,}600$ gömme tablosu yalnızca bir kez sayılır (bağlı $1{,}872$, bağımsız $3{,}472$):

<!--en:888bb8e1-->
::: {.slide title="Tüm Çağrı Noktalarından Gelen Gradyanlar Bağlı Tensörde Toplanır"}

<!--en:27498137-->
[Çok Değişkenli Zincir Kuralı]{.kicker}

<!--en:0d6bafee-->
::: {.slide title="Aktarımlı Öğrenme İçin Parametre Dondurma"}

<!--en:17c30c21-->
[Seçici Optimizasyon]{.kicker}

<!--en:b0151c57-->
Önceden eğitilmiş bir omurgaya küçük bir veri kümesi üzerinde ince ayar yaparken omurga ağırlıklarını **dondurur** ve yalnızca çıktı başlığını eğitiriz (artık MLP modelimizde $18{,}634$ parametrenin $650$ tanesi):

<!--en:7176889a-->
::: {.slide title="Dondurma Sonrasında Yalnızca Başlık Eğitilir" layout="tall-output"}

<!--en:17c30c21-2-->
[Seçici Optimizasyon]{.kicker}

<!--en:5e42eb37-->
::: {.slide title="Parametre Dondurmanın İki Sessiz Tuzağı"}

<!--en:b6d8e59a-->
[Dondurmanın Sistem Tehlikeleri]{.kicker}

<!--en:40c60b82-->
- **Tuzak 1:** Optimize edici yalnızca dondurulmamış parametreleri kapsamadığı sürece Adam momentleri ($8\text{ B/param}$) bellekte kalır.

<!--en:0f1e1ab1-->
- **Tuzak 2:** Eğitim kipinde BatchNorm katmanları, değerlendirme kipine geçirilmediği sürece ileri geçiş sırasında hareketli ortalama/varyans tamponlarını güncellemeye devam edebilir.

<!--en:788c7409-->
::: {.slide title="Kavram Kontrolü: Bellek Bütçeleri ve Parametre Paylaşımı"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:a10993aa-->
8 milyar parametreli dil modeli üzerinde (`fp32`, Adam, çıktı başlığı $4096 \times 128{,}256 \approx 525\text{M}$ parametre) anlayışınızı sınayın:

<!--en:b616b0f0-->
1. $525\text{M}$ parametreli çıktı başlığı dışında tüm 8B omurgayı dondurduğunuzu ve Adam optimize edicisini yalnızca başlık üzerinde kurduğunuzu varsayalım. `fp32` içinde ne kadar kalıcı durum belleği gerekir ve tek bir `80 GB` GPU'ya sığar mı?

<!--en:11313ecb-->
2. Bunun yerine Adam optimize edicisini tüm 8B parametre üzerinde kursaydınız, 1 ısınma adımı çalıştırsaydınız ve optimize ediciyi yeniden oluşturmadan omurgayı *ondan sonra* dondursaydınız ne olurdu?

<!--en:60d141fa-->
3. İki katman bir $\mathbf{W}$ ağırlık matrisini paylaşıyorsa ve $\mathbf{W}$ matrisini gömme katmanı üzerinden dondurursanız `self.head` uyum sağlamaya devam edebilir mi?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:a4f3296c-->
1. **$\approx 38.3\text{ GB}$ (tek bir 80 GB GPU'ya sığar):** Tüm 8B ağırlıklar $32\text{ GB}$ gerektirirken, $525\text{M}$ başlığın gradyanları ve Adam momentleri yalnızca $12 \times 0.525\text{B} = 6.3\text{ GB}$ gerektirir.

<!--en:3779bc16-->
2. **$\approx 98.1\text{ GB}$ (80 GB üzerinde bellek taşması):** Adam 1. adımda ayrılan $64\text{ GB}$ momenti tutmayı sürdürür ($32\text{ GB weights} + 64\text{ GB moments} + 2.1\text{ GB head grad}$).

<!--en:51587e2b-->
3. **Hayır:** `self.emb.weight` ve `self.head.weight` bire bir aynı parametre tensörüne eşadlı olduğundan birini dondurmak her iki rolü de dondurur.

<!--en:d2ab6585-->
::: {.slide title="Özet: Parametreler, Durum ve Bellek"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:a9ff9a0d-->
- **Parametreler ve tamponlar:** Her ikisi de kontrol noktalarına ve GPU'lara giderken, optimize ediciler yalnızca eğitilebilir parametreleri günceller.

<!--en:3d7d486a-->
- **Durağan bellek ve meta sayım:** `fp32` Adam maliyeti $16\text{ B/param}$ düzeyindedir (8B için `128 GB`); meta aygıtlar sıfır fiziksel bellek ayırmayla kesin bayt bütçelerini denetler.

<!--en:52a1af7b-->
- **Ağırlık bağlama ve dondurma:** Paylaşılan tensörler bir kez sayılır ve çağrı noktalarından gelen gradyanları toplar; dondurma ise optimize ediciyi süzmeyi ve BatchNorm katmanını değerlendirme kipine geçirmeyi gerektirir.
