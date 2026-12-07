<!--en:f44e2bdc-->
# Kaydetme, Yükleme ve Önceden Eğitilmiş Ağırlıklar

<!--en:825598a2-->
Eğitilmiş bir sinir ağı şaşırtıcı ölçüde kırılgandır: yalnızca onu eğiten sürecin belleğinde var olur. O süreç sonlandığı anda (ister betiğiniz bittiği, ister bir hataya çarptığı, ister sunucunun güç kablosuna takıldığı, ister kesilebilir bir bulut sunucusunda çalıştığı için olsun) diske kaydedilmediği sürece öğrenilen tüm ağırlıklar yok olur. Önceki bölümlerin oyuncak modellerinde ilerlemeyi kaybetmek dakikalara mal olur. Modern ölçekte ise haftalar süren hesaplamayı silebilir ve donanım arızaları nadir istisnalar değil, rutindir. 405B ölçekli Llama 3 modelinin 16 384 adede kadar GPU üzerinde 54 günlük ön eğitimi sırasında Meta, yaklaşık üç saatte bir olmak üzere 419 beklenmedik kesinti kaydetti :cite:`Grattafiori.Dubey.Jauhri.ea.2024`. Güvenilir kontrol noktası alma ve kaldığı yerden sürdürme olmadan bu ölçekte bir çalıştırma asla tamamlanamazdı.

<!--en:f165cb98-->
Ağırlıkları kaydetmek aynı derecede yaygın ikinci bir amaca daha hizmet eder: başkalarının sıfırdan eğitim yapmadan çıkarım çalıştırabilmesi veya ince ayar yapabilmesi (:numref:`sec_fine_tuning`) için eğitilmiş modelleri paylaşmak. Her iki iş akışı da aynı pratik soruları gündeme getirir: tam olarak ne diske yazılmalıdır, hangi dosya biçimlerini yüklemek güvenlidir ve ağırlıkların mimarimizle eşleştiğini nasıl doğrulamalıyız?

<!--en:d3955fb7-->
*Neyin* kaydedileceğinin yanıtı doğrudan :numref:`sec_parameters` içinden çıkar. Bir model kod artı durumdan oluşur: kod mimariyi ve ileri geçişi tanımlarken *durum*, eğitimin ürettiği adlandırılmış tensörlerin (hem parametreler hem de tamponlar) koleksiyonudur. Yalnızca adları tensörlere eşleyen durumu serileştirir, modeli ise mimariyi kod içinde örnekleyip bu tensörleri geri yükleyerek yeniden kurarız. Kesintiye uğramış bir eğitim çalıştırmasını kaldığı yerden sürdürmek daha da fazlasını ister: model ağırlıklarının yanı sıra optimize edici durumunu (Adam'ın hareketli momentleri gibi), rastgele sayı üreteci durumlarını, adım sayacını ve mimari yapılandırmasını da kaydetmemiz gerekir; bu da bir eğitim kontrol noktasını çıkarım ağırlık dosyasından birkaç kat daha büyük yapar.

<!--en:33e33be8-->
Bu uygulamalı bölümde önce model durumunu inceliyor ve serileştiriyor, ardından güvensiz pickle dosyalarını güvenli `safetensors` biçimiyle karşılaştırıyor, bit bit kaldığı yerden devam edebilen atomik bir eğitim kontrol noktası kuruyor ve son olarak eksik ile beklenmeyen anahtarları doğrulayarak önceden eğitilmiş ResNet-50 ağırlıklarını değiştirilmiş bir mimariye yüklüyoruz.

<!--en:032e08b7-->
## Model Durumu

<!--en:3aff9f9c-->
Bir model onlarca veya yüzlerce tensör içerdiğinden onu kaydetmek adlardan tensörlere giden bir eşlemeyi saklamayı gerektirir. Her çerçeve modül ağacını dolaşarak (:numref:`sec_model_construction`) ve her tensörü kökten gelen yoluyla anahtarlayarak bu eşlemeyi otomatik olarak üretir. Aşağıda 256 gizli birimli tek gizli katmanlı basit bir MLP modelinin durumunu inceliyoruz.

<!--en:13379995-->
`collect_params()` ve `state_dict()` noktalı yolları (`hidden.weight`, `output.bias`) parametrelere ve tamponlara eşler:

<!--en:28140a0f-->
`net.weights`, yolları deterministik tutmak için açık `name=` argümanlarını kullanarak katman ağacı `path` bilgisini (`mlp/hidden/kernel`) taşıyan değişkenleri listeler:

<!--en:7118c8dd-->
`nnx.state`, modül öznitelik yollarıyla (`hidden.kernel`, `output.bias`) anahtarlanmış iç içe bir durum ağacı döndürür:

<!--en:ab27789a-->
Bu durum sözlüğünün adları, şekilleri ve sayısal değerleri kaydettiğine, bunun dışında hiçbir şey içermediğine dikkat edin. İçinde `MLP` sınıfına, ileri geçiş mantığına veya aktivasyon fonksiyonuna dair hiçbir iz yoktur. Bu nedenle modeli geri yüklemek bire bir eşleşen adları ve şekilleri yeniden oluşturan Python kodunu gerektirir: özdeş fonksiyonu hesaplasa bile bir özniteliğin adını `output` yerine `head` yapmak eşlemeyi bozar. Bu tür uyuşmazlıkların nasıl yakalanıp tanılanacağını bölümün ilerleyen kısmında gösteriyoruz.

<!--en:6bd7119d-->
## Pickle ve safetensors

<!--en:bc7c95d4-->
Kontrol noktası dosyaları kendi diskinizden hiç çıkmadığında hemen hemen her serileştirme biçimi iş görür. Ancak herkese açık bir merkezden önceden eğitilmiş ağırlıklar indirdiğiniz veya bir başkasından kontrol noktası kabul ettiğiniz anda bir güvenlik sorusu doğar: bu dosyayı yüklemek makinenizde keyfi kod çalıştırabilir mi? Ne yazık ki Python'un varsayılan serileştirme biçiminde yanıt evettir.

<!--en:9eba8659-->
### Yükleme Sırasında Kod Çalıştırma

<!--en:fe99b532-->
Python'un yerleşik `pickle` modülü edilgen veri saklamaz: Python nesnelerini yeniden kuran bir bayt kodu programı saklar ve çözme işlemi bu programı *çalıştırarak* içe aktarılabilir herhangi bir fonksiyonu çağırmasına izin verir. Her sınıf bir çağrılabilir nesne ve argümanlarını döndüren `__reduce__` metodu aracılığıyla pickle çözücünün ne çalıştıracağını özelleştirebilir. Aşağıdaki `Tripwire` örneğimiz zararsız biçimde `print` çağırır; kötücül bir kontrol noktası aynı kolaylıkla `os.system` çağırabilirdi.

<!--en:b290ae44-->
NumPy ilkel olmayan Python nesnelerini kaydettiğinde `pickle` kullanır; `allow_pickle=True` ile yüklemek yükü anında çalıştırır:

<!--en:1359154e-->
`torch.save` bir pickle arşivi yazar; `weights_only=False` (PyTorch 2.6 öncesi varsayılan) ile yüklemek yükü anında çalıştırır:

<!--en:4fdaaf4c-->
Varsayılan olarak yükleyiciler keyfi Python nesnelerini reddeder:

<!--en:f11bf97f-->
`np.load`, `allow_pickle=True` verilmediği sürece pickle verisini reddeder.

<!--en:9fa910b8-->
`torch.load`, PyTorch 2.6 sürümünden beri varsayılan olarak `weights_only=True` kullanır.

<!--en:8c57456f-->
Kısıtlı pickle çözücüler sizi yalnızca izin listelerinde hata bulunmadığı ölçüde korur ve geçmişteki güvenlik açıkları sertleştirilmiş kısıtlı yükleyicileri bile aştı. Çalıştırılabilir buyrukları hiçbir biçimde kodlayamayan bir dosya biçimi ise tüm saldırı yüzeyini tasarım gereği ortadan kaldırır.

<!--en:99828c52-->
PyTorch'un `weights_only` kipi bu tür kısıtlı bir yükleyicidir.

<!--en:a73e64ff-->
TensorFlow'un kendi kontrol noktası ve Keras `.weights.h5` dosyaları pickle içermez. Tüm modeli barındıran bir `.keras` arşivi ise bir `Lambda` katmanının fonksiyonu biçiminde kod taşıyabilir; Keras `safe_mode=False` verilmediği sürece bunu çalıştırmayı reddeder.

<!--en:c4901f55-->
### safetensors Biçimi

<!--en:792ab894-->
*safetensors* biçimi yalnızca ham tensör verisini ve üstveriyi saklar; asla kod saklamaz. İkili yerleşimi yalnızca üç bitişik bölümden oluşur (:numref:`fig_bg_safetensors_layout`): başlık uzunluğunu veren 8 baytlık küçük sonlu tamsayı, her tensör adını veri tipine, şekline ve bayt konumlarına eşleyen UTF-8 JSON başlığı ve uç uca paketlenmiş ham tensör tamponları. Yükleme sıfır kod çalıştırır; okuyucu yalnızca JSON başlığını doğrular ve her bayt aralığının dosya sınırları içinde kaldığını kontrol eder. Ek bir sistem avantajı olarak tam bayt konumlarını baştan bilmek, tüm dosyayı okumadan belleğe eşlemeye (`mmap`) ve tekil tensörlere rastgele erişime olanak tanır. Çerçeveden bağımsız ve hızlı olan safetensors, Hugging Face Hub üzerinde standart ağırlık dağıtım biçimi haline geldi.

<!--en:7c502263-->
![Aşağıdaki MLP'nin tek bir bayt şeridi olarak safetensors dosyası: 8 baytlık uzunluk, her tensörün veri tipi, şekli ve bayt aralığını içeren JSON başlığı ve adlarının sırasıyla uç uca dizilmiş dört tensörün ham baytları. Verinin altındaki konumlar başlığın kaydettiği aralıklardır.](../img/bg-safetensors-layout.svg)

<!--en:c4a6ee38-->
MLP modelimizin durumunu `mlp.safetensors` dosyasına kaydediyor, yeni bir kopyaya yüklüyor ve her iki örneğin özdeş çıktılar ürettiğini doğruluyoruz.

<!--en:7357e40b-->
Gidiş dönüş bit bit tamdır. Daha da iyisi, başlık sabit bir konumda düz JSON olduğundan Python'un standart kütüphanesi dışında hiçbir şey kullanmadan dosyanın içeriğini inceleyebiliriz:

<!--en:6414a2a1-->
Her bayt aralığı tensörün eleman sayısı çarpı 4 bayta (`F32` = float32) eşittir: 256 elemanlı gizli katman ek girdisi ilk 1024 baytı, $256 \times 20 = 5{,}120$ elemanlı gizli katman ağırlığı sonraki 20 480 baytı kaplar ve her blok bir öncekinin bittiği yerden hemen başlar: sıfır gizli kod içeren saf tensör verisi.

<!--en:ab229a0a-->
Kendi makinenizdeki özel geçici kontrol noktaları için çerçevelerin yerleşik biçimleri gayet uygundur. Ağırlıklar ne zaman bir güven sınırını aşarsa (kullanıcılara yayımlanır veya web'den indirilirse) alıcıların bütünlüğü doğrulayabilmesi için kriptografik sağlama toplamıyla eşleştirilmiş safetensors gibi kodsuz bir biçim kullanın.

<!--en:60bb8bfd-->
## Eğitim Kontrol Noktaları

<!--en:0f008482-->
Yalın bir ağırlık dosyası çıkarım için yeterlidir, ancak eğitimi kaldığı yerden sürdürmek için yeterli *değildir*. Bunun nedeni durumlu optimizasyondur. Modern derin öğrenme çalıştırmalarının çoğu, parametre başına iki hareketli ortalama (:numref:`sec_parameters`) izleyen *Adam* (:numref:`sec_adam`) yöntemini kullanır: $\mathbf{g}$ gradyanı için $\mathbf{m}$ ve eleman bazında karesi $\mathbf{g} \odot \mathbf{g}$ için $\mathbf{v}$; her parametreyi yakın zamandaki gradyanların büyük olduğu yerlerde küçültülmüş yumuşatılmış gradyanının tersi yönünde günceller:

<!--en:8efaf481-->
Burada $\eta$ öğrenme oranı, $\epsilon$ küçük bir sabit (çoğunlukla $10^{-8}$), bölme ve karekök eleman bazında çalışan işlemler, şapkalar ise sıfırla ilklemeyi telafi eden yanlılık düzeltme çarpanlarıdır (:numref:`sec_adam` içinde türetilir). En önemlisi $\mathbf{m}$ ve $\mathbf{v}$ optimizasyon geçmişini kodlar: bunları attığınızda Adam, eğitim sıfırdan yeni başlamış gibi davranır.

<!--en:aee1de8b-->
Gerçek anlamda sürdürülebilir bir eğitim kontrol noktası bu nedenle beş ayrı bileşeni bir araya getirir (:numref:`fig_bg_checkpoint_contents`): (1) model durumu (parametreler ve tamponlar), (2) optimize edici durumu ($\mathbf{m}$ ve $\mathbf{v}$), (3) mini yığın karıştırma ve seyreltmenin kesintisiz sürmesi için rastgele sayı üreteci durumları, (4) Adam'ın yanlılık düzeltmesini ve varsa öğrenme oranı takvimini yöneten adım sayacı ve (5) mimariyi yeniden kurmak için gereken model yapılandırması. Bir sonraki adım hemen yeniden hesapladığı için gradyanlar dışarıda bırakılır. Bu da fp32 Adam eğitimi sırasında tutulan parametre başına 16 baytın (:numref:`sec_parameters`) 12 baytını, yani ağırlıklar artı iki momenti bırakır; dolayısıyla 8 milyar parametreli bir modelin sürdürülebilir kontrol noktası 96 GB tutar: 32 GB fp32 ağırlıklarının üç katı ve 16 GB bf16 çıkarım dosyasının (:numref:`sec_numerics`) altı katı.

<!--en:616348d0-->
![Bir kontrol noktası dosyasının her biri kaldığı yerden devam ederken geri yüklediği bileşenle bir okla eşleştirilmiş beş bölmesi: ağırlıklarla model durumu, Adam'ın iki hareketli ortalamasıyla optimize edici durumu, veri sırası ve seyreltmeyle RNG durumu, takvimdeki konumla adım sayacı ve mimariyle yapılandırma.](../img/bg-checkpoint-contents.svg)

<!--en:770bd138-->
Kontrol noktası alma aynı zamanda *çökmeye dayanıklı* olmalıdır: mevcut bir kontrol noktasının doğrudan üzerine yazmak, iş yazma ortasında ölürse hem eski hem de yeni sürümü kaybetme riski taşır. Bunun yerine geçici bir dosyaya yazar ve işlem tamamlandığında onu hedef dosyanın üzerine atomik olarak yeniden adlandırırız; böylece her okuyucunun ya eksiksiz önceki kontrol noktasını ya da eksiksiz yeni kontrol noktasını görmesini garanti ederiz. Yeniden adlandırma, sürecin çökmesine karşı koruma sağlar. Güç kesintisinden sağ çıkmak içinse hem dosya hem de dizini üzerinde `os.fsync` çağrısı gerekir; bunu alıştırmalar ele alır.

<!--en:0296bfb1-->
Her birini `os.replace` ile atomik olarak değiştirmeden önce `.params` (model), `.states` (Trainer pickle dosyası; yalnızca güvenilir diskten yükleyin) ve `.json` (adım, yapılandırma ve NumPy RNG durumu) verilerini `.tmp` dosyalarına yazıyoruz. Her dosya tek başına atomik olarak değiştirilir, ancak üçlü küme bir bütün olarak atomik değildir: iki yeniden adlandırma arasındaki bir çökme yeni parametreleri eski optimize edici durumuyla eşleştirir. Alıştırmalar bu boşluğu kapatan bir bildirim dosyası kurar.

<!--en:48aed0b9-->
Model durumunu, optimize edici durumunu, adımı, `asdict(cfg)` sözlüğünü ve CPU/CUDA/`torch.Generator` RNG durumlarını `weights_only=True` ile uyumlu saf tensör/ilkel değer sözlüğüne paketliyor, bir `.tmp` dosyası ve `os.replace` aracılığıyla kaydediyoruz:

<!--en:bc0d1680-->
Kontrol noktasından sürdürmeyi sınamak için 20 boyuttaki 256 gürültülü doğrusal örnek üzerinde Adam ($\eta = 0.05$) ile 64 gizli birimli küçük bir MLP regresyon modeli eğitiyor, mini yığın sıralamasının kontrol noktası durumunun bir parçası olması için 0 ile tohumlanmış özel bir rastgele üreteç kullanarak 64 örnekli mini yığınlar çekiyoruz. :numref:`sec_model_construction` içinde olduğu gibi bir `Config` veri sınıfı tüm mimari ve eğitim hiperparametrelerini yakalar; böylece bunlar doğrudan kontrol noktasının içinde taşınır.

<!--en:e1660af2-->
200 adım boyunca eğitiyor, bir kontrol noktası yazıyor ve kesintisiz 205 adımlık referansımızı oluşturmak üzere aynı çalıştırmayı hemen 5 adım daha sürdürüyoruz. Her `train` çağrısı her güncelleme adımından önceki mini yığın kaybını kaydeder.

<!--en:09806220-->
`tf.train.Checkpoint`; modeli, optimize ediciyi, adım değişkenini ve `tf.random.Generator` nesnesini bir `.cfg.json` yapılandırma dosyasıyla eşleştirilmiş numaralı kontrol noktası dosyalarına (`run-tf-1`, ...) paketler. TensorFlow görünür bir GPU olduğunda bu işlemleri GPU üzerinde çalıştırır ve GPU üzerinde bir ek girdi gradyanının terimlerini sabit bir sırada toplamaz; bu durumda iki çalıştırma son bitlerde farklılaşabileceği için `train` CPU üzerinde çalışır:

<!--en:6fbdf3c3-->
Model durum ağacını, optimize edici durum ağacını, PRNG anahtar dizisini, adımı ve yapılandırma sözlüğünü tek bir sözlüğe paketliyor ve Orbax (`ocp.StandardCheckpointer`) aracılığıyla atomik olarak kaydediyoruz:

<!--en:669a91fe-->
Şimdi yeni bir süreçte yeniden başlatmayı benzetimliyoruz: `resume` kaydedilmiş yapılandırmadan modeli ve optimize ediciyi yeniden kurar, isteğe bağlı olarak ağırlıkların yanında optimize edici ve RNG durumlarını geri yükler ve `num_steps` değerine kadar kalan adımları çalıştırır; `max_diff` ise iki model arasındaki eleman bazında en büyük ağırlık farkını raporlar:

<!--en:ee5793df-->
Keras'ın `Adam` sınıfı moment değişkenlerini ilk güncellemede tembel olarak oluşturduğundan `resume`, optimize edici içine geri yükleme yapmadan önce `opt.build(model.trainable_variables)` çağrısını yapar.

<!--en:3341a913-->
Tam kontrol noktasını geri yüklemeyi yalnızca rastgele üreteci atlamakla (`restore_rng=False`, sanki betik `0` değerinden yeniden tohumlanmış gibi) karşılaştırıyor ve kesintisiz 205 adımlık `net` modeline göre en büyük ağırlık farkını ölçüyoruz:

<!--en:bcc1b07f-->
Tam kontrol noktasını geri yüklemek kesintisiz ağırlıkları sıfır hatayla (bit bit) yeniden üretir. RNG durumunu atlamak, sürdürülen döngünün sıradaki mini yığınları çekmek yerine en baştaki mini yığınları yeniden oynatmasına neden olarak yaklaşık 0.004 ile 0.02 arasında ağırlık farkları doğurur (bit bit eşitlik, :numref:`sec_repro` içinde incelediğimiz deterministik işlemleri de varsayar).

<!--en:94f37c91-->
*Optimize edici* durumunu bırakmak çok daha yıkıcıdır. Aşağıda kaydedilmiş ağırlıklar ve RNG durumu korunmuş halde, ancak yeni oluşturulmuş bir Adam optimize edicisiyle devam ediyor ve devam sonrasındaki beş mini yığın kaybını yan yana karşılaştırıyoruz:

<!--en:2c8b9088-->
Kaydedilmiş optimize edici durumuyla eğitim, 0.01 civarında veya altında seyreden kayıplarla pürüzsüzce kaldığı yerden devam eder. Yeni bir Adam optimize edicisiyle ise *tek* bir adım kaybı yaklaşık bin kat patlatır ve dört adım sonra bile kayıp öncekinden yüz kattan fazla yüksek kalır.

<!--en:33d95eb6-->
Yeni bir Adam optimize edicisinin tek bir adımı yakınsamaya yaklaşmış bir modeli neden mahveder? :eqref:`eq_saving_adam` ile verilen ifade tüm hikâyeyi anlatır. $\mathbf{m} = \mathbf{0}$ ve $\mathbf{v} = \mathbf{0}$ noktasından başlayan Adam'ın 1. adımdaki yanlılık düzeltmesi tam ilkleme çarpanını sadeleştirerek geriye $\hat{\mathbf{m}} = \mathbf{g}$ ve $\hat{\mathbf{v}} = \mathbf{g} \odot \mathbf{g}$ bırakır. Bu nedenle sıfırdan farklı gradyana sahip her parametre, gradyanı ne kadar küçük olursa olsun $\eta\, |g_i| / (|g_i| + \epsilon) \approx \eta = 0.05$, yani tam öğrenme oranı kadar adım atar. Buna karşılık kaydedilmiş $\mathbf{v}$ eğitimin daha erken aşamalarındaki çok daha büyük gradyan karelerini hatırlayarak son aşamadaki küçücük gradyanlara kıyasla $\sqrt{\hat{\mathbf{v}}}$ değerini büyük tutar; böylece güncellemeler yumuşak kalır. Bir model yakınsamaya ne kadar yakınsa ilklenmemiş bir Adam yeniden başlatması o kadar sert olur. Eğitimi kaldığı yerden sürdürmek için tek başına ağırlıklar asla yeterli değildir.

<!--en:75916e7f-->
## Önceden Eğitilmiş Ağırlıklar

<!--en:322ecdc8-->
Şimdi kaydedilmiş durumun ikinci büyük kullanım alanına dönüyoruz: bir başkasının eğittiği ağırlıklardan ilkleme yapmak. ImageNet (1000 kategori genelinde 1.2 milyon görüntü) üzerinde eğitilmiş bir omurga, yeni görevlere temiz biçimde aktarılan zengin görsel gösterimler öğrenir. Onu 10 sınıflı bir probleme uyarlamak basittir: son sınıflandırıcı *başlığı* dışındaki tüm katmanları yükleyin ve yerine yeni bir 10 çıktılı doğrusal katman takın. Aşağıda bunu ResNet-50 (yaklaşık 25 milyon parametre veya 1000 sınıflı başlığı hariç 23.5 milyon) ile gösteriyoruz. Evrişimli ağları :numref:`chap_cnn` ve :numref:`chap_modern_cnn` içinde inceleyeceğiz; ağırlık yükleme açısından ResNet-50 yalnızca birkaç yüz adlandırılmış tensörden oluşan bir durum sözlüğüdür.

<!--en:531e0ff2-->
Dış ağırlık dosyaları özel bir hedef modelle nadiren bire bir eşleşir ve uyuşmazlıkları sessizce yok saymak kötü şöhretli bir hata kaynağıdır. Dikkatli bir yükleyicinin kısmi aktarımları nasıl denetlediğini görmek için önceden eğitilmiş ResNet-50 durumumuzdan iki tensör grubunu çıkarıyoruz: sınıflandırma başlığı (değiştirmeyi *amaçladığımız* kısım) ve omurganın son aşamasının tamamı (bozulmuş veya uyuşmayan bir kontrol noktasını benzetimleyerek). Kalan tensörleri yeni bir 10 sınıflı ResNet-50 içine yüklemek iki tanı kümesini incelememizi sağlar: *eksik* anahtarlar (dosyada bulunmayan ve rastgele ilklenmiş halde kalan model parametreleri) ve *beklenmeyen* anahtarlar (modelin kullanmadığı dosya kayıtları).

<!--en:a3eb0abb-->
`load_state_dict(..., strict=False)` eşleşen anahtarları yükler ve doğrudan `(missing_keys, unexpected_keys)` çiftini döndürür:

<!--en:7be5dd27-->
Eksik ve beklenmeyen anahtarları modelin parametre yolları ile kontrol noktasının anahtarları arasındaki küme farkları olarak hesaplıyoruz:

<!--en:2a347227-->
Yeni 10 sınıflı başlığın ağırlığı ve ek girdisi için eksik anahtarlar beklenen bir durumdur, çünkü bu başlık rastgele ilklemeden başlar. Omurganın son aşamasından gelen eksik anahtarlar ise tehlike işaretidir: kısmi eşleştirmeyle körü körüne yükleme yapsaydık "önceden eğitilmiş" ResNet-50 modelimizin koca bir bölümü sessizce rastgele gürültü olarak kalacaktı. Burada beklenmeyen anahtarlar kümesi boştur; boş olmayan bir beklenmeyen küme çoğunlukla adı değiştirilmiş ve ağırlıkları hiç yüklenmemiş bir modüle işaret eder. Üretim kodunda eksik ve beklenmeyen kümelerin *yalnızca* değiştirmeyi veya atmayı amaçladığınız katmanlarla eşleştiğini her zaman açıkça doğrulayın ve bunun dışındaki her durumda hata üretin.

<!--en:49f5938e-->
Doğrulandıktan sonra aktarımlı öğrenme çoğunlukla önceden eğitilmiş omurgayı *dondurarak* (:numref:`subsec_freezing`) başlar; böylece daha derin katmanları seçici biçimde çözmeden önce (:numref:`sec_fine_tuning`) ilk güncellemeler yalnızca yeni başlığı eğitir.

<!--en:994397f0-->
Bu bölümde şimdiye kadar ele aldığımız her şey ana sistem CPU belleğinde yaşadı. :numref:`sec_use_gpu` içinde hem durumu hem de hesaplamayı GPU'lara taşıyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:da6ca64c-->
Bir modeli kalıcı hale getirmek onun *durumunu* (modül ağacı yollarını parametre ve tampon tensörlerine eşleyen bir sözlük) kaydederken mimarinin kendisi kod içinde yaşar. Python'un `pickle` biçimi yükleme sırasında keyfi kod çalıştırdığından güven sınırları ötesinde paylaşılan ağırlıklar `safetensors` (8 baytlık uzunluk öneki, bir JSON başlığı ve paketlenmiş tensör baytları) gibi kodsuz bir biçim kullanmalıdır. Çökmeye dayanıklı eğitim kontrol noktaları geçici dosyalar üzerinden atomik olarak yazar ve beş bileşeni yakalar: model durumu, optimize edici durumu, RNG durumu, adım sayacı ve yapılandırma. Beşinin tamamını geri yüklemek eğitimi bit bit sürdürür; RNG durumunu bırakmak veri akışını kaydırır, Adam momentlerini bırakmak ise devam edilen ilk adımda her parametreyi tam öğrenme oranı kadar hareket ettirerek kaybı büyüklük mertebeleri boyunca sıçratır. Önceden eğitilmiş ağırlıkları değiştirilmiş bir mimariye yüklerken uyuşmazlıkları sessizce yok saymak yerine eksik ve beklenmeyen anahtar kümelerini her zaman beklentilerinize karşı denetleyin.

<!--en:2294243a-->
## Alıştırmalar

<!--en:41290a51-->
1. [code] **Safetensors başlığı.** MLP'nin safetensors dosyasının başlık uzunluğu, dosyanın başındaki 8 baytlık küçük sonlu tamsayıdır (:numref:`fig_bg_safetensors_layout`).
    1. Gizli genişlik iki katına çıkarıldığında ve üçüncü bir katman eklendiğinde bu uzunluğun nasıl değişeceğini önce öngörün, ardından ölçün. Başlığın hangi bölümlerinin tensör boyutlarına bağlı olduğunu açıklayın.
    1. safetensors kütüphanesini kullanmadan yalnızca başlığı ve dosya konumlandırma çağrılarını kullanarak gizli katmanın ek girdisini dosyadan okuyun. Başlığın kaydettiği veri tipi ve şekille baytları çözün ve sonucun `load_file` çağrısının döndürdüğü tensöre eşit olduğunu kontrol edin.
    1. Pickle tabanlı bir kontrol noktasının tüm nesne çizgesini çözmeden neden aynı tek tensör okumasını sunamayacağını açıklayın.

<!--en:48b2b6fe-->
2. [code] **Kısmi yükleme.** Çıktı katmanından önce 256 genişliğinde ikinci bir `hidden2` gizli katmanı ekleyen ve `output` özniteliğinin adını `head` olarak değiştiren bir `MLP` kopyası olan `MLP2` sınıfını tanımlayın.
    1. `load_dict(..., allow_missing=True, ignore_extra=True)` ile `mlp.safetensors` dosyasını `MLP2` içine yükleyin. Eksik ve beklenmeyen anahtar kümelerini hesaplayın ve her elemanı açıklayın.
    1. Yüklemeden önce dosyadaki anahtarları `MLP2` modelinin kullandığı adlarla yeniden adlandırın. Yalnızca `hidden2` katmanının yeni ilklemesini koruduğunu doğrulayın ve yükleme işleminin herhangi bir beklenmeyen anahtarda ya da `hidden2` dışındaki herhangi bir eksik anahtarda hata fırlatmasını sağlayın.

    *Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), "Warmstarting Model Using Parameters from a Different Model" kaynağından uyarlanmıştır.*

<!--en:5f64d242-->
2. [code] **Kısmi yükleme.** Çıktı katmanından önce 256 genişliğinde ikinci bir `hidden2` gizli katmanı ekleyen ve `output` özniteliğinin adını `head` olarak değiştiren bir `MLP` kopyası olan `MLP2` sınıfını tanımlayın.
    1. `load_state_dict(..., strict=False)` ile `mlp.safetensors` dosyasını `MLP2` içine yükleyin. Döndürülen raporu okuyun ve her eksik ile her beklenmeyen anahtarı açıklayın.
    1. Yüklemeden önce dosyadaki anahtarları `MLP2` modelinin kullandığı adlarla yeniden adlandırın. Yalnızca `hidden2` katmanının yeni ilklemesini koruduğunu doğrulayın ve yükleme işleminin herhangi bir beklenmeyen anahtarda ya da `hidden2` dışındaki herhangi bir eksik anahtarda hata fırlatmasını sağlayın.

    *Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), "Warmstarting Model Using Parameters from a Different Model" kaynağından uyarlanmıştır.*

<!--en:5512be56-->
2. [code] **Kısmi yükleme.** Çıktı katmanından önce 256 genişliğinde `hidden2` adlı ikinci bir gizli katman ekleyen ve çıktı katmanına `output` yerine `head` adını veren bir `MLP` kopyası olan `MLP2` sınıfını tanımlayın.
    1. `path` değeri dosyada görünen her değişkene atama yaparak `mlp.safetensors` dosyasını `MLP2` içine yükleyin. Yeni ilklemesini koruyan değişkenleri ve hiçbir değişken bulamayan dosya girdilerini listeleyin ve her birini açıklayın.
    1. Atamadan önce dosyadaki anahtarları `MLP2` modelinin kullandığı yollarla yeniden adlandırın. Yalnızca `hidden2` katmanının yeni ilklemesini koruduğunu doğrulayın ve yükleme işleminin herhangi bir beklenmeyen anahtarda ya da `hidden2` dışındaki herhangi bir eksik yolda hata fırlatmasını sağlayın.

    *Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), "Warmstarting Model Using Parameters from a Different Model" kaynağından uyarlanmıştır.*

<!--en:9e06d3d0-->
2. [code] **Kısmi yükleme.** Çıktı katmanından önce 256 genişliğinde ikinci bir `hidden2` gizli katmanı ekleyen ve `output` özniteliğinin adını `head` olarak değiştiren bir `MLP` kopyası olan `MLP2` sınıfını tanımlayın.
    1. Hasarlı ResNet-50 durumunu yükleyen anahtar kümesi birleştirmesine benzer bir birleştirmeyle `mlp.safetensors` dosyasını `MLP2` içine yükleyin. Eksik ve beklenmeyen anahtar kümelerini raporlayın ve her elemanı açıklayın.
    1. Birleştirmeden önce dosyadaki anahtarları `MLP2` modelinin kullandığı adlarla yeniden adlandırın. Yalnızca `hidden2` katmanının yeni ilklemesini koruduğunu doğrulayın ve birleştirme işleminin herhangi bir beklenmeyen anahtarda ya da `hidden2` dışındaki herhangi bir eksik anahtarda hata fırlatmasını sağlayın.

    *Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), "Warmstarting Model Using Parameters from a Different Model" kaynağından uyarlanmıştır.*

<!--en:d67c819b-->
3. [code] **Veri tipi gidiş dönüşü.** ● Bir `float16` sayısı, `float32` içindeki 8 ve 23 bite karşılık 5 üs biti ve 10 mantis biti saklar (:numref:`sec_numerics`). Bir `MLP` modelinin parametrelerini `float16` biçimine dönüştürün, kaydedin ve tekrar bir `float32` `MLP` içine yükleyin.
    1. Mantis genişliğinden geri yüklenen bir parametrenin en büyük bağıl hatasını öngörün. Geri yüklenen ve özgün değerler arasındaki en büyük mutlak farkı ve sıfırdan farklı parametreler üzerindeki en büyük bağıl farkı ölçün. Bağıl hatası öngörüyü aşan her parametreyi açıklayın.
    1. Özgün ve geri yüklenen `MLP` modellerinin `X` üzerindeki çıktılarını karşılaştırın ve bu gidiş dönüşün çıkarım için kabul edilebilir olup olmadığına karar verin.
    1. Adam, gradyan karelerinin hareketli ortalamasını tutar. $10^{-4}$ değerindeki bir gradyan elemanının karesi için `float16` biçiminin ne sakladığını hesaplayın ve sürdürülebilir bir kontrol noktasının optimize edici durumunu neden `float32` içinde tuttuğunu açıklayın.

<!--en:3b585cd8-->
4. [extended] **Çökmeye dayanıklı bildirim dosyası.** ●
    1. Yeni bir adım numaralı önek altında model durumunu, optimize edici durumunu ve bir JSON üstveri dosyasını yazan, ardından her dosyanın adını, boyutunu ve sağlama toplamını kaydeden tek bir bildirim dosyasını yerine yeniden adlandırarak üçünü yayımlayan bir yardımcı araç kurun.
    1. İki arızayı benzetimleyin: üç dosya yazıldıktan sonra ama bildirim dosyası yeniden adlandırılmadan önce gerçekleşen bir çökme ve yayımlanmış bir kontrol noktasındaki bir dosyanın kesilmesi. Yeniden yüklemenin ilk durumda önceki tam kontrol noktasından devam ettiğini, ikinci durumda ise bozuk kontrol noktasını reddettiğini gösterin.
    1. Yeniden adlandırma atomiktir; dolayısıyla bir okuyucu ya eski bildirim dosyasını ya da yenisini görür. POSIX, yeniden adlandırılan dosyaların verisinin yeniden adlandırmadan önce diske ulaşmasını zorunlu kılmaz. `os.fsync`, bir dosyanın veya bir dizin girdilerinin tamponlanmış yazmalarını diske zorlar. Güç kesintisinin ya önceki kontrol noktasını ya da yenisini sağlam bırakması için yardımcı aracın nerelerde `os.fsync` çağırması gerektiğini belirtin ve her çağrıyı açıklayın.

<!--en:d451fd99-->
[Tartışmalar](https://d2l.discourse.group/t/36757)

<!--en:9571056e-->
Dosya G/Ç, Kontrol Noktaları ve Serileştirme<br>**durum sözlükleri · pickle RCE ve safetensors · 5 bölmeli atomik kontrol noktaları · önceden eğitilmiş anahtar denetimi**

<!--en:2b23de38-->
::: {.slide title="Kontrol Noktası Alma ve Güvenli Dosyalar Neden Hayati Önem Taşır?"}

<!--en:64c35049-->
[Hata Toleransı ve Güvenlik]{.kicker}

<!--en:ce2766da-->
- **Donanım arızaları rutindir:** 405B ölçekli Llama 3 modelinin $16{,}384$ GPU üzerindeki 54 günlük ön eğitimi sırasında Meta **419 beklenmedik kesinti** kaydetti (yaklaşık 3 saatte 1 çökme).

<!--en:a84f208e-->
- **Kaldığı yerden sürdürmek ağırlıklardan fazlasını ister:** Adam optimize edicisini yalnızca kaydedilmiş ağırlıklardan yeniden başlatmak daha ilk güncelleme adımında kaybın $>100\times$ patlamasına yol açar.

<!--en:4ce0a5b0-->
- **Yükleme sırasında keyfi kod çalıştırma:** Üçüncü taraf bir `pickle` kontrol noktasını indirmek `load` çağrıldığı anda kötücül kabuk komutları çalıştırabilir.

<!--en:d469ca67-->
::: {.slide title="Python Sınıf Kodunu Değil Durum Ağacını Serileştiririz"}

<!--en:0abf09b3-->
[Durum ve Mimari]{.kicker}

<!--en:5b00ad35-->
- Durum sözlüğü `MLP` sınıfına dair hiçbir iz olmadan yalnızca `(path, shape, dtype, raw_bytes)` bilgilerini saklar:

<!--en:1c2d1117-->
::: {.slide title="Güvenlik Tehlikesi: Python Pickle Yükleme Sırasında Kod Çalıştırır"}

<!--en:8f5f7a39-->
[Paylaşım İçin Pickle Neden Güvensizdir?]{.kicker}

<!--en:beb60584-->
- Python'un `pickle` biçimi, `__reduce__` metodunun döndürdüğü keyfi çağrılabilir nesneleri yürüten yığıt tabanlı bir sanal makinedir:

<!--en:144332c5-->
::: {.slide title="Sertleştirilmiş Yükleyiciler Keyfi Nesneleri Varsayılan Olarak Reddeder"}

<!--en:191f1e70-->
[İzin Listeli Çözücüler]{.kicker}

<!--en:c74d4c03-->
- Sertleştirilmiş yükleyiciler keyfi pickle nesnelerini reddederken `safetensors` işlem kodu ayrıştırıcısı saldırı yüzeyini tamamen ortadan kaldırır:

<!--en:b0a0df2f-->
::: {.slide title="safetensors Biçimi: Sıfır Kod, Sıfır Kopyalı mmap"}

<!--en:0c06a5ad-->
[Güvenli Ağırlık Değişimi]{.kicker}

<!--en:6bcf0529-->
Bir `safetensors` dosyası edilgen üstveriyi ve ham tensör baytlarını üç düz bölümde tutar:

<!--en:db1d6a0b-->
1. **8 baytlık işaretsiz küçük sonlu tamsayı (`<Q`):** JSON başlığının bayt cinsinden tam $n$ uzunluğu.

<!--en:9bd849ac-->
2. **UTF-8 JSON başlığı ($n$ bayt):** Her tensörün yol adını veri bölümüne göre `dtype`, `shape` ve `[begin, end]` bayt konumlarına eşler.

<!--en:9ad7e36f-->
3. **Paketlenmiş ham tensör baytları:** Uç uca hizalanmış bitişik dizi tamponları; tüm dosyayı okumadan anında **sıfır kopyalı bellek eşlemesine (`mmap`)** ve tekil tensöre rastgele erişime olanak tanır.

<!--en:47081d2b-->
::: {.slide title="safetensors Dosyasını Bayt Bayt Kaydetme ve Denetleme"}

<!--en:71fd7eb3-->
[safetensors Gidiş Dönüşü ve Başlık İncelemesi]{.kicker}

<!--en:7a24503e-->
- MLP modelimizi `mlp.safetensors` dosyasına kaydediyor, bit bit geri yüklemeyi doğruluyor ve standart `struct` ile `json` kullanarak başlığını ayrıştırıyoruz.

<!--en:87dcc2cb-->
::: {.slide title="safetensors Dosyasını Kaydetme ve Geri Yükleme"}

<!--en:71fd7eb3-2-->
[safetensors Gidiş Dönüşü ve Başlık İncelemesi]{.kicker}

<!--en:5ac08213-->
::: {.slide title="safetensors Başlığını Elle Ayrıştırma"}

<!--en:71fd7eb3-3-->
[safetensors Gidiş Dönüşü ve Başlık İncelemesi]{.kicker}

<!--en:317f794e-->
::: {.slide title="Eğitimi Sürdürmek Neden Optimize Edici Durumu Gerektirir?"}

<!--en:12634e4f-->
[Adam ile Durumlu Optimizasyon]{.kicker}

<!--en:92397b29-->
- **Yeni bir Adam neden kaybı sıçratır:** Kaldığı yerden devam ederken $\mathbf{m}$ ve $\mathbf{v}$ momentlerini atmak ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$), 1. adım yanlılık düzeltmesini $\hat{\mathbf{m}}_1 = \mathbf{g}$ ve $\hat{\mathbf{v}}_1 = \mathbf{g} \odot \mathbf{g}$ atamaya zorlar.

<!--en:90cd26db-->
- **Tam adım şoku:** Her parametre $\Delta w_i = -\eta \, \frac{g_i}{|g_i| + \epsilon} \approx \pm \eta$ kadar adım atarak yakınsanmış çukurun dışına sıçrar.

<!--en:fe9530ee-->
::: {.slide title="Sürdürülebilir Eğitim Kontrol Noktasının Beş Bölmesi"}

<!--en:0b1e8e73-->
[Tam Kontrol Noktası Anatomisi]{.kicker}

<!--en:df68c80d-->
- **Gerekli beş durum:** Model durumu (parametreler + tamponlar), optimize edici durumu ($\mathbf{m}, \mathbf{v}$), PRNG durumları (CPU, GPU, veri yükleyici), $t$ adım sayacı ve mimari yapılandırması.

<!--en:247646e6-->
- **Çökmeye dayanıklı atomik yazma:** Yazma ortasındaki bir çökmenin önceki kontrol noktasını asla bozmaması için her zaman geçici bir dosyaya (`path + '.tmp'`) yazın ve `os.replace(tmp, path)` çağırın.

<!--en:ab17013a-->
::: {.slide title="8B Parametreli Kontrol Noktasını Boyutlandırma: Diskte 96 GB"}

<!--en:f68d42c2-->
[Kontrol Noktası Depolama Aritmetiği]{.kicker}

<!--en:9226523a-->
- **Çıkarım dosyası (`bf16` içinde `16 GB`):** Yalnızca $2\text{ B/param}$ model $\mathbf{w}$ ağırlıklarını saklar.

<!--en:46971594-->
- **Sürdürülebilir eğitim kontrol noktası (`fp32` içinde `96 GB`):** $\mathbf{w}$ ağırlıkları (`32 GB`) $+$ Adam $\mathbf{m}$ (`32 GB`) $+$ Adam $\mathbf{v}$ (`32 GB`) $= 12\text{ B/param}$ saklar (çıkarımdan $6\times$ büyük; $\mathbf{g}$ gradyanları diske kaydedilmez).

<!--en:e8b40835-->
::: {.slide title="Atomik Kaydetme ve Yükleme Yardımcılarını Gerçekleştirme" only="pytorch,mxnet"}

<!--en:b8943190-->
[Kodda Çökmeye Dayanıklı Kontrol Noktası Alma]{.kicker}

<!--en:007b6414-->
- `save_checkpoint` yardımcımız beş bölmenin tamamını paketler ve `os.replace` aracılığıyla atomik olarak kalıcı hale getirir.

<!--en:72fb02b4-->
::: {.slide title="Kodda Atomik Kaydetme ve Yükleme Yardımcıları" only="pytorch,mxnet"}

<!--en:b8943190-2-->
[Kodda Çökmeye Dayanıklı Kontrol Noktası Alma]{.kicker}

<!--en:8705c017-->
::: {.slide title="200 Adım Sonrasında Bit Bit Sürdürmeyi Sınama"}

<!--en:dbb2c465-->
[Deneysel Doğrulama]{.kicker}

<!--en:2dec6088-->
- Beş bölmenin tamamını geri yüklemek 201–205 adımlarını son bitine kadar yeniden üretirken (`0.0` fark), RNG durumunu atlamak erken mini yığınları yeniden oynatır:

<!--en:06532e50-->
::: {.slide title="Optimize Edici Durumunu Bırakmak Yakınsamış Modelleri Mahveder"}

<!--en:0e67dda9-->
[Yeni Adam Kayıp Sıçraması]{.kicker}

<!--en:bf8f9e15-->
- 200. adımdan kaydedilmiş ağırlıklar ve RNG durumuyla, ancak **yeni ilklenmiş bir Adam optimize edicisiyle** devam etmek daha ilk güncellemenin hemen ardından kaybı yaklaşık üç büyüklük mertebesi sıçratır:

<!--en:8b6a2f39-->
::: {.slide title="Yeni Bir Başlık Altında Önceden Eğitilmiş Omurga Ağırlıklarını Yükleme"}

<!--en:38ef4284-->
[Aktarımlı Öğrenme Kurulumu]{.kicker}

<!--en:7cd6e837-->
ImageNet üzerinde önceden eğitilmiş bir ResNet-50 modelini ($\sim 25\text{M}$ parametre, $1{,}000$ sınıf) 10 sınıflı bir veri kümesine uyarlarken önceden eğitilmiş omurgayı korur ve son doğrusal başlığı (`2048 -> 10`) değiştiririz:

<!--en:2f8523ea-->
::: {.slide title="Kısmi Yüklemelerde Eksik ve Beklenmeyen Anahtarları Denetleme"}

<!--en:ad5beb54-->
[Sessiz Kontrol Noktası Uyuşmazlıklarını Yakalama]{.kicker}

<!--en:988b4ab8-->
- Dış ağırlıkları değiştirilmiş bir mimariye katı olmayan kipte yüklerken eksik ve beklenmeyen anahtarları her zaman inceleyin.

<!--en:1b2fa6cd-->
::: {.slide title="Kısmi Yüklemenin Anahtar Denetimini Okuma"}

<!--en:ad5beb54-2-->
[Sessiz Kontrol Noktası Uyuşmazlıklarını Yakalama]{.kicker}

<!--en:07c815e9-->
::: {.slide title="Kavram Kontrolü: Serileştirme ve Kontrol Noktasından Sürdürme"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:e8025b20-->
Şu üç kontrol noktası sorusunu çözün:

<!--en:72bbc623-->
1. `mlp.safetensors` dosyasına kaydedilen bir MLP modelinin ($20 \to 256 \to 10$, `float32`) $n = 296$ baytlık bir JSON başlığına sahip olduğunu varsayalım (tam uzunluk çerçevenin yazdığı tensör adlarına bağlıdır). Bayt cinsinden tam toplam dosya boyutu nedir?

<!--en:f2885448-->
2. $20 \to 64 \to 1$ regresyon modelimizin $20 \times 64 + 64 + 64 \times 1 + 1 = 1{,}409$ parametresi vardır. $\eta = 0.05$ değerinde yeni bir Adam optimize edicisiyle ($\mathbf{m}=\mathbf{v}=\mathbf{0}$) kaldığımız yerden devam edersek ve her gradyan elemanı sıfırdan farklıysa ilk parametre güncellemesinin $\|\Delta \mathbf{w}\|_2$ Öklid normu nedir?

<!--en:b7b4e128-->
3. ResNet-50 içinde `self.fc` adını `self.classifier` olarak değiştirip özgün önceden eğitilmiş bir kontrol noktasını `strict=False` ile yüklüyorsunuz. `missing_keys` ve `unexpected_keys` içinde ne görünür?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:31be5ef7-->
1. **$8 + 296 + 4 \times 7{,}946 = 32{,}088$ bayt:** 8 baytlık uzunluk öneki $+$ 296 baytlık JSON başlığı $+$ $7{,}946$ adet `float32` parametresi için $31{,}784$ bayt.

<!--en:4bd3b3b7-->
2. **$\|\Delta \mathbf{w}\|_2 \approx 0.05 \sqrt{1{,}409} \approx 1.88$:** $\|\mathbf{g}\|_2$ ne kadar küçük olursa olsun her koordinat $\pm \eta = \pm 0.05$ kadar adım atar.

<!--en:977ea09b-->
3. **`missing_keys` içinde `classifier.weight, classifier.bias` (rastgele bırakılır); `unexpected_keys` içinde `fc.weight, fc.bias` (dosyadan yok sayılır) listelenir.**

<!--en:a83bda2d-->
::: {.slide title="Özet: Kaydetme, Yükleme ve Önceden Eğitilmiş Ağırlıklar"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:0d7345e7-->
- **Durum sözlükleri ve `safetensors`:** Tensör verisini ağaç yoluyla anahtarlayarak kaydedin; sıfır uzaktan kod çalıştırma ve sıfır kopyalı `mmap` paylaşımı için `safetensors` (8 bayt uzunluk + JSON + ham baytlar) kullanın.

<!--en:01cde870-->
- **5 bölmeli atomik kontrol noktaları:** Model durumunu, optimize edici $\mathbf{m}, \mathbf{v}$ momentlerini, PRNG durumlarını, $t$ adımını ve yapılandırmayı (8B için $12\text{ B/param} = 96\text{ GB}$) `.tmp` + `os.replace` aracılığıyla kaydedin.

<!--en:89ede936-->
- **Önceden eğitilmiş anahtar denetimi:** `missing_keys` ve `unexpected_keys` kümelerinin *yalnızca* bilinçli olarak değiştirilen katmanlarla eşleştiğini doğrulayın.
