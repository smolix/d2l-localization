<!--en:63e3e111-->
# Artık Ağlar

<!--en:d871a8ba-->
ImageNet üzerinde bu noktaya kadar AlexNet'in 8 katmanından GoogLeNet'in 22 katmanına uzanan süreçte daha derin ağlar tutarlı biçimde daha yüksek doğruluk anlamına geliyordu ve yığın normalleştirme (:numref:`sec_batch_norm`) derinliği daha da ölçeklemenin önündeki son engeli kaldırmış görünüyordu. Doğal olarak daha fazla katmanı üst üste dizmenin en kötü ihtimalle aşırı öğrenme başlayana dek eğitim hatasını düşürmeye devam etmesi beklenirdi. Ne var ki :citet:`He.Zhang.Ren.ea.2016` yığın normalleştirmeli ve ReLU'lu *yalın* VGG tarzı evrişim dizilerini artan derinliklerde eğiterek bu sezgiyi sınadığında tam tersini keşfetti. CIFAR-10 üzerinde 56 katmanlı yalın bir ağ, eğitimi 20 katmanlı bir ağdan belirgin ölçüde daha yüksek *eğitim* hatasıyla tamamladı. Eğitim kümesine bile daha kötü uyum sağladığı için bu *bozulma problemi* (degradation problem) aşırı öğrenme değildir; bir optimizasyon başarısızlığıdır. Bilmece keskindir: ilke olarak 56 katmanlı ağ, 20 katmanlı çözümü olduğu gibi kopyalayıp kalan 36 katman boyunca birim dönüşüm gibi davranarak en az onun kadar düşük bir eğitim kaybını garanti edebilirdi. SGD neden böyle bir çözümü bulmakta başarısız olur ve yapı taşını bunu bulacak biçimde nasıl yeniden tasarlayabiliriz?

<!--en:9a2a4300-->
*Artık ağlar* (ResNet'ler) bu paradoksu aldatıcı derecede basit bir yeniden parametreleme ile çözer. Bir artık blok, her bloktan tam bir çıktı dönüşümünü sıfırdan öğrenmesini istemek yerine girdisine öğrenilmiş bir düzeltme ekler; böylece düzeltmeyi sıfıra çekmek birim dönüşümü anında geri kazandırır. Bu tek kısayol benzeri görülmemiş derinliklerin kilidini açtı: 34 katmanlı yalın bir ağın 18 katmanlı ağın gerisinde kaldığı ImageNet üzerinde, 34 katmanlı bir ResNet 18 katmanlı karşılığını yaklaşık üç yüzde puan geçti ve 152 katmanlı ResNet'ler 2015 ImageNet yarışmasını kazandı.

<!--en:d3cad837-->
Bu bölümde ilk olarak derinliği iç içe fonksiyon sınıfları çerçevesinde ele alıyor ve artık bloğu tasarlıyoruz. Ardından 20 ve 56 katmanlı yalın ve artık ağları yan yana eğiterek bozulma olgusunu doğrudan Fashion-MNIST üzerinde yeniden üretiyor, bozulmanın gözlerimizin önünde ortaya çıkışını ve kayboluşunu izliyoruz. Daha sonra ResNet-18 mimarisini birleştirip eğitiyor ve etkili iki ardılıyla bölümü tamamlıyoruz: eşleştirilmiş maliyette blokları genişletmek için gruplu evrişimler kullanan *ResNeXt* ve öznitelik haritalarını toplamak yerine uç uca birleştiren *DenseNet*.

<!--en:27aff704-->
## Fonksiyon Sınıfları ve Derinlik

<!--en:2398692e-->
Bir mimarinin *fonksiyon sınıfı* olan $\mathcal{F}$ kümesini, yani parametreleri değiştikçe ulaşılabilen girdi-çıktı eşlemeleri kümesini düşünün. Daha büyük bir $\mathcal{F}'$ mimarisinin, $\mathcal{F}$ içindeki en iyi çözüm kadar düşük eğitim kaybına sahip bir çözümü içermesi ne zaman garanti edilir? Sınıflar *iç içe* olduğunda, yani $\mathcal{F} \subseteq \mathcal{F}'$ sağlandığında (:numref:`fig_functionclasses`). $\mathcal{F} \not\subseteq \mathcal{F}'$ ise daha büyük bir sınıf $f^*$ hedefinden uzağa kayabilir.

<!--en:7724569d-->
![Artan büyüklükte fonksiyon sınıfları. Solda sınıflar iç içe değildir: daha büyük bir sınıf daha küçüğünün fonksiyonlarını içermek zorunda değildir ve $f^*$ hedefine yaklaşmayabilir. Sağda her sınıf öncekileri kapsar; dolayısıyla erişilebilir en iyi fonksiyon sınıf büyüdükçe yalnızca iyileşebilir.](../img/functionclasses.svg)

<!--en:9205c011-->
Eklenen katman $f(\mathbf{x}) = \mathbf{x}$ birim dönüşümünü temsil edebildiği sürece yeni bir katman eklemek fonksiyon sınıflarını iç içe kılar. Yalın bir $\mathbf{x} \mapsto \textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x} + \mathbf{b}))$ bloğu negatif olmayan girdilerde birim dönüşümü temsil *edebilir*; dolayısıyla yalın ağlar zaten :numref:`fig_functionclasses` içindeki sağ panelde yer alan iç içe düzende bulunur. Yaşadıkları bozulma bir kapasite yetersizliği değil, bir optimizasyon başarısızlığıdır: SGD düzinelerce doğrusal olmayan katman boyunca birim dönüşümü yaklaşıklamakta zorlanır. Artık blok ise katmanı yeniden parametreleyerek birim dönüşümü artık dal ağırlıklarının sıfırlandığı $g(\mathbf{x}) = 0$ başlangıç noktasına yerleştirir.

<!--en:413d44c4-->
## Artık Bloklar

<!--en:fc8e39f3-->
Bir artık blok (:numref:`fig_residual_block`), doğrudan bir $f(\mathbf{x})$ hedef eşlemesini öğrenmek yerine $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ *artığını* (residual) öğrenir ve girdiyi bir *kısayol* (veya *atlama*) bağlantısı üzerinden geri ekleyerek $\mathbf{x} + g(\mathbf{x})$ çıktısını üretir. Bloğu birim dönüşüme çekmek yalnızca $g$ dalının son katmanını sıfırlamayı gerektirir.

<!--en:9c8f5f4b-->
![Sıradan bir blok (sol panel) $f(\mathbf{x})$ eşlemesini doğrudan öğrenmelidir. Bir artık blok (sağda) $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ artık eşlemesini öğrenir ve girdiyi geri ekler; böylece $f(\mathbf{x}) = \mathbf{x}$ birim dönüşümü $g(\mathbf{x}) = 0$ durumuna karşılık gelir.](../img/arch-residual-concept.svg)

<!--en:b6ceb837-->
Kısayollar gradyanların ilerleyişini de değiştirir. Üst üste dizilmiş $\mathbf{x}_1 = \mathbf{x}_0 + g_1(\mathbf{x}_0)$ ve $\mathbf{x}_2 = \mathbf{x}_1 + g_2(\mathbf{x}_1)$ biçimindeki iki blok için $\partial \mathbf{x}_2 / \partial \mathbf{x}_0 = (\mathbf{I} + \partial g_2 / \partial \mathbf{x}_1)(\mathbf{I} + \partial g_1 / \partial \mathbf{x}_0)$ Jacobi matrisi, $\mathbf{I}$ birim matrisi artı dal terimleri şeklinde açılır; böylece kayıp gradyanları aradaki her ağırlık matrisiyle çarpılmak zorunda kalmadan erken bloklara ulaşır. (Sürekli zaman bakış açısından $\mathbf{x}_{l+1} = \mathbf{x}_l + g_l(\mathbf{x}_l)$, bir $\dot{\mathbf{x}} = g(\mathbf{x}, t)$ adi diferansiyel denkleminin birim adımlı Euler ayrıklaştırmasıdır; bkz. :numref:`sec_mdl-neural-odes-cnf`.)

<!--en:9d828a45-->
Yalın ağların gradyanları sıfırlandığı için bozulduğu sonucuna varmak caziptir. Oysa durum böyle değildir: :citet:`He.Zhang.Ren.ea.2016`, yığın normalleştirmeli yalın ağların her derinlikte sağlıklı gradyan normlarını koruduğunu doğrulamıştır. Başarısız olan şey daha incedir ve sonraki çalışmalar birbirini tamamlayan iki açıklama sunar. Derin bir yalın ağda yakın girdilerdeki gradyanlar derinlik arttıkça korelasyonunu yitirerek beyaz gürültüye benzer hale gelir ve SGD'yi izleyeceği tutarlı bir yönden yoksun bırakır; kısayollar olduğunda ise korelasyon çok daha yavaş sönümlenir :cite:`Balduzzi.Frean.Leary.ea.2017`. Ağırlıklar açısından bakıldığında derin bir yalın ağın kayıp yüzeyi engebeli ve kaotikken, kısayollar minimum noktası çevresinde yüzeyi pürüzsüz tutar :cite:`Li.Xu.Taylor.ea.2018`. Yukarıdaki Jacobi matrisi bunun nedenini açıklar. $L$ blok üzerinden açıldığında $\mathbf{I} + \partial g_l / \partial \mathbf{x}_{l-1}$ çarpanlarının çarpımı $2^L$ yol üzerinden alınan bir toplamdır ve gradyanın büyük kısmı kısa yollar üzerinden akar; dolayısıyla bir ResNet oldukça sığ ağlardan oluşan bir topluluk gibi eğitilir :cite:`Veit.Wilber.Belongie.2016`. Böyle bir topluluktan tek bir bloğu çıkarmak çok az zarar verir; :numref:`sec_training_recipes` içindeki stokastik derinlik bu gerçeği bir düzenlileştiriciye dönüştürür.

<!--en:d7c8289b-->
Somut olarak ResNet'in temel `Residual` bloğu, yığın normalleştirmeli ve ara ReLU'lu ek girdisiz iki adet $3 \times 3$ evrişimi üst üste dizer, $\mathbf{x}$ kısayol girdisini ikinci yığın normalleştirmesinin çıktısına ekler ve son bir ReLU uygular. İkinci yığın normalleştirmede $\gamma = \beta = 0$ seçmek dalı sıfırlar ve negatif olmayan girdilerde $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$ değerini geri verir. Büyük ölçekli eğitim reçeteleri bunu bir ilkleme yöntemi olarak kullanır: her artık dalın son $\gamma$ parametresini 0 değerinden başlatırlar; böylece her blok ilk adımda birim dönüşüm olur ve derin bir ağ, dalları kademeli olarak büyüyen sığ bir ağ gibi eğitime başlar :cite:`Goyal.Dollar.Girshick.ea.2017,He.Zhang.Zhang.ea.2019`. Bizim ağlarımız varsayılan $\gamma = 1$ değeriyle eğitilecek kadar sığ olduğundan bu ayarı koruyoruz. `use_1x1conv=True` veya `strides != 1` kanal genişliğini ya da uzamsal çözünürlüğü değiştirdiğinde, toplama işleminin iyi tanımlı kalması için kısayol kolu adım aralığı eşleştirilmiş bir $1 \times 1$ evrişim ve yığın normalleştirme uygular.

<!--en:6e7fd0da-->
NNX katmanları oluşturulurken girdi kanalı sayısına ihtiyaç duyduğundan JAX `Residual` sınıfı varsayılan değeri `num_channels` olan `in_channels` argümanını alır.

<!--en:a886ef60-->
:numref:`fig_resnet_block` her iki yapılandırmayı da şematize eder; `use_1x1conv=True` geçmek veya 1'den büyük bir adım aralığı belirlemek sağdaki izdüşüm kısayolunu etkinleştirir.

<!--en:a7125e94-->
![ResNet bloğunun iki türevi: girdi ve çıktı şekilleri eşleştiğinde birim kısayollu ve toplama işleminin tanımlı olması için kanalları ve çözünürlüğü ayarlayan kısayol üzerinde $1 \times 1$ evrişim ile yığın normalleştirmeli (sağda).](../img/arch-resnet-block.svg)

<!--en:c74c34c3-->
Çıktı şekillerini doğrulayalım. Eşleşen girdi ve çıktı kanal sayıları ve adım aralığı 1 ile blok `(4, 3, 6, 6)` tensör şeklini korur.

<!--en:30a7a02f-->
`num_channels=6`, `use_1x1conv=True` ve `strides=2` ayarlamak hem yüksekliği hem genişliği yarıya indirirken kanal sayısını iki katına çıkarır; bu yapı aşağıda ResNet mimarisinin 2., 3. ve 4. aşamalarını açan alt örnekleme bloğunun bire bir aynısıdır.

<!--en:186dc197-->
## Yalın ve Artık Ağların Karşılaştırılması

<!--en:ca806a63-->
Bozulma problemini doğrudan Fashion-MNIST üzerinde yeniden üretip artık kısayolların bunu ortadan kaldırışını izleyebilir miyiz? Temiz bir kontrollü deney yürütmek için *yalnızca* kısayol bağlantılarının varlığı veya yokluğu bakımından ayrılan iki ağ ailesi kuruyoruz. :citet:`He.Zhang.Ren.ea.2016` çalışmasındaki CIFAR-10 tasarımını Fashion-MNIST veri kümesinin doğal $28 \times 28$ görüntülerine uyarlamak derin eğitimi hızlı tutar. Bir *yalın blok*, doğrudan toplama bağlantısı olmadan `Residual` yapısını katman katman yansıtır: her birini yığın normalleştirme ve ReLU izleyen iki adet $3 \times 3$ evrişim.

<!--en:cac4eb24-->
Her ağ 16 kanallı bir $3 \times 3$ evrişim, yığın normalleştirme ve ReLU ile başlar; ardından 16, 32 ve 64 kanallı $n$ bloktan oluşan üç aşama gelir (2. ve 3. aşamaların ilk bloğu adım aralığı 2 ile alt örnekleme yapar) ve ağ küresel ortalama ortaklama ile doğrusal bir sınıflandırıcıda sonlanır. Gövdeyi, blok başına iki evrişimi ve doğrusal başlığı saymak toplamda $6n + 2$ katman verir: $n = 3$ için 20 katman ve $n = 9$ için 56 katman. `block` argümanı olarak `plain_block` veya `Residual` geçmek eşleştirilmiş çifti oluşturur. Önceki gibi tüm ağırlıkları He ilklemesiyle (:numref:`subsec_he_init`) ilkliyor ve 0.1 tepe öğrenme oranıyla `d2l.cosine_warmup` (:numref:`sec_alexnet`) kullanarak eğitiyoruz; bu oran :numref:`sec_blocks` içindeki normalleştirmesiz ağları kararsızlaştırmıştı ancak burada her evrişimden sonra gelen yığın normalleştirmesi (:numref:`sec_batch_norm`) sayesinde pürüzsüzce eğitilir.

<!--en:40b85248-->
`init.MSRAPrelu('in', 0)`, MXNet çerçevesinde He ilklemesinin adıdır. Ağ `HybridBlock` yapılarından kurulur ve `hybridize()` onu tek bir çizgeye derler; MXNet bunu operatörleri tek tek çalıştırmaktan birkaç kat daha hızlı yürütür.

<!--en:18c9df80-->
:numref:`sec_lenet` içindeki LeNet örneğinde olduğu gibi, ilk mini yığın tembel katmanların şekillerini sabitledikten sonra Trainer sınıfı modelin `weight_init` metodunu çağırır. Bu metot `Residual` bloklarının içindekiler dahil her evrişim ve tam bağlı katmana He ilklemesi (`kaiming_normal_`) uygular.

<!--en:b98f6e97-->
`VarianceScaling(2.0, 'fan_in', 'untruncated_normal')` He ilklemesidir. Tohum verilmeyen Keras ilkleyicileri tek bir örnek paylaşıldığında değerlerini tekrarladığından her katman kendi örneğini alır; `Residual` da içeride aynısını yapar.

<!--en:4da82e81-->
NNX katmanları ağırlıklarını oluşturuldukları anda çektiğinden `Residual` içindekiler dahil her katman `kernel_init` olarak He ilklemesini (`variance_scaling(2.0, 'fan_in', 'normal')`) alır.

<!--en:26832912-->
Dört yapılandırmanın tamamını (20 ve 56 katmanda yalın ve artık ağlar) 128 yığın boyutuyla beş dönem boyunca eğitiyor ve tüm eğitim geçmişlerini kaydediyoruz.

<!--en:dd7231ea-->
Dört eğitim kaybı eğrisinin tamamını logaritmik bir y-ekseni üzerinde üst üste çizelim (20 katman için mavi, 56 katman için kırmızı; yalın ağlar için kesikli, artık ağlar için düz çizgi).

<!--en:5bed84df-->
Ayrıca 20 ve 56 katmanlı dört yapılandırmanın tamamı için `history` içinde kaydedilen son döneme ait `train_loss` ve `val_acc` değerlerini inceliyoruz.

<!--en:734feddf-->
Bozulma olgusu yalın ağlarda hiçbir kuşkuya yer bırakmayacak biçimde ortaya çıkar. 56 katmanlı yalın ağ, eğitimi 20 katmanlı yalın ağın ~0.20 değerinden daha yüksek olan 0.25–0.30 civarında bir eğitim kaybıyla bitirir ve her dönemde daha sığ ağa ait eğrinin kesin olarak *üzerinde* kalır. Eğitim kaybı daha kötü olduğu için aşırı öğrenme ihtimali elenir. Artık kısayolları açmak sıralamayı tamamen tersine çevirir: 56 katmanlı artık ağ yaklaşık 0.15–0.17 düzeyine inerek 20 katmanlı her iki ağı da (kısayollu veya kısayolsuz 0.19 civarında biterler) geride bırakır. 20 katmanda kısayollar neredeyse fark edilmezken, 56 katmanda fazladan 36 katmanın optimizasyonu engelleyip engellemeyeceğini ya da iyileştirip iyileştirmeyeceğini doğrudan belirler. Bu dört çalıştırma yalnızca derinliği ve kısayol bağlantılarını değiştirdiğinden sorumlu açıkça kısayoldur. Doğrulama doğruluğu bu örüntüyü daha yumuşak biçimde yansıtır: beş dönem sonunda 56 katmanlı yalın ağ %88–90 aralığında geride kalırken diğer üç model %90.5–91.5 çevresinde sıkıca kümelenir.

<!--en:3c0403d7-->
## ResNet-18

<!--en:d43a6c8c-->
### Gövde, Aşamalar ve Başlık

<!--en:35145558-->
Tam ImageNet ölçeğinde ResNet, GoogLeNet'in yerleştirdiği gövde–ana yapı–başlık mimarisini (:numref:`sec_googlenet`) benimser. *Gövde* bölümü adım aralığı 2 olan 64 kanallı bir $7 \times 7$ evrişim, yığın normalleştirme, ReLU ve adım aralığı 2 olan $3 \times 3$ maksimum ortaklama ile açılarak uzamsal boyutları hemen dört kat küçültür. Aşağıda `ResNet.stem` bu başlangıç modülünü kurar.

<!--en:77b9068d-->
*Ana yapı*, her biri sabit bir kanal genişliğinde `num_residuals` adet artık bloğu üst üste dizen dört *aşamadan* oluşur. Gövde girdiyi halihazırda dört kat alt örneklediğinden 1. aşama çözünürlüğünü ve 64 kanalını olduğu gibi korur; izleyen her aşama ise yüksekliği ve genişliği yarıya indirirken kanal sayısını ikiye katlayan adım aralığı 2 olan bir izdüşüm bloğuyla açılır. `stage` metodu böyle bir aşamayı inşa eder.

<!--en:8345e519-->
Modeli tamamlayan *başlık* ise NiN ve GoogLeNet çizgisini izler: küresel ortalama ortaklama ve ardından tek bir doğrusal sınıflandırıcı katmanı. Tıpkı `VGG` sınıfında olduğu gibi `arch` argümanı her aşama için `(num_residuals, num_channels)` ikilisini belirtir, tüm evrişim ve doğrusal ağırlıklar He ilklemesini kullanır ve çıktı katmanındaki tek ek girdi sıfırdan başlar.

<!--en:4b5dad34-->
Dört aşamanın her birine iki artık blok yerleştirmek *ResNet-18* modelini verir: dört aşama $\times$ dört adet $3 \times 3$ evrişim ($1 \times 1$ kısayol izdüşümleri hariç) artı $7 \times 7$ gövde evrişimi ve son doğrusal katman toplamda 18 parametreli katman eder. ResNet-34 aşama başına `(3, 4, 6, 3)` blok kullanırken, daha derin üyeler (ResNet-50, -101 ve -152) üç katmanlı *darboğaz* bloklarına ($1 \times 1 \to 3 \times 3 \to 1 \times 1$) geçer; bunlar aşağıda tanıtılan ResNeXt bloğunun tek gruplu özel durumuyla çakışır. :numref:`fig_resnet18` ResNet-18 mimarisini uçtan uca şematize eder.

<!--en:dbec9ebe-->
![ResNet-18: $7\times 7$ evrişimli bir gövde, 2., 3. ve 4. aşamaların ilk bloğunun çözünürlüğü yarıya indirip kanalları ikiye katladığı ikişer artık blokluk dört aşama ve küresel ortalama ortaklama ile tek bir tam bağlı katmandan oluşan başlık. Şekiller $96 \times 96$ boyutlu bir girdiye aittir.](../img/arch-resnet18.svg)

<!--en:6aafeea6-->
Çözünürlük adım adım düşerken ve kanal genişliği küresel ortalama ortaklamaya doğru genişlerken tek kanallı $96 \times 96$ boyutlu bir görüntünün ResNet-18 boyunca aldığı tensör şekillerini izleyelim.

<!--en:70d292d9-->
### Eğitim

<!--en:ce91f088-->
`ResNet18` modelini eğitmek için önce `configure_optimizers` üzerinden `DeepNet` yapısının kosinüs ısınmalı SGD çizelgesini bağlıyoruz.

<!--en:b890539e-->
Şimdi `ResNet18` modelini $96 \times 96$ boyutuna yeniden ölçeklenmiş Fashion-MNIST üzerinde 128 yığın boyutu ve `lr=0.1` tepe öğrenme oranıyla 10 dönem boyunca eğitiyoruz.

<!--en:9974eeb8-->
`trainer.history['val_acc']` dizisinin son elemanını okumak 10 dönemlik kosinüs çizelgesinin sonundaki doğrulama doğruluğunu verir.

<!--en:c451ee49-->
10 dönem sonunda ResNet-18 yaklaşık %93 doğrulama doğruluğuna ulaşır (son üç dönem boyunca bir puandan az değişir); böylece :numref:`sec_blocks` içindeki çeyrek genişlikli VGG modelini yalnızca dörtte biri kadar parametreyle ve $224 \times 224$ yerine $96 \times 96$ pikselde yakalar. Her zaman olduğu gibi mimarinin, normalleştirmenin ve girdi çözünürlüğünün hep birlikte değiştiği aileler arası tek bir karşılaştırmayı aşırı yorumlamamaya dikkat etmeliyiz; artık bağlantının değerine ilişkin temiz kanıt :numref:`subsec_plain_residual` içindeki eşleştirilmiş 20 ve 56 katman deneyinde yatar.

<!--en:2d188fba-->
Ayrıca klasik bir aşırı öğrenme belirtisine dikkat edin: ResNet-18 ilk birkaç dönemden sonra eğitim kaybını 0.01 değerinin altına indirirken doğrulama kaybı 0.27 civarında düzleşir. 60 000 gri tonlamalı giysi üzerinde eğitilen 11.2 milyon parametreyle eğitim kümesini ezberlemek kolaydır; bu genelleme boşluğunu kapatmak daha güçlü veri artırma ve düzenlileştirme gerektirir ve bunu :numref:`sec_training_recipes` içinde sistematik olarak ele alacağız.

<!--en:6792a7b4-->
## ResNeXt ve DenseNet

<!--en:b73dedb5-->
Artık bağlantılar bir bloğun girdisini *nasıl* ileteceğini belirler: onu bloğun öğrendiği dönüşüme ekleyerek. İki öne çıkan ardıl mimari, kısayol bağlantısı ruhunu korurken bloğun kendisini değiştirir: *ResNeXt* hesaplama maliyetini artırmadan kanal genişliğini büyütmek için bloğun iç evrişimlerini yeniden tasarlarken, *DenseNet* toplamsal kısayolların yerine kanal birleştirme koyar. :numref:`sec_cnn-design` içinde sistematik ağ tasarım uzaylarını incelerken ResNeXt bloğuna yeniden döneceğiz.

<!--en:6c893887-->
### ResNeXt

<!--en:a173d36b-->
Daha geniş katmanlar daha zengin gösterimler öğrenir; ancak $c_\textrm{i}$ kanalı $c_\textrm{o}$ kanala eşleyen standart bir evrişimin maliyeti $c_\textrm{i} c_\textrm{o}$ ile büyüdüğünden (:numref:`sec_channels`), genişliği ikiye katlamak hem ağırlıkları hem de aritmetik işlemleri dört katına çıkarır. *ResNeXt* :cite:`Xie.Girshick.Dollar.ea.2017`, GoogLeNet'in çok dallı Inception fikrini (:numref:`sec_googlenet`) her dalda bire bir aynı topolojinin kullanıldığı tamamen tekbiçimli bir yapıya uyarlar.

<!--en:8c7b6b5b-->
Açıkça ifade etmek gerekirse *gruplu evrişim*, $c_\textrm{i}$ girdi kanalını $c_\textrm{i}/g$ kanallı $g$ ayrık gruba böler ve her grubu bağımsız olarak evriştirip $c_\textrm{o}/g$ çıktı kanalına dönüştürür ($g$ sayısının hem $c_\textrm{i}$ hem de $c_\textrm{o}$ değerini tam böldüğü varsayılır). Her grup $(c_\textrm{i}/g) \times (c_\textrm{o}/g) \times k \times k$ boyutlu bir çekirdek gerektirir; böylece $g$ grubun tamamında toplam parametre ve çarpma-toplama sayısı $g$ çarpanıyla azalarak $c_\textrm{i} c_\textrm{o} k^2$ düzeyinden $c_\textrm{i} c_\textrm{o} k^2 / g$ düzeyine iner. (Pratikte bellek trafiği aritmetikle aynı oranda küçülmediği için gerçek çalışma süresindeki hızlanma genellikle $g$ değerinden küçüktür; bu ayrımı :numref:`sec_efficient_cnns` içinde inceliyoruz.) Tarihsel olarak gruplu evrişimler ilk kez, beş evrişim katmanından üçünü iki GPU'ya sığdırmak üzere iki gruba bölen AlexNet :cite:`Krizhevsky.Sutskever.Hinton.2012` mimarisinde sahneye çıkmıştı.

<!--en:0cdd3ac3-->
Bağımsız gruplar kendi başlarına bilgi alışverişi yapamadığından ResNeXt bloğu (:numref:`fig_resnext_block`), gruplu bir $3 \times 3$ evrişimi iki yoğun $1 \times 1$ evrişimin arasına alır: ilki $c$ girdi kanalını $b$ *darboğaz* kanalına izdüşürür, ikincisi ise tüm gruplar arasında karıştırma yaparak tekrar $c$ kanala izdüşürür. İki $1 \times 1$ katman $2cb$ ağırlık, gruplu $3 \times 3$ katman ise $9b^2/g$ ağırlık kullanır. Alt örnekleme yapılırken adım aralığı 2 olan işlem ilk $1 \times 1$ izdüşüm yerine $3 \times 3$ evrişim üzerinde yer alır ve kısayol kolu `Residual` ile eşleşir.

<!--en:d785bcfb-->
"Eşleştirilmiş maliyette daha geniş" ifadesinin sayısal karşılığını görmek için $2 \cdot 256 \cdot 64 + 9 \cdot 64^2 = 69{,}632$ ağırlık kullanan standart bir ResNet-50 darboğaz bloğunu ($c = 256$, $b = 64$, $g = 1$), :numref:`fig_resnext_block` içindeki $2 \cdot 256 \cdot 128 + 9 \cdot 128^2/32 = 70{,}144$ ağırlık kullanan ResNeXt bloğuyla ($b = 128$, $g = 32$) karşılaştırın: %1'den az ek ağırlık karşılığında iç darboğaz genişliği iki katına çıkar. ImageNet üzerinde bu yalın takas ResNet-50 modelinin ilk-1 hatasını %23.9'dan %22.2'ye düşürür :cite:`Xie.Girshick.Dollar.ea.2017`.

<!--en:b595fbd7-->
![ResNeXt bloğu: gruplar arasında bilgi karıştıran iki $1 \times 1$ evrişim arasında $\mathit{g}$ gruplu bir $3 \times 3$ evrişim. Gösterilen blokta $\mathit{c} = 256$ kanal, $\mathit{b} = 128$ darboğaz kanalı ve dörder kanallı $\mathit{g} = 32$ grup bulunur.](../img/arch-resnext-block.svg)

<!--en:f08337d9-->
Aşağıda `ResNeXtBlock` sınıfı çıktı genişliği `num_channels` ($c$), grup sayısı `groups` ($g$) ve darboğaz oranı `bot_mul` ($b/c$) argümanlarını kabul eder. Tıpkı `Residual` yapısında olduğu gibi `strides=2` geçmek yüksekliği ve genişliği yarıya indirir ve $1 \times 1$ kısayol izdüşümünü otomatik olarak etkinleştirir.

<!--en:ce969008-->
16 gruplu ve `bot_mul=1` ayarlı 32 kanallı bir bloğun girdi tensörü şeklini koruduğunu doğrulayalım.

<!--en:43536b51-->
### DenseNet

<!--en:307785f8-->
Bir artık blok kanal genişliğini sabit tutup eski ve yeni öznitelikleri harmanlayarak çıktısını girdisine toplarken ($\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$), *DenseNet* (yoğun evrişimli ağ) :cite:`Huang.Liu.Van-Der-Maaten.ea.2017` bunun yerine her katmanın çıktısını kanal boyutu boyunca girdisine *uç uca ekler*:

<!--en:88f97c2c-->
burada $[\cdot, \cdot]$ kanal bazlı birleştirmeyi (concatenation) gösterir. Hiçbir bilginin üzerine yazılmaz: $\mathbf{x}_k$, önceki $k$ katmanın tüm çıktılarıyla birlikte özgün blok girdisini de koruyarak bloktaki her katmanı kendisinden önceki her katmana doğrudan bağlar. :numref:`fig_densenet_block` iki katmanlı bir yoğun bloğu gösterir.

<!--en:0759dfd9-->
![İki katmanlı ve büyüme oranı 32 olan yoğun blok. Her katman kendi 32 çıktı kanalını girdisine ekler; böylece 64 kanallı bir girdi önce 96, ardından 128 kanala büyür ve her katman kendisinden önceki tüm katmanların çıktılarını görür.](../img/arch-densenet-block.svg)

<!--en:faec3e00-->
Bir yoğun bloğun içinde her evrişim, aşağıdaki alıştırmalarda ResNet için de incelenen ön aktivasyon sıralamasını (yığın normalleştirme $\to$ ReLU $\to$ ek girdisiz evrişim) benimser. Her katmanın eklediği yeni kanal sayısına (:numref:`fig_densenet_block` içinde 32) *büyüme oranı* (growth rate) denir. Kanal genişliği her yoğun blok içinde doğrusal büyüdüğünden DenseNet ardışık bloklar arasına bir *geçiş katmanı* yerleştirir: kanal sayısını sıkıştırmak için $1 \times 1$ evrişim ve yükseklik ile genişliği yarıya indirmek için adım aralığı 2 olan ortalama ortaklama uygular. Tam bir DenseNet, ResNet-18'in dört aşamasını yansıtacak biçimde geçiş katmanlarıyla ayrılmış dört yoğun bloğu üst üste dizer (Alıştırma :exref:`ex_resnet-densenet` böyle bir ağın kurulumunu ve eğitimini adım adım yürütür).

<!--en:4ef70d83-->
DenseNet daha az parametre kullanarak ResNet'in ImageNet doğruluğunu yakaladı; yazarları bu başarıyı kapsamlı öznitelik yeniden kullanımına bağladı. Bununla birlikte pratikteki dezavantajı aktivasyon belleğidir. *Farklı* öznitelik haritalarının sayısı blok derinliğiyle doğrusal büyüse de, doğrudan bir gerçekleştirim her katmanda daha geniş yeni bir birleştirilmiş tensör (ve onun normalleştirilmiş kopyasını) ayırıp geri yayılım için önbelleğe alır; özel gerçekleştirimler geri geçiş sırasında ara tensörleri yeniden hesaplamadığı sürece bellek kullanımı derinlikle *karesel* ölçeklenir :cite:`pleiss2017memory`. Toplamsal artık kısayollar bu bellek ek yükünden tamamen kaçınır; toplamsal atlama bağlantılarının derin öğrenme genelinde evrensel varsayılan haline gelmesinin başlıca nedenlerinden biri budur.

<!--en:c29e608b-->
Yine de birleştirmeli atlama bağlantıları önemli bir mimari ailede merkezi rolünü korur: görüntüyü aşama aşama alt örnekleyip ardından tekrar tam çözünürlüğe üst örnekleyen ve her üst örneklenmiş öznitelik haritasını kodlayıcı yolundaki eşleşen yüksek çözünürlüklü haritayla birleştiren görüntü bölütleme amaçlı *U-Net* :cite:`Ronneberger.Fischer.Brox.2015`. Birleştirme her katmanda değil her uzamsal ölçekte yalnızca bir kez yapıldığından bellek kullanımı makul kalır; aynı U-Net omurgası daha sonra modern görüntü difüzyon modellerine de güç vermiştir (:numref:`sec_diffusion-images`).

<!--en:30ac03ff-->
## Özet

<!--en:6208eea3-->
Şaşırtıcı biçimde, yığın normalleştirmeli yalın bir ağda daha fazla katmanı üst üste dizmek, daha derin mimarinin fonksiyon sınıfı daha sığ olanı kesin olarak kapsadığı halde sığ bir modele kıyasla eğitim kaybını *artırabilir*. Artık bloklar $\mathbf{x} + g(\mathbf{x})$ biçiminde toplamsal bir düzeltme öğrenerek bu bozulma problemini çözer: birim dönüşüm artık $g = 0$ noktasında oturur ve derinlik büyüdükçe kısayol gradyanları tutarlı, kayıp yüzeyini ise pürüzsüz tutar. Fashion-MNIST üzerinde 56 katmanlı yalın bir ağ 20 katmanlı ağdan daha kötü eğitilirken, artık kısayollarla 56 katmanlı model daha iyi eğitilir. Yığın normalleştirmeyle dört aşama halinde düzenlenen artık bloklar ResNet-18 modelini verir (Fashion-MNIST üzerinde 10 dönemde ~%93 doğrulama doğruluğu) ve 150 katmanın ötesine temizce ölçeklenir. ResNeXt gruplu evrişimler yoluyla eşleştirilmiş maliyette darboğaz bloklarını genişletirken, DenseNet daha yüksek bellek maliyeti karşılığında toplamsal kısayolları öznitelik birleştirmeyle takas eder. Artık bağlantılar o zamandan bu yana :numref:`chap_transformers` içindeki Transformer modelleri dahil hemen her modern mimarinin vazgeçilmez omurgası haline gelmiştir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:1cfa2051-->
1. **Inception ve artık blok karşılaştırması.** GoogLeNet mimarisinin `arch` yapısında (:numref:`sec_googlenet`) orta aşamanın ikinci bloğu $c_1 = 160$, $c_2 = (112, 224)$, $c_3 = (24, 64)$ ve $c_4 = 64$ dal genişlikleriyle 512 girdi kanalını 512 çıktı kanalına eşler. Bunu birim kısayollu 512 kanallı bir `Residual` bloğuyla karşılaştırın:
    1. Her iki bloğun evrişim ağırlıklarını ve çıktı pikseli başına çarpma-toplama sayılarını hesaplayın (ek girdileri ve yığın normalleştirme parametrelerini yok sayarak).
    1. Dalı sıfır çıktısı üreten bir `Residual` bloğu negatif olmayan girdilerde (blok bir ReLU'yu izlediğinde sağlanır) birim dönüşümü hesaplar; `conv2` sıfırlandığında `bn2` katmanının eğitim ve kestirim kiplerinde ne ürettiğini kontrol edin ve hangi `bn2` parametrelerinin bloğu her iki kipte de tam birim dönüşüm yaptığını belirtin. Herhangi bir parametre seçimi dört dallı Inception bloğunun negatif olmayan girdilerde birim dönüşüm hesaplamasını sağlayabilir mi?

<!--en:3d66c141-->
1. **Ön aktivasyon sıralaması.** :citet:`He.Zhang.Ren.ea.2016*1` yığın normalleştirmeyi ve ReLU'yu her evrişimin *önüne* taşıdı ($\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$) ve toplama sonrası ReLU'yu kaldırdı; böylece her blok dokunulmamış bir birim dönüşüm otoyoluyla $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$ hesaplar (:numref:`sec_densenet` içindeki DenseNet bloklarında kullanılan sıralamanın aynısı).
    1. Üst üste dizilmiş $K$ adet ön aktivasyon bloğu için $\mathbf{x}_K$ çıktısını $\mathbf{x}_0$ ve dal çıktıları cinsinden ifade edin; $\partial \mathbf{x}_K / \partial \mathbf{x}_0$ Jacobi matrisinin toplamsal bir terim olarak tam $\mathbf{I}$ birim matrisini içerdiğini gösterin.
    1. Her biri toplamadan sonra ReLU uygulayan standart son aktivasyonlu $K$ adet `Residual` bloğunda $\partial \mathbf{x}_K / \partial \mathbf{x}_0$ içindeki $\mathbf{I}$ matrisinin yerini hangi çarpan alır?

<!--en:75ba313b-->
1. [code] **Yalın ağların gradyanları.** ● :citet:`He.Zhang.Ren.ea.2016`, yığın normalleştirmeli yalın ağların derinlikle bozulmalarına karşın kaybolan gradyan sorunu yaşamadığını belirtmiştir. Bunu :numref:`subsec_plain_residual` içindeki 20 ve 56 katmanlı dört ağ üzerinde doğrulayın:
    1. İlkleme anında ve 1 dönemlik eğitimden sonra tek bir mini yığın üzerinde kayıp gradyanını hesaplayın ve dört ağın tamamı için her evrişim katmanının ağırlık gradyanına ait Frobenius normunu katman indeksine karşı çizin. 56 katmanlı yalın ağın gradyanları girdiye doğru sıfırlanıyor mu?
    1. 56 katmanlı yalın ağı 5 yerine 20 dönem boyunca eğitin. Eğitim kaybı 20 katmanlı yalın ağı yakalıyor mu?

<!--en:c8b7e14f-->
1. [code] **ResNet-34 ve ResNet-50 darboğazları.** ● :citet:`He.Zhang.Ren.ea.2016` çalışmasındaki Tablo 1, aşama derinliklerine ve blok türüne göre ResNet-18'den ResNet-152'ye kadar olan modelleri tanımlar.
    1. `ResNet` sınıfını kullanarak ResNet-34 (`arch=((3, 64), (4, 128), (6, 256), (3, 512))`) kurun ve parametre sayısını `ResNet18` ile karşılaştırın.
    1. ResNet-50, `(256, 512, 1024, 2048)` biçimindeki $4\times$ daha geniş aşama çıktılarında iki katmanlı `Residual` bloğunu üç katmanlı bir darboğaz bloğuyla (genişliği $4\times$ daraltan $1 \times 1$, ardından $3 \times 3$ ve genişliği geri yükleyen $1 \times 1$; `groups=1, bot_mul=0.25` ile `ResNeXtBlock` tarafından gerçekleştirilir) değiştirir. $4c$ genişliğindeki bir ResNet-50 darboğaz bloğunun parametre sayısını ve çarpma-toplamalarını $c$ genişliğindeki bir ResNet-34 `Residual` bloğuyla karşılaştırın; ardından ResNet-50 kurmak üzere `ResNet` alt sınıfında `stage` metodunu ezin ve toplam parametre sayısını doğrulayın.

<!--en:0bb65924-->
1. [code] **ResNet-D alt örnekleme kısayolu.** Adım aralığı 2 olan bir `Residual` bloğunda, adım aralığı 2 olan $1 \times 1$ kısayol evrişimi her dört uzamsal konumdan yalnızca birini örnekleyip diğer üçünü atar. :citet:`He.Zhang.Zhang.ea.2019` bunun yerine adım aralığı 2 olan $2 \times 2$ ortalama ortaklama ve ardından adım aralığı 1 olan bir $1 \times 1$ evrişim ile yığın normalleştirme koyar. Bu ResNet-D kısayolunu `Residual` alt sınıfında gerçekleştirin, çıktı şekillerini ve parametre sayılarını değiştirmediğini onaylayın ve birkaç çalıştırma üzerinden 10 dönemlik Fashion-MNIST doğrulama doğruluğunu `ResNet18` ile karşılaştırın.

<!--en:9e4e8c78-->
1. [code] **Ön aktivasyonlu ResNet-18.** ● :citet:`He.Zhang.Ren.ea.2016*1` makalesindeki ön aktivasyon bloğunu `Residual` sınıfının bir türevi olarak gerçekleştirin, bunu üst üste dizmek için `ResNet` alt sınıfında `stage` metodunu ezin ve eğitim eğrisini `ResNet18` ile karşılaştırın.

<!--en:fecf63c0-->
1. [code] **DenseNet.** ● :numref:`sec_densenet` içindeki DenseNet modelini kurup eğitin, ardından parametrelerinin ve aktivasyon belleğinin hesabını çıkarın.
    1. `num_convs` adet $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{3\times 3}\text{ without bias})$ birimi uygulayan ve `growth_rate` kanallık her çıktıyı kanal ekseni boyunca girdisine birleştiren bir `DenseBlock` ile birlikte bir $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{1\times 1}\text{ without bias} \to \textrm{AvgPool}_{2\times 2, s=2})$ geçiş katmanı gerçekleştirin. 3 kanallı bir girdi üzerinde 2 evrişimli ve büyüme oranı 10 olan bir yoğun bloğun $3 + 10 + 10 = 23$ kanal döndürdüğünü, 10 kanallı bir geçiş katmanının ise yüksekliği ve genişliği yarıya indirirken bunları 10 kanala düşürdüğünü doğrulayın.
    1. `ResNet` gövdesinden, her biri büyüme oranı 32 olan 4 evrişimli dört yoğun bloktan, ardışık yoğun bloklar arasında kanalları yarıya indiren geçiş katmanlarından ve `ResNet` başlığından önceki $\textrm{BN} \to \textrm{ReLU}$ adımlarından bir DenseNet birleştirin. $96 \times 96$ Fashion-MNIST üzerinde eğitin ve parametre sayısını, doğrulama doğruluğunu ve dönem başına süresini `ResNet18` ile karşılaştırın.
    1. $c$ kanallı bir girdi üzerinde her biri $r$ kanal üreten $n$ evrişimli bir yoğun bloğu, sabit $c$ genişlikli $n$ adet `Residual` bloğuyla karşılaştırın. Geri geçiş için birleştirilmiş her girdi tensörünü saklayan saf bir gerçekleştirimde $i$. evrişim kaç kanal tüketir ve $i = 1, \ldots, n$ üzerinden bunların toplamı nedir? $c = 64, r = 32, n = 6$ için bu toplamı $n$ artık bloğun sakladığı $2nc$ kanalla ve :citet:`pleiss2017memory` yönteminin sakladığı $c + nr$ ayrık kanalla karşılaştırın.
   :exlabel:`ex_resnet-densenet`

<!--en:a60bc53b-->
[Tartışmalar](https://d2l.discourse.group/t/85)

<!--en:3813142b-->
[Tartışmalar](https://d2l.discourse.group/t/86)

<!--en:8ff75b28-->
[Tartışmalar](https://d2l.discourse.group/t/8737)

<!--en:21ad2648-->
[Tartışmalar](https://d2l.discourse.group/t/18006)

<!--en:b6e21988-->
Artık Ağlar: ResNet, ResNeXt ve DenseNet<br>**bozulma paradoksu · iç içe fonksiyon sınıfları · toplamsal kısayollar · ResNet-18 · gruplu evrişimler ve birleştirme**

<!--en:2270986f-->
::: {.slide title="Derin Yalın Ağlarda Bozulma Paradoksu"}

<!--en:0156804f-->
[Motivasyon ve Optimizasyon Bilmecesi]{.kicker}

<!--en:2fdab455-->
- **Daha derin yalın ağlar eğitim verisine daha kötü uyar:** 56 katmanlı yalın bir evrişimli ağ, eğitimi 20 katmanlı yalın bir ağdan ($0.20$) daha yüksek *eğitim* kaybıyla ($\approx 0.28$) tamamlar; bu da aşırı öğrenmeyi dışlar.

<!--en:0abde548-->
- **Yapıcı varlık ispatı:** 20 katmanlı ağı kopyalayıp kalan 36 katmanı $f(\mathbf{x}) = \mathbf{x}$ birim dönüşümüne ayarlamak $\le 0.20$ kayıplı daha derin bir çözümün var olduğunu kanıtlar; yalnızca SGD yalın doğrusal olmayan katmanlar boyunca $f(\mathbf{x}) = \mathbf{x}$ eşlemesini yaklaşıklamakta başarısız olur.

<!--en:312c253c-->
::: {.slide title="İç İçe Fonksiyon Sınıfları Monoton İyileşmeyi Garanti Eder"}

<!--en:5e8a4952-->
[Kuramsal Çerçeve]{.kicker}

<!--en:d926bdde-->
Bir $f^*$ hedef eşlemesini yaklaşıklamaya çalışan $\mathcal{F}_1, \mathcal{F}_2, \ldots, \mathcal{F}_K$ model aileleri dizisini ele alalım:

<!--en:148e4bc2-->
- **İç içe olmayan sınıflar ($\mathcal{F} \not\subseteq \mathcal{F}'$):** Mevcut eşlemeleri korumadan bir katmanı büyütmek tüm sınıfı $f^*$ hedefinden uzağa kaydırabilir.

<!--en:e5cc70df-->
- **İç içe sınıflar ($\mathcal{F} \subseteq \mathcal{F}'$):** Ulaşılabilir en iyi kaybın derinlikle asla kötüleşmemesini garanti eder:
  $$\mathcal{F} \subseteq \mathcal{F}' \implies \min_{f \in \mathcal{F}'} L(f) \le \min_{f \in \mathcal{F}} L(f)$$

<!--en:87f897b9-->
- **Optimizasyon boşluğu:** Yalın bir $\textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x}))$ katmanı $\mathbf{x} \ge 0$ üzerinde $\mathbf{x}$ değerini temsil *edebilir*, yani yalın sınıflar kuramsal olarak iç içedir; ancak birim dönüşüm SGD'nin ulaşamadığı elverişsiz bir iç ağırlık yapılandırmasında oturur.

<!--en:6d68295f-->
::: {.slide title="Artık Bloklar: Birim Dönüşüme Düzeltmeler Öğrenme"}

<!--en:836521cf-->
[Artık Blok]{.kicker}

<!--en:352c74d5-->
Bir artık blok, üst üste dizilmiş bloğu doğrudan istenen $f(\mathbf{x})$ eşlemesini parametrelemeye zorlamak yerine $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ *artık* düzeltmesini öğrenir ve girdiyi bir kısayol bağlantısıyla geri ekler:

<!--en:cba7621a-->
- **Birim dönüşüm başlangıç noktasında oturur ($g(\mathbf{x}) = \mathbf{0}$):**
  $$f(\mathbf{x}) = \mathbf{x} + g(\mathbf{x})$$

<!--en:19a9f8bd-->
- **Bloğu birim dönüşüme çekmek çok kolaydır:** Bloğun dönüşümünü $\mathbf{x}$ yapısına çekmek yalnızca $g$ artık dalının ağırlıklarını (veya son BatchNorm ölçeği $\gamma_2, \beta_2$ değerlerini) sıfıra itmeyi gerektirir.

<!--en:f107f1ae-->
- **Birim dönüşüm çevresinde ön koşullandırma:** $g(\mathbf{x}) \neq \mathbf{0}$ olduğunda bile $\mathbf{x}$ çevresinde küçük tedirgeme iyileştirmeleri öğrenmek, birim dönüşüme yakın tam bir koordinat dönüşümünü sıfırdan öğrenmekten çok daha iyi koşullandırılmıştır.

<!--en:ede30e22-->
::: {.slide title="Derinlik Boyunca Birim Gradyan Otoyolu"}

<!--en:45a1a20f-->
[Geriye Doğru Jacobi Analizi]{.kicker}

<!--en:958253b1-->
- **Toplamsal birim matris $\mathbf{I}$:** $\mathbf{x}_L = \mathbf{x}_\ell + \sum g_k$ açılımını yaparak üst katmanlardan gelen $\partial L / \partial \mathbf{x}_L$ gradyanlarını aradaki ağırlık matrisleriyle çarpmadan doğrudan erken $\mathbf{x}_\ell$ katmanlarına yönlendirir.

<!--en:dbc5ca70-->
::: {.slide title="Birim ve 1×1 İzdüşüm Kısayolları"}

<!--en:c92c7fa9-->
[Blok Topolojisi]{.kicker}

<!--en:5d018d98-->
ResNet'in temel `Residual` bloğu yığın normalleştirmeli ek girdisiz iki adet $3\times 3$ evrişimi üst üste dizer, ikinci ReLU öncesinde kısayolu ekler ve boyutlar değiştiğinde bir $1\times 1$ izdüşüm kullanır:

<!--en:e249fb2e-->
- **Birim kısayol (solda, aynı şekil):** $c_{\textrm{o}} = c_{\textrm{i}}$ ve adım aralığı $s = 1$ olduğunda $\mathbf{x}$ **sıfır ek parametreyle** doğrudan toplanır.

<!--en:d69c0764-->
- **İzdüşüm kısayolu (sağda, alt örnekleme):** $c_{\textrm{o}} \neq c_{\textrm{i}}$ veya adım aralığı $s = 2$ olduğunda, adım aralığı $s$ olan bir $1\times 1$ evrişim + BatchNorm uzamsal boyutu ve kanal genişliğini eşleştirmek üzere $\mathbf{x}$ girdisini izdüşürür.

<!--en:878951c7-->
- **Sıfır dal koşulu:** İkinci BatchNorm katmanında $\gamma_2 = \beta_2 = 0$ ayarlamak hem eğitim hem değerlendirme kiplerinde artık dalı sıfırlayarak $\mathbf{x} \ge 0$ için $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$ değerini geri verir.

<!--en:b75c468c-->
::: {.slide title="Artık Bloğun Gerçekleştirimi" except="jax"}

<!--en:a4fbb6b9-->
[Kod Gerçekleştirimi]{.kicker}

<!--en:7238f9e5-->
`use_1x1conv` veya `strides != 1` ayarlamak `conv3` + `bn3` ile kurulan $1\times 1$ izdüşüm kısayolunu etkinleştirir:

<!--en:cb5c1623-->
::: {.slide title="Artık Bloğun Gerçekleştirimi: Evrişimler" only="jax"}

<!--en:a4fbb6b9-2-->
[Kod Gerçekleştirimi]{.kicker}

<!--en:7238f9e5-2-->
`use_1x1conv` veya `strides != 1` ayarlamak `conv3` + `bn3` ile kurulan $1\times 1$ izdüşüm kısayolunu etkinleştirir:

<!--en:376dc88d-->
::: {.slide title="Artık Bloğun Gerçekleştirimi: Kısayol ve İleri Geçiş" only="jax"}

<!--en:fd54fe25-->
::: {.slide title="Şekil Korunumunu ve Adım Aralığı 2 Alt Örneklemeyi Doğrulama"}

<!--en:b1e57915-->
[Blok Şekil Kontrolleri]{.kicker}

<!--en:f80f8026-->
::: {.slide title="Kontrollü Test: 20 ve 56 Katmanlı Yalın ve Artık Ağlar"}

<!--en:609d293c-->
[Bozulmayı Yeniden Üretme]{.kicker}

<!--en:a6240732-->
$28\times 28$ Fashion-MNIST üzerinde bozulmayı temizce sınamak için `DeepNet` ($6n+2$ katman: 16 kanallı $3\times 3$ gövde, 16, 32, 64 genişliklerinde $n$ blokluk üç aşama ve ortaklamalı doğrusal başlık) kuruyor ve $n=3$ (20 katman) ile $n=9$ (56 katman) değerlerinde `plain_block` ile `Residual` yapılarını karşılaştırıyoruz:

<!--en:9489ec14-->
- **Yalın ağlar bozulur ($56 > 20$ kayıp):** 56 katmanlı yalın ağ (kırmızı kesikli) her dönemde 20 katmanlı yalın ağın (mavi kesikli çizgi) kesin olarak *üzerinde* kalarak **$0.20$ karşısında $0.25\text{--}0.30$** eğitim kaybıyla biter.

<!--en:4b933554-->
- **Artık kısayollar sıralamayı tersine çevirir ($56 < 20$ kayıp):** Ana yapıya tek bir ek parametre bile katmadan kısayol eklemek 56 katmanlı ResNet modelini (kırmızı düz) **$0.15\text{--}0.17$** düzeyine indirerek 20 katmanlı her iki modeli de ($\approx 0.19$) geçmesini sağlar.

<!--en:bd41cc28-->
::: {.slide title="ResNet-18 Mimarisi: Gövde, Dört Aşama, Ortaklamalı Başlık"}

<!--en:1cb9acb5-->
[ResNet-18 Mimarisi]{.kicker}

<!--en:4d7d3831-->
Tam ölçekte ResNet, dört artık aşamayı GoogLeNet'in gövde–ana yapı–başlık şablonu içine yerleştirir:

<!--en:cb9e0c1b-->
- **4× alt örneklemeli gövde (1 ağırlık katmanı):** 64 kanallı $7\times 7$ adım aralığı 2 evrişim ($p=3$) + BatchNorm + ReLU + $3\times 3$ adım aralığı 2 maksimum ortaklama ($p=1$), $96\times 96 \to 24\times 24$ eşlemesini yapar.

<!--en:7402d91d-->
- **Dört artık aşama (16 ağırlık katmanı):** Her aşama $(64, 128, 256, 512)$ genişliklerinde 2 adet `Residual` bloğunu üst üste dizer. 1. aşama $24\times 24$ boyutunu korur; 2–4. aşamalar adım aralığı 2 olan izdüşüm bloğuyla açılır ($24$ $\to$ $12$ $\to$ $6$ $\to$ $3$).

<!--en:f029ef7a-->
- **Ortaklamalı başlık (1 ağırlık katmanı):** Küresel ortalama ortaklama + $512 \to 10$ doğrusal katman ($1 + 16 + 1 = 18$ katman, **11.18M parametre**).

<!--en:9bfa17c0-->
::: {.slide title="ResNet-18 İçinde Aşama Kurulumu ve Şekil İzleme" layout="tall-output"}

<!--en:a1b2534c-->
[Aşama Şablonu ve Şekiller]{.kicker}

<!--en:d50d524c-->
`ResNet.stage` içinde 2., 3. ve 4. aşamaların ilk bloğu (`not first_block`) kanalları ikiye katlarken yüksekliği ve genişliği yarıya indirir:

<!--en:906819fe-->
::: {.slide title="Fashion-MNIST Üzerinde ResNet-18 Eğitimi"}

<!--en:3078e51d-->
[Deneysel Kanıt]{.kicker}

<!--en:e48c6213-->
Her evrişimi yığın normalleştirme izlediğinden ResNet-18, $96\times 96$ Fashion-MNIST üzerinde 10 dönem boyunca $\eta_0 = 0.1$ tepe öğrenme oranında güvenilir biçimde eğitilir:

<!--en:653412df-->
- **VGG'den $4\times$ daha az ağırlıkla yüksek doğruluk:** $11.2\text{M}$ parametreyle ($96\times 96$ çözünürlükte $319\text{M}$ çarpma-toplama) **$\approx 93\%$** doğrulama doğruluğuna ulaşarak çeyrek genişlikli VGG ($224\times 224$ çözünürlükte $43.1\text{M}$ parametre) ile eşleşir.

<!--en:de20ae78-->
- **Modern düzenlileştirme olmadan ezberleme boşluğu:** ResNet-18 eğitim kaybını $0.01$ altına indirirken doğrulama kaybı $0.27$ yakınında düzleşir; bu durum §{sec_training_recipes} içindeki veri artırma ve düzenlileştirme reçetelerine zemin hazırlar.

<!--en:3f3fd74a-->
::: {.slide title="ResNeXt: Gruplu Evrişimlerle Daha Geniş Darboğazlar"}

<!--en:ce700238-->
[ResNeXt ve Kardinalite]{.kicker}

<!--en:fb7cd37a-->
Kanal genişliğini ikiye katlamak yoğun evrişim maliyetini dört katına çıkarır ($c_{\textrm{i}} c_{\textrm{o}} k^2$). *ResNeXt* (Xie vd., 2017), $3\times 3$ evrişimi $g$ bağımsız gruba bölerek eşleştirilmiş maliyette iç darboğazı genişletir:

<!--en:63b8636d-->
- **Gruplu $3\times 3$ tasarrufu:** $b$ darboğaz kanalını $b/g$ kanallı $g$ gruba bölmek $3\times 3$ ağırlıklarını $g$ çarpanıyla azaltarak $9b^2$ değerinden $9(b/g)^2 \cdot g = 9b^2/g$ düzeyine indirir.

<!--en:dbeabe0f-->
- **Tam bağlantılı $1\times 1$ karıştırma:** Gruplarsın her blokta bilgi alışverişi yapması için gruplu $3\times 3$ katmanı iki yoğun $1\times 1$ evrişim ($c \to b$ ve $b \to c$, $2cb$ ağırlık maliyetli) arasına alır.

<!--en:60e6ed72-->
- **Eşleştirilmiş maliyette daha geniş yapı:** ResNet-50 ($c=256, b=64, g=1$) $2(256)(64) + 9(64^2) = 69{,}632$ ağırlık kullanır; ResNeXt-50 ($b=128, g=32$) $2(256)(128) + 9(128^2)/32 = 70{,}144$ ağırlıkla (+%0.7) darboğaz genişliğini $128$ değerine ikiye katlayarak ImageNet ilk-1 hatasını **%23.9'dan %22.2'ye** indirir.

<!--en:498b2b8d-->
::: {.slide title="ResNeXt Bloğunun Gerçekleştirimi" except="jax,tensorflow"}

<!--en:9b7d005a-->
[ResNeXt Kodu]{.kicker}

<!--en:3a085d5d-->
`ResNeXtBlock`, `Residual` yapısını ve ResNet-50 darboğazını yeniden kullanılabilir tek bir modülde genelleştirir:

<!--en:ab635393-->
::: {.slide title="ResNeXt Bloğunun Gerçekleştirimi: Evrişimler" only="jax"}

<!--en:9b7d005a-2-->
[ResNeXt Kodu]{.kicker}

<!--en:3a085d5d-2-->
`ResNeXtBlock`, `Residual` yapısını ve ResNet-50 darboğazını yeniden kullanılabilir tek bir modülde genelleştirir:

<!--en:ff43aa48-->
::: {.slide title="ResNeXt Bloğunun Gerçekleştirimi: Kısayol ve İleri Geçiş" only="jax"}

<!--en:9bbd7673-->
::: {.slide title="ResNeXt Bloğunun Gerçekleştirimi: Evrişimler" only="tensorflow"}

<!--en:9b7d005a-3-->
[ResNeXt Kodu]{.kicker}

<!--en:3a085d5d-3-->
`ResNeXtBlock`, `Residual` yapısını ve ResNet-50 darboğazını yeniden kullanılabilir tek bir modülde genelleştirir:

<!--en:f2c5645c-->
::: {.slide title="ResNeXt Bloğunun Gerçekleştirimi: Kısayol ve İleri Geçiş" only="tensorflow"}

<!--en:d23096d6-->
::: {.slide title="DenseNet: Birleştirme ve Karesel Aktivasyon Belleği"}

<!--en:f60f1971-->
[DenseNet ve Atlama Topolojileri]{.kicker}

<!--en:8cd321fd-->
$\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$ toplamı yerine *DenseNet* (Huang vd., 2017), her katmanın *büyüme oranı* $r$ kanallık çıktısını önceki tüm öznitelik haritalarının üzerine birleştirir:

<!--en:7394b097-->
- **Açık öznitelik yeniden kullanımı:**
  $$\mathbf{x}_k = [\mathbf{x}_{k-1},\; f_k(\mathbf{x}_{k-1})]$$
  $c$ kanallı bir girdi üzerinde $n$ katmandan sonra tensör $c + n r$ kanala ulaşır ve geçiş katmanları ($1\times 1$ evrişim + $2\times 2$ ortalama ortaklama) yoğun bloklar arasında genişliği sıkıştırır.

<!--en:074c3fd7-->
- **Toplamsal kısayollar pratikte neden kazandı (bellek tuzağı):** Saf bir DenseNet geri yayılım için her $i=1,\ldots,n$ katmanında $c + (i-1)r$ genişlikli yeni bir birleştirilmiş tampon ayırarak $\sum_{i=1}^n (c + (i-1)r) = nc + \frac{n(n-1)}{2}r = \Theta(n^2 r)$ aktivasyon belleği tüketir (örneğin $n=24, c=64, r=32$ için ResNet'in $3{,}072$ kanalına karşılık $10{,}368$ kanal).

<!--en:939e954f-->
::: {.slide title="Ön Aktivasyonlu ResNet Modelleri ve U-Net Atlama Bağlantıları"}

<!--en:274d47c8-->
[Türevler ve Uzantılar]{.kicker}

<!--en:80eceb16-->
- **Ön aktivasyonlu ResNet (He vd., 2016b):** $\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$ sırasını $g(\mathbf{x})$ içine taşır ve keyfi derinlik boyunca tam $\mathbf{I}$ Jacobi matrisi elde etmek için toplama sonrası ReLU'yu kaldırır.

<!--en:c258091b-->
- **ResNet-D kısayolu (He vd., 2019):** Adım aralığı 1 olan $1 \times 1$ evrişimden önce $2 \times 2$ adım aralığı 2 AvgPool ekleyerek piksellerin %25 yerine %100 oranında örneklenmesini sağlar.

<!--en:207e858a-->
::: {.slide title="Kavram Kontrolü: Kısayollar, ResNeXt Maliyeti ve DenseNet Belleği"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:475a3a2c-->
Şu üç tasarım hesabını çözün:

<!--en:2d7fb78f-->
1. **Adım aralığı 2 kısayol tuzağı (ResNet-D):** $24\times 24$ boyutlu bir öznitelik haritası üzerindeki adım aralığı 2 olan bir `Residual` bloğunda `conv3`, adım aralığı 2 olan bir $1\times 1$ evrişimdir. `conv3` gerçekte $24\times 24$ girdi uzamsal konumlarının ne kadarını okur ve ResNet-D bunu nasıl düzeltir?

<!--en:25b2759a-->
2. **ResNet-50 ve ResNeXt-50 blok FLOP karşılaştırması:** $c = 512$ için bir ResNet-50 darboğazı ($b = 128, g = 1$) ile bir ResNeXt-50 bloğundaki ($b = 256, g = 32$) parametre sayılarının neredeyse özdeş olduğunu doğrulayın.

<!--en:24782c56-->
3. **DenseNet kanal büyümesi:** Bir yoğun blok $c = 64$ kanal alır ve büyüme oranı $r = 32$ ile $n = 4$ katman çalıştırır. Kaç çıktı kanalı üretilir ve 4 evrişimin tamamında toplam kaç girdi kanalı okunur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:17dd4b9e-->
1. Adım aralığı 2 olan bir $1\times 1$ çekirdek yalnızca çift indeksli satır ve sütunları, yani **uzamsal piksellerin $1/4$ (%25) kadarını** örnekleyip kalan $75\%$ kısmı atar. ResNet-D tüm pikseller katkı versin diye adım aralığı 1 olan $1\times 1$ evrişimin önüne parametresiz bir $2\times 2$ adım aralığı 2 ortalama ortaklama katmanı ekler.

<!--en:f2aecbad-->
2. **ResNet-50:** $2(512)(128) + 9(128^2) = 131{,}072 + 147{,}456 = 278{,}528$ ağırlık. **ResNeXt-50:** $2(512)(256) + 9(256^2)/32 = 262{,}144 + 18{,}432 = 280{,}576$ ağırlık ($2\times$ darboğaz genişliği için $<0.8\%$ fark).

<!--en:c55fdc02-->
3. Çıktı genişliği $64 + 4(32) = 192$ kanaldır. 4 katman toplamda $64 + 96 + 128 + 160 = 448$ birleştirilmiş girdi kanalı okur.

<!--en:3f4e4f9a-->
::: {.slide title="Özet: Artık Ağlar Üzerine Temel Çıkarımlar"}

<!--en:d018528e-->
[Özet]{.kicker}

<!--en:277a8607-->
- **ResNet ($\mathbf{x} + g(\mathbf{x})$):** Birim dönüşümü $g=0$ noktasına yerleştirir ($\mathcal{F} \subseteq \mathcal{F}'$) ve $O(n \cdot c)$ aktivasyon belleğiyle derin yalın ağ bozulmasını giderir.

<!--en:08978f77-->
- **ResNeXt ($g$ grup):** $3 \times 3$ ağırlıklarını $9b^2/g$ değerine indirerek eşleştirilmiş FLOP bütçesinde $b$ darboğaz genişliğini ikiye katlar.

<!--en:7fab2417-->
- **DenseNet ($[\mathbf{x}, f(\mathbf{x})]$):** $O(n^2 r)$ saf aktivasyon belleği karşılığında $r$ büyüme oranıyla öznitelikleri uç uca birleştirir.
