<!--en:7902ddfd-->
# İleri Okuma

<!--en:c6951c42-->
Bu bölüm, bu kısımdaki yöntemleri genişleten temel ders kitaplarını, tarama makalelerini ve güncel araştırmaları bir araya getirir. Metinde değinilen yakınsama hızlarının matematiksel ispatları :numref:`chap_mdl-optimization` içinde (ek kuramsal kaynaklar :numref:`sec_mdl-optimization-further-reading` içinde), otomatik hiperparametre optimizasyonu :numref:`chap_hyperopt` içinde ve dağıtık çok cihazlı eğitim sistemleri :numref:`chap_performance` içinde ele alınır.

<!--en:7e6a74bc-->
## Temel Ders Kitapları, Taramalar ve Uygulama Kılavuzları

<!--en:af678677-->
* **Dışbükey ve sayısal optimizasyon:** :citet:`Boyd.Vandenberghe.2004` (*[Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)*) koşulluluk, gradyan inişi, Newton yöntemi (:numref:`sec_gd`) ve genel normlar altında en dik iniş (:numref:`sec_muon`) konularında standart başvuru kaynağıdır. :citet:`Nocedal.Wright.2006` (*Numerical Optimization*) Newton, Newton benzeri, çizgi araması ve güven bölgesi yöntemlerinin kapsamlı bir incelemesini sunar.

<!--en:06a2b213-->
* **Stokastik optimizasyon:** :citet:`Bottou.Curtis.Nocedal.2018` (*[Optimization Methods for Large-Scale Machine Learning](https://arxiv.org/abs/1606.04838)*) stokastik gradyan gürültü kürelerini, adım büyüklüğü azaltımını (:numref:`sec_sgd`) ve varyans azaltmayı tarar.

<!--en:982305cd-->
* **Etkileşimli rehberler ve uygulayıcı kılavuzları:** Gabriel Goh'un *[Why Momentum Really Works](https://distill.pub/2017/momentum/)* (Distill, 2017) yazısı kritik sönümlemenin ve $\sqrt{\kappa}$ ivmelenme yasasının (:numref:`sec_momentum`) etkileşimli görselleştirmelerini sunar; Jeremy Bernstein'ın *[Deriving Muon](https://jeremybernste.in/writing/deriving-muon)* yazısı ile :citet:`Bernstein.Newhouse.2024` norm küreleri genelinde en dik inişi birleştirir (:numref:`sec_muon`); EleutherAI ekibinin *[Practitioner's Guide to Maximal Update Parameterization](https://blog.eleuther.ai/mutransfer/)* rehberi $\mu\text{P}$ koordinat denetimlerini ayrıntılandırır (:numref:`sec_scaling`); Google Research ekibinin *[Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)* kılavuzu :cite:`Godbole.Dahl.Gilmer.ea.2023` ise :numref:`sec_test_models` ve :numref:`sec_practice` boyunca kullanılan bilimsel, bozucu ve sabit hiperparametreler arasındaki ayrımı biçimselleştirir.

<!--en:efa04b17-->
## Kayıp Yüzeyi

<!--en:d26423de-->
### Yüksek Boyutlu Kayıp Yüzeylerini Görselleştirme ve Mod Bağlantılılığı

<!--en:522ac3f4-->
Sinir ağı kayıp yüzeylerinin düşük boyutlu kesitleri, pozitif türdeşlik ölçek değişmezliklerini ($c\,\mathbf{W}_1$ ile $c^{-1}\mathbf{W}_2$ aynı ReLU ağını hesaplar) ortadan kaldırmak üzere sarsım yönleri filtre bazında normalleştirilmediği sürece yanıltıcı olabilir. Filtre bazında normalleştirilmiş dilimler kullanan :citet:`Li.Xu.Taylor.ea.2018`, artık bağlantıların (:numref:`sec_resnet`) girintili çıkıntılı ve dışbükey olmayan yüzeyleri düzgün çanaklara dönüştürdüğünü gösterdi.

<!--en:2382e906-->
Bağımsız eğitilmiş iki ağ arasındaki doğrusal aradeğerleme yüksek kayıplı bir engeli aşarken, :citet:`Garipov.Izmailov.Podoprikhin.ea.2018` ve :citet:`Draxler.Veschgini.Salmhofer.ea.2018` **mod bağlantılılığını** keşfetti: tek bükümlü basit parçalı doğrusal eğriler, bağımsız minimumları hem eğitim hem de test kaybının tekdüze biçimde düşük kaldığı yollar boyunca birbirine bağlar. :citet:`Entezari.Sedghi.Saukh.ea.2022` ve :citet:`Ainsworth.Hayase.Srinivasa.2023`, gizli birimler permütasyon simetrisi (:numref:`sec_gd`) üzerinden hizalandıktan sonra geniş ağlar arasındaki doğrusal engelin neredeyse tamamen kaybolduğunu ortaya koydu.

<!--en:47554bb1-->
### Düz Minimumlar ve Keskinliğe Duyarlı Minimizasyon (SAM)

<!--en:d8f23678-->
Daha düz minimumların daha iyi genelleme yaptığı hipotezinden hareketle **Keskinliğe Duyarlı Minimizasyon** (SAM) :cite:`Foret.Kleiner.Mobahi.ea.2021`, iniş gradyanını hesaplamadan önce bir gradyan çıkışı sarsım adımı atarak (güncelleme başına $2\times$ gradyan maliyetiyle) mevcut ağırlıkların çevresindeki bir $\ell_2$ küresi içindeki en kötü durum kaybını en aza indirir. Bununla birlikte ham Hesse matrisi keskinliğinin katman bazlı yeniden parametrelendirmeye karşı değişmez değildir :cite:`Dinh.Pascanu.Bengio.ea.2017`.

<!--en:afb51542-->
## Klasik İkinci Mertebeden ve Varyans Azaltmalı Yöntemler

<!--en:31c92eb8-->
### Newton Benzeri, Çizgi Araması ve Güven Bölgesi Yöntemleri

<!--en:e5c00a49-->
**Newton benzeri yöntemler**, yalnızca birinci mertebeden gradyanları kullanarak ardışık $(\mathbf{x}_{t+1} - \mathbf{x}_t, \mathbf{g}_{t+1} - \mathbf{g}_t)$ kiriş çiftlerinden $\mathbf{H}^{-1}$ ters Hesse matrisini yaklaşık olarak hesaplar. Sınırlı bellekli BFGS (**L-BFGS**, :citet:`Liu.Nocedal.1989`) en güncel $m$ çifti $O(md)$ bellekte saklar ve deterministik düzgün problemler için tercih edilen yöntemdir (:numref:`subsec_mdl-quasi-newton`); ancak mini yığın gradyan farklarına karşı hassastır. **Çizgi araması** (Armijo yeterli azalma denetimleriyle $\eta_t$ değerini dinamik seçme) ve **güven bölgesi yöntemleri** (:numref:`subsec_mdl-trust-region`; Muon algoritmasının güven bölgesi analizi için bkz. :citet:`Kovalev.2025`) benzer biçimde deterministik optimizasyonda öne çıkar.

<!--en:332f8348-->
### Hesse Matrisinden Bağımsız ve Eyer Noktasız Newton Yöntemleri

<!--en:77d9f5b1-->
$d \times d$ boyutlu Hesse matrisini açıkça kurmadan derin ağlara ikinci mertebeden yöntemler uygulamak amacıyla **Hesse matrisinden bağımsız optimizasyon** :cite:`Martens.2010`, pozitif yarı tanımlı Gauss–Newton matrisi üzerinde Hesse matrisi-vektör çarpımlarını (:numref:`subsec_mdl-hvp`) kullanan eşlenik gradyanlarla $\mathbf{H}\mathbf{d} = -\mathbf{g}$ sistemini yaklaşık olarak çözer; **Eyer Noktasız Newton** yöntemi :cite:`Dauphin.Pascanu.Gulcehre.ea.2014` ise negatif eğrilikli yönlerin yinelemeleri kendine çekmek yerine itmesi için düşük boyutlu bir Krylov alt uzayında $|\mathbf{H}|^{-1}$ üzerinden önkoşullama yapar.

<!--en:c6c4d065-->
### Stokastik Yakınsama Hızları ve Varyans Azaltma

<!--en:13a971b4-->
Genel dışbükey amaç fonksiyonları için mini yığın SGD minimaks açısından en uygun $O(1/\sqrt{T})$ hızına ulaşırken :cite:`Nemirovski.Yudin.1983` (:numref:`subsec_mdl-fixed-budget-rates`), dışbükey olmayan düzgün amaç fonksiyonlarında $\min_{t \le T} \mathbb{E}[\|\nabla f(\mathbf{x}_t)\|^2] = O(1/\sqrt{T})$ güvencesi verir :cite:`Ghadimi.Lan.2013` (:numref:`subsec_mdl-nonconvex-sgd`). Polyak–Ruppert yineleme ortalaması :cite:`Polyak.Juditsky.1992` en uygun asimptotik kovaryansa ulaşır (:numref:`subsec_practice-weight-averaging`). Sonlu veri kümelerinde **SVRG** :cite:`Johnson.Zhang.2013` (:numref:`sec_mdl-variance-reduction`), periyodik tam veri kümesi kontrol değişkenleri aracılığıyla durağan gürültü küresini ortadan kaldırır; ancak veri artırma ve hızla kayan öznitelikler derin öğrenmedeki etkinliğini sınırlar.

<!--en:50312ace-->
## Matris ve Yapısal Optimize Ediciler

<!--en:97ac58c1-->
* **Doğal gradyan, K-FAC ve SOAP:** **Doğal gradyan** :cite:`Amari.1998`, adım uzunluğunu çıktı dağılımı uzayında ölçmek üzere güncellemeleri ters Fisher bilgi matrisiyle önkoşullar. **K-FAC** :cite:`Martens.Grosse.2015` katman bazlı Fisher bloklarını girdi kovaryansları ile çıktı gradyanı kovaryanslarının Kronecker çarpımları olarak yaklaşıklarken (:numref:`subsec_mdl-preconditioning-ladder`), **SOAP** :cite:`Vyas.Morwani.Zhao.ea.2024` Adam algoritmasını Shampoo yönteminin sol ve sağ önkoşullayıcılarının öztabanında çalıştırır :cite:`Gupta.Koren.Singer.2018`.

<!--en:5efd2c20-->
* **Muon algoritmasını anlama ve ölçekleme:** :citet:`Wang.Zhang.Li.ea.2025`, Muon yönteminin AdamW karşısındaki hızlanmasını kuyruk öznitelikleri üzerindeki ilişkisel bellek izdüşümlerine (dikkat değer/çıktı ve MLP matrisleri) bağlayarak Adam'ın nadir belirteçlerde SGD karşısındaki üstünlüğünü yansıtır :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`; :citet:`Shah.Polloreno.Stratos.ea.2025` ise Muon yönteminin AdamW algoritmasından daha büyük yığın boyutlarında bile veri verimliliğini koruduğunu bulur. **Scion** :cite:`Pethick.Xie.Antonakopoulos.ea.2025`, AdamW yöntemine geri dönmeye gerek kalmadan operatör normlu en dik inişi (gömmeler ve okuma başlıkları dahil) her katmana genişletir.

<!--en:88a4ea64-->
* **Verimli ve dağıtık dikleştirme:** **Polar Express** :cite:`Amsel.Persson.Musco.ea.2026` ve :citet:`Cesista.You.Jordan.2025` adım bazlı Newton–Schulz polinom katsayılarını optimize eder (:numref:`fig_opt_ns_maps`), :citet:`Kim.Oh.2026` yaklaşık $q$ adımlı dikleştirme altında yakınsamayı inceler ve **Dion** :cite:`Ahn.Xu.Abreu.ea.2025` parçalanmış eğitimde cihazlar arası iletişimi azaltmak için düşük kerteli momentum yaklaşıklamalarını dikleştirir.

<!--en:aa166138-->
## Çizelgeler, Ortalama Alma ve Büyük Ölçekli Kıyaslamalar

<!--en:1080d580-->
* **Sıcak yeniden başlatmalar, çizelgesiz optimizasyon ve model çorbaları:** Kosinüs tavlama başlangıçta periyodik sıcak yeniden başlatmalarla (**SGDR**, :citet:`Loshchilov.Hutter.2016`) tanıtıldı ve döngüler boyunca tahminlerin ortalamasını alan **anlık görüntü topluluklarına** :cite:`Huang.Li.Pleiss.ea.2017` olanak tanıdı; buna karşılık **model çorbaları** :cite:`Wortsman.Ilharco.Gadre.ea.2022` ortak bir ilklemeden ince ayar yapılmış modellerin ağırlıklarının ortalamasını alır. **Çizelgesiz SGD ve AdamW** :cite:`Defazio.Yang.Mehta.ea.2024`, canlı yineleme ile hareketli yineleme ortalaması arasındaki bir aradeğerleme noktasında gradyan hesaplayarak önceden belirlenmiş $T$ ufuklu çizelgelere duyulan ihtiyacı ortadan kaldırır.

<!--en:13afdcce-->
* **Yığın boyutu rampaları ve ölçekleme yasaları:** :citet:`Malladi.Lyu.Panigrahi.ea.2022`, yığın boyutu büyüdükçe $(\beta_1, \beta_2, \epsilon)$ Adam momentleri için tam stokastik diferansiyel denklem (SDE) ölçekleme kurallarını türetir; :citet:`Zhang.Morwani.Vyas.ea.2024` ve :citet:`Merrill.Arora.Groeneveld.ea.2025` kritik yığın boyutunun model boyutundan ziyade işlenen belirteç sayısıyla büyüdüğünü gösterir; :citet:`Dey.Gosal.Chen.ea.2023`, :citet:`Bi.Chen.Chen.ea.2024` ve :citet:`Meta.2025` ise üretim dil modellerinde ölçekler arası hiperparametre aktarımını belgeler.

<!--en:44a96548-->
* **Optimize edici kıyaslamaları ve protokolleri:** Yeni optimize edicilerden (LARS/LAMB :cite:`You.Gitman.Ginsburg.2017` veya NorMuon :cite:`Li.Liu.Liang.ea.2026` gibi) elde edilen görünürdeki kazanımlar, temel yöntemdeki bozucu hiperparametreler eşit çabayla ayarlandığında çoğu zaman küçülür veya kaybolur :cite:`Nado.Gilmer.Shallue.ea.2021,Schmidt.Schneider.Hennig.2021,Wen.Hall.Ma.ea.2025`. **AlgoPerf** :cite:`Dahl.Schneider.Nado.ea.2023,Kasimbeg.Schneider.Eschenhagen.ea.2025`, dil modeli kıyaslama paketleri :cite:`Semenov.Pagliardini.Jaggi.2025` ve **NanoGPT speedrun** optimizasyon parkuru :cite:`Jordan.2024,Jordan.2026` gibi standartlaştırılmış kıyaslamalar açık ayar bütçelerini ve istatistiksel anlamlılık eşiklerini zorunlu kılar. Son olarak herkese açık **OPT-175B eğitim seyir defteri** :cite:`zhang2022opt`, büyük ölçekte çalıştırma ortası kayıp sıçramalarının, kayıt noktası geri sarmalarının ve donanım kurtarma süreçlerinin filtresiz, gün gün kaydını sunar.

<!--en:744960d2-->
[Tartışmalar](https://d2l.discourse.group/t/36851)
