<!--en:ab23166c-->
# Gradyan Cezaları ve Yakınsama

<!--en:a0dadcc0-->
:numref:`sec_basic_gan` içindeki Fashion-MNIST deneyinde ne ayırt edici kaybı ne de üretici kaybı kuramsal denge değerine duruldu. Ardışık gradyan inişi yavaş mı yakınsar, yoksa dengeye hiç ulaşmadan sonsuza dek çevresinde mi döner? :numref:`sec_basic_gan`–:numref:`sec_gan_relativistic` anakütle ıraksama analizleri eleştirmen tam $D^\star$ en iyi noktasındayken minimaks amacını karakterize eder; oysa uygulamada her iki ağ da her güncellemenin diğer ağın amacını kaydırdığı küçük eşzamanlı veya ardışık gradyan adımları atar.

<!--en:f7e90f73-->
Gradyan eğitiminin dinamiğini doğrudan çözümlemek için :citet:`Mescheder.Geiger.Nowozin.2018`, nokta kütleli bir veri dağılımı, nokta kütleli bir üretici ve doğrusal bir eleştirmenden oluşan en yalın iki parametreli problem olan *Dirac-GAN* sistemini tanıttı. Bu iki parametreli sistemde bile düzenlileştirilmemiş gradyan inişi yakınsayamazken, eleştirmenin girdi gradyanının karesel normunu cezalandırmak ($R_1$ ve $R_2$) dengeyi yerel olarak asimptotik biçimde kararlı kılar. Sıfır merkezli bu gradyan cezalarını :numref:`sec_gan_relativistic` göreceli eşleştirme amacıyla birleştirmek, bu bölümün geri kalanında kullanılan R3GAN tarifini (:cite:`Huang.Gokaslan.Kuleshov.ea.2024`) verir.

<!--en:e7fdb15b-->
## Dirac-GAN

<!--en:2ab44fb6-->
### İki Parametreli Bir Minimaks Sistemi

<!--en:81aac297-->
Veri dağılımı orijinde bir nokta kütlesi olan $p = \delta_0$ olsun, üretici $\theta \in \mathbb{R}$ konumuna bir nokta kütlesi koysun ($q_\theta = \delta_\theta$; böylece $q_\theta = p$ olması ancak ve ancak $\theta = 0$ olduğunda sağlanır) ve eleştirmen ek girdisiz doğrusal $D_\psi(x) = \psi x$ olsun. Simetrik paylı $V_\ell(D) = \mathbb{E}_{x \sim p}[\ell(D(x))] + \mathbb{E}_{x' \sim q}[\ell(-D(x'))]$ amacı (:numref:`sec_gan_objectives`) altında her iki beklenti de tekil değerlendirmelere indirgenir:

<!--en:46617fa8-->
$\ell'(0) = \tfrac12$ ve $\ell''(0) = -\tfrac14$ olmak üzere $\ell'(t) = \sigma(-t) > 0$ ve $\ell''(t) = -\sigma(t)\sigma(-t) < 0$ koşullarını sağlayan $\ell(t) = \log \sigma(t)$ lojistik getiri fonksiyonunu alıyoruz.

<!--en:377554df-->
Herhangi bir $\theta \neq 0$ için $p$ ve $q_\theta$ destekleri ayrıktır: $V(\theta, \psi)$ değerini $\psi$ üzerinden en büyüklemek $\psi\theta \to -\infty$ gönderimi yapar ve tüm $\theta \neq 0$ için $\theta$ parametresine göre sıfır gradyan sağlayan sabit $\sup_\psi V(\theta, \psi) = \ell(0)$ değerini verir.

<!--en:c37801fd-->
### Sürekli Zamanda Sönümsüz Salınımlar

<!--en:38583078-->
Gradyan eğitimi $\sup_\psi V(\theta, \psi)$ problemini çözmek yerine $\theta$ ve $\psi$ parametrelerini mevcut değerlerinden artımlı olarak günceller. :eqref:`eq_gan_dirac_value` sisteminin tek durağan noktası $(\theta, \psi) = (0, 0)$ dengesidir. Eşzamanlı sürekli zamanlı gradyan akışı ($\dot\theta = -\partial_\theta V$, $\dot\psi = +\partial_\psi V$) altında şu sistem elde edilir:

<!--en:7e7cf81a-->
$\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)\,(\psi, -\theta)$ hız vektörü her yerde $(\theta, \psi)$ durum vektörüne dik olduğundan orijine olan karesel uzaklık korunur:

<!--en:c1c55a43-->
Kesin artan her $\ell$ getirisi için her yörünge $(0, 0)$ çevresinde sabit yarıçaplı kapalı bir çemberdir: $\theta$ üretici parametresi hiç yakınsamadan $0$ etrafında ileri geri salınır.

<!--en:81fa7ba7-->
:eqref:`eq_gan_dirac_flow` akışını $(\theta, \psi) = (0, 0)$ etrafında doğrusallaştırmak (:numref:`subsec_mdl-ode-linearization`) aşağıdaki Jacobi matrisini ve özdeğerleri verir:

<!--en:92dc98f3-->
Salt sanal özdeğerler doğrusal bir *merkeze* karşılık gelir ($\min_\theta \max_\psi \theta\psi$ çift doğrusal eyer problemi, :citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018`). $\ell'(-\psi\theta) = \sigma(D_\psi(\theta)) = w_{\textrm{sat}}$ skalar çarpanının her iki bileşeni aynı anda çarptığına, dolayısıyla çember boyunca yalnızca açısal hızı yeniden ölçeklediğine dikkat edin.

<!--en:35fff7fe-->
### Ayrık Zamanda Dışa Sarmallar ve Limit Çevrimleri

<!--en:7ca86f7c-->
Ayrık zamanda $h > 0$ adım büyüklüğüne sahip eşzamanlı gradyan inişi $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$ güncellemesini yapar. $\mathbf{u}(\theta, \psi) \perp (\theta, \psi)$ olduğundan Pisagor teoremi şu sonucu verir:

<!--en:fa5b8075-->
Dolayısıyla eşzamanlı her ayrık adım her $h > 0$ için dengeye olan uzaklığı kesin olarak *artırır* ve yinelemelerin dışa doğru sarmal çizmesine yol açar (Alıştırma :exref:`ex_convergence-discrete-simultaneous-update-dirac`).

<!--en:a8f0af25-->
Ardışık gradyan güncellemeleri (önce $\psi$ parametresini, ardından güncellenmiş $\psi$ ile $\theta$ parametresini güncellemek) biraz daha iyi davranır: $(0, 0)$ yakınında her yarım adım alan koruyan doğrusal bir kesme dönüşümüdür, bu yüzden bileşik Jacobi matrisinin determinantı $1$ olur. $h\,\ell'(0) \leq 2$ için her iki özdeğer de birim çember üzerinde yatar (:cite:`Mescheder.Geiger.Nowozin.2018`); böylece ardışık yinelemeler yakınsamadan orijin çevresinde sınırlı bir şerit içinde yörüngede döner (Alıştırma :exref:`ex_convergence-alternating-updates`). Ne doymayan üretici kaybı (orijinde aynı $J$ doğrusallaştırmasını paylaşır) ne de göreceli eşleştirme kaybı (özdeş gradyan alanına sahip $\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$) bu yerel özdeğerleri değiştirir.

<!--en:b69554aa-->
## Sıfır Merkezli Gradyan Cezaları

<!--en:72d3a980-->
$(\theta, \psi) = (0, 0)$ dengesini yerel olarak asimptotik biçimde kararlı kılmak için Jacobi matrisinin özdeğerlerini sanal eksenden $\operatorname{Re}(\nu) < 0$ açık sol yarı düzlemine kaydırmamız gerekir. Denge noktasındaki eleştirmen düz olmak zorunda olduğundan ($q = p$ iken $\nabla_x D^\star(x) = 0$), eleştirmenin girdi gradyanının karesel normunu cezalandırmak $q = p$ dengesini yerinden oynatmadan eleştirmene sönüm ekler.

<!--en:35f868a2-->
:citet:`Mescheder.Geiger.Nowozin.2018`, gerçek $x \sim p$ verisi üzerinde değerlendirilen $R_1$ ve üretilmiş $x' \sim q$ örnekleri üzerinde değerlendirilen $R_2$ olmak üzere iki *sıfır merkezli gradyan cezasını* tanımlar:

<!--en:2892305e-->
burada $\gamma > 0$ ceza ağırlığıdır. Üretici amacı değişmezken eleştirmen $V_\ell(D) - R_1 - R_2$ farkını en büyükler. $m = (p + q)/2$ yazıldığında iki cezanın toplamı karışım dağılımı altındaki beklenen karesel gradyan normudur:

<!--en:6ad8898e-->
### Dirac-GAN Sisteminin Sönümlenmesi

<!--en:2d68e6af-->
Doğrusal $D_\psi(x) = \psi x$ eleştirmeni için her yerde $\nabla_x D_\psi(x) = \psi$ olduğundan $R_1 = R_2 = \tfrac{\gamma}{2}\psi^2$ bulunur. Eleştirmen amacından $\tfrac{\gamma}{2}\psi^2$ çıkarmak $\dot\psi$ denklemine doğrusal bir $-\gamma\psi$ sönüm terimi ekler (hem $R_1$ hem de $R_2$ dahil edilirse $-2\gamma\psi$):

<!--en:c488a4cc-->
$(0, 0)$ noktasındaki Jacobi matrisi ve özdeğerleri şu biçimi alır:

<!--en:0dffd9df-->
Her $\gamma > 0$ için her iki özdeğer de kesin negatif gerçel kısma ($\operatorname{Re}(\nu_{1,2}) < 0$) sahiptir; bu nedenle $(0, 0)$ dengesi yerel olarak üstel biçimde kararlıdır. $\nu^2 + \gamma\nu + \ell'(0)^2 = 0$ karakteristik polinomu üç rejimli sönümlü bir harmonik salınıcınınkiyle (:numref:`subsec_mdl-ode-linearization`) özdeştir:

<!--en:af678754-->
1. *Eksik sönümlü* ($\gamma < 2\ell'(0)$): gerçel kısmı $-\gamma/2$ olan karmaşık eşlenik özdeğerler; yörüngeler içe doğru sarmal çizer ($h < \gamma / \ell'(0)^2$ olduğunda eşzamanlı Euler adımları altında yakınsar, Alıştırma :exref:`ex_convergence-discrete-simultaneous-update-dirac`).

<!--en:68937d32-->
2. *Kritik sönümlü* ($\gamma = 2\ell'(0)$, yani lojistik kayıp için $\gamma = 1$): salınımsız en hızlı sönümü veren katlı gerçel $\nu = -\ell'(0)$ özdeğeri.

<!--en:2cc32bd2-->
3. *Aşırı sönümlü* ($\gamma > 2\ell'(0)$): $\gamma$ büyüdükçe $\nu \approx -\ell'(0)^2/\gamma$ yavaş modunun daha da yavaş sönümlendiği iki negatif gerçel özdeğer.

<!--en:8169131c-->
### Faz Portreleri

<!--en:91ef77a5-->
Bu dört rejimi, $(\theta_0, \psi_0) = (1, 1)$ başlangıcından (başlangıç yarıçapı $\sqrt{2} \approx 1.41$) dördüncü mertebe Runge-Kutta (`rk4_step`), eşzamanlı ileri Euler (`euler_step`) ve ardışık gradyan güncellemeleri (`alt_step`) kullanarak :eqref:`eq_gan_dirac_flow` sistemini tümleştirip doğruluyoruz.

<!--en:95e99743-->
Tüm yollar siyah çarpıyla gösterilen dengeden $\sqrt 2 \approx 1.41$ uzaklıktaki kırmızı noktada, $(\theta, \psi) = (1, 1)$ konumunda başlar. Sol panel sürekli akışı gösterir. Orta panel $h = 0.2$ büyüklüğünde 300 eşzamanlı ve 2000 ardışık adımı gösterir. Sağ panel ise eksik sönümlü rejimde $\gamma = 0.3$ ve kritik $\gamma = 1$ değerlerinde cezayla birlikte aynı büyüklükteki 300 eşzamanlı adımı gösterir.

<!--en:f405f265-->
Faz portreleri dört öngörünün tamamını doğrular: sürekli akış (`RK4`) $1.41$ yarıçaplı çember üzerinde döner, eşzamanlı Euler adımları 300 adım sonunda $2.87$ yarıçapına dışa sarmal çizer, ardışık adımlar $[1.34, 1.42]$ aralığı içinde yörüngede kalır ve sıfır merkezli cezayı eklemek eşzamanlı Euler adımlarını doğrudan orijine sürer (eksik sönümlü $\gamma = 0.3$ değerinde $6.5 \times 10^{-4}$ ve kritik sönümlü $\gamma = 1$ değerinde $7 \times 10^{-12}$).

<!--en:76f9a98c-->
### Genel Ağlar İçin Yerel Yakınsama ve Cezaların Karşılaştırılması

<!--en:ed725751-->
:citet:`Mescheder.Geiger.Nowozin.2018` bu yerel kararlılık analizini iki parametreli Dirac-GAN sisteminden genel sinir ağlarına genişletmiştir: üreticinin $p$ veri dağılımını temsil ettiği ve eleştirmenin $\operatorname{supp}(p)$ üzerinde düz olduğu bir dengenin yakınında, eleştirmen birinci mertebe üretici sarsımlarını algılayacak yeterli yerel kapasiteye sahip olduğu sürece $R_1$ veya $R_2$ cezalı (ve $\ell'(0) \neq 0, \ell''(0) < 0$ koşulunu sağlayan kesin içbükey bir kayıplı) eşzamanlı ve ardışık gradyan güncellemeleri denge manifolduna üstel olarak yakınsar (:citet:`Huang.Gokaslan.Kuleshov.ea.2024` göreceli eşleştirme amacı için de benzer bir yerel teorem kurar).

<!--en:822c60b1-->
Bu analiz iki pratik tasarım seçimini de açıklar:

<!--en:48cc943c-->
- **Sıfır merkezli ($R_1, R_2$) ve bir merkezli (WGAN-GP) cezalar:** WGAN-GP, $(\|\nabla_x D\| - 1)^2$ terimini cezalandırarak $q = p$ olduğunda bile eleştirmeni birim eğimi korumaya zorlar. Doğrusal $\ell(t) = t$ getirili Dirac-GAN üzerinde bir merkezli ceza $\theta = 0$ noktasına yakınsamayı engeller. $\gamma \geq 2$ için üreticiyi Wasserstein gradyanının cezayı dengelediği $|\theta| = \gamma$ noktasında durdurur; daha küçük $\gamma$ değerlerinde ise üretici bu noktayı aşar ve döngüde kalır (Alıştırma :exref:`ex_convergence-one-centered-dynamics`).

<!--en:83810c83-->
- **Yalnızca $R_1$ yerine hem $R_1$ hem $R_2$ kullanmak:** $q = p$ yakınında $R_1$ ve $R_2$ eşdeğerdir. Dengeden uzakta ise $R_1$ eleştirmenin eğimini yalnızca gerçek $x \sim p$ veri noktalarında cezalandırır ve üretilmiş $x' \sim q$ noktalarındaki eğimini kısıtsız bırakır (örneğin $D_c(x) = -cx^2$ fonksiyonu $p = \delta_0$ noktasında sıfır eğime sahip olduğundan $R_1 = 0$ olur; bu durum $c \to \infty$ kaçışına ve $x' = 1$ noktasında üretici gradyanlarının patlamasına izin verir, Alıştırma :exref:`ex_convergence-one-sided-penalty`). $R_2$ eklemek eleştirmenin üretilmiş örneklerdeki gradyanını da sınırlar.

<!--en:515a8d1f-->
## Gradyan Cezalarının Değer Fonksiyonu Üzerindeki Etkisi

<!--en:c04e957e-->
Sıfır merkezli $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D\|^2]$ cezaları, denge yakınında üreticinin en küçüklediği ıraksamayı nasıl değiştirir?

<!--en:a0a8be0a-->
### Yerel Karesel Yaklaşıklama ve Gauss Kayması

<!--en:fcd9d021-->
$q = p$ yakınında en uygun $D$ eleştirmeni küçüktür. $V_\ell(D)$ içinde $\ell(t) \approx \ell(0) + \ell'(0)t - \tfrac12|\ell''(0)|t^2$ açılımını $D$ cinsinden ikinci mertebeye kadar yapmak şu ifadeyi verir:

<!--en:9622b18f-->
burada $\langle p - q, D \rangle = \mathbb{E}_p[D] - \mathbb{E}_q[D]$ farkıdır. Küçük bir $\mu$ kaymasıyla ayrılmış birim varyanslı iki Gauss dağılımı olan $p = \mathcal{N}(0, 1)$ ve $q = \mathcal{N}(\mu, 1)$ ile doğrusal bir $D(x) = cx$ eleştirmenini ele alın. $\mu$ cinsinden başat mertebede $\langle p - q, D \rangle = -c\mu$, $\int m\,D^2 \approx c^2$ ve ceza $\gamma\int m\,\|\nabla_x D\|^2 = \gamma c^2$ olur. İçbükey $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$ karesel ifadesini $c$ üzerinden en büyüklemek $c^\star = -\frac{\ell'(0)\mu}{2(|\ell''(0)| + \gamma)}$ en uygun eğimini ve şu değeri verir:

<!--en:5b4ac788-->
Böylece ceza hem eleştirmenin eğimini hem de yerel değeri $1 + 4\gamma$ çarpanı kadar küçültür. $\gamma = 0$ değerinde $\mu^2/4 \approx 2\,\mathrm{JS}(p, q)$ geri kazanılır; büyük $\gamma$ değerlerinde ise değer $\mu^2/(16\gamma) = \tfrac{\ell'(0)^2}{4\gamma} W_2(p, q)^2$ biçiminde ölçeklenir. Aşağıda bu kapalı biçimli yaklaşıklamayı tek boyutlu bir ızgara üzerinde Newton yöntemiyle hesaplanan tam cezalı en iyi çözüme karşı doğruluyoruz.

<!--en:704835f9-->
Küçük kaymalarda ($\mu = 0.2$), karesel $\mu^2/(4 + 16\gamma)$ formülü tüm $\gamma$ değerleri boyunca tam sayısal çözümle %1 hata payı içinde örtüşür.

<!--en:f850962c-->
### İkil Sobolev Normu ve Alçak Geçiren Filtreleme

<!--en:5490029c-->
Denge yakınındaki genel $p$ ve $q$ dağılımları için kısmi integrasyon gradyan cezasını, $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$ ifadesi $m$-ağırlıklı Laplace operatörü olmak üzere $\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{L}_m D \rangle$ biçiminde yazar. Yerel karesel yaklaşıklamayı tüm $D$ fonksiyonları üzerinden en büyüklemek şu sonucu verir (Alıştırma :exref:`ex_convergence-prove-eqref-eq-gan`):

<!--en:ae769464-->
$\gamma \to 0$ iken bu ifade $\tfrac{\ell'(0)^2}{4|\ell''(0)|} \int (p - q)^2/m \approx 2\,\mathrm{JS}(p, q)$ değerine indirgenir. $\gamma \to \infty$ iken ise karesel $\dot H^{-1}(m)$ *ikil Sobolev normunun* bir katına yaklaşır:

<!--en:43a22a09-->
$m$ yoğunluğunun yaklaşık birörnek olduğu bölgelerde $\mathcal{L}_m$, $\omega$ dalga sayılı bir Fourier modunu $m\omega^2$ ile çarparak o modu $|\ell''(0)|^{-1}$ yerine $(|\ell''(0)| + \gamma\omega^2)^{-1}$ ile ağırlıklandırır. Böylece $R_1 + R_2$, $p - q$ farkı üzerinde $\sqrt{\gamma / |\ell''(0)|}$ (lojistik kayıp için $2\sqrt{\gamma}$) kesim uzunluk ölçeğine sahip uzamsal bir *alçak geçiren filtre* görevi görür. $\nabla_x D$ ters uzunluk birimine sahip olduğundan $\gamma$ uzunluk karesi birimine sahiptir ve veri çözünürlüğü ile normuyla birlikte ölçeklenir. Ayrıca $R_1 + R_2$ cezasının $\nabla_x D$ gradyanını yalnızca $m = (p+q)/2$ desteği üzerinde cezalandırdığına dikkat edin; ayrık destekler arasındaki boş uzay boyunca gradyan yine sinir ağı eleştirmeninin düzgünlüğüne dayanır (Alıştırma :exref:`ex_convergence-penalized-best-response`).

<!--en:4eb8ea01-->
## R3GAN Tarifi

<!--en:67f75286-->
R3GAN (:cite:`Huang.Gokaslan.Kuleshov.ea.2024`), göreceli eşleştirme kaybını (:numref:`sec_gan_relativistic` içindeki `d2l.rpgan_loss_D` ve `d2l.rpgan_loss_G`) sıfır merkezli $R_1$ ve $R_2$ gradyan cezalarının her ikisiyle birleştirir.

<!--en:1e671c9a-->
### Kayıpların ve Cezaların Gerçekleştirimi

<!--en:ce74f528-->
Karşılaştırma amacıyla :numref:`sec_basic_gan` içindeki klasik lojistik ayırt edici kaybını ve doymayan üretici kaybını aynı `(critic, real, fake)` imzasıyla gerçekleştiren `gan_loss_D` ve `gan_loss_G` fonksiyonlarını da kaydediyoruz.

<!--en:afaabf95-->
Ceza fonksiyonu $\gamma/2$ çarpanından önce her iki yığın üzerindeki örnek başına karesel girdi gradyanlarını döndürür. Eleştirmen puanlarının *toplamının* girdi yığınına göre türevini alır: her puan yalnızca kendi satırına bağlı olduğundan tek bir geri geçiş her örneğin girdi gradyanını verir (satırları birbirine karıştıran yığın normalleştirmesi bunu bozardı). Optimize edicinin cezanın eleştirmen parametrelerine göre türevini alabilmesi için girdi gradyanı otomatik türev çizgesinde kalır. Örnekler ise sabit tutulur. İkinci türev alma işlemi cezalı bir eleştirmen adımının maliyetini kabaca iki geri geçişe çıkarır.

<!--en:8699414f-->
`create_graph=True` ikinci türev için girdi gradyanının çizgesini korur, `detach` ise örnekleri sabit haline getirir.

<!--en:a6741bf1-->
Toplanmış puanların `jax.grad` türevi girdi gradyanlarını verir; cezanın eleştirmene göre türevini almak bunun etrafına ikinci bir gradyan yerleştirir ve `jax.lax.stop_gradient` örnekleri sabit haline getirir.

<!--en:d053ca34-->
### Eğitim Adımları

<!--en:589072f4-->
Eğitim döngüsü her oyuncunun birer adımını ardışık olarak çalıştırır. `critic_step` üretilmiş yığın sabit tutulurken eleştirmen kaybı artı iki cezanın $\gamma/2$ katı üzerinde bir optimize edici adımı atar; döngünün eleştirmen dikliğini kaydedebilmesi için kaybı ve gerçek ile üretilmiş örneklerdeki karesel girdi gradyanlarının yığın ortalamalarını ($\gamma/2$ çarpanından önceki $R_1$ ve $R_2$) döndürür. Ardından `generator_step` güncellenmiş eleştirmene karşı üretici kaybı üzerinde bir adım atar. İsteğe bağlı `y` etiketleri :numref:`sec_gan_conditional` içindeki koşullu eleştirmene hizmet eder.

<!--en:240cf81a-->
Kayıp fonksiyonları derlenmiş adımların statik argümanlarıdır; böylece her kayıp çifti bir kez derlenirken $\gamma$ izlenir ve yeniden derleme gerektirmeden değişebilir.

<!--en:871700d8-->
### 25 Gauss Izgarası Üzerinde Mod Kapsamı

<!--en:bf6d0766-->
$R_1 + R_2$ cezası ile ikili sıralamanın sinir ağlarında mod kapsamını nasıl etkilediğini sınamak için, iki boyutlu Gauss dağılımlarından oluşan $5 \times 5$ boyutlu bir ızgara ($2.0$ aralık, $\sigma = 0.05$ standart sapma) üzerinde 3 katmanlı bir MLP üreticisi (64 boyutlu gizil, 256 ReLU birimli iki gizli katman) ve sızıntılı ReLU tabanlı 3 katmanlı bir MLP eleştirmeni eğitiyoruz. Üretilen 10 000 örneği dört ölçütle değerlendiriyoruz:

<!--en:71d36f1a-->
1. *Kapsanan modlar*: mod üstü örneklerde eşit payın ($1/25$) en az $1/5$ kadarını alan modların sayısı.

<!--en:d8335a76-->
2. *Mod üstü oran*: en yakın mod merkezinin $3\sigma = 0.15$ yakınında yer alan örneklerin oranı (gerçek dağılım için $98.9\%$).

<!--en:a3a2a7d4-->
3. En yakın merkeze *ortalama uzaklık* (gerçek dağılım için $\approx 0.06$).

<!--en:3fa0bf75-->
4. Üretilmiş örneklerde *eleştirmen dikliği* $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$.

<!--en:5a3e0c32-->
Üretilen nokta bulutlarını ızgara merkezleri olan `centers` noktalarına karşı puanlamak için `mode_stats`, her örneği en yakın mod merkezine atar ve kapsanan mod sayısını, $3\sigma$ içindeki örnek oranını ve en yakın merkeze ortalama uzaklığı döndürür:

<!--en:e66879ba-->
`train_grid`, $\beta_1 = 0$ ayarlı Adam (dönen bir vektör alanında pozitif birinci moment momentumu kararlılık bölgesini daraltabildiği için R3GAN'ı izleyerek) ve $2 \times 10^{-3}$ değerinden $2 \times 10^{-4}$ değerine kosinüs öğrenme oranı sönümü kullanarak 10 000 adım boyunca (yığın boyutu 1024) `critic_step` ve `generator_step` adımlarını ardışık çalıştırır.

<!--en:50f73ea8-->
İki amacı (klasik doymayan `NS` ile `pairing`), her biri üç tohum üzerinden $\gamma = 0$ (cezasız) ve $\gamma = 1$ ($R_1 + R_2$) ile çaprazlayan $2 \times 2$ faktöriyel bir deney ve buna ek olarak $\gamma = 10$ değerinde aşırı sönümlü bir çalıştırma gerçekleştiriyoruz.

<!--en:a4879047-->
Şimdi her çalıştırmadan üretilen 10 000 örnek üzerindeki `mode_stats` sonuçlarını eleştirmenin son karesel gradyan normu olan $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$ ile birlikte tablolaştırıyoruz:

<!--en:0056605a-->
Dört ana kolun her birinin ilk çalıştırmasından alınan 3000 üretilmiş örneği 25 mod merkezine (`grid`) karşı çizmek mod kapsamındaki farkı doğrudan gösterir:

<!--en:5ab7920e-->
Sonuçlar gradyan cezaları ile eşleştirme kaybının rollerini birbirinden ayırır:

<!--en:cd9d7eeb-->
- **Mod kapsamını gradyan cezaları sağlar:** Ceza olmadığında ($\gamma = 0$) eleştirmen gradyanları dik kalır ($\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$) ve mod kapsamı güvenilmezdir (tohuma bağlı olarak 12–25 moda düşer). $\gamma = 1$ düzeyinde $R_1 + R_2$ ile eleştirmen gradyanları üç büyüklük mertebesi sönümlenir ($\sim 10^{-3}$) ve her çalıştırma hem `NS` hem de `pairing` altında 25 modun tamamını kapsar.

<!--en:93c0b679-->
- **Büyük $\gamma$ değerinde aşırı sönüm:** $\gamma$ ağırlığını $10$ değerine çıkarmak eleştirmeni aşırı düzleştirir ($\sim 10^{-4}$) ve yakınsamayı yavaşlatarak 10 000 adım sonunda örneklerin yalnızca %20–30 kadarının bir modun $3\sigma$ yakınına inmesine yol açar.

<!--en:7b9081cb-->
Son olarak kayıt noktası izlerini incelemek, sakin görünen bir eleştirmen kayıp eğrisinin neden dikkatle yorumlanması gerektiğini ortaya koyar:

<!--en:d6fa9238-->
Cezalı çalıştırmalarda gradyan cezası $D(x)$ değerini her yerde küçük tuttuğu için, üretilen örneklerin yalnızca %1–3 kadarı bir modun üzerinde yatarken bile eleştirmen kaybı daha ilk kayıt noktasından itibaren denge değerinin (`NS` için $2\log 2 \approx 1.39$, `pairing` için $\log 2 \approx 0.69$) yakınında oturur. Denge düzeyindeki bir eleştirmen kaybı yakınsamış bir üreticiyi değil düz bir eleştirmeni gösterir.

<!--en:30ac03ff-->
## Özet

<!--en:f3db6f33-->
İki parametreli Dirac-GAN ($p = \delta_0, q_\theta = \delta_\theta, D_\psi(x) = \psi x$) üzerinde sürekli zamanlı gradyan akışı sabit yarıçaplı çemberler üzerinde döner, eşzamanlı ayrık adımlar dışa doğru sarmal çizer ve ardışık ayrık adımlar sınırlı bir şerit içinde hapsolur. Sıfır merkezli $R_1 = \frac{\gamma}{2}\mathbb{E}_p[\|\nabla_x D(x)\|^2]$ ve $R_2 = \frac{\gamma}{2}\mathbb{E}_q[\|\nabla_{x'} D(x')\|^2]$ gradyan cezalarını çıkarmak her $\gamma > 0$ için Jacobi matrisinin özdeğerlerini açık sol yarı düzleme ($\operatorname{Re}(\nu_{1,2}) < 0$) kaydırarak dengeyi yerel olarak üstel biçimde kararlı kılar. Denge yakınında $R_1 + R_2$, lojistik kayıp altında $2\sqrt{\gamma}$ kesim uzunluk ölçeğiyle $p - q$ üzerinde uzamsal bir alçak geçiren filtre gibi davranır ve büyük ölçeklerdeki $2\,\mathrm{JS}(p, q)$ ile ince ölçeklerdeki $\|p - q\|_{\dot H^{-1}(m)}^2$ karesel ikil Sobolev normu arasında aradeğerleme yapar. Ampirik olarak 25 Gauss ızgarası üzerinde $\gamma = 1$ düzeyindeki $R_1 + R_2$ eleştirmen dikliğini üç büyüklük mertebesi sönümler ve hem klasik lojistik hem de göreceli eşleştirme amaçları altında tam mod kapsamı sağlar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:6e8d31fd-->
1. [code] **Dirac-GAN'ın ayrık zaman kararlılığı.** $h$ adım büyüklüğüne sahip eşzamanlı gradyan inişi $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$ dönüşümünü yapar.
    1. $\gamma = 0$ değerinde ayrık güncellemenin $(0, 0)$ noktasındaki Jacobi matrisinin her $h > 0$ için modülü $\sqrt{1 + h^2\ell'(0)^2} > 1$ olan $1 \pm i\,h\,\ell'(0)$ özdeğerlerine sahip olduğunu gösterin.
    1. $\gamma > 0$ için özdeğerler :eqref:`eq_gan_dirac_pen` içindeki $\nu_{1,2}$ ile $1 + h\nu_{1,2}$ biçimindedir. $\gamma < 2\ell'(0)$ eksik sönümlü rejiminde ayrık güncellemenin yerel olarak kararlı ($|1 + h\nu_{1,2}| < 1$) olmasının ancak ve ancak $h < \gamma / \ell'(0)^2$ koşuluyla sağlandığını gösterin.
    1. Bu eşiği $\gamma = 0.3$ değerinde ($\ell'(0) = \tfrac12$, eşik $h = 1.2$) $h = 1.1$ ve $h = 1.3$ için `trajectory(euler_step, (0.1, 0.1), h, 3000, gamma=0.3)` çalıştırarak doğrulayın.
   :exlabel:`ex_convergence-discrete-simultaneous-update-dirac`

<!--en:1e4201a7-->
1. **Dirac-GAN üzerinde cezalı en iyi tepki.** $\ell = \log \sigma$ ile Dirac-GAN üzerinde $V_\gamma(\theta) = \sup_\psi \{V(\theta, \psi) - \gamma\psi^2\}$ değerini ele alın.
    1. Küçük $\theta$ için en büyükleyen eğimin $\psi^\star \approx -\ell'(0)\theta / (2\gamma)$ olduğunu ve $V_\gamma(\theta) = 2\ell(0) + \frac{\ell'(0)^2}{4\gamma}\theta^2 + O(\theta^4)$ biçiminde çıkarak $W_2(\delta_0, \delta_\theta) = |\theta|$ ile :eqref:`eq_gan_sobolev` bağıntısıyla eşleştiğini gösterin.
    1. Şimdi $D$, $\gamma\int m\,\|\nabla_x D\|^2$ ile cezalandırılan tüm türevlenebilir fonksiyonlar üzerinde değişsin. $p = \delta_0$ ve $q_\theta = \delta_\theta$ ($\theta \neq 0$) nokta kütleleri için $\sup_D \{V_\ell(D) - R_1 - R_2\} = 2\sup_t \ell(t)$ değerinin $\theta$ konumundan bağımsız olduğunu gösterin. Sonlu bir sinir ağı eleştirmeni aradaki boşluk boyunca neden yine de sıfırdan farklı bir gradyan sağlar?
   :exlabel:`ex_convergence-penalized-best-response`

<!--en:38d187f2-->
1. **Yalnızca $R_1$ cezası ile $R_1 + R_2$ cezası.** $p = \delta_0$, $q = \delta_1$, $\ell = \log \sigma$ olsun ve karesel $D_c(x) = -cx^2$ ($c \geq 0$) eleştirmenlerini ele alın.
    1. $D_c$ için $R_1$ ve $R_2$ değerlerini hesaplayın; $V_\ell(D_c) - R_1$ farkının $c$ cinsinden kesin artan olduğunu, dolayısıyla sonlu bir en büyükleyicisi bulunmadığını gösterin.
    1. Doymayan $-\log \sigma(D_c(x'))$ üretici kaybı altında $x' = 1$ noktasındaki üretici gradyan büyüklüğünün $c$ ile sınırsız büyüdüğünü, buna karşılık $R_1 + R_2$ çıkarmanın sonlu bir $c^\star < 1/(8\gamma)$ en büyükleyicisi verdiğini gösterin.
   :exlabel:`ex_convergence-one-sided-penalty`

<!--en:761818a1-->
1. [code] **Dirac-GAN üzerinde ardışık güncellemeler.** ● Ardışık güncellemeler önce $\psi_{k+1} = \psi_k + h\,u_\psi(\theta_k, \psi_k)$, ardından $\theta_{k+1} = \theta_k + h\,u_\theta(\theta_k, \psi_{k+1})$ adımlarını uygular.
    1. Birleşik güncellemeyi $\gamma = 0$ için $(0, 0)$ noktasında doğrusallaştırın; Jacobi matrisinin determinantının $1$ olduğunu ve özdeğerlerinin ancak ve ancak $h\,\ell'(0) \leq 2$ olduğunda birim çember üzerinde yattığını gösterin.
    1. $h \in \{0.2, 1, 3, 5\}$ için $\gamma = 0$ değerinde `trajectory(alt_step, (0.1, 0.1), h, 10**5)` çalıştırın, son $10^4$ adım üzerindeki en küçük ve en büyük yarıçapı kaydedin ve $h = 0.2$ değerindeki $\gamma = 0.3$ çalıştırmasıyla karşılaştırın.
   :exlabel:`ex_convergence-alternating-updates`

<!--en:75285a96-->
1. [code] **Yerel karesel değer ve alçak geçiren filtreleme.** ● $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$ olmak üzere $\mathcal{A} = |\ell''(0)|\,m + \gamma\mathcal{L}_m$ yazın.
    1. Kısmi integrasyon kullanarak

       $$|\ell''(0)|\int m\,D^2 + \gamma\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{A}D \rangle$$

       olduğunu gösterin; $t D_0$ ışınları boyunca en büyükleyip Cauchy-Schwarz eşitsizliğini uygulayarak :eqref:`eq_gan_local_value` bağıntısını türetin.
    1. $p = \mathcal{N}(0, 1)$ ve $q(x) = p(x)(1 + 0.1\sin(\omega x))$ olsun. `penalized_value` kullanarak $\omega \in \{0.5, 2, 8\}$ için $\gamma \in \{0.01, 0.1, 1\}$ düzeylerindeki cezalı değerin $\gamma = 0$ düzeyindeki cezasız değere oranını hesaplayın ve birörnek-$m$ Fourier zayıflatma çarpanı olan $(1 + 4\gamma\omega^2)^{-1}$ ile karşılaştırın.
   :exlabel:`ex_convergence-prove-eqref-eq-gan`

<!--en:92f68bc6-->
1. [code] **Dirac-GAN üzerinde bir merkezli ceza dinamiği.** ● Eleştirmen amacından çıkarılan bir merkezli $\frac{\gamma}{2}(|\psi| - 1)^2$ cezasıyla WGAN doğrusal $\ell(t) = t$ ($\ell'(0) = 1$) getirisini ele alın.
    1. Eşzamanlı gradyan alanının $\psi \neq 0$ için hiçbir zaman sıfırlanmadığını gösterin ve $\psi \to 0^\pm$ iken tek taraflı limitlerinin sıfırlandığı $\theta$ üretici konumlarını bulun.
    1. Bir merkezli cezayı kullanacak biçimde `dirac_field` fonksiyonunu değiştirin, $\gamma = 1$ ve $\gamma = 3$ değerlerinde $h = 0.01$ ile $(1, 1)$ noktasından 40 000 adım boyunca `trajectory` çalıştırın ve $\gamma = 3$ değerinde üreticinin $\theta = 3$ noktasında takılıp kaldığını doğrulayın.
   :exlabel:`ex_convergence-one-centered-dynamics`

<!--en:7602ff77-->
[Tartışmalar](https://d2l.discourse.group/t/36811)

<!--en:dab7527a-->
Minimaks Oyun Dinamiği ve Gradyan Cezaları<br>**Dirac-GAN · dönel vektör alanları · dışa sarmallar ve limit çevrimleri · sıfır merkezli $R_1$ ve $R_2$ cezaları · ikil Sobolev filtrelemesi · R3GAN**

<!--en:8f508d5d-->
::: {.slide title="Dengenin Varlığı ve Gradyan Yakınsaması"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:4785a917-->
- **Statik en iyi çözüm ve eşleşmiş dinamik:** §{num:sec_basic_gan}–§{num:sec_gan_relativistic} arasındaki konular $D$ ağının $D^\star$ noktasında oturduğunu varsaydı; oysa uygulamada her iki oyuncu da birbirinin amacını kaydıran artımlı gradyan adımları atar.

<!--en:9ae46741-->
- **En yalın karşı örnek (Mescheder vd., 2018):** $(0, 0)$ noktasında tekil dengeye sahip iki parametreli bir minimaks oyununda bile $(1, 1)$ başlangıcından $300$ eşzamanlı gradyan adımı ($h = 0.2$) atmak $(0, 0)$ noktasına olan uzaklığı $1.41$ değerinden $2.87$ değerine **iki katına çıkarır**.

<!--en:60893f85-->
- **Temel soru:** Sıfır merkezli cezalar ($R_1, R_2$) dengeyi yerel olarak nasıl üstel biçimde kararlı kılar?

<!--en:995a545c-->
::: {.slide title="Dirac-GAN: İki Parametreli Bir Minimaks Sistemi"}

<!--en:501c00ab-->
[En Yalın Analitik Model]{.kicker}

<!--en:f42a6077-->
- **İki skalar parametre (Mescheder vd., 2018):** Gerçek veri $p = \delta_0$, üretici $q_\theta = \delta_\theta$ ($q_\theta = p \iff \theta = 0$) ve doğrusal eleştirmen $D_\psi(x) = \psi x$.

<!--en:f22b439f-->
- **Süreksiz en iyi tepki:** Herhangi bir $\theta \neq 0$ için $\psi$ üzerinden en büyükleme $\psi\theta \to -\infty$ gönderimi yaparak sıfır eğimli düz $\sup_\psi V(\theta, \psi) = \ell(0)$ değerini verir.

<!--en:e5cb70a9-->
::: {.slide title="Sürekli Zamanlı Gradyan Akışı Çemberler Üzerinde Döner"}

<!--en:0feff368-->
[Dönel Vektör Alanı]{.kicker}

<!--en:8ca68fe9-->
- **Tam yarıçap korunumu:** $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)(\psi, -\theta)$ hızı $(\theta, \psi)$ durumuna dik olduğundan $\frac{d}{dt}(\theta^2 + \psi^2) = 0$ olur.

<!--en:045b52f0-->
- **Jacobi matrisinin sanal özdeğerleri:** $(0, 0)$ noktasında doğrusallaştırma, özdeğerleri $\nu_{1,2} = \pm i\,\ell'(0)$ olan $J = \left(\begin{smallmatrix} 0 & \ell'(0) \\ -\ell'(0) & 0 \end{smallmatrix}\right)$ matrisini, yani yörüngeleri sonsuza dek çemberler üzerinde dönen doğrusal bir **merkezi** verir.

<!--en:4484cc5c-->
::: {.slide title="Ayrık Zaman: Dışa Sarmallar ve Limit Şeritleri"}

<!--en:4b0f8e8a-->
[Ayrıklaştırma Tehlikeleri]{.kicker}

<!--en:943ae092-->
- **Eşzamanlı Euler adımları her $h > 0$ için dışa sarmal çizer:** $\mathbf{u} \perp (\theta, \psi)$ olduğundan her adım yarıçapı büyütür ($1 \pm i\,h\,\ell'(0)$ özdeğerlerinin modülü $> 1$ çıkar).

<!--en:8bbb9d5f-->
- **Ardışık adımlar alanı korur:** $\psi$ ve $\theta$ yarım adımlarını birleştirmek $\det = 1$ olan $2 \times 2$ boyutlu bir matris verir ve yinelemeleri yakınsamadan sınırlı bir halka içinde hapseder.

<!--en:50792677-->
::: {.slide title="Cezasız ve Cezalı Akışın Faz Portreleri"}

<!--en:7c839ab5-->
[Sayısal Tümleştirme]{.kicker}

<!--en:99917632-->
Dirac-GAN sistemini $(\theta_0, \psi_0) = (1, 1)$ noktasından ($\sqrt{2} \approx 1.41$ başlangıç yarıçapı) tümleştirmek dört dinamik rejimin tamamını doğrular:

<!--en:86493375-->
- **Sol (`flow`):** Sürekli RK4 tümleştirmesi $1.41$ yarıçaplı çember üzerinde döner.

<!--en:92f2c76a-->
- **Orta (`steps`, $h = 0.2$):** $300$ eşzamanlı adım $2.87$ yarıçapına dışa açılırken $2{,}000$ ardışık adım $[1.34, 1.42]$ aralığında yörüngede kalır.

<!--en:c624dff0-->
- **Sağ (`penalized`, $h = 0.2$):** Sıfır merkezli eleştirmen cezası eklemek eşzamanlı Euler adımlarını doğrudan $(0, 0)$ noktasına sürer ($\gamma = 0.3$ ile $6.5 \times 10^{-4}$ ve $\gamma = 1.0$ ile $7 \times 10^{-12}$ yarıçapına iner).

<!--en:fee07822-->
::: {.slide title="Sıfır Merkezli Gradyan Cezaları (R₁ ve R₂)"}

<!--en:409a615b-->
[Eleştirmenin Sönümlenmesi]{.kicker}

<!--en:354c6a88-->
- **Girdi gradyanları neden cezalandırılır?** $q = p$ dengesinde en uygun log-oran eleştirmeni $D^\star(x) = \log(p/q) = 0$ **tamamen düzdür** ($\nabla_x D^\star = \mathbf{0}$); bu sayede $\|\nabla_x D\|^2$ büyüklüğünü cezalandırmak $q = p$ dengesini kaydırmaz.

<!--en:954617e6-->
- **Birleşik karışım cezası:** $V_\ell(D) - R_1 - R_2$ ifadesini en büyüklemek $R_1 + R_2 = \gamma\,\mathbb{E}_{x \sim m}[\|\nabla_x D(x)\|^2]$ terimini çıkarır.

<!--en:70845e5f-->
::: {.slide title="Özdeğerler ve Üç Salınıcı Sönüm Rejimi"}

<!--en:7f8dad08-->
[Sönümlü Harmonik Salınıcı]{.kicker}

<!--en:4d678fa7-->
- **Her $\gamma > 0$ için üstel yerel kararlılık:** Üç salınıcı rejiminin tamamında (eksik sönümlü $0 < \gamma < 2\ell'(0)$, kritik sönümlü $\gamma = 2\ell'(0)$ ve aşırı sönümlü $\gamma > 2\ell'(0)$) $\operatorname{Re}(\nu_{1,2}) < 0$ sağlanır.

<!--en:8ced3575-->
- **Aşırı sönüm tuzağı ($\gamma \gg 1$):** $\gamma$ aşırı büyük seçildiğinde $\nu_{\textrm{slow}} \approx -\ell'(0)^2/\gamma \to 0$ yavaş özdeğeri üretici yakınsamasını yavaşlatır.

<!--en:8d1e4504-->
::: {.slide title="Yerel Ağ Yakınsaması ve Ceza Tasarımı"}

<!--en:8ef87564-->
[Genelleştirme ve Tasarım Kuralları]{.kicker}

<!--en:1d878eae-->
- **Yerel üstel yakınsama (Mescheder vd., 2018):** $D_{\psi^\star}$ ağının $\operatorname{supp}(p)$ üzerinde düz olduğu $q_{\theta^\star} = p$ yakınında $R_1$/$R_2$ cezalı eşzamanlı ve ardışık güncellemeler üstel olarak yakınsar.

<!--en:cccd6a7a-->
- **Sıfır merkezli ($R_1, R_2$) ve bir merkezli (WGAN-GP):** WGAN-GP, $q = p$ noktasında bile $\|\nabla_x D\| = 1$ birim eğimini zorlar. Dirac-GAN bu durumda orijine asla ulaşamaz: $\gamma \geq 2$ için $|\theta| = \gamma$ konumunda durur, daha küçük $\gamma$ için döngüye girer.

<!--en:8103b8de-->
- **$R_1 + R_2$ neden tek başına $R_1$ cezasını yener?** Dengeden uzakta ($p = \delta_0, q = \delta_1$) karesel bir $D_c(x) = -cx^2$ eleştirmeni $x = 0$ noktasında $R_1 = 0$ değerine sahiptir ve $c \to \infty$ kaçışına izin verir; $R_2$ eklemek $c^\star < 1/(8\gamma)$ üst sınırını koyar.

<!--en:d901e143-->
::: {.slide title="Cezaların Yerel Değer Fonksiyonu Üzerindeki Etkisi"}

<!--en:fc6c1469-->
[İkinci Dereceden Açılım ve Gauss Kayması]{.kicker}

<!--en:11c219c6-->
$R_1 + R_2 = \gamma\int m\,\|\nabla_x D\|^2$ çıkarmak denge yakınındaki ıraksamayı nasıl değiştirir? $\ell(t) \approx \ell(0) + \ell'(0)t - \frac{1}{2}|\ell''(0)|t^2$ açılımını $D$ cinsinden ikinci mertebeye kadar yapmak şu sonucu verir:

<!--en:29ea9840-->
- **1B Gauss kayması ($p = \mathcal{N}(0, 1)$, $q = \mathcal{N}(\mu, 1)$, doğrusal eleştirmen $D(x) = cx$):** Küçük $\mu$ için lojistik kayıp ($\ell'(0) = \frac{1}{2}, |\ell''(0)| = \frac{1}{4}$) altında $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$ ifadesini en büyüklemek hem en uygun eğimi hem de yerel değeri $1 + 4\gamma$ oranında küçültür:
  $$c^\star = -\frac{\mu}{1 + 4\gamma}, \qquad V_\gamma(D^\star) - 2\ell(0) \approx \frac{\mu^2}{4 + 16\gamma}$$

<!--en:3ca8effe-->
::: {.slide title="Cezaların Yerel Değer Fonksiyonu Üzerindeki Etkisi (Doğrulama)" layout="tall-output"}

<!--en:fc6c1469-2-->
[İkinci Dereceden Açılım ve Gauss Kayması]{.kicker}

<!--en:b26d963c-->
Cezalı oyunu bir ızgara üzerinde tam olarak çözmek ($D$ üzerinde Newton yükselişi) ve sonucu $\mu^2/(4 + 16\gamma)$ yerel değeri ile büyük-$\gamma$ limiti olan $\mu^2/(16\gamma)$ ile karşılaştırmak:

<!--en:51723cc2-->
::: {.slide title="İkil Sobolev Normu ve Uzamsal Alçak Geçiren Filtreleme"}

<!--en:593d3556-->
[Çok Ölçekli Yorum]{.kicker}

<!--en:97b8be21-->
- **JS ile ikil Sobolev normu arasında aradeğerleme:** $\mathcal{L}_m D = -\nabla \cdot (m\nabla D)$ tanımıyla yerel değer, $\gamma \to 0$ iken $2\,\mathrm{JS}(p, q)$ düzeyinden $\gamma \to \infty$ iken $\frac{\ell'(0)^2}{4\gamma}\|p - q\|_{\dot{H}^{-1}(m)}^2$ düzeyine geçiş yapar.

<!--en:882511bf-->
- **Uzamsal alçak geçiren filtre:** $2\sqrt{\gamma}$ kesim uzunluk ölçeğinin altında $\omega$ Fourier dalga sayısını $(|\ell''(0)| + \gamma\omega^2)^{-1}$ çarpanıyla zayıflatır ($\gamma$ **uzunluk karesi** birimine sahiptir).

<!--en:d7a3e679-->
::: {.slide title="Türevlenebilir R₁ + R₂ Cezalarının Gerçekleştirimi"}

<!--en:ee7e92be-->
[Yüksek Mertebeli Otomatik Türev]{.kicker}

<!--en:068e79da-->
Her örneğin $D(x_i)$ eleştirmen puanı yalnızca $x_i$ satırına bağlı olduğundan (yığın normalleştirmesi kullanılmadığı sürece), $\sum_i D(x_i)$ toplamının $x$ girdi yığınına göre türevini almak tek bir geri geçişte her örneğin $\nabla_{x_i} D(x_i)$ girdi gradyanını hesaplar:

<!--en:725e9360-->
**Hesaplama maliyeti:** Optimize edicinin $\|\nabla_x D(x)\|^2$ büyüklüğünü eleştirmenin parametrelerine göre türevleyebilmesi için girdi gradyanını otomatik türev çizgesinde tutmak, cezalı her eleştirmen güncellemesinin maliyetini kabaca **iki geri geçişe** çıkarır.

<!--en:d2f17ffe-->
::: {.slide title="R3GAN Eleştirmen ve Üretici Adım Fonksiyonları" layout="tight"}

<!--en:d05abed0-->
[Kodda Eğitim Tarifi]{.kicker}

<!--en:192f1bc6-->
R3GAN (Huang vd., 2024), göreceli eşleştirme kaybını (`rpgan_loss_D`, `rpgan_loss_G`) $R_1 + R_2$ ile eşleştirir. `critic_step`, `net_D` ağını `loss_D + gamma / 2 * (r1 + r2).mean()` üzerinde günceller ve kayıt tutmak amacıyla $R_1$ ile $R_2$ terimlerinin ölçeklenmemiş yığın ortalamalarını döndürür:

<!--en:1faf0046-->
::: {.slide title="R3GAN Eleştirmen ve Üretici Adım Fonksiyonları (Devamı)" layout="tight"}

<!--en:d05abed0-2-->
[Kodda Eğitim Tarifi]{.kicker}

<!--en:1db90cfe-->
`generator_step`, mevcut eleştirmene karşı üreticinin kaybı üzerinde bir adım atar:

<!--en:043c6037-->
::: {.slide title="Mod Kapsamı Kıyaslaması: 5×5 Izgara Üzerinde 25 Gauss"}

<!--en:5e7332f1-->
[Deneysel Kurulum]{.kicker}

<!--en:72c9740d-->
- **$5 \times 5$ Gauss ızgarası (aralık $2.0, \sigma = 0.05$):** Adam **$\beta_1 = 0, \beta_2 = 0.99$** ile $10{,}000$ adım eğitilen 3 katmanlı ReLU MLP üreticisi ($64 \to 256 \to 256 \to 2$) ve sızıntılı ReLU eleştirmeni.

<!--en:e5d93ca4-->
- **$2 \times 2$ faktöriyel tasarım (kol başına 3 tohum):** Amacı (`NS` ile `pairing`) cezayla ($\gamma = 0$ ile $\gamma = 1$) çaprazlar; ayrıca aşırı sönümlü bir $\gamma = 10$ kontrolü içerir.

<!--en:5302c065-->
- **Dört nicel ölçüt:** Kapsanan mod sayısı ($25$ üzerinden), mod üstü oran ($3\sigma = 0.15$ içinde), en yakın merkeze ortalama uzaklık ve $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$ eleştirmen dikliği.

<!--en:14467407-->
::: {.slide title="25 Gauss Sonuçları: Cezalar Kapsamı Sağlar" layout="code"}

<!--en:c0b0d553-->
[Nicel Karşılaştırma]{.kicker}

<!--en:b3c4d662-->
$10{,}000$. adımda $10{,}000$ örneği değerlendirmek her bileşenin rolünü ayrı ayrı gösterir:

<!--en:e89e817b-->
- **Gradyan cezaları ($\gamma = 1$ düzeyinde $R_1 + R_2$) mod kapsamını sağlar:** Ceza olmadan ($\gamma = 0$) eleştirmen gradyanları dik kalır ($\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$) ve mod kapsamı güvenilmezdir ($12\text{--}25$ mod). $\gamma = 1$ ile eleştirmen dikliği üç büyüklük mertebesi düşer ($\sim 10^{-3}$) ve hem `NS` hem de `pairing` altında **her çalıştırma $25$ modun tamamını kapsar**.

<!--en:9c10ac9f-->
::: {.slide title="Mod Kapsamı ve Aşırı Sönümün Görselleştirilmesi"}

<!--en:b71a2f41-->
[Uzamsal Dağılımlar]{.kicker}

<!--en:68eac498-->
- **Cezalı ve cezasız karşılaştırması:** Her iki $\gamma = 1$ kolu da (`NS + R1 + R2` ve `pairing + R1 + R2`) $25$ ızgara merkezinin tamamını doldururken cezasız çalıştırmalar kip düşürür ya da kümeleri dengesiz bırakır.

<!--en:1293cab6-->
- **Komşu modları neden ince iplikçikler birbirine bağlar?** Sürekli bir ReLU üreticisi bağlantılı $\mathcal{N}(0, I_{64})$ Gauss gizil uzayını bağlantılı bir yüzeye eşleyerek modlar arasında ince köprüler bırakır.

<!--en:e165e485-->
- **Aşırı sönüm ($\gamma = 10$):** Eleştirmeni aşırı düzleştirmek ($\mathbb{E}_q\|\nabla_x D\|^2 \sim 10^{-4}$) yakınsamayı yavaşlatır ve $10{,}000$ adım sonunda örneklerin yalnızca $20\text{--}30\%$ kadarını bir modun $3\sigma$ yakınında bırakır.

<!--en:7797546c-->
::: {.slide title="Tanılama Tuzağı: Sakin Kayıplar Hiçbir Şeyi Kanıtlamaz" layout="tall-output"}

<!--en:531426db-->
[İzleme Tehlikesi]{.kicker}

<!--en:e6a19a5a-->
$8$ kayıt noktasının tamamı boyunca (her $1{,}250$ adımda bir) mod üstü örnek oranını eleştirmen kaybına karşı karşılaştırmak kritik bir izleme tehlikesini açığa çıkarır:

<!--en:e67e6383-->
**Denge düzeyindeki eleştirmen kaybı yakınsamayı neden kanıtlamaz?** Cezalı her çalıştırmada, üretilen örneklerin yalnızca **$1\text{--}3\%$** kadarı bir modun üzerindeyken bile $1{,}250$. adımdaki daha ilk kayıt noktasından itibaren eleştirmen kaybı tam denge değerinde oturur (`NS` için $2\log 2 \approx 1.39$; `pairing` için $\log 2 \approx 0.69$). $R_1 + R_2$ cezası $D(x)$ fonksiyonunu her yerde neredeyse düz kalmaya zorladığından, denge düzeyindeki eleştirmen kaybı yalnızca eleştirmenin sönümlendiğini doğrular, $q$ dağılımının $p$ ile eşleştiğini asla doğrulamaz.

<!--en:2df0d67b-->
::: {.slide title="Kavram Kontrolü: Minimaks Dinamiği ve Cezalar"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:5cfed2a1-->
Minimaks dönel dinamiği ve sıfır merkezli gradyan cezaları hakkındaki anlayışınızı sınayın:

<!--en:c1fb0c56-->
1. **Ayrık Euler kararlılık eşiği:** Lojistik kayıplı ($\ell'(0) = \frac{1}{2}$) cezalı Dirac-GAN üzerinde $\gamma < 1$ eksik sönümlü rejimde sürekli zaman Jacobi matrisinin özdeğerleri $\nu_{1,2} = -\frac{\gamma}{2} \pm i\sqrt{\ell'(0)^2 - \gamma^2/4}$ biçimindedir. Eşzamanlı ayrık Euler adımlarının yakınsadığı ($|1 + h\nu_{1,2}| < 1$) en büyük $h$ adım büyüklüğü nedir ve $\gamma = 0.3$ için sayısal değeri kaçtır?

<!--en:28d5853c-->
2. **Cezalı Gauss kayması:** Lojistik kayıp altında küçük $\mu = 0.2$ kaymalı $p = \mathcal{N}(0, 1)$ ve $q = \mathcal{N}(\mu, 1)$ için $\gamma = 1$ seçimi en uygun doğrusal eleştirmen eğimi $c^\star$ değerini $\gamma = 0$ durumuna göre hangi çarpanla küçültür?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:dc114740-->
1. $\nu_1 \nu_2 = |\nu|^2 = \ell'(0)^2$ ve $2\operatorname{Re}(\nu) = -\gamma$ olduğundan $|1 + h\nu|^2 = 1 - h\gamma + h^2\ell'(0)^2 < 1$ $\iff$ $h < \frac{\gamma}{\ell'(0)^2} = \mathbf{4\gamma}$ bulunur. $\gamma = 0.3$ değerinde eşzamanlı Euler adımları **$h < 1.2$** için yakınsar.

<!--en:17ba2658-->
2. $c^\star = -\frac{\mu}{1 + 4\gamma}$ olduğundan $\gamma = 1$ koymak hem eleştirmen eğimini hem de $\frac{\mu^2}{4 + 16\gamma}$ yerel karesel değerini $1 + 4(1) = \mathbf{5\times}$ çarpanıyla küçültür.

<!--en:3923d6bc-->
::: {.slide title="Kavram Kontrolü: Minimaks Dinamiği ve Cezalar (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:56978812-->
3. **Dirac-GAN üzerinde eşleştirme:** Tek örnekli lojistik kaybı $\ell(D_\psi(0) - D_\psi(\theta))$ göreceli eşleştirme kaybıyla değiştirmek cezasız Dirac-GAN vektör alanını değiştirir mi?

<!--en:23db34b8-->
**Yanıt:**

<!--en:4a9026d1-->
3. **Hayır.** $D_\psi(0) = 0$ olduğundan $\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$ eşleştirme amacı tek örnekli $\ell(0) + \ell(-\psi\theta)$ amacından yalnızca $\ell(0)$ sabiti kadar farklıdır ve bire bir aynı dönel vektör alanını üretir.

<!--en:4b595563-->
::: {.slide title="Özet: Dinamik, Gradyan Cezaları ve R3GAN"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:25042699-->
| Dinamik rejim / mekanizma | Matematiksel biçim | Jacobi matrisi özdeğerleri / değer | Eğitim davranışı ve pratik rolü |

<!--en:fb30d42d-->
| **Cezasız Dirac-GAN akışı** | $\dot{\theta} = \psi\ell'(-\psi\theta)$, $\dot{\psi} = -\theta\ell'(-\psi\theta)$ | $\nu_{1,2} = \pm i\,\ell'(0)$ (doğrusal merkez) | $\frac{d}{dt}(\theta^2 + \psi^2) = 0$; sabit yarıçaplı çemberlerde döner |

<!--en:d94ca99e-->
| **Ayrık eşzamanlı adımlar** | $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$ | $1 \pm i\,h\,\ell'(0)$ ($|\lambda| = \sqrt{1 + h^2\ell'(0)^2} > 1$) | Her $h > 0$ adım büyüklüğü için dışa sarmal çizer |

<!--en:96136fd7-->
| **Ayrık ardışık adımlar** | Eleştirmen yarım adımı $\to$ üretici yarım adımı | $\det = 1$; $h\ell'(0) \le 2$ için birim çemberde | Alan koruyan kesmeler; sınırlı bir şerit içinde döner |

<!--en:3a4d613b-->
| **Sıfır merkezli cezalar ($R_1, R_2$)** | $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D(x)\|^2]$ | $\nu_{1,2} = -\frac{\gamma}{2} \pm \sqrt{\frac{\gamma^2}{4} - \ell'(0)^2}$ ($\operatorname{Re} < 0$) | Her $\gamma > 0$ için üstel yerel yakınsama |

<!--en:ca520296-->
| **Yerel cezalı değer** | $\frac{\ell'(0)^2}{4}\langle p - q, (|\ell''(0)|m + \gamma\mathcal{L}_m)^{-1}(p - q)\rangle$ | Gauss kaymasını $1 + 4\gamma$ oranında küçültür | $2\sqrt{\gamma}$ kesim ölçeği altında $p - q$ farkını filtreler ($\dot{H}^{-1}(m)$) |

<!--en:d5b411bc-->
| **R3GAN tarifi** | $\operatorname{softplus}(D(x') - D(x)) + \frac{\gamma}{2}(R_1 + R_2)$ | Adam $\beta_1 = 0$ ve BatchNorm yokluğuyla birlikte | Eleştirmen dikliğini $1000\times$ sönümler; $25$ modun tümünü kapsar |
