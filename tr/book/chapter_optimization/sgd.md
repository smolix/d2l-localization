<!--en:8fd1c5f0-->
# Stokastik ve Mini Yığın Gradyan İnişi

<!--en:f655d9b5-->
:numref:`sec_gd` içinde her parametre güncellemesi amaç fonksiyonunun tam gradyanını kullanıyordu; bu da her adımda tüm eğitim kümesi boyunca kaybı hesaplamayı gerektirir. Derin öğrenmede tam yığın gradyan inişi hesaplama açısından olanaksızdır: ImageNet veri kümesinin $1.28$ milyon görüntüsü üzerinde ResNet-50 modelini $256$ görüntülük mini yığınlarla $90$ dönem eğitmek $450{,}000$ güncelleme alır :cite:`Goyal.Dollar.Girshick.ea.2017`; buna karşılık $450{,}000$ tam yığın adımı veri kümesi üzerinde $450{,}000$ tam geçiş, yani $5{,}000$ kat daha fazla hesaplama gerektirirdi.

<!--en:446ef162-->
Bunun yerine **stokastik gradyan inişi** (SGD), gradyanı rastgele örneklenen tek bir örnekten veya $b$ örnekten oluşan küçük bir **mini yığından** tahmin eder (:numref:`subsec_linear-regression-minibatch-sgd`). Bu tahmin yansızdır ve varyansı $1/b$ hızında düşer; ancak örnekleme gürültüsü optimizasyonun son aşama davranışını kökten değiştirir: sabit bir $\eta$ öğrenme oranıyla yinelemeler noktasal bir minimuma yakınsamaz, durağan bir **gürültü küresinin** içinde dalgalanır.

<!--en:a96a3133-->
Bu bölümde gradyan gürültüsünü dengesiz eğrilikle birleştiriyoruz. :numref:`sec_optimization-intro` içindeki iki boyutlu vadiyi kullanarak her eğrilik yönü boyunca sabit adımlı SGD'nin durağan varyansını türetecek, ortaya çıkan aşırı kayıp öngörüsünü gerçek bir regresyon veri kümesi üzerinde sınayacak, yerine koymadan örneklemenin ve donanım paralelliğinin mini yığın seçimini nasıl biçimlendirdiğini inceleyecek ve öğrenme oranı azalması (:numref:`sec_scheduler`) ile momentumu (:numref:`sec_momentum`) motive edeceğiz.

<!--en:726e1d90-->
## Stokastik Gradyan İnişi

<!--en:09ceefe5-->
### Örneklenmiş Gradyanlar ve Vadi

<!--en:70986b6a-->
$n$ eğitim örneği üzerindeki bir $f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n f_i(\mathbf{x})$ deneysel riski için tam gradyan, örnek başına gradyanların ortalamasıdır:

<!--en:8670e650-->
Tek örnekli SGD her adımda bir $i \in \{1, \ldots, n\}$ indisini tekdüze rastgele çeker ve şu güncellemeyi uygular:

<!--en:6acd284e-->
$\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$ olduğundan stokastik gradyan $\nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x}) + \boldsymbol{\xi}$ biçiminde ayrıştırılabilir; buradaki $\boldsymbol{\xi}$ gradyan gürültüsü sıfır ortalamalıdır.

<!--en:baf9cd19-->
$\boldsymbol{\xi}$ gürültüsünün eğrilikle nasıl etkileştiğini görmek amacıyla önce her iki gradyan koordinatına bağımsız, sıfır ortalamalı, birim varyanslı Gauss gürültüsü ekleyen `sgd_2d` fonksiyonunu tanımlıyoruz:

<!--en:48ddbe2b-->
Ardından $(-5, -2)$ noktasından başlayarak $\eta = 0.1$ öğrenme oranında $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ (:numref:`sec_optimization-intro`) vadisi üzerinde $300$ `sgd_2d` adımı çalıştırıyoruz:

<!--en:445a78a4-->
İlk $\sim 100$ adım boyunca deterministik gradyan baskındır ve yineleme orijine yaklaşır. Orijinin yakınına gelindiğinde gürültü genliği sabit kalırken $\|\nabla f(\mathbf{x})\|$ küçülür ve yinelemeyi yatay $x_1$ ekseni boyunca uzamış bir bulutun içine hapseder.

<!--en:1f96e2a1-->
### Gürültü Küresi

<!--en:53bc1bf4-->
Bu bulutun boyutlarını analitik olarak hesaplayabiliriz. Eğriliği $\lambda > 0$ olan ve $\sigma^2$ varyanslı bağımsız sıfır ortalamalı $\xi_t$ gradyan gürültüsüne maruz kalan bir özvektör boyunca tek bir SGD adımı şu bağıntıya göre evrilir:

<!--en:270b04d1-->
Her iki tarafın karesini alıp beklenti almak ($\mathbb{E}[x_t \xi_t] = 0$ kullanılarak) ikinci moment özyinelemesini verir:

<!--en:1bbcbfde-->
Kararlı her $0 < \eta < 2/\lambda$ adım büyüklüğü için $\mathbb{E}[x_t]$ ortalaması sıfıra sönümlenir ve ikinci moment, deterministik büzülmenin gürültü enjeksiyonunu dengelediği $\mathbb{E}[x_\infty^2] = (1 - \eta\lambda)^2 \mathbb{E}[x_\infty^2] + \eta^2 \sigma^2$ durağan varyansına yakınsar:

<!--en:c8f86ee2-->
:eqref:`eq_sgd-noise-ball` ile verilen ifade **gürültü küresini** niteler (tam sonlu zaman yörüngesi :numref:`subsec_mdl-stochastic-gradients` içinde türetilir):

<!--en:d5b94bb6-->
1. **Kararlılık tavanı korunur:** $\eta \to 2/\lambda$ iken $(2 - \eta\lambda) \to 0$ paydası sıfıra gider ve varyans ıraksar.

<!--en:130b7049-->
2. **Ters eğrilik ölçeklemesi:** Durağan varyans $\lambda$ eğriliğiyle ters orantılıdır. $\sigma^2 = 1$ ve $\eta = 0.1$ ile vadide durağan varyans yatay $x_1$ koordinatı boyunca $0.1 / (0.2 \times 1.98) \approx 0.2525$ ($\text{std} \approx 0.50$), dik $x_2$ koordinatı boyunca ise $0.1 / (4 \times 1.6) \approx 0.0156$ ($\text{std} \approx 0.125$) olur. Yatay yönler iki kez zarar görür: geçiş aşamasında yavaş yakınsar ve kararlı durumda geniş bir aralıkta dalgalanır.

<!--en:fc91a634-->
3. **Doğrusal adım büyüklüğü ölçeklemesi:** $\eta\lambda \ll 1$ için $\eta$ öğrenme oranını yarıya indirmek, $10{,}000$ bağımsız yörüngenin simülasyonuyla da doğrulandığı üzere her yön boyunca durağan varyansı yarıya indirir:

<!--en:0affc5da-->
### Azalan Öğrenme Oranları

<!--en:0ee29bdd-->
Sabit adımlı SGD temel bir ödünleşimle karşı karşıyadır: daha küçük bir $\eta$ öğrenme oranı gürültü küresini $\propto \eta$ oranında küçültür ama adım başına $\eta\lambda$ büzülme hızını düşürerek başlangıç yakınsamasını yavaşlatır. Gürültü tabanını ortadan kaldırmak zaman içinde $\eta_t$ öğrenme oranını azaltmayı gerektirir. :citet:`Robbins.Monro.1951`, sınırlı gradyan varyansına sahip düzgün ve güçlü dışbükey amaç fonksiyonlarında adım büyüklükleri aşağıdaki koşulları sağladığında SGD'nin tam minimize ediciye yakınsadığını ortaya koydu:

<!--en:8f847d8f-->
Birinci koşul yinelemenin herhangi bir ilklemeden optimuma ulaşabilmesi için birikimli adım bütçesinin sonsuz olmasını sağlarken ikinci koşul birikimli enjekte edilen gürültü varyansının ($\propto \sum_t \eta_t^2$) sonlu kalmasını güvence altına alır. $c > 1/(2\lambda_{\min})$ koşulunu sağlayan $\eta_t = c / (t + t_0)$ gibi polinomsal çizelgeler her iki koşulu da karşılar ve beklenen kare hatasını $\mathbb{E}[\|\mathbf{x}_t - \mathbf{x}^\star\|^2] = O(1/t)$ hızında düşürür (:numref:`subsec_mdl-step-size-decay`; Alıştırma :exref:`ex_sgd-one-over-t`). $T$ adımlık sabit bir eğitim bütçesinde uygulamadaki derin öğrenme asimptotik $1/t$ çizelgelerini kosinüs, doğrusal veya ısınma–sabit–azalma çizelgeleriyle değiştirir (:numref:`sec_scheduler`).

<!--en:a300530f-->
## Mini Yığınlar

<!--en:1232eb14-->
### Gradyan Varyansı ve Yığın Boyutu

<!--en:d3b8bee2-->
Mini yığın SGD tek bir örnek yerine $b$ örnekten oluşan rastgele bir $\mathcal{B}_t$ alt kümesi üzerinden gradyanın ortalamasını alır:

<!--en:179c1b29-->
$\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ örnek başına gradyan kovaryans matrisini göstersin; bu matrisin izi olan $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$ toplam örnek başına gradyan varyansıdır. Yerine koyarak bağımsız çekilen $b$ örnek için ortalama almak kovaryansı $b$ değerine böler:

<!--en:cddb18dc-->
:eqref:`eq_sgd-noise-ball` içinde $\sigma^2 \leftarrow \sigma^2 / b$ koymak $\lambda$ eğriliği boyunca mini yığın durağan varyansını verir:

<!--en:7feea5a7-->
$\eta\lambda \ll 1$ küçük adım rejiminde öğrenme oranı ve yığın boyutu durağan gürültü küresini yalnızca **$\eta / b$** oranları üzerinden yönetir: $b$ yığın boyutunu iki katına çıkarmak gürültü tabanı üzerinde $\eta$ öğrenme oranını yarıya indirmekle aynı etkiyi yaratır.

<!--en:480d07a3-->
### Veri Üzerinde Aşırı Kayıp

<!--en:b3dd1a58-->
Gürültü küresi içindeki dalgalanma eğitim kaybını kendi $f(\mathbf{x}^\star)$ minimumunun ne kadar üzerine çıkarır? $\mathbf{H}$ Hesse matrisinin $k$. özvektörü boyunca ($\lambda_k$ özdeğeri ve $\sigma_k^2$ örnek başına gradyan varyansıyla), varyansı $v_k \approx \frac{\eta \sigma_k^2}{2 \lambda_k b}$ olan durağan bir yer değiştirme beklenen karesel kayba $\frac{1}{2}\lambda_k v_k$ katkıda bulunur:

<!--en:6c3053f2-->
$\lambda_k$ eğriliğinin sadeleştiğine dikkat edin: yatay yönler daha geniş bir yarıçapta ($\propto 1/\lambda_k$) dalgalanır, ancak yatay bir yön boyunca birim yer değiştirme kaybı daha az yükseltir ($\propto \lambda_k$). Birbirine dik $d$ özvektörün tamamı üzerinden toplamak ($\sum_{k=1}^d \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$) durağan **aşırı kaybı** verir:

<!--en:9671d8be-->
:eqref:`eq_sgd-excess-loss` tahminini NASA kanat profili özgürültü regresyon veri kümesi ($5$ standartlaştırılmış öznitelik ve $1$ standartlaştırılmış ses basıncı hedefi içeren $n = 1{,}500$ rüzgâr tüneli ölçümü) üzerinde sınıyoruz:

<!--en:ff97bc25-->
Karesel kayıplı doğrusal regresyon için (ek girdiyi sabit bir öznitelik üzerindeki $6$. ağırlık olarak temsil ederek) tam $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ Hesse matrisini, kapalı biçimli $\mathbf{w}^\star$ minimize edicisini, en büyük eğriliği $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$ ve örnek başına gradyan varyansını $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$ olarak hesaplıyoruz:

<!--en:db43ec2e-->
Deneysel aşırı kaybı bu öngörüye karşı ölçmek için `sgd_runs` yerine koyarak örneklenen `num_runs=400` vektörleştirilmiş mini yığın SGD yörüngesini simüle eder; `excess_loss` ise $\frac{1}{2}(\mathbf{w} - \mathbf{w}^\star)^\top \mathbf{H} (\mathbf{w} - \mathbf{w}^\star)$ değerini hesaplar:

<!--en:e0c003da-->
$b = 10$ yığın boyutuyla $\mathbf{w}^\star$ noktasından başlayarak $\eta \in \{0.05, 0.025\}$ değerlerinde üçüncü dönem ($150$ adım) boyunca `excess_loss` ortalamasını alıyor ve $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$ ile karşılaştırıyoruz:

<!--en:836db8ca-->
$b = 10$ değerinde ölçülen aşırı kayıplar ($\eta = 0.05$ için yaklaşık $0.004$ ve $\eta = 0.025$ için $0.002$), $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$ öngörüsüyle yakından eşleşir. Bir modelin her eğitim örneğine tam uyum sağlayacak kapasiteye sahip olduğu ve böylece her $i$ için $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ sağlandığı **aradeğerleme rejiminde** ne olduğuna dikkat edin: bu limitte $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ olur, yineleme $\mathbf{x}^\star$ noktasına yaklaştıkça gürültü küresi yok olur ve sabit adımlı SGD tam minimize ediciye geometrik olarak yakınsar. Çok dönem boyunca eğitilen aşırı parametreli sınıflandırıcılar bu aradeğerleme rejimine yaklaşırken devasa derlemler üzerinde tek geçişle eğitilen büyük dil modelleri $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ olan gürültü sınırlı rejimde kalır.

<!--en:197bb3a8-->
### Yerine Koymadan Örnekleme

<!--en:48966da6-->
Uygulamada veri yükleyiciler mini yığınları yerine koyarak bağımsız biçimde örneklemez; bunun yerine her dönemin başında veri kümesini rastgele karıştırır ve $b$ boyutlu ayrık mini yığınlara böler. $n$ boyutlu sonlu bir kitleden yerine koymadan $b$ farklı örnek çekmek, örnek başına gradyan hataları arasında negatif bir ilinti doğurur ($\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$ olduğundan) ve :eqref:`eq_sgd-variance` mini yığın gradyan varyansını sonlu kitle düzeltme çarpanıyla çarpar (Alıştırma :exref:`ex_sgd-finite-population`):

<!--en:d40c0ffd-->
$b \ll n$ ($1{,}500$ içinden $10$) olduğunda bu çarpan bire çok yakındır ($0.994$); $b = n$ olduğunda ise tam yığın gradyan inişi için gerektiği üzere varyans sıfırlanır. Ayrıca tam bir dönem boyunca rastgele yeniden karıştırma, dönemin $n/b$ adımı boyunca mini yığın gradyan hatalarını birinci mertebeden birbirini götürmeye zorlayarak küçük öğrenme oranlarında yerine koyarak örneklemeye kıyasla daha küçük bir durağan hata sağlar :cite:`Mishchenko.Khaled.Richtarik.2020`.

<!--en:beedd71c-->
### Yığın Boyutu ve Donanım İş Çıkarma Hızı

<!--en:9ac2de5a-->
$\eta\lambda \ll 1$ iken ve $\eta / b$ sabit tutulduğunda $\eta$ öğrenme oranıyla $b$ boyutlu bir mini yığın üzerinde atılan tek bir adım, $(1 - \eta\lambda / b)^b \approx 1 - \eta\lambda$ olduğundan beklenen hatayı $(1 - \eta\lambda)$ oranında büzer ve $\eta / b$ öğrenme oranlı $b$ adet tek örnekli adımla aynı gürültü küresine yerleşir. Yalnızca örnek başına gradyan hesaplamalarıyla sayıldığında bu doğrusal rejim içinde $b$ değerini artırmak öğrenmeyi ne hızlandırır ne de yavaşlatır.

<!--en:d3283d1c-->
Mini yığınları vazgeçilmez kılan şey **donanım amortismanıdır**. Her parametre güncellemesi $b$ değerinden bağımsız sabit bir Python çağrı ve çekirdek başlatma ek yükü doğurur; vektör işlemciler (CPU'lar ve GPU'lar) ise model ağırlıklarını bellekten yalnızca bir kez okurken $b$ örneği paralel değerlendirir (:numref:`chap_performance`). Kanat profili veri kümesi üzerinde hem dönem başına duvar saati süresini hem de işlenen örnek sayısına göre kaybı kıyaslamak için `train_sgd`, $\mathbf{w} = \mathbf{0}$ başlangıcından doğrusal regresyon üzerinde mini yığın SGD çalıştırır ve dönem başına saniye süresiyle birlikte her güncellemeden sonraki tam veri kümesi kaybını döndürür:

<!--en:6ab9e743-->
Şimdi tam yığın gradyan inişinin ($b = 1{,}500$, $\eta = 0.9 < 2/L \approx 0.95$) yanında sabit $\eta / b = 0.005$ oranıyla $b \in \{1, 10, 100\}$ boyunca `train_sgd` çalıştırıyoruz:

<!--en:70bea9ba-->
Eğitim kaybını işlenen toplam örnek sayısına ($b \times \text{updates}$) karşı çizdirmek dört yığın boyutunun tamamının örnek verimliliğini üst üste bindirir:

<!--en:3d53bde8-->
$b = 100$ örnek üzerindeki bir güncelleme kabaca $b = 1$ üzerindeki bir güncellemeyle aynı duvar saati süresini alır; bu da işlenen örnek başına bire bir aynı kayıp eğrisini izlerken $b = 100$ dönemini neredeyse $50\text{--}100\times$ daha hızlı kılar. Ayrıca $\eta \propto b$ doğrusal ölçeklemesinin nerede bozulduğuna dikkat edin: $\eta / b = 0.005$ oranını sabit tutmak $b = 100$ noktasında öğrenme oranını $\eta = 0.5$ düzeyine iter; burada $\eta L = 0.5 \times 2.10 = 1.05$ artık $2$ değerine kıyasla küçük değildir (:eqref:`eq_sgd-noise-ball` içindeki $(2 - \eta\lambda)^{-1}$ paydasını şişirir) ve $b \approx 190$ ötesindeki her yığın boyutu $\eta < 2/L \approx 0.95$ kararlılık tavanını ihlal eder. Bu kritik yığın boyutu geçişini :numref:`sec_batch_size` içinde sistematik olarak inceliyoruz.

<!--en:30ac03ff-->
## Özet

<!--en:73a77c60-->
Mini yığın SGD gradyanı $b$ örnekten tahmin ederek adım başına çağrı ve bellek bant genişliği maliyetlerini mini yığın üzerine yayarken örnekleme varyansını $\operatorname{tr}(\boldsymbol{\Sigma})/b$ değerine (yerine koymadan örneklemede çarpı $(n-b)/(n-1)$) düşürür. Sabit bir $\eta$ öğrenme oranı altında yinelemeler, $\lambda$ eğriliği boyunca koordinat varyansı $\frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$ olan ve en yatay yönlerde en geniş boyuta ulaşan durağan bir **gürültü küresine** yakınsar. Tüm modlar üzerinden karesel kayıp katkılarını toplamak $\lambda$ eğriliğini sadeleştirir ve yalnızca model optimumda her eğitim örneğine tam aradeğerleme yaptığında sıfırlanan $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ beklenen durağan **aşırı kaybını** bırakır. $\eta L \ll 1$ olduğu sürece hem örnek başına geçiş ilerlemesi hem de durağan gürültü tabanı $\eta$ ve $b$ büyüklüklerine yalnızca $\eta/b$ oranları üzerinden bağlıdır; ta ki $\eta \propto b$ kuralıyla $b$ değerini artırmak $\eta < 2/L$ deterministik eğrilik tavanına yaklaşana dek.

<!--en:2294243a-->
## Alıştırmalar

<!--en:62bf73a2-->
1. **Rastgele bir veri kümesi olarak gürültü.** Birim varyanslı Gauss gradyan gürültüsüyle $f(\mathbf{x}) = 0.1 x_1^2 + 2x_2^2$ üzerinde `sgd_2d` çalıştırmanın, $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{C})$ olmak üzere $f(\mathbf{x}, \mathbf{w}) = 0.1 (x_1 - w_1)^2 + 2 (x_2 - w_2)^2$ üzerinde tek örnekli SGD çalıştırmaya eşdeğer olduğunu gösterin ve $\mathbf{C}$ kovaryansını belirleyin.
   :exlabel:`ex_sgd-noise-dataset`

<!--en:7a1d1555-->
1. [code] **Bir $1/t$ çizelgesinin sabiti.** ● $\sigma^2$ varyanslı gradyan gürültüsü ve $\eta_t = c / (t + t_0)$ öğrenme oranı altında $\lambda$ eğrilikli tek boyutlu karesel bir fonksiyon için:
   :exlabel:`ex_sgd-one-over-t`
    1. $e_t = \mathbb{E}[x_t^2]$ için tam özyinelemeyi yazın ve $c > 1/(2\lambda)$ olduğunda $A = c^2 \sigma^2 / (2 c \lambda - 1)$ çıktığını göstermek üzere $e_t \approx A/t$ asimptotik biçimini yerine koyun. Hangi $c$ değeri $A$ katsayısını en aza indirir?
    1. $e_0 = 25$ başlangıcından $t_0 = 20$ ve $c \in \{1, 2.5, 5, 10\}$ ile $t = 10^6$ adımına kadar $\lambda = 0.2, \sigma = 1$ üzerinde $e_t$ için deterministik özyinelemeyi çalıştırın; log–log eksenlerde $t$ karşısında $t\,e_t$ çizdirin ve neden tek bir $c$ değerinin hem $\lambda_1 = 0.2$ hem de $\lambda_2 = 4$ için aynı anda en uygun olamadığını açıklayın.

<!--en:f290484c-->
1. [code] **Sonlu kitle çarpanı ve yeniden karıştırma.**
    1. $\mathbf{e}_i = \nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})$ olsun. $\sum_{i=1}^n \mathbf{e}_i = \mathbf{0}$ eşitliğini kullanarak $\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\operatorname{tr}\boldsymbol{\Sigma}/(n - 1)$ olduğunu gösterin ve :eqref:`eq_sgd-finite-population` bağıntısını türetin. Kanat profili veri kümesinin örnek başına `G` gradyanları üzerinde yerine koyarak ve yerine koymadan çekilen $b \in \{10, 100, 500, 1000\}$ değerleri için formülü deneysel olarak doğrulayın.
       :exlabel:`ex_sgd-finite-population`
    1. Alıştırma :exref:`ex_sgd-noise-dataset` dağılımından $n = 100$ adet $\mathbf{w}_i$ vektörü çekin ve $\eta \in \{0.1, 0.01\}$ oranlarında yerine koyarak örneklenen 20 dönemlik SGD yörüngelerini dönem başına yeniden karıştırmayla karşılaştırın.
       :exlabel:`ex_sgd-reshuffling`

<!--en:2ed4333a-->
1. [code] **Eğitim sırasında gradyan varyansı.** ●
   :exlabel:`ex_sgd-variance-training`
    1. Kanat profili doğrusal modelinde $\mathbf{w} = \mathbf{0}$ noktasındaki $\operatorname{tr}\boldsymbol{\Sigma}$ değerini $\mathbf{w} = \mathbf{w}^\star$ noktasındaki değerle karşılaştırın.
    1. Kanat profili verisi üzerinde iki katmanlı bir ReLU MLP ($64$ gizli birim) modelini $10$ dönem ($b = 10, \eta = 0.05$) eğitin ve (`W1`, `b1`, `W2`, `b2` genelinde ayrıştırılmış olarak) ilkleme anındaki $\operatorname{tr}\boldsymbol{\Sigma}$ değerini eğitim sonrasındaki değerle karşılaştırın.

<!--en:9477e62a-->
1. [code] **Yığın boyutu ve öğrenme oranı ölçeklemesi.** ● Kanat profili doğrusal regresyon modelinde $b = 10$ için $\eta = 0.05$ sabitleyin ve hem doğrusal ölçekleme ($\eta \propto b$) hem de karekök ölçeklemesi ($\eta \propto \sqrt{b}$) altında $b \in \{1, 10, 100, 1500\}$ değerlerini sınayın. $L = 2.10$ kullanarak hangi yapılandırmaların ıraksadığını açıklayın ve $b = 100, \eta = 0.5$ seçiminin neden $b = 10, \eta = 0.05$ seçiminden biraz daha yüksek bir tabana sahip olduğunu açıklamak için :eqref:`eq_sgd-noise-ball` aracılığıyla `H` matrisinin $6$ özvektörünün tamamı boyunca tam durağan aşırı kaybı hesaplayın.
   :exlabel:`ex_sgd-batch-lr`

<!--en:4f71e3ad-->
[Tartışmalar](https://d2l.discourse.group/t/497)

<!--en:57b439c6-->
[Tartışmalar](https://d2l.discourse.group/t/1067)

<!--en:b0d9b1a2-->
Stokastik ve mini yığın gradyan inişi<br>**örneklenmiş gradyanlar · durağan gürültü küresi · Robbins–Monro azalması · mini yığın varyansı · aşırı kayıp · donanım iş çıkarma hızı**

<!--en:f7d80d4e-->
::: {.slide title="Tam Yığın Gradyan İnişi Neden Olanaksızdır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:ecfa25ed-->
- **Tam yığın maliyet patlaması:** ImageNet ($n = 1.28\text{M}$) üzerinde $450{,}000$ güncelleme boyunca $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$ hesaplamak $450{,}000$ tam veri kümesi geçişi gerektirirdi ($b = 256$ değerindeki $90$ dönemden $5{,}000\times$ daha fazla hesaplama).

<!--en:62baf0b6-->
- **Mini yığın verimliliği ($b = 256$):** Yokuş aşağı yönü adım başına $1/5{,}000$ maliyetle tahmin eder.

<!--en:bb8d9199-->
- **Temel ödünleşim:** $b \ll n$ örnek örneklemek, sabit oranlı yinelemeleri durağan bir gürültü küresine hapseden **gradyan gürültüsü** enjekte eder.

<!--en:4d9a9224-->
::: {.slide title="Yansız Örneklenmiş Gradyanlar ve Gürültü Ayrışımı"}

<!--en:46ec1b9c-->
[Stokastik Gradyanlar]{.kicker}

<!--en:b20edfdf-->
- **Yansız tahmin edici:** $i \sim \text{Uniform}\{1, \ldots, n\}$ çekmek $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$ eşitliğini verir.

<!--en:4961d2a9-->
- **Sinyal artı gürültü ayrışımı:**
  $$\nabla f_i(\mathbf{x}_t) = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t, \qquad \mathbb{E}[\boldsymbol{\xi}_t \mid \mathbf{x}_t] = \mathbf{0}$$

<!--en:36725e0a-->
- **$\mathbf{x}^\star$ noktasında sıfırlanmayan gürültü:** $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ olduğu yerde bile örnekler uzlaşmadığı sürece tekil gradyanlar $\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$ olur ve sabit oranlı yinelemeleri sürekli $\mathbf{x}^\star$ dışına iter.

<!--en:9e8359a3-->
::: {.slide title="Vadide SGD: Bir Gürültü Bulutuna Geçici İniş"}

<!--en:b6f5ea38-->
[Vadi Simülasyonu]{.kicker}

<!--en:d2043201-->
- $\eta = 0.1$ değerinde $300$ adım boyunca $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4.0$) vadisine bağımsız birim varyanslı $\xi_1, \xi_2 \sim \mathcal{N}(0, 1)$ Gauss gürültüsü eklemek iki aşamayı ortaya çıkarır:
  1. **Geçiş aşaması (1–100. adımlar):** Deterministik $\|\nabla f(\mathbf{x})\|$ gradyanı $\boldsymbol{\xi}$ gürültüsüne baskın çıkar ve yinelemeyi $(-5, -2)$ noktasından $(0, 0)$ yönüne sürer.
  2. **Durağan aşama (100+ adımlar):** Orijin yakınında $\|\nabla f(\mathbf{x})\|$ gürültü düzeyine küçülür ve yinelemeyi yatay $x_1$ ekseni boyunca uzamış bir bulutun içine hapseder.

<!--en:267e1984-->
::: {.slide title="Gürültü Küresinin Durağan Varyansını Türetme"}

<!--en:d187213b-->
[İkinci Moment Özyinelemesi]{.kicker}

<!--en:8dfc6501-->
- **1B gürültülü evrim ($x_{t+1} = (1 - \eta\lambda)x_t - \eta\xi_t$):** Karesini alıp beklenti hesaplamak ($\mathbb{E}[x_t\xi_t] = 0$) deterministik büzülmeyi gürültü enjeksiyonundan ayırır:
  $$\mathbb{E}\big[x_{t+1}^2\big] = (1 - \eta\lambda)^2\,\mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2$$

<!--en:d0335cd1-->
- **Durağan denge ($0 < \eta < 2/\lambda$):** $\mathbb{E}[x_{t+1}^2] = \mathbb{E}[x_t^2] = \mathbb{E}[x_\infty^2]$ eşitlemesi **gürültü küresini** verir:
  $$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\,\sigma^2}{\lambda\,(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$

<!--en:0f26254b-->
::: {.slide title="Durağan Gürültü Küresini Yöneten Üç Yasa"}

<!--en:f3086122-->
[Geometrik Yorum]{.kicker}

<!--en:ebec19d4-->
- **1. Kararlılık tavanı korunur:** $\eta \to 2/\lambda$ iken $(2 - \eta\lambda) \to 0$ olur; varyans deterministik limitte (vadide $\eta < 0.5$) patlar.

<!--en:df1a209b-->
- **2. Ters eğrilik ölçeklemesi ($\propto 1/\lambda$):** Yatay yönler hem daha yavaş geçiş sönümlemesine ($\eta\lambda$) hem de daha geniş durağan dalgalanmalara ($\lambda_2 = 4.0$ eksenine göre $\lambda_1 = 0.2$ boyunca $16\times$ daha yüksek varyans) maruz kalır.

<!--en:48aa7909-->
- **3. Doğrusal $\eta/b$ ölçeklemesi:** $\eta\lambda \ll 1$ için durağan varyans $\frac{\eta\sigma^2}{2\lambda b}$ olarak ölçeklenir; $\eta$ oranını yarıya indirmek veya $b$ değerini ikiye katlamak gürültü küresini yarıya indirir.

<!--en:bfa50525-->
::: {.slide title="10 000 Çalıştırmalı Simülasyon Gürültü Küresi Formülünü Doğrular"}

<!--en:63718f6d-->
[Deneysel Doğrulama]{.kicker}

<!--en:2c6eef42-->
- Vadide ($\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$) $\eta = 0.1$ ve $\eta = 0.05$ oranlarında $2{,}000$ adım boyunca $10{,}000$ bağımsız SGD yörüngesini simüle ediyoruz:
  - Oran $\eta = 0.1$ iken: ölçülen varyanslar $1\%$ hata payı içinde $\frac{\eta}{\lambda(2-\eta\lambda)} = (0.2525, 0.0156)$ ile eşleşir.
  - Oran $\eta = 0.05$ iken: yatay varyans yarıya inerek $0.1256$ değerine yaklaşırken $2 - \eta\lambda_2$ terimi $1.6 \to 1.8$ yükseldiği için dik varyans yarıdan biraz daha fazla düşer ($0.0156 \to 0.0069$).

<!--en:b85b14de-->
::: {.slide title="Gürültü Tabanını Ortadan Kaldırma: Robbins–Monro Koşulları"}

<!--en:1ce1ae4f-->
[Azalan Adım Büyüklükleri]{.kicker}

<!--en:ca14110b-->
- Gürültü altında tam $\mathbf{x}_t \to \mathbf{x}^\star$ yakınsaması için **Robbins–Monro koşulları (1951)**:
  $$\sum_{t=1}^{\infty} \eta_t = \infty \qquad \text{and} \qquad \sum_{t=1}^{\infty} \eta_t^2 < \infty$$

<!--en:95f182c6-->
- **Sonsuz yol bütçesi ($\sum \eta_t = \infty$):** Herhangi bir ilklemeden $\mathbf{x}^\star$ noktasına ulaşır (erken donan $\eta_0\gamma^t$ geometrik azalması bunu ihlal eder).

<!--en:fc1a40a4-->
- **Sonlu birikimli gürültü ($\sum \eta_t^2 < \infty$):** Kuyruk varyansını sıfıra büzer ($O(1/t)$ ortalama kare hatası azalmasıyla $\eta_t = \frac{c}{t+t_0}$ ile sağlanır).

<!--en:f20670c4-->
::: {.slide title="Mini Yığın Ortalaması ve 1/b Varyans Azaltma Yasası"}

<!--en:9c96161c-->
[Mini Yığın SGD]{.kicker}

<!--en:198e994a-->
Mini yığın SGD, $t$. adımda çekilen $b$ örneklik $\mathcal{B}_t$ kümesi boyunca gradyanın ortalamasını alır:

<!--en:147ba75f-->
- **Örnek başına gradyan kovaryansı:** Toplam varyansı $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$ olmak üzere $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ olsun.

<!--en:9688de18-->
- **Varyans $1/b$ olarak ölçeklenir:** Yerine koyarak yapılan $b$ bağımsız çekilişte kovaryans $b$ değerine bölünür:
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}_t)}{b}$$

<!--en:d8e155e8-->
- **$\eta / b$ gürültü küresi değişmezliği:** Gürültü küresinde $\sigma^2 \leftarrow \sigma^2 / b$ koymak $\eta\lambda \ll 1$ için $\mathbb{E}[x_\infty^2] \approx \frac{\eta}{b}\cdot\frac{\sigma^2}{2\lambda}$ sonucunu verir: **$b$ değerini ikiye katlamak ile $\eta$ oranını yarıya indirmek bire bir aynı durağan gürültü küresini üretir**.

<!--en:87dbd50d-->
::: {.slide title="Durağan Aşırı Kayıp: Eğrilik Neden Sadeleşir?"}

<!--en:423e5cf1-->
[Eğitimin Durakladığı Nokta]{.kicker}

<!--en:7f25f273-->
- **Koordinat varyansı ve kayıp eğriliği:** Özvektör $k$ boyunca ($\lambda_k$ eğriliği, $\sigma_k^2$ gürültü varyansı) durağan parametre varyansı $v_k \approx \frac{\eta\sigma_k^2}{2\lambda_k b}$ olur.

<!--en:50224b03-->
- **Tam $\lambda_k$ sadeleşmesi:** Karesel kayıpta $\frac{1}{2}\lambda_k$ ile çarpmak her modda $\lambda_k$ eğriliğini sadeleştirir: $\frac{1}{2}\lambda_k v_k = \frac{\eta\sigma_k^2}{4b}$.

<!--en:015bf6a1-->
- **Eğrilikten bağımsız toplam aşırı kayıp:** Tüm $d$ mod üzerinden toplamak ($\sum_k \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$) şu sonucu verir:
  $$\mathbb{E}\big[f(\mathbf{x}_\infty)\big] - f(\mathbf{x}^\star) \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$$

<!--en:ffc1f205-->
::: {.slide title="NASA Kanat Profili Veri Kümesinde Aşırı Kaybı Sınama"}

<!--en:c4757c7b-->
[Tam Veri Ölçümleri]{.kicker}

<!--en:c6d27dc6-->
- Standartlaştırılmış NASA kanat profili özgürültü veri kümesinde ($n = 1{,}500$ rüzgâr tüneli örneği, $5$ öznitelik $+ 1$ ek girdi $= 6$ ağırlık), karesel kayıplı doğrusal regresyonun tam kapalı biçimli bir Hesse matrisi ve $\mathbf{w}^\star$ minimize edicisi vardır:
  $$\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$$

<!--en:df5be1be-->
- En büyük özdeğer $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$ değerindedir ve $\mathbf{w}^\star$ noktasında $1{,}500$ adet örnek başına gradyanın ($\mathbf{g}_i = (\mathbf{x}_i^\top\mathbf{w}^\star - y_i)\mathbf{x}_i$) tamamını hesaplamak $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$ sonucunu verir.

<!--en:4d263c37-->
::: {.slide title="Veride Ölçülen Aşırı Kayıp η tr Σ / (4b) İfadesiyle Eşleşir"}

<!--en:1915288f-->
[Kuram ve Deney]{.kicker}

<!--en:42cb59b7-->
- $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) = 3.24$ ile $b = 10$ yığın boyutunda formülümüz şu değerleri öngörür:
  - Oran $\eta = 0.05$ iken: $f(\mathbf{w}^\star) \approx 0.242$ değerinin $\frac{0.05 \times 3.24}{4 \times 10} \approx 0.0041$ üzerinde.
  - Oran $\eta = 0.025$ iken: $\frac{0.025 \times 3.24}{4 \times 10} \approx 0.0020$.

<!--en:6ae7b80d-->
- Üçüncü dönem boyunca $400$ bağımsız mini yığın SGD çalıştırmasının ortalamasını almak $2 \times 10^{-4}$ hata payı içinde uyumu doğrular.

<!--en:c57986b6-->
::: {.slide title="Aradeğerleme Rejimi ve Gürültü Sınırlı Rejim"}

<!--en:e1123082-->
[Gürültü Küresi Ne Zaman Kaybolur?]{.kicker}

<!--en:85d7b249-->
$\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ aşırı kayıp formülü, örneklerin $\mathbf{x}^\star$ noktasında uzlaşıp uzlaşmamasına bağlı olarak birbirinden kökten farklı iki eğitim rejimini ortaya koyar:

<!--en:bf8da6ba-->
| Eğitim rejimi | $\mathbf{x}^\star$ noktasında örnek başına gradyanlar | Gürültü izi $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | Sabit oranlı SGD davranışı | Derin öğrenme örneği |

<!--en:6dc0a6f1-->
| **Eksik parametreli / gürültülü etiket rejimi** | Örnekler uzlaşmaz ($\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$, yalnızca $\frac{1}{n}\sum_i \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$) | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ | $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ aşırı kaybında duraklar; **$\eta_t \to 0$ öğrenme oranı azalması gerektirir** | Kanat profili regresyonu; devasa derlemlerde tek geçişli LLM ön eğitimi |

<!--en:e7b9fa1b-->
| **Aradeğerleme rejimi** | Model her eğitim örneğine tam uyum sağlar (her $i$ için $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$) | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ | $\mathbf{x}_t \to \mathbf{x}^\star$ iken gürültü küresi kendiliğinden büzülür; **geometrik yakınsar** | Sıfır kayba kadar çok dönem eğitilen aşırı parametreli sınıflandırıcılar |

<!--en:a7f174fd-->
::: {.slide title="Yerine Koymadan Örnekleme ve Rastgele Yeniden Karıştırma"}

<!--en:dfb30e84-->
[Uygulamadaki Veri Yükleyiciler]{.kicker}

<!--en:ac1fa555-->
Gerçek veri yükleyiciler mini yığınları yerine koyarak çekmez; her dönemde $n$ örneği rastgele karıştırır ve $b$ boyutlu ayrık mini yığınlara dilimler:

<!--en:e094aaa5-->
- **Sonlu kitle varyans düzeltmesi:** $n$ adet örnek başına gradyan hatasının toplamı sıfır olduğundan ($\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$), bir mini yığındaki farklı örnekler hafifçe negatif ilintilidir ($\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\frac{\operatorname{tr}\boldsymbol{\Sigma}}{n-1}$) ve varyans şu çarpanla ölçeklenir:
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\cdot\frac{n - b}{n - 1}$$

<!--en:db5bdb52-->
- **Uç durum denetimleri:** $b = 10, n = 1{,}500$ değerlerinde çarpan $0.994 \approx 1$ olur; $b = n$ durumunda ise tam yığın gradyan inişi için gerektiği üzere varyans sıfırlanır ($0$).

<!--en:107558b7-->
- **Dönem düzeyinde sadeleşme:** $n/b$ adımlık bir tam geçiş boyunca rastgele yeniden karıştırma birinci mertebeden gradyan hatalarının dönem toplamını sıfıra zorlayarak küçük $\eta$ değerlerinde durağan gürültü küresini daha da küçültür (Mishchenko vd., 2020).

<!--en:d3382b4a-->
::: {.slide title="Donanım Amortismanı: 100 Örnek 1 Örnekle Aynı Maliyettedir"}

<!--en:c3911eda-->
[İş Çıkarma Hızı Kıyaslaması]{.kicker}

<!--en:90a213a1-->
- Her optimize edici güncellemesi $b$ değerinden bağımsız sabit Python çağrısı, otomatik türev çizgesi, çekirdek başlatma ek yükü ve ağırlık belleği okumaları öder.

<!--en:af3a9895-->
- Sabit $\eta / b = 0.005$ oranında $1{,}500$ örneklik kanat profili veri kümesi üzerinde:
  - Yığın boyutu $b = 1$ ($1{,}500$ güncelleme/dönem) ve $b = 100$ ($15$ güncelleme/dönem) seçeneklerinin ikisi de *güncelleme başına* yaklaşık bir milisaniye sürer; bu da $b = 100$ seçimini **dönem başına $50\text{--}100\times$ daha hızlı** yapar.

<!--en:7298dff2-->
::: {.slide title="Örnek Verimliliği ve η ∝ b Doğrusal Ölçeklemesinin Bozulduğu Yer"}

<!--en:f1f4a44f-->
[Örnek Başına İlerleme]{.kicker}

<!--en:ac28137c-->
- **Küçük yığın eğrileri neden üst üste biner:** Sabit $\eta / b = 0.005$ ve $\eta\lambda \ll 1$ koşullarında $\eta/b$ oranlı $b$ adım $(1 - \eta\lambda/b)^b \approx 1 - \eta\lambda$ büzülmesi sağlayarak işlenen örnek başına $\eta$ büyüklüğündeki tek bir adımla eşleşir.

<!--en:bc88d1be-->
- **$2/L$ eğrilik tavanı yakınında bozulma:**
  - Yığın boyutu $b = 100$ değerinde $\eta = 0.5$ seçimi $\eta L = 0.5 \times 2.10 = 1.05$ verir; $(2 - \eta L)^{-1}$ gürültü küresi paydasını şişirerek son dönem kaybını hafifçe yükseltir ($0.246$ karşısında $0.248$).
  - Eşik $b_{\max} = \frac{2/L}{0.005} \approx 190$ değerinin ötesinde doğrusal ölçekleme $\eta < 2/L \approx 0.95$ koşulunu ihlal eder ve ıraksar.

<!--en:de4be7ab-->
::: {.slide title="Kavram Kontrolü: Gürültü Küresi, Aşırı Kayıp ve Yığın Boyutu"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:fdbfa154-->
Her mini yığın SGD senaryosunda sonucu hesaplayın:

<!--en:31577dd3-->
1. **Yığın boyutunu dört katına çıkarmak:** Küçük adım rejiminde ($\eta\lambda \ll 1$), $\eta$ oranını sabit tutarken yığın boyutunu $b = 16$ değerinden $b = 64$ değerine çıkarırsanız durağan aşırı kayıp hangi çarpanla değişir? Ayrıca $\eta$ oranını da $4\times$ ölçeklerseniz ne olur?

<!--en:f0898de7-->
2. **Eşyönsüz gürültü küresi ve eşyönlü aşırı kayıp:** Eşit gradyan gürültü varyansına ($\sigma_1^2 = \sigma_2^2 = 1$) sahip vadide ($\lambda_1 = 0.2, \lambda_2 = 4.0$) küçük $\eta$ için $\mathbb{E}[x_{\infty,1}^2] / \mathbb{E}[x_{\infty,2}^2]$ durağan koordinat varyanslarının oranı nedir ve aşırı kayba katkılarının oranı nedir?

<!--en:9fba46c1-->
3. **Doğrusal ölçekleme tavanı:** Bir kayıp yüzeyinin en büyük eğriliği $L = 5.0$ ise ve $b = 8$ değerinde $\eta = 0.02$ ($\eta/b = 0.0025$) ayarladıysanız $\eta = 0.0025\,b$ doğrusal ölçeklemesi hangi $b$ yığın boyutunda $2/L$ deterministik kararlılık limitine çarpar?

<!--en:7715016c-->
::: {.slide title="Kavram Kontrolü: Gürültü Küresi, Aşırı Kayıp ve Yığın Boyutu (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:3122394b-->
1. $\eta$ oranını sabit tutmak $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ aşırı kaybını **$4\times$** düşürür; $\eta$ oranını da $4\times$ ölçeklemek $\eta / b$ oranını sabit tutarak aşırı kaybı **değiştirmez** (ancak tabana $4\times$ daha az güncellemede ulaşır).

<!--en:e619d524-->
2. Koordinat varyansı $1/\lambda$ ile ölçeklendiğinden $x_1$ boyunca $\mathbb{E}[x_{\infty,1}^2]/\mathbb{E}[x_{\infty,2}^2] \approx 4.0 / 0.2 =$ **$20\times$ daha geniştir**; $\frac{1}{2}\lambda_k \mathbb{E}[x_{\infty,k}^2] \approx \frac{\eta\sigma_k^2}{4b}$ aşırı kaybında ise $\lambda_k$ sadeleşir ve her iki eksen **eşit katkıda bulunur ($1:1$)**.

<!--en:4cecfc85-->
3. Kararlılık limiti $2/L = 2/5.0 = 0.4$ olup doğrusal ölçekleme bu limite **$b = 0.4 / 0.0025 = 160$ örnekte** ulaşır.

<!--en:faf2dff9-->
::: {.slide title="Özet: Stokastik ve Mini Yığın Gradyan İnişi"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:65666ad7-->
| Büyüklük / yasa | Matematiksel formül | Ölçekleme bağımlılığı | Uygulamadaki karşılığı |

<!--en:c779ed4a-->
| **Mini yığın gradyan varyansı** | $\mathbb{E}\|\mathbf{g}_t - \nabla f\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\frac{n-b}{n-1}$ | Varyans $\propto 1/b$; standart sapma $\propto 1/\sqrt{b}$ | $100\times$ daha büyük yığın gradyan hatası standart sapmasını $10\times$ keser |

<!--en:190a72fa-->
| **Durağan gürültü küresi** | $\mathbb{E}[x_\infty^2] = \frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$ | $\eta/b$ oranıyla doğru, $\lambda$ eğriliğiyle ters orantılı ölçeklenir | Yatay yönler en geniş parametre yarıçapı boyunca dalgalanır |

<!--en:4f616e47-->
| **Durağan aşırı kayıp** | $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ | $\lambda_k$ eğriliği sadeleşir; $\eta/b$ ve $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ ile orantılıdır | Aradeğerleme modellerinde ($\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)=0$) sıfırlanır; aksi halde öğrenme oranı azalması gerekir |

<!--en:fb727913-->
| **Robbins–Monro koşulları** | $\sum_t \eta_t = \infty,\; \sum_t \eta_t^2 < \infty$ | $\eta_t = c/(t+t_0)$ seçimi $\mathbb{E}\|\mathbf{x}_t - \mathbf{x}^\star\|^2 = O(1/t)$ verir | Sonsuz yol bütçesi + sonlu birikimli gürültü varyansı |

<!--en:1bb7e23e-->
| **Doğrusal ölçekleme rejimi** | $\eta L \ll 2$ için $\eta(b) \propto b$ | Sabit $\eta/b$ oranında örnek başına aynı ilerleme ve aynı gürültü tabanı | $b_{\text{crit}}$ noktasına dek (§{sec_batch_size}) adım başına ek yükü paralel donanıma yayar |
