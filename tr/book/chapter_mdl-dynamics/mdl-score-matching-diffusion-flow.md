<!--en:db139de8-->
# Skor Eşleştirme ve Difüzyon Modelleri

<!--en:9cebfb25-->
Gauss gürültüsünü veriye nasıl dönüştüreceğimizi biliyoruz: ters zamanlı SDE'yi ya da olasılık akışı ODE'sini entegre edin. İkisi de karşılığında tek bir şey ister: uğradıkları her noktada gürültülendirilmiş verinin $\nabla\log p_t$ skoru. Önceki bölümün iki modlu karışımı için bu skoru kapalı bir formül sağlıyordu. Görüntüler ise hiçbir formül olmadan yalnızca örneklerle gelir. Burada örnekler, bir görüntü eğitim kümesini temsilen o karışımdan çekilen 4096 örnektir. Tek bir noktada bile doğrudan hesaplayamadığımız bir vektör alanını öğrenmek zorundayız.

<!--en:fe14b46a-->
Maksimum olabilirlikle bir yoğunluk uydurup türevini almak işe yaramaz; çünkü bir ağ çıktısının üsteli biçimindeki esnek bir yoğunluk tüm uzay üzerinden bir integral olan normalleştirme sabitine ihtiyaç duyar. Aapo Hyvärinen 2005 yılında skorun hiçbir normalleştirici gerektirmediğini ve kısmi integrasyonun bilinmeyen veri skorunu amaç fonksiyonundan düşürdüğünü gözlemledi :cite:`Hyvarinen.2005`. Pascal Vincent ise bundan da yalın bir gerçeği fark etti :cite:`Vincent.2011`: Gürültülendirilmiş verinin skoru, gürültülü bir noktayı üretmiş olabilecek temiz noktalar üzerinden temiz noktaya geri dönen yönün ortalamasıdır. Bu yön her eğitim çifti için bilindiğinden sıradan en küçük kareler yöntemi skoru yalnızca örneklerden öğrenir.

<!--en:70b63969-->
Difüzyon modelleri tam olarak bu yolla eğitilir: standart "eklediğin gürültüyü tahmin et" kaybı, özel bir ağırlıklandırmaya sahip bu regresyondan ibarettir. En bilinen iki örnekleyicileri olan DDPM ve DDIM de yeni bir denklem getirmez: her biri elimizde zaten var olan bir denklemi ayrıklaştırır. Tek boyutlu bir Gauss dağılımı, karışım üzerinde sınamadan önce her iddiayı elle doğrulayabileceğimiz somut bir sayıya dönüştürür.

<!--en:685ac24e-->
Bu bölümde hiçbir sinir ağı eğitilmiyor. Tek bir gürültü düzeyindeki skoru tam olarak çözülebilecek kadar küçük bir modelle en küçük kareler üzerinden öğreniyoruz. Ardından örnekleyiciler, ölçtüğümüz her hatanın yalnızca örnekleyicinin kendisine ait olması için karışımın tam skoru üzerinde inceleniyor: önce yetersiz kaldığı ortaya çıkan tek bir gürültü düzeyinde, sonra tüm düzeylerde birden. Sona doğru bir kez de her düzeyde en küçük karelerle uydurulmuş skorlar üzerinde bir örnekleyici çalıştırılıyor. Sinir ağları ve onların hataları buradaki üç temel sonuç üzerine inşa edilen :numref:`chap_diffusion` konusudur: Vincent teoremi, DDPM ile :numref:`sec_mdl-sdes` içindeki varyansı koruyan SDE arasındaki özdeşlik ve DDIM ile Euler yöntemi arasındaki özdeşlik. Hyvärinen özdeşliğinin ispatı ve kılavuzlama alt bölümü ilk okumada atlanabilir.

<!--en:10879995-->
## Skoru Öğrenme

<!--en:dfd823bd-->
Uygulamada $d$ girdili ve $d$ çıktılı bir sinir ağı olan ve verinin skoruna yaklaşıklık yapan bir $\mathbf{s}_{\boldsymbol{\theta}}$ vektör alanı istiyoruz; üstelik elimizde yalnızca örnek çekme olanağı var. İlk görevimiz modeli gerçek alanla karşılaştıran ve örneklerden hesaplayabileceğimiz bir amaç fonksiyonu kurmaktır.

<!--en:b73880d9-->
### Normalleştiricisiz Bir Amaç Fonksiyonu

<!--en:401c0cfd-->
Bir sinir ağı bir olasılık yoğunluğunu en esnek biçimde bir enerji fonksiyonu üzerinden tanımlar: *enerji tabanlı model*, bir $E_{\boldsymbol{\theta}}$ ağı ve $Z_{\boldsymbol{\theta}} = \int e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\, d\mathbf{x}$ normalleştiricisiyle $p_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}/Z_{\boldsymbol{\theta}}$ biçimindedir :cite:`LeCun.Chopra.Hadsell.ea.2006`. Maksimum olabilirlik, $\boldsymbol{\theta}$ her güncellendiğinde değişen $d$ boyutlu bir integral olan $\nabla_{\boldsymbol{\theta}} \log Z_{\boldsymbol{\theta}}$ terimine ihtiyaç duyar. $\mathbf{x}$ değişkenine göre alınan skor ise bu sabiti hiç görmez: $Z_{\boldsymbol{\theta}}$ terimi $\mathbf{x}$ bakımından sabit olduğundan $\nabla_{\mathbf{x}} \log p_{\boldsymbol{\theta}} = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}$ olur.

<!--en:f0c1265e-->
Bu nedenle yoğunluklar yerine vektör alanlarını karşılaştırırız. Verinin skoru $\nabla\log p$ olmak üzere **açık skor eşleştirme** amacı, iki alan arasındaki verinin bulunduğu bölgelere göre ağırlıklandırılmış ortalama karesel uzaklıktır:

<!--en:04c6cab0-->
Bu amaç fonksiyonu tam olarak model alanı verinin kütle taşıdığı her yerde veri skoruna eşit olduğunda sıfırdır. $\mathbf{s}_{\boldsymbol{\theta}}$ alanı bir $q$ yoğunluğunun skoru olduğunda bu ifade, böyle bir ıraksamanın neyi görüp neyi göremediğini de tartışan :numref:`sec_mdl-fisher-divergence` içindeki Fisher ıraksamasıdır. Burada ise $d$ çıktılı bir ağ herhangi bir fonksiyonun gradyanı olmak zorunda olmadığından $\mathbf{s}_{\boldsymbol{\theta}}$ herhangi bir vektör alanı olabilir. Amaç fonksiyonu normalleştiriciyi ortadan kaldırmıştır ama bilmediğimiz tek alan olan $\nabla \log p$ terimini hâlâ barındırır. Hyvärinen'in kısmi integrasyonu bu terimi de ortadan kaldırır.

<!--en:8cf629a0-->
**Önerme (Hyvärinen özdeşliği).** *$p$ düzgün pozitif bir yoğunluk ve $\mathbf{s}_{\boldsymbol{\theta}}$ düzgün bir vektör alanı olsun; $\|\mathbf{x}\| \to \infty$ iken $p(\mathbf{x})\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \to \mathbf{0}$ sağlansın ve aşağıdaki tüm beklentiler sonlu olsun. Bu durumda,*

<!--en:65751b4b-->
*bağıntısı geçerlidir; burada $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \sum_i \partial s_i / \partial x_i$ diverjanstır ve $C = \tfrac12\mathbb{E}_p\|\nabla\log p\|^2$ sabiti $\boldsymbol{\theta}$ parametrelerine bağlı değildir.*

<!--en:cf5f4716-->
**İspat.** :eqref:`eq_mdl-esm-objective` içindeki kareyi açın. $\tfrac12 \mathbb{E}\|\nabla \log p\|^2$ terimi $C$ sabitidir, $\tfrac12 \mathbb{E}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ terimi :eqref:`eq_mdl-hyvarinen` içinde olduğu gibi kalır ve geriye çapraz terimi dönüştürmek kalır. Tek boyutta,

<!--en:e5c63501-->
yazılır ve $\left[ s_{\boldsymbol{\theta}} \, p \right]_{-\infty}^{\infty} = 0$ sınır terimiyle kısmi integrasyon uygulandığında geriye $+\int s_{\boldsymbol{\theta}}'(x)\, p(x)\, dx = \mathbb{E}_p[s_{\boldsymbol{\theta}}']$ kalır. Bu, :numref:`sec_mdl-stein-discrepancy` içindeki $\mathbb{E}_p[s_{\boldsymbol{\theta}}' + s_{\boldsymbol{\theta}}\, (\log p)'] = 0$ Stein özdeşliğidir: türev bilinmeyen yoğunluğun üzerinden modelin üzerine taşınmıştır. $d$ boyutta, önce $x_i$ üzerinden integral alarak $s_{\boldsymbol{\theta}}$ yerine $s_i$ ve $p'$ yerine $\partial_i p$ ile aynı adımı her $i$ koordinatına uygulayın; belirtilen integrallenebilirlik altında Fubini teoremi buna izin verir. $i$ üzerinden toplandığında çapraz terim $\mathbb{E}_p[\sum_i \partial_i s_i] = \mathbb{E}_p[\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}]$ biçimini alır. $\blacksquare$

<!--en:72ae5495-->
:eqref:`eq_mdl-hyvarinen` ifadesinin sağ tarafındaki her terim verilen bir model için doğrudan hesaplayabildiğimiz bir büyüklüğün $p$ altındaki beklentisidir; dolayısıyla ne $Z_{\boldsymbol{\theta}}$ ne de $\nabla \log p$ olmadan basit bir örneklem ortalamasıyla tahmin edilir. Sağ tarafa **örtük skor eşleştirme** denir.

<!--en:2ca6f65d-->
Bir Gauss dağılımı özdeşliğin çalıştığını hemen gösterir. Veri, skoru $-x/v$ olan $x \sim \mathcal{N}(0, v)$ olsun ve tek parametreli $s_w(x) = -x/w$ modelini alalım. Bu durumda $\tfrac12 s_w^2 + s_w' = x^2/(2w^2) - 1/w$ olur ve örtük amaç $J(w) = v/(2w^2) - 1/w$ biçimini alır. Türevi olan $-v/w^3 + 1/w^2$ tam $w = v$ noktasında sıfırlanır: amaç fonksiyonu veri skorunu hiç görmeden gerçek varyansı döndürür. Sabit terim de uyumludur: Minimumda $J(v) = -1/(2v)$ ve $C = \tfrac12\mathbb{E}[x^2/v^2] = 1/(2v)$ olduğundan model veriyle eşleştiğinde olması gerektiği gibi açık amaç orada $J(v) + C = 0$ değerini alır.

<!--en:6d182166-->
Uygulamada beklenti bir örneklem ortalamasıdır. $J$ içindeki $v$ değerini $\mathcal{N}(0, 2)$ dağılımından çekilen 10 000 örnek üzerindeki $x^2$ ortalamasıyla değiştirelim ve bir $w$ ızgarası üzerinde en küçükleyelim. En küçükleyici doğrudan bu örneklem ortalamasıdır; standart hatası $v\sqrt{2/10^4} \approx 0.03$ olduğundan yüzde birkaç birimlik sapmayla $2$ değerini görmeliyiz.

<!--en:cad539c3-->
Gerçekten de öyle görürüz. :eqref:`eq_mdl-hyvarinen` içindeki iki terim birbirine zıt yönde çeker ve Gauss örneği bunun nasıl işlediğini gösterir. $-1/w$ diverjans terimi örneklerin bulunduğu yerde içe doğru bakan bir alanı, yani verinin üzerinde bir kuyuyu ödüllendirir ve kuyu dikleştikçe ödülü büyütür. $x^2/(2w^2)$ norm karesi ise alanın sınırsızca büyümesini durdurur. İkisinin dengesi tam gerçek varyansta kurulur.

<!--en:5c2dacbc-->
Örtük skor eşleştirmenin iki sınırı vardır. İlki, ispatın sınır teriminin sıfırlanmasını şart koşmasıdır; sınırlı bir aralık üzerindeki verilerde bu terim sıfırlanmaz ve örtük amaç yanlış alanı seçer. İkinci sınır maliyettir. Diverjans Jacobi matrisinin izidir: $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}\, (\partial \mathbf{s}_{\boldsymbol{\theta}} / \partial \mathbf{x})$. Bunu tam olarak hesaplamak Jacobi matrisinin her satırı için bir ters mod geçişi, toplamda $d$ geçiş ister ki görüntülerde $d$ milyonlar mertebesindedir. Hutchinson tahmin edicisi (:numref:`sec_mdl-continuous-normalizing-flows`) izi rastgele doğrultu başına tek bir vektör-Jacobi çarpımıyla değiştirir ama varyans ekler. Gürültü giderici skor eşleştirme ise iz hesabından tamamen kaçınır.

<!--en:18db6ce8-->
### Gürültü Giderici Skor Eşleştirme

<!--en:79f92d90-->
İz içermeyen bir amaç fonksiyonu ve örnekleyicinin ihtiyaç duyacağı yerlerde, yani yalnızca verinin üzerinde değil yakın çevresindeki noktalarda da geçerli bir skor istiyoruz. *Gürültülendirilmiş* verinin skorunu eşleştirmek bu iki gereksinimi birden karşılar. Her örneği $\sigma$ ölçekli Gauss gürültüsüyle sarsalım:

<!--en:8659b431-->
Gürültülendirilmiş marjinal yoğunluk $p_\sigma(\tilde{\mathbf{x}}) = \int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}$, bir Gauss çekirdeğiyle bulanıklaştırılmış veri yoğunluğudur ve $\sigma$ küçüldükçe $p$ yoğunluğuna yaklaşır. Onun skoru da tıpkı veri skoru gibi bilinmez. Buna karşılık *koşullu* dağılımın skoru doğrudan bir Gauss yoğunluğunun logaritmasından çıkar:

<!--en:03b7c231-->
Bu vektör gürültülü gözlemden onu üreten temiz örneğe geri işaret eder ve ürettiğimiz her çift için değerini tam olarak biliriz. **Gürültü giderici skor eşleştirme** (DSM) bunu doğrudan bir regresyon hedefi olarak kullanır:

<!--en:dbdca5c0-->
Kayıp fonksiyonu ağdan yalnızca gürültülü noktaya bakarak göremediği temiz noktaya geri dönen yönü tahmin etmesini ister. Hedef temiz noktaya bağlıdır, oysa bizim istediğimiz skor yalnızca gürültülü noktaya bağlıdır. En küçük kareler yöntemi hedefin koşullu ortalamasına uyum sağladığı için bu ikisini birbirine bağlar. Aşağıdaki lemma bu temel gerçeği ifade eder. Son derece yalındır; hem bu bölüm hem de hedefi bir hıza uygulayan bir sonraki bölüm doğrudan onun üzerine kuruludur.

<!--en:fa16efec-->
**Lemma (koşullu ortalamaya regresyon).** *$(X, Y)$ bileşik dağılımlı, $\mathbb{E}\|Y\|^2 < \infty$ ve $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$ olsun. Bu durumda $\mathbb{E}\|\mathbf{v}(X)\|^2 < \infty$ koşulunu sağlayan ölçülebilir her $\mathbf{v}$ için,*

<!--en:ce9cbddd-->
*eşitliği geçerlidir. İkinci terim $\mathbf{v}$ fonksiyonunu içermez: gürültülü $Y$ hedefine karşı en küçük kareler kaybını en küçüklemek, toplamsal bir sabit farkıyla doğrudan $\mathbf{m}(X)$ koşullu ortalamasına karşı en küçüklemekle aynı problemdir.*

<!--en:5886cf1f-->
**İspat.** İfadeye $\pm\mathbf{m}(X)$ ekleyip çıkararak kareyi açın. Çapraz terim $2\, \mathbb{E}\left[ (\mathbf{v}(X) - \mathbf{m}(X))^\top (\mathbf{m}(X) - Y) \right]$ olur. $\mathbb{E}[Z] = \mathbb{E}[\mathbb{E}[Z \mid X]]$ kule kuralı (:numref:`sec_mdl-joint-distributions`) gereği önce $X$ sabitken $Y$ üzerinden ortalama alabiliriz ve $\mathbb{E}[\mathbf{m}(X) - Y \mid X] = \mathbf{0}$ özdeşliği çapraz terimi sıfırlar. $\blacksquare$

<!--en:78250d33-->
**Önerme (Vincent teoremi).** *$p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ gürültülendirme çekirdeği $\tilde{\mathbf{x}}$ değişkeninde türevlenebilir olsun, gradyan ile $\mathbf{x}$ üzerinden integral birbiriyle yer değiştirebilsin (Gauss çekirdeği için ikisi de sağlanır) ve DSM hedefi ile $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})$ sonlu ikinci momentlere sahip olsun. Bu durumda,*

<!--en:b4fc0540-->
*bağıntısı $\boldsymbol{\theta}$ parametrelerinden bağımsız bir $C$ sabitiyle sağlanır. Sağ taraf $p_\sigma$ için :eqref:`eq_mdl-esm-objective` açık amacı olduğundan gürültülendirilmiş veri üzerinde gürültü giderici skor eşleştirme ile açık skor eşleştirme aynı en küçükleyicilere ve aynı gradyanlara sahiptir.*

<!--en:14934b7c-->
**İspat.** Lemmayı $X = \tilde{\mathbf{x}}$ ve $Y = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ seçerek uygulayın. Geriye $Y$ hedefinin koşullu ortalamasını belirlemek kalır ki teoremin özü de bu özdeşliktir: *marjinal skor, koşullu skorların sonsal ortalamasıdır*. $p(\mathbf{x} \mid \tilde{\mathbf{x}})$ sonsal yoğunluğunu Bayes kuralıyla yazıp gradyan ile integrali yer değiştirdiğimizde,

<!--en:54573144-->
İspat, türevlenebilirlik dışında Gauss dağılımının hiçbir özelliğini ve veri dağılımına ilişkin hiçbir varsayımı kullanmadı: sonlu bir eğitim kümesi için integral bir toplama dönüşür ve teorem bulanıklaştırılmış eğitim kümesinin skorunu döndürür. Bunun öğretici ve uyarıcı bir sonucu vardır. Her gürültü düzeyinde tam minimuma ulaşan bir ağ ve onun skorunu hatasız izleyen bir örnekleyici, eğitim noktalarından başka hiçbir şey üretmezdi (Alıştırma :exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor`, $\sigma\to0$ limitini inceler). Dolayısıyla yeni örnekler üreten bir model bu yeteneğini amaç fonksiyonuna değil tam minimumdan önce duran regresyona borçludur; :numref:`sec_diffusion-further-reading` bunun ne zaman gerçekleştiğine dair bilinenleri derler. Gauss gürültüsünün seçilme nedeni, :eqref:`eq_mdl-dsm-target` ile verilen koşullu skorunun $-1/\sigma$ ile ölçeklenmiş gürültünün kendisi olmasıdır. Böylece skoru tahmin etmek ile $\boldsymbol{\epsilon}$ gürültüsünü tahmin etmek aynı göreve dönüşür ve gürültüyü tahmin eden bir $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ ağı doğrudan $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma$ skor modelini tanımlar. Difüzyon modellerinin kullandığı *gürültü tahmini* biçimi budur.

<!--en:ada92ade-->
**Örnek: Gauss dağılımı.** Veri yine $\sigma$ düzeyinde gürültülendirilmiş $x \sim \mathcal{N}(0, v)$ olsun. Gürültülendirilmiş marjinal, skoru $-\tilde x/(v + \sigma^2)$ olan $p_\sigma = \mathcal{N}(0, v + \sigma^2)$ dağılımıdır. İki Gauss için Bayes kuralı temiz noktanın sonsal dağılımını verir:

<!--en:c8653e1f-->
yani $\tilde x$ değerine bağlı olmayan bir yayılımla gürültülü noktanın veri ortalamasına doğru büzülmesi. Bu alt bölümdeki her iddia açık bir formüle dönüşür. $Y = (x - \tilde x)/\sigma^2$ hedefinin koşullu ortalaması Vincent teoreminin söylediği üzere marjinal skor olan $\big(\tfrac{v}{v + \sigma^2} - 1\big)\tilde x/\sigma^2 = -\tilde x/(v + \sigma^2)$ ifadesidir. Ulaşılabilecek en düşük ortalama karesel hata, yani :eqref:`eq_mdl-regression-lemma` içindeki ikinci terim, hedefin sonsal varyansı olan $\textrm{Var}(x \mid \tilde x)/\sigma^4 = \tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$ değeridir. $v = 1$ ve $\sigma = 0.5$ için bu taban $4 - 0.8 = 3.2$, temiz noktanın sonsal ortalaması ise $0.8\,\tilde x$ olur. 100 000 çift üzerindeki bir Monte Carlo çalıştırması her iki sayıyı da doğrular.

<!--en:684af425-->
En iyi regresyon fonksiyonunun hedefler üzerindeki ortalama karesel hatası $0$ değil $3.2$ değeridir; çünkü tek bir gürültülü noktayı pek çok farklı temiz nokta açıklayabilir ve regresyon yalnızca bunların ortalamasını döndürebilir. Burada $3.2$ düzeyinde bir kayıp kusursuz uyumdur ve sıfır kayıp imkânsızdır. $0.80$ eğimi $v/(v+\sigma^2)$ büzülme çarpanıdır. Bu iki gözlemin hiçbiri Gauss dağılımına özgü değildir.

<!--en:5d6882e7-->
Bu eğim, Robbins'in yayımlayıp Tweedie'ye atfettiği *Tweedie formülünün* özel bir örneğidir :cite:`Robbins.1956,Efron.2011`. Vincent'ın $\mathbb{E}[(\mathbf{x} - \tilde{\mathbf{x}})/\sigma^2 \mid \tilde{\mathbf{x}}] = \nabla \log p_\sigma(\tilde{\mathbf{x}})$ özdeşliğini yeniden düzenlemek şu sonucu verir:

<!--en:38b03cfb-->
Karesel hata altındaki en iyi gürültü giderici, gürültülü noktayı gürültülendirilmiş verinin skoru yönünde $\sigma^2$ büyüklüğünde tek bir adım yukarı taşır (:numref:`fig_mdl-dyn-tweedie`). Gauss dağılımı için bu ifade az önce ölçülen eğim olan $\tilde x - \sigma^2 \tilde x/(v + \sigma^2) = 0.8\,\tilde x$ değerini verir.

<!--en:6628d1c0-->
![$\sigma = 0.5$ düzeyinde gürültülendirilmiş $\tfrac12\mathcal{N}(-2, 0.5^2) + \tfrac12\mathcal{N}(2, 0.5^2)$ karışımı için Tweedie formülü. Gürültülü bir $\tilde{x}$ gözlemi, gürültülendirilmiş $p_\sigma$ yoğunluğunun düşük yoğunluklu vadisinde yer alır. Temiz noktanın sonsal dağılımı iki modlu ama asimetriktir ve $\tilde{x} + \sigma^2 \nabla \log p_\sigma(\tilde{x})$ adımı en iyi gürültü giderici olan $\hat{x}_0 = \mathbb{E}[x \mid \tilde{x}]$ sonsal ortalamasına konar.](../img/mdl-dyn-tweedie.svg)

<!--en:d81e5331-->
Kayıp tabanı da geneldir. En iyi noktada $2J_{\mathrm{DSM}}$ ortalama karesel hatası, hedefin ortalama sonsal varyansı ve regresyonun *Bayes riski* olan $\mathbb{E}\|Y - \mathbf{m}(X)\|^2$ değerine eşittir. Bunu hesaplamak için :eqref:`eq_mdl-regression-lemma` lemmasını $\mathbf{v} = \mathbf{0}$ alanına uygulayın; buradan $\mathbb{E}\|Y\|^2 = \mathbb{E}\|\mathbf{m}(X)\|^2 + \mathbb{E}\|Y - \mathbf{m}(X)\|^2$ çıkar. $Y = -\boldsymbol{\epsilon}/\sigma$ hedefi $d$ boyutta $\mathbb{E}\|Y\|^2 = d/\sigma^2$ sağlar ve koşullu ortalaması skor olduğundan,

<!--en:999664a0-->
Gauss dağılımı için bu ifade yine $\tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$ değeridir. Gözlemlenen eğitim kaybı bu tabanın üzerinde model uyumunun kendi hatasını da barındırır; bu yüzden sıfırla değil bu tabanla karşılaştırılmalıdır.

<!--en:1cb8de53-->
Aynı taban çok küçük bir gürültü düzeyinde neyin ters gittiğini de açıklar. Düzgün yoğunluklu verilerde $\sigma \to 0$ iken taban $d/\sigma^2$ gibi büyür. $-\boldsymbol{\epsilon}/\sigma$ hedefi çok büyürken ortalamasının yakınsadığı skor sonlu bir ortalama karede kalır. Tek bir küçük gürültü düzeyi bu nedenle hedefleri büyük ölçüde salt gürültüden ibaret olan kötü koşullu bir regresyon doğurur.

<!--en:69becc2c-->
Tweedie formülü en iyi gürültü gidericinin gürültülü bir noktayı nereye gönderdiğini söyler. Formülün bir kez daha türevini almak bu yanıtın gürültülü noktayla ne kadar hızlı değiştiğini söyler ve bunun gürültülendirilmiş bir yoğunluğun ne kadar keskin kıvrılabileceğini sınırladığı görülür. Bu sınıra yalnızca son alt bölümde bir örnekleyici belirli bir sınıfa kılavuzlanırken ihtiyaç duyacağız; ancak sonsal dağılım gözümüzün önündeyken ispatı yalnızca birkaç satır sürer.

<!--en:42709db5-->
**Önerme (gürültülendirilmiş bir yoğunluğun eğriliği).** *Herhangi bir veri dağılımı ve herhangi bir $\sigma > 0$ için,*

<!--en:586cf582-->
*sağlanır; dolayısıyla $-\nabla^2 \log p_\sigma$ matrisinin hiçbir özdeğeri $1/\sigma^2$ değerini aşamaz.*

<!--en:17714a0d-->
**İspat.** :eqref:`eq_mdl-tweedie` Tweedie formülü gereği $\nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] - \tilde{\mathbf{x}})/\sigma^2$ olduğundan geriye $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \int \mathbf{x}\, p(\mathbf{x} \mid \tilde{\mathbf{x}})\, d\mathbf{x}$ sonsal ortalamasının türevini almak kalır. Sonsal yoğunluk $\tilde{\mathbf{x}}$ değişkenine Bayes kuralı üzerinden bağlıdır; buradan $\nabla_{\tilde{\mathbf{x}}} \log p(\mathbf{x} \mid \tilde{\mathbf{x}}) = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) - \nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbf{x} - \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}])/\sigma^2$ elde edilir. $\nabla p = p\, \nabla \log p$ özdeşliğiyle integral altında türev alındığında sonsal ortalamanın Jacobi matrisi şöyle bulunur:

<!--en:f434c58a-->
$\tilde{\mathbf{x}}$ değişkeninin Jacobi matrisi olan $\mathbf{I}$ çıkarılıp $\sigma^2$ değerine bölündüğünde :eqref:`eq_mdl-noised-curvature` elde edilir. Kovaryans matrisinin pozitif yarı tanımlı olması üst sınırı verir. $\blacksquare$

<!--en:345fc9f6-->
Gürültülendirilmiş bir yoğunluk kendi gürültüsünden daha keskin kıvrılamaz: hiçbir tepesi onu bulanıklaştıran Gauss dağılımından daha dar değildir. Gauss verisi için :eqref:`eq_mdl-noised-curvature` sağ tarafı olması gerektiği gibi $\log \mathcal{N}(0, v + \sigma^2)$ eğriliği olan $-\tfrac{1}{\sigma^2} + \tfrac{v}{\sigma^2 (v + \sigma^2)} = -\tfrac{1}{v + \sigma^2}$ değerine eşittir.

<!--en:e4407508-->
### Tek Boyutta En Küçük Kareler Skoru

<!--en:a1aa3900-->
Gauss dağılımının tek parametreli bir modelin temsil edebileceği doğrusal bir skoru vardı. Peki gürültülü çiftler üzerinde en küçük kareler kıvrımlı bir skoru da geri kazanabilir mi? Verimiz önceki bölümün $\sigma = 0.5$ düzeyinde gürültülendirilmiş $p = \tfrac12 \mathcal{N}(-2, 0.5^2) + \tfrac12 \mathcal{N}(2, 0.5^2)$ karışımıdır. Gürültülendirme her bileşenin varyansına $\sigma^2$ eklediğinden $p_\sigma$ yine bileşen varyansı $0.25 + 0.25 = 0.5$ olan bir karışımdır. :numref:`sec_mdl-score-function` içinde türetildiği üzere ortalamaları $\pm\mu$ ve ortak bileşen varyansı $v$ olan simetrik bir karışımın skoru $(\mu \tanh(\mu x/v) - x)/v$ biçimindedir. $\mu = 2$ ve $v = 0.5$ ile hedef eğri şöyledir:

<!--en:048cd611-->
Her modun yakınında tek bir bileşenin doğrusal skoru olan $-(\tilde x \mp 2)/0.5$ doğrusuna yakındır. Modların arasında ise $\tilde x = -0.45$ noktasındaki yaklaşık $-2.9$ değerinden $\tilde x = 0.45$ noktasındaki $+2.9$ değerine yükselerek noktaları vadinin dışına iter.

<!--en:9499493c-->
Modelimiz bir sinir ağı değil, $[-4.5, 4.5]$ aralığına merkezlenmiş $0.6$ genişlikli on altı Gauss tümseği ile birim $x$ fonksiyonundan oluşan 17 sabit özniteliğin doğrusal birleşimidir. Bunu seçmemizin nedeni, :eqref:`eq_mdl-dsm-loss` DSM kaybına uyum sağlamanın $(\tilde x, -\epsilon/\sigma)$ çiftleri üzerinde `np.linalg.lstsq` çağrısının tam olarak çözdüğü sıradan en küçük karelere indirgenmesidir: uydurulan eğri ile gerçek skor arasındaki her fark optimize ediciye suç atmaya yer bırakmayan saf örnekleme hatasıdır. Gürültü çekmenin maliyeti olmadığından 4096 temiz noktanın her biri dört kez gürültülendirilir. Modeli bu 16 384 çift üzerinde uyduruyor, analitik skorla karşılaştırıyor ve her ikisini de verinin çok uzağındaki $x = 8$ noktasında değerlendiriyoruz. Yazdırılan ortalama karesel hatalar regresyon lemmasının ikiye ayırdığı büyüklük olan $2J_{\mathrm{DSM}}$ değerleridir.

<!--en:11ca79b0-->
Çizim regresyonun gördüğü her şeyi sergiler: her $\tilde x$ konumunda birkaç birime yayılan bir $-\epsilon/\sigma$ hedefler bulutu. Bulutun tam ortasından koşullu ortalaması, yani $p_\sigma$ skoru geçer ve en küçük kareler uyumu bu eğrinin üzerine oturur. Çıktı değerleri regresyon lemmasını izler. Sayısal integralle hesaplanan $\tfrac{1}{\sigma^2} - \mathbb{E}_{p_\sigma}(\nabla\log p_\sigma)^2$ anakütle tabanı (:eqref:`eq_mdl-dsm-floor`) burada $2.11$ değeridir; bu sayı bulutun eğri çevresindeki ortalama karesel dikey yayılımıdır. Hem uydurulan model hem de tam skor bu tabanın onda biri içinde bir ortalama karesel hata yazdırır ve birbirleriyle yüzde bir mertebesinde uyuşur. İkisinin de tam $2.11$ üzerine düşmesi gerekmez; çünkü her biri tek bir çift örnekleminden alınan ortalamadır ve örneklemden örnekleme hafifçe oynar. Uydurulan modeli gerçek skordan ayıran şey lemmanın ilk terimi olan *fazla risktir* ve tabanın yüzde birinin altında, yaklaşık $0.01$ düzeyindedir.

<!--en:7fab15e8-->
Son sayı yöntemin sınırını gösterir. $|\tilde x| \approx 5$ ötesine hiçbir gürültülü çift düşmediğinden $x = 8$ noktasında modelin verdiği değer taban fonksiyonlarının dışdeğerlemeyle nereye uzandığına kalmıştır. Yazdırılan değer tam $-12$ yakınlarına da düşebilir, ondan çok uzağa da savrulabilir; tek bir uyum hangisini beklememiz gerektiğini söyleyemez. Bu yüzden deneyi her seferinde taze veri ve taze gürültüyle yirmi kez tekrarlayalım. Tek bir örneklemin onu ne kadar oynattığını görmek için tam skorun ortalama karesel hatasını ve iki ayrı noktadaki model uyumunu kaydediyoruz: çiftlerin bol olduğu sağ mod yamacındaki $x = 1$ noktasında ve hiçbir çiftin bulunmadığı $x = 8$ noktasında.

<!--en:b3dc2877-->
Yirmi çekiliş üzerinden tam skorun ortalama karesel hatası $0.03$ ile $0.05$ arasında bir standart sapma gösterir. Dolayısıyla tek bir çift örneklemi kayıp tabanını en fazla yüzde birkaç birim hassasiyetle verir (Alıştırma :exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` aynı rakamı tek bir örneklemden elde eder). $x = 1$ noktasında yirmi uyumun tamamı $+2.0$ tam skorunun yaklaşık onda ikisi içinde kalır. $x = 8$ noktasında ise onlarca birime yayılır ve her iki işareti de alırlar: bazı çekilişlerde uydurulan skor pozitiftir ve veriden dışarıya doğru işaret eder. Regresyonun hiçbir çift görmediği bir bölge hakkında hiçbir fikri yoktur ama yine de orada bir sayı döndürür. En küçük kareler uyumu yalnızca eğitim çiftlerinin düştüğü yerde kısıtlar; bu nedenle veriden uzakta başlayan bir örnekleyici orada keyfi bir alanla karşılaşır.

<!--en:942f660d-->
## Bir Skorla Örnekleme

<!--en:8428f227-->
Önceki bölümün örnekleyicileri bir ileri sürecin her gürültü düzeyindeki skora ihtiyaç duyar. Yalnızca tek bir düzeydeki skorla ya da doğrudan $p$ dağılımının tam skoruyla, hiçbir ileri sürece gerek duymayan bir yöntem yardımıyla yine örnek çekebiliriz. Bu yöntem, 1908 yılında akışkan içindeki bir parçacığı deterministik bir kuvvet artı rastgele itmelerle betimleyen Paul Langevin'in adını taşır.

<!--en:9c98222f-->
### Langevin Dinamiği

<!--en:2f47ba16-->
Log-yoğunluk üzerinde yokuş yukarı sürüklenen ve bir yandan gürültüyle sarsılan bir parçacık düşünün. Sürüklenme onu yüksek yoğunluklu bölgelere çeker, gürültü ise tek bir tepe noktasına çökmesini engeller. **Langevin dinamiği** şu SDE'dir:

<!--en:e3ebc585-->
sürüklenmesi skorun yarısı, gürültüsü ise standart bir $\mathbf{W}$ Brown hareketidir. Temel iddia, $p$ yoğunluğunun bu denklemin durağan dağılımı olduğudur.

<!--en:057214b1-->
Skoru $-x/v$ olan $p = \mathcal{N}(0, v)$ Gauss dağılımı için bunu zaten biliyoruz. Bu durumda :eqref:`eq_mdl-langevin` bir Ornstein-Uhlenbeck süreci olan $dX = -\tfrac{X}{2v}\, dt + dW$ biçimini alır. Bir $dX = -\theta X\, dt + g\, dW$ OU sürecinin durağan dağılımı $\mathcal{N}(0, g^2/(2\theta))$ olup (:numref:`sec_mdl-ornstein-uhlenbeck`) burada $\theta = 1/(2v)$ ve $g = 1$ değerleri doğrudan $v$ varyansını verir. Aşağıdaki önerme bunu skoru en fazla doğrusal büyüyen düzgün hedef yoğunluklara genişletir.

<!--en:fb9bc8e8-->
**Önerme (durağanlık).** *$p$, skoru $\nabla \log p$ yerel Lipschitz olan ve en fazla doğrusal büyüyen düzgün pozitif bir yoğunluk olsun; öyle ki :eqref:`eq_mdl-langevin` patlamayan tek bir çözüme ve Fokker-Planck denklemi de her başlangıç yoğunluğu için tek bir çözüme sahip olsun. $\mathbf{X}_0 \sim p$ ise tüm $t \ge 0$ için $\mathbf{X}_t \sim p$ olur.*

<!--en:ecb486c2-->
**İspat.** Birim difüzyonlu bir $d\mathbf{X} = \mathbf{b}\, dt + d\mathbf{W}$ SDE'si için $\mathbf{X}_t$ durumunun $q_t$ yoğunluğu $\partial_t q = -\nabla \cdot (q\, \mathbf{b}) + \tfrac12 \Delta q$ Fokker-Planck denklemini çözer (:numref:`sec_mdl-fokker-planck`). $\mathbf{b} = \tfrac12 \nabla \log p$ ve $q = p$ koyup $p\, \nabla \log p = \nabla p$ özdeşliğini kullanalım:

<!--en:dfd7d3d9-->
Dolayısıyla $q_t \equiv p$ sabit ailesi $p$ başlangıç yoğunluğuyla denklemi çözer. Teklik özelliği "$p$ denklemi çözer" ifadesini "$\mathbf{X}_t$ dağılımı $p$ yoğunluğudur" sonucuna dönüştürür. $\blacksquare$

<!--en:d1c0df54-->
Sürüklenme kütleyi log-yoğunluk boyunca tam gürültünün onu yaydığı hızda yukarı taşır. Ne var ki durağanlık başka bir yerden başlatılan bir zincir hakkında henüz hiçbir şey söylemez; oysa bir örnekleyici her zaman başka bir yerden başlar. Önermedeki gibi düzgün, pozitif ve skoru en fazla doğrusal büyüyen hedeflerde $\mathbf{X}_t$ dağılımı her başlangıç noktasından gerçekten $p$ yoğunluğuna yakınsar :cite:`Roberts.Tweedie.1996`. Bunu burada kanıtlamıyoruz. Yakınsamanın ne kadar sürdüğü ise ayrı bir sorudur ve aşağıdaki deney doğrudan bu süreyi ölçer.

<!--en:0a7df5c6-->
Örneklemek için denklemi ayrıklaştırırız. :eqref:`eq_mdl-langevin` sürecinin $h$ adımlı Euler-Maruyama adımı **Langevin örnekleyicisidir**:

<!--en:4f35355f-->
bu adım tam ya da öğrenilmiş bir $\mathbf{s}$ skorundan başka hiçbir şeye ihtiyaç duymaz. Ayrıklaştırılmış zincir sürekli SDE'nin tam durağanlığını miras almaz. Gauss dağılımında adım $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$ doğrusal yinelemesidir ve durağan $V$ varyansı $V = (1 - \tfrac{h}{2v})^2 V + h$ denklemini çözer. Buradan $V = v/(1 - h/(4v))$ bulunur; yani örnekleyici varyansı yaklaşık $h/4$ kadar fazla tahmin eder (Alıştırma :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity` bu farkı ölçer).

<!--en:eeefe5b4-->
Tek modlu Gauss dağılımı asıl güçlüğü gizler. Örnekleyiciye :numref:`sec_mdl-time-reversal` içindeki dengesiz $p = 0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$ karışımını verelim; üstelik ters giden her şeyin örnekleyiciden kaynaklandığından emin olmak için uydurulmuş bir skor yerine $p$ yoğunluğunun tam skorunu verelim. $p$ kütlesinin beşte biri sıfırın sağında yer alır ve ağırlıklar ne olursa olsun $\mathbb{E}X^2 = 4 + 0.25 = 4.25$ değerindedir. $h = 0.01$ büyüklüğünde 2000 adım boyunca 10 000 zinciri üç kez çalıştırıyoruz: geniş $\mathcal{N}(0, 3^2)$ başlangıcından, sol ortalamadan ve sağ ortalamadan. Çıktıyı okumadan önce geniş başlangıcın ne kadarının sıfırın sağında sonlanacağını ve bir modda başlayan zincirlerden kaçının diğer moda geçeceğini tahmin edin.

<!--en:e796afd2-->
Ağır modda başlayan 10 000 zincirden yaklaşık iki yüzde biri karşı tarafta sonlanmıştır. Hafif modda başlayanların ise yaklaşık kırkta ya da ellide biri karşıya geçmiştir. Vadide yoğunluk çok küçüktür ve sürüklenme zinciri geldiği moda geri çeker. Karşıya geçmek aynı yönde üst üste gelen nadir bir gürültü serisi ister ve bekleme süresi $-\log p$ içindeki enerji engelinin yüksekliğiyle üstel olarak büyür.

<!--en:32ceb6e2-->
İki geçiş oranı olması gerektiği gibi birbirinden farklıdır. Dengede soldan sağa akan kütle sağdan sola akan kütleye eşittir; dolayısıyla ağır modun dörtte biri kütleye sahip olan hafif mod kendi zincirlerini dört kat daha kolay bırakmalıdır. Örnekleyicinin geçiş hızları yaklaşık olarak doğru orandadır ama mutlak değerce çok küçüktür. İki durumlu bir sistem başlangıç oranlarını iki geçiş hızının toplamı hızında unutur ve yazdırılan iki oran çalıştırma başına toplam yaklaşık $0.03$ eder. Dolayısıyla mod oranlarındaki bir hata ancak her $2{,}000/0.03 \approx 67{,}000$ adımda bir, yani çalıştırmamızın otuz katından uzun bir sürede $e$ çarpanıyla küçülür.

<!--en:e2c48d04-->
Bu olgu çıktının ilk satırının nasıl okunması gerektiğini tamamen değiştirir. İkinci moment 10 000 zincirin örnekleme hatası olan yüzde birkaç birim içinde $4.25$ ile eşleşir ($h/4 \approx 0.0025$ adım büyüklüğü yanlılığı bunun çok altındadır). Her zincir içine düştüğü modun içinde yerel dengeye ulaşmıştır. Ne var ki $p$ kütlesinin yalnızca beşte birini barındıran sıfırın sağ tarafında zincirlerin neredeyse yarısı sonlanır. Başlangıç simetriktir; her zincir vadinin kendi yakasındaki moda kayar ve neredeyse hiçbiri oradan ayrılmaz. Elde edilen oranlar $p$ dağılımının değil başlangıç dağılımının oranlarıdır (:numref:`sec_diffusion-denoising` üç mod üzerinde öğrenilmiş skorla aynı körlüğü ölçer).

<!--en:587a7600-->
Bir zincirin nereden başladığını unutması için gereken süreye *karışma süresi* (mixing time) denir. Yavaş karışma doğrudan sürekli SDE'nin kendi özelliğidir; bu nedenle daha küçük bir adım onu iyileştirmez, yalnızca ayrıklaştırma yanlılığını giderir.

<!--en:9bdd861c-->
### Tek Gürültü Düzeyinin Sınırları

<!--en:2d4b4db7-->
Tek bir gürültü düzeyindeki skor böylece üç ayrı biçimde başarısız oldu: Hiçbir gürültülü çiftin düşmediği yerde öğrenilen skor keyfidir; tam skor verildiğinde bile Langevin dinamiği modlar arasındaki vadiyi neredeyse hiç aşamaz; ayrıca ürettiği örnekler beşte birlik bir moda kütlenin neredeyse yarısını koyarak başlangıç dağılımının oranlarını korur. Üçüncü başarısızlık yalnızca örnekleyicinin suçu değildir. İyi ayrılmış modlardan oluşan bir karışımın kütle taşıdığı yerlerde skoru, karışım ağırlıkları ne olursa olsun neredeyse en yakın modun tekil skoruna eşittir (:numref:`sec_mdl-fisher-divergence`): düşük gürültüde skor mod oranlarını neredeyse hiç kaydetmez.

<!--en:9685c48e-->
:numref:`sec_mdl-time-reversal` içindeki ters zamanlı örnekleyici aynı dengesiz karışımla eşit derecede simetrik bir başlangıçtan karşılaşmış ve kütlenin beşte dördünü doğru biçimde sola taşımıştı. Onun elinde Langevin dinamiğinde olmayan şey, yani her gürültü düzeyindeki skor vardı. Oranlar, iki bileşenin hâlâ örtüştüğü ama çekim güçlerinin şimdiden farklılaştığı orta gürültü düzeylerinde belirlenmiş ve böylece bir parçacığın hangi yana gideceğine karışım ağırlıkları karar vermişti.

<!--en:f91203c6-->
Azalan bir gürültü düzeyleri dizisi her üç sınırı da ortadan kaldırır. Büyük bir $\sigma$ değerinde gürültülendirilmiş yoğunlukta vadi kalmaz ve gürültülü çiftler örnekleyicinin ziyaret ettiği tüm bölgeyi kaplar. Simetrik karışımda $p_\sigma$ yoğunluğunun bileşen varyansı $0.25 + \sigma^2$ değeridir ve bileşen standart sapması merkezden her bir ortalamaya olan $2$ birimlik uzaklığa ulaştığında, yani $\sigma \ge 1.94$ için dağılım tek modlu hale gelir (önceki bölümdeki Alıştırma :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`). Eşit olmayan ağırlıklar vadiyi daha da erken kapatır. $\sigma$ küçüldükçe ince ayrıntılar geri döner ve kütlesini iki moda doğru oranlarda çoktan yaymış olan bir örnekleyiciye yalnızca dağılımı keskinleştirmek kalır.

<!--en:ab960d69-->
*Tavlanmış Langevin dinamiği* :cite:`song2019generative` örnekleyiciyi her düzeyde o düzeyin kendi skorunu kullanarak böyle bir dizi boyunca aşağı indirir. Alıştırma :exref:`ex_mdl-score-matching-diffusion-flow-annealing` zincirleri bu yolla tek bir modda hapsolmaktan kurtarır ve :numref:`sec_diffusion-gaussian-paths` böyle bir dizinin eşit olmayan ağırlıkları geri kazandığını gösterir. Tek tek seçilen düzeyler iki soruyu açık bırakır: düzeylerin nasıl aralıklı dizileceği ve birinden diğerine nasıl geçileceği. Bir ileri süreç her iki soruyu birden çözer: sürekli bir gürültü düzeyleri ailesi sunar ve ters süreci doğrudan örnekleyicinin kendisidir.

<!--en:56a53d9a-->
## Gürültü Düzeyleri Boyunca Skorlar

<!--en:eeb352c8-->
Buradan itibaren model, gürültü düzeyini ikinci bir girdi olarak alan ve bir sonraki alt bölümün kaybıyla tüm düzeylerde aynı anda eğitilen tek bir $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ vektör alanıdır. Örnekleyiciler ise başta yola çıktığımız ikilidir: :numref:`sec_mdl-time-reversal` içindeki ters zamanlı SDE ve :numref:`sec_mdl-probability-flow-ode` içindeki olasılık akışı ODE'si.

<!--en:b561bbb5-->
### İleri Süreçler ve Gürültü Koşullu Kayıp

<!--en:48334e94-->
DSM temiz nokta verildiğinde gürültülendirilmiş noktanın koşullu dağılımına ve hedefin açıkça yazılabilmesi için bu dağılımın Gauss olmasına ihtiyaç duyar. Sürüklenmesi $\mathbf{x}$ değişkeninde doğrusal olan ve gürültü genliği $\mathbf{x}$ durumuna bağlı olmayan her SDE, :numref:`sec_mdl-ornstein-uhlenbeck` içinde OU süreci için gösterildiği üzere Gauss geçiş çekirdeklerine sahiptir. :numref:`sec_mdl-sdes` içindeki iki standart ileri süreç de bu türdendir ve çekirdekleri ikisi için tek seferde şöyle yazılabilir:

<!--en:6151b804-->
$\alpha_t$ katsayısı sinyali küçültür, $\sigma_t$ ise gürültüyü ölçekler. İki süreç yalnızca bu iki sayıda ayrılır.

<!--en:b5a1a6b8-->
* $\sigma^2(t)$ artan ve $\sigma(0) = 0$ olmak üzere **varyansı patlatan (VE)** $d\mathbf{X} = \sqrt{\tfrac{d}{dt}\sigma^2(t)}\; d\mathbf{W}$ SDE'si veriyi küçültmeden gürültü ekler: $\alpha_t = 1$ ve $\sigma_t = \sigma(t)$ olur. Tavlanmış Langevin dinamiğinin aşağı doğru indiği gürültü düzeyleri dizisinin sürekli zamanlı karşılığıdır.

<!--en:550938de-->
* **Varyansı koruyan (VP)** SDE ise zamana bağlı orana sahip bir Ornstein-Uhlenbeck sürecidir:

  $$
  d\mathbf{X} = -\tfrac12 \beta(t)\, \mathbf{X}\, dt + \sqrt{\beta(t)}\; d\mathbf{W},
  $$

  burada $\alpha_t = e^{-\frac12 \int_0^t \beta(r)\, dr}$ ve $\sigma_t^2 = 1 - \alpha_t^2$ olduğundan birim varyanslı veri her $t$ anında birim varyansını korur (:numref:`sec_mdl-sdes`).

<!--en:dacf9567-->
Bölümün geri kalanı VP süreciyle çalışır. VE süreci ise DDIM güncellemesinin son derece yalınlaştığı koordinat sistemi olarak bir kez geri dönecektir.

<!--en:9328ca53-->
Her $t$ anında çekirdek Gauss olduğundan koşullu skor $-\boldsymbol{\epsilon}/\sigma_t$ olur ve DSM her düzeyde doğrudan uygulanır. Düzeyler üzerinden pozitif bir $w(t) > 0$ ağırlığıyla ortalama almak **gürültü koşullu DSM kaybını** verir:

<!--en:6d73fc52-->
burada $t$ eğitim aralığından tekdüze dağılımla çekilir. Her $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ çekilişi bir regresyon çiftidir. Bölümün geri kalanında kullanılan kayıp budur. Şimdi ele alacağımız ağırlık seçimi ise ilk okumada ikincil bir ayrıntıdır.

<!--en:449328d0-->
Ağırlık fonksiyonu ağın ne öğrendiğini değil hangi düzeylere daha iyi hizmet edeceğini belirler. Ağ temsil edebildiği sürece her düzeyde uygulanan Vincent teoremi gereği herhangi bir pozitif $w$ için anakütle en küçükleyicisi her $t$ anında $\mathbf{s}(\cdot, t) = \nabla \log p_t$ alanıdır. Ağırlığın değiştirdiği şey her düzeyin toplam kayba katkısının büyüklüğüdür. :eqref:`eq_mdl-dsm-floor` uyarınca $t$ düzeyindeki taban $d/\sigma_t^2 - \mathbb{E}\|\nabla \log p_t\|^2$ olup küçük $\sigma_t$ değerlerinde $d/\sigma_t^2$ gibi büyür. Ağırlıksız bir kayba bu yüzden en az gürültülü düzeyler baskın çıkar.

<!--en:6dc1a85b-->
İki ağırlık seçimi standarttır. Bir sonraki alt bölümün ayrık zamanlı modeli bu büyümeyi sadeleştiren $w(t) = \sigma_t^2$ ağırlığını kullanır; böylece her düzey aynı büyüklük mertebesinde kayıp katkısı verir.

<!--en:c84501fa-->
İleri SDE'nin difüzyon katsayısının karesi olan $w = g^2$ *olabilirlik ağırlıklandırması*, skor hatasının doğrudan bir olabilirliği denetlediği ağırlıktır. Skorun bu ağırlık altındaki karesel hatası düzeyler üzerinden entegre edildiğinde, $p_T$ ile örnekleyicinin başladığı Gauss dağılımı arasındaki uyuşmazlık terimi dışında veriden ters zamanlı SDE'nin tanımladığı modele olan KL ıraksamasını üstten sınırlar (Alıştırma :exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`). Hesaplayabildiğimiz eğitim kaybı ise bu hatanın üzerinde kayıp tabanını da taşır ve olabilirlik ağırlıklandırması altında taban sorun çıkarır. VP sürecinde $g^2 = \beta$ olduğundan ağırlıklı taban $t \to 0$ iken $d/t$ gibi büyür ve $t = 0$ noktasına kadar integrali sonsuzdur. Eğitim bu nedenle küçük bir $\varepsilon > 0$ zamanından başlatılır (Alıştırma :exref:`ex_mdl-score-matching-diffusion-flow-weightings`).

<!--en:561f34bf-->
Üretim aşaması yeni hiçbir araç gerektirmez: iki örnekleyici tam skor yerine öğrenilen alan konularak çalıştırılır. $[0, T]$ üzerindeki bir $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\, dt + g(t)\, d\mathbf{W}$ ileri SDE'si için $p_T$ dağılımına yaklaşıklık yapan Gauss dağılımından başlar, ardından $t = T$ anından $0$ anına doğru ya ters zamanlı SDE'yi (:numref:`sec_mdl-time-reversal`) ya da olasılık akışı ODE'sini (:numref:`sec_mdl-probability-flow-ode`) entegre ederiz:

<!--en:34cb312c-->
burada $\bar{\mathbf{W}}$ zamanda geriye doğru akan bir Brown hareketidir. VP süreci için $\mathbf{f} = -\tfrac12 \beta \mathbf{x}$ ve $g^2 = \beta$ alınır.

<!--en:4a477ee6-->
Üretici bir model böylece bir üçlüden oluşur: bir ileri süreç, öğrenilmiş bir skor ve bir örnekleyici. :numref:`fig_mdl-dyn-noising-denoising`, :numref:`fig_mdl-dyn-forward-reverse` içindeki ileri ve ters yoğunlukların eşlikçisi olarak bu üçlüyü iki boyutta iş başında gösterir.

<!--en:ea695284-->
![$t/T = 0$, $0.02$ ve $1$ anlarında VP ileri süreci altında izotropik bir Gauss dağılımına yaklaşan iki hilal dağılımı (üst satır, soldan sağa). Alt satır aynı marjinalleri ters yönde, sağdan sola doğru geçer; kısa oklar gürültülendirilmiş verinin tam $\nabla\log p_t$ skorunun yönünü gösterir. Yüksek gürültüde skor orijine doğru çekimdir; düşük gürültüde ise veriye doğru yönelir.](../img/mdl-dyn-noising-denoising.svg)

<!--en:02d00894-->
### DDPM ve Varyansı Koruyan SDE

<!--en:a5c9afc2-->
Gürültü Giderici Difüzyon Olasılıksal Modeli (DDPM) :cite:`ho2020denoising` ayrık zamanda yazılmıştır ve ilk bakışta ayrı bir kurgu gibi görünür. Bir gürültülendirme zinciri, bir kayıp ve bir örnekleyici olmak üzere üç parçadan oluşur ve bunların her birinin elimizde zaten var olan bir yapının karşılığı olduğu ortaya çıkar. Zincir, $\beta_1, \ldots, \beta_N \in (0, 1)$ çizelgenine sahip $N = 1000$ gürültülendirme adımlı bir Markov zinciridir:

<!--en:9bd9454b-->
her adımda durumu biraz küçültür ve üzerine az miktarda gürültü ekler. Bu ve bir sonraki alt bölümde $t$ indisi $t = 0, 1, \ldots, N$ düzeylerini sayar ve $t$ düzeyi $\Delta = T/N$ olmak üzere sürekli SDE'nin $t\, \Delta$ zamanına karşılık gelir.

<!--en:416208ec-->
Bu zincir VP-SDE ile nasıl ilişkilidir? $\beta_t = \beta((t-1)\Delta)\, \Delta$ seçildiğinde adım, $\beta_t$ cinsinden birinci mertebeye kadar VP-SDE'nin $(1 - \tfrac12 \beta_t)\, \mathbf{x}_{t-1} + \sqrt{\beta_t}\, \boldsymbol{\epsilon}_t$ Euler-Maruyama adımıyla örtüşür. Dahası da doğrudur ve :numref:`sec_mdl-euler-maruyama` bunu sabit oran için göstermişti: bu adım hemen hemen aynı uzunluktaki bir zaman aralığı boyunca VP sürecinin *tam* geçişidir. Herhangi iki zaman arasındaki VP çekirdeği, $\beta$ integrali bu iki zaman arasında alınmak üzere $0$ anından yazdığımız biçime sahiptir. Üzerinde $\int \beta(r)\, dr = -\log(1 - \beta_t)$ sağlanan bir aralık alın. Çekirdeğinin ortalama katsayısı $e^{-\frac12 \int \beta} = \sqrt{1 - \beta_t}$ ve varyansı $1 - (1 - \beta_t) = \beta_t$ olur ki bu tam olarak $\mathbf{x}_{t-1}$ verildiğinde :eqref:`eq_mdl-ddpm-forward` dağılımıdır. Standart çizelgenin en büyük adımı olan $\beta_t = 0.02$ için böyle bir aralıkta $0.02$ yerine $\int \beta = 0.0202$ çıkar. Dolayısıyla DDPM zinciri ayrık anlarda gözlemlenen VP sürecidir ve $\mathbf{x}_0$ verildiğinde $\mathbf{x}_t$ dağılımı $0$ anından başlayan bir VP çekirdeğidir. Bu alt bölümden akılda tutulması gereken ana sonuç budur; DDPM eğitim kaybı buradan iki satırda çıkar. DDPM'nin kendi gösteriminde marjinal dağılım SDE'ye hiç başvurmadan doğrudan zincir üzerinde de doğrulanabilir.

<!--en:e18c61b2-->
**Önerme ($\bar{\alpha}$-marjinali).** *$\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)$ olsun. Bu durumda $\mathbf{x}_0$ koşulu altında,*

<!--en:1d6a08de-->
**İspat.** $t$ üzerinden tümevarım yapalım; $t = 0$ durumu $\bar\alpha_0 = 1$ ile sağlanır. :eqref:`eq_mdl-ddpm-marginal` bağıntısının $t - 1$ adımında geçerli olduğunu varsayıp :eqref:`eq_mdl-ddpm-forward` içine yerleştirin:

<!--en:b15edeeb-->
burada $\boldsymbol{\epsilon}'$ ve $\boldsymbol{\epsilon}_t$ bağımsız standart Gauss vektörleridir. Bağımsız Gauss değişkenlerinin toplamı yine varyansları toplamına sahip bir Gauss değişkenidir; $(1 - \beta_t)(1 - \bar{\alpha}_{t-1}) + \beta_t = 1 - (1 - \beta_t)\bar{\alpha}_{t-1} = 1 - \bar{\alpha}_t$ ve $(1 - \beta_t)\bar{\alpha}_{t-1} = \bar{\alpha}_t$ eşitlikleri ispatı tamamlar. $\blacksquare$

<!--en:69cb532b-->
Önceki alt bölümün çekirdek gösteriminde DDPM $\alpha_t = \sqrt{\bar{\alpha}_t}$ ve $\sigma_t = \sqrt{1 - \bar{\alpha}_t}$ katsayılarına sahiptir. Bu sayede eğitim zinciri hiçbir zaman adım adım koşturmaz; :eqref:`eq_mdl-ddpm-marginal` ile herhangi bir düzeye tek adımda sıçrar ve çekirdek Gauss olduğu için DSM doğrudan uygulanır: koşullu skor $-\boldsymbol{\epsilon}/\sigma_t$ değeridir. Skor modelini bir gürültü tahmin ağı üzerinden $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$ biçiminde parametrelendirelim. O zaman,

<!--en:486594bc-->
elde edilir; yani DDPM *basit kaybı* $\tfrac12\mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \|^2$, $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$ ağırlıklı :eqref:`eq_mdl-ncsm-loss` gürültü koşullu DSM kaybıdır. "Eklediğin gürültüyü tahmin et" kuralı, kayıp tabanının $1/\sigma_t^2$ büyümesini sadeleştiren bir ağırlıkla yapılan gürültü giderici skor eşleştirmedir: her düzey $d$ mertebesinde bir kayıp katkısı sunar. (:cite:`ho2020denoising` okurları için küçük bir uyarı: makale bizim $\alpha_t$ terimimiz $\sqrt{\bar\alpha_t}$ sinyal katsayısı iken $1 - \beta_t$ yerine $\alpha_t$ yazar ve basit kaybında bizim $\tfrac12$ çarpanımız yer almaz.)

<!--en:ce3bfc89-->
Üçüncü parça örnekleyicidir. *Atasal örnekleme* düzeyleri $N$ değerinden $1$ değerine doğru adım adım iner:

<!--en:f135fc94-->
son adımda ek gürültü terimi konulmaz. $\beta_t$ cinsinden birinci mertebeye kadar bu ifade $\mathbf{x}_t + \tfrac12 \beta_t \mathbf{x}_t + \beta_t \mathbf{s}_{\boldsymbol{\theta}} + \sqrt{\beta_t}\, \boldsymbol{\xi}$, yani VP süreci için :eqref:`eq_mdl-score-samplers` içindeki ters SDE'nin Euler-Maruyama adımıdır. Model ilk kez farklı bir yoldan, bir gizil değişken modelinin log-olabilirliği üzerindeki varyasyonel bir alt sınır olarak türetilmişti :cite:`sohl2015deep,ho2020denoising`; :numref:`sec_diffusion-design-space` bu yolu izler ve her düzeyde farklı bir ağırlığa sahip aynı regresyona ulaşır.

<!--en:c15f9050-->
Aşağıdaki örnekleyiciler $N = 1000$ düzey boyunca $\beta_t$ değerinin $10^{-4}$ ile $0.02$ arasında doğrusal arttığı standart çizelgeyi kullanır. VP süreci birim varyanslı veriler için kurulduğundan buradan itibaren karışım *standartlaştırılmıştır*: $\sqrt{4.25}$ değerine bölünmüştür, modları $\pm 2/\sqrt{4.25} = \pm 0.970$ noktalarında ve bileşen standart sapması $0.243$ değerindedir. Örneklemeye geçmeden önce çizelgenin kendisine bakalım. Üç düzeyde $\bar\alpha_t$ değerini, ilk ve son düzeyde ise bir sonraki alt bölümün zaman değişkeni olarak kullanacağı gürültü-sinyal oranı $\sqrt{(1 - \bar\alpha_t)/\bar\alpha_t}$ değerini yazdırıyoruz.

<!--en:61faaf07-->
Sinyal başta yavaşça, sonda ise tamamen silinir. $t = 100$ düzeyinde $\bar{\alpha} = 0.897$ olur ve gürültülü dağılım $\pm\sqrt{0.897} \cdot 0.970 = \pm 0.92$ modları ile $\sqrt{0.897 \cdot 0.243^2 + 0.103} = 0.39$ bileşen standart sapmasına sahip iki modlu yapısını korur. $t = N$ düzeyinde ise $\bar\alpha_N \approx 4 \times 10^{-5}$ olur ve başlangıç verisi ne olursa olsun örnek artık standart bir Gauss dağılımıdır. İlk düzeyden son düzeye kadar gürültü-sinyal oranı dört büyüklük mertebesi artarak $0.01$ düzeyinden $157$ düzeyine çıkar.

<!--en:178a0882-->
## Deterministik Örnekleme ve Kılavuzlama

<!--en:de3cc786-->
Atasal örnekleme ağı her düzeyde bir kez, yani örnek başına $N = 1000$ kez çağırır. Aynı ağ çok daha az çağrıyla örnek üretebilir mi? DDIM bunu başarır ve arkasındaki neden ODE çözücülerine ilişkin temel bir gerçektir. Bu gerçeği önce tam skorlar üzerinde kanıtlayacak, ardından DDIM örnekleyicisini bir kez uydurulmuş skorlar üzerinde çalıştıracak ve son olarak bir sınıfa doğru kılavuzlandığında örnekleyicinin neyi izlediğini soracağız.

<!--en:b633571d-->
### Gürültü Giderici Difüzyon Örtük Modelleri

<!--en:92be2562-->
Olasılık akışı ODE'si deterministik ve düzgün olduğundan onu entegre etmek için kaba bir düzey ızgarası yeterli olmalıdır. Gürültü giderici difüzyon örtük modelleri (DDIM) :cite:`Song.Meng.Ermon.2020`, eğitilmiş gürültü tahmin ağını yeniden kullanan ve ara düzeyleri atlayan bir güncellemeyle bunu gerçekleştirir. $t$ düzeyinde ağın gürültü tahmini :eqref:`eq_mdl-ddpm-marginal` marjinalini ters çevirerek temiz örneğe ilişkin bir tahmin verir:

<!--en:f56f70f6-->
Daha erken herhangi bir $t' < t$ düzeyine geçmek için DDIM, örneği bu temiz tahminden ve *aynı* gürültü tahmininden $t'$ düzeyinin katsayılarıyla yeniden kurar:

<!--en:e38095ca-->
Güncelleme deterministiktir: içeriye taze gürültü girmez. Harfi harfine okunduğunda bir örneği $(\hat{\mathbf{x}}_0, \boldsymbol{\epsilon}_{\boldsymbol{\theta}})$ çiftine ait $\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\epsilon}$ ileri eğrisi boyunca taşır. Ancak en küçük karelerle eğitilmiş bir ağ bu özel örneği üreten gürültüyü değil $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ koşullu ortalamasını döndürür ve bu tahmin düzeyden düzeye değişir. Öyleyse DDIM gerçekte hangi denklemi entegre eder ve uzun bir adım aralığı ne büyüklükte hata yapar?

<!--en:16aa4b71-->
Basit bir koordinat dönüşümü iki soruyu birden yanıtlar. Durumu $\sqrt{\bar\alpha_t}$ değerine bölün. Yeniden ölçeklenmiş $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ noktası, çizelgeyle birlikte yazdırdığımız gürültü-sinyal oranı $\bar\sigma_t = \sqrt{(1 - \bar{\alpha}_t)/\bar{\alpha}_t}$ olmak üzere $\mathbf{x}_0 + \bar\sigma_t \boldsymbol{\epsilon}$ değerine eşittir. Bu koordinatlarda VP süreci, ilk düzeyde $0.01$ değerinden son düzeyde $157$ değerine büyüyen $\bar\sigma$ ölçekli gürültü artı temiz veriden oluşan bir VE sürecidir. Çizelge yalnızca ızgaranın hangi $\bar\sigma$ değerlerine uğrayacağını belirler. $\bar{\mathbf{x}}_t$ ve $\bar\sigma_t$ üzerindeki çizgi yeniden ölçeklenmiş noktayı ve onun gürültü düzeyini işaretler; $\bar\alpha_t$ üzerindeki çizgi ise DDPM gösteriminden gelir ve farklı bir anlam taşır.

<!--en:897a729c-->
**Önerme (DDIM Euler yöntemidir).** *$(\bar\sigma, \bar{\mathbf{x}})$ koordinatlarında :eqref:`eq_mdl-ddim-update` DDIM güncellemesi,*

<!--en:2544ed25-->
*biçimini alır; bu ise $d\bar{\mathbf{x}}/d\bar\sigma = \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ ODE'sinin tek bir Euler adımıdır. $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ alanı tam gürültü tahmini $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ olduğunda bu ODE, VP sürecinin $(\bar\sigma, \bar{\mathbf{x}})$ koordinatlarında yazılmış olasılık akışı ODE'sidir.*

<!--en:907bf4ea-->
**İspat.** (i) adımı salt cebirdir; işin özü olasılık akışı ODE'sinin yeni koordinatlarda bu biçimi aldığını gösteren (ii) ve (iii) adımlarındadır. (ii) adımında $t$ sürekli SDE zamanıdır.

<!--en:9db20bb9-->
(i) :eqref:`eq_mdl-ddim-update` bağıntısını $\sqrt{\bar\alpha_{t'}}$ değerine bölün ve $\hat{\mathbf{x}}_0 = \bar{\mathbf{x}}_t - \bar\sigma_t \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ ifadesini yerine koyun: $\bar{\mathbf{x}}_{t'} = \hat{\mathbf{x}}_0 + \bar\sigma_{t'}\boldsymbol{\epsilon}_{\boldsymbol{\theta}} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$.

<!--en:5f8a23af-->
(ii) $\alpha_t = \sqrt{\bar\alpha(t)}$ ve $\bar\alpha(t) = e^{-\int_0^t\beta}$ ile :eqref:`eq_mdl-score-samplers` içindeki $d\mathbf{x}/dt = -\tfrac12\beta\mathbf{x} - \tfrac12\beta\nabla_{\mathbf{x}}\log p_t$ VP olasılık akışı ODE'sinde değişken değiştirin. $\bar{\mathbf{x}}_t$ yoğunluğu $\bar p_t$ olsun; bu durumda $\nabla_{\mathbf{x}}\log p_t = \nabla_{\bar{\mathbf{x}}}\log\bar p_t/\sqrt{\bar\alpha}$ olur. $d\sqrt{\bar\alpha}/dt = -\tfrac12\beta\sqrt{\bar\alpha}$ olduğundan büzülme terimleri sadeleşir ve $d\bar{\mathbf{x}}/dt = -\tfrac{\beta}{2\bar\alpha}\nabla\log\bar p_t$ kalır. $\bar\sigma^2 = 1/\bar\alpha - 1$ bağıntısından $d\bar\sigma/dt = \beta/(2\bar\alpha\bar\sigma)$ bulunur ve iki türevi birbirine bölmek $d\bar{\mathbf{x}}/d\bar\sigma = -\bar\sigma\, \nabla \log \bar p(\bar{\mathbf{x}})$ denklemini verir.

<!--en:a6d8c079-->
(iii) $\mathcal{N}(\mathbf{x}_0, \bar\sigma^2\mathbf{I})$ çekirdeği için Tweedie formülü $\mathbb{E}[\mathbf{x}_0 \mid \bar{\mathbf{x}}] = \bar{\mathbf{x}} + \bar\sigma^2\nabla\log\bar p$ olduğundan $\mathbb{E}[\boldsymbol{\epsilon} \mid \bar{\mathbf{x}}] = (\bar{\mathbf{x}} - \mathbb{E}[\mathbf{x}_0\mid\bar{\mathbf{x}}])/\bar\sigma = -\bar\sigma\nabla\log\bar p$ elde edilir ki bu da (ii) adımının sağ tarafıdır. $\bar{\mathbf{x}}_t$ üzerine koşullandırmak $\mathbf{x}_t$ üzerine koşullandırmakla aynıdır. $\blacksquare$

<!--en:e4cceada-->
DDIM böylece gürültü düzeyinin zaman rolünü oynadığı bir saatte olasılık akışı ODE'si için birinci mertebeden bir çözücüdür. Yaptığı hata doğrudan Euler hatasıdır: tam $\hat{\boldsymbol{\epsilon}}$ yörünge boyunca değişirken tek bir adım aralığı $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ değerini sabit tutar. İki sonuç önermesi bu hatanın iki uç noktasını işaretler.

<!--en:385f5529-->
**Sonuç (noktasal bir kütle hatasız entegre edilir).** *Veri tek bir $\mathbf{x}_0$ noktasından ibaretse tam $\hat{\boldsymbol{\epsilon}}$ ile atılan her DDIM adım aralığı, uzunluğu ne olursa olsun tam olasılık akışı yörüngesinin üzerine konar.* Burada $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ olur ve $d\bar{\mathbf{x}}/d\bar\sigma = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ denkleminin bir çözümü boyunca $(\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ oranı sabittir. Sağ tarafı sabit olan bir denklemde Euler adımı tamdır.

<!--en:0c5be765-->
**Sonuç (Gauss verisi büzülür).** *$\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ verisi için tam akış birim gönderimdir; ancak tam gürültü tahminiyle atılan tek bir DDIM adım aralığı her örneği*

<!--en:e9d3fda4-->
*çarpanıyla çarpar ki bu değer pozitif uzunluklu her adım aralığında $1$ sayısının altındadır.* VP süreci böyle bir veriyi olduğu gibi bırakır: her düzeyde marjinal $\mathcal{N}(\mathbf{0}, \mathbf{I})$, skor $-\mathbf{x}$ olur ve $-\tfrac12 \beta \mathbf{x} - \tfrac12 \beta (-\mathbf{x})$ olasılık akışı sürüklenmesi sıfırlandığından tam akışta hiçbir örnek kıpırdamaz. Tweedie formülüne göre $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \sqrt{1 - \bar\alpha_t}\, \mathbf{x}_t$ olur ve bunu :eqref:`eq_mdl-ddim-update` içine yerleştirmek yukarıdaki çarpanı verir. $\bar\alpha_t = \cos^2\phi_t$ yazımı bu çarpanı ilerlenen açının kosinüsüne dönüştürür. Çizgili koordinatlarda tam çözüm $\bar{\mathbf{x}} \propto \sqrt{1 + \bar\sigma^2}$ olduğundan $\hat{\boldsymbol{\epsilon}} = \bar\sigma\bar{\mathbf{x}}/(1 + \bar\sigma^2)$ yörünge boyunca değişir. Onu tüm adım aralığı boyunca sabit tutmak yukarıdaki çarpan oranında fazladan sinyal siler.

<!--en:b2f47474-->
Sonuç önermesi tek bir adım aralığının çarpanını verir. Bir örnekleme çalıştırması boyunca bu çarpanlar birbiriyle çarpılır; biz bu çarpımı DDPM çizelgeninin eşit aralıklı 10, 50 ve 999 adım aralığı için hesaplıyoruz (999 adım aralığı 1000 düzeyin tamamını teker teker geçer). Peki Gauss olmayan verilerde bu hatanın ne kadarı varlığını sürdürür? Bunu görmek için DDIM, temiz değerler $m = 0.970$ ve $v_0 = 0.243^2$ olmak üzere $t$ düzeyindeki gürültülü dağılımın $\pm\sqrt{\bar\alpha_t}\, m$ modlarına ve $\bar\alpha_t v_0 + 1 - \bar\alpha_t$ bileşen varyansına sahip olduğu standartlaştırılmış karışım üzerinde $\hat{\epsilon} = -\sqrt{1 - \bar\alpha_t}\, \nabla \log p_t$ tam gürültü tahminiyle çalıştırılır. Aynı başlangıç çekilişlerinden 10 ve 50 adım aralığını 999 adım aralığıyla iki yoldan karşılaştırıyoruz: eşleşmiş uç noktalar arasındaki ortalama uzaklıkla ve iki örneklemin ampirik dağılım fonksiyonları arasındaki en büyük fark olan Kolmogorov-Smirnov (KS) istatistiğiyle.

<!--en:77b278ab-->
On adım aralığı birim varyanslı Gauss verisini $0.832$ çarpanıyla, elli adım aralığı $0.964$ çarpanıyla ve 999 adım aralığı $0.998$ çarpanıyla küçültür. Gürültü tahmini tam olduğundan bu çarpanlar deterministiktir ve yalnızca Euler hatasını ölçer. Beş kat fazla adım aralığı birinci mertebeden bir yöntemden beklendiği üzere eksikliği $0.17$ düzeyinden $0.04$ düzeyine indirir. Karışım da aynı biçimde davranır: On adım aralığı modların $\pm 0.97$ konumunda durduğu bir ölçekte 999 adım aralıklı sonuçtan ortalama $0.08$ uzağa konar ve KS istatistiği de $0.08$ çıkar. Elli adım aralığı her iki sayıyı da yaklaşık $0.02$ düzeyine düşürür. :numref:`fig_mdl-dyn-ddim-strides` her iki deneyi birlikte çizer.

<!--en:1f4cadbb-->
![(a) Standartlaştırılmış karışımın her $(x_0,\epsilon)$ ileri çifti kendine ait bir eğriye sahiptir; mavi çift vadiyi aşmıştır. Aynı gürültü ucundan başlayan tam gürültü tahminli DDIM, olasılık akışı ODE'sini izleyerek (10 adım aralığı, noktalar; 999 adım aralığı, düzey başına bir adım, kesikli çizgi) diğer moda iner: örneğin kendi ileri eğrisini hiç görmez. (b) Birim varyanslı Gauss verisinde tam akış birim gönderimdir (kesikli çizgi); tam gürültü tahminli on DDIM adım aralığı ise Gauss sonuç önermesindeki Euler hatası uyarınca her örneği $0.83$ çarpanıyla küçültür.](../img/mdl-dyn-ddim-strides.svg)

<!--en:10554afc-->
(a) paneli güncellemenin harfi harfine okunuşuna yanıt verir: örnek kendisini üreten ileri eğri boyunca değil gürültü ucundan geçen olasılık akışı yörüngesi boyunca yol alır. DDIM, üyeleri seçilen miktarda gürültüyü yeniden enjekte eden ve ileri sürecin tek zamanlı marjinallerini paylaşan ters süreçler ailesinin (:numref:`sec_mdl-time-reversal`) deterministik ucudur; bu sayede eğitilmiş tek bir ağ tüm aileye hizmet eder. :numref:`sec_diffusion-samplers` bunların arasından seçim yapar.

<!--en:39894750-->
### Uydurulmuş Skorlar Üzerinde DDIM

<!--en:e5d281c8-->
Şimdiye dek her örnekleyiciye tam skor hazır verildi. Şimdi Langevin dinamiğini alt eden veri üzerinde, yani soldakinin kütlenin $0.8$, sağdakinin ise $0.2$ payını tutacak biçimde yeniden ağırlıklandırıldığı $-m$ ve $+m$ konumlarındaki standartlaştırılmış iki mod üzerinde skoru kendimiz öğrenip onunla örnekleme yapıyoruz.

<!--en:90df1cc6-->
Modelimiz tek düzeyde işe yarayan 17 sabit öznitelikten oluşuyor; ancak bu kez 50 adım aralıklı bir DDIM çalıştırmasının uğradığı 50 düzeyin her birinde ayrı ayrı uyduruluyor. Her düzeyde 4096 temiz çekilişi dörder kez gürültülendiriyor ve tümseklerin özgün veriyi kapladığı gibi standartlaştırılmış veriyi de kaplaması için $\sqrt{4.25}\, x_t$ noktasında değerlendirilen gürültülü nokta öznitelikleri üzerine $\epsilon$ gürültüsünü regresyonla oturtuyoruz. Küçük bir ağırlık sönümü (:numref:`sec_weight_decay`), belirli bir düzeyde hiçbir çiftin ulaşmadığı tümsekleri dizginler: en küçük kareler tıpkı $x = 8$ uyumunda yaptığı gibi bu ağırlıkları keyfi bırakırdı, ceza terimi ise onları sıfıra çeker. Ardından DDIM önceki hücrenin başlangıç gürültüsünden iki kez çalıştırılır: bir kez dengesiz karışımın tam gürültü tahminiyle, bir kez de uydurulmuş tahminle. Her düzeyde yapılan regresyon tek bir düzeyin öğrenemediğini öğrenebiliyorsa her iki satır da kütlesi $0.2$ olan bir hafif mod göstermelidir.

<!--en:5dc41536-->
Gerçekten de gösterirler. Tek bir düzeyin tam skorunu kullanan Langevin dinamiğinin neredeyse yarı kütleyi bıraktığı hafif moda her iki satır da yüzde bir ya da iki hata payıyla örneklerin beşte birini yerleştirir. Uydurulmuş örnekleyici hiçbir zaman bir yoğunluk, bir skor ya da $0.2$ sayısını görmedi; gördüğü tek şey gürültülü noktalar ve onları üreten gürültüydü.

<!--en:30f1d632-->
İki satır aynı başlangıç gürültüsünden yola çıktığından paylaştıkları şey örnekleyicinin kendi hatası, birbirlerinden ayrıldıkları kısım ise model uyumunun hatasıdır. Her ikisi de $0.97$ değerinden yüzde birkaç birim kısa kalan bir hafif mod ile $0.243$ karşısında yaklaşık $0.23$ genişliğinde, biraz fazla dar bir ağır mod paylaşır. Tam gürültü tahmininde tek hata Euler hatası olduğundan bu doğrudan elli adım aralığının hatasıdır ve elli adım aralığının Gauss verisini $0.964$ ile çarptığı Gauss sonuç önermesinin beklediğimiz boyuttadır: yüzde birkaçlık bir büzülme. Model uyumu kendi adına gözle görülür tek bir ek hata katar: tam satırda yaklaşık $0.24$ olan hafif mod genişliğinin $0.25$ ile $0.28$ arasına yayılması. İki mod verideki payları dışında hiçbir şeyde ayrılmadığından bu fazlalık doğrudan örnek sayısından kaynaklanır: en küçük kareler 17 ağırlığını çiftlerin yoğunlaştığı yerde harcar ve çiftlerin yalnızca beşte biri hafif moda düşer. KS istatistikleri de bunu doğrular: her iki satır da veriden çekilen taze örneklemlerden yalnızca yüzde birkaç birim uzaktadır ve iki satırın birbirine uzaklığı da bundan fazla değildir.

<!--en:6a1ccf6a-->
Gerçek bir difüzyon modeli her düzeyi ayrı ayrı uydurmaz; ağı gürültü düzeyini girdi olarak alır ve ağırlıklarını tüm düzeyler arasında paylaşır (Alıştırma :exref:`ex_mdl-score-matching-diffusion-flow-learned-noise`). Buna karşın regresyon, örnekleyici ve iki hata türü aynı kalır.

<!--en:52a214ed-->
### Bayes Kuralıyla Kılavuzlama

<!--en:bf738c32-->
$p$ için kurulan bir örnekleyici $p$ içinde bulunan her türden örneği döndürür. Çoğu zaman yalnızca tek bir türü isteriz: tek bir sınıfın görüntülerini ya da bir altyazıya uyan görüntüleri. *Kılavuzlama* (guidance), izlediği skoru değiştirerek örnekleyiciyi bir $y$ sınıfına doğru çevirir. :numref:`sec_diffusion-images` kılavuzlamalı örnekleyiciler kurar ve bunları görüntüler üzerinde ölçer. Burada karışımın elle doğrulamamıza izin verdiği iki temel gerçeği kayda geçiriyoruz: kılavuzlama skorlar üzerinde Bayes kuralıdır ve birin üzerindeki bir ölçekte örnekleyici hiçbir gürültülendirilmiş verinin sahip olamayacağı yoğunlukları izler.

<!--en:bc1aded3-->
Eşit ağırlıklı standartlaştırılmış karışım üzerinde $y$ etiketi "sağ mod" olsun; yani $m = 0.970$ ve $v_0 = 0.243^2$ ile yalnızca $\mathcal{N}(m, v_0)$ sınıfından örnekler istiyoruz. $t$ gürültü düzeyindeki $p_t(\mathbf{x} \mid y) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})$ Bayes kuralı, $p(y)$ kanıt terimi $\mathbf{x}$ durumuna bağlı olmadığından skorlar için toplamsal hale gelir:

<!--en:1cd41e75-->
Koşullu skor, koşulsuz skor artı bir sınıflandırıcının log-olasılığının gradyanıdır ve bu bölümdeki her örnekleyici onunla hiç değiştirilmeden çalışır. **Sınıflandırıcı kılavuzlaması** :cite:`Dhariwal.Nichol.2021` ikinci terimi gürültülü girdiler üzerinde eğitilmiş bir $p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t)$ sınıflandırıcısından alır ve bir $\gamma$ **kılavuzlama ölçeğiyle** çarpar:

<!--en:983d47be-->
$\gamma = 1$ için bu ifade doğrudan Bayes kuralıdır. $\gamma > 1$ içinse kılavuzlanmış alan, sınıflandırıcı olasılığını bir kuvvete yükselten *eğilmiş* (tilted) bir yoğunluğun skorudur. **Sınıflandırıcısız kılavuzlama (CFG)** :cite:`Ho.Salimans.2022`, :eqref:`eq_mdl-guidance-bayes` bağıntısını sağdan sola $\nabla \log p_t(y \mid \mathbf{x}) = \nabla \log p_t(\mathbf{x} \mid y) - \nabla \log p_t(\mathbf{x})$ biçiminde okur ve böylece hiçbir sınıflandırıcıya ihtiyaç duymaz; tek bir ağın birlikte sağlayabildiği (:numref:`subsec_diffusion-images-guided`) koşullu $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, y)$ ve koşulsuz $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)$ skor modelleri yeterlidir:

<!--en:0e102b10-->
eşdeğer yazılımla $(1 - \gamma)\, \mathbf{s}_\varnothing + \gamma\, \mathbf{s}_y$ elde edilir ki bu ifade $\gamma > 1$ için koşullu skorun ötesine dışdeğerleme yapar.

<!--en:f38285fc-->
Tek bir matematiksel gerçek $\gamma > 1$ durumunun yorumunu sınırlar: eğilmiş $\tilde p_t$ yoğunluğu genel olarak *hiçbir* temiz dağılımın gürültülendirilmiş marjinali değildir. $p_t$ marjinali $\sqrt{\bar\alpha_t}\, \mathbf{x}_0$ değişkeninin $\sigma_t$ ölçeğinde gürültülendirilmiş dağılımı olduğundan :eqref:`eq_mdl-noised-curvature` eğrilik sınırı uyarınca veri ne olursa olsun $-\nabla^2 \log p_t$ matrisinin hiçbir özdeğeri $1/\sigma_t^2$ değerini aşamaz. Sınıflandırıcıyı $\gamma$ kuvvetine yükseltmek özellikle sınıfların tam ortasında fazladan eğrilik ekler. Karışım örneğinde $v_t = \bar\alpha_t v_0 + \sigma_t^2$ gürültülendirilmiş tek bir sınıfın varyansı olmak üzere $\gamma > 1 + v_0 v_t/(\sigma_t^2 m^2)$ aşıldığı anda bu sınır ortada bozulur (Alıştırma :exref:`ex_mdl-score-matching-diffusion-flow-guided-marginals`). Bu eşik en gürültülü düzeylerde $1.0625$, $t = 100$ düzeyinde ise $1.09$ değerindedir. $\gamma = 3$ seçildiğinde sınır bin düzeyden yalnızca en az gürültülü yaklaşık on tanesinde, $\gamma = 10$ seçildiğinde ise daha da azında korunur.

<!--en:084b533d-->
Bu neden umurumuzda olsun? Eğilmiş yoğunluklar tek bir temiz dağılımın gürültülendirilmiş marjinalleri olsaydı onların skorları üzerinde çalıştırılan bir ters zincir tıpkı $p$ için yaptığı gibi o temiz dağılım üzerinde sonlanırdı. Öyle olmadıkları için kılavuzlanmış bir zincirin nerede sonlanacağını önceden hiçbir şey garanti etmez. Deneyip görelim: :numref:`sec_mdl-ddpm-discretized-sde` içindeki atasal zinciri tam skorlar üzerinde, yani karışımın koşulsuz skoru ile tekil $\mathcal{N}(\sqrt{\bar\alpha_t}\, m,\ v_t)$ Gauss dağılımının sınıf koşullu skorunu $\gamma \in \{1, 3, 10\}$ değerlerinde :eqref:`eq_mdl-cfg` ile birleştirerek çalıştırıyoruz.

<!--en:5350a944-->
$\gamma = 1$ değerinde zincir hedef sınıfı aslına sadık biçimde yeniden üretir: koşulsuz karışımın kütlenin yalnızca yarısını koyduğu sıfırın sağ tarafına tüm kütle yerleşir ve ortalama ile standart sapma tam $0.970$ ve $0.243$ değerlerinin yaklaşık $0.01$ yakınında kalır. $\gamma = 3$ ve $10$ değerlerinde modlar arasında taşınacak kütle kalmadığından kılavuzlama doğrudan modun kendisini sınıf sınırından uzağa, önce yaklaşık $1.03$, ardından $1.07$ ile $1.08$ arasına kaydırır. Genişlik ise neredeyse hiç değişmez ve $0.24$ değerinin yaklaşık $5\%$ komşuluğunda kalır.

<!--en:911bafa3-->
Bozulan eğrilik sınırının etkisi tam burada görünür. Temiz düzeyde sınıflar birbirinden sekiz standart sapma uzaktadır ve sınıflandırıcı kesindir; dolayısıyla oradaki eğilmiş yoğunluk her $\gamma$ için $0.970$ ortalamalı sınıfın kendisidir. Tek bir ileri sürecin marjinallerini izleyen bir zincir tam bu noktada sonlanırdı. Oysa $\gamma = 3$ ve $10$ değerlerinde bizim zincirimiz bu ortalamanın yaklaşık $0.06$ ve $0.1$ birim sağında sonlanır; çünkü skorlarını izlediği yoğunluklar tek bir ileri sürece ait değildir. Söz konusu kayma gürültülendirilmiş sınıfların birbiriyle örtüştüğü ara düzeylerde üretilir (Alıştırma :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels`). Böylece $\gamma > 1$ kılavuzlaması örnekleri diğer sınıftan uzağa, hedef sınıfın kendi oturduğu yerin bile ötesine iter. Tek bir Gauss modundan oluşan bir sınıfın kaybedecek pek çeşitliliği yoktur; görüntülerde ise bu çeşitlilik kaybı doğrudan ölçülebilir (:numref:`subsec_diffusion-images-guided`).

<!--en:4baa454f-->
Kılavuzlamalı olsun ya da olmasın bu bölümdeki her örnekleyici skoru defalarca değerlendirir; çünkü izlediği yollar kıvrımlıdır. Gauss sonuç önermesi en basit verinin bile DDIM saatinde yolları büktüğünü göstermişti. İleri süreci yalnızca Gauss çekirdekleri uğruna seçtik ve yollarının kolay izlenip izlenmediğini hiç sormadık. Peki gürültüden veriye giden hangi yollar düzdür?

<!--en:30ac03ff-->
## Özet

<!--en:de6ef577-->
Bir skor herhangi bir normalleştirme sabitine ihtiyaç duymaz ve gürültü eklenmiş veri için her eğitim çiftinde bildiğimiz $-\boldsymbol{\epsilon}/\sigma$ hedefinin koşullu ortalamasıdır. Bu nedenle gürültülü çiftler üzerindeki en küçük kareler yöntemi, skoru yalnızca örneklerden öğrenir ve kaybı sıfırda değil sonsal varyans tabanında sonlanır. Tek bir gürültü düzeyi yeterli değildir: veriden uzakta uyum keyfidir ve Langevin dinamiği başlangıçtaki oranlarını koruyarak örneklerinin neredeyse yarısını kütlenin beşte birini barındıran bir modda bırakır. Bir ileri sürecin her düzeyindeki skorlar elde edildiğinde, en iyi bilinen iki örnekleyici zaten elimizde bulunan denklemleri ayrıklaştırır. DDPM, kaybı $\sigma_t^2$ ile ağırlıklandırılmış gürültü giderici skor eşleştirme olan, ayrık zamanlarda gözlemlenen varyansı koruyan SDE'dir. DDIM ise $(\bar\sigma, \bar{\mathbf{x}})$ koordinatlarında olasılık akışı ODE'si için Euler yöntemidir; bir nokta kütlesi için tamdır, Gauss verisi için ise fazla daraltıcıdır. Her düzeyde en küçük karelerle uydurulmuş skorlar üzerinde çalıştırıldığında DDIM, tek bir düzeyin geri kazanamadığı $0.8$ ve $0.2$ ağırlıklarını geri vermiştir. Kılavuzlama, skorlar üzerinde Bayes kuralıdır ve $\gamma > 1$ için gürültü eklenmiş hiçbir yoğunluğun bükülemeyeceği kadar keskin biçimde eğrilen yoğunlukları izler.

<!--en:2294243a-->
## Alıştırmalar

<!--en:ca210c8e-->
1. [code] **Langevin ayrıklaştırma yanlılığı.** $p = \mathcal{N}(0, v)$ Gauss
   hedefi için :eqref:`eq_mdl-langevin` bağıntısındaki $h$ adımlı Langevin örnekleyicisi,
   $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$ doğrusal
   yinelemesidir.
    1. Yinelemenin bir durağan dağılıma sahip olduğu adım büyüklüklerini bulun,
       varyansını hesaplayın ve yanlılığı $h$ cinsinden birinci mertebeye kadar
       açın.
    1. `langevin` fonksiyonunu tanımlayan hücredeki karışımın her bir modunu
       $v = 0.25$ varyanslı ayrı bir Gauss dağılımı olarak ele alın ve
       $h \in \{0.01, 0.1, 0.25, 0.5\}$ değerlerinde durağan $\mathbb{E}[X^2]$
       değerini öngörün. Öngörülen her yanlılığı 10 000 zincirden elde edilen
       bir tahminin Monte Carlo standart hatasıyla karşılaştırın. Ardından
       `langevin` fonksiyonunu bu adım büyüklüklerinin her birinde `warm` içindeki
       `rng.normal(0.0, 3.0, 10000)` başlangıç noktalarından 2000 adım boyunca
       çalıştırın. Deney hangi adım büyüklüğünden itibaren yanlılığı ayırt eder?
    1. Metropolis düzeltmeli Langevin algoritması :cite:`Roberts.Tweedie.1996`,
       $p(\mathbf{x}') / p(\mathbf{x})$ yoğunluk oranına ihtiyaç duyan bir
       kabul-ret testiyle bu yanlılığı ortadan kaldırır. Yalnızca eğitilmiş bir
       $\mathbf{s}_{\boldsymbol{\theta}}$ skor ağına sahip olan bir örnekleyici
       bu testi neden doğrudan uygulayamaz?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`

<!--en:16a83b42-->
1. [code] **Tek bir moddan tavlama ile çıkış.** `langevin` fonksiyonunu
   tanımlayan hücrede,
   $0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$ karışımının tek
   bir modunda başlatılan zincirler orada kalır ve geniş başlangıç kütlenin
   neredeyse yarısını sağda bırakır. Tavlanmış Langevin dinamiği, azalan
   $\sigma = 2, 1, 0.5, 0.25, 0.1, 0$ gürültü düzeyleri dizisi boyunca
   örnekleyiciyi önce yumuşatılmış $p_\sigma$ yoğunlukları (burada bileşen
   varyansı $0.25 + \sigma^2$ olan karışım) üzerinde çalıştırır.
    1. Eşit ağırlıklarla, metinde bulunduğu üzere $\sigma \ge 1.94$ için
       $p_\sigma$ yoğunluğunun hiçbir vadisi yoktur. $0.8$ ve $0.2$ ağırlıklarıyla
       vadi daha erken kapanır. Vadisiz en küçük $\sigma$ değerini bulmak için
       ince bir ızgara üzerinde `ws=(0.8, 0.2)` ile `mixture_score` fonksiyonunun
       işaret değişimlerini sayın. Dizinin hangi düzeylerinde vadi yoktur?
    1. Dizinin her düzeyinde, $0.25 + \sigma^2$ bileşen varyansını `var` olarak
       geçirerek, $-2$ noktasında başlatılan 10 000 zincir ve $+2$ noktasında
       başlatılan 10 000 zincir için $300$ adım `langevin`
       çalıştırın. Bunu bir kez sabit $h = 0.01$ adımıyla ve bir kez de
       $\sigma = 0$ düzeyinde $0.01$ değerine eşit olan
       $h = 0.04\, (0.25 + \sigma^2)$ adımıyla yapın. Dört çalıştırmanın her
       birinin sonunda $X > 0$ koşulunu sağlayan zincirlerin oranını raporlayın.
       Hangi adım kuralı başlangıcı unutur? Bu kuralın oranı $0.2$ hedefine
       ulaşmadan ona yaklaşır. Her düzeyde $p_\sigma$ yoğunluğunun sıfırın
       sağındaki kütlesini hesaplayın ve oranların hangi düzeyde sabitlendiğini
       belirtin.
    1. :citet:`song2019generative` her düzeyin adım büyüklüğünü $\sigma^2$ ile
       ölçekler. Sabit adımın büyük gürültü düzeylerinde neden başarısız olduğunu
       açıklamak için
       Alıştırma :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`
       içindeki doğrusal yinelemenin daralma çarpanını kullanın.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-annealing`

<!--en:73e4404d-->
1. [code] **Bayes riski tabanı.** ● `w_ls` uyumunu hesaplayan hücre, hem uyumun
   hem de tam skorun aynı 16 384 gürültülü çift üzerinden alınan ortalama
   karesel hatasını ve dördülleme ile anakütle tabanını yazdırır.
    1. Metin, regresyonun Bayes riski olan :eqref:`eq_mdl-dsm-floor` tabanını
       $\mathbf{v} = \mathbf{0}$ koyarak lemmadan elde eder. Bunun aynı zamanda
       $\mathbb{E}\, \operatorname{tr} \textrm{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] / \sigma^4$
       ifadesine eşit olduğunu göstermek için :eqref:`eq_mdl-tweedie` Tweedie
       formülünü kullanın ve $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, v \mathbf{I})$
       için iki ifadenin uyuştuğunu doğrulayın. Düzgün bir yoğunluğa sahip veri
       için ve $n$ ayrık noktadan oluşan bir eğitim kümesi için $\sigma \to 0$
       iken taban nasıl davranır? Eğitim kümesinin en uygun gürültü gidericisi bu
       limitte ne döndürür?
    1. Yazdırılan tam skor ortalaması tabana eşit değildir. Standart hatasını iki
       kez hesaplayın: 16 384 çift başına karesel hatadan sanki bağımsızlarmış
       gibi ve her bir temiz noktanın dört gürültülü kopyası üzerinden alınan
       4096 ortalamadan. Bu ikisi neden farklıdır ve metnin yazdırdığı yirmi yeni
       çekiliş üzerindeki standart sapma olan `errs.std()` ile hangisi uyuşur?
       Yazdırılan değer anakütle tabanıyla tutarlı mıdır? Ardından aynı çiftler
       üzerinde değerlendirilen uyum ile tam skorun birbirinden neden bu standart
       hatadan çok daha az farklılaştığını açıklayın.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor`

<!--en:f6fde0c2-->
1. **Gürültü düzeyleri boyunca ağırlıklandırmalar.** ● $[0, 1]$ üzerinde
   $\beta_{\min} = 0.1$ ve $\beta_{\max} = 20$ olmak üzere doğrusal
   $\beta(t) = \beta_{\min} + t\, (\beta_{\max} - \beta_{\min})$ çizelgesine
   sahip VP-SDE'yi ele alın; öyle ki
   $\bar{\alpha}(t) = \exp\big(-\beta_{\min} t - \tfrac12 (\beta_{\max} - \beta_{\min}) t^2\big)$
   ve $\sigma_t^2 = 1 - \bar{\alpha}(t)$ olsun. $\mathbb{R}^d$ içindeki verinin
   düzgün bir yoğunluğa sahip olduğunu ve $t \to 0$ iken
   $\mathbb{E} \| \nabla \log p_t \|^2$ büyüklüğünün sınırlı kaldığını varsayın.
   $t$ düzeyindeki :eqref:`eq_mdl-ncsm-loss` gürültü-koşullu DSM kaybının Bayes
   riskini, yani $\sigma$ yerine $\sigma_t$ konulduğunda elde edilen
   :eqref:`eq_mdl-dsm-floor` tabanını $R(t)$ ile gösterin.
    1. $t \to 0$ iken $R(t) \approx d / (\beta_{\min} t)$ olduğunu gösterin.
    1. $w = 1$ için, $w = \sigma_t^2$ DDPM ağırlıklandırması için ve
       $w = g^2 = \beta(t)$ olabilirlik ağırlıklandırması için $t \to 0$ iken
       $w(t)\, R(t)$ çarpımının davranışını bulun. Hangi ağırlıklandırmalar için
       $\int_0^1 w(t)\, R(t)\, dt$ sonludur ve her bir ağırlıklandırma hangi
       gürültü düzeylerini öne çıkarır?
    1. Eğitim, $t$ değerini $[\varepsilon, 1]$ aralığından tekdüze olarak çeker.
       Olabilirlik ağırlıklandırması için bu çekiliş altında $w(t)\, R(t)$
       çarpımının ikinci momentinin $1/\varepsilon$ gibi büyüdüğünü gösterin.
       :citet:`Song.Durkan.Murray.ea.2021` (Bölüm 5.1) bunun yerine $t$ değerini
       $[\varepsilon, 1]$ üzerinde $\beta(t) / \sigma_t^2$ ile orantılı
       yoğunluktan çeker ve çekilen düzeydeki DSM terimini
       $c = \tfrac{1}{1 - \varepsilon} \int_\varepsilon^1 \beta(r) / \sigma_r^2\, dr$
       sabitiyle tanımlanan $c\, \sigma_t^2$ ile çarpar. Bu tahminin olabilirlik
       ağırlıklı kayıp için yansız olduğunu ve en uygun noktadaki
       $c\, \sigma_t^2\, R(t)$ değerinin $t \to 0$ iken sınırlı kaldığını
       gösterin.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-weightings`

<!--en:5a8efb9c-->
1. [code] **Gürültü düzeyine göre kılavuzlama.** ● `cfg_sample` fonksiyonunu
   tanımlayan hücrede $\gamma$ değerini $1$ düzeyinden $10$ düzeyine çıkarmak,
   kılavuzlanmış örneklerin ortalamasını yaklaşık $0.97$ değerinden $1.07$ ile
   $1.08$ arasına taşır.
    1. Metin, temiz düzeyde eğilmiş yoğunluğun sınıfın kendisi olduğunu ileri
       sürer. Bunu doğrulayın. Zincirin son düzeyi olan `cfg_sample` içindeki
       $t = 0$ adımında sağ modun sınıf sonsalı, $x$ değişkeninin bir lojistik
       fonksiyonudur. Bunu yazın ve $\gamma \in \{1, 3, 10\}$ için o düzeyde
       $p_t(x)\, p_t(y \mid x)^{\gamma}$ ile orantılı eğilmiş yoğunluğun
       ortalamasını dördülleme ile hesaplayın. Her bir ortalama $m$ değerinden
       ne kadar uzaktır ve yazdırılan ortalamalar ne kadar uzaktır?
    1. `cfg_sample` fonksiyonunu, $\gamma = 10$ değerini yalnızca $t \ge 500$
       adımlarında, yalnızca $200 \le t < 500$ adımlarında veya yalnızca
       $t < 200$ adımlarında, diğerlerinde ise $\gamma = 1$ kullanacak biçimde
       değiştirin. Kaymayı hangi gürültü düzeyi kuşağı üretir? Yanıtı, $m$ ve
       $v_0$ sırasıyla `m` ve `v0` değişkenleri,
       $v_t = \bar{\alpha}_t\, v_0 + 1 - \bar{\alpha}_t$ ise gürültülü bileşen
       varyansı olan `cfg_sample` içindeki `v` değişkeni olmak üzere, gürültü
       eklenmiş iki sınıfın $\sqrt{\bar{\alpha}_t}\, m / \sqrt{v_t}$ ayrıklığıyla
       ilişkilendirin.
    1. :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` görüntü modelleri üzerinde
       kılavuzlamanın yüksek gürültü düzeylerinde zararlı, düşük gürültü
       düzeylerinde büyük ölçüde gereksiz ve aradaki düzeylerde yararlı olduğunu
       bulur. Tek boyutlu örnek bu örüntünün hangi kısımlarını yeniden üretir ve
       hangilerini sergileyemez?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guidance-levels`

<!--en:ca7f414d-->
1. **Kılavuzlanmış yoğunluklar ve gürültülü marjinaller.** ● $\gamma > 1$ için
   :eqref:`eq_mdl-cfg` kılavuzlanmış alanı,
   $\tilde{p}_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})^{\gamma}$
   eğilmiş yoğunluğunun skorudur. Bir yoğunluk, $\mathbf{x}_0$ değişkeninin bir
   temiz dağılımı ve $\sigma_t^2 = 1 - \bar{\alpha}_t$ için
   $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$
   dağılım yasasıysa buna $t$ düzeyinde bir gürültülü marjinal adını verin.
    1. Bir $p_t$ gürültülü marjinalinin aşağıdaki bağıntıyı sağladığını göstermek
       için :eqref:`eq_mdl-noised-curvature` ifadesini
       $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0$ temiz değişkenine uygulayın:

       $$\nabla^2 \log p_t(\mathbf{x}) = -\frac{\mathbf{I}}{\sigma_t^2} + \frac{\bar{\alpha}_t}{\sigma_t^4} \textrm{Cov}\left[ \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x} \right].$$

       Temiz dağılım ne olursa olsun $-\nabla^2 \log p_t$ matrisinin hiçbir
       özdeğerinin $1 / \sigma_t^2$ sınırını aşmadığı sonucuna varın.
    1. `cfg_sample` içinde gürültü eklenmiş iki sınıf, $m$ ve $v_0$ sırasıyla
       `m` ve `v0` değişkenleri ve $v_t = \bar{\alpha}_t\, v_0 + \sigma_t^2$
       gürültülü bileşen varyansı olmak üzere
       $\mathcal{N}(\pm \sqrt{\bar{\alpha}_t}\, m, v_t)$ dağılımlarıdır. $y$
       etiketi sağdaki sınıfı adlandırır.
       $a_t = 2 \sqrt{\bar{\alpha}_t}\, m / v_t$ ve
       $\varsigma(u) = 1 / (1 + e^{-u})$ lojistik fonksiyon olmak üzere
       $-(\log \tilde{p}_t)''(x) = 1/v_t + (\gamma - 1)\, a_t^2\, \varsigma(a_t x)\, (1 - \varsigma(a_t x))$
       olduğunu gösterin.
    1. $\tilde{p}_t$ yoğunluğunun bir $x$ noktasında (a) şıkkındaki sınırı ihlal
       ettiği en küçük $\gamma$ değerini bulun. Bunu `alpha_bar` dizisinin
       $t = 0$, $100$ ve $500$ düzeylerinde hesaplayın ve $t \to N$ iken limitini
       bulun. Bu değerler, `cfg_sample` zincirinin $\gamma = 3$ düzeyinde
       izlediği yoğunluklar hakkında ne söyler?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guided-marginals`

<!--en:3eeb069e-->
1. **Skor hatası ve olabilirlik.** ●● $w = g^2$ olabilirlik ağırlıklandırmasıyla
   anakütle skor kaybı, :citet:`Song.Durkan.Murray.ea.2021` çalışmasındaki
   Teorem 1 uyarınca veriden modele olan Kullback-Leibler ıraksamasını üstten
   sınırlar. Makale bu sınırı yol ölçüleriyle ispatlar; bu problem ise bunu hem
   SDE (Önerme C.1) hem de olasılık akışı ODE'si (Teorem 3.1) için bu yolu
   izleyen :citet:`Lu.Zheng.Bao.ea.2022` çalışmasını takip ederek
   :numref:`sec_mdl-fokker-planck` içindeki Fokker-Planck denkleminden türetir.
   $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ ileri
   SDE'si $[0, T]$ üzerinde $p_t$ marjinallerine sahip olsun. $\bar t = T - t$
   ters zamanında tam tersinme ve model, $t = T - \bar t$ noktasında
   değerlendirilmek üzere şöyledir:

   $$\begin{aligned}d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \nabla \log p_t \right] d\bar t + g\, d\mathbf{B}_{\bar t}, \\ d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) \right] d\bar t + g\, d\mathbf{B}_{\bar t},\end{aligned}$$

   Birincisi $p_t$ marjinallerine sahiptir; $\bar t = 0$ anında bir $\pi$
   önselinden başlatılan ikincisi ise $q_t$ marjinallerine sahiptir. Tüm
   yoğunlukların düzgün ve pozitif olduğunu ve her kısmi integrasyon için
   yeterince hızlı azaldığını varsayın.
    1. $\bar t$ cinsinden her iki Fokker-Planck denklemini de
       $\partial_{\bar t} \rho = -\nabla \cdot (\rho\, \mathbf{u})$ biçiminde
       yazın ve $\mathbf{u}_p$ ile $\mathbf{u}_q$ hızlarını belirleyin.
    1. $\frac{d}{d\bar t} D_{\textrm{KL}}(p_t \,\|\, q_t) = \mathbb{E}_{p_t}\left[ (\mathbf{u}_p - \mathbf{u}_q)^\top \nabla \log (p_t / q_t) \right]$
       olduğunu gösterin.
    1. Sağ tarafı
       $\tfrac12 g^2\, \mathbb{E}_{p_t} \| \mathbf{s}_{\boldsymbol{\theta}} - \nabla \log p_t \|^2$
       ile üstten sınırlayın, $\bar t$ üzerinden entegre edin ve şu bağıntıyı
       elde edin:

       $$\begin{aligned}D_{\textrm{KL}}(p_0 \,\|\, q_0) &\le D_{\textrm{KL}}(p_T \,\|\, \pi) \\ &\quad + \frac12 \int_0^T g(t)^2\, \mathbb{E}_{p_t} \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \nabla \log p_t(\mathbf{x}) \right\|^2 dt.\end{aligned}$$

       $q_t$ üzerindeki hangi koşul altında türev sınırı sıkıdır?
    1. Skor yerine $\mathbf{s}_{\boldsymbol{\theta}}$ konulan olasılık akışı
       ODE'si için (a) ve (b) şıklarını tekrarlayın. (c) şıkkını mümkün kılan
       hangi terim eksiktir ve skor kaybı tek başına neden artık
       $D_{\textrm{KL}}(p_0 \,\|\, q_0)$ büyüklüğünü sınırlamaz?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`

<!--en:eef13283-->
1. [extended] **Öğrenilmiş gürültü tahmini.** ●● `fit_eps` fonksiyonunu
   tanımlayan hücre, gürültü tahminini 17 sabit öznitelikle ve $50$ düzeyin her
   birinde ayrı bir uyumla öğrenir. Bir difüzyon modelinde ise tüm düzeyler için
   tek bir ağ bulunur. Bunu `beta` ve `alpha_bar` DDPM çizelgesi altında aynı
   veri, yani dengesiz standartlaştırılmış karışımın `draw(size)` çekilişleri
   için kurun.
    1. Sekmenizdeki çerçevede, $(x_t, t/1000)$ girdili ve her biri $64$ tanh
       birimli iki gizli katmana sahip bir
       $\epsilon_{\boldsymbol{\theta}}(x_t, t)$ gürültü tahmin ağını, $t$ değeri
       1000 düzey üzerinden tekdüze seçilen basit kayıp üzerinde, $256$ yeni
       çekilişten oluşan yığınlarla $3\times10^{-3}$ öğrenme oranında Adam
       kullanarak 4000 adım boyunca eğitin. Birkaç $t$ düzeyinde $p_t$
       örnekleri üzerinde `eps_hat(xt, a, ws)` tam gürültü tahminine karşı kök
       ortalama karesel hatasını hesaplayın ve aynı işlemi metindeki uydurulmuş
       öznitelikler için uyduruldukları düzeylerde yapın. Her bir hata nerede en
       büyüktür?
    1. `z` gürültüsünden $K = 10$ ve $K = 50$ değerlerinde `ddim` ile ve
       :numref:`sec_mdl-ddpm-discretized-sde` içindeki atasal adımla, yani
       kılavuzlanmış skor yerine ağın skorunun kullanıldığı `cfg_sample`
       döngüsüyle örnekleme yapın. Her örnek kümesini hafif modun kütlesi, iki
       modun genişlikleri ve `ks` bakımından `x_exact`, `x_fit` ve `x_true` ile
       karşılaştırın. (a) şıkkındaki hataya en duyarlı örnekleyici hangisidir ve
       hata o örnekleyicinin hangi adımında devreye girer?
    1. $w = 1$ seçimine ve $w = \beta$ olabilirlik ağırlıklandırmasına karşılık
       gelen düzey başına ağırlıklarla, yani $t$ düzeyindeki gürültü kaybını
       $w(t) / (1 - \bar{\alpha}_t)$ ile çarparak yeniden eğitin ve (a) ile (b)
       şıklarını tekrarlayın.
       Alıştırma :exref:`ex_mdl-score-matching-diffusion-flow-weightings` her
       bir ağırlıklandırmanın hangi düzeylere hizmet ettiğini öngörür: hatalar bu
       öngörüyle uyuşuyor mu?

   Teslim edilecek çıktı, (a) şıkkındaki hatanın $t$ karşısındaki grafiğiyle
   birlikte her ağırlıklandırma ve örnekleyici için (b) şıkkındaki
   istatistikleri içeren bir tablodur.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-learned-noise`

<!--en:796c9793-->
[Tartışmalar](https://d2l.discourse.group/t/36840)

<!--en:4c36f03c-->
Gürültü Giderici Skor Eşleştirme ve Skor Tabanlı Difüzyon Modelleri<br>**Hyvärinen ve Vincent teoremleri · Tweedie formülü · Langevin karışması · DDPM ve DDIM · sınıflandırıcısız kılavuzlama**

<!--en:85a36436-->
::: {.slide title="Değerlendiremediğimiz Bir Skor Alanını Nasıl Öğrenebiliriz?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:41e3fbf0-->
Her iki üretici ters süreç, yani Anderson'ın ters zamanlı SDE'si ve olasılık akışı ODE'si, bilinmeyen tek bir büyüklüğe ihtiyaç duyar: gürültülendirilmiş veri dağılımının $\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$ skoru.

<!--en:d193abc5-->
- **Enerji tabanlı modellerde maksimum olabilirliğin tıkanma nedeni:** Esnek bir $p_{\boldsymbol{\theta}}(\mathbf{x}) = \frac{e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}}{Z_{\boldsymbol{\theta}}}$ yoğunluğunu parametrelendirmek, yüksek boyutlarda hesaplanması olanaksız olan $Z_{\boldsymbol{\theta}} = \int_{\mathbb{R}^d} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$ normalleştirme sabitini gerektirir.

<!--en:d70a001b-->
- **Skor normalleştiriciyi yok eder:** $\log p_{\boldsymbol{\theta}}(\mathbf{x})$ ifadesinin **$\mathbf{x}$ durumuna** göre türevini almak $\log Z_{\boldsymbol{\theta}}$ terimini düşürür:
  $$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_{\boldsymbol{\theta}}(\mathbf{x}) = -\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}(\mathbf{x})$$

<!--en:7bcc9184-->
- **Eğitim paradoksu:** $J_{\text{ESM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}\sim p}\big[\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla\log p(\mathbf{x})\|^2\big]$ **Açık Skor Eşleştirme (ESM)** amacını en küçüklemek istiyoruz; ancak elimizde yalnızca $n = 4{,}096$ adet $\mathbf{x}_i \sim p$ veri örneği var ve $\nabla\log p(\mathbf{x}_i)$ skorunu tek bir noktada bile hesaplayamıyoruz.

<!--en:704030a0-->
::: {.slide title="Örtük Skor Eşleştirme: Kısmi İntegrasyon"}

<!--en:fefa6f64-->
[Hyvärinen Özdeşliği (2005)]{.kicker}

<!--en:c7792de2-->
$J_{\text{ESM}}(\boldsymbol{\theta})$ içindeki kareyi açıp $-\int \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \cdot (\nabla\log p(\mathbf{x}))\,p(\mathbf{x})\,d\mathbf{x} = -\int \mathbf{s}_{\boldsymbol{\theta}} \cdot \nabla p\,d\mathbf{x}$ çapraz terimine kısmi integrasyon uygulamak, türevi bilinmeyen $p$ veri yoğunluğunun üzerinden alıp $\mathbf{s}_{\boldsymbol{\theta}}$ ağının üzerine taşır:

<!--en:9d533eba-->
- **Geometrik mekanizma:** $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) < 0$ terimini en küçüklemek gözlemlenen veri örneklerinde içe doğru bir **kuyu** ($\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ negatif) oluştururken $\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ karesel cezası kuyunun sonsuz dikleşmesini önler.

<!--en:6c9350e5-->
- **Hesaplama darboğazı:** $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}(\partial\mathbf{s}_{\boldsymbol{\theta}}/\partial\mathbf{x})$ diverjansını hesaplamak eğitim örneği başına $d$ geri geçiş (görüntü başına milyonlarca geçiş) gerektirir.

<!--en:8770c1e8-->
::: {.slide title="1B Gauss Üzerinde Örtük Skor Eşleştirmenin Doğrulanması"}

<!--en:a7f9a231-->
[Doğruluk Kontrolü]{.kicker}

<!--en:702bf32a-->
$x \sim \mathcal{N}(0, v)$ verisi ve doğrusal $s_w(x) = -x/w$ skor modeli için örtük amaç $J(w) = \mathbb{E}[\frac{1}{2}s_w^2 + s_w'] = \frac{v}{2w^2} - \frac{1}{w}$ olur; $-\frac{v}{w^3} + \frac{1}{w^2} = 0$ türevi yalnızca örneklerden $w = v$ varyansını geri kazanır:

<!--en:d5c3d4c9-->
::: {.slide title="Regresyon Lemması: En Küçük Kareler E[Y | X] Ortalamasını Bulur"}

<!--en:509d03bc-->
[Temel Özdeşlik]{.kicker}

<!--en:08c77b39-->
Koşullu beklentisi $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$ olan herhangi bir $(X, Y)$ çifti için kule kuralı çapraz terimi ortadan kaldırır:

<!--en:b989c76b-->
- **İzsiz sonuç:** $\mathbf{v}(X)$ fonksiyonunu örnek bazında gürültülü bir $Y$ hedefine regresyonla oturtmak, hesaplanması zor $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$ koşullu ortalamasına regresyon yapmakla **bire bir aynı gradyanlara ve en küçükleyiciye** sahiptir.

<!--en:1798ab3b-->
::: {.slide title="Gürültü Giderici Skor Eşleştirme ve Vincent Teoremi"}

<!--en:8efde7a9-->
[İzsiz Skor Öğrenme]{.kicker}

<!--en:757be9c9-->
Her temiz $\mathbf{x} \sim p$ örneğini $\sigma$ ölçekli Gauss gürültüsüyle sarsın: $\tilde{\mathbf{x}} = \mathbf{x} + \sigma\boldsymbol{\epsilon}$ ($\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$), böylece $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = \mathcal{N}(\tilde{\mathbf{x}}; \mathbf{x}, \sigma^2\mathbf{I})$ olur. Marjinal $\nabla\log p_\sigma(\tilde{\mathbf{x}})$ skoru bilinmese de **koşullu skor** her eğitim çifti için kapalı biçimde bilinir:

<!--en:48df4255-->
- **Vincent özdeşliği (marjinal skor = koşullu skorların sonsal ortalaması):** Bayes kuralı gereği,
  $$\mathbb{E}\!\left[\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) \,\middle|\, \tilde{\mathbf{x}}\right] = \int \frac{\nabla_{\tilde{\mathbf{x}}}p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}\frac{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})}{p_\sigma(\tilde{\mathbf{x}})}\,d\mathbf{x} = \frac{\nabla_{\tilde{\mathbf{x}}}\int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})\,d\mathbf{x}}{p_\sigma(\tilde{\mathbf{x}})} = \nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:cfabf417-->
- **Teorem (Vincent, 2011):** Regresyon Lemması gereği **Gürültü Giderici Skor Eşleştirme (DSM)** kaybı,
  $$J_{\text{DSM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}, \boldsymbol{\epsilon}}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x} + \sigma\boldsymbol{\epsilon}) + \frac{\boldsymbol{\epsilon}}{\sigma}\right\|^2\right] = \frac{1}{2}\mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] + C$$
  **hiçbir Jacobi izi hesaplamadan** sıradan en küçük karelerle $\nabla\log p_\sigma$ skorunu öğrenir.

<!--en:8dac1ee7-->
::: {.slide title="Tweedie Formülü ve Sıfır Olmayan DSM Kayıp Tabanı"}

<!--en:45f2af35-->
[En İyi Gürültü Giderme]{.kicker}

<!--en:667f5262-->
Vincent'ın $\nabla\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}\!\left[\frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2} \,\middle|\, \tilde{\mathbf{x}}\right]$ özdeşliğini yeniden düzenlemek, en küçük ortalama karesel hatalı temiz nokta tahmin edicisi $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}]$ için **Tweedie formülünü** verir:

<!--en:e817eb86-->
- **Tweedie formülü:**
  $$\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\,\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:29737b0b-->
- **Gürültü tahmini ($\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$):** $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})/\sigma$ parametrelendirmesi skor eşleştirmeyi eklenen $\boldsymbol{\epsilon}$ gürültüsünü tahmin etmekle özdeş kılar.

<!--en:868b1f4c-->
- **İndirgenemez DSM kayıp tabanı ($2J_{\text{DSM}}^\star$):** Regresyon Lemmasında $\mathbf{v} = \mathbf{0}$ koymak şu tabanı verir:
  $$\mathbb{E}\!\left[\left\|-\frac{\boldsymbol{\epsilon}}{\sigma} - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] = \frac{d}{\sigma^2} - \mathbb{E}_{p_\sigma}\|\nabla\log p_\sigma\|^2$$

<!--en:5b022c88-->
::: {.slide title="DSM Tabanının ve Eğrilik Sınırının Doğrulanması"}

<!--en:66fbf18e-->
[Gauss Kontrolü ve Eğrilik]{.kicker}

<!--en:d264d32b-->
$v = 1$ ve $\sigma = 0.5$ gürültülü $x \sim \mathcal{N}(0, v)$ Gauss verisi için gürültülendirilmiş marjinal $p_\sigma = \mathcal{N}(0, 1.25)$ olur, Tweedie'nin en iyi gürültü gidericisi $\frac{v}{v+\sigma^2}\tilde{x} = 0.8\,\tilde{x}$ büzülmesini uygular ve indirgenemez ortalama karesel hata tabanı $\frac{1}{\sigma^2} - \frac{1}{v+\sigma^2} = 4 - 0.8 = 3.2 > 0$ çıkar:

<!--en:b2e6ec1f-->
**Gürültülendirilmiş Her Yoğunluğun Eğrilik Sınırı:** Tweedie formülünün $\tilde{\mathbf{x}}$ değişkenine göre bir kez daha türevini almak şu bağıntıyı kanıtlar:
$$\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) = -\frac{\mathbf{I}}{\sigma^2} + \frac{1}{\sigma^4}\operatorname{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] \quad \Longrightarrow \quad -\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) \preceq \frac{1}{\sigma^2}\mathbf{I}$$
$\sigma$ ile bulanıklaştırılmış bir yoğunluğun hiçbir tepesi, onu bulanıklaştıran $\mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ Gauss çekirdeğinden daha keskin kıvrılamaz.

<!--en:952b36b0-->
::: {.slide title="Kıvrımlı İki Modlu Bir Skorun En Küçük Karelerle Uydurulması"}

<!--en:e18bfdaf-->
[1B Karışım Deneyi]{.kicker}

<!--en:52594469-->
$p = \frac{1}{2}\mathcal{N}(-2, 0.5^2) + \frac{1}{2}\mathcal{N}(2, 0.5^2)$ karışımından çekilip $\sigma = 0.5$ düzeyinde dörder kez gürültülendirilen $4{,}096$ örnek ($16{,}384$ çift) üzerinde `np.linalg.lstsq` ile $y = -\epsilon/\sigma$ hedefine 17 sabit taban fonksiyonu uydurmak $4\tanh(4\tilde{x}) - 2\tilde{x}$ tam skorunu geri kazanır:

<!--en:9eb9eec6-->
::: {.slide title="Kıvrımlı İki Modlu Bir Skorun En Küçük Karelerle Uydurulması (Devamı)"}

<!--en:e18bfdaf-2-->
[1B Karışım Deneyi]{.kicker}

<!--en:61a64320-->
$-\epsilon/\sigma$ hedefler bulutu dikey yönde $\approx 2.11$ varyansla (anakütle tabanı) saçılmasına karşın koşullu ortalaması tam skor eğrisidir ve en küçük kareler uyumu yalnızca $0.01$ düzeyinde bir fazla riske ulaşır.

<!--en:1cbd73c5-->
::: {.slide title="Eğitim Çiftlerinin Düşmediği Bölgelerde Dışdeğerleme Tehlikesi"}

<!--en:ea196aad-->
[Destek Dışı Varyans]{.kicker}

<!--en:45131209-->
En küçük kareler uyumunu 20 bağımsız veri ve gürültü çekilişinde tekrarlamak tek düzeyli skor eşleştirmenin temel bir sınırını açığa çıkarır:

<!--en:90684651-->
- **Destek içinde yüksek doğruluk ($x = 1$):** Gürültülü çiftlerin bol olduğu yerde 20 uyumun tamamı $+2.0$ gerçek skorunun $\pm 0.2$ komşuluğunda kalır.

<!--en:4aabbecc-->
- **Uzak kuyruklarda keyfi davranış ($x = 8$):** $|\tilde{x}| \approx 5$ ötesine hiçbir eğitim çifti düşmediğinden regresyon kaybı $x = 8$ noktasında sıfır denetim uygular: uydurulan skor onlarca birimlik aralıkta savrulur ve hatta işaret değiştirerek veriden *dışarıya* doğru bakar.

<!--en:0eb40958-->
::: {.slide title="Tek Skorla Örnekleme: Langevin Dinamiği"}

<!--en:3d8de7e6-->
[Skor Üzerinden MCMC]{.kicker}

<!--en:b9dd1749-->
Tek bir gürültü düzeyinde bir $\nabla\log p(\mathbf{x})$ skor alanı verildiğinde **Langevin dinamiği**, tek bir moda çökmeyi önlemek için birim Brown gürültüsü eklerken log-yoğunluğu tırmanır:

<!--en:343e4161-->
- **Önerme ($p$ durağan dağılımdır):** Fokker-Planck denkleminde $\mathbf{b} = \frac{1}{2}\nabla\log p$ sürüklenmesi, $g = 1$ birim difüzyonu ve $q_t = p$ yerine konulduğunda şu sonuç elde edilir:
  $$\partial_t q_t = -\nabla \cdot \left(\frac{1}{2}p\,\nabla\log p\right) + \frac{1}{2}\Delta p = -\frac{1}{2}\nabla\cdot(\nabla p) + \frac{1}{2}\Delta p = 0$$

<!--en:9989a89b-->
- **Adım büyüklüğü varyans yanlılığı:** $p = \mathcal{N}(0, v)$ üzerinde ayrık $x_{k+1} = (1 - \frac{h}{2v})x_k + \sqrt{h}\xi_k$ yinelemesi $V = \frac{v}{1 - h/(4v)} \approx v + \frac{h}{4}$ durağan varyansına sahiptir ve gerçek varyansı $O(h)$ kadar fazla tahmin eder.

<!--en:77ddc27c-->
::: {.slide title="Tek Düzeyli Langevin Çok Modlu Veride Neden Başarısız Olur?"}

<!--en:7ea3c2a9-->
[Mod Karışması Darboğazı]{.kicker}

<!--en:60f90a36-->
Dengesiz $p = 0.8\,\mathcal{N}(-2, 0.5^2) + 0.2\,\mathcal{N}(2, 0.5^2)$ karışımının **tam skorunu** kullanarak $10{,}000$ Langevin zincirini $2{,}000$ adım ($h = 0.01$) çalıştırdığımızda ne olur?

<!--en:095426d4-->
- **Üstel vadi tuzağı:** Geri çağırıcı çekime karşı $x = 0$ çevresindeki düşük yoğunluklu vadiyi aşmak üstel olarak nadir bir gürültü itmeleri dizisi gerektirir (ağır moddan çıkış oranı $0.5\%$, hafif moddan çıkış oranı $2$–$2.5\%$; karışma gevşemesi $\sim 67{,}000$ adım sürer).

<!--en:8f6c5281-->
- **Yanlış mod oranları ($0.20$ karşısında $0.48$):** Simetrik $\mathcal{N}(0, 3^2)$ dağılımından başlayan zincirler yalnızca en yakın moda kayıp orada hapsolur ve $80/20$ veri ağırlıkları yerine ilklemenin $50/50$ oranlarını korur.

<!--en:5f9ddf53-->
::: {.slide title="Çok Ölçekli Gürültü Üç Başarısızlığı Birden Nasıl Çözer?"}

<!--en:2cbc2217-->
[Gürültü Koşullu Skor Eşleştirme]{.kicker}

<!--en:7248639d-->
Sürekli bir $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$ Gauss gürültülendirme düzeyleri ailesi boyunca zamana koşullu tek bir $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ skor ağı eğitmek, tek düzeyli skor eşleştirmenin her üç kusurunu da giderir:

<!--en:5b61374d-->
1. **Yüksek gürültüde boş bölge kalmaz:** Büyük $\sigma_t$ değerlerinde gürültülendirilmiş yoğunluk örnekleyicinin başladığı tüm uzayı doldurur.

<!--en:77f5f2bb-->
2. **Vadi engeli ortadan kalkar ($\sigma \ge 1.94$):** Bileşen varyansı $0.25 + \sigma^2 \ge \mu^2 = 4$ olduğunda iki modlu vadi tek modlu bir çan eğrisine dönüşür.

<!--en:65af7374-->
3. **Doğru mod oranları:** Ters örnekleme sırasında gürültü azalırken ara $\sigma_t$ düzeylerindeki skor ayrım çizgisi parçacıkları $(0.8, 0.2)$ karışım ağırlıklarıyla tam orantılı biçimde paylaştırır.

<!--en:295c4ca9-->
::: {.slide title="Gürültü Koşullu DSM Kaybı ve Düzey Ağırlıklandırmaları"}

<!--en:c73ccb7c-->
[Tüm Düzeylerde Eğitim]{.kicker}

<!--en:d6533f4c-->
$w(t) > 0$ ağırlık çizelgesiyle $t \sim \mathcal{U}[\varepsilon, T]$ gürültü düzeyleri üzerinden DSM kaybının ortalamasını almak:

<!--en:9c6ed8c2-->
- **Üç ağırlık çizelgesi:** Ağırlıksız $w(t) = 1$ seçimi $d/\sigma_t^2$ gibi patlar; **DDPM basit** $w(t) = \sigma_t^2$ ağırlığı tabanı tüm düzeylerde $d = O(1)$ düzeyine eşitler ($\tfrac12\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}\|^2$); **olabilirlik** ağırlığı $w(t) = g(t)^2$ ise ters SDE KL ıraksamasını üstten sınırlar.

<!--en:5795d9e0-->
::: {.slide title="DDPM, Ayrık Zamanda Varyansı Koruyan SDE'dir"}

<!--en:94d4e0b3-->
[Ayrık ve Sürekli Bağlantısı]{.kicker}

<!--en:f1fb2243-->
**Gürültü Giderici Difüzyon Olasılıksal Modeli (DDPM)**, $\beta_1, \ldots, \beta_N \in [10^{-4}, 0.02]$ çizelgesiyle $N = 1000$ adımlı bir Markov zinciri çalıştırır:

<!--en:00a0dbb3-->
- **Tam VP-SDE geçişi:** Her DDPM adımı, $\int \beta(s)\,ds = -\log(1 - \beta_t) \approx \beta_t$ koşulunu sağlayan bir aralık üzerinde $d\mathbf{X} = -\frac{1}{2}\beta(s)\mathbf{X}\,ds + \sqrt{\beta(s)}\,d\mathbf{W}$ VP-SDE'sinin *tam* geçişidir.

<!--en:deeeb2d8-->
- **Tek çekilişte istenen düzeye sıçrama:** Eğitim 1000 adımlı zinciri hiçbir zaman adım adım koşturmaz: gürültü-sinyal oranı $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ değeri $0.01$ ile $157$ arasında büyürken $\mathbf{x}_t$ durumunu $\mathbf{x}_0$ noktasından $O(1)$ zamanda doğrudan örnekler.

<!--en:423f39bb-->
::: {.slide title="DDPM Basit Kaybı ve Atasal Ters SDE Örnekleyicisi"}

<!--en:14d08712-->
[Gürültü Tahmini ve Örnekleme]{.kicker}

<!--en:015aed61-->
Skor modelini bir gürültü tahmin ağı üzerinden $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$ ($\sigma_t = \sqrt{1 - \bar{\alpha}_t}$) biçiminde parametrelendirmek DDPM eğitimi ve örneklemesini skor tabanlı SDE'lerle birleştirir:

<!--en:49ce4262-->
- **DDPM "gürültüyü tahmin et" kaybı:** $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$ ağırlıklı gürültü koşullu DSM kaybında $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma_t$ koymak $1/\sigma_t^2$ çarpanını sadeleştirir:
  $$\frac{1}{2}\sigma_t^2\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t}\right\|^2 = \frac{1}{2}\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right\|^2$$

<!--en:4b3d0aff-->
- **Ters Euler-Maruyama olarak atasal örnekleme:** $t = N$ düzeyinden $1$ düzeyine
  $$\mathbf{x}_{t-1} = \frac{\mathbf{x}_t + \beta_t\,\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{1 - \beta_t}} + \sqrt{\beta_t}\,\boldsymbol{\xi}_t \approx \mathbf{x}_t + \left(\frac{1}{2}\beta_t\mathbf{x}_t + \beta_t\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right) + \sqrt{\beta_t}\,\boldsymbol{\xi}_t$$
  ile inmek, $\beta_t$ cinsinden birinci mertebeye kadar Anderson'ın ters VP-SDE'sinin Euler-Maruyama ayrıklaştırmasıdır (üretilen örnek başına $1{,}000$ ağ değerlendirmesi).

<!--en:59523ac5-->
::: {.slide title="DDIM: İleri Euler Olarak Hızlı Deterministik Örnekleme"}

<!--en:cf502968-->
[PF-ODE Üzerinden Düzey Atlama]{.kicker}

<!--en:1466e929-->
**DDIM**, $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}_{\boldsymbol{\theta}})/\sqrt{\bar{\alpha}_t}$ tahminini oluşturur ve doğrudan daha erken bir $t' < t$ düzeyine atlar. Yeniden ölçeklenmiş $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ ve $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ koordinatlarında:

<!--en:9e12dd92-->
- **Tam ileri Euler adımı:** DDIM, $\frac{d\bar{\mathbf{x}}}{d\bar{\sigma}} = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ VP olasılık akışı ODE'si üzerinde 1. mertebeden ileri Euler yöntemidir ve 20–50 deterministik adım aralığına olanak tanır.

<!--en:822e4d54-->
::: {.slide title="DDIM Adım Aralığı Hatası: Noktasal Kütleler ve Gauss Büzülmesi"}

<!--en:802972f9-->
[DDIM Kesme Hatasının Analizi]{.kicker}

<!--en:6f61b8af-->
DDIM $\bar{\sigma}$ saatinde birinci mertebeden bir Euler çözücüsü olduğundan adım aralığı hatası, $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ beklentisinin olasılık akışı yörüngesi boyunca ne kadar kıvrıldığına bağlıdır:

<!--en:ae187f07-->
- **Tekil noktasal kütlede tamlık:** $p_0 = \delta_{\mathbf{x}_0}$ olduğunda $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar{\sigma}$ tam ışın boyunca sabittir; bu yüzden **istenilen uzunluktaki tek bir DDIM adım aralığı tamdır**.

<!--en:3f9af5c2-->
- **$\mathcal{N}(\mathbf{0}, \mathbf{I})$ verisinde büzülme:** Tam akış birim gönderimdir; ancak $\hat{\boldsymbol{\epsilon}} = \sqrt{1-\bar{\alpha}_t}\mathbf{x}_t$ tahminini bir adım aralığı boyunca sabit tutmak her örneği şu çarpanla küçültür:
  $$\sqrt{\bar{\alpha}_t\bar{\alpha}_{t'}} + \sqrt{(1-\bar{\alpha}_t)(1-\bar{\alpha}_{t'})} = \cos(\phi_t - \phi_{t'}) < 1$$
  burada $\bar{\alpha}_t = \cos^2\phi_t$ tanımlıdır (10 adım aralığında $0.832\times$, 50 adım aralığında $0.964\times$).

<!--en:6af1bc06-->
::: {.slide title="DDIM Adım Aralığı Büzülmesinin ve Yakınsamasının Ölçülmesi"}

<!--en:60ed9f76-->
[10, 50 ve 999 Adım Aralığı]{.kicker}

<!--en:18501b5f-->
$\mathcal{N}(0, 1)$ verisi ve standartlaştırılmış iki modlu karışım üzerinde tam $\hat{\epsilon} = -\sqrt{1-\bar{\alpha}_t}\nabla\log p_t$ gürültü tahminiyle eşit aralıklı 10, 50 ve 999 (düzey başına bir adım) DDIM adım aralığının karşılaştırılması:

<!--en:0a53831d-->
- **Birinci mertebeden Euler yakınsaması:** $10$ adım aralığından $50$ adım aralığına çıkmak ($5\times$ daha ince adım) Gauss büzülme hatasını $4.7\times$ azaltır ($1 - 0.832 = 0.168 \to 1 - 0.964 = 0.036$) ve karışım uç nokta farkını yaklaşık $0.08$ düzeyinden yaklaşık $0.015$ düzeyine indirir.

<!--en:a6df0def-->
::: {.slide title="En Küçük Kareler Skorları Üzerinde DDIM Mod Ağırlıklarını Geri Kazanır"}

<!--en:89b09f02-->
[Uçtan Uca Çok Düzeyli Öğrenme]{.kicker}

<!--en:f2e9fb3a-->
Dengesiz $0.8 / 0.2$ karışımı üzerinde 50 adım aralıklı DDIM örnekleyicisinin uğradığı $50$ gürültü düzeyinin her birinde 17 öznitelikli doğrusal modelimizin sırt en küçük kareleriyle uydurulması:

<!--en:d7086db5-->
**Çok Düzeyli Regresyon Mod Ağırlıklandırmasını Çözer:** *Tam* skorlu tek düzeyli Langevin örneklerin $48\%$ kadarını hafif modda bırakırken *en küçük karelerle uydurulmuş* skorlar üzerindeki 50 adım aralıklı DDIM gerçek $20\%$ hafif mod kütlesini yüzde bir ya da iki farkla geri kazanır ve tam skorlu DDIM yörüngesiyle yüzde birkaç birimlik KS uzaklığı içinde eşleşir.

<!--en:0f3c9b85-->
::: {.slide title="Bayes Kuralı Üzerinden Sınıflandırıcı Kılavuzlaması ve Sınıflandırıcısız Kılavuzlama"}

<!--en:a4a59926-->
[Koşullu Kılavuzlama]{.kicker}

<!--en:79cc1b91-->
Bayes kuralı gereği $\nabla\log p_t(y \mid \mathbf{x}) = \mathbf{s}_y - \mathbf{s}_\varnothing$ olur. **Sınıflandırıcısız Kılavuzlama (CFG)** bu sınıf farkını $\gamma \ge 1$ kılavuzlama ölçeğiyle büyütür:

<!--en:9aea8e3c-->
- **Bozulan eğrilik sınırı ($\gamma > 1$):** $\gamma$ büyüdüğünde $-\nabla^2\log\tilde{p}_t$ gerçek herhangi bir gürültülendirilmiş yoğunluğun evrensel $1/\sigma_t^2$ sınırını aşarak uç modu keskinleştirir ve dışarıya kaydırır.

<!--en:3d9a63eb-->
::: {.slide title="Yüksek Kılavuzlama Ölçekleri Altında Mod Kaymasının Ölçülmesi"}

<!--en:dd02b6e1-->
[Kılavuzlama Deneyi]{.kicker}

<!--en:29f62c69-->
$\gamma \in \{1, 3, 10\}$ kılavuzlama ölçekleri boyunca sağ moda ($y = \mathcal{N}(+0.970, 0.243^2)$) doğru 1000 adımlı atasal ters zincirin çalıştırılması:

<!--en:dc29e42e-->
$\gamma = 1$ değerinde (tam Bayes kuralı) zincir $0.970$ tam sınıf ortalamasını ve $0.243$ standart sapmasını geri kazanır. $\gamma = 3$ ve $\gamma = 10$ değerlerinde ise doğrusal dışdeğerleme örnekleri karşıdaki sol moddan *uzağa* iterek nihai ortalamayı dışarıya, $1.03$ ve $1.08$ değerlerine kaydırır.

<!--en:54fd97ba-->
::: {.slide title="Kavram Kontrolü: Skor Eşleştirme, DDIM ve Kılavuzlama"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:00903f92-->
Skor eşleştirme ve difüzyon örnekleyicileri konusundaki anlayışınızı sınayın:

<!--en:8dfdd261-->
1. **Sıfır olmayan DSM kaybı:** $d = 100$ boyutlu veri üzerinde $\sigma = 0.1$ gürültü düzeyinde yüksek kapasiteli bir skor ağı eğitiyorsunuz ve $2J_{\text{DSM}}$ DSM kaybı $9{,}800$ yakınlarında düzleşiyor. Bu büyük kayıp eksik öğrenmeye mi işaret eder?

<!--en:c5957d32-->
2. **Tweedie gürültü gidericisi:** $\sigma = 0.5$ gürültü ölçeğinde öğrenilen skorun $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = (+4, -2)$ değerini aldığı gürültülü bir $\tilde{\mathbf{x}}$ gözlemi verildiğinde en küçük ortalama karesel hatalı $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ tahmini nedir?

<!--en:3a916364-->
3. **CFG doğrusal birleşimi:** $\gamma = 7.5$ ölçekli Sınıflandırıcısız Kılavuzlamada koşullu $\mathbf{s}_y$ skoru ile koşulsuz $\mathbf{s}_\varnothing$ skoruna hangi ağırlıklar verilir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:1b79ae84-->
1. **Hayır.** Regresyon Lemması gereği indirgenemez Bayes riski tabanı $\frac{d}{\sigma^2} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = \frac{100}{0.01} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = 10{,}000 - \mathbb{E}\|\nabla\log p_\sigma\|^2$ değeridir. $9{,}800$ düzeyinde bir kayıp küresel olarak en iyi uyum olabilir.

<!--en:e7974a6b-->
2. Tweedie formülüyle $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2 \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + 0.25\,(4, -2) = \tilde{\mathbf{x}} + (1, -0.5)$ bulunur.

<!--en:dee76533-->
3. $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y = -6.5\,\mathbf{s}_\varnothing + 7.5\,\mathbf{s}_y$ ($\mathbf{s}_\varnothing$ skorundan uzağa, $\mathbf{s}_y$ ötesine yapılan doğrusal bir dışdeğerleme).

<!--en:0e956392-->
::: {.slide title="Özet: Skor Eşleştirme ve Difüzyon Örnekleyicileri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:ac413e33-->
| Yöntem / Teorem | Matematiksel Formül | Rolü ve Pratik Özellikleri |

<!--en:274f0faa-->
| **Hyvärinen özdeşliği (ISM)** | $\mathbb{E}_p\big[\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2 + \nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}\big] + C$ | Bilinmeyen $\nabla\log p$ terimini kaldırır ancak $\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ için $O(d)$ geri geçiş harcar |

<!--en:a38de083-->
| **Vincent teoremi (DSM)** | $\frac{1}{2}\mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}}\big\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \boldsymbol{\epsilon}/\sigma_t\big\|^2$ | $-\boldsymbol{\epsilon}/\sigma_t$ üzerine izsiz regresyon; en iyi taban $\frac{d}{\sigma_t^2} - \mathbb{E}\|\nabla\log p_t\|^2$ değeridir |

<!--en:8979db5a-->
| **Tweedie formülü** | $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\nabla\log p_\sigma(\tilde{\mathbf{x}})$ | Herhangi bir skor ya da gürültü tahmin edicisini en iyi temiz nokta gürültü gidericisine çevirir |

<!--en:f5b8f8ac-->
| **DDPM ileri süreç ve kayıp** | $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$, $w(t) = \sigma_t^2$ | Tam ayrık VP-SDE geçişleri; $\sigma_t^2$ ağırlığı $1/\sigma_t^2$ tabanını sadeleştirir |

<!--en:47d4fb7d-->
| **DDIM deterministik adımı** | $\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar{\sigma}_{t'} - \bar{\sigma}_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ | $(\bar{\sigma}, \bar{\mathbf{x}})$ koordinatlarında VP olasılık akışı ODE'si üzerinde ileri Euler |

<!--en:31944f5b-->
| **Sınıflandırıcısız kılavuzlama** | $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y$ | Bayes kuralıyla sınıf yönünü güçlendirir; $\gamma > 1$ seçimi $1/\sigma_t^2$ eğrilik sınırını bozar |
