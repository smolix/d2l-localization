<!--en:83fb8e63-->
# Ortam ve Dağılım Kayması

<!--en:54e53241-->
:numref:`chap_classification_generalization` içindeki her güvence sessiz bir varsayıma dayanıyordu: devreye alma verilerinin eğitim ve test kümelerimizle birebir aynı dağılımdan çekildiği varsayımı. Gerçek dünyada bu varsayım sürekli bozulur. Tarayıcılar ve kameralar yenilenir, mevsimsel grip dalgaları hastalık yaygınlığını bir gecede değiştirir, bölgesel argo evrilir ve daha da kötüsü bir modeli devreye almak *başlı başına* toplumun davranışını değiştirmesine neden olabilir. Bir bankanın geçmiş kayıtlarda Oxford ayakkabı giyen kredi başvuru sahiplerinin spor ayakkabı giyenlere göre borçlarını daha sık geri ödediğini keşfettiğini ve Oxford giyenleri onaylayıp spor ayakkabı giyenleri reddeden bir sınıflandırıcıyı devreye aldığını varsayın; haftalar içinde her başvuru sahibi Oxford ayakkabıyla çıkagelirken altta yatan temerrüt oranı yerinden bile kıpırdamaz. Bu durum *Goodhart yasasının* ders kitabı niteliğinde bir örneğidir (istatistiksel bir bağıntı karar hedefi haline geldiğinde geçerli bir bağıntı olmaktan çıkar).

<!--en:ef31390f-->
Bu bölümde bir *kaynak dağılım* $p_S(\mathbf{x}, y)$ (etiketli eğitim verimizin bulunduğu ortam) ile bir *hedef dağılım* $p_T(\mathbf{x}, y)$ (yalnızca etiketsiz devreye alma girdileri $\mathbf{x}$ gözlemlediğimiz ortam) arasındaki dağılım kaymasını nasıl saptayacağımızı ve düzelteceğimizi inceliyoruz. Edilgen kaymanın üç temel türünü bileşik dağılımın hangi çarpanının değişmez kaldığına göre düzenliyor, *önem ağırlıklı ortak değişken kayması düzeltmesi* ile *karışıklık matrisi etiket kayması düzeltmesini* türetip gerçekleştiriyor ve kavram kayması ile geri besleme döngüleriyle kapatıyoruz.

<!--en:97a1eb6d-->
## Dağılım Kayması Türleri

<!--en:5723e1f6-->
$p_S(\mathbf{x}, y)$ ile $p_T(\mathbf{x}, y)$ arasında bağ kuran *herhangi bir* yapısal varsayım olmaksızın etiketsiz bir hedef alana uyum sağlamak matematiksel olarak olanaksızdır: $p_T(\mathbf{x}) = p_S(\mathbf{x})$ özdeş kalırken kedi ve köpek etiketleri bir gecede gizlice yer değiştirirse ($p_T(y = \textrm{cat} \mid \mathbf{x}) = p_S(y = \textrm{dog} \mid \mathbf{x})$), yalnızca etiketsiz hedef görüntülere bakan hiçbir algoritma bu yer değiştirmeyi asla saptayamaz.

<!--en:0a5eae36-->
Her bileşik dağılım iki biçimde çarpanlarına ayrılır:

<!--en:de79d1b2-->
Marjinal dağılım kayarken koşullu çarpanlardan birini değişmez tutmak, dağılım kaymasının üç klasik rejimini tanımlar (:numref:`fig_mdl-clf-shift-types`):

<!--en:47945c8c-->
| Kayma rejimi | Değişen | Sabit kalan | Doğal nedensel kurulum |

<!--en:969d4dfb-->
| **Ortak değişken kayması** | $p(\mathbf{x})$ | $p(y \mid \mathbf{x})$ | $\mathbf{x}$ öznitelikleri $y$ etiketine neden olur |

<!--en:a0c7d4b4-->
| **Etiket kayması** | $p(y)$ | $p(\mathbf{x} \mid y)$ | $y$ etiketi $\mathbf{x}$ özniteliklerine neden olur |

<!--en:beed80f0-->
| **Kavram kayması** | $p(y \mid \mathbf{x})$ | çoğunlukla $p(\mathbf{x})$ | etiket tanımı zaman veya mekân boyunca kayar |

<!--en:a10b7c61-->
![Tek boyutlu $x$ girdisi ve iki sınıf için üç dağılım kayması rejimi (üst: kaynak $p_S$; alt: hedef $p_T$; noktalı çizgi: en uygun karar sınırı). Ortak değişken kayması $p(y \mid x)$ olasılığını ve gerçek sınırı sabit bırakırken $p(x)$ dağılımını taşır; etiket kayması $p(x \mid y)$ dağılımını sabit tutarken $p(y)$ sınıf önsel olasılıklarını değiştirir (Bayes sınırını daha nadir sınıfa doğru kaydırarak); kavram kayması ise doğrudan $p(y \mid x)$ kuralını değiştirir.](../img/mdl-clf-shift-types.svg)

<!--en:02b268f9-->
### Ortak Değişken Kayması, Etiket Kayması ve Kavram Kayması

<!--en:14b9ab62-->
1. **Ortak değişken kayması ($p(y \mid \mathbf{x})$ değişmez):** $\mathbf{x}$ değişkeninin $y$ etiketine neden olduğu her durumda doğaldır. Gerçek fotoğraflar (:numref:`fig_cat-dog-train`) üzerinde bir kedi-köpek sınıflandırıcısı eğittiğimizi ve bunu çizgi filmler (:numref:`fig_cat-dog-test`) üzerinde devreye aldığımızı varsayalım. Çizgi film kedisi hâlâ kedidir ($p(y \mid \mathbf{x})$ değişmez kalır), ancak marjinal girdi dağılımı $p(\mathbf{x})$ piksel uzayının yeni bir bölgesine kayar. Gerçek Bayes sınırı hareket etmemiş olsa bile kaynak fotoğraflara uydurulan yanlış belirtilmiş veya kapasitesi sınırlı bir model doğruluğunu $p_S(\mathbf{x})$ yoğunluğunun yüksek olduğu yerde toplayacak ve $p_T(\mathbf{x})$ dağılımının yaşadığı bölgede ağır biçimde başarısız olabilecektir.

<!--en:883103e9-->
2. **Etiket kayması ($p(\mathbf{x} \mid y)$ değişmez):** $y$ etiketinin $\mathbf{x}$ özniteliklerine neden olduğu her durumda doğaldır: örneğin hastalıklar belirtilere neden olur; bu yüzden bir grip salgını sırasında gribin yaygınlığı $p(y)$ hızla yükselirken bir grip hastasının belirti dağılımı $p(\mathbf{x} \mid y)$ değişmeden kalır. Bayes teoremi uyarınca $p(y \mid \mathbf{x}) \propto p(\mathbf{x} \mid y)\,p(y)$ olduğundan sınıf önsel olasılıklarındaki bir kayma en uygun karar sınırını da kaydırır. Etiket kaymasını düzeltmek, $\mathbf{x}$ üzerinde yüksek boyutlu bir yoğunluk oranı yerine yalnızca $q$ adet sınıf önsel oranını tahmin etmeyi gerektirir.

<!--en:d27cd01c-->
3. **Kavram kayması ($p(y \mid \mathbf{x})$ değişir):** ABD ilçeleri genelinde gazlı içeceklere verilen bölgesel adlarda (:numref:`fig_popvssoda`), evrilen tanı ölçütlerinde veya mevsimsel alışveriş niyetinde olduğu gibi etiketin anlamının kendisi coğrafya ya da zaman boyunca değişir.

<!--en:9dd3d137-->
![Kedi ve köpek sınıflandırması için kaynak eğitim görüntüleri: fotoğraflar (görseller: Lafeez Hossain / 500px / Getty Images; ilkermetinkursova / iStock / Getty Images Plus; GlobalP / iStock / Getty Images Plus; Musthafa Aboobakuru / 500px / Getty Images).](../img/cat-dog-train.png)

<!--en:8426f49e-->
![Kedi ve köpek sınıflandırması için hedef devreye alma görüntüleri: çizgi filmler (görseller: SIBAS_minich / iStock / Getty Images Plus; Ghrzuzudu / iStock / Getty Images Plus; id-work / DigitalVision Vectors / Getty Images; Yime / iStock / Getty Images Plus).](../img/cat-dog-test.png)

<!--en:77daf79b-->
![Coğrafi kavram kayması: ABD ilçeleri genelinde şekerli gazlı içecek için en yaygın sözcük ("pop", "soda" veya "coke") (CC-BY: Alan McConchie, PopVsSoda.com).](../img/popvssoda.png)

<!--en:8bbdf031-->
## Ortak Değişken Kayması Düzeltmesi

<!--en:2dbf84a4-->
### Önem Ağırlıkları

<!--en:7dbd49dc-->
Devreye alma aşamasında *hedef riski* $R_T[f] = \mathbb{E}_{(\mathbf{x}, y) \sim p_T}[l(f(\mathbf{x}), y)]$ değerini en aza indirmek isteriz. Ortak değişken kayması altında ($p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$), kaynak destek hedefi kapsadığı sürece ($p_T(\mathbf{x}) > 0$ olan her yerde $p_S(\mathbf{x}) > 0$), $p_S(\mathbf{x})$ ile çarpıp bölmek hedef riski *kaynak* dağılım üzerinde bir beklenti olarak yeniden yazar :cite:`Shimodaira.2000`:

<!--en:7e4604f3-->
burada $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$, $\mathbf{x}$ girdisinin *önem ağırlığıdır*. :eqref:`eq_covariate-shift-identity` bağıntısını $n$ etiketli kaynak örneğimiz üzerinde yaklaşıklamak *ağırlıklı ampirik risk minimizasyonunu* verir:

<!--en:6c77d41e-->
*Destek örtüşmesinin* ($p_T(\mathbf{x}) > 0$ olan her yerde $p_S(\mathbf{x}) > 0$) neden vazgeçilmez olduğuna dikkat edin: bir sağlık girişimi hastalıklı kan örneklerini yaşlı hastalardan, sağlıklı kontrol örneklerini ise yalnızca 20 yaşındaki üniversite öğrencilerinden toplarsa, hiçbir yeniden ağırlıklandırma $p_S(\mathbf{x}) = 0$ olan bölgede sağlıklı yaşlı kontroller üretemez. Destek örtüştüğünde bile aşırı sağ kuyruk oranları (:numref:`fig_mdl-clf-density-ratio`) bir avuç noktanın toplama baskın çıkmasına yol açarak *etkin örneklem boyutu* $n_{\textrm{eff}} = (\sum_i \beta_i)^2 / \sum_i \beta_i^2$ değerini çökertebilir; ağırlıkları bir $\min(\beta_i, c)$ üst sınırında kırpmak çok daha büyük bir $n_{\textrm{eff}}$ karşılığında küçük bir yanlılığı kabul eder.

<!--en:9794efd0-->
![Kaynak yoğunluğu $p_S = \mathcal{N}(0, 1)$, kaymış hedef yoğunluğu $p_T = \mathcal{N}(2, 1)$ (üst) ve kırpma eşiği $c = 5$ ile logaritmik ölçekte ortaya çıkan önem ağırlığı $\beta(x_1) = p_T(x_1)/p_S(x_1) = e^{2x_1 - 2}$ (alt).](../img/mdl-clf-density-ratio.svg)

<!--en:6d35b765-->
### Alan Sınıflandırıcısıyla Ağırlıkların Tahmini

<!--en:35625807-->
Yüksek boyutlu $p_S$ ve $p_T$ yoğunluklarını ayrı ayrı tahmin etmeden $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ oranını nasıl tahmin edebiliriz? $n$ adet kaynak girdisini ($z = 0$ alan etiketi atanmış) $m$ adet etiketsiz hedef girdisiyle ($z = 1$ alan etiketi atanmış) birleştirin ve logiti $h(\mathbf{x})$ olan ikili lojistik regresyon *alan sınıflandırıcısı* $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$ modelini eğitin. Bayes teoremi uyarınca,

<!--en:c38897ee-->
Sabit $n/m$ çarpanını (en küçükleyenini değiştirmeden amacı ölçekleyen terimi) attığımızda her kaynak örneğini doğrudan $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ (veya $\min(\exp(h(\mathbf{x}^{(i)})), c)$) ile ağırlıklandırırız.

<!--en:d96af1fd-->
Alan sınıflandırıcısının ikinci bir kullanımı daha vardır: düzeltilecek bir kayma olup olmadığını bize söyler. $p_T(\mathbf{x}) = p_S(\mathbf{x})$ ise hiçbir şey kaynak girdilerini hedef girdilerinden ayıramaz ve üzerinde eğitilmediği birleştirilmiş girdilerde alan sınıflandırıcısı şans düzeyinde kalır ($n = m$ olduğunda $1/2$). Dolayısıyla şans düzeyinin açıkça üzerindeki bir doğruluk, girdilerin kaydığının kanıtıdır. Bu denetim *sınıflandırıcı iki örneklem testi* olarak bilinir :cite:`Lopez-Paz.Oquab.2017`. Etiket kaymasının çok daha ucuz bir denetimi vardır: devreye alınan sınıflandırıcıyı etiketsiz hedef girdileri üzerinde çalıştırın ve her sınıfı ne sıklıkta tahmin ettiğini kaynak doğrulama verisindeki aynı sıklıklarla karşılaştırın. Bir kaymanın düzeltilebilmesi için önce fark edilmesi gerektiğinden, devreye alınmış bir sistem bu iki sayıyı da izlemelidir.

<!--en:d6423074-->
### İki Boyutlu Bir Örnek

<!--en:75ff9b02-->
Şimdi $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$, $p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$ ve gerçek etiketin $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$ olduğu iki boyutlu bir problemde alan sınıflandırıcısıyla yeniden ağırlıklandırmanın doğrusal bir sınıflandırıcıyı nasıl kurtardığını izleyelim. Gerçek parabolik sınır yukarı doğru kıvrıldığı için $(0, 0)$ yakınındaki en iyi doğrusal sınır neredeyse yataydır ve $(2, 0)$ yakınında feci biçimde başarısız olur. $n = 1{,}000$ kaynak ve $1{,}000$ hedef noktası üretiyor, $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ değerini tahmin etmek üzere lojistik alan sınıflandırıcısı $h(\mathbf{x})$ modelini uyduruyor ve ağırlıksız, önem ağırlıklı ile kırpılmış ($c = 5$) lojistik regresyonu karşılaştırıyoruz:

<!--en:acd3485d-->
Tek öğrenme yapıtaşımız gradyan inişiyle eğitilen ağırlıklı lojistik regresyondur. :numref:`subsec_softmax_and_derivatives` uyarınca logite göre çapraz entropi gradyanı $\sigma(\mathbf{w}^\top \mathbf{x} + b) - y$ artığıdır; dolayısıyla $i$ örneğini $\beta_i$ ile ağırlıklandırmak yalnızca onun artığını $\beta_i$ ile çarpar.

<!--en:0bc3bb7a-->
İlk olarak `fit_logreg` aracılığıyla `(w_h, b_h)` alan sınıflandırıcımızı eğitmek üzere `X_src` (alan etiketi $z = 0$) ve `X_tgt` ($z = 1$) kümelerini birleştiriyor, öğrenilen $h(\mathbf{x})$ logitini analitik Gauss log-oranı $2x_1 - 2$ ile karşılaştırıyor ve ortaya çıkan kaynak önem ağırlıkları `beta` ile bunların etkin örneklem boyutu `ess` değerini inceliyoruz. Son satırlar taze kaynak ve hedef girdileri çekerek alan sınıflandırıcısının bunları ne sıklıkla ayırt ettiğini ölçer:

<!--en:48c2ce96-->
Taze girdiler üzerinde alan sınıflandırıcısı kaynağı hedeften şans düzeyi olan $0.50$ karşısında yaklaşık $0.84$ doğrulukla ayırır; yani bu kaymayı saptamak kolaydır. Burada hiçbir sınıflandırıcı daha iyisini yapamaz: iki Gauss dağılımı yalnızca $x_1$ ortalamasında farklılaşır, en iyi kural $x_1 > 1$ koşuludur ve bu kural, $\Phi$ standart normal dağılım fonksiyonu olmak üzere $\Phi(1) \approx 0.84$ olasılıkla haklıdır.

<!--en:5a179b8b-->
Ardından etiketli kaynak verisi `(X_src, y_src)` üzerinde üç ağırlıklandırma şeması altında
(`'unweighted'`, ham önem ağırlıkları
`'weighted'` ve $5$ değerinde kırpılmış ağırlıklar
`'clipped'`)
`fit_logreg` eğitiyor ve her sınıflandırıcının `X_tgt` ile `X_src` üzerindeki doğruluğunu değerlendiriyoruz:

<!--en:4fdaaa71-->
Yeniden ağırlıklandırmanın neden bu kadar çarpıcı ölçüde yardımcı olduğunu görselleştirmek için hedef ve kaynak nokta bulutlarını (her kaynak işaretçisinin alanını `beta` ile ölçeklendirerek), gerçek parabolik eğri $x_2 = \frac{1}{2}x_1^2 - 1$ ve
`'unweighted'` ile
`'weighted'` doğrusal karar sınırlarıyla birlikte çiziyoruz:

<!--en:4f073357-->
Sonuca bakın: kaymış hedef bulutu üzerinde ağırlıksız eğitim yalnızca $\sim 50\%$–$60\%$ puan alır ($\sim 70\%$ olan her zaman çoğunluk sınıfını tahmin etme kuralından bile kötü), buna karşılık önem yeniden ağırlıklandırması doğrusal karar sınırını parabolün sağ kolu boyunca eğerek *sıfır* hedef etiketiyle hedef doğruluğunu $\sim 95\%$ düzeyine çıkarır.

<!--en:e87f632d-->
Ortak değişken kayması altında her zaman yeniden ağırlıklandırma yapmamız gerektiği sonucuna varmak yanlış olur. Yeniden ağırlıklandırma burada bir doğru bir parabolü izleyemediği için işe yaradı: model yanlış belirtilmiştir ve nerede doğru olacağını seçmek zorundadır. Kaynağın veri içerdiği her yerde $p(y \mid \mathbf{x})$ dağılımına uyacak kadar esnek bir model ise hiçbir şey kazanmaz; çünkü ağırlıklı ve ağırlıksız amaç bu durumda aynı en küçükleyeni paylaşır :cite:`Shimodaira.2000`. Derin ağlar bu rejime yakındır. Düşük bir eğitim kaybına kadar eğitildiklerinde önem ağırlıklarının etkisi silikleşir :cite:`Byrd.Lipton.2019` ve gerçek dünya kaymalarından oluşan WILDS derleminde dağılım kayması için tasarlanan yöntemler yalın ampirik risk minimizasyonunu nadiren geçer :cite:`Koh.Sagawa.Marklund.ea.2021`. Uygulamada ortak değişken kayması çoğunlukla daha geniş veri üzerinde eğitim yapılarak ve az sayıda etiketli hedef örnek üzerinde ince ayar uygulanarak ele alınır.

<!--en:7021f174-->
## Etiket Kayması Düzeltmesi

<!--en:019d54c4-->
Etiket kayması altında ($p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$ iken sınıf oranları $p_T(y) \neq p_S(y)$ kayar), birebir aynı önem ağırlıklandırma özdeşliği $y$ sınıfındaki her kaynak örneğini sınıf önsel oranı $\beta(y) = p_T(y) / p_S(y)$ ile ağırlıklandırır. $p_S(y)$ eğitim etiketlerinden bilindiği için tek güçlük hedef sınıf oranları $\mathbf{p}_T \in \mathbb{R}^q$ vektörünü *etiketsiz* hedef verisinden tahmin etmektir.

<!--en:b0619740-->
### Karışıklık Matrisi Aracılığıyla Hedef Oranların Tahmini

<!--en:4b05189b-->
$\mathbf{C} \in \mathbb{R}^{q \times q}$, etiketli kaynak doğrulama verisi üzerinde tahmin edilen $C_{ij} = P_S(\hat{c} = i \mid y = j)$ elemanlarıyla kaynak sınıflandırıcımızın :numref:`sec_softmax_scratch` içindeki sütun normalleştirilmiş karışıklık matrisi olsun. $\hat{c}$ yalnızca $\mathbf{x}$ girdisinin bir fonksiyonu olduğundan ve etiket kayması altında $p(\mathbf{x} \mid y)$ değişmez kaldığından, hedef alanda da $P_T(\hat{c} = i \mid y = j) = C_{ij}$ eşitliği geçerlidir. Toplam olasılık yasası uyarınca etiketsiz hedef girdileri üzerindeki tahmin edilen sınıf sıklıkları vektörü $\boldsymbol{\mu} \in \mathbb{R}^q$ şu bağıntıyı sağlar :cite:`Saerens.Latinne.Decaestecker.2002,Lipton.Wang.Smola.2018`:

<!--en:46921c63-->
$\mathbf{C}$ tersinir olduğu sürece (sınıflandırıcı her sınıfın yarısından fazlasını doğru bildiğinde, yani $C_{jj} > 1/2$ olduğunda garanti edilir; bkz. Alıştırma :exref:`ex_environment-and-distribution-shift-label-shift-system`), $q \times q$ boyutlu doğrusal sistem $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ denklemini çözmek tek bir hedef etiketi olmaksızın bilinmeyen hedef sınıf oranlarını geri kazanır. Üstelik kaynak sınıflandırıcının olasılıkları kaynak sonsal dağılımı $p_S(y \mid \mathbf{x})$ değerini yaklaşıklıyorsa (:numref:`sec_classification` içindeki en olası sınıf kalibrasyonundan daha güçlü bir koşul), Bayes kuralı her sınıfın logitine log-önsel kayması $\log(\hat{p}_T(y) / p_S(y))$ terimini ekleyerek yeniden eğitime gerek kalmadan tahminleri anında hedef alana uyarlar.

<!--en:26d47f84-->
Karışıklık matrisi ters çevirmesini ve Bayes logit ayarlamasını Fashion-MNIST üzerinde sınayalım. İlk olarak dengeli eğitim bölmesi üzerinde `d2l.SoftmaxRegression` eğitiyor ve doğrulama logitleri `O`, etiketleri `y` ile tahmin edilen sınıflar `pred = O.argmax(axis=1)` çıktısını topluyoruz:

<!--en:6604117c-->
Ardından $10{,}000$ doğrulama örneğini rastgele olarak $5{,}000$ görüntülük bir kaynak doğrulama kümesi `src` (sütun normalleştirilmiş $10 \times 10$ boyutlu `C` karışıklık matrisini tahmin etmek için kullanılır) ve tüm giysilerin $50\%$ kadarının gömlek olduğu ($400$ gömlek ve diğer her sınıftan $45$ örnek) çarpık bir hedef kümesi `tgt` çektiğimiz `pool` hedef havuzuna bölüyor, sonrasında etiketsiz hedef tahmin sıklıkları `mu` üzerinden `p_hat = np.linalg.solve(C, mu)` sistemini çözüyoruz:

<!--en:3840b3cf-->
Son olarak `O[tgt]` hedef logitlerine log-önsel kayması `log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)` ekleyerek sınıflandırıcının tahminlerini tahmin edilen hedef dağılıma uyarlıyor ve ayarlama öncesindeki ile sonrasındaki hedef doğruluğunu karşılaştırıyoruz:

<!--en:189e12b9-->
Ham sınıflandırıcı hedef görüntülerin yalnızca $\sim 20\%$–$40\%$ kadarında "gömlek" tahmini yapsa bile (geri kalanını benzer üst giysilere dağıtarak), $\mathbf{C}^{-1}\boldsymbol{\mu}$ bu karışıklığı çözerek gerçek $0.50$ değerine yakın bir gömlek oranını geri kazanır (çoğunlukla birkaç yüzde birlik farkla, kimi zaman onda bire yakın sapmayla) ve logitlere $\log(\hat{\mathbf{p}}_T / 0.1)$ eklemek sıfır hedef etiketi ve sıfır gradyan adımıyla hedef doğruluğunu yaklaşık 5 ile 15 yüzde puanı yükseltir.

<!--en:2bef31d8-->
## Kavram Kayması ve Geri Besleme

<!--en:d7ef2ea8-->
*Kavram kayması* doğrudan $p(y \mid \mathbf{x})$ dağılımını değiştirdiğinde geçmiş etiketler güncelliğini yitirir ve eski verinin hiçbir önem yeniden ağırlıklandırması yeni etiketleme kuralını öğretemez; taze etiketlenmiş az ama düzenli bir örnek akışı üzerinde sürekli izleme ve belirli aralıklarla ince ayar veya yeniden eğitim vazgeçilmezdir.

<!--en:a75b302b-->
Bir modelin tahminleri *gelecekteki eğitim verisini yeniden biçimlendiren eylemleri* tetiklediğinde (*icracı tahmin* ve *geri besleme döngüleri*) çok daha fazla özen gerekir. Öngörücü polislikte (:numref:`fig_mdl-clf-feedback-loop`) yüksek suç tahmin edilen mahallelere fazladan devriye göndermek orada daha fazla olayın kayda geçmesine yol açar; bu yanlı gözaltı kayıtlarını bir sonraki eğitim turuna geri beslemek öngörüyü kontrolden çıkan bir döngü içinde pekiştirir. Bu tür döngüleri kırmak veya denetlemek, edilgen gözetimli öğrenmeden *pekiştirmeli öğrenmeye* (:numref:`chap_reinforcement_learning`) geçerek rastgeleleştirilmiş keşif ya da bağımsız veri toplama gerektirir.

<!--en:d7b0ea77-->
![Öngörücü polislikte kontrolden çıkan bir geri besleme döngüsü: model tahminleri devriye dağılımını yönlendirir, devriye varlığı olayların nerede gözlemleneceğini belirler ve kaydedilen olaylar bir sonraki eğitim veri kümesi haline gelir.](../img/mdl-clf-feedback-loop.svg)

<!--en:30ac03ff-->
## Özet

<!--en:40d9f9d1-->
Etiketsiz bir devreye alma ortamına uyum sağlamak; ortak değişken kayması ($p(\mathbf{x})$ kayarken $p(y \mid \mathbf{x})$ sabit), etiket kayması ($p(y)$ kayarken $p(\mathbf{x} \mid y)$ sabit) veya kavram kayması ($p(y \mid \mathbf{x})$ kayar) olarak çarpanlarına ayrılan kaynak $p_S(\mathbf{x}, y)$ ile hedef $p_T(\mathbf{x}, y)$ arasında yapısal bir değişmezlik olmaksızın olanaksızdır. Örtüşen destekli ortak değişken kayması altında kaynak kayıplarını, kaynağı etiketsiz hedef girdilerinden ayıran lojistik bir alan sınıflandırıcısıyla tahmin edilen $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x}) \propto \exp(h(\mathbf{x}))$ ile ağırlıklandırmak yanlış belirtilmiş modelleri hedef riskle hizalar. Etiket kayması altında kaynak karışıklık matrisinin $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ yoluyla tersini almak etiketsiz hedef tahminlerinden hedef sınıf oranlarını geri kazanır ve $\log(\hat{\mathbf{p}}_T/\mathbf{p}_S)$ ekleyerek kalibre edilmiş logitleri doğrudan uyarlar. Kavram kayması veya karar odaklı geri besleme döngüleri ortamın kendisini değiştirdiğinde edilgen yeniden ağırlıklandırma yeterli değildir: devreye alınmış sistemlerin taze hedef etiketlere ve bağımsız keşfe ihtiyacı vardır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:efe39533-->
1. **Eksik destek.** Hedef altında $\pi > 0$ olasılığa sahip bir $\mathcal{A}$ girdi bölgesinde $p_S(\mathbf{x}) = 0$ olduğunu ve diğer her yerde $p_S(\mathbf{x}) > 0$ sağlandığını varsayın. $\mathcal{A}$ dışında $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x})$ tanımlayın.
    1. Ağırlıklı kaynak riski $\mathbb{E}_{(\mathbf{x}, y) \sim p_S}[\beta(\mathbf{x})\, l(f(\mathbf{x}), y)]$ değerinin, $\mathcal{A}$ katkısı çıkarılmış hedef riske eşit olduğunu gösterin. Eksik terimi $\pi$ çarpı bir koşullu beklenti olarak yazın.
    1. Kaynak örnekler üzerindeki hiçbir ağırlık seçiminin eksik terimi neden geri kazanamayacağını açıklayın. $\mathcal{A}$ dışında uzlaşan ve ağırlıklı kaynak riskleri aynı olup hedef riskleri farklı olan iki model kurun.

<!--en:56d1269d-->
1. [code] **Yeniden ağırlıklandırma başarısız olduğunda.** :numref:`subsec_covariate-shift-correction` içindeki kod (`fit_logreg`, `X_src`, `X_tgt`, `label`) hedef ortalamayı $(2, 0)$ noktasına yerleştirir. $n = 1000$ ve etiketleme kuralını sabit tutarak $s \in \{0, 0.5, 1, 2, 3, 4, 6\}$ için hedef ortalamayı $(s, 0)$ boyunca tarayın.
    1. Her $s$ için ayrılmış birleştirilmiş veri üzerinde $h$ alan sınıflandırıcısının doğruluğunu raporlayın ve $s$ ile artışını kaymanın ne kadar saptanabilir olduğu açısından yorumlayın.
    1. Her $s$ için ağırlıksız, ağırlıklı ve kırpılmış ($c = 5$) modellerin hedef doğruluğu ile her zaman en yaygın hedef sınıfı tahmin etmenin doğruluğunu kaydedin. Büyük $s$ değerlerinde tek başına hedef doğruluğunun yeniden ağırlıklandırmanın işe yarayıp yaramadığını neden gösteremediğini açıklayın.
   :exlabel:`ex_environment-and-distribution-shift-when-reweighting-fails`

<!--en:0c928452-->
1. **Etiket kayması sistemi.** $\mathbf{C}$, :eqref:`eq_label-shift-system` içindeki sütun normalleştirilmiş karışıklık matrisi olsun.
    1. Her $j$ sınıfı için $C_{jj} > \frac{1}{2}$ olduğunda $\mathbf{C}$ matrisinin tersinir olduğunu gösterin. İpucu: bir $\mathbf{v} \neq \mathbf{0}$ için $\mathbf{v}^\top \mathbf{C} = \mathbf{0}$ olduğunu varsayın, $|v_j|$ büyüklüğünün en yüksek olduğu $j$ sütununa bakın ve sütun toplamının 1 olmasını kullanın.
    1. $\mathbf{C}$ matrisinin tekil olduğu bir sınıflandırıcı örneği verin ve bu durumda $\boldsymbol{\mu}$ vektörünün $\mathbf{p}_T$ hakkında yine de neyi ortaya koyabileceğini betimleyin.
    1. İki sınıf için pozitif tahminlerin oranı $\mu_1$ değerindeki bir $\delta$ hatasının, tahmin edilen pozitif oranını $\delta/(C_{11} - C_{10})$ kadar değiştirdiğini gösterin. $m$ hedef girdisinden tahmin edilen bir oranın standart hatası $\sqrt{\mu_1 (1 - \mu_1)/m}$ bağıntısını kullanarak, tarama örneğinin tahmin edilen hasta oranında 0.01 standart hata elde etmek için kaç hedef girdisine ihtiyaç duyduğunu bulun. Aynı anakütle üzerinde $C_{11} = 0.6$ ve $C_{10} = 0.4$ değerlerine sahip daha zayıf bir test için işlemi tekrarlayın.
   :exlabel:`ex_environment-and-distribution-shift-label-shift-system`

<!--en:1b4b48e6-->
1. [code] **Öğrenilen ve gerçek ağırlıklar.** ● Hedef ortalamaları $(s, 0)$ üzerinde Alıştırma :exref:`ex_environment-and-distribution-shift-when-reweighting-fails` taramasını yeniden kullanın.
    1. Gerçek log-oran $\log(p_T(\mathbf{x})/p_S(\mathbf{x}))$ ifadesini $s$ cinsinden bir fonksiyon olarak türetin ve her $s$ değerinde öğrenilen $h$ ile karşılaştırın. Büyük $s$ değerlerinde $h$ gerçek log-orandan çok uzaktayken alan sınıflandırıcısının nasıl yüksek doğruluğa ulaşabildiğini açıklayın.
    1. Kaynak altında gerçek ağırlıkların $\mathbb{E}[\beta(\mathbf{x})] = 1$ ve $\mathbb{E}[\beta(\mathbf{x})^2] = e^{s^2}$ eşitliklerini sağladığını, dolayısıyla büyük $n$ için etkin örneklem boyutlarının yaklaşık $n e^{-s^2}$ olduğunu gösterin. Bunu $n = 1000$ ve $s = 1, 2, 3$ için hesaplayın.
    1. Her $s$ için gerçek kaynak örneklemi üzerinde gerçek ağırlıkların ve öğrenilen ağırlıkların etkin örneklem boyutunu hesaplayın. $s = 2$ değerinde örneklem değerinin neden çoğunlukla $1000\, e^{-4} \approx 18$ düzeyinden çok daha büyük çıktığını ve bunun yeniden ağırlıklandırılmış bir uyumun güvenilirliğini yalnızca örneklemden yargılamak açısından ne anlama geldiğini açıklayın. $c = 5$ düzeyinde kırpma bu eksikliği onarır mı?
   :exlabel:`ex_environment-and-distribution-shift-learned-true-weights`

<!--en:1ddf9dad-->
1. **Etiketsiz veriden kayma varsayımları.** ● İkili bir kaynak alanda $p_S(y = 1) = p_S(y = 0) = \frac{1}{2}$ olup skaler girdi $x \mid y = 1 \sim \mathcal{N}(1, 1)$ ve $x \mid y = 0 \sim \mathcal{N}(-1, 1)$ dağılımlarını sağlıyor. Dolayısıyla $p_S(y = 1 \mid x) = 1/(1 + \exp(-2x))$ olur. Etiketsiz hedef girdileri şu karışımı izliyor:

   $$p_T(x) = 0.8\, \mathcal{N}(x; 1, 1) + 0.2\, \mathcal{N}(x; -1, 1).$$

    1. Etiket kayması varsayın. $p_T(y = 1)$ değerini ve Bayes anlamında en uygun hedef sınıflandırıcısının $x$ üzerindeki eşiğini verin.
    1. Bunun yerine aynı $p_T(x)$ ile ortak değişken kayması varsayın. $p_T(y = 1)$ değerini sayısal olarak hesaplayın ve Bayes anlamında en uygun eşiği verin.
    1. Etiketsiz hedef örnekleminin hiçbir istatistiğinin bu bölümdeki iki düzeltmeden hangisinin geçerli olduğuna neden karar veremeyeceğini açıklamak için sonuçlarınızı kullanın.

<!--en:df536fb8-->
[Tartışmalar](https://d2l.discourse.group/t/105)

<!--en:2b5f0b30-->
Ortam ve Dağılım Kayması: Ortak Değişken, Etiket ve Kavram Kayması<br>**ortak çarpanlara ayırma · ortak değişken kayması · yoğunluk oranı önem ağırlıklandırması · alan sınıflandırıcısı · etiket kayması ters çevirmesi · geri besleme döngüleri**

<!--en:2dfa0987-->
::: {.slide title="Yüksek Test Doğruluğu Devreye Almada Çöktüğünde"}

<!--en:94f4a38d-->
[Devreye Alma Açığı]{.kicker}

<!--en:a0f00715-->
§{chap_classification_generalization} içindeki her istatistiksel güvence, devreye alma verilerinin eğitim ve test bölmelerimizle birebir aynı $p_S(\mathbf{x}, y)$ dağılımından geldiğini varsayıyordu. Uygulamada ise devreye alma dağılımları $p_T(\mathbf{x}, y)$ sürekli kayar:

<!--en:a0c9122d-->
- **Edilgen ve etkin kaymalar:** Kameralar ve hastane tarayıcıları yenilenir (fotoğraflar $\to$ çizgi filmler), mevsimsel salgınlar hastalık yaygınlığını bir gecede değiştirir ve devreye alınan karar kuralları stratejik insan uyumunu tetikler (*Goodhart yasası*: Oxford ayakkabılara kredi onaylamak, başvuru sahiplerinin temerrüt riskini düşürmeden ayakkabı değiştirmesine yol açar).

<!--en:cb8fed40-->
::: {.slide title="Etiketsiz Uyum Neden Değişmezlik Varsayımları Gerektirir?"}

<!--en:09e25449-->
[Varsayımsız Aktarımın Olanaksızlığı]{.kicker}

<!--en:d69db0cf-->
Devreye alma sırasında etiketli **kaynak** örnekleri $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim p_S(\mathbf{x}, y)$ ve **etiketsiz hedef** girdileri $\{\tilde{\mathbf{x}}^{(j)}\}_{j=1}^m \sim p_T(\mathbf{x})$ gözlemleriz:

<!--en:7899ced6-->
- **Çekişmeli etiket çevirme karşıt örneği:** $p_T(\mathbf{x}) = p_S(\mathbf{x})$ eşitliği korunurken koşullu etiketlerin bir gecede gizlice yer değiştirdiğini varsayın ($p_T(y = \text{cat} \mid \mathbf{x}) = p_S(y = \text{dog} \mid \mathbf{x})$).

<!--en:3d84c082-->
- **Etiketsiz girdilerden ayırt edilemezlik:** $p_T(\mathbf{x}) = p_S(\mathbf{x})$ olduğundan etiketsiz hedef girdileri üzerindeki hiçbir test bu yer değiştirmeyi asla saptayamaz ($100\%$ kaynak doğruluğu $\to 0\%$ hedef doğruluğu).

<!--en:e43a2351-->
::: {.slide title="İki Çarpanlara Ayırma Üç Kayma Rejimini Tanımlar"}

<!--en:7405723d-->
[Dağılım Kaymasının Sınıflandırması]{.kicker}

<!--en:6a97d696-->
Her ortak $p(\mathbf{x}, y)$ dağılımı iki nedensel yönde çarpanlarına ayrılır:

<!--en:a3d5fbba-->
- **Ortak değişken kayması ($\mathbf{x} \to y$):** $p(y \mid \mathbf{x})$ değişmez kalırken $p(\mathbf{x})$ kayar (örneğin fotoğraflar $\to$ çizgi filmler).

<!--en:9bb1fb78-->
- **Etiket kayması ($y \to \mathbf{x}$):** $p(\mathbf{x} \mid y)$ değişmez kalırken $p(y)$ kayar (örneğin kışın grip artışı).

<!--en:9cd2161c-->
- **Kavram kayması:** Koşullu $p(y \mid \mathbf{x})$ kuralının kendisi coğrafya veya zaman boyunca kayar ("soda" ve "pop").

<!--en:bc394a6a-->
::: {.slide title="Üç Kayma Rejiminin Geometrik Karşılaştırması"}

<!--en:08a4baa3-->
[1B Girdi Yoğunlukları ve En Uygun Bayes Sınırları]{.kicker}

<!--en:909db329-->
Kaynak (üst) ve hedef ortak $p(x, y)$ yoğunlukları; noktalı çizgi Bayes anlamında en uygun sınırdır:

<!--en:96f65616-->
- **Ortak değişken kayması (sol):** $p(y \mid x)$ ve Bayes sınırı sabit kalırken $p(x)$ sağa kayar; buna karşın $p_S(x)$ yoğunluğunun yüksek olduğu yerde uydurulan yanlış belirtilmiş bir model $p_T(x)$ bölgesinde başarısız olabilir.

<!--en:c3af0068-->
- **Etiket kayması (orta panel) ve kavram kayması (sağ):** $p(y)$ değişimi $p(y \mid x) \propto p(x \mid y)p(y)$ uyarınca sınırı daha nadir sınıfa doğru taşır; kavram kayması ise doğrudan $p(y \mid x)$ kuralını değiştirir.

<!--en:b12f28a4-->
::: {.slide title="Ayrıntılı Olarak Ortak Değişken ve Etiket Kayması"}

<!--en:4f8a2437-->
[Yanlış Belirtilmiş Modeller Neden Yeniden Ağırlıklandırma İster?]{.kicker}

<!--en:28d2d95a-->
- **Ortak değişken kayması ($p(y \mid \mathbf{x})$ sabit):** $\mathcal{F}$ gerçek $p(y \mid \mathbf{x})$ kuralını içerseydi sonsuz kaynak verisi üzerinde uydurma yapmak her yerde en uygun olurdu. Sınırlı bir model (eğrisel sınır için bir doğru) ise $p_S(\mathbf{x})$ değerinin küçük olduğu yerde doğruluktan ödün verir.

<!--en:62049350-->
- **Etiket kayması ($p(\mathbf{x} \mid y)$ sabit):** Uyum sağlamak $\mathbb{R}^d$ üzerinde bir yoğunluk oranına değil yalnızca **$q$ adet sınıf oranına** $p_T(y)$ ihtiyaç duyar.

<!--en:ff172ae8-->
::: {.slide title="Kavram Kayması: Etiketleme Kuralı Değiştiğinde"}

<!--en:cb46dc40-->
[Coğrafi ve Zamansal Kayma]{.kicker}

<!--en:2a51ddf3-->
- **Kayan etiket anlambilimi:** Kavram kaymasında koşullu dağılım $p(y \mid \mathbf{x})$ doğrudan değişir; özdeş ürün öznitelikleri veya içecek betimlemeleri Ortabatı'da `"pop"`, Kuzeydoğu'da `"soda"` ve Güney'de `"coke"` etiketine eşlenir.

<!--en:6453997c-->
- **Etiketsiz girdiler kavram kaymasını neden düzeltemez:** $p(\mathbf{x})$ değişmeden $p(y \mid \mathbf{x})$ kaydığında geçmiş etiketler güncelliğini yitirir; uyum sağlamak düzenli bir taze hedef etiket akışı toplamayı ve sürekli ince ayar yapmayı veya yeniden eğitmeyi gerektirir.

<!--en:8a275c23-->
::: {.slide title="Ortak Değişken Kayması Altında Önem Ağırlıklandırması"}

<!--en:a81010f9-->
[Kaynak Eğitimini Hedef Riskle Hizalama]{.kicker}

<!--en:ef9f61c4-->
Destek örtüşmesiyle ($p_T(\mathbf{x}) > 0$ olan her yerde $p_S(\mathbf{x}) > 0$) birlikte ortak değişken kayması altında ($p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$), hedef risk $p_S$ üzerinde ağırlıklı bir beklenti olarak yeniden yazılır (Shimodaira, 2000):

<!--en:c25c175a-->
- **Ağırlıklı ERM:** $n$ etiketli kaynak örneği üzerinde $\frac{1}{n}\sum_{i=1}^n \beta_i\,l(f(\mathbf{x}^{(i)}), y^{(i)})$ toplamını en aza indirin.

<!--en:792928be-->
::: {.slide title="Destek Örtüşmesi, Sağ Kuyruk Patlaması ve Ağırlık Kırpma"}

<!--en:f868944a-->
[Varyans ve Etkin Örneklem Boyutu]{.kicker}

<!--en:8cbc7d28-->
Önem ağırlıklandırması iki temel istatistiksel tehlikeyle karşı karşıyadır:

<!--en:6fff7f6c-->
- **Eksik destek ($p_T(\mathbf{x}) > 0$ iken $p_S(\mathbf{x}) = 0$):** Kaynak kontroller yalnızca 20 yaşındakileri içerirken hedef hastalar 70 yaşındaysa $\beta(\mathbf{x})$ tanımsızdır ve 20 yaşındakilerin hiçbir yeniden ağırlıklandırılması 70 yaş verisi üretemez.

<!--en:3471f16d-->
- **Ağırlık patlaması ve etkin örneklem boyutu ($n_{\text{eff}}$):** $p_S = \mathcal{N}(0,1)$ ve $p_T = \mathcal{N}(2,1)$ için $\beta(x_1) = e^{2x_1 - 2}$ ağırlığı $x_1 = 3$ noktasında $55$ değerine ulaşarak şu büyüklüğü çökertir:
  $$n_{\mathrm{eff}} = \frac{\big(\sum_{i=1}^n \beta_i\big)^2}{\sum_{i=1}^n \beta_i^2} \ll n$$

<!--en:e438db2a-->
- **Ağırlık kırpma:** $\tilde{\beta}_i = \min(\beta_i, c)$ üst sınırı koymak (örneğin $c = 5$), varyansta büyük bir azalma karşılığında küçük bir yanlılığı kabul eder.

<!--en:136979a0-->
::: {.slide title="Alan Sınıflandırıcısıyla Yoğunluk Oranlarının Tahmini"}

<!--en:93c25ad8-->
[Yüksek Boyutlu Yoğunluk Tahmininden Kaçınma]{.kicker}

<!--en:b5d2e64d-->
$\mathbb{R}^d$ içinde $p_S(\mathbf{x})$ ve $p_T(\mathbf{x})$ yoğunluklarını ayrı ayrı tahmin etmek yerine, $n$ kaynak girdisini ($z = 0$) $m$ etiketsiz hedef girdisiyle ($z = 1$) birleştirin ve lojistik bir **alan sınıflandırıcısı** $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$ eğitin:

<!--en:28df1aa0-->
- **Doğrudan yoğunluk oranı formülü:** **Sıfır hedef etiketi** gerektirecek biçimde $\beta(\mathbf{x}) = \frac{n}{m}\exp(h(\mathbf{x})) \propto \exp(h(\mathbf{x}))$.

<!--en:e65227a4-->
::: {.slide title="2B Ortak Değişken Kayması Karşılaştırma Ölçütü: Kurulum"}

<!--en:a50ab8b3-->
[Kaymış Gauss Altında Parabolik Gerçek Sınır]{.kicker}

<!--en:b65ccb42-->
$p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$, $p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$ ve gerçek değişmez kural $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$ olsun:

<!--en:573e3f4a-->
::: {.slide title="Alan Sınıflandırıcısının Eğitimi ve Önem Ağırlıkları"}

<!--en:a50ab8b3-2-->
[Kaymış Gauss Altında Parabolik Gerçek Sınır]{.kicker}

<!--en:748d079d-->
`X_src` ($z = 0$) ve `X_tgt` ($z = 1$) kümelerini birleştirmek log yoğunluk oranı $h(\mathbf{x})$ değerini, kaynak ağırlıkları $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ değerlerini ve bunların etkin örneklem boyutunu tahmin eder:

<!--en:729b2237-->
::: {.slide title="Alan Sınıflandırıcısı Log-Oranı Geri Kazanır"}

<!--en:a50ab8b3-3-->
[Kaymış Gauss Altında Parabolik Gerçek Sınır]{.kicker}

<!--en:3bca8e64-->
- **Log-oran ve kırpma:** Öğrenilen $h(\mathbf{x}) \approx 2x_1 - 2$ ifadesi $\log(p_T/p_S)$ ile eşleşirken, $\beta_i \le 5$ kırpması $n_{\mathrm{eff}}$ değerini $\sim 200$ düzeyine çıkarır.

<!--en:a8f9c840-->
- **Kayma saptandı:** Ayrılmış veri alan doğruluğu $\approx 0.84$, Bayes tavanı $\Phi(1) \approx 0.84$ ile eşleşir ($0.50$ şans düzeyine karşılık).

<!--en:fd881cc7-->
::: {.slide title="Önem Ağırlıklı Lojistik Regresyon"}

<!--en:871ff5c1-->
[Ağırlıksız, Önem Ağırlıklı ve Kırpılmış ERM]{.kicker}

<!--en:71c34a45-->
`fit_logreg` içinde her kaynak örneğinin gradyan artığını $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ ile ağırlıklandırma:

<!--en:8501e968-->
::: {.slide title="Ağırlıklı Lojistik Regresyon Hedef Doğruluğunu Yükseltir"}

<!--en:871ff5c1-2-->
[Ağırlıksız, Önem Ağırlıklı ve Kırpılmış ERM]{.kicker}

<!--en:7de4b298-->
Yeniden ağırlıklandırma, tek bir hedef etiketi olmaksızın hedef doğruluğunu $\sim 50\%$–$60\%$ aralığından $\sim 95\%$ düzeyine yükseltir:

<!--en:5beb1ee8-->
::: {.slide title="Önem Ağırlıkları Doğrusal Karar Sınırını Nasıl Eğer?"}

<!--en:cf7f8ecb-->
[Ortak Değişken Kayması Düzeltmesinin Geometrik Etkisi]{.kicker}

<!--en:5a38eb1c-->
Kaynak bulutunu (daire alanı $\propto \beta_i$), kaymış hedef bulutunu (turuncu işaretçiler) ve uydurulan doğrusal sınırları çizmek $35$ ile $45$ puan arasındaki doğruluk sıçramasını açıklar:

<!--en:884d1431-->
- **Ağırlıksız doğrusal sınır (yeşil çizgi):** $(0, 0)$ yakınındaki parabol tabanına neredeyse yatay bir doğruyla ($x_2 \approx -0.6$) uyar ve $(2, 0)$ civarındaki hedef bulutunun neredeyse yarısını yanlış sınıflandırır.

<!--en:7b67bb2b-->
- **Önem ağırlıklı sınır (kırmızı çizgi):** $x_1 \le 0$ yakınındaki noktaların ağırlığını düşürür ve sağ kuyruktaki ($x_1 > 1$) kaynak noktalarını vurgulayarak doğruyu hedef verinin yaşadığı parabolün sağ kolunu saracak biçimde eğer.

<!--en:4968e2d5-->
::: {.slide title="Karışıklık Matrisiyle Etiket Kayması Düzeltmesi"}

<!--en:3ff023dc-->
[Kara Kutu Kayma Tahmini (BBSE / Saerens vd.)]{.kicker}

<!--en:1a9a84b4-->
**Etiket kayması** altında ($p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$, $p_T(y) \neq p_S(y)$), bilinmeyen hedef önsel olasılıkları $\mathbf{p}_T \in \mathbb{R}^q$ vektörünü **etiketsiz** hedef girdilerinden nasıl tahmin ederiz?

<!--en:dc78cf53-->
- **Sütun normalleştirilmiş karışıklık matrisi $\mathbf{C}$ değişmezliği:** $p(\mathbf{x} \mid y)$ değişmez olduğundan $C_{ij} = P(\hat{c}(\mathbf{x}) = i \mid y = j)$ kaynakta ve hedefte özdeştir.

<!--en:c8fb6fcf-->
- **Hedef tahminleri $\boldsymbol{\mu}$ üzerinde toplam olasılık yasası:**
  $$\mu_i = P_T(\hat{c}(\mathbf{x}) = i) = \sum_{j=1}^q C_{ij}\,p_T(y = j) \iff \mathbf{C}\,\mathbf{p}_T = \boldsymbol{\mu}$$

<!--en:3576789e-->
::: {.slide title="Hedef Sınıf Oranlarını Geri Kazanmak İçin C Matrisinin Tersini Alma"}

<!--en:15753c27-->
[Çözümlü Klinik Örnek ve Tersinirlik Koşulu]{.kicker}

<!--en:45e63f26-->
$\mathbf{C}$ tersinir olduğu sürece (sınıf başına duyarlılık $C_{jj} > 1/2$ ise garanti edilir), $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ denklemini çözmek sıfır hedef etiketiyle hedef sınıf önsel olasılıklarını geri kazanır:

<!--en:d0321a42-->
- **Çözümlü klinik örnek ($90\%$ duyarlılık, $5\%$ FPR):** Kışın bir klinik $\mu_2 = 13.5\%$ pozitif işaretleme gördüğünde:
  $$0.05(1 - p) + 0.90p = 0.135 \implies 0.85p = 0.085 \implies p = 0.10$$
  bağıntısı $4.5\%$ yanlış alarm ve $1\%$ kaçırılan olgu içinden $10\%$ gerçek grip yaygınlığını ayrıştırır.

<!--en:3eae04ad-->
::: {.slide title="Fashion-MNIST Üzerinde Etiket Kaymasını Çözümleme"}

<!--en:e1e70e85-->
[%50 Gömlek Artışı ve Anında Bayes Logit Ayarlaması]{.kicker}

<!--en:02f1364c-->
$5{,}000$ dengeli doğrulama görüntüsü üzerinde $\mathbf{C}$ tahmini ve **gömleklerin $10\%$ oranından $50\%$ oranına sıçradığı** etiketsiz bir hedef kümesi üzerinde sınama:

<!--en:e65a3660-->
::: {.slide title="Anında Bayes Logit Ayarlaması"}

<!--en:e1e70e85-2-->
[%50 Gömlek Artışı ve Anında Bayes Logit Ayarlaması]{.kicker}

<!--en:33175287-->
- **Anında Bayes logit ayarlaması:** Her sınıf logitine $\log\frac{\hat{p}_T(y)}{p_S(y)}$ eklemek sıfır gradyan adımında hedef doğruluğunu $\sim 5\text{--}15$ puan yükseltir.

<!--en:b7e348e3-->
- **Yeniden eğitim yok:** Kaynak ağırlıkları sabit kalır; yalnızca sınıf önsel olasılıkları hareket eder.

<!--en:a11dc798-->
::: {.slide title="Kavram Kayması ve İcracı Geri Besleme Döngüleri"}

<!--en:a3c2dd61-->
[Model Kendi Ortamını Yeniden Biçimlendirdiğinde]{.kicker}

<!--en:fc31d780-->
Devreye alınmış sosyo-teknik sistemlerde tahminler dünyayı yalnızca gözlemlemekle kalmaz; gelecekteki veri dağılımlarını değiştiren **eylemleri** tetikler (*icracı tahmin*):

<!--en:a471d16c-->
- **Öngörücü polislikte kontrolden çıkan geri besleme döngüsü:** $A$ mahallesindeki yüksek suç tahmini $A$ bölgesine fazladan devriye gönderir; artan devriye varlığı $B$ mahallesini devriyesiz bırakırken $A$ bölgesinde daha fazla küçük suçu kayda geçirir; kayıtlı gözaltılar üzerinde yeniden eğitim başlangıçtaki yanlılığı pekiştirir.

<!--en:66418113-->
- **Geri besleme döngülerini kırma:** Edilgen önem yeniden ağırlıklandırması, modelin kendi kararlarıyla sansürlenen veriyi düzeltemez; denetim rastgeleleştirilmiş keşif (haydut algoritmaları / RL) veya bağımsız sonuç ölçümü gerektirir.

<!--en:231ae278-->
::: {.slide title="Kavram Kontrolü: Dağılım Kaymasını Tanılama ve Düzeltme"}

<!--en:26a317d8-->
[Kavram Kontrolü]{.kicker}

<!--en:bd9216d9-->
Dağılım kaymasına ilişkin tanısal ve matematiksel anlayışınızı sınayın:

<!--en:f09d1907-->
1. **Kaymaları sınıflandırma:** Her senaryonun *ortak değişken kayması*, *etiket kayması* veya *kavram kayması* olup olmadığını belirleyin: *(a)* otoyol gişe kamerasını daha yüksek kontrasta yükseltmek; *(b)* yaz sıcak hava dalgasının çevrim içi bir mağazada sandalet siparişlerinin payını üç katına çıkarması; *(c)* bir psikiyatri el kitabının bir rahatsızlığın tanı ölçütlerini güncellemesi.

<!--en:1189f46d-->
2. **Önem ağırlığı oranı:** $\beta(\mathbf{x}) = \exp(2x_1 - 2)$ olan 2B Gauss örneğimizde $(3, 0)$ konumundaki bir kaynak noktası $(1, 0)$ konumundaki bir kaynak noktasına kıyasla kaç kat daha fazla ağırlık taşır ve $s = 2$ kayma uzaklığı için ($\mathbb{E}_S[\beta^2] = e^{s^2}$) kuramsal büyük-$n$ etkin örneklem boyutu $n_{\text{eff}} / n = 1 / \mathbb{E}_S[\beta^2]$ nedir?

<!--en:5e562342-->
3. **Nedensel bilgi olmadan ayırt edilemezlik (Alıştırma 5):** Etiketsiz hedef girdileri $x$ pozitif değerlere doğru kayarsa, etiketsiz hedef girdileri üzerindeki herhangi bir istatistiksel test size *ortak değişken kaymasının* mı yoksa *etiket kaymasının* mı gerçekleştiğini söyleyebilir mi?

<!--en:667fad3d-->
**Yanıtlar:** **(1)** *(a)* Ortak değişken kayması ($p(\mathbf{x})$ değişir, araç kimliği $p(y\mid\mathbf{x})$ sabit kalır); *(b)* Etiket kayması ($p(y)$ değişir, ürün fotoğrafı $p(\mathbf{x}\mid y)$ sabit kalır); *(c)* Kavram kayması ($p(y\mid\mathbf{x})$ değişir). **(2)** $\beta(1,0) = e^0 = 1$ karşısında $\beta(3,0) = e^4 \approx 54.6$ ($54.6\times$ daha fazla ağırlık); kuramsal olarak $n_{\mathrm{eff}} \approx n e^{-s^2} = 1000 e^{-4} \approx 18.3$ etkin örnek. **(3)** Hayır: birebir aynı hedef marjinali $p_T(x)$, ya $p(y\mid x)$ sabitken $p_T(x)$ kaymasından (en uygun eşiğin sabit kaldığı durum) ya da $p(x\mid y)$ sabitken $p_T(y=1)$ yükselmesinden (en uygun eşiğin hareket ettiği durum) kaynaklanabilir. Doğru düzeltmeyi seçmek nedensel alan bilgisi gerektirir.

<!--en:4da51157-->
::: {.slide title="Özet: Dağılım Kayması Rejimleri ve Düzeltmeleri"}

<!--en:27de615d-->
[Temel Çıkarımlar]{.kicker}

<!--en:1787017a-->
| Kayma rejimi | Değişmez çarpan | Düzeltme algoritması | Temel gereksinim ve tuzak |

<!--en:13851209-->
| **Ortak değişken kayması** | $p(y \mid \mathbf{x})$ sabit ($p(\mathbf{x})$ kayar) | Lojistik alan sınıflandırıcısından $\beta(\mathbf{x}) = \frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} \propto \exp(h(\mathbf{x}))$ ile ağırlıklı ERM | Destek örtüşmesi gerekir ($p_T > 0$ olan yerde $p_S > 0$); $n_{\mathrm{eff}}$ değerini korumak için $\min(\beta_i, c)$ kırpın |

<!--en:699ea068-->
| **Etiket kayması** | $p(\mathbf{x} \mid y)$ sabit ($p(y)$ kayar) | Hedef önsel olasılıkları için $\mathbf{C}\,\hat{\mathbf{p}}_T = \boldsymbol{\mu}$ çözün; $\hat{p}_T(y)/p_S(y)$ ile ağırlıklandırın veya logitleri $+\log\frac{\hat{p}_T(y)}{p_S(y)}$ kaydırın | Tersinir kaynak karışıklık matrisi $\mathbf{C}$ gerekir (sınıf başına duyarlılık $C_{jj} > 1/2$ ise garanti edilir) |

<!--en:f2083461-->
| **Kavram kayması** | Hiçbiri ($p(y \mid \mathbf{x})$ kayar) | Taze etiketlenmiş hedef verisi üzerinde sürekli izleme + düzenli ince ayar / yeniden eğitim | $p(\mathbf{x})$ değişmediğinde etiketsiz hedef girdileri kavram kaymasını saptayamaz |

<!--en:e8a7654e-->
| **Geri besleme döngüleri** | İcracı: model eylemleri $p_T(\mathbf{x}, y)$ dağılımını değiştirir | Model kararlarıyla süzülmemiş bağımsız ayrılmış veri toplayın; rastgeleleştirilmiş keşif kullanın | Modelin sansürlediği kayıtlar üzerinde yeniden eğitim kendini doğrulayan kontrolden çıkmış döngüler yaratır |
