<!--en:5394ee7a-->
# Pekiştirmeli Öğrenmede Fonksiyon Yaklaşıklaması

<!--en:8f944e82-->
Bilinen hareket denklemlerinden çalışan :numref:`sec_optimal_control` planlayıcıları bir yana bırakılırsa şimdiye kadar öğrendiğimiz her büyüklük bir tabloda yaşıyordu: gölün hücreleri için on altı satır, doğrulayıcı görevinin her istemi için bir satır. Şimdi üstüne menteşelenmiş bir çubuğu dengede tutan bir araba düşünün. Durumu dört gerçel sayıdan, yani arabanın konumu ve hızı ile çubuğun açısı ve açısal hızından oluşur ve bin epizot boyunca etmen aynı dört sayıyı iki kez asla görmez. Böyle durumlar üzerindeki bir tablo her ziyaret için yeni bir satıra ihtiyaç duyardı ve bir ziyarette öğrendiği şey bir sonraki ziyaret hakkında hiçbir şey söylemezdi. Çubuk belirli bir hızla sola yatarken etmenin öğrendiği bilginin çok az farklı bir hızla sola yattığı ana da taşınabilmesi için benzer durumlara benzer değerler veren bir fonksiyon istiyoruz.

<!--en:dd86ee45-->
Bu problem alanın kendisi kadar eskidir. Bellman, durum değişkenlerinin sayısıyla tabloların büyümesine *boyutsallık laneti* adını verdi :cite:`BellmanDPBook` ve daha 1959 yılında Arthur Samuel'in dama programı tahta konumlarını bir tablodan aramak yerine özniteliklerin ağırlıklı toplamıyla puanlıyordu :cite:`Samuel.1959`. Bir tabloyu parametreli bir fonksiyonla değiştirmeye *fonksiyon yaklaşıklaması* (function approximation) denir. Fonksiyon olarak sinir ağları kullanıldığında bu yaklaşım pekiştirmeli öğrenmeyi tavlaya :cite:`Tesauro.1995`, Atari oyunlarına :cite:`mnih2015human` ve Go oyununa :cite:`Silver.Huang.Maddison.ea.2016` taşıdı.

<!--en:c7c4d3c3-->
Politika gradyanları için bu adım kısadır; çünkü :numref:`sec_policygradient` ve :numref:`sec_baselines` içindeki türetimlerin hiçbir yerinde tablo yapısı kullanılmamıştı. REINFORCE yalnızca $\nabla_\theta \log \pi_\theta(a \mid s)$ skoruna ihtiyaç duyar ve bir ağ bunu bir tablo satırı kadar kolay sağlar. Değişen şey, artık tek bir güncellemenin her durumdaki tahmini hareket ettirmesidir. Bu paylaşım sürekli durumlar üzerinde öğrenmeyi mümkün kılarken öğrenmenin ters gitmesi için yeni bir yol da açar. Bu adımı iki küçük denetim görevinde, yani çubuklu bir araba ve sürekli bir torkla sürülen bir sarkaç üzerinde atıyor, tek bir güncellemenin ne kadar uzağa yayıldığını ölçüyor ve ortaya çıkan etmenin hâlâ neyi yapamadığıyla bitiriyoruz.

<!--en:06e49a03-->
## Tabloların Yerine Ağlar

<!--en:a29f3fcd-->
Önceki bölümlerin tabloları iki yerde ağa dönüşür: politikada ve temel çizgi görevi gören değer tahmininde. Bu ağlardan herhangi birini yazmadan önce tabloya bir ağın doğal olarak genişlettiği biçimiyle bakalım.

<!--en:76bf5dfc-->
### One-Hot Durumlar Üzerinde Doğrusal Ağlar Olarak Tablolar

<!--en:1dc26328-->
:numref:`sec_imitation` içindeki `Policy.tabular` tercihlerini $16 \times 4$ boyutlu bir $\theta$ gömme tablosunda saklar ve $s$ durumundaki tercihler bu tablonun $s$ satırıdır. $s$ satırı, $\mathbf{e}_s$ vektörü $s$ durumunun one-hot vektörü olmak üzere $\theta^\top \mathbf{e}_s$ çarpımına eşittir. Dolayısıyla bir tablo, girdi öznitelikleri sabit one-hot vektörler olan doğrusal bir ağdır. Sürekli durumlar için klasik çözüm de aynı biçimdedir: durum uzayını kutulara böler ve $\mathbf{e}_s$ vektörünü $s$ durumunu içeren kutunun one-hot vektörü yapar. Aşağıdaki araba ve çubuk problemi için geliştirilen erken dönem bir öğrenen denetleyici, elle tasarlanmış bir bölümlemeyle bu tür 162 kutu kullanmıştı :cite:`Barto.Sutton.Anderson.1983`. Tek gizli katmanlı bir ağ bu biçimi korur ve sabit öznitelikleri öğrenilmiş özniteliklerle değiştirir: tercihler $\mathbf{W}_2 \tanh(\mathbf{W}_1 \mathbf{s} + \mathbf{b}_1) + \mathbf{b}_2$ biçimini alır ve burada $\mathbf{s}$ artık doğrudan gerçel değerli gözlemler vektörüdür.

<!--en:03a78045-->
İki biçim tek bir güncellemenin ne yaptığı bakımından ayrılır. $w$ parametreli bir $\hat{V}_w$ değer tahminini ve tek bir $s_0$ durumundaki tahmini bir $y$ hedefine doğru kaydıran $\frac{1}{2}\big(y - \hat{V}_w(s_0)\big)^2$ üzerinde $\eta_V$ büyüklüğünde tek bir gradyan adımını ele alalım. $\eta_V$ cinsinden birinci mertebede herhangi bir $s$ durumundaki tahmin şu kadar değişir:

<!--en:466175a3-->
Böylece $s$ durumundaki değişim, iki durumdaki gradyanların ne kadar örtüştüğüyle ölçeklenmiş olarak $s_0$ durumunda istenen değişimdir. Bir tablo için $\nabla_w \hat{V}(s) = \mathbf{e}_s$ olduğundan $s = s_0$ iken $k(s, s_0)$ değeri $1$, aksi durumda $0$ olur: bir durumdaki gradyan adımı diğer her elemanı olduğu yerde bırakır. (`Policy` sınıfının varsayılan optimize edicisi olan Adam, sakladığı momentum aracılığıyla mevcut yığında gradyanı sıfır olan bir elemanı yine de hareket ettirebilir; bu nedenle ifade her optimize edici adımı için değil gradyanlar için geçerlidir.) Bir ağ içinse $k$, iki durumun düzgün bir fonksiyonudur ve buna ağın *teğet çekirdeği* (tangent kernel) denir :cite:`Jacot.Gabriel.Hongler.2018`. Böylece $s_0$ noktasındaki bir adım benzer durumlardaki tahminleri de beraberinde taşır. :exref:`ex_deep-rl-tangent-kernel` alıştırması :eqref:`eq_deeprl_kernel` bağıntısını türetir ve :numref:`subsec_deeprl_coupling` eğittiğimiz ağ için $k$ çekirdeğinin şeklini ölçer.

<!--en:52713464-->
### Politika ve Değer Ağları

<!--en:c152d744-->
:numref:`sec_imitation` içindeki `Policy` kapsayıcısı bir politika ağını ve optimize edicisini tutar. :numref:`sec_baselines` içinde öğrenilmiş temel çizgi ayrı bir NumPy tablosuydu: her yığından sonra ziyaret edilen her durumda $\hat{V}(s_t)$ değerini orada gözlemlenen $\hat{G}_t$ kalan ödülüne doğru $\eta_V$ adımı kadar kaydırıyordu. Burada temel çizgi de bir ağa dönüşür ve kapsayıcının içine taşınır. `ActorCritic`, `Policy` sınıfından türetilir ve kendi Adam optimize edicisi `opt_v` ile bir `value` değer modülü ekler. `V`, bir kaybın türevini alabildiği biçimde değerleri çerçeve dizisi olarak döndürürken, `value_np` tıpkı `Policy` sınır metotları gibi NumPy dizileri alır ve döndürür. Adı iki bileşenine atıfta bulunur: politikaya çoğu zaman *aktör* (actor), değer tahminine ise *eleştirmen* (critic) denir. `tabular` kurucusu, bu bölümün sonundaki ölçümde olduğu gibi bir tablonun ağlardan herhangi birinin yerine geçebilmesi için her ikisini de sıfırla ilklenmiş tablolar olarak kurar:

<!--en:47345a73-->
`mlp` kurucusu tablolar yerine her biri `tanh_mlp` ile kurulan ağlar sağlar: `obs_dim` girdili ve eylem başına bir tercih üreten bir politika ağı ile aynı şekilde olup tek çıktılı bir değer ağı. Her birinde bu kadar küçük görevler için yaygın bir genişlik olan 64 birimli bir gizli katman ve politika içi yöntemler üzerine yapılan geniş kapsamlı bir çalışmanın politika ağları için en iyi sonucu verdiğini bulduğu tanh aktivasyonu bulunur :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`. :numref:`sec_policygradient` içindeki $\pi_\theta(a \mid s) \propto \exp(\textrm{preference}_a)$ softmax işlemi bir tablo satırında nasıl çalıştıysa ağ çıktıları üzerinde de öyle çalışır. Skor artık gizli katmanı da içerir ve otomatik türev alma ek zincir kuralını uygular:

<!--en:0e0ccd61-->
Katmanlar, $n_\textrm{in}$ girdi için ağırlıkları ve ek girdileri $[-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}}]$ aralığından tekdüze çekilen bir `nnx.Linear` katmanı olan `d2l.Linear` (:numref:`sec_multihead-attention`) katmanlarıdır. Flax varsayılanı yayılımı yaklaşık 1.7 kat daha geniş olan lecun-normal ağırlıklar çeker ve ek girdileri sıfıra ayarlar. Bu küçük ağları daha güvenilir eğittiği için bu bölümdeki ve bir sonraki bölümdeki her ağda tekdüze ilklemeyi kullanıyoruz. :numref:`sec_dqn` içindeki DQN modelinde her ilkleme ile 50 tohum çalıştırıldığında tekdüze ilkleme çalıştırmaların yaklaşık üçte ikisinde CartPole görevini çözerken Flax varsayılanı yaklaşık dörtte birinde çözmüştür.

<!--en:6b74d3f9-->
### Değer Regresyonu

<!--en:3566cc3e-->
Bir tablo için öğrenilmiş temel çizginin güncellenmesi tek bir elemanı gözlemlenen tek bir hedefe doğru kaydırıyordu. Bir ağ için bunun karşılığı regresyondur: tüm yığının hedefleri ile $\hat{V}(s_t)$ arasındaki ortalama karesel hata üzerinde atılan optimize edici adımları. `fit_value`, yukarıdaki `ActorCritic` nesnesinin `ac.value` değer ağı üzerinde sabit bir hedef vektöre doğru `num_steps` adet böyle adım atar.

<!--en:6b1f5327-->
Temel çizginin yığın başına kaç adıma ihtiyacı vardır? Aşağıdaki her iki görevde de hedefler $100$ mertebesinde büyüklüğe sahip iskontolu getiriler iken bir Adam adımı her parametreyi kabaca öğrenme oranı olan $0.01$ kadar hareket ettirir. Yığın başına tek bir adımla temel çizgi hedeflerinin gerisinde kalır. Aşağıdaki sarkaç görevinde hedeflerin varyansından temel çizginin açıkladığı oran olan $1 - \textrm{Var}(\hat{G} - \hat{V}) / \textrm{Var}(\hat{G})$ değeri bu durumda tohumların çoğunda çalıştırma sonunda yalnızca $0.4$ ile $0.8$ arasına tırmanır, bazılarında ise daha aşağıda kalır. $\hat{G}_t - \hat{V}(s_t)$ ağırlığının geri kalanı iyi bir temel çizginin gidereceği gürültüdür. Yığın başına kırk adım bu oranı yaklaşık $0.99$ düzeyine çıkarır ve aşağıdaki eğitim döngüsü kırk adım kullanır.

<!--en:78c2f05f-->
`value_np`, değer ağını `d2l.forward_np` üzerinden çalıştırır ve `fit_value`, tıpkı `policy_step` gibi derlenmiş `_value_pass` geçişini `d2l.padded` ile bir kova uzunluğuna doldurulmuş bir yığın üzerinde çalıştırır; maske kaybı gerçek satırlarla sınırlar. Bu yardımcılar :numref:`sec_utils` içindedir.

<!--en:0bcc09ba-->
### Süre Sınırları

<!--en:28234f9a-->
Bu bölümdeki her iki görev de epizotları bir sayaçla durdurur: CartPole 500 adımdan sonra, Pendulum 200 adımdan sonra durur. :numref:`sec_mdp` bunun sonucunu çıkarmıştı: süre sınırıyla kesilen bir epizodun ödüllerinin toplamı onun gerçek getirisi değildir; çünkü süreç devam edecekti. Kalan ödül bu kesmeyi bitiş olarak ele alır. Çubuğu süre sınırına kadar dengede tutan bir CartPole epizodunu düşünün. Kesmeye yakın adımlarda kalan ödülü $1$ değerine doğru küçülürken, değer ağı diğerlerinden farksız dengeli bir çubuk görür ve epizodun başlarındaki dik durumlarda ne tahmin ediyorsa aşağı yukarı onu tahmin eder. Böylece son adımların $\hat{G}_t - \hat{V}(s_t)$ ağırlıkları güçlü biçimde negatif olur ve güncelleme tam da çubuğu dik tutan eylemleri aşağı iter. $\gamma = 0.99$, $T = 500$ ve sonsuza dek dengede tutmanın değeri olan $1/(1-\gamma) = 100$ tahminini yapan bir değer ağı alalım. $t = 490$ adımında kalan ödül $\hat{G}_t = (1 - 0.99^{10})/0.01 \approx 9.6$ olur; bu da $-90$ yakınında bir ağırlık demektir. :exref:`ex_deep-rl-time-limit` alıştırması tüm epizot boyunca bu ağırlıkları hesaplar.

<!--en:0037fd5a-->
Düzeltme, kesmenin gizlediği geleceğin değerini geri ekler :cite:`Pardo.Tavakoli.Levdik.ea.2018`. Bu yaklaşım süre sınırını görevin bir parçası olarak değil eğitimin bir kolaylığı olarak ele alır; sınır görevin bir parçası olsaydı kalan süre duruma ait olurdu (:numref:`sec_mdp`). Bir epizot $t = 0, \ldots, T-1$ adımlarına sahip olsun, son eyleminin ulaştığı durum $s_T$ olsun ve $\mathrm{term} \in \{0, 1\}$ bu durumun sonlandırıcı olup olmadığını kaydetsin. $t$ adımının hedefi şuna dönüşür:

<!--en:ba2d4847-->
Sonlanan bir epizot için hiçbir şey eklenmez. Kesilen bir epizot içinse sanki epizot oradan devam etmiş gibi her adım kaydın durduğu durumun iskontolu değerini alır. Yukarıdaki $t = 490$ örneğinde düzeltme $0.99^{10} \cdot 100 \approx 90.4$ ekler; böylece $y_t \approx 100$ olur ve ağırlık yaklaşık $0$ düzeyine geri döner. :numref:`sec_policygradient` içindeki `Batch` bunun gerektirdiği bilgileri zaten kaydeder: `next_obs` her adım için $s_{t+1}$ durumunu tutar ve `term`, :numref:`sec_mdp` kuralı uyarınca hiçbir zaman kesmeyi değil yalnızca sonlanmayı kaydeder. `truncation_bootstrap`, her epizodun $\gamma (1 - \mathrm{term}) \hat{V}(s_T)$ değerini tutan son adımı dışında sıfır olan bir vektör kurar ve bunun üzerinde :numref:`sec_baselines` içindeki $x_t + \gamma x_{t+1} + \gamma^2 x_{t+2} + \cdots$ geri taramasını çalıştırarak bu değeri önceki her adıma $\gamma^{T-t}$ çarpanıyla geri taşır:

<!--en:deb6ec62-->
## CartPole Üzerinde REINFORCE

<!--en:2d937d47-->
Politika ağı, değer ağı ve hedefler hazır olduğuna göre eğitim döngüsünü bir araya getiriyor ve çubuklu araba üzerinde çalıştırıyoruz.

<!--en:b53114de-->
### Eğitim Döngüsü

<!--en:f4943bca-->
`train_reinforce`, herhangi bir politika nesnesi için öğrenilmiş temel çizgili REINFORCE döngüsüdür: `make_agent(seed)` etmeni kurar ve `env_name` ortamın adını verir. Her güncelleme `rollout` ile sekiz epizot toplar, $y_t$ hedeflerini hesaplar, $y_t - \hat{V}(s_t)$ farkından hesaplanan ağırlıklarla bir politika adımı atar ve ardından kırk regresyon adımıyla $\hat{V}$ ağını hedeflere uydurur. Ağların dışında dört nokta :numref:`sec_baselines` içindeki öğrenilmiş temel çizgili çalıştırmalardan ayrılır. Optimize edici yalın SGD yerine her `Policy` nesnesinin kendi sahip olduğu Adam optimize edicisidir. Ağırlıklar, yığın ortalamasını çıkarıp yığın standart sapmasına bölen `d2l.standardize` fonksiyonundan geçer. Temel çizgi eleman eleman güncellenmek yerine regresyonla uydurulur. Kesilen epizotlara özyükleme uygulanır.

<!--en:cc0a37c0-->
Adam altında her ağırlığı tek bir pozitif sayıya bölmek adımı neredeyse hiç değiştirmez; çünkü Adam her koordinatı kendi ölçeğinin hareketli bir tahminine böler (:exref:`ex_deep-rl-normalization-adam` alıştırması bunu kesinleştirir). Yine de normalleştirme iki iş yapar. Merkezlemesi, bizzat yığından hesaplanan ikinci bir temel çizgi görevi görür. Bölme işlemi ise getiriler çalıştırma boyunca büyürken ağırlıkların ölçeğini sabit tutar; Adam'ın yavaş sönümlenen ortalaması bu kaymayı ancak gecikmeli olarak izleyebilir.

<!--en:e5d3005c-->
Ortaya çıkan güncelleme $J(\theta)$ amaç fonksiyonunun gradyanı değildir. Yığında $N$ adım ve normalleştirilmiş $\tilde{w}_t$ ağırlıkları varken politika adımı şu yönü izler:

<!--en:69cecd9b-->
$\hat{g}$ tahminini $\nabla_\theta J$ gradyanından dört etken ayırır. $\gamma^t$ çarpanı düşürülmüştür; bu yüzden geç bir adımdaki skor erken bir adımdaki kadar ağırlık taşır. Bu, :numref:`sec_baselines` içindeki kalan ödül tahmin edicisidir ve genel olarak herhangi bir amaç fonksiyonunun gradyanı değildir :cite:`Nota.Thomas.2020`. Kesilen bir epizodun $y_t$ hedefleri $\hat{V}(s_T)$ değerini içerdiğinden eleştirmenin kesme noktasındaki hatası ağırlıklara yanlılık olarak girer. Merkezleme, örneklenen eylemlere zayıf biçimde bağlı olan yığının kendi ortalamasını kullanır. $N$ sayısına ve yığının standart sapmasına bölmek her yığını kendi verisiyle yeniden ölçekler; ardından Adam kabaca sabit büyüklükte bir adım atar. Bu bileşime doğrudan uygulanan hiçbir stokastik yaklaşıklama teoremi yoktur; dolayısıyla döngünün çalıştığına dair kanıt bir yakınsama ispatından değil deneysel çalıştırmalardan gelir.

<!--en:34634cf1-->
### CartPole

<!--en:5c1537e2-->
CartPole klasik çubuk dengeleme problemidir :cite:`Barto.Sutton.Anderson.1983`. Durumu girişte anlatılan dört sayıdan oluşur ve iki eylemi arabayı sola veya sağa iter. Çubuğun dik kaldığı her adım $1$ ödül kazandırır. Çubuk aşırı yattığında veya araba raydan çıktığında epizot sonlanır ve 500 adımdan sonra kesilir; dolayısıyla mümkün olan en iyi getiri 500 olur. Göl üzerindeki çalıştırmalarla karşılaştırıldığında üç ayar değişir: kurucu `Policy.tabular(16, 4)` yerine `ActorCritic.mlp(4, 2)` olur,
ortam `'CartPole-v1'` olarak seçilir ve iskonto $0.99$ değerine ayarlanarak :numref:`sec_mdp` içindeki $1/(1-\gamma)$ etkin ufkunu 20 adımdan 100 adıma çıkarır. `d2l.run_seeds` (:numref:`sec_utils`) eğitim üretecini her tohum için bir kez çalıştırır ve ürettiği çıktıları üst üste dizer. Üç tohumu 60 güncelleme boyunca eğitiyoruz:

<!--en:122ace41-->
Eğitilmemiş politika çubuğu yaklaşık 20 adım dengede tutar. Her tohumun yığın ortalaması yaklaşık 50. güncellemeye gelindiğinde 500 adımlık tavana ulaşır ve tekil yığınlar zaman zaman bunun altına düşse de çoğunlukla orada kalır. Bu görevde yalnızca başarılı epizotlar kesildiği için süre sınırı düzeltmesi çalıştırmalarımızda ortalama getiriyi neredeyse hiç değiştirmedi; ancak düzeltme olmadığında politika çalıştırmanın sonlarına doğru tavandan daha sık ayrıldı.

<!--en:22320d69-->
### Vekil Kayıp

<!--en:851c7442-->
`train_reinforce` her güncellemede ikinci bir sayı daha üretir: `policy_step` fonksiyonunun en aza indirdiği vekil kaybın `L` değeri (:numref:`sec_policygradient`). Derin öğrenme çerçeveleri güncellemeleri skaler kayıplar üzerinden ifade ettiğinden `policy_step`, $\hat{g}$ vektörünü açıkça kurmak yerine şu ifadeyi en aza indirir:

<!--en:71085d95-->
burada $\tilde{w}_t$ ağırlıkları sabit tutulur. Bu ağırlıklar bir NumPy dizisi olarak gelir ve gradyan çizgesi taşımaz. $L$ kaybının gradyanı $-\hat{g}$ olduğundan $L$ üzerinde atılan bir iniş adımı $\hat{g}$ yönünde bir adımdır. Ancak $L$ değeri politikanın ne kadar iyi performans gösterdiğini tahmin etmez. $L$ yalnızca mevcut parametrelerde doğru türeve sahip olacak biçimde kurulmuştur, daha fazlası için değil; dolayısıyla $L$ değerindeki bir düşüş getiride bir artış anlamına gelmek zorunda değildir. CartPole çalıştırmaları her ikisini de kaydetti:

<!--en:4e34fe16-->
Getiri 20 düzeyinden 500 düzeyine çıkarken $L$ büyüklükçe $0.1$ değerinin altında küçük kalır ve ilkinden sonraki neredeyse her güncellemede negatiftir. Normalleştirilmiş ağırlıklar sıfır ortalamaya ve birim yayılıma sahip olduğundan $L$, yığındaki log-olasılıkların standart sapması ile ağırlıklarla olan korelasyonlarının çarpımının eksisidir (:exref:`ex_deep-rl-surrogate-value` alıştırması). Pozitif ağırlıklı eylemler zaten ortalamanın üzerinde olasılığa sahip olduğunda negatiftir ve büyüklüğü getiri hakkında hiçbir şey söylemez. Eğitimi izlemek için getiriyi ve politikanın ne kadar hareket ettiği gibi bizzat güncellemeyi betimleyen büyüklükleri takip edin.

<!--en:2131d126-->
## Sürekli Eylemler

<!--en:676b92e7-->
Softmax sonlu bir eylem listesi gerektirir. Oysa pek çok denetim probleminde tork veya direksiyon açısı gibi gerçel değerli bir eylem vardır. :numref:`sec_policygradient` içindeki skor fonksiyonu türetimi hiçbir yerde eylem kümesinin sonluluğunu kullanmamıştı; yalnızca $\log \pi_\theta(a \mid s)$ ifadesinin $\theta$ cinsinden türevlenebilir olmasını gerektirir. Dolayısıyla gerçel eylemler üzerindeki yoğunluğu bu özelliğe sahip olan bir politika aynı döngüyle eğitilebilir.

<!--en:43196153-->
### Gauss Politikası

<!--en:87ab5d6d-->
:numref:`sec_optimal_control` içindeki sarkaca (`Pendulum-v1`) geri dönüyoruz. Bir sarkaç motorlu bir mil üzerinden sarkar ve eylem $u \in [-2, 2]$ aralığında bir torktur. Politika parametreleri için $\theta$ harfini koruyarak sarkacın dik konumdan açısını $\vartheta$ ile yazıyoruz. :numref:`sec_optimal_control` içindeki planlayıcılar hareket denklemlerini biliyor ve türevlerini alıyordu. Politika gradyanı etmeni ise bunların hiçbirini bilmez: yalnızca $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ gözlemini ve her adımda $\vartheta$ açısı $[-\pi, \pi]$ aralığına sarılmış olmak üzere $-(\vartheta^2 + 0.1\,\dot{\vartheta}^2 + 0.001\,u^2)$ ödülünü görür; böylece maliyet sarkaç en tepede hareketsiz durduğunda en düşüktür. Her epizot rastgele bir açıda başlar ve 200 adımdan sonra kesilir. Denetlenmeyen bir sarkaç $-1200$ civarında getiri toplarken, onu yukarı savurup dengede tutan bir denetleyici yaklaşık $-200$ veya daha iyi bir getiri toplar.

<!--en:2fba39b6-->
Ağı ortalama eylemi üreten $\pi_\theta(a \mid s) = \mathcal{N}\big(a; \mu_\theta(s), \sigma^2\big)$ biçiminde bir Gauss politikası kullanıyoruz. `GaussianHead` bu ağdır. Bir *gövde* (trunk) varsayılan olarak tek bir tanh katmanıyla gizli öznitelikleri hesaplar; `trunk` argümanı onu `hidden` sayıda çıktıya sahip herhangi bir modülle değiştirir. Doğrusal bir katman öznitelikleri $\mu_\theta(s)$ ortalamasına eşler; `zero_mean=True` verildiğinde ağırlıkları ve ek girdisi sıfırdan başlar; aşağıdaki Pendulum çalıştırmaları bu ayarı kullanır. Log-standart sapma $\log \sigma$ varsayılan olarak öğrenilen tek bir vektördür; dolayısıyla $\sigma$ her durumda aynıdır. `state_std=True` verildiğinde öznitelikler üzerinde $[-5, 2]$ aralığına kırpılmış ikinci bir doğrusal katmana dönüşür ve böylece $\sigma$ duruma bağlı olur; :exref:`ex_deep-rl-gaussian-score` alıştırması bu seçeneği kullanır. $\log \sigma$ politika modülüne ait olduğundan politika adımı onu ortalamayla birlikte günceller:

<!--en:4ee9aec1-->
`GaussianPolicy`, `ActorCritic` sınıfından türetilir; tıpkı `mlp` kurucusundaki gibi `tanh_mlp` ile bir `GaussianHead` ve bir değer ağı kurar ve dağılıma bağlı üç metodu, yani `log_prob`, `act` ve `act_greedy` metotlarını geçersiz kılar. `rollout`, `policy_step`, `fit_value` ve `train_reinforce` yalnızca bu arayüzü kullanır ve hiçbir değişikliğe ihtiyaç duymaz:

<!--en:640c5393-->
Ortam örneklenen her torku $[-2, 2]$ aralığına kırptığından `act` sınırsız Gauss çekilişini döndürebilir; `log_prob` kırpılmamış örneği puanlar ve :exref:`ex_deep-rl-gaussian-score` alıştırması tahminin neden yansız kaldığını gösterir. Güncelleme `log_prob` metodunu yalnızca gradyanı, yani skoru aracılığıyla kullanır. $z = (a - \mu)/\sigma$ olmak üzere bir Gauss dağılımının skoru şöyledir:

<!--en:a6314f54-->
Pozitif bir ağırlıkla ortalamanın üzerindeki bir örnek $\mu$ değerini yukarı çeker, her iki yönde de ortalamadan uzak bir örnek $\sigma$ değerini yukarı çeker ve ortalamaya yakın bir örnek $\sigma$ değerini aşağı çeker. $\sigma = 0.5$ değerinde ve beş rastgele durum ve eylem üzerinde `log_prob` çıktısını Gauss yoğunluğu formülüne karşı, gradyanlarını ise bu iki formüle karşı denetliyoruz. Ortalama katmanının ek girdisi $\mu$ ifadesine $1$ türeviyle girdiğinden gradyanı beş örnek üzerinden toplanmış $\mu$ skorudur:

<!--en:84a7ab02-->
Üç denetimin tamamı `True` yazdırır: `log_prob` Gauss yoğunluğudur ve gradyanları güncellemenin kullandığı skordur.

<!--en:658f23b4-->
### Pendulum

<!--en:8eedb550-->
Eğriler iskontosuz 200 adımlık getiriyi raporlarken güncelleme $\gamma = 0.95$ oranıyla, yani 20 adımlık bir etkin ufukla iskonto uygular. İskonto burada görevin bir parçası değil bizim tercihimizdir. Bir tork yüz adım sonraki maliyetten çok sonraki birkaç düzine adım için önem taşır ve daha kısa ufuk raporlanan amaca göre biraz yanlılığa karşılık daha düşük varyanslı hedefler verir; çalıştırmalarımızda $\gamma = 0.9$ değeri de yaklaşık aynı derecede iyi eğitti.

<!--en:4fc59dea-->
`pendulum_agent`, ortalama katmanının ağırlıklarını ve ek girdisini sıfıra ayarlar (`zero_mean=True`); böylece diğer katmanların rastgele çekilişi ne olursa olsun her tohum $\sigma = 1$ ile $\mu = 0$ noktasından başlar. $[-2, 2]$ aralığının dışındaki bir ortalama öğrenmeyi durdururdu. Ortam neredeyse her örneği aynı sınıra kırpar, ödül artık hangi örneğin çekildiğine bağlı olmaz ve skor eylem hakkında hiçbir bilgi taşımayan ağırlıklarla çarpılırdı. Katmanlarımızın ilklemesi başlangıç ortalamasını sınırların iyice içinde tutar; ancak daha büyük ağırlıklı ilklemeler bazı tohumlarda ortalamayı dışarı taşır ve o tohumlar kilitlenir. Çok küçük veya sıfır ağırlıklı bir son politika katmanı politika içi yöntemler için standart bir öneridir :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`. Politikanın sarkacı dengede tutabilmeden önce onu yukarı savurmayı öğrenmesi gerektiğinden sekizer epizotluk 300 güncelleme boyunca eğitiyoruz:

<!--en:8d9cf864-->
Getiriler $-1200$ yakınında başlar. Her çalıştırma sarkacı yukarı savurup dengede tutmayı öğrenir. On güncellemelik ortalaması kabaca 150 ila 300 güncellemeden, yani birkaç yüz bin ortam adımından sonra $-200$ eşiğinin üzerine çıkar ve en iyi düzeyi yaklaşık $-150$ ile $-200$ arasında kalır. Bir çalıştırma birkaç güncelleme boyunca birkaç yüz puan gerileyebilse de sonraki güncellemeler çoğunlukla bu düzeyin yakınında kalır. Çalıştırma boyunca $\sigma$ başlangıç değerinin yaklaşık yarısına düşer; bu da :exref:`ex_deep-rl-gaussian-score` alıştırmasının iyi bir eylem yakınında öngördüğü yöndür. Burada süre sınırı düzeltmesi önemlidir: her Pendulum epizodu kesilir ve düzeltme olmadığında çalıştırmalarımızdaki tohumların yalnızca yaklaşık yarısı aynı bütçe içinde $-200$ düzeyine ulaştı.

<!--en:c867eb8e-->
Bu kadar küçük bir görev için birkaç yüz bin adım çok fazla deneyim demektir. 1600 adımlık her yığın tek bir güncellemeyi sürer ve ardından atılır; üstelik ağırlıklar her eylemin değerine ilişkin öğrenilmiş bir tahminden değil tam getirilerden gelir. Yumuşak aktör-eleştirmen (:numref:`sec_sac`) aynı görevde yaklaşık 5000 ila 11 000 adım içinde $-200$ düzeyine ulaşır. Bir yöntemin her örnekten nasıl bu kadar daha fazlasını öğrenebileceği sorusunu :numref:`chap_deep_rl` ele alır.

<!--en:abbb9e5f-->
### Skor Fonksiyonu ve Yol Boyu Gradyanlar

<!--en:70f42736-->
Sürekli bir eylem, beklenen ödülün türevini almanın ikinci bir yoluna daha olanak tanır. Tek bir durumu, $a \sim \mathcal{N}(\mu, \sigma^2)$ Gauss politikasını ve türevlenebilir olduğu bilinen bir $Q(a)$ ödülünü ele alalım. $\mathbb{E}[Q(a)]$ beklentisinin $\mu$ parametresine göre gradyanının eşdeğer iki biçimi vardır:

<!--en:4cc68995-->
İlk eşitlik bu bölüm boyunca kullanılan skor fonksiyonu özdeşliğidir. İkincisi $a = \mu + \sigma z$ dönüşümünü yerine koyarak $\mu$ parametresini dağılımdan $Q$ içine taşır ve örneğin içinden türev alır. Buna *yol boyu* (pathwise) veya yeniden parametreleştirme gradyanı denir :cite:`Kingma.Welling.2014`; :numref:`fig_rl_score_vs_pathwise` her tahmin edicinin gradyanının nereden aktığını gösterir. Bilinen bir $Q$ ile her ikisi de yansızdır. Tam gradyanın $2$ olduğu $\mu = 0$ ve $\sigma = 0.5$ noktasında $Q(a) = -(a - 1)^2$ üzerinde gürültülerini karşılaştırıyoruz:

<!--en:6f749ca1-->
Her iki örnek ortalaması da $2$ değerine yakındır. Tek örneklik tam varyanslar skor fonksiyonu için $21.75$ ve yol boyu tahmin edici için $1.0$ olup aralarında yaklaşık yirmi kat oran vardır; üstelik $Q$ fonksiyonuna $10$ sabitini eklemek $Q$ skoru çarptığı için skor fonksiyonu varyansını $281.75$ düzeyine çıkarır. Yol boyu tahmin edici yalnızca $Q'$ türevine bağlı olduğundan sabit eklemek onu değiştirmez. :exref:`ex_deep-rl-score-pathwise-variance` alıştırması bu varyansları türetir; aradaki oran $Q$ fonksiyonuna, $\sigma$ değerine ve kayma miktarına bağlıdır. Daha düşük varyansın bedeli $Q$ fonksiyonuna eylemin türevlenebilir bir fonksiyonu olarak erişebilmektir. Uygulamada $Q$ öğrenilmiş bir $Q_w$ eleştirmenidir ve o zaman $\partial Q_w / \partial a$ eylem gradyanındaki hatası politika gradyanına yanlılık olarak girer.

<!--en:ac056aef-->
![Aynı gradyanın iki tahmin edicisi. (a) Skor fonksiyonu tahmin edicisi ortamı yalnızca döndürülen ödül üzerinden kullanır; dolayısıyla ortamın türevlenebilir olması gerekmez. (b) Yol boyu tahmin edici örneği burada öğrenilen tek bir $\sigma_\theta$ ile $a = \mu_\theta(s) + \sigma_\theta z$ biçiminde yazar ve $\partial Q_w / \partial a$ ile $\partial a / \partial \theta$ üzerinden türev alır. $Q_w$ eleştirmeni eylem cinsinden türevlenebilir olmalıdır. Tekrar oynatılan veriler üzerinde regresyonla eğitilebilir ve $\partial Q_w / \partial a$ türevindeki hatası gradyana yanlılık olarak yansır.](../img/mdl-rl-score-vs-pathwise.svg)

<!--en:793da22d-->
Yol boyu biçim aynı zamanda sürekli denetimin eylemler üzerinden maksimizasyon yapmaktan nasıl kaçındığını da açıklar. Değer tabanlı bir yöntem $\max_a Q(s, a)$ hesaplayarak hareket eder; bu işlem gölde dört eylem arasında bir tablo araması iken $a \in \mathbb{R}^d$ için her adımda bir optimizasyon problemidir. Belirlenimci politika gradyanı bunun yerine öğrenilmiş bir eleştirmen üzerinden $\partial Q_w / \partial a$ yönünü izleyerek yüksek değerli bir eylem üretmek üzere bir aktör ağını eğitir :cite:`Silver.Lever.Heess.ea.2014`.

<!--en:500cbf8b-->
## Durumlar Arasında Genelleme

<!--en:99aeec88-->
Giriş bölümü benzer durumlara benzer değerler veren bir fonksiyon istemişti. :eqref:`eq_deeprl_kernel`, tek bir gradyan adımının $k$ çekirdeğine göre durumlar arasında yayıldığını söyler. Şimdi CartPole görevini eğiten şekilde yeni kurulmuş bir değer ağı için bu yayılımı ölçüyoruz.

<!--en:d63ba7fb-->
### Durum Eşleşmesi Yoklaması

<!--en:fb4097c1-->
Yoklama, $[-1, 1]^4$ içindeki 256 rastgele durumdan birinde $\hat{V}$ tahminini mevcut tahmininin bir birim üzerindeki bir hedefe doğru tek bir gradyan adımıyla yükseltir ve 256 durumun tamamındaki değişimi kaydeder. Ardından aynı işlemi on altı elemanlı bir tablo için yapar. Her yoklama, tek adımın :eqref:`eq_deeprl_kernel` bağıntısını izlemesi için `opt_v` Adam optimize edicisini yalın SGD (`d2l.plain_sgd`, :numref:`sec_utils`) ile değiştirir; zira Adam her parametreyi kendi hareketli ölçeğiyle yeniden ölçeklerdi. `fit_value`, gradyanı yarım karesel hatanın iki katı olan ortalama karesel hatayı en aza indirdiğinden tablonun $0.25$ büyüklüğündeki adımı ilgili elemanını $0.5$ kadar hareket ettirir. Hücre diğer 255 yoklama durumunu dürtülen duruma olan uzaklıklarına göre sıralar:

<!--en:77095610-->
Dürtülen durum yükselir ve ona en yakın on yoklama durumu da neredeyse onun kadar, değişiminin %80 oranından fazla yükselir. Değişim uzaklıkla birlikte azalır ve en uzak yoklamalarda sıfıra yakın veya hafifçe negatiftir: bazı yoklama durumları ters yönde hareket eder. Tablo ise dürtülen elemanı $+0.50$ hareket ettirir ve başka hiçbir elemanı hareket ettirmez. En uzak yoklamaların ne kadar aşağı indiği ve kaç yoklamanın aşağı indiği ağın rastgele ilklemesine bağlıdır; şekil ise buna bağlı değildir. :numref:`fig_rl_table_vs_network` aynı karşıtlığı tek boyutlu bir durum üzerinde çizer.

<!--en:1529d9e0-->
![Tek bir değer güncellemesinin dokunduğu yerler. Tek boyutlu bir durum üzerindeki değer tahmini on altı elemanlı bir tablo ve 64 tanh birimli bir ağ olarak uydurulur; her biri işaretli $x_0$ durumundaki tahmininin bir birim üzerindeki hedefe doğru, $x_0$ noktasının $+0.50$ hareket etmesini sağlayacak biçimde seçilen $\eta_V$ adım büyüklüğüyle tek bir gradyan adımı atar. (a) Tablo tek bir elemanı hareket ettirir, başka hiçbir şeye dokunmaz. (b) Ağ tüm eğrisini hareket ettirir; çünkü her durumun tahmini $x_0$ durumununkilerle parametre paylaşır. (c) İki değişim yan yana. Birinci mertebede ağın değişimi $y$ hedefi için $\eta_V\,\big(y - \hat{V}(x_0)\big)\,k(x, x_0)$ olur; burada $k$, $x$ ve $x_0$ noktalarındaki parametre gradyanlarının iç çarpımıdır: $x_0$ çevresinde bir tümsek oluşturur, $x \approx 0.7$ ötesinde negatife döner ve uzak uçta $-0.20$ değerine ulaşır.](../img/mdl-rl-table-vs-network.svg)

<!--en:f9d95612-->
Pozitif tümsek genellemedir: bir durumdaki deneyim ona benzeyen durumlardaki tahminleri bilgilendirir ve bir ağın durum uzayını elle tasarlanmış bir bölümlemeye gerek duymadan CartPole görevinde öğrenmesinin nedeni budur. Negatif uzak alan ise girişimdir: durum uzayının bir bölgesini uydurmak yığının içermediği bölgelerdeki tahminleri değiştirir. İyi denge kuran bir CartPole politikası neredeyse dik durumlardan oluşan yığınlar toplar ve bunları uydurmak yığının hiç ziyaret etmediği büyük çubuk açılarındaki tahminleri hareket ettirir (:exref:`ex_deep-rl-tangent-kernel` alıştırması bunu adım adım izler). Bu tür değişimler, her güncelleme kendi yığınını iyi uydursa bile eğitim eğrisinin düşmesine yol açabilir.

<!--en:11872edd-->
### Monte Carlo Etmeninin Sınırları

<!--en:650e4767-->
Bu bölümdeki değer ağı, hedefin ağın kendi $\hat{V}(s_T)$ tahminini içerdiği süre sınırı kesmesi dışında gözlemlenen getirilere uydurulur. Kesmeden uzakta onu uydurmak sıradan regresyondur. Her adımda *özyükleme* (bootstrapping) yaparak bir sonraki durumdaki tahmini her hedefin içine koyan yöntemler bu özelliği kaybeder. Hedefleri her güncellemeyle hareket eder, güncelleme artık sabit bir amaç fonksiyonunun gradyanı olmaktan çıkar ve doğrusal olmayan yaklaşıklayıcılarla veya başka bir politikadan gelen verilerle yineleme ıraksayabilir :cite:`Tsitsiklis.VanRoy.1997`.

<!--en:cf70873e-->
Artık sürekli durumlar ve sürekli eylemler üzerinde REINFORCE tahmin edicisi, uydurulmuş bir temel çizgi ve süre sınırı düzeltmesiyle bir politika ağı eğitebiliyoruz. Etmenin hâlâ üç sınırı vardır. Hedefleri tam getiriler olduğu için her epizodun bitmesini bekler; :numref:`sec_actorcritic` daha erken öğrenmek için özyükleme yapar. Her yığını tek bir adım için kullanıp atar; :numref:`sec_ppo` bir yığını kontrollü birkaç adım boyunca yeniden kullanır ve :numref:`sec_dqn` eski geçişleri tekrar oynatır. Büyük bir hareket hem mevcut getiriyi hem de bir sonraki adımda toplanacak veriyi bozabileceği halde tek bir güncellemenin politikayı ne kadar uzağa taşıyacağını sınırlamaz. :numref:`chap_deep_rl` bu üç sınırı ve onlarla birlikte buradaki birkaç yüz bin adım ile yumuşak aktör-eleştirmenin on bin adımı arasındaki farkı ele alır.

<!--en:337022ac-->
## Yöntemlerin Haritası

<!--en:8ae0f72f-->
Bu bölüm ve bir sonraki bölüm pek çok yöntem sunar. Her birinin yerini iki soru belirler: neyi öğrenir ve güncellemesini hangi veri sürebilir? :numref:`fig_rl_roadmap` yöntemleri bu iki soruya göre düzenler.

<!--en:57bc259f-->
![Bu bölümün ve :numref:`chap_deep_rl` kapsamındaki yöntemlerin neyi öğrendiklerine ve güncellemelerini hangi verinin sürebildiğine göre düzenlenmiş görünümü. Düz çizgili kutular bu bölümün yöntemlerini tutar; kesikli kutular ve gri adlar :numref:`chap_deep_rl` kapsamına aittir. Davranış klonlama sabit bir gösterimler kümesinden öğrenirken, DAgger öğrenicinin uzman tarafından yeniden etiketlenen kendi durumlarından öğrenir; bu da onu politika içi sütununa yerleştirir. Değer yinelemesi politika dışı sütununda yer alır; çünkü güncellemesi herhangi bir politikanın verisini değil bilinen çekirdeği kullanır. Politika içi politika kutusundan çıkan ok, toplandıklarından bu yana politika değiştiği için düzeltme gerektiren yakın zamanlı yığınların yeniden kullanımını işaretler. Politika dışı sütunundaki öğrenilmiş model, etmenin kendi saklanan deneyimine uydurulur ve etmen onun içinde planlama yapar (:numref:`sec_model_based`).](../img/mdl-rl-roadmap.svg)

<!--en:30a34358-->
:numref:`tab_rl_map`, her iki bölümün algoritmalarını her birinin neyi tahmin ettiği, hangi veriyi kullanabildiği ve nerede tanıtıldığıyla birlikte listeler.

<!--en:67604796-->
:Bu iki bölümün algoritma haritası. "Şurada anılır" ifadesi bu kitabın açıkladığı ancak gerçekleştirmediği yöntemleri işaretler.

<!--en:20d47c76-->
| algoritma | neyi tahmin eder | güncellemeyi hangi veri sürebilir | nerede |

<!--en:caff372e-->
| değer yinelemesi, politika yinelemesi | Bellman operatörünü tarayarak tam olarak $V^*$; politika değerlendirmesiyle $V^\pi$ | hiçbiri: $P$ çekirdeğini ve $r$ ödülünü tüketir | :numref:`sec_valueiter` |

<!--en:f5870ab4-->
| davranış klonlama | gösterimler üzerinde çapraz entropiyle $\pi(a \mid s)$ | sabit bir uzman veri kümesi | :numref:`sec_imitation` |

<!--en:cd81608c-->
| DAgger | aynı uyum | öğrenicinin çağrı üzerine bir uzman tarafından yeniden etiketlenen kendi durumları | :numref:`sec_imitation` |

<!--en:895a3690-->
| LQR, iLQR, kayan ufuklu MPC | Riccati özyinelemesi aracılığıyla tam karesel kalan maliyet $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ ve doğrusal geri besleme $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ | hiçbiri: bilinen $f(\mathbf{x}, \mathbf{u})$ dinamiklerinin ve karesel maliyetin türevini alır | :numref:`sec_optimal_control` |

<!--en:7376b8a4-->
| Q-öğrenme (tablo tabanlı) | örneklenen geri aktarımlardan $Q^*$ | herhangi bir davranışın geçişleri (politika dışı) | :numref:`sec_qlearning` |

<!--en:e15e4375-->
| SARSA | keşif dahil davranışın kendi $Q$ fonksiyonu | kendi geçişleri (politika içi) | :numref:`sec_qlearning` |

<!--en:79ff0100-->
| belirlilik eşdeğerli planlama | örneklerden sayılan modelin $Q^*$ fonksiyonu | herhangi bir davranışın sayılmış geçişleri | :numref:`sec_qlearning` |

<!--en:c5669b93-->
| UCB, Thompson örneklemesi | kol ortalamaları artı belirsizlikleri | kendi çekişleri (çok kollu haydut) | :numref:`sec_exploration` |

<!--en:7f3a5650-->
| REINFORCE | skor fonksiyonuyla $\nabla_\theta J$ | yalnızca mevcut politikadan gelen taze yörüngeler | :numref:`sec_policygradient` |

<!--en:21691c52-->
| temel çizgili REINFORCE, RLOO | daha düşük varyansla aynı gradyan | mevcut politikadan gelen taze yörüngeler | :numref:`sec_baselines` |

<!--en:20083d19-->
| GRPO | grupla normalleştirilmiş avantajlar, değer ağı yok | istem başına taze gruplar, her biri birkaç kırpılmış adım boyunca yeniden kullanılır | ağırlıklar: :numref:`sec_baselines`; mekanizma: :numref:`sec_rl_sequences` |

<!--en:b814f7bc-->
| ağlar üzerinde öğrenilmiş temel çizgili REINFORCE | ağ olarak $\pi_\theta$ ve $\hat{V}$ | mevcut politikadan gelen taze yörüngeler | :numref:`sec_deeprl` |

<!--en:06547cc1-->
| aktör-eleştirmen (A2C) | $\pi_\theta$ artı özyüklemeli bir eleştirmen | taze, mevcut politikaya yakın yörüngeler | :numref:`sec_actorcritic` |

<!--en:3a8bba0e-->
| PPO | kırpılmış bir olasılık oranı altında $\pi_\theta$ | birkaç adım boyunca yeniden kullanılan tek bir yığın | :numref:`sec_ppo` |

<!--en:b8b95e96-->
| KL-düzenlileştirmeli politika optimizasyonu (RLHF'nin arkasındaki amaç fonksiyonu) | ödüle göre bir referanstan eğilmiş politika | öğrenilmiş bir ödülle puanlanan örneklemeler | :numref:`sec_regularized`; büyük ölçekte RLHF, konuyu daha derinlemesine ele alan Dil Modelleri kısmına bırakılmıştır |

<!--en:de6d416f-->
| DQN, çift DQN | bir ağ olarak $Q$ | eski deneyimlerden oluşan bir tekrar tamponu | :numref:`sec_dqn` |

<!--en:98732b82-->
| Rainbow | DQN artı ölçülen bileşenleri | bir tekrar tamponu | şurada anılır: :numref:`sec_deep_rl-further-reading` |

<!--en:461666ee-->
| DDPG, TD3 | bir eleştirmen ve onu maksimize etmek üzere eğitilen belirlenimci bir aktör | bir tekrar tamponu (politika dışı) | şurada anılır: :numref:`sec_sac` |

<!--en:19af135c-->
| SAC | ikiz yumuşak eleştirmenler ve ödül artı entropiyi maksimize eden stokastik sıkıştırılmış bir aktör | bir tekrar tamponu (politika dışı) | :numref:`sec_sac` |

<!--en:ef6cc582-->
| öğrenilmiş bir model içinde model öngörülü denetim; politikaya damıtılan arama | regresyonla uydurulan bir dinamik ve ödül modeli ve onun içinde aranan planlar | etmenin modele yeniden uydurulan kendi saklanan deneyimi | :numref:`sec_model_based` |

<!--en:55d843ff-->
| Dyna, MBPO | politika dışı bir öğrenici için ek geçişler hayal etmekte kullanılan aynı model | bir tekrar tamponu artı model örneklemeleri | şurada anılır: :numref:`sec_model_based` |

<!--en:c5c0534f-->
| kötümserlikle çevrim dışı Q-öğrenme, CQL | verinin seyrek olduğu yerlerde cezalandırılan $Q$ | sabit bir kaydedilmiş veri kümesi, hiç etkileşim yok | :numref:`sec_offline` |

<!--en:6862cb7e-->
| Decision Transformer | getiri koşullu bir dizi modeli | sabit bir kaydedilmiş veri kümesi | şurada anılır: :numref:`sec_offline` |

<!--en:3e447af2-->
| MuZero, Dreamer | içinde planlama yapmak veya hayal kurmak için ortamın öğrenilmiş bir modeli | model üzerinden tekrar oynatılan kendi etkileşimi | şurada anılır: :numref:`sec_deep_rl-further-reading` |

<!--en:553da28d-->
| DPO | doğrudan tercihlerden düzenlileştirilmiş en iyi çözüm | sabit bir tercih veri kümesi | :numref:`sec_rl_sequences`; büyük ölçekte tercih optimizasyonu, konuyu daha derinlemesine ele alan Dil Modelleri kısmına bırakılmıştır |

<!--en:30ac03ff-->
## Özet

<!--en:e121dd15-->
Sürekli durumlar üzerindeki bir tablo her ziyaret için ayrı bir satır gerektireceğinden politika ve değer tahmini birer ağa dönüşür; tablo, one-hot durumlar üzerindeki doğrusal bir ağın özel durumudur. Politika gradyanı türetimi yalnızca skora ihtiyaç duyduğundan, öğrenilmiş bir temel çizgiye sahip REINFORCE üç pratik eklemeyle ağlara taşınır: temel çizgi hedeflerini izleyebilecek kadar regresyon adımıyla oturtulur, ağırlıklar normalleştirilir ve süre sınırıyla kesilen epizotlar son durumlarının değeriyle özyüklenir. Bu döngünün çalıştırdığı güncelleme $J$ amacının yansız bir gradyanı değil adım başına vekil amaçtır ve kayıp değeri başarım hakkında hiçbir şey söylemez. Gauss politikası döngüyü sürekli bir torka genişletir ve onunla her Pendulum çalıştırması birkaç yüz bin adımın ardından yukarı savrulup dengede kalır. Tek bir güncelleme her durumdaki tahmini hareket ettirerek benzer durumları yükseltir ve uzak olanları düşürür. Etmen tüm epizotların bitmesini bekler, her yığını bir kez kullanır ve adımlarını sınırlamaz; :numref:`chap_deep_rl` tam buradan başlar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:bf1be588-->
1. **Süre sınırında iskontolama.** `train_reinforce` her yığındaki epizotların iskontosuz ortalama getirisini üretirken, güncellemesi her adımı $\gamma = 0.99$ değerindeki kalan ödül toplamıyla ağırlıklandırır. Her CartPole adımı $1$ ödül kazandırır ve ortam 500 adıma ulaşan her epizodu keser.
    1. Uzunluğu $T$ olan bir epizodun iskontolu getirisinin $(1 - \gamma^T)/(1 - \gamma)$ olduğunu gösterin ve bunu $T \in \{20, 100, 200, 500\}$ için hesaplayın. İskontosuz getiri ile iskontolu getirinin epizotları aynı sırada sıraladığı sonucuna varın. Bir epizot 200 adımdan 500 adıma uzadığında her biri kaç kat büyür?
    1. Süre sınırı düzeltmesi olmadan, sınıra ulaşan bir epizodun $t \in \{0, 400, 450, 490\}$ adımlarındaki kalan ödül toplamını $\hat{G}_t$ hesaplayın. Değer ağı yalnızca durumu görür ve başarılı bir epizodun sonlarındaki durumlar başlarındakilere benzer. Başarılı bir epizodun son adımlarının ağırlıkları hangi işarete sahip olma eğilimindedir ve politika güncellemesi bu adımlarda alınan eylemlere ne yapar?
    1. `train_reinforce` bu hedeflere `batch.truncation_bootstrap(gamma, ac.value_np)` değerini ekler. $\hat{V}$ ağının çubuğun dik olduğu her durumda $1/(1 - \gamma)$ tahmin ettiğini varsayın. Kesilen bir epizodun her adımının $y_t$ hedefinin, sınıra olan uzaklığı ne olursa olsun $1/(1 - \gamma)$ olduğunu gösterin. Çubuğun düşmesiyle sona eren bir epizodun hedefi neden sonuna doğru hâlâ küçülür ve bu neden doğrudur?
    1. Her Pendulum epizodu kesilirken CartPole üzerinde yalnızca başarılı epizotlar kesilir. Düzeltmeyi kaldırmanın Pendulum görevini neden CartPole görevinden çok daha fazla yavaşlattığını açıklamak için bunu kullanın.
   :exlabel:`ex_deep-rl-time-limit`

<!--en:e1c1382c-->
1. [code] **Gauss skoru.** `GaussianHead`, tek boyutlu bir eylemi $\mu$ ortalaması ve `log_std` olan logaritmik standart sapma $\ell = \log \sigma$ ile parametrelendirir. Örneklenen bir $a$ eylemi için $z = (a - \mu)/\sigma$ yazın.
    1. $\partial \log \pi / \partial \mu = z / \sigma$ ve $\partial \log \pi / \partial \ell = z^2 - 1$ olduğunu ve her ikisinin de politika altında sıfır ortalamaya sahip olduğunu gösterin.
    1. $Q$, ikinci türevi $Q''$ olan eylemin ikinci dereceden bir fonksiyonu olsun. $\mathbb{E}[z^4] = 3$ eşitliğini kullanarak $\mathbb{E}\big[Q(a)\,(z^2 - 1)\big] = \sigma^2 Q''$ olduğunu gösterin. Beklenen politika gradyanı adımı, $Q$ fonksiyonunun bir maksimumunun yakınında $\sigma$ değerini hangi yöne hareket ettirir? Bu durum, ortalaması en iyi eyleme yaklaşan bir politikanın keşfi için ne anlama gelir?
    1. Pendulum örneklenen her torku $[-2, 2]$ aralığına kırparken, `log_prob` kırpılmamış örneği skorlar. Skor fonksiyonu tahmininin kırpılmış ortamın getirisi için neden yansız kaldığını açıklayın.
    1. $\sigma$ değerinin duruma bağlı olması için `pendulum_agent` etmenini `GaussianPolicy(3, 1, state_std=True)` ile kurun ve Pendulum çalıştırmasında olduğu gibi `train_reinforce` ile üç rastgele tohum eğitin. Her 25 güncellemede bir, sarkık $(\cos\vartheta, \sin\vartheta, \dot{\vartheta}) = (-1, 0, 0)$ durumunda ve dik $(1, 0, 0)$ durumunda $\sigma$ değerini kaydedin. $\sigma$ önce nerede küçülür ve bu durum b şıkkıyla nasıl uyuşur? Getiri eğrisini `runs_p` ile karşılaştırın.

    *Richard S. Sutton ve Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Alıştırma 13.4'ten uyarlanmıştır.*
   :exlabel:`ex_deep-rl-gaussian-score`

<!--en:2a5a8454-->
1. [code] **Süreksiz ödüller.** :eqref:`eq_score_vs_pathwise` içindeki ikinci eşitlik $Q$ üzerinden türev alır. `g_score` ve `g_path` hesabında olduğu gibi $\mu = 0$ ve $\sigma = 0.5$ alın ve $a > 1$ için $Q(a) = 1$, aksi halde $Q(a) = 0$ eşik ödülünü seçin.
    1. Tam gradyanı $\nabla_\mu \mathbb{E}[Q(a)]$ hesaplayın. Yol boyu tahmin edici her örnek için ne döndürür? İkinci eşitliğin türetimindeki hangi adım başarısız olur?
    1. O hesaptaki `Q` fonksiyonunu $k \in \{1, 10, 100, 1000\}$ için düzgün basamak $Q_k(a) = 1 / \big(1 + e^{-k(a - 1)}\big)$ ile değiştirin ve hem `g_score` hem de `g_path` için ortalama ile varyansı kaydedin. Örnekler tek hassasiyetli olduğundan, $k \geq 100$ için $e^{-k(a - 1)}$ çarpanı en küçük örneklerde taşar ve formülün yazıldığı şekliyle türevi orada NaN olur; $Q_k$ fonksiyonunu sayısal olarak kararlı bir sigmoid ile gerçekleştirin. Her iki varyansı $k$'ye karşı çizin. Büyük $k$ değerlerinde hangi tahmin edici daha düşük varyansa sahiptir? `g_path` varyansının $Q_k'$ fonksiyonunun yüksekliği ve genişliği üzerinden $k$'ye nasıl bağlı olduğunu ve `g_score` varyansının $Q_k$ üzerinden $k$'ye nasıl bağlı olduğunu açıklayın.
    1. Pendulum örneklenen her torku $[-2, 2]$ aralığına kırpar. Kırpılmış tork üzerinden yapılan bir yol boyu tahmin bu aralığın dışındaki örneklerde ne döndürür? :exref:`ex_deep-rl-gaussian-score` c şıkkındaki skor fonksiyonu tahmini neden bu örnekleri kaybetmez?

<!--en:4fa94afd-->
1. **Vekil kayıp değeri.** `policy_step`, mevcut politikanın az önce topladığı yığın üzerinde :eqref:`eq_pg_surrogate_loss` vekil amacını hesaplar. `d2l.standardize` tarafından üretilen ağırlıklar yığının $N$ adımı üzerinde $0$ ortalamaya ve $1$ standart sapmaya sahiptir.
    1. $s$ yığın üzerindeki $\log \pi_\theta(a_t \mid s_t)$ değerlerinin standart sapması ve $c$ ağırlıklar ile bu log-olasılıklar arasındaki korelasyon katsayısı olmak üzere $L(\theta) = -s\, c$ olduğunu gösterin. Buradan $|L(\theta)| \leq s$ sonucuna varın.
    1. Tek eylem boyutlu `GaussianPolicy` için her ortalama ağı ve her $\sigma$ değerinde $s \approx 1/\sqrt{2}$ olduğunu gösterin. Bu durum Pendulum çalıştırmalarının politika kaybı için ne anlama gelir?
    1. Politika neredeyse belirlenimci hale gelirken CartPole üzerinde $s$ nasıl davranır? Bu durum eğitimin sonlarında $L$'nin değeri için ne anlama gelir?
   :exlabel:`ex_deep-rl-surrogate-value`

<!--en:96643939-->
1. [code] **Adam altında normalleştirme.** ● Yalın SGD altında ağırlıkları standart sapmalarına bölmek etkin öğrenme oranını değiştirir (:numref:`sec_baselines` içindeki alıştırma :exref:`ex_baselines-step-size-confound-quantified`). `train_reinforce` bunun yerine Adam ile güncelleme yapar. Her koordinat için adımı $-\eta\, \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon_0)$ şeklindedir; burada $\hat{m}_t$ ve $\hat{v}_t$, $\beta_1 = 0.9$ ve $\beta_2 = 0.999$ sönüm oranlarıyla $g_t$ gradyanının ve $g_t^2$ büyüklüğünün yanlılığı düzeltilmiş hareketli ortalamalarıdır.
    1. $\epsilon_0 = 0$ için her gradyanı aynı $c > 0$ sabitiyle çarpmanın her Adam adımını değiştirmeden bıraktığını gösterin.
    1. Şunu gösterin:

       $$\hat{v}_t = \frac{1 - \beta_2}{1 - \beta_2^t} \sum_{i=1}^{t} \beta_2^{t-i} g_i^2.$$

       Pendulum çalıştırmalarının uzunluğu olan $t = 300$ adımında en eski ve en yeni karesel gradyanın ağırlıkları kaç kat farklıdır? Bir koordinatın gradyanının sabit bir işareti koruduğunu ve 300 güncellemelik bir çalıştırmanın yarısında ölçek olarak onda birine düştüğünü varsayın. Çalıştırmanın sonundaki adım başlangıçtaki adımdan kaç kat daha küçüktür?
    1. `train_reinforce` içinde `d2l.standardize` merkezlemesini koruyun ama bölme işlemini kaldırın; böylece `A = G - ac.value_np(batch.obs)` olmak üzere ağırlıklar `A - A.mean()` olsun ve iki türev yalnızca ölçek bakımından farklılaşsın. Her yığının ağırlıklarının standart sapmasını kaydedin ve hem CartPole hem de Pendulum üzerinde her iki türevin üçer tohumunu eğitin. Her görevde ağırlıkların ölçeği nasıl evrilir? b şıkkı, bölmeyi kaldırmanın hangi görevde getiri eğrilerini daha fazla değiştireceğini öngörür?
   :exlabel:`ex_deep-rl-normalization-adam`

<!--en:f9ec0418-->
1. **Skor ve yol boyu varyans karşılaştırması.** ● `g_score` ve `g_path` örnekleri, $\mu = 0$ noktasında $Q(a) = -(a - 1)^2$ için :eqref:`eq_score_vs_pathwise` içindeki iki biçimi tahmin eder. $z \sim \mathcal{N}(0, 1)$ için $\mathbb{E}[z^4] = 3$ ve $\mathbb{E}[z^6] = 15$ değerlerini kullanın.
    1. Skor fonksiyonu tahmininin tek örnek varyansının $15\sigma^2 + 14 + 1/\sigma^2$ ve yol boyu tahminin varyansının $4\sigma^2$ olduğunu gösterin. Her ikisini de $\sigma = 0.5$ noktasında hesaplayın ve yazdırılan varyanslarla karşılaştırın.
    1. $Q$ fonksiyonuna bir $c$ sabiti eklemek, $b = -c$ temel çizgiyi çıkarmakla aynıdır. :numref:`sec_baselines` içindeki alıştırma :exref:`ex_baselines-optimal-constant-baseline` kapsamında verilen $b^*$ formülünde $a/\sigma^2$ skorunu kullanarak $b^* = -(1 + 3\sigma^2)$ ve en küçük skor fonksiyonu varyansının $6\sigma^2 + 8$ olduğunu gösterin. $c = 10$ için yazdırılan varyansı formülünüzle kontrol edin.
    1. $\sigma \to 0$ olsun. En iyi temel çizgi varken ve yokken iki varyans nasıl davranır? Skor fonksiyonu varyansının $8$ limitini $Q$ fonksiyonunun $\mu$ etrafındaki Taylor açılımı üzerinden açıklayın. İki tahmin ediciden hangisi belirlenimci bir aktör için kullanılabilir kalır?
   :exlabel:`ex_deep-rl-score-pathwise-variance`

<!--en:d347fef3-->
1. [code] **Teğet çekirdek.** ● `dV` ölçümü, `fit_value` fonksiyonunun tek bir yalın SGD adımıyla bir yoklama durumunda $\hat{V}$ değerini yükseltir. Değer ağının parametreleri için $w$ ve :eqref:`eq_deeprl_kernel` içinde olduğu gibi teğet çekirdeği için

   $$k(s, s') = \nabla_w \hat{V}(s)^\top \nabla_w \hat{V}(s')$$

   yazın.
    1. $\frac{1}{2}\big(y - \hat{V}(s_0)\big)^2$ üzerinde $\eta$ büyüklüğünde tek bir gradyan adımının $s$ durumundaki tahmini $\eta\, \big(y - \hat{V}(s_0)\big)\, k(s_0, s) + O(\eta^2)$ kadar değiştirdiğini gösterin. `fit_value` bunun yerine $\big(y - \hat{V}(s_0)\big)^2$ büyüklüğünü en aza indirir; öngörü nasıl değişir?
    1. Yeni oluşturulmuş bir `net_probe` için `S` içindeki 256 yoklama durumunda $\nabla_w \hat{V}$ gradyanlarını ve $s_0$ = `S[0]` için $k(s_0, s)$ çekirdek değerlerini hesaplayın. Adam olmadan $y = \hat{V}(s_0) + 1$ hedefine doğru $\eta = 10^{-3}$ ile tek bir yalın gradyan adımı atın ve her yoklama noktasında ölçülen değişimi öngörüyle karşılaştırın.
    1. $k(s_0, s) / k(s_0, s_0)$ oranını $\|s - s_0\|$ uzaklığına karşı çizin. Kaç yoklama noktası negatif bir çekirdek değerine sahiptir ve bu sayı hücrenin aşağı hareket ettiğini bildirdiği yoklama noktalarının sayısıyla nasıl karşılaştırılır?
    1. İyi denge kuran bir CartPole politikası çoğunlukla dikeye yakın durumlardan oluşan yığınlar toplar. Böyle bir yığını oturtmanın, yığının hiç içermediği büyük çubuk açılarında değer tahminini ve politikayı nasıl değiştirdiğini açıklamak için çekirdeği kullanın. Bu değişim neden söz konusu açılarda politikayı daha kötü hale getirebilir?
   :exlabel:`ex_deep-rl-tangent-kernel`

<!--en:504906ed-->
[Tartışmalar](https://d2l.discourse.group/t/36800)

<!--en:3120a937-->
Pekiştirmeli Öğrenmede Fonksiyon Yaklaşıklaması<br>**one-hot doğrusal ağlar olarak tablolar · sinirsel teğet çekirdeği · ActorCritic MLP'leri · kesme özyüklemesi · Gauss politikaları · skor ve yol boyu gradyanlar**

<!--en:f4dbbc9d-->
::: {.slide title="Sürekli Denetim Neden Fonksiyon Yaklaşıklaması Gerektirir?"}

<!--en:b0445376-->
[Motivasyon ve Zihinsel Model]{.kicker}

<!--en:2e9e7f94-->
- **`CartPole-v1` üzerinde sıfır durum tekrarı:** $\mathbf{s}_t = (x_t, \dot{x}_t, \vartheta_t, \dot{\vartheta}_t)^\top \in \mathbb{R}^4$ sürekli olduğundan bir etmen $1{,}000$ epizot boyunca bire bir aynı durum vektörünü iki kez asla ziyaret etmez.

<!--en:f5f8c63e-->
- **Paylaşımlı ağırlıklı genelleme:** Bir arama tablosu $\vartheta$ noktasındaki bir güncellemeden $\vartheta + 10^{-4}$ noktasında hiçbir şey öğrenmezken, bir sinir ağı $\theta$ ağırlıklarını tüm durum uzayı boyunca paylaşır.

<!--en:4b4d4682-->
::: {.slide title="One-Hot Doğrusal Ağlar Olarak Tablolar ve Teğet Çekirdeği"}

<!--en:d055dc30-->
[Tek Bir Güncelleme Durumlar Arasında Nasıl Yayılır?]{.kicker}

<!--en:5596b72b-->
- **Tablo yalıtımı ($k(s, s_0) = \mathbf{1}(s = s_0)$):** $\nabla_w \hat{V}_w(s) = \mathbf{e}_s$ one-hot öznitelikleri ziyaret edilmeyen her durumu dokunulmadan bırakır.

<!--en:d61236e9-->
- **Sinirsel eşleşme ($k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$):** Yakın $s \approx s_0$ durumları için pozitiftir (genelleme özelliği), ancak uzak durumlarda sıfırdan farklı veya negatiftir (girişim).

<!--en:62573b8e-->
::: {.slide title="ActorCritic Kapsayıcısı ve Tanh MLP'leri"}

<!--en:5680b301-->
[Politika ve Değer Tablolarını Ağlarla Değiştirme]{.kicker}

<!--en:14863a98-->
- **Ayrı 64 birimli `tanh` MLP'leri:** `ActorCritic`, bir aktör ağını (`opt_pi`) bir eleştirmen temel çizgi ağıyla (`opt_v`) eşleştirir.

<!--en:ba6f27d0-->
- **Neden `tanh` aktivasyonları:** Düzgün aktivasyon yüzeyleri düşük boyutlu politika içi denetim kıyaslamalarında ReLU'yu geride bırakır (Andrychowicz vd., 2021).

<!--en:0fcd1bc1-->
::: {.slide title="Yığın Başına Çok Adımlı Değer Regresyonu"}

<!--en:d5fa5963-->
[Eleştirmen Temel Çizgisini Doğru Tutma]{.kicker}

<!--en:4b55998c-->
Yerinde yapılan tablo güncellemesinin ($\eta_V = 0.1$) aksine bir değer ağı $y_t \sim 100$ hedeflerini $10^{-2}$ büyüklüğündeki Adam adımlarıyla uydurur:

<!--en:99050266-->
- **Yığın başına 1 gradyan adımı neden geride kalır:** Pendulum görevinde yığın başına `num_steps=1` almak getiri varyansının ($1 - \textrm{Var}(y - \hat{V})/\textrm{Var}(y)$) yalnızca $40\%$–$80\%$ kadarını açıklayarak politika ağırlıklarında büyük gürültü bırakır; `num_steps=40` ise açıklanan varyansı $\approx 99\%$ düzeyine çıkarır.

<!--en:6bbae790-->
::: {.slide title="Süre Sınırı Kesmelerinde Özyükleme"}

<!--en:b89031a5-->
[Uzun Epizotlarda Yapay Cezaları Önleme]{.kicker}

<!--en:d0e01247-->
- **CartPole ($\gamma = 0.99$) üzerinde sayısal şiddet:** 500 adımlık başarılı bir epizodun $t = 490$ adımında ($\hat{V} \approx 100$), özyüklemesiz $\hat{G}_{490} \approx 9.6$ değeri $-90.4$ avantaj vererek dengeli oyunu cezalandırır.

<!--en:76d2bffe-->
::: {.slide title="Sinirsel REINFORCE Eğitim Döngüsü"}

<!--en:22709e19-->
[Açılımları, Kesme Özyüklemesini ve Değer Regresyonunu Birleştirme]{.kicker}

<!--en:34477627-->
`train_reinforce` güncelleme başına 8 epizot toplar, `reward_to_go` değerine `truncation_bootstrap` ekler, ampirik $y_t - \hat{V}_w(s_t)$ avantajlarını standartlaştırır, aktörü bir kez günceller ve eleştirmeni 40 adım boyunca uydurur:

<!--en:9b1bb91c-->
- **Tam $\nabla_\theta J$ gradyanından dört pratik sapma:** (1) $\gamma^t$ çarpanını düşürmek tüm adımları eşit ağırlıklandırır; (2) $s_T$ özyüklemesi kesme noktalarında eleştirmen yanlılığı katar; (3) yığın merkezlemesi örnekleri birbirine bağlar ve (4) yığın $\sigma$ değeri ile $N$ sayısına bölmek Adam'ın koordinat normalleştirmesinden önce gradyanları yeniden ölçekler.

<!--en:7d327804-->
::: {.slide title="CartPole Üzerinde Öğrenilmiş Temel Çizgili REINFORCE"}

<!--en:ed5fad26-->
[500 Adımlık Tavana Ulaşma]{.kicker}

<!--en:8d42676d-->
`CartPole-v1` üzerinde $\gamma = 0.99$ (etkin ufuk 100 adım) ile 3 `ActorCritic.mlp(4, 2)` tohumunu eğitmek görevi 50 güncelleme ($\approx 120{,}000$ ortam adımı) içinde çözer:

<!--en:f7c56124-->
- **Rastgele oyundan hızlı tırmanış:** Eğitilmemiş MLP'ler çubuğu $\approx 20$ adımdan sonra düşürür; 3 tohumun tamamı 50. güncellemeye kadar $500$ adımlık tavana ulaşır.

<!--en:67e97ec8-->
- **Kesme özyüklemesinin rolü:** `truncation_bootstrap` olmadığında başarılı yörüngeler kendi son adımlarını cezalandırdığı için geç güncellemeler sık sık $500$ değerinin altına düşer.

<!--en:aaa9e489-->
::: {.slide title="Vekil Politika Kaybının Değeri Neden Bilgi Vermez?"}

<!--en:6b4df173-->
[Pekiştirmeli Öğrenme Eğitimini Doğru İzleme]{.kicker}

<!--en:431f790d-->
Derin öğrenme çerçeveleri $\tilde{w}_t$ koparılmış halde skaler **vekil kayıp** $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$ ifadesinin türevini alarak politika gradyanını hesaplar:

<!--en:80f5616d-->
- **Gradyan uyuşur, skaler değer uyuşmaz:** CartPole getirisi $20$ düzeyinden $500$ düzeyine tırmanırken standartlaştırılmış $\tilde{w}_t$ ağırlıkları $0$ ortalamaya ve birim varyansa sahip olduğu için $L(\theta)$ değeri $-0.05$ civarında gezinir.

<!--en:cb27c277-->
- **Hata ayıklama kuralı:** Her zaman epizot getirilerini, değerin açıklanan varyansını ve politika entropisini izleyin; $L(\theta)$ fonksiyonunun skaler değerini asla izlemeyin.

<!--en:0a594cb1-->
::: {.slide title="Sürekli Eylemler: Gauss Politikası"}

<!--en:25522586-->
[Gerçel Değerli Torkları Parametreleştirme]{.kicker}

<!--en:2fec61b0-->
Sürekli denetim (`Pendulum-v1`, $u \in [-2, 2]$ torku) için `GaussianPolicy`, bir MLP ortalama başlığı $\mu_\theta(s)$ ve öğrenilebilir bir log-standart sapma parametresi $\log\sigma$ kullanarak $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$ dağılımını modeller:

<!--en:b03d695d-->
burada $z = (a - \mu_\theta(s))/\sigma$ olarak tanımlanır.

<!--en:7a73b2f1-->
- **$\mu$ ve $\sigma$ nasıl uyum sağlar:** Pozitif bir avantaj ağırlığı $\tilde{w}_t > 0$, ortalamayı $\mu_\theta(s)$ değerini $a_t$ yönüne çeker ($z/\sigma$ üzerinden), $|z| > 1$ olan bir aykırı örnek başarılı olduğunda $\sigma$ yayılımını genişletir ve ortalamaya yakın $|z| < 1$ eylemleri başarılı olduğunda $\sigma$ yayılımını daraltır.

<!--en:487644cf-->
::: {.slide title="Sinirsel REINFORCE ile Sarkacı Yukarı Savurma"}

<!--en:1a97dd48-->
[Sıfır Ortalamalı İlkleme ve Örneklem Karmaşıklığı]{.kicker}

<!--en:973394ea-->
`Pendulum-v1` üzerinde `GaussianPolicy(3, 1, zero_mean=True)` modelini 8 epizotluk 300 güncelleme ($480{,}000$ toplam adım) boyunca eğitmek tüm tohumlarda sarkacı yukarı savurur ve dengede tutar:

<!--en:f8c4990f-->
- **`zero_mean=True` neden önemlidir:** Son ortalama katmanını sıfırla ilklemek ($\mu_0(s) = 0, \sigma_0 = 1$), erken torkların ödül geri bildiriminin kaybolduğu $[-2, 2]$ kırpma sınırlarını doyuma ulaştırmasını önler.

<!--en:d3fbf1b9-->
- **§{sec_optimal_control} ve §{sec_sac} karşısında yüksek politika içi örnek maliyeti:** §{sec_optimal_control} içindeki (bilinen fizik denklemlerinin doğrudan türevini alan) iLQR planlayıcısının aksine, modelsiz REINFORCE yalnızca $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ trigonometrik gözlemlerinden ve skaler ödüllerden öğrenir; §{sec_optimal_control} içindeki $-200$ dengeleme eşiğinin üzerine çıkmak için $150$–$300$ güncellemeye ($\sim 300{,}000$ adıma) ihtiyaç duyarken, politika dışı SAC (§{sec_sac}) aynı görevi $5{,}000$–$11{,}000$ adımda çözecektir.

<!--en:e0f3214b-->
::: {.slide title="Skor Fonksiyonu ve Yol Boyu Eylem Gradyanları"}

<!--en:9c4c2a98-->
[Sürekli Eylemler Üzerinden Türev Almanın İki Yolu]{.kicker}

<!--en:3e5e5320-->
Getiri veya $Q(a)$ eleştirmeni $z \sim \mathcal{N}(0, 1)$ olmak üzere sürekli bir $a = \mu + \sigma z$ eyleminin türevlenebilir bir fonksiyonu olduğunda, skor fonksiyonu gradyanını **yol boyu gradyan** (Kingma ve Welling, 2014) ile karşılaştırabiliriz:

<!--en:f09bbd6c-->
- **20× daha düşük varyans ve öteleme değişmezliği:** $\mu = 0, \sigma = 0.5$ noktasında $Q(a) = -(a-1)^2$ üzerinde yol boyu tahmin edici, skor fonksiyonunun $21.5$ varyansına (tam değer: $21.75$) karşılık $1.00$ varyansa sahiptir ve $Q(a)$ fonksiyonuna $+10$ eklenmesine karşı tamamen değişmezdir (bu ekleme skor fonksiyonu varyansını $281$ düzeyine şişirir).

<!--en:4059089b-->
::: {.slide title="Bilgi Akışı: Skor Fonksiyonu ve Yol Boyu Eleştirmen"}

<!--en:5f909a7c-->
[Kara Kutu Ödüller ile Eleştirmen Yanlılığı Arasındaki Ödünleşim]{.kicker}

<!--en:6bf6657d-->
Hesaplama çizgelerini karşılaştırmak, politika içi REINFORCE'un neden skor fonksiyonunu kullandığını, politika dışı sürekli aktör-eleştirmenlerin (DDPG, TD3, SAC) ise neden yol boyu gradyanları kullandığını gösterir:

<!--en:8874e5b1-->
- **Skor fonksiyonu (a):** Ortamı skaler $R$ sayıları döndüren türevlenemez bir kara kutu olarak ele alır; böylece bir eleştirmenin eğiminden kaynaklanan yanlılık olmaksızın ayrık eylemler ve bilinmeyen dinamikler için çalışır.

<!--en:9093c6c4-->
- **Yol boyu gradyan (b):** Öğrenilmiş bir sinirsel $Q_w(s, a)$ eleştirmeni üzerinden $\partial Q_w / \partial a \cdot \partial a / \partial \theta$ türevini alır; muazzam varyans azalması karşılığında $\partial Q_w / \partial a$ içindeki hatalara duyarlılığı kabul eder.

<!--en:3c9642fd-->
::: {.slide title="Teğet Çekirdeği Aracılığıyla Durum Eşleşmesini Ölçme"}

<!--en:6ef0380c-->
[Bir Değer MLP'sinde Genelleme ve Girişim]{.kicker}

<!--en:ff11e719-->
Tek bir $s_0 \in [-1, 1]^4$ durumunda $\hat{V}_w(s_0)$ değerini $+0.50$ yükseltmek için tek bir yalın SGD adımı uygulamak, 64 birimli `tanh` MLP'sinin Öklid uzaklığı $\|s - s_0\|$ değerine göre sıralanmış diğer 255 rastgele durumu nasıl hareket ettirdiğini ölçer:

<!--en:16c22031-->
- **Yerel genelleme ve uzak alan kayması:** $\mathbb{R}^4$ içindeki en yakın 10 durum $+0.43$ ile $+0.49$ arasında yükselirken ($s_0$ noktasındaki $+0.49$ ila $+0.55$ hareketinin yaklaşık $90\%$ kadarı), en uzak 10 durum hafifçe negatife kayar ($-0.01$ ila $-0.06$; $255$ durumdan $6$–$15$ tanesi *aşağı* hareket eder); buna karşılık arama tablosu $s_0$ noktasında $+0.50$, diğer her yerde ise $0.000000$ hareket eder.

<!--en:bf381d44-->
::: {.slide title="Tablo Yalıtımı ile Ağ Eşleşmesini Görselleştirme"}

<!--en:71a8d2a0-->
[Fonksiyon Yaklaşıklamasının İki Ucu Keskin Kılıcı]{.kicker}

<!--en:2f69fceb-->
$x_0$ noktasında tek bir $+0.50$ güncellemesinden önce ve sonra değer fonksiyonunun 1B dilimini çizmek, sinirsel pekiştirmeli öğrenmenin neden hem güçlü hem de kırılgan olduğunu gösterir:

<!--en:0eb726c9-->
- **Genelleme ($x_0$ çevresindeki pozitif tümsek):** $x_0$ noktasındaki deneyim, yakın durumları onları hiç ziyaret etmeden anında bilgilendirir.

<!--en:527fd6a1-->
- **Girişim ve ölümcül üçlü:** Dik CartPole durumlarından oluşan yığınları uydurmak büyük eğim açılarında $\hat{V}_w(s)$ değerini değiştirir; bu durum özyükleme ve politika dışı veriyle birleştiğinde (§{sec_dqn} içindeki **ölümcül üçlü**; Tsitsiklis ve Van Roy, 1997 bu ıraksamayı göstermiştir), küresel parametre eşleşmesi özyüklemeli değer öğrenmesini ıraksatabilir.

<!--en:787fd309-->
::: {.slide title="Sentez: §{num:chap_reinforcement_learning} ve §{num:chap_deep_rl} Yol Haritası"}

<!--en:d9b3ea77-->
[Her Yöntemin Neyi Öğrendiği ve Hangi Veriyi Tükettiği]{.kicker}

<!--en:dd11e162-->
§{num:chap_reinforcement_learning} ve §{num:chap_deep_rl} boyunca ele alınan her algoritma iki eksene göre konumlanır: **hangi nesneyi parametreleştirdiği** (değer, politika veya dinamik modeli) ve **güncellemesini hangi veri dağılımının sürdüğü**:

<!--en:cba37c25-->
- **Düz çizgili kutular (§{num:chap_reinforcement_learning}):** $P$ üzerinde tam dinamik programlama, tablo tabanlı TD (Q-öğrenme/SARSA), çok kollu haydutlar (UCB/Thompson), taklit (BC/DAgger), en iyi denetim (LQR/iLQR/MPC) ve politika içi Monte Carlo politika gradyanları (REINFORCE/RLOO/GRPO).

<!--en:906c2821-->
- **Kesikli kutular (§{num:chap_deep_rl}):** Özyüklemeli aktör-eleştirmenler (A2C), kırpılmış yığın yeniden kullanımı (PPO), tekrar tamponlu değer ağları (DQN, SAC), öğrenilmiş dinamik modelleri ve kötümser çevrim dışı pekiştirmeli öğrenme.

<!--en:b54c51ac-->
::: {.slide title="Kavram Kontrolü: Pekiştirmeli Öğrenmede Fonksiyon Yaklaşıklaması"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:dc750f4d-->
Süre sınırı özyüklemesi, Gauss skorları ve yol boyu gradyanlar konusundaki anlayışınızı sınayın:

<!--en:e4355598-->
1. **Kesme özyüklemesi:** Tüm dik durumlar için $\hat{V}_w(s) \approx 100$ olan 500 adımlık bir CartPole epizodunun ($\gamma = 0.99$) $t = 490$ adımında özyüklemesiz kalan ödül $\hat{G}_{490}$ nedir ve özyüklemeli hedef $y_{490}$ nedir?

<!--en:005d1068-->
2. **Gauss keşif sönümü:** $\partial_{\log\sigma} \log \pi_\theta(a \mid s) = z^2 - 1$ Gauss skoru altında, ortalama ağı $\mu_\theta(s)$ en iyi eylem $a^*(s)$ değerine yakınsadıkça $\sigma$ neden kendiliğinden küçülür?

<!--en:c9c052eb-->
3. **Süreksiz ödüllerde skor ve yol boyu tahmin edicileri:** Bir doğrulayıcı $Q(a) = \mathbf{1}(a > 1)$ basamak fonksiyonu ödülü ödüyorsa $\mathbb{E}[Q'(\mu + \sigma z)]$ yol boyu tahmin edicisi hangi gradyanı döndürür ve skor fonksiyonu tahmin edicisi neden hâlâ çalışır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:ff5d2be7-->
1. Özyükleme olmadan $\hat{G}_{490} = \sum_{k=0}^9 0.99^k = (1 - 0.99^{10})/0.01 \approx 9.56$ olur ve $9.56 - 100 = -90.44$ biçiminde yanlış bir negatif avantaj verir. $\gamma^{10}\hat{V}_w(s_{500}) = 0.99^{10}(100) \approx 90.44$ eklemek $y_{490} \approx 100.0$ değerini ve sıfır avantajı geri kazandırır.

<!--en:709ee633-->
2. $\mu_\theta(s) \approx a^*(s)$ olduğunda ortalamaya yakın örnekler ($|z| < 1$, yani $z^2 - 1 < 0$) en yüksek getiriye ulaşır ve pozitif avantaj ağırlıkları $\tilde{w}_t > 0$ alır; uzak örnekler ($|z| > 1$) ise negatif ağırlıklar alır ve her iki durum da $\log\sigma$ değerini aşağı iter.

<!--en:d364c075-->
3. $a = 1$ sıçraması dışında her yerde $Q'(a) = 0$ olduğundan yol boyu tahmin edici her örnek için $0$ döndürür ve tamamen başarısız olur; skor fonksiyonu tahmin edicisi ise $Q(a)$ yerine $\log \pi_\theta(a)$ ifadesinin türevini alır ve süreksiz ödüller için yansız kalır.

<!--en:0158bb90-->
::: {.slide title="Özet: Tablo Tabanlı Pekiştirmeli Öğrenmeden Fonksiyon Yaklaşıklamasına"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:bf227398-->
| Bileşen | Matematiksel biçim | Amaç ve sistem davranışı |

<!--en:76f449c9-->
| **Teğet çekirdeği** | $k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$ | $s_0$ noktasındaki bir adımın yakın $s$ durumlarına nasıl genellendiğini ve uzakta nasıl girişim yaptığını yönetir |

<!--en:c7c46193-->
| **Kesme özyüklemesi** | $y_t = \hat{G}_t + (1 - \textrm{term}_T)\gamma^{T-t}\hat{V}_w(s_T)$ | Bir epizot süre sınırına çarptığında kaydedilmemiş gelecek değerini geri kazandırır |

<!--en:e9e5ab22-->
| **Vekil kayıp** | $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$ | Otomatik türev alma aracılığıyla $-\hat{g}$ üretir; skaler değeri $-s_{\log\pi}\textrm{corr}$ getiriyi izlemez |

<!--en:d275f775-->
| **Gauss politikası** | $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$ | Sürekli eylemleri $\partial_\mu \log\pi = z/\sigma$ ve $\partial_{\log\sigma}\log\pi = z^2 - 1$ ile puanlar |

<!--en:687ab006-->
| **Yol boyu gradyan** | $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}_{z \sim \mathcal{N}(0, 1)}[Q'(\mu + \sigma z)]$ | Skor fonksiyonundan $20\times$ daha düşük varyanslıdır, ancak türevlenebilir bir $Q_w$ eleştirmeni gerektirir |
