<!--en:01465484-->
# Öğrenilmiş Modeller ve Planlama

<!--en:8c8a5af5-->
Yumuşak aktör-eleştirmen birkaç bin geçişin ardından sarkacı yukarı savurdu ve her geçişi aynı biçimde kullandı: bir ödül artı bir sonraki durumun iskonto edilmiş değerinden oluşan tek bir eleştirmen regresyonu hedefi olarak. Oysa bir geçiş bundan fazlasını kaydeder. Sarkacın belirli bir tork altında nasıl hareket ettiğini gösterir ve bu hareketin ardındaki fizik her ziyarette aynıdır. Salıncakta birkaç kez itilmiş bir çocuk, bir an sonra salıncağın nerede olacağını ve daha yükseğe çıkarmak için ne kadar sert itmek gerektiğini söyleyebilir. Bir etmen birkaç yüz adımdan sarkacın fiziğini öğrenip hiçbir eleştirmen ve hiçbir politika olmaksızın yukarı çıkış yolunu planlayabilir mi?

<!--en:7dc05427-->
:numref:`sec_qlearning` bunu göl üzerinde yapmıştı. Gördüğü geçişleri sayarak tahmini bir model oluşturdu ve bu tahmini tam kabul ederek üzerinde değer yinelemesi çalıştırdı. :numref:`sec_optimal_control`, iLQR içinde bilinen fiziğin türevini alarak ve kayan ufuklu model öngörülü denetim (Model Predictive Control, MPC) ile her adımda yeniden planlayarak Pendulum'un sürekli durumları üzerinde planlama yaptı. Fizik bilinmediğinde Pendulum'un sürekli durumları sayılamaz; bu yüzden saymanın yerini regresyon alır: bir ağ, mevcut durum ve torktan bir sonraki durumu ve ödülü tahmin etmeyi öğrenir. Değer yinelemesinin veya iLQR'nin yerini ise kayan ufuklu arama alır: etmen öğrenilmiş modelin içinde pek çok tork dizisini dener ve en iyisinin ilk torkunu uygular. Sutton'ın Dyna mimarisi 1990 yılında öğrenilmiş bir modeli planlamayla birleştirdi :cite:`Sutton.1990` ve bu biçimde aranan sinir ağı modelleri birkaç dakikalık deneyimle benzetim robotlarını denetler :cite:`Nagabandi.Kahn.Fearing.ea.2018`.

<!--en:ae482f38-->
Bir model, etmenin deneyim yerine hesaplama kullanmasına olanak tanır: her gerçek adımı binlerce hayali adım izleyebilir. Arama ayrıca bir politikanın önerdiği yerden başlayıp bulduğu sonucu politikaya geri öğretebilir. AlphaZero ve MuZero bu yolla masa oyunlarını insan gücünün ötesinde oynamayı öğrendi :cite:`Silver.Hubert.Schrittwieser.ea.2018,Schrittwieser.Antonoglou.Hubert.ea.2020`; öğrenilmiş bir politikanın yönlendirdiği arama, dil modellerinin test zamanında ek hesaplama harcamasının da yollarından biridir. Bu bölümde tek bir rastgele epizottan Pendulum modelini uyumlandırıyor, bir plan boyunca hatalarının nasıl büyüdüğünü ölçüyor, onunla planlama yapıyor ve aramayı daha iyi bir politikaya dönüştürüyoruz. Tek bir soru bölüm boyunca bizimle kalır: bir modele kendi verilerinden ne kadar uzakta güvenilebilir?

<!--en:b0da4cc8-->
## Veriden Dinamik Modeli Öğrenme

<!--en:150b2515-->
### Sayma Yerine Regresyon

<!--en:451c1594-->
Pendulum (`Pendulum-v1`), :numref:`sec_optimal_control` içinde bilinen fiziğiyle tanıtılan ve :numref:`sec_deeprl` ile :numref:`sec_sac` içinde modelsiz ele alınan sürekli denetim kıyaslama görevidir. Motorlu bir milin ucundan bir sarkaç sarkar; durum $\vartheta$ dikey konumdan ölçülen açı olmak üzere $s = (\cos\vartheta, \sin\vartheta, \dot\vartheta)$ vektörüdür, eylem ise $a \in [-2, 2]$ aralığındaki torktur. Her adım, $\vartheta$ açısı $[-\pi, \pi]$ aralığına sarılmış olmak üzere $-(\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,a^2)$ ödülünü verir ve bir epizot 200 adım sürer. En altta hareketsiz sarkan bir sarkaç adım başına $\pi^2 \approx 9.9$, epizot başına yaklaşık $2{,}000$ kaybeder; rastgele torklar yaklaşık $900$ ila $1{,}700$ kaybeder; sarkacı yukarı savurup dengede tutan bir denetleyici ise nereden başladığına bağlı olarak sıfır ile birkaç yüz arasında kaybederek :numref:`sec_optimal_control` ve :numref:`sec_deeprl` içindeki $-200$ eşiğini geçer.

<!--en:fa3f4188-->
Ortamın bir *modeli*, ortamın ne yapacağını tahmin eder. Bir durumu ve bir eylemi tahmini bir sonraki duruma ve ödüle eşleyen $\phi$ parametreli ağı $\hat f_\phi$ ile gösteriyoruz:

<!--en:95d23be1-->
Gölde model bir frekanslar tablosuydu ve her eleman yalnızca kendi durum-eylem çiftine yapılan ziyaretlerden tahmin ediliyordu. Bir ağ ise parametrelerini durumlar arasında paylaşır; böylece bir açıdaki geçiş modele yakın açılar hakkında da bilgi öğretir. Modeli saklanan $(s_i, a_i, r_i, s'_i)$ geçişleri üzerinde en küçük karelerle uyumlandırıyoruz:

<!--en:44ff6cca-->
Bu uyum modelden saklanan her geçişin kaydedilmiş sonraki durumunu ve ödülünü yeniden üretmesini ister. Ağ yerine bir tablo olsaydı her çiftteki en küçükleyici orada gözlemlenen sonuçların ortalaması, yani ortalamasına indirgenmiş :numref:`sec_qlearning` sayım modeli olurdu. Pendulum belirlenimci olduğundan ortalama sonuç doğrudan sonucun kendisidir. Stokastik bir ortam ise gölde sayımların sağladığı gibi sonraki durumların tüm dağılımını temsil eden bir modele ihtiyaç duyardı.

<!--en:bfa29d98-->
İki tercih regresyonu kolaylaştırır. Ağ doğrudan $s'$ durumunu değil $s' - s$ durum değişimini tahmin eder; çünkü 0.05 saniyelik tek bir adımda sarkaç çok az hareket eder ve öğrenilmeye değer kısım bu değişimdir. Ayrıca her girdi ve hedef koordinatı saklanan veriler üzerinden sıfır ortalama ve birim varyansa standartlaştırılır; çünkü koordinatlar farklı ölçeklerde yaşar: kosinüs ve sinüs $[-1, 1]$, açısal hız $[-8, 8]$ ve ödül yaklaşık $[-16, 0]$ aralığındadır. Standartlaştırma olmasaydı en küçük kareler çoğunlukla ödülü uyumlandırırdı.

<!--en:5624b82a-->
Önce tüm bölümün ayarları gelir: $c = 2$ tork sınırı, bir planın $n = 25$ derinliği, aramanın denediği aday plan sayısı, modelin her uyumlandırmasındaki Adam adımı sayısı, tohum sayısı ve testimizin başlangıç durumlarını sabitleyen tohum.

<!--en:e857c11e-->
Veriler tam epizotlardan gelir. `run_episode`, tek bir çağrının bir denetleyiciyi on başlangıç durumundan aynı anda çalıştırabilmesi için Pendulum'un birkaç kopyasını eşzamanlı ilerleten gymnasium kapsayıcısı olan bir *vektör ortamında* çalışır. Bir denetleyici, gözlem yığınından eylem yığınına giden herhangi bir fonksiyondur ve `random_controller` tekdüze rastgele torklar çeken bir denetleyici döndürür. `score` bir denetleyiciyi on sabit başlangıçtan (1000 ile 1009 arasındaki ortam tohumlarının başlangıçlarından) bir epizot boyunca çalıştırıp ortalama getiriyi döndürür; bu bölümdeki her denetleyici için kullanılan test budur. Geçişler, kayan noktalı eylem sütununa sahip :numref:`sec_sac` tekrar tamponu olan `d2l.ReplayBufferC` içine gider. Burada tampon yalnızca bir dizi deposu işlevi görür; ondan hiçbir zaman yığın örneklemiyoruz.

<!--en:43d31f38-->
`model_data`, saklanan geçişleri ortalama ve standart sapmalarıyla birlikte regresyonun $(s, a)$ girdilerine ve $(s' - s, r)$ hedeflerine dönüştürür.

<!--en:10d38d0b-->
`DynamicsModel`, 64 birimli iki gizli katmana ve düzgün SiLU aktivasyonuna sahip çok katmanlı bir algılayıcıdır (:numref:`sec_mlp`). Standartlaştırma istatistiklerini parametrelerinin yanında kendi durumunun bir parçası olarak tutar; ileri geçişi girdiyi standartlaştırır, çıktının standartlaştırmasını geri alır ve tahmin edilen değişimi duruma ekler. `fit_model` saklanan tüm verilerden istatistikleri yeniden hesaplar, ardından 256 geçişlik mini yığınlar üzerinde Adam adımları atar. Optimize edicisi `make_model` içinde modelle birlikte bir kez oluşturulduğundan sonraki her uyumlandırma sıfırdan başlamak yerine önceki parametrelerden devam eder.

<!--en:53897f86-->
Katmanlar, bu iki bölümdeki tüm JAX ağları için kullanılan ilkleme olan `d2l.Linear` katmanlarıdır (:numref:`sec_deeprl`). İstatistikler bir `nnx.Variable` içinde yaşadığından aşağıdaki derlenmiş fonksiyonlar her yeniden uyumlandırmadan sonra güncel değerlerini okur. `model_step` derlenmiş tek bir Adam adımıdır ve `nnx.cached_partial` uyumlandırma başına bir kez modeli ve optimize ediciyi ona bağlar.

<!--en:e7b6e9e3-->
Tohum 0'dan rastgele torklarla bir epizot topluyor ve modeli bunun 200 geçişine uyumlandırıyoruz:

<!--en:301912b6-->
Rastgele epizot yaklaşık bin puan kaybeder ve uyumlandırma sonundaki kayıp, standartlaştırılmış birimlerde bire eşit olan hedef varyansının küçük bir kesridir.

<!--en:ce341011-->
### Elle Tek Bir Adım

<!--en:ff6286ea-->
Küçük bir eğitim kaybı modelin ne tahmin ettiğini doğrudan söylemez. Epizodun bir geçişine problemin kendi birimlerinde bakalım. `rollout_model` bir durumu ve bir eylem dizisini modelden geçirir ve tahmin edilen her durum bir sonraki adımın girdisi olur; tek bir eylemle bu tek bir tahmindir.

<!--en:a5172b7b-->
`rollout_model`, girdilerinin her şekli için bir kez derlenen `_rollout_model` içinde adımları `jax.lax.scan` ile çalıştırır ve bölüm boyunca yalnızca birkaç farklı şekille çağrılır; sonuçlar diğer sekmede olduğu gibi NumPy dizileri olarak döner.

<!--en:035c72d7-->
Adım 100'de sarkaç $\vartheta = \operatorname{atan2}(-0.3394, -0.9407) = -2.795$ radyan konumunda, yani dikeyden yaklaşık $160$ derece uzaktadır ve tork neredeyse sıfırken saniyede $5.69$ radyan hızla sallanır. Ödül yazdırıldığı gibi $-(2.795^2 + 0.1 \cdot 5.690^2 + 0.001 \cdot 0.08^2) = -11.05$ değeridir. Tek bir adımın 0.05 saniyesinde açı $\operatorname{atan2}(-0.5789, -0.8154) = -144.6$ dereceye, yani yaklaşık $5.6 \times 0.05 = 0.28$ radyan veya 16 derece hareket eder ve model bu hareketi bir derecenin kesri içinde tahmin eder. Ödül tahmini ise onda üçten daha az sapar. Tek adım kolaydır: modele az önce gösterilmiş bir durum üzerinde yapılan küçük bir düzeltmedir.

<!--en:8c5fef1b-->
### Biriken Hata

<!--en:65586f12-->
Bir plan tek adımdan fazlasına ihtiyaç duyar. Bir tork dizisini puanlamak için modelin 25 adım ilerisini tahmin etmesi gerekir ve ikinci adımdan itibaren girdisi kendi önceki tahminidir. Model yalnızca gerçek durumlar üzerinde eğitildi ve kendi hafif hatalı tahminlerini hiç görmedi; dolayısıyla bir adımdaki hata bir sonrakinin girdisini değiştirir: açıdaki küçük bir hata yerçekiminin uyguladığı torku, o hızı, o da açıyı daha fazla değiştirir. Bunu, model durumları tahmin ederken bir epizotta kaydedilmiş eylemleri izleyen *açık döngü* (open-loop) açılımlarla ölçüyor ve $k$ adım sonrasındaki tahmini açıyı kaydedilmiş açıyla karşılaştırıyoruz.

<!--en:6cef5db4-->
`kstep_error`, bitişten önce en az 25 adım bırakan her epizot adımında bir açılım başlatır ve $+179$ ile $-179$ derece aralarında iki derece fark olacak biçimde sarılmış açının $k = 1, 5, 10, 25$ adım sonrasındaki kök ortalama kare hatasını raporlar.

<!--en:2ff95cda-->
Beş tohumun her biri için modeli tek bir rastgele epizoda uyumlandırıyor ve aynı tohumdan üretilen ikinci bir rastgele epizot üzerinde test ediyoruz:

<!--en:fc41ee12-->
Her tohumda on adım sonrasındaki hata bir adım sonrasındaki hatanın birkaç katıdır ve bir adım sonrasında çoğu tohumda bir derecenin kesri düzeyindedir. 25 adım sonrasında hata tohuma bağlıdır ancak ayrılmış bu test epizotlarında yaklaşık 20 derecenin altında kalır: rastgele torklar altında sarkaç, eğitim epizodunun da gezindiği alt bölge yakınında sallanmayı sürdürür. Planlayıcı sarkacı başka bölgelere taşıdıktan sonra bu çekinceye geri döneceğiz.

<!--en:65d58b37-->
Planın derinliği tıpkı :numref:`sec_actorcritic` içindeki $n$ adımlı getirilerin $n$ parametresi gibi bir ayar düğmesidir. Daha derin bir plan bir torkun daha ileri sonuçlarını görür; yukarı savurma birkaç düzine adım sürer ve sarkaç yükselmeden önce biten bir plan iyi bir pompalama dizisini kötüsünden ayırt edemez. Ancak eklenen her adım tahmine modelin hatasını da katar. Biz $n = 25$ adım, yani 1.25 saniye kullanıyoruz; alıştırma :exref:`ex_model-based-horizon` bu ayar düğmesini değiştirir.

<!--en:e5bcc74d-->
## Model İçinde Planlama

<!--en:c176557c-->
### Rastgele Atış

<!--en:e4f32593-->
Modelin içinde bir tork dizisini denemek hiçbir gerçek adım gerektirmez, yalnızca birkaç matris çarpımına mal olur. En yalın arama bunu doğrudan kullanır. Sarkacın en altta hareketsiz sarktığını varsayalım. 25 torkluk beş rastgele dizi çekiyor, her birini yukarıda uyumlandırılan modelde açıyor ve tahmin edilen ödüllerini topluyoruz:

<!--en:f47fca04-->
25 adım boyunca hareketsiz sarkmak yaklaşık $25 \times 9.9 \approx 247$ kaybettirirdi; beş tahmin de bunun bir hayli üzerinde ve birbirinin birkaç puan yakınında yer alır. Son sütun aynı beş diziyi aynı durumdan gerçek ortamda yeniden oynatır. Bunlar 223 ile 242 arasında kaybeder: sarkacı alt noktadan hafifçe sallamak hareketsiz sarkmaya kıyasla modelin tahmin ettiği gibi 60 ila 80 puan değil, 5 ila 24 puan kazandırır. Model her dizide 40 ila 70 puan fazla iyimserdir. Olası neden kapsamadır. Rastgele epizotta sarkaç alt noktadan hızla süpürülüp geçtiği için model onu orada neredeyse hareketsiz sarkarken hiç görmemiştir ve o duruma ilişkin ödülleri fazla yüksektir. Yine de tahmin edilen getirisi en yüksek olan dizi gerçek ortamda da beş dizinin en iyisidir ve adaylar arasından seçim yapmak değerlerine değil yalnızca sıralamalarına ihtiyaç duyar. Beş dizi arasından bu diziyi seçer ve ilk torkunu uygulardık. Modele ne ölçüde güvenilebileceği daha bu en küçük örnekte karşımıza çıkar: burada modelin değerleri yanlış, fakat seçimi doğrudur.

<!--en:42f34c92-->
Bu yöntem *rastgele atış* (random shooting) olarak adlandırılır: çok sayıda $(a_0^{(j)}, \ldots, a_{n-1}^{(j)})$ aday dizisi çekin, getirilerini tahmin edin,

<!--en:4916ff17-->
(burada $\hat r_t^{(j)}$, $j$ adayının $t$ adımı için modelin tahmin ettiği ödüldür) ve en iyisini tutun. $\gamma = 0.99$ ile 25 adım boyunca iskonto ağırlıkları en fazla yaklaşık beşte bir oranında değiştireceğinden toplam iskontosuz alınır. En iyi dizinin yalnızca ilk torku uygulanır. Bir sonraki adımda etmen gerçek durumu gözlemler ve oradan yeniden plan yapar. Bu, sarkacın bilinen hareket denklemleriyle planlama yapan :numref:`sec_optimal_control` içindeki kayan ufuklu *model öngörülü denetim* (MPC) yöntemidir; burada arama öğrenilmiş $\hat f_\phi$ modelinin içinde çalışır. Her adımda yeniden planlama yapmak, hataları birikmeden önce bir sonraki gerçek gözlem tahminin yerini aldığı için model hatalarının yürütülen yörünge boyunca birikmesini önler; bir planın ileri adımlarındaki hatalar ise hâlâ hangi ilk torkun kazanacağını şekillendirir.

<!--en:197007b4-->
`plan` bu işlemi $B$ durumluk bir yığın için aynı anda yürütür. Her durum için verilen bir planı Gauss gürültüsüyle sarsarak 500 adaya çoğaltır, verilen planın kendisini de adaylardan biri olarak tutar, torkları $[-c, c]$ aralığına kırpar, tüm adayları `rollout_model` ile açar ve her durumun en iyi dizisini tahmini getirisiyle birlikte döndürür. Verilen plan adaylardan biri olduğu için döndürülen planın tahmini getirisi hiçbir zaman başlangıç planınınkinden düşük olmaz. Tek bir eylem modelin $500 \times 25 = 12{,}500$ kez değerlendirilmesine mal olur.

<!--en:66b8cddb-->
### Sıcak Başlangıçlar

<!--en:bbb23120-->
Arama hangi plandan başlamalıdır? Hiçbir önbilgi olmadığında her adımda sıfırdan taze rastgele diziler çekerdi. Bu yaklaşım bir adım önce bulunan ve büyük olasılıkla iyi olan planı çöpe atar ve aramayı her adımda 500 rastgele dizi arasından yeniden bir yukarı savurma bulmaya zorlar. Böylece ardışık torklar birbiriyle ilgisiz planlardan gelir. *Sıcak başlangıç* (warm start) ise önceki planı yeniden kullanır: ilk torku az önce uygulandığı için kalan 24 tork bir adım öne kaydırılır, sona bir sıfır tork eklenir ve arama bu kaydırılmış planı sarsar. Böylece iyi bir plan bir kez bulunur ve adımdan adıma iyileştirilir. :numref:`fig_rl_model_planning` bu aramanın tek bir adımını gösterir.

<!--en:d1088e90-->
![Sıcak başlangıçlı rastgele atışla öğrenilmiş bir modelde planlama. (a) $s_t$ durumunda bir adım kaydırılmış kesikli çizgili önceki planın etrafından çekilen aday eylem dizileri $\hat f_\phi$ üzerinden 25 adım boyunca açılır ve tahmin edilen ödüllerin toplamıyla puanlanır (sağdaki sayılar); maviyle gösterilen en iyi dizinin yalnızca ilk eylemi uygulanır. (b) Gerçek sonraki durum tahmin edilenden (içi boş daire) biraz farklıdır ve planlayıcı (a) adımındaki en iyi planın bir adım kaydırılmış halinin etrafında oradan yeniden başlar. (c) Modelin açık döngü hatası ufukla büyür; bu, her adımda yeniden planlama yapmanın nedenlerinden biridir. Düşey eksen ve puanlar Pendulum görevinden değil şematik tek boyutlu bir modelden alınmıştır; puan hız ve tork maliyetleri dahil her adımın ödüllerini topladığından dikey konuma en yakın biten dizinin en yüksek puanı alması gerekmez.](../img/mdl-rl-model-planning.svg)

<!--en:47f308e4-->
`mpc` bir modelden böyle bir denetleyici kurar. Planlar, ilk çağrıda ortam başına bir tane oluşturulmak üzere denetleyicinin kapanışı (closure) içinde yaşar; sarsıntının standart sapması tork sınırına ($c = 2$) eşittir. Başka bir on başlangıç kümesi üzerinde puanlanan beş tohumlu ayrı çalıştırmalarda bu yöntemi her adımda sıfırdan tekdüze rastgele 500 dizi çeken bir planlayıcıyla karşılaştırdık. 600 gerçek adım sonunda sıcak başlangıçlı planlayıcı her çalıştırmada yaklaşık $-115$ ile $-155$ arasında puan alırken sıfırdan başlayan planlayıcı yaklaşık $-165$ ile $-555$ arasında kaldı; 1000 gerçek adım sonunda sıfırdan başlayan planlayıcı her tohumda hâlâ 40 ila 110 puan daha kötüydü.

<!--en:68067265-->
### Birkaç Epizottan Yukarı Savurma

<!--en:b48ae6e1-->
Planlayıcı kaç gerçek adıma ihtiyaç duyar? `mpc_run` tek bir rastgele epizotla başlar. Ardından üç kez şu adımları tekrarlar: modeli o ana kadarki tüm veriler üzerinde yeniden uyumlandırır, planlayıcıyı on test başlangıcında puanlar ve daha fazla veri toplamak üzere planlayıcıyla bir epizot çalıştırır; son olarak bir yeniden uyumlandırma ve puanlama daha yapılır. Dolayısıyla puanlar 200, 400, 600 ve 800 gerçek adımdan kurulan planlayıcıyı ölçer.

<!--en:152d9293-->
Çıktı, beş tohum için toplanan dört epizodun getirilerini ve dört puanı gösterir:

<!--en:9b123c58-->
İyi bir puan nedir? On test başlangıcından yola çıkıldığında, sarkacı yukarı savurup dengede tutan bir denetleyici tepeye en yakın başlangıçtan neredeyse sıfır, dibe yakın beş başlangıcın her birinden ise yaklaşık 250 ila 320, yani ortalamada yaklaşık 170 kaybeder. Açgözlü aktörü her epizottan sonra aynı biçimde puanlanan :numref:`sec_sac` yumuşak aktör-eleştirmeni $-170$ yakınında durağanlaşır ve adım başına bir güncellemeyle $-200$ düzeyine ilk kez yaklaşık 5000 ila 7500 adım sonunda ulaşır.

<!--en:b7e9e816-->
600 gerçek adım (üç epizot) sonunda planlayıcı her çalıştırmada bu düzeye yakın olarak yaklaşık $-165$ ile $-215$ arasında, 800 adım sonunda ise yaklaşık $-170$ ile $-195$ arasında puan alır. $-200$ eşiğine ilk kez 200 ila 800 gerçek adım sonunda ve çoğu çalıştırmada 600 adıma gelindiğinde ulaşır. Beş tohumun üçünde tek başına rastgele epizottan öğrenilen model bile rastgele politikanın $-1{,}000$ ve altındaki getirisinden çok uzakta, yaklaşık $-175$ ile $-340$ arasında puan alan bir planlayıcı verir. Diğer ikisinde, yani tohum 3 ve 4'te ilk planlayıcı $-1{,}500$ civarında bir puanla başarısız olur; ilk bir veya iki epizodu da başarısız geçer ve 600 gerçek adım sonunda aynı planlayıcı başarıya ulaşır.

<!--en:1d277183-->
### Kapsama

<!--en:4cb692f6-->
Yavaş kalan iki tohum, rastgele epizodu yaklaşık $1{,}500$ ve $1{,}700$ ile en çok kaybeden iki tohumdur: rastgele torklar sarkacı hiçbir zaman yatay çizginin üzerine çıkarmadı. Yukarıdaki hata tablosunda olduğu gibi her tohum için o tek rastgele epizoda uyumlandırılmış modeli alıyor ve bu kez ikinci bir rastgele epizot yerine planlayıcının kendi epizotları boyunca test ediyoruz:

<!--en:3f583262-->
Tohum 0 ile 2 arasında planlayıcının epizotları üzerindeki hatalar rastgele veride olduğu kadar küçük (bir adım sonunda bir derecenin kesri düzeyinde) başlar ve 25 adım sonunda onlarca dereceye büyür. Bu epizotlar zamanlarının çoğunu sarkacın kararsız olduğu ve tahmini açıdaki küçük bir hatanın hangi tarafa düşeceğini belirlediği dikey konum yakınında geçirir. Tohum 3 ve 4'te ise hata daha tek adım sonunda birkaç derece, beş adım sonunda onlarca derecedir. Model verilerinin gittiği yerde doğru, diğer yerlerde yanlıştır. Gölde hiç denenmemiş bir çift sayım modeline değersiz görünüyordu; burada ise ağ hiç görmediği üst yarım çembere dış değerleme yapar ve dış değerlemesi hatalıdır. Onu onaran şey planlayıcının başarısız denemeleridir: başarısız bile olsa bir yukarı savurma girişimi sarkacı rastgele torkların çıkardığından daha yükseğe taşır ve orada ne olduğunu kaydeder. Bir sonraki yeniden uyumlandırmada model o durumlardan gelen verilere kavuşur ve üzerine kurulan plan çalışır. Planlayıcı açık hiçbir keşif kuralı olmadan keşif yapar; çünkü modelin ödül vaat ettiği yere gider ve model yanıldığı her yerde düzeltilir.

<!--en:81281258-->
### Gerçek Bir Adımın Maliyeti

<!--en:3fe68179-->
Planlayıcı $-200$ eşiğine ilk kez 200 ila 800 gerçek adım sonunda ulaşır. On test başlangıcı üzerindeki ortalama olan aynı puan ölçütünde yumuşak aktör-eleştirmen $-200$ eşiğine ortam adımı başına bir gradyan adımıyla yaklaşık 5000 ila 7500 gerçek adımda, ortam adımı başına on gradyan adımıyla ise yaklaşık 1600 ila 4000 gerçek adımda ulaşır. Bunlar :numref:`sec_sac` kodunun öğrenilmiş sıcaklığıyla ayar başına beşer tohum üzerinden yapılan çalıştırmalarıdır ve sayılar ilk bin adımlık rastgele ısınmayı içerir. Ortam adımları ekseninde planlayıcı birinciye göre yaklaşık on kat, ikinciye göre birkaç kat daha az adıma ihtiyaç duyar.

<!--en:15ef39a8-->
Diğer eksen hesaplamadır. Planlayıcının her eylemi bir aramadır: modelin 12 500 kez değerlendirilmesi bu küçük ağ için tek bir CPU çekirdeğinde birkaç milisaniye sürer ve her epizot bin Adam adımlık bir yeniden uyumlandırma ekler. Yumuşak aktör-eleştirmen ise gerçek adım başına üç küçük ağ üzerinde bir veya on gradyan adımı atar ve eylem seçmek için aktörünün tek bir ileri geçişi yeterlidir. Gerçek bir robotun ayrıca aramayı kendi denetim periyodu (burada 0.05 saniye) içinde bitirmesi gerekir. Model öğrenmeyi bedava kılmaz. Maliyeti bir robotta kıt olan deneyimden, robotun denetleyicisinde kıt olan hesaplamaya taşır.

<!--en:4d849b71-->
## Politika İyileştirme Olarak Arama

<!--en:15c62343-->
### Aktörle Başlatılan Arama

<!--en:017481e2-->
Planlayıcının bir politikası yoktur. Her eylem tam bir arama gerektirir ve bulduğu hiçbir şey, model ve bir önceki adımın kaydırılmış planı dışında hatırlanmaz. Bir politika ağı tek bir ileri geçişle eylem seçer ve durumlar arasında genelleme yapar; ancak eğitilmesi gerekir ve :numref:`sec_sac` ise bir eleştirmen üzerinden bir politika ağını eğitmek için binlerce adıma ihtiyaç duymuştu. Bunun yerine politikayı arama eğitebilir mi?

<!--en:9613b242-->
Aramayı politikanın kendi planından başlatın. Aktör, bir durumu torka eşleyen $\bar a_\theta(s)$ ağı olsun. Modelin içinde, aktörün $s$ durumundan başlayan planı kendi tahmin edilen yörüngesi boyunca seçtiği tork dizisidir: $a_0 = \bar a_\theta(s)$, $\hat f_\phi(s, a_0)$ çıktısından $\hat s_1$, $a_1 = \bar a_\theta(\hat s_1)$ ve $n$ adım boyunca bu şekilde devam eder. `actor_plan` bunu bir durum yığını için hesaplar. `improve`, bu planı kaydırılmış önceki planın yerine aynı 500 adayla ve aynı bozulmayla `plan` fonksiyonuna verir ve en iyi adayın ilk torkunu döndürür.

<!--en:28d65407-->
Aktörün kendi planı adaylardan biri olduğundan, arama planının tahmin edilen getirisi en az aktörün planınınki kadar yüksek olan bir eylem döndürür. Model altında ve $n$ adım boyunca, bir politikayla başlatılan arama hiçbir zaman politikadan daha kötü değildir. Bu, :numref:`subsec_vi_policy_iteration` içindeki politika yinelemesinin her durumda politikanın kendi değerlerine göre yargılanarak en az mevcut politikanınki kadar iyi bir eylem seçen açgözlü adımıdır; burada yargıç, modelin sonraki 25 adım boyunca yaptığı tahmindir. Bu güvence yalnızca modelin içinde ve yalnızca ufuk boyunca geçerlidir. Yanlış bir model daha kötü bir eylemi onaylayabilir ve 25 adım sonra sona eren bir plan daha sonra olanlara değer biçemez.

<!--en:65cc1a75-->
### Aktöre Damıtma

<!--en:3fce70ae-->
Arama aktörü iyileştiriyorsa, aktörü aramayı taklit edecek şekilde eğitebiliriz. Bu, aramanın uzman rolünü üstlendiği :numref:`sec_imitation` içindeki davranış klonlamadır: durumları `improve` ile etiketleriz ve tork sürekli olduğundan aktörün torkunu karesel hatayla bu etiketlere regrese ederiz. Aktör, :numref:`sec_sac` içindeki Gauss ortalaması $c \tanh$ ile tork aralığına sıkıştırılan iki katmanlı bir ağ olan `d2l.SquashedGaussianPolicy` sınıfıdır; oradaki gibi $\mu_\theta$ Gauss ortalaması olmak üzere yalnızca `act_greedy` metodunun döndürdüğü sıkıştırılmış ortalaması $\bar a_\theta(s) = c \tanh \mu_\theta(s)$ değerini eğitiriz. `make_actor` aktörü Adam optimize edicisiyle birlikte kurar ve `distill` bu regresyonun 1000 Adam adımını atar.

<!--en:9f7a3491-->
`distill_step`, tıpkı `model_step` fonksiyonunun modele bağlandığı gibi `distill` fonksiyonunun her çağrısında `nnx.cached_partial` ile aktöre ve optimize edicisine bir kez bağlanan, regresyonun derlenmiş bir Adam adımıdır.

<!--en:1da91b95-->
`search_and_distill` döngüsünün her turu (:numref:`fig_rl_search_distill`) modeli yeniden uydurur, rastgele çekilen 200 kayıtlı durumu aramayla etiketler, bu etiketleri aktöre damıtır ve aramayla eylem seçerek bir gerçek epizot toplar. Aktörü yalnızca mevcut turun etiketleri eğitir; önceki turların etiketleri saklanmaz. Aramayla eylem seçmek, her epizodu mevcut modelin ve aktörün izin verdiği ölçüde iyi kılar; böylece veriler iyi bir denetleyicinin ziyaret ettiği durumlara ulaşır. Her durumun değerini de tahmin eden bir ağ, ayrık hamleler üzerinde bir ağaç araması ve aramanın hedeflerini pek çok oyun boyunca saklayan bir tampon ile birlikte; aramayla eylem seçme, etiketleme ve damıtmadan oluşan bu döngü AlphaZero'nun döngüsüdür.

<!--en:1ac764e7-->
![Bir arama ve damıtma turu. Model tüm saklanan geçişler üzerinde yeniden uydurulur; aktörle başlatılan arama 200 saklanan durumu etiketler; aktör bu etiketlere regrese edilir ve aramayla eylem seçilerek toplanan bir gerçek epizot bir sonraki tur için yeni geçişler sağlar.](../img/mdl-rl-search-distill.svg)

<!--en:38abf4f6-->
Döngü, her turda aramayla toplanan epizodun getirisini ve hiçbir arama olmadan tek başına eylem seçen aktörün puanını kaydeder; sonunda ise on başlangıç üzerinde aramayla eylem seçmeyi puanlar. İki eğri farklı şeyleri ölçer. İlki, her turda hangi başlangıç durumundan denk gelirse oradan başlayan bir eğitim epizodudur; bu yüzden etmenle olduğu kadar başlangıç durumuyla da hareket eder ve tek bir zor başlangıç bir çöküş olarak görünür. İkincisi ise bu kısmın diğer her yerinde kullanılan puan olan on test başlangıcı üzerindeki ortalamadır.

<!--en:a6e5b741-->
Sekiz tur tek bir rastgele epizottan başlar; dolayısıyla $r$ turundaki aktör $200 r$ gerçek adım görür. Üç rastgele tohum çalıştırır ve tohumlar üzerindeki ortancayı aralığıyla birlikte çizeriz:

<!--en:76c85a93-->
### Arama ve Damıtma Turları

<!--en:371312e0-->
Aramayla eylem seçen etmen, gösterilen üç çalıştırmanın her birinde iki veya üç tur içinde sarkacı yukarı savurur ve sekiz turun ardından on başlangıç üzerinde yaklaşık $-185$ ile $-245$ arasında puan alarak çoğu çalıştırmada yukarıdaki sıcak başlatmalı planlayıcıya yaklaşır. Tek başına aktör ise her çalıştırmada iyileşir; ilk turdan sonra yaklaşık $-900$ ile $-1{,}600$ arasından sekizinci turdan sonra yaklaşık $-190$ ile $-1{,}100$ arasına yükselir ve puanı bir turdan diğerine yüzlerce birim düşebilir. Ağ, aramanın bildiklerinin bir kısmını öğrenir; ancak tek başına eylem seçtiğinde geride kalır.

<!--en:889cc4d8-->
Bu çalıştırmalar aktörün neden geride kaldığını göstermez ve üç aday neden vardır. İlki, :numref:`sec_imitation` içinde göl üzerinde ölçülen dağılım kaymasıdır. Etiketler saklanan durumlardan çekilir ve rastgele epizot dışında bunlar aramanın ziyaret ettiği durumlardır. Aramayı kusurlu biçimde taklit eden bir aktör, tek başına eylem seçtiğinde az etiketli durumlara sürüklenir ve hataları orada katlanarak birikir. DAgger (:numref:`subsec_il_dagger`), göl üzerinde öğrenicinin kendi durumlarını etiketleyerek bunu onarmıştı. İkincisi eğitim kümesinin büyüklüğüdür: DAgger etiketlerini tüm turlar boyunca biriktirirken ve AlphaZero arama hedeflerini bir tamponda tutarken, her tur aktörü 200 yeni etiket üzerinde eğitir ve öncekileri atar. Üçüncüsü ise etiketlerin kendisidir: her biri 500 rastgele aday arasından en iyisinin ilk torku olup gürültülü bir hedeftir. Alıştırma :exref:`ex_model-based-dagger` ilk iki nedeni birbirinden ayırır. AlphaZero test zamanında da arama yapar; bu nedenle ağının yalnızca aramanın başlangıç noktasını iyi kılması yeterlidir. Böylece arama ve ağ birbirini iyileştirir: daha iyi bir aktör daha iyi bir aramayı başlatır ve daha iyi bir arama aktöre öğretir.

<!--en:ba12708c-->
### Veri Olarak Hayal Edilen Geçişler

<!--en:8fc44cdd-->
Bir model, planlayıcısı olmayan bir öğreniciyi de besleyebilir. Dyna :cite:`Sutton.1990` gerçek adımları modelden örneklenen geçişler üzerindeki güncellemelerle harmanlar ve model tabanlı politika optimizasyonu (MBPO) :cite:`Janner.Fu.Zhang.ea.2019` bunu yumuşak aktör-eleştirmen için yapar: birkaç yüz adımda bir modeli yeniden uydurur, deneyim tekrarı tamponundaki durumlardan başlayarak mevcut aktörü model içinde birkaç adım açar ve her eğitim yığınının büyük bölümünü bu hayal edilen geçişlerle doldurur (:numref:`fig_rl_branched_rollouts`). Hayal edilen veriler hesaplamanın izin verdiği ölçüde boldur. Ne var ki modelin hataları eleştirmenin hedeflerine girer ve kısa açılımlar MBPO'nun yukarıda ölçülen birikimli hatayı sınırlama biçimidir.

<!--en:433be11a-->
![Şematik olarak çizilmiş dallanmış açılımlar. Burada her biri üç model adımından oluşan kısa hayal edilmiş açılımlar (turuncu kesikli çizgiler), deneyim tekrarı tamponundaki gerçek durumlardan (mavi düğümler) başlar; böylece gölgeli bantla gösterilen model hatası yalnızca birkaç adım boyunca birikir. İlk durumdan başlayan uzun bir hayal edilmiş açılım (gri noktalı çizgi) ise verilerden uzaklaşır.](../img/mdl-rl-branched-rollouts.svg)

<!--en:67e3c977-->
Bu yöntem Pendulum ortamında gerçek adım sayısını azaltır mı? Yumuşak aktör-eleştirmeni sıcaklığı 0.2'de sabitlenmiş, ortam adımı başına on gradyan adımı atacak ve yığınları üç adımlı açılımlardan gelen %5 gerçek ile %95 hayal edilmiş geçişlerden oluşacak biçimde, modeli her 250 adımda bir yeniden uydurarak çalıştırdık. Beş tohum üzerinde açgözlü aktörü ilk kez 1500 ile 3000 adım sonrasında $-200$ veya daha iyi puan aldı; model olmadan, adım başına aynı on güncellemeyle bu 1500 ile 2500 adım sürdü. Bu çalıştırmalar, iyi bir denetleyicinin bizimkilere kıyasla daha az kayıp yaşadığı başka bir on sabit başlangıç kümesi kullandı; bu yüzden yukarıda aktarılan çalıştırmalardan daha erken $-200$ düzeyine ulaşırlar. Eşleştirilmiş güncelleme oranında hayal edilen geçişler gerçek adım sayısını azaltmadı. MBPO'nun adım başına tek güncellemeli yumuşak aktör-eleştirmene göre kazandığının büyük kısmı, deneyim tekrarının model olmadan da sağladığı gerçek adım başına ek güncellemelerden gelebilir; yüksek güncelleme oranına ve bu oranların yol açtığı aşırı tahmini denetlemek için bir eleştirmen topluluğuna sahip modelsiz bir öğrenici, MBPO'nun örneklem verimliliğini yakalamıştır :cite:`Chen.Wang.Zhou.ea.2021`. Alıştırma :exref:`ex_model-based-dyna` bu karşılaştırmayı tekrarlar. Bir model en çok bu kısmın onu kullandığı yerde yardımcı olur: eyleme geçmeden önce ileriye bakmak ve aramayı bir politikaya dönüştürmek. Nerede belirsiz olduklarını bilen model toplulukları, öğrenilmiş bir gizli durumun modelleri ve öğrenilmiş bir değerde sonlanan aramalar bu fikirleri daha ileri taşır; :numref:`sec_deep_rl-further-reading` bunları açıklar.

<!--en:771073f7-->
Artık birkaç yüz adımdan dinamiklerin bir modelini uydurabiliyor, onun üzerinden plan yapabiliyor ve aramanın bulduklarını bir politikaya öğretebiliyoruz. Her adım modele yalnızca kendi epizotlarının gittiği yerlerde ve yalnızca 25 adım boyunca güvendi; üstelik eylemde bulunup modeli yeniden uydurarak bu güveni sınayabildi. :numref:`sec_offline` ise eylemde bulunmayı ortadan kaldırır: veriler sabit bir kayıttır ve bir modelin ya da değer fonksiyonunun bu kaydın ötesinde vaat ettiği hiçbir şey sınanamaz.

<!--en:30ac03ff-->
## Özet

<!--en:ff792294-->
Bir geçiş ortamın nasıl hareket ettiğini kaydeder ve geçişlere en küçük karelerle uydurulan bir $\hat f_\phi(s, a) \to (\hat s', \hat r)$ ağı, gölün sayımlı modelini sürekli durumlara genişletir. Tek adımlı hataları küçüktür; ancak bir açılım boyunca katlanarak birikir ve verilerin hiç gitmediği her yerde büyüktür. Model öngörülü denetim, modelin içinde tork dizilerini arar, ilk torku uygular ve bir sonraki adımda yeniden planlar; sıcak başlatmayla, bir ila üç epizottan kurulan bir planlayıcı, yumuşak aktör-eleştirmenin binlerce adıma ihtiyaç duyduğu yerde birkaç yüz gerçek adımın ardından sarkacı yukarı savurur ve eylemlerinin her biri binlerce model değerlendirmesi gerektirir. Bir politikayla başlatılan arama hiçbir zaman politikadan daha düşük bir getiri tahmin etmez; dolayısıyla politikayı iyileştirir ve aktörü aramanın eylemlerine regrese etmek bu iyileşmenin bir kısmını aktarır, ancak tek başına eylem seçtiğinde aktör geride kalır. Etiketleri çoğunlukla aramanın durumları üzerinde yer alır, tur başına az sayıdadır ve gürültülüdür; üstelik bu çalıştırmalar bu üçünden hangisinin en çok önem taşıdığını söylemez. Eğitim verisi olarak hayal edilen geçişler, adım başına eşleştirilmiş güncelleme sayısında yumuşak aktör-eleştirmenin gerçek adım sayısını azaltmadı.

<!--en:2294243a-->
## Alıştırmalar

<!--en:da6d42b2-->
1. [code] **Planın derinliği.** Planlayıcı $n = 25$ adım ileriye bakar.
    1. Hiçbir şey çalıştırmadan önce, 500 adayı sabit tutarak $n = 10$ ve
       $n = 50$ ile test puanına ne olacağını tahmin etmek için bu kısmın
       iki hata tablosunu kullanın.
    1. `mpc_run` fonksiyonunu üç tohum için her iki derinlikle çalıştırın ve
       600 gerçek adım sonrasındaki puanları $n = 25$ sonuçlarıyla karşılaştırın.
    1. En alttan yukarı savurma birkaç düzine pompalama adımı gerektirir.
       $n = 10$ sonucunu tahmin edilen getirilerinin neyi ayırt edip neyi
       edemediğiyle, $n = 50$ sonucunu ise hata tablolarıyla açıklayın. Tek
       bir eylemin maliyeti $n$ ile nasıl değişir?
   :exlabel:`ex_model-based-horizon`

<!--en:03aeb26d-->
1. [code] **Ne kadar rastgele veri gerekir?** Tohum 3 ve 4, model üst yarım
   çemberi kapsamadan önce planlayıcının kendi başarısız epizotlarına ihtiyaç
   duydu.
    1. Her iki tohum için modeli bir, iki ve beş rastgele epizoda uydurun.
       Kapsama tablosundaki gibi, sarkacın verilerde ulaştığı en yüksek
       noktayı (en büyük $\cos\vartheta$ değerini) ve her modelin planlayıcının
       epizotları boyunca 25 adımlı hatasını raporlayın.
    1. Yalnızca rastgele verilerden kurulan bir planlayıcının test
       başlangıçlarının çoğundan yukarı savurma yapabilmesi için kaç rastgele
       epizoda ihtiyacı vardır? Planlayıcının kendi epizotlarının ihtiyaç
       duyduğu 600 adımla karşılaştırın ve farkı açıklayın.
   :exlabel:`ex_model-based-data`

<!--en:c333293f-->
1. [code] **Çapraz entropi yöntemi.** *Çapraz entropi yöntemi*
   :cite:`Rubinstein.Kroese.2004`, eylem başına rastgele atışı birkaç kez
   tekrarlar ve örnekleme dağılımını en iyi adaylara yeniden uydurur.
    1. `plan` fonksiyonunu beş tur çalışacak biçimde değiştirin: her turdan
       sonra planın her torkunun ortalamasını ve standart sapmasını 500 aday
       arasından en iyi 50 tanesininkilere ayarlayın ve sonraki 500 adayı bu
       Gauss dağılımından çekin.
    1. 600 gerçek adım sonrasındaki test puanlarını ve eylem başına model
       değerlendirmelerini bu kısmın sıcak başlatmalı rastgele atışıyla
       karşılaştırın.
    1. Yöntemi sıcak başlatma olmadan, her adımı sıfır tork ortalaması ve $c$
       standart sapmasından başlatarak çalıştırın. Tek bir adım içinde
       iyileştirme yapmak, adımlar boyunca iyileştirme yapmanın yerini alır mı?
   :exlabel:`ex_model-based-cem`

<!--en:8f002f2a-->
1. [code] **Güven sinyali olarak uyuşmazlık.** ● Bir model topluluğu nerede
   bilmediğini söyleyebilir :cite:`Chua.Calandra.McAllister.ea.2018`.
    1. Tohum 3 ve 4 için rastgele epizoda farklı tohumlarla üç model uydurun.
       Planlayıcının epizotları boyunca üç modelin uyuşmazlığını (tahmin
       edilen açılarının standart sapmasını) 1, 5 ve 25 adım sonrasında
       ortalama tahminlerinin hatasıyla karşılaştırın. Büyük bir uyuşmazlık
       büyük bir hatayı öngörür mü?
    1. `plan` içindeki her adayı $\kappa \in \{0, 1, 10\}$ için üç modelin
       ortalama tahmin edilen getirisinden adımları boyunca toplanan
       uyuşmazlığın $\kappa$ katını çıkararak puanlayın. Tohum 3 ve 4'ün ilk
       MPC epizodu nasıl değişir?
    1. (b) şıkkını uyuşmazlığa bir bonus veren $-\kappa$ ile tekrarlayın.
       Hangi işaret hâlâ veri toplayabilen bir etmene, hangisi toplayamayan
       bir etmene uygundur?
   :exlabel:`ex_model-based-ensemble`

<!--en:33616801-->
1. [code] **Aktörün kendi durumları üzerindeki etiketler.** ● Bu kısmın döngüsü
   epizotlarını aramayla eylem seçerek toplar ve her turda aktörü yalnızca o
   turun 200 etiketi üzerinde eğitir.
    1. Aramayla veri toplamayı sürdürün, ancak etiketleri biriktirin: her turun
       etiketlenmiş durumlarını ve torklarını büyüyen tek bir kümeye ekleyin
       ve aktörü tüm küme üzerinde damıtın. Beş tohum çalıştırın ve aktörün tur
       başına puanlarını bu kısmın sonuçlarıyla karşılaştırın.
    1. Şimdi her turun epizodunu tek başına aktörle (`actor.act_greedy`)
       toplayın, aktörün epizotlarındaki durumları `improve` ile etiketleyin
       ve (a) şıkkındaki gibi etiketleri biriktirin. Bu, aramanın uzman olduğu
       :numref:`sec_imitation` içindeki DAgger yöntemidir. Üç sürümden hangisi
       daha kararlı bir aktör verir ve bu karşılaştırma metinde adlandırılan
       nedenler hakkında ne söyler?
    1. Bazı tohumlarda DAgger sürümü sarkacı hiç yukarı savuramayabilir. Böyle
       bir çalıştırmanın verilerini inceleyin ve başarısızlığı bu kısmın
       kapsama tablosuyla açıklayın. Veri toplamanın bu iki yolu nasıl
       birleştirilebilir?
   :exlabel:`ex_model-based-dagger`

<!--en:f1707e36-->
1. [extended] **Yumuşak aktör-eleştirmen için hayal edilen geçişler.** ●● Model
   tabanlı politika optimizasyonu :cite:`Janner.Fu.Zhang.ea.2019`, yumuşak
   aktör-eleştirmeni bir modelin hayal ettiği geçişler üzerinde eğitir.
    1. :numref:`sec_sac` içinden `train_sac` fonksiyonunu not defterinize
       kopyalayın. Isınma aşamasından sonra her 250 ortam adımında bir, deneyim
       tekrarı tamponu üzerinde bir `DynamicsModel` yeniden uydurun ve
       tampondan çekilen 2000 durumdan başlayarak mevcut aktörü model içinde üç
       adım açın. Son dört yeniden uydurmanın hayal edilen geçişlerini ikinci
       bir `d2l.ReplayBufferC` içinde tutun ve her yığının %95'ini buradan
       çekin.
    1. Ortam adımı başına on güncellemeyle beş tohumu 4000 adım boyunca
       çalıştırın ve her 250 adımda bir açgözlü aktörü on test başlangıcı
       üzerinde puanlayın. Kontrol kolunu, yani modelsiz aynı döngüyü aynı
       tohumlarla çalıştırın. Her çalıştırmanın $-200$ veya daha iyi puan
       aldığı ilk adımı raporlayın.
    1. Kontrol kolu neden ortam adımı başına aynı güncelleme sayısını
       kullanmalıdır? Her iki kolu adım başına tek güncellemeyle tekrarlayın ve
       farkı yorumlayın.
    1. Açılım uzunluğunu bir adıma ve on adıma değiştirin. Bu kısmın hata
       tablosu hangi sonucu öngörür ve siz ne gözlemliyorsunuz?
   :exlabel:`ex_model-based-dyna`

<!--en:499cb71b-->
1. [code] **Değer fonksiyonuyla ileri bakış.** Bu kısmın planlayıcısı sabit bir
   ufuk boyunca ödülleri toplar ve sonrasında gelenleri yok sayar. Bir değer
   fonksiyonuyla ufuk tek bir adım olabilir.
    1. CartPole üzerinde dört boyutlu duruma sahip bir `DynamicsModel` ağını
       rastgele eylemlerden oluşan 5000 geçişe uydurun; çubuğun açısının ve
       arabanın konumunun CartPole'un bilinen kuralına göre sonlanmaya karar
       vermesini sağlayın.
    1. :numref:`sec_dqn` içindeki DQN'yi 10 000 adım boyunca eğitin ve iki
       biçimde açgözlü eylem seçin: $\operatorname{argmax}_a Q(s, a)$ ile ve
       tek adımlı ileri bakış $\operatorname{argmax}_a \big[\hat r(s, a) + \gamma \max_{a'} Q(\hat s'(s, a), a')\big]$
       ile. Beş tohum için 20 epizot üzerinden getirileri karşılaştırın.
    1. 40 000 eğitim adımından sonra tekrarlayın. İleri bakış ne zaman yardımcı
       olur ve modelin hataları ne zaman kattığı faydaya ağır basar?
   :exlabel:`ex_model-based-cartpole`

<!--en:1353574c-->
[Tartışmalar](https://d2l.discourse.group/t/36872)

<!--en:b5ae5fe4-->
Model Tabanlı Derin RL: Öğrenilmiş Dünya Modelleri ve Planlama<br>**dinamik regresyonu · biriken açılım hatası · rastgele atışlı MPC · sıcak başlangıçlar · politika damıtma · Dyna ve MBPO**

<!--en:8c9c520e-->
::: {.slide title="Her Geçiş Neden Skaler Bir Değerden Fazlasını Öğretir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:28787bf3-->
- **Daha zengin gözetim sinyali:** Modelsiz SAC her adımdan yalnızca 1B skaler bir $y_t \in \mathbb{R}$ eleştirmen hedefi çıkarırken, bir dünya modeli tam 4B fizik vektörü $(s_{t+1} - s_t, r_t) \in \mathbb{R}^4$ üzerine regresyon yapar.

<!--en:80dde352-->
- **Binlerce adımdan yüzlerce adıma:** Öğrenilmiş bir $\hat{f}_\phi$ dinamik modelinde planlama yapmak yalnızca **1 ila 3 epizot ($200$–$600$ gerçek adım)** sonunda Pendulum'u yukarı savurur.

<!--en:6769363b-->
::: {.slide title="En Küçük Karelerle Sinirsel Dinamik Modeli Uyumlandırma"}

<!--en:ddf4a183-->
[Dünya Modeli Regresyonu]{.kicker}

<!--en:c095ae31-->
- **1. Durum farklarını ($s' - s$) tahmin etme:** $\Delta t = 0.05\text{ s}$ boyunca $s' \approx s$ olduğundan $\hat{s}' = s + \Delta\hat{s}$ atlama bağlantısıyla $\Delta s = s' - s$ farkını tahmin etmek kapasiteyi değişime odaklar.

<!--en:5af98b90-->
- **2. Koordinat standartlaştırması:** Her girdi ve hedef boyutunu standart puanlara dönüştürmek, yüksek varyanslı $r \in [-16.2, 0]$ ödülünün $L_2$ kaybına baskın çıkmasını önler.

<!--en:333f94f6-->
::: {.slide title="DynamicsModel Mimarisi ve Standartlaştırma" only="pytorch"}

<!--en:2faeb046-->
[Model Gerçekleştirimi]{.kicker}

<!--en:94fac2ce-->
`DynamicsModel`, $64$ düzgün `SiLU` birimli 2 katmanlı bir MLP kullanır ve veri kümesinin $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ standartlaştırma istatistiklerini doğrudan modülün içinde saklar:

<!--en:67352da1-->
::: {.slide title="DynamicsModel Mimarisi ve Standartlaştırma (Devamı)" only="pytorch"}

<!--en:2faeb046-2-->
[Model Gerçekleştirimi]{.kicker}

<!--en:fddc0747-->
`forward` ağ çıktısını yeniden veri birimlerine eşler ve `make_model` modeli kendi Adam optimize edicisiyle eşleştirir:

<!--en:6755f4f1-->
::: {.slide title="DynamicsModel Mimarisi ve Standartlaştırma (Uyumlandırma)" only="pytorch"}

<!--en:2faeb046-3-->
[Model Gerçekleştirimi]{.kicker}

<!--en:97c9eb9a-->
`fit_model` veri istatistiklerini modüle kopyalar, ardından ağı standartlaştırılmış girdi ve hedefler üzerinde regrese eder:

<!--en:1acc68c7-->
::: {.slide title="DynamicsModel Mimarisi ve Standartlaştırma" only="jax"}

<!--en:2faeb046-4-->
[Model Gerçekleştirimi]{.kicker}

<!--en:94fac2ce-2-->
`DynamicsModel`, $64$ düzgün `SiLU` birimli 2 katmanlı bir MLP kullanır ve veri kümesinin $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ standartlaştırma istatistiklerini doğrudan modülün içinde saklar:

<!--en:80e846b1-->
::: {.slide title="DynamicsModel Mimarisi ve Standartlaştırma (Devamı)" only="jax"}

<!--en:2faeb046-5-->
[Model Gerçekleştirimi]{.kicker}

<!--en:683e3592-->
`__call__` ağ çıktısını yeniden veri birimlerine eşler; `make_model` ve derlenmiş `model_step` eğitimi kurar:

<!--en:134ad584-->
::: {.slide title="DynamicsModel Mimarisi ve Standartlaştırma (Uyumlandırma)" only="jax"}

<!--en:2faeb046-6-->
[Model Gerçekleştirimi]{.kicker}

<!--en:97c9eb9a-2-->
`fit_model` veri istatistiklerini modüle kopyalar, ardından ağı standartlaştırılmış girdi ve hedefler üzerinde regrese eder:

<!--en:cc82c449-->
::: {.slide title="Tek Bir Rastgele Epizot Üzerinde Tek Adım Doğruluğu"}

<!--en:a61e0fed-->
[Tek Adım Doğrulaması]{.kicker}

<!--en:33cd0acb-->
`DynamicsModel` ağını yalnızca **tek bir rastgele epizot ($200$ geçiş)** üzerinde $1{,}000$ Adam adımı boyunca uyumlandırıp $i = 100$ geçişini fiziksel birimlerde inceleyelim:

<!--en:4871c124-->
Adım 100'de ($\vartheta = -160.2^\circ$, $\dot\vartheta = 5.69\text{ rad/s}$) sarkaç $0.05\text{ s}$ içinde $15.6^\circ$ döner; öğrenilmiş model bir sonraki açıyı **$0.4^\circ$** ($0.30^\circ$–$0.39^\circ$) hata payı içinde, ödülü ($-11.05$) ise $0.25$ hata payı içinde tahmin eder.

<!--en:731181f5-->
::: {.slide title="Otoregresif Açılımlar ve Biriken Model Hatası" layout="tight"}

<!--en:28e5bcb8-->
[Ufuk Darboğazı]{.kicker}

<!--en:83b7e4fc-->
$n = 25$ torkluk bir aday diziyi değerlendirmek için modelin tahmin edilen her $\hat{s}_{t+1}$ durumunu $t+1$ adımının girdisi olarak geri besleyerek **otoregresif** (açık döngü) açılım yapması gerekir:

<!--en:fa8b13f1-->
::: {.slide title="Otoregresif Açılımlar ve Biriken Model Hatası (Devamı)" layout="tight"}

<!--en:28e5bcb8-2-->
[Ufuk Darboğazı]{.kicker}

<!--en:2312bad6-->
- **Hatalar neden birikir?** Model yalnızca gerçek durumlar üzerinde eğitilmiş, kendi hafif sarsılmış tahminlerini hiç görmemiştir; küçük bir açı hatası tahmin edilen yerçekimi torkunu değiştirir, bu da hızı saptırarak $k = 10 \to 25$ adım boyunca çığ gibi büyür.

<!--en:e04077ab-->
::: {.slide title="Rastgele Atış: Adayları Hayal Gücünde Sıralama"}

<!--en:e9bc7091-->
[Aramayla Planlama]{.kicker}

<!--en:a681c76d-->
$s$ durumunda **rastgele atış**, $J$ adet aday eylem dizisi $A^{(j)} = (a_0^{(j)}, \dots, a_{n-1}^{(j)})$ çeker, tüm $J$ diziyi $\hat{f}_\phi$ üzerinden paralel açar ve her birini tahmini $n$ adımlı getirisi $\hat{G}^{(j)} = \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$ ile puanlar:

<!--en:012c49bc-->
**Sıralama ve kalibrasyon:** Durağan alt konumdan ($\vartheta = \pi$; burada 25 adım hareketsiz sarkmak $-247$ kaybettirir) rastgele eğitim epizodu alt noktadan hızla geçtiği için model her diziyi $40$–$70$ puan fazla tahmin eder, ancak yine de **en iyi gerçek diziyi birinci sıraya koyar**.

<!--en:8c83d980-->
::: {.slide title="Kaydırılmış Sıcak Başlangıçlarla Kayan Ufuklu MPC"}

<!--en:18a88977-->
[Model Öngörülü Denetim]{.kicker}

<!--en:76c88157-->
- **Kayan ufuklu yürütme (MPC, §{sec_optimal_control}):** Tıpkı §{sec_optimal_control} içindeki analitik MPC'de olduğu gibi kazanan 25 adımlık planın *yalnızca ilk torkunu* ($a_0^\star$) uygulayın, gerçek sonraki durum $s_{t+1}$ değerini gözlemleyin ve baştan planlayın; böylece açık döngü model hatalarının gerçek yörünge boyunca birikmesi önlenir.

<!--en:1d047627-->
- **Sıcak başlangıçlı arama:** $t+1$ adımında sıfırdan 500 taze rastgele dizi çekmek yerine $t$ adımının kazanan planını 1 adım öne kaydırın, sona $0$ ekleyin ve Gauss gürültüsüyle sarsın ($\sigma = c = 2$; sarsılmamış kaydırılmış plan aday $0$ olarak tutulur).

<!--en:78236320-->
::: {.slide title="Vektörleştirilmiş Rastgele Atış Aramasını Gerçekleştirme"}

<!--en:20522ea4-->
[Arama Gerçekleştirimi]{.kicker}

<!--en:31af908f-->
$B$ durumluk bir yığın için `plan`, başlangıçtaki $n$ adımlı eylem dizisini `num_cand = 500` adaya sarsar (sarsılmamış diziyi $0$ indisinde tutar), torkları $[-c, c]$ aralığına kırpar ve tüm $B \times 500 \times 25$ adımı tek bir yığınlı `rollout_model` çağrısında değerlendirir:

<!--en:8194af88-->
::: {.slide title="Sıcak Başlangıçlı Kayan Ufuklu MPC Gerçekleştirimi"}

<!--en:1efc0615-->
[MPC Denetleyicisi]{.kicker}

<!--en:6b17dfb6-->
`mpc` önceki adımın kazanan planını bir kapanış içinde tutar, bir adım öne kaydırır (`plans[:, 1:]` ve ardından bir sıfır tork) ve yeni iyileştirilmiş planın yalnızca ilk torkunu (`plans[:, 0]`) uygular:

<!--en:a96316e4-->
600 gerçek adımda 5 tohum üzerinden sıcak başlangıç, 10 başlangıçlı test getirilerini $[-555, -165]$ aralığından (her adımda sıfırdan rastgele atış) **$[-155, -115]$** aralığına yükseltir.

<!--en:3fd1ee39-->
::: {.slide title="200 ile 600 Ortam Adımında Pendulum Yukarı Savurma"}

<!--en:d4dc47ef-->
[Birkaç Epizotta Yukarı Savurma]{.kicker}

<!--en:2216ffb8-->
1 rastgele epizottan (200 adım) başlayan `mpc_run`, toplanan tüm geçişler üzerinde modeli yeniden uyumlandırmayı, MPC planlayıcısını 10 sabit test başlangıcında puanlamayı ve MPC ile 1 yeni epizot toplamayı dönüşümlü yürütür:

<!--en:bef7598e-->
- **10 başlangıçlı kıyaslama ($\approx -170$ tavanı):** **600 gerçek adıma (3 epizot)** gelindiğinde her tohum $-165$ ile $-215$ arasında puan alır ve 5 tohumun 3'ü daha **tek rastgele epizot (200 adım)** sonrasında sarkacı yukarı savurur.

<!--en:4cd58738-->
::: {.slide title="Destek Dışı Dış Değerleme ve Kendi Kendini Düzeltme"}

<!--en:969f6682-->
[Kapsama Çözümlemesi]{.kicker}

<!--en:95c572e4-->
Tohum 3 ve 4 ilk rastgele epizottan (200 adım) sonra neden $\sim -1{,}500$ puan aldı da 600 adıma gelindiğinde başardı? 200 adımlık modeli planlayıcının *sonraki* yukarı savurma yörüngeleri boyunca değerlendirmek nedeni açığa çıkarır:

<!--en:62400eca-->
**Model iyimserliğiyle örtük keşif:** Tohum 3 ve 4'te ilk rastgele epizot sarkacı hiçbir zaman yatay çizginin üzerine çıkarmadığından 200 adımlık model üst yarı düzlemde **5 adım içinde $40^\circ$–$72^\circ$ hatalara** sahipti. Buna karşın başarısız bir MPC yukarı savurma girişimi bile sarkacı ziyaret edilmemiş o üst açılara iter ve bir sonraki yeniden uyumlandırmanın başarılı olması için oradaki gerçek fiziği kaydeder.

<!--en:634ba532-->
::: {.slide title="Deneyim ve Hesaplama: MPC Planlayıcısı ve SAC"}

<!--en:cb9ed94c-->
[Sistem Ödünleşimi]{.kicker}

<!--en:225829ee-->
- **Sıcak başlangıçlı MPC planlayıcısı:** Pendulum görevini **$200$–$800$ gerçek adımda** çözer, ancak test zamanındaki her denetim adımında $500 \times 25 = 12{,}500$ model çağrısı ($\sim\text{ms}$) değerlendirir.

<!--en:b5474f30-->
- **Modelsiz SAC (`UTD = 1` ila `10`):** **$1{,}600$–$7{,}500$ gerçek adıma** ihtiyaç duyar, ancak planlamayı $\theta$ politika ağırlıklarına amorti ederek test zamanında tek bir aktör ileri geçişi ($\sim\mu\text{s}$) çalıştırır.

<!--en:74390922-->
::: {.slide title="Bir Politika İyileştirme Operatörü Olarak Arama"}

<!--en:869634f4-->
[Aktörle Başlatılan Arama]{.kicker}

<!--en:2cb82625-->
- **$\hat{f}_\phi$ içinde monoton iyileştirme:** `plan` fonksiyonunun $0$ numaralı adayını aktörün kendi bozulmamış açılımıyla başlatmak, kazanan adayın en az aktörün planınınki kadar yüksek tahmin edilen getiriye ulaşmasını güvence altına alır.

<!--en:c1e414c0-->
::: {.slide title="Arama Etiketlerini Bir Aktör Ağına Damıtma" layout="tight"}

<!--en:383a7832-->
[Politika Damıtma]{.kicker}

<!--en:904e23d8-->
- **Aramayı $\pi_\theta$ içine amorti etme:** Aktörün belirlenimci ortalaması $c\tanh\mu_\theta(s)$ değerini $L_2$ kaybı aracılığıyla 500 adaylı arama eylemleri `improve(model, actor, obs)` üzerine regrese edin (`distill`).

<!--en:4abed4e7-->
::: {.slide title="Arama Etiketlerini Bir Aktör Ağına Damıtma (Kod)" layout="tight"}

<!--en:383a7832-2-->
[Politika Damıtma]{.kicker}

<!--en:9c32c6e1-->
::: {.slide title="Yinelenen Arama ve Damıtma (AlphaZero Döngüsü)"}

<!--en:c3adfeb8-->
[Arama ve Damıtma]{.kicker}

<!--en:6f2edf6c-->
- `search_and_distill` döngüsünün her turu $\hat{f}_\phi$ modelini yeniden uydurur, tampondaki 200 durumu aktörle başlatılan `improve` aramasıyla etiketler, $\bar{a}_\theta(s)$ çıktısını bu etiketlere regrese eder (`distill`) ve aramayla eylem seçerek 1 epizot toplar.

<!--en:1db86e1f-->
- **Aramayla eylem seçimi (mavi eğri):** $2$–$3$ tur ($400$–$600$ adım) içinde güvenilir biçimde sarkacı yukarı savurur.

<!--en:51ccdfcb-->
- **Tek başına aktör (turuncu eğri):** $-1{,}400$ düzeyinden $-200$ yönüne iyileşir; ancak ortak değişken kayması ve gürültülü 500 örneklemli atış etiketleri nedeniyle canlı aramanın gerisinde kalır.

<!--en:b3118d92-->
::: {.slide title="Dyna ve MBPO: Hayal Edilen Geçişler ile Yüksek UTD Karşılaştırması"}

<!--en:616b1f09-->
[Model Üretimi Veri]{.kicker}

<!--en:f5ba1b7a-->
- **Kısa dallanmış açılımlar (Janner vd., 2019):** Yapay verilerin uzun ufuk sürüklenmesi olmadan gerçek durum dağılımının yakınında demirli kalması için $\hat{f}_\phi$ içinde gerçek tampon durumlarından $k = 3$ adımlı açılımlar dallandırılır.

<!--en:df39a631-->
- **Eşleştirilmiş UTD ablasyonu (bizim çalıştırmalarımız):** Eşleştirilmiş `UTD = 10` değerinde, $95\%$ hayal edilmiş yığınların $-200$ düzeyine ulaşması $1{,}500$–$3{,}000$ gerçek adım, yalnızca gerçek deneyim tekrarının ulaşması ise $1{,}500$–$2{,}500$ adım sürdü: model gerçek adımları azaltmadı. Modelsiz yüksek UTD'li bir eleştirmen topluluğu da (REDQ, Chen vd., 2021) aynı şekilde MBPO'yu yakaladı.

<!--en:c0964c46-->
::: {.slide title="Kavram Kontrolü: Ufuklar, Farklar ve Topluluklar"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:d319f8f5-->
Şu üç model tabanlı tasarım sorusu üzerinde düşünün:

<!--en:5310b0cb-->
1. **Planlama ufku ödünleşimi:** Pendulum ortamında ($\Delta t = 0.05\text{ s}$), rastgele atış ufkunu $n = 25$ değerinden $n = 5$ değerine kısaltırsanız ne ters gider ve $n = 100$ değerine uzatırsanız ne ters gider?

<!--en:aff39415-->
2. **Neden durum farkları tahmin edilir?** MLP'yi doğrudan ham koordinatlarda $s'$ tahmin etmek yerine neden standartlaştırılmış artıkları $(s' - s)/\sigma_{\Delta s}$ tahmin edecek şekilde eğitiyoruz?

<!--en:8fb40609-->
3. **Model toplulukları:** Tohum 4'ün tek rastgele epizodu üzerinde farklı rastgele ilklemelerden $M = 5$ dinamik ağından oluşan $\hat{f}_{\phi_1}, \dots, \hat{f}_{\phi_5}$ topluluğunu eğitirseniz, tahminleri en çok nerede uyuşmazlık gösterir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:8e1a8e21-->
1. **$n = 5$ ($0.25\text{ s}$)** değerinde planlayıcı, en altta enerji pompalamanın $20$ adım sonra dik konuma yakınken karşılığını verdiğini göremeyecek kadar uzağı göremez; **$n = 100$ ($5.0\text{ s}$)** değerinde ise biriken açık döngü hataları geç adımlardaki tahmin edilen ödülleri saf gürültüye dönüştürür.

<!--en:d84aa0c0-->
2. $\Delta t = 0.05\text{ s}$ olduğunda $s' \approx s$ olur; dolayısıyla doğrudan tahmin kapasitesinin çoğunu $s' = s$ birim dönüşümünü öğrenmeye harcar ve standartlaştırılmamış MSE'ye $\Delta\cos\vartheta$ ($\text{var} \sim 0.01$) yerine $r \in [-16, 0]$ ödülü ($\text{var} \sim 20$) baskın çıkar.

<!--en:2b0b516e-->
3. Bu 5 ağ, eğitim verilerinin bulunduğu alt yarım çemberde yakından uzlaşır ve **ziyaret edilmemiş üst yarım çemberde güçlü biçimde uyuşmazlığa düşer**; bu da topluluk varyansını etkili bir epistemik belirsizlik sinyali haline getirir (PETS; Chua vd., 2018).

<!--en:96b6f310-->
::: {.slide title="Özet: Model Tabanlı Derin Pekiştirmeli Öğrenme"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:19c02b26-->
| Yöntem / bileşen | Matematiksel mekanizma | Temel üstünlük | Temel sınırlılık |

<!--en:17cd8704-->
| **Durum farkı MLP'si ($\hat{f}_\phi$)** | $\hat{s}' = s + \sigma_{\Delta s} f_\phi((s,a-\mu_x)/\sigma_x) + \mu_{\Delta s}$ | $200$ adımdan genel fiziği öğrenir | $k$ adımlı açılımlar boyunca biriken hata |

<!--en:cd69d0f4-->
| **Rastgele atışlı MPC** | $\operatorname{argmax}_{A^{(j)}} \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$, yalnızca $a_0^\star$ eylemini uygular | Yeniden planlama hata birikimini önler | Yüksek test zamanı hesaplaması ($J \times n$ model çağrısı) |

<!--en:ff913187-->
| **Kaydırılmış sıcak başlatma** | Adayları $t-1$ adımındaki $A^\star_{1:n}$ etrafında merkezler | İyi çok adımlı planları zaman boyunca taşır | Yerel yörünge kiplerine takılabilir |

<!--en:c38d41a2-->
| **Arama damıtma** | Aktörü $\bar{a}_\theta(s)$ aktörle başlatılan `improve(s)` üzerine regrese eder | Test zamanında hızlı $O(1)$ politika çıkarımı | Etiketler biriktirilmedikçe (DAgger) ortak değişken kayması |

<!--en:a09c3c17-->
| **Dyna / MBPO açılımları** | Eleştirmeni kısa $k$ adımlı model açılımlarıyla eğitir | Eleştirmen güncellemeleri için veriyi çoğaltır | Gerçek deneyim tekrarında eşleştirilmiş `UTD` çoğu kez eşit başarım gösterir |
