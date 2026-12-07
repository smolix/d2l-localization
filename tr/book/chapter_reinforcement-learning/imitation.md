<!--en:b69328c5-->
# Gösterimlerden Öğrenme

<!--en:6b6b50e3-->
Temeller kısmındaki her model etiketli örneklerden öğrendi: bir görüntü ve sınıfı, bir cümle ve sıradaki sözcüğü. Önceki bölüm, kimse etiket sağlamadığında ve bir etmen iyi eylemleri kötü olanları deneyerek bulmak zorunda kaldığında ne kadar çok şey kaybettiğini gösterdi. Çoğu zaman birisi bunun yerine bize doğrusunu gösterebilir. Usta bir sürücünün gördüklerini ve yaptıklarını, her andaki kamera görüntüsünü ve buna karşılık seçilen direksiyon açısını kaydettiğimizi varsayalım. Görüntüyü girdi ve direksiyon açısını etiket olarak alıp Fashion-MNIST üzerinde bir sınıflandırıcı eğittiğimiz gibi bu çiftlerden bir sürüş politikası eğitebilir miyiz?

<!--en:9d6af0a1-->
Dean Pomerleau 1980'lerin sonlarında Carnegie Mellon'da böyle bir ağ kurdu. Tek bir gizli katmana sahip ALVINN ağı, yol görüntülerini bir direksiyon yönüne eşleyerek bir minibüsü yol boyunca sürdü :cite:`Pomerleau.1989`; daha sonraki bir sürümü bir insanı izleyerek birkaç dakika içinde araç sürmeyi öğrendi :cite:`Pomerleau.1991`. Bu yönteme günümüzde *davranış klonlama* denir. Ne ortamın bir modeline ne de bir ödüle ihtiyaç duyar, yalnızca seçimleri kaydedilebilen bir uzman gerekir ve günümüzde bir uzmandan öğrenmenin en yaygın yoludur: bir dil modeline seçilmiş yanıtlar üzerinde ince ayar yapmak, şimdiye kadarki metnin durum ve sıradaki belirtecin eylem olduğu bir davranış klonlamadır.

<!--en:c92bd798-->
Pomerleau yöntemin zayıf noktasını da gördü. Sürücü minibüsü şeridin ortasında tuttuğundan kayıtlar hiçbir yol kenarı görünümü ve şeride geri yönelme örneği içermiyordu. Ağ bir kez saptığında daha önce kendisine hiç gösterilmemiş görüntüler görüyordu ve Pomerleau minibüsü şeride geri getirecek direksiyon açısıyla etiketlenmiş kaydırılmış yol görünümleri sentezlemek zorunda kaldı. Bir sınıflandırıcı eğitildiklerine benzer girdiler üzerinde sınanır, oysa bir politika bir sonraki adımda göreceği girdileri kendisi seçer. Bu bölüm bunun göl üzerinde neye mal olduğunu ölçer, maliyetin görevin uzunluğuyla nasıl büyüyebileceğini gösterir ve verileri, öğrenicinin kendi başına ulaştığı durumları uzmanın etiketleyeceği biçimde değiştirir.

<!--en:986d80b0-->
## Davranış Klonlama

<!--en:6afad21b-->
Bir *gösterim*, bir uzmandan kaydedilen bir yörüngedir. Davranış klonlama yalnızca uzmanın ziyaret ettiği durumları ve orada aldığı eylemleri tutar; hiçbir ödül ve hiçbir geçiş modeli kullanmaz. Gölde uzman, değer yinelemesinin :numref:`sec_valueiter` içinde hesapladığı en iyi $\pi^*$ politikasıdır; dolayısıyla bu bölümde $\pi^*$ hem en iyi politikayı hem de uzmanı adlandırır. Her komutun etmeni amaçlanan yönde hareket ettirdiği sakin buzu kullanıyoruz. Bu durumda uzman her epizotta başlangıçtan hedefe aynı altı hamlelik yolu yürür ve durumları tıpkı Pomerleau'nun kayıtlarındaki şerit ortası gibi gölün içinden geçen dar bir tüp oluşturur. Gölün modeli bilindiğinden her başarı oranını tam olarak hesaplayabilir ve örnekleme gürültüsü olmadan öğreniciyi uzmanla karşılaştırabiliriz.

<!--en:25d83aba-->
### Sınıflandırmaya İndirgeme

<!--en:35a34e73-->
Aşağıdaki hücre sakin gölü bir `TabularMDP` olarak, yani :numref:`sec_mdp` içindeki $\gamma$ iskontosuyla $P$ ve $r$ dizileri biçiminde kurar, `d2l.value_iteration` ile çözer ve her durumda en iyi eylemi alarak $V^*$ üzerine uygulanan Bellman operatörü `mdp.backup` üzerinden uzmanı okur. `demonstrations` uzmanı ortamda koşturur ve yalnızca ne gördüğünü ve ne yaptığını kaydeder:

<!--en:9fce0f97-->
Üç epizot 18 etiketli çift, yani aynı altı çifti üç kez verir; çünkü sakin buzda her uzman epizodu aynıdır: *aşağı*, *aşağı*, *sağ*, *aşağı*, *sağ*, *sağ*. Durum 0 ve 9'da *aşağı* ve *sağ* eşit kısalıktadır ve eşitlik *aşağı* lehine bozulur. Uzman donmuş 1, 2, 3, 6 ve 10 hücrelerini hiçbir zaman ziyaret etmez.

<!--en:e0f8a284-->
Davranış klonlama bu çiftlere :numref:`sec_softmax` kapsamında görüntülere ve etiketlere davranıldığı gibi davranır: durum girdidir, uzmanın eylemi sınıftır ve $\sum_i \log \pi_\theta(a_i \mid s_i)$ log-olabilirliğini maksimize ederek, yani çapraz entropiyi en aza indirerek $\theta$ parametreli bir $\pi_\theta(a \mid s)$ koşullu dağılımı oturturuz. İhtiyacımız olan tek şey parametreli bir politika ve onun üzerinde gradyan adımları atmanın bir yoludur.

<!--en:87eac8f6-->
### Politika Kapsayıcısı

<!--en:800c18c8-->
`Policy`, $s$ durumundaki puanların softmax çıktısı $\pi_\theta(\cdot \mid s)$ olacak biçimde bir durumu eylem başına bir puana eşleyen bir `policy` ağını ve parametreleri için bir `opt_pi` Adam optimize edicisini tutar. `log_prob`, bir durum yığını ve orada alınan eylemler için davranış klonlamanın maksimize ettiği büyüklük olan $\log \pi_\theta(a \mid s)$ değerini döndürür:

<!--en:ecb2886a-->
`tabular` kurucusu bir softmax regresyon modelidir: bir gömme tablosu her durum-eylem çifti için bir $\theta_{s,a}$ tercihi tutar, bir tamsayı durum kendi satırını indeksler ve bir softmax işlemi $\pi_\theta(\cdot\mid s)$ dağılımını üretir. Sıfır ilklemesi başlangıç politikasını tekdüze dağılımlı yapar.

<!--en:56149477-->
`seed` argümanı bu ve sonraki kurucuların inşa ettiği ağların rastgele ilklemesini sabitler. `seeded`, bir `with` bloğu içinde PyTorch'un CPU üretecini `seed` değerinden başlatır ve sonrasında üretecin durumunu geri yükler; böylece tohum kurucunun dışındaki hiçbir rastgele çekilişi etkilemez.

<!--en:8e8cfc6e-->
Tablo, bir hızlandırıcı üzerindeki atomik toplamalar yerine gradyanı tek bir matris çarpımı olan bir `nnx.Embed`, yani `d2l.Embed` (:numref:`subsec_utils_embed`) nesnesidir. Aynı satıra yapılan atomik toplamalar değişken bir sırayla ulaşır; bu nedenle bir adımın son bitleri ve büyük bir adım büyüklüğünde birçok adımdan sonra tüm eğitim çalıştırmaları bir yürütmeden diğerine değişirdi.

<!--en:a578aee7-->
Ortam NumPy tamsayıları ve dizileri alışverişi yaptığından sınırda üç metot dönüşüm yapar. `act`, ortama ulaşan tüm rastgeleliğin görünür tek bir kaynaktan gelmesi için çağıranın aktardığı bir NumPy üreteciyle $\pi_\theta(\cdot \mid s)$ dağılımından bir eylem örnekler. Örneklenen epizotların getirilerinin ortalamasını alan :numref:`sec_valueiter` içindeki `d2l.evaluate` eylem protokolünü izler. `act_greedy` en olası eylemi döndürür ve `log_prob_np` log-olasılıkları bir NumPy dizisi olarak döndürür:

<!--en:19c129d1-->
Hesapladıkları hiçbir şeyin türevi alınmadığından bu üç metot `torch.inference_mode` altında çalışır.

<!--en:599c107e-->
`act` ve `act_greedy` ağı `d2l.forward_np` üzerinden çalıştırır; `log_prob_np` ve aşağıdaki `policy_step`, derlenmiş kodun yığın büyüklükleri arasında yeniden kullanılması için yığınlarını `d2l.padded` ile bir kova uzunluğuna dolgular; `d2l.shared_adam` derlenmiş güncellemelerin paylaşılması için aynı öğrenme oranına sahip her etmene tek bir optimize edici verir. Bu yardımcılar :numref:`sec_utils` içindedir. `nnx.value_and_grad` kendisine verilen modüle göre türev aldığından ve güncelleme o modülü geri aktardığından `log_prob` isteğe bağlı bir `policy` argümanı alır. JAX gradyanları yalnızca böyle bir dönüşümün içinde hesaplar.

<!--en:c169ca01-->
Küçük bir durum kümesi üzerindeki bir politika için `probs`, bu bölümdeki tam hesaplamalar amacıyla tüm $\pi_\theta(a \mid s)$ tablosunu öğreniciden bir dizi olarak okur:

<!--en:68fa13d0-->
### Klonu Uydurma

<!--en:6e72879f-->
Klonu oturtmak, her $w_i$ ağırlığı bire eşit olmak üzere $\frac{1}{n}\sum_i w_i \log \pi_\theta(a_i \mid s_i)$ üzerinde gradyan yükselişi yapmaktır. `policy_step`, bir durumlar, eylemler ve ağırlıklar yığını için bu amaç üzerinde bir optimize edici adımı atar:

<!--en:480f0f64-->
Ağırlıklar bir NumPy dizisi, yani veri olarak gelir ve içlerine hiçbir gradyan akmaz. Davranış klonlama için tümü birdir.

<!--en:fd83b020-->
Oturtma işlemi ne kadar sürmelidir? Yakınsayana kadar eğitildiğinde durum başına bir satıra sahip bir tablo gösterilen altı eylemi bire bir kopyalar ve sakin buzda klon her seferinde uzmanın yolunu yürürdü. Gerçek sınıflandırıcılar tam değildir: birbirine benzeyen girdiler, sınırlı kapasite ve gürültülü etiketler eğitim dağılımı üzerinde bir miktar hata bırakır. Klona böyle bir hata vermek için `clone`, $\pi_\theta$ gösterilen eylemlerle çiftler üzerindeki ortalamada en fazla $\varepsilon = 0.2$ olasılıkla uyuşmazlığa düşene kadar birim ağırlıklarla `policy_step` çağrısı yapar. Durdurma kuralı $\varepsilon$ değerini sabitler, böylece bu bölümdeki her karşılaştırma uyum hatasını sabit tutar:

<!--en:4216b5ce-->
On dört Adam adımı uyuşmazlığı 0.182 değerine indirir. Gösterilen her durum eşit sıklıkta görünür ve aynı gradyanı alır; dolayısıyla durum 9 satırının gösterdiği gibi altı satırın her biri uzmanın eylemi üzerinde 0.818 ve diğer üçünün her biri üzerinde 0.061 olasılıkla tamamlanır. Durum 10 gösterimlerde hiç yer almaz. Satırı hiçbir gradyan almaz ve tekdüze dağılımlı kalır, bu nedenle klon orada uzmanla dört seferin üçünde uyuşmazlığa düşer. Verileri tekrarlamak uyumu değiştirmez: altı çiftin üç kopyası üzerindeki ortalama kayıp tek bir kopya üzerindeki ortalama kayıpla aynıdır; dolayısıyla bir uzman epizodunun klonu ile yüz uzman epizodunun klonu aynı tablodur.

<!--en:94193d26-->
## Dağılım Kayması

<!--en:6a40f976-->
### Eğitim ve Devreye Alma

<!--en:417e3491-->
Bir sınıflandırıcının garantisi eğitim verilerinin geldiği dağılıma atıfta bulunur. Davranış klonlama uzmanın ziyaret ettiği durumlar üzerinde eğitilir ve kendi eylemlerinin ürettiği durumlar üzerinde devreye alınır. Klonu iki biçimde devreye alıyoruz: en olası eylemi seçerek açgözlü biçimde ve bir dil modelinin sıradaki belirtecini örneklediği gibi `act` ile $\pi_\theta$ dağılımından örnekleyerek.

<!--en:3fbc8f76-->
Göl bilindiğinden bir politikanın durum dağılımı örneklenmek yerine hesaplanabilir. $d^\pi_t(s)$, $\pi$ politikasının $t$ adım sonrasında $s$ durumunda olma olasılığı olsun. Tüm kütle başlangıç durumunda olacak biçimde başlar ve bir adım kütleyi politika ile çekirdek üzerinden taşır:

<!--en:15a42a7f-->
Sonraki adımda $s'$ durumundaki kütle, politikanın seçtiği eylemler altında her durumun oraya gönderdiği kütledir. `visitation` bu özyinelemeyi gölün 100 adımlık süre sınırı boyunca yürütür; hedef ve delikler bir epizodu sonlandırıp kütlelerini koruduğundan 100 adım sonrasında hedefteki kütle başarı olasılığıdır. `d2l.evaluate` fonksiyonunun bir Monte Carlo çalıştırması örnekleyen klon için bu tam sayıyı kontrol eder:

<!--en:7c9ff1fd-->
Uzman her seferinde hedefe ulaşır, açgözlü klon da öyle: gösterilen her satırın en olası eylemi uzmanın eylemidir, dolayısıyla açgözlü klon uzmanın yolunu yürür. Örnekleyen klon ise epizotlarının %66'sında hedefe ulaşır ve geri kalanında bir deliğe düşer; örneklenen 1000 epizot kendi gürültü sınırları içinde bununla uyuşur. Sakin buzda klonun kendi seçimleri dışında hiçbir şey rastgele değildir; bu nedenle yolun dışına attığı her adım kendi yanlış eylemlerinden biridir.

<!--en:92d1bf5b-->
Suçlu sınıflandırıcı mıdır? Sıradaki hücre klonun uzmanla üç durum kümesi üzerinde ne sıklıkla uyuşmazlığa düştüğünü ölçer: eğitim çiftleri, 100 yeni uzman epizodunun durumları ve ziyaret sıklığıyla ağırlıklandırılmış olarak klonun kendisinin ziyaret ettiği durumlar. Ardından 1, 10 ve 100 uzman epizodunu klonlar:

<!--en:02dfcbe6-->
Yeni uzman epizotlarında klon eğitim çiftleriyle aynı sıklıkta, zamanın %18'inde hata yapar; dolayısıyla genelleme farkı yoktur: gösterimler uzmanın dağılımını kapsar. Burada daha fazla uzman verisi yardımcı olamaz: yeni hiçbir durum eklemez ve tekrarlanan altı çiftin her klonu zamanın %66'sında başarılı olan aynı tablodur. Kendi durumlarında ise klon daha sık, zamanın %22'sinde hata yapar; çünkü bunların bir kısmı verisinin olmadığı ve $3/4$ olasılıkla uyuşmazlığa düştüğü hücrelerdir. Politikanın sınandığı durumlar kayar ve bu kaymayı bizzat kendi eylemleri yaratır. Buna *dağılım kayması* denir. Altı adımlık bir görevde bu kayma küçüktür ve :numref:`subsec_il_state_divergence` kaybın ne kadarını bunun doğurduğunu ölçer.

<!--en:c28616b4-->
### Eksik Kapsama

<!--en:c837160f-->
Eksik kapsama farklı bir başarısızlıktır. Kaygan buzda uzmanın kendisi de kayar, bu yüzden ziyaret ettiği durumlar kümesi rastgeledir ve birkaç epizot doğru eylemin önemli olduğu bir durumu kaçırabilir. Sıradaki hücre kaygan gölü ve en iyi politikasını kurar, her $n$ için $n$ uzman epizodundan oluşan 200 veri kümesi çeker ve her veri kümesinin açgözlü klonunu tam olarak değerlendirir. Bu klon gösterilen her durumda uzmanın eylemini seçer; diğer her durumda satırı düzgündür ve eşitlik eylem 0 lehine bozulur. Hücre 600 klon oturtmak yerine bu tabloyu doğrudan yazar:

<!--en:8f888116-->
Tek bir epizotla yaklaşık üç veri kümesinden biri uzmanın başarı oranının yarısının altında kalan bir klon verir; üç epizotla yüzde bir veya iki; on epizotla 200 kümenin hiçbiri. Uzman verileri biriktikçe eksik kapsama ortadan kalkar. Dağılım kayması ise ortadan kalkmaz; çünkü klonun kendi hataları yoluyla ulaştığı durumlar uzmanın hiçbir zaman ziyaret etmediği durumlardır.

<!--en:97eac60b-->
## Biriken Hata

<!--en:e48dbf40-->
### Karesel ve Doğrusal Hata Büyümesi

<!--en:0d4ab126-->
Uzmanın göldeki yolu altı hamle uzunluğundadır. Görev daha uzun olduğunda adım başına bir hatanın maliyeti nasıl büyür? Gözetimli öğrenme tek bir karardaki hata olasılığını sınırlar. Ardışık bir görevde ise erken bir hata sonraki tüm durumları değiştirir ve sonraki tüm ödüllere mal olabilir. Gösterimler durumları uzmanın $d^{\pi^*}_t$ dağılımlarından örneklediğinden davranış klonlama klonun hata oranını yalnızca orada kontrol eder, başka hiçbir yerde etmez.

<!--en:f6d9ac75-->
**Önerme (biriken hata).** *Her adımda $[0, 1]$ aralığında ödüllere sahip $T$ adımlık epizodik bir görevi ve durum uzmanın $d^{\pi^*}_t$ dağılımından çekildiğinde her $t$ adımında uzmanla en fazla $\varepsilon$ olasılıkla uyuşmazlığa düşen bir $\hat\pi$ politikasını ele alalım. (i) $\hat\pi$ politikasının beklenen getirisi uzmanın getirisinin en fazla $\varepsilon T(T+1)/2 \leq \varepsilon T^2$ kadar gerisinde kalır ve $\varepsilon T \leq 1$ olduğu her durumda eksiğin bu mertebede olduğu görevler vardır. (ii) Bunun yerine durum kendi $d^{\hat\pi}_t$ dağılımından çekildiğinde $\hat\pi$ en fazla $\varepsilon$ olasılıkla uyuşmazlığa düşüyorsa ve uzmanın davranışının izlediği tek bir yanlış eylem en fazla $u$ maliyete yol açıyorsa eksik en fazla $u \varepsilon T$ olur* :cite:`Ross.Bagnell.2010`.

<!--en:e717e562-->
**İspat.** (i) $\hat\pi$ politikasını ve uzmanı aynı başlangıçtan aynı ortam rastgeleliğiyle çalıştırın; böylece $\hat\pi$ uzmanın almayacağı bir eylemi ilk kez alana kadar yörüngeleri çakışır. Uzmanın $t$ adımındaki durumu $d^{\pi^*}_t$ dağılımından çekilir ve ilk uyuşmazlık yalnızca $\hat\pi$ o durumda uyuşmazlığa düşerse $t$ adımına denk gelebilir; bunun olasılığı da en fazla $\varepsilon$ değeridir. O andan itibaren $\hat\pi$ en fazla sayısı $T-t+1$ olan $t, \ldots, T$ adımlarının ödüllerini kaybedebilir. $t$ üzerinden toplandığında eksik en fazla $\sum_{t=1}^{T} \varepsilon (T-t+1) = \varepsilon T(T+1)/2$ olur. (ii) $\pi_0$ uzman ve $\pi_T$ ise $\hat\pi$ olacak biçimde $\pi_k$ ilk $k$ adım boyunca $\hat\pi$ politikasını ve sonrasında uzmanı izlesin. Ardışık iki melez politika $\pi_{k-1}$ ve $\pi_k$ yalnızca $d^{\hat\pi}_k$ dağılımından çekilen bir durumda alınan $k$ adımındaki eylemde farklılaşır. Bu eylem uzmanla en fazla $\varepsilon$ olasılıkla uyuşmazlığa düşer ve uzmanın davranışının izlediği bir uyuşmazlık en fazla $u$ maliyete yol açar. Uzmanın getirisi eksi $\hat\pi$ getirisi, ardışık melezler arasındaki $T$ farkın toplamıdır ve dolayısıyla en fazla $u \varepsilon T$ kadardır. $\blacksquare$

<!--en:56768b55-->
İkinci kısım :citet:`Kakade.Langford.2002` tarafından verilen teleskopik toplam argümanıdır. $\varepsilon$ değeri $T$ adım üzerindeki adım başına hata oranlarının maksimumu yerine ortalamasıysa (i) kısmındaki toplam yine en fazla $\varepsilon T^2$ olur. (i) kısmı ilk hataya sonrasında gelen her şeyi yükler, çünkü sonrasında politika hatasını hiçbir şeyin denetlemediği durumlardadır. (ii) kısmı $\varepsilon$ ölçümünü politikanın kendi durumlarına taşır ve yalnızca $u$ küçük olduğunda, yani görev tek bir yanlış eylemden toparlanmaya izin verdiğinde yararlıdır. Tek bir hata ölümcülse $u$ kalan ufuk kadar büyüktür ve (ii) kısmı yeniden $\varepsilon T^2$ mertebesini verir.

<!--en:330cdd33-->
Gölün ufku sabit olduğundan $T$ ile büyümeyi bunun yerine $T$ adımlık bir zincir üzerinde izliyoruz. Uzman her adımda sağa hareket eder ve adım başına bir kazanır. İki taklitçi her adımda ondan bağımsız olarak $\varepsilon$ olasılıkla uyuşmazlığa düşer. *Klonlanmış* taklitçi için bir hata kalıcıdır: zincirden ayrılarak kendisine hiç gösterilmemiş durumlara geçer ve sonrasında hiçbir şey kazanamaz; dolayısıyla $t$ adımının ödülünü $(1-\varepsilon)^t$ olasılıkla kazanır. *Toparlanan* taklitçi bir adım sonra zincire geri döner, böylece bir hata tam olarak bir ödüle mal olur ($u = 1$ ile (ii) kısmı) ve $t$ adımının ödülünü $1-\varepsilon$ olasılıkla kazanır. Aşağıdaki hücre $\varepsilon = 0.01$ ve 64'e kadar $T$ için kaybedilen getiriyi tam olarak hesaplar:

<!--en:fcb2ad1a-->
Logaritmik eksenlerde klonlanmış taklitçi karesel $\varepsilon T(T+1)/2$ referansına yakın kalır ($T = 10$ için %3 ve $T = 30$ için %10 içinde) ve $\varepsilon T$ büyüdükçe kademeli olarak onun altına iner, çünkü ilk hata yalnızca bir kez gerçekleşebilir: ilk uyuşmazlık $t$ adımına sınırın yüklediği $\varepsilon$ değerinden daha küçük olan $\varepsilon(1-\varepsilon)^{t-1}$ olasılıkla düşer. (i) kısmının gerektirdiği üzere referansın üzerine hiçbir zaman çıkmaz. Toparlanan taklitçi tam olarak $\varepsilon T$ kaybeder. $T = 64$ değerinde klonlanmış taklitçi yaklaşık 17 ödül, toparlanan ise yaklaşık 27 kat daha az olan 0.64 kaybeder. Alıştırma :exref:`ex_imitation-chain-closed-form` her iki eğriyi kapalı biçimde türetir.

<!--en:8c4c625c-->
### Klonun Kaybının Ayrıştırılması

<!--en:4f23af7c-->
Göle geri dönersek, klonun 34 puanlık kaybının ne kadarı dağılım kaymasından kaynaklanır? Klon iki biçimde başarısız olabilir. Eğitildiği altı durumdan birindeki yanlış bir eylemle doğrudan uzmanın yolundan bir deliğe düşebilir; bu, uzmanın dağılımı üzerindeki $\varepsilon$ hatasıdır ve bunu yalnızca daha iyi bir uyum ortadan kaldırır. Ya da yoldan ayrılarak verisinin olmadığı bir hücreye geçip oradan başarısız olabilir; bu da kaymadır. Sıradaki hücre `visitation` fonksiyonunun klonun yoldan ne sıklıkla ayrıldığını ölçmesi için yol dışındaki hücreleri yutucu yapar ve yolda kalan epizotlar ile yoldan ayrılanların ne sıklıkla hedefe ulaştığını karşılaştırır. Son satırı hem yol üzerinde hem de yol dışında her hücrede klonun %18 hatasına sahip bir öğreniciyi değerlendirir:

<!--en:a8d93a85-->
Klon, her zaman durum 0'dan hücre 1'e veya durum 9 ya da 14'ten hücre 10'a giden yanlış bir eylem yoluyla epizotlarının %17'sinde yoldan ayrılır (:numref:`fig_rl_compounding_error`). Yolda kalan epizotlar zamanın %72'sinde, yoldan ayrılan epizotlar ise %39'unda hedefe ulaşır. Kayıp da buna göre bölünür. 34 puanın 24'ü doğrudan yolun kendisinden düşmelerdir ($0.828 \times 0.285$) ve 10'u yoldan ayrıldıktan sonraki başarısızlıklardır ($0.172 \times 0.606$). Her hücrede klonun hatasına sahip bir öğrenici zamanın %73.5'inde hedefe ulaşırdı; dolayısıyla yol dışındaki etiketler 34 puanın 10'dan az olan yaklaşık 7.5 puanını geri kazanabilir, çünkü etiketli bir hücre bile zamanın %18'inde hata yapar. Bu gölde dağılım kayması klonun kaybının yaklaşık beşte birini açıklar. Geri kalanı hem yol üzerinde hem de yol dışında hiçbir veri değişikliğinin ortadan kaldıramayacağı %18 hatanın kendisidir. Daha uzun bir yolda klon yoldan çok daha sık ayrılır; alıştırma :exref:`ex_imitation-dagger-s-budget` bunun $8 \times 8$ gölde kaybın iki parçasına ne yaptığını bulur.

<!--en:d28756ab-->
![Bu bölümdeki klonun sakin gölde gittiği yerler. Mavi oklar uzmanın altı hamlelik yolunu işaretler. Her hücre, eylemlerini örnekleyen ve uzmanın durumlarında uzmanla $\varepsilon = 0.18$ olasılıkla uyuşmazlığa düşen devreye alınmış klonun 100 adımlık sınır içinde o hücreye girme olasılığını gösterir; koyu hücrelere daha sık girilir. Kesikli oklar klonun yoldan ayrılarak verisinin olmadığı ve tekdüze davrandığı hücrelere çıkışlarıdır: 0'dan 1'e ve 9 veya 14'ten 10'a. Klon hedefe $0.66$ olasılıkla ulaşır; geri kalanın çoğunu yolun yanındaki 5 ve 12 numaralı delikler alır.](../img/mdl-rl-compounding-error.svg)

<!--en:1c571f9c-->
## Etkileşimli Veri Toplama

<!--en:a81a5e9e-->
### Veri Kümesi Toplama

<!--en:fa9487b6-->
Daha fazla gösterim bu kaymayı düzeltemez, çünkü uzman klonun hata yaptığı hücreleri hiçbir zaman ziyaret etmez. Öğrenicinin oraları ziyaret etmesi ve uzmanın da oraları etiketlemesi gerekir. Veri kümesi toplama anlamına gelen *DAgger* tam olarak bunu yapar :cite:`Ross.Gordon.Bagnell.2011`: mevcut öğreniciyi çalıştırır, uzmana öğrenicinin ziyaret ettiği her durumda hangi eylemi alacağını sorar, bu çiftleri veri kümesine ekler ve yeniden oturtur (:numref:`fig_rl_dagger_loop`). Model, kayıp, optimize edici ve durdurma kuralı oldukları gibi kalır; yalnızca veriler değişir.

<!--en:71585537-->
![DAgger'ın bir turu. Öğrenici durumları seçer ve uzman etiketleri sağlar: öğrenici çalıştırılır, uzman öğrenicinin ziyaret ettiği her durumda alacağı eylemi söyler ve bu çiftler öğrenicinin yeniden oturtulduğu veri kümesine katılır. İlk veri kümesi uzmanın kendi gösterimleridir.](../img/mdl-rl-dagger-loop.svg)

<!--en:5d92c5f0-->
`relabel`, öğreniciyi devreye alındığında yaptığı gibi örnekleyerek `act` ile çalıştırır ve durumlarını uzmanın eylemleriyle etiketler:

<!--en:4d3d38e4-->
`dagger` üç gösterimden başlar, her biri on öğrenici epizodundan oluşan dört tur çalıştırır, her turdan sonra `clone` ile yeniden oturtur ve her öğreniciyi tam olarak değerlendirir. :numref:`sec_utils` içindeki `d2l.run_seeds` bunu on tohum için çalıştırır ve sonuçları üst üste dizer:

<!--en:96c9c87f-->
Tur 0, 0.66 düzeyindeki davranış klonlamadır. Her tur çoğu yolun altı durumunda ve ara sıra yol dışındaki bir hücrede olmak üzere yaklaşık 65 etiket ekler. Dört tur, yani birkaç yüz etiket içinde on tohum üzerindeki ortanca, hangi on tohum olduğuna bağlı olarak her hücrede klonun hatasına sahip bir öğrenicinin 0.735 değerinde veya yakınında, 0.70 ile 0.735 arasına ulaşır; her tohumda dördüncü turun öğrenicisi davranış klonlamanın üzerindedir. İstediğiniz sayıda uzman etiketiyle davranış klonlama 0.66 düzeyinde kalır. DAgger kaybın yol dışındaki durumlardan kaynaklanan kısmını geri kazanır. Uzmana kalan fark uyumun kendisinin %18 hatasıdır ve DAgger buna dokunmaz. Öğrenici 0.735 değerine yaklaşık olarak değil tam olarak oturur: Adam her parametrenin adımını o parametrenin kendi gradyanlarının büyüklüğüne böler ve etiketli bir satırın gradyanı etiket sayısı çarpı tüm etiketli satırlarda ortak olan bir çarpandır; bu nedenle her etiketli satır ne sıklıkla etiketlenmiş olursa olsun aynı 0.818 değerinde biter. Dolayısıyla öğrenici hangi hücrelerin etiket taşıdığıyla belirlenir ve ulaştığı her hücre bir etikete sahip olduğunda 0.735 öğrenicisi haline gelir.

<!--en:21049617-->
Turların monoton biçimde iyileşmesi gerekmez. Bazı tohumlarda bir tur başarıyı hafifçe, en kötü durumda 0.649 değerine düşürür ve alıştırma :exref:`ex_imitation-dagger-guarantee` bunun nedenini bulur. :citet:`Ross.Gordon.Bagnell.2011` tarafından verilen garanti son öğreniciyle değil, dizideki en iyi öğreniciyle ya da diziden rastgele çekilen bir öğreniciyle ilgilidir. Birçok veri toplama turu, biriken veri kümesi üzerinde eğitilen pişmanlıksız bir öğrenici ve özgün analizde toplama sırasında uzman ve öğrenici eylemlerinin bir karışımını varsayar. Ayrıca öğrenicinin ulaştığı tüm durumları etiketlemek üzere hazır bekleyen bir uzmana ihtiyaç duyar. Önceki tüm turların verilerini saklamak, oturtulan politikanın yalnızca en son yörüngelerine bağımlı kalmasını önler.

<!--en:eb460ec4-->
### Davranış Klonlama Olarak Gözetimli İnce Ayar

<!--en:c267efa5-->
:numref:`sec_mdp` içindeki belirteç MDP'si, bir dil modelinin gözetimli ince ayarını bir davranış klonlama örneği haline getirir. Durum bağlamdır, yani şimdiye kadar yazılan belirteçlerle birlikte istemdir; eylem sıradaki belirteçtir; geçiş onu bir olasılıkla sona ekler; ve seçilmiş yanıtlar uzmanın gösterimleridir. İnce ayarın çapraz entropisi, her yanıtın belirteçleri üzerinden toplanmış davranış klonlamanın negatif log-olabilirliğidir. $T$ ufku yanıtın uzunluğudur ve $u$, model sonrasında iyi devam ederse tek bir yanlış belirtecin maliyetidir: alışılmadık ama zararsız bir sözcük için küçüktür, sonraki her adımın üzerine inşa edildiği bir hesaplamanın başlarındaki yanlış bir rakam içinse büyüktür. Devreye alındığında model kendi belirteçlerini örnekler ve bunlara koşullandırır; dolayısıyla yanıt uzadıkça bağlamları seçilmiş yanıtların bağlamlarından uzaklaşır.

<!--en:f1db1044-->
Bir dil modeli için DAgger, modelin kendi öneklerini etiketleyen bir uzmana ihtiyaç duyar: öğrencinin ürettiği her bağlam için sırada hangi belirteç gelmelidir. İnsanlar bunu milyonlarca önek için yapamaz ama daha büyük bir model yapabilir. Politika içi damıtım, bir öğretmen modelin sonraki belirteç dağılımlarını etiket olarak alıp bir öğrenciyi kendi örnekleri üzerinde eğitir :cite:`Agarwal.Vieillard.Zhou.ea.2024`; bu, öğretmenin hazır bekleyen uzman olduğu DAgger yöntemidir. Davranış klonlama aynı zamanda yalnızca sabit bir veri kümesinin bulunduğu çevrim dışı pekiştirmeli öğrenmede standart ilk temel çizgidir ve :numref:`sec_offline` çevrim dışı yöntemleri onunla karşılaştırır.

<!--en:8db2ea81-->
Davranış klonlama bir uzmanın kayıtlı seçimlerini yalnızca bir sınıflandırıcıyla politikaya dönüştürür ve DAgger yalnızca verileri değiştirerek kaybının öğrenicinin kendi durumlarından gelen kısmını ortadan kaldırır. Her ikisi de bir uzmana ihtiyaç duyar: biri gösterim yapan, DAgger içinse öğrenicinin yaptığı her şeyi etiketlemek üzere hazır bekleyen bir uzman. Hiçbir uzman olmadığında geriye iki yol kalır. Ortamın kuralları biliniyorsa ve türevi alınabiliyorsa iyi eylemler onlardan hesaplanabilir ve :numref:`sec_optimal_control` bunu sürekli durumlar ve eylemler için yapar. Kurallar da bilinmiyorsa $w_i = 1$ ağırlığı eylemin ne kadar iyi sonuçlandığını söyleyen bir sayıyla değiştirildiğinde klonlama güncellemesi yine geçerli olur. :numref:`sec_policygradient` bu ağırlığı ödülden türetir.

<!--en:30ac03ff-->
## Özet

<!--en:8ef07467-->
Davranış klonlama bir $\pi_\theta(a \mid s)$ politikasını bir uzmanın durum-eylem çiftlerine softmax regresyonu olarak çapraz entropiyle oturtur ve ne bir geçiş modeline ne de bir ödüle ihtiyaç duyar; her oturtma adımı birim ağırlıklarla log-olasılıklar üzerinde bir gradyan adımıdır. Bu uyum politikanın uzmanın durum dağılımı üzerindeki hatasını kontrol eder, ancak devreye alınan politika kendi eylemlerinin ürettiği durumları ziyaret eder. Uzmanın durumları üzerindeki adım başına bir $\varepsilon$ hatası $T$ adım boyunca getiride $\varepsilon T(T+1)/2$ kadarına mal olabilirken, tek bir hata en fazla $u$ maliyete yol açtığında politikanın kendi durumları üzerindeki aynı hata en fazla $u \varepsilon T$ maliyete yol açar. Sakin gölün altı hamlelik yolunda daha fazla uzman verisi klonu değiştiremez ve uzmanın hiç ziyaret etmediği durumlara kayma kaybının yaklaşık beşte birini oluşturur. DAgger öğrenicinin kendi durumlarını uzmanın eylemleriyle etiketler ve yalnızca verileri değiştirerek bu kısmı geri kazanır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:709f0dd5-->
1. **Kapalı biçimde zincir.** :numref:`subsec_il_error_bounds` içindeki zincir deneyinde bir taklitçi her $t = 1, \ldots, T$ adımında uzmanla bağımsız olarak $\varepsilon$ olasılıkla uyuşmazlığa düşer. Klonlanmış taklitçi $t$ adımının ödülünü yalnızca $t$'ye kadarki her adımda uzmanla uyuştuysa kazanır. Toparlanan taklitçi ise $t$ adımında uyuştuğu her seferde kazanır.
    1. Klonlanmış taklitçinin uzmana karşı kaybettiği beklenen $G(T)$ getirisini kapalı biçimde türetin ve toparlanan taklitçinin $\varepsilon T$ kaybettiğini gösterin. Her ikisini de $\varepsilon = 0.01$ ve $T = 64$ için yazdırılan değerlerle karşılaştırın.
    1. $G(T)$ ifadesini $\varepsilon$ cinsinden ikinci mertebeye kadar açın. Birinci mertebe terimin önermedeki $\varepsilon T(T+1)/2$ sınırı olduğunu gösterin ve ikinci mertebe terimi bulun. Bu terimin işareti klonlanmış eğrinin referansa göre nerede durduğu hakkında ne söyler? $\varepsilon = 0.01$ için hangi ufka kadar birinci mertebe terim $G(T)$ değerinin %10 komşuluğunda kalır?
    1. $\varepsilon T \gg 1$ olduğunda $G(T)$ nasıl büyür ve bu nedenle karesel rejim $\varepsilon T$ üzerinde hangi koşulu gerektirir? Grafiğin sağ ucu olan $\varepsilon = 0.01$ ve $T = 64$ değerlerinde iki kaybın oranını hesaplayın ve iki referansın oranı olan $(T+1)/2$ ile karşılaştırın.
   :exlabel:`ex_imitation-chain-closed-form`

<!--en:12ae6aa0-->
1. **Davranış klonlama olarak ince ayar.** :numref:`subsec_il_sft`, bir dil modelinin gözetimli ince ayarını davranış klonlamayla özdeşleştirir: bağlam durumdur, sıradaki belirteç eylemdir ve seçilmiş yanıtlar gösterimlerdir.
    1. :numref:`subsec_il_error_bounds` içindeki önerme her adımda aynı $\varepsilon$ hata oranını varsayar. İnce ayar yapılmış bir model seçilmiş yanıtlar boyunca küçük ve sabit bir oranda hata yaparken kendi yanıtları boyunca konumla birlikte büyüyen bir oranda hata yapabilir. Nedenini açıklayın ve önermenin hangi kısmının bu durumda modeli betimlediğini belirtin.
    1. Sayıları bir yana, insanlar bir dil modeli için neden zayıf bir DAgger etiket kaynağıdır? Politika içi damıtım öğrencinin her önekini tek bir belirteç yerine öğretmenin tüm sonraki belirteç dağılımıyla etiketler. Ortaya çıkan kaybı yazın ve öğretmen tüm olasılığını tek bir belirtece verdiğinde bunun davranış klonlama kaybına indirgendiğini gösterin.

<!--en:8caec13f-->
1. [code] **Kapsama için gereken gösterimler.** ● :numref:`subsec_il_distribution_shift` içindeki kapsama hücresi `mdp_ice` kaygan gölünü ve en iyi politikası olan `pi_ice` politikasını kurar. Belirlenimci bir `pi` politikasının hedefe ulaşma olasılığı `visitation(mdp_ice, one_hot[pi])` sonrasında hedefteki kütledir.
    1. Sonlandırıcı olmayan her $s$ durumu için eylem 0'ı seçtiği $s$ durumu dışında `pi_ice` politikasını izleyen politikanın başarı olasılığını hesaplayın. Bu sapma başarı olasılığını `pi_ice` değerinin yarısının altına düşürüyorsa $s$ durumuna kritik deyin. Hangi durumlar kritiktir?
    1. $q_s$, bir uzman epizodunun $s$ durumunu ziyaret etme olasılığı olsun. `visitation` fonksiyonunun `absorbing` argümanıyla $q_s$ değerini tam olarak hesaplayın: $s$ durumunu yutucu yapın ve 100 adım sonrasında $s$'deki kütleyi okuyun. Sonlandırıcı olmayan hangi durum $q_s = 0$ değerine sahiptir ve bu durum herhangi bir miktardaki uzman verisi için ne anlama gelir? Üç epizottan oluşan bir veri kümesinin durum 13'ü hiç ziyaret etmeme olasılığı nedir?
    1. Kritik durumları bağımsız kabul ederek, $q_s$ değerlerinden $n \in \{1, 3, 10\}$ uzman epizodunun bazı kritik durumları gösterilmemiş bırakma olasılığını öngörün ve bu öngörüyü hücrenin yazdırdığı oranlarla karşılaştırın. Öngörü çok mu yüksek yoksa çok mu düşüktür ve bu durum farklı kritik durumlara yapılan ziyaretler hakkında ne söyler?
   :exlabel:`ex_imitation-demonstrations-coverage`

<!--en:9e1e5755-->
1. [code] **Daha uzun bir yolda DAgger.** ● $4 \times 4$ sakin gölde dağılım kayması klonun kaybının yaklaşık beşte birini oluşturur. Deneyi en iyi yolu 14 hamle süren $8 \times 8$ sakin gölde, `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=False)` üzerinde tekrarlayın: `env`, `mdp`, `pi_star`, `demo_s` ve `demo_a` nesnelerini yeniden kurun ve bu bölümün hücrelerini yeniden çalıştırın.
    1. Örnekleyen klonun başarı olasılığını, uzmanın yolundan ayrılma olasılığını ve her hücrede klonun hatasına sahip bir öğrenicinin başarı olasılığını hesaplayın. Klonun kaybının hangi payı yoldan ayrıldıktan sonra ortaya çıkar ve hangi payı yol dışındaki etiketler geri kazanabilir? Yolun uzunluğuyla birincisi büyürken ikincisi neden büyümez?
    1. On tohum için DAgger çalıştırın ve en az o kadar uzman etiketi üzerindeki davranış klonlamanın yanında başarı oranını uzman sorgusu sayısına karşı çizin.
    1. Tablosal bir politika durum başına en fazla bir etikete ihtiyaç duyar. Her turdan sonra DAgger'ın etiketlediği farklı durumları sayın ve uzmana yalnızca etiketi olmayan durumlarda sorsaydı kaç sorguya ihtiyaç duyacağını tahmin edin.
   :exlabel:`ex_imitation-dagger-s-budget`

<!--en:2a7f3bd8-->
1. **DAgger'ın garantisi.** ● :citet:`Ross.Gordon.Bagnell.2011` analizinde $i$ yinelemesinin veri toplayan $\pi_i$ politikası her adımda $\beta_i$ olasılıkla uzmanın eylemini, aksi halde mevcut $\hat\pi_i$ öğrenicisinin eylemini seçer. Sonraki $\hat\pi_{i+1}$ öğrenicisi, `clone` ile yeniden oturtmanın yaptığı gibi $1, \ldots, i$ yinelemelerinin biriktirilmiş verileri üzerindeki kaybı en aza indirir. $\pi$ politikasının ortalama durum dağılımı için $d_\pi = \frac{1}{T}\sum_{t=1}^T d^\pi_t$ yazın, $c(s, \pi) \in [0, c_{\max}]$ ifadesi $\mathbf{1}(\pi(s) \neq \pi^*(s))$ gibi $s$ noktasında $\pi$ politikasının bir sınıflandırma kaybı olsun ve $c_i(\pi) = \mathbb{E}_{s \sim d_{\pi_i}}[c(s, \pi)]$ tanımlayın.
    1. $\|d_{\pi_i} - d_{\hat\pi_i}\|_1 \leq 2\min(1, T\beta_i)$ olduğunu gösterin.
    1. $\varepsilon_N = \min_\pi \frac{1}{N}\sum_{i=1}^N c_i(\pi)$ geriye dönük en iyi politikanın kaybı olsun ve öğrenicilerin en fazla $\delta_N$ ortalama pişmanlığa sahip olduğunu varsayın:
       $$\frac{1}{N}\sum_{i=1}^N c_i(\hat\pi_i) - \varepsilon_N \leq \delta_N.$$
       Dizideki bir $\hat\pi_j$ öğrenicisinin şu eşitsizliği sağladığını gösterin:
       $$\mathbb{E}_{s \sim d_{\hat\pi_j}}[c(s, \hat\pi_j)] \leq \varepsilon_N + \delta_N + \frac{2c_{\max}}{N}\sum_{i=1}^N \min(1, T\beta_i).$$
       Makaledeki Teorem 4.1'in ispatı son toplamı sadeleştirmeden önce bu sınırı türetir.
    1. :numref:`subsec_il_dagger` döngüsü $\beta_1 = 1$ ve $i \geq 2$ için $\beta_i = 0$ kullanır. Sınırı bu çizelgeye ve 0-1 kaybına özelleştirin ve :numref:`subsec_il_error_bounds` içindeki önermenin (ii) kısmıyla birleştirin. $\varepsilon_N$ veya $\delta_N$ içermeyen terimin sınırlı kalması için $N$ sayısı $T$ ile nasıl büyümelidir?
    1. Yazdırılan çalıştırmanın bazı tohumlarında ilk turun öğrenicisi davranış klonlamadan daha kötüdür. Yalnızca durum 1'i etiketlemenin sakin göl klonunun tam başarı oranını düşürdüğünü gösterin ve bu düşüşü uzmanın durum 1'deki eyleminden ve öğrenicinin etiketten önce ve sonra durum 1 ve 2'deki satırlarından yola çıkarak açıklayın. Bir dizideki en iyi öğreniciyi belirlemek ne gerektirir?
   :exlabel:`ex_imitation-dagger-guarantee`

<!--en:0804f968-->
1. **Gösterimlerin arkasındaki ödüller.** ● Metin uzmanın eylemlerinden öğrendi. *Ters pekiştirmeli öğrenme* bunun yerine gösterimlerin altında en iyi olduğu bir ödülü çıkarır ve ardından o ödülle planlama yapar.
    1. :numref:`subsec_vi_shaping` içindeki teleskopik toplam argümanına göre, terminal durumlarda $\Phi = 0$ olmak üzere $r$ ödülünün potansiyel tabanlı her $\tilde r(s, a, s') = r(s, a) + \gamma
       \Phi(s') - \Phi(s)$ şekillendirmesi uzmanı en iyi tutar. Sıfır ödülün de uzmanı en iyi yaptığını gösterin. Bu iki olgu gösterimlerden $r$ ödülünü geri elde etmek hakkında ne anlama gelir?
    1. Maksimum entropili ters pekiştirmeli öğrenme :cite:`Ziebart.Maas.Bagnell.ea.2008`, sabit başlangıç durumlu belirlenimci bir epizodik görevin yörüngelerini olur yörüngeler üzerinde $P_\theta(\tau) \propto \exp\big(\sum_t r_\theta(s_t, a_t)\big)$ olarak modeller ve gösterimlerin olabilirliğini maksimize ederek $\theta$ parametresini oturtur. Bu ölçüt hedefe ulaşan bir uzman için sıfır ödülü neden reddeder? Her olur yörüngenin terminal bir durumda sona erdiğini varsayın. Ölçüt bu durumda neden $r$ ödülünü $\gamma = 1$ ile yapılan şekillendirmesinden ayırt edemez ve süre sınırıyla kesilen yörüngeler için argümanınızın hangi adımı başarısız olur?

<!--en:98c64ec1-->
[Tartışmalar](https://d2l.discourse.group/t/36796)

<!--en:2c4e9eab-->
Gösterimlerden Öğrenme<br>**davranış klonlama · ortak değişken ve dağılım kayması · karesel biriken hata · DAgger · gözetimli ince ayar ve damıtım**

<!--en:61882b83-->
::: {.slide title="%82 Doğruluklu Klon Neden Çalıştırmaların Yalnızca %66'sında Başarılı Olur?"}

<!--en:b0445376-->
[Motivasyon ve Zihinsel Model]{.kicker}

<!--en:7466c255-->
- **Pomerleau'nun ALVINN ağı (1989):** İnsan sürücü şeridin ortasında kaldığından yol kamerası gösterimleri yol kenarından şeride geri toplama örnekleri içermiyordu.

<!--en:a1707bed-->
- **Sakin FrozenLake kıyaslaması:** Gösterilen durumlarda $\pi^*$ ile $0.818$ olasılıkla eşleşen bir klon, ister $3$ uzman epizodu ister $1{,}000$ uzman epizodu üzerinde eğitilsin, epizotların yalnızca **$66.0\%$** kadarında başarılı olur.

<!--en:047aee1b-->
::: {.slide title="Sakin Buz Üzerinde Uzman Gösterimlerini Kaydetme"}

<!--en:d3bf98f8-->
[Gözetimli Sınıflandırmaya İndirgeme]{.kicker}

<!--en:81a21615-->
Bir **gösterim**, bir uzman yörüngesidir $(s_0, a_0^*, s_1, a_1^*, \ldots)$; **davranış klonlama** ödülleri ve dinamikleri atarak yalnızca $(s_i, a_i^*)$ çiftlerini tutar:

<!--en:51722905-->
- **Dar durum uzayı tüpü:** Sakin buzda her uzman epizodu bire bir aynı 6 hücreli $[0, 4, 8, 9, 13, 14]$ yörüngesini (*aşağı, aşağı, sağ, aşağı, sağ, sağ*) izleyerek donmuş $1, 2, 3, 6, 10$ hücrelerini tamamen ziyaret edilmemiş bırakır.

<!--en:76e8cf7b-->
::: {.slide title="Türevlenebilir Politika Kapsayıcısı" only="pytorch"}

<!--en:360bda5c-->
[Durum-Eylem Tercihleri Üzerinde Softmax Regresyonu]{.kicker}

<!--en:1a87b3e6-->
`Policy`, sinirsel veya tablosal bir puan modelini bir Adam optimize edicisiyle sarar ve `log_softmax` aracılığıyla $\log \pi_\theta(a \mid s)$ değerini hesaplar:

<!--en:b9e2573c-->
- **Tablosal özelleştirme (`Policy.tabular`):** $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ dağılımının $1/4$ ile tekdüze başlaması için $\theta_{s,a}$ tercihlerinden oluşan sıfırla ilklenmiş $16 \times 4$ boyutlu bir gömme tablosu kullanır.

<!--en:4794fdbe-->
::: {.slide title="Türevlenebilir Politika Kapsayıcısı" only="jax"}

<!--en:360bda5c-2-->
[Durum-Eylem Tercihleri Üzerinde Softmax Regresyonu]{.kicker}

<!--en:1a87b3e6-2-->
`Policy`, sinirsel veya tablosal bir puan modelini bir Adam optimize edicisiyle sarar ve `log_softmax` aracılığıyla $\log \pi_\theta(a \mid s)$ değerini hesaplar:

<!--en:b9e2573c-2-->
- **Tablosal özelleştirme (`Policy.tabular`):** $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ dağılımının $1/4$ ile tekdüze başlaması için $\theta_{s,a}$ tercihlerinden oluşan sıfırla ilklenmiş $16 \times 4$ boyutlu bir gömme tablosu kullanır.

<!--en:06b636c4-->
::: {.slide title="Ağırlıklı Log-Olabilirlik Yükseliş Adımı"}

<!--en:cbdfc1b3-->
[Paylaşılan Politika Optimizasyonu Yapıtaşı]{.kicker}

<!--en:628ece46-->
Hem davranış klonlama hem de politika gradyanı yöntemleri (§{sec_policygradient}–§{sec_deeprl}), $\frac{1}{n}\sum_{i=1}^n w_i \log \pi_\theta(a_i \mid s_i)$ üzerinde bir yükseliş adımı atmak için `policy_step` fonksiyonunu çağırır:

<!--en:2ef2cb89-->
- **Klonlama için birim ağırlıklar:** Davranış klonlama gösterilen her çift için $w_i = 1$ aktararak standart çok sınıflı çapraz entropi kaybını en aza indirir.

<!--en:d99fd3c9-->
::: {.slide title="Klonu Sabit Bir Uyuşmazlık Oranına Uydurma"}

<!--en:75dd128a-->
[Eğitim Kümesi Sınıflandırma Hatasını Denetleme]{.kicker}

<!--en:963d33d3-->
Kusurlu gerçek dünya sınıflandırıcılarını (sınırlı kapasite, öznitelik örtüşmesi veya gürültülü insan etiketleri) modellemek için `clone`, ortalama eğitim uyuşmazlığı $\varepsilon = 0.20$ altına düştüğünde durur:

<!--en:77dca41a-->
- **Gösterilen ve gösterilmeyen satırlar:** On dört Adam adımı gösterilen her hücreyi ($s = 9$ gibi) $\pi_{\textrm{bc}}(a^* \mid s) = 0.818$ ($\varepsilon = 0.182$) düzeyine iterken, gösterilmeyen $s = 10$ hücresi sıfır gradyan alır ve tekdüze kalır ($0.250$, zamanın $3/4$ kadarında $\pi^*$ ile uyuşmaz).

<!--en:28e0cd74-->
::: {.slide title="Tam Durum Ziyareti Yayılımı"}

<!--en:ac0cee2b-->
[Örnekleme Gürültüsü Olmadan Politikaları Değerlendirme]{.kicker}

<!--en:f13559ca-->
- **Tam 100 adımlık başarı olasılığı:** Sonlandırıcı delikleri ve hedefi $P_\pi$ içinde yutucu yapmak, $d_{100}^\pi(\textrm{goal})$ değerinin tam 100 adımlık başarı oranına eşit olmasını sağlar.

<!--en:427a392f-->
::: {.slide title="Klonun Açgözlü ve Örneklemeli Devreye Alınması"}

<!--en:31ed7e26-->
[Devreye Alma Başarısını Ölçme]{.kicker}

<!--en:74721f19-->
Oturtulmuş klonu ya açgözlü biçimde ($\mathrm{argmax}_a \pi_{\textrm{bc}}(a \mid s)$) ya da örnekleyerek ($a_t \sim \pi_{\textrm{bc}}(\cdot \mid s)$, dil modellerinin belirteç örneklediği gibi) devreye almak $34$ yüzde puanlık bir düşüşü ortaya koyar:

<!--en:cf2ae308-->
- **Açgözlü devreye alma neden $100\%$ başarılı olur:** 6 hamlelik yolun her hücresinde uzman eylemi en yüksek olasılığa ($0.818 > 0.061$) sahiptir, dolayısıyla `argmax` sonsuza dek tüpün üzerinde kalır.

<!--en:3c8ae140-->
- **Örneklemeli devreye alma neden $66.0\%$ düzeyine düşer:** Yanlış bir eylem (adım başına $\varepsilon = 0.182$) yalnızca 5 ve 12 numaralı deliklerin yanında ölümcüldür; diğer yerlerde bir duvara çarpar, yola geri adım atar veya satırları $1/4$ tekdüze olan 1 ve 10 numaralı hücrelere çıkar.

<!--en:f3ee12e5-->
::: {.slide title="Politika Kaynaklı Dağılım Kaymasını Tanılama"}

<!--en:efb18f6b-->
[Daha Fazla Uzman Verisi Neden Yardımcı Olamaz?]{.kicker}

<!--en:6a6e8950-->
Klonun $1 - \pi_{\textrm{bc}}(\pi^*(s) \mid s)$ uyuşmazlık oranını üç durum dağılımı boyunca karşılaştırmak, başarısızlığın aşırı öğrenme değil **dağılım kayması** olduğunu kanıtlar:

<!--en:24ccee18-->
- **$d^{\pi^*}$ üzerinde sıfır genelleme farkı:** Klon 18 eğitim çiftinde $18.2\%$ ve 100 yeni uzman epizodunda $18.2\%$ hata yapar; dolayısıyla 1, 10 veya 100 uzman epizodunu klonlamak bire bir aynı $66.0\%$ tablosunu üretir.

<!--en:cd800605-->
- **$d^{\pi_{\textrm{bc}}}$ üzerinde daha yüksek hata:** Kendi durum doluluğuyla ağırlıklandırıldığında klonun hatası **$21.6\%$** düzeyine sıçrar, çünkü kendi hataları onu hata oranının $75\%$ olduğu ziyaret edilmemiş hücrelere taşır.

<!--en:d5c52488-->
::: {.slide title="Dağılım Kayması ve Eksik Uzman Kapsaması"}

<!--en:49105e94-->
[İki Ayrı Veri Eksikliği]{.kicker}

<!--en:5a76f01c-->
*Kaygan* buzda uzmanın kendisi de epizotlar boyunca farklı hücrelere kayar ve bu da sonlu örneklemli eksik kapsamayı dağılım kaymasıyla karşılaştırmamıza olanak tanır:

<!--en:a70a6879-->
- **Eksik kapsama $n$ ile kaybolur:** Kaygan buzda $1$ uzman epizodu zamanın $32.0\%$ kadarında kritik hücreleri kaçırır, $3$ epizot zamanın $1.5\%$ kadarında başarısız olur ve $10$ epizot uzmanın ulaşılabilir durumlarını eksiksiz kapsar ($0.0\%$ başarısızlık).

<!--en:6dbbf56d-->
- **Dağılım kayması her $n$ için sürer:** Sonsuz uzman verisiyle ($n \to \infty$) bile uzmanın desteğinin dışındaki durumlar ($d^{\pi^*}(s) = 0$) hiçbir zaman etiket almaz.

<!--en:a36a2b43-->
::: {.slide title="Biriken Hata Teoremi"}

<!--en:4d30d636-->
[Karesel ve Doğrusal Ufuk Ölçeklenmesi]{.kicker}

<!--en:a3cd7cc3-->
- **Davranış klonlama altında $O(\varepsilon T^2)$:** $t$ adımındaki ilk hata kalan $T - t + 1$ adımın tamamına kadar kaybettirir.

<!--en:4e8282e0-->
- **Melez teleskopik toplamla $O(u\varepsilon T)$:** Ardışık $\pi_{k-1}, \pi_k$ melezleri yalnızca $d_k^{\hat{\pi}}$ üzerindeki $k$ adımında farklılaşır ve adım başına en fazla $u\varepsilon$ kaybeder.

<!--en:cd2d5070-->
::: {.slide title="64 Adımlık Bir Zincirde Karesel ve Doğrusal Hata Büyümesi"}

<!--en:5e8f4a2f-->
[Ufuk Cezasını Görselleştirme]{.kicker}

<!--en:92fecc07-->
$T$ adımlık bir zincirde (uzman adım başına $1$ kazanır, taklitçiler $\varepsilon = 0.01$ ile hata yapar), klonlama toparlanmadan ($u = 1$) ayrışır:

<!--en:4757eb80-->
- **Klonlanmış taklitçi:** $t$ adımının ödülünü $(1-\varepsilon)^t$ olasılıkla kazanır ve $T = 64$ değerinde ($\varepsilon T(T+1)/2 = 20.80$ eğrisini izleyerek) **$17.03$** ödül kaybeder.

<!--en:92243490-->
- **Toparlanan taklitçi:** 1 adımlık bir cezadan ($u = 1$) sonra yola geri döner ve tam olarak $\varepsilon T = \mathbf{0.64}$ ödül kaybeder (**$27\times$ azalma**).

<!--en:3b9b41e8-->
::: {.slide title="Sakin FrozenLake Üzerinde Klon Nerede Sapar?"}

<!--en:c28ab8f7-->
[Durum Ziyareti Haritası]{.kicker}

<!--en:a036ea11-->
Devreye alınmış klonun durum ziyareti olasılıklarını 16 hücre boyunca izlemek, uzmanın 6 hamlelik tüpünden tam olarak nerede çıktığını gösterir:

<!--en:73de3916-->
- **Yol dışına üç çıkış (kesikli çizgili oklar):** Klon epizotların **$17.2\%$** kadarında mavi uzman yolundan ayrılır: hücre 0'dan sağa hücre 1'e veya hücre 9 ve 14'ten yukarı ya da sağa hücre 10'a adım atar.

<!--en:0b819fe4-->
- **Etiketsiz sürüklenme:** Hücre 1 veya 10'a bir kez girdiğinde klon tekdüze rastgele davranır (yön başına $1/4$) ve çoğu zaman 5, 7 ve 11 numaralı deliklere sürüklenir.

<!--en:e68e0353-->
::: {.slide title="Klonun 34 Puanlık Başarım Düşüşünü Ayrıştırma"}

<!--en:ccc6dce7-->
[Yol İçi Uyum Hatası ve Yol Dışı Dağılım Kayması]{.kicker}

<!--en:8e9c777e-->
Yol dışındaki hücreleri yutucu yapmak, klonun $34.0$ puanlık kaybını ($1.000 \to 0.660$) yol içi hatalar ile yol dışı dağılım kaymasına ayırır:

<!--en:7f04a97f-->
- **Yol içi deliğe düşmeler ($23.6$ puan):** Yoldan hiç ayrılmayan $82.8\%$ oranındaki epizotlarda klon zamanın $71.5\%$ kadarında hedefe ulaşır ($0.828 \times 0.285 = 0.236$ komşu 5 ve 12 numaralı deliklere kaybedilir).

<!--en:dbde9acd-->
- **Yol dışı başarısızlıklar ($10.4$ puan):** Yoldan çıkan $17.2\%$ oranındaki epizotların yalnızca $39.4\%$ kadarı toparlanır ($0.172 \times 0.606 = 0.104$ kayıp); tüm yol dışı hücreleri aynı $18.2\%$ hatayla etiketlemek toplam başarıyı **$0.660$ değerinden $0.735$ değerine** yükseltir.

<!--en:4cf2d70b-->
::: {.slide title="DAgger: Veri Kümesi Toplama"}

<!--en:26b4af2b-->
[Durumları Öğreniciden, Etiketleri Uzmandan Toplama]{.kicker}

<!--en:f910b1f9-->
- **Etkileşimli yeniden etiketleme (Ross vd., 2011):** Mevcut $\hat{\pi}_k$ öğrenicisini ortamda koşturun ve öğrenicinin fiilen ziyaret ettiği durumlarda $\pi^*$ uzmanına danışın.

<!--en:be67064f-->
- **Tüm turları biriktirmek:** Önceki durumların hiç unutulmaması için yeniden etiketlenen çiftleri $\mathcal{D}_k = \mathcal{D}_{k-1} \cup \mathcal{D}_{\textrm{new}}$ kümesine ekleyin ve $\hat{\pi}_{k+1}$ politikasını yeniden oturtun.

<!--en:d985e8e8-->
::: {.slide title="Dört DAgger Turu Yol Dışı Kaybı Geri Kazanır"}

<!--en:fbcd4abc-->
[Tam Kapsama Tavanına Ampirik Yakınsama]{.kicker}

<!--en:2def91f0-->
4 tur DAgger çalıştırmak (10 tohum boyunca tur başına 10 öğrenici epizodu) dağılım kayması farkını $0.660$ değerinden $0.735$ tam kapsama tavanına kapatır:

<!--en:90efa0ec-->
- **DAgger neden $0.735$ değerine ulaşıp orada durur:** Öğrenici 1, 2, 3, 6 ve 10 numaralı hücreleri ziyaret edip uzman etiketlerini aldığında ulaşılabilir her durum $\varepsilon = 0.182$ değerine sahip olur; kalan fark ($0.735$ ile $1.000$ karşılaştırması) sınıflandırıcının adım başına $\varepsilon$ hatasıdır.

<!--en:a02cd973-->
::: {.slide title="Gözetimli İnce Ayar ve Politika İçi Damıtım"}

<!--en:ef2970b1-->
[Büyük Dil Modellerinde Taklit Yoluyla Öğrenme]{.kicker}

<!--en:b8f3919f-->
§{sec_mdp} içindeki belirteç düzeyinde MDP'de büyük dil modellerinin standart eğitim sonrası aşamaları doğrudan davranış klonlama ve DAgger üzerine eşlenir:

<!--en:caa2f926-->
| Taklit yoluyla öğrenme kavramı | Dil modeli eğitim sonrası karşılığı |

<!--en:450f4710-->
| **Durum $s_t$ ve eylem $a_t$** | İstem artı üretilen önek $(x, y_{<t})$ ve sıradaki belirteç $y_t$ |

<!--en:44572b2c-->
| **$\mathcal{D}^*$ üzerinde davranış klonlama** | **Gözetimli ince ayar (SFT):** seçilmiş uzman yanıtları üzerinde çapraz entropi |

<!--en:ec50c1a1-->
| **Devreye alma dağılım kayması** | Model kendi örneklediği belirteçlere koşullandıkça otoregresif maruz kalma yanlılığı |

<!--en:59ef564c-->
| **Toparlanma maliyeti $u$ ve ufuk $T$** | Biçemsel bir eşanlamlı için $u$ küçüktür, ancak erken bir aritmetik işaret hatası için $u \approx T - t$ olur |

<!--en:971925b9-->
| **Etkileşimli uzmanlı DAgger** | **Politika içi damıtım:** öğrenci $y_{<t} \sim \pi_\theta$ öneklerini üretir, öğretmen $\pi^*(\cdot \mid x, y_{<t})$ etiketler |

<!--en:2c49e808-->
::: {.slide title="Kavram Kontrolü: Taklit Yoluyla Öğrenme ve DAgger"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:7a1a4355-->
Dağılım kayması, biriken hata ve DAgger hakkındaki anlayışınızı sınayın:

<!--en:2ca377af-->
1. **Veri ölçeklenmesi:** Sakin FrozenLake üzerinde davranış klonlama veri kümesini $3$ uzman epizodundan $1{,}000$ uzman epizoduna çıkarmak, örnekleyen klonun başarı oranını neden $0.660$ değerinde hiç değiştirmeden bırakır?

<!--en:5eb90420-->
2. **Karesel ve doğrusal sınır:** Hangi görev koşulu altında biriken hata önermesinin (ii) kısmı ($u\,\varepsilon\,T$), $d_t^{\hat{\pi}}$ üzerinde $\varepsilon$ küçük olsa bile karesel $O(\varepsilon\,T^2)$ hızına geri çöker?

<!--en:1bf2b8bd-->
3. **Kalan farkı kapatmak:** Sakin FrozenLake üzerinde 4 tur DAgger sonrasında öğrenicinin başarı oranı $0.735$ değerinde doyuma ulaşır. Başarı oranını $0.735$ değerinden $1.000$ değerine doğru itmek için neyin değişmesi gerekir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:6235286f-->
1. Belirlenimci sakin buzda uzman her epizotta bire bir aynı 6 hücreli yolu izler; $1{,}000$ epizot eklemek yol dışındaki $1, 2, 3, 6, 10$ hücrelerini hiç etiketlemeden yalnızca bu 6 çifti tekrarlar.

<!--en:4a68f0ae-->
2. Tek bir hata ölümcül veya toparlanamaz olduğunda (bir deliğe düşmek gibi), tek adımlık toparlanma maliyeti $u$ kalan ufka $\approx T - t$ eşit olur ve $u\,\varepsilon\,T = \Theta(\varepsilon\,T^2)$ yapar.

<!--en:325b514d-->
3. Sınıflandırıcının adım başına $\varepsilon$ uyum hatasını $0.182$ altına düşürmemiz gerekir (örneğin daha fazla adım eğiterek veya açgözlü devreye alarak); DAgger temel sınıflandırma hatası $\varepsilon$ değerini değil yalnızca dağılım kaymasını ortadan kaldırır.

<!--en:0e99ede7-->
::: {.slide title="Özet: Taklit Yoluyla Öğrenme Yöntemleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:0d3fd178-->
| Yöntem / rejim | Eğitim dağılımı | Beklenen getiri eksiği ve temel özellikler |

<!--en:c1c97352-->
| **Davranış klonlama (BC)** | Uzman durumları $s \sim d_t^{\pi^*}$ | $\leq \varepsilon T(T+1)/2 = O(\varepsilon T^2)$; ortam etkileşimi veya ödül gerekmez |

<!--en:e889f802-->
| **Açgözlü BC devreye alma** | Uzman durumları $s \sim d_t^{\pi^*}$ | Yol üzerinde $\mathrm{argmax}_a \hat{\pi}(a \mid s) = \pi^*(s)$ ise belirlenimci görevlerde başarılı olur |

<!--en:6cf19062-->
| **DAgger** | Biriktirilmiş öğrenici durumları $s \sim d_t^{\hat{\pi}_k}$ | Toparlanabilir görevler için $\leq u\,\varepsilon\,T = O(u\varepsilon T)$; hazır bekleyen etkileşimli uzman gerektirir |

<!--en:a6815f37-->
| **Dil modeli SFT** | Seçilmiş insan/öğretmen önekleri | Hatalar bağlamı kaydırdıkça uzun akıl yürütme zincirlerinde maruz kalma yanlılığından etkilenir |

<!--en:ce713421-->
| **Politika içi damıtım** | Öğretmen tarafından yeniden etiketlenen öğrenci önekleri | Öğretmen logitlerini $\pi^*(\cdot \mid x, y_{<t})$ kullanarak LLM'ler için DAgger gerçekleştirir |

<!--en:4da0c222-->
**Sırada (§{sec_optimal_control} Optimal Denetim ve §{sec_policygradient} Politika Gradyanı):** Taklit edilecek bir uzman olmadığında ya LQR, iLQR ve MPC (§{sec_optimal_control}) aracılığıyla bilinen sürekli fizik $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ üzerinden doğrudan türev alırız ya da skor fonksiyonu politika gradyanı (§{sec_policygradient}) aracılığıyla örneklenen skaler ödüllerden parametreli bir $\pi_\theta(a \mid s)$ politikasını optimize ederiz.
