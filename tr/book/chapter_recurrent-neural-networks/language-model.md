<!--en:b65ef9b9-->
# Dil Modelleri

<!--en:ea0d00aa-->
Sıradaki sözcüğü öneren bir akıllı telefon klavyesi ile konuşmacının "to recognize speech" mi yoksa "to wreck a nice beach" mi dediğini kararlaştıran bir konuşma tanıyıcı aynı yeteneğe dayanır: bir metin parçasının ne kadar makul olduğunu yansıtan sayısal bir puan atamak. Bu iki ifade kulağa neredeyse aynı geldiğinden akustik tek başına bunları ayırt edemez; belirsizliği çözen şey ilkinin doğal bir İngilizce ifade, ikincisinin ise tuhaf bir dizilim olduğunu bilmektir. Bir *dil modeli* bu yargıyı sağlar: :numref:`sec_text-sequence` içinde oluşturulan BPE belirteçleri gibi bir $\mathcal{V}$ sözcük dağarcığından çekilen $x_1, \ldots, x_T$ belirteç dizisi verildiğinde $P(x_1, \ldots, x_T)$ ortak olasılığını tahmin eder.

<!--en:cf629f3b-->
İlk bakışta olası her diziye bir olasılık atamak umutsuz görünür: mütevazı 1024 belirteçlik sözcük dağarcığımızla bile on uzunluğunda şimdiden $1024^{10} \approx 10^{30}$ farklı dizi vardır. Neyse ki olasılığın zincir kuralı (:numref:`sec_sequence`), hesaplanması olanaksız görünen bu bileşik dağılımı hiçbir yaklaşıklama yapmadan, her biri kendisinden önceki $x_{<t} = x_1, \ldots, x_{t-1}$ önekine koşullanan sonraki belirteç koşullu olasılıklarının çarpımına dönüştürür:

<!--en:941cbeb7-->
Dolayısıyla bir dil modeli özünde bir sonraki belirteç tahmincisidir. Aynı koşullu dağılımlar hem var olan bir diziyi *puanlamamıza* (olasılıkları çarparak veya logaritmalarını toplayarak) hem de yeni metin *üretmemize* ($x_1$ belirtecini örnekleyip ardından $x_1$ verildiğinde $x_2$ belirtecini örnekleyerek adım adım devam etmek suretiyle) olanak tanır. Dikkat çekici biçimde pek çok görev doğrudan metin devam ettirme olarak çerçevelenebilir: "The novella The Time Machine was written by" istemini tamamlamak olgusal bir soruyu yanıtlar; modern büyük dil modellerinin (:numref:`sec_gpt`) ardındaki paradigma da tam olarak budur.

<!--en:1bba1592-->
İşe bu koşullu olasılıklar için mümkün olan en basit tahminciyle, yani bir derlemdeki (corpus) geçiş sayılarını saymakla başlıyor ve bunun neden çöktüğünü inceliyoruz. İyileştirmeleri nesnel biçimde değerlendirmek için şaşkınlığı (perplexity) tanıtıyor, iki klasik düzgünleştirme yöntemini karşılaştırıyor ve ardından farklı belirteçleyicilere sahip modellerin adil biçimde karşılaştırılabilmesi için bayt başına bit ölçütünü tanımlıyoruz. Son olarak ilerleyen bölümlerdeki sinirsel dil modellerini belirteçlenmiş dizilerle besleyen mini yığın veri yükleyicisini kuruyoruz.

<!--en:39db4a36-->
## $n$-gram Dil Modelleri

<!--en:a76b6357-->
### Markov Modelleri ve Sayma

<!--en:60ddaf47-->
:eqref:`eq_lm_factorization` içindeki her çarpan tüm $x_{<t}$ önekine koşullandığı için $t$ büyüdükçe farklı bağlamların sayısı sınırsız biçimde artar. Markov koşuluna başvurmak (:numref:`subsec_markov-models`) bağlamı en yakın $n-1$ belirtece kısaltır:

<!--en:c737b2b1-->
Bu varsayım kuşkusuz kaba olsa da (bir cümle iki sözcük sonra öznesini kolay kolay unutmaz), olası bağlamlar kümesini sonlu bir sayıya indirir. Bağlam kullanmayan bir modele ($n=1$) *tekli* (unigram) model, kendisinden önceki tek bir belirtece koşullanan modele ($n=2$) *ikili* (bigram) model ve önceki iki belirtece koşullanan modele ($n=3$) *üçlü* (trigram) model denir. En çok olabilirlik tahmini altında her koşullu olasılık yalnızca derlem sayımlarının bir oranıdır. Bir belirteç demetinin eğitim derleminde kaç kez geçtiğini $N(\cdot)$ ile gösterirsek şu ifadeyi elde ederiz:

<!--en:546f719e-->
yani $(x_{t-n+1}, \ldots, x_{t-1})$ bağlamını $x_t$ belirtecinin izlediği deneysel oran. Bir $n$-gram dil modeli, bu koşullu bağıl sıklıkların tutulduğu bir arama tablosundan ibarettir.

<!--en:b9080919-->
*The Time Machine* üzerinde unigram, bigram ve trigram tablolarını tahmin edelim. Bu bölümün ilerleyen kısımlarındaki sinirsel dil modelleri BPE belirteçleri üzerinde çalışırken, burada üretilen metin parçalarının gözle kolayca incelenebilmesi için kısa romanı sözcüklere ayırıyoruz. :numref:`sec_text-sequence` içindeki basit küçük harf normalleştirmesini yeniden kullanarak boşluklardan bölüyor ve metnin son %10'unu değerlendirme için ayırıyoruz. Sözcük dağarcığı eğitim ayrımında geçen tüm sözcüklerden oluşur; eğitimde bulunmayan her ayrılmış sözcük bilinmeyen belirteç `<unk>` ile eşlenir.

<!--en:933be907-->
Aşağıdaki `NGramLM` sınıfı, gözlemlenen her $(n-1)$ belirteçlik bağlam için eğitim sırasında onu izleyen belirteçlerin bir sayacını saklar; bu, :eqref:`eq_ngram_mle` ile verilen ifadeyi hesaplamak için gereken her şeydir (`alpha` özniteliği birazdan düzgünleştirmeyi tanıttığımızda kullanılacaktır). Sınıfın `sample` metodu, son $n-1$ belirteç verildiğinde sıradaki belirteci sayımıyla orantılı olarak tekrar tekrar çekerek verilen bir öneki uzatır.

<!--en:489e2b04-->
Bu tabloların gerçekte neyi yakaladığını görmek için zaman yolculuğu hakkındaki bir kısa romanda sıkça geçen `"the time"` bağlamı üzerinde trigram modelini sorgulayalım.

<!--en:188a391a-->
Eğitim ayrımında `"the time"` dizilimi 87 kez geçer; bunu yaklaşık yarısında `"traveller"`, yaklaşık üçte birinde ise `"machine"` izler. Bu da tablonun romanın temel ifadelerini kolayca yakaladığını gösterir. Ne var ki böylesine sık bağlamlar nadir birer istisnadır: gözlemlenen her beş sözcük çiftinin dördünden fazlası için eğitim tablosu yalnızca tek bir devam kaydeder.

<!--en:4732c6df-->
### $n$-gram Modellerinden Örnekleme

<!--en:174fadf5-->
Metin üretimi doğrudan :eqref:`eq_lm_factorization` bağıntısını uygular: şimdiye kadarki önek verildiğinde koşullu dağılımdan sıradaki belirteci çekin, sonuna ekleyin ve tekrarlayın. Akıcı görünen bir çıktı bire bir ezberi kolayca gizleyebileceğinden örneklerimizi eğitim kümesinde harfi harfine geçen en uzun bitişik üretilmiş sözcük dizilimini ölçen `longest_copy` adlı bir tanı fonksiyonuyla eşleştiriyoruz.

<!--en:85013ca3-->
Her modeli `"the time"` önekiyle başlatıp 25 sözcük üretiyor, her çalıştırmanın taze örnekler üretmesi için rastgele sayı üretecine sabit tohum vermiyoruz.

<!--en:37b1df53-->
Unigram modeli hiçbir dilbilgisel tutarlılık olmaksızın sözcükleri derlem sıklıklarıyla yayar; bigram modeli her sözcük yalnızca hemen öncesindeki sözcüğe bağlı olduğundan yerel olarak makul ama amaçsızca savrulan çiftleri uç uca ekler; trigram örneği ise şimdiden çarpıcı biçimde H. G. Wells üslubunu andırır.

<!--en:816a4a7f-->
Ancak 30 000 sözcüklük bir derlemde trigramın Wells gibi tınlamasının başlıca nedeni büyük kısmının *gerçekten* Wells olmasıdır. En uzun kopyalanan dizilim bu davranışı hemen açığa çıkarır: unigram için iki veya üç sözcükten bigram için birkaç sözcüğe, trigram içinse çoğunlukla yedi ila on iki ardışık sözcüğe yükselir. Örnekleyici eğitimde yalnızca tek bir ardılı bulunan bir sözcük çiftine her düştüğünde tek bir deterministik raya girmeye zorlanır ve kısa romanın tüm yan cümlelerini sözcüğü sözcüğüne yeniden oynatır. Model genelleme yapmak yerine ezberlenmiş parçaları birbirine diker. (Milyarlarca sözcük üzerinden tahmin edildiğinde ise $n$-gram tabloları zengin yerel İngilizce sözdizimini gerçekten yakalar; konuşma tanıma ve istatistiksel makine çevirisine onlarca yıl güç vermelerinin nedeni de budur.)

<!--en:301e40d4-->
### Sayım Seyrekliği

<!--en:7f06e922-->
Bu ezberleme daha derin bir istatistiksel darboğazın görünür belirtisidir. *Olası* $n$-gramların sayısı $|\mathcal{V}|^n$ olup $n$ ile üstel olarak büyürken, bir derlemde fiilen bulunan $n$-gramların sayısı derlem uzunluğuyla yalnızca doğrusal büyür. Ortaya çıkan seyrekliği, ayrılmış metindeki $n$-gramların ne kadarının eğitimde bir kez bile geçmediğini kontrol ederek doğrudan ölçebiliriz.

<!--en:2abafb50-->
Ayrılmış sözcüklerin yaklaşık on ikide biri eğitimde hiç geçmemiştir; ayrılmış sözcük çiftlerinin yarısı görülmemiştir ve sözcük üçlülerinin neredeyse onda dokuzunun sayımı sıfırdır. :eqref:`eq_ngram_mle` ile verilen en çok olabilirlik tahmini altında görülmeyen her $n$-gram sıfır olasılık alır ve :eqref:`eq_lm_factorization` içindeki tek bir sıfır çarpan bile geçerli bir İngilizce metin parçasının tamamına sıfır olasılık atar.

<!--en:d49ea02e-->
### Sözcük Sıklığı ve Zipf Yasası

<!--en:597eb530-->
Sayım tabloları neden bu kadar hızla seyrekleşir? Altta yatan neden doğal dildeki sözcük sıklıklarının aşırı çarpık dağılımıdır. Belirteçleri azalan sıklığa göre sıralayan :numref:`sec_text-sequence` içindeki `Vocab` sınıfını kullanarak *The Time Machine* metnindeki en yaygın on sözcüğü inceleyelim.

<!--en:3b9c2559-->
En sık geçen bu on sözcük zaman yolculuğu hakkında hiçbir şey söylemez: bunlar tanımlıklar, zamirler ve edatlardır (çoğu zaman *durdurma sözcükleri* (stop words) olarak adlandırılır) ve neredeyse her Viktorya dönemi romanı hemen hemen aynı listeyi üretir. Çarpıcı olan, sıklıkların ne kadar dik biçimde düştüğüdür: en yaygın onuncu sözcük şimdiden birincinin beşte birinden daha az sıklıktadır. Log–log eksenlerde çizildiğinde sıklık ile sıra ilişkisi ilk birkaç sıranın ötesinde düz bir doğruyu yakından izler; bu da bir kuvvet yasasının imzasıdır. Açıkça ifade etmek gerekirse en yaygın $i^\textrm{th}$ sözcüğün $n_i$ sıklığı *Zipf yasasına* uyar:

<!--en:7713d3dc-->
burada $s$ bir üs ve $c$ bir sabittir. Aşağıdaki `zipf_fit` yardımcı fonksiyonu 10 ile 1000 arasındaki sıralar üzerinde log–log uzayında düz bir doğru uydurarak $s$ ve $c$ değerlerini tahmin eder.

<!--en:ee26fdd4-->
`vocab.token_freqs` içindeki `freqs` sözcük sıklıklarına `zipf_fit` fonksiyonunu uygulayarak uydurulan $s$ üssünü yazdırıyor ve kuvvet yasası doğrusunu deneysel sayımların üzerine çiziyoruz.

<!--en:1d29f40e-->
Uydurulan üs 1 değerine yakın çıkar ve Zipf'in doğal diller genelindeki klasik gözlemiyle örtüşür. Kuvvet yasası dağılımları ağır kuyrukludur: tek tek her nadir sözcük seyrek görünse de birbirinden farklı o kadar çok nadir sözcük vardır ki bunlar bir araya geldiğinde her metnin önemli bir payını oluşturur. Bigramların ve trigramların da benzer davranıp davranmadığını görmek için sıklık eğrilerini hesaplıyor, Zipf üslerini uyduruyor, yalnızca bir kez geçen farklı $n$-gramların oranını ölçüyor ve üç eğriyi birlikte çiziyoruz.

<!--en:1e359bbf-->
Sözcük çiftleri ve üçlüleri de daha küçük üslerle (yaklaşık 0.7 ve 0.5) kuvvet yasalarını izler. Sayıma dayalı modeller açısından kritik olan nokta, $n$ büyüdükçe kuyruğun çok daha ağırlaşmasıdır: farklı sözcüklerin yarısı yalnızca bir kez geçerken, farklı trigramların onda dokuzundan fazlası olasılık tahmini tek bir gözleme dayanan tekillerdir (singleton). Ayrılmış metinde görülmeyen trigram selini üreten şey tam da bu ağır kuyruktur: her bağlamı bağımsız tahmin eden her model, bağlam uzadıkça üstel olarak daha fazla veriye ihtiyaç duyar.

<!--en:452c1ec1-->
## Şaşkınlık ve Düzgünleştirme

<!--en:0d595c81-->
### Şaşkınlık

<!--en:4780f5ab-->
Sayım tablolarının incelenmesi, örnek üretimlerimizin gizlediği ciddi bir seyrekliği açığa çıkardı. Bu tabloları onarmaya girişmeden önce yapılan bir değişikliğin genellemeyi gerçekten iyileştirip iyileştirmediğini anlayabilmemiz için ilkeli bir nicel ölçüte ihtiyacımız vardır. Ayrılmış metnin ortak olasılığını hesaplamak doğal bir başlangıç noktasıdır; ancak ham dizi olasılıkları belge uzunluğuyla üstel olarak küçülür: model kalitesinden bağımsız olarak her model Tolstoy'un *War and Peace* eserine Saint-Exupéry'nin *The Little Prince* eserinden katbekat daha küçük bir olasılık atar. İhtiyacımız olan şey belirteç başına bir ortalamadır.

<!--en:1192a422-->
Bilgi teorisi bize tam olarak bunu verir. :numref:`subsec_info_theory_basics` içinde olasılıksal bir sınıflandırıcının çapraz entropi kaybının gerçek etiketin *sürpriz değerine* (surprisal), yani ona atanan olasılığın negatif logaritmasına eşit olduğunu görmüştük. Bir dil modeli her konumda bir sonraki belirteç sınıflandırıcısı olduğundan onu dizinin tüm $T$ belirteci üzerindeki ortalama sürpriz değeriyle değerlendiririz:

<!--en:3af94cfa-->
burada $P$ modelin öngörü dağılımı ve $x_t$ ise $t$ adımındaki gerçek belirteçtir. Bu ortalama uzunluğa göre normalleştirme yaptığı için farklı uzunluktaki belgeler karşılaştırılabilir hale gelir. Doğal dil işlemede :eqref:`eq_avg_ce_for_lm` ifadesinin üstelini raporlamak gelenekseldir; buna *şaşkınlık* denir :cite:`Jelinek.Mercer.Bahl.ea.1977`:

<!--en:0bcc4e89-->
Eşdeğer olarak şaşkınlık, gözlemlenen her belirtece atanan ters olasılığın geometrik ortalamasıdır. Her hedef belirtece $1/4$ olasılığı atayan bir model 4 şaşkınlık değerine ulaşır; bu da eşit olasılıklı dört aday arasından yapılan birörnek seçimin belirsizliğiyle örtüşür. Bu nedenle şaşkınlık doğal olarak modelin belirteç başına *etkin dallanma çarpanı* biçiminde yorumlanır. Ölçeği üç uç durum sabitler:

<!--en:c12f668a-->
* Gerçek belirteci her zaman 1 olasılıkla tahmin eden bir model, mümkün olan en küçük şaşkınlık değeri olan 1 düzeyine ulaşır.

<!--en:d7d203d9-->
* Gözlemlenen tek bir belirtece bile 0 olasılık atayan bir model sonsuz şaşkınlığa yol açar.

<!--en:f8024e04-->
* Sözcük dağarcığı üzerinde tekdüze dağılım tahmin eden bir temel model $|\mathcal{V}|$ şaşkınlığına ulaşarak işe yarar her modelin aşması gereken bir üst sınır belirler.

<!--en:b37ad5bc-->
Düzgünleştirilmemiş en çok olabilirlik $n$-gramlarımız anında ikinci duruma takılır: görülmeyen her $n$-grama sıfır olasılık atadıkları için ayrılmış metindeki tek bir yeni trigram bile şaşkınlığı sonsuza gönderir. Sayım modellerini anlamlı biçimde değerlendirip karşılaştırabilmek için önce sıfırları ortadan kaldırmak üzere sayımları *düzgünleştirmeliyiz*.

<!--en:07b230ca-->
### Laplace Düzgünleştirmesi

<!--en:731a7653-->
Klasik çözüm, elde edilen dağılımın normalleştirilmiş kalması için her sayıma pozitif bir $\alpha > 0$ sabiti ve paydaya $\alpha |\mathcal{V}|$ ekleyen *Laplace düzgünleştirmesidir* ($\alpha$-eklemeli düzgünleştirme olarak da adlandırılır):

<!--en:77add483-->
Böylece görülmeyen her $n$-gram küçük bir pozitif olasılık alır ve hiç görülmemiş her bağlam varsayılan olarak $1/|\mathcal{V}|$ tekdüze dağılımına döner. Bu fikir dil modellemeden iki yüzyıl öncesine uzanır: Laplace bunu şimdiye kadar her gün doğmuş olmasına dayanarak güneşin yarın da doğma olasılığını tahmin etmek için $\alpha = 1$ değeriyle ortaya atmıştır.

<!--en:9e5c7f0e-->
İlk olarak `NGramLM` sınıfına, modelde saklanan `alpha` düzgünleştirme sabitini kullanarak :eqref:`eq_laplace_smoothing` bağıntısını gerçekleştiren Laplace düzgünleştirmeli bir `prob` metodu ekleyelim.

<!--en:b62afb89-->
`prob` metodu hazır olduğunda `eval_nll` bir belirteç dizisi boyunca negatif log-olabilirliği toplar; böylece her $n$-gram mertebesi için `words_val` üzerinde ayrılmış metin şaşkınlığını hesaplayabiliriz.

<!--en:b397eda4-->
Laplace düzgünleştirmesi altında, ürettiği örnekler en ikna edici görünen trigram modeli aslında açık farkla *en kötü* ayrılmış metin şaşkınlığına uğrarken, bigram modeli unigramı güçlükle geride bırakır. Sayım seyrekliği her iki sonucu da açıklar: ayrılmış trigramların %87'si görülmemiş olduğunda trigram tahminlerinin büyük çoğunluğu neredeyse birörnek düzgünleştirilmiş tahminlere çöker. $\alpha$ parametresini ayarlamak da modeli kurtaramaz: :exref:`ex_language-model-smoothing-constant` alıştırmasındaki en iyi $\alpha$ bile trigram şaşkınlığını 2400 değerinin üzerinde bırakır. Akıcı örneklerin genelleme için yanıltıcı bir rehber olduğu böylece ortaya çıkar.

<!--en:a909f686-->
Bu sayılar Laplace düzgünleştirmesinin iki temel kusurunu gözler önüne serer. Birincisi, her sözcüğün genel olarak ne kadar makul olduğunu göz ardı ederek olasılık kütlesini görülmeyen tüm ardıllar arasında eşit dağıtır. İkincisi, daha kısa bağlamlara geri çekilmeyi başaramaz: görülmeyen bir trigram, son iki sözcüğü ister sık geçen bir bigram ister tuhaf bir ikili oluştursun aynı düz tahmini alır.

<!--en:a56a15c9-->
### Kneser–Ney Düzgünleştirmesi

<!--en:e612c040-->
:citet:`Chen.Goodman.1999` tarafından verilen aradeğerlemeli formülasyonuyla Kneser–Ney düzgünleştirmesi :cite:`Kneser.Ney.1995` her iki kusuru da giderir ve yirmi yıl boyunca sayıma dayalı en güçlü dil modeli olarak hüküm sürmüştür. $n-1$ belirteçlik bir bağlamı $u$, sıradaki belirteci $w$ ve $u$ içindeki en eski belirtecin atılmasıyla elde edilen daha kısa bağlamı $u'$ ile gösterelim. Yöntem birbiriyle kenetlenen üç fikri birleştirir.

<!--en:69ac1cd8-->
Birincisi *mutlak indirimdir* (absolute discounting). Deneysel sayımlar nadir olayların gerçek sıklıklarını sistematik biçimde olduğundan yüksek tahmin eder: eğitimde bir kez gözlemlenen bir $n$-gram, devasa nadir $n$-gram havuzundaki seçilim yanlılığı nedeniyle aynı büyüklükteki yeni bir örneklemde ortalama olarak birden az görülür. Sıfırdan farklı her sayımdan sabit bir $0 < D < 1$ indirimi çıkarmak bu yukarı yönlü yanlılığı en büyük çarpılmanın yaşandığı küçük sayımlarda en güçlü etkiyi gösterecek biçimde düzeltir ve $u$ bağlamında toplam $D\,S(u)/N(u)$ kadar olasılık kütlesini serbest bırakır; burada $S(u)$, eğitimde $u$ bağlamının hemen ardından gözlemlenen farklı belirteç türlerinin sayısıdır.

<!--en:ff6c7e41-->
İkinci fikir *aradeğerlemedir* (interpolation): indirilen kütleyi birörnek yaymak yerine bir alt mertebedeki $P_\textrm{KN}(w \mid u')$ tahminine aktarırız; bu tahmin de $1/|\mathcal{V}|$ birörnek tabanına kadar bire bir aynı şekilde özyinelemeli olarak tanımlanır:

<!--en:507c0a9a-->
Bu özyineleme altında sık görülen bir bağlam ağırlıklı olarak kendi deneysel sayımlarına dayanırken, çok sayıda farklı ardılla gözlemlenen bir bağlam daha kısa bağlama daha fazla ağırlık kaydırır; bu da geçmişte pek çok devamı bulunan bir bağlamın yeni devamları kabul etme olasılığının daha yüksek olduğu sezgisini yansıtır. Bir $u$ bağlamı eğitimde hiç gözlemlenmemişse tüm olasılık kütlesi doğrudan alt mertebeye aktarılır: $P_\textrm{KN}(w \mid u) = P_\textrm{KN}(w \mid u')$.

<!--en:01548614-->
Üçüncü fikir alt mertebelerin *neyi* saydığını değiştirir. Alt mertebedeki dağılıma esas olarak uzun bağlamda görülmemiş sözcükleri puanlamak için başvurulduğundan, bu dağılım sözcüğün ham derlem sıklığını değil *yeni* bağlamlara ne kadar kolay girdiğini ölçmelidir. Eğitim metnimizde `"traveller"` 49 kez geçer ama yalnızca iki farklı sözcüğü izler (48 kez `"time"` ve bir kez `"real"`); buna karşılık `"said"` 48 farklı öncülün ardından toplam 76 kez geçer. Ham unigram sıklığı, yabancı bir bağlamda `"traveller"` sözcüğünü neredeyse `"said"` kadar hevesle hatalı biçimde tahmin ederken, farklı öncülleri saymak `"traveller"` sözcüğünün `"time"` olmadan nadiren göründüğünü fark eder. (Klasik NLP örneği haber metinlerinde sık geçen ama neredeyse yalnızca `"San"` sonrasında gelen `"Francisco"` sözcüğüdür.) Bu nedenle Kneser–Ney en yüksek mertebenin altındaki her mertebede $N(u, w)$ değerini eğitimde $(u, w)$ diziliminden önce gelen farklı belirteçlerin sayısı olan *devam sayımı* (continuation count) ile değiştirir; $N(u)$ ve $S(u)$ büyüklükleri de bu devam sayımlarından benzer biçimde hesaplanır.

<!--en:6bda739e-->
Üstelik $D$ indirim parametresinin :citet:`Ney.Essen.Kneser.1994` tarafından türetilen temiz bir kapalı biçimli tahmini vardır: her mertebede $D = c_1 / (c_1 + 2 c_2)$ alınır; burada $c_1$ ve $c_2$ sırasıyla o mertebede tam olarak bir kez ve iki kez geçen farklı $n$-gramların sayılarıdır (en yüksek mertebenin altında devam sayımları kullanılır).

<!--en:ee9a8339-->
Aşağıdaki `kneser_ney` fonksiyonu :eqref:`eq_kneser_ney` bağıntısını eksiksiz gerçekleştirir: en yüksek mertebeli $n$-gramları sayar, bir üst mertebedeki farklı demetlerden her alt mertebe için devam sayımlarını türetir, $N(u)$, $S(u)$ ve $D$ değerlerini hesaplar ve bir belirteç dizisi boyunca özyinelemeyi değerlendirerek her belirtecin mevcut öneki verildiğinde log-olasılığını (nat cinsinden) döndürür.

<!--en:4de59dac-->
Doğrulama ayrımının tamamını puanlamadan önce tanıdık `"the time"` bağlamımız üzerinde Kneser–Ney yöntemini iş başında izleyelim. Aşağıda trigram indirimi $D$ değerini yazdırıyor ve Kneser–Ney ile Laplace düzgünleştirmesinin üç aday devama atadığı olasılıkları karşılaştırıyoruz: eğitimdeki 87 geçişinin 47'sinde `"the time"` bağlamını izleyen `"traveller"` ile eğitimde onu hiç izlememiş iki sözcük olan `"was"` ve `"filby"`.

<!--en:2a2d8957-->
Trigram indirimi yaklaşık $0.9$ düzeyindedir ve gözlemlenen her trigramdan neredeyse tam bir sayım çıkarır; bu da tek sayımlık gözlemlerin ne kadar gürültülü olduğunun canlı bir yansımasıdır. Sayımı 47 olan yaygın bir trigram için $0.9$ çıkarmak ibreyi neredeyse hiç oynatmaz ve `"traveller"` olasılığını $47/87$ deneysel sıklığına yakın tutar; oysa Laplace düzgünleştirmesi bu olasılık kütlesinin yaklaşık üçte birini sözcük dağarcığına savurur. Görülmeyen devamlardaki karşıtlık daha da keskindir: Laplace düzgünleştirmesi `"was"` ve `"filby"` sözcüklerine bire bir aynı davranırken, Kneser–Ney `"was"` sözcüğünün çok çeşitli bağlamları izlediğini, `"filby"` sözcüğünün ise çok az bağlamda göründüğünü saptayarak olasılıklarını bir büyüklük mertebesinden fazla ayırır. Bunun ayrılmış metinde ne kadar kazanç sağladığını ölçelim.

<!--en:de24ffdd-->
Kneser–Ney sıralamayı tamamen tersine çevirir. Unigramı bile Laplace yöntemini geçer, bigramı şaşkınlığı yaklaşık yarıya indirir ve trigramı diğer tüm sayım modellerini geride bırakır; çünkü görülmeyen trigramlar birörnek bir tahmine çökmek yerine iyi kalibre edilmiş bigram ve unigram devam tahminlerine pürüzsüzce geri çekilir. Yine de trigramın bigrama kıyasla yalnızca mütevazı bir iyileşme sağladığına dikkat edin: ayrılmış trigramların çoğu görülmemiş kaldığından trigram modeli konumların çoğunda bigrama geri döner. *Görülmemiş* metin üzerinde düşük şaşkınlık elde etmek bir dil modelinin belirleyici sınavıdır ve şaşkınlık bundan sonraki sinirsel modeller için birincil kıyaslama ölçütümüz olacaktır.

<!--en:902dd94e-->
Buna rağmen Kneser–Ney sayıma dayalı her yöntemle ortak temel bir sınırlamayı paylaşır: düzgünleştirme olasılık kütlesini sıfırlardan uzağa yeniden dağıtsa da görülmemiş hangi birleşimlerin anlamsal olarak makul olduğunu çıkaramaz. Bir sayım tablosu her belirteci atomik ve ilişkisiz bir simge olarak ele aldığından `"cat"` ile `"feline"` sözcüklerinin sözdizimsel ve anlamsal rolleri paylaştığını ya da `"I want to eat, grandma"` cümlesinin zararsızken `"I want to eat grandma"` cümlesinin ürkütücü olduğunu bilmesinin hiçbir yolu yoktur. İlişkili sözcükler ve bağlamlar arasında istatistiksel güç paylaşmak öğrenilmiş sürekli temsiller gerektirir; :numref:`sec_rnn` içinde sinir ağlarına yönelmemizin tam gerekçesi de budur.

<!--en:61bb8a82-->
### Bayt Başına Bit

<!--en:2734e2e1-->
Şaşkınlık çok kritik bir sınırlamadan muzdariptir: belirteçleme seçimine bağlıdır. Bir karakter modeli her adımda 27 simge arasından seçim yaparken bir sözcük modeli binlercesi arasından seçim yaptığından ham şaşkınlıkları tamamen farklı ölçeklerdedir ve doğrudan karşılaştırılamaz. Oysa belirteçleme bir iç tasarım tercihidir (:numref:`sec_text-sequence`) ve adil bir değerlendirme ölçütü buna karşı değişmez olmalıdır. Neyse ki çözüm basittir: paydayı değiştirmek. Toplam sürpriz değerini belirteç sayısına bölmek yerine yalnızca metnin kendisinin belirlediği bir büyüklük olan değerlendirilen metindeki *bayt* sayısına böleriz. Sürpriz değerini bit cinsinden (2 tabanında logaritmalarla) ölçmek *bayt başına bit* (bpb) değerini verir:

<!--en:32a6a3d4-->
burada $B$, değerlendirilen metnin UTF-8 bayt cinsinden uzunluğudur. Bayt başına bit ölçütünün kayıpsız sıkıştırma oranı olarak doğrudan işlemsel bir anlamı vardır: bir aritmetik kodlayıcıyla eşleştirildiğinde bayt başına $\textrm{bpb}$ bit elde eden bir model, metni özgün bayt boyutunun $\textrm{bpb}/8$ oranına sıkıştırır.

<!--en:577da165-->
Şaşkınlık ile bayt başına bit ölçütlerini doğrudan karşılaştırmak için aynı normalleştirilmiş eğitim metni üzerinde üç farklı belirteçleme altında önce Laplace düzgünleştirmesiyle, ardından Kneser–Ney ile trigram modelleri kuruyoruz: karakterler, sözcükler ve 1024 belirteçlik bir BPE sözcük dağarcığı (:numref:`sec_text-sequence` içindeki belirteçleyici kullanılarak normalleştirilmiş eğitim ayrımı üzerinde eğitilmiştir). Karşılaştırmayı dürüst tutmak için bir incelik gerekir: sözcük modeli ne zaman `<unk>` tahmin etse aslında sözcük dağarcığı dışındaki *hangi* sözcüğün geçtiğini henüz belirtmemiştir. Ayrılmış metni kayıpsız kodlamak için sözcük modelinin bilinmeyen her sözcüğü harf harf kodlaması gerekir; bu nedenle normalleştirilmiş 27 simge arasından her karakteri birörnek kodlamanın maliyeti olarak harf başına ve sondaki boşluk için $\log_2 27$ bit ekliyoruz.

<!--en:70815cf7-->
Ham şaşkınlıkla ölçüldüğünde Laplace düzgünleştirmeli üç model birbirinden iki büyüklük mertebesinden fazla ayrılmış görünür; bayt başına bit ile ölçüldüğünde ise birbirlerinin üçte bir biti yakınında yer alırlar ve şaşkınlıkta açık ara önde görünen karakter modeli artık kazanamaz. Sabit bir $n$ Markov mertebesi için daha kaba belirteçler daha uzun metin aralıklarını kapsar: iki sözcüklük bağlam yaklaşık on karakter geriye uzanırken iki karakter neredeyse bir heceyi bile doldurmaz. Sözcük dağarcığı dışı sözcüklerin harf harf kodlama maliyeti bayt başına yaklaşık $0.6$ bit ekleyip Laplace düzgünleştirmesi altında onu son sıraya düşürmeseydi sözcük modeli lider olurdu. Bayt düzeyinde BPE ise hiçbir OOV cezasına uğramaz, en güçlü sıkıştırmayı elde eder ve modern dil modellerinin alt sözcük belirteçlemeyi benimsemesi için bir gerekçe daha sunar.

<!--en:9cbe8956-->
Son sütunda Kneser–Ney hem BPE hem de sözcük trigramlarından bayt başına yarım bitten fazlasını kırparken karakter trigramını neredeyse hiç değiştirmez; çünkü yalnızca 27 simge varken çok az karakter trigramı görülmemiş kalır ve düzgünleştirmenin yapacak pek işi yoktur. Bayt başına yaklaşık $1.9$ bit ile Kneser–Ney BPE trigramı sayıma dayalı en güçlü temel modelimizdir.

<!--en:426b3e15-->
Dolayısıyla farklı sözcük dağarcıkları üzerine kurulu modern dil modellerini (örneğin 50 000 belirteçli bir model ile 200 000 belirteçli bir modeli) karşılaştırırken standart ölçüt bayt başına bittir. Ölçeği kalibre etmeye üç kıyas noktası yardımcı olur: Shannon'ın klasik insan tahmini deneyleri basılı İngilizcenin entropisini karakter başına yaklaşık 1 bit olarak tahmin etmiştir :cite:`Shannon.1951`; modern sinirsel dil modelleri çeşitli web metinlerini bayt başına 1 bitin çok altına sıkıştırır; bu bölümdeki sayıma dayalı modeller ise bayt başına yaklaşık $1.9$ ile $2.8$ bit arasında yer alır.

<!--en:5a5d5b73-->
## Dizileri Bölümleme

<!--en:ee371335-->
İlerleyen bölümlerdeki sinirsel dil modelleri, :numref:`sec_text-sequence` içindeki belirteçleyicinin ürettiği sabit uzunluklu BPE belirteç alt dizilerinden oluşan mini yığınları girdi olarak alır. Şimdi bu veri hattını kuralım.

<!--en:004ac7b6-->
Belirteçlenmiş derlemi $x_1, x_2, x_3, \ldots$ biçiminde tek bir bitişik belirteç kimliği akışı olarak düşünün. $t$ indisinden başlayan $T$ uzunluğundaki bir girdi penceresi $x_t, \ldots, x_{t+T-1}$ dizilimini içerir ve eşleştirilmiş hedefi bir belirteç sağa kaydırılmış aynı penceredir: $x_{t+1}, \ldots, x_{t+T}$. Model girdi penceresinde adım adım ilerlerken her konumda sıradaki belirteci tahmin eder; dolayısıyla her pencere $T$ adet gözetimli sonraki belirteç hedefi sağlar. Derlemde son $T$ belirteç dışındaki her başlangıç konumu geçerli bir pencere tanımlar ve ardışık pencereler bir belirteç dışında tamamen örtüşür (:numref:`fig_lang_model_data`). Eğitim sırasında stokastik gradyan inişinin gerektirdiği karıştırmayı sağlamak için bu pencerelerden oluşan mini yığınları rastgele örnekleriz.

<!--en:ba53549f-->
![*The Time Machine* eserinin açılış BPE belirteçleri üzerinde $T = 5$ uzunluğundaki ilk iki girdi penceresi (␣ baştaki boşluğu gösterir). Her hedef, girdisinin bir belirteç ileri kaydırılmış halidir ve ardışık pencereler bir belirteç dışında tamamen örtüşür; bir mini yığın rastgele çekilen pencereleri bir araya getirir.](../img/mdl-rnn-partitioning.svg)

<!--en:1025ad20-->
Aşağıdaki `TimeMachine` kurucusu tüm hattı bir araya getirir: kısa romanı indirir, :numref:`sec_text-sequence` içindeki BPE belirteçleyicisini eğitir, metni tamsayı kimliklere kodlar ve `num_steps` uzunluğundaki örtüşen tüm pencereleri hizalı girdi (`X`) ve hedef (`Y`) dizileri halinde üst üste dizer. Kimlikleri yeniden metne çözebilmemiz ve tüm belirteçleme kiplerinde tekbiçimli olarak `len(data.vocab)` sorgusu yapabilmemiz için eğitilmiş belirteçleyici hem `data.tokenizer` hem de `data.vocab` üzerinde saklanır.

<!--en:0013d7d6-->
MXNet dizileri aksi belirtilmedikçe float32 sayılar tutar; bu nedenle MXNet kurucusu tamsayı belirteç kimliklerini açıkça ister.

<!--en:c72f1753-->
İlk `num_train` pencereyi eğitim için ve izleyen `num_val` pencereyi doğrulama için ayırıyoruz. Bitişik pencereler yoğun biçimde örtüştüğü için eğitim ayrımının hemen ardından gelen pencereler daha önce eğitim hedefi olarak görülmüş belirteçler içerirdi; sınırda `num_steps` adet pencereden oluşan bir tamponu atmak eğitim ile doğrulama arasındaki her türlü veri sızıntısını önler. Doğrulama sırasında mini yığınlar karıştırılmadan sırayla gezilir.

<!--en:cdd0d6f8-->
Her mini yığın (`batch_size`, `num_steps`) şekilli iki tamsayı tensöründen oluşur. Örnek bir satırın kodunu çözmek `X` tensörünün Wells'in düzyazısını içerdiğini ve `Y` tensörünün tam bir belirteç ileri kaydırıldığını doğrular.

<!--en:11e057a8-->
Bir BPE belirteç penceresi hiçbir sayım tablosunun yararlanamayacağı kadar zengin bir bağlam sunar; nitekim sözcük tablolarımız daha iki sözcüklük geçmişte bile verisiz kalmıştı. Bir sonraki bölümde arama tablolarını, keyfi uzunluktaki bir öneki öğrenilmiş bir gizli duruma sıkıştıran bir sinir ağıyla değiştireceğiz.

<!--en:30ac03ff-->
## Özet

<!--en:12388241-->
Bir dil modeli belirteç dizilerine olasılıklar atar ve olasılığın zincir kuralı bu görevi sonraki belirteç tahminine indirgeyerek aynı modelin hem metin puanlamasına hem de metin üretmesine olanak tanır. Markov varsayımı altında $n$-gram modelleri sonraki belirteç olasılıklarını doğrudan derlem sayımlarından tahmin eder; kurulmaları basit olsa ve yerel olarak akıcı örnekler üretebilseler de üstel büyüyen bağlam uzaylarından ve Zipf tipi ağır kuyruklardan muzdarip olurlar; bu da gözlemlenen $n$-gramların çoğunu tekil halinde bırakarak modellerin genelleme yerine ezberlemesine yol açar. Belirteç başına ortalama çapraz entropinin üsteli olan şaşkınlık, modelin etkin dallanma çarpanını ölçer ve Laplace düzgünleştirmeli trigramların ayrılmış metinde neden kötü başarım gösterdiğini açığa çıkarır. Aradeğerlemeli Kneser–Ney düzgünleştirmesi gözlemlenen sayımlara indirim uygulayıp serbest kalan kütleyi alt mertebedeki devam sayımlarına yeniden dağıtarak sayıma dayalı en güçlü modelleri verir, ancak yine de anlamsal olarak ilişkili belirteçler arasında genelleme yapamaz. Şaşkınlık sözcük dağarcığı ayrıntı düzeyine bağlı olduğu için bayt başına bit ölçütü modeller arası adil karşılaştırmalar adına belirteçlemeden bağımsız bir sıkıştırma oranı sağlar. Son olarak ilerleyen bölümlerdeki sinirsel dil modellerini beslemek üzere BPE ile belirteçlenmiş derlemi doğrulama ayrımına sızıntıyı önleyen temiz bir boşluk bırakarak sabit uzunluklu örtüşen girdi–hedef pencerelerine dönüştürürüz.

<!--en:2294243a-->
## Alıştırmalar

<!--en:30a1fcba-->
1. **Yoğun ve seyrek depolama.** $|\mathcal{V}| = 50{,}000$ sözcük belirteçlik bir sözcük dağarcığı üzerinde bir 5-gram modelini ele alın.
    1. :eqref:`eq_ngram_mle` koşullu olasılıklarını tutan yoğun bir tablo kaç eleman içerir?
    1. Bunun yerine yalnızca bir trilyon belirteçlik bir derlemde gözlemlenen 5-gramların eleman başına 16 bayt ile saklandığını varsayın. En fazla ne kadar bellek gerekir ve olası tüm 5-gramların ne kadarı kapsanır?
    1. :numref:`subsec_markov-models-and-n-grams` içindeki sözcük dağarcığı $|\mathcal{V}| = 4{,}316$ elemanlıdır ve oradaki kod eğitim metnindeki farklı sözcük trigramlarının sayısını yazdırır. Olası tüm trigramların ne kadarı eğitimde geçer? Ayrılmış trigramların ne kadarı eğitimde geçer? Buna göre (b) şıkkında hesaplanan kapsama oranı, yeni metin üzerindeki bir sorgunun 5-gramını tabloda ne sıklıkla bulacağına ilişkin iyi bir tahmin midir?

<!--en:fcd0f1f2-->
1. [code] **Düzgünleştirme sabiti.** Unigram, bigram ve trigram sözcük modelleri için :eqref:`eq_laplace_smoothing` içindeki $\alpha$ parametresini $k = -16, -15, \ldots, 2$ olmak üzere $\alpha = 10^{k/4}$ biçimindeki 19 değer üzerinde tarayın ve ayrılmış metin şaşkınlığını logaritmik eksende $\alpha$ değerine karşı çizin.
    1. En iyi $\alpha$ değeri $n$ ile nasıl değişir ve neden?
    1. Her biri kendi en iyi $\alpha$ değerinde olmak üzere üç modeli ayrılmış metin şaşkınlığına göre sıralayın. Bu sıralama, `NGramLM` sınıfının varsayılan $\alpha = 0.01$ değeriyle :numref:`subsec_perplexity` içinde yazdırılan sıralamadan nasıl farklılaşır?
   :exlabel:`ex_language-model-smoothing-constant`

<!--en:1e5fc863-->
1. **Çarpıklık altında şaşkınlık.** On simge üzerindeki bir eğitim derlemi %91 oranında tek bir simgeden ve kalan dokuz simgenin her birinden %1 oranında oluşuyor.
    1. Bu derlemden tahmin edilen unigram modelinin aynı dağılımdan çekilen uzun bir test metni üzerindeki şaşkınlığını hesaplayın. Sonuç, on olan sözcük dağarcığı boyutuyla karşılaştırıldığında nasıldır?
    1. :numref:`subsec_perplexity` içindeki sözcük düzeyinde unigram modeli binlerce sözcük türü arasından seçim yapar. Ayrılmış metin şaşkınlığını eşit olasılıklı etkin seçenek sayısı olarak okuyun ve bu sayının neden $|\mathcal{V}|$ değerinin çok altında kaldığını :eqref:`eq_zipf_law` ile verilen Zipf yasasıyla açıklayın.

    *Daniel Jurafsky ve James H. Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), 3. baskı taslağı, Alıştırma 3.12 kaynağından uyarlanmıştır.*

<!--en:ab398937-->
1. **Örtüşen pencereler.** `d2l.TimeMachine` sınıfı derlemdeki olası her başlangıç konumu için `num_steps + 1` ardışık belirteçten oluşan bir satır kurar. Bir satırın ilk `num_steps` belirteci `X` içinde bir satır, son `num_steps` belirteci ise `Y` içinde eşleşen satırı oluşturur. İlk `num_train` satır eğitime gider, sonraki `num_steps` satır atılır ve onların ardından gelen `num_val` satır doğrulamaya ayrılır (:numref:`subsec_partitioning-seqs`). `num_steps=32`, `num_train=10000` ve `num_val=5000` değerlerini alın.
    1. Girdi ve hedef belirteçlerini birlikte saydığınızda eğitim satırları derlemin hangi konumlarına, doğrulama satırları ise hangi konumlarına temas eder? Hiçbir satır atılmasaydı kaç konuma her ikisi birden temas ederdi ve bu durum doğrulama puanını neden şişirirdi?
    1. Eğitim aralığının iç kısmındaki bir belirteç bir dönemde kaç kez hedef olarak görev yapar?
    1. Yaklaşık 66 000 belirteçlik tüm derlemin örtüşmeyen 32 belirteçlik pencerelere bölünmesi kaç pencere üretir? Bu bölümlemeyi pencere sayısı ve kapsanan farklı derlem konumu sayısı bakımından örtüşen 10 000 eğitim satırıyla karşılaştırın.

<!--en:79f73761-->
1. [code] **Uzunluklar genelinde normalleştirme.** ● `NGramLM` sınıfında dizi sonu belirteci yoktur. Üç simgeli bir sözcük dağarcığı üzerindeki kısa bir dizge üzerinde $\alpha = 1$ ve `vocab_size=3` ile bir bigram `NGramLM` eğitin. Uzunluğu 2 olan tüm dizilerin olasılıklarını ve ayrı olarak uzunluğu 3 olan tüm dizilerin olasılıklarını toplamak için `prob` metodunu ve :eqref:`eq_lm_factorization` zincir kuralını kullanın.
    1. Her bir toplam neye eşittir ve bu iki toplam, uzunluğu önceden sabitlenmemiş diziler üzerindeki bir dağılım olarak model hakkında ne söyler?
    1. Sözcük dağarcığına bir dizi sonu belirteci ekleyerek `vocab_size=4` yapın ve bu belirteci eğitim dizgesinin sonuna ekleyin. Bir diziyi bu belirteci ürettiği anda tamamlanmış sayın. Tamamlanmış tüm dizilerin olasılıkları toplamının artık tam olarak bire eşit olduğunu gösterin. Modelin hangi özelliği hiç bitmeyen diziler üzerinde olasılık kütlesi kalmasını engeller?

    *Daniel Jurafsky ve James H. Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), 3. baskı taslağı, Alıştırma 3.5 kaynağından uyarlanmıştır.*

<!--en:8242db42-->
1. [code] **Görülen ve görülmeyen trigramlar.** ● Üçüncü sözcükten itibaren ayrılmış metin konumlarını, o konumda biten sözcük trigramının eğitimde geçip geçmediğine göre ikiye ayırın. :exref:`ex_language-model-smoothing-constant` problemindeki taramadan elde edilen kendi en iyi $\alpha$ değerlerinde bigram ve trigram sözcük modellerini alın ve her grup üzerinde her modelin ortalama negatif log-olabilirliğini hesaplayın. Hangi grupta trigram daha iyi modeldir ve :eqref:`eq_kneser_ney` ile verilen Kneser–Ney bundan nasıl yararlanır?

<!--en:d7dcec1c-->
[Tartışmalar](https://d2l.discourse.group/t/117)

<!--en:7c88790f-->
[Tartışmalar](https://d2l.discourse.group/t/118)

<!--en:561d9376-->
[Tartışmalar](https://d2l.discourse.group/t/1049)

<!--en:08430c7a-->
[Tartışmalar](https://d2l.discourse.group/t/18012)

<!--en:80d3c89f-->
Dil Modelleri, Şaşkınlık ve Bayt Başına Bit<br>**zincir kuralı çarpanlara ayırma · n-gram MLE · Zipf yasası · şaşkınlık · Laplace ve Kneser–Ney düzgünleştirmesi · bayt başına bit · kayan pencereler**

<!--en:eddb29b8-->
::: {.slide title="İstatistiksel Dil Modellemenin Temel Problemi"}

<!--en:412fafa0-->
[Motivasyon ve Zincir Kuralı Formülasyonu]{.kicker}

<!--en:06fe742c-->
- **$10^{30}$ dizi patlamasını aşmak:** 1024 belirteçlik bir sözcük dağarcığı üzerinde 10 uzunluğunda $1024^{10} \approx 10^{30}$ dizi vardır; buna karşın zincir kuralı bileşik yoğunluk tahminini her $t$ adımında sonraki belirteç sınıflandırmasına indirger.

<!--en:3a388259-->
- **Tek dağılım, iki işlem:** $P(x_t \mid x_{<t})$ koşullu olasılıkları hem aday metin parçalarını **puanlar** (örneğin konuşma tanımada eşsesli ifadelerin belirsizliğini giderir) hem de soldan sağa atasal örnekleme yoluyla yeni metin **üretir**.

<!--en:1a7782c6-->
::: {.slide title="Markov Kısaltması ve n-Gram En Çok Olabilirlik"}

<!--en:52a1f49e-->
[Sayıma Dayalı Dil Modelleri]{.kicker}

<!--en:4068f894-->
Tam $x_{<t}$ öneki sınırsız büyüdüğü için bir **$n$-gram dil modeli** $(n - 1)^\textrm{th}$ mertebeden Markov yaklaşıklaması uygular ve her koşullu olasılığı eğitim derlemi sayımlarının $N(\cdot)$ deneysel oranıyla tahmin eder:

<!--en:f991a26f-->
- **$n = 1, 2, 3$ mertebeleri:** Unigram ($n = 1$, sıfır bağlam), bigram ($n = 2$, önceki 1 belirteç) ve trigram ($n = 3$, önceki 2 belirteç).

<!--en:083c66bf-->
- **Yerel kalıp yakalama ve katı determinizm:** `"the time"` ($N = 87$) sonrasında sözcük trigramı `"traveller"` için $0.54$ ve `"machine"` için $0.31$ atar; ancak **eğitimde gözlemlenen tüm sözcük çiftlerinin $84\%$ kadarını yalnızca tek bir benzersiz devam izler**.

<!--en:72b9e203-->
::: {.slide title="Sayıma Dayalı n-Gram Modellerini Kurma ve Örnekleme"}

<!--en:c8bf2621-->
[Sıfırdan Gerçekleştirim]{.kicker}

<!--en:f6ad2b70-->
`NGramLM` sınıfı gözlemlenen her $(n - 1)$ belirteçlik bağlamı ardıllarının bir `Counter` nesnesine eşler:

<!--en:8a28df16-->
::: {.slide title="Yüksek Mertebeli n-Gramlarda Ezberleme Yanılsaması"}

<!--en:d03584e4-->
[Nitel Örnekleme ve Gerçek Genelleme]{.kicker}

<!--en:5a8f9715-->
Akıcı görünen örneklerin genellemeyi mi yoksa bire bir kopyalamayı mı yansıttığını sınamak için `longest_copy` fonksiyonu üretilen sözcükler içinde eğitim metninden doğrudan kopyalanan en uzun bitişik dizilimi ölçer:

<!--en:dfa57feb-->
**Örnek incelemesi neden yanıltabilir:** Unigram kopuk sözcük salatası üretir; bigram yerel olarak geçerli çiftleri zincirler; trigram ise kulağa çarpıcı biçimde H. G. Wells gibi gelir, **çünkü örnekleyici eğitimde yalnızca tek devamı olan $84\%$ oranındaki sözcük çiftlerinden birine her düştüğünde ardışık 7 ila 12 sözcüğü harfi harfine kopyalar**.

<!--en:53e06b39-->
::: {.slide title="Seyreklik Duvarı: Üstel Bağlam Büyümesi"}

<!--en:160996a8-->
[Sayım Tablolarının İstatistiksel Darboğazı]{.kicker}

<!--en:8ad9398e-->
Yüksek mertebeli $n$-gramlar neden eğitim metninde ezberlemeye çöker ve ayrılmış metinde başarısız olur? *Olası* $n$-gramların sayısı $|\mathcal{V}|^n$ olarak üstel büyürken derlem boyutu yalnızca doğrusal büyür:

<!--en:57bbbada-->
- **Ayrılmış metinde yıkıcı sıfır sayımlar:** *The Time Machine* metninin son $10\%$ diliminde unigramların $8.4\%$ kadarı (`<unk>` ile eşlenir), sözcük bigramlarının $51.5\%$ kadarı ve **sözcük trigramlarının $87.0\%$ kadarı** eğitim ayrımında hiç geçmemiştir.

<!--en:ed4c65be-->
- **Bellek karmaşıklığı:** Yoğun bir $|\mathcal{V}|^n$ dizisi ($4316^3 \approx 8 \times 10^{10}$ hücre) ayırmak yerine iç içe bir karma tablosu olan `self.cont[ctx][token]` yalnızca eğitimde sıfırdan farklı sayımla fiilen geçen $n$-gramları saklar.

<!--en:1370743d-->
- **Sıfır olasılık çöküşü:** En çok olabilirlik tahmini ($\hat{P} = N(\text{trigram}) / N(\text{bigram})$) altında görülmeyen her $n$-gram $0$ olasılık alır ve tek bir yeni sözcük üçlüsü tüm doğrulama parçasına $\prod_{t=1}^T \hat{P}(x_t \mid x_{<t}) = 0$ atanmasına yol açar.

<!--en:4357e78e-->
::: {.slide title="Doğal Dil Sıklıklarında Zipf Kuvvet Yasası"}

<!--en:05986183-->
[Doğal Dil İstatistikleri]{.kicker}

<!--en:5e5f833c-->
Sayım tablolarının bu kadar hızla seyrekleşmesinin nedeni doğal dildeki sözcük sıklıklarının aşırı çarpık olması ve $i = 1, 2, \ldots, |\mathcal{V}|$ sıraları boyunca **Zipf kuvvet yasasını** izlemesidir:

<!--en:d5fef681-->
- **Durdurma sözcüklerinin baskınlığı:** İlk 10 sözcük (*the, I, and, of, a, to, was, in, that, my*) işlev sözcükleridir; 10. sıra (`'my'`, $440$) şimdiden
  1. sıradan (`'the'`, $2{,}261$) $5\times$ daha nadirdir.

<!--en:8c864e35-->
- **Doğrusal log–log eğimi:** $10\text{--}1000$ sıraları üzerinde yapılan uydurma $s = 1.04 \approx 1$ Zipf üssünü verir.

<!--en:a218c335-->
::: {.slide title="Unigramlardan Trigramlara Ağır Tekil Kuyruklar"}

<!--en:6fff9261-->
[Zipf Seyreklik Ölçeklenmesi]{.kicker}

<!--en:4fc832a4-->
Sözcük unigramları, bigramları ve trigramları için sıra–sıklık eğrilerini aynı log–log eksenlerinde çizmek, $n$ büyüdükçe kuvvet yasası kuyruklarının nasıl düzleştiğini ve tekillerin ($N = 1$) egemenliğine girdiğini ortaya koyar:

<!--en:172bddaa-->
- **Düzleşen Zipf üsleri:** Kuvvet yasası eğimi unigramlarda $s = 1.04$ değerinden bigramlarda $s = 0.69$ ve trigramlarda $s = 0.47$ değerlerine düşer.

<!--en:272dd8a1-->
- **Tekil patlaması:** *The Time Machine* içindeki **farklı sözcüklerin $52\%$ kadarı**, **farklı bigramların $82\%$ kadarı** ve **farklı trigramların $95\%$ kadarı** tüm derlemde yalnızca *bir kez* geçer.

<!--en:10bd0129-->
- **Sonuç:** Her bağlam demetini bağımsız tahmin etmek, bağlama eklenen her belirteç için üstel olarak daha büyük derlemler gerektirir.

<!--en:97d19d6b-->
::: {.slide title="Şaşkınlık: Belirteç Başına Etkin Dallanma Çarpanı"}

<!--en:d2d03114-->
[Nicel Değerlendirme Ölçütü]{.kicker}

<!--en:97c865eb-->
- **Etkin dallanma çarpanı:** Her hedef belirtece $1/k$ olasılığı atamak $\textrm{PPL} = k$ verir; bu da her adımda adil bir $k$ yüzlü zar atmanın belirsizliğine eşdeğerdir.

<!--en:66f0631d-->
- **Kalibrasyon ölçeği:** $\textrm{PPL} = 1$ (deterministik kâhin) ile $|\mathcal{V}|$ (birörnek tahmin) arasında değişir ve herhangi bir test belirteci $0$ olasılık aldığında $\infty$ olur.

<!--en:8d42b5a7-->
::: {.slide title="Laplace (α-Eklemeli) Düzgünleştirme ve Hata Kipleri"}

<!--en:7a28ba67-->
[Klasik Sayım Düzgünleştirmesi]{.kicker}

<!--en:379af587-->
**Laplace ($\alpha$-eklemeli) düzgünleştirmesi**, her $n$-gram payına bir $\alpha > 0$ sözde sayımı ve bağlam paydasına $\alpha|\mathcal{V}|$ ekleyerek sıfır olasılıkları ortadan kaldırır:

<!--en:b3eb89a2-->
- **Akıcılık ve şaşkınlık paradoksu:** Laplace düzgünleştirmesi ($\alpha = 0.01$) altında, üretilen örnekleri Wells üslubuna en çok benzeyen trigram modeli **en kötü ayrılmış metin şaşkınlığına ($2{,}481.4$, bigram için ise $753.6$)** uğrar.

<!--en:df1412c7-->
- **Laplace düzgünleştirmesi $n = 3$ düzeyinde neden başarısız olur:** Doğrulama trigramlarının $87\%$ kadarı görülmemiş olduğundan Laplace düzgünleştirmesi hem genel sözcük sıklığını hem de gözlemlenen $(x_{t-1})$ bigram bağlamını yok sayarak test konumlarının çoğuna neredeyse birörnek bir tahmin (iki sözcüklük bağlamın kendisi görülmemiş olduğunda, yani yaklaşık yarısında tam olarak $1/|\mathcal{V}|$) verir.

<!--en:f4873a7b-->
::: {.slide title="Aradeğerlemeli Kneser–Ney: İndirim ve Geri Çekilme"}

<!--en:7a929a77-->
[En Gelişmiş Sayım Düzgünleştirmesi]{.kicker}

<!--en:1cbf0dc6-->
- **Mutlak indirim ($D \approx 0.93$):** Tekil seçilim yanlılığını düzeltmek için sıfırdan farklı her sayımdan $D = c_1 / (c_1 + 2c_2)$ çıkarır ve $D\,S(u)/N(u)$ kütlesini serbest bırakır.

<!--en:9f5c2584-->
- **Özyinelemeli aradeğerleme:** Serbest kalan kütleyi $1/|\mathcal{V}|$ birörnek tabanına kadar geri çekilmiş $u' = u_{2:}$ sonek bağlamına aktarır.

<!--en:89be6617-->
- **Alt mertebelerde devam sayımları:** Alt mertebeler $w$ sözcüğünden önce kaç *farklı öncülün* geldiğini sayar (bağlama bağımlı `"traveller"` yerine çok yönlü `"said"` sözcüğünü ödüllendirir).

<!--en:0ce350cf-->
::: {.slide title="Python ile Aradeğerlemeli Kneser–Ney Gerçekleştirimi"}

<!--en:c8bf2621-2-->
[Sıfırdan Gerçekleştirim]{.kicker}

<!--en:08f97d4a-->
`kneser_ney` fonksiyonu devam sayımlarını türetir, $D_k = c_1 / (c_1 + 2c_2)$ değerini tahmin eder ve özyinelemeyi hesaplar:

<!--en:e3eb5f91-->
::: {.slide title="Görülen ve Görülmeyen Sözcüklerde Kneser–Ney ve Laplace"}

<!--en:18c4776a-->
[Deneysel Düzgünleştirme Karşılaştırması]{.kicker}

<!--en:de8dbc27-->
`"the time"` ($N = 87$) bağlamından sonra ve tüm doğrulama ayrımı boyunca Kneser–Ney yöntemini Laplace ($\alpha = 0.01$) ile karşılaştırmak, Kneser–Ney'in istatistiksel NLP alanına neden yirmi yıl boyunca egemen olduğunu gösterir:

<!--en:e6e980b2-->
- **Sık geçen $n$-gramları koruma:** Görülen `"traveller"` ($N = 47$) için $D \approx 0.93$ çıkarmak $P_{\textrm{KN}} = 0.53 \approx 47/87$ değerini korurken, Laplace kütlenin üçte birini ($\hat{P}_\alpha = 0.36$) $4{,}316 \times 0.01 = 43.16$ hayalet sayıma harcar.

<!--en:c4fab331-->
- **Görülmeyen devamları ayırt etme:** Laplace görülmeyen `"was"` ve `"filby"` sözcüklerine bire bir aynı olasılığı ($7.7 \times 10^{-5}$) verirken, Kneser–Ney çok yönlü `"was"` sözcüğünü bağlama bağımlı `"filby"` sözcüğünden **$16\times$ daha yüksek** puanlayarak ayrılmış trigram şaşkınlığını $8\times$ düşürür ($2{,}481.4 \to 300.1$).

<!--en:36491e05-->
::: {.slide title="Şaşkınlık Neden Farklı Belirteçleyicileri Karşılaştıramaz?"}

<!--en:fdbd278b-->
[Belirteçleyiciden Bağımsız Değerlendirme]{.kicker}

<!--en:d3c5cfe4-->
- **Ölçek uyumsuzluğu:** Şaşkınlık $T$ belirteç sayısına bölme yaptığı için bir karakter modeli ($\textrm{PPL} \approx 6.4$), BPE-1024 modeli ($\textrm{PPL} \approx 63$) ve sözcük modeli ($\textrm{PPL} \approx 300$) birbiriyle uyumsuz ölçeklerde yer alır.

<!--en:6cebe169-->
- **Bayt başına bit ($\textrm{bpb}$):** Toplam 2 tabanlı sürpriz değerini değişmez UTF-8 bayt uzunluğu $B$'ye göre normalleştirmek tam kayıpsız sıkıştırma oranını ($\textrm{bpb}/8$) ölçer.

<!--en:96e41484-->
::: {.slide title="Karakterleri, BPE'yi ve Sözcükleri Bit/Bayt Ölçeğinde Karşılaştırma"}

<!--en:48f83f93-->
[Ayrıntı Düzeyleri Arası Kıyaslama]{.kicker}

<!--en:9c05b93b-->
Karakter, BPE-1024 ve sözcük belirteçlemeleri üzerindeki trigram modellerini bire bir aynı ayrılmış metin üzerinde değerlendirmek (sözcük modelindeki her `<unk>` belirtecini harf harf kodlamak üzere $\log_2 27$ bit/harf ekleyerek) üçünü de tek bir ölçeğe yerleştirir:

<!--en:284cbfea-->
- **$400\times$ PPL farkından $0.2$ bpb farkına:** Laplace şaşkınlıkları $6.4$ ile $2{,}481.4$ arasında yayılırken Laplace bayt başına bit değerleri $2.58\text{--}2.81$ bpb aralığında toplanır.

<!--en:7515a26d-->
- **BPE-1024 neden kazanır ($1.90$ KN bpb):** İki BPE belirteci $\sim 6$ karakteri kapsarken (karakter trigramındaki 2 karaktere karşılık) **sıfır `<unk>` harf kodlama cezası** öder (bu ceza sözcük trigramına $\approx 0.6$ bpb yükler).

<!--en:3b75e339-->
::: {.slide title="Sinirsel Eğitim İçin Kayan Girdi–Hedef Pencereleri"}

<!--en:67c7b5cb-->
[Dizi Verisi Bölümleme]{.kicker}

<!--en:53e7a41d-->
§{sec_rnn}–§{sec_decoding} arasındaki sinirsel dil modellerini mini yığın SGD ile eğitmek üzere BPE kodlu $x_1, x_2, \ldots$ derlemini $T = \texttt{num\_steps}$ uzunluğunda örtüşen pencerelere dilimliyoruz:

<!--en:db8bb7a7-->
- **Hizalı girdi ve 1 adım kaydırılmış hedef:** $i$ indisinden başlayan bir pencere $\mathbf{X}_{i,:} = (x_i, \ldots, x_{i+T-1})$ girdi satırını ve $\mathbf{Y}_{i,:} = (x_{i+1}, \ldots, x_{i+T})$ hedef satırını oluşturur.

<!--en:67ddad03-->
- **Yoğun gözetim (satır başına $T$ hedef):** Bir pencere içindeki her $t \in \{1, \ldots, T\}$ adımı $(x_i, \ldots, x_{i+t-1})$ önekinden sıradaki $x_{i+t}$ belirtecini tahmin eder.

<!--en:451aa98f-->
- **Rastgele mini yığın örneklemesi:** Pencere başlangıç indislerini `(batch_size, num_steps)` şekilli mini yığınlar halinde karıştırmak SGD güncellemeleri arasındaki gradyan ilintisini kırar.

<!--en:e3911ef1-->
::: {.slide title="Pencereler Arasında Eğitim–Doğrulama Sızıntısını Önleme"}

<!--en:dee0267b-->
[Veri Hattı Gerçekleştirimi ve Sızıntı Koruması]{.kicker}

<!--en:3e70d648-->
::: {.slide title="Pencereler Arasında Eğitim–Doğrulama Sızıntısını Önleme (Devamı)"}

<!--en:dee0267b-2-->
[Veri Hattı Gerçekleştirimi ve Sızıntı Koruması]{.kicker}

<!--en:2e8c089b-->
- **Sınırda neden `num_steps` pencere atılır:** $T$ uzunluğundaki bitişik pencereler $T - 1$ belirteçte örtüşür; `windows[num_train : num_train + num_steps]` aralığını atlamak hiçbir doğrulama belirtecinin daha önce eğitim hedefi olarak görülmemesini sağlar.

<!--en:4f346b10-->
::: {.slide title="TimeMachine Yükleyicisinden Gelen Mini Yığınları İnceleme"}

<!--en:80c2718c-->
[Tensör Şekillerini ve Hizalamayı Doğrulama]{.kicker}

<!--en:e5e99b0c-->
`data.train_dataloader()` çağrısından gelen her mini yığın, `Y` içindeki her elemanın `X` tensörünün bir sütun sola kaydırılmış hali olduğu `(batch_size, num_steps)` şekilli `(X, Y)` tamsayı kimlik tensör çiftini verir:

<!--en:154381af-->
::: {.slide title="Kavram Kontrolü: Düzgünleştirme, Şaşkınlık ve Sızıntı"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:b5401de3-->
Düzgünleştirme, bayt başına bit ve pencere bölümleme üzerine bu üç nicel soruyu çözün:

<!--en:507a57ec-->
1. **Laplace sözde sayım seyrelmesi:** *The Time Machine* içinde `"the time"` dizilimi $N(u) = 87$ kez geçer ve ardından $N(u, w) = 47$ kez `"traveller"` gelir ($|\mathcal{V}| = 4{,}316$). $\alpha = 0.01$ ve $\alpha = 1.0$ değerlerinde Laplace düzgünleştirmeli $\hat{P}_\alpha(\textrm{traveller} \mid \textrm{the time})$ olasılığını hesaplayın. $\alpha = 1.0$ neden çöker?

<!--en:1cbdf2ab-->
2. **Şaşkınlıktan bayt başına bite:** Sinirsel bir BPE dil modeli, her BPE belirtecinin ortalama $2.80$ UTF-8 bayt olduğu metin üzerinde $\textrm{PPL} = 64.0$ doğrulama şaşkınlığı elde ediyor. Bayt başına bit ($\textrm{bpb}$) değeri nedir ve bir aritmetik kodlayıcı metni özgün UTF-8 bayt boyutunun yüzde kaçına sıkıştırabilir?

<!--en:b4347abb-->
3. **Kneser–Ney'de devam sayımları:** `"Francisco"` sözcüğünün haber derlemlerinde ham sıklığı yüksektir ancak neredeyse yalnızca `"San"` sonrasında görülür. `"ate ___"` gibi görülmemiş bir bigram bağlamından sonra unigram MLE olasılığını Kneser–Ney unigram devam olasılığıyla karşılaştırın.

<!--en:b845d8e2-->
::: {.slide title="Kavram Kontrolü: Düzgünleştirme, Şaşkınlık ve Sızıntı (Yanıtlar)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:34b62cec-->
1. **$\alpha = 0.01$:** $(47 + 0.01) / (87 + 43.16) = 47.01 / 130.16 \approx 0.361$. **$\alpha = 1.0$:** $(47 + 1) / (87 + 4316) = 48 / 4403 \approx 0.0109$; burada $4{,}316$ birörnek sözde sayım, $87$ gerçek gözlemi $50\times$ oranında boğar.

<!--en:35caf3b6-->
2. **$\textrm{bpb} = \log_2(64.0) / 2.80 = 6.00 / 2.80 \approx 2.14\text{ bits/byte}$** olup özgün bayt boyutunun $2.14 / 8 \approx 26.8\%$ kadarına karşılık gelen bir kayıpsız sıkıştırma oranı verir.

<!--en:6b05e7e2-->
3. **Unigram MLE ve devam olasılığı:** Ham unigram MLE toplam geçiş sayısına dayanarak `"Francisco"` sözcüğüne yüksek puan verirken, Kneser–Ney devam olasılığı `"Francisco"` öncesinde kaç *farklı öncülün* geldiğini sayar ($\approx 1$, `"San"`) ve `"ate"` sonrasında ona sıfıra yakın olasılık atar.

<!--en:9f7c66ab-->
::: {.slide title="Özet: Dil Modelleme ve Değerlendirme Ölçütleri"}

<!--en:408fcbdb-->
[Temel Çıkarımlar]{.kicker}

<!--en:846a9ff4-->
| Model / Ölçüt | Matematiksel Tanım | Temel Güçlü Yön | Temel Sınırlama |

<!--en:37da18ea-->
| **$n$-gram MLE** | $\|u\| = n - 1$ için $\hat{P}(x_t \mid u) = \frac{N(u, x_t)}{N(u)}$ | Hızlı tek geçişli sayım; sık yerel kalıpları yakalar | Ayrılmış sözcük trigramlarının $87\%$ kadarında $N = 0 \implies \textrm{PPL} = \infty$ |

<!--en:fddeee29-->
| **Laplace ($\alpha$-eklemeli) düzgünleştirme** | $\hat{P}_\alpha(x_t \mid u) = \frac{N(u, x_t) + \alpha}{N(u) + \alpha \lvert\mathcal{V}\rvert}$ | Her yerde $\hat{P}_\alpha > 0$ olmasını garanti eder | Görülen sayımları seyreltir; görülmeyen bağlamlarda düz birörnek $1/\lvert\mathcal{V}\rvert$ tahminine döner |

<!--en:e19b430c-->
| **Aradeğerlemeli Kneser–Ney** | $\frac{\max(N(u,w)-D, 0)}{N(u)} + \frac{D\,S(u)}{N(u)} P_{\textrm{KN}}(w \mid u')$ | Tekillere indirim uygular ($D \approx 0.9$); devam sayımlarına geri çekilir | Belirteçleri ayrık ve dik simgeler olarak ele alır (`"cat"` $\perp$ `"feline"`) |

<!--en:fa707bc4-->
| **Şaşkınlık ($\textrm{PPL}$)** | $\exp\bigl(-\frac{1}{T}\sum_{t=1}^T \log P(x_t \mid x_{<t})\bigr)$ | Belirteç başına uzunlukla normalleştirilmiş etkin dallanma çarpanı | Ölçek, belirteçleyici sözcük dağarcığı boyutuna $\lvert\mathcal{V}\rvert$ ve ayrıntı düzeyine bağlıdır |

<!--en:2924c471-->
| **Bayt başına bit ($\textrm{bpb}$)** | $\frac{1}{B}\sum_{t=1}^T -\log_2 P(x_t \mid x_{<t}) = \frac{T}{B}\log_2 \textrm{PPL}$ | Belirteçleyiciden bağımsız kayıpsız sıkıştırma oranı ($\textrm{bpb}/8$) | Belirteçleyicide `<unk>` varsa açık OOV karakter kodlama cezası gerektirir |
