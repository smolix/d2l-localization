<!--en:6a1d8dc7-->
# Geçitli Yinelemeli Ağlar

<!--en:9be19792-->
:numref:`sec_rnn-scratch` içindeki yalın yinelemeli ağ tanınabilir sözcükler ve noktalama işaretleri üretir; ancak birkaç sözcükten uzun dizilerde dilbilgisi dağılır. *"the keys to the cabinet in the hall"* ("koridordaki dolabın anahtarları") ifadesinden sonraki fiili tahmin etmeyi düşünelim: tekil *"is"* yerine çoğul *"are"* seçmek, 30 karakter gerideki *"keys"* sözcüğünün çoğul olduğunu hatırlamayı gerektirir. Yalın bir RNN her adımda tüm durumunun üzerine aynı yinelemeli matris ve $\tanh$ doğrusal olmayan dönüşümü üzerinden yeniden yazdığı için hem ileri sinyal hem de geriye doğru gradyan onlarca adım içinde hızla sönümlenir. Bir yinelemeli ağ okuduğu bilgiyi yüzlerce adım boyunca nasıl koruyabilir?

<!--en:627e119b-->
1990'ların sonunda sunulan çözüm, ağın durumunun ne kadarını koruyacağına birim birim ve adım adım bir *geçit* aracılığıyla karar vermesini sağlamaktır: geçit, mevcut girdi ve önceki durumdan hesaplanan $(0, 1)$ aralığında değerlerden oluşan bir vektördür. Geçidi $1$ yakınında kalan bir birim hem sakladığı içeriği hem de geriye doğru gradyanı adım boyunca özünde değiştirmeden geçirir. Aşağıda iki klasik geçitli mimariyi, yani uzun kısa süreli belleği (LSTM) ve geçitli yinelemeli birimi (GRU) kuruyor; bunları yapay gecikmeli geri çağırma ve :numref:`chap_transformers` içindeki bayt düzeyinde WikiText-103 kıyaslaması üzerinde değerlendiriyoruz. Geçitler uzun menzilli koruma sorununu çözse de önceki duruma bağımlılıkları eğitimi hâlâ adım adım ardışık ilerlemeye zorlar; :numref:`sec_linear-recurrence` bu darboğazı ortadan kaldırır.

<!--en:7ccd7d65-->
Bu bölüm boyunca denklemleri sütun vektörleri kullanarak tek bir dizi için yazarken, kod satır vektörleriyle dizi mini yığınlarını işler.

<!--en:b19401fc-->
## Geçitler

<!--en:609da68f-->
### Kaybolan Gradyanlar

<!--en:3c9e608e-->
:numref:`subsec_bptt_analysis` içinden, gizli durumu $\mathbf{h}_t \in \mathbb{R}^d$ olan yalın bir RNN boyunca gradyanların nasıl yayıldığını hatırlayalım:

<!--en:eb3d6908-->
$\mathbf{h}_{t-k}$ durumundaki küçük bir değişim, $k$ adet $\mathbf{J}_s = \textrm{diag}(1 - \mathbf{h}_s^2)\,\mathbf{W}_\textrm{hh}$ adım Jacobi matrisinden oluşan bir zincirle çarpılarak $\mathbf{h}_t$ durumuna ulaşır:

<!--en:4eb7b466-->
Tek bir skaler birim için her çarpan, büyüklüğü en fazla $|w|$ olan $w(1 - h_s^2)$ değeridir. $|w| < 1$ olduğunda çarpım en az $|w|^k$ kadar hızlı küçülür ($w = 0.9$ için 30 adımda yaklaşık $4\%$ ve 100 adımda $\le 0.003\%$ düzeyine iner).

<!--en:71d5728c-->
Bir $\mathbf{W}_\textrm{hh}$ matrisinin en büyük tekil değeri $1$ değerinin altındaysa her çarpan her vektörü daraltır ve çarpım sıfıra yakınsamak zorundadır. Çok sayıda adım boyunca matris kuvvetleri $\rho^k$ olarak ölçeklenir; burada *spektral yarıçap* $\rho$ (en büyük özdeğer büyüklüğü) $\rho \le \|\mathbf{W}_\textrm{hh}\|_2$ eşitsizliğini sağlar. $\rho \approx 1$ ise ve $\tanh$ neredeyse doğrusal kalacak biçimde durum küçük kalırsa, başat özvektörler doğrultusundaki bileşenler birçok adım boyunca varlığını sürdürebilir; aşağıdaki deneylerimizde bu sınır rejimini gözlemleyeceğiz. $\rho \approx 1$ değerinden uzaklaşıldığında gradyanlar ya patlar (gradyan kırpma bunu sınırlayabilir) ya da kaybolur (sonradan yapılan hiçbir yeniden ölçeklendirme bunu geri getiremez).

<!--en:f1168068-->
### Toplamsal Bellek

<!--en:a28f9280-->
Birim Jacobi değerine sahip en basit yineleme, her $k$ gecikmesinde $\partial c_t / \partial c_{t-k} = 1$ sağlayan $c_t = c_{t-1} + x_t$ biçimindeki saf akan toplamdır. Ancak ağırlıksız bir toplam hiçbir zaman unutmaz: geçmişteki her girdi eşit ağırlıkla üst üste binmiş halde kalır ve durumun varyansı dizi uzunluğuyla birlikte büyür.

<!--en:e095d906-->
### Öğrenilmiş Sönümleme Olarak Geçitler

<!--en:a7a5ccc1-->
İlgili girdileri korurken ilgisiz olanları atmak için, ağın her adımda bir $f_t \in (0, 1)$ koruma kesri ve yeni aday içerik $\tilde{c}_t$ ile çarpılan bir $i_t \in (0, 1)$ girdi kesri seçmesine izin veriyoruz:

<!--en:d2da23ff-->
Doğrudan bellek yolu boyunca $k$ adımlık türev, korunan kesirlerin çarpımıdır: $\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s$. Sabit bir $f$ koruma kesrinde saklanan bir değer, *yarı ömrü* $\ln 2 / \ln(1/f)$ adım olmak üzere $f^k$ olarak sönümlenir: bu süre $f = 0.9$ için yaklaşık 7 adım, $f = 0.99$ için 69 adım ve $f = 0.999$ için 693 adımdır. $f_t \to 1$ seçimi bir değeri ve gradyanını süresiz olarak korurken, $f_t \to 0$ seçimi hücreyi tek adımda temizler.

<!--en:54b03ac8-->
Genişliği $d$ olan bir katmanda bellek, dışarıya açık bir $\mathbf{h}_t \in \mathbb{R}^d$ gizli durumunun eşlik ettiği bir $\mathbf{c}_t \in \mathbb{R}^d$ vektörüne dönüşür. Her *geçit*, mevcut $\mathbf{x}_t$ girdisini ve önceki $\mathbf{h}_{t-1}$ çıktısını okuyan bir sigmoid katmanı aracılığıyla $(0, 1)^d$ içinde bir vektör hesaplar:

<!--en:06da2577-->
Tüm durumu her adımda yoğun bir $\mathbf{W}_\textrm{hh}$ matrisiyle çarpan ve $\tanh$ uygulayan yalın bir RNN'den farklı olarak, geçitli bellek her koordinatı kendi öğrenilmiş $f_{t,j} \in (0, 1)$ çarpanıyla eleman bazında çarparak günceller. $f_{t,j} \le 1$ olduğundan doğrudan bellek yolu boyunca gradyanlar patlayamaz ve $f_{t,j}$ değerini $1$ yakınında tutmak kaybolmalarını önler.

<!--en:dba65260-->
Uygulamaya ilişkin iki ayrıntı kalır. Birincisi, $f_t \approx 1$ iken tekrarlanan yazmalar saklanan $c_t$ değerinin büyümesine yol açabilir; bu nedenle LSTM, $\mathbf{c}_t$ hücresini $\mathbf{h}_t$ durumuna okurken bir $\tanh$ uygular. İkincisi, sıfır ek girdili ilkleme altında sigmoid geçitler $\sigma(0) = 1/2$ yakınında (tek adımlık bir yarı ömürle) başlar; dolayısıyla geçitli bir ağ uzun bellekleri temsil edebilir ama varsayılan olarak onlarla başlamaz.

<!--en:0deed749-->
## Uzun Kısa Süreli Bellek

<!--en:bb7e7fd6-->
### Bellek Hücresi

<!--en:ad235184-->
:citet:`Hochreiter.Schmidhuber.1997` tarafından önerilen ve :citet:`Gers.Schmidhuber.Cummins.2000` tarafından sunulan unutma geçidiyle güçlendirilen *uzun kısa süreli bellek* (LSTM), :eqref:`eq_lstm-gated-sum` etrafında yinelemeli bir katman kurar. Genişliği $d$ olan iki vektör tutar: yalnızca eleman bazında geçitleme ve toplamayla evrilen içsel bir *bellek hücresi* $\mathbf{c}_t$ ile sonraki katmanlara ve bir sonraki adımın geçitlerine $\mathbf{c}_t$ hücresinin geçitlenmiş, sıkıştırılmış bir görünümünü sunan dışarıya açık bir *gizli durum* $\mathbf{h}_t$.

<!--en:f0a5121d-->
Üç sigmoid geçit, yani *girdi geçidi* $\mathbf{i}_t$, *unutma geçidi* $\mathbf{f}_t$ ve *çıktı geçidi* $\mathbf{o}_t$, hücreye erişimi denetler:

<!--en:999ac456-->
$\tanh$ aktivasyonlu dördüncü bir izdüşüm, aday *girdi düğümü* $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc} \mathbf{x}_t + \mathbf{W}_\textrm{hc} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{c})$ değerini önerir. Ardından hücre ve gizli durum eleman bazında çarpma ($\odot$) aracılığıyla güncellenir:

<!--en:3702a3c0-->
$\mathbf{c}_t$ hücresini $\mathbf{h}_t$ durumundan ayırmak, bir birimin bilgiyi ihtiyaç duyulana kadar sessizce tutmasını sağlar: örneğin $f_t = 0.95$, $i_t = 0.1$, $\tilde{c}_t = -0.5$ ve $o_t = 0.2$ ile $c_{t-1} = 0.8$ olduğunda hücre $c_t = 0.71$ düzeyinde kalırken dışarıya yalnızca $h_t = 0.2\tanh(0.71) = 0.12$ yansıtır (:numref:`fig_lstm_cell`).

<!--en:625da204-->
![LSTM bellek hücresi. Önceki $\mathbf{h}_{t-1}$ çıktısı ve $\mathbf{x}_t$ girdisi dört katmanı besler: üç sigmoid geçit ve bir $\tanh$ girdi düğümü. $\mathbf{c}_t$ hücresi unutma geçidiyle ölçeklenerek toplamsal biçimde güncellenir ve çıktı geçidi ağın geri kalanının ne göreceğini denetler.](../img/mdl-modernrnn-lstm-cell.svg)

<!--en:4d172920-->
Geçitler sabit kabul edildiğinde hücreden hücreye doğrudan $\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1}$ Jacobi matrisi yalnızca $\textrm{diag}(\mathbf{f}_t)$ olur (:numref:`fig_lstm_cell` içindeki üst hat). Tam türev $\mathbf{h}_{t-1}$ ve geçitler üzerinden geçen dolaylı terimleri de içerir; ancak $\mathbf{f}_t$ değeri $1$ yakınında kaldığı sürece hücre hattı zayıflamayan bir otoyol sağlar.

<!--en:869d223f-->
### Gerçekleştirim

<!--en:4ca59599-->
$\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ ve $\mathbf{o}_t$ büyüklüklerinin tümü $(\mathbf{x}_t, \mathbf{h}_{t-1})$ çiftini okuduğundan, ağırlıklarını $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ ve $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$ boyutlu iki matriste birleştiriyor, girdi başına tek bir matris çarpımı hesaplıyor ve sonucu dört parçaya bölüyoruz.

<!--en:a75d2644-->
`LSTMScratch` sınıfının çerçevenin LSTM katmanıyla bire bir aynı yinelemeyi hesapladığını doğrulamak için kütüphane ağırlıklarını kendi sınıfımıza kopyalıyor ve rastgele bir yığın üzerinde çıktıları karşılaştırıyoruz.

<!--en:3ac15281-->
Kütüphane katmanı kaynaştırılmış `nn.LSTM` sınıfıdır.

<!--en:3797f97c-->
Kütüphane katmanı `nnx.LSTMCell` sınıfıdır.

<!--en:43ceb982-->
Çıktılar float32 yuvarlama hatasına ($\sim 10^{-7}$) kadar uyuşur; bu nedenle buradan itibaren daha hızlı olan kaynaştırılmış kütüphane katmanlarını kullanıyoruz.

<!--en:dbaace24-->
## Geçitli Yinelemeli Birimler

<!--en:a636cbdc-->
Geçitli bir katmanın gerçekten iki durum vektörüne ve üç geçide ihtiyacı var mıdır? :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` tarafından önerilen *geçitli yinelemeli birim* (GRU), birçok dizi görevinde LSTM ile eşleşirken :cite:`Chung.Gulcehre.Cho.ea.2014` hücre ve gizli durumu yalnızca iki geçit (bir *sıfırlama geçidi* $\mathbf{r}_t$ ve bir *güncelleme geçidi* $\mathbf{z}_t$) tarafından denetlenen tek bir $\mathbf{h}_t$ vektöründe birleştirir:

<!--en:dbe59dd3-->
Sıfırlama geçidi, önerilen *aday duruma* $\mathbf{h}_{t-1}$ durumunun ne kadarının gireceğini süzer:

<!--en:2cd76dc6-->
Ardından güncelleme geçidi $\mathbf{z}_t$, eski durum ile aday arasında dışbükey aradeğerleme yapar:

<!--en:db300ba9-->
:eqref:`gru_H` bağıntısı, bağlaşık unutma ve girdi geçitlerine ($f_t = z_t, i_t = 1 - z_t$) sahip :eqref:`eq_lstm-gated-sum` geçitli toplamıdır. Her koordinat $[-1, 1]$ aralığındaki iki değeri dışbükey olarak karıştırdığından, $\mathbf{h}_t$ ek bir çıktı $\tanh$ dönüşümüne gerek kalmadan $[-1, 1]$ içinde sınırlı kalır (:numref:`fig_gru_cell`) ve bir GRU katmanı LSTM'nin $8d^2$ ağırlığına kıyasla $6d^2$ yinelemeli/girdi ağırlığı gerektirir. (Kaynaştırılmış kütüphane GRU katmanları, tüm yinelemeli matris çarpımlarının tek bir çağrıda yığınlanabilmesi için $\mathbf{r}_t$ geçidini $\mathbf{W}_\textrm{hh}$ ile çarptıktan *sonra* uygular; bkz. alıştırmalar.)

<!--en:fc2f9dbe-->
![GRU hücresi. Sıfırlama geçidi $\tilde{\mathbf{h}}_t$ adayı içindeki önceki durumu süzer; güncelleme geçidi ise eski durum ile adayı karıştırır.](../img/mdl-modernrnn-gru-cell.svg)

<!--en:7e09b2af-->
## Geçitli Ağların Eğitimi

<!--en:ed16f781-->
### Gecikmeli Geri Çağırma

<!--en:3854aee8-->
Geçitli denklemler yüzlerce adım süren belleklere *izin verir*, peki gradyan inişi bunları gerçekten bulur mu? Korumayı yapay bir *gecikmeli geri çağırma* görevi üzerinde doğrudan sınıyoruz: bir dizi 8 hedef simgeden (0–7) biriyle başlar, ardından diğer 8 simgeden (8–15) çekilen $T - 1$ rastgele dolgu belirteci gelir ve $T$ adımında modelin başlangıçtaki simgeyi sınıflandırması gerekir (şans doğruluğu $1/8 = 0.125$).

<!--en:670e68f9-->
Değerlendirme modelimiz (`RecallModel`) belirteçleri 32 boyuta gömer, 64 genişliğinde tek bir yinelemeli katman çalıştırır ve son adımda doğrusal bir sınıflandırıcı uygular. Bu bölüm boyunca tüm doğrusal, evrişimli ve yinelemeli ağırlık matrislerini LeCun normal ilklemesiyle ($1 / n_\textrm{in}$ varyans) ve sıfır ek girdilerle ilkliyoruz (:numref:`sec_numerical_stability`).

<!--en:e19f0d4a-->
`init_lecun`, doğrusal, evrişimli ve yinelemeli modüller genelinde LeCun normal ağırlıkları ve sıfır ek girdileri uygular; `Recurrent` ise yalnızca çıktı dizisi tensörünü döndürmek üzere PyTorch yinelemeli modüllerini sarar.

<!--en:bd91aa99-->
Flax doğrusal katmanları ve yinelemeli girdi izdüşümleri zaten varsayılan olarak LeCun normal kullanırken, yinelemeli çekirdekler varsayılan olarak dik matrislere ayarlıdır; orada da LeCun normal kullanmak üzere `recurrent_kernel_init` argümanını geçiriyoruz.

<!--en:e7e1a643-->
Altı yinelemeli yapılandırmayı üç çift halinde karşılaştırıyoruz:

<!--en:c7260d18-->
1. **Yalın RNN'ler:** LeCun normal yinelemeli ağırlıklara sahip bir model ($\sigma = 1/\sqrt{64} = 1/8$) ve $[-1/8, 1/8]$ üzerinde tekdüze ağırlıklara sahip bir kontrol modeli (LeCun normal varyansının $1/3$ kadarı).

<!--en:529aca41-->
2. **Varsayılan LSTM ve GRU:** sıfır geçit ek girdisi; dolayısıyla tüm geçitler $\sigma(0) = 1/2$ yakınında (yarı ömür 1 adım) başlar.

<!--en:517ea473-->
3. **Koruma geçitli LSTM ve GRU (`init_keep_gate`):** LSTM unutma geçidi ek girdisi ve GRU güncelleme geçidi ek girdisi $+5$ değerine ilklenir ($\sigma(5) = 0.993$, yarı ömür $\approx 100$ adım) ve LSTM girdi geçidi ek girdisi $-5$ olarak ayarlanır ($\sigma(-5) = 1 - \sigma(5) = 0.007$). $b_\textrm{i} = -b_\textrm{f}$ eşleştirmesi, çıktıdaki $\tanh$ dönüşümünün hiçbir zaman doyuma ulaşmaması için uzun dolgu dizileri boyunca LSTM hücre büyüklüğünü $\sigma(-5)/(1 - \sigma(5)) = 1$ ile sınırlar ve GRU'nun yerleşik $1 - \mathbf{z}_t$ bağlaşımıyla eşleşir (bkz. :citet:`Jozefowicz.Zaremba.Sutskever.2015` ve :citet:`Tallec.Ollivier.2018` tarafından önerilen *krono ilklemesi*).

<!--en:244c051e-->
Tekdüze kontrol modeli, PyTorch'un varsayılan `nn.RNN` ilklemesiyle eşleşir.

<!--en:4c82f655-->
Basit aritmetiğin varsayılan sıfır ek girdili geçitli ağlar için ne öngördüğüne dikkat edin: her geçit $1/2$ değerinde başladığında, adım $1$ ile adım $T$ arasındaki doğrudan yol her iki yönde de $2^{-(T-1)}$ çarpanıyla zayıflar; bu değer $T = 20$ için yaklaşık $10^{-6}$ (float32 içinde hâlâ çözümlenebilir), ancak $T = 50$ için $10^{-15}$ düzeyindedir. $T$ adımındaki durum, simgenin katkısını yakın adımların $O(1)$ katkılarına ekler; dolayısıyla float32 biçiminin $\sim 10^{-7}$ bağıl hassasiyetinin altındaki her şey okuma katmanı onu görmeden önce yuvarlanarak kaybolur ve simgenin gömmesine geri dönen gradyan da aynı ölçüde küçüktür. Bu nedenle varsayılan LSTM/GRU modellerinin $T = 20$ değerinde başarılı olmasını ve $T = 50$ düzeyine gelindiğinde başarısız olmasını, koruma geçitli türevlerin ise $T = 200$ değerine kadarki tüm gecikmelerde başarılı olmasını bekleriz.

<!--en:3b8b6a72-->
Bu bölümdeki tüm yapay geri çağırma görevlerinde yeniden kullanmak üzere `train_queries`, `query_accuracy` ve `train_delayed_recall` eğitim yardımcılarını kaydediyoruz.

<!--en:2690f6f9-->
Eğitimden önce, $64 \times 64$ boyutlu iki yalın RNN ilklemesinin spektral yarıçapını ve en büyük tekil değerini de denetleyelim:

<!--en:26989872-->
LeCun normal matrisinin spektral yarıçapı $1.02$ değerindedir (durumlar küçükken başat özkiplerin ne kaybolduğu ne de patladığı $\rho \approx 1$ sınır çizgisinin tam üzerinde oturur); buna karşılık varsayılan ölçekli tekdüze matrisin spektral yarıçapı $0.62$ olur (durumları adım başına $\sim 0.6$ oranında küçültür). Şimdi altı modelin tamamını $T \in \{20, 50, 100, 200\}$ gecikmeleri boyunca ikişer rastgele tohumla eğitiyoruz.

<!--en:110da650-->
Sonuçlar analizimizi GRU için ve $T \ge 50$ olan her gecikme için doğrularken LSTM için düzeltir:

<!--en:b5692cd5-->
- **Varsayılan ve koruma geçitli LSTM ile GRU:** Sıfır geçit ek girdileriyle GRU $T = 20$ gecikmesinde başarılı olur ve her iki hücre de $T \ge 50$ değerlerinde şans düzeyine ($0.12$) çöker. Ancak varsayılan LSTM, aritmetiğin başarı öngördüğü $T = 20$ gecikmesinde bile şimdiden güvenilmezdir. Söz konusu tahmin yalnızca unutma geçitlerini hesaba katmıştı. Nedeni tek başına yalıtmadık; ancak olası neden, LSTM'de simgenin hücreye yarı açık bir girdi geçidinden girmesi ve hücreden yarı açık bir çıktı geçidi ile bir $\tanh$ üzerinden çıkması zorunluluğunun $T = 20$ gecikmesini eğitimin kurtarabileceği sınırın kenarına itmesidir. `init_keep_gate` ile her iki mimari de $T = 200$ değerine kadarki her gecikmede ve her çalıştırmada $1.00$ doğruluğa ulaşır.

<!--en:eb3c656b-->
- **Sınırda ve daraltıcı yalın RNN:** LeCun normal RNN spektral yarıçapı $\rho \approx 1$ ile başladığından, bazı tohumlar simgeyi şaşırtıcı derecede uzağa ($T = 100$ değerine kadar bile) taşır ama tohumlar arasında güvenilmezdir; buna karşılık $\rho \approx 0.62$ olan varsayılan ölçekli RNN $T = 50$ değerine kadar düzensiz sonuç verir ve $T = 100$ değerinden itibaren her tohumda başarısız olur. İyi ilklenmiş ek girdilere sahip geçitler, rastlantısal spektral korumayı birim bazında güvenilir bellek denetimine dönüştürür.

<!--en:7c259aa7-->
### Metin Üzerinde Geçitli Ağlar

<!--en:2975b648-->
:numref:`subsec_gpt-rnn-baseline` içinde tek bir geniş yalın RNN, bağlamın ilk birkaç baytından sonra çok bloklu bir GPT modelinin gerisine düşmüş ve arayı bir daha kapatamamıştı. Yinelemeyi artık derinliği ve konum bazında MLP'lerle karıştırmadan dizi karıştırıcılarını eşit koşullarda karşılaştırmak için, bu bölümdeki her karıştırıcıyı :numref:`sec_transformer-block` ile eşleşen aynı ön normalleştirmeli artık omurgasının (`SeqLM`) içine yerleştiriyoruz: belirteç gömme, her biri `H = H + mixer(norm(H))` ve ardından iki katmanlı GELU MLP `H = H + mlp(H)` uygulayan bir blok dizisi ve son olarak katman normalleştirmesi ile doğrusal çıktı başlığı (:numref:`fig_seqlm_backbone`).

<!--en:5d939266-->
![Ortak `SeqLM` omurgası. Bir blok önce bir karıştırıcının, ardından bir MLP'nin çıktısını her birinin kendi katman normalleştirmesinden sonra artık akışına ekler. Bu bölümün bir modelinden diğerine yalnızca karıştırıcı değişir; dil modelleri $L = 4$ bloğu üst üste dizer.](../img/mdl-modernrnn-seqlm-backbone.svg)

<!--en:5155b5ae-->
`SeqLM` içindeki dikkat temel çizgimiz, RoPE (:numref:`sec_gpt`, :numref:`sec_positional-information`), LeCun normal ilklemesi ve $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ üzerinde isteğe bağlı derinlik bazlı bir nedensel evrişimle (daha sonra :numref:`sec_hybrids` içinde kullanılır) nedensel çok başlı dikkati saran `AttentionMixer` sınıfıdır.

<!--en:5b9d52b2-->
Bölüm boyunca kullanılan üç değerlendirme yardımcısını da kaydediyoruz. İlk olarak `loss_by_position`, bağlam penceresinin her konumunda nat cinsinden ortalama doğrulama çapraz entropisini hesaplar:

<!--en:cf6ffb78-->
Ardından `train_text`, bir modeli 1000 AdamW adımı boyunca eğitir ($2 \times 10^{-3}$ değerine 100 adımlık ısınma ve sonrasında kosinüs sönümlemesi); `text_table` ise parametre sayısını, genel ve konum bandı (`0-15`, `16-63`, `64-127`) bazında doğrulama kayıplarını ve adım başına milisaniyeyi raporlamak için yapılandırma başına iki rastgele tohum çalıştırır:

<!--en:8d04044e-->
Şimdi yinelemeli ve dikkat tabanlı karıştırıcılarımızı bayt düzeyinde WikiText-103 (`d2l.WikiText103`, 128 baytlık pencereler, yığın boyutu 64) üzerinde karşılaştırıyoruz:

<!--en:60d57e3b-->
Her `text_model`, $d = 256$ genişliğinde 4 artık bloğunu üst üste dizerek yalın bir `RNN`, bir `LSTM`, bir `GRU` ve 8 başlı nedensel `attention` modellerinin yanı sıra GRU dizisiyle eşleşecek biçimde $d = 302$ genişliğine çıkarılmış ($3.81\textrm{M}$ parametre) parametre sayısı eşleştirilmiş yalın bir RNN modelini karşılaştırır:

<!--en:c908f717-->
`text_table` fonksiyonunu çağırmak her kolu iki kez eğitir ve yan yana karşılaştırmayı yazdırır:

<!--en:a8188d4f-->
Tablodan üç bulgu öne çıkar:

<!--en:42e577bd-->
1. **Artık dizisi + geçitleme:** Yalnızca 4 dar $\tanh$ RNN katmanını ön normalleştirmeli bir artık + MLP omurgasının içine yerleştirmek $\sim 1.35$ nat/bayt düzeyine ulaşarak :numref:`sec_gpt` içindeki 6 bloklu SwiGLU GPT ile şimdiden eşleşir. Yalın RNN karıştırıcısını bir LSTM veya GRU ile değiştirmek doğrulama kaybını $0.05$ nat/bayt daha düşürür ($\sim 1.30$ düzeyine); oysa yalın RNN'yi GRU'nun parametre sayısına uyacak biçimde genişletmek (`RNN, d=302`) bu farkın üçte birinden azını kapatır (yaklaşık $1.33$).

<!--en:888f5c11-->
2. **Kısa bağlam kullanımı:** Bu 1000 adımlık ve 128 baytlık rejimde tüm modellerde kayıp `0-15` bandından `16-63` bandına keskin biçimde düşer ve 16. baytın ötesinde $0.005$ değerinden daha az değişir. Burada geçitler üstünlüklerini 100 adımlık bellekler taşımaktan ziyade kısa menzilli bayt bağlamını daha etkili yöneterek kazanır; dikkat dizisi (yaklaşık $1.38$) bu küçük eğitim bütçesinde daha ilk 16 baytta yinelemeli karıştırıcıların gerisinde kalır.

<!--en:c62c5daf-->
3. **Adım maliyeti:** Kaynaştırılmış kütüphane döngülerine karşın LSTM ve GRU, eğitim adımı başına yalın RNN'den $1.4\times$–$3\times$ daha uzun sürer. Bunun nedeni her adımın içindeki iştir: yalın RNN bir çarpım hesaplarken bunlar üç veya dört geçit çarpımı hesaplar. Neden ardışık değerlendirme değildir; çünkü yalın RNN de önceki adımın $\mathbf{h}_{t-1}$ gizli durumunu aynı şekilde bekler. 128 adımda bu bağımlılık henüz baskın maliyet olmadığından bu tablo onu gösteremez. :numref:`subsec_linear-recurrence-cost` içindeki uzunluk taraması bunu yalıtır: orada GRU'nun adım süresi 512 ile 16 384 belirteç arasında on beş kattan fazla büyür.

<!--en:30ac03ff-->
## Özet

<!--en:293efa7e-->
Yalın bir yinelemeli ağda sinyaller ve gradyanlar tek bir paylaşılan $\mathbf{W}_\textrm{hh}$ matrisi tarafından yönetilen adım Jacobi matrislerinin çarpımından geçer ve uzun ufuklar boyunca ancak bu matrisin spektral yarıçapı $1$ yakınında oturduğunda varlığını sürdürür. Geçitli yinelemeli ağlar, öğrenilmiş sigmoid geçitler tarafından denetlenen eleman bazında toplamsal bir $c_t = f_t c_{t-1} + i_t \tilde{c}_t$ bellek yolu sunar. LSTM, içsel bir $\mathbf{c}_t$ bellek hücresini (girdi, unutma ve çıktı geçitleriyle korunan) dışarıya açık $\mathbf{h}_t$ durumundan ayırırken, GRU unutma ve girdi geçitlerini ($1 - \mathbf{z}_t$) birbirine bağlar ve tek bir durum vektörü üzerinde bir $\mathbf{r}_t$ sıfırlama geçidi aracılığıyla yinelemeli durumu süzer. Yapay gecikmeli geri çağırmada unutma/güncelleme geçitlerini $1$ yakınında ilklemek (`init_keep_gate`) belirleyicidir ve $T \ge 50$ gecikmelerindeki şans doğruluğunu $T = 200$ gecikmesinde $100\%$ geri çağırmaya dönüştürür. Bir artık omurgası (`SeqLM`) içindeki bayt düzeyinde WikiText-103 üzerinde LSTM ve GRU karıştırıcıları hem eşit genişlikteki hem de parametre sayısı eşleştirilmiş yalın RNN'leri $0.03$–$0.05$ nat/bayt farkla geride bırakır; ancak geçitlerin içindeki $\mathbf{h}_{t-1}$ bağımlılığı eğitim sırasında yine $T$ ardışık adımı zorunlu kılar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:ba88212b-->
1. **Bir değeri tutma.** $s$ adımındaki karakterin çok daha sonraki bir $t$ adımındaki tahmini belirlediğini ve bir LSTM biriminin onu $s$ adımından $t$ adımına taşıyacağını varsayın.
    1. :eqref:`lstm_gates` içindeki bu birimin her geçidinin $s$ adımında, kesin olarak $s$ ile $t$ arasındaki adımlarda ve $t$ adımında hangi değeri alması gerektiğini belirtin. Ardından :eqref:`gru_H` içindeki bir GRU biriminin güncelleme geçidi için aynısını yapın.
    1. Bir sigmoid geçit hiçbir zaman 1 değerine ulaşmaz. Unutma geçidinin ön aktivasyonunun sabit bir $b$ değerinde kaldığını, böylece değerinin her adımda $\sigma(b)$ olduğunu varsayın. Saklanan değerin ne kadarı doğrudan yol boyunca $k$ adım varlığını sürdürür? Değerin %90 kadarının 1000 adım boyunca korunması için $b$ ne kadar büyük olmalıdır?
    1. Ağırlıklar sıfırken $\log(T - 1)$ değerindeki bir unutma geçidi ek girdisinin $1 - 1/T$ başlangıç unutma geçidi verdiğini, böylece büyük $T$ için saklanan bir değerin $T$ adım boyunca yaklaşık $e$ çarpanıyla sönümlendiğini gösterin. :citet:`Tallec.Ollivier.2018` tarafından önerilen *krono ilklemesi*, her birimin unutma geçidi ek girdisini $u$ değişkeni $[1, T_\textrm{max} - 1]$ üzerinde tekdüze olmak üzere $\log u$ olarak çeker ve $\mathbf{b}_\textrm{i} =
       -\mathbf{b}_\textrm{f}$ ayarlar. Sıfır ağırlıklarla bunun $\mathbf{f}_t + \mathbf{i}_t = 1$ yaptığını gösterin ve ortaya çıkan hücre güncellemesini :eqref:`gru_H` ile karşılaştırın.

<!--en:36eb5965-->
1. **Çıktı sıkıştırması.** $\tilde{\mathbf{c}}_t$ girdi düğümü zaten bir $\tanh$ ile sıkıştırıldığı halde :eqref:`lstm_update`, çıktı geçidinden önce $\mathbf{c}_t$ üzerine yeniden $\tanh$ uygular.
    1. $\mathbf{c}_0 = \mathbf{0}$ başlangıcından yola çıkarak $\mathbf{c}_t$ hücresinin her elemanının büyüklükçe $t$ değerinden küçük olduğunu gösterin. Ayrıca her unutma geçidi değeri en fazla $f_\textrm{max} < 1$ ve her girdi geçidi değeri en fazla $i_\textrm{max}$ ise, $t$ ne olursa olsun her elemanın büyüklükçe $i_\textrm{max} / (1 - f_\textrm{max})$ altında kaldığını gösterin.
    1. Çıktının bunun yerine $\mathbf{h}_t = \mathbf{o}_t \odot
       \mathbf{c}_t$ olduğunu varsayın. Çok sayıda birikim adımından sonra bir sonraki adımda geçit ön aktivasyonlarına ne olur ve bu durum geçitler üzerinden akan gradyanları nasıl etkiler?

<!--en:cca46e2b-->
1. **Önce mi sonra mı sıfırlama?** Derin öğrenme çerçevelerinin kaynaştırılmış GRU katmanları sıfırlama geçidini yinelemeli matris çarpımından sonra uygular. Ek girdi terimlerinin yerleşimi bir yana bırakılırsa, :eqref:`gru_tilde_H` yerine
   $$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_\textrm{xh} \mathbf{x}_t + \mathbf{r}_t \odot (\mathbf{W}_\textrm{hh} \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h})$$
   adayını hesaplarlar.
    1. İki adayın her $\mathbf{r}_t$ ve $\mathbf{h}_{t-1}$ için ancak ve ancak $\mathbf{W}_\textrm{hh}$ köşegen olduğunda uyuştuğunu gösterin. Genel bir $\mathbf{W}_\textrm{hh}$ için hangi sıfırlama geçidi değerleri yine de uyuşmalarını sağlar?
    1. Tüm adımların $\mathbf{W}_{\textrm{x}\cdot} \mathbf{x}_t$ girdi çarpımları yineleme başlamadan önce tek bir büyük çarpım olarak hesaplanabilir. Adayın her iki biçimi altında, her adım önceki durumu içeren kaç matris çarpımını arka arkaya yapmak zorundadır? Kaynaştırılmış GRU çekirdekleri neden yukarıdaki biçimi kullanır?

<!--en:fc179a87-->
4. [code] **Sıfırdan GRU.** `LSTMScratch` sınıfını düzenleyerek bir `GRUScratch` sınıfı yazın: :eqref:`gru_gates` ve :eqref:`gru_tilde_H` bağıntılarını izleyen üç başlık, :eqref:`gru_H` güncellemesi ve yalnızca $\mathbf{h}_t$ vektöründen oluşan bir durum.
    1. LSTM için yaptığımız gibi kütüphane GRU katmanının ağırlıklarını kendi katmanınıza kopyalayın ve çıktıları karşılaştırın. Çıktılar uyuşmayacaktır. Uyuşmaları için önceki alıştırmayı kullanarak katmanınızın tek bir satırını değiştirin. (Ayrıca adayın yinelemeli ek girdisi olan `bias_hh_l0` vektörünün son üçte birlik kısmını sıfırlama geçidinin içinde ayrı bir vektör olarak tutun ya da kopyalamadan önce sıfırlayın.)
    1. $\mathbf{r}_t = \mathbf{1}$ sabitleyerek sıfırlama geçidini kaldırın ve ikinci bir katmanda $\mathbf{z}_t =
       \mathbf{0}$ sabitleyerek güncelleme geçidini kaldırın. Eğitimden önce :eqref:`gru_H` bağıntısından hangi kaldırmanın gecikmeli geri çağırmaya daha çok zarar vereceğini öngörün. Ardından :numref:`subsec_delayed-recall` deneyini çalıştırın ve öngörünüzü denetleyin.

<!--en:e6ee5b3c-->
4. [code] **Sıfırdan GRU.** `LSTMScratch` sınıfını düzenleyerek bir `GRUScratch` sınıfı yazın: :eqref:`gru_gates` ve :eqref:`gru_tilde_H` bağıntılarını izleyen üç başlık, :eqref:`gru_H` güncellemesi ve yalnızca $\mathbf{h}_t$ vektöründen oluşan bir durum.
    1. LSTM için yaptığımız gibi kütüphane GRU katmanının ağırlıklarını kendi katmanınıza kopyalayın ve çıktıları karşılaştırın. Çıktılar uyuşmayacaktır. Uyuşmaları için önceki alıştırmayı kullanarak katmanınızın tek bir satırını değiştirin.
    1. $\mathbf{r}_t = \mathbf{1}$ sabitleyerek sıfırlama geçidini kaldırın ve ikinci bir katmanda $\mathbf{z}_t =
       \mathbf{0}$ sabitleyerek güncelleme geçidini kaldırın. Eğitimden önce :eqref:`gru_H` bağıntısından hangi kaldırmanın gecikmeli geri çağırmaya daha çok zarar vereceğini öngörün. Ardından :numref:`subsec_delayed-recall` deneyini çalıştırın ve öngörünüzü denetleyin.

<!--en:f4fc336c-->
5. [code] **Hücrenin diğer yolları.** ● Tek girdili ve tek gizli birimli bir LSTM düşünün; böylece :eqref:`lstm_gates` ve :eqref:`lstm_update` içindeki her büyüklük bir skaler olur; unutma geçidinin, girdi geçidinin ve girdi düğümünün yinelemeli ağırlıklarını sırasıyla $w_\textrm{hf}$, $w_\textrm{hi}$ ve $w_\textrm{hc}$ ile yazın.
    1. $o_{t-1}$ çıktı geçidi $h_{t-2}$ değerine bağlıdır ama $c_{t-1}$ değerine bağlı değildir. $h_{t-1} = o_{t-1} \tanh(c_{t-1})$ bağıntısını kullanarak $\textrm{d}c_t / \textrm{d}c_{t-1}$ tam türevini türetin. Bunu doğrudan yol değeri olan $f_t$ artı bir düzeltme olarak yazın ve düzeltmeyi $t$ adımından gelen bir terim ile $\textrm{d}h_{t-1} / \textrm{d}c_{t-1}$ türevinin çarpımına ayırın.
    1. Geçitlerin, $\tilde{c}_t$ adayının ve $c_{t-1}$ hücresinin hangi değerleri için bu düzeltme sıfır olur? Hücre bir değeri saklarken ağ bu koşullardan hangilerini geçitleri aracılığıyla ayarlayabilir?
    1. Bir LSTM modelini başarılı olduğu bir gecikmede gecikmeli geri çağırma üzerinde eğitin. Bir test dizisi için otomatik türev alma yoluyla her $k$ için kaybın $\mathbf{c}_{T-k}$ hücresine göre gradyanının normunu hesaplayın ve bunu, $\mathbf{c}_T$ noktasındaki gradyanı son $k$ adım üzerindeki unutma geçidi değerlerinin çarpımıyla eleman bazında çarpan yalnızca doğrudan yolun taşıdığı gradyanla karşılaştırın. İki eğri nerede ayrılır ve hangisi daha büyüktür?

<!--en:7e0201f4-->
1. [code] **Çift yönlü sızıntı.** ● Yinelemeli bir katman diziyi geriye doğru da okuyabilir. *Çift yönlü* bir ağ :cite:`Schuster.Paliwal.1997`, son adımdan ilk adıma doğru ikinci bir katman çalıştırır ve ikisinin çıktılarını uç uca ekler; böylece her konumun gösterimi tüm diziye bağlı olur. Bu yapı, bir tümcenin sözcüklerini etiketlemek veya çeviri için bir tümceyi kodlamak gibi tüm girdinin verildiği her durumda yararlıdır. Bir dil modeli ise başka bir konudur.
    1. Ters çevrilmiş dizi üzerinde ikinci bir LSTM çalıştırıp çıktılarını yeniden ters çevirerek, bunları ileri yönlü bir LSTM'nin çıktılarıyla uç uca ekleyerek ve sonucu $d$ genişliğine geri izdüşürerek çift yönlü bir karıştırıcı kurun. :numref:`subsec_deep-rnn` içindeki LSTM'lerin yerine bu karıştırıcıları koyarak `SeqLM` modelini `train_text` ile eğitin ve doğrulama kaybını ileri yönlü modelinkiyle karşılaştırın. Elde edilen sayıyı açıklayın: geri yönlü katman $t$ konumunda hangi girdiyi okur? Üretim zamanında sonraki baytlar henüz yokken model ne yapabilir?
    1. $x_t$ baytının sızıntısız çift yönlü bir tahmin edicisi, $t-1$ adımından sonraki ileri durumu $t+1$ adımından sonraki geri durumla birleştirir; yani pencerenin diğer tüm baytları verildiğinde $x_t$ olasılığını modeller. İki ikili belirteçten oluşan bir diziyle, bu koşullu olasılıkların $t$ üzerindeki çarpımının tüm diziler üzerinden toplamının bire eşit olmak zorunda olmadığını gösterin. Bu durum, söz konusu çarpımı tüm dizileri puanlamak veya bir şaşkınlık değeri raporlamak için kullanmak açısından ne anlama gelir?

<!--en:922f4127-->
[Tartışmalar](https://d2l.discourse.group/t/1057)

<!--en:9ae4b930-->
[Tartışmalar](https://d2l.discourse.group/t/18016)

<!--en:ebf0985c-->
Geçitli yinelemeli ağlar: LSTM ve GRU<br>**kaybolan gradyanlar · sigmoid sönümleme geçitleri · bellek hücreleri · geçit ek girdisi ilklemesi · artık dizi karıştırıcıları**

<!--en:108647b1-->
::: {.slide title="Yalın RNN Modelleri Uzun Menzilli Dilbilgisel Bağlamı Neden Kaybeder?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:7103ba49-->
- **Tam durum üzerine yazma:** Her adım $\mathbf{h}_{t-1}$ durumunu $\mathbf{W}_\textrm{hh}$ ile çarpar ve $\tanh$ içinden geçirerek sıkıştırır.

<!--en:3bb174bc-->
- **Geometrik sinyal sönümlemesi:** $w = 0.9$ değerinde küçük değişimler $30$ adım boyunca $0.9^{30} \approx 4\%$ ve $100$ adım boyunca $0.9^{100} \approx 0.003\%$ düzeyine küçülür.

<!--en:8520e448-->
::: {.slide title="Jacobi Çarpımları ve Spektral Yarıçap Sınır Çizgisi"}

<!--en:3f6eb9b2-->
[Kaybolan ve Patlayan Gradyanlar]{.kicker}

<!--en:a4717ead-->
- **Daraltıcı ve genişletici rejimler:** $|1 - h_s^2| \le 1$ olduğundan kuvvetler $\rho^k$ ($\rho = \max_i |\lambda_i(\mathbf{W}_\textrm{hh})|$) olarak ölçeklenir; $\rho < 1$ iken kaybolur ve $\rho > 1$ iken patlar.

<!--en:0a9d68d6-->
- **Başarısızlığın bakışımsızlığı:** Kırpma patlamaları sınırlar, ancak alttan taşarak sıfırlanan uzun gecikmeli gradyanları geri getiremez.

<!--en:0cfd9f2e-->
::: {.slide title="Sınırsız Akan Toplamlardan Öğrenilmiş Sönümleme Geçitlerine"}

<!--en:1eb1f3ff-->
[Geçitleme İlkesi]{.kicker}

<!--en:49379e14-->
- **Eleman bazında gradyan otoyolu:** Doğrudan bellek hattı boyunca $\mathbf{W}_\textrm{hh}$ matris çarpımı olmaksızın $\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s \le 1$ geçerlidir.

<!--en:9ff7eb72-->
- **Ayarlanabilir ufuk:** $f_t \approx 0.99$–$0.999$ tutmak bellek yarı ömrünü $1$ adımdan $69$–$693$ adıma uzatır.

<!--en:62e78e80-->
::: {.slide title="Uzun Kısa Süreli Bellek (LSTM) Mimarisi"}

<!--en:3c66796d-->
[LSTM Mekaniği]{.kicker}

<!--en:fdb4f04c-->
LSTM (Hochreiter ve Schmidhuber, 1997; Gers vd., 2000), içsel bir **bellek hücresi** $\mathbf{c}_t \in \mathbb{R}^d$ ve dışarıya açık bir **gizli durum** $\mathbf{h}_t \in \mathbb{R}^d$ tutar:

<!--en:4af7bd2e-->
- **$(0, 1)^d$ içinde üç sigmoid geçit:** Girdi geçidi $\mathbf{i}_t$, unutma geçidi $\mathbf{f}_t$ ve çıktı geçidi $\mathbf{o}_t$ ayrı ayrı $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$ uygular.

<!--en:a58daf49-->
- **Aday girdi düğümü:** $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc}\mathbf{x}_t + \mathbf{W}_\textrm{hc}\mathbf{h}_{t-1} + \mathbf{b}_\textrm{c}) \in (-1, 1)^d$.

<!--en:05d8fa3b-->
- **Toplamsal hücre güncellemesi ve geçitli okuma:**
  $$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$
  ve dışarıya açık durum $\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$.

<!--en:7633d7f4-->
::: {.slide title="İçsel Depolamayı Dışarıya Açık Çıktıdan Ayırma"}

<!--en:e37170a7-->
[Sessiz Koruma ve Gradyan Otoyolu]{.kicker}

<!--en:fded6141-->
- **İhtiyaç duyulana kadar sessiz depolama:** $f_t = 0.95, i_t = 0.1$ tutmak $c_t = 0.71$ değerini korurken, kapalı bir çıktı geçidi ($o_t = 0.2$) sonraki katmanları korur ($h_t = 0.12$).

<!--en:50056636-->
- **Hücre büyüklüğünü sınırlama:** Okuma anında $\tanh(\mathbf{c}_t)$ ile sıkıştırmak, tekrarlanan yazmalar $|c_t| > 1$ değerine itse bile $\mathbf{h}_t \in (-1, 1)^d$ aralığını korur.

<!--en:fb0eeaa3-->
- **Doğrudan hücre Jacobi matrisi:** Üst hücre hattı boyunca $\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1} = \textrm{diag}(\mathbf{f}_t)$ olur.

<!--en:ed1edc1f-->
::: {.slide title="Kaynaştırılmış 4 Geçitli Matris İzdüşümü ve Doğrulama" only="pytorch"}

<!--en:61aefc63-->
[LSTM Gerçekleştirimi]{.kicker}

<!--en:f933c041-->
$\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ ve $\mathbf{o}_t$ büyüklüklerinin tümü $(\mathbf{x}_t, \mathbf{h}_{t-1})$ çiftini okuduğundan, ağırlıklarını $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ ve $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$ içinde birleştirmek adım başına tek bir yığınlanmış matris çarpımıyla dört ön aktivasyonun tamamını hesaplar:

<!--en:adcf8cc0-->
Sıfırdan yazdığımız döngü kaynaştırılmış `nn.LSTM` ile `float32` yuvarlama hatasına ($\sim 10^{-7}$) kadar örtüşür; bu nedenle eğitim için kaynaştırılmış kütüphane çekirdeklerini kullanıyoruz.

<!--en:2ef06a9a-->
::: {.slide title="Kaynaştırılmış 4 Geçitli Matris İzdüşümü ve Doğrulama" only="jax"}

<!--en:61aefc63-2-->
[LSTM Gerçekleştirimi]{.kicker}

<!--en:f933c041-2-->
$\mathbf{i}_t$, $\mathbf{f}_t$, $\tilde{\mathbf{c}}_t$ ve $\mathbf{o}_t$ büyüklüklerinin tümü $(\mathbf{x}_t, \mathbf{h}_{t-1})$ çiftini okuduğundan, ağırlıklarını $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ ve $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$ içinde birleştirmek adım başına tek bir yığınlanmış matris çarpımıyla dört ön aktivasyonun tamamını hesaplar:

<!--en:0b6a34a6-->
Sıfırdan yazdığımız döngü `nnx.LSTMCell` ile `float32` yuvarlama hatasına ($\sim 10^{-7}$) kadar örtüşür; bu nedenle eğitim için kaynaştırılmış kütüphane çekirdeklerini kullanıyoruz.

<!--en:7a6217cd-->
::: {.slide title="Geçitli Yinelemeli Birimler (GRU): Bağlaşık Sıfırlama ve Güncelleme"}

<!--en:72ee2d92-->
[GRU Mimarisi]{.kicker}

<!--en:9987a487-->
GRU (Cho vd., 2014), hücre ile gizli durumu iki geçit tarafından yönetilen tek bir $\mathbf{h}_t \in \mathbb{R}^d$ vektöründe birleştirir:

<!--en:9a4bdf79-->
- **Sıfırlama geçidi $\mathbf{r}_t$ ve güncelleme geçidi $\mathbf{z}_t$:** Her ikisi de $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$ ile hesaplanır.

<!--en:981a5fec-->
- **Sıfırlama süzgeçli aday:** $\mathbf{r}_t$, geçmiş durumun ne kadarının doğrusal olmayan öneriye gireceğini geçitler:
  $$\tilde{\mathbf{h}}_t = \tanh\big(\mathbf{W}_\textrm{xh}\mathbf{x}_t + \mathbf{W}_\textrm{hh}(\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h}\big)$$

<!--en:0c562117-->
- **Dışbükey aradeğerleme ($i_t = 1 - f_t$):**
  $$\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$$

<!--en:dbe0dff9-->
::: {.slide title="LSTM ve GRU: Yapısal ve Sistemsel Ödünleşimler"}

<!--en:61810873-->
[Mimari Karşılaştırma]{.kicker}

<!--en:1c126ac6-->
- **Durum ve geçit sayısı:** LSTM 3 bağımsız geçitle denetlenen iki $(\mathbf{c}_t, \mathbf{h}_t)$ vektörü taşır ($8d^2$ parametre); GRU ise 2 geçitli tek bir $\mathbf{h}_t$ vektörü taşır ($6d^2$ parametre, $25\%$ daha küçük).

<!--en:ebb04294-->
- **Sınırlama mekanizması:** LSTM $\mathbf{h}_t$ durumunu okuma adımındaki $\tanh(\mathbf{c}_t)$ ile sınırlarken, GRU'nun $\mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$ dışbükey karışımı $\mathbf{h}_t \in [-1, 1]^d$ aralığını kendiliğinden korur.

<!--en:cb528d8a-->
::: {.slide title="Yapay Zorlama Testi: Gecikmeli Geri Çağırma Kıyaslaması"}

<!--en:5e7332f1-->
[Deneysel Kurulum]{.kicker}

<!--en:2f678452-->
Geçitli denklemler uzun bellekleri *temsil eder*, peki gradyan inişi bunları gerçekten keşfeder mi? Korumayı yapay **gecikmeli geri çağırma** üzerinde sınıyoruz:

<!--en:56caead4-->
- **Görev yapısı:** Adım $1$, $\{0, \ldots, 7\}$ içinden çekilen bir hedef simge sunar; ardından $\{8, \ldots, 15\}$ içinden çekilen $T - 1$ rastgele dolgu belirteci gelir. $T$ adımında ağın başlangıçtaki simgeyi sınıflandırması gerekir (şans doğruluğu $= 1/8 = 0.125$).

<!--en:44e65bed-->
- **Mimari (`RecallModel`):** Belirteç gömme ($d_\textrm{in} = 32$) $\to$ tek yinelemeli katman ($d = 64$, LeCun normal ağırlıklar) $\to$ $T$ adımında doğrusal sınıflandırıcı; $1{,}500$ Adam adımı boyunca eğitilir ($\text{lr} = 3 \times 10^{-3}$, yığın boyutu $128$).

<!--en:e28e7fc3-->
::: {.slide title="Tuzak: Sıfır Ek Girdili Geçitler 1 Adımlık Bellekle Başlar"}

<!--en:4f4ec00e-->
[İlkleme Tehlikesi]{.kicker}

<!--en:60de47a1-->
- **Tek adımlık başlangıç yarı ömrü:** $\mathbf{b}_\textrm{f} = \mathbf{0}$ olduğunda geçitler $\sigma(0) = 1/2$ değerinde başlar ve adım $T$ ile adım $1$ arasındaki doğrudan gradyanı $2^{-(T-1)}$ oranında zayıflatır.

<!--en:44b8bb72-->
- **$T \ge 50$ değerinde alt taşma duvarı:** $T=20$ için $2^{-19} \approx 1.9 \times 10^{-6}$ değeri `float32` içinde varlığını sürdürürken, $T=50$ için $2^{-49} \approx 1.8 \times 10^{-15}$ değeri durum tarafından yakın adımların $O(1)$ katkılarına eklendiğinde yuvarlanarak kaybolur.

<!--en:7b1b562c-->
::: {.slide title="Koruma Geçidi İlklemesi ve Hücre Büyüklüğünü Sınırlama"}

<!--en:e33612ff-->
[Krono ve Koruma Geçidi Ek Girdisi]{.kicker}

<!--en:7c18aee3-->
- **100 adımlık başlangıç ufku:** $b_\textrm{f} = +5$ seçimi geçitleri $\sigma(5) \approx 0.9933$ ($\tau_{1/2} \approx 103$ adım) değerinde başlatarak $50$ adım boyunca gradyanın $0.9933^{50} \approx 71\%$ kadarını korur.

<!--en:d27dfe23-->
- **Eşleştirilmiş girdi ek girdisi ($b_\textrm{i} = -5$):** $b_\textrm{i} = 0$ bırakmak LSTM hücrelerinin $|c_t| \le 0.5 / 0.0067 \approx 75$ değerine büyümesine yol açar; $b_\textrm{i} = -b_\textrm{f} = -5$ ayarlamak ise $|c_t| \le 1$ kalması için $i_t = 1 - f_t$ bağlaşımını kurar.

<!--en:a4fea71a-->
::: {.slide title="Yalın RNN İlklemesi: Sınırda ve Daraltıcı Rejimler"}

<!--en:fa72b027-->
[Spektral Yarıçap Analizi]{.kicker}

<!--en:ea14933f-->
Eğitimden önce, $64 \times 64$ boyutlu yalın bir RNN yinelemeli $\mathbf{W}_\textrm{hh}$ matrisinin iki ilklemesini de karşılaştırıyoruz:

<!--en:2432fe21-->
- **LeCun normal ($\mathcal{N}(0, 1/64)$):** Rastgele matris kuramının dairesel yasasına göre, en büyük tekil değer $\approx 2.0$ olsa bile özdeğerler birim diski doldurur ($\rho \approx 1.02$). Başat özkipler boyunca küçük durumlar ne kaybolur ne de patlar.

<!--en:445b54d6-->
- **Varsayılan tekdüze ($\mathcal{U}[-1/8, 1/8]$):** LeCun normal varyansının $1/3$ kadarına sahiptir; bu da $\rho \approx 0.62$ spektral yarıçapı verir ve her sinyali $\sim 0.6^k$ oranında daraltır.

<!--en:2ea6e4f5-->
::: {.slide title="20 ile 200 Zaman Adımı Arasında Gecikmeli Geri Çağırma Sonuçları"}

<!--en:dfdf448d-->
[Deneysel Sonuçlar]{.kicker}

<!--en:f3e35938-->
$T \in \{20, 50, 100, 200\}$ gecikmelerinde iki rastgele tohum boyunca doğruluk (şans düzeyi $= 0.125$):

<!--en:7646dc3b-->
Unutma/güncelleme ek girdilerini $+5$ değerine ilklemek (`keep gate`), $T \ge 50$ gecikmelerindeki tam başarısızlığı ($0.12$) $T = 200$ değerine kadarki her tohum ve gecikmede $1.00$ doğruluğa dönüştürür.

<!--en:b248e9d2-->
::: {.slide title="Geçit İlklemesi Uzun Menzilli Geri Çağırmayı Neden Belirler?"}

<!--en:c77cc3d1-->
[Geri Çağırma Taramasını Yorumlama]{.kicker}

<!--en:6fada77c-->
Gecikmeli geri çağırma tablosundaki üç model çiftini karşılaştırmak mimariyi ilklemeden yalıtır:

<!--en:f02ff73c-->
- **Sıfır ek girdili LSTM ve GRU:** GRU $T = 20$ görevini çözer ($1.00$), LSTM ise orada güvenilmezdir ($0.2$–$1.00$); `float32` içinde $2^{-49}$ büyüklüğündeki bir katkı yuvarlanarak kaybolduğu için her ikisi de $T \in \{50, 100, 200\}$ değerlerinde şans düzeyine ($0.12$–$0.14$) çöker.

<!--en:8b469768-->
- **Koruma geçitli LSTM ve GRU:** Mimari ve parametre sayısı bire bir aynı olduğu halde $\sigma(5) = 0.993$ değerinde başlamak $T = 20$ ile $T = 200$ arasındaki **her çalıştırmada $1.00$ doğruluk** verir.

<!--en:29f7f6f1-->
- **Sınırda ve daraltıcı yalın RNN:** $\rho \approx 1.02$ olan LeCun RNN simgeyi zaman zaman $T = 100$ değerine taşır (tohumlar arasında büyük varyansla), buna karşılık $\rho \approx 0.62$ olan tekdüze RNN $T = 50$ değerine kadar düzensizdir ve $T = 100$ değerinden itibaren başarısız olur.

<!--en:143507d0-->
Geçitler, başlangıç ek girdileri gradyan ufkunu açık tuttuğu sürece kırılgan tam matris özdeğer ayarını **birim bazında öğrenilmiş sönümlemeyle** değiştirir.

<!--en:671fc43b-->
::: {.slide title="Ortak Artık Dizisiyle Adil Dil Kıyaslamaları"}

<!--en:7a563f94-->
[SeqLM Omurgası]{.kicker}

<!--en:16332701-->
- **Kontrollü mimari:** 128 baytlık WikiText-103 pencereleri üzerinde bayt gömme $\to$ $4$ ön normalleştirmeli artık bloğu ($d = 256$, $4d$ GELU MLP) $\to$ LayerNorm + çıktı başlığı.

<!--en:c0c2dc4d-->
- **Karıştırıcıyı yalıtma:** §§{sec_lstm}–§{num:sec_hybrids} boyunca yalnızca `mixer(·)` değişir.

<!--en:99503069-->
::: {.slide title="Bayt Düzeyinde WikiText-103: Karıştırıcıların Başa Baş Karşılaştırması"}

<!--en:a94e4287-->
[Dil Modelleme Kıyaslaması]{.kicker}

<!--en:71a0f821-->
Parametre sayısını, genel doğrulama kaybını (nat/bayt), pencere konum bandına göre kaybı (`0-15`, `16-63`, `64-127`) ve eğitim adım süresini raporlayan yapılandırma başına iki çalıştırma:

<!--en:376d2625-->
::: {.slide title="WikiText-103 Sonuçlarının ve Adım Gecikmesinin İncelenmesi"}

<!--en:8d68a0f4-->
[Kalite ve Adım Maliyeti]{.kicker}

<!--en:5b9a50d9-->
WikiText-103 kıyaslamasından üç sistem ve modelleme dersi ortaya çıkar:

<!--en:554bcf87-->
1. **Artık dizisi yalın RNN farkını kapatır:** Yalnızca $4$ dar $\tanh$ RNN katmanını `SeqLM` içine yerleştirmek $\sim 1.35$ nat/bayt düzeyine ulaşarak §{num:chap_transformers} kapsamındaki 6 bloklu SwiGLU GPT ile eşleşir ve bu $1{,}000$ adımlık bütçede 4 bloklu GELU `attention` dizisini ($1.38$) geride bırakır.

<!--en:2fbf567c-->
2. **Geçitleme ham parametre ölçeklemesini yener:** Yalın RNN'yi bir `LSTM` veya `GRU` ile değiştirmek kaybı $0.05$ nat/bayt düşürerek $\sim 1.30$ düzeyine indirirken, yalın RNN'yi GRU'nun $3.81\text{M}$ parametresine uyacak biçimde genişletmek (`RNN, d=302`) bu farkın üçte birinden azını kapatır ($\sim 1.33$).

<!--en:f849879b-->
3. **Adım maliyeti:** Her adım bir yerine üç veya dört geçit çarpımı hesapladığı için `LSTM` ve `GRU`, yalın RNN'den **adım başına $1.4\times$–$3\times$ daha uzun** sürer. Üçü de $\mathbf{h}_{t-1}$ durumunu bekler; §{sec_linear-recurrence} içindeki uzunluk taraması bu maliyeti yalıtır.

<!--en:7f673778-->
::: {.slide title="Kavram Kontrolü: Geçit Yarı Ömürleri ve Doyum Sınırları"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:38a668a3-->
Şu üç tasarım sorusunu çözün:

<!--en:a945c0d7-->
1. Bir LSTM unutma geçidi $f_t = 0.99$ değerinde tutulursa adım cinsinden bellek yarı ömrü nedir ve doğrudan bir hücre gradyanının ne kadarı $k = 100$ adım boyunca varlığını sürdürür?

<!--en:34910dc4-->
2. `init_keep_gate`, GRU yalnızca $b_\textrm{z} = +5$ değerine ihtiyaç duyarken LSTM girdi geçidi ek girdisini $b_\textrm{f} = +5$ yanında neden $b_\textrm{i} = -5$ olarak ayarlar?

<!--en:0aa2aab7-->
3. Gradyan kırpma, spektral yarıçapı $\rho = 1.3$ olan bir RNN'yi kararlı hale getirebildiği halde $100$ adımlı gecikmeli geri çağırmada sıfır ek girdili bir LSTM'yi neden düzeltemez?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:7b6e0fba-->
1. Yarı ömür $\tau_{1/2} = \ln 2 / \ln(1/0.99) \approx \mathbf{69\text{ steps}}$; $100$ adımdan sonra doğrudan gradyanın $0.99^{100} \approx \mathbf{36.6\%}$ kadarı varlığını sürdürür.

<!--en:16a6fdb9-->
2. GRU girdi ağırlığını kendiliğinden $1 - z_t = 1 - \sigma(5) = \sigma(-5)$ değerine bağlar; bir LSTM'de $b_\textrm{i} = 0$ ($i_t = 0.5$) bırakmak hücre durumlarının $0.5 / (1 - 0.9933) \approx 75$ düzeyine kadar büyümesine ve $\tanh(c_t)$ çıktısının doyuma ulaşmasına yol açar.

<!--en:b02d74d4-->
3. Kırpma aşırı büyük gradyanları aşağı doğru yeniden ölçekler; oysa $2^{-99} \approx 1.6 \times 10^{-30}$ değeri yakın gradyanlarla toplandığında `float32` içinde alttan taşarak sıfırlanır ve yön bilgisini yok eder.

<!--en:850eef61-->
::: {.slide title="Özet: Yalın ve Geçitli Yinelemeli Mimariler"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:d9461fc0-->
| Mimari / kurulum | Doğrudan bellek yolu | Yinelemeli parametreler ($d_\textrm{in}=d$) | $T=200$ geri çağırma doğruluğu | WikiText-103 (nat/bayt) | Eğitim derinliği |

<!--en:05f7c249-->
| **Yalın RNN (tekdüze ölçek)** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$, $\rho \approx 0.62$ | $2d^2$ | $0.12$ (şans düzeyi) | yok | $T$ ardışık adım |

<!--en:448fd2e5-->
| **Yalın RNN (LeCun normal)** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$, $\rho \approx 1.02$ | $2d^2$ | $0.12$–$0.24$ ($T=100$ için $1.00$ düzeyine kadar) | $1.346$–$1.349$ ($d=302$ için $1.332$–$1.337$) | $T$ ardışık adım |

<!--en:9bf0431c-->
| **LSTM (sıfır geçit ek girdisi)** | $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$, $f_0 = 0.5$ | $8d^2$ | $0.12$ ($T \ge 50$ için şans düzeyi) | **$1.292$–$1.296$** | $T$ ardışık adım |

<!--en:10618da9-->
| **GRU (sıfır geçit ek girdisi)** | $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1-\mathbf{z}_t)\odot \tilde{\mathbf{h}}_t$ | $6d^2$ | $0.12$–$0.13$ ($T \ge 50$ için şans düzeyi) | **$1.297$–$1.300$** | $T$ ardışık adım |

<!--en:47cfde43-->
| **LSTM / GRU (koruma geçidi $+5$)** | Başlangıç geçidi $\sigma(5) = 0.993$ ($\tau_{1/2} \approx 103$) | $8d^2$ / $6d^2$ | **$1.00$** (tüm tohumlar) | yok | $T$ ardışık adım |
