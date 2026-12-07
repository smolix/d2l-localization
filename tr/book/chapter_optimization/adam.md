<!--en:a8637903-->
# Adam ve AdamW

<!--en:ef5fe0e6-->
:numref:`sec_test_models` içinde yalın mini yığın SGD'nin `TinyLM` üzerinde yaklaşık $2.1$ nat/bayt kayba ulaşması için $\eta = 0.5$ öğrenme oranı gerekmişti. Yüz kattan daha küçük bir öğrenme oranına ($\eta = 3 \times 10^{-3}$) sahip Adam ise aşağıda ölçeceğimiz üzere aynı $2{,}000$ adımda $1.59$ nat/bayt düzeyine ulaşır. Nominal öğrenme oranı yüz kat daha küçük olan bir optimize edici neden daha hızlı eğitim sağlar ve neden Transformer'lar için evrensel varsayılan seçimdir?

<!--en:894e3ede-->
Momentum (:numref:`sec_momentum`) gradyanların zaman içinde ortalamasını alır ama yine de her parametreye tek bir skaler adım büyüklüğü uygular. Oysa derin ağlarda ve özellikle Transformer'larda gradyan büyüklükleri gömmeler, dikkat izdüşümleri, MLP katmanları ve normalleştirme parametreleri arasında mertebelerce farklılık gösterir. **Adam** (*Uyarlamalı Moment Tahmini*, :citet:`Kingma.Ba.2014`), momentumu **AdaGrad** :cite:`Duchi.Hazan.Singer.2011` ve **RMSProp** :cite:`Tieleman.Hinton.2012` üzerinden geliştirilen koordinat bazlı kare ortalamasının karekökü (RMS) gradyan önkoşullayıcısıyla birleştirir. Her koordinatın güncellemesini kendi geçmiş gradyan ölçeğine bölmek, $\eta$ öğrenme oranını ham gradyanlar üzerinde bir çarpan olmaktan çıkarıp parametre uzayında doğrudan bir adım uzunluğuna dönüştürür.

<!--en:8315c05e-->
Ne var ki aynı koordinat bazlı bölme işlemi standart $\ell_2$ düzenlileştirmesini bozar: kayba $\frac{\lambda}{2}\|\mathbf{x}\|^2$ terimini eklemek, her ağırlığın sönüm hızını kendi gradyan ölçeğinin tersiyle yeniden ölçekler. :citet:`Loshchilov.Hutter.2019` ağırlık sönümünü uyarlamalı önkoşullayıcıdan ayrıştırarak bu sorunu çözdü ve **AdamW** algoritmasını ortaya koydu. Bu bölümde AdaGrad ve RMSProp'tan Adam'a uzanan gelişimi izleyecek, `TinyLM` üzerinde koordinat gradyan ölçeklerini ölçüp Adam'ı momentumlu SGD ile karşılaştıracak, AdamW güncellemesini, $\tau = 1/(\eta\lambda)$ ağırlık sönümü zaman ölçeğini ve denge normunu türetecek, son olarak hangi parametre gruplarının ağırlık sönümünden muaf tutulması gerektiğini ayrıntılandıracağız.

<!--en:8056206f-->
## Koordinat Bazlı Uyarlamalı Öğrenme Oranları

<!--en:a42d48be-->
### AdaGrad ve RMSProp

<!--en:1ba631ca-->
Seyrek veya heterojen özniteliklere sahip modellerde (örneğin sık geçen belirteçlerin her mini yığında, nadir belirteçlerin ise yalnızca ara sıra göründüğü belirteç gömmelerinde) tek bir küresel öğrenme oranı tüm koordinatlara hizmet edemez. **AdaGrad** :cite:`Duchi.Hazan.Singer.2011`, gradyan karelerinin birikimli toplamı olan $\mathbf{s}_t$ değerini eleman bazında biriktirir ve her koordinatın adımını $\sqrt{\mathbf{s}_t + \epsilon}$ ile ters orantılı olarak ölçekler:

<!--en:f0633bad-->
burada $\mathbf{s}_0 = \mathbf{0}$ olup $\epsilon > 0$ sabiti sıfıra bölmeyi önler. Eksenlerle hizalı bir vadide her koordinatı kendi gradyan büyüklüğüyle ölçeklemek, yönlü eğrilik farkını kendiliğinden sadeleştirir ve :numref:`subsec_gd-preconditioning` içindeki köşegen önkoşullayıcının yalnızca gradyan kullanan bir yaklaşıklaması gibi davranır (:numref:`subsec_mdl-per-coordinate`).

<!--en:0a169e47-->
$\mathbf{s}_t$ gradyan karelerini sınırsız biçimde monoton olarak biriktirdiğinden, kalıcı stokastik gradyanlar altında AdaGrad'ın etkin adım büyüklüğü $O(t^{-1/2})$ hızında azalır ve dışbükey olmayan derin ağlarda ilerlemeyi sonunda durdurur. **RMSProp** :cite:`Tieleman.Hinton.2012`, birikimli toplamı $\sim 1/(1-\beta_2)$ adımlık bir pencere üzerindeki gradyan karelerinin üstel hareketli ortalaması (EMA) olan $\mathbf{v}_t$ ile değiştirir:

<!--en:7ba73e1a-->
*(Not: standart optimizasyon gösterimini izleyerek buradaki $\mathbf{v}_t$, :numref:`sec_momentum` içindeki hız vektörünü değil ikinci moment gradyan karesi ortalamasını simgeler.)* Çok eski gradyanları unutan RMSProp, $\eta = 0.4$ gibi ılımlı bir öğrenme oranından başlandığında bile sıfıra gitmeyen bir adım büyüklüğünü korur:

<!--en:7913f864-->
:eqref:`eq_rmsprop` ile verilen ifadenin iki özelliği öne çıkar:

<!--en:246c077e-->
1. **Yanlılık düzeltmesi olmadan erken adım büyütmesi:** $\mathbf{v}_0 = \mathbf{0}$ olduğundan ilk adımda $\mathbf{v}_1 = (1 - \beta_2)\mathbf{g}_1^2$ olur; bu durum $\beta_2 = 0.9$ için $\eta/\sqrt{1-\beta_2} \approx 3.16\,\eta$ (ve $\beta_2 = 0.999$ için $31.6\,\eta$) büyüklüğünde aşırı büyük bir başlangıç sıçramasına yol açar.

<!--en:a4103cec-->
2. **Normalleştirilmiş adım uzunluğu:** Bir koordinatın gradyanı kabaca sabit büyüklükte kaldığı sürece $\sqrt{v_t} \approx |g_t|$ olur ve $|g_t|$ ne kadar küçülürse küçülsün güncelleme $\approx \eta$ büyüklüğünde kalır. Bu nedenle bir minimumun yakınında sabit oranlı uyarlamalı bir yöntem, $\eta$ bir çizelgeyle azaltılana dek (:numref:`sec_scheduler`) $O(\eta)$ komşuluğu içinde salınır.

<!--en:7d762b3b-->
### Adam ve Yanlılık Düzeltmesi

<!--en:d91eeacc-->
**Adam** :cite:`Kingma.Ba.2014`, birinci momentin üstel hareketli ortalamasını (momentum, $\mathbf{m}_t$) merkezlenmemiş ikinci momentin üstel hareketli ortalamasıyla ($\mathbf{v}_t$) birleştirir ve her iki tahmin ediciye de tam **yanlılık düzeltmesi** uygular. $\mathbf{v}_t = (1-\beta_2)\sum_{s=1}^t \beta_2^{t-s}\mathbf{g}_s^2$ ifadesini $\mathbf{v}_0 = \mathbf{0}$ başlangıcından açmak, ağırlıkların toplamının $1$ yerine $1 - \beta_2^t$ olduğunu gösterir. $1 - \beta_1^t$ ve $1 - \beta_2^t$ değerlerine bölmek, yansız $\hat{\mathbf{m}}_t$ ve $\hat{\mathbf{v}}_t$ moment tahmin edicilerini verir:

<!--en:7a1252af-->
Parametre güncellemesi, yanlılığı düzeltilmiş birinci momenti koordinat RMS ölçeği olan $\sqrt{\hat{\mathbf{v}}_t}$ değerine böler:

<!--en:5c2b5f66-->
Standart varsayılan değerler $\beta_1 = 0.9$, $\beta_2 = 0.999$ (veya büyük dil modeli eğitiminde $\beta_2 = 0.95$ :cite:`brown2020language`) ve $\epsilon = 10^{-8}$ biçimindedir. $t = 1$ adımında $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ ve $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$ olduğundan ilk adım tam olarak $-\eta\,\operatorname{sign}(\mathbf{g}_1)$ olur.

<!--en:e2a17231-->
Daha genel olarak amaç fonksiyonunun herhangi bir koordinatını pozitif bir $c > 0$ sabitiyle yeniden ölçeklemek hem $\hat{m}_{t,i}$ hem de $\sqrt{\hat{v}_{t,i}}$ değerini $c$ ile çarpar ve ($\epsilon \to 0$ iken) oranlarını değişmez bırakır. Dolayısıyla **Adam altında $\eta$, parametre uzayında doğrudan bir koordinat adım uzunluğu belirtir**: tutarlı gradyan işaretine sahip bir koordinat her adımda $\approx \eta$ kadar ilerlerken sıfır ortalamalı gürültünün baskın olduğu bir koordinat $\approx \eta\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23\,\eta$ kadar hareket eder.

<!--en:bf6d195e-->
Adam'ı sıfırdan gerçekleştirmek, her parametre tensörü için $t$ adım sayacını ve $(\mathbf{m}, \mathbf{v})$ tampon çiftini tutmayı gerektirir:

<!--en:bf97666a-->
## Bir Dil Modelinde Adam

<!--en:0b5e2a05-->
### `TinyLM` Üzerinde Gradyan Ölçekleri ve SGD ile Karşılaştırma

<!--en:55d22636-->
Koordinat bazlı ölçekleme Transformer'lar için neden bu kadar kritiktir? `TinyLM` (:numref:`subsec_tinylm`) genelindeki gradyan ölçeklerini ölçmek amacıyla önce `WikiText103` veri kümesini ($b = 64$, pencere uzunluğu $64$) yüklüyoruz:

<!--en:cf723051-->
Ardından $10$ mini yığın üzerinden her parametre tensörünün RMS gradyanını hesaplamak için `gradients(model, data)` fonksiyonunu, parametre değerlerini kopyalamak için `snapshot(model)` fonksiyonunu ve Adam ($\eta = 3 \times 10^{-3}$) kullanan bir başlangıç `TinyLM` örneğini tanımlıyoruz:

<!--en:a9ff1c09-->
Tensörleri `rms_by_kind` aracılığıyla $8$ işlevsel parametre türünde gruplayarak $0$. ve $500$. adımdaki RMS gradyan büyüklüklerini normalleştirilmiş $\|\Delta\mathbf{x}\|_{\text{RMS}} / \eta$ Adam adım uzunluğuyla birlikte karşılaştırıyoruz:

<!--en:4bbed372-->
Ham gradyan büyüklükleri ilkleme anında **$40\times$ genişliğinde bir aralığa** (belirteç gömmelerinde $\sim 2 \times 10^{-4}$ düzeyinden ek girdilerde $\sim 7 \times 10^{-3}$ düzeyine) ve $500$. adımda **$15\times$ genişliğinde bir aralığa** yayılır. SGD altında tek bir skaler öğrenme oranı, en büyük gradyanlı grupları (ek girdiler, LayerNorm, çıktı başlığı) gömmelerden $15\text{--}40\times$ daha hızlı hareket ettirir; Adam altında ise sekiz parametre grubunun tamamında normalleştirilmiş adım büyüklüğü dar bir $2\times$ bandı ($0.1\eta\text{--}0.3\eta$, saf gürültü oranı olan $\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23$ değerine yakın) içinde kalır.

<!--en:9fc21fb7-->
`TinyLM` içindeki gradyan ölçekleri $10^{-4}\text{--}10^{-2}$ civarında yer aldığından ve Adam'ın üstel hareketli ortalaması $(1-\beta_1) = 0.1$ çarpanını içerdiğinden, $\eta \sim 3 \times 10^{-3}$ öğrenme oranındaki Adam, $\eta \sim 0.3$ öğrenme oranlı ve $0.9$ momentumlu SGD ile benzer büyüklükte parametre adımları üretir. Her iki optimize ediciyi $3$ ortak rastgele tohum üzerinde karşılaştırmak için önce `make_lm`, `make_sgd` ve `make_adam` model ve optimize edici kapanışlarını kuruyoruz:

<!--en:b105798f-->
Sonrasında her tohum için özdeş başlangıç ağırlıklarından başlayarak momentumlu SGD'yi $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ üzerinde ve Adam'ı $\eta \in \{3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}\}$ üzerinde tarıyoruz:

<!--en:60a250e9-->
Her optimize ediciyi kendi en iyi öğrenme oranında (`best_rate`) özetleyerek kullanılabilir öğrenme oranı aralığını (optimumun $0.15$ nat komşuluğu içinde), $1.8$ nat düzeyine ulaşma adım sayısını, tek adımdaki en büyük kayıp sıçramalarını ve yumuşatılmış kayıp yörüngelerini karşılaştırıyoruz:

<!--en:7102bfae-->
`TinyLM` üzerinde Adam, $1.8$ nat hedef kaybına momentumlu SGD'nin neredeyse yarısı kadar adımda ($1{,}100\text{--}1{,}500$ karşısında $650\text{--}800$) ulaşır, daha düşük bir son kayıpla tamamlanır, $10\times$ genişliğinde kullanılabilir bir öğrenme oranı penceresinde ($10^{-3}$ ile $10^{-2}$ arası) çalışır ve normalleştirilmiş güncelleme uzunluğu $\eta$ ile sınırlı olduğundan $\eta = 3 \times 10^{-2}$ değerinde bile sonlu kalır. SGD'nin en iyi oranı olan $\eta = 0.3$, ıraksamanın yalnızca bir ızgara adımı altındadır: tek adımdaki en kötü kayıp sıçramaları Adam'ınkinin birkaç katıdır ve $\eta = 0.5$ değerinde çoğu çalıştırma `inf` değerine ıraksar. Alt sözcük dağarcıklı daha büyük Transformer'larda blok düzeyindeki Hesse matrisi heterojenliği :cite:`Zhang.Chen.Ding.ea.2024` ve ağır kuyruklu belirteç sıklıkları :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024` nedeniyle bu fark daha da açılır.

<!--en:333a8557-->
Bu çalıştırmada tek bir sıçrama bir SGD tohumunu o kadar geriye atar ki model bir daha $1.8$ düzeyine hiç ulaşamaz.

<!--en:f11b62d5-->
### $\epsilon$ Sabitinin Rolü ve İkinci Moment Tahmininin Sınırları

<!--en:6dbe2a5b-->
:eqref:`eq_adam-update` içinde $\epsilon$, en yüksek etkin koordinat öğrenme oranını $\eta / \epsilon$ ile sınırlar; $\epsilon \gg \sqrt{\hat{v}_{t,i}}$ limitinde Adam, $(1-\beta_1)\eta/\epsilon$ adım büyüklüğüne sahip momentumlu SGD'ye indirgenir. Tersine $\beta_2$ çok küçük olduğunda kısa bellekli ikinci moment tahmini, sık görülen küçük gradyanlara ara sıra gelen büyük karşıt gradyanlardan daha fazla ağırlık verebilir; :citet:`Reddi.Kale.Kumar.2019` bu olguyu kullanarak küçük $\beta_2$ değerli Adam'ın yakınsayamadığı yapay bir periyodik dışbükey karşı örnek ($+4, -1, -1$) oluşturdu (:numref:`subsec_mdl-adam-counterexample`; Alıştırma :exref:`ex_adam-two-repairs-variance-estimate`). Uygulamada $\beta_2 \in [0.95, 0.999]$ aralığını korumak, monoton hareketli maksimumlara (AMSGrad) gerek bırakmadan bu patolojiyi önler.

<!--en:faf73fbb-->
## Ayrıştırılmış Ağırlık Sönümü (AdamW)

<!--en:7b574ad8-->
### Bağlaşık $\ell_2$ Düzenlileştirmesi ve Ayrıştırılmış Ağırlık Sönümü

<!--en:6529a6bf-->
Yalın SGD altında (:numref:`sec_weight_decay`) amaç fonksiyonuna $\frac{\lambda}{2}\|\mathbf{x}\|^2$ biçiminde bir $\ell_2$ cezası eklemek gradyana $\lambda\mathbf{x}_t$ terimini katar; bu işlem her adımdan önce ağırlıkları $(1 - \eta\lambda)$ çarpanıyla küçültmekle matematiksel olarak özdeştir:

<!--en:52fe8f24-->
Ancak cezalandırılmış $\mathbf{g}_t + \lambda\mathbf{x}_t$ gradyanı Adam içine beslendiğinde ceza terimi $\sqrt{\hat{v}_{t,i}} + \epsilon$ koordinat önkoşullayıcısına bölünür:

<!--en:35729dec-->
Bağlaşık $\ell_2$ düzenlileştirmesi altında küçük kayıp gradyanlı ağırlıklar, büyük gradyanlı ağırlıklara kıyasla $10^3\times$ kata kadar daha sert sönümlenir; yahut $\lambda|x_{t,i}|$ kayıp gradyanına baskın çıktığında Adam cezayı kendi büyüklüğüne bölerek normalleştirir ve $\lambda|x| \sim |g_{\text{loss}}|$ olana dek ağırlığı adım başına $\eta$ hızıyla sıfıra doğru iter.

<!--en:0d7dd9bb-->
:citet:`Loshchilov.Hutter.2019`, ağırlık sönümünü uyarlamalı gradyan adımından ayrıştıran **AdamW** yöntemini tanıttı:

<!--en:3744beaf-->
burada $\hat{\mathbf{m}}_t$ ve $\hat{\mathbf{v}}_t$ yalnızca $\mathbf{g}_t$ veri kaybı gradyanından hesaplanır.

<!--en:1d103323-->
`TinyLM` üzerinde sönümsüz durumu, bağlaşık `Adam + l2` yöntemini ve ayrıştırılmış `AdamW` yöntemini karşılaştırmak amacıyla önce gömme dışındaki iki boyutlu ağırlık matrislerinin eleman bazlı RMS değerini ölçen `matrix_rms` fonksiyonunu ve her $250$ adımda hem adım kayıplarını hem de matris RMS değerini kaydeden `train_tracked` fonksiyonunu tanımlıyoruz:

<!--en:7b802673-->
Üç yapılandırmanın tamamını ortak bir tohumdan başlayarak $\eta = 3 \times 10^{-3}$ ve $\lambda = 0.1$ değerlerinde $1{,}000$ adım çalıştırmak, bağlaşık $\ell_2$ cezası ile ayrıştırılmış ağırlık sönümü arasındaki çarpıcı farkı gözler önüne serer:

<!--en:8f23c06c-->
$\lambda = 0.1$ değerindeki bağlaşık `Adam + l2`, gizli ağırlık matrislerini $0.045$ başlangıç RMS değerinden $< 0.003$ düzeyine çökertir; böylece ağın temsil yeteneğini yıkıp tekli bayt sıklığı entropisinde ($\sim 3.2$ nat/bayt) takılı kalır. Ayrıştırılmış `AdamW` ise ağırlık büyümesini sınırlarken düzenlileştirmesiz temel modelle başa baş temiz biçimde eğitilir.

<!--en:c41f0208-->
### Sönümün Zaman Ölçeği ve Denge Normu

<!--en:3d808424-->
Adam'ın normalleştirilmiş güncelleme yönünü $\mathbf{u}_t = \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ olarak yazıp :eqref:`eq_adamw` ile verilen ifadeyi $t$ adım boyunca açtığımızda şu sonucu elde ederiz:

<!--en:b2eb197f-->
Dolayısıyla AdamW, $\mathbf{x}_t$ parametrelerini $1 - \eta\lambda \approx e^{-\eta\lambda}$ sönüm çarpanına ve aşağıdaki karakteristik **sönüm zaman ölçeğine** sahip geçmiş güncellemelerin üstel ağırlıklı bir hareketli ortalaması olarak ifade eder:

<!--en:b9b66ece-->
adım :cite:`Wang.Aitchison.2025`. $\eta = 3 \times 10^{-3}$ ve $\lambda = 0.1$ değerlerinde sönüm zaman ölçeği $\tau = 1 / 0.0003 \approx 3{,}333$ adımdır. $T$ adımlık bir çalıştırma boyunca ağırlık sönümü $T / \tau = T\eta\lambda$ zaman ölçeği boyunca etki eder.

<!--en:6c1dcbd9-->
$\tau = 1/(\eta\lambda)$ süresinden uzun çalıştırmalarda başlangıç ağırlıkları sönümlenip kaybolur ve her $x_{t,i}$ koordinatı, adım başına $\eta\lambda x_{t,i}$ küçülmesinin normalleştirilmiş $-\eta n_{t,i}$ güncellemelerinin (birim kare ortalamalı, $\sigma^2 \approx 1$ olan $n_{t,i} = g_{t,i}/\sqrt{\hat{v}_{t,i}}$ ile) eklenmesini dengelediği stokastik bir **denge normuna** ulaşır. Eğrilik yerine $\lambda_{\text{decay}}$ konulduğunda SGD gürültü küresiyle (:numref:`sec_sgd`) bire bir aynı varyans özyinelemesi uyarınca:

<!--en:fc419ecd-->
RMS ağırlık büyüklüğünü $\text{RMS}(\mathbf{x}_\infty) \propto \sqrt{\eta / (2\lambda)}$ düzeyinde kararlı kılmak, normalleştirilmiş ağırlık matrislerinin **göreli açısal güncelleme hızını** $\eta / \text{RMS}(\mathbf{x}_\infty) \propto \sqrt{2\eta\lambda}$ değerinde sabitler (*dönel denge*, :citet:`Kosson.Messmer.Jaggi.2024`); böylece uzun ön eğitim çalıştırmalarında düzenlileştirmesiz ağırlıkların kontrolsüz $\sqrt{t}$ rastgele yürüyüş büyümesini ve bunun sonucunda etkin açısal adım büyüklüğünün $1/\sqrt{t}$ hızında sönümlenmesini önler :cite:`DAngelo.Andriushchenko.Varre.ea.2024`. $\eta$ taranırken adım başına küçülme oranı $s = \eta\lambda$ (ve dolayısıyla $\tau = 1/s$ zaman ölçeği) sabit tutulduğunda öğrenme oranı araması sönüm zaman ölçeğinden ayrıştırılmış olur :cite:`Loshchilov.Hutter.2019,Wang.Aitchison.2025,Bergsma.Dey.Gosal.ea.2025b`.

<!--en:04ee3719-->
### Ağırlık Sönümünden Muaf Parametreler ve Optimize Edici Durum Belleği

<!--en:6842756a-->
Standart Transformer tarifleri ayrıştırılmış ağırlık sönümünü ağırlık matrislerine uygular, ek girdileri ve normalleştirme parametrelerini ise muaf tutar. OLMo 2 ek olarak gömme tablolarını da muaf tutar; burada biz de bu seçimi benimsiyoruz. Böylece sönüm **yalnızca iki boyutlu iç izdüşüm matrislerine** (`TinyLM` parametrelerinin $90\%$ kadarına) uygulanırken iki parametre grubu muaf tutulur ($\lambda = 0$):

<!--en:834db49d-->
1. **Tek boyutlu ek girdiler ile LayerNorm/RMSNorm kazanç ve kaydırma vektörleri:** Normalleştirme ölçekleri $1$ yakınında başlar ve öznitelik varyansını doğrudan denetler; bunları sıfıra doğru sönümlemek açısal güncelleme hızını düzenlemek yerine katman aktivasyonlarını bozar.

<!--en:9fba5b40-->
2. **Belirteç ve konum gömme tabloları (OLMo 2 muafiyeti):** Belirteç gömme satırları yalnızca ilgili belirteç bir mini yığında göründüğünde gradyan alırken ayrıştırılmış sönüm her adımda her satırı küçültür; bu durum nadir belirteç temsillerini çökertir ve sonraki katmanlardaki LayerNorm gradyanlarını şişirir :cite:`OLMo.2025`.

<!--en:ef05da27-->
### Optimize Edici Durum Belleği

<!--en:22924577-->
Son olarak parametre başına iki $(\mathbf{m}_t, \mathbf{v}_t)$ tamponunun tutulması statik parametre bellek ayak izini iki katına çıkarır. 32 bitlik kayan nokta gösteriminde (skaler başına $4$ bayt) eğitilebilir her parametre **$16$ bayt** cihaz belleği gerektirir: $\mathbf{x}$ parametresi için $4$ bayt, $\mathbf{g}$ gradyanı için $4$ bayt ve $(\mathbf{m}, \mathbf{v})$ AdamW durumu için $8$ bayt (:numref:`sec_memory_precision`). $10^9$ parametreli bir modelde henüz hiçbir aktivasyon saklanmadan yalnızca optimize edici durumu $8\text{ GB}$ bellek tüketir. Parametreleri dondurmak (optimize edici dışında bırakmak) ya da $(\mathbf{m}, \mathbf{v})$ durumunu nicemlemek veya çarpanlarına ayırmak parametre başına bu $8$ baytlık ek yükü doğrudan ortadan kaldırır veya sıkıştırır.

<!--en:d7363093-->
AdamW her ağırlık elemanını bağımsız olarak normalleştirirken iki boyutlu ağırlık matrisleri aktivasyon vektörleri üzerinde doğrusal operatörler olarak etki eder. :numref:`sec_muon`, her iki boyutlu ağırlık matrisinin güncellemesini eleman eleman değil de bütüncül bir operatör olarak normalleştirerek daha da iyisini yapıp yapamayacağımızı sorar.

<!--en:30ac03ff-->
## Özet

<!--en:45a7a112-->
**AdaGrad** her koordinatı birikimli gradyan karelerinin kareköküyle ters orantılı ölçekler, **RMSProp** bu sınırsız toplamı sızıntılı bir $\mathbf{v}_t$ üstel hareketli ortalamasıyla değiştirir ve **Adam** buna $1 - \beta_1^t$ ile $1 - \beta_2^t$ yanlılık düzeltmelerinin yanı sıra birinci moment momentumu $\mathbf{m}_t$ ekler. $\hat{\mathbf{m}}_t$ değerini $\sqrt{\hat{\mathbf{v}}_t}$ değerine bölmek Adam'ı gradyanın köşegen yeniden ölçeklenmesine karşı değişmez kılar, $\eta$ parametresini parametre uzayında doğrudan bir koordinat adım uzunluğuna dönüştürür ve ham gradyanları $15\text{--}40\times$ farklılık gösteren Transformer parametre grupları arasında güncelleme büyüklüklerini eşitler. **AdamW**, $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t}+\epsilon)$ ağırlık sönümünü uyarlamalı önkoşullayıcıdan ayrıştırarak tekdüze bir $\tau = 1/(\eta\lambda)$ sönüm zaman ölçeği, $\sqrt{\eta/(2\lambda)}$ ile orantılı bir denge ağırlık RMS değeri ve $\sqrt{2\eta\lambda}$ ile orantılı kararlı bir göreli açısal adım kurar. Standart tarifler yalnızca iki boyutlu ağırlık matrislerini sönümlerken tek boyutlu ek girdileri ve normalleştirme parametrelerini (ve OLMo 2'yi izleyerek gömme tablolarını) muaf tutar; `float32` biçiminde eğitilebilir parametre başına $16$ baytın $8$ baytı $(\mathbf{m}_t, \mathbf{v}_t)$ durumuna aittir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:8a807910-->
1. [code] **Koordinat döndürmesi ve köşegen ölçek değişmezliği.**
    1. `d2l.f_valley` üzerinde `adam_2d` ile Adam'ın ($c \gg \epsilon$ için) amaç fonksiyonunu $c > 0$ ile yeniden ölçeklemeye ve $\lambda_2$ değerini $4$ düzeyinden $400$ düzeyine değiştirmeye karşı değişmez olduğunu doğrulayın.
    1. $f(\mathbf{x}) = 0.05(x_1 + x_2)^2 + (x_1 - x_2)^2$ aracılığıyla vadiyi $45^\circ$ döndürün. Döndürülmemiş ve döndürülmüş vadiler üzerinde (ayrıca $\lambda_2 = 400$ ile) $\eta = 0.4$ değerinde $2{,}000$ adım boyunca `adagrad_2d`, `rmsprop_2d` ve `adam_2d` fonksiyonlarını çalıştırın; öztabanı koordinat eksenlerinden uzağa döndürmenin köşegen önkoşullayıcılar için neden kötü koşulluluğu geri getirdiğini açıklayın.
   :exlabel:`ex_adam-rotation`

<!--en:5dab189c-->
1. [code] **Sabit oranlı limit çevrimleri ve AMSGrad.** ●
    1. Adam altında $f(x) = \frac{\lambda}{2}x^2$ üzerinde tek boyutlu bir koordinat $x_t = (-1)^t a$ biçiminde işaret değiştirerek salınıyorsa genliğinin $\lambda$ değerinden bağımsız olarak $a = \frac{1-\beta_1}{1+\beta_1}\frac{\eta}{2}$ olduğunu gösterin.
    1. `f_valley` üzerinde `adam_2d` fonksiyonunu $20{,}000$ adım çalıştırın; $\hat{v}_t$ başlangıç gradyanlarını hatırlarken yinelemenin neden orijine $10^{-40}$ mesafesine kadar yaklaştığını, ardından $\hat{v}_t$ momentum kararlılık eşiğinin altına düştüğünde dışarı fırlatıldığını açıklayın. $\hat{v}_t$ yerine $\max_{s \le t} \hat{v}_s$ (AMSGrad) koymanın bu fırlatılmayı önlediğini doğrulayın.
   :exlabel:`ex_adam-constant-rate`

<!--en:661a48c7-->
1. [extended] **Sık ve nadir belirteçler ile grup bazlı öğrenme oranları.**
    1. :citet:`Kunstner.Yadav.Milligan.ea.2024` çalışmasını izleyerek `WikiText103` içindeki $256$ bayt değerini sık ($\ge 0.1\%$) ve nadir ($< 0.1\%$) belirteçler olarak ikiye ayırın; ayarlanmış momentumlu SGD, Adam ve momentumlu işaret inişi ($\eta\,\operatorname{sign}(\mathbf{m}_t)$) altında her grup üzerindeki doğrulama kaybını karşılaştırın.
       :exlabel:`ex_adam-frequent-and-rare-tokens`
    1. Momentumlu SGD altında `TinyLM` modelinin üç parametre grubuna (gömmeler, iki boyutlu matrisler, tek boyutlu vektörler) ayrı öğrenme oranları atayın; SGD–Adam farkının ne kadarının koordinat düzeyinde ölçeklemeye kıyasla grup düzeyinde ölçeklemeyle kapandığını ölçün.
       :exlabel:`ex_adam-per-group-learning-rates`

<!--en:0765ea34-->
1. [code] **Çekişmeli periyodik gradyanlar ve ikinci moment onarımları.** $x \in [-1, 1]$ üzerinde $t \equiv 1 \pmod 3$ iken $f_t(x) = 4x$, aksi halde $f_t(x) = -x$ olan 3 periyotlu dizide :cite:`Reddi.Kale.Kumar.2019` Adam'ı $\beta_1 = 0, \beta_2 = 1/17, \eta_t = 0.5/\sqrt{t}$ ile çalıştırın ve sonuçları AMSGrad ile Yogi :cite:`Zaheer.Reddi.Sachan.ea.2018` karşısında karşılaştırın.
   :exlabel:`ex_adam-two-repairs-variance-estimate`

<!--en:dc804bc8-->
1. **AdamW algoritmasının iki limiti ve dönel denge.**
   :exlabel:`ex_adamw-two-limits`
    1. $x_{t+1} = (1 - \eta\lambda)x_t - \eta n_t$ bağıntısı için $n_t = -1$ sabitken $|x_\infty| = 1/\lambda$ deterministik dengesini, $n_t$ terimleri $\mathbb{E}[n_t]=0, \mathbb{E}[n_t^2]=1$ ile bağımsız ve özdeş dağılımlıyken $\mathbb{E}[x_\infty^2] \approx \eta/(2\lambda)$ sıfır ortalamalı gürültü dengesini ve $n_t = \bar{n} + \xi_t$ durumunda $\mathbb{E}[x_\infty^2] \approx \bar{n}^2/\lambda^2 + \eta/(2\lambda)$ karma dengesini türetin.
    1. Denge RMS değerinin $\sqrt{\eta/(2\lambda)}$ ile ve adım başına dönme açısının $\sqrt{2\eta\lambda}$ ile eşleştiğini doğrulamak için $\mathbb{R}^{1000}$ uzayında $\mathbf{u}_t \perp \mathbf{x}_t$ koşuluyla :cite:`Kosson.Messmer.Jaggi.2024` $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\mathbf{u}_t$ dinamiklerini simüle edin.

<!--en:6ca9574e-->
1. [code] **Ortak $(\eta, \lambda)$ araması ve parametre grubu muafiyetleri.** ●
    1. `TinyLM` modelini `d2l.TimeMachine` üzerindeki $8{,}000$ örtüşen pencerede $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ ve $\lambda$ ızgarası boyunca $800$ adım eğitin; $\lambda$ ile parametrelendirmeyi adım başına küçülme oranı $s = \eta\lambda$ ile parametrelendirmeyle karşılaştırın.
       :exlabel:`ex_adamw-joint-search`
    1. $\lambda \in \{0.5, 1.0\}$ değerlerinde tüm parametreleri sönümlemek ile yalnızca iki boyutlu ağırlık matrislerini sönümlemek (:numref:`subsec_adamw-what-not-to-decay`) arasındaki `WikiText103` doğrulama şaşkınlığını karşılaştırın; kazancın büyük kısmını gömmeleri muaf tutmanın mı yoksa tek boyutlu vektörleri muaf tutmanın mı sağladığını belirleyin.
       :exlabel:`ex_adamw-exemptions`

<!--en:0b71c54f-->
[Tartışmalar](https://d2l.discourse.group/t/1078)

<!--en:d5ba59f0-->
[Tartışmalar](https://d2l.discourse.group/t/1079)

<!--en:2ecbc1b4-->
Uyarlamalı öğrenme oranı yöntemleri: AdaGrad, RMSProp, Adam ve AdamW<br>**koordinat bazlı RMS ölçekleme · yanlılık düzeltmesi · adım uzunluğu değişmezliği · ayrıştırılmış ağırlık sönümü · zaman ölçeği ve denge normu**

<!--en:97a0d94f-->
::: {.slide title="Transformer'lar Neden Koordinat Bazlı Öğrenme Oranlarına İhtiyaç Duyar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:08656d77-->
- **Katmanlar arası 40× gradyan eşitsizliği:** Bir Transformer içinde ham gradyan büyüklükleri belirteç gömmeleri, dikkat izdüşümleri, MLP katmanları ve LayerNorm parametreleri arasında $15\text{--}40\times$ farklılık gösterir; herhangi bir skaler SGD adım büyüklüğü altında gömmeler yetersiz güncellenir.

<!--en:93b5e1ac-->
- **Uyarlamalı RMS önkoşullama:** Her koordinatın güncellemesini kendi geçmiş RMS gradyan ölçeğine bölmek, $\eta$ parametresini **parametre uzayında doğrudan bir koordinat adım uzunluğuna** dönüştürür (SGD için $0.5$ karşısında $\eta^\star \approx 3 \times 10^{-3}$) ve **ağırlık sönümünün ayrıştırılmasını** (AdamW) gerektirir.

<!--en:3b357688-->
::: {.slide title="AdaGrad: Birikimli Gradyan Karesi Önkoşullaması"}

<!--en:a292733c-->
[Koordinat Bazlı Ölçekleme]{.kicker}

<!--en:b6dc4e9f-->
**AdaGrad** (Duchi vd., 2011), $\mathbf{s}_0 = \mathbf{0}$ başlangıcından itibaren $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2$ birikimli eleman bazlı gradyan karesi toplamını biriktirir ve her koordinatı $\sqrt{\mathbf{s}_t + \epsilon}$ ile ters orantılı ölçekler:

<!--en:765af9e7-->
- **Nadir ve sık öznitelikler:** Seyrek güncellenen koordinatlar (örneğin nadir belirteç gömmeleri) küçük bir $\sqrt{s_{t,i}}$ paydasını korur ve ilgili öznitelik göründüğünde tam adım atar.

<!--en:78de294a-->
- **Eksenlerle hizalı otomatik önkoşullama:** $|g_i| = \lambda_i |x_i|$ eğrilikle orantılı olduğundan $\sqrt{s_{t,i}}$ değerine bölmek vadide $x_1$ ile $x_2$ arasındaki $\kappa = 20$ uyumsuzluğunu sadeleştirir.

<!--en:876d2768-->
::: {.slide title="RMSProp: Gradyan Karelerinin Sızıntılı Hareketli Ortalamaları"}

<!--en:dd0f2e3d-->
[Eski Gradyanları Unutma]{.kicker}

<!--en:0e4e33d1-->
- **AdaGrad derin ağlarda neden duraklar:** $\mathbf{s}_t = \sum_{s=1}^t \mathbf{g}_s^2$ toplamı sınırsız biçimde monoton büyüdüğünden ($\mathbf{s}_t \propto t$), AdaGrad'ın etkin adım büyüklüğü $O(t^{-1/2})$ hızında azalır ve öğrenmeyi erken durdurur.

<!--en:147142ef-->
- **RMSProp** (Tieleman ve Hinton, 2012), birikimli toplamı $\tau_2 = \frac{1}{1-\beta_2}$ adımlık bir bellek penceresi üzerindeki üstel hareketli ortalama (EMA) ile değiştirir:
  $$\mathbf{v}_t = \beta_2\,\mathbf{v}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t^2$$

<!--en:b6acf52a-->
- Eski gradyanları unutan ($\beta_2 = 0.9 \implies 10$ adımlık pencere) RMSProp, sıfıra gitmeyen bir adım büyüklüğünü korur ve $\eta = 0.4$ değerinde vadi üzerinde hızla yakınsar.

<!--en:06425692-->
::: {.slide title="Düzeltilmemiş RMS Normalleştirmesinin İki Sonucu"}

<!--en:e6a92478-->
[Erken Sıçramalar ve Geç Salınım]{.kicker}

<!--en:88ac056d-->
- **1. Soğuk başlangıçta adım büyütmesi:** $\mathbf{v}_0 = \mathbf{0}$ başlangıcından 1. adım $\mathbf{v}_1 = (1-\beta_2)\mathbf{g}_1^2$ değerini hesaplar ve $|\Delta x_{1,i}| = \frac{\eta}{\sqrt{1-\beta_2}}$ büyüklüğünde aşırı büyük bir sıçrama üretir ($\beta_2=0.9$ için $3.16\,\eta$; $\beta_2=0.999$ için **$31.6\,\eta$**).

<!--en:cca5b714-->
- **2. Geç aşamada sıfırlanmayan adımlar:** $|g_t|$ değerinin yerel olarak sabit kaldığı bir minimumun yakınında $\sqrt{v_t} \approx |g_t|$ olur ve güncelleme sabit $\eta$ uzunluklu $-\eta\,\operatorname{sign}(g_t)$ biçimini alarak $\eta_t \to 0$ olana dek (§{sec_scheduler}) $\pm\eta/2$ içinde zıplar.

<!--en:24d3e5ec-->
::: {.slide title="Adam: Yanlılık Düzeltmeli Birinci ve İkinci Momentler"}

<!--en:f96f640d-->
[Uyarlamalı Moment Tahmini]{.kicker}

<!--en:c1f6dae8-->
- **İkili hareketli ortalamalar ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$):**
  $$\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$$

<!--en:4943e33f-->
- **Yanlılığı düzeltilmiş güncelleme:**
  $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$$

<!--en:229f5793-->
- $1 - \beta^t$ değerine bölmek her $t \ge 1$ adımında geometrik ağırlıkları normalleştirir (varsayılanlar: $\beta_1 = 0.9, \beta_2 \in \{0.95, 0.999\}, \epsilon = 10^{-8}$).

<!--en:d42b4cf0-->
::: {.slide title="Ölçek Değişmezliği: η Doğrudan Bir Koordinat Adım Uzunluğudur"}

<!--en:ec0cc5fe-->
[Adam'ın Geometrisi]{.kicker}

<!--en:5d1ad436-->
- **Tam 1. adım büyüklüğü:** $t = 1$ anında $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ ve $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$ olduğundan $\sqrt{\hat{v}_{1,i}} \gg \epsilon$ için:
  $$\Delta x_{1,i} = -\eta\,\frac{g_{1,i}}{|g_{1,i}|} = -\eta\,\operatorname{sign}(g_{1,i})$$
  Her koordinat 1. adımda **$\pm\eta$** kadar hareket eder (vadide $45^\circ$ köşegen yönünde).

<!--en:e58d319f-->
- **Köşegen ölçek değişmezliği:** Kaybı çarpmak veya $i$. koordinatı $c > 0$ ile yeniden ölçeklemek $g_{t,i} \to c\,g_{t,i}$, $\hat{m}_{t,i} \to c\,\hat{m}_{t,i}$ ve $\sqrt{\hat{v}_{t,i}} \to c\sqrt{\hat{v}_{t,i}}$ dönüşümlerini yaparak $c$ çarpanını orandan sadeleştirir.

<!--en:1dadfca4-->
- **Adım uzunluğu sınırları:** Kalıcı gradyanlar $\approx \eta$ kadar, sıfır ortalamalı gürültü ise $\approx \eta\sqrt{\frac{1-\beta_1}{1+\beta_1}} \approx 0.23\,\eta$ kadar adım atar.

<!--en:f8055ce6-->
::: {.slide title="Sıfırdan Adam Gerçekleştirimi"}

<!--en:a4fbb6b9-->
[Kod Gerçekleştirimi]{.kicker}

<!--en:ff77a51e-->
Eğitilebilir her parametre tensörü bir $t$ adım sayacı ile kendi şeklinde iki $(\mathbf{m}, \mathbf{v})$ tamponu tutar:

<!--en:645d6589-->
::: {.slide title="40× Gradyan Eşitsizliği Karşısında 2× Adam Adım Eşitsizliği"}

<!--en:b4ea92bb-->
[TinyLM İçindeki Gradyan Ölçekleri]{.kicker}

<!--en:d0ff0f1d-->
- `TinyLM` modelinin $8$ işlevsel parametre grubunun tamamı için $10$ mini yığın üzerinden RMS gradyan büyüklüğünü ölçmek, skaler öğrenme oranlı SGD'nin neden zorlandığını ortaya koyar:
  - **0. adımda:** Ham gradyan RMS değeri **$40\times$ genişliğinde bir aralığa** yayılır (`token_emb` üzerinde $2 \times 10^{-4}$ düzeyinden `biases` üzerinde $7 \times 10^{-3}$ düzeyine).
  - **500. adımda:** Gradyan RMS değeri hâlâ **$15\times$ genişliğinde bir aralığa** yayılır.

<!--en:7d8bb88a-->
- **Adam'ın eşitlemesi:** $\sqrt{\hat{\mathbf{v}}_t}$ değerine bölmek, $8$ grubun tamamında gerçekleşen $\|\Delta\mathbf{x}\|_{\text{RMS}}/\eta$ RMS parametre güncellemesini dar bir **$2\times$ bandına ($0.12\text{--}0.28\,\eta$)** sıkıştırır.

<!--en:500c43fe-->
::: {.slide title="Öğrenme Oranı Taraması: Adam ve Momentumlu SGD" layout="tall-output"}

<!--en:529d752a-->
[3 Tohumlu Izgara Karşılaştırması]{.kicker}

<!--en:2cf95604-->
- `TinyLM` üzerinde $2{,}000$ adım ve $3$ tohum boyunca momentumlu SGD'yi ($\beta = 0.9$) $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ üzerinde, Adam'ı ise $\eta \in \{3{\times}10^{-4}, 10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}\}$ üzerinde tarıyoruz:
  - **100× nominal ölçek kayması:** SGD'nin en iyi oranı $\eta = 0.3$ iken Adam'ınki $\eta = 3 \times 10^{-3}$ ($\approx 0.1 \times \frac{0.3}{\text{scale}}$) değeridir.
  - **Yüksek öğrenme oranında dengeli bozulma:** SGD kendi optimumunun $2\times$ katından az üzerinde bile ($\eta = 0.5$) çoğunlukla `inf` değerine ıraksarken, Adam adım uzunluğu $\eta$ ile sınırlı olduğundan optimumunun $10\times$ üzerinde ($\eta = 3 \times 10^{-2}$) bile sonlu kalır.

<!--en:4c7a976b-->
::: {.slide title="Adam Hedef Kayba SGD'nin Yarısı Kadar Adımda Ulaşır"}

<!--en:511a36d4-->
[Hız, Aralık ve Kararlılık]{.kicker}

<!--en:9a0443fd-->
- Her optimize edicinin en iyi öğrenme oranındaki $3$ çalıştırmayı karşılaştırmak, `TinyLM` üzerinde Adam'ın üç belirleyici üstünlüğünü gösterir:
  1. **Yakınsama hızı:** Momentumlu SGD'nin $1{,}125\text{--}1{,}550+$ adımına karşılık **$650\text{--}775$ adımda** $1.8$ nat düzeyine ulaşır.
  2. **Kullanılabilir öğrenme oranı penceresi ($+0.15$ nat içinde):** SGD için bir veya iki ızgara noktasına ($0.1$--$0.3$) karşılık **$10\times$ aralık** ($10^{-3}$ ile $10^{-2}$ arası).
  3. **Sıçrama dayanıklılığı:** Tek adımdaki en kötü kayıp artışı SGD altında $1\text{--}1.7$ nat düzeyine çıkarken Adam altında her çalıştırmada yaklaşık $0.2$ nat düzeyinde kalır.

<!--en:9003682e-->
::: {.slide title="İşaret İnişi, ε Sabitinin Rolü ve Küçük β₂ Patolojileri"}

<!--en:6b3e6a18-->
[Mekanizma ve Sınır Durumlar]{.kicker}

<!--en:2bef4448-->
- **Yumuşatılmış işaret inişi olarak Adam:** $\beta_1 = \beta_2 = 0, \epsilon = 0$ seçmek $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\operatorname{sign}(\mathbf{g}_t)$ güncellemesini verir; buna momentum eklemek Transformer'lar üzerinde Adam'ın SGD karşısındaki üstünlüğünü yakalar (Kunstner vd., 2023).

<!--en:2a04100f-->
- **En yüksek öğrenme oranı sınırı olarak $\epsilon$:** $\frac{\eta}{\sqrt{\hat{v}_{t,i}} + \epsilon} \le \frac{\eta}{\epsilon}$ olduğundan $\epsilon \gg \sqrt{\hat{v}_{t,i}}$ durumunda Adam, $(1-\beta_1)\eta/\epsilon$ oranlı momentumlu SGD'ye indirgenir.

<!--en:99be6189-->
- **$\beta_2$ neden çok küçük olmamalıdır (Reddi vd., 2018):** Kısa bellekli bir $\beta_2$, nadir büyük gradyanların $\sqrt{v_t}$ değerini şişirmesine ve küçük ters yönlü gradyanların daha uzağa adım atmasına yol açar; $\beta_2 \in [0.95, 0.999]$ seçimi bunu önler.

<!--en:7907a72e-->
::: {.slide title="Standart ℓ₂ Düzenlileştirmesi Adam Altında Neden Bozulur?"}

<!--en:03107fc6-->
[Bağlaşık ve Ayrıştırılmış Sönüm]{.kicker}

<!--en:c893ee44-->
- **Adam içinde bağlaşık $\ell_2$ cezası ($\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{x}_t$):** Sönüm cezasını her koordinatın önkoşullayıcısına böler:
  $$\Delta x_{t,i}^{\text{decay}} = -\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; x_{t,i}$$

<!--en:fa580a0d-->
- **Patoloji:** Küçük kayıp gradyanlı ağırlıklar etkin ağırlıklara göre $10^3\times$ kata kadar daha sert sönümlenir ya da ceza kendi büyüklüğüne normalleştirilerek $x_{t,i} \to 0$ çöküşünü adım başına $\eta$ hızıyla zorlar.

<!--en:6271520a-->
::: {.slide title="AdamW: Ağırlık Sönümünü Önkoşullayıcıdan Ayrıştırma"}

<!--en:f660ab7a-->
[Loshchilov ve Hutter (2019)]{.kicker}

<!--en:9cc0fb60-->
**AdamW**, $\hat{\mathbf{m}}_t$ ve $\hat{\mathbf{v}}_t$ tahminlerini yalnızca $\mathbf{g}_t$ veri kaybı gradyanından hesaplar ve $(1 - \eta\lambda)$ tekdüze çarpımsal küçültmesini doğrudan ağırlıklara uygular:

<!--en:cc222010-->
::: {.slide title="Bağlaşık ℓ₂ Ağırlık Matrislerini Çökertir; AdamW Eğitir"}

<!--en:009ce442-->
[λ = 0.1 Değerinde 1000 Adımlık Karşılaştırma]{.kicker}

<!--en:7dc766a7-->
- Özdeş başlangıç ağırlıklarından (başlangıç matris RMS değeri $= 0.0447$) $\eta = 3 \times 10^{-3}$ ve $\lambda = 0.1$ ile `TinyLM` modelinin $1{,}000$ adım eğitilmesi:
  - **Sönüm yok ($\lambda = 0$):** Son kayıp **$\approx 1.74$ nat**; matris RMS değeri $0.108\text{--}0.110$ düzeyine büyür.
  - **Ayrıştırılmış `AdamW` ($\lambda = 0.1$):** Son kayıp **$1.72\text{--}1.74$ nat**; matris RMS değeri $0.097\text{--}0.100$ aralığında sınırlanır.
  - **Bağlaşık `Adam + ℓ2` ($\lambda = 0.1$):** Matris RMS değerini $16\times$ küçülterek **$0.0027\text{--}0.0028$** düzeyine çökertir; iç temsilleri silerek modeli **$3.15\text{--}3.16$ nat** düzeyinde (tekli bayt sıklığı entropisi $3.18$) kilitler.

<!--en:0c147f33-->
::: {.slide title="AdamW Güncellemesinin Açılımı: τ = 1/(ηλ) Sönüm Zaman Ölçeği"}

<!--en:fee52234-->
[Güncellemelerin Üstel Hareketli Ortalaması Olarak Ağırlıklar]{.kicker}

<!--en:868cda0b-->
- **Normalleştirilmiş $\mathbf{u}_s = \frac{\hat{\mathbf{m}}_s}{\sqrt{\hat{\mathbf{v}}_s}+\epsilon}$ güncellemelerinin açılmış üstel hareketli ortalaması (Wang ve Aitchison, 2025):**
  $$\mathbf{x}_t = (1 - \eta\lambda)^t\,\mathbf{x}_0 - \eta\sum_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\,\mathbf{u}_s$$

<!--en:6e56b88b-->
- **Ağırlık sönümü zaman ölçeği:** $\tau = \frac{1}{\eta\lambda}$ adım ($\eta = 3 \times 10^{-3}, \lambda = 0.1$ değerlerinde $3{,}333$ adım).

<!--en:57162f92-->
- **Hiperparametre ayrıştırması:** $\eta$ taranırken adım başına küçülme oranı $s = \eta\lambda = 1/\tau$ değerini sabit tutun ($\lambda = s/\eta$).

<!--en:97489e78-->
::: {.slide title="Denge Ağırlık Normu ve Dönel Denge"}

<!--en:0c89e46d-->
[Kararlı Durum Ağırlık Dinamiği]{.kicker}

<!--en:05498d7d-->
- **Stokastik norm dengesi ($t \gtrsim 2\tau$):** $(1-\eta\lambda)x_t$ sönümünü birim RMS değerli $-\eta n_t$ adımlarıyla dengelemek şu sonucu verir:
  $$\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}}$$

<!--en:6f0e8879-->
- **$\lambda = 0$ açısal öğrenmeyi neden yavaşlatır:** Sönüm olmadığında $\text{RMS}(\mathbf{x}_t) \propto \eta\sqrt{t}$ rastgele yürüyüşle büyür ve ölçek değişmez LayerNorm alt katmanları boyunca göreli açısal adımı $1/\sqrt{t}$ hızında küçültür.

<!--en:1bac190d-->
- **Dönel denge (Kosson vd., 2024):** AdamW altında $\frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ katmanlar genelinde sabit kalır.

<!--en:b124f4ce-->
::: {.slide title="Ağırlık Sönümünden Muaf Parametreler ve Durum Belleği"}

<!--en:e0039170-->
[Parametre Grupları ve 16 Baytlık Ayak İzi]{.kicker}

<!--en:a1eb5ac6-->
- **Yalnızca 2B iç izdüşüm matrislerini sönümleyin (`TinyLM` parametrelerinin $90\%$ kadarı):** İlk muafiyet standarttır, ikincisi OLMo 2 yaklaşımını izler.
  - **1B ek girdileri ve LayerNorm ölçek/kaydırma vektörlerini muaf tutun ($\lambda = 0$):** LayerNorm kazançları öznitelik varyansını $1.0$ çevresinde doğrudan denetler; bunları sönümlemek aktivasyonları bozar.
  - **Belirteç ve konum gömmelerini muaf tutun ($\lambda = 0$):** Nadir belirteç satırları yalnızca örneklendiklerinde gradyan alır; bu yüzden her adımda uygulanan sönüm nadir gömmeleri çökertir ve sonraki LayerNorm gradyanlarını şişirir (OLMo 2, 2025).

<!--en:9a600dad-->
- **`float32` biçiminde parametre başına 16 bayt:** Ağırlık ($4\text{ B}$) $+$ Gradyan ($4\text{ B}$) $+$ AdamW durumu $\mathbf{m}, \mathbf{v}$ ($8\text{ B}$) $= 16\text{ B}$ ($1\text{B}$ parametreli bir model için yalnızca optimize edici durumu $8\text{ GB}$ tutar).

<!--en:c011b1f1-->
::: {.slide title="Kavram Kontrolü: Yanlılık Düzeltmesi, Zaman Ölçekleri ve VRAM"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:4ef5ca81-->
Anlayışınızı üç somut hesaplamayla sınayın:

<!--en:bf140907-->
1. **Eksik yanlılık düzeltmesi:** Adam'ı $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 10^{-3}$ ile yanlılık düzeltmesi *olmadan* çalıştırırsanız $t = 1$ adımındaki $|\Delta x_{1,i}|$ parametre güncellemesinin büyüklüğü düzeltilmiş Adam'a kıyasla ne olur?

<!--en:090372a6-->
2. **Zaman ölçeği ve göreli adım değişmezliği:** Bir çalıştırma $\eta = 3 \times 10^{-3}$ ve $\lambda = 0.5$ değerlerinde AdamW kullanıyor. Öğrenme oranını yarıya indirip ($\eta = 1.5 \times 10^{-3}$) ağırlık sönümünü iki katına çıkarırsanız ($\lambda = 1.0$), $\tau$ sönüm zaman ölçeği, denge ağırlık RMS değeri ve $\eta / \text{RMS}$ göreli açısal adımı nasıl değişir?

<!--en:14df45e0-->
3. **VRAM muhasebesi:** Ana ağırlıkları, gradyanları ve $(\mathbf{m}, \mathbf{v})$ durumunu `float32` biçiminde tutarak AdamW ile $7$ milyar parametreli bir Transformer eğitiyorsunuz. Aktivasyonlardan önce bu statik tamponlar kaç gigabayt yer kaplar?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:977d5435-->
1. Yanlılık düzeltmesi olmadan $|\Delta x_{1,i}| = \eta\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} = \eta\frac{0.1}{\sqrt{0.001}} \approx$ **$3.16\,\eta = 3.16 \times 10^{-3}$** olur (düzeltilmiş Adam'ın tam $\eta = 10^{-3}$ adım uzunluğundan $3.16\times$ daha büyük).

<!--en:692bef24-->
2. $\eta\lambda = 1.5 \times 10^{-3}$ değişmez kaldığından hem **$\tau = \frac{1}{\eta\lambda} \approx 667$ adımlık zaman ölçeği** hem de **$\sqrt{2\eta\lambda} \approx 0.055$ göreli açısal adımı** **değişmeden** kalır; buna karşılık $\sqrt{\eta/(2\lambda)}$ denge normu **yarıya iner** (ölçek değişmez LayerNorm alt katmanları bunu dikkate almaz).

<!--en:a16c6e5f-->
3. $16\text{ bytes/parameter}$ hesabıyla statik bellek $7 \times 10^9 \times 16\text{ B} =$ **$112\text{ GB}$** tutar; bunun **$56\text{ GB}$ ($50\%$)** kadarı $(\mathbf{m}, \mathbf{v})$ AdamW durumudur.

<!--en:08a2fded-->
::: {.slide title="Özet: Uyarlamalı Koordinat Yöntemleri ve AdamW"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:4d246ed8-->
| Optimize edici / kavram | Matematiksel güncelleme / değişmez | Bellek ve zaman ölçeği | Derin öğrenmedeki rolü |

<!--en:4cda9446-->
| **AdaGrad** | $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,\; \Delta\mathbf{x}_t = -\frac{\eta}{\sqrt{\mathbf{s}_t+\epsilon}}\odot\mathbf{g}_t$ | $1$ tampon ($4\text{ B}$/param); adım $O(t^{-1/2})$ hızında azalır | Seyrek dışbükey öznitelikler; dışbükey olmayan derin ağlarda duraklar |

<!--en:94c79ca8-->
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | $1$ tampon; ölçek penceresi $\tau_2 = \frac{1}{1-\beta_2}$ | Sıfırlanmayan uyarlamalı adımlar; momentum ve yanlılık düzeltmesi yoktur |

<!--en:4d3c4bd8-->
| **Adam** | $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t},\; \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t},\; \Delta\mathbf{x}_t = -\eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | $2$ tampon ($8\text{ B}$/param); $\tau_1 = 10, \tau_2 = 1{,}000$ | Köşegen yeniden ölçeklemeye değişmez; $40\times$ katman gradyan farkını eşitler |

<!--en:38b6f7c4-->
| **AdamW** | $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | Sönüm zaman ölçeği $\tau = \frac{1}{\eta\lambda}$ | $\sqrt{\hat{v}_t}$ ölçeklemesini atlar; yalnızca 2B ağırlık matrislerini sönümler |

<!--en:b1d54e68-->
| **Denge normu** | $\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}},\quad \frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ | $\sim 2\tau = \frac{2}{\eta\lambda}$ adım sonra yerleşir | $\sqrt{t}$ ağırlık büyümesini ve $1/\sqrt{t}$ etkin öğrenme oranı azalmasını önler |
