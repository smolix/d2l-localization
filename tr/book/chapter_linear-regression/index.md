<!--en:a44c40a3-->
# Doğrusal Regresyon

<!--en:6c9e1436-->
*Regresyon*, hedefin ayrık bir kategori yerine anlamlı bir sayı olduğu her durumda nicel tahminin temel taşıdır: bir evin satış fiyatını taban alanı ve yaşından tahmin etmek, bir hastanın hastanede kalış süresini yaşamsal bulgulardan öngörmek ya da gelecek çeyreğin elektrik talebini kestirmek gibi. Aynı zamanda derin öğrenme için ideal bir deneme sahasıdır. Sinir ağı eğitiminin hemen her bileşeni (parametreli ileri geçişler, maksimum olabilirliğe dayalı kayıp fonksiyonları, mini yığınlı stokastik gradyan inişi, yeniden kullanılabilir eğitim düzenekleri, genelleme tanılamaları ve ağırlık normu düzenlileştirmesi) en yalın ve en saydam biçimiyle zaten *doğrusal regresyonda* karşımıza çıkar.

<!--en:6749e303-->
:numref:`sec_linear_regression` içinde afin modeli ve karesel hata kaybını formüle ederek başlıyor, problemi hem dik izdüşüm yoluyla kapalı biçimde hem de mini yığınlı stokastik gradyan inişi (SGD) yoluyla yinelemeli olarak çözüyor ve karesel kaybı Gauss maksimum olabilirliğiyle ilişkilendiriyoruz. Gerçek verilere dokunmadan önce :numref:`sec_synthetic-regression-data`, bilinen gerçek $(\mathbf{w}^*, b^*)$ parametrelerine ve $\sigma$ gürültü düzeyine sahip yapay bir kıyaslama veri kümesi kurarak kodumuzu sınayacağımız kesin bir hedef sunar. İzleyen üç bölüm eğitim işlem hattını aşama aşama inşa eder: önce ham tensörlerden ve otomatik türev almadan (:numref:`sec_linear_scratch`), ardından kitabın geri kalanına güç veren yeniden kullanılabilir `Module`, `DataModule` ve `Trainer` sınıflarına ayrıştırarak (:numref:`sec_oo-design`) ve son olarak üst düzey çerçeve katmanları ve optimize edicileriyle birkaç satırda ifade ederek (:numref:`sec_linear_concise`).

<!--en:210521c9-->
Eğitim verisine uyum sağlamak problemin yalnızca yarısıdır. Polinom eğri uydurmayı kullanan :numref:`sec_generalization_basics` eğitim hatasını genelleme hatasından ayırır, beklenen test hatasını karesel yanlılık, varyans ve gürültüye ayrıştırır ve doğrulama ayrımları ile $K$ katlı çapraz doğrulamanın test verisine hiç bakmadan model karmaşıklığını nasıl seçtiğini gösterir. Son olarak :numref:`sec_weight_decay`, karesel bir $\ell_2$ cezası ekleyerek yüksek boyutlarda aşırı öğrenmeyi dizginler ve ağırlık sönümünün eğitim girdilerinin zayıf belirlediği doğrultuları seçici biçimde nasıl küçülttüğünü ortaya koyar.

<!--en:19c19f7b-->
Regresyon için doğrusal sinir ağları<br>
**afin modeller · karesel kayıp · normal denklemler · mini yığınlı SGD · genelleme · ağırlık sönümü**

<!--en:a5fce629-->
::: {.slide title="Doğrusal Regresyon Minyatür Derin Öğrenmedir"}

<!--en:678b9332-->
[Deneme Sahası]{.kicker}

<!--en:2a45b287-->
- **Parametreli ileri geçiş ve kayıp:** $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ ile tahmin yapın ve uyumsuzluğu Gauss maksimum olabilirliğine dayanan $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ ile puanlayın.

<!--en:ade204c0-->
- **Tam kapalı biçim ve ölçeklenebilir yineleme:** $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ normal denklemleri $\mathbf{y}$ vektörünü $O(nd^2 + d^3)$ işlemle dik izdüşürürken mini yığınlı SGD adım başına $O(|\mathcal{B}|d)$ maliyetle güncelleme yapar.

<!--en:03fa90b0-->
- **Yinelenen iki başarısızlık kipi:** Sessiz bir şekil hatası ($(32,) - (32, 1) \to 32 \times 32$) yine de kaybı düşürür ve 20 gürültülü noktayı ara değerleyen yüksek dereceli bir polinom yeni verilerde başarısız olur.

<!--en:536c67b9-->
::: {.slide title="İlk İlkelerden Yeniden Kullanılabilir Eğitim İşlem Hattına"}

<!--en:c7d201c1-->
[Mimari Yol Haritası]{.kicker}

<!--en:4004a8f2-->
- **Kuram ve yapay kâhin:** Afin modeli, karesel kaybı, normal denklemleri ve mini yığınlı SGD yöntemini formüle edin; ardından bilinen gerçek $(\mathbf{w}^*, b^*)$ değerlerine ve $\sigma^2/2$ gürültü tabanına karşı doğrulayın.

<!--en:ecdd1c6c-->
- **Üç gerçekleştirim katmanı:** Tensör otomatik türev döngüsünü sıfırdan kurun, `Module` / `DataModule` / `Trainer` sınıflarına ayrıştırın ve çerçevenin yoğun katmanlarıyla optimize edicilerini devreye alın.

<!--en:6686eb27-->
- **Genelleme ve ağırlık sönümü:** Yanlılık–varyans ve $K$ katlı çapraz doğrulamayla eksik öğrenme ile aşırı öğrenmeyi tanılayın; eşdoğrusal gürültüyü $\ell_2$ sırt küçültmesiyle sönümleyin.

<!--en:5b6075a6-->
::: {.slide title="Bölüm Boyunca Somut Sürekli Kıyaslamalar"}

<!--en:418d9f93-->
[Nicel Dayanaklar]{.kicker}

<!--en:acad204f-->
- **İzdüşüm ve yapay test düzeneği:** $(0,1),(1,1),(2,0)$ üzerindeki 3 noktalı doğru $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$ ile $\hat{\mathbf{w}} = (7/6, -1/2)^\top$ verir; $n = 1{,}000$ örnekte $\mathbf{w}^* = (2, -3.4)^\top, b^* = 4.2, \sigma = 0.01$ ile kayıp $16.6$ düzeyinden $\sigma^2/2 = 5 \times 10^{-5}$ tabanına düşer.

<!--en:f8c01af4-->
- **Polinom eğri uydurma ($n = 20$):** Kübik bir eğrinin gürültülü örnekleri ($\sigma = 0.1$): derece $1$ eksik öğrenir, derece $3$ tam $\sigma^2 = 0.01$ tabanını yakalar, derece $19$ patlar.

<!--en:7d373300-->
- **Yüksek boyutlu ridge regresyonu ($d = 200, n = 300$):** Önsel ceza $\lambda = \sigma^2/(n\tau^2) = 1/3$, etkin parametre sayısını $\operatorname{df} \approx 127$ düzeyine küçültür.

<!--en:5ce72ec9-->
::: {.slide title="Eksiksiz Gözetimli Öğrenme Döngüsü"}

<!--en:33b69155-->
[Uçtan Uca Bakış]{.kicker}

<!--en:061cdd10-->
Bu kitabın geri kalanındaki her model, çok katmanlı algılayıcılardan Transformer mimarilerine kadar, bu bölümde kurduğumuz işlem hattını bire bir yeniden kullanır:

<!--en:9797c31e-->
- **İleri geçiş ve kayıp (`Module`):** $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$ mini yığın girdilerini $\hat{\mathbf{y}}$ tahminlerine eşleyin ve cezalı görgül kaybı $L_{\mathcal{B}}(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ hesaplayın.

<!--en:b3aa3992-->
- **Geri geçiş ve güncelleme (`Trainer`):** Ters kip otomatik türev almayla $L_{\mathcal{B}}$ türevini alın ve parametreleri $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$ ile güncelleyin.

<!--en:40a2f71b-->
- **Doğrulama ve seçim (`DataModule`):** Test verisi sızdırmadan $(\eta, |\mathcal{B}|, \lambda)$ hiperparametrelerini ayarlamak için her dönem sonunda ayrılmış küme riskini izleyin.

<!--en:462821b0-->
Bir sinir ağı olarak bakıldığında doğrusal regresyon, $d$ girdili ve $1$ doğrusal çıktı nöronlu tek bir tam bağlı katmandır.
