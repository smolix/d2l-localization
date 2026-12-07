<!--en:321a9f76-->
# Otomatik Türev Alma

<!--en:c6fa9d57-->
:numref:`sec_calculus` içinde iki parametreli doğru modelimizin $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r}) = (2, 4)$ gradyanını elle türetmek kolaydı; oysa bunu düzinelerce katman ve milyarlarca parametre boyunca yapmak olanaksız olurdu. Modern derin öğrenme çerçeveleri bu işlemi *otomatik türev alma* (*autograd*) yoluyla otomatikleştirir: bir program skaler bir kaybı hesaplarken çerçeve temel işlemleri bir *hesaplama çizgesi* içine kaydeder ve zincir kuralını mekanik olarak uygulamak üzere bu çizgeyi tersten dolaşır (*geri yayılım*). Dikkat çekici biçimde, bir modelin iki parametresi de olsa bir milyar parametresi de olsa tek bir geri tarama *tüm* parametrelere göre tam gradyanı ileri geçiş maliyetinin yalnızca küçük bir sabit katı bedelle hesaplar.

<!--en:cf8ffdd8-->
## Gradyanları Hesaplama

<!--en:9a7f0043-->
### İleri Geçiş

<!--en:e1a73137-->
İlk olarak :numref:`sec_calculus` içindeki $\mathbf{w} = (1, 0)$ noktasında değerlendirilen $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ doğru modelini çerçeve tensörlerini kullanarak ve yalnızca ileri geçişi yazarak kuruyoruz:

<!--en:24a843c5-->
İşlemleri kaydetmek ve ara aktivasyonları saklamak bellek tükettiğinden, çerçeve yalnızca gradyan için açıkça işaretlenmiş parametrelere bağlı işlemleri izler.

<!--en:85210098-->
`w.attach_grad()` çağrısı `w` parametresini gradyan izleme için işaretler ve `w.grad` gradyan tamponunu (sıfırlarla ilklenmiş olarak) ayırır:

<!--en:4291d98a-->
`w.requires_grad_(True)` çağrısı `w` tensörünü yerinde işaretler; böylece PyTorch `w` içeren işlemleri izler ve elde edilen gradyanı `w.grad` içinde saklar:

<!--en:c7aea1f1-->
`w` tensörünü `tf.Variable` içine sarmak onu gradyan bantlarının otomatik olarak izlediği eğitilebilir bir parametre olarak işaretler:

<!--en:117f3d1f-->
Şimdi MXNet'in `w` ile `L` arasındaki işlemleri kaydetmesi için `L = loss(w)` ifadesini bir `with autograd.record():` bloğu içinde değerlendiriyoruz:

<!--en:5a5f91b6-->
Şimdi `L = loss(w)` ifadesini değerlendiriyoruz; PyTorch `w` ile `L` arasındaki işlem dizisini otomatik olarak kaydeder:

<!--en:9c74c5e4-->
Şimdi TensorFlow'un `w` ile `L` arasındaki işlemleri `t` bandına kaydetmesi için `L = loss(w)` ifadesini bir `with tf.GradientTape() as t:` bloğu içinde değerlendiriyoruz:

<!--en:26ef09db-->
JAX tamamen fonksiyonel bir yaklaşım benimser: diziler değişebilir gradyan tamponları taşımaz; bu nedenle `loss(w)` ifadesini tek başına değerlendirmek sıradan dizi aritmetiği çalıştırır ve `1.0` döndürür. Bunun yerine aşağıda türev aldığımızda `jax.grad(loss)` ifadesi `loss` fonksiyonunu izleyecektir:

<!--en:5bee0d8c-->
Hesaplama çizgesindeki son işlemi kaydeden `L` üzerindeki `grad_fn=<SumBackward0>` özniteliğine dikkat edin.

<!--en:1dbba45a-->
Kaydedilen iz :numref:`fig_autograd_graph` içinde gösterilen *hesaplama çizgesini* oluşturur ve kaybı dört ilkel işleme ayırır: $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$, $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$, $\mathbf{s} = \mathbf{r} \odot \mathbf{r}$ ve $L = \sum_i s_i$.

<!--en:77e38cac-->
![$\mathbf{w} = (1, 0)$ noktasında $L = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ kaybının hesaplama çizgesi; $\mathbf{w}$ ve ondan hesaplanan her değer için birer düğüm bulunur, $\mathbf{X}$ ve $\mathbf{y}$ sabitleri çizilmemiştir ve $\mathbf{r} \odot \mathbf{r}$ eleman bazında karedir. Her düğüm kendi değerini (siyah değer) ve $L$ kaybının ona göre gradyanını (kırmızı) gösterir. İleri geçiş (mavi yön) soldan sağa çalışır; geri geçiş (kırmızı) $L$ noktasında $1$ değerinden başlar ve sağdan sola doğru her işlemin yerel kuralını uygular.](../img/autograd-comp-graph.svg)

<!--en:e2e02f72-->
### Geri Geçiş

<!--en:cab06b1c-->
Geri geçişi tetiklemek, duyarlılıkları çıktıdaki $\partial L/\partial L = 1$ değerinden başlayarak her düğümün yerel türev kuralı üzerinden $\mathbf{w}$ parametresine doğru geriye yayar ve

<!--en:687852ac-->
$(2, 4)$ sonucunu yeniden üretir:

<!--en:1da3ec35-->
`L.backward()` geri geçişi çalıştırır ve gradyanı `w.grad` içinde saklar.

<!--en:d81950c1-->
`t.gradient(L, w)`, `t` bandından `L` kaybının `w` parametresine göre gradyanını hesaplar.

<!--en:2e8dce24-->
`jax.grad(loss)(w)` gradyan fonksiyonunu `w` noktasında değerlendirir.

<!--en:dfdf2445-->
Yerel geri kurallar ileri geçişten gelen ara aktivasyonlara ($\mathbf{r}$ ve $\mathbf{X}$ gibi) ihtiyaç duyduğundan, eğitim çıkarıma kıyasla çok daha fazla bellek tüketir (:numref:`fig_autograd_memory`).

<!--en:67689383-->
![Çıktıları $\mathbf{h}_1, \ldots, \mathbf{h}_4$ olan dört katman boyunca yapılan bir ileri geçiş sırasındaki bellek kullanımı. (a) Gradyanlar izlendiğinde geri geçiş (kırmızı) ihtiyaç duyacağı için her çıktı bellekte tutulur. (b) Çıkarım sırasında olduğu gibi gradyanlar izlenmediğinde ise bir çıktı sonraki katman onu kullanır kullanmaz serbest bırakılabilir.](../img/autograd-activation-memory.svg)

<!--en:5bafdc1d-->
### Tekrarlanan Geri Geçişler

<!--en:2fe9e585-->
Aynı $\mathbf{w}$ parametre vektöründe gradyanı ikinci kez değerlendirdiğimizde ne olur?

<!--en:3a89e956-->
`jax.grad(loss)(w)` her çağrıda yeni bir dizi döndüren ve `w` üzerinde hiçbir durum saklamayan saf bir fonksiyon olduğundan, tekrar tekrar çağrılması yan etki olmaksızın her zaman `(2, 4)` döndürür; mikro yığınlar boyunca gradyan biriktirmek için döndürülen dizileri açıkça toplamanız yeterlidir.

<!--en:93959838-->
MXNet varsayılan olarak her yeni geri geçişte `w.grad` üzerine yazar ve yeniden `(2, 4)` döndürür.

<!--en:8515fec6-->
PyTorch ortamında `w.grad` değeri `(4, 8)` olur; çünkü PyTorch varsayılan olarak her yeni gradyanı `w.grad` içine *ekler*, bu da mikro yığınlar veya birden çok kayıp terimi boyunca gradyanları toplamayı kolaylaştırır. Standart bir eğitim döngüsünde bir sonraki adımdan önce tamponu her zaman `w.grad.zero_()` ile sıfırlayın.

<!--en:1a4fd689-->
`t.gradient(L, w)`, `w` üzerinde durum saklamadan yeni bir tensör döndürür ve yeniden `(2, 4)` verir; mikro yığınlar boyunca gradyan biriktirmek için döndürülen tensörleri açıkça toplayın.

<!--en:ea810815-->
### Vektör Değerli Fonksiyonlar

<!--en:685fbefd-->
Bir işlem $n$ girdili $\mathbf{x} \in \mathbb{R}^n$ vektöründen $m \times n$ boyutlu Jacobi matrisi $\mathbf{J}$ ile $m$ çıktılı $\mathbf{u} \in \mathbb{R}^m$ vektörünü ürettiğinde, bir $\mathbf{v} \in \mathbb{R}^m$ ağırlık vektörüyle tohumlanan geri geçiş $\mathbf{J}$ matrisini bellekte açıkça kurmadan devrik *vektör-Jacobi çarpımını* $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{x}}(\mathbf{v}^\top \mathbf{u})$ hesaplar. Örnek bazındaki karesel hatalar $(r_1^2, r_2^2, r_3^2)$ üzerine $\mathbf{v} = \mathbf{1}$ geçirmek bu hataların toplamının türevini alır:

<!--en:012c6d66-->
`losses.backward(v)` çağrısı $\mathbf{v}$ vektörünü kabul eder (verilmezse varsayılan olarak $\mathbf{1}$ alır).

<!--en:6202f257-->
Skaler olmayan bir tensör üzerinde `backward()` çağırmak, `gradient=torch.ones(3)` aracılığıyla $\mathbf{v}$ vektörünün açıkça geçirilmesini gerektirir (`losses.sum().backward()` ile eşdeğerdir).

<!--en:c8b5621d-->
`t.gradient`, `output_gradients` üzerinden $\mathbf{v}$ vektörünü kabul eder (verilmezse varsayılan olarak $\mathbf{1}$ alır).

<!--en:56f63dc5-->
`jax.vjp(losses, w)` ileri geçiş değerini ve $\mathbf{v}$ vektörünü $(\mathbf{J}^\top\mathbf{v},)$ demetine eşleyen bir fonksiyonu döndürür.

<!--en:f5d36c16-->
## Çizgeyi Denetleme

<!--en:5054076c-->
### Değerleri Ayırma

<!--en:a12480a2-->
Bir tensörü *ayırmak* (detaching), aynı sayısal değerlere sahip fakat hesaplama çizgesindeki atalarıyla hiçbir bağlantısı olmayan bir görünüm veya kopya oluşturur; böylece geri yayılım onu bir sabit olarak ele alır. $\mathbf{x} = (0, 1, 2, 3)$ üzerinde $u = x^2$ ve $z = u x$ ifadelerini düşünün (:numref:`fig_autograd_detach`): $u$ bağlı olduğunda gradyan her iki yol boyunca akarak $\partial z/\partial x = 3x^2$ verir; $u$ ayrılıp $c$ yapıldığında ise $z = c x$ ifadesinin türevini almak $c$ değerini sabit kabul eder ve $\partial z/\partial x = c = x^2$ sonucunu verir (derin Q-öğrenmede olduğu gibi bir ağ kendi önyükleme hedefini hesapladığında bu vazgeçilmezdir, :numref:`sec_dqn`).

<!--en:1fe60a00-->
![$u = x^2$ ile $z = ux$ çarpımının (a) bağlı ve (b) ayrılmış durumu. Mavi oklar ileri geçiş işlemleridir; kırmızı oklar çarptığı yerel türevlerle etiketlenmiş geri geçişi gösterir. $u$ değişkenini ayırmak aynı değere sahip ve $x$ ile bağlantısı olmayan bir $c$ sabiti oluşturur.](../img/autograd-detach.svg)

<!--en:d370327f-->
`u.detach()`, `u` tensörünün değerlerini paylaşan ancak geçmişinden arındırılmış bir tensör döndürür.

<!--en:eded9e78-->
`tf.stop_gradient(u)`, geri yönlü gradyanları engellerken `u` değerini ileriye aktarır.

<!--en:6537b7d4-->
`jax.lax.stop_gradient(u)`, türevi alınan bir fonksiyon içinde gradyanları engeller.

<!--en:7d9d00fd-->
Buna karşılık `u` tensörünü ayırmadan doğrudan `z = u * x` hesaplarsak geri yayılım $z = x^3$ çarpımının her iki çarpanı üzerinden akar ve $\partial z / \partial x = 3x^2 = (0, 3, 12, 27)$ döndürür:

<!--en:0b77f7b8-->
### Gradyan İzlemeyi Devre Dışı Bırakma

<!--en:44c4d108-->
Doğrulama, çıkarım veya $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$ parametre güncellemeleri sırasında bu işlemlerin kayıp çizgesine kaydedilmemesi için gradyan izlemeyi devre dışı bırakırız:

<!--en:c6ef6e53-->
`autograd.record()` dışındaki kod kaydedilmeden çalışır; `w[:] = ...` ifadesi `w.grad` tamponunu koruyarak `w` tensörünü yerinde günceller.

<!--en:3e99d3fa-->
`with torch.no_grad():` izlemeyi devre dışı bırakır (`requires_grad=True` olan bir yaprak tensörü yerinde değiştirirken zorunludur).

<!--en:8f5847ed-->
`tf.GradientTape` dışındaki kod kaydedilmeden çalışır; `w.assign_sub(...)` ifadesi `w` değişkenini yerinde günceller.

<!--en:fd254edc-->
`jax.grad` dışında dizi aritmetiği izlenmeden çalışır.

<!--en:9fa8f97b-->
:numref:`sec_calculus` içinde olduğu gibi, $\eta = 0.1$ ile tek bir adım $\mathbf{w}$ vektörünü $(1, 0)$ noktasından $(0.8, -0.4)$ noktasına taşır ve kaybı $1$ değerinden $0.4$ değerine düşürür.

<!--en:cde7bea8-->
## Programların Türevini Alma

<!--en:08cc83c2-->
### Akış Denetimi

<!--en:6a4c84b4-->
Autograd, verilen bir girdi üzerinde *fiilen yürütülen* temel işlemler dizisini kaydettiği için veriye bağlı `while` döngüleri ve `if`/`else` dallanmaları içeren Python fonksiyonlarının türevini doğrudan alır:

<!--en:874ee0de-->
Sıfırdan farklı herhangi bir $a$ skaleri için ($a = 0$ noktasında `while` döngüsü hiçbir zaman sonlanmazdı), `f(a)` sabit sayıda $2$ (ve olası bir $100$) ile çarpma dizisi uygular; dolayısıyla `f(a) = k * a` yerel eğimi $k = f(a)/a$ olan parçalı doğrusal bir fonksiyondur (:numref:`fig_autograd_dynamic`). Özel olarak, $a = 0.3$ değeri $12$ kez iki katına çıkarak $0.3 \times 2^{12} = 1228.8 \ge 1000$ değerine ulaşır ve pozitif dalı izler ($k = 2^{12} = 4096$); buna karşılık $a = -0.75$ değeri $11$ kez iki katına çıkarak $-1536$ olur ve `else` dalını izler ($k = 100 \times 2^{11} = 204{,}800$). Autograd her iki eğimi de tam olarak bulur:

<!--en:a609f90f-->
![İki girdi için `f` fonksiyonunun kaydettiği çizgeler. $a = 0.3$ için `f` fonksiyonu $a$ değerini $12$ kez iki katına çıkarır ve birinci dal çalışır; $a = -0.75$ için $a$ değerini $11$ kez iki katına çıkarır ve ikinci dal çalışır. Her çizge kendine özgü eğimiyle $a$ cinsinden doğrusaldır.](../img/autograd-dynamic.svg)

<!--en:d983e5f5-->
Autograd mekanizmasının soyut matematiksel fonksiyonun değil, *yürütülen izin* türevini aldığını unutmayın: döngü sayısının sıçradığı bir eşik noktasında $f(a)$ süreksizdir, ancak autograd hangi dal çalıştıysa onun eğimini döndürür.

<!--en:8dcc7309-->
## İleri ve Ters Kip

<!--en:ec4a3859-->
$m \times n$ boyutlu Jacobi matrisi $\mathbf{J}$ olan bir $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^m$ dönüşümü için zincir kuralı her iki yönde de işletilebilir (:numref:`fig_autograd_fwd_rev`; bkz. :citet:`Wengert.1964,Linnainmaa.1970` ve :numref:`sec_mdl-matrix-calculus-autodiff`):

<!--en:2a33f32d-->
* **Ters kip (vektör-Jacobi çarpımı, VJP):** Çıktılarda $\mathbf{v} \in \mathbb{R}^m$ ile tohumlanan bir geri tarama $\mathbf{J}^\top \mathbf{v}$ çarpımını hesaplar; $j^\textrm{th}$ standart taban vektörü $\mathbf{v} = \mathbf{e}_j$ ile tohumlamak $\mathbf{J}$ matrisinin $j$. satırını çıkarır (tam Jacobi matrisi için $m$ tarama).

<!--en:66ded8ad-->
* **İleri kip (Jacobi-vektör çarpımı, JVP):** Girdilerde bir $\mathbf{d} \in \mathbb{R}^n$ teğetiyle tohumlanan bir ileri tarama, $\mathbf{J}\mathbf{d}$ çarpımını hesaplamak üzere türevleri değerlerle birlikte ileriye yayar; $\mathbf{d} = \mathbf{e}_i$ ile tohumlamak $\mathbf{J}$ matrisinin $i$. sütununu çıkarır (sabit $2\times$ bellek ek yüküyle tam Jacobi matrisi için $n$ tarama).

<!--en:ffb242db-->
![$n$ girdili ve $m$ çıktılı bir fonksiyonun $m \times n$ boyutlu Jacobi matrisi $\mathbf{J}$ için iki doldurma yolu: (a) ileri kip, toplamda $n$ tarama; (b) ters kip, toplamda $m$ tarama.](../img/autograd-fwd-vs-rev.svg)

<!--en:0a96d980-->
MXNet yalnızca ters kip otomatik türev almayı gerçekleştirir.

<!--en:2511c0e9-->
PyTorch; `torch.func.vjp`, `torch.func.jvp`, `torch.func.jacrev` ve `torch.func.jacfwd` fonksiyonlarını sunar.

<!--en:34a5499e-->
TensorFlow, `GradientTape.jacobian` (ters kip) ve `tf.autodiff.ForwardAccumulator` (ileri kip) araçlarını sunar.

<!--en:911ee726-->
JAX; `jax.vjp`, `jax.jvp`, `jax.jacrev` ve `jax.jacfwd` fonksiyonlarını sunar.

<!--en:1621c5cb-->
Skaler bir kayıp fonksiyonunun $m = 1$ çıktısı ve $n$ parametresi vardır; dolayısıyla Jacobi matrisi tek bir $\nabla_{\mathbf{w}} L^\top$ satırından oluşur. Ters kip (*geri yayılım*) gradyanın tüm $n$ bileşenini *tek bir taramada* hesaplarken ileri kip $n$ tarama gerektirir; bu durum derin ağların eğitiminde neden evrensel olarak ters kipin kullanıldığını açıklar.

<!--en:30ac03ff-->
## Özet

<!--en:5af680dd-->
Otomatik türev alma, bir ileri geçişin temel işlemlerini bir hesaplama çizgesine izler ve tam gradyanları hesaplamak için yerel türev kurallarını tersten uygulayarak elle yazılmış türev koduna gerek kalmadan doğru modelimizde $\nabla_{\mathbf{w}} L = (2, 4)$ sonucunu yeniden üretir. Bir ara değeri ayırmak onun geçmişini kopararak geri yayılımın onu sabit gibi görmesini sağlarken, gradyan izlemeyi devre dışı bırakmak parametre güncellemelerini ve çıkarım değerlendirmelerini çizgenin dışında tutar ve ileri aktivasyonların önbelleğe alınmasını önler. Çizge verilen bir girdi üzerinde fiilen yürütülen işlemleri kaydettiği için autograd, Python döngüleri ve koşullu ifadeleri üzerinden sorunsuzca türev alır. Son olarak bir ileri kip taraması $\mathbf{J}\mathbf{d}$ Jacobi-vektör çarpımını (taban tohumu başına bir sütun), bir ters kip taraması ise $\mathbf{J}^\top\mathbf{v}$ vektör-Jacobi çarpımını (taban tohumu başına bir satır) hesaplar; böylece skaler bir kayıp ($m = 1$) için tek bir geri tarama $n$ parametreli gradyanın tamamını verir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:46543801-->
1. [code] **Ayrılmış ara değerler.** `u = x * x` ve `c = u.detach()` olsun; `z = c * c`, `z = u * c` ve `z = u * u` ifadelerini ele alın. Her `z` için bir `autograd.record()` kapsamı içinde `u`, `c` ve `z` değerlerini baştan hesaplayın ve `z.backward()` çağrısı yapın. Herhangi bir kod çalıştırmadan önce elde edilen `x.grad` dahil olmak üzere her çağrının sonucunu tahmin edin. Tahminlerinizi kontrol edin ve `z = u * c` ile `z = u * u` gradyanları arasındaki oranı açıklayın.

<!--en:5ee70aef-->
2. [code] **Elle parametre güncellemeleri.** Bu bölümdeki gradyan adımını `w[:] = w - 0.1 * w.grad` yerine `w = w - 0.1 * w.grad` olarak uygulayın ve `w.grad` değerini inceleyin. Yeniden bağlamanın `attach_grad` tarafından ayrılan tampona ne yaptığını açıklayın, kaydedilen ikinci bir ileri geçişin ardından yapılan `backward` çağrısının ne yapacağını tahmin edin ve kontrol edin.

<!--en:ba97f06b-->
1. [code] **Ayrılmış ara değerler.** `u = x * x` ve `c = u.detach()` olsun; `z = c * c`, `z = u * c` ve `z = u * u` ifadelerini ele alın. Her `z` için `u` ve `c` değerlerini yeniden hesaplayın, `x.grad` tamponunu sıfırlayın ve `z` elemanlarının toplamı üzerinde `backward` çağrısı yapın. Herhangi bir kod çalıştırmadan önce elde edilen `x.grad` dahil olmak üzere her çağrının sonucunu tahmin edin. Tahminlerinizi kontrol edin ve `z = u * c` ile `z = u * u` gradyanları arasındaki oranı açıklayın.

<!--en:70f8818c-->
2. [code] **Elle parametre güncellemeleri.** Bu bölümdeki gradyan adımını `torch.no_grad()` dışında `w = w - 0.1 * w.grad` olarak uygulayın ve `w.requires_grad`, `w.grad_fn`, `w.is_leaf` ile `w.grad` özniteliklerini inceleyin. Güncellemenin çizgeye ne yaptığını açıklayın, ikinci bir ileri ve geri geçişin `w.grad` içinde ne bırakacağını tahmin edin ve kontrol edin.

<!--en:145bfcd7-->
1. [code] **Ayrılmış ara değerler.** Kalıcı bir `tf.GradientTape` `t` bandı içinde `u = x * x` ve `c = tf.stop_gradient(u)` olsun. Herhangi bir kod çalıştırmadan önce hepsi `t` içinde hesaplanan `z = c * c`, `z = u * c` ve `z = u * u` ifadelerinin her biri için `t.gradient(z, x)` sonucunu tahmin edin. Tahminlerinizi kontrol edin ve `z = u * c` ile `z = u * u` sonuçları arasındaki oranı açıklayın.

<!--en:93468bd7-->
2. [code] **Elle parametre güncellemeleri.** Bu bölümdeki gradyan adımını `assign_sub` yerine, `g` bant tarafından döndürülen gradyan olmak üzere `w = w - 0.1 * g` olarak uygulayın ve `type(w)` sonucunu inceleyin. Yeni bir bant altında yapılacak ikinci bir ileri geçiş için `gradient` çağrısının ne döndüreceğini tahmin edin, kontrol edin ve bir eğitim döngüsünün değişkenleri neden `assign_sub` ile güncellediğini açıklayın.

<!--en:d8691d1d-->
1. [code] **Ayrılmış ara değerler.** `u = x * x` ve `c = jax.lax.stop_gradient(u)` hesaplayıp sırasıyla `c * c`, `u * c` ve `u * u` döndüren, `x` bağlı üç fonksiyon yazın. Herhangi bir kod çalıştırmadan önce her sonucun elemanları toplamının `x` değişkenine göre gradyanını tahmin edin. Tahminlerinizi `jax.grad` ile kontrol edin ve `u * c` ile `u * u` sonuçları arasındaki oranı açıklayın.

<!--en:8f79c6d8-->
2. [code] **Elle parametre güncellemeleri.** `w = jnp.arange(4.0)` ve kapsayan faaliyet alanından `w` dizisini okuyan `g = lambda x: (w * x).sum()` olsun. `jax.grad(g)(x)` değerini tahmin edin, kontrol edin ve `jax.grad` dönüşümünün hangi diziye göre türev aldığını belirtin. Ardından `jax.grad` dönüşümünün `(w * x).sum()` ifadesinin `w` dizisine göre gradyanını döndürmesi için `g` fonksiyonunu yeniden yazın, bunu 0.1 öğrenme oranıyla `w` üzerinde tek bir güncelleme yapmak için kullanın ve bunun bir JAX eğitim döngüsünün parametreleri kayıp fonksiyonuna nasıl geçirmesi gerektiği açısından ne anlama geldiğini açıklayın.

<!--en:48f06460-->
3. [code] **Skaler girdiden vektör girdiye.** :numref:`subsec_autograd_control_flow` içinde tanımlanan `f` fonksiyonunun skaler `a` girdisini 5 uzunluğunda rastgele bir vektörle değiştirin ve `fa = f(a)` elemanları toplamının `a` vektörüne göre türevini alın.
    1. `f(a)` ifadesini `a` cinsinden yazın; `a` noktasında `f` fonksiyonunun Jacobi matrisini ve `fa` elemanları toplamının gradyanını verin.
    1. Bu gradyanı otomatik türev almayla hesaplayın ve eleman bazında hâlâ `fa / a` değerine eşit olup olmadığını kontrol edin.
    1. `f` fonksiyonunun sıçrama yaptığı `a` girdileri kümesini betimleyin. Bu kümenin hangi kısmının skaler bir girdi için karşılığı yoktur?

<!--en:8a45abd7-->
1. [code] **Programlar ve fonksiyonlar.** Otomatik türev alma, programın hesapladığı soyut fonksiyonun değil, programın yürüttüğü işlemlerin türevini alır.
    1. $|x|$ ve $\sqrt{x^2}$ fonksiyonları birbirine eşittir. Çerçevenin mutlak değer ve karekök işlemlerini kullanarak otomatik türev almayla her ikisinin de $x = 0$ noktasındaki türevini hesaplayın. Her iki sonucu da ilgili işlemlerin yerel türevlerinden yola çıkarak açıklayın. İki fonksiyonun da $0$ noktasında türevi yoktur; eğitim sırasında iki sonuçtan hangisi daha çok zarar verir ve neden?
    1. Her $x$ girdisi için $x^2$ döndüren fakat $x = 0$ noktasındaki otomatik türevi $0$ yerine $1$ olan bir program yazın. Otomatik türev almanın aradaki farkı neden saptayamadığını açıklayın.

<!--en:7827b2eb-->
1. **İkinci mertebe türevlerin maliyeti.** ● :numref:`subsec_autograd_fwd_rev` içindeki sayma argümanı, $n$ parametreli skaler bir kaybın gradyan maliyetini bir geri tarama olarak belirler. Fonksiyon değerlendirmesi cinsinden tam Hesse matrisinin (ikinci türevlerden oluşan $n \times n$ matris) maliyetini ve tek bir Hesse-vektör çarpımının maliyetini tahmin etmek için aynı argümanı kullanın. İki maliyet arasındaki farkı açıklayın.

<!--en:a0062c88-->
[Tartışmalar](https://d2l.discourse.group/t/34)

<!--en:c6310535-->
[Tartışmalar](https://d2l.discourse.group/t/35)

<!--en:aace7e50-->
[Tartışmalar](https://d2l.discourse.group/t/200)

<!--en:e6d9297e-->
[Tartışmalar](https://d2l.discourse.group/t/17970)

<!--en:882c7fed-->
Otomatik Türev Alma: Hesaplama Çizgeleri, Ters Kip Otomatik Türev ve Dinamik Programlar<br>**ileri ve ters kip · hesaplama çizgeleri · VJP'ler · ayırma ve bellek denetimi · dinamik akış denetimi**

<!--en:e9d67459-->
::: {.slide title="Kodun Türevini Almanın Üç Yolu: Derin Öğrenme Neden Autograd Gerektirir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:402fd5d8-->
- **Sembolik cebir:** Üstel ifade şişmesine yol açar; Python döngülerinde ve dallanmalarında başarısız olur.

<!--en:33486ca2-->
- **Sayısal sonlu farklar:** $O(n)$ ileri değerlendirme gerektirir (adım başına $10^9$) ve çıkarma sadeleşmesi yüzünden `float32` hassasiyetinin yarısını kaybeder.

<!--en:4a5e8037-->
- **Ters kip autograd:** $\nabla_{\mathbf{w}} L \in \mathbb{R}^n$ gradyanını **tek bir geri taramada** hesaplamak için yürütme izi boyunca tam yerel VJP kurallarını uygular.

<!--en:0932e548-->
::: {.slide title="İleri Kip ve Ters Kip Otomatik Türev: n ≫ m Asimetrisi"}

<!--en:3141b480-->
[Jacobi Matrisleri ve Taramalar]{.kicker}

<!--en:78720556-->
$m \times n$ boyutlu Jacobi matrisi $\mathbf{J}$ ($J_{ji} = \partial f_j / \partial x_i$) olan $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ dönüşümü için:

<!--en:b0152040-->
- **İleri kip (JVP, $\mathbf{d} \mapsto \mathbf{J}\mathbf{d}$):** Girdi teğetini $\dot{\mathbf{x}} = \mathbf{e}_i$ ile tohumlar ve ileriye yayarak tarama başına **$\mathbf{J}$ matrisinin bir sütununu** hesaplar ($n$ tarama).

<!--en:5769e42a-->
- **Ters kip (VJP, $\mathbf{v} \mapsto \mathbf{J}^\top \mathbf{v}$):** Çıktı eşlenik değişkenini $\bar{\mathbf{y}} = \mathbf{e}_j$ ile tohumlar ve geriye yayarak tarama başına **$\mathbf{J}$ matrisinin bir satırını** hesaplar ($m$ tarama).

<!--en:2d5d550d-->
- **Geri yayılım neden ölçeklenir:** Skaler bir kayıpta $m = 1 \ll n$ olduğundan ters kip, $\nabla_{\mathbf{w}} L$ gradyanının tüm $n$ bileşenini **tek bir geri geçişte** hesaplar.

<!--en:99ec0250-->
::: {.slide title="İleri Geçişi Tanımlama: Matematiksel Kayıptan Koda"}

<!--en:43bf2c56-->
[İleri İz]{.kicker}

<!--en:f01bea4b-->
- Derin öğrenme çerçevelerinde **yalnızca ileri geçişi** yazarız; model kodunda elle yazılmış hiçbir türev formülü yer almaz.

<!--en:7363c44c-->
- **Çalışma örneği (§{sec_calculus}):** $\mathbf{X} \in \mathbb{R}^{3 \times 2}$ tasarım matrisi ve $\mathbf{y} = [1, 1, 0]^\top$ hedefleriyle $\mathbf{w} = [1, 0]^\top$ noktasında değerlendirilen doğrusal modelimiz $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$.

<!--en:8b4f3a81-->
- `loss(w)` içindeki her ilkel operatör (matris-vektör çarpımı, çıkarma, eleman bazında kare alma ve toplama) kendi yerel geri VJP kuralını taşır.

<!--en:87558343-->
::: {.slide title="Gradyan İzlemeyi Etkinleştirme ve İleri İzi Kaydetme" except="jax"}

<!--en:f39e2496-->
[Çizge Kurulumu]{.kicker}

<!--en:41f766b6-->
- **Açık etkinleştirme VRAM tasarrufu sağlar:** Çerçeveler yalnızca gradyan izleme için açıkça işaretlenen parametreler için DAG düğümleri kaydeder.

<!--en:ef715e25-->
::: {.slide title="jax.grad ile Fonksiyonel Türev Alma: Saf Fonksiyonlar, Değişebilir Durum Yok" only="jax"}

<!--en:f39e2496-2-->
[Çizge Kurulumu]{.kicker}

<!--en:d8b1a04f-->
- **Saf fonksiyonel dönüşüm:** JAX dizileri `.grad` durumu taşımaz; `jax.grad(loss)` ifadesi `loss(w)` fonksiyonunu $\nabla_{\mathbf{w}} L(\mathbf{w}) = [2, 4]^\top$ döndüren saf bir fonksiyona dönüştürür.

<!--en:953fe067-->
::: {.slide title="Hesaplama Çizgesinin İçi: İleri Değerler ve Geri Eşlenikler"}

<!--en:71b62cf0-->
[Geri Yayılım Nasıl Çalışır?]{.kicker}

<!--en:905933a9-->
- **İleri geçiş (mavi, soldan $\to$ sağa):** $\mathbf{w} = (1, 0)$ noktasında ara aktivasyonları hesaplar ve önbelleğe alır:
  - Önce $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} = (1,1,1)$ $\to$ $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y} = (0,0,1)$.
  - Ardından $\mathbf{s} = \mathbf{r}^{\odot 2} = (0,0,1)$ $\to$ $L = \sum_i s_i = 1$

<!--en:dcc5557b-->
- **Geri geçiş (kırmızı, sağdan $\to$ sola):** $\bar{L} = 1$ ile tohumlar ve her düğümün yerel VJP kuralını uygular:
  - Önce $\bar{L}=1$ $\to$ $\bar{\mathbf{s}}=(1,1,1)$ $\to$ $\bar{\mathbf{r}} = 2\mathbf{r} \odot \bar{\mathbf{s}} = (0,0,2)$.
  - Sonra $\bar{\hat{\mathbf{y}}} = \bar{\mathbf{r}} = (0,0,2)$ $\to$ $\bar{\mathbf{w}} = \mathbf{X}^\top \bar{\hat{\mathbf{y}}} = (2,4)$

<!--en:93808dc4-->
::: {.slide title="Geri Geçişi Yürütme ve Analitik Gradyanları Doğrulama"}

<!--en:fe05ce94-->
[Geri Geçiş]{.kicker}

<!--en:a5b82d6f-->
- Geri geçişi tetiklemek çizgeyi ters topolojik sırayla dolaşır ve tam analitik gradyanı $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r}) = [2, 4]^\top$ olarak elde eder.

<!--en:e67a5f1a-->
- **$\mathbf{w} = [1, 0]^\top$ noktasında elle doğrulama:**
  - **Artıklar:** $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y} = [1, 1, 1]^\top - [1, 1, 0]^\top = [0, 0, 1]^\top$.
  - **Geri VJP:** $\mathbf{X}^\top(2\mathbf{r}) = \begin{bmatrix} 1 & 1 & 1 \\ 0 & 1 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \\ 2 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \end{bmatrix}$.

<!--en:71a68ca1-->
::: {.slide title="Gradyan Biriktirme: PyTorch Neden Varsayılan Olarak .grad İçine Ekler?" only="pytorch"}

<!--en:8dbd01f1-->
[Durumlu Tamponlar]{.kicker}

<!--en:7e78258e-->
- **Varsayılan biriktirme (`w.grad += g`):** Tam bir yığın GPU belleğini aştığında mikro yığınlar boyunca gradyanların toplanmasına olanak tanır.

<!--en:c723cd28-->
- **Klasik hata:** Sonraki adımdan önce `w.grad.zero_()` çağrısını unutmak eski gradyanların üzerine ekleme yapar (`(2, 4) + (2, 4) = (4, 8)`).

<!--en:ecb7d932-->
::: {.slide title="İkinci Bir Geri Geçiş Yeni Bir Gradyan Döndürür" only="tensorflow,mxnet"}

<!--en:7d59fdbd-->
[Durumsuz Gradyanlar]{.kicker}

<!--en:7d72253e-->
- **Varsayılan olarak biriktirme yoktur:** Her geri geçiş yalnızca o anki kaybın gradyanını üretir; dolayısıyla ikinci bir geçiş $(4, 8)$ yerine yeniden $(2, 4)$ verir.

<!--en:32f3c2d5-->
- **Mikro yığınlar üzerinde biriktirme** bu nedenle döndürülen gradyanları sizin toplamanız anlamına gelir.

<!--en:8431ea91-->
::: {.slide title="JAX İçinde Gradyan Biriktirme ve Saf Fonksiyonel Gradyanlar" only="jax"}

<!--en:7d59fdbd-2-->
[Durumsuz Gradyanlar]{.kicker}

<!--en:5375bb6c-->
- **Saklanan gradyan durumu yoktur:** `jax.grad(loss)(w)` her çağrıda yeni bir dizi döndürür; böylece sıfırlanacak bir tampon ve sonraki adımı bozacak eski bir gradyan bulunmaz.

<!--en:ea5671d2-->
::: {.slide title="Skaler Olmayan Çıktılar İçin Geri Geçiş: Vektör-Jacobi Çarpımları (VJP'ler)"}

<!--en:a9ce307a-->
[Vektör Çıktıları]{.kicker}

<!--en:705dd6ac-->
- $\mathbf{u}(\mathbf{w}) \in \mathbb{R}^m$ ifadesinin türevini almak hiçbir zaman $m \times n$ boyutlu bir Jacobi matrisi oluşturmaz; $\mathbf{v} \in \mathbb{R}^m$ ile tohumlanan bir geri geçiş $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{w}}(\mathbf{v}^\top \mathbf{u})$ çarpımını hesaplar ($\mathbf{v} = \mathbf{1}$ örnek bazındaki gradyanları toplar).

<!--en:ca293c24-->
::: {.slide title="detach ve stop_gradient ile Alt Çizgeleri Ayırma"}

<!--en:a5ae4216-->
[Çizge Cerrahisi]{.kicker}

<!--en:bbceca6c-->
- $u = x^2$ ve $z = u \cdot x = x^3$ için:
  - **Bağlı (a):** Gradyanlar her iki yoldan da akar $\implies \frac{\partial z}{\partial x} = 2x^2 + x^2 = 3x^2$.
  - **Ayrılmış (b):** `c = u.detach()` (`stop_gradient(u)`) $u$ değişkenini sabit olarak dondurur: $x^2 \implies \frac{\partial z}{\partial x}\big|_c = c = x^2$.

<!--en:2587f097-->
- **Makine öğrenmesi kullanım alanları:** DQN hedef ağları, BYOL/SimSiam öğretmen dalları ve GAN ayırt edici güncellemeleri.

<!--en:e4577fd5-->
::: {.slide title="Kodda Ayırma: Bağlı (3x²) ve Ayrılmış (x²) Gradyanların Karşılaştırılması"}

<!--en:af80e978-->
[Uygulamada Ayırma]{.kicker}

<!--en:45e0b126-->
- **`detach()` / `stop_gradient()` ile (`z = c * x`):**
  $\mathbf{x} = [0, 1, 2, 3]^\top$ noktasında $c = \mathbf{x}^2 = [0, 1, 4, 9]^\top$ sabit gibi davranır ve $\nabla_{\mathbf{x}} \sum_i z_i = \mathbf{x}^2 = [0, 1, 4, 9]^\top$ sonucunu üretir:

<!--en:18959810-->
- **`detach()` olmadan (`z = u * x`):**
  $\mathbf{x}$ noktasından $\mathbf{z}$ noktasına giden her iki yol da gradyan taşır ve tam kübik türev olan $\nabla_{\mathbf{x}} \sum_i z_i = 3\mathbf{x}^2 = [0, 3, 12, 27]^\top$ sonucunu verir:

<!--en:ca039c3c-->
::: {.slide title="Aktivasyon Belleği ve Gradyan İzlemeyi Devre Dışı Bırakma"}

<!--en:7d907b49-->
[Bellek ve Çıkarım]{.kicker}

<!--en:eeba108d-->
- **Eğitim $O(L)$ aktivasyonu önbelleğe alır:** Geri VJP kuralları ileri ara değerlere ($2\mathbf{r}$ için $\mathbf{r}$, $\mathbf{X}^\top$ için $\mathbf{X}$) ihtiyaç duyar ve geri geçişe kadar her katmanın aktivasyonlarını HBM içinde tutar.

<!--en:506fd4e5-->
- **İzleme kapalıyken çıkarım:** Her katman tamponunu anında serbest bırakır ($O(1)$ derinlik belleği) ve SGD adımlarını kayıt bandının dışında tutar.

<!--en:978f2682-->
::: {.slide title="Dinamik Akış Denetimi: Python Döngüleri ve Dallanmaları Üzerinden Türev Alma"}

<!--en:90325ab6-->
[Türevi Alınabilir Programlar]{.kicker}

<!--en:47ac8bfd-->
- **Çalışırken tanımlanan izleme:** Her ileri değerlendirme, o somut girdi üzerinde *fiilen çalışan* ilkel tensör işlemlerinin tam dizisini kaydeder.

<!--en:3d6dc927-->
- `f(a)` fonksiyonunu ele alalım:
  1. Veriye bağlı bir `while` döngüsü içinde $\|\mathbf{b}\|_2 \ge 1000$ olana dek `b` değerini tekrar tekrar iki katına çıkarır (toplamda $k$ ikiye katlama).
  2. `b` veya `100 * b` döndürmek üzere `b.sum() > 0` koşuluna göre dallanır.

<!--en:a29efbab-->
- Sıfırdan farklı herhangi bir skaler $a \neq 0$ girdisi için yürütülen iz, $m \in \{1, 100\}$ olmak üzere $f(a) = m \cdot 2^k \cdot a$ çarpımlar zinciridir.

<!--en:43a07bc3-->
::: {.slide title="Her Yürütme İzi Kendi Çizgesini Kurar ve Tam Eğimini Bulur"}

<!--en:5f712abd-->
[İz ve Fonksiyon]{.kicker}

<!--en:745298a1-->
- $f(a) = k \cdot a$ her yürütme yolu boyunca parçalı doğrusal olduğundan türevi tam eğim olan $k = f(a) / a$ değerine eşittir:
  - Girdi $a = 0.3 > 0$ için: $12$ ikiye katlama (`if` dalı) $\implies k = 2^{12} = 4096$.
  - Girdi $a = -0.75 < 0$ için: $11$ ikiye katlama (`else` dalı) $\implies k = 100 \cdot 2^{11} = 204{,}800$.

<!--en:65b26457-->
- **Uyarı:** Autograd *yürütülen izin* türevini alır: döngü yinelemelerinin değiştiği sıçrama eşiklerinde hangi dal çalıştıysa onun eğimini döndürür.

<!--en:a215e57b-->
::: {.slide title="Kavram Kontrolü: Aktivasyon Belleği, Ayırma ve Biriktirme Hataları" only="pytorch"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:63b829c1-->
Her senaryodaki davranışı ve gradyan sonucunu tahmin edin:

<!--en:fc1ad2fb-->
1. **Eksik sıfırlama:** 3 mikro yığını değerlendiriyor ve `w.grad.zero_()` çağırmadan her birinde `L.backward()` çağırıyorsunuz. `w.grad` içinde ne tutulur?

<!--en:4d0ad23c-->
2. **Ayrılmış dallar:** `u = x * x` ve `c = u.detach()` (veya `stop_gradient(u)`) olsun. (a) `z = u * u`, (b) `z = u * c` ve (c) `z = c * c` için $\nabla_{\mathbf{x}} \sum_i z_i$ nedir?

<!--en:173df157-->
3. **İleri ve geri taramalar:** Bir fizik benzetimcisi $n = 3$ kanat şekli parametresini $m = 10^6$ ağ basıncına eşliyor. Hangi otomatik türev kipi $10^6 \times 3$ boyutlu tam Jacobi matrisini daha hızlı hesaplar ve kaç taramada tamamlar?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:fac9efca-->
1. **Her 3 mikro yığın gradyanının toplamı** ($\sum_{b=1}^3 \nabla_{\mathbf{w}} L_b$). Mikro yığın gradyan biriktirmesi için bu kasıtlıdır; 1. ve 2. mikro yığınlardan sonra optimize edici adımını zaten attıysanız bir hatadır.

<!--en:1c7a1c21-->
2. (a) `z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**; (b) `z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$** (çarpanlardan biri dondurulduğu için $4\mathbf{x}^3$ değerinin yarısı); (c) `z = c * c` ifadesinin `x` değişkenine etkin bir yolu yoktur $\implies$ **$0$** (veya `grad_fn` yok).

<!--en:299ddd4c-->
3. **İleri kip (JVP)** yalnızca **$n = 3$ tarama** (sütun başına bir tane) gerektirirken ters kip $m = 10^6$ tarama (satır başına bir tane) gerektirir.

<!--en:3f5bca23-->
::: {.slide title="Kavram Kontrolü: Aktivasyon Belleği, Ayırma ve Biriktirme Hataları" except="pytorch"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:63b829c1-2-->
Her senaryodaki davranışı ve gradyan sonucunu tahmin edin:

<!--en:8f5912e4-->
1. **Mikro yığınlar:** Art arda 3 mikro yığın üzerinde geri geçiş çalıştırıyorsunuz. Son gradyan neyi tutar ve üçünü birden nasıl biriktirirsiniz?

<!--en:4d0ad23c-2-->
2. **Ayrılmış dallar:** `u = x * x` ve `c = u.detach()` (veya `stop_gradient(u)`) olsun. (a) `z = u * u`, (b) `z = u * c` ve (c) `z = c * c` için $\nabla_{\mathbf{x}} \sum_i z_i$ nedir?

<!--en:173df157-2-->
3. **İleri ve geri taramalar:** Bir fizik benzetimcisi $n = 3$ kanat şekli parametresini $m = 10^6$ ağ basıncına eşliyor. Hangi otomatik türev kipi $10^6 \times 3$ boyutlu tam Jacobi matrisini daha hızlı hesaplar ve kaç taramada tamamlar?

<!--en:557b98b6-2-->
**Yanıtlar:**

<!--en:b0a55fb5-->
1. **Yalnızca üçüncü mikro yığının gradyanını** ($\nabla_{\mathbf{w}} L_3$): önceki sonuçlara hiçbir şey eklenmez; bu nedenle döndürülen üç gradyanı kendiniz toplarsınız.

<!--en:1c7a1c21-2-->
2. (a) `z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**; (b) `z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$** (çarpanlardan biri dondurulduğu için $4\mathbf{x}^3$ değerinin yarısı); (c) `z = c * c` ifadesinin `x` değişkenine etkin bir yolu yoktur $\implies$ **$0$** (veya `grad_fn` yok).

<!--en:299ddd4c-2-->
3. **İleri kip (JVP)** yalnızca **$n = 3$ tarama** (sütun başına bir tane) gerektirirken ters kip $m = 10^6$ tarama (satır başına bir tane) gerektirir.

<!--en:50e899fb-->
::: {.slide title="Özet: Autograd Temelleri, Bellek Etkileri ve Makine Öğrenmesi Kullanımları" only="pytorch"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:1d2b114b-->
| İşlem / kavram | API | Çizge ve bellek davranışı | Derin öğrenmedeki birincil rolü |

<!--en:5116f977-->
| **Etkinleştirme / izleme** | `w.requires_grad_(True)` | Geri VJP'ler için ileri aktivasyonları VRAM'de önbelleğe alır | Standart sinir ağı eğitimi ($O(1)$ geri tarama) |

<!--en:10f45677-->
| **Geri tarama (VJP)** | `L.backward()` veya `u.backward(v)` | $\mathbf{J}^\top \mathbf{v}$ hesabı sonrasında aktivasyon tamponlarını serbest bırakır | Skaler kaybın ($m = 1$) veya üst akış $\mathbf{v}$ vektörünün geri yayılımı |

<!--en:78a1bfc1-->
| **Sıfırlama / biriktirme** | `w.grad.zero_()` (varsayılan `+=` ekler) | Yeni gradyanın sonuncuya ekleneceğini mi yoksa onun yerini mi alacağını belirler | Mikro yığın gradyan biriktirme veya taze optimize edici adımı |

<!--en:9e0f8049-->
| **Alt çizgeyi ayırma** | `u.detach()` | Sıfır kopyalı sabit görünüm; geri kenarı keser | Pekiştirmeli öğrenme hedef ağları, BYOL/SimSiam öğretmen dalı, GAN adımları |

<!--en:666da2dd-->
| **Çıkarım / gradyansız kip** | `with torch.no_grad():` | Çizge kurulumunu ve aktivasyon önbelleklemesini atlar ($3\text{--}10\times$ daha az VRAM) | Doğrulama döngüleri, üretim çıkarımı, parametre güncellemeleri |

<!--en:9c45af02-->
::: {.slide title="Özet: Autograd Temelleri, Bellek Etkileri ve Makine Öğrenmesi Kullanımları" only="tensorflow"}

<!--en:c5a222f8-2-->
[Temel Çıkarımlar]{.kicker}

<!--en:1d2b114b-2-->
| İşlem / kavram | API | Çizge ve bellek davranışı | Derin öğrenmedeki birincil rolü |

<!--en:dd331d1c-->
| **Etkinleştirme / izleme** | `tf.Variable` + `tf.GradientTape()` | Geri VJP'ler için ileri aktivasyonları VRAM'de önbelleğe alır | Standart sinir ağı eğitimi ($O(1)$ geri tarama) |

<!--en:99837903-->
| **Geri tarama (VJP)** | `t.gradient(L, w)` veya `t.gradient(u, w, output_gradients=v)` | $\mathbf{J}^\top \mathbf{v}$ hesabı sonrasında aktivasyon tamponlarını serbest bırakır | Skaler kaybın ($m = 1$) veya üst akış $\mathbf{v}$ vektörünün geri yayılımı |

<!--en:ddaaeaf3-->
| **Sıfırlama / biriktirme** | Yok: çağrı başına yeni bir tensör döndürür | Yeni gradyanın sonuncuya ekleneceğini mi yoksa onun yerini mi alacağını belirler | Mikro yığın gradyan biriktirme veya taze optimize edici adımı |

<!--en:e2ffcd7f-->
| **Alt çizgeyi ayırma** | `tf.stop_gradient(u)` | Sıfır kopyalı sabit görünüm; geri kenarı keser | Pekiştirmeli öğrenme hedef ağları, BYOL/SimSiam öğretmen dalı, GAN adımları |

<!--en:523fca08-->
| **Çıkarım / gradyansız kip** | `GradientTape` dışında | Çizge kurulumunu ve aktivasyon önbelleklemesini atlar ($3\text{--}10\times$ daha az VRAM) | Doğrulama döngüleri, üretim çıkarımı, parametre güncellemeleri |

<!--en:fc0d418a-->
::: {.slide title="Özet: Autograd Temelleri, Bellek Etkileri ve Makine Öğrenmesi Kullanımları" only="jax"}

<!--en:c5a222f8-3-->
[Temel Çıkarımlar]{.kicker}

<!--en:1d2b114b-3-->
| İşlem / kavram | API | Çizge ve bellek davranışı | Derin öğrenmedeki birincil rolü |

<!--en:ee184a57-->
| **Etkinleştirme / izleme** | `jax.grad(f)` | Geri VJP'ler için ileri aktivasyonları VRAM'de önbelleğe alır | Standart sinir ağı eğitimi ($O(1)$ geri tarama) |

<!--en:295715f7-->
| **Geri tarama (VJP)** | `jax.grad(loss)(w)` veya `jax.vjp(f, w)` | $\mathbf{J}^\top \mathbf{v}$ hesabı sonrasında aktivasyon tamponlarını serbest bırakır | Skaler kaybın ($m = 1$) veya üst akış $\mathbf{v}$ vektörünün geri yayılımı |

<!--en:06df609b-->
| **Sıfırlama / biriktirme** | Yok: çağrı başına yeni bir dizi döndürür | Yeni gradyanın sonuncuya ekleneceğini mi yoksa onun yerini mi alacağını belirler | Mikro yığın gradyan biriktirme veya taze optimize edici adımı |

<!--en:7ae527b9-->
| **Alt çizgeyi ayırma** | `jax.lax.stop_gradient(u)` | Sıfır kopyalı sabit görünüm; geri kenarı keser | Pekiştirmeli öğrenme hedef ağları, BYOL/SimSiam öğretmen dalı, GAN adımları |

<!--en:cfb2ff22-->
| **Çıkarım / gradyansız kip** | `jax.grad` dışında | Çizge kurulumunu ve aktivasyon önbelleklemesini atlar ($3\text{--}10\times$ daha az VRAM) | Doğrulama döngüleri, üretim çıkarımı, parametre güncellemeleri |

<!--en:0768ef12-->
::: {.slide title="Özet: Autograd Temelleri, Bellek Etkileri ve Makine Öğrenmesi Kullanımları" only="mxnet"}

<!--en:c5a222f8-4-->
[Temel Çıkarımlar]{.kicker}

<!--en:1d2b114b-4-->
| İşlem / kavram | API | Çizge ve bellek davranışı | Derin öğrenmedeki birincil rolü |

<!--en:4b2fa311-->
| **Etkinleştirme / izleme** | `w.attach_grad()` + `autograd.record()` | Geri VJP'ler için ileri aktivasyonları VRAM'de önbelleğe alır | Standart sinir ağı eğitimi ($O(1)$ geri tarama) |

<!--en:10f45677-2-->
| **Geri tarama (VJP)** | `L.backward()` veya `u.backward(v)` | $\mathbf{J}^\top \mathbf{v}$ hesabı sonrasında aktivasyon tamponlarını serbest bırakır | Skaler kaybın ($m = 1$) veya üst akış $\mathbf{v}$ vektörünün geri yayılımı |

<!--en:242c8227-->
| **Sıfırlama / biriktirme** | Yok: varsayılan olarak `w.grad` üzerine yazar | Yeni gradyanın sonuncuya ekleneceğini mi yoksa onun yerini mi alacağını belirler | Mikro yığın gradyan biriktirme veya taze optimize edici adımı |

<!--en:9e0f8049-2-->
| **Alt çizgeyi ayırma** | `u.detach()` | Sıfır kopyalı sabit görünüm; geri kenarı keser | Pekiştirmeli öğrenme hedef ağları, BYOL/SimSiam öğretmen dalı, GAN adımları |

<!--en:0bff2f9c-->
| **Çıkarım / gradyansız kip** | `autograd.record()` dışında | Çizge kurulumunu ve aktivasyon önbelleklemesini atlar ($3\text{--}10\times$ daha az VRAM) | Doğrulama döngüleri, üretim çıkarımı, parametre güncellemeleri |
