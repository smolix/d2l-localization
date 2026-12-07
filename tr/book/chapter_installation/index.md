<!--en:a04bc782-->
# Kurulum

<!--en:8f3faf64-->
Bu kitaptan en yüksek verimi almak için kodu çalıştırmalı, üzerinde değişiklikler yapmalı ve doğrudan kendiniz denemeler gerçekleştirmelisiniz. Her bölüm çalıştırılabilir bir Jupyter not defteri olarak sunulur. Yerel kurulumu olabildiğince zahmetsiz kılmak amacıyla desteklenen her çerçeve için bağımsız bir `.zip` paketi dağıtıyoruz (sayfanın üst kısmındaki **Not Defterleri** menüsünden erişilebilir). Her paket, hemen göz atabilmeniz için kaydedilmiş çıktıları ve şekilleriyle önceden doldurulmuş not defterlerinin yanı sıra uyumlu `d2l` kütüphanesi kaynak kodunu ve hem CPU hem de GPU ortamları için sabitlenmiş [uv](https://docs.astral.sh/uv/) kilit dosyalarını içerir.

<!--en:2e4f21f8-->
Not defterlerindeki önceden hesaplanmış çıktıları herhangi bir derin öğrenme kütüphanesi kurmadan okuyabilseniz de kodu çalıştırmak ve değiştirmek Python, JupyterLab ve seçtiğiniz çerçeveyi gerektirir. Pakete dahil olan `uv` kilit dosyaları, eksiksiz ve sınanmış bir ortamı birkaç komutla kurar.

<!--en:c640e612-->
## Çerçeve Seçimi

<!--en:f8172ba1-->
Halihazırda güçlü bir tercihiniz yoksa kitabın her bölümünü kapsayan tek çerçeve olan **PyTorch** ile başlamanızı öneririz. Temeller (:numref:`chap_preliminaries` ile :numref:`chap_rnn` arası), Görüntü Modelleri (:numref:`chap_cv`), Derin Öğrenme İçin Matematik (:numref:`chap_mdl-linear-algebra` ile :numref:`chap_mdl-dynamics` arası) ve Derin Öğrenme İçin Araçlar (:numref:`chap_appendix_tools`) kısımları dört çerçevenin tamamında (PyTorch, JAX, TensorFlow ve MXNet) gerçekleştirilmiştir. İleri Konular kısmı (:numref:`chap_optimization` ile :numref:`chap_diffusion` arası) PyTorch ve JAX ile gerçekleştirilmiştir[; Dil Modelleri kısmı (:numref:`chap_lm_pretrained` ile başlayan) ise PyTorch ile gerçekleştirilmiştir]{.content-visible when-profile="staging"}.

<!--en:654dccbc-->
Başlamak için özel bir donanıma ihtiyacınız yoktur: ilk birkaç bölüm modern herhangi bir dizüstü bilgisayar CPU'sunda rahatlıkla çalışır. Daha ileride daha büyük evrişimli ağları, Transformer modellerini ve üretici modelleri eğitirken bir GPU değerli hale gelir.

<!--en:1be28c09-->
İndirilebilir not defteri paketleri kitabın bu web sitesinde yayımlanan sürümüyle eşleşir. En güncel kaynak dosyalarını, derleme betiklerini veya geliştirme ortamlarını incelemek isterseniz depoyu doğrudan [GitHub](https://github.com/smolix/d2l-neu) üzerinden de kopyalayabilirsiniz:

<!--en:0d8b8cd0-->
Bununla birlikte yalnızca not defterlerini okumak ve çalıştırmak için çerçeveye özgü `.zip` paketi çok daha küçüktür ve çok daha az derleme bağımlılığı gerektirir.

<!--en:129dda44-->
## `uv` Kurulumu

<!--en:15759085-->
Not defterlerinin hem Python yorumlayıcısını hem de paket bağımlılıklarını yönetmek için [uv](https://docs.astral.sh/uv/getting-started/installation/) kullanıyoruz; bu sayede Conda'ya veya önceden kurulmuş bir Python sürümüne ihtiyacınız kalmaz. macOS veya Linux üzerinde `uv` aracını kendi bağımsız kurucusuyla (veya sistem paket yöneticinizle) kurun:

<!--en:966ef21a-->
Windows PowerShell üzerinde şunu çalıştırın:

<!--en:42b16734-->
Kurucu `PATH` değişkeninizi güncellerse yeni bir uçbirim penceresi açın ve `uv` komutunun erişilebilir olduğunu doğrulayın:

<!--en:37e592a4-->
Not defteri ortamlarımız Python 3.12 sürümünü hedefler; makinenizde Python 3.12 henüz kurulu değilse `uv` yalıtılmış bir yorumlayıcıyı otomatik olarak indirip yönetir.

<!--en:b554221e-->
## Not Defterlerini İndirme ve Açma

<!--en:10e19672-->
Sayfanın üst kısmındaki **Not Defterleri** menüsünden seçtiğiniz çerçeveye ait arşivi indirin ve dışarı aktarın. Örneğin macOS veya Linux üzerinde PyTorch paketini açmak için indirme dizininizde aşağıdaki komutları çalıştırın:

<!--en:94faaf8b-->
Windows üzerinde `.zip` arşivini Dosya Gezgini veya PowerShell kullanarak açabilirsiniz. İzleyen tüm komutları `pyproject.toml`, `d2l/` paket kaynak kodu ve `uv` kilit dosyalarını içeren açılmış klasörün içinden çalıştırın.

<!--en:a6ea99ac-->
## CPU Ortamı Kurma

<!--en:3f68b305-->
Kurulumunuzu hızlıca doğrulamak için CPU ortamıyla başlamanızı öneririz. Açılan not defteri dizininin içinde yalıtılmış bir Python 3.12 sanal ortamı oluşturun ve bunu sabitlenmiş CPU kilit dosyasıyla eşitleyin:

<!--en:0ebc3709-->
Apple Silicon işlemcili bir Mac üzerinde MXNet çalıştırıyorsanız bunun yerine özel macOS kilit dosyasıyla eşitleme yapın:

<!--en:ea000e91-->
Linux üzerinde MXNet için `pylock.cpu.toml`, [bakımı sürdürülen MXNet 2.0 sürümümüzle](https://github.com/smolix/mxnet/releases/tag/mxnet-2.0.0.zombie.1) dağıtılan Linux `x86-64` tekerlek paketini kullanır. MXNet derlemelerinin yalnızca Linux (`x86-64`) ve macOS (Apple Silicon) için mevcut olduğuna dikkat edin; Windows üzerinde lütfen PyTorch, JAX veya TensorFlow kullanın ya da not defterlerini barındırılan bir bulut ortamında çalıştırın. PyTorch, JAX ve TensorFlow için `pylock.cpu.toml` işletim sisteminize ve mimarinize uygun paketleri otomatik olarak seçer.

<!--en:4d95a546-->
Ortam eşitlendikten sonra JupyterLab uygulamasını başlatın:

<!--en:28f23ec3-->
JupyterLab normalde varsayılan web tarayıcınızda otomatik olarak bir sekme açar; açılmazsa uçbiriminizde yazdırılan yerel `http://localhost:...` adresini kopyalayıp yapıştırın. `--no-sync` seçeneğini geçirmek, `uv` aracına doğrudan az önce `uv pip sync` ile eşitlediğiniz CPU veya GPU ortamının içinde çalışmasını söyler.

<!--en:0c4d418d-->
Dil Modelleri kısmı için (:numref:`chap_lm_pretrained` ve sonrası), PyTorch paketi (`d2l-pytorch.zip`) ayrıca PyTorch üzerine Hugging Face `transformers`, `accelerate`, OpenAI istemcisi ile erişim ve veri derleme kütüphanelerini ekleyen `pylock.lm-cpu.toml` ve `pylock.lm-gpu.toml` dosyalarını da içerir. Ana `.venv` ortamının hafif kalması için bu ek bağımlılıkları ayrı bir `.venv-lm` sanal ortamında tutun:

<!--en:ecf475a5-->
## GPU Ortamı Kurma

<!--en:48c6eb2f-->
Pakete dahil olan GPU kilit dosyaları, bu kitabı çalıştırmak için kullanılan donanım hızlandırmalı ortamları yeniden üretir. Bu dosyalar NVIDIA GPU donanımlı Linux (`x86-64`) makineleri hedefler. GPU ortamını kurmadan önce NVIDIA sürücünüzün etkin ve görünür olduğunu doğrulayın:

<!--en:8c2464eb-->
Açılan not defteri dizininden sanal ortamı oluşturun (henüz oluşturmadıysanız) ve GPU kilit dosyasıyla eşitleyin:

<!--en:a65ba9af-->
CPU ortamından GPU ortamına geçmek için ayrı bir sanal ortama ihtiyacınız yoktur: mevcut bir ortamda `uv pip sync pylock.gpu.toml` komutunu çalıştırmak CPU paketlerini GPU karşılıklarıyla temiz biçimde değiştirir (benzer biçimde `VIRTUAL_ENV=.venv-lm uv pip sync pylock.lm-gpu.toml` komutu da PyTorch paketindeki Dil Modelleri ortamını yükseltir). GPU kilit dosyaları aşağıdaki hızlandırıcı yığınlarını sabitler:

<!--en:92d52e20-->
* **PyTorch:** CUDA 12.8 tekerlek paketleri.

<!--en:17405190-->
* **JAX:** CUDA 12 pip dağıtımı.

<!--en:30a2aa80-->
* **TensorFlow:** Kendi paketlenmiş CUDA kütüphaneleriyle birlikte `and-cuda` dağıtımı.

<!--en:aab96f43-->
* **MXNet:** `smolix/mxnet` deposundaki bakımı sürdürülen CUDA 13.3 derlemesi.

<!--en:47e45ce5-->
GPU yazılım yığınları işletim sisteminize, çekirdek sürücünüze ve GPU mimarinize bağlı olduğundan, sabitlenmiş kilit dosyası zaman zaman makinenizin gerektirdiğinden farklılık gösterebilir. `pylock.gpu.toml` donanımınızla veya işletim sisteminizle eşleşmezse [PyTorch](https://pytorch.org/get-started/locally/), [JAX](https://docs.jax.dev/en/latest/installation.html) veya [TensorFlow](https://www.tensorflow.org/install/pip) resmi kurulum kılavuzuna başvurun. İlk bölümler için her zaman CPU kilit dosyasını kullanabilir, kitabın ilerleyen kısımlarındaki daha yoğun hesaplama gerektiren bölümlere ulaştığınızda barındırılan bir not defterine (:numref:`sec_hosted_notebooks`) veya bulut GPU sunucusuna (:numref:`sec_cloud_instances`) geçebilirsiniz.

<!--en:707e075f-->
## Kurulumu Doğrulama

<!--en:6f9cdc79-->
Çerçevenizin düzgün kurulduğunu doğrulayabilir ve bir GPU hızlandırıcısı algılayıp algılamadığını tek satırlık bir komutla denetleyebilirsiniz:

<!--en:a63a46cd-->
Yalnızca CPU kurulu bir ortamda ikinci satır `False` yazdırır; bir NVIDIA GPU mevcut olduğunda `True` yazdırır.

<!--en:0099091a-->
Yalnızca CPU kurulu bir ortamda `jax.devices()` tek bir CPU cihazı listeler; bir NVIDIA GPU mevcut olduğunda bunun yerine GPU cihazlarınızı listeler.

<!--en:1bb1e073-->
Yalnızca CPU kurulu bir ortamda `list_physical_devices('GPU')` boş bir `[]` listesi döndürür; bir NVIDIA GPU mevcut olduğunda GPU cihazlarınızı listeler.

<!--en:f897c06d-->
Yalnızca CPU kurulu bir ortamda `num_gpus()` komutu `0` yazdırır; bir NVIDIA GPU mevcut olduğunda algılanan GPU sayısını yazdırır.

<!--en:4f53fce8-->
## Standart İçe Aktarmalar

<!--en:3befd324-->
Bu kitaptaki her not defteri; skaler fonksiyonlar ve sabitler için Python'ın yerleşik `math` modülünü, CPU dizileri için standart `np` takma adıyla NumPy'ı, derin öğrenme çerçevesinin kendisini ve yardımcı kütüphanemizin eşleşen arka ucunu `d2l` adıyla içe aktaran standart bir başlangıç hücresiyle açılır:

<!--en:e45921e3-->
Burada `torch` çekirdek PyTorch paketidir. Bunun `nn` modülü sinir ağı katmanlarını ve kayıp fonksiyonlarını durumlu sınıflar olarak sunarken, `F` (`torch.nn.functional`) karşılık gelen işlemleri `F.relu` ve `F.cross_entropy` gibi durumsuz fonksiyonlar olarak dışa açar.

<!--en:f0b6ed27-->
Burada `jax` fonksiyon dönüşümlerini (`jax.grad` ve `jax.jit` gibi) ve açık PRNG anahtar yönetimini sağlarken, `jnp` hızlandırıcı destekli, NumPy uyumlu dizi arayüzünü sunar. Sinir ağı katmanlarını ve modellerini Flax paketinin `nnx` modülüyle kuruyor, `optax` içindeki optimize ediciler ve çizelgelerle eğitiyoruz.

<!--en:037884d1-->
Burada TensorFlow alışılmış `tf` takma adıyla içe aktarılır; yüksek düzeyli sinir ağı katmanları ve model soyutlamaları `tf.keras` içinde yer alır.

<!--en:2055c50f-->
MXNet dizi modülü NumPy API yapısını yansıttığından, `np` adının hiçbir belirsizliğe yer bırakmadan standart NumPy'ı göstermesi için onu `mnp` olarak içe aktarıyoruz. `npx` modülü derin öğrenme uzantılarını ekler, `autograd` otomatik türev için hesaplama çizgelerini kaydeder, `gluon` ve `nn` sinir ağı katmanlarını sağlar ve `init` parametre ilkleyicilerini sunar. `npx.set_np()` çağrısı MXNet'in NumPy uyumlu dizi anlambilimini etkinleştirir.

<!--en:db60fd12-->
Son içe aktarma satırı, kitabın yardımcı paketinin eşleşen arka ucunu tek tip `d2l` adına bağlar. Bir bölüm `#@save` ile işaretlenmiş yeniden kullanılabilir bir yardımcı fonksiyon veya sınıf tanımlayıp açıkladığında, bu bileşen `d2l` içine aktarılır; böylece sonraki bölümler tanımı tekrarlamadan onu temiz biçimde çağırabilir.

<!--en:86174fac-->
Kitabı kalabalıklaştırmamak için bu standart içe aktarma hücresini yalnızca bir kez, tam burada yazdırıyoruz. İndirilebilir ve barındırılan Jupyter not defterleri her not defterinin bağımsız çalışması için bunu her dosyanın en üstünde içerirken, web ve PDF sürümleri her bölüme doğrudan o konuya özgü kodla başlar. Bir not defteri ek bir kütüphane gerektirdiğinde (pekiştirmeli öğrenme bölümlerindeki Gymnasium gibi) veya çerçeveyi ilklemeden önce derleyici bayraklarını yapılandırması gerektiğinde bu ek kurulum hücresini açıkça gösteriyoruz. Çizim için özel bir hazırlık kodu gerekmez: Jupyter şekilleri varsayılan olarak satır içinde görüntüler.

<!--en:068ea902-->
## Veri, Modeller ve Disk Alanı

<!--en:0663fe11-->
Not defteri `.zip` arşivi tüm not defterlerini, önceden hesaplanmış hücre çıktılarını ve şekilleri içerse de büyük eğitim veri kümelerini veya önceden eğitilmiş model ağırlıklarını pakete dahil etmez. Bunun yerine not defterleri bu varlıkları ilk kullanımda otomatik olarak indirir ve yerel bir önbellek dizininde saklar. Sonuç olarak not defterlerini tamamen çevrim dışı okuyabilir ve kayıtlı çıktılarını inceleyebilirsiniz; ancak veriye bağımlı not defterlerini çalıştırmak etkin bir internet bağlantısı ve ek disk alanı gerektirir.

<!--en:a9822b41-->
Son olarak, kitabın ilerleyen kısımlarındaki bazı ileri düzey bölümlerin tipik bir dizüstü bilgisayarın sağladığından daha fazla bellek veya hesaplama gücü gerektirdiğini unutmayın. Temel bölümler için CPU ortamıyla başlayın ve iş yükleri gerektirdiğinde yerel bir GPU'ya veya bulut makinesine geçin. Derin öğrenme için adanmış donanım satın almayı düşünüyorsanız :numref:`sec_hardware_buyers`, nelere dikkat etmeniz gerektiğine ilişkin uygulamalı rehberlik sunar.
