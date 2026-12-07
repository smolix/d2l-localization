<!--en:f5b9081b-->
# Hesaplama

<!--en:d5436961-->
Şimdiye dek model kurulumunu, parametreleri, ilklemeyi ve aygıt yürütmesini perde arkasında yönetmesi için çerçevelere güvendik. Ders kitabı prototiplerinden üretim ölçeğindeki sistemlere geçmek bu kara kutuyu açmayı gerektirir. 8 milyar parametreli bir dil modelini 32 bit kayan noktada Adam ile eğitmek daha tek bir aktivasyon saklamadan önce 128 GB parametre, gradyan ve optimize edici durumu talep eder ve donanım arızalarının birkaç saatte bir eğitimi kestiği binlerce GPU üzerinde çalışır. Bu ölçekte çerçevelerin modelleri nasıl temsil ettiğini, ilklediğini, hesapladığını ve kalıcı olarak sakladığını anlamak zorunludur.

<!--en:6ddf6de1-->
Bu bölümdeki her şey tek bir merkezi veri yapısı üzerine inşa edilir: bir sinir ağı, yaprakları kendi *durumunu* (hem eğitilebilir parametreleri hem de sabit tamponları) tutan ve her biri kökten gelen yoluyla adreslenen bir *modüller ağacıdır*. Bölümün ilk yarısı bu yapısal soyutlamayı geliştirir ve çerçeve işlemlerinin onu nasıl dolaştığını gösterir. Modül sıradüzenleri, kapsayıcı kaydı, artık atlama bağlantıları, tembel boyut çıkarımı ve yapılandırma güdümlü kurucularla (:numref:`sec_model_construction`) başlıyor; ardından eğitilebilir parametreleri eğitilemeyen tamponlardan ayırmak, fp32 Adam eğitiminin parametre başına 16 baytlık bellek tabanını türetmek, depolama ayırmadan parametreleri saymak ve ağırlıkları paylaşmak ya da dondurmak için durum ağacını açıyoruz (:numref:`sec_parameters`). Daha sonra katman bazındaki varyans kurallarından tüm ağaç ve artık ilklemeye geçerek ölçeklenmemiş artık dalların aktivasyon varyansını neden $(1 + g^2)^N$ biçiminde büyüttüğünü ve $1/\sqrt{N}$ veya sıfır çıktı izdüşümü ölçeklemesinin derin dizilimleri nasıl kararlı kıldığını gösteriyor (:numref:`sec_init_param`), ardından durumsuz katmanlar, parametreli katmanlar (`RMSNorm`), sabit tamponlu katmanlar (`RandomFeatures`) ve doğrudan geçiş tahmin edicisi üzerinden özel geri geçiş kurallarıyla çerçeveyi genişletiyoruz (:numref:`sec_custom_layer`).

<!--en:9959aaf9-->
İkinci yarı model yapısından sayısal temsile, kalıcı saklamaya, donanım yürütmesine ve tanılamaya yönelir. 16 bitlik ağırlıkların küçük güncellemeleri neden yuvarlayıp yuttuğunu ve karma hassasiyetli eğitimin fp32 ana ağırlıkları 16 bitlik hesaplama ve fp16 kayıp ölçeklemesiyle nasıl eşleştirdiğini açıklayarak fp32, fp16 ve bf16 biçimlerini karşılaştırıyoruz (:numref:`sec_numerics`). Ardından güvensiz `pickle` arşivlerini kod çalıştırmayan `safetensors` dosyalarıyla karşılaştırıyor, bit düzeyinde kaldığı yerden devam eden beş parçalı atomik eğitim kontrol noktaları kuruyor ve önceden eğitilmiş omurgaları yüklerken eksik ya da beklenmeyen anahtarları denetliyoruz (:numref:`sec_read_write`). Son olarak tensörleri ve modelleri GPU'lara yerleştiriyor, eşzamansız komut kuyruklarının süresini doğru ölçüyor, $O(\sqrt{K})$ aktivasyon kontrol noktalamasıyla birlikte GPU belleğini çözümlüyor (:numref:`sec_use_gpu`) ve sözde rastgele tohum denetimi ile GPU determinizmini müdahalesiz ileri ve geri kancalarla birleştiriyoruz (:numref:`sec_repro`).

<!--en:5dd576ec-->
## Kaynaklar ve İleri Okuma {.unnumbered}

<!--en:a64691d2-->
Aşağıdaki kaynaklar bu bölümün alt bölümlerine eşlik eder; her biri ilişkili olduğu alt bölümü belirtir. Aksi belirtilmedikçe tümüne çevrim içi olarak ücretsiz erişilebilir.

<!--en:f3e47eb0-->
**Kitaplar**

<!--en:d3974bde-->
- [Deep Learning with PyTorch (Stevens, Antiga ve Viehmann)](https://web.archive.org/web/20211012030609/https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf): PyTorch ekibinden ücretsiz PDF (arşivlenmiş kopya); Kısım 1 tensörleri, depolamayı, autograd mekanizmasını ve `nn.Module` yapısını :numref:`sec_model_construction` ve :numref:`sec_parameters` ile aynı düzeyde ele alır.

<!--en:d790fd9e-->
- [Machine Learning Systems (Vijay Janapa Reddi)](https://mlsysbook.ai/): çevrim içi ücretsiz; çerçeveleri, veri boru hatlarını, eğitim altyapısını ve verimli devreye almayı kapsayan sistem bakış açısını sunar (:numref:`sec_use_gpu`, :numref:`sec_repro`).

<!--en:51311a3d-->
**Kurslar ve video dersler**

<!--en:c7ced7f4-->
- [CMU 10-414/714: Deep Learning Systems (Chen ve Kolter)](https://dlsyscourse.org/): öğrencilerin autograd, modüller, ilkleme ve GPU desteği içeren "needle" adlı minyatür bir çerçeve inşa ettiği ücretsiz dersler ve ödevler (:numref:`sec_model_construction`, :numref:`sec_init_param`, :numref:`sec_use_gpu`).

<!--en:7dee2f99-->
- [Neural Networks: Zero to Hero (Andrej Karpathy)](https://karpathy.ai/zero-to-hero.html): yalın Python ile sıfırdan autograd, modüller ve eğitim döngüleri inşa eden ücretsiz video dizisi (:numref:`sec_model_construction`, :numref:`sec_custom_layer`).

<!--en:b066c45d-->
- [fast.ai Part 2: Deep Learning Foundations (Howard vd.)](https://course.fast.ai/Lessons/part2.html): modüller, ilkleme ve karma hassasiyet dahil bir eğitim çerçevesini tensör işlemlerinden yukarıya doğru yeniden kuran ücretsiz kurs (:numref:`sec_model_construction`, :numref:`sec_init_param`, :numref:`sec_numerics`).

<!--en:b24c3731-->
**Öğreticiler, notlar ve etkileşimli kaynaklar**

<!--en:84cbfaef-->
- [PyTorch internals (Edward Yang)](http://blog.ezyang.com/2019/05/pytorch-internals/): :numref:`sec_model_construction` düzeyinin bir katman altında PyTorch içindeki tensörler, adım aralıkları, görev gönderimi ve autograd üzerine rehberli bir tur.

<!--en:565210e5-->
- [JAX: The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html): saf fonksiyonlar, açık PRNG anahtarları ve JIT kısıtları üzerinden JAX'in ardındaki fonksiyonel tasarımı pratik tuzaklar listesi halinde damıtır (:numref:`sec_parameters`, :numref:`sec_repro`).

<!--en:599e8531-->
- [Train With Mixed Precision (NVIDIA)](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html): :numref:`sec_numerics` kapsamında özetlenen fp16/bf16 aritmetiği ve kayıp ölçeklemesine ilişkin üretici rehberi.

<!--en:57c07d87-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (David Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html): :numref:`sec_numerics` içindeki her yuvarlama ve taşma sorununun temelinde yatan standart başvuru kaynağı.

<!--en:3dcc9c62-->
- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html): hesaplama, bellek bant genişliği ve çerçeve ek yükünün temel ilkelerden açıklaması (:numref:`sec_use_gpu`).

<!--en:d8f41a16-->
- [safetensors (Hugging Face)](https://huggingface.co/docs/safetensors/index): yükleme sırasında kod çalıştırmadan ağırlık paylaşmaya yarayan dosya biçimi ve neden pickle tabanlı kontrol noktalarının yerini aldığı (:numref:`sec_read_write`).

<!--en:00a668af-->
- [Reproducibility (PyTorch notes)](https://pytorch.org/docs/stable/notes/randomness.html): :numref:`sec_repro` içeriğini tamamlayan determinizm bayrakları, performans maliyetleri ve sınırları.

<!--en:d63f4e40-->
**Temel makaleler**

<!--en:6dad5c08-->
- [Automatic Differentiation in Machine Learning: a Survey (Baydin, Pearlmutter, Radul ve Siskind, 2018, *JMLR*)](https://jmlr.org/papers/v18/17-468.html): :numref:`sec_custom_layer` içindeki her özel gradyanın ardındaki algoritma olan ileri ve ters kipli otomatik türev almanın kapsamlı taraması.

<!--en:f8791fdd-->
- [Mixed Precision Training (Micikevicius vd., 2018)](https://arxiv.org/abs/1710.03740): :numref:`sec_numerics` içindeki fp16 + ana ağırlıklar + kayıp ölçeklemesi reçetesinin kökeni.

<!--en:303a71d3-->
- [PyTorch: An Imperative Style, High-Performance Deep Learning Library (Paszke vd., 2019)](https://arxiv.org/abs/1912.01703): :numref:`sec_model_construction` ve :numref:`sec_use_gpu` kapsamındaki buyruksal tarzın tasarım gerekçesi (anında yürütme, autograd, önbellekli ayırıcı).

<!--en:8c19e674-->
Derin Öğrenmede Hesaplama: Prototip Koddan Üretim Sistemlerine<br>**modül ağaçları · parametre durumu · ilkleme · özel katmanlar · sayısal biçimler · kontrol noktaları · GPU'lar · yeniden üretilebilirlik**

<!--en:7ca5d243-->
::: {.slide title="4 Dizili Bir MLP'den 8B Temel Modele Ölçeklenme"}

<!--en:961550ab-->
[Sistem Güçlüğü]{.kicker}

<!--en:f970f620-->
- **Bellek kapasitesi (`128 GB` taban):** 8B ağırlığı saklamak `bfloat16` biçiminde `16 GB` yer tutar, ancak `float32` içinde Adam ile eğitim yapmak daha tek bir aktivasyon hesaplamadan önce `128 GB` parametre, gradyan ve optimize edici momenti gerektirir.

<!--en:c3e2c46f-->
- **Sayısal kararlılık ve hassasiyet:** Ölçeklenmemiş artık dallar 32 blok boyunca aktivasyon varyansını $2^{32}$ kat patlatırken 16 bitlik ağırlıklar küçük güncellemeleri sessizce yuvarlayıp yutar.

<!--en:075308b7-->
- **Hata toleransı, güvenlik ve eşzamansız GPU'lar:** Atomik kontrol noktaları (`96 GB`), `pickle` uzaktan kod çalıştırma riskine karşı `safetensors`, eşzamanlı GPU zamanlayıcıları ve müdahalesiz katman kancaları.

<!--en:798ec937-->
::: {.slide title="Birleştirici Soyutlama: Model Bir Modüller Ağacıdır"}

<!--en:fc6976eb-->
[Temel Zihinsel Model]{.kicker}

<!--en:127806f1-->
- **Yapılandırılmış yol adreslemesi:** Her parametre ve eğitilemeyen tampon kök modülden gelen yoluyla tekil olarak adreslenir (örneğin blok 1, katman 0, ağırlık).

<!--en:c82ab8fd-->
- **Birleşik ağaç dolaşımları:** Optimize edici kurulumu, ilkleme, `safetensors` serileştirmesi, veri tipi dönüşümü, GPU yerleşimi ve kancaların tümü kayıtlı alt modülleri özyinelemeli olarak dolaşır.

<!--en:d30ce925-->
- **Sessiz kayıt değişmezi:** Modül kaydının dışında sıradan bir Python özniteliğinde veya listesinde tutulan her katman ya da tensör optimize edicilere, kontrol noktalarına ve GPU'lara görünmez kalır.

<!--en:347e847f-->
::: {.slide title="§{num:chap_computation} Numaralı Bölüm Yol Haritası: Mimari, Durum ve Yürütme"}

<!--en:8b8a96b7-->
[Mimari ve Sistem Yol Haritası]{.kicker}

<!--en:e20c1d9c-->
- **Model yapısı ve durumu (§§{sec_model_construction}–§{num:sec_custom_layer}):** Modül ağaçları ve `__setattr__` kaydı, $16\text{ B/param}$ `fp32` Adam tabanı, ağırlık bağlama, $(1+g^2)^N$ artık varyans ölçeklemesi ($g = 1/\sqrt{N}$), `RMSNorm`, sabit tamponlar ve doğrudan geçiş tahmin edicisi.

<!--en:392bb4e2-->
- **Hassasiyet, G/Ç ve donanım (§§{sec_numerics}–§{num:sec_repro}):** `bf16`/`fp16` hesaplamalı `fp32` ana ağırlıklar, sıfır kopyalı `safetensors` ve 5 parçalı atomik kontrol noktaları, eşzamansız GPU kuyrukları, $O(\sqrt{K})$ aktivasyon kontrol noktalaması, PRNG tohumlama ve ileri/geri kancalar.

<!--en:5b6075a6-->
::: {.slide title="Bölüm Boyunca Süregelen Somut Kıyaslamalar"}

<!--en:418d9f93-->
[Nicel Dayanaklar]{.kicker}

<!--en:84dc51a2-->
- **Parametre ve bellek ölçeklenmesi (§§{sec_model_construction}–§{num:sec_parameters}, §{sec_numerics}):** 4 bloklu örnek artık MLP ($729{,}866$ parametre) ile Llama 3 8B ($291$ tensör, `16 GB` `bf16` çıkarım, `128 GB` `fp32` Adam eğitim tabanı).

<!--en:18c93e45-->
- **Sinyal kararlılığı ve G/Ç (§{sec_init_param}, §{sec_read_write}):** $g = 1/\sqrt{N}$ seçimi 32 blokluk standart sapma büyümesini $\sqrt{e} \approx 1.65\times$ ile sınırlar (ölçeksiz durumda $65{,}536\times$); 5 parçalı `96 GB` kontrol noktaları bit düzeyinde kaldığı yerden devam eder.

<!--en:7b14e43e-->
- **Aktivasyon belleği (§{sec_use_gpu}):** $K = 16$ bloğu $s = \sqrt{K} = 4$ ile dilimlemek tepe adım RAM kullanımını $1.1\text{ GiB} \to 0.45\text{ GiB}$ düzeyine indirir.

<!--en:15d021a2-->
::: {.slide title="Bu Bölümde Nasıl İlerlemeli?"}

<!--en:72fdbd10-->
[Çalışma ve Mühendislik Rehberi]{.kicker}

<!--en:5ba38583-->
Her bölüm çalıştırılabilir çok çerçeveli kodu sessiz eğitim hatalarını önleyen sistem tanılamalarıyla birleştirir:

<!--en:93729ff5-->
- **Tüm okurlar için temel rota:** Modül kaydı, parametre/tampon muhasebesi ve artık varyans ölçeklemesinde uzmanlaşmak için **§{sec_model_construction}–§{sec_init_param}** bölümlerini, ardından karma hassasiyet, güvenli kontrol noktalama ve GPU bellek yönetimi için **§{sec_numerics}–§{sec_use_gpu}** bölümlerini okuyun.

<!--en:39e92d3c-->
- **Çerçeveye özgü kalıplar:** Kullandığınız çerçevenin liste kapsayıcılarını, tembel boyutları, PRNG durumunu ve çizge derlemesini nasıl ele aldığına özellikle dikkat edin.

<!--en:4b6f6be4-->
- **Hemen edinilecek tanılama alışkanlıkları:** Bir işi başlatmadan önce parametre ve aktivasyon baytlarını sayın, tek bir ileri geçişle başlangıç aktivasyon standart sapmalarını doğrulayın ve dış ağırlıkları yüklerken eksik/beklenmeyen anahtarları mutlaka denetleyin.
