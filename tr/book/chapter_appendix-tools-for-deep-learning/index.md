<!--en:8fb4d2dc-->
# Derin Öğrenme İçin Araçlar

<!--en:52543bfb-->
Çoğu okur bu kitabın kodunu ilk kez bir dizüstü bilgisayarda veya tarayıcı sekmesinde çalıştırır: bir not defteri açar, hücreleri çalıştırır, öğrenme oranını değiştirir ve yeniden çalıştırır. Er ya da geç bir şeyler artık sığmamaya başlar. Bir model dizüstü bilgisayardakinden daha fazla bellek ister, bir eğitim çalıştırması bir hafta sürecek hale gelir ya da hafta sonu projesi için indirilen açık bir dil modeli saniyede üç sözcük yazar. Bunların her biri hangi ürünün kullanılacağına dair bir soru gibi görünür. Oysa yüzeyin altında hep aynı birkaç soru tekrarlanır: iş belleğe sığıyor mu, hızını ne sınırlıyor ve tamamlanmış bir sonucun maliyeti ne olacak?

<!--en:35dc7d83-->
Ürünler aylar içinde değişir ama yanıtlar çok daha uzun ömürlü birkaç kurala dayanır. Neyin çalışabileceğini bellek belirler; bu yüzden bir işi hızlandırmadan önce belleğe sığdığını kontrol ederiz. Bir dil modeli metin üretirken kullandığı her ağırlığı her yeni belirteç için bellekten bir kez okur; dolayısıyla üretim hızını bellek bant genişliği belirler. Saat başına en ucuz makine işi çok daha yavaş çalıştırıyorsa veya iş yarı yolda kesiliyorsa en ucuz deneyi vermez; bu nedenle tamamlanan sonuç maliyetini karşılaştırırız. Ayrıca kaydedilenlerden yeniden çalıştırılamayan bir sonuç denetlenemez ve üzerine yenisi inşa edilemez; bu yüzden yeniden üretilebilirlik ilk hücreden itibaren iş akışının ayrılmaz bir parçasıdır. :numref:`chap_performance` içinde bir program aritmetiğiyle, bellek bant genişliğiyle veya işlem başlatma ek yüküyle sınırlanıyordu. Buradaki kurallar aynı modeli neyin çalıştırılacağı, kiralanacağı, satın alınacağı ve devreye alınacağı kararlarına uygular.

<!--en:f8af5c3c-->
Bölüm, tek bir etkileşimli not defterinden çok makineli eğitime ve üretim ortamında sunuma doğru ilerler. Önce kodun günlük olarak nerede çalıştığından başlıyoruz: sonuçların gizli yürütme geçmişine bağımlı kalmaması için Jupyter çekirdek durumunu ve yerel `uv` ortamlarını yönetmek (:numref:`sec_interactive_development`), yerel kurulum yapmadan Colab ve Kaggle üzerinde not defteri çalıştırmak (:numref:`sec_hosted_notebooks`) ve kiralık bulut hızlandırıcılarını tamamlanan sonuç başına toplam maliyetle fiyatlandırmak (:numref:`sec_cloud_instances`). Ardından donanıma ve harici çıktılara geçiyoruz: bellek kapasitesi, bant genişliği ve hesaplama sınırlarından yola çıkarak ne satın alınacağını seçmek (:numref:`sec_hardware_buyers`) ve açık merkezlerdeki önceden eğitilmiş modelleri ve veri kümelerini keşfetmek, değerlendirmek, sabitlemek ve lisanslamak (:numref:`sec_software_ecosystem`). Son olarak makineler ve katkıcılar boyunca ölçekleniyor; eğitimi birden fazla hızlandırıcıya paylaştırıyor (:numref:`sec_training_systems`), gecikme hedefleri altında eşzamanlı kullanıcılara hizmet sunuyor (:numref:`sec_model_serving`) ve bizzat bu kitabın tek kaynaklı Markdown dosyalarından nasıl derlenip sürdürüldüğünü inceliyoruz (:numref:`sec_developers_guide`).

<!--en:7da7f1cb-->
Fiyatlar, ürün adları, kotalar ve kütüphane sürümleri hızla değişir. Bunları aktaran bölümler her alıntının tarihini belirtir; kullanmadan önce güncelliğini kontrol edin.

<!--en:604fe18a-->
Üretilen yardımcı araç ve `d2l` API belgeleri aranabilir HTML başvuru sayfaları olarak kalır. Öğretim dizisinin veya PDF baskısının bir parçası değildirler.

<!--en:5dd576ec-->
## Kaynaklar ve İleri Okuma {.unnumbered}

<!--en:71077584-->
Aşağıdaki kaynaklar tek bir makinede çalışmaktan büyük ölçekte eğitim ve sunuma kadar bu bölümün alt bölümlerine eşlik eder. Tümü çevrim içi olarak ücretsiz erişilebilirdir.

<!--en:1a925603-->
**Sistemler ve ölçekleme**

<!--en:3474c6d3-->
- [How to Scale Your Model, Austin vd., Google DeepMind (2025)](https://jax-ml.github.io/scaling-book/): performansı ölçmeden önce tahmin etmeyi anlatan, çatı çizgilerini, TPU ve GPU anatomisini, paralelliği ve :numref:`sec_hardware_buyers`, :numref:`sec_training_systems` ile :numref:`sec_model_serving` için sayısal örneklerle çözülmüş çıkarım aritmetiğini kapsayan çevrim içi kitap.

<!--en:783b25e3-->
- [The Ultra-Scale Playbook, Hugging Face (2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook): 512 GPU'ya kadar yapılan 4000'den fazla ölçülü çalıştırmaya dayanan GPU kümelerinde eğitim rehberi; :numref:`sec_training_systems` içeriğini ayrıntılı bellek bütçeleri ve paralellik ödünleşimleriyle genişletir.

<!--en:1cb373fe-->
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/): belirteçlemeden dağıtık eğitim ve çıkarıma kadar uçtan uca bir dil modeli kuran YouTube dersleri ve GitHub ödevleri; :numref:`sec_training_systems` ve :numref:`sec_model_serving` için ders arkadaşı niteliğindedir.

<!--en:98115f0f-->
- [GPU MODE lectures](https://github.com/gpu-mode/lectures): :numref:`sec_hardware_buyers` içinde sınırları tahmin edilen çekirdekleri bizzat yazmak isteyen okurlar için CUDA temellerinden FlashAttention ve nicemlemeye uzanan videolar, slaytlar ve not defterleri.

<!--en:38908ea7-->
**Performans odaklı düşünme**

<!--en:a4fc976e-->
- [Making Deep Learning Go Brrrr From First Principles, Horace He (2022)](https://horace.io/brrr_intro.html): bir programın zamanını hesaplama, bellek bant genişliği ve ek yük olarak üçe ayıran kısa makale; :numref:`sec_hardware_buyers` arkasındaki temel ayrımı kurar.

<!--en:46a39da1-->
- [Transformer Inference Arithmetic, kipply (2022)](https://kipp.ly/p/transformer-inference-arithmetic): KV önbellek boyutlarını ve kod çözmenin bant genişliği sınırını elle türeten, :numref:`sec_hardware_buyers` ve :numref:`sec_model_serving` arkasındaki tahminleri içeren yazı.

<!--en:c18a5abb-->
- [Accelerating Generative AI with PyTorch II: GPT, Fast, PyTorch ekibi (2023)](https://pytorch.org/blog/accelerating-generative-ai-2/): [gpt-fast](https://github.com/meta-pytorch/gpt-fast) koduyla birlikte; derleme, nicemleme, kurgusal kod çözme ve tensör paralelliği kullanarak 1000 satırın altında PyTorch koduyla adım adım kurulan yaklaşık 10× çıkarım hızlandırması.

<!--en:e6855df9-->
- [Which GPU for Deep Learning?, Tim Dettmers (2023)](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/): en son Ocak 2023'te güncellendiği için donanım örnekleri eskimiştir; ancak iş yükünden yola çıkarak GPU seçme yöntemi :numref:`sec_hardware_buyers` içeriğini tamamlar.

<!--en:5d8b025f-->
**Derleme makaleleri**

<!--en:5f8b0eff-->
- [A Survey on Efficient Inference for Large Language Models, Zhou vd. (2024)](https://arxiv.org/abs/2404.14294): temsilci yöntemler üzerinde karşılaştırmalı deneylerle veri, model ve sistem düzeyindeki çıkarım iyileştirmelerinin sınıflandırması; :numref:`sec_model_serving` için arka plan sağlar.

<!--en:774f6e59-->
- [A Survey on Large Language Model Acceleration Based on KV Cache Management, Li vd. (2024)](https://arxiv.org/abs/2412.19442): :numref:`sec_model_serving` içinde tanıtılan KV önbelleğini saklama, sıkıştırma ve tahliye etme yöntemleri ile seçilmiş makale listesi.

<!--en:eeeb051a-->
**Güncel kalma**

<!--en:bd3915f4-->
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) ve [llama.cpp tartışmaları](https://github.com/ggml-org/llama.cpp/discussions): sürüm duyuruları, nicemleme sonuçları, donanım ölçümleri ve yeniden üretim denemeleri; :numref:`sec_software_ecosystem` bu tür kaynakların nasıl tartılacağını açıklar.

<!--en:0b9f61a6-->
- [Pro Git, Chacon ve Straub](https://git-scm.com/book/en/v2): 1–3 ve 6. bölümleri :numref:`sec_developers_guide` içinde varsayılan Git ve çekme isteği iş akışını kapsayan ücretsiz kitap.

<!--en:e76fff19-->
Derin öğrenme için araçlar: yerel not defterlerinden dağıtık kümelere ve model sunumuna<br>**yeniden üretilebilir çekirdekler · barındırılan çalışma ortamları · bulut ekonomisi · donanım çatı çizgileri · açık ağırlıklı çıktılar · dağıtık eğitim · çıkarım motorları**

<!--en:c169e67c-->
::: {.slide title="Her Araç Seçiminin Arkasındaki Dört Sistem Sorusu"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:6a02baab-->
- **1. Belleğe sığıyor mu?** Eğitim; parametreleri, gradyanları, optimize edici momentlerini ($16N$) ve aktivasyonları VRAM içinde tutar; bellek yetersizliği çalıştırmayı daha FLOP/s önem kazanmadan durdurur.

<!--en:d07db932-->
- **2. İş hacmini ne sınırlıyor?** Eğitim ve istem ön doldurma hesaplama sınırlıyken, 1 yığınlı otoregresif kod çözme bellek bant genişliği sınırlıdır.

<!--en:63b97272-->
- **3. Maliyet ve yeniden üretilebilirlik:** Tamamlanan sonuç başına toplam maliyeti (kurulum, veri çıkışı ve spot kurtarma dahil) optimize edin ve ilk hücreden itibaren ortamları ile SHA değerlerini kilitleyin.

<!--en:517c847d-->
::: {.slide title="Sistem Boyutlandırma İçin Temel İlkelerden Üç Denklem"}

<!--en:b2d9898b-->
[Nicel Kurallar]{.kicker}

<!--en:7fd2b1d8-->
- **Eğitim durumu ve hesaplama (§{sec_hosted_notebooks}, §{sec_hardware_buyers}, §{sec_training_systems}):** Karma hassasiyetli Adam $16\text{ B/param}$ bellek ve $N$ parametre ile $D$ belirteç boyunca $C \approx 6ND\text{ FLOPs}$ hesaplama kullanır.

<!--en:50b9507a-->
- **Kod çözme ve kontrol noktası aralıkları (§{sec_hosted_notebooks}–§{num:sec_model_serving}):** 1 yığınlı kod çözme $\beta$ bant genişliğinde $B_w + B_{\text{kv}}$ okur ve Young yasası her $\tau^* = \sqrt{2\delta M}$ aralıkta kontrol noktası yazar.

<!--en:d694597f-->
::: {.slide title="§{num:chap_appendix_tools} Yol Haritası: Dizüstünden Üretime"}

<!--en:00be04d1-->
[Bölüm Mimarisi]{.kicker}

<!--en:ad3d532b-->
- **§{sec_interactive_development}–§{num:sec_cloud_instances} Not defterleri, barındırılan makineler ve bulut:** Çekirdek durumu disiplini, `uv` kilit dosyaları, Colab/Kaggle kalıcılığı ve tamamlanan sonuç başına bulut maliyeti.

<!--en:46b2f579-->
- **§{sec_hardware_buyers}–§{num:sec_software_ecosystem} Donanım ve ekosistem:** Kapasite ve bant genişliği çatı çizgileri, MoE için birleşik bellek, Arena Elo çözünürlüğü ve `safetensors`/SHA sabitleme.

<!--en:931e7f99-->
- **§{sec_training_systems}–§{num:sec_utils} Ölçekleme, sunum ve D2L iç yapısı:** DDP/FSDP2, 3B paralellik, sürekli yığınlama, PagedAttention ve D2L tek kaynaklı derleme sistemi.

<!--en:8142e7ce-->
::: {.slide title="Bölüm Boyunca Çözümlü Somut Kıyaslamalar"}

<!--en:05adf916-->
[Eğitsel Omurga]{.kicker}

<!--en:06cebc8a-->
- **Yeniden üretilebilir kurulumlar ve ekonomi (§{sec_interactive_development}–§{num:sec_cloud_instances}):** `uv pip sync`, ortam parmak izleri ve 4090 / A100 / H100 üzerinde mühendis zamanını içeren bulut maliyet modelleri.

<!--en:f26e36ed-->
- **Boyutlandırma ve doğrulama (§{sec_hardware_buyers}–§{num:sec_software_ecosystem}):** 7B eğitim durumu ($78\text{ GiB}$ tam ve $\sim 4\text{ GiB}$ QLoRA), kod çözme sınırları, Bradley-Terry standart hatası ($347/\sqrt{v}$) ve dondurulmuş bildirimler.

<!--en:e6bc6299-->
- **Dağıtık eğitim, sunum ve derleme (§{sec_training_systems}–§{num:sec_developers_guide}):** 8 GPU'lu FSDP2 ($22\text{ GiB}$ ve $95\text{ GiB}$ DDP), sürekli yığınlama benzetimcileri ve önek çıktı özetlemesi.

<!--en:5ec7fbd8-->
::: {.slide title="Bu Bölümde Nasıl İlerlenir ve Güncel Kalınır?"}

<!--en:123f19cf-->
[Çalışma Rehberi]{.kicker}

<!--en:33b7fe08-->
- **Hızlı kurulum (§{sec_interactive_development}–§{num:sec_hosted_notebooks}):** Kitabın not defterlerini yerel olarak `uv` ile veya geçici oturumlarda çalışma kaybetmeden Colab ve Kaggle üzerinde çalıştırmak için buradan başlayın.

<!--en:50ebd20b-->
- **Altyapı kararları (§{sec_cloud_instances}–§{num:sec_software_ecosystem}):** Bulut GPU kiralamadan, iş istasyonu toplamadan veya Hugging Face üzerinden açık ağırlıklı bir kontrol noktası benimsemeden önce bu alt bölümleri okuyun.

<!--en:ecb18b1a-->
- **Ölçekleme ve katkıda bulunma (§{sec_training_systems}–§{num:sec_utils}):** Çoklu GPU eğitimi ve LLM sunumu için §{sec_training_systems}–§{num:sec_model_serving} aralığını §{num:chap_performance} (*Hesaplama Performansı*) ile birlikte okuyun; D2L projesine katkıda bulunmak için §{sec_developers_guide} ve `d2l` yardımcıları için §{sec_utils} alt bölümlerini inceleyin.

<!--en:c10e68dc-->
- **Tamamlayıcı kaynaklar:** Bu bölümü DeepMind'ın *How to Scale Your Model* eseri, Hugging Face'in *Ultra-Scale Playbook* rehberi ve Stanford CS336 dersiyle eşleştirin.

<!--en:05480b67-->
**Sırada (§{sec_interactive_development} Not Defterleri):** Jupyter çekirdek yürütme modelinin nasıl çalıştığı, gizli durumun yeniden üretilebilirliği neden bozduğu ve `uv` ile belirlenimci yerel ortamların nasıl kurulacağı.
