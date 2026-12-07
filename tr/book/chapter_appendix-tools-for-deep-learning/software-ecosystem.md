<!--en:8265ce9c-->
# Ekosistem

<!--en:e4002bc3-->
Bu kitaptaki modellerin çoğu her adımın görünür kalması amacıyla Fashion-MNIST veya *The Time Machine* üzerinde sıfırdan eğitildi. Gerçek bir proje nadiren böyle başlar. Çoğu zaman bir başkasının çalışmasından yola çıkar: önceden eğitilmiş bir kontrol noktası, herkese açık bir veri kümesi veya bir makaleyle birlikte yayımlanan kod. Küçük bir şirketin destek taleplerini sınıflandıran bir model istediğinizi varsayalım. Hugging Face Hub üzerinde metin sınıflandırıcıları aradığınızda her birinin indirilme sayısı, pek çoğunun da bir model kartı ve kıyaslama puanı bulunan yüz binden fazla aday döner. İlk olarak hangisini denemelisiniz? Bildirilen puan sizin destek talepleriniz üzerinde de geçerli kalacak mı? Peki gelecek yıl yüklediğiniz model, bugün değerlendirdiğiniz modelle aynı olacak mı?

<!--en:8afbf452-->
Bunlar eğitimden ziyade kanıt ve kimlik sorularıdır. Yanıtlamak için harici çıktılara bir yazılım mühendisinin bağımlılıklara yaklaştığı gibi yaklaşmak gerekir: onları topluluğun tuttuğu yerlerde bulun, yalnızca sıralamalara göre değil kendi göreviniz üzerindeki ölçümlere göre değerlendirin ve hangi sürümü hangi lisans altında kullandığınızı kaydedin. Bu kayıt olmadan bir sonuç yeniden üretilemez. Üstelik iyi niyetle indirilen bir kontrol noktası, önce dosya biçimi denetlenmezse makinenizde kod çalıştırabilir. Model seçimi ile makine seçimi birbirini kısıtladığı için bu bölüm donanım bölümlerinin hemen ardından gelir. Önce modellerin, veri kümelerinin ve makalelerin nerede bulunduğuna, ardından kıyaslama testleri ile liderlik tablolarının nasıl okunacağına, bir uygulayıcıyı güncel tutan birkaç kaynağa ve son olarak indirdiklerimizi nasıl sabitleyeceğimize, denetleyeceğimize ve lisanslayacağımıza bakıyoruz.

<!--en:ab206d43-->
## Model, Veri ve Makale Kaynakları

<!--en:768d2c33-->
### Modeller

<!--en:fe38dc73-->
[Hugging Face Hub](https://huggingface.co/models), Kasım 2026 itibarıyla üç milyondan fazla açık model listeliyordu. Her model, bir model kartı ve bu kitapta kullanılan kütüphanelerle bütünleştirmeler içeren bir Git deposunda yaşar. Popülerlik uygunluğu kanıtlamaz; bu yüzden göreve göre arama yapın, güncelliği ve indirilme sayılarını kontrol edin ve model kartını okuyun. Hub'ı tamamlayan birkaç kaynak daha vardır:

<!--en:b11284eb-->
* Alibaba'nın merkezi olan [ModelScope](https://modelscope.cn/), Kasım 2026 itibarıyla 280 000'den fazla modelle Çin açık model ekosisteminin büyük bir bölümünü barındırır.

<!--en:50c40048-->
* [Kaggle Models](https://www.kaggle.com/models), Kaggle yarışma ve not defteri altyapısına doğrudan bağlı seçilmiş ağırlıkları barındırır (:numref:`sec_hosted_notebooks`).

<!--en:30e9ead0-->
* [Ollama kütüphanesi](https://ollama.com/library), yerel çalışma ortamı için paketlenmiş kısa ve seçilmiş bir model listesidir (:numref:`sec_model_serving`).

<!--en:d3a7b0b8-->
* [`timm`](https://huggingface.co/timm) geniş bir görsel omurga koleksiyonu sunar; [Civitai](https://civitai.com/) ise topluluk üretimi görüntü sentezleme kontrol noktalarını ve LoRA bağdaştırıcılarını barındırır.

<!--en:0194f28a-->
### Veri Kümeleri

<!--en:a63e5321-->
[Hugging Face Datasets](https://huggingface.co/datasets) (Kasım 2026 itibarıyla bir milyondan fazla açık veri kümesi) ve [Kaggle](https://www.kaggle.com/datasets) gözetimli öğrenme ihtiyaçlarının çoğunu karşılar. Ön eğitim ölçeğindeki metinlerde soy ağacı ham [Common Crawl](https://commoncrawl.org/) verisinden süzülmüş türevlere doğru uzanır. [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) 2024'teki ilk sürümünde 15 trilyon, daha yeni taramaları ekleyen sonraki sürümlerinde ise 18.5 trilyondan fazla belirteç barındırıyordu; çok dilli FineWeb2 aynı işleme hattını 1000'den fazla dile uygular. FineWeb artık ön eğitim için yaygın bir açık taban çizgisidir ve 2019'da T5 ile yayımlandıktan sonra C4'ün üstlendiği rolü devralmıştır. Görüntü-metin çiftleri için [DataComp](https://www.datacomp.ai/), denetimli veri kümesi oluşturma ve değerlendirmeye odaklanarak LAION'a bir alternatif sunar. Daha eski ve çok büyük derlemlere bazen yalnızca [Academic Torrents](https://academictorrents.com/) üzerinden ulaşılabilir. Kaynak ne olursa olsun tıpkı modeller gibi veri kümelerinin de sürümleri, lisansları ve belgelenmiş hata kipleri vardır. Benimsemeden önce veri kümesinin belgelerini okuyun.

<!--en:8e2f2fc8-->
### Makaleler ve Kod

<!--en:e2a51fef-->
Yeni çalışmalar ilk olarak [arXiv](https://arxiv.org/list/cs.LG/recent) üzerinde görünür. [Hugging Face Papers](https://huggingface.co/papers) günlük bir vitrin derler ve makaleleri kodlarına bağlar. Yıllar boyunca makalelerden koda ve kıyaslama testlerine uzanan temel dizin olan Papers with Code Temmuz 2025'te kapandığında bu rolü devraldı; eski adres artık oraya yönlendiriliyor ve geçmiş verileri dondurulmuş bir [arşiv](https://github.com/paperswithcode/paperswithcode-data) olarak yaşıyor. Bu olay, bir projeyi tek bir harici dizine bağımlı kılmamak için başlı başına bir nedendir. [Semantic Scholar](https://www.semanticscholar.org/) ve [alphaXiv](https://www.alphaxiv.org/) arama ve tartışmaya yardımcı olur. Yayımlanan kodlar çoğunlukla GitHub üzerinde yaşar; buradaki sorun geçmişi, yakın tarihli işlemeler ve bildirilen yeniden üretimler makalenin ötesinde somut kanıtlar sunar.

<!--en:6e3024d2-->
## Kıyaslama Testleri ve Liderlik Tabloları

<!--en:91ca44af-->
Bir liderlik tablosu modelleri tek bir ölçüme göre sıralar; oysa bir projenin kendi görevi olan bambaşka bir ölçümde iyi çalışan bir modele ihtiyacı vardır. Üstelik durağan bir kıyaslama testi zamanla yaşlanır: modeller testi doygunluğa ulaştırır ya da soruları eğitim verisine sızar. Emekliye ayrılan iki örnek her iki durumu da gösterir. On binden fazla açık model üzerinde sabit testler çalıştıran Open LLM Leaderboard, modeller testleri doyurunca 2024'te test takımını yeniledi ve 2025'te tamamen kapatıldı. Şubat 2026'da ise OpenAI, veri kirlenmesini ve doğru düzeltmeleri reddeden birim testlerini gerekçe göstererek kodlama etmenlerine yönelik gerçek GitHub sorunlarından oluşan SWE-bench Verified sonuçlarını bildirmeyi bıraktı ve bunun yerine daha zorlu olan [SWE-bench Pro](https://labs.scale.com/leaderboard/swe_bench_pro) testini önerdi. Bu nedenle model seçimi birkaç farklı kanıt türünü bir araya getirir:

<!--en:d3bacae0-->
* Eski adları LMArena ve Chatbot Arena olan [Arena](https://arena.ai/), modelleri kör ikili insan tercihlerine göre sıralar. Site kullanıcılarının ortalama olarak neyi tercih ettiğini ölçer; bu tercih hedef görevin ihtiyacından farklı olabilir.

<!--en:42dca9b9-->
* [LiveBench](https://livebench.ai/), düzenli aralıklarla yeni sorular yayımlayıp en yenilerini gizli tutarak veri kirlenmesini sınırlar.

<!--en:d1744061-->
* Kodlama etmenleri için [SWE-bench](https://www.swebench.com/) gibi yetenek kıyaslamaları her yetenek için ayrı kıyaslama kalıbını izler; matematik, uzun bağlam ve güvenlik alanlarının kendine özgü kıyaslama testleri vardır.

<!--en:9c20ed5c-->
* [Artificial Analysis](https://artificialanalysis.ai/), modeller ve sağlayıcılar genelinde kaliteyi, fiyatı ve gecikmeyi birlikte ölçer.

<!--en:6a48e4e7-->
* [OpenRouter sıralamaları](https://openrouter.ai/rankings), modelleri müşterilerin gönderdiği belirteç sayısına göre dizer; bu açıklanmış tercih özellikle kalite liderlik tablolarıyla çeliştiği noktalarda çok öğreticidir.

<!--en:84a5c2af-->
Bir kısa liste oluşturduktan sonra hedef görevden küçük bir değerlendirme kümesi kurun ve her adayı bu kümede çalıştırın. Bir liderlik tablosunda yan yana oturan modeller hedef görev üzerinde çoğu zaman tablo puanlarından çok daha büyük farklar gösterir ve sıralamaları da her zaman aynı kalmaz. Bu kitap boyunca uygulanan değerlendirme disiplini (ayrılmış test verisi, anlamlı taban çizgileri, hata analizi), modelleri eğitirken olduğu kadar *seçerken* de geçerlidir.

<!--en:461bb693-->
## Bilgi Kaynakları

<!--en:6ec61dba-->
Her gün yeni modeller, makaleler ve araçlar çıkıyor ve hiç kimse her duyuruyu okuyamaz. Bilinçli seçilmiş küçük bir kaynak kümesini değerlendirmek, kesintisiz bir akışı izlemekten çok daha kolaydır. Kasım 2026 itibarıyla işlevsel bir seçki şöyledir:

<!--en:c6cd78cc-->
* Açık ağırlıklı sürümleri, nicemlemeleri, donanım ölçümlerini ve yeniden üretim denemelerini paylaşan [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) topluluğu.

<!--en:66bd6769-->
* arXiv'e her gün gelen yüzlerce makale yerine Hugging Face Papers üzerindeki günlük seçki.

<!--en:288c3869-->
* Andrew Ng'nin [*The Batch*](https://www.deeplearning.ai/the-batch/), Jack Clark'ın [*Import AI*](https://importai.substack.com/) veya Sebastian Raschka'nın [*Ahead of AI*](https://magazine.sebastianraschka.com/) bültenleri gibi tek bir teknik bülten.

<!--en:8772f5e3-->
* Sistem konuları için [GPU MODE](https://github.com/gpu-mode/lectures) dersleri ve topluluğu, açık araştırmalar içinse [EleutherAI topluluğu](https://www.eleuther.ai/community).

<!--en:2dce62e7-->
Laboratuvarlar sonuçlarını sosyal medyada duyurur. Sosyal medyayı sonuçları keşfetmek için kullanın, ancak kaynak gösterirken makaleye veya model kartına atıf yapın. Bu bölümün girişi (:numref:`chap_appendix_tools`) uzun soluklu başvuru kaynaklarını listeler.

<!--en:c3787fe1-->
## Harici Çıktıların Yönetimi

<!--en:42c34af9-->
### Sabitlenmiş Sürümler

<!--en:5dde2c97-->
Bir model ağırlıklarından daha fazlasıdır. Belirteçleyici, ön işleme, yapılandırma, lisans ve sürümün tamamı bir sonucun yeniden üretilip üretilemeyeceğini belirler (:numref:`fig_tools_model_artifact`).

<!--en:a375b7c0-->
![Yeniden kullanılabilir bir model çıktısı; yapılandırmayı, ağırlıkları, ön işlemeyi, belgeleri ve değişmez bir sürümü bir araya getirir.](../img/tools-ecosystem-artifact.svg)

<!--en:45b964ab-->
Merkez depoları birer Git deposudur ve depo sahibi yeni bir işleme gönderdiğinde `main` dalı ilerler. Yarın da aynı dosyaları yüklemek için belirli bir işlemeyi indirin:

<!--en:8b3d1c8c-->
Küçük bir bildirim kaydı model kimliğini açıkça kayıt altına alır. Üretim ortamında buna dosya özetlerini, kütüphane sürümlerini ve değerlendirme kaydını da ekleyin:

<!--en:72f399f3-->
Aynı sabitleme ilkesi *türetilmiş* çıktılar için de geçerlidir. Temel modelinin sürümü belirtilmeyen bir LoRA bağdaştırıcısı eksiktir; nicemlenmiş bir dönüşüm ise (GGUF veya AWQ, bkz. :numref:`sec_model_serving`) kaynağa olan sayısal sadakati ayrıca denetlenmesi gereken yeni bir çıktıdır. `Artifact` içindeki `parent` alanı, türetilmiş bir çıktının hangi çıktıdan üretildiğini kaydeder.

<!--en:3800e5b4-->
### Güvenlik ve Lisanslar

<!--en:0adddbdb-->
İndirilen bir model, herhangi bir üçüncü taraf kütüphaneyle aynı güvenlik ve lisanslama sorularını taşıyan bir yazılım tedarik zinciri girdisidir:

<!--en:cdae7bcc-->
* Yalnızca tensör tutan bir kapsayıcı olan **safetensors** biçimini tercih edin. Eski pickle tabanlı kontrol noktaları yüklendiğinde keyfi kod çalıştırabilir. Hub bu tür dosyaları bilinen kötücül örüntülere karşı tarar; bu tarama riski azaltsa da ortadan kaldırmaz.

<!--en:99d287cc-->
* `trust_remote_code=True` seçeneği depodaki Python kodunu kendi makinenizde çalıştırır. O kodu okuyup sabitleyin ve bu bayrağı yalnızca mimari zorunlu kıldığında kullanın.

<!--en:22d9c135-->
* "Açık" sıfatı çok geniş bir lisans yelpazesini kapsar: izin verici Apache veya MIT ağırlıkları, ticari eşikler koyan kabul edilebilir kullanım lisansları, yalnızca araştırma amaçlı sürümler ve koşullarını hesap bazında onayladığınız erişim kontrollü modeller. Bir depo sürümler arasında lisans değiştirebileceğinden sabitlenmiş sürümün lisansını kaydedin.

<!--en:79328723-->
* Merkez istemcileri indirdikleri her dosyayı önbelleğe alır ve `~/.cache/huggingface` altında onlarca ila yüzlerce gigabayt birikmesi olağandır. `hf cache ls` önbelleği listeler, `hf cache rm` bir depoyu veya sürümü siler ve `hf cache prune` artık hiçbir dal veya etiketin işaret etmediği sürümleri yarım kalmış indirmelerle birlikte temizler.

<!--en:cdabafa9-->
Bu alışkanlıklarla bir merkezde bulunan model; gerekçelendirebileceğiniz, yeniden üretebileceğiniz ve denetleyebileceğiniz bir bağımlılığa dönüşür. Çözmedikleri tek soru modelin göreviniz için yeterince iyi olup olmadığıdır; buna yalnızca kendi veriniz üzerinde yapılacak bir değerlendirme yanıt verir ve aşağıdaki alıştırmalar iki modeli birbirinden ayırmak için böyle bir değerlendirmenin ne büyüklükte olması gerektiğini gösterir.

<!--en:30ac03ff-->
## Özet

<!--en:74114123-->
Önceden eğitilmiş modeller, veri kümeleri ve makaleler çoğunlukla Hugging Face Hub ile onu tamamlayan kaynaklarda ve arXiv üzerinde bulunur. Tercih sıralamaları, kirlenmeye dirençli kıyaslama testleri, yetenek kıyaslamaları ve fiyat-gecikme verileri birbirinden farklı özellikleri ölçer; üstelik modeller testleri doyurdukça veya ezberledikçe bu testler emekliye ayrılır, dolayısıyla tek bir liderlik tablosu seçimi tek başına belirleyemez. Model seçimi, kendi görevinizden oluşturulan hata çubuklu küçük bir değerlendirmeye dayanır. Her harici çıktı bir tedarik zinciri bağımlılığıdır: sürümünü sabitleyin, safetensors biçimini tercih edin, uzak kodu inceleyin ve lisansıyla birlikte üst kaynağını kaydedin.

<!--en:2294243a-->
## Alıştırmalar

<!--en:e809b666-->
1. **Arena üzerindeki puan farkları.** Arena (eski adıyla LMArena), ikili oylara :numref:`sec_regularized` içindeki Bradley-Terry modelini uydurur :cite:`Chiang.Zheng.Sheng.ea.2024` ve puanları Elo ölçeğinde raporlar. Beraberlikler ihmal edildiğinde A modelinin B modelini yenme olasılığı, $R_A$ ve $R_B$ raporlanan puanlar olmak üzere şöyledir:
   $$P(A \succ B) = \frac{1}{1 + 10^{-(R_A - R_B)/400}},$$
    1. 10, 20, 50 ve 100 puanlık $R_A - R_B$ farkları için bu olasılığı hesaplayın.
    1. $P(A \succ B)$ ifadesini $R_A = R_B$ çevresinde doğrusallaştırın ve benzer güçteki iki model arasındaki $v$ bağımsız oydan tahmin edilen $R_A - R_B$ farkının yaklaşık $347/\sqrt{v}$ puan standart hataya sahip olduğunu gösterin. 20 puanlık bir farkın sıfırdan iki standart hata uzakta olması için kaç oy gerekir?
    1. A modeli tüm oylar genelinde B modelinin 20 puan önündedir. Sizin görevinize benzeyen istemlerde kullanılan %10 oy içinde ise B modeli %60 kazanıyor. Geriye kalan oylarda A modelinin kazanma oranı nedir? Bu sonuç A ile B arasında seçim yapmak açısından ne anlama gelir?
   :exlabel:`ex_software-ecosystem-rating-gaps`

<!--en:9ecaecba-->
1. **Bir sürüm neyi sabitler?** Bir Hugging Face deposuna `main` dalıyla, `v1.0` gibi bir etiketle, `refs/pr/3` gibi bir çekme isteği başvurusuyla veya 40 karakterlik bir işleme özetiyle başvurulabilir.
    1. Bu tanımlayıcılardan hangileri her zaman aynı dosyalara işaret eder ve hangileri yarın farklı dosyalara işaret edebilir? Bunların her birini kim hareket ettirebilir? Veri kümesi depoları da aynı biçimde adreslenir ve `HuggingFaceFW/fineweb` önceki her sürümü `v1.3.0` gibi kendi adını taşıyan bir dalda tutar. Bir eğitim bildirimi bu veri kümesinin hangi tanımlayıcısını kaydetmelidir?
    1. Bir deponun sabitlenmiş işlemesi, `auto_map` girdisi `"AutoModelForCausalLM": "other-org/shared-code--modeling.MyModel"` olan bir `config.json` içeriyor. `trust_remote_code=True` verildiğinde `transformers` paketi `other-org/shared-code` deposundan `modeling.py` dosyasını içe aktarır. `transformers/dynamic_module_utils.py` içindeki `get_class_from_dynamic_module` fonksiyonunu okuyun. Yalnızca kendi işlemenizle `revision` argümanı verdiğinizde `modeling.py` dosyasının hangi sürümü çalışır ve bu nedenle bildirim kaydının neyi içermesi gerekir?
    1. İlgili tüm depolar birer işlemeye sabitlendiğinde bile yüklenen modelin çıktılarını değiştirmeye devam eden ve bu depoların tamamının dışında kalan üç girdi sayın.

<!--en:da79bc8c-->
1. [code] **Yükleme sırasında çalışan kod.** Python'un `pickle` modülü bir nesneyi, nesnenin `__reduce__` metodunun döndürdüğü çağrılabilir nesneyi yine onun döndürdüğü argümanlarla çağırarak yeniden kurar.
    1. `__reduce__` metodu `(print, ("code ran during load",))` döndüren bir sınıf yazın. Bir örneğini bir tensör de tutan bir sözlüğün içinde `torch.save` ile kaydedin ve dosyayı `torch.load` ile iki kez yükleyin: bir kez varsayılan argümanlarla, bir kez de `weights_only=False` ile. Her iki durumda ne olur? Aynı zamanda `model.safetensors`, `tf_model.h5` ve `flax_model.msgpack` dosyalarını da barındıran `openai-community/gpt2` deposundaki hangi dosya aynı pickle çözme düzeneğiyle okunur?
    1. `weights_only=True` seçildiğinde `torch.load` yine pickle işlem kodu akışını yorumlar ancak yalnızca izin verilen bir sınıf ve fonksiyon listesini kabul eder. PyTorch 2.5.1 ve önceki sürümlerde bu kısıtlama aşılabiliyordu; öyle ki özel hazırlanmış bir dosyayı yüklemek keyfi kod çalıştırıyordu (CVE-2025-32434). Bir safetensors yükleyicisi neden böyle bir izin listesine ihtiyaç duymaz? Güvenmediğiniz bir depodan safetensors modeli yüklediğinizde geriye hangi riskler kalır?

<!--en:9800612e-->
1. [extended] **Göreve özgü model seçimi.** ● Kendi alanınızdaki destek sorularını yanıtlamak veya işlediğiniz belgelerden alanlar çıkarmak gibi iyi bildiğiniz bir görev seçin.
    1. Arena veya LiveBench, görevinizin gerektirdiği yeteneğe yönelik bir kıyaslama testi ve Artificial Analysis kullanarak üç modelden oluşan bir kısa liste çıkarın. Sıralamalar nerede ayrışıyor? Her uyuşmazlığı ilgili liderlik tablolarının neyi ölçtüğü üzerinden açıklayın.
    1. Görevinizden bir değerlendirme kümesi oluşturun. Seçiminizi değiştirecek en küçük doğruluk farkı için :numref:`subsec_mdl-paired-comparisons` içindeki eşleştirilmiş karşılaştırma standart hata analiziyle küme boyutunu belirleyin. Rastgele bir taban çizgisi ile en sık yanıt veya anahtar sözcük eşleştirme gibi basit bir sezgisel taban çizgisi ekleyin.
    1. Kısa listedeki modelleri ve taban çizgilerini bu küme üzerinde çalıştırın. Her puanı kendi standart hatasıyla ve iki model arasındaki her farkı eşleştirilmiş standart hatasıyla raporlayın. Hangi farklar istatistiksel olarak ayrışıyor ve kendi sıralamanız liderlik tablolarıyla uyuşuyor mu?

    *Chip Huyen, [Machine Learning Systems Design](https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html), "Model selection" bölümünden uyarlanmıştır.*
   :exlabel:`ex_software-ecosystem-pick-task-you-care`

<!--en:994bc08b-->
1. [code] **Sıfırdan tensör kapsayıcısı.** ● Bir safetensors dosyası; küçük sonlu 8 baytlık işaretsiz bir $N$ tamsayısından, $N$ baytlık UTF-8 JSON üst bilgisinden ve bir bayt tamponundan oluşur. Üst bilgi her tensör adını kendi `dtype` değerine (`"F32"` veya `"I64"` gibi), `shape` dizisine ve tampon başlangıcına göre bayt konumlarından oluşan `[begin, end)` çifti biçimindeki `data_offsets` değerine eşler. İsteğe bağlı `__metadata__` anahtarı dizgeleri dizgelere eşler. Tensörler küçük sonlu bayt sırasıyla ve satır öncelikli düzende saklanır.
    1. Yalnızca `json`, `struct` ve `numpy` kullanarak NumPy dizileri sözlükleri için `save_tensors(path, tensors, metadata)` ve `load_tensors(path)` fonksiyonlarını yazın. Kaydetme ve geri okuma döngüsünün dizileri bire bir koruduğunu doğrulayın. Ortamda `safetensors` paketi kuruluysa `safetensors.numpy.load_file` fonksiyonunun sizin dosyalarınızı okuduğunu da doğrulayın.
    1. `load_tensors` fonksiyonuna tamponun geri kalanını okumadan tek bir adlandırılmış tensörü `np.memmap` üzerinden yükleyen bir argüman ekleyin.
    1. İki HTTP aralık isteği kullanarak `openai-community/gpt2` deposunun `607a30d783dfa663caf39e06633721c8d4cfcd7e` sürümündeki `model.safetensors` dosyasının yalnızca üst bilgisini okuyun ve şekillerden saklanan değer sayısını hesaplayın. Bu sayı GPT-2 small modelinin 124 milyon parametresini neden aşar?
    1. Bilinmeyen bir kaynaktan gelen bir üst bilgiye güvenmeden önce bir yükleyicinin yapması gereken denetimleri sıralayın. Her denetimi ihlal eden birer bozuk dosya oluşturun ve yükleyicinizin tamamını reddettiğini doğrulayın.

<!--en:22e59a86-->
[Tartışmalar](https://d2l.discourse.group/t/36845)

<!--en:76552394-->
Ekosistem: önceden eğitilmiş modeller, veri kümeleri, liderlik tabloları ve tedarik zinciri güvenliği<br>**model merkezleri · FineWeb ve DataComp · kıyaslama kirlenmesi · Arena Elo · işleme sabitleme · safetensors ve pickle · lisanslama**

<!--en:5722cf67-->
::: {.slide title="Harici Çıktılar Tedarik Zinciri Bağımlılıklarıdır"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:14a8fba9-->
- **1. Keşif ve alan seçimi:** 3M+ açık kontrol noktası arasından kısa liste çıkarın ve liderlik tablosu puanlarının kendi alan verinizde geçerli kalıp kalmadığını doğrulayın.

<!--en:fccf1f95-->
- **2. Bit düzeyinde kimlik ve yeniden üretilebilirlik:** Ağırlıkların, yapılandırmanın ve belirteçleyicinin tam 40 karakterlik Git işleme SHA değerini kilitleyin; böylece çalıştırmalar altı ay sonra da özdeş kalsın.

<!--en:e243832e-->
- **3. Güvenlik ve yasal uyumluluk:** Pickle uzaktan kod yürütme açıklarını önlemek için `safetensors` kullanın ve devreye almadan önce ilgili işlemenin lisans koşullarını doğrulayın.

<!--en:4a283476-->
::: {.slide title="Topluluk Modelleri ve Ağırlıkları Nerede Barındırır?"}

<!--en:a1e47a6f-->
[Model Depoları]{.kicker}

<!--en:66042de8-->
- **Temel ve küresel merkezler:** Hugging Face Hub (`safetensors` ve model kartları içeren $3\text{M+}$ Git tabanlı depo) ve ModelScope ($280\text{K+}$ model).

<!--en:ba0384eb-->
- **Barındırılan ve yerel çıkarım katalogları:** Kaggle Models indirme gerektirmeden doğrudan `/kaggle/input` altına bağlanırken, Ollama nicemlenmiş GGUF ağırlıklarını ve sohbet şablonlarını paketler.

<!--en:42d5fa29-->
- **Alan koleksiyonları:** `timm` PyTorch görsel omurgalarını standartlaştırır, Civitai ise difüzyon bağdaştırıcılarını barındırır.

<!--en:5011ce52-->
::: {.slide title="Açık Veri Kümeleri ve Web Ölçeğinde Ön Eğitim Soy Ağacı"}

<!--en:0cfcd846-->
[Veri Depoları]{.kicker}

<!--en:97d1ae16-->
- **Web ölçeğinde metin ön eğitim soy ağacı:** Ham Common Crawl WARC arşivleri $\to$ süzülmüş **C4** (T5, 2019) $\to$ **FineWeb** ($15\text{T}\to 18.5\text{T+}$ tekilleştirilmiş belirteç) ve **FineWeb2** ($1{,}000+$ dil).

<!--en:325f6874-->
- **Gözetimli ve çok kipli derlemler:** HF/Kaggle Datasets Arrow akışı sağlar, **DataComp** denetlenebilir görüntü-metin çiftleri derler ve Academic Torrents çok terabaytlık arşivleri dağıtır.

<!--en:a8bd8adf-->
::: {.slide title="Makaleleri, Kodu ve Yeniden Üretimleri İzleme"}

<!--en:dc34dc41-->
[Araştırma Keşfi]{.kicker}

<!--en:f5cd3ea0-->
- **Birincil keşif kanalları:** **arXiv** (`cs.LG`, `cs.CL`, `cs.CV`), **Hugging Face Papers** (ön baskıları doğrudan ağırlıklara, veri kümelerine ve GitHub koduna bağlar) ve **Semantic Scholar / alphaXiv**.

<!--en:77cfe49d-->
- **Papers with Code dersi (Temmuz 2025'te kapandı):** Merkezi kıyaslama dizinleri kapanabilir; derleme veya değerlendirme hattınızı asla tek bir harici sitenin ayakta kalmasına bağımlı kılmayın.

<!--en:e37abf3d-->
::: {.slide title="Durağan Liderlik Tabloları Neden Yaşlanır ve Doyar?"}

<!--en:594ccb1e-->
[Kıyaslama Testi Aşınması]{.kicker}

<!--en:70a153c2-->
- **Üç aşınma mekanizması (Goodhart yasası):** Web taramalarında test kümesi kirlenmesi, binlerce kontrol noktası birleştirmesi boyunca seçim aşırı öğrenmesi ve kusurlu birim testlerinde tavan doygunluğu.

<!--en:c6e0f98e-->
- **Önemli emeklilikler:** Durağan **Open LLM Leaderboard** görev doygunluğu sonrasında 2025'te kapatıldı; **SWE-bench Verified** ise yerini kirlenmeye dirençli **SWE-bench Pro** testine bıraktı (Şubat 2026).

<!--en:25e20a8e-->
::: {.slide title="Birbirini Tamamlayan Beş Model Kanıtı Türü"}

<!--en:0db7f655-->
[Adayları Değerlendirme]{.kicker}

<!--en:4a924f3b-->
- **İnsan tercihi ve dinamik testler:** **Arena** (`arena.ai`) kör ikili insan tercihini (Elo) ölçerken, **LiveBench** kirlenmeyi yenmek için gizli tutulan nesnel soruları döndürür.

<!--en:1bd88520-->
- **Yetenekler, ekonomi ve hacim:** Alan yetenek takımlarını (SWE-bench Pro), **Artificial Analysis** ölçümlerini (kaliteye karşı belirteç/s ve milyon belirteç başına $\$/\text{M}$) ve **OpenRouter** üretim belirteç hacmini birleştirin.

<!--en:7d746d8f-->
::: {.slide title="İkili Arena Derecelendirmelerinin İstatistiksel Çözünürlüğü"}

<!--en:562533ca-->
[Bradley-Terry Elo Matematiği]{.kicker}

<!--en:4e0e18dd-->
- **Örneklem büyüklüğü gereksinimi:** $+20$ Elo farkının ($52.9\%$ kazanma oranı) yalnızca $2\,\text{SE}$ sınırına ulaşması için bile **$v \ge (347/10)^2 \approx 1{,}204$ başa baş oy** gerekir.

<!--en:0d249d00-->
- **Alan karışımı tersinmesi:** Küresel ölçekte $+20$ Elo önde giden bir model, sizin alan görevinize uyan $10\%$ istem üzerinde hâlâ **$40\%\text{--}60\%$** oranında kaybedebilir.

<!--en:5c9dca94-->
::: {.slide title="Göreve Özgü Değerlendirme Disiplini"}

<!--en:0275ea91-->
[Kendi Alanınız İçin Seçim]{.kicker}

<!--en:142e625a-->
- **1. 3–4 adaylık kısa liste çıkarın:** Açık liderlik tablolarını lisans, parametre sayısı ve VRAM/gecikme tavanına göre süzün.

<!--en:9ec971e6-->
- **2. Eşleştirilmiş alan değerlendirme kümesini boyutlandırın:** Gerçek iş akışı girdilerinden örneklem alın, eşleştirilmiş standart hata $\text{SE} = \sqrt{(p_{10} + p_{01})/n}$ ile $n$ boyutunu belirleyin ve basit sezgisel taban çizgileri ekleyin.

<!--en:5e6e3436-->
- **3. Uyuşmayan çiftleri inceleyin:** Devreye almadan önce Model A $\neq$ Model B olan örnekleri denetleyin.

<!--en:68c1aca9-->
::: {.slide title="Yeniden Üretilebilir Bir Model Çıktısının Anatomisi"}

<!--en:e92caa5b-->
[Çıktı Kimliği]{.kicker}

<!--en:178563f0-->
Bir "model" hiçbir zaman yalnızca bir ağırlık tensörü dosyası değildir; tahminlerini yeniden üretmek birbirine bağlı beş bileşeni değişmez bir sürümde kilitlemeyi gerektirir:

<!--en:490035e7-->
- **1. Yapılandırma (`config.json`, `generation_config.json`):** Mimari hiperparametreleri, RoPE ölçeklemesi ve varsayılan örnekleme/durdurma belirteçleri.

<!--en:33d6d0b8-->
- **2. Ağırlıklar (`*.safetensors`):** Kesin sayısal veri tipinde veya nicemleme biçiminde tensör parametreleri.

<!--en:da602b6f-->
- **3. Ön işleme ve belirteçleyici (`tokenizer.json`, sohbet şablonu):** Sözcük dağarcığı birleştirmeleri, özel belirteç kimlikleri ve sistem/kullanıcı rol biçimlendirmesi.

<!--en:e544f7a4-->
- **4. Belgeler ve lisans (`README.md`, `LICENSE`):** İlgili sürümdeki kullanım amacı, değerlendirme sonuçları ve yasal koşullar.

<!--en:ab1c100a-->
- **5. Değişmez sürüm (40 karakterlik Git SHA):** Dört bileşenin tamamını tek bir zaman noktasında kilitler.

<!--en:08d7f53a-->
::: {.slide title="Değişmez Sürümleri Sabitleme ve Bildirim Kaydetme" layout="tight"}

<!--en:f61edcd4-->
[Bağımlılık Kilitleme]{.kicker}

<!--en:23dce963-->
Merkez depoları birer Git deposudur: `main` dalı, bir sürüm etiketi (`v1.0`) veya çekme isteği başvurusu (`refs/pr/3`) yarın depo sahibi tarafından taşınabilir veya zorla üzerine yazılabilir.

<!--en:6f9f2502-->
- **40 karakterlik işleme SHA değerini sabitleyin:**

<!--en:918d9582-->
- **`parent` ile soy ağacını izleyin:** Bir LoRA bağdaştırıcısı veya nicemlenmiş GGUF/AWQ dışa aktarımı, türetildiği temel modelin tam `parent` işleme SHA değeri kaydedilmeden eksiktir.

<!--en:9c7befea-->
::: {.slide title="Değişmez Sürümleri Sabitleme ve Bildirim Kaydetme (Kod)" layout="tight"}

<!--en:f61edcd4-2-->
[Bağımlılık Kilitleme]{.kicker}

<!--en:f80d8a47-->
::: {.slide title="Kontrol Noktası Güvenliği: Pickle Açıkları ve Safetensors"}

<!--en:ad78bed4-->
[Güvenli Seri Çözme]{.kicker}

<!--en:10ed3fea-->
- **Eski `pickle` kontrol noktaları (`.bin` / `.pt`) neden tehlikelidir?** `pickle`, `__reduce__` işlem kodu yükleme sırasında keyfi Python çağrılabilirlerini çalıştıran bir yığın sanal makinesidir; bu nedenle böyle bir dosyayı yüklemek (örneğin `torch.load(..., weights_only=False)`) keyfi kod çalıştırır; üstelik `weights_only=True` izin listesi bile aşılmıştır (**CVE-2025-32434**).

<!--en:46655f28-->
- **`safetensors` neden tasarım gereği güvenlidir?** 8 baytlık üst bilgi boyutunu, saf UTF-8 JSON üst bilgisini (`dtype`, `shape`, `[begin, end)` konumları) ve düz tensör baytlarını saklar; çalıştırılabilir hiçbir işlem kodu içermez ve anında sıfır kopyalı `mmap` sağlar.

<!--en:d67db5d6-->
::: {.slide title="Uzak Kodu, Lisansları ve Yerel Önbellek Şişmesini Denetleme"}

<!--en:16511db8-->
[Tedarik Zinciri İşletimi]{.kicker}

<!--en:226c3219-->
- **1. `trust_remote_code=True` ve `auto_map`:** Depodaki `.py` dosyalarını çalıştırır; `config.json` harici bir kod deposuna başvuruyorsa **her iki** işleme SHA değerini de sabitleyin.

<!--en:61463762-->
- **2. Sabitlenen SHA noktasındaki lisans:** Apache-2.0/MIT lisanslarını özel kabul edilebilir kullanım sınırlarından veya ticari olmayan CC-BY-NC ağırlıklarından ayırın.

<!--en:bd5b8c10-->
- **3. Önbellek disk temizliği:** `~/.cache/huggingface` içindeki bayat dosyaları `hf cache ls`, `hf cache rm` ve `hf cache prune` ile inceleyip temizleyin.

<!--en:d116609d-->
::: {.slide title="Yüksek Sinyalli Bir Bilgi Seçkisi Oluşturma"}

<!--en:36b7e254-->
[Güncel Kalma]{.kicker}

<!--en:17dcb972-->
Her gün yüzlerce ön baskının ve model yüklemesinin yapıldığı ortamda kesintisiz sosyal medya akışı yerine küçük ve doğrulanabilir bir birincil kaynak kümesi kullanın:

<!--en:8f84d772-->
- **Günlük ve haftalık araştırma seçkisi:**
  - **Hugging Face Papers:** Doğrudan koda ve ağırlıklara bağlanan topluluk seçkisi günlük ön baskılar.
  - **Tek bir teknik bülten:** Örneğin Sebastian Raschka'nın *Ahead of AI*, Jack Clark'ın *Import AI* veya Andrew Ng'nin *The Batch* bülteni.

<!--en:6a63e0dc-->
- **Sistemler, çekirdekler ve deneysel doğrulama:**
  - **`r/LocalLLaMA` ve `llama.cpp` tartışmaları:** Gerçek dünya nicemleme testleri, iş hacmi sayıları ve yeniden üretim raporları.
  - **GPU MODE ve EleutherAI:** Derinlemesine çekirdek dersleri, dağıtık eğitim hata analizleri ve açık ön eğitim araştırmaları.

<!--en:43c8a806-->
- **Atıf kuralı:** Duyuruları keşif için kullanın, ancak her zaman birincil makaleyi, veri sayfasını veya model kartını doğrulayıp kaynak gösterin.

<!--en:c041d63c-->
::: {.slide title="Kavram Kontrolü: Liderlik Tabloları, Sabitleme ve Güvenlik"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:e05a9405-->
Tedarik zinciri ve değerlendirme muhakemenizi şu üç soru üzerinde sınayın:

<!--en:d9f19391-->
1. İki model $v = 400$ başa baş oydan sonra Arena liderlik tablosunda birbirinden $15$ Elo puan uzakta duruyor. Bu fark istatistiksel olarak anlamlı mıdır?

<!--en:b7e96963-->
2. İşleme hattınızdaki her depo 40 karakterlik bir işleme SHA değerine sabitlenmiş ve `model.safetensors` yüklüyor. Merkez depolarının *dışında* kalan ve makineler arasında modelin çıktılarını yine de değiştirebilen üç etken sayın.

<!--en:19f62a62-->
3. `openai-community/gpt2` (GPT-2 small, $124\text{M}$ parametre) modelinin `safetensors` üst bilgisini inceliyor ve dosyadaki tensör şekillerini toplayarak $\sim 137\text{M}$ değer buluyorsunuz. Dosya üst bilgisi toplamı neden $124\text{M}$ sayısını aşar?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:5f20bca3-->
1. **Hayır.** $v = 400$ oyla standart hata $\text{SE} \approx 347 / \sqrt{400} = 17.35$ Elo puanıdır. $15$ puanlık fark sıfırdan $1\,\text{SE}$ değerinden bile daha az uzaktadır (tamamen örnekleme gürültüsü içindedir).

<!--en:8e32f93a-->
2. (i) **Çıkarım motoru / çekirdek sürümleri ve donanım kayan nokta birleşme sırası** (CUDA/cuBLAS/vLLM sürümü, GPU mimarisi, indirgeme sırasını değiştiren yığın boyutu); (ii) **sistem istemi / sohbet şablonu sarmalayıcısı veya çalışma zamanı saati/araç çıktıları**; (iii) **tohumlanmamış veya donanıma bağımlı PRNG örneklemesi** (`temperature > 0`).

<!--en:18602965-->
3. Dosya parametre olmayan tamponları da saklar: 12 katmanın her birinde $1 \times 1 \times 1024 \times 1024$ şekilli `attn.bias` nedensel dikkat maskeleri yer alır ($12 \times 1024^2 \approx 12.6\text{M}$ değer). Bunlar 124.4M parametreye eklendiğinde tam olarak üst bilgi toplamı elde edilir.

<!--en:72fb60e6-->
::: {.slide title="Özet: Açık Kaynak Ekosisteminde Yol Bulma"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:997bdde2-->
| Ekosistem katmanı | Yaygın hata kipi | Mühendislik en iyi uygulaması |

<!--en:dacb4f13-->
| **Model ve veri kümesi keşfi** | Toplam indirilme sayısına veya sosyal medya heyecanına göre seçmek | Göreve, lisansa, güncelliğe ve mimari uyumuna göre süzün; model ve veri kümesi kartlarını okuyun |

<!--en:c705f39c-->
| **Liderlik tablosu yorumu** | Tek bir durağan tabloyu mutlak gerçek kabul etmek | Arena, LiveBench, yetenek takımları, Artificial Analysis ve OpenRouter hacmini birlikte değerlendirin |

<!--en:3565369e-->
| **Model seçimi** | Liderlik tablosu birincisini alan testi yapmadan devreye almak | Eşleştirilmiş standart hatayla boyutlandırılmış göreve özgü değerlendirme kümesi kurun ve basit taban çizgileriyle karşılaştırın |

<!--en:185c98b6-->
| **Sürüm yeniden üretilebilirliği** | `revision="main"` veya kayan sürüm etiketleri yüklemek | Değişmez 40 karakterlik Git işleme SHA değerlerini sabitleyin ve dondurulmuş bir bildirimde `parent` soy ağacını kaydedin |

<!--en:b316cb0c-->
| **Kontrol noktası güvenliği** | Güvenilmeyen pickle `.bin` / `.pt` dosyalarını veya incelenmemiş uzak kodu yüklemek | `safetensors` şart koşun; başvurulan tüm depolardaki `trust_remote_code=True` modüllerini denetleyip sabitleyin |

<!--en:aca7f132-->
| **Lisanslama ve disk temizliği** | "Açık ağırlık" ifadesini Apache-2.0 sanmak; diskleri önbellek dosyalarıyla doldurmak | Sabitlenen işlemenin tam lisansını kaydedin ve `~/.cache/huggingface` dizinini `hf cache prune` ile temizleyin |
