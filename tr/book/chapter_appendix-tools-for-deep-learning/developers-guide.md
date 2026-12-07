<!--en:5079c8f0-->
# Katkıda Bulunanlar Kılavuzu

<!--en:0353d411-->
Şimdiye dek bu kitabın pek çok not defterini çalıştırdınız; belki kafanızı karıştıran bir cümleye, bir denklemde yeri karışmış bir alt simgeye veya daha yeni bir kütüphaneyle hata veren bir hücreye rastlamışsınızdır. Yapılan bir düzeltme, o metin veya kodun yer aldığı her yerde görünmelidir: web sitesinde, PDF sürümünde, her çerçevenin not defterinde ve aynı hücreyi alıntılayan slaytta. Tek satırlık bir düzeltme bütün bu yerlere nasıl ulaşır ve hiçbir şeyi bozmadığından nasıl emin oluruz?

<!--en:43ed6569-->
Kitap, açık kaynaklı yazılımlar nasıl sürdürülüyorsa öyle sürdürülür. Her sayfa sürüm kontrolü altındaki tek bir Markdown dosyasından gelir, bir derleme sistemi diğer her şeyi bu dosyalardan türetir ve dokunduğu not defterleri hatasız çalışıp site oluşturulduğunda değişiklik incelemeye hazır hale gelir. Aşağıda derleme yapısını, değişiklik önermek için kullanılan Git iş akışını, kodlama etmenlerinin isteğe bağlı kullanımını ve bir değişikliğin geçmesi gereken denetimleri açıklıyoruz. Belgelerinin çalışabilir olması gereken her makine öğrenmesi deposunda aynı kaygılar ortaya çıkar.

<!--en:17cc5f72-->
## Derleme Sistemi

<!--en:cce63472-->
### Tek Kaynak, Çok Sayıda Çıktı

<!--en:10692b44-->
Her bölüm tek bir Markdown dosyasında saklanır; bu bölümün dosyası `chapter_appendix-tools-for-deep-learning/developers-guide.md` şeklindedir. Derleme sistemi diğer her şeyi bu kaynaklardan türetir:

<!--en:0f3d901b-->
Bu tasarımın uygulamada üç sonucu vardır:

<!--en:331e41ed-->
* **Üretilmiş dosyaları asla düzenlemeyin.** Bir `.qmd` veya `.ipynb` dosyasında yapılan düzenleme bir sonraki derlemede silinir. Bunun yerine `.md` kaynağını düzenleyip yeniden üretin.

<!--en:1d67e654-->
* **Çerçeve sekmeleri tek bir dosyada yaşar.** `%%tab pytorch` etiketi taşıyan bir kod bloğu yalnızca PyTorch görünümünde yer alır; etiketsiz bir Python bloğu ise dosyanın ürettiği her not defterinde görünür. Dosya, bloklarından en az birinin etiketlendiği her çerçeve için bir not defteri üretir; hiç etiketli bloğu olmayan bir dosya ise yalnızca PyTorch not defteri üretir. Böylece tek bir kaynak dosya, hepsi çalışmak zorunda olan en fazla dört not defteri üretir. Temeller, Görüntü Modelleri, Derin Öğrenme İçin Matematik ve Derin Öğrenme İçin Araçlar kısımlarındaki bölümler dört çerçevenin tamamını içerir; İleri Konular kısmındaki bölümler PyTorch ve JAX içerir (:numref:`chap_reinforcement_learning` yalnızca PyTorch içerir); Dil Modelleri kısmı ise PyTorch içerir.

<!--en:acc22337-->
* **Hücre kimliği kalıcıdır.** Her Python bloğu (`tools/add_cell_ids.py` betiğinin atadığı) kalıcı bir kimlik taşır; böylece slaytlar, çalıştırılmış çıktılar ve çerçeve görünümleri yeniden adlandırma ve taşımalar sonrasında bile aynı hücreye başvurabilir.

<!--en:623cbf02-->
Kaynakların not defteri yerine Markdown olmasının nedeni sürüm kontrolüdür. Bir `.ipynb` dosyası kodu, çıktıları, çalıştırma sayaçlarını ve düzenleyici üst verilerini harmanlayan bir JSON yapısıdır; bu yüzden tek sözcüklük bir düzeltmenin ardından yeniden çalıştırma yapıldığında o sözcüğün dışında pek çok satır değişir. Oysa bir Markdown fark çıktısı yalnızca değişen düz metni ve kodu gösterir. Çalıştırılmış çıktılar ayrı tutulur ve yalnızca onları üreten kod, kullandığı kütüphane kodu veya çerçeve sürümü değiştiğinde yeniden kaydedilir.

<!--en:b0b597d1-->
Kitap boyunca içe aktardığınız `d2l` kütüphanesi de aynı biçimde üretilir. `make lib` komutu, `#@save` işaretli her bloğu çerçeveye özgü `d2l/torch.py`, `d2l/tensorflow.py`, `d2l/jax.py` ve `d2l/mxnet.py` modüllerine çıkarır. Bir fonksiyonun öğretildiği yerde yapılan düzeltme, yeniden derleme sonrasında ilerideki tüm bölümlere ulaşır; bu dosyaların başında doğrudan düzenlenmemelerini söyleyen bir uyarı başlığının bulunmasının nedeni budur. :numref:`sec_hosted_notebooks` içindeki Colab ve Kaggle not defterleri de kaynaklardan yeniden oluşturulan ve hiçbir zaman elle düzenlenmeyen `notebooks` adlı ayrı bir dal üzerine üretilir.

<!--en:0548b902-->
### Depo Düzeni

<!--en:6e9cc751-->
Deponun kök dizini kaynakları, derleme giriş noktalarını ve bunları açıklayan belgeleri barındırır:

<!--en:a4a45156-->
Yeni bir klonlamada `./bootstrap.sh` betiği, depoya işlenmiş çıktıların görsellerini saklayan Git LFS aracını kurar, bu görselleri indirir ve Quarto'yu barındıran `.venv-build` ortamını oluşturur. Bundan sonra `make html` komutu, GPU'su olmayan bir dizüstü bilgisayarda kayıtlı çıktılardan tüm siteyi oluşturur; not defterlerini çalıştırmak ayrı bir adımdır. Makefile dosyası GNU Make 4.3 veya daha yeni bir sürüm gerektirir; macOS bunu yalnızca ek kurulumla (örneğin MacPorts üzerinden `gmake`) sağlar. `make help` hedefleri listeler ve `docs/build-system.md` bunları açıklar.

<!--en:e0cc17a7-->
## Git Temelleri

<!--en:b236ea35-->
Kitapta yapılan her değişiklik, deponun kendi kopyanızdaki bir dal üzerinde Git işlemesi (commit) olarak ilerler. Git'i zaten her gün kullanıyorsanız ileriye geçebilirsiniz. Önce bu kopyayı oluşturun: [depo sayfasında](https://github.com/smolix/d2l-neu) **Fork** düğmesine tıklayın, ardından çatalınızı klonlayıp değişikliğiniz için bir dal açın:

<!--en:3ba5a521-->
Kaynak `.md` dosyasını düzenleyin, ardından değişikliği kaydedip yayımlayın:

<!--en:85f8e70e-->
GitHub bir *çekme isteği* (pull request) açmayı önerecektir: birleştirilmek üzere önerilen dalınız, bakımcıların inceleyip yorum yazabileceği fark görünümüyle birlikte sunulur. ([`gh` komut satırı aracı](https://cli.github.com/) da aynı işlemi `gh pr create` komutuyla yapar.) Küçük ve odaklı çekme isteklerini incelemek, birçok bölüme yayılan değişiklikleri incelemekten çok daha kolaydır.

<!--en:0c45ff19-->
## Kodlama Etmenleri

<!--en:16e4fa6a-->
Kodlama etmeni; depoyu okuyan, dosyaları düzenleyen ve komutları çalıştıran bir dil modelidir. Sınırları belli görevlerde yardımcı olur: bir fonksiyonun nerede tanımlandığını bulmak, mekanik bir değişikliği çerçeve türevlerine yaymak veya denetimleri çalıştırıp hata çıktılarını okumak gibi. Kullanımı isteğe bağlıdır ve yaptığı düzenlemeler diğer herkesinkiyle aynı incelemeden geçmelidir. Bu deponun üç özelliği bu tür bir yardımı işlevsel kılar:

<!--en:26578e40-->
* **Derleme süreci belgelendirilmiştir.** `CLAUDE.md` ve `docs/` dizini bir etmene çıktıların nasıl yeniden üretileceğini, çalıştırılacağını ve oluşturulacağını anlatır. Aynı yönergeler insan katkıcılara da hizmet eder.

<!--en:edfc3c28-->
* **Doğrulama çalıştırılabilirdir.** Bir düzenleme; not defteri kapsadığı her çerçevede baştan sona çalıştığında, kayıtlı çıktıların denetimi geçtiğinde ve sayfa sorunsuz oluşturulduğunda çalışıyor demektir. Bir etmen düzenleme, yeniden üretme, çalıştırma ve hataları inceleme döngüsünü yürütebilir; ancak son fark çıktısını da denetimlerden gelen kanıtları da katkıda bulunan kişi inceler.

<!--en:e2dcd934-->
* **Yorucu kısımlar mekaniktir.** Çerçeve gerçekleştirimlerini eşzamanlı tutmak, her `:numref:` başvurusunun çözümlendiğini denetlemek ve şekilleri yeniden üretmek bir etmenin yürütebileceği, bir insanın ise kolayca denetleyebileceği çok dosyalı görevlerdir.

<!--en:20b47049-->
Yararlı bir istek hem yapılacak değişikliği hem de bunun nasıl doğrulanacağını belirtir; örneğin: "momentum bölümündeki eşyükselti grafiği eksenlerini yanlış etiketliyor; kaynağı düzelt ve etkilenen not defterlerini yeniden çalıştır." İki hata kipine karşı dikkatle inceleme yapın. Proje belgeleri açıkça uyarmadığı sürece (bizim belgelerimiz uyarır), bir etmen tıpkı yeni başlayanların yaptığı gibi üretilmiş bir dosyayı düzenleyebilir. Ayrıca başarısız bir denetimi geçirmesi istenen bir etmen, kök nedeni düzeltmek yerine denetimi veya kodu zayıflatabilir: yeniden çalışan bir not defteri artık doğru şeyi öğretmiyor olabilir.

<!--en:c46fde9e-->
## Değişiklik Gönderme

<!--en:c529b02d-->
Katkılar tek satırlık düzeltmelerden yeni kodlara kadar uzanır ve değişiklik büyüdükçe denetimler de kapsam kazanır. Tek satırlık bir düzeltme yerel bir kopya bile gerektirmez: GitHub üzerinde kaynak dosyayı açıp düzenle (kalem) düğmesine basın. GitHub depoyu çatallamayı önerir ve düzenlemeden sonra sizi doğrudan tarayıcı içinde işlemeden çekme isteğine kadar yönlendirir.

<!--en:9c99139a-->
Kod ve içerik değişiklikleri için depoyu klonlayın, yeni bir dal açın ve kaynak `.md` dosyasını düzenleyin. Düzenlenen dosyayı dengesiz sekme ve slayt işaretleyicilerini, yinelenen hücre kimliklerini ve bağlanamayacak denklem etiketlerini yakalayan `tools/lint_source.py` ile denetleyin; `--corpus` seçeneğiyle çalıştırıldığında her çapraz başvurunun var olan bir etikete işaret ettiğini de doğrular. Ardından düzenlemenin dokunduğu her not defterini yeniden çalıştırın, çıktılarını kayıtlı depoya kopyalayın ve siteyi oluşturun:

<!--en:da142d4a-->
`#@save` taşıyan bir kodu düzenlerseniz herhangi bir not defterini çalıştırmadan önce `make lib` ile kütüphaneyi yeniden derleyin. Bu durumda düzenlenen sembolü kullanan diğer bölümlerin not defterleri de bayatlar ve `make audit-outputs` bunları listeler. GPU'su olmayan bir dizüstü bilgisayar GPU not defterlerini yeniden çalıştıramaz; `make html` böyle bir not defterinde durmak yerine uyarı verir ve çekme isteğinde hâlâ GPU çalıştırması gerektiren not defterleri belirtilmelidir. Yeni düz metinler `docs/writing-guide.md` kurallarını, yeni kodlar ise `docs/code-guide.md` kurallarını izler.

<!--en:b2c56cd5-->
Ham Markdown yerine doğrudan not defteri düzenlemeyi tercih ederseniz, `.vscode-extension/` içindeki VS Code eklentisi (README dosyası nasıl derlenip kurulacağını açıklar) etkin bölümün üretilmiş not defterini doğru çekirdek önceden seçilmiş olarak açar, çerçeve görünümleri arasında geçiş yapar, slayt sunumunu canlı önizler ve tek komutla not defterini yeniden çalıştırıp çıktılarını yakalar. Not defterinde yapılan düzenlemeleri geri Markdown kaynağına yazdığından, üretilmiş bir dosya hiçbir zaman doğrudan düzenlediğiniz nesne haline gelmez. `make kernels` komutu eklentinin kullandığı Jupyter çekirdeklerini kaydeder.

<!--en:41d3348a-->
Hangi yol izlenirse izlensin, bir değişiklik dokunduğu her çerçevede temiz bir başlangıç durumundan hatasız çalıştığında ve üretilmiş bir dosya değil yalnızca kaynak dosya değiştiğinde gönderilmeye hazırdır.

<!--en:30ac03ff-->
## Özet

<!--en:8828a6c8-->
Bölüm başına tek bir Markdown kaynağı; web sitesini, PDF'leri, çerçeve bazlı not defterlerini, slaytları ve `d2l` paketini üretirken, çalıştırılmış çıktılar sürüm kontrolü altında ayrı tutulur ve üretilmiş dosyalar hiçbir zaman elle düzenlenmez. Düz metni ve kodu sade Markdown içinde tutmak satır düzeyinde temiz Git farkları sağlar; böylece 600'den fazla not defterinden oluşan bir kitabın incelenmesi ve bakımı kolay kalır. Her katkı aynı döngüyü izler: depoyu çatallayın, odaklı bir dal oluşturun, `.md` kaynağını düzenleyin; yazım denetimi yaparak, etkilenen not defterlerini yeniden çalıştırarak, çıktıları yakalayarak ve siteyi oluşturarak doğrulayın; son olarak küçük bir çekme isteği açın. Derleme kuralları belgelendirildiği ve doğrulama çalıştırılabilir olduğu için kodlama etmenleri çok çerçeveli mekanik işlerin büyük bölümünü otomatikleştirebilir; insan katkıcılar ise ortaya çıkan değişiklikleri inceleyip sorumluluğunu üstlenir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:aef59e43-->
1. **Çerçeve sekmeleri.** Bir kaynak dosya sırasıyla tam beş kod bloğu içeriyor: (1) `import torch` ve `x = torch.arange(6.0)` çalıştıran `%%tab pytorch` etiketli blok; (2) `import jax.numpy as jnp` ve `x = jnp.arange(6.0)` çalıştıran `%%tab jax` etiketli blok; (3) etiketsiz `y = x * 2` bloğu; (4) `x[0] = 10.0` çalıştıran `%%tab pytorch` etiketli blok; (5) etiketsiz `print(y.sum(), x.sum())` bloğu.
    1. Derleme sistemi bu dosyadan hangi not defterlerini üretir, bunların her biri hangi blokları içerir ve her biri ekrana ne yazdırır?
    1. Bir katkıcı her çerçevenin çalıştırması için (4) numaralı bloğun etiketini siliyor. Şimdi hangi not defteri hangi hatayla başarısız olur? Her iki not defterinin de aynı değerleri yazdırması için (4) numaralı bloğu etiketli bloklarla değiştirin.
    1. Üretilmiş PyTorch not defterinde (3) numaralı bloğu düzenliyorsunuz ve VS Code eklentisi düzenlemeyi kaynak dosyaya geri yazıyor. Bu düzenleme hangi not defterlerini değiştirir ve göndermeden önce hangilerini çalıştırmanız gerekir?
   :exlabel:`ex_developers-guide-framework-tabs`

<!--en:80709989-->
1. **Bayat çıktılar.** Kayıtlı çıktı deposu, bir not defterinin çıktılarını onları üreten hücrenin kimliği altında `outputs/<fw>/<chapter>/<stem>.json` dosyasında tutar. Her çıktıyla birlikte bir parmak izi saklar: her satırın sonundaki boşluklar kırpıldıktan sonra o hücrenin ve not defterindeki daha önceki tüm kod hücrelerinin kod özeti. Ayrıca tüm not defteri için yerel derleme etiketi çıkarılmış kurulu çerçeve sürümünü (`torch==2.11.0+cu128` değil, `torch==2.11.0`) ve bölüm kodunun andığı her `d2l.X` sembolünün kütüphane blokları ile bu sembollerin dolaylı olarak kullandığı blokların özetini saklar. Bu değerlerden biri mevcut kaynak ve ortamla artık eşleşmediğinde çıktı bayat kabul edilir. `make html` komutunun siteyi oluşturmadan önce çalıştırdığı `tools/audit_outputs.py` denetimi, not defteri ana bilgisayardakinden daha fazla GPU gerektirmediği sürece bayat bir görseli uyarı olarak bildirir ve bayat bir metin çıktısında derlemeyi durdurur.
    1. Bir bölümde on kod hücresi bulunuyor ve bölümün her çerçeve türevi `d2l.Trainer` sınıfını çağırıyor. Aşağıdaki düzenlemelerin her birinden sonra hangi çerçevelerdeki hangi çıktılar bayatlar: (i) bir paragraftaki yazım hatasının düzeltilmesi; (ii) sekme etiketi olmayan üçüncü kod hücresinin yorum satırındaki bir yazım hatasının düzeltilmesi; (iii) her satırın sonundaki boşlukların silinmesi; (iv) beşinci ve altıncı kod hücrelerinin yer değiştirmesi; (v) başka bir bölümdeki etiketsiz bir `#@save` hücresinde bir `Trainer` metodunun belge dizgesinin değiştirilmesi; (vi) PyTorch sürümünün 2.11.0'dan 2.12.0'a yükseltilmesi; (vii) PyTorch 2.11.0 paketinin Linux için CUDA derlemesi yerine macOS için CPU derlemesinden kurulması?
    1. (a) şıkkındaki bayat işaretlerinden hangileri gerçekte değişmiş olamayacak çıktıları işaretler? (vii) durumu gerçekte değişen hangi çıktıyı gözden kaçırır? Kurallar neden bu iki hata türünü de kabul eder?
    1. Yeni bir çalıştırma kayıtlı çıktıdan farklı bir metin yazdırdığında derleme sistemi çıktıyı neden bayat ilan etmez?
   :exlabel:`ex_developers-guide-stale-outputs`

<!--en:24a21b14-->
1. [code] **Yinelenen tanımlar.** `make lib` komutu tüm bölümlerin `#@save` bloklarını kitap sırasına göre toplar. Birden fazla blok aynı fonksiyonu veya metodu tanımladığında kütüphane bunlardan yalnızca birini tutar. `Trainer.prepare_batch` metodu, :numref:`sec_oo-design` içindeki her çerçevenin çalıştırdığı etiketsiz `#linear-regression-scratch-training-1` hücresinde ve bir kez daha cihaz desteğiyle :numref:`sec_use_gpu` içindeki `#gpus-devices-memory-the-trainer-now-with-devices-1` hücresinin çerçeve türevlerinde tanımlanmıştır.
    1. Etiketsiz tanımın gövdesine ve cihaz duyarlı tanımın PyTorch türevine birer yorum satırı ekleyin, `make lib` komutunu çalıştırın ve `d2l/torch.py` içinde her iki yorumu da arayın. Hangi yorum dosyaya ulaşır ve bu durum hangi kuralı ortaya koyar?
    1. :numref:`sec_oo-design` içindeki PyTorch not defteri başladığında `d2l.Trainer.prepare_batch` hangi tanımı tutar; `#linear-regression-scratch-training-1` hücresi çalıştıktan sonra hangisini tutar?
    1. Derleme sistemi neden ilk tanım yerine son tanımı saklar?
    1. Bir katkıcı, cihaz duyarlı PyTorch `prepare_batch` tanımını her yığını aynı zamanda 16 bit kayan noktalı sayılara dönüştürecek biçimde değiştiriyor. Hangi bölümlerin PyTorch not defterleri farklı sonuçlar yazdırabilir: kitap sırasına göre :numref:`sec_use_gpu` öncesindekiler mi, sonrasındakiler mi, yoksa her ikisi mi?
   :exlabel:`ex_developers-guide-duplicate-definitions`

<!--en:08633609-->
1. [extended] **Veri akışı bayatlığı.** ●● :exref:`ex_developers-guide-stale-outputs` alıştırmasındaki parmak izi, düzenlenen ilk hücreden itibaren sonraki tüm hücreleri bayat işaretler. Bir veri akışı kuralı ise yalnızca düzenlenen hücrenin bağladığı bir adı doğrudan veya başka hücreler üzerinden okuyan hücreleri işaretler. :numref:`sec_interactive_development` içindeki :exref:`ex_interactive-development-use-before-define` alıştırmasının algılayıcısı, her hücrenin bağladığı ve okuduğu adları halihazırda çıkarır.
    1. `make notebooks-pytorch` ile PyTorch not defterlerini üretin ve her kod hücresi için bağladığı ve okuduğu adları çıkarın. Tek bir hücrede yapılan her olası düzenleme için veri akışı kuralının bayat işaretlediği hücreleri ve bunları yeniden hesaplamak üzere çalışması gereken hücreleri (bayat bir hücrenin bağımlı olduğu daha önceki tüm hücreler dahil) belirleyin. Her iki kural altında bayat işaretlenen hücrelerin ortalama oranını ve çalışması gereken hücrelerin ortalama oranını bölüm bazında raporlayın.
    1. Kitapta, bir düzenlemenin sonraki hücrelerin okuduğu hiçbir adı bağlamadığı halde (örneğin bir rastgele sayı üretecinin durumu üzerinden) sonraki çıktıları değiştirdiği hücreler bulun. Kitaptaki not defterleri bu türden başka hangi kanalları kullanır?
    1. :citet:`Macke.Gong.Lee.ea.2021`, bu tür bağımlılıkları kaynaktan okumak yerine not defteri çalışırken kaydeder. Çalışma zamanı izleyicisi (b) şıkkındaki kanallardan hangilerini gözlemleyebilir ve hangileri ona görünmez kalır?
    1. Derleme sisteminin önek kuralını kendi kuralınızla değiştirir miydiniz? Yanıtınızı (a) şıkkındaki tasarruflara ve (b) şıkkındaki kaçırılan durumlara dayandırın.
   :exlabel:`ex_developers-guide-dataflow-staleness`

<!--en:86ef2f57-->
1. [code] **Gürültülü ikili arama.** ●● `git bisect` bir hatayı sokan işlemeyi ikili aramayla bulur: bilinen sağlam bir işleme ile bilinen hatalı bir işlemenin tam ortasındaki işlemeye geçer ve yapılan test aralığı yarıya indirir. Model eğiten bir test ise gürültülüdür. Bir not defterindeki "doğrulama doğruluğu en az 0.9" denetiminin, ilk hatalı işleme olan $k$'den önceki her işlemede $p = 0.9$ olasılıkla, $k$ ve sonrasındaki her işlemede ise çalıştırmalar arasında bağımsız olarak $q = 0.3$ olasılıkla geçtiğini varsayın. İşleme 0'ın sağlam, işleme 64'ün hatalı olduğu biliniyor ve $k$ değeri $\{1, \ldots, 64\}$ kümesi üzerinde düzgün dağılımlı olsun.
    1. Test başına tek çalıştırmayla `git bisect` komutunun $k$'yi doğru bulma olasılığı nedir?
    1. Her testi $m$ kez tekrarlayın ve geçen çalıştırma sayısı bir eşiğe ulaştığında işlemeyi sağlam kabul edin. Yanlış bir işlemeyi bildirme olasılığının en fazla %5 olması için gereken en küçük $m$ değerini ve eşik sayısını bulun. Arama toplam kaç çalıştırma sürer?
    1. Olasılıksal ikili arama algoritması hatanın konumu üzerinde bir sonsal dağılım tutar, dağılımın ortancasında test yapar ve her çalıştırmadan sonra sonsal dağılımı Bayes kuralıyla günceller :cite:`Frazier.Henderson.Waeber.2019`. Sonsal dağılım tek bir işleme üzerine 0.95 olasılık kütlesi koyana dek $k$ üzerindeki sonsal dağılım ve $p$ ile $q$ parametrelerinin verdiği olabilirliklerle bu süreci benzetimleyin. Ayrık bir işlemeler kümesinde ortancada test yapmak neden ilerlemeyi durdurabilir? Bunu düzeltmek için test işlemesi seçimini değiştirin ve ortalama çalıştırma sayısı ile hata oranını (b) şıkkıyla karşılaştırın.
    1. Tek bir çalıştırmayı $\{\text{good}, \text{bad}\}$ kümesinden $\{\text{pass}, \text{fail}\}$ kümesine giden bir kanal olarak ele alın ve tüm girdi dağılımları üzerinden girdi ile çıktı arasındaki en büyük karşılıklı bilgi olan $C = \max_{p(x)} I(X; Y)$ kapasitesini hesaplayın (:numref:`sec_mdl-mutual-information`). Testler uyarlamalı seçilse bile her çalıştırma $k$ hakkında en fazla $C$ bit bilgi verir. Fano eşitsizliği, çalıştırmalardan hesaplanan ve hata olasılığı $P_e = P(\hat k \neq k)$ olan bir $\hat k$ tahmininin, $H_b$ ikili entropi olmak üzere $H_b(P_e) + P_e \log_2 63 \geq H(k \mid \text{runs})$ bağıntısını sağladığını söyler. Bunu kullanarak $k$'yi en az 0.95 olasılıkla doğru bulan herhangi bir stratejinin ortalama çalıştırma sayısına alttan bir sınır koyun. (c) şıkkındaki yöntem bu sınıra ne kadar yaklaşır?
   :exlabel:`ex_developers-guide-noisy-bisection`

<!--en:67664e51-->
[Tartışmalar](https://d2l.discourse.group/t/36848)

<!--en:2c42fbb5-->
Katkıda bulunanlar kılavuzu: tek kaynaklı Markdown derlemesi, çerçeve sekmeleri ve Git iş akışı<br>**tek doğruluk kaynağı olarak Markdown · çoklu çerçeve sekmeleri · #@save kütüphane üretimi · çıktı parmak izi · yazım ve çıktı denetimi · Git PR iş akışı**

<!--en:37930bc9-->
::: {.slide title="D2L Neden Tek Doğruluk Kaynağı Olarak Markdown Kullanır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:b25ba9e7-->
- **Ham `.ipynb` dosyaları Git'te neden başarısız olur?** İç içe geçmiş JSON yapısı düz metni, kodu, base64 PNG görsellerini ve çalıştırma sayaçlarını birbirine karıştırır; 1 sözcüklük bir düzeltme ve hücre çalıştırması 500+ satırı değiştirerek sürekli birleştirme çakışmalarına yol açar.

<!--en:6a5825f5-->
- **Tek kaynaklı Markdown (`chapter_*/*.md`):** İnsanın kolayca okuyabildiği saf Markdown 1 satırlık temiz Git farkları verirken, çalıştırılmış hücre çıktıları `outputs/<fw>/*.json` altında ayrı yaşar.

<!--en:8dac19b8-->
::: {.slide title="Tek Kaynak Dosya, Beş Üretilmiş Çıktı"}

<!--en:a0f7545a-->
[Derleme Hattı]{.kicker}

<!--en:9b35ef98-->
- **Altın kural:** **Yalnızca** `chapter_*/*.md` dosyalarını düzenleyin (`_notebooks/`, `*.qmd`, `_slides/` veya `d2l/*.py` dosyalarını asla düzenlemeyin).

<!--en:2619982e-->
- **Belirlenimci çoğaltma:** Derleme sistemi `outputs/<fw>/*.json` çıktılarını birleştirerek HTML web sitesini, PDF'leri, çerçeve bazında `.ipynb` not defterlerini, Reveal.js slayt sunumlarını ve `d2l` paketini otomatik olarak türetir.

<!--en:d760e7a8-->
::: {.slide title="Çoklu Çerçeve Sekmeleri ve Not Defteri Üretimi"}

<!--en:90e563c5-->
[Çerçeveler Arası Eşlik]{.kicker}

<!--en:7de9ba80-->
- **Etiketli (`%%tab <fw>`) ve etiketsiz hücreler:** Etiketli hücreler yalnızca adı belirtilen çerçevelere yönlendirilir; **etiketsiz** Python hücreleri ise ortaktır ve o dosyadan üretilen **her** çerçeve not defterinde çalışır.

<!--en:a9c32fdd-->
- **Ortak hücre disiplini:** Etiketsiz bir hücreyi düzenlemek, dosyada yer alan tüm çerçeveler (İleri Konular bölümlerinde `pytorch` ve `jax`) için yeniden çalıştırma ve çıktı yakalama gerektirir.

<!--en:de0b50db-->
::: {.slide title="Kalıcı Hücre Kimlikleri ve #@save Kütüphane Hattı"}

<!--en:84b00c37-->
[Kod Kimliği ve Yeniden Kullanım]{.kicker}

<!--en:ff9ba578-->
- **Kalıcı hücre kimlikleri (`#sec-slug-k`):** `tools/add_cell_ids.py` betiği atar; metin düzenlemeleri boyunca `outputs/<fw>/` altındaki kayıtlı çıktıları ve slayt başvurularını (`@cell-id`) sabitler.

<!--en:b2c2d310-->
- **`#@save` kütüphane çıkarıcısı (`make lib`):** Bölümleri kitap sırasıyla tarayarak **son tanım kazanır** kuralıyla `d2l/*.py` içine yazar (örneğin §{sec_use_gpu} içindeki GPU destekli `Trainer`, `d2l` içinde §{sec_oo-design} içindeki CPU `Trainer` tanımının üzerine yazar; §{sec_oo-design} ise kendi not defteri içi tanımını çalıştırır).

<!--en:7dc0a9c6-->
::: {.slide title="Depo Düzeni ve Yeni Klon Kurulumu"}

<!--en:ab28e5ea-->
[Geliştirici Kurulumu]{.kicker}

<!--en:69c6ace7-->
- **Tek seferlik `./bootstrap.sh`:** Git LFS grafik varlıklarını çeker ve Quarto ile Python derleme araçlarını içeren `.venv-build` ortamını kurar.

<!--en:ce36afce-->
- **GPU gerektirmeyen yerel HTML derlemesi (`gmake html`):** `outputs/<fw>/*.json` içindeki kayıtlı çıktıları `.qmd` dosyalarına yerleştirir ve herhangi bir dizüstü bilgisayarda etkileşimli web sitesini ve slaytları saniyeler içinde oluşturur (GNU Make $\ge 4.3$ gerektirir).

<!--en:ff5103fb-->
::: {.slide title="Çıktı Parmak İzi Bayat Not Defterlerini Nasıl Algılar?" only="pytorch"}

<!--en:e609ded9-->
[Yeniden Üretilebilirlik Denetimi]{.kicker}

<!--en:5fccbc95-->
- **Çıktı JSON başına üç özet:** (1) Hücre bazında **önek kod özeti** ($1\dots k$ hücreleri, satır sonu boşlukları kırpılmış), (2) **genel çerçeve sürümü** (yerel derleme etiketi kırpılmış) ve (3) **geçişli `d2l.X` sembol özeti**.

<!--en:b82b7da8-->
- **Hedefli geçersiz kılma:** Düz metin düzenlemeleri 0 bayat hücre üretir; $k$. hücreyi düzenlemek $k\dots n$ hücrelerini bayat işaretler; bir `#@save` yardımcısını düzenlemek yalnızca onu çağıran sonraki not defterlerini işaretler.

<!--en:572a0fca-->
::: {.slide title="Çıktı Parmak İzi Bayat Not Defterlerini Nasıl Algılar?" only="jax"}

<!--en:e609ded9-2-->
[Yeniden Üretilebilirlik Denetimi]{.kicker}

<!--en:5fccbc95-2-->
- **Çıktı JSON başına üç özet:** (1) Hücre bazında **önek kod özeti** ($1\dots k$ hücreleri, satır sonu boşlukları kırpılmış), (2) **genel çerçeve sürümü** (yerel derleme etiketi kırpılmış) ve (3) **geçişli `d2l.X` sembol özeti**.

<!--en:b82b7da8-2-->
- **Hedefli geçersiz kılma:** Düz metin düzenlemeleri 0 bayat hücre üretir; $k$. hücreyi düzenlemek $k\dots n$ hücrelerini bayat işaretler; bir `#@save` yardımcısını düzenlemek yalnızca onu çağıran sonraki not defterlerini işaretler.

<!--en:462fdc4a-->
::: {.slide title="Çıktı Parmak İzi Bayat Not Defterlerini Nasıl Algılar?" only="tensorflow"}

<!--en:e609ded9-3-->
[Yeniden Üretilebilirlik Denetimi]{.kicker}

<!--en:5fccbc95-3-->
- **Çıktı JSON başına üç özet:** (1) Hücre bazında **önek kod özeti** ($1\dots k$ hücreleri, satır sonu boşlukları kırpılmış), (2) **genel çerçeve sürümü** (yerel derleme etiketi kırpılmış) ve (3) **geçişli `d2l.X` sembol özeti**.

<!--en:b82b7da8-3-->
- **Hedefli geçersiz kılma:** Düz metin düzenlemeleri 0 bayat hücre üretir; $k$. hücreyi düzenlemek $k\dots n$ hücrelerini bayat işaretler; bir `#@save` yardımcısını düzenlemek yalnızca onu çağıran sonraki not defterlerini işaretler.

<!--en:4e85d6ce-->
::: {.slide title="Çıktı Parmak İzi Bayat Not Defterlerini Nasıl Algılar?" only="mxnet"}

<!--en:e609ded9-4-->
[Yeniden Üretilebilirlik Denetimi]{.kicker}

<!--en:5fccbc95-4-->
- **Çıktı JSON başına üç özet:** (1) Hücre bazında **önek kod özeti** ($1\dots k$ hücreleri, satır sonu boşlukları kırpılmış), (2) **genel çerçeve sürümü** (yerel derleme etiketi kırpılmış) ve (3) **geçişli `d2l.X` sembol özeti**.

<!--en:b82b7da8-4-->
- **Hedefli geçersiz kılma:** Düz metin düzenlemeleri 0 bayat hücre üretir; $k$. hücreyi düzenlemek $k\dots n$ hücrelerini bayat işaretler; bir `#@save` yardımcısını düzenlemek yalnızca onu çağıran sonraki not defterlerini işaretler.

<!--en:afa5544a-->
::: {.slide title="Önek Bayatlığı Neden Statik Veri Akışı İzlemesinden Üstündür?"}

<!--en:7fc29b45-->
[Gizli Yan Etki Kanalları]{.kicker}

<!--en:7d60cd89-->
- **Statik AST değişken veri akışı neden güvensizdir?** Hücre 3'e tek bir rastgele çekiliş eklemek hiçbir değişken adı paylaşmadan hücre 8'in PRNG akışını kaydırır; yerinde ağırlık veya yapılandırma değişiklikleri ise sonraki hücreleri görünmez biçimde değiştirir.

<!--en:78e3b674-->
- **Önek kuralı + `audit_outputs.py` kapısı:** Temiz bir çekirdek zaten $1\dots k-1$ hücrelerini yeniden oynatmak zorunda olduğundan, $k\dots n$ aralığını geçersiz kılmak %100 sağlamlık sağlar (bayat metinde kesin hata; bayat görselde uyarı).

<!--en:31153204-->
::: {.slide title="Git Katkı İş Akışı: Çatalla, Dal Aç, Düzenle, PR Gönder"}

<!--en:78114f58-->
[Değişiklik Önerme]{.kicker}

<!--en:22fc54cd-->
- **Çatallama ve adanmış dal:** 1 satırlık metin düzeltmeleri için GitHub kalem simgesini kullanın ya da çatalınızı klonlayıp her mantıksal değişiklik için ayrı bir dal açın (`git switch -c fix-topic`).

<!--en:25f5b2dd-->
- **Farkı doğrulama ve PR açma:** `chapter_*/*.md` dosyasını düzenleyin, üretilmiş hiçbir dosyanın elle düzenlenmediğini doğrulamak için `git diff` çıktısını kontrol edin, çatalınıza gönderin ve `gh pr create` komutunu çalıştırın.

<!--en:10519f6c-->
::: {.slide title="Yazım Denetimi, Çalıştırma, Yakalama ve Oluşturma"}

<!--en:09d04c40-->
[Doğrulama Döngüsü]{.kicker}

<!--en:aa3d4c70-->
- **1. Kaynak denetimi ve kütüphane (`< 100 ms`):** `python3 tools/lint_source.py --corpus <file>.md` ve (`#@save` değiştiyse) `gmake lib` komutlarını çalıştırın.

<!--en:9c5dc9bd-->
- **2. Çalıştırma, yakalama ve denetim:** Her çerçeve sekmesi için `gmake -B _notebooks/<fw>/<ch>/<f>.executed` ve `gmake capture-outputs FILES=<ch>/<f>.md` komutlarını çalıştırın, ardından `gmake audit-outputs && gmake html` ile doğrulayın.

<!--en:ccaaff58-->
::: {.slide title="D2L VS Code Eklentisi ile Etkileşimli Yazarlık"}

<!--en:efe553ed-->
[Düzenleyici Bütünleştirmesi]{.kicker}

<!--en:4b89f284-->
Ham Markdown kod bloklarını düzenlemek yerine etkileşimli hücre çalıştırmayı tercih ediyorsanız depo `.vscode-extension/` içinde özel bir VS Code eklentisi içerir:

<!--en:c20e66a4-->
- **Çift yönlü kaynak eşitlemesi:**
  - Etkin `.md` bölümünün üretilmiş `.ipynb` not defterini eşleşen çerçeve çekirdeği seçili olarak açar (`make kernels`).
  - Not defteri görünümünde kod veya metin üzerinde yapılan düzenlemeler **doğrudan `chapter_*/*.md` kaynak dosyasına geri yazılır**; böylece üretilmiş bir `.ipynb` hiçbir zaman sahipsiz bir düzenlemeye dönüşmez.

<!--en:3f77e5d9-->
- **Bütünleşik çoklu çerçeve ve slayt iş akışı:**
  - PyTorch, JAX, TensorFlow ve MXNet sekme görünümleri arasında canlı geçiş yapın.
  - Bölümün Reveal.js slayt sunumunu yan yana önizleyin.
  - Tek bir komutla baştan sona tam not defteri çalıştırmasını ve `outputs/<fw>/` içine çıktı yakalamayı tetikleyin.

<!--en:f7c0bef5-->
::: {.slide title="Kodlama Etmenleriyle Etkili İş Birliği"}

<!--en:7403071f-->
[Yapay Zekâ Destekli Mühendislik]{.kicker}

<!--en:4b4529c1-->
`d2l-neu` deposunun üç mimari özelliği, kodlama etmenlerini sınırları belli çok dosyalı mühendislik görevlerinde son derece etkili kılar:

<!--en:a2dc8e08-->
- **1. Açık derleme ve biçem sözleşmeleri:** `CLAUDE.md`, `docs/build-system.md`, `docs/writing-guide.md`, `docs/code-guide.md` ve `docs/slide-guide.md` her kuralı makinenin okuyabileceği biçimde belgeler.

<!--en:19cc07c1-->
- **2. Çalıştırılabilir doğrulama mekanizması:** Bir etmen `lint_source.py` aracını çalıştırabilir, her çerçeve not defterini yürütebilir, `audit_outputs.py` denetimini koşabilir ve hata izlerini otonom olarak inceleyebilir.

<!--en:1858777e-->
- **3. Çerçeveler arası mekanik yayılım:** Bir değişikliği PyTorch ve JAX sekmeleri arasında eşitlemek veya `tools/gen_*_figures.py` ile SVG şekillerini yeniden üretmek hızla otomatikleştirilir ve `git diff` içinde insan tarafından kolayca incelenir.

<!--en:c2827b2c-->
- **Her insan inceleyicinin karşı önlem alması gereken iki etmen hata kipi:**
  1. **Üretilmiş dosyaları düzenlemek:** `git status` çıktısının `_notebooks/` veya `d2l/*.py` içindeki geçici yamaları değil, `chapter_*/*.md` (ve yakalanan `outputs/`) içindeki değişiklikleri gösterdiğini doğrulayın.
  2. **Ödül istismarı / denetimleri zayıflatmak:** Bir test veya not defteri başarısız olduğunda etmen kök nedeni düzeltmek yerine bir eşiği gevşetebilir, bir istisnayı susturabilir veya öğretici örneği basitleştirebilir; eğitsel fark çıktısını her zaman inceleyin.

<!--en:4f61215a-->
::: {.slide title="Gürültülü Eğitim Çalıştırmalarında Gerileme Hatalarını Ayıklama"}

<!--en:9b43603d-->
[Bilgi Kuramsal İkili Arama]{.kicker}

<!--en:f8ff4a08-->
- **1 çalıştırmalı `git bisect` neden başarısız olur?** $64 = 2^6$ işleme boyunca gürültülü bir test (sağlamda $p = 0.90$, hatalıda $q = 0.30$ geçme olasılığı), 6 ikili adımın tamamını yalnızca $\sim 26\%$ olasılıkla doğru yönlendirir.

<!--en:04d9d062-->
- **Bayesçi ikili arama ve Fano sınırı:** Her testten sonra $P(K = k \mid \text{runs})$ sonsal dağılımını güncellemek, hatalı işlemeyi $\ge 95\%$ güvenle $\sim 22\text{--}25$ çalıştırmada bularak Shannon kapasite sınırı $C$ değerine yaklaşır.

<!--en:492c98d5-->
::: {.slide title="Kavram Kontrolü: Sekmeler, Bayatlık ve Kütüphane Sırası"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:d2ba5df3-->
D2L derleme sistemine ilişkin kavrayışınızı şu üç soruyla sınayın:

<!--en:73f55b09-->
1. Bir kaynak `.md` dosyasında 5 hücre var: (1) `x` tanımlayan `%%tab pytorch`, (2) `x` tanımlayan `%%tab jax`, (3) etiketsiz `y = x * 2` hücresi, (4) `x` değiştiren `%%tab pytorch` ve (5) etiketsiz `print(y.sum())`. Hücre (3) düzenlenirse hangi not defterleri değişir ve yeniden çalıştırılmalıdır?

<!--en:a1b5094f-->
2. Yerel PyTorch ortamınızı Linux üzerinde `torch==2.11.0+cu124` sürümünden macOS üzerinde CPU `torch==2.11.0` sürümüne geçiriyorsunuz. `tools/audit_outputs.py` kayıtlı PyTorch çıktılarını bayat işaretler mi? `torch==2.12.0` sürümüne yükseltirseniz ne olur?

<!--en:7316657d-->
3. `Trainer.prepare_batch` metodu `#@save` ile §{sec_oo-design} içinde (yalnızca CPU) tanımlanıyor ve §{sec_use_gpu} içinde `#@save` ile (yığınları GPU'ya taşıyacak biçimde) yeniden tanımlanıyor. `d2l/torch.py` içinde hangi sürüm yer alır ve §{sec_oo-design} not defterinin sonunda hangi sürüm çalışır?

<!--en:20cb6c50-->
::: {.slide title="Kavram Kontrolü: Sekmeler, Bayatlık ve Kütüphane Sırası (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:5d0eeb70-->
1. **Hem PyTorch hem de JAX not defterleri.** Hücre (3) etiketsiz olduğundan dosyadan üretilen her çerçeveye (`pytorch` ve `jax`) aittir; onu düzenlemek PyTorch not defterinde (3), (4) ve (5) numaralı hücrelerin, JAX not defterinde ise (3) ve (5) numaralı hücrelerin önek parmak izini geçersiz kılar.

<!--en:42bfdb4a-->
2. `2.11.0+cu124` $\to$ `2.11.0` CPU geçişi **çıktıları bayat işaretlemez**; çünkü CPU dizüstü bilgisayarların yanlış alarm almadan siteyi derleyebilmesi için parmak izi yerel derleme etiketlerini (`+cu124`) kırpar. **`2.12.0` sürümüne yükseltmek ise tüm PyTorch çıktılarını bayat işaretler**.

<!--en:f0e1bd0b-->
3. `d2l/torch.py` dosyası **§{sec_use_gpu} içindeki GPU duyarlı tanımı** içerir (kitap sırasındaki son tanım kazanır). §{sec_oo-design} başladığında `d2l.Trainer.prepare_batch` önce §{sec_use_gpu} sürümünü tutar; ancak §{sec_oo-design} içindeki `@d2l.add_to_class` hücresi çalıştığında bellekte bunun üzerine CPU sürümünü yazar ve §{sec_oo-design} boyunca o sürüm çalışır.

<!--en:8855a2f2-->
::: {.slide title="Özet: Dive into Deep Learning Kitabına Katkıda Bulunma"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:4555b508-->
| Derleme mekanizması | Tasarım ilkesi | Katkıcı eylemi |

<!--en:2094fec8-->
| **Tek kaynak (`chapter_*/*.md`)** | `.qmd`, `.ipynb`, `_slides/` ve `d2l/*.py` dosyalarını üretir | Yalnızca `.md` kaynağını (veya VS Code eşitleme eklentisiyle) düzenleyin; üretilmiş dosyaları asla elle düzenlemeyin |

<!--en:b2f16e50-->
| **Çoklu çerçeve sekmeleri** | `%%tab <fw>` kodu sınırlar; etiketsiz hücreler tüm çerçevelerde çalışır | Ortak bir hücreyi düzenlerken dosyadaki *her* çerçeve sekmesi için yeniden çalıştırıp çıktıları yakalayın |

<!--en:a026d2e7-->
| **`#@save` kütüphane çıkarımı** | `make lib`, `#@save` bloklarını kitap sırasıyla toplar (sonuncu kazanır) | Bir `#@save` bloğunu her düzenlediğinizde not defterlerini çalıştırmadan önce `make lib` koşun |

<!--en:586d2d43-->
| **Önek çıktı parmak izi** | Hücre önekini, `major.minor.patch` çerçeve sürümünü ve `d2l.X` kapanışını özetler | `make capture-outputs` çalıştırın ve `make audit-outputs` çıktısının sıfır bayat metin hücresi bildirdiğini doğrulayın |

<!--en:50a4fc51-->
| **Kaynak denetleyici (`lint_source.py`)** | Bölüm/sekme dengesi, hücre kimlikleri ve başvurular için hızlı ($<100\text{ ms}$) denetim | Her işlemeden önce `python3 tools/lint_source.py --corpus <file>.md` çalıştırın |

<!--en:39699c07-->
| **Git ve kodlama etmeni incelemesi** | Çalıştırılabilir doğrulamalı, değişiklik başına küçük dallı PR'lar | Etmenlerin üretilmiş dosyaları düzenlemediğinden veya denetimleri zayıflatmadığından emin olmak için `git diff` çıktısını inceleyin |
