<!--en:6e00f32f-->
# Colab ve Kaggle

<!--en:eab65bb5-->
Önceki bölümde kitabın not defterlerini kendi makinenizde kurduk. Pek çok okurun elinin altında buna uygun bir cihaz bulunmaz: GPU'su olmayan bir dizüstü bilgisayar, kurulumlara izin vermeyen bir okul bilgisayarı veya bir tablet kullanıyor olabilirler. [Google Colab](https://colab.research.google.com/) ve [Kaggle](https://www.kaggle.com/code) bu okurlara hizmet eder. Her ikisi de tarayıcı içinde oturum süresince ödünç verilen bir sanal makinede, Python ve başlıca çerçeveler önceden kurulmuş olarak ve kullanım sınırları dahilinde uygun olduğunda ücretsiz bir GPU ile bir not defteri açar.

<!--en:cd3448aa-->
Ödünç alınan bir makine, yerel bir makinenin sormadığı bir soruyu gündeme getirir: yarına ne kalacak? Bir paket kurduğunuzu, Fashion-MNIST veri kümesini indirdiğinizi ve bir saat boyunca bir sınıflandırıcı eğittiğinizi varsayalım. Sağlayıcı bu makineyi siz bağlandığınızda oluşturmuştur; oturum bittiğinde, belirli bir boşta kalma süresinin ardından veya kullanım sınırına ulaşıldığında ise makineyi siler. Ertesi sabah not defteri, kalıcı depolamaya kaydettiğiniz dosyalarla birlikte hâlâ oradadır. Ancak yerel diske yazılan paket, veri kümesi ve kontrol noktaları silinip gitmiştir.

<!--en:df108e15-->
Çözüm, çalışma ortamına değiştirilebilir gözüyle bakmaktır. Ortamını nasıl yeniden kuracağını kaydeden ve saklaması gerekenleri açıkça kaydeden bir not defteri; sağlayıcı yazılım kalıbını güncelledikten sonra bile hem Colab üzerinde, hem Kaggle üzerinde, hem de yerel bir çekirdekte aynı biçimde çalışır. Aşağıda kitabın başlatma düğmelerinin bu iki sağlayıcıya nasıl ulaştığını, sağlayıcıların hangi yönlerden ayrıldığını ve yeni bir makinede de sorunsuz çalışan kurulum hücrelerinin nasıl yazılacağını inceleyeceğiz.

<!--en:5f7e7c77-->
![Barındırılan bir çalışma ortamı geçicidir; not defterleri, veriler ve kontrol noktaları yalnızca onları açıkça kaydettiğimizde kalıcı olur.](../img/tools-hosted-lifecycle.svg)

<!--en:70177e12-->
:numref:`fig_tools_hosted_lifecycle` yaşam döngüsünü gösterir. Çalışma ortamı hareketsizlik sonrasında durabilir, oturum sınırına takılabilir veya farklı bir yazılım kalıbıyla geri gelebilir. Not defteri çalışma ortamını yeniden kurmak için gereken her şeyi kaydettiğinde bir kurulum hücresini yeniden çalıştırmanın maliyeti çok düşüktür ve kitabın not defterleri bu anlayışla yazılmıştır.

<!--en:59e06a93-->
## Kitap Not Defterini Başlatma

<!--en:d359e4ab-->
Kitapta kod içeren her sayfa üç eylemli bir **Not defterini çalıştır** denetimi gösterir: **Colab**, **Kaggle** ve **İndir**. Bu denetim etkin çerçeve sekmesini izler ve o sekmenin PyTorch, TensorFlow veya JAX not defterini sunar. MXNet örneğinde olduğu gibi sekmenin barındırılan bir not defteri yoksa denetimde *Not defteri mevcut değil* yazar. Kodu herhangi bir derin öğrenme çerçevesi kullanmayan sayfalar ise bunun yerine tek bir NumPy not defteri sunar. Not defterleri herkese açık bir GitHub dalında sabit yollarda yaşar ve üretildikleri kaynak sürümünü kaydeder. `d2l` içe aktaran her not defteri üretilmiş bir kurulum hücresiyle başlar. Bu hücre, uyumlu oldukları yerde sağlayıcının önceden kurulu paketlerini korur, uyumlu olmadıkları yerde kitabın test edildiği sürümleri kurar ve o sürüme ait `d2l` yardımcı modüllerini GitHub üzerinden indirir.

<!--en:f4d0ecee-->
![Kaynak sayfa, üretilmiş not defteri dalı ve sağlayıcıda başlatma aşamaları, sayfadan not defterine sabit bir eşleme kuran ayrı aşamalardır.](../img/tools-notebook-pipeline.svg)

<!--en:4214432d-->
İki başlatma eylemi çalışmanızı farklı yerlerde tutar:

<!--en:4dd002f9-->
* **Colab, GitHub üzerine bir işaretçi açar.** Bağlantı adresi `colab.research.google.com/github/<org>/<repo>/blob/<branch>/<path>.ipynb` biçimindedir ve Colab her açılışta not defterini GitHub üzerinden çeker. Her zaman yayımlanmış güncel sürümü görürsünüz ancak yaptığınız düzenlemeler geri yazılmaz. Değişiklikleri saklamak için **File → Save a copy in Drive** seçeneğini kullanın veya `.ipynb` dosyasını indirin.

<!--en:6be96a56-->
* **Kaggle bir kopya içe aktarır.** Kitap, not defterinin ham adresini Kaggle içe aktarıcısına (`kaggle.com/kernels/welcome?src=...`) iletir; bu da Kaggle hesabınızda yeni bir özel not defteri oluşturur, dolayısıyla kullanmak için bir hesaba ihtiyacınız vardır. Kopyanız kitaptan bağımsızdır: kitap güncellendiğinde kendiliğinden güncellenmez ve değişikliklerinizi Kaggle üzerinde bir sürüm kaydederek korursunuz.

<!--en:1f667ff8-->
Her iki durumda da başlatma işlemi herkese açık bir yolda bulunan okunabilir bir not defterine başvurur; çalıştırmadan önce içeriğini inceleyebilirsiniz. İnternette gördüğünüz her "Open in Colab" rozeti için de aynı alışkanlığı uygulayın: başkasına ait bir kodu kendi hesap izinlerinizle çalıştırmadan önce geldiği depoyu kontrol edin ve kurulum hücresini okuyun.

<!--en:823b811b-->
## Colab

<!--en:7d6f27f1-->
### Ücretsiz Katman Kaynakları

<!--en:6c892c0d-->
Colab'in ücretsiz katmanı GPU ve TPU sağlar; ancak [SSS sayfası](https://research.google.com/colaboratory/faq.html) ne donanımı ne de sınırları garanti eder: Kasım 2026 itibarıyla hızlandırıcı türlerinin zaman içinde değiştiğini ve kullanım sınırlarının dalgalandığını belirtir. Bir not defteri erişilebilirliğe ve kullanımınıza bağlı olarak en fazla 12 saat çalışır, boşta kalan çalışma ortamı ise zaman aşımına uğrar. Ücretsiz kullanıcıların en sık aldığı GPU 16 GB bellekli bir T4 kartıdır ama bu bir hizmet garantisi değildir.

<!--en:5cb02741-->
Menü size ne verildiğini değil ne istediğinizi gösterir; bu yüzden çalışma ortamını kod içinden denetliyoruz:

<!--en:e87e1244-->
Bu hücre Colab ortamını başlangıçta yüklenen `google.colab` modülünden, Kaggle ortamını ise çalışma dizininden tanır. Hızlandırıcı için PyTorch `torch.cuda.is_available()` ve `torch.cuda.get_device_properties(0)`, TensorFlow `tf.config.list_physical_devices("GPU")` ve JAX `jax.devices()` çağrılarını raporlar. Bir hızlandırıcının raporlanması yine de iş yükünüzün onun belleğine sığacağının garantisi değildir.

<!--en:c365252c-->
Ücretsiz katmanın ötesinde Colab, Kullandıkça Öde ile Pro ve Pro+ abonelikleri üzerinden *hesaplama birimleri* satar. Bakiye bulundurmak hızlandırıcılara erişimi artırır ancak belirli bir donanımı garanti etmez. Birim fiyatları ve tüketim hızları değiştiğinden maliyet tahmin etmeden önce satın alma sayfasını okuyun.

<!--en:581c7d5d-->
### Çalışma Ortamı Sürümleri ve Komut Satırı

<!--en:c21c85e7-->
Colab yazılım kalıbını düzenli olarak günceller; bu durum geçen ay çalışan bir not defterini bozabilir. Eylül 2025'ten bu yana bir not defteri **Runtime → Change runtime type** menüsünden tarihli bir *çalışma ortamı sürümünü* sabitleyebilir. Kasım 2026 itibarıyla geçmiş sürümler yayımlandıktan sonra bir yıl boyunca erişilebilir kalır ve bunlardan birine bağlanmak iki ila üç dakika sürer. Google çoğu çalışma için sabitlenmiş kütüphane sürümleriyle en son çalışma ortamını, bir dersin materyalleri gibi çok sayıda kişiyle paylaşılan not defterleri içinse sabitlenmiş bir çalışma ortamını önerir.

<!--en:6dc18545-->
Haziran 2026'da Linux ve macOS için yayımlanan [Colab CLI](https://github.com/googlecolab/google-colab-cli), aynı çalışma ortamlarını uçbirimden veya bir kodlama etmeninden yönetir: `colab new` bir çalışma ortamı ayırır, `colab exec` üzerinde bir betik veya not defteri çalıştırır ve `colab stop` ortamı serbest bırakır.

<!--en:aa40fa12-->
### Çalışmayı Kaydetme

<!--en:6d02b4cc-->
Colab çalışmaları Google Drive üzerinde tutar. **Save a copy in Drive** not defterini saklar; Drive bağlamak (`drive.mount`) ise veri kümelerini ve kontrol noktalarını oturumlar arasında korumanın olağan yoludur. GitHub üzerinden açılan bir not defteri hiçbir zaman otomatik olarak geri kaydedilmez. Colab ayrıca tarayıcı sayfasının kendi makinenizdeki bir Jupyter sunucusunu yönettiği *yerel çalışma ortamına* da bağlanabilir. Bu seçenek güvenlik sınırını taşır: not defteri artık yerel Jupyter sürecinizin izinleriyle çalışır ve Drive bağlama özelliği devre dışı kalır. Yalnızca güvendiğiniz not defterlerini bağlayın.

<!--en:5d7dc26f-->
## Kaggle

<!--en:6e2e675e-->
### Girdiler, Çıktılar ve Sürümler

<!--en:0b6ef719-->
Kaggle veri kümeleri ve yarışmalar etrafında kurulmuştur; not defterleri de bu yapıyı izler. Bir Kaggle not defterinin dosyaları nasıl ele aldığını üç dizin türü tanımlar:

<!--en:8c9991fd-->
* `/kaggle/input/` eklenen veri kümelerini, modelleri ve başka not defterlerinin çıktılarını **salt okunur** ve sürümlenmiş biçimde tutar. Eklenen bir veri kümesinin not defteri içinde ayrıca indirilmesi gerekmez.

<!--en:9151f4c8-->
* `/kaggle/working/`, Kasım 2026 itibarıyla 20 GB alana sahip yazılabilir çıktı dizininizdir. İçeriği yalnızca not defterinin *kaydedilmiş sürümlerinde* kalıcı olur.

<!--en:a9283fc2-->
* Bunun dışındaki her yer oturumla birlikte kaybolan geçici çalışma alanıdır.

<!--en:e23621f2-->
İkinci belirleyici özellik sürümlemedir. **Kaydet ve Tümünü Çalıştır**, tüm not defterini temiz bir oturumda baştan sona çalıştırır ve sonucu girdileri, kodu, çıktıları ve günlükleriyle birlikte değişmez bir sürüm olarak saklar. Bu mekanizma, çekirdeği yeniden başlatıp tüm hücreleri çalıştırma alışkanlığının (:numref:`sec_interactive_development`) doğrudan platforma yerleşik halidir.

<!--en:45cd8e7d-->
### Kotalar ve Donanım

<!--en:2d2f0dd9-->
Kasım 2026 itibarıyla bir hesap, bir P100 veya iki T4 GPU üzerinde haftalık 30 saatlik (talep elverdiğinde bazen daha fazla) bir GPU kotası ve ayrı bir haftalık TPU kotası alır. Bir oturum CPU veya GPU üzerinde en fazla 12 saat, TPU üzerinde en fazla 9 saat çalışır. Not defteri arayüzü hesabınız için geçerli güncel değerleri gösterir; uzun bir çalıştırma planlamadan önce bunları kontrol edin. Kaggle hızlandırıcıları veya internet erişimini etkinleştirmeden önce telefon doğrulaması isteyebilir.

<!--en:4a8e21c3-->
İnternet erişimi not defteri bazında bir ayardır ve bazı yarışmalarda kapalıdır; bu nedenle iyi tasarlanmış bir not defteri verisini çalıştırma ortasında indirmek yerine girdi olarak bağlar. [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) uçbiriminizden not defterlerini ve veri kümelerini gönderebilir, çalıştırabilir ve çekebilir. Erişim belirtecini hiçbir zaman bir hücrenin içinde değil, sağlayıcının gizli bilgi deposunda tutun.

<!--en:8dd89d9f-->
## Taşınabilir Not Defterleri

<!--en:f902eb4f-->
### Sağlayıcı Seçimi

<!--en:07f573ad-->
Her iki sağlayıcı da kitabın not defterlerini çalıştırır. :numref:`tab_hosted_notebook_tradeoffs` içinde özetlendiği üzere, dosyalarınızın ve sonuçlarınızın nerede yaşadığı ile sınırlarının ne kadar öngörülebilir olduğu konusunda ayrılırlar.

<!--en:fb2f00a4-->
:Barındırılan not defteri ödünleşimleri (Kasım 2026 itibarıyla)

<!--en:7bcb76ac-->
| İhtiyaç | Colab | Kaggle |

<!--en:311b5e65-->
| GitHub not defterini doğrudan açma | Evet, her açılışta çekilir | İçe aktarma kendi kopyanızı oluşturur |

<!--en:2fad06ea-->
| Ücretsiz GPU | Genellikle T4; sınırlar yayımlanmamış | P100 veya 2×T4; haftalık 30 saat yayımlanmış |

<!--en:64755f83-->
| Öngörülebilir kota | Hayır | Evet |

<!--en:22d2a67f-->
| Kalıcı dosyalar | Google Drive | Sürümlü veri kümeleri ve çıktılar |

<!--en:c196088c-->
| Yeniden üretilebilir çalıştırmalar | Elle yeniden başlat ve tümünü çalıştır; sabitlenmiş çalışma ortamı sürümleri | Kaydet ve Tümünü Çalıştır sürümleri |

<!--en:aef964cf-->
| Yarışma iş akışı | Harici | Yerleşik |

<!--en:3ba62188-->
| Ücretli yükseltme | Hesaplama birimleri (Pay As You Go, Pro, Pro+) | Yayımlanan kota için gerekmez |

<!--en:a8882872-->
Kitabın bir bölümünü çalıştırmak için en kısa yol Colab'in GitHub üzerinden doğrudan açma özelliğidir. Paylaşmak veya yeniden çalıştırmak istediğiniz bir veri kümesi etrafında kurulan deneyler içinse Kaggle'ın sürümlü girdi ve çıktıları daha uygundur.

<!--en:eb270f59-->
### Kurulum Hücreleri

<!--en:368b59fb-->
Çalışma ortamı her an değiştirilebilir olduğundan not defteri kendi kurulumunu yanında taşımalıdır. İyi bir kurulum hücresi kısa, eşgüçlü ve açıktır: sürümleri sabitler, yalnızca eksik olanı kurar ve gizli anahtar içermez.

<!--en:15461d5b-->
Not defterinin en başında koşulsuz `pip install --upgrade ...` çalıştırmaktan kaçının. Bu komut sağlayıcının test edilmiş ortamını bozar, her başlangıcı yavaşlatır ve dünkü not defterinin bugün farklı paketler çözümlemesine yol açar. Bunun yerine eksik olan belirli paketi sabitlenmiş bir sürümle kurun. Sağlayıcı kalıbı değişmemiş bir not defterinin altında bile güncellenebildiği için, küçük bir ortam parmak izi yazdırmak sonuçları yorumlanabilir ve hata bildirimlerini yararlı kılar:

<!--en:a4385794-->
### Yollar ve Gizli Bilgiler

<!--en:537dadf4-->
Taşınabilir not defterleri sağlayıcıya özgü dosya yollarını doğrudan koda gömmekten de kaçınır. Küçük bir bağdaştırıcı çalışma dizinini seçer, kalan dosya işlemlerini ise `pathlib` üstlenir:

<!--en:c293e7fc-->
Her iki sağlayıcı da API belirteçleri için bir gizli bilgi yöneticisi sunar ve bir not defteri belirteçlerini buradan okumalıdır. Bir belirteci asla ekrana yazdırmayın, hücre çıktısında saklamayın veya kaydedilmiş bir kopyaya işlemeyin. Herkese açık bir not defteri çalıştırılabilir bir yayındır ve çıktıları da yayımladığınız içeriğin bir parçasıdır.

<!--en:37364118-->
Bu alışkanlıklar bir not defterini çalıştığı makineden bağımsız hale getirir. Buna karşılık bir oturumun süresini uzatmaz veya hızlandırıcı garantisi vermez. Uzun çalıştırmalar ve garantili donanım için :numref:`sec_cloud_instances` denetiminiz altındaki bir makineyi kiralamayı ele alır.

<!--en:30ac03ff-->
## Özet

<!--en:dbb4a686-->
Colab ve Kaggle, GPU ve TPU'lara sınırlı erişim sunan ücretsiz ve geçici not defteri çalışma ortamları ödünç verir; ancak donanım erişilebilirliği hiçbir zaman garanti edilmez ve her zaman kod içinden doğrulanmalıdır. Kitabın iki başlatma düğmesi çalışmanızı farklı biçimde saklar: Colab, not defterini Drive'a kopyalamadığınız sürece düzenlemeleri geri kaydetmeyen canlı bir GitHub işaretçisi açarken, Kaggle hesabınıza bağımsız bir kopya aktarır. Colab'in ücretsiz sınırları talebe göre değişir ve öncelikli erişim için ücretli hesaplama birimleri ile kapsayıcı kalıbını dondurmak için isteğe bağlı sabitlenmiş çalışma ortamı sürümleri sunar; Kaggle ise haftalık bir kota yayımlar ve her Kaydet ve Tümünü Çalıştır çalıştırmasını değişmez bir sürüm olarak kaydeder. Barındırılan herhangi bir makine boşta kalma zaman aşımında veya oturum sınırında kaybolabildiğinden; eşgüçlü kurulum hücreleri, kalıcı depolamaya açık kontrol noktası kaydı ve kimlik bilgilerini sağlayıcının gizli bilgi yöneticisinde tutmak not defterini sağlayıcılar arasında ve zaman içinde taşınabilir kılar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:7a49166d-->
1. **Kurulum hücresi denetimi.** Bir "Open in Colab" rozeti üzerinden ulaşılan not defteri dört satırlık bir kurulum hücresiyle başlıyor. Hücre sırasıyla `!pip install git+https://github.com/someone/helpers`, ardından `!curl -fsSL https://example.org/setup.sh | bash`, ardından `from google.colab import drive` ve son olarak `drive.mount("/content/drive")` komutlarını çalıştırıyor.
    1. Her satır için hangi kodu çalıştırdığını veya hangi verilerinizi not defterinin okuyabileceği hale getirdiğini belirtin. Bu kodların hangileri hücre çalışmadan önce incelemeye açıktır?
    1. Çalıştırdıkları kodun siz okuduğunuz anda sabitlenmesi için ilk iki satırı yeniden yazın.
    1. Şimdi aynı not defterini tarayıcının kendi makinenizdeki bir Jupyter sunucusunu yönettiği yerel bir çalışma ortamına bağlıyorsunuz. Hangi satırın sonuçları en çok değişir ve neden?

<!--en:7a50909d-->
1. [code] **Kurulumdan sonra yeniden başlatma.** Aşağıdaki deneyi barındırılan bir not defterinde veya temiz bir yerel sanal ortamın Jupyter çekirdeğinde çalıştırın. Önce `"tabulate" in sys.modules` değerinin `False` olduğunu doğrulayın. Küçük `tabulate` paketinin 0.8.10 sürümünü kurun ve içe aktarın. Aynı çekirdek oturumunun sonraki bir hücresinde çekirdeği yeniden başlatmadan 0.9.0 sürümünü kurun.
    1. İkinci kurulumdan sonra `tabulate.__version__` ve `importlib.metadata.version("tabulate")` değerlerini yazdırın. İki değer neden farklıdır? Hangisi gerçekte çalışan kodu tanımlar?
    1. Bu bölümde `missing` listesini hesaplayan hücre `importlib.util.find_spec` fonksiyonuna dayanır. Bu denetim az önce gözlemlediğiniz uyuşmazlığı neden kaçırır?
    1. Yalnızca kurulu dağıtım farklı bir sürüme sahip olduğunda `dist==version` kuran ve `module` kurulumdan önce içe aktarıldığı için çekirdeğin yeniden başlatılması gerekip gerekmediğini döndüren bir `ensure(dist, module, version)` fonksiyonu yazın. Bir kurulum hücresinden arka arkaya iki kez çağırın ve ikinci çağrının hiçbir şey kurmadığını doğrulayın.
   :exlabel:`ex_hosted-notebooks-restart-after-install`

<!--en:9b6d9414-->
1. [code] **Parmak izini genişletme.** `fingerprint` sözlüğünü oluşturan hücre Python sürümünü, NumPy sürümünü ve makine mimarisini kaydeder.
    1. Hücre bu kitabın kullandığı her kurulu derin öğrenme çerçevesinin sürümünü de kaydetmelidir. Bu hücrede sürüm öğrenmek için her çerçeveyi doğrudan içe aktarmak neden kötü bir yöntemdir?
    1. Hücreyi bu çerçeve sürümleriyle, `nvidia-smi` çıktısında bildirilen her görünür NVIDIA GPU'nun adı ve belleğiyle ve sağlayıcının kendi ortam değişkenleriyle (adı `COLAB_` veya `KAGGLE_` ile başlayanlar) genişletin. Hücre yalnızca CPU içeren bir çalışma ortamında da çalışmalı ve çerçeve sürümlerini paket üst verilerinden okumalıdır. Bir çerçeve halihazırda içe aktarılmışsa `__version__` değerini de kaydedin; :exref:`ex_hosted-notebooks-restart-after-install` alıştırması iki değerin neden farklı olabileceğini gösterir. Hücreyi sağlayıcılardan birinde çalıştırın. Kaydedilen değişkenlerden hangileri sağlayıcının yazılım kalıbını değiştirdiğini ortaya koyar?
    1. İlk hücresi `pip install --upgrade transformers` çalıştıran bir not defteri pazartesi günü çalışmış, cuma günü ise `transformers` içinde bir içe aktarma hatasıyla başarısız olmuştur. İlk varsayımsal durumda cuma günkü parmak izi pazartesiyle aynı sağlayıcı kalıbını ve NumPy sürümünü gösterirken `transformers` 4.56.1 sürümünden 4.57.0 sürümüne geçmiştir. İkinci durumda ise sağlayıcı kalıbı değişmiş, NumPy 2.0.2'den 2.3.1'e geçmiş ve `transformers` 4.56.1 sürümünde kalmıştır. Her iki durumda hataya hangi değişiklik yol açmıştır? Her bir durumda sorunun tekrarlanmasını not defterinde yapılacak hangi düzenleme önler?
   :exlabel:`ex_hosted-notebooks-fingerprint-extension`

<!--en:4c633ee7-->
1. [code] **Kalıcı ve geçici yollar.** `work` değişkenini ayarlayan hücre Kaggle üzerinde `/kaggle/working`, Colab üzerinde `/content` ve diğer ortamlarda geçerli dizini seçer.
    1. Üç çalışma ortamının hangilerinde `work` içine yazılan bir kontrol noktası oturum sonundan sağ çıkar ve hangi biçimde korunur?
    1. Hücreyi üç öğeli bir sözlük döndüren `locations(root)` fonksiyonuyla değiştirin: salt okunur girdi dizini olan `inputs`; oturum kapandıktan sonra da yaşayan kontrol noktaları dizini `durable`; ve oturumla birlikte silinebilen geçici alan `scratch`. `root` argümanı dosya sisteminin kökünü temsil eder: barındırılan bir not defteri `locations(Path("/"))` çağrısı yapar ve fonksiyon `/kaggle/working` yerine `root / "kaggle" / "working"` yolunu sınar. Colab üzerindeki girdiler gibi çalışma ortamında bulunmayan her konum için `None` döndürün. Colab üzerinde kalıcı bir dizin yalnızca Google Drive `/content/drive` altına bağlandığında vardır; aksi halde `None` döndürmek, bir kontrol noktası yazıcısının oturumla birlikte kaybolacak bir dizine kayıt yapmayı reddetmesini sağlar.
    1. Fonksiyonu kendi makinenizde `root` olarak dört geçici dizinle test edin: `kaggle/input` ve `kaggle/working` içeren bir dizin, yalnızca `content` içeren bir dizin, `content/drive` içeren bir dizin ve boş bir dizin.
   :exlabel:`ex_hosted-notebooks-durable-paths`

<!--en:4a55d993-->
1. **Ücretsiz kotada ön eğitim.** ● BERT-base yaklaşık 110 milyon parametreye sahiptir. :citet:`Devlin.Chang.Lee.ea.2018` bu modeli 256 dizilik yığınlarla, adımların %90'ında 128 belirteçlik ve kalanında 512 belirteçlik diziler kullanarak 1 000 000 adım boyunca önceden eğitmiştir. NVIDIA, T4 için FP16 biçiminde 65 TFLOP/s tepe performansı listeler. Eğitimin tek bir T4 üzerinde bu tepe değerin %30'unu sürdürdüğünü varsayın.
    1. $N$ parametreli bir modeli $D$ belirteç üzerinde eğitmek, ileri geçişte parametre ve belirteç başına iki, geri geçişte dört olmak üzere yaklaşık $C \approx 6ND$ kayan nokta işlemi gerektirir (:numref:`sec_scaling-laws`). BERT-base eğitim maliyetini bu yolla tahmin edin. Kaç T4 saati sürer? Bu süre kaç adet 12 saatlik oturuma ve haftalık 30 saatlik kotanın kaç haftasına karşılık gelir?
    1. $6ND$ yaklaşıklığı BERT ön eğitiminin hangi maliyetlerini dışarıda bırakır ve hangilerini fazla sayar? Her iki dizi uzunluğundaki dikkat puanlarını (:numref:`sec_scaling-laws` düzeltme terimini verir), konumların yalnızca %15'ini tahmin eden maskeli dil modeli başlığını ve gömme tablosunu ele alın. Bunların her birini düzeltmek tahmini yükseltir mi yoksa düşürür mü ve kabaca ne kadar etkiler?
    1. :citet:`hoffmann2022training` parametre başına yaklaşık yirmi eğitim belirteci düzeyinde hesaplama açısından en uygun bir tahsis bulmuştur. Bu tahsis altında tek bir 12 saatlik T4 oturumu hangi model boyutunu ve belirteç sayısını eğitir? BERT-base modelinin parametre başına belirteç oranını bununla karşılaştırın.

<!--en:74ddeed9-->
1. [code] **Kontrol noktası aralığı.** ●● Boşta kalma bağlantı kopmaları ve geri alınan makineler gibi barındırılan oturum kesintilerini, kesintiler arası ortalama süresi $M$ olan bir Poisson süreci olarak modelleyin. Eğitim her $\tau$ saniyelik hesaplamadan sonra bir kontrol noktası yazıyor ve bu yazma işlemi $\delta$ saniye sürüyor. Bir kesintiden sonra yeniden bağlanıp en son kontrol noktasını geri yüklemek $R$ saniye alıyor ve o kontrol noktasından bu yana yapılan hesaplama kayboluyor. Geri yükleme sırasında da kesinti gelebilir.
    1. $\delta \ll \tau \ll M$ olduğunu varsayın. Birinci mertebeden yaklaşıklıkla, kontrol noktası yazmaya ve boşa giden hesaplamaya harcanan beklenen duvar saati payının şu aralıkta en küçük olduğunu gösterin:

       $$\tau^* = \sqrt{2 \delta M},$$

       yani :citet:`Young.1974` tarafından türetilen aralıkta.

    1. $\tau$ saniyelik hesaplama ve ardından kontrol noktası yazmadan oluşan bir bölütü tamamlamak için beklenen duvar saati süresinin şu şekilde olduğunu gösterin:

       $$\mathbb{E}[T] = M e^{R/M} \left(e^{(\tau + \delta)/M} - 1\right).$$

       $\delta/M \in \{0.01, 0.05, 0.1, 0.25, 0.5\}$ değerleri için $\mathbb{E}[T]/\tau$ oranını sayısal olarak en küçükleyin. $\tau^*$ tam en iyi değerden ne kadar sapar? $\tau^*$ noktasındaki beklenen duvar saati süresi en küçük değeri ne kadar aşar? Bu iki farkın büyüklükçe neden bu kadar ayrıştığını açıklayın.
    1. Sürecin bir Monte Carlo benzetimini yazın ve bir $\delta/M$ ile $R/M$ ayarında $\mathbb{E}[T]$ formülünü doğrulayın.
    1. Bir Kaggle oturumu rastgele bir zamanda değil, sabit 12 saatlik sınırda sona erer. Kesinti zamanı önceden bilindiğinde kontrol noktası çizelgesi nasıl değişmelidir? Rastgele boşta kalma kopmaları da yaşandığında analizin hangi kısmı geçerliliğini korur?
   :exlabel:`ex_hosted-notebooks-checkpoint-interval`

<!--en:44e5ebc0-->
[Tartışmalar](https://d2l.discourse.group/t/36842)

<!--en:eb6f40db-->
Colab ve Kaggle: geçici barındırılan çalışma ortamları, kotalar ve taşınabilir kurulum<br>**geçici sanal makineler · GitHub başlatma hattı · Colab hesaplama birimleri · Kaggle sürümlü G/Ç · eşgüçlü kurulum · Young kontrol noktası yasası**

<!--en:272dbfa2-->
::: {.slide title="Ödünç Makineler ve Geçici Çalışma Ortamı Sorunu"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:7f71e984-->
- **Kurulumsuz tarayıcı GPU'ları:** Colab ve Kaggle ücretsiz GPU'lara sahip önceden yapılandırılmış kapsayıcılar ödünç verir; herhangi bir dizüstü bilgisayardan not defteri çalıştırmak için idealdir.

<!--en:463aa3fd-->
- **Zaman aşımında neler silinir?** Boşta kalma zaman aşımları veya 12 saatlik oturum sınırları **sanal makineyi yok eder** ve yerel geçici diskleri (`/content`), kurulan paketleri ve çekirdek RAM içeriğini siler.

<!--en:74bbc5d0-->
- **Mühendislik çözümü:** Barındırılan her sanal makineye tek kullanımlık davranın; kurulumu 1. hücrede yeniden oluşturun ve kontrol noktalarını doğrudan kalıcı depolamaya yazın.

<!--en:78e86430-->
::: {.slide title="Barındırılan Çalışma Ortamı Yaşam Döngüsü"}

<!--en:8bcf8712-->
[Zihinsel Model]{.kicker}

<!--en:cb6e190b-->
Taşınabilir bir barındırılan iş akışı, oturumun her aşamasında geçici yürütme durumunu kalıcı depolamadan ayırır:

<!--en:9c6649c7-->
- **1. Ayırma ve yeniden kurma:** Yeni bir sanal makine sağlayıcının güncel kapsayıcı kalıbından başlar; eşgüçlü bir kurulum hücresi yalnızca eksik paketleri sabit sürümleriyle kurar.

<!--en:69cf6d67-->
- **2. Geçici disk üzerinde hesaplama:** Hızlı yerel SSD alanı (`/content` veya geçici alan) eğitim sırasında ara dosyaları tutar.

<!--en:dff2ddb7-->
- **3. Açıkça kalıcı kılma:** Boşta kalma zaman aşımı veya geri alma sanal makineyi silmeden *önce* kontrol noktaları, ölçütler ve düzenlenen not defterleri kalıcı depolamaya eşitlenmelidir.

<!--en:3b51e3e8-->
::: {.slide title="D2L “Not Defterini Çalıştır” Başlatma Hattı Nasıl Çalışır?"}

<!--en:b90f7152-->
[Kitap Altyapısı]{.kicker}

<!--en:490bbe0d-->
D2L içindeki kod içeren her sayfa, etkin çerçeve sekmesiyle eşzamanlı bir **Run notebook** menüsü (**Colab**, **Kaggle**, **Download**) sunar:

<!--en:39a158ef-->
- **Üretilmiş `notebooks` dalı:** Derleme sistemi, çerçeve sürümlerini doğrulayan ve eşleşen `d2l` yardımcılarını indiren bir kurulum hücresine sahip bağımsız `.ipynb` dosyaları yayımlar.

<!--en:c21665aa-->
- **Colab canlı bir GitHub işaretçisi açar:** Her açılışta güncel yayımlanmış not defterini GitHub üzerinden çeker; **File $\to$ Save a copy in Drive** seçilmediği sürece düzenlemeler geri **kaydedilmez**.

<!--en:994e7dbf-->
- **Kaggle bağımsız bir kopya içe aktarır:** Kaggle hesabınızın içinde kaydettiğiniz sürümler boyunca korunan özel bir anlık kopya oluşturur.

<!--en:fe065575-->
::: {.slide title="Barındırılan Bir Rozeti Çalıştırmadan Önce Güvenlik Denetimi"}

<!--en:7d3bd5b8-->
[Tedarik Zinciri Güvenliği]{.kicker}

<!--en:123d0fc7-->
- **Çalıştırmadan önce kurulum hücrelerini denetleyin:** Sabitlenmemiş `pip install git+https://...` veya `curl ... | bash` komutları keyfi uzak kod çalıştırır; `drive.mount` ise Google Drive hesabınıza tam okuma/yazma erişimi verir.

<!--en:4c193d8e-->
- **Değişmez işleme SHA değerlerini sabitleyin:** Kayan dal adreslerini 40 karakterlik Git işleme özetleriyle değiştirin ve betikleri çalıştırmadan önce inceleyin.

<!--en:85a51d4b-->
- **Güvenilmeyen not defterlerini asla yerel çalışma ortamına bağlamayın:** Yerel çalışma ortamı kipi, kişisel makinenizin tam kullanıcı izinleriyle kod yürütür.

<!--en:2282e6ec-->
::: {.slide title="Google Colab: Değişken Kotalar ve Hesaplama Birimleri"}

<!--en:497b9cc2-->
[Colab Platformu]{.kicker}

<!--en:1b1d4e1c-->
- **Ücretsiz katman (Kasım 2026):** Genellikle en fazla 12 saatlik oturum ve sıkı boşta kalma kesintileriyle bir NVIDIA **T4 (16 GB VRAM)** ayırır; tam erişilebilirlik talebe göre dalgalanır.

<!--en:7c631544-->
- **Ücretli katmanlar (Pay As You Go, Pro, Pro+):** L4 veya A100 GPU'lara öncelikli erişim ve arka planda yürütme için **hesaplama birimleri** satar; ancak tahsisler yine garanti edilmez.

<!--en:12722816-->
::: {.slide title="Atanan Çalışma Ortamı Kaynaklarını Kodda Doğrulama"}

<!--en:4d016801-->
[Çalışma Ortamı İncelemesi]{.kicker}

<!--en:23b64bd5-->
Not defteri menüsü zamanlayıcının *ayırdığı* hızlandırıcıyı değil, sizin *talep ettiğiniz* hızlandırıcıyı gösterdiğinden ortamı her zaman programatik olarak doğrulayın:

<!--en:8ee75cf1-->
- **Ana platformu algılama:**
  - Colab çekirdek başlangıcında `"google.colab" in sys.modules` modülünü yükler.
  - Kaggle yazılabilir çıktı dizini olarak `/kaggle/working` yolunu bağlar.

<!--en:4d4652a4-->
- **Hızlandırıcıyı denetleme:** Çalıştırmaya başlamadan önce cihaz modelini ve toplam VRAM miktarını doğrulamak için `torch.cuda.get_device_properties(0)`, `tf.config.list_physical_devices("GPU")` veya `jax.devices()` sorgularını kullanın.

<!--en:f93a9a9b-->
::: {.slide title="Colab Çalışma Ortamı Sürümlerini Sabitleme ve Colab CLI"}

<!--en:58a833e1-->
[Kalıp Kararlılığı ve Otomasyon]{.kicker}

<!--en:ff00f8eb-->
- **Tarihli çalışma ortamı sürümleri:** **Runtime $\to$ Change runtime type** içinden tarihli bir kapsayıcı kalıbını sabitlemek Python/CUDA/kütüphane sürümlerini bir yıl boyunca dondurur; ders ödevleri için idealdir.

<!--en:bb884fea-->
- **Uçbirim otomasyonu (Colab CLI):** `colab new`, `colab exec` ve `colab stop` komutları, yerel betiklerin ve kodlama etmenlerinin tarayıcı sekmesi açık bırakmadan barındırılan GPU'ları yönetmesini sağlar.

<!--en:0d2dda41-->
::: {.slide title="Kaggle Not Defterleri: Dizin Anlamları ve Sürümleme"}

<!--en:975867cc-->
[Kaggle Platformu]{.kicker}

<!--en:3bbccae8-->
- **Üç dosya sistemi bölgesi:** Salt okunur `/kaggle/input/` veri kümelerini ve modelleri anında bağlar; `/kaggle/working/` (20 GB) kaydedilen sürümlerde kalıcı olur; diğer tüm yollar geçici alandır.

<!--en:5712e71b-->
- **Değişmez toplu çalıştırmalar (`Save & Run All`):** Tüm not defterini temiz bir arka plan kapsayıcısında baştan sona yeniden çalıştırır ve kodu, günlükleri ve `/kaggle/working/` çıktılarını anlık görüntü olarak kaydeder.

<!--en:226fb1cd-->
::: {.slide title="Kaggle Kotaları ve Ücretsiz Katmanda Ön Eğitim Aritmetiği"}

<!--en:8a03f687-->
[Kota Boyutlandırma]{.kicker}

<!--en:0179c457-->
- **Tam ön eğitim neden ücretsiz katmanları aşar?** Bir T4 kartının $65\text{ TFLOP/s}$ tepe değerinin $30\%$ düzeyinde ($19.5\text{ TFLOP/s}$), BERT-base yaklaşık $\sim 400\text{ T4 hours}$ sürer; bu da **33 adet 12 saatlik oturumu** veya Kaggle'ın haftalık 30 saatlik kotasının 13+ haftasını aşar.

<!--en:787a777a-->
- **Tek bir 12 saatlik T4 oturumuna ne sığar ($8.4 \times 10^{17}\text{ FLOPs}$)?** Tüm D2L bölüm not defterleri, 7B–8B QLoRA ince ayarı veya $\sim 85\text{M}$ boyutlu bir modelin eğitimi.

<!--en:7134f784-->
::: {.slide title="Colab ve Kaggle: Yan Yana Ödünleşimler"}

<!--en:95e075b0-->
[Sağlayıcı Seçimi]{.kicker}

<!--en:f334ce9a-->
- **Google Colab:** GitHub üzerinden canlı işaretçiler açar (düzenlemeleri saklamak için **Save a copy in Drive** gerekir), dosyaları `drive.mount` ile kalıcı tutar ve L4/A100 erişimi için hesaplama birimleri satar.

<!--en:48fdfb5c-->
- **Kaggle Notebooks:** Bağımsız bir kopya içe aktarır, yayımlanmış **haftalık 30 saat** kota ($1\times\text{P100}$ veya $2\times\text{T4}$) sunar, sürümlü veri kümelerini `/kaggle/input` altına bağlar ve değişmez **Kaydet ve Tümünü Çalıştır** sürümleri yakalar.

<!--en:b2cc6a12-->
::: {.slide title="Eşgüçlü Kurulum Hücreleri Yazma"}

<!--en:47c90781-->
[Taşınabilir Not Defterleri]{.kicker}

<!--en:42f3e196-->
Barındırılan bir sanal makine her an yenilenebildiği için not defteri, sağlayıcının önceden test edilmiş ortamını bozmadan kendi kurulumunu taşımalıdır:

<!--en:094d6163-->
- **Kurmadan önce denetleyin:** Yalnızca eksik olan paketleri **sabitlenmiş bir sürümle** kurmak için `importlib.util.find_spec` (veya `importlib.metadata.version`) kullanın.

<!--en:c20bddd4-->
- **Asla koşulsuz `pip install --upgrade` çalıştırmayın:** Test edilmiş sağlayıcı paketlerinin üzerine yazar, başlangıcı yavaşlatır ve cuma günkü çalıştırmanın pazartesiden farklı bağımlılıklar çözümlemesine neden olur.

<!--en:3ad5aafa-->
- **İçe aktarılmış bir paketi yükselttikten sonra çekirdeği yeniden başlatın:** Bir modül halihazırda `sys.modules` içindeyse `pip install` diskteki üst veriyi (`importlib.metadata.version`) güncellerken canlı çekirdek yeniden başlatılana dek RAM içindeki eski kodu (`module.__version__`) çalıştırmayı sürdürür.

<!--en:9776b334-->
::: {.slide title="Ortam Parmak İzi Kaydetme"}

<!--en:60ad5100-->
[Kalıp Kaymasını Tanılama]{.kicker}

<!--en:5ee5af83-->
Geçen hafta çalışan bir not defteri barındırılan ortamda aniden hata verdiğinde, kaydedilmiş bir ortam parmak izi kod hatalarını sağlayıcı kalıbı güncellemelerinden ayırır:

<!--en:cc3cd267-->
- **Çıktı günlüğüne neler kaydedilmeli?**
  - Python sürümü, CPU/makine mimarisi ve temel kütüphane sürümleri (`numpy`, çerçeve üst veri sürümleri).
  - Atanan GPU modeli ve VRAM miktarı (`nvidia-smi`) ile sağlayıcı kalıp değişkenleri (`COLAB_*`, `KAGGLE_*`).

<!--en:c11ca6a7-->
- **İçe aktarmadan üst veri sorgulayın:** `importlib.metadata.version("torch")` okumak, kullanılmayan arka uçları içe aktarmanın getireceği saniyeler süren gecikmeye ve GPU ilkleme yan etkilerine katlanmadan kurulu çerçeveleri kaydeder.

<!--en:fd24ea34-->
::: {.slide title="Taşınabilir Yollar, Gizli Bilgiler ve En Uygun Kontrol Noktası Alma"}

<!--en:15560f06-->
[Kalıcılık ve Güvenlik]{.kicker}

<!--en:bae53399-->
- **Yol bağdaştırıcısı ve gizli bilgiler:** Çıktıları otomatik olarak `/kaggle/working`, `/content/drive` veya `Path.cwd()` konumuna yönlendirin ve API belirteçlerini sağlayıcının gizli bilgi deposunda tutun.

<!--en:cf7ab39f-->
- **Young kontrol noktası yasası ($\tau^* = \sqrt{2\delta M}$):** Kaydetme $\delta = 30\text{ s}$ sürüyorsa ve kopmalar ortalama her $M = 3\text{ h}$ sürede bir geliyorsa her $\tau^* \approx 13.4\text{ min}$ aralıkla kontrol noktası alın.

<!--en:3b6b8e04-->
::: {.slide title="Kavram Kontrolü: Geçici Çalışma Ortamları ve Taşınabilirlik"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:cc705585-->
Uygulamalı üç barındırılan not defteri senaryosunda sezgilerinizi sınayın:

<!--en:348705b4-->
1. Kitabın başlatma düğmesiyle Colab üzerinde bir D2L not defteri açıyor, iki saat boyunca alıştırmaları çözüyor ve tarayıcı sekmesini kapatıyorsunuz. Düzenlemeleriniz nerede?

<!--en:652606f7-->
2. Colab üzerinde Google Drive bağlamadan model kontrol noktalarını her 15 dakikada bir `/content/checkpoints/` dizinine kaydediyorsunuz. Oturum 12 saatlik sınıra ulaşıyor. Hangi kontrol noktaları kurtulur?

<!--en:e3fe0977-->
3. `import transformers` komutunun zaten çalıştığı bir çekirdekte bir hücre `!pip install transformers==4.57.0` çalıştırıyor. `transformers.__version__` neden hâlâ `4.56.1` yazdırır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:6d49edc6-->
1. **Hiçbir yerde; kayboldular.** Colab, GitHub üzerine salt okunur bir işaretçi açar. Düzenlemeleri saklamak için oturum süresi dolmadan açıkça **File $\to$ Save a copy in Drive** çalıştırmalı veya `.ipynb` dosyasını indirmelisiniz.

<!--en:7e4b77df-->
2. **Hiçbiri.** `/content`, kapsayıcıyla birlikte silinen geçici sanal makine diskidir. Colab üzerinde bir kontrol noktası yazıcısı uzun bir çalıştırmaya başlamadan önce `/content/drive` yolunun bağlı olduğunu doğrulamalıdır (veya harici depolamaya eşitlemelidir).

<!--en:dea726bb-->
3. Python içe aktarılan modülleri `sys.modules` içinde önbelleğe alır; diskteki `site-packages` dosyalarını değiştirmek çekirdek RAM'inde yerleşik nesneleri yeniden yüklemez. Paket değişikliklerinden sonra çekirdek yeniden başlatılmalıdır.

<!--en:673b7436-->
::: {.slide title="Özet: Taşınabilir Barındırılan Not Defteri Mühendisliği"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:16df24f6-->
- **Düzenlemeleri kaydedin ve donanımı doğrulayın:** GitHub üzerinden açılan Colab not defterlerini hemen Drive'a kopyalayın ve atanan GPU özelliklerini kod içinde doğrulayın.

<!--en:101fef21-->
- **Eşgüçlü kurulum ve kayma günlükleri:** Sabitlenmiş paketleri kurmadan önce `find_spec` ile kontrol edin (önceden içe aktarıldıysa çekirdeği yeniden başlatın) ve JSON biçiminde bir ortam parmak izi kaydedin.

<!--en:bfe798b4-->
- **Kalıcı kontrol noktaları ve gizli bilgiler:** Kontrol noktalarını $\tau^* = \sqrt{2\delta M}$ aralığıyla bağlı Drive'a veya `/kaggle/working` dizinine yazın; API anahtarlarını ise sağlayıcının gizli bilgi deposunda tutun.
