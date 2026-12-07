<!--en:cf0ae197-->
# Not Defterleri

<!--en:4b265849-->
Şimdiye dek okuduğunuz her bölüm kodu açıklayıcı metnin hemen yanına yerleştirdi ve her kod hücresinin çıktısını altına yazdırdı. Okurken bu hücrelerden birini değiştirmek istemiş olabilirsiniz: daha küçük bir öğrenme oranı, daha geniş bir katman ya da eğitim verisinin yarısını deneyip ne olacağını görmek gibi. Kitap tam da bunun için yazılmıştır. Her bölüm; metni, matematiği, kodu ve sonuçları bir arada tutan ve her seferinde bir hücre düzenleyip çalıştırabileceğiniz tek bir Jupyter not defteridir.

<!--en:222e5070-->
Hücreleri tek tek çalıştırmak, düz bir betiğin hiçbir zaman doğurmadığı bir soruyu gündeme getirir: ekrandaki sonucu hangi kod üretti? Bir not defteri çalıştırdığınız her şeyi çalıştırdığınız sırayla hatırlar ve bu sıra sayfadaki sırayla örtüşmek zorunda değildir. Bu yüzden bir not defteri, yeniden başlatma sonrasında yazarı da dahil kimsenin yeniden üretemeyeceği bir sonuç gösterebilir. Bunun çaresi, bir sonuca güvenmeden veya onu paylaşmadan önce not defterini yeniden başlatıp en baştan çalıştırmaktır.

<!--en:67c5ee3e-->
Aşağıda bir not defterinin durumunu nerede tuttuğunu ve bunu nasıl denetleyeceğimizi açıklıyor, kitabın not defterlerini kendi makinenizde kuruyor ve bunlarla bir düzenleyici içinden ve uzak bir GPU üzerinde nasıl çalışılacağını gösteriyoruz. Hiçbir şey kurmamayı tercih ederseniz :numref:`sec_hosted_notebooks` aynı not defterlerini Colab veya Kaggle üzerinde ücretsiz çalıştırır. Dizüstü bilgisayarınızın sunduğundan daha güçlü bir donanıma ihtiyaç duyarsanız :numref:`sec_cloud_instances` içeriğine bakın.

<!--en:223df25a-->
## Not Defteri Yürütme Modeli

<!--en:ca31af2b-->
Düz bir Python betiği her seferinde en baştan çalışır; dolayısıyla bir veri kümesini yükleyip ön işlemek gibi yavaş bir adım her deneyde tekrarlanır. Not defteri ise çalıştırmalar arasında canlı bir Python sürecini (*çekirdek*) ayakta tutar: veriyi bir kez yükleyin, ardından veri bellekte kalırken model üzerinde istediğiniz kadar yineleme yapın. Satır içi grafikler ve iç içe geçmiş açıklamalar bu yürütme modelini hem öğretim hem de araştırma için son derece kullanışlı kılar.

<!--en:9b8fb374-->
Ne var ki aynı bellek, kendisini dolduran koddan daha uzun yaşar: bir değişkeni atayan hücreyi düzenlediğinizde veya sildiğinizde bile değişken değerini korur. Bu nedenle söz konusu *durumun* nerede yaşadığını ve ne kadar süre varlığını koruduğunu bilmemiz gerekir.

<!--en:753d0092-->
### Belge ve Çekirdek

<!--en:8389c217-->
Bir not defterinin iki parçası vardır. *Belge* hücreleri ve kaydedilmiş çıktıları saklar; okuduğunuz, paylaştığınız ve sürüm kontrolüne işlediğiniz şey budur. *Çekirdek* ise canlı durumu tutar: içe aktarılmış modüller, değişkenler, rastgele sayı üreteçleri, açık dosyalar, derlenmiş programlar ve hızlandırıcı belleği. Belge hücreleri yukarıdan aşağıya sıralarken çekirdek yalnızca onları *çalıştırdığınız* sırayı bilir. Bu iki sırayı birbirine karıştırmak pek çok not defteri hatasının kaynağıdır.

<!--en:3fa3a42f-->
![Belge hücreleri yukarıdan aşağıya sıralar; çekirdek ise durumu çalıştırma sırasına göre biriktirir. Yeniden başlat ve tümünü çalıştır işlemi belge sırasını (bir okurun yeniden üretebileceği tek sırayı) baştan oynatarak uyuşmazlığı ortaya çıkarır.](../img/tools-kernel-state.svg)

<!--en:33eb86c8-->
:numref:`fig_tools_kernel_state` klasik hata örneğini gösterir. Bir düzenleme oturumu sırasında önce veri yükleme hücresini çalıştırdınız, ardından onun *üstüne* bir model tanımlama hücresi yazdınız ve çekirdek `data` değişkenini zaten tuttuğu için her şey sorunsuz çalıştı. Artık belge gerçekte hiç yaşanmamış bir öykü anlatıyordur. Hücreleri ekranda görünen sırayla çalıştıran bir okur veya ertesi gün çekirdeği yeniden başlatan siz `NameError` hatasıyla karşılaşırsınız.

<!--en:2810c168-->
Çalıştırma sayaçları (`In [3]`, `In [1]`, …) çekirdek başladığından bu yana yapılan hücre çalıştırmalarını numaralandırır; bunlar bir bağımlılık çizgesi değil, yalnızca tarihsel ipuçlarıdır. Aşağıdaki hücre çifti belge sırasına uygun, zararsız durumu gösterir: ikinci hücre yalnızca birincisi çalıştığı için çalışır.

<!--en:7e12c6e4-->
Bu bağımlılık okuma sırasını izlediği için sorunsuzdur. Kendisinin *altındaki* bir atamaya ya da daha sonra sildiğiniz bir hücreye bağımlı olan bir hücre ise sorunludur. Hücreleri küçük tutun, fonksiyon tanımlarını deneylerden ayırın ve pek çok hücre boyunca genel değişkenleri yerinde değiştirmek yerine veriyi açıkça argüman olarak geçirin.

<!--en:27209795-->
### Yeniden Başlat ve Tümünü Çalıştır

<!--en:2959c439-->
**Çekirdeği yeniden başlat ve tüm hücreleri çalıştır** komutu, çekirdeğin birikmiş durumunu atar ve belgeyi temiz bir başlangıçtan okuma sırasıyla yeniden oynatır. Bir not defteri paylaşılmadan önce gizli çekirdek durumunu ve sıra bağımlılıklarını yakalar. Bir not defterini kaydetmeden, paylaşmadan veya depoya işlemeden önce bu komutu çalıştırın. Kitabın derleme sistemi de aynı testi uygular: her not defterini temiz bir çekirdekte yukarıdan aşağıya çalıştırır ve web sitesindeki çıktılar bu çalıştırmalardan gelir.

<!--en:7f44237f-->
## Kitabı Yerel Olarak Çalıştırma

<!--en:70591487-->
### Kurulum

<!--en:73dc16fc-->
Sayısal sonuçlar ve hatta API'ler paket sürümleri arasında değişebildiği için kitap ortamlarını sabitler. :numref:`chap_installation` içinde açıklanan her çerçeveye ait not defteri arşivi; not defterlerini, `d2l` paketini ve hem CPU hem de GPU ortamı için `uv` kilit dosyalarını içerir. Arşivin açıldığı dizinde ortamı bir kez oluşturun ve içinde JupyterLab'i başlatın:

<!--en:20a82c89-->
NVIDIA GPU'lu bir Linux sisteminde bunun yerine `pylock.gpu.toml` dosyasını eşitleyin. `--no-sync` seçeneği, kilit dosyasının seçtiği ortamı uv aracının değiştirmesini önler. [GitHub deposunun](https://github.com/smolix/d2l-neu) bir klonu ise ortamlarını bunun yerine `make` ile kurar (:numref:`sec_developers_guide` içinde kuracağımız gibi).

<!--en:6ffb4182-->
Bir not defterinin içinde seçilen *çekirdek*, paketlerin kurulduğu ortama ait olmalıdır. Bir Jupyter sunucusu pek çok çekirdeği görebilir; sunucunun kendi Python süreci not defterinizi hangi çekirdeğin yürüteceğini belirlemez.

<!--en:ff792284-->
### Hızlı Doğrulama Kontrolü

<!--en:1f8f1679-->
Kodu değiştirmeden önce kısa bir kimlik kontrolü kaydedin:

<!--en:57f1fb0a-->
Bu hücre sık yapılan iki kurulum hatasını tek seferde yakalar: yanlış ortamdan gelen bir çekirdek (`sys.executable` beklenmedik bir konumu gösterir) ve göreli veri yollarının artık çözümlenemediği bir dizinden açılmış bir not defteri. Hücre, kaydedilen çıktının hiçbir kişisel dosya yolunu ifşa etmemesi için ev dizinini `~` olarak kısaltır ve çalışma dizininin yalnızca son bileşenini yazdırır.

<!--en:ef26507e-->
## Düzenleyicide Çalışma

<!--en:53f4fc5a-->
### JupyterLab

<!--en:479463d2-->
[JupyterLab](https://jupyterlab.readthedocs.io/); dosya gezginini, not defteri düzenleyicisini, uçbirimleri, metin düzenleyicisini, hata ayıklayıcı desteğini ve çalışan çekirdekler görünümünü bir araya getirir. Arayüz gelişse de temel kullanım adımları değişmez:

<!--en:178326f0-->
* Bir hücreyi `Shift+Enter` ile çalıştırın; `uv`, Git ve dosya inceleme işlemleri için uçbirim sekmesini kullanın.

<!--en:f0cc71a4-->
* Çekirdeği ortam adına göre seçin, ardından `sys.executable` değerini doğrulayın.

<!--en:231e866f-->
* Yeniden başlatmadan önce uzun bir hesaplamayı kesintiye uğratın. Yeniden başlatma Python durumunu ve normal koşullarda o sürecin tuttuğu hızlandırıcı belleğini serbest bırakır.

<!--en:e9399101-->
* Başkaları için bir sonucu kaydetmeden önce **Restart Kernel and Run All Cells** komutunu kullanın.

<!--en:fe509628-->
* **Running** panelini inceleyin ve artık kullanmadığınız çekirdekleri durdurun: bir tarayıcı sekmesini kapatmak onun çekirdeğini durdurmaz ve sahipsiz kalan bir çekirdek gigabaytlarca GPU belleğini tutmaya devam edebilir.

<!--en:6be69e8a-->
### VS Code

<!--en:b58c4d03-->
[Visual Studio Code](https://code.visualstudio.com/docs/datascience/jupyter-notebooks); çekirdek seçimi, değişken inceleyicisi, hücre düzeyinde hata ayıklama ve not defterine duyarlı fark görünümleriyle `.ipynb` dosyalarını düzenler ve çalıştırır. Arşivden çıkarılan dizini klasör olarak açın, yukarıda oluşturulan ortamın yorumlayıcısını seçin ve not defteri çekirdeği olarak da aynı yorumlayıcıyı belirleyin.

<!--en:e23b263d-->
Bir not defteri büyüyüp projeye dönüştüğünde VS Code tanımlara gidebilir, testleri çalıştırabilir, kodu biçimlendirebilir ve Git farklarını inceleyebilir. Test edilebilir mantığı `.py` modüllerinde tutun ve not defterini açıklama ile deney kayıtları için kullanın. Bu depo ayrıca :numref:`sec_developers_guide` içinde açıklanan kitap yazım iş akışı için (çerçeve görünümlerini değiştirme, slaytları önizleme ve düzenlemeleri kaynağa geri eşitleme) bir VS Code eklentisi içerir.

<!--en:e6bcea0e-->
### Hata Ayıklama ve Süre Ölçümü

<!--en:1b50ae66-->
Bir istisna hücreyi sonlandırır ama çekirdeği sonlandırmaz; çekirdek hata iziyle birlikte tüm değişkenleri korur. Bu sayede bir sonraki hücrede `%debug` çalıştırmak, istisnanın fırlatıldığı çerçevede doğrudan bir hata ayıklayıcı açar. Çekirdek desteklediğinde not defteri hata ayıklayıcısını kullanın ya da başarısız olan küçük çağrıyı bir modüle taşıyıp uçbirimde ayıklayın. Yalnızca "başarısız oldu" yazdıran geniş kapsamlı `try/except` bloklarından kaçının; bunlar tanılama için gereken istisna türünü ve konumu yok eder. Hızlı ölçümler için IPython sihirli komutları yerleşik olarak gelir:

<!--en:39fd9c98-->
Hızlandırıcıların süresini ölçerken tek bir uyarı önemlidir: GPU işlemleri eşzamansızdır; bu nedenle ana bilgisayar tarafındaki bir zamanlayıcı işin tamamlanmasını değil, yalnızca kuyruğa gönderilmesini ölçebilir. Açıkça eşzamanlama yapın (veya çerçevenin kendi kıyaslama yardımcılarını kullanın), önce derlenmiş çekirdekleri ısıtın ve ölçülen sayının yanına şekilleri, hassasiyeti, cihazı ve kütüphane sürümlerini kaydedin.

<!--en:ae85488c-->
## Uzak Makineler

<!--en:6d505928-->
Düzenleyiciniz, not defteri sunucusu, çekirdek ve hızlandırıcı aynı makinede bulunmak zorunda değildir. Yaygın bir kurulumda siz dizüstü bilgisayardan düzenleme yaparken JupyterLab doğrudan GPU'nun yanında çalışır.

<!--en:2e3a3795-->
![Yerel bir düzenleyici uzak Jupyter sunucusuna ve çekirdeğe bir SSH tüneli üzerinden ulaşır; hızlandırıcı ise uzak çekirdeğe bağlı kalır.](../img/tools-remote-layers.svg)

<!--en:1502e546-->
Uzak sunucuyu geri döngü arayüzüne bağlayın ve SSH üzerinden yönlendirin:

<!--en:522d12fb-->
Ardından belirteç içeren `http://127.0.0.1:8888/...` adresini yerel olarak açın. Kimlik doğrulaması olmayan bir Jupyter sunucusunu asla tüm ağ arayüzlerine bağlamayın: porta ulaşabilen herkes sizin yetkilerinizle kod çalıştırabilir. SSH tüneli şifreleme ve erişim denetimi sağlar; Jupyter'in kendi belirteci ise yararlı bir ikinci güvenlik sınırı olarak kalır.

<!--en:3b6fb16e-->
VS Code Remote SSH özelliği, düzenleyici arayüzü yerel makinede çalışırken uçbirimler, eklentiler, dosyalar ve çekirdeklerin tamamı uzak makinede yaşayacak şekilde küçük bir sunucu bileşeni kurar. Yerel çekirdek uzak GPU'yu kullanamayacağı için Python ortamını seçmeden önce durum çubuğunda **SSH** yazdığını doğrulayın. Her iki kurulumda da uzak hesaplama kaynağına tek kullanımlık davranın: makine yeniden başlatılmadan, geri alınmadan veya silinmeden önce kodu sürüm kontrolüne işleyin ve kontrol noktalarını kalıcı depolamaya kopyalayın (:numref:`sec_cloud_instances`).

<!--en:a6cf8eac-->
Bir not defterini paylaşmadan veya depoya işlemeden önce son bir yeniden üretilebilirlik ve gizlilik kontrolü yapın: çekirdeği yeniden başlatıp tümünü çalıştırın; kurulumun kişisel dosya yollarına veya kayıtsız indirmelere dayanmadığını kontrol edin; çıktılardan gizli anahtarları ve özel verileri temizleyin; bir şey öğreten veya doğrulayan çıktıları tutup gürültülü ilerleme günlüklerini silin; son olarak herhangi bir ölçümü yorumlamak için gereken ortam ve donanımı not edin.

<!--en:30ac03ff-->
## Özet

<!--en:9e9aa887-->
Not defterleri maliyetli durumu deneyler boyunca bellekte tutarken düz metni, kodu ve sonuçları iç içe geçirir; bu sayede edilgen okuma yerine etkin düzenlemeyi ödüllendirir. Kaydedilen belge ile canlı çekirdek durumu farklı sıralarda kaydettiğinden, çekirdeği yeniden başlatıp tüm hücreleri en baştan çalıştırmak ikisinin birbiriyle uyuştuğunu doğrulayan temel denetimdir. Yerel çalıştırmaları yeniden üretilebilir tutmak için JupyterLab'i kitabın `uv` kilit dosyalarından eşitlenen ortamın içinde başlatın ve etkin çekirdeği `sys.executable` ile doğrulayın. JupyterLab not defterlerini, uçbirimleri ve çekirdek yönetimini tek bir tarayıcı çalışma alanında birleştirirken, proje büyüdükçe VS Code modül gezintisi, test çalıştırma, fark inceleme ve uzak geliştirme yetenekleri ekler. Uzak bir hızlandırıcı üzerinde çalışırken kimlik doğrulamasız bir not defteri sunucusunu ağa açmak yerine SSH tüneli veya VS Code Remote SSH üzerinden bağlanın.

<!--en:2294243a-->
## Alıştırmalar

<!--en:de57ff12-->
1. [code] **Sırasız çalıştırma.** Yeni bir not defterinde :numref:`fig_tools_kernel_state` içindeki hatayı yeniden üretin: `data` tanımlayan bir hücreyi çalıştırın, üstüne `data` kullanan bir hücre ekleyin ve yeni hücreyi çalıştırın. Ardından yeniden başlat ve tümünü çalıştır işlemi `NameError` ile durur.
    1. Sırasız çalıştırıldığında hata fırlatmak yerine bir değeri değiştiren bir hücre çifti kurun; örneğin eğitim hücresini yeniden çalıştırmadan önce daha aşağıdaki bir hücrenin yeniden atadığı bir öğrenme oranı. Yeniden başlat ve tümünü çalıştır işlemi bu not defteri için ne raporlar? İki hatadan hangisi daha tehlikelidir ve neden?
    1. Kaydedilmiş bir not defteri, belge sırasındaki $n$ kod hücresinde $1, 2, \ldots, n$ çalıştırma sayaçlarını gösteriyor. Bu durum çıktıların nasıl üretildiği hakkında neyi garanti eder? :citet:`Pimentel.Murta.Braganholo.ea.2019` üç tür gizli durum ayırt eder: yeniden çalıştırılmış hücre, çalıştırıldıktan sonra düzenlenmiş hücre ve silinmiş hücre. Böyle bir not defteri bunlardan hangilerini hâlâ barındırabilir? Çekirdek yeniden başlatmanın sayacı $1$ değerine sıfırladığını hesaba katın.
    1. Başka bir not defteri üç kod hücresinde $3, 8, 9$ sayaçlarını gösteriyor. Aradaki boşluklar belgenin artık göstermediği çalıştırmalar hakkında ne söyler? Çıktıların gizli duruma bağımlı olduğunu kanıtlar mı?
   :exlabel:`ex_interactive-development-out-of-order`

<!--en:14459144-->
1. **Temiz çalıştırmanın sınırları.** Yeniden başlat ve tümünü çalıştır komutu belgeyi temiz bir çekirdekte ama yine aynı makinede yeniden oynatır. Yazarlarının makinesinde bu testi geçen beş not defterini ele alın:
   (i) bir hücre dosya varsa `features.npy` yükler, yoksa hesaplar; hesaplama dalında bir hata vardır ve `features.npy` depoda yer almaz;
   (ii) bir paket daha sonra silinmiş bir hücreden kurulmuştur;
   (iii) bir hücre `/home/alice/data/train.csv` dosyasını okur;
   (iv) bir hücre JupyterLab'i başlatan kabukta tanımlanmış bir ortam değişkenini okur;
   (v) bir paragraf, tohumlanmamış rastgele sayı üreteci kullanan bir hücrenin hesapladığı doğruluk değerini alıntılar.
    1. Her not defteri için onu indiren bir okurun ne yaşayacağını açıklayın.
    1. Not defterinin bunun yerine temiz bir makinede, kilit dosyasından kurulan yeni bir ortamda ve deponun yeni bir klonundan yukarıdan aşağıya çalıştırıldığını varsayın. Bu işlem beş hatadan hangilerini yakalar? Geriye kalan hataları yakalayacak birer denetim önerin.

<!--en:c9659f6a-->
1. [code] **Tanımdan önce kullanım algılayıcısı.** ● Yeniden başlat ve tümünü çalıştır işlemi sırasız bir bağımlılığı yalnızca not defterini çalıştırarak bulur. Statik bir denetim ise belgeyi çalıştırmadan okur.
    1. Bir `.ipynb` dosyasını okuyan ve bir kod hücresinin okuduğu, daha önceki hiçbir hücrenin ve hiçbir yerleşik tanımın bağlamadığı, ancak daha sonraki bir hücrenin bağladığı her adı raporlayan bir fonksiyon yazın. Bir hücreyi `ast` ile ayrıştırmadan önce `%timeit` gibi sihirli komutları `IPython.core.inputtransformer2.TransformerManager` ile Python koduna dönüştürün. Fonksiyonu :exref:`ex_interactive-development-out-of-order` alıştırmasındaki not defteri üzerinde sınayın.
    1. Bir fonksiyonun gövdesi tanımlandığında değil, çağrıldığında çalışır. Algılayıcınızın bu nedenle yanlış alarm verdiği bir not defteri ve gerçek bir hatayı kaçırdığı bir başka not defteri kurun. Yanlış alarmı düzeltin.
    1. İki uyarı ekleyin: daha önceki bir hücre okuduktan sonra bir hücrenin yeniden bağladığı ad ve aynı adı hem okuyup hem yeniden bağlayan hücre (`pixels = pixels / 255` gibi). Bu uyarıların her biri :exref:`ex_interactive-development-out-of-order`a alıştırmasındaki ve tekrarlı yerinde hücre çalıştırmasındaki hangi hatayı hedefler? Herhangi bir uyarı zararsız bir durumu zararlı olandan ayırt edebilir mi?
   :exlabel:`ex_interactive-development-use-before-define`

<!--en:ca20f1a9-->
1. [code] **İşçi süreçler.** ● Python'un `multiprocessing` modülü işçileri üç yöntemden biriyle başlatır: `fork` üst süreci kopyalar, `spawn` her işçiyi temiz bir yorumlayıcıda başlatır ve `forkserver` her işçiyi kendisi temiz başlatılmış bir sunucu sürecinden çatallar. Her üç yöntemde de havuz, çağrılacak fonksiyon da dahil her görevi işçilerine `pickle` ile gönderir. İşçi süreçli veri yükleyiciler de aynı mekanizmaya dayanır.
    1. Bir not defteri hücresinde `i * i` döndüren `square(i)` fonksiyonunu tanımlayın. Başka bir hücrede sisteminizin sunduğu her başlatma yöntemi için `with multiprocessing.get_context(method).Pool(2) as p:` içinde `p.map(square, range(4))` çalıştırın. Bir hücre yanıt vermezse çekirdeği kesin. Her yöntemde ne olur ve hata iletileri nerede görünür?
    1. Bu davranışı `pickle` modülünün bir fonksiyon için ne sakladığından ve bir not defterinin fonksiyonlarını hangi modülde tanımladığından yola çıkarak açıklayın.
    1. Kitabın ortamlarının kullandığı Python 3.12, işçileri Linux üzerinde `fork`, macOS ve Windows üzerinde ise `spawn` ile başlatır. Python 3.14, Linux üzerindeki varsayılanı `forkserver` olarak değiştirdi. Havuzun her başlatma yönteminde çalışması için not defterini yeniden yapılandırın.

<!--en:44bf17bf-->
1. [code] **Eşzamansız hızlandırıcı süre ölçümü.** ● Bir GPU üzerinde iki adet $8192 \times 8192$ matrisin 16 bit biçimindeki çarpımını ele alın: GPU destekliyorsa bf16, ücretsiz Colab ve Kaggle katmanlarındaki bf16 birimi bulunmayan T4 ve P100 kartlarında ise (:numref:`sec_hosted_notebooks` içinde kuracağımız üzere) fp16 kullanın. Kendi makinenizde GPU yoksa bu ücretsiz GPU'lardan birini kullanın.
    1. GPU veri sayfanızın bu biçim için listelediği yoğun iş hacminde veya RTX 4090 için :numref:`tab_gpu_specs` içindeki değerinde bu çarpımın ihtiyaç duyduğu süreyi hesaplayın.
    1. Tek bir çağrıyı `time.perf_counter()` ile bir kez zamanlayıcı durmadan önce cihaz eşzamanlaması yaparak, bir kez de yapmadan ölçün. Her iki ölçümde de zamanlayıcı başlamadan önce eşzamanlama yapın ve ilk çağrıyı dışarıda bırakın. Hangi ölçüm (a) şıkkıyla tutarlıdır? Diğer ölçüm hangi iş hacmini ima ederdi?
    1. İlk çağrının süresini tek başına ölçün ve sonraki çağrılardan neden farklı çıktığını açıklayın.
    1. Eşzamanlanmamış çarpımı arka arkaya pek çok kez çalıştıran `%timeit` ile ölçün. Sonuç (b) şıkkındaki iki ölçüme göre nereye düşer ve neden?

<!--en:6dcd5249-->
1. **Paylaşımlı bir GPU sunucusu.** ● Tek bir uzak sunucunun birkaç kullanıcısı, her biri `uv run --no-sync jupyter lab --no-browser --ip 127.0.0.1 --port 8888` komutuyla JupyterLab başlatıyor ve dizüstü bilgisayarlarından `ssh -N -L 8888:127.0.0.1:8888 myserver` ile bağlanıyor.
    1. O makinenin `127.0.0.1` adresini dinleyen bir sunucuya kimler bağlanabilir? Çekirdeğinizi onlardan ne korur? Çalışan sunucunuzun belirtecini diskte nereye kaydettiğini ve bu dosyayı hangi kullanıcıların okuyabildiğini bulun.
    1. İkinci bir kullanıcı aynı komutu çalıştırdığında 8888 portunu sizin sunucunuz tutuyor. Jupyter varsayılan olarak yakındaki 50 porta kadar deneme yapar. İkinci kullanıcının tüneli nereye çıkar ve kullanıcı tarayıcıda ne görür? İkinci kullanıcı kendi sunucusunun hangi portu dinlediğini nasıl bulur?
    1. Siz tüneli açtığınız sırada dizüstü bilgisayarınızda kullandığınız yerel bir JupyterLab zaten 8888 portunu dinliyor. Varsayılan olarak `ssh` yerel portu bağlayamadığında yalnızca uyarı verir ve çalışmayı sürdürür. Tarayıcıda `http://127.0.0.1:8888` adresi nereye ulaşır? `#interactive-development-identity` hücresi ev dizini için hem dizüstü bilgisayarda hem de sunucuda `~` yazdırır. İki makineyi hangi denetim birbirinden ayırır?
    1. (b) ve (c) şıklarındaki her çakışmayı fark edeceğiniz bir hataya dönüştüren bir bağlantı yordamı yazın.

<!--en:3fbc7f91-->
[Tartışmalar](https://d2l.discourse.group/t/36841)

<!--en:d624b916-->
Not defterleri: yerel etkileşimli geliştirme, çekirdek durumu ve uzak GPU'lar<br>**belge ve çekirdek · sırasız çalıştırma durumu · yeniden başlat ve tümünü çalıştır · uv kilit dosyaları · hata ayıklama ve süre ölçümü · SSH tünelleme**

<!--en:9c6928f9-->
::: {.slide title="Etkileşimli Not Defterleri Neden Yeni Bir Hata Kipi Yaratır?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:4793d92f-->
- **Etkileşimli durum neden güçlüdür?** Çok gigabaytlık bir veri kümesini RAM veya VRAM içinde yerleşik tutarken model katmanları ve grafikler üzerinde hücre hücre yineleme yapmayı sağlar.

<!--en:410a8926-->
- **Kalıcı durum neden tehlikelidir?** Değişken bağlamaları onları oluşturan hücrelerden daha uzun yaşar; bir hücreyi düzenlemek veya silmek onun bellekteki yan etkilerini silmez.

<!--en:87a3e4df-->
- **Temel disiplin:** Hücre hücre etkileşimli keşif yapın, ancak her zaman tüm belgeyi temiz bir çekirdekte okuma sırasıyla yeniden oynatarak doğrulayın.

<!--en:3382e274-->
::: {.slide title="Belge ve Çekirdek: İki Farklı Sıralama"}

<!--en:6c9ecd4b-->
[Yürütme Modeli]{.kicker}

<!--en:8fc8b16e-->
Bir not defteri, düzenleme oturumu sırasında durumları birbirinden ayrışabilen iki ayrı bileşenden oluşur:

<!--en:498e7af9-->
- **Belge (`.ipynb` / `.md`):** Düz metni, kod hücrelerini ve kaydedilmiş çıktıları **yukarıdan aşağıya** sıralı tutar; okuduğunuz, paylaştığınız ve Git'e işlediğiniz yapı budur.

<!--en:5ad32b09-->
- **Çekirdek (canlı süreç):** İçe aktarılan modülleri, tensörleri, PRNG durumlarını, açık dosyaları ve GPU tahsislerini **çalıştırma geçmişine** (`In [1]`, `In [2]`, $\dots$) göre tutar.

<!--en:0e3a5fcb-->
- **Klasik sırasız çalıştırma hatası:** Önce veri yükleyiciyi çalıştırıp daha sonra onun *üstüne* bir model hücresi eklemek canlı çekirdekte (`data` zaten var olduğu için) çalışır; ancak temiz bir yukarıdan aşağıya çalıştırmada `NameError` ile çöker.

<!--en:acf17bb4-->
::: {.slide title="Belge Sıralı Durum ve Çalıştırma Sayaçları"}

<!--en:bc9989fc-->
[Durum Bağımlılıkları]{.kicker}

<!--en:9cdea087-->
Hücreler arası durum, bağımlılıklar okuma sırasıyla yalnızca aşağı doğru aktığında zararsızdır:

<!--en:92442e92-->
- **Aşağı yönlü veri akışı:** İlk hücre bir NumPy üretecine tohum verir ve `samples` değişkenini bağlar; ikinci hücre `float(samples.mean())` değerini hesaplar.

<!--en:0bf927a5-->
- **Çalıştırma sayaçları (`In [k]`):** Çekirdek açılışından itibaren sıra numarasını kaydeder; bağımlılık çizgesi değil tarihsel izlerdir.

<!--en:f0d46a29-->
- **Savunmacı hücre yapısı:** Hücreleri odaklı tutun, saf fonksiyon tanımlarını durumlu deney çağrılarından ayırın ve hücreler arasında genel değişkenleri değiştirmek yerine tensörleri açıkça geçirin.

<!--en:b49fb1bb-->
::: {.slide title="Gizli Çekirdek Durumunun Üç Kategorisi"}

<!--en:290c9dfa-->
[Yeniden Üretilebilirlik Tehlikeleri]{.kicker}

<!--en:64d4e4e9-->
- **1. Sırasız / yeniden çalıştırılan hücreler:** Alttaki bir hücreyi (`lr = 1e-4`) çalıştırıp üstteki eğitim hücresini yeniden çalıştırmak, temiz bir yukarıdan aşağıya oynatmada (`lr = 1e-2`) sessiz sayısal kaymaya yol açar.

<!--en:c61bff30-->
- **2. Yerinde kendi kendini değiştirme:** `pixels = pixels / 255` satırını etkileşimli olarak iki kez çalıştırmak veriyi temiz çalıştırmadaki $1/255$ yerine $1/255^2$ ile ölçekler.

<!--en:935ce5c2-->
- **3. Silinen veya çalıştırıldıktan sonra düzenlenen hücreler:** RAM içinde bayat değişkenler (yeniden oynatmada `NameError`) ya da kaydedilmiş çıktısıyla artık eşleşmeyen görünür kod bırakır.

<!--en:7845cd24-->
::: {.slide title="Altın Kural: Çekirdeği Yeniden Başlat ve Tüm Hücreleri Çalıştır"}

<!--en:7433f6af-->
[Doğrulama]{.kicker}

<!--en:7283e7dc-->
- **Yeniden başlat ve tümünü çalıştır neyi yakalar?** Python sürecini sonlandırır, tüm RAM/VRAM alanını boşaltır; tanımdan önce kullanım kaynaklı `NameError` hatalarını, çift yerinde değiştirmeleri ve çalıştırılmamış bayat düzenlemeleri yakalar.

<!--en:6abf2858-->
- **Yerel temiz çalıştırmadan hâlâ neler kaçar?** Depoya işlenmemiş yerel önbellek dosyaları (`features.npy`), koda gömülü kişisel yollar (`/home/alice/...`) ve tohumlanmamış rastgele sayı üreteçleri.

<!--en:a73dbafb-->
::: {.slide title="uv Kilit Dosyalarıyla Belirlenimci Yerel Ortamlar"}

<!--en:0ddb7167-->
[Yerel Kurulum]{.kicker}

<!--en:49d4388a-->
- **Tam kilit eşitlemesi (`uv pip sync pylock.*.toml`):** Sabitlenmiş bağımlılıkları kurar ve içe aktarmaları gölgeleyebilecek fazladan paketleri kaldırır.

<!--en:7e479eef-->
- **Kilitli başlatma (`uv run --no-sync jupyter lab`):** Kilitli `.venv` ortamını yeniden çözümlemeden veya değiştirmeden JupyterLab'i başlatır.

<!--en:4c286fc6-->
- **Sunucu ve çekirdek ayrımı:** Not defterinin seçili çekirdeğinin gerçekten `.venv/bin/python` yorumlayıcısını gösterdiğini her zaman doğrulayın.

<!--en:03c5bcd3-->
::: {.slide title="Çekirdek Kimliği ve Çalışma Dizini Doğrulama Kontrolü"}

<!--en:90254c1f-->
[Ortam Denetimi]{.kicker}

<!--en:ae298ce4-->
Deneyleri çalıştırmadan veya içe aktarma hatalarını ayıklamadan önce not defterinin en üstünde kısa bir kimlik kontrolü yürütün:

<!--en:f54e5487-->
- **`sys.executable` doğrulaması:** Etkin not defteri çekirdeğinin genel sistem Python kurulumuna değil, kilitli sanal ortamınızın içindeki Python yorumlayıcısına işaret ettiğini doğrular.

<!--en:c73ad559-->
- **`os.getcwd()` doğrulaması:** Göreli veri kümesi yollarının (`../data`) düzgün çözümlenmesi için çalışma dizinini doğrular.

<!--en:582a306c-->
- **Gizlilik korumalı çıktı:** Ev dizinini `~` ile değiştirmek ve `os.path.basename` yazdırmak, kayıtlı not defteri çıktılarına kişisel kullanıcı adlarının sızmasını önler.

<!--en:288f3c82-->
::: {.slide title="JupyterLab İçinde Etkili Çalışma"}

<!--en:a11c5c4e-->
[Düzenleyici İş Akışı]{.kicker}

<!--en:33c1521c-->
- **Kesme (`I, I`) ve yeniden başlatma (`0, 0`):** Kesme takılı kalan döngüyü durdururken inceleme için yığın izini korur; yeniden başlatma ise Python durumunu sıfırlar ve GPU VRAM belleğini boşaltır.

<!--en:2dbe9d9a-->
- **Sahipsiz GPU çekirdeklerine dikkat edin:** Bir tarayıcı sekmesini kapatmak **çekirdek sürecini sonlandırmaz**; unutulmuş tek bir not defteri sekmesi 10–20 GB VRAM alanını süresiz tutabilir.

<!--en:f1559be7-->
- **Çalışanlar paneli denetimi:** Boşta duran çekirdekleri **Running Terminals and Kernels** kenar çubuğundan açıkça kapatın.

<!--en:004f82f3-->
::: {.slide title="VS Code İçinde Not Defterlerinden Modüllere Ölçeklenme"}

<!--en:4015b11a-->
[Proje Mimarisi]{.kicker}

<!--en:9b035928-->
- **Yeniden kullanılabilir mantığı anlatıdan ayırın:** Sınanmış veri yükleyicileri, model sınıflarını ve kayıpları `.py` modüllerine taşırken not defterini anlatı, grafikler ve karşılaştırma deneyleri için tutun.

<!--en:475c1f1e-->
- **`.py` modülleri `DataLoader(num_workers > 0)` sorununu neden çözer?** `spawn` (macOS/Windows) ve `forkserver` (Python 3.14+ Linux) altındaki işçi süreçler fonksiyonları modül yoluyla içe aktarır ve not defteri içi `__main__` tanımlarında hata verir.

<!--en:839ec956-->
::: {.slide title="%debug ile Çökme Sonrası Hata Ayıklama" only="pytorch"}

<!--en:b529ef09-->
[Hataları Tanılama]{.kicker}

<!--en:0dac5553-->
- **Anında çökme sonrası inceleme:** Bir hücre istisna fırlattığında bir sonraki hücrede `%debug` çalıştırmak, tüm yerel tensörler hâlâ bellekteyken doğrudan hata veren yığın çerçevesi içinde `ipdb` açar.

<!--en:72f920ad-->
- **Görsel kesme noktaları:** Tensör şekillerini ve `NaN` değerlerini adım adım izlemek için doğrudan JupyterLab veya VS Code hücrelerinin içine satır kesme noktaları koyun.

<!--en:e839f228-->
- **Geniş `try / except` bloklarından kaçının:** Hatayı yakalayıp `"failed"` yazdırmak `%debug` komutunun ihtiyaç duyduğu yığın çerçevesini yok eder.

<!--en:78003298-->
::: {.slide title="%debug ile Çökme Sonrası Hata Ayıklama" only="jax"}

<!--en:b529ef09-2-->
[Hataları Tanılama]{.kicker}

<!--en:0dac5553-2-->
- **Anında çökme sonrası inceleme:** Bir hücre istisna fırlattığında bir sonraki hücrede `%debug` çalıştırmak, tüm yerel tensörler hâlâ bellekteyken doğrudan hata veren yığın çerçevesi içinde `ipdb` açar.

<!--en:72f920ad-2-->
- **Görsel kesme noktaları:** Tensör şekillerini ve `NaN` değerlerini adım adım izlemek için doğrudan JupyterLab veya VS Code hücrelerinin içine satır kesme noktaları koyun.

<!--en:e839f228-2-->
- **Geniş `try / except` bloklarından kaçının:** Hatayı yakalayıp `"failed"` yazdırmak `%debug` komutunun ihtiyaç duyduğu yığın çerçevesini yok eder.

<!--en:641a220c-->
::: {.slide title="%debug ile Çökme Sonrası Hata Ayıklama" only="tensorflow"}

<!--en:b529ef09-3-->
[Hataları Tanılama]{.kicker}

<!--en:0dac5553-3-->
- **Anında çökme sonrası inceleme:** Bir hücre istisna fırlattığında bir sonraki hücrede `%debug` çalıştırmak, tüm yerel tensörler hâlâ bellekteyken doğrudan hata veren yığın çerçevesi içinde `ipdb` açar.

<!--en:72f920ad-3-->
- **Görsel kesme noktaları:** Tensör şekillerini ve `NaN` değerlerini adım adım izlemek için doğrudan JupyterLab veya VS Code hücrelerinin içine satır kesme noktaları koyun.

<!--en:e839f228-3-->
- **Geniş `try / except` bloklarından kaçının:** Hatayı yakalayıp `"failed"` yazdırmak `%debug` komutunun ihtiyaç duyduğu yığın çerçevesini yok eder.

<!--en:e613a654-->
::: {.slide title="%debug ile Çökme Sonrası Hata Ayıklama" only="mxnet"}

<!--en:b529ef09-4-->
[Hataları Tanılama]{.kicker}

<!--en:0dac5553-4-->
- **Anında çökme sonrası inceleme:** Bir hücre istisna fırlattığında bir sonraki hücrede `%debug` çalıştırmak, tüm yerel tensörler hâlâ bellekteyken doğrudan hata veren yığın çerçevesi içinde `ipdb` açar.

<!--en:72f920ad-4-->
- **Görsel kesme noktaları:** Tensör şekillerini ve `NaN` değerlerini adım adım izlemek için doğrudan JupyterLab veya VS Code hücrelerinin içine satır kesme noktaları koyun.

<!--en:e839f228-4-->
- **Geniş `try / except` bloklarından kaçının:** Hatayı yakalayıp `"failed"` yazdırmak `%debug` komutunun ihtiyaç duyduğu yığın çerçevesini yok eder.

<!--en:5223c18c-->
::: {.slide title="%timeit ile Mikro Ölçüm ve Eşzamansız GPU Tuzakları"}

<!--en:dd8ecd62-->
[Performans Ölçümü]{.kicker}

<!--en:c465e032-->
IPython'un `%timeit` sihirli komutu, hızlı ana bilgisayar işlemlerini güvenilir biçimde ölçmek için ısınma turlarını ve çoklu döngüleri otomatik çalıştırır:

<!--en:f555b751-->
- **Ana bilgisayar ve hızlandırıcı süre ölçümü:** CPU dizilerinde (`values @ values`), `%timeit` gerçek aritmetik tamamlanma süresini ölçer.

<!--en:f821971a-->
- **Eşzamansız GPU gönderim tuzağı:** CUDA ve XLA çekirdek başlatmaları, işi cihaz akışına kuyruğa koyduktan *hemen sonra* denetimi Python'a geri döndürür.

<!--en:37669fd2-->
- **GPU süre ölçümü için üç kural:**
  1. JIT/CUDA derlemesini dışarıda bırakmak için önce ısınma turu çalıştırın.
  2. Zamanlayıcıyı durdurmadan önce açıkça eşzamanlama yapın (`torch.cuda.synchronize()` veya `.block_until_ready()`).
  3. Her kıyaslamanın yanına tensör şekillerini, veri tipini, cihaz adını ve kütüphane sürümlerini kaydedin.

<!--en:db61259f-->
::: {.slide title="Süreç Katmanları Arasında Uzak GPU Geliştirme"}

<!--en:5672dacf-->
[Uzak Mimari]{.kicker}

<!--en:083c8937-->
Tarayıcınız veya düzenleyici arayüzünüz, Jupyter sunucusu, Python çekirdeği ve GPU aynı fiziksel makinede bulunmak zorunda değildir:

<!--en:e57bc481-->
- **Ayrıştırılmış mimari:** Hafif bir dizüstü bilgisayar tarayıcı arayüzünü veya VS Code istemcisini çalıştırırken, not defteri sunucusu ve çekirdek doğrudan GPU'ya bağlı uzak bir iş istasyonunda veya bulut sanal makinesinde çalışır.

<!--en:b2f65c4c-->
- **Kod gerçekte nerede çalışır?** Tensörler ve GPU belleği **uzak çekirdek sürecine** aittir. VS Code Remote SSH içinde Python yorumlayıcısını seçmeden önce durum çubuğunda **SSH** yazdığını mutlaka doğrulayın; yerel dizüstü çekirdeği uzak GPU'yu göremez.

<!--en:ae36ea61-->
::: {.slide title="SSH Port Yönlendirme ile Güvenli Uzak Erişim"}

<!--en:8effa457-->
[Ağ ve Çok Kullanıcılı Güvenlik]{.kicker}

<!--en:c90594e2-->
- **Asla `--ip 0.0.0.0` bağlamayın:** Açık bir Jupyter portuna ulaşan herkes sizin adınıza keyfi kabuk komutları çalıştırabilir; her zaman `--ip 127.0.0.1` bağlayın ve SSH üzerinden tünelleme yapın (`ssh -N -L`).

<!--en:019657af-->
- **Uzak ve yerel port çakışmaları:** Paylaşımlı sunucularda `8888` portu halihazırda bir iş arkadaşınıza (belirteç uyuşmazlığı) veya kendi dizüstü bilgisayarınızdaki yerel sunucuya ait olabilir; farklı bir port ve `-o ExitOnForwardFailure=yes` kullanın.

<!--en:4cec6655-->
::: {.slide title="Kavram Kontrolü: Çekirdek Durumu ve Uzak Süre Ölçümü"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:21e8ffa4-->
Şu üç tanılayıcı soruyu yanıtlayın:

<!--en:93c420ab-->
1. Kaydedilmiş 3 hücreli bir not defteri `In [3]`, `In [8]`, `In [9]` çalıştırma sayaçlarını gösteriyor. Bu durum çıktıların yeniden üretilemez olduğunu kanıtlar mı; peki `In [1]`, `In [2]`, `In [3]` sayaçları yeniden üretilebilirliği garanti eder mi?

<!--en:6b470755-->
2. Bir RTX 4090 üzerinde $8192 \times 8192$ boyutlu BF16 matris çarpımını cihaz eşzamanlaması olmadan `time.perf_counter()` ile ölçüyor ve $25\,\mu\text{s}$ gözlemliyorsunuz. Bu neden fiziksel olarak olanaksızdır?

<!--en:16e703aa-->
3. Tamamlanmış bir not defterini Git'e işlemeden önce paylaşım öncesi kontrol listenizde hangi beş denetim yer almalıdır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:01374477-->
1. Boşluklar (`3, 8, 9`) hücrelerin yeniden çalıştırıldığını veya silindiğini gösterir; bu olası gizli duruma karşı *uyarır* ama çıktıların yanlış olduğunu kanıtlamaz. Tersine, bir hücre çalıştırıldıktan *sonra* düzenlendiyse `1, 2, 3` sayaçları bile **yeniden üretilebilirliği garanti etmez**. Uyumu yalnızca temiz bir **Yeniden Başlat ve Tümünü Çalıştır** doğrular.

<!--en:1941631b-->
2. $8192^3$ boyutlu bir matris çarpımı $2 \times 8192^3 \approx 1.1 \times 10^{12}\text{ FLOPs}$ gerektirir. $25\,\mu\text{s}$ sürede bitmesi $44{,}000\text{ TFLOP/s}$ anlamına gelir (4090 kartının $165\text{ TFLOP/s}$ olan bf16 tepe değerinin $\sim 270\times$ katı); burada GPU yürütmesini değil **ana bilgisayar tarafındaki CUDA çekirdek başlatma gecikmesini** ölçmüş olursunuz.

<!--en:fffd59b0-->
3. (i) Yeniden başlat ve tümünü çalıştır; (ii) kişisel yollar veya kayıtsız indirmeler olmaması; (iii) çıktılardan gizli anahtar ve belirteçlerin temizlenmesi; (iv) gürültülü ilerleme günlüklerinin kırpılması; (v) ortam ve donanım özelliklerinin kaydedilmesi.

<!--en:da08c547-->
::: {.slide title="Özet: Yeniden Üretilebilir Etkileşimli Geliştirme"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:ef880b34-->
- **Yeniden üretilebilirlik ve ortam:** Her zaman **Restart Kernel and Run All Cells** çalıştırın, bağımlılıkları `uv pip sync` ile kilitleyin ve 1. hücrede `sys.executable` yolunu doğrulayın.

<!--en:62e2bb23-->
- **Kaynak ve süre ölçümü disiplini:** JupyterLab'in **Running** panelinden sahipsiz GPU çekirdeklerini kapatın ve kıyaslama zamanlayıcılarını durdurmadan önce GPU akışlarını eşzamanlayın.

<!--en:f90b0e06-->
- **Uzak erişim güvenliği:** Jupyter sunucusunu `127.0.0.1` adresine bağlayın ve `ExitOnForwardFailure=yes` seçeneğiyle SSH tüneli ya da VS Code Remote SSH kullanın.
