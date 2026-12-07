<!--en:15ae8a37-->
# Gizil Difüzyon ve Transformer Mimarileri

<!--en:d62ada5c-->
Bir difüzyon modelini doğrudan piksel uzayında çalıştırmak, gürültü giderici ağı her örnekleme adımında her piksel üzerinde değerlendirir. $28 \times 28$ gri tonlamalı görüntüler yalnızca $784$ değer içerirken, $512 \times 512$ boyutlu bir RGB fotoğraf $786{,}432$ değer içerir ve :numref:`subsec_diffusion-design-space-scales` içinde gösterildiği üzere bu yüksek frekanslı boyutların çoğu gözle seçilemeyen ince dokuları taşır. *Gizil difüzyon* (:cite:`Rombach.Blattmann.Lorenz.ea.2022`) algısal sıkıştırmayı anlamsal üretimden ayırır: varyasyonel bir otokodlayıcı önce her görüntüyü daha düşük boyutlu uzamsal bir *giziller* ızgarasına sıkıştırır; difüzyon modeli ise adım başına FLOP maliyetinin küçük bir kesriyle bu gizil uzayda eğitilip örneklenir ve kod çözücüyü üretilen her örnek için yalnızca bir kez çalıştırır.

<!--en:7c154fd2-->
İkinci bir mimari dönüşüm, evrişimli U-Net yerine görüntüyü veya gizil ızgarayı uyarlamalı katman normalleştirmesiyle (`adaLN-Zero`) modüle edilen bir yama belirteçleri dizisi olarak işleyen bir *difüzyon Transformer'ı* (DiT) (:cite:`Peebles.Xie.2023`) koyar. Bu bölümde Fashion-MNIST üzerinde KL-düzenlileştirmeli evrişimli bir otokodlayıcı eğitiyor, onun $7 \times 7 \times 4$ boyutlu gizilleri üzerinde hız akış eşleştirmesi çalıştırıyor, kod çözücü bozulması ile gizil modellenebilirlik arasındaki ödünleşimi tanılıyor (:cite:`Dieleman.2025`) ve hesaplama ölçekleri boyunca U-Net ile DiT omurgalarını karşılaştırıyoruz.

<!--en:6a9d3aa9-->
## Algısal Sıkıştırma

<!--en:f46e8f27-->
### Piksellerin Maliyeti

<!--en:90d14b59-->
Her örnekleme adımı ağı tüm görüntü üzerinde değerlendirir. Bir evrişim çekirdeğini her pikselde uygular, dolayısıyla bir U-Net'in maliyeti piksel sayısıyla büyür; dikkat mekanizması ise her konumu diğer her konumla karşılaştırır, bu yüzden maliyeti piksel sayısının karesiyle büyür. $512 \times 512$ boyutlu renkli bir görüntü $512 \cdot 512 \cdot 3 = 786{,}432$ sayı tutar ve elli adımlı bir örnekleyici bunların her birine elli kez dokunur. Bu sayıların büyük çoğunluğu ince ayrıntıları betimler. Bir görüntüyü Fourier tabanında yazın: görüntü başına $k$ döngüye kadar olan frekansların sayısı $k^2$ gibi büyüdüğünden koordinatların çoğu ince frekanslara aittir ve :numref:`subsec_diffusion-design-space-scales` içinde Fashion-MNIST görüntülerinin gücü görüntü başına bir döngüden on dört döngüye çıkarken üç büyüklük mertebesi düşmüştü. Çok sayıdaki ince koordinat görüntünün gücünün pek azını taşır.

<!--en:eab3eae3-->
Oran-bozulma kuramı nelerin atılacağını adlandırmak için gereken sözcük dağarcığını verir: her bozulma düzeyi için oran-bozulma fonksiyonu bir kodun görüntü başına ihtiyaç duyduğu en az bit sayısıdır (:numref:`subsec_mdl-rate-distortion`). İzleyicinin hangi bitlerin yokluğunu fark etmeyeceği karesel hatayla değil insan algısıyla ilgili bir sorudur ve :citet:`Rombach.Blattmann.Lorenz.ea.2022` bunu gözlem yoluyla yanıtlamıştır: doğal görüntülerin bir olabilirlik modeli bitlerinin büyük kısmını eğrinin düşük bozulmalı ucunda, kimsenin algılamadığı ayrıntılara harcar. Bu *algısal sıkıştırmayı* bir otokodlayıcıya, *anlamsal sıkıştırmayı*, yani görüntünün ne gösterdiğinin modellenmesini ise difüzyon modeline bırakırlar. Stable Diffusion otokodlayıcısı $512 \times 512 \times 3$ boyutlu bir görüntüyü 48 kat daha az sayı içeren $64 \times 64 \times 4$ boyutlu bir gizile eşler. Her difüzyon adımı gizil üzerinde çalışır ve kod çözücü örnek başına bir kez çalışır.

<!--en:147e8a54-->
İyi bir gizili iyi yapan nedir? Kod çözücünün görüntüyü geri çatabilmesi için yeterince bilgi tutmalı ve difüzyon modelinin kolayca öğrenebileceği bir yapıda olmalıdır; ne var ki bu iki istek zıt yönlere çeker: her pikseli saklayan bir gizil kusursuz geri çatım sağlar ama modellenmesi pikseller kadar zor olur. :citet:`Dieleman.2025` bu ödünleşimin üç büyüklüğünü adlandırır. *Oran* gizilin kaç sayı içerdiği, *bozulma* kod çözücünün ne kadar bilgi kaybettiği, *modellenebilirlik* ise giziller üzerindeki bir üretici modelin ne kadar başarılı olduğudur. Otokodlayıcımız 784 sayıyı dört kanallı $7 \times 7$ boyutunda bir ızgaraya, yani 196 sayılık bir orana eşler (:numref:`fig_diffusion-latent-pipeline`).

<!--en:77f4f66a-->
![Gizil difüzyon. Kodlayıcı bir görüntüyü daha küçük bir gizile eşler, difüzyon modeli giziller üzerinde eğitilir ve örneklenir, kod çözücü ise örneklenen gizili yeniden görüntüye eşler. Üstte: $28 \times 28 \times 1$ (784 sayı) boyutundan $7 \times 7 \times 4$ (196) boyutuna inen otokodlayıcımız. Altta: $512 \times 512 \times 3$ (786 432) boyutundan $64 \times 64 \times 4$ (16 384) boyutuna inen Stable Diffusion otokodlayıcısı.](../img/mdl-diffusion-latent-pipeline.svg)

<!--en:add4c25c-->
### Otokodlayıcı

<!--en:e8fc9287-->
Üçlü içinde ilk bakışta en az açık olanı modellenebilirliktir; bu yüzden bir difüzyon modelinin bir gizilden ne beklediğini açıkça söyleyelim. Gauss yolunun gürültüsünün kendisine göre kalibre edileceği bilinen bir ölçek, yalıtılmış aykırı değerlerin bulunmaması ve biraz hatalı bir gizilin bile inandırıcı bir görüntü vermesi için yakın gizillerin benzer görüntülere çözülmesi gerekir. Yalnızca geri çatım için eğitilmiş bir otokodlayıcı bunların hiçbirini güvence altına almaz. Kodlarını bin ölçeğinde saklamasını ya da iki komşu kodu bir ayakkabı ve bir gömleğe çözmesini engelleyen hiçbir şey yoktur.

<!--en:d40c20e7-->
Varyasyonel otokodlayıcı (:cite:`Kingma.Welling.2014`) bu üç sorunun tümüne bir çare sunar. Kodlayıcı 196 gizil sayının her biri için bir $\boldsymbol\mu$ ortalaması ve bir $\mathbf{s}$ standart sapması üretir; gizil, standart normal $\boldsymbol\xi$ ile $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$ olarak çekilir ve kod çözücü $\mathbf{z}$ gizilini bir $\hat{\mathbf{x}}$ geri çatımına eşler. Kayıp fonksiyonu geri çatım hatasına her gizil sayıyı standart normal dağılıma çeken bir terim ekler:

<!--en:b35f2e80-->
Bu toplam, kanıt alt sınırının (:numref:`sec_mdl-latent-em-elbo`) terimi olan $D_{\mathrm{KL}}\big(\mathcal{N}(\boldsymbol\mu, \mathrm{diag}(\mathbf{s}^2))
\,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\big)$ Kullback-Leibler ıraksamasıdır ve $\beta$ onun ağırlığıdır (çizelgenin $\beta_k$ parametresi değildir). Üç gereksinim karşısında okunduğunda bu kayıp iki iş yapar. Her $\mu_j$ değerini sıfıra ve her $s_j$ değerini bire çekmek ölçeği sabitler ve aykırı değerleri cezalandırır. Eğitim sırasında $\mathbf{z}$ gizilini $\mathbf{s}$ büyüklüğünde gürültüyle çekmek kod çözücüye yaklaşık $\mathbf{s}$ kadar gezinen kodlar gösterir; böylece kod çözücü bunları benzer biçimde çözmeyi öğrenir ve üçüncü gereksinim karşılanır.

<!--en:e4dd6f0c-->
Bunun ne ölçüde gerçekleşeceği $\beta$ ağırlığına bağlıdır. Bizim seçimimiz olan $\beta = 10^{-4}$ değerinde dizginler geri çatımın elinde kalır. Bu ağırlıkta KL terimi ölçeği sabitler ve kodlayıcı gürültüsünün sıfıra çökmesini önler; ancak komşu gizillerin birbirine benzer biçimde çözülmesini sağlayamayacak kadar zayıftır. Bunun önemli olup olmadığı ilk bakışta belli değildir ve aşağıda doğrudan ölçülecektir.

<!--en:64af9974-->
Büyük sistemlerin otokodlayıcıları daha fazlasını ekler. Karesel hata makul dokuların ortalamasını alıp bulanıklaştırdığı için (:numref:`sec_gan_beyond`) bu modeller genellikle görüntü yamalarını puanlayan bir eleştirmen ve algısal bir kayıpla eğitilmiştir; yakın tarihli büyük bir otokodlayıcı olan ViTok-v2 ise ölçek büyüdüğünde eleştirmeni bırakıp sabit bir algısal kayıpla yetinmiştir (:cite:`Hansen-Estruch.Chen.Ramanujan.ea.2026`). Bizim otokodlayıcımız siyah arka plan üzerindeki küçük gri tonlamalı bir görüntünün sayılarının dörtte birini koruduğu için ikisine de ihtiyaç duymaz; oysa Stable Diffusion otokodlayıcısı bir fotoğrafın kırk sekizde birini korur. Başka otokodlayıcılar gizili ayrık belirteçlere nicemler (:cite:`Esser.Rombach.Ommer.2021,Chang.Zhang.Jiang.ea.2022`); bu yaklaşım kalibre edilecek ölçeği olmayan sınırlı bir kod ve maskeli difüzyonun (:numref:`sec_diffusion-discrete`) üzerinde çalıştığı türden bir girdi sağlar.

<!--en:e00a796f-->
Otokodlayıcımız U-Net'in artık bloklarını gömme olmaksızın 64 ve 128 genişliklerinde üst üste dizer; kodlayıcısı çözünürlüğü iki kez yarıya indirerek gizil kanal başına bir ortalama ve bir log-varyans içeren $7 \times 7$ boyutlu bir ızgaraya düşürür, kod çözücüsü ise bunun ayna görüntüsüdür.

<!--en:2e80b005-->
Modeli, bir kayıp üzerinde Adam çalıştırıp eğitilmiş modeli, ağırlıklarının hareketli ortalamasını ve kayıpları döndüren :numref:`sec_diffusion-denoising` içindeki `d2l.train_regression` ile 20 000 güncelleme boyunca eğitiyoruz. Öğrenme oranı kosinüs eğrisi boyunca sıfıra sönümlendiğinden son ağırlıkların ortalamasını almaya gerek kalmaz. Başlamadan önce maliyet üzerine kısa bir not: bu bölüm her biri 20 000 güncellemeyle iki otokodlayıcı ve on dört difüzyon modeli eğitir; tek bir RTX 4090 üzerinde tüm not defteri yaklaşık bir buçuk saatte, bir CPU üzerinde ise çok daha uzun sürede çalışır.

<!--en:1cc1ca62-->
İlk satır sekiz test görüntüsünü, ikinci satır ise bunların gizil ortalamaları için kod çözücünün çıktısını gösterir.

<!--en:97f0e3e5-->
Geri çatımları asıllarından ayırt etmek zordur. Bunları ölçmek için :numref:`sec_diffusion-images` içindeki Fréchet uzaklığını (FD), yani küçük bir sınıflandırıcı olan `d2l.FeatureCNN` ağının iki görüntü kümesinden çıkardığı özniteliklere uydurulan Gauss dağılımları arasındaki uzaklığı kullanıyoruz. İki gerçek görüntü kümesi de şans eseri farklılaşır; bu yüzden 5000 test görüntüsünden oluşan ayrık iki küme arasındaki FD değerini *taban* olarak yazdırıyoruz. Bu bölümdeki tüm FD değerleri 5000 görüntü kullanır; 1000 görüntüde taban yaklaşık beş kat daha yüksektir (:numref:`subsec_diffusion-fd-reference`).

<!--en:1e0ba686-->
Şimdi `fd` fonksiyonunu kullanarak hem piksel başına karesel geri çatım hatasını hem de `fd_rec` geri çatım Fréchet uzaklığını ölçmek üzere kalan 5000 test görüntüsünü (`X_test[5000:]`) yığınlar halinde kodlayıp çözüyoruz:

<!--en:03882441-->
Geri çatımlar piksel başına yaklaşık 0.004 karesel hatayla 0.17 tabanına karşı 0.6 ile 0.8 arasında bir FD puanı alır. Bu değer otokodlayıcının bozulmasıdır ve aynı zamanda kusursuz bir gizil modelin puanıdır: difüzyon modeli gizilleri tıpkı kodlayıcının ürettiği dağılımla çekseydi, kod çözücü bunları kodlayıcının küçük gürültüsü payı içinde geri çatımlara dönüştürürdü. Aşağıdaki her gizil model bu sayıya karşı okunur. Aşağıdaki sarsım testinin göstereceği bir nedenden ötürü bu sayı bir alt sınır değil bir referanstır.

<!--en:960b0453-->
Eğitim kümesini bir kez kodluyor ve gizillerin standart sapmasını, kodlayıcının $\mathbf{s}$ değerlerinin ortalamasını ve normal dağılım için sıfır olup birkaç değer çok uzağa düştüğünde büyüyen tüm gizil değerlerin aşırı basıklığını yazdırıyoruz.

<!--en:d619b862-->
Gizillerin standart sapması birin biraz altındadır; bu yüzden onları yol gürültüsünün birim varyansına getiren yaklaşık 1.05 değerinde bir $c$ çarpanıyla çarpıyoruz ve aşırı basıklık sıfıra yakın ya da negatiftir: ağır kuyruk yoktur. Üç gereksinimden ikisi karşılanmıştır. Kodlayıcının standart sapması 0.02 ile 0.03 arasındadır; dolayısıyla eğitim sırasında kod çözücü her kodu gizil yayılımının yaklaşık %3'ü kadar ve neredeyse hiçbir zaman onda birinden fazla olmayacak biçimde bulanıklaşmış olarak görmüştür. Üçüncü gereksinim, yani biraz hatalı gizillerin inandırıcı görüntülere çözülmesi, bu zayıf KL teriminin sağlamadığı şeydir.

<!--en:8aa0cf44-->
## Gizil Uzayda Difüzyon

<!--en:5c74e200-->
### Giziller Üzerinde Aynı Regresyon

<!--en:a0951d82-->
Otokodlayıcı sabitlendiğinde veriden başka hiçbir şey değişmez ve düzenin cazibesi de buradadır: önceki bölümlerin kurduğu her şey olduğu gibi taşınır. Her yığın, :citet:`Rombach.Blattmann.Lorenz.ea.2022` çalışmasında olduğu gibi 128 eğitim görüntüsünün $\mathbf{z}_0 =
c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi)$ gizillerini kodlayıcının dağılımından taze olarak çeker. :numref:`sec_diffusion-gaussian-paths` doğrusal yolu üzerinde eğitim yapıyoruz: $\mathbf{z}_t = (1 - t)\,\mathbf{z}_0 + t\,\boldsymbol\epsilon$ oluşturup ağın çıktısını $\boldsymbol\epsilon - \mathbf{z}_0$ hızı üzerine regrese ediyoruz.

<!--en:b9148a39-->
Yol veriyi birim varyanslı gürültüyle karıştırdığından ölçek çarpanı önem taşır. Standart sapması beş olan giziller her zaman anında log-SNR değerini $\log 25$ kadar kaydırırdı (Alıştırma :exref:`ex_latent-scale-factor`); Stable Diffusion tam bu nedenle gizillerini 0.18215 ile çarpar. Ağımız dört girdi ve dört çıktı kanalıyla :numref:`sec_diffusion-images` içindeki U-Net mimarisidir ve tek bir `loss_fn` hem görüntülere hem de gizillere hizmet eder.

<!--en:72605a81-->
Referans olarak aynı U-Net'i pikseller üzerinde de eğitiyoruz. Aşağıdaki Transformer modelleri daha uzun çalıştırmalara ihtiyaç duyduğundan ve bu piksel modeli onların da referansı olacağından, her iki çalıştırma da :numref:`sec_diffusion-samplers` bütçesinin iki katı olan 20 000 güncelleme sürer.

<!--en:cda5c60c-->
`sample`, `d2l.ode_sample` (:numref:`sec_diffusion-integration`) fonksiyonunun 50 Euler adımıyla sabit gürültüden 5000 örnek çeker; `decode` ise ölçek çarpanını geri alır ve gizillerin kodunu çözer. Aşağıdaki ilk satır piksel modelinin örneklerini, ikinci satır ise gizil modelin kodu çözülmüş örneklerini tutar.

<!--en:ad554a23-->
Her iki satır da tanınabilir giysiler gösterir. Gizil model yaklaşık 2 (2.0 ile 2.2 arası), piksel model ise yaklaşık 1.5 FD puanı alır. Bu bölümdeki tüm modeller gibi her ikisi de koşulsuzdur; dolayısıyla hiçbiri :numref:`sec_diffusion-images` içindeki sınıfa koşullu 0.8 değeriyle karşılaştırılamaz.

<!--en:f3f6c787-->
Gizil model ne kadar tasarruf sağladı? `train_step_gflops`, 128 girdi üzerinde ileri ve geri tek bir eğitim adımının kayan nokta işlemlerini milyar cinsinden (GFLOP) sayar.

<!--en:139c4f5e-->
Dört kanallı gizil U-Net (`latent_shape`) ve tek kanallı piksel U-Net (`image_shape`) üzerinde `train_step_gflops` hesaplamak, adım başına aritmetik maliyetlerini doğrudan karşılaştırır:

<!--en:5aa239c7-->
Gizil U-Net adım başına yaklaşık bir düzine GFLOP gerektirirken piksel U-Net yaklaşık şu kadar GFLOP gerektirir:

<!--en:b90c7543-->
200. Gizil ağın eğitimde ve her örnekleme adımındaki her bir değerlendirmesi aritmetiğin onda birinden daha azına mal olur.

<!--en:b4719f82-->
### Kod Çözücü Toleransı ve Model Hatası

<!--en:b66ef335-->
Özetle gizil model çok daha ucuz ve bir miktar daha kötüdür: FD değeri piksel modelinkinin yaklaşık 1.4 katı ve geri çatımlarınkinin yaklaşık üç katıdır. Dieleman'ın terimleriyle, 196 sayılık bir oran beraberinde 0.6 ile 0.8 arasında bir bozulma getirmiştir ve oradan örneklere kadar olan mesafe modellenebilirliği ölçer. Peki bu fark nereden kaynaklanır? Akla iki neden gelir. Gizil model kodlayıcınınkilere benzemeyen giziller çekiyor olabilir; bu onun kendi hatasıdır. Ya da yalnızca küçük bir miktar sapan giziller çekiyordur ama yayılımın yaklaşık %3'ü kadar oynamış kodlar üzerinde eğitilen bir kod çözücü bunları kötü görüntülere çeviriyordur. Zayıf KL terimi ikinci nedeni akla yatkın kılar.

<!--en:aa30e078-->
İkisini birbirinden ayırmak için hatalı kodlara tolerans gösteren bir kod çözücü kurar, gerçekten toleranslı olduğunu doğrular ve ardından onun gizilleri üzerinde gizil modeller eğitiriz. Farkın nedeni toleranssızlıksa örneklerinin geri çatımlara yaklaşması gerekir. Adayımız on kat daha büyük KL ağırlığıyla eğitilmiş ikinci bir otokodlayıcıdır. Doğrulama testi kasten hatalı yapılmış gizillerin kodunu çözer: diğer 5000 test görüntüsünün gizil ortalamaları artı gizillerin standart sapmasının $\sigma$ katı büyüklüğünde Gauss gürültüsü. Önce sonucu öngörelim: ikinci kodlayıcı kodlarını daha çok bulanıklaştırmalı, dolayısıyla kod çözücüsü daha büyük hatalara tolerans göstermeli ve daha kötü geri çatım yapmalıdır.

<!--en:b2f1ae2c-->
`perturbed_decodes` kodlayıcının standart sapmasını gizillerin standart sapması biriminde, geri çatım hatasını ve FD değerini, ayrıca her $\sigma$ için çözülen görüntünün ortalama karesel değişimini ve FD puanını yazdırır.

<!--en:41722e85-->
Her iki öngörü de doğrulanır. On katlık ağırlık kodlayıcının her kodu gizil yayılımının yaklaşık beşte biri kadar, yani öncekinin yedi katı kadar bulanıklaştırmasına yol açar ve geri çatımları yaklaşık 0.3 daha kötü puan alır. Yayılımın yarısı büyüklüğündeki gürültüde zayıf kod çözücünün FD değeri 3'ün üzerine fırlarken toleranslı olan 1.3 civarında kalır. Buna karşın çözülen görüntüler her ikisinde de yaklaşık aynı miktarda değişir: piksel başına 0.061 ile 0.062 karşısında 0.053 ile 0.055. Daha güçlü KL terimi kod çözücüye hatalı bir kodu görmezden gelmeyi öğretmemiştir. Hatalı bir kodu farklı ama inandırıcı bir giysiye çözmeyi öğretmiştir ve Fréchet uzaklığının ödüllendirdiği şey de tam olarak budur.

<!--en:9578d355-->
Çıktıda küçük bir sürpriz de vardır. Çözülen görüntüler asıllarından uzaklaşsa da her iki otokodlayıcıda da az miktarda gürültü FD değerini geri çatımların da altına indirir (her ikisinde $\sigma = 0.1$ düzeyinde ve toleranslı olanda $\sigma = 0.3$ düzeyinde daha da aşağıya). Olası bir açıklama, her kodun ortalamasını çözmenin kod çözücünün eğitimde gördüğü kodların ortalaması olan biraz fazla düzgün bir görüntü vermesi ve az miktarda gürültünün gerçek görüntülerin çeşitliliğinin bir kısmını geri kazandırmasıdır; buradaki hiçbir hücre bunu ayrıca sınamaz. Her halükârda yazdırılan sayılar asıl önemli noktayı karara bağlar: geri çatım FD değeri hiçbir gizil modelin geçemeyeceği bir alt sınır değil, bir referanstır.

<!--en:bae8cb07-->
Peki daha toleranslı kod çözücü daha iyi örnekler verir mi? `latent_unet_fd`, verilen bir otokodlayıcının gizilleri üzerinde yukarıdaki tarifi, yani 20 000 güncelleme eğitilip 50 Euler adımıyla örneklenen bir gizil U-Net modelini çalıştırır ve çözülen örneklerin FD değerini döndürür. İki ayrı tohumdan otokodlayıcı başına ikişer model eğitiyoruz.

<!--en:54d1facf-->
Daha iyi örnekler vermez. On kat ağırlıklı otokodlayıcı üzerindeki her gizil U-Net, zayıf ağırlıklı olan üzerindeki her modelden yaklaşık yarım puan (0.4 ile 0.8 arası) daha kötü puan alır. Bu fark her iki modelin kendi iki tohumu arasındaki yayılımın en az iki buçuk katıdır ve on kat ağırlıklı otokodlayıcının örnekleri kendi geri çatımlarının da daha uzağında durur. Neden toleranssızlık olsaydı toleranslı kod çözücü aradaki farkı daraltırdı; oysa hiçbir çalıştırmada daraltmadı. Sarsım testi ikinci bir ipucu daha ekler. Gizil yayılımının yarısı kadar gürültü toleranslı kod çözücüye yalnızca yaklaşık 1.3 FD değerine mal olurken, onun gizilleri üzerinde eğitilen gizil modeller 2.6 ile 2.8 arasında puan alır. Demek ki bu modellerin yanlış yaptığı şey doğru giziller üzerindeki küçük rastgele bir hata değildir: hataları bundan daha büyüktür ya da başka bir türdendir. Bizim ölçeğimizde aradaki fark gizil modelin kendi hatasıdır.

<!--en:91ed84dd-->
Bu durum otokodlayıcıyı sorumluluktan kurtarmaz. Aynı tarifle eğitilen aynı U-Net bir kodlayıcının gizillerinde diğerininkilere göre açıkça daha kötü sonuç verdiğine göre, gizil modelin işinin ne kadar zor olacağına kodlayıcı karar verir. Dieleman'ın yalnızca eğitilmiş bir difüzyon modelinin ölçebildiği bir otokodlayıcı özelliği olan modellenebilirliği tam olarak budur. Dolayısıyla KL ağırlığı gerçek bir tasarım seçimidir ve burada küçük ağırlık doğru seçimdir: daha güçlü KL terimi hem geri çatımları hem de örnekleri kötüleştirmiştir. Alıştırma :exref:`ex_latent-bottleneck` bu ağırlığı her iki yönde daha da ileri taşır.

<!--en:cb29a3e1-->
Öyleyse bir gizili kolay modellenir kılan nedir? 2024'ten bu yana yapılan çalışmalar KL ağırlığından çok gizilin neyi temsil ettiğine işaret eder. REPA (:cite:`Yu.Kwak.Jang.ea.2025`), difüzyon modelinin gizli durumlarını DINOv2 gibi önceden eğitilmiş bir görüntü kodlayıcısının öznitelikleriyle hizalayan bir kayıp ekler ve eğitim verilen bir örnek kalitesine birkaç kat daha erken ulaşır. Gösterim otokodlayıcıları (:cite:`Zheng.Ma.Tong.ea.2026`) daha da ileri giderek KL-düzenlileştirmeli kodlayıcıyı tamamen bırakır: gizili dondurulmuş bir ön eğitimli kodlayıcı sağlar ve yalnızca onu tersine çevirecek bir kod çözücü eğitilir. Yukarıdaki akıl yürütme bunu aleyhine sayacak olsa da, sıkıştırmalı bir gizilden çok daha fazla kanal içeren böyle bir gizili difüzyon modeli daha kolay öğrenir. Bu gizillerde yakın noktalar benzer pikselleri değil benzer nesneleri temsil eder. Görünüşe göre anlama göre düzenlenmiş bir gizil, yalnızca küçük ve düzgün olan bir gizilden daha çok önem taşır.

<!--en:04c835a6-->
$28 \times 28$ çözünürlükte bu takas cazip değildir. Piksel modeli zaten ucuzdur, otokodlayıcı kendine ait ayrı bir eğitim çalıştırması ister ve gizil örnekler daha kötü puan alır.

<!--en:cde99bc9-->
## Transformer Omurgası

<!--en:db77d44f-->
U-Net evrişimli bir ağın varsayımlarını yapısına işler: en çok yakındaki pikseller önemlidir ve aynı öznitelikler görüntünün her yerinde görünebilir. :numref:`sec_vision-transformer` içindeki görüntü Transformer'ı bu varsayımların daha azını yapar; görüntü sınıflandırmada az veriyle eğitildiğinde evrişimli ağların gerisinde kalır, çok büyük veriyle önceden eğitildiğinde ise onları geçer. :citet:`Peebles.Xie.2023` aynı durumun difüzyon için de geçerli olup olmadığını sordu.

<!--en:6a7dc2cc-->
### Yamalar ve Belirteçler

<!--en:932a4099-->
DiT girdisini tıpkı görüntü Transformer'ı gibi okur. Görüntüyü $p \times p$ boyutlu yamalara böler, her birini doğrusal bir gönderimle (çekirdek boyutu ve adım aralığı $p$ olan bir evrişimle) $d$ genişliğinde bir vektöre eşler, öğrenilmiş bir konum gömmesi ekler ve belirteçleri ön normalleştirmeli Transformer bloklarından geçirir (:numref:`sec_transformer-block`). $p = 4$ seçildiğinde $28 \times 28$ boyutlu bir görüntü her biri 16 piksellik 49 belirtece dönüşür; $p = 1$ seçilen gizillerimizde ise 49 ızgara konumunun her biri dört sayıdan oluşan bir belirteçtir.

<!--en:7e320bf6-->
Çıktısı bir sınıflandırıcınınkinden farklıdır. Bir gürültü giderici kendi girdisiyle aynı şekle sahip bir tahmin döndürür; bu nedenle DiT son bir doğrusal katmanla her belirteci kendi yamasının değerlerine eşler ve yamaları yeniden birleştirir. Her belirteç, dikkat mekanizması aracılığıyla diğer tüm belirteçlerden bilgi alarak kendi yamasının hızını tahmin eder. Piksel başına bir belirteç kullanılsaydı görüntü 16 kat fazla belirtece sahip olur ve dikkat hesaplaması 256 kat daha pahalıya gelirdi.

<!--en:e09b131b-->
### Uyarlamalı Katman Normalleştirmesi

<!--en:750ea5db-->
Transformer da $t$ zamanına ve olası bir etikete ihtiyaç duyar. :numref:`sec_diffusion-images` içindeki U-Net bunu gömülmüş zaman ve etiketin öğrenilmiş bir izdüşümünü kanal başına bir kaydırma olacak biçimde her bloğun öznitelik haritalarına ekleyerek çözmüştü. Uyarlamalı katman normalleştirmesi bu kaydırmayı korur ve yanına bir ölçek ile bir kapı ekler.

<!--en:fa367693-->
Katman normalleştirmesi her belirteci standartlaştırır ve öğrenilmiş bir ölçek ile kaydırma uygular. *Uyarlamalı katman normalleştirmesinde* $\mathbf{a}$ ölçeği ve $\mathbf{b}$ kaydırması, zaman gömmesi ile etiket gömmesinin toplamı olan $\mathbf{c}$ koşulundan hesaplanır; ayrıca koşul her alt katmanın çıktısına bir $\mathbf{g}$ *kapısı* koyar. Tek bir blok şu hesabı yapar:

<!--en:44a699ba-->
burada $\mathrm{LN}$ kendi ölçek veya kaydırma parametresini taşımaz ve altı vektör, bir görüntünün tüm belirteçleri arasında paylaşılmak üzere $\mathrm{SiLU}(\mathbf{c})$ üzerine uygulanan tek bir doğrusal katmandan gelir. Böylece görüntü başına tek bir küçük matris çarpımı, her alt katmanın her özniteliğini her gürültü düzeyinde farklı biçimde açar veya kısar.

<!--en:74ae89a3-->
Doğrusal katman sıfırdan başlar; *adaLN-Zero* adı buradan gelir. Başlangıçta tüm kapılar sıfırdır, her blok birim dönüşümü hesaplar ve yine sıfırla ilklenen son katman sıfır çıktısı verir. Eğitim her yerde sıfır hız tahmin eden bir ağdan başlar ve her blok kendi kapıları büyüdükçe devreye girer (:numref:`fig_diffusion-dit-block`). Bloktaki tüm ayrıntılar içinde akılda tutulması gereken en önemli nokta sıfırdan başlayan bu kapılardır. :citet:`Peebles.Xie.2023` bu tasarımı koşulu fazladan belirteç olarak eklemekle, koşula çapraz dikkat uygulamakla ve kapısız uyarlamalı katman normalleştirmesiyle karşılaştırdı; dördü arasında en iyi örnekleri adaLN-Zero verdi. Alıştırma :exref:`ex_latent-zero-gate`, sıfırdan başlamanın ilk iki bin güncellemeye ne yaptığını gösterir.

<!--en:8fce95cf-->
Zaman veya sınıf etiketi görüntü başına tek bir vektördür ve uyarlamalı katman normalleştirmesine tam uyar. Bir altyazı ise dondurulmuş bir metin kodlayıcısından gelen belirteç başına birer vektörlük bir dizidir ve onun için doğal yol çapraz dikkattir. *Çapraz dikkatte* $m$ görüntü belirteci sorguları, $n$ altyazı belirteci ise anahtarları ve değerleri sağlar; böylece çıktı görüntü belirteci başına bir satıra, yani görüntünün şekline sahip olur (:cite:`Rombach.Blattmann.Lorenz.ea.2022`); :citet:`Esser.Kulal.Blattmann.ea.2024` çalışmasının çok kipli DiT modeli ise görüntü ve altyazı belirteçlerini tek bir dizide birleştirir. Eğitim sırasında altyazıyı rastgele düşürmek, boş altyazıyı sınıflandırıcısız kılavuzlamanın (:numref:`subsec_diffusion-images-guided`) boş etiketi haline getirir.

<!--en:b5a2fb8a-->
![Difüzyon Transformer'ı. Solda: $4 \times 4$ yamalar öğrenilmiş konumlara sahip 49 belirtece dönüşür. Ortada: bir DiT bloğu; zaman ve etiket gömmelerinin toplamı olan $\mathbf{c}$ koşulu her alt katman için bir kaydırma, bir ölçek ve bir kapı belirler ve kapılar sıfırdan başlar. Sağda: son bir uyarlamalı katman normalleştirmesi ve sıfırla ilklenmiş doğrusal katman her belirteci kendi yamasına eşler.](../img/mdl-diffusion-dit-block.svg)

<!--en:1a2041f2-->
`DiTBlock`, doğrusal gönderim olarak `ada` katmanını kullanarak bloğu :numref:`sec_vision-transformer` içindeki `ViTBlock` üzerine inşa eder.

<!--en:acf5df53-->
`DiT` yama gömmesini, öğrenilmiş konumları, zaman ve etiket gömmelerini ve son uyarlamalı katman normalleştirmesiyle doğrusal katmanı ekler.

<!--en:d3e06193-->
Genişliği 256, derinliği 6 ve dört başlıklı bir DiT kuruyor, içinden sekiz görüntü ve zaman geçiriyoruz.

<!--en:f84afe55-->
Eğitilmemiş çıktı söz verildiği gibi tam sıfırdır. DiT, U-Net'in altı katı olan 7.39 milyon parametreye sahiptir; buna karşın aşağıdaki ölçekleme deneyi ikisinin adım başına aritmetikte yaklaşık eşit olduğunu bulur. Fark ağırlıklarını nasıl kullandıklarında yatar: bir evrişim az sayıda ağırlığı pek çok konumun her birinde uygularken, DiT çok sayıda ağırlığı yalnızca 49 belirtece uygular.

<!--en:aedce44e-->
### Hesaplamayla Ölçekleme

<!--en:d952acb2-->
Transformer, U-Net'ten daha mı iyidir? Tek bir boyutta bu sorunun genel bir yanıtı yoktur; çünkü her iki türde de daha büyük bir ağ daha küçüğünü yener. Önemli olan her birinin büyüdükçe nasıl iyileştiğidir. :citet:`Peebles.Xie.2023`, her biri üç farklı yama boyutuna sahip dört boyutta DiT eğitti. Sabit eğitim adımı sayısında, ister daha büyük bir ağdan ister daha küçük yamalardan gelsin, ağın ileri geçiş başına aritmetiği büyüdükçe FID düzenli olarak düştü. Yedi milyon adım eğitilen en büyük modelleri $256 \times 256$ çözünürlükte sınıfa koşullu ImageNet üzerinde yeni en iyi FID değerini elde etti.

<!--en:d503c5f7-->
Ölçümü kendi ölçeğimizde her iki omurga için de tekrarlıyoruz. İki DiT modeli makalenin çoğu modelinde olduğu gibi başlık başına 64 boyutla genişlik ve derinlikte birlikte büyür: DiT-S (genişlik 128, derinlik 4, iki başlık) ve yukarıdaki model olan DiT-M. İki U-Net modeli kanallarını `ch=32` değerinden yukarıdaki piksel modelinin `ch=64` değerine iki katına çıkarır. Her biri pikseller üzerinde aynı kayıp ve tarifle 20 000 güncelleme boyunca farklı tohumlardan ikişer kez eğitilir ve boyutunu tek bir eğitim adımının FLOP sayısıyla ölçeriz.

<!--en:c191b609-->
Her modelin iki çalıştırmasının ortalama FD değerini adım başına FLOP sayısına karşı logaritmik eksenlerde çiziyoruz.

<!--en:d99ede63-->
Aşağıdaki her fark kapsadığı her modelin iki çalıştırması arasındaki yayılımın en az iki katıdır; dolayısıyla üç okuma sağlamdır. İlki şaşırtıcı olandır. DiT-S, 1.20 milyona karşı 1.26 milyonla `ch=64` U-Net kadar parametreye sahiptir ama FD değeri onun üç katıdır; altı kat parametreye sahip DiT-M bile hâlâ onun gerisindedir. $28 \times 28$ boyutlu giysilerde bir evrişimin yapısına işlenmiş varsayımlar, parametre sayısındaki altı katlık artıştan daha değerlidir.

<!--en:c6692f6d-->
Hesaplamayla ölçüldüğünde U-Net daha az farkla da olsa her iki düzeyde yine öndedir. Küçük uçta adım başına yaklaşık 50 GFLOP harcayan `ch=32` U-Net yaklaşık 2.5 puan alırken, üçte bir daha az aritmetik harcayan DiT-S 4.5 ile 4.9 arasında puan alır. 200 GFLOP yakınında U-Net yaklaşık 1.5, DiT-M ise 1.7 ile 1.9 arasında puan alır. Buna karşılık Transformer büyüdükçe daha hızlı kazanır: 5.8 kat hesaplama DiT'nin FD değerini 2.5 ile 2.8 arasında bölerken, dört kat hesaplama U-Net'inkini yaklaşık 1.65'e böler. Grafikte daha dik inen doğru Transformer'a aittir.

<!--en:3ceb1ea8-->
Aşağıdaki satırlar aynı başlangıç gürültüsünden çekilen DiT-S, DiT-M ve iki U-Net modelinin ilk sekiz örneğini gösterir.

<!--en:4bc12576-->
Her biri bir gürültü görüntüsünü tek bir görüntüye gönderen bir ODE'yi tümleştirdiği için dört model çoğunlukla her sütunda aynı giysiyi çizer; bir iki sütunda ise giysinin kendisi değişir. Bu sekiz sütundaki pek az şey en üst satırın en alt satırın üç katı FD aldığını ele verir. Fréchet uzaklığı bir sınıflandırıcının öznitelikleri üzerinden binlerce örneği karşılaştırır; gözlerimiz ise sekiz tanesini.

<!--en:ab886351-->
Elimizdeki dört nokta Transformer'ı büyük ölçekte ana omurga yapan iddiayı, yani onu daha geniş ve daha derin yapmak kadar basit bir tarifle büyüklük mertebeleri boyunca hesaplama arttıkça iyileşmeyi sürdürdüğünü gösteremez. O eğilim bizim değil Peebles ve Xie'nin bulgusudur. Grafiğimiz daha dik eğimi gösterir ama kesişimi göstermez. Eğilimin ötesinde Transformer'ı çekici kılan şey, aritmetiğinin büyük matris çarpımları halinde çalışması ve böylece dil modellerini büyük ölçekte eğiten yöntemlerin doğrudan taşınabilmesidir.

<!--en:84e1dd3c-->
## Gösterim ve Omurga Seçimi

<!--en:b4a2cb96-->
Bölümün iki yarısı son bir deneyde buluşur. Transformer gizil uzayda yardımcı olur mu? DiT-M modelini piksellerde olduğu gibi 49 belirteç görmesi ve gizil U-Net'in on iki ile on yedi katı olan aynı adım başına aritmetiği harcaması için yama boyutu 1 ile giziller üzerinde eğitiyoruz.

<!--en:9f37d6f5-->
Gizil DiT-M, gizil U-Net modelleriyle (1.9 ile 2.2) hemen hemen aynı biçimde yaklaşık 2 (1.8 ile 2.2) FD puanı alır ve tıpkı onlar gibi geri çatım FD değerinin yaklaşık üç katına yerleşir. Gizil gösterim burada Transformer'a da yardımcı olmaz; çünkü eşit hesaplama bütçesinde gizil DiT-M piksel tabanlı olandan daha iyi değildir ve en iyi piksel modeli bölümdeki her gizil modeli geride bırakır.

<!--en:ce7fc6ea-->
Öyleyse bir gizil uzay ne zaman otokodlayıcısının zahmetine değer? Sağladığı tasarruf piksel sayısıyla büyürken maliyetleri, yani otokodlayıcının bozulması ve daha zor bir modelleme problemi piksel sayısıyla büyümez. $512 \times 512$ çözünürlükte Stable Diffusion gizili üzerindeki bir U-Net 64 kat daha az konum üzerinde çalışır ve aritmetiği de yaklaşık bu çarpan kadar düşer: bizim piksel U-Net modelimiz on altı kat fazla konum için gizil olanın 13 ile 18 katı aritmetiğe ihtiyaç duymuştu. Tasarruf her eğitim güncellemesinde ve elli örnekleme adımının her birinde geçerlidir; bu boyutta otokodlayıcının maliyetlerine ağır basar.

<!--en:8626af46-->
Bir Transformer için aritmetik hesabı farklıdır. $64 \times 64 \times 4$ boyutlu gizil üzerinde boyutu 2 olan yamalarla bir DiT 1024 belirteç görür; pikseller üzerinde boyutu 16 olan yamalarla da neredeyse aynı maliyetle aynı 1024 belirteci görür (Alıştırma :exref:`ex_latent-compression-arithmetic`). Otokodlayıcı Transformer'ı hiçbir belirteçten kurtarmaz. Yaptığı iş, $16 \cdot 16 \cdot 3 =
768$ ham piksel değerinin doğrusal gömmesini öğrenilmiş doğrusal olmayan bir gömmeyle değiştirmektir. Bu kadar çok değerin doğrusal bir gömmesi, görüntü çok daha düşük boyutlu bir kümenin yakınında yatarken 768 boyutun tamamını dolduran gürültüyle kötü başa çıkar. Yakın tarihli iki tasarım piksel Transformer modellerini bu problemin etrafında kurar. :citet:`Li.He.2026` büyük yamaları koruyup gürültü ya da hız yerine temiz görüntüyü tahmin eder (Alıştırma :exref:`ex_latent-large-patches`); kum saati Transformer modelleri (:cite:`Crowson.Baumann.Birch.ea.2024`) ise U-Net'in çok çözünürlüklü şeklini alır ve ince düzeylerde yalnızca yerel dikkat uygulayarak maliyetin piksel sayısıyla yalnızca doğrusal büyümesini sağlar.

<!--en:00e49096-->
Özetle: piksel uzayı difüzyonunun hesaplama bütçesine sığdığı düşük çözünürlüklü görüntülerde U-Net ile doğrudan pikselleri difüze edin. Yüksek çözünürlüklü görüntülerde hafif KL-düzenlileştirmeli bir otokodlayıcının gizillerini difüze edin, otokodlayıcıyı hem geri çatım bozulmasını hem de gizil modellenebilirliği yöneten üretici hattın çekirdek bir parçası olarak ele alın ve büyük hesaplama bütçelerine ölçeklenirken bir DiT omurgası kullanın.

<!--en:30ac03ff-->
## Özet

<!--en:df3b398f-->
Gizil difüzyon görüntüleri KL-düzenlileştirmeli bir otokodlayıcı aracılığıyla daha düşük boyutlu uzamsal bir ızgaraya sıkıştırır, gizilleri birim standart sapmaya yeniden ölçekler ve gizil uzayda standart difüzyon veya akış eşleştirme regresyonu çalıştırır. Otokodlayıcı oran (gizil boyutu), bozulma (geri çatım FD değeri) ve modellenebilirlik (difüzyon modelinin gizil dağılımı ne kadar kolay öğrendiği) arasında denge kurar: $\beta$ KL ağırlığını artırmak kod çözücüyü rastgele gizil sarsımlara karşı daha toleranslı kılsa da hem geri çatım kalitesini hem de üretilen örneklerin FD değerini bozar. Gürültü giderici omurganın kendisinde ise bir difüzyon Transformer'ı (DiT) görüntüyü veya gizil ızgarayı yamalara ayırıp belirteçler ve sıfırla ilklenmiş artık kapılara sahip uyarlamalı katman normalleştirmesi olan `adaLN-Zero` üzerinden koşullama enjekte eder. $28 \times 28$ görüntüler üzerindeki küçük hesaplama bütçelerinde evrişimli U-Net eşit FLOP düzeyinde DiT'yi geride bırakırken, adım başına hesaplama büyüdükçe DiT daha dik bir iyileşme eğimi sergiler.

<!--en:2294243a-->
## Alıştırmalar

<!--en:59096950-->
1. **Gizillerin ölçeği.** Doğrusal yol veriyi birim varyanslı gürültüyle karıştırır.
    1. Her gizil değerin bir yerine $\varsigma$ standart sapmasına sahip olduğunu varsayalım. $t$ anındaki sinyal-gürültü oranının $\varsigma^2 (1 - t)^2 / t^2$ olduğunu, dolayısıyla log-SNR değerinin her zaman anında $\log \varsigma^2$ kadar kaydığını gösterin.
    1. $\varsigma = 5$ olan bir gizil, $\varsigma = 1$ olan bir gizilin $t = \tfrac12$ anında sahip olduğu sinyal-gürültü oranına hangi zamanda ulaşır? Bu durumda birörnek çekilen eğitim zamanlarının ne kadarı sinyalin hâlâ gürültüye baskın olduğu bölgeye düşer?
    1. [code] Gizil U-Net modelini $c$ yerine $5c$ ile çarpılmış giziller üzerinde eğitin ve kodu çözülmüş FD değerini karşılaştırın. Sonucu çizelgenin çözünürlükle nasıl kaydığıyla ilişkilendirin (:numref:`subsec_diffusion-design-space-scales`).
   :exlabel:`ex_latent-scale-factor`

<!--en:cf232065-->
1. **Yüksek çözünürlükte belirteçler.** Stable Diffusion otokodlayıcısı $512 \times 512 \times 3$ boyutlu bir görüntüyü $64 \times 64 \times 4$ boyutuna eşler.
    1. Bir DiT gizil üzerinde boyutu 2 olan yamalarla ve pikseller üzerinde boyutu 16 olan yamalarla kaç belirteç görür? Bu iki durumda her belirteç kaç sayı taşır?
    1. $d$ genişliğindeki bir DiT bloğu yaklaşık $12 d^2$ ağırlığa sahiptir ve bir eğitim adımı dikkat hesabı dışında ağırlık ve belirteç başına yaklaşık altı FLOP harcar. Yama boyutu 2 olan giziller üzerinde 1152 genişlikli ve 28 derinlikli bir DiT için 256 boyutlu bir yığında tek bir eğitim adımının FLOP sayısını tahmin edin. Dikkat kısmı ne kadar büyüktür?
    1. Tahmini pikseller üzerinde yama boyutu 16 için tekrarlayın. Otokodlayıcı Transformer'ı adım maliyetinin ne kadarından, maliyeti konum sayısıyla büyüyen bir U-Net'i ise ne kadarından kurtarır?
   :exlabel:`ex_latent-compression-arithmetic`

<!--en:2883ca35-->
1. [code] **Otokodlayıcının genişliği ve ağırlığı.** Oran ve KL ağırlığı otokodlayıcının iki temel ayarıdır.
    1. 2, 4 ve 8 gizil kanallı otokodlayıcılar eğitin; her birinin geri çatım FD değerini ve her biri üzerinde eğitilmiş bir gizil U-Net'in kodu çözülmüş FD değerini bildirin. İki sayıdan hangisi daha çok hareket eder ve gizil büyüdükçe aralarındaki fark kapanır mı? Bu sonuç Stable Diffusion otokodlayıcısının dört kanalı ile daha sonraki modellerin 16 veya daha fazla kanalı hakkında ne düşündürür?
    1. Bu bölümün sarsılmış gizil testini $\beta \in \{0, 10^{-2}\}$ değerlerine genişletin ve gizil standart sapmasını, kodlayıcının standart sapmasını ve aşırı basıklığı da yazdırın. $\beta = 0$ değerinde gizillerin ölçeğini bire bağlayan hiçbir terim yoktur. Buna rağmen $c$ ölçek çarpanı onları neden kullanılabilir kılar?
    1. Yeni iki otokodlayıcının her ikisi üzerinde de gizil U-Net'ler eğitin. Metindeki daha küçük KL ağırlığının daha iyi örnekler verdiği sıralama $\beta = 0$ değerine kadar devam ediyor mu?
   :exlabel:`ex_latent-bottleneck`

<!--en:4a9dd609-->
1. [code] **Neden sıfırdan başlanır?** `d2l.DiTBlock` ve `d2l.DiT` içindeki `ada` katmanlarının sıfır ilklemesini çerçevenin varsayılan ilklemesiyle değiştirin.
    1. Her iki ilkleme için de eğitilmemiş ağın çıktısının büyüklüğünü yazdırın.
    1. Her iki DiT-M modelini 2000 güncelleme boyunca eğitin ve kayıplarını çizin. Aradaki farkı ilklemedeki birim dönüşüm özelliği üzerinden açıklayın.
   :exlabel:`ex_latent-zero-gate`

<!--en:8b81a146-->
1. **Bir tablo araması olarak çapraz dikkat.** $\mathbf{Y} \in \mathbb{R}^{m \times d}$ görüntü belirteçleri $\mathbf{X} \in \mathbb{R}^{n \times d}$ altyazı belirteçlerini sorgular: sorgular $\mathbf{Q} = \mathbf{Y}\mathbf{W}_q$, anahtarlar $\mathbf{K} = \mathbf{X}\mathbf{W}_k$, değerler $\mathbf{V} = \mathbf{X}\mathbf{W}_v$ biçimindedir ve katman $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$ çıktısını üretir.
    1. Her görüntü konumunun altyazının değer vektörlerinin dışbükey bir birleşimini aldığını gösterin. Tek belirteçli boş bir altyazıyla her konumun aynı vektörü aldığını, böylece kılavuzlamanın koşulsuz tahmininin çapraz dikkati öğrenilmiş sabit bir kaydırma olarak gördüğünü gösterin.
    1. Değerlerin bunun yerine görüntüden, yani $\mathbf{V} = \mathbf{Y}\mathbf{W}_v$ olarak hesaplandığını varsayalım. $m \neq n$ olduğunda şekillerde ne ters gider ve $m = n$ olduğunda böyle bir katman ne hesaplar?
    1. Çapraz dikkatte altyazının anahtarları ve değerleri $\mathbf{x}_t$ durumuna bağlı değildir; çok kipli bir DiT'de ise altyazı belirteçleri her blokta görüntü belirteçleriyle güncellenir. 77 belirteçli bir altyazı, 1024 görüntü belirteci ve kılavuzlamalı 50 adım için çapraz dikkatli bir model altyazı tarafındaki hangi hesaplamaları örnek başına bir kez yapabilir ve çok kipli bir DiT'nin belirteç hesaplamalarının ne kadarı altyazıya aittir?

    *(b) şıkkı CMU 10-423/623, [Generative AI](https://www.cs.cmu.edu/~mgormley/courses/10423/), Ödev 4, Soru 2.3 (Bahar 2026) kaynağından uyarlanmıştır.*
   :exlabel:`ex_latent-cross-attention`

<!--en:52bc1f44-->
1. [code] **Büyük yamalar ve temiz görüntü hedefi.** ● `DiT` modelini 16 belirtecinin her biri 49 piksel değeri taşıyacak biçimde `patch_size=7` ile pikseller üzerinde tek başlıklı 32 genişlikte ve 256 genişlikte her biri 10 000 güncelleme boyunca eğitin. Aynı hız kaybı altında her genişliğe iki çıktı parametrelemesi verin: ağ doğrudan hızı üretir ya da $\hat{\mathbf{x}}_0$ üretir ve hız, $t$ alttan $0.05$ değerinde kırpılmak üzere $(\mathbf{x}_t - \hat{\mathbf{x}}_0)/t$ olarak oluşturulur.
    1. Dört modelin FD değerlerini $2 \times 2$ boyutlu bir tabloda bildirin.
    1. Bir belirtecin ağın kanal sayısından daha fazla değer taşıdığı 32 genişlikte temiz görüntü çıktısı yardımcı olur mu ve 256 genişlikte aradaki fark kapanır mı?
    1. Sonucu :numref:`sec_diffusion-design-space` argümanıyla açıklayın: bir görüntü piksel sayısından çok daha düşük boyutlu bir kümenin yakınında yatarken gürültü her boyutu doldurur. Bulgularınızı :citet:`Li.He.2026` sonucuyla karşılaştırın.
   :exlabel:`ex_latent-large-patches`

<!--en:babfd9db-->
[Tartışmalar](https://d2l.discourse.group/t/36892)

<!--en:74e0d6a5-->
Gizil Difüzyon ve Difüzyon Transformer'ları (DiT)<br>**algısal sıkıştırma (VAE) · oran-bozulma-modellenebilirlik · gizil yeniden ölçekleme · yama belirteçleri ve adaLN-Zero · U-Net ve DiT ölçeklemesi**

<!--en:06d6c5fe-->
::: {.slide title="Piksel Uzayında Difüzyon Neden Hesaplama Duvarına Çarpar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:71e64ad8-->
- **İkinci ve dördüncü dereceden uzamsal ölçekleme:** $512 \times 512 \times 3$ boyutlu bir görüntü $786{,}432$ değer içerir ($28 \times 28$ boyutundan $1{,}000\times$ fazla); özdikkat $50$ örnekleme adımının tamamında $(HW)^2$ ile ölçeklenir.

<!--en:69aae63c-->
- **Algılanamayan yüksek frekanslı bitler:** Çoğu piksel boyutu insan izleyicilerin neredeyse hiç fark etmediği ince tanecikleri taşır.

<!--en:b407520e-->
- **İki çığır açıcı adım:** Algısal bir otokodlayıcıyla gizillere sıkıştırın (Rombach vd., 2022) ve U-Net yerine yama belirteçli difüzyon Transformer'ları koyun (Peebles ve Xie, 2023).

<!--en:ed6a8906-->
::: {.slide title="Algısal Sıkıştırma ve Anlamsal Sıkıştırma"}

<!--en:fc943e9d-->
[Gizil Difüzyon Hattı]{.kicker}

<!--en:1d75dc3c-->
Gizil difüzyon görüntü üretimini dondurulmuş bir **algısal otokodlayıcı** $(\mathcal{E}, \mathcal{D})$ ile $\mathbf{z}_0 = \mathcal{E}(\mathbf{x}_0)$ üzerinde eğitilen bir **gizil difüzyon modeline** ayırır:

<!--en:69a89b46-->
- **Uzamsal sıkıştırma oranları:**
  - *Fashion-MNIST kıyaslamamız:* $28 \times 28 \times 1$ ($784$ piksel) $\to$ $7 \times 7 \times 4$ ($196$ gizil, $4\times$ sıkıştırma, $16\times$ daha az uzamsal konum).
  - *Stable Diffusion:* $512 \times 512 \times 3$ ($786{,}432$ değer) $\to$ $64 \times 64 \times 4$ ($16{,}384$ gizil, **$48\times$ sıkıştırma**, $64\times$ daha az uzamsal konum).

<!--en:1291462e-->
- **Üç yönlü ödünleşim (Dieleman, 2025):**
  - **Oran:** Gizil boyutların sayısı ($196$).
  - **Bozulma:** $\mathcal{D}(\mathcal{E}(\mathbf{x}_0))$ kod çözücüsünün $\mathbf{x}_0$ karşısındaki geri çatım kaybı.
  - **Modellenebilirlik:** Difüzyon modelinin gizil dağılımı ne kadar kolay öğrendiği.

<!--en:d14041c3-->
::: {.slide title="Otokodlayıcı Gizil Uzayının Düzenlileştirilmesi"}

<!--en:52b08bb2-->
[Yalın Otokodlayıcılar Difüzyonda Neden Başarısız Olur?]{.kicker}

<!--en:9621ce66-->
- **Difüzyona uygun giziller için üç koşul:** (1) $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ ile eşleşen birim ölçek, (2) ağır kuyruklu aykırı değerlerin olmaması ve (3) $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$ sayesinde düzgün bir kod çözme manifoldu.

<!--en:30d38158-->
- **Hafif KL ağırlıklandırması ($\beta = 10^{-4}$):** Keskin geri çatımları korurken ölçeği $1$ yakınında sabitler ve kodlayıcı gürültüsünün sıfıra çökmesini ($s_j \to 0$) önler.

<!--en:9638303a-->
::: {.slide title="KL-Düzenlileştirmeli Otokodlayıcının Gerçekleştirimi" only="pytorch"}

<!--en:b6fd9d82-->
[Artık Evrişimli Kodlayıcı ve Kod Çözücü]{.kicker}

<!--en:80aa98bc-->
`Autoencoder` sınıfımız $28 \times 28 \times 1 \to 14 \times 14 \to 7 \times 7 \times 8$ aşağı örneklemesi yapar ($4$ ortalama ve $4$ kırpılmış log-varyans kanalına ayrılır) ve kod çözücüde bu hiyerarşiyi tersine yansıtır:

<!--en:35f34d55-->
::: {.slide title="KL-Düzenlileştirmeli Otokodlayıcının Gerçekleştirimi" only="jax"}

<!--en:b6fd9d82-2-->
[Artık Evrişimli Kodlayıcı ve Kod Çözücü]{.kicker}

<!--en:80aa98bc-2-->
`Autoencoder` sınıfımız $28 \times 28 \times 1 \to 14 \times 14 \to 7 \times 7 \times 8$ aşağı örneklemesi yapar ($4$ ortalama ve $4$ kırpılmış log-varyans kanalına ayrılır) ve kod çözücüde bu hiyerarşiyi tersine yansıtır:

<!--en:83ebf44d-->
::: {.slide title="Otokodlayıcı Geri Çatımları ve Bozulma Referansı"}

<!--en:b8fc1ea1-->
[Fashion-MNIST Üzerinde Geri Çatım Kalitesinin Ölçülmesi]{.kicker}

<!--en:0147e25e-->
Artık evrişimli `Autoencoder` ağı ($2.4\text{M}$ parametre) $\beta = 10^{-4}$ ağırlığında kosinüs sönümlü $20{,}000$ Adam güncellemesi boyunca eğitilir ve $5{,}000$ test geri çatımı $5{,}000$ görüntülük gerçek-gerçek FD tabanına ($0.17$) karşı puanlanır:

<!--en:0a8301ac-->
**Geri çatım referansı ($\mathrm{FD} \approx 0.65$–$0.80$):** Bir gizil difüzyon modeli kodlayıcının tam gizil dağılımını üretseydi, örneklerinin kodunu çözmek bu geri çatım FD değerini verirdi.

<!--en:21be4406-->
::: {.slide title="Gizil Ölçek ve Kuyruk Basıklığının Kalibrasyonu"}

<!--en:b0a9ba84-->
[Birim Varyanslı Gürültü Çizelgesiyle Eşleşme]{.kicker}

<!--en:cabf546c-->
- **Zorunlu $c = 1/\mathrm{std}(\mathbf{z})$ ölçek çarpanı:** Standart sapması $\varsigma$ olan ölçeklenmemiş giziller log-SNR değerini $+\log \varsigma^2$ kadar kaydırır (Stable Diffusion'daki $\varsigma \approx 5.5$, $+3.4\text{ nat}$ kaymayı önlemek için $c = 0.18215$ kullanır).

<!--en:44b2f62c-->
- **Alt-Gauss kuyruklar:** Aşırı basıklığın $\le 0$ çıkması KL cezasının ağır kuyruklu aykırı değerleri ortadan kaldırdığını doğrular.

<!--en:8554a7bc-->
::: {.slide title="Piksel U-Net ve Gizil U-Net: Kalite ve FLOP Karşılaştırması"}

<!--en:2c554576-->
[Gizil Uzayda Özdeş Akış Eşleştirmenin Çalıştırılması]{.kicker}

<!--en:d005019c-->
Yeniden ölçeklenmiş $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi) \in \mathbb{R}^{4 \times 7 \times 7}$ gizilleriyle $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{z}_t, t) - (\boldsymbol\epsilon - \mathbf{z}_0)\|^2$ hız regresyon kaybı ve 50 adımlı Euler ODE örnekleyicisi hiç değişmeden çalışır:

<!--en:ba370568-->
- **Adım başına $>13\times$ hesaplama azalması:** Gizil U-Net ($7 \times 7$ girdi) eğitim adımı başına yalnızca **$\approx 12$–$15\text{ GFLOP}$** gerektirirken piksel U-Net ($28 \times 28$ girdi) **$\approx 200\text{ GFLOP}$** gerektirir.

<!--en:8df8678b-->
- **$28 \times 28$ düzeyinde modellenebilirlik farkı:** Kodu çözülmüş gizil örnekler, piksel U-Net için $\approx 1.5$ ve otokodlayıcı geri çatımları için $\approx 0.7$ olan değerlere karşılık $\mathrm{FD} \approx 2.0$–$2.2$ puanı alır.

<!--en:bbed38e7-->
::: {.slide title="Gizil Farkın Tanısı: Kod Çözücü mü Difüzyon Hatası mı?"}

<!--en:61ec7853-->
[10× Daha Güçlü KL Ağırlığının (β = 10⁻³) Sınanması]{.kicker}

<!--en:e1b3f5d6-->
Geri çatımlar $\approx 0.7$ puan alırken kodu çözülmüş gizil difüzyon örnekleri neden $\mathrm{FD} \approx 2.0$ puanı alır? $10\times$ daha yüksek KL ağırlığına ($\beta = 10^{-3}$) sahip ikinci bir `ae_10` otokodlayıcısı eğitilerek birbiriyle yarışan iki hipotez sınanır:

<!--en:654a0d37-->
- **Hipotez A: Kod çözücü toleranssızlığı:** $\beta = 10^{-4}$ düzeyinde kodlayıcı kodları yalnızca $\mathbf{s}/\mathrm{std}(\boldsymbol\mu) \approx 3\%$ oranında bulanıklaştırır; dolayısıyla kod çözücü difüzyon modelinin ürettiği manifolddan hafifçe sapmış gizilleri bozuyor olabilir.

<!--en:376d8efb-->
- **Hipotez B: Gizil difüzyon modelleme hatası:** Bizzat difüzyon U-Net modeli sıkıştırılmış $7 \times 7 \times 4$ gizil kodu üzerinde büyük dağılımsal hatalar yapıyor olabilir.

<!--en:f248b576-->
::: {.slide title="Sarsım Toleransı ve Uçtan Uca Örnek Kalitesi"}

<!--en:822f9bb4-->
[Dieleman Modellenebilirlik Ödünleşimi İş Başında]{.kicker}

<!--en:7bb97652-->
Her otokodlayıcının gizilleri üzerinde ikişer gizil U-Net (10 ve 11 numaralı tohumlar) eğitmek farkı hangi hipotezin doğurduğunu kesinleştirir:

<!--en:2bf3e612-->
- **$\beta = 10^{-3}$ kod çözücüyü rastgele gürültüye toleranslı kılar:** Gerçek test gizillerine $\sigma = 0.5$ Gauss gürültüsü eklemek `ae_10` modelini yalnızca $\mathrm{FD} \approx 1.3$ düzeyine düşürür (oysa $\beta = 10^{-4}$ kod çözücüsü $\mathrm{FD} > 3.0$ üzerine fırlar).

<!--en:b866529e-->
- **Buna rağmen $\beta = 10^{-3}$ *daha kötü* uçtan uca difüzyon örnekleri verir ($2.1$ karşısında $\mathrm{FD} \approx 2.7$):** `ae_10` üzerindeki $50\%$ rastgele gizil sarsımı yalnızca $1.3$ FD tutarken eğitilmiş gizil U-Net modelleri yaklaşık $2.7$ puan aldığından, fark kod çözücü kırılganlığı değil **gizil difüzyon modelleme hatasıdır**.

<!--en:aac03969-->
- **Temel çıkarım:** Geri çatımların keskin ve gizil kanalların kolay modellenir kalması için otokodlayıcı KL ağırlığını hafif tutun ($\beta = 10^{-4}$).

<!--en:57c617a3-->
::: {.slide title="Difüzyon Transformer'ları (DiT): Görüntüleri Yamalama"}

<!--en:8a135cce-->
[Evrişimlerin Yerine Dizi Dikkatinin Konulması]{.kicker}

<!--en:7d317e6c-->
- **Yama belirteçlemesi (`PatchEmbedding`):** Adım aralığı $p$ olan $p \times p$ boyutlu bir evrişim, $H \times W \times C$ girdisini $d$ boyutlu $L = (H/p)(W/p)$ belirtece böler ($p = 4$ ile $28 \times 28$ pikseller veya $p = 1$ ile $7 \times 7$ giziller için $L = 49$).

<!--en:5729466a-->
- **$p$ ile belirlenen karesel dikkat:** Özdikkat $L^2 = (HW/p^2)^2$ ile ölçeklenir ($28 \times 28$ pikselde $p = 1$, $p = 4$ seçimine göre $256\times$ daha fazla dikkat FLOP maliyeti doğurur).

<!--en:41441b5d-->
- **Doğrusal yama birleştirme başlığı:** Her belirteci $\mathbb{R}^d \to \mathbb{R}^{p^2 C}$ uzayına izdüşürür ve yeniden $(H, W, C)$ biçimine şekillendirir.

<!--en:0fbf0bc5-->
::: {.slide title="adaLN-Zero ile Transformer Koşullaması"}

<!--en:e48edd75-->
[Sıfır İlklemeli Kapılara Sahip Uyarlamalı Katman Normalleştirmesi]{.kicker}

<!--en:3532f00a-->
$t$ zamanı ve $y$ sınıf etiketi her Transformer bloğunu nasıl yönlendirmelidir? Peebles ve Xie (2023), **sıfır ilklemeli kapılara sahip uyarlamalı katman normalleştirmesinin (`adaLN-Zero`)** çapraz dikkati ve belirteç eklemeyi geride bıraktığını bulmuştur:

<!--en:423d4fee-->
- **Blok başına altı modülasyon vektörü:** $\mathrm{SiLU}(\mathbf{c})$ üzerindeki doğrusal bir katman tüm $L$ belirteç arasında paylaşılan $(\mathbf{b}_1, \mathbf{a}_1, \mathbf{g}_1, \mathbf{b}_2, \mathbf{a}_2, \mathbf{g}_2) \in \mathbb{R}^{6d}$ vektörlerini üretir.

<!--en:c1659b5b-->
- **Birim dönüşüm ilklemesi (`Zero`):** `ada` doğrusal katmanlarını ve son çıktı izdüşümünü **sıfıra** ilklemek $\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$ yapar; böylece her blok başlangıçta tam birim dönüşüm olur ve eğitilmemiş ağ her yerde $\mathbf{0}$ üretir.

<!--en:8d50322e-->
::: {.slide title="adaLN-Zero ile DiTBlock Gerçekleştirimi"}

<!--en:4ec82074-->
[Sıfır İlklemeli Modülasyonla ViTBlock Genişletmesi]{.kicker}

<!--en:92d2889c-->
`DiTBlock`, `LayerNorm` katmanının yerleşik afin parametrelerini devre dışı bırakır ve `c` koşul vektöründen `(shift1, scale1, gate1, shift2, scale2, gate2)` olmak üzere altı modülasyon vektörü tahmin eder:

<!--en:79db20af-->
::: {.slide title="Metin Koşullaması: Çapraz Dikkat ve Çok Kipli DiT"}

<!--en:398b9960-->
[Değişken Uzunluklu Belirteç Dizilerine Koşullama]{.kicker}

<!--en:396204d2-->
- **Çapraz dikkat araması (Rombach vd., 2022):** Görüntü belirteçleri $\mathbf{Q}$ sorgularını, dondurulmuş metin gömmeleri ise $\mathbf{K}, \mathbf{V}$ anahtar ve değerlerini sağlar (50 adımlı örnekleme döngüsünün dışında istem başına bir kez önceden hesaplanır).

<!--en:559a431e-->
- **Ortak çok kipli DiT (MM-DiT; Esser vd., 2024):** Her blokta çift yönlü özdikkat için $m$ görüntü ve $n$ metin belirtecini $m + n$ uzunluğunda tek bir dizide birleştirir.

<!--en:a8b2540f-->
::: {.slide title="DiT Şekillerinin, Parametrelerinin ve Sıfır İlklemesinin Doğrulanması"}

<!--en:53a01b93-->
[Evrişimlerde ve Transformer Modellerinde Ağırlık Yeniden Kullanımı]{.kicker}

<!--en:9c1ed749-->
6 bloklu, 256 genişlikli `DiT` (`patch_size = 4`, $4$ başlık) ağımızdan $8$ görüntülük bir yığın geçirmek belirteç şekillerini ve tam sıfır ilklemesini doğrular:

<!--en:b3a95bd7-->
- **Benzer FLOP düzeyinde DiT-M neden U-Net'ten ($1.20\text{M}$) $6\times$ fazla parametreye ($7.39\text{M}$) sahiptir?** Tam çözünürlüklü U-Net evrişimleri küçücük bir $3 \times 3$ çekirdeği $28 \times 28 = 784$ uzamsal konum boyunca yeniden kullanırken, DiT büyük $d \times 4d$ yoğun matrisleri yalnızca $L = 49$ yama belirtecine uygular.

<!--en:770691a6-->
::: {.slide title="Ölçekleme Karşılaştırması: Piksel Difüzyonunda U-Net ve DiT"}

<!--en:9edbf7d9-->
[Fashion-MNIST Üzerinde Parametreler ve Adım Başına GFLOP]{.kicker}

<!--en:670991ae-->
İki Transformer boyutu (`DiT-S`: genişlik 128, derinlik 4; `DiT-M`: genişlik 256, derinlik 6) ve iki U-Net genişliği (`ch = 32` ve `ch = 64`) her biri iki tohum üzerinden $20{,}000$ güncellemeyle pikseller üzerinde eğitilir:

<!--en:604d1fe0-->
- **Küçük ölçekte evrişimli tümevarımsal yanlılık kazanır:** `DiT-S` ($1.26\text{M}$ parametre), parametre sayısında `U-Net 64` ($1.20\text{M}$ parametre) ile eşleşir ama **$3\times$ daha yüksek FD** alır ($1.5$ karşısında $\approx 4.7$).

<!--en:245fa1af-->
- **DiT için daha dik hesaplama ölçekleme eğimi:** DiT hesaplamasını $5.8\times$ büyütmek FD değerini **$2.7\times$** düşürürken ($4.7 \to 1.8$), U-Net hesaplamasını $4\times$ büyütmek FD değerini **$1.65\times$** düşürür ($2.5 \to 1.5$).

<!--en:9c1b06dd-->
::: {.slide title="Omurgalar ve Ölçekler Boyunca Örneklerin Görselleştirilmesi"}

<!--en:9f804295-->
[DiT-S, DiT-M, U-Net 32 ve U-Net 64 Karşılaştırması]{.kicker}

<!--en:60d6d44f-->
Dört piksel modelinin tümünde aynı başlangıç gürültüsünden üretilen sekiz örnek, ODE yörüngelerinin hizalandığını gösterir:

<!--en:728a8c96-->
- **Paylaşılan ODE gönderimi:** Hemen her sütunda her iki DiT ve her iki U-Net aynı başlangıç gürültüsünü aynı giysiye ve duruşa eşler: dördü de aynı olasılık akışı ODE'sine yaklaşır.

<!--en:440f6e4f-->
- **İnsan gözü neden FD ölçütüne ihtiyaç duyar?** 8 küçük görüntü satır 1 (`DiT-S`, $\mathrm{FD} \approx 4.7$) ile satır 4 (`U-Net 64`, $\mathrm{FD} \approx 1.5$) arasında görsel olarak benzer görünse de, $5{,}000$ örnek üzerindeki FD ince kenar bozulmalarını ve kovaryans kaymasını yakalar.

<!--en:6845be1f-->
::: {.slide title="Giziller ve Transformer Modellerinin Birleştirilmesi: Hangisi Ne Zaman Kazanır?" layout="tight"}

<!--en:f15aef4a-->
[Mimari Karar Matrisi]{.kicker}

<!--en:b69861f9-->
- **Düşük çözünürlük ($\le 64^2$):** **Piksel U-Net** kullanın; piksel FLOP maliyeti düşüktür ve otokodlayıcı modellenebilirlik farkından kaçınır ($2.0$ karşısında $\mathrm{FD} \approx 1.5$).

<!--en:8e1e9424-->
- **Büyük ölçekte yüksek çözünürlük ($512^2+$):** **Gizil DiT ($p=2$)** kullanın; uzamsal konumları $64\times$ azaltırken Transformer belirteçleri GFLOP ile temiz biçimde ölçeklenir.

<!--en:70b94762-->
- **Büyük yamalı piksel DiT modelleri (Li ve He, 2026):** Yüksek boyutlu dik gürültüyü dışarı izdüşürmek için doğrudan temiz $\hat{\mathbf{x}}_0$ tahmin edin.

<!--en:8c44d4c2-->
::: {.slide title="Giziller ve Transformer Modellerinin Birleştirilmesi: Hangisi Ne Zaman Kazanır? (Kod)" layout="tight"}

<!--en:f15aef4a-2-->
[Mimari Karar Matrisi]{.kicker}

<!--en:0d017295-->
::: {.slide title="Kavram Kontrolü: Gizil Ölçekleme, adaLN-Zero ve Belirteçler"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:560552b6-->
Gizil difüzyon otokodlayıcıları ve difüzyon Transformer'ları anlayışınızı sınayın:

<!--en:14ca7d79-->
1. **Stable Diffusion $0.18215$ ölçek çarpanı:** Stable Diffusion birim varyanslı Gauss gürültüsü eklemeden önce otokodlayıcı gizillerini $c = 0.18215$ ile çarpar. Ham gizil standart sapması $\varsigma$ neydi ve $c$ çarpanını atlamak $\lambda_t$ log-SNR değerini kaç nat kaydırırdı?

<!--en:3ef0e43b-->
2. **DiT içinde kısmi sıfır ilklemesi:** Her `DiTBlock` içindeki `ada` kapısının ve son normalleştirme modülasyonunun sıfırdan başladığını, *ancak* son doğrusal çıktı katmanı `self.out` için standart rastgele ilkleme kullanıldığını varsayalım. Eğitilmemiş DiT $t$ anında ne çıktı üretir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:80cf7ccb-->
1. Ham gizil standart sapması $\varsigma = 1 / 0.18215 \approx \mathbf{5.49}$ idi (varyans $\varsigma^2 \approx 30.1$). $c$ çarpanını atlamak sinyal varyansını her $t$ anında $30\times$ şişirir ve $\lambda_t$ değerini $+\log(30.1) \approx \mathbf{+3.4\text{ nats}}$ yukarı kaydırır.

<!--en:d5a47a12-->
2. Her `DiTBlock` tam birim dönüşümü hesaplar ($\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$); bu nedenle ağ `self.out(self.ln(patch(x) + pos))` çıktısını, yani normalleştirilmiş girdi yamalarının **$t$ zamanından tümüyle bağımsız** ve **sıfırdan farklı** doğrusal bir izdüşümünü üretir.

<!--en:a993a288-->
::: {.slide title="Kavram Kontrolü: Gizil Ölçekleme, adaLN-Zero ve Belirteçler (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:e5b470e9-->
3. **$1024 \times 1024$ çözünürlükte belirteç sayısı ve dikkat ölçeklemesi:** $8\times$ aşağı örneklemeli bir otokodlayıcı ve $2 \times 2$ boyutlu gizil yamalar ($p = 2$) kullanıldığında, bir DiT $512 \times 512$ çözünürlüğe kıyasla $1024 \times 1024$ boyutlu bir görüntüde kaç $L$ belirteci işler ve özdikkat maliyeti hangi çarpanla artar?

<!--en:23db34b8-->
**Yanıt:**

<!--en:cf736bda-->
3. Gizil ızgara $128 \times 128 \times 4$ boyutundadır; dolayısıyla $p = 2$, $L = 64^2 = \mathbf{4{,}096\text{ tokens}}$ üretir ($512^2$ düzeyindeki $1{,}024$ belirtecin $4\times$ katı) ve karesel $O(L^2)$ özdikkat maliyetini **$16\times$** artırır.

<!--en:aa6b5dac-->
::: {.slide title="Özet: Gizil Difüzyon ve Transformer Omurgaları"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:32bcc062-->
| Bileşen / kavram | Matematiksel / mimari biçim | §{sec_diffusion-latent} içindeki ampirik bulgu | Tasarım önerisi |

<!--en:5d245b9b-->
| **Algısal otokodlayıcı** | $\frac{1}{d}\|\mathbf{x} - \hat{\mathbf{x}}\|^2 + \frac{\beta}{d_z}D_{\mathrm{KL}}(\mathcal{N}(\boldsymbol\mu, \mathbf{s}^2) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I}))$ | $\beta = 10^{-4}$ ile $\mathrm{FD}_{\textrm{rec}} \approx 0.7$, basıklık $\le 0$ | Modellenebilirliği korumak için KL ağırlığını hafif tutun ($\beta \approx 10^{-4}$) |

<!--en:1df2d269-->
| **Gizil yeniden ölçekleme** | $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi), \quad c = 1 / \mathrm{std}(\mathbf{z})$ | Burada $c \approx 1.05$ (Stable Diffusion içinde $c = 0.18215$) | Gizil sinyal varyansının birim $\boldsymbol\epsilon$ gürültüsüyle eşleşmesi için zorunlu |

<!--en:8ff1bbb8-->
| **Gizil U-Net ($7 \times 7 \times 4$)** | $\mathbf{z}_t$ üzerinde standart hız akış eşleştirmesi | Adım hesaplamasını **$13\text{--}17\times$** azaltır ($200 \to 12\text{ GFLOP}$) | Yüksek çözünürlüklü ($512^2+$) evrişimli modeller için vazgeçilmez |

<!--en:760381f0-->
| **DiT yamalama** | Adım aralığı $p$ evrişim $\to L = (H/p)(W/p)$ belirteç | $p = 4$, $28 \times 28$ görüntüyü $L = 49$ belirtece eşler (her biri $16$ piksel) | Karesel $O(L^2)$ dikkati ile yama boyutunu dengeleyecek $p$ seçin |

<!--en:c0a32bca-->
| **`adaLN-Zero` modülasyonu** | $\mathbf{X} + \mathbf{g} \odot f\big(\mathrm{LN}(\mathbf{X}) \odot (\mathbf{1} + \mathbf{a}) + \mathbf{b}\big)$ | Eğitilmemiş çıktı özdeş $\mathbf{0}$ olur; derin DiT ağlarını kararlı kılar | Tüm koşullama kapılarını ve son çıktı katmanını sıfırla ilkleyin |

<!--en:0fbe1911-->
| **U-Net ve DiT ölçeklemesi** | Evrişimli hiyerarşi ile eşyönlü belirteçler | $\le 200\text{ GFLOP}$ düzeyinde U-Net kazanır; DiT daha dik eğime sahiptir | Küçük bütçelerde U-Net, hesaplama büyüdükçe DiT kullanın |
