<!--en:9804346c-->
# Bellek ve Hassasiyet

<!--en:1b1b676a-->
Önceki bölümler bir eğitim adımının ne kadar hızlı çalıştığını sordu; oysa GPU belleğine sığmayan bir adım hiç çalışamaz. Adam ile fp32 hassasiyetinde eğitilen 1 milyar parametreli GPT modelimiz parametre başına dört adet fp32 değeri (ağırlık, gradyanı ve Adam optimize edicisinin iki moment tahmini) saklayarak daha tek bir *belirteç* (token) okumadan 24 GiB kapasiteli RTX 4090 kartının $16N \approx 15.1$ GiB kadarını tüketir. Geriye kalan ~9 GiB alanı ise ileri geçişin geri yayılım için sakladığı ve belirteç başına birkaç megabayt tutan *aktivasyonları* barındırmalıdır. Sonuç olarak karta 1024 belirteçlik yalnızca iki veya üç dizi sığar; buna karşılık büyük dil modelleri yarım milyondan birkaç milyona uzanan belirteçlik küresel yığınlar üzerinde eğitilir :cite:`brown2020language`.

<!--en:08d5b1b3-->
Bir eğitim adımının belleği, $N$ ile orantılı sabit bir parametre teriminden ve belirteç sayısı $n$ ile orantılı bir aktivasyon teriminden oluşur. Bu bölümde GPT modelimiz için her ikisini de sayıyor, sayımı ölçülen tepe bellekle doğruluyor ve aktivasyon terimi veya mikro yığın boyutu üzerinde etkili olan üç tekniği inceliyoruz: *karma hassasiyet* (16 bit ile hesaplama), *aktivasyon kontrol noktası* (aktivasyonları saklamak yerine geri geçiş sırasında yeniden hesaplama) ve *gradyan biriktirme* (büyük bir küresel yığını ardışık mikro yığınlara bölme). Bu üç teknikten hiçbiri $16N$ baytlık parametre durumunu küçültmez; bu durumu GPU'lar arasında bölmek :numref:`sec_sharding` konusudur.

<!--en:4706dd73-->
## Bir Eğitim Adımının Belleği

<!--en:85e21b5b-->
### Parametre Başına Bellek

<!--en:0858951e-->
Parametre belleği seçilen optimize ediciye bağlıdır: Yalın fp32 SGD bir ağırlık ve bir gradyan saklar (parametre başına 8 bayt), momentumlu SGD buna bir hız ekler (12 bayt) ve Adam iki moment tahmini saklar (**parametre başına 16 bayt**, :numref:`subsec_memory_during_training`). Karma hassasiyetli eğitim bu dördünü de fp32 biçiminde tutar ve adım sırasında ağırlıkların 16 bitlik bir kopyasını bulundurur (**parametre başına 18 bayt**).

<!--en:b0871f33-->
Referans modelimiz, genişliği $d = 2048$, baş sayısı 16, ön-normalleştirmeli SwiGLU blok sayısı $L = 18$, sözcük dağarcığı $V = 50{,}257$ olan ve öğrenilmiş konumsal gömmeler kullanan `d2l.GPT` (:numref:`sec_gpt`) modelidir. Her blok ~$12d^2 \approx 50$ milyon parametre barındırır (18 blok boyunca ~0.9B, ayrıca bağlı belirteç gömmesinde ~0.1B). Modeli yalnızca şekil tutan bir meta aygıt üzerinde incelemek, ağırlıklar için 4 GB bellek ayırmadan $N$ sayısını doğrular (:numref:`subsec_count_without_alloc`):

<!--en:f27a828b-->
### Belirteç Başına Bellek

<!--en:aa99f4a4-->
İleri geçiş sırasında katmanlar, geri geçişin ihtiyaç duyduğu ara aktivasyonları saklar; geri geçiş sırasında ise parametre gradyanları üretildikçe bu aktivasyonlar katman katman serbest bırakılır (:numref:`fig_memory_anatomy`). Dolayısıyla bellek kullanımı geri geçişin hemen başlangıcında tepe noktasına ulaşır.

<!--en:eb40a02d-->
![Adam ile bir eğitim adımının $4N$ bayt biriminden bellek kullanımı. Ağırlıklar ($4N$) ve Adam moment tahminleri ($8N$) tüm adım boyunca bellekte kalır. Aktivasyonlar ileri geçiş sırasında birikir ve geri geçiş sırasında gradyanlar ($4N$) ortaya çıkarken serbest bırakılır. Bellek, geri geçişin başlangıcında tepe noktasına ulaşır.](../img/mdl-perf-memory-anatomy.svg)

<!--en:88d1591a-->
Bir Transformer bloğunun geri yayılım için neleri saklayacağını üç kural belirler:

<!--en:106d41ae-->
1. Doğrusal bir $\mathbf{y} = \mathbf{W}\mathbf{x}$ katmanı kendi $\mathbf{x}$ girdisini saklar (çünkü $\nabla_{\mathbf{W}} = (\nabla_{\mathbf{y}})\mathbf{x}^\top$).

<!--en:ef0dbfb3-->
2. Eleman bazlı doğrusal olmayan bir $f$ dönüşümü girdisini veya çıktısını saklar.

<!--en:fd2cd25b-->
3. Eleman bazlı bir $\mathbf{p} \odot \mathbf{q}$ çarpımı her iki çarpanı da saklar.

<!--en:1a34f87a-->
Genişlik $d = 2048$ biriminden belirteç başına sayım yaptığımızda:

<!--en:6a22f190-->
* **Dikkat alt katmanı:** Dikkat öncesi RMSNorm kendi girdisini ($d$) saklar; QKV izdüşümü normalleştirilmiş çıktıyı ($d$) saklar; kaynaştırılmış nedensel dikkat $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ tensörlerini ($3d$) ve kendi çıktısını ($d$, ayrıca $T \times T$ puan matrisi yerine baş ve belirteç başına yalnızca skaler bir log-normalleştirici) saklar; çıktı izdüşümü ise dikkat çıktısını saklar (örtüşüyorsa $0$, başlar birleştirilirken kopyalanıyorsa $d$). Toplam: $6d\text{--}7d$.

<!--en:618cc827-->
* **SwiGLU FFN alt katmanı:** FFN öncesi RMSNorm kendi girdisini ($d$) saklar; kapı ve yukarı izdüşümler normalleştirilmiş çıktıyı ($d$) paylaşır; $\textrm{SiLU}(\mathbf{g})
  \odot \mathbf{u}$ ile aşağı izdüşüm ise $\mathbf{g}$ kapısını, etkinleştirilmiş $\textrm{SiLU}(\mathbf{g})$ kapısını, $\mathbf{u}$ yukarı izdüşümünü ve bunların çarpımını, yani genişliği toplamda $\tfrac{8}{3}d \approx 10.7d$ tutan dört vektörü saklar. Toplam: ~$12.7d$.

<!--en:0a944e88-->
Toplamda kaynaştırılmış tek bir blok, belirteç başına $18.7d\text{--}19.7d \approx \mathbf{20d}$ değer saklar ($d = 2048$ için fp32 biçiminde **160 KiB**; :citet:`Korthikanti.Casper.Lym.ea.2022` çalışmasındaki kapısız GPT-3 bloklarının $16d$ sayımıyla karşılaştırın). Kaynaştırılmış dikkat, $T \times T$ ağırlıklarını geri geçiş sırasında yonga içinde yeniden hesapladığından bu sayımdaki hiçbir terim $T$ dizi uzunluğuyla büyümez. Son olarak çapraz entropi kaybı belirteç başına $V = 50{,}257$ adet fp32 log-olasılık (**196 KiB**) saklar ki bu tek başına bütün bir Transformer bloğundan fazladır.

<!--en:8e38d508-->
Bu hesabı deneysel olarak doğrulamak için önce `gpt_loss` fonksiyonunun geri geçişi için tutulan tensör baytlarını toplayan `saved_bytes` fonksiyonunu tanımlıyoruz:

<!--en:af24509a-->
`saved_bytes` fonksiyonunu $b \in \{1, 2\}$ yığın boyutlarında 1 blokluk ve 2 blokluk GPT modelleri üzerinde değerlendiren `bytes_per_token`, tek bir Transformer bloğunun (`block`) belirteç başına marjinal aktivasyon belleğini gömmeler, çıktı başlığı ve kaybınkinden (`head`) ayırır:

<!--en:411b2c65-->
`scaled_dot_product_attention`, RMSNorm ve SiLU tekil kaynaştırılmış çekirdekler olarak çalıştığından PyTorch tam olarak kuramsal alt sınırı saklar: blok başına $18.7d$ değer (149 KiB) ve gömme, çıktı izdüşümü ile kayıp için 212 KiB.

<!--en:be07bff6-->
XLA derlemesinden önce `jax.vjp`, blok başına $29.0d$ değer (232 KiB) kaydeder; çünkü `nnx.RMSNorm` ve `jax.nn.silu`, ara dizileri ham VJP artıklarında kalan bileşik eleman bazlı ifadeler olarak yazılmıştır. Derlenmiş programın bunların tamamını tutup tutmadığı, aşağıda inceleyeceğimiz XLA bellek planının konusudur.

<!--en:0b255017-->
### Bellek Bütçesi

<!--en:7a2b720e-->
Parametre durumunu (gradyanlar mikro yığınlar boyunca kalıcı olduğunda $16N$ bayt) blok ve belirteç başına $a$ bayt ile gömme, çıktı başlığı ve kayıp için belirteç başına $a_\textrm{out}$ baytla birleştirdiğimizde $n$ belirteçlik adım bellek bütçesini elde ederiz:

<!--en:a6e49bce-->
24 GiB kapasiteli bir kart üzerindeki 18 blokluk GPT modelimiz için ($16N = 15.1$ GiB olup aktivasyonlara 8.9 GiB kalır) ham sayım şunu öngörür:

<!--en:da210c66-->
$La + a_\textrm{out} \approx 2.8$ MiB/belirteç (~3200 belirteç veya 1024 uzunluğunda 3 dizi).

<!--en:0ce8986b-->
$La + a_\textrm{out} \approx 4.3$ MiB/belirteç (~2100 belirteç veya 1024 uzunluğunda 2 dizi).

<!--en:61553658-->
### Ölçülen Tepe Bellek

<!--en:fe8cd518-->
Geri geçişin saklanan aktivasyonların üzerine geçici olarak ne kadar bellek ayırdığını görmek için GPT modelimizin 2 blokluk bir sürümünde 1024 ile 8192 belirteç arasında ağırlıkların üzerindeki tepe belleği ölçüyoruz.

<!--en:bc769094-->
Küçük boyutlarda sabit ek yükler hâlâ hissedilir. Bunlar ihmal edilebilir düzeye indiğinde tepe bellek belirteç sayısıyla doğru orantılı büyür ve sayımımızla karşılaştırılacak değer belirteç başına büyüme miktarıdır.

<!--en:ba423f7c-->
Ölçülen tepe bellek belirteç başına yaklaşık 905 KiB büyür; bu, saydığımız 511 KiB değerinden 393 KiB daha fazladır. Bu fazlalık geri geçişin en başında, tüm ileri geçiş aktivasyonları hâlâ bellekteyken ortaya çıkar: Çapraz entropi geri geçişi hem log-olasılıklara göre gradyanı hem de logitlere göre gradyanı bellekte somutlaştırır; bunlar belirteç başına $V = 50{,}257$ adet fp32 değerinden oluşan iki geçici tensördür (saklanan tensör sayımının üzerinde belirteç başına $8V \approx 393$ KiB).

<!--en:6bbad403-->
4096 ile 8192 belirteç arasında XLA'nın planladığı tepe bellek, belirteç başına yaklaşık 690 KiB büyür ki bu ham VJP sayımındaki 692 KiB ile aynıdır. Dolayısıyla derlenmiş program belirteç başına `jax.vjp` çağrısının kaydettiği kadar belleğe ihtiyaç duyar, kayıp katmanında ölçülebilir bir fazlalık oluşturmaz ve yapılan sayım doğrudan bütçe olarak kullanılabilir.

<!--en:aa013246-->
PyTorch bellek ayırıcı geçmişi API'sini kullanarak 4096 belirteç üzerindeki bir Adam adımının tüm bellek ayırma zaman çizelgesini görselleştirebiliriz:

<!--en:c11a5f45-->
`trace` kaydı boyunca işaretli bayt değişimlerini (`alloc` eksi `free_completed`) biriktirip `forward_end` ve `backward_end` noktalarına göre bölütlemek, adımın üç evresi boyunca canlı bellek yörüngesini çizer:

<!--en:9e9f3465-->
İz kaydı $12N$ seviyesinde (ağırlıklar ve iki Adam momenti) başlar, ileri geçiş sırasında bloklar boyunca doğrusal olarak tırmanır, logitlerde ve geri geçişin başlangıcında sıçrama yapar ve aktivasyonlar serbest bırakılıp gradyanlar ayrıldıkça basamak basamak aşağı iner.

<!--en:79bbe576-->
## Karma Hassasiyet

<!--en:cd8e49be-->
Karma hassasiyetli eğitim (:numref:`sec_numerics`); ana ağırlıkları, gradyanları, optimize edici momentlerini, normalleştirmeleri, artık akışı ve kaybı fp32 biçiminde tutarken matris çarpımlarını ve ara aktivasyonları 16 bitlik kayan nokta biçiminde (fp32 biçiminin 8 bitlik üs aralığını paylaştığından kayıp ölçekleme gerektirmeyen bf16 veya kayıp ölçeklemeli fp16, :numref:`subsec_loss_scaling`) çalıştırır.

<!--en:a4c55054-->
Bir bloğun normalleştirmelerine giren iki artık akış girdisi fp32 biçiminde (4 bayt) kalırken blok başına saklanan ~$20d$ değerin geri kalan 18 tanesi bf16 biçimine (2 bayt) düştüğünden bir bloğun saklanan aktivasyonları fp32 boyutunun yaklaşık $(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$ katına iner:

<!--en:1b9e8559-->
Tek bir blok, fp32 aktivasyon baytlarının $0.58\text{--}0.60$ katına geriler. Ancak adım sırasında ağırlıkların bf16 kopyalarını tutmak, sabit parametre belleğini $16N = 15.1$ GiB düzeyinden $18N = 17.0$ GiB düzeyine çıkararak aktivasyonlara yalnızca 7.0 GiB yer bırakır. Aktivasyon tasarrufu ile ek ağırlık kopyaları büyük ölçüde birbirini dengeler ve 24 GiB kapasiteli bir karttaki en yüksek belirteç kapasitesini yalnızca %15–27 artırır.

<!--en:e4019812-->
bf16 karma hassasiyetin asıl katkısı kapasiteden ziyade hızdır: RTX 4090 üzerinde bf16 Tensor Core birimleri 165 TFLOP/s hızında, yani tf32 ve fp32 için geçerli olan 82.6 TFLOP/s hızının iki katında çalışır. Tensor Core etkisini (skaler fp32 karşısında tf32) 16 bitlik işlenen etkisinden (tf32 karşısında bf16) ayırmak için 8192 genişliğinde hesaplama sınırlı üç katmanlı bir MLP'nin 2048 örneklik bir yığın üzerindeki tek bir SGD adımını kıyaslıyoruz ($1.1 \times 10^{12}$ FLOP/adım: 82.6 TFLOP/s hızında 13.3 ms ve 165 TFLOP/s hızında 6.7 ms çatı çizgisi alt sınırı, artı bant genişliği sınırlı SGD güncellemesi için ~1.3 ms).

<!--en:e44d74d0-->
Ardından MLP'nin ileri ve geri matris çarpımları için tam çarp-topla işlemlerini (`macs`) ve toplam `flops` sayısını hesaplıyor, her bir hassasiyet biçimini milisaniye ve TFLOP/s cinsinden kıyaslamak üzere `report` fonksiyonunu tanımlıyoruz:

<!--en:c8b05511-->
Şimdi `report` fonksiyonunu katı skaler
`'fp32'`, Tensor Core tabanlı
`'tf32'` ve karma hassasiyetli
`'bf16'` modlarında çalıştırıyoruz:

<!--en:6f1afe07-->
Skaler birimler üzerindeki gerçek fp32, her çarp-topla ve adres hesabı komut yayın yuvaları için yarıştığından 82.6 TFLOP/s tepe değerinin ~%60 kadarına ulaşır; Tensor Core birimleri üzerindeki tf32 aynı tepenin ~%90 düzeyine erişerek saklanan veri türlerini değiştirmeden adım süresini üçte bir oranında kısaltır. tf32 modundan bf16 moduna geçmek adımı $1.5\text{--}1.75\times$ daha hızlandırır (fp32 SGD güncellemesi ve ağırlık tür dönüşümleri küçülmediğinden $6.7 + 1.3 = 8.0$ ms alt sınır artı güncelleme süresine oldukça yaklaşır).

<!--en:bbf3745d-->
## Aktivasyon Kontrol Noktası

<!--en:ad36e6e4-->
Bir karta sığan belirteç sayısını katlamak için adımın daha az aktivasyon saklaması gerekir. *Aktivasyon kontrol noktası* (:numref:`subsec_activation_checkpointing`, :cite:`Chen.Xu.Zhang.ea.2016`), ileri geçiş sırasında her bir Transformer bloğunun yalnızca girdisini ($d$ adet fp32 değeri veya belirteç başına $4d$ bayt) saklar ve bloğun iç aktivasyonlarını geri geçiş sırasında her seferinde bir blok olacak biçimde yeniden hesaplar. Bu yöntem, $L$ blok boyunca belirteç başına tepe belleği $L a + a_\textrm{out} + \Delta$ düzeyinden en fazla şu değere indirmek karşılığında fazladan bir ileri geçiş (~%33 daha fazla hesaplama, yani belirteç başına $6N$ yerine $8N$ FLOP) harcar:

<!--en:7bc14ba6-->
Burada $a$ o anda yeniden hesaplanan tekil bloğun belleği, $\Delta$ ise ölçülen tepe değerin sayım üzerindeki fazlalığıdır (:numref:`subsec_mp-measuring`).

<!--en:02e06fd9-->
Blok bazlı kontrol noktasıyla 18 blok birlikte belirteç başına yalnızca $18 \times 8 = 144$ KiB (tek başına çıktı katmanı ve kayıptan bile daha az) saklar ve belirteç bütçesini üç kattan fazla artırarak 10 000–15 000 belirtece çıkarır. Kontrol noktası alma altında bf16 biçiminin gerçekte fp32 biçiminden *daha az* belirteç sığdırdığına dikkat edin: bf16 ağırlık kopyalarının getirdiği ek $2N$ bayt, (PyTorch içinde) daha büyük bir bf16 çıktı katmanı ve kayıpla birleştiğinde yeniden hesaplanan tekil bloktaki aktivasyon tasarrufuna ağır basar. Bu noktada belirteç başına belleğe çıktı logitleri ve çapraz entropi kaybı egemen olur; çıktı izdüşümü ile kaybı kendi kontrol noktası içinde belirteç parçaları halinde hesaplamak, yalnızca $2dV / (6N) \approx 3\%$ ek FLOP karşılığında bu darboğazı ortadan kaldırır (Alıştırma :exref:`ex_mp-chunked-loss`).

<!--en:3c1a4739-->
Blok bazlı kontrol noktasını iki adet 1024 belirteçlik diziyle 4 blokluk bir dizilim üzerinde ölçelim (dört blok girdisi ve son çıktı boyunca belirteç başına $5 \times 4d = 40$ KiB saklaması beklenir):

<!--en:05212c61-->
Kontrol noktası alma saklanan tensörleri tam öngörülen 40 KiB/belirteç düzeyine indirir, tepe aktivasyon belleğini önemli ölçüde azaltır ve adım süresini ~%25 uzatır (fazladan tek bir ileri geçişin %33 sınırının altında kalır). Bütün bir bloğu yeniden hesaplamak yerine *seçici yeniden hesaplama* :cite:`Korthikanti.Casper.Lym.ea.2022`, maliyetli matris çarpımı çıktılarını saklayıp yalnızca SwiGLU kapı çarpımı gibi ucuz eleman bazlı aktivasyonları yeniden hesaplar (Alıştırma :exref:`ex_mp-selective`).

<!--en:5e8834c9-->
## Gradyan Biriktirme

<!--en:1f014ea7-->
Daha fazla aktivasyon saklamadan yüz binlerce belirteçlik bir $B_\textrm{global} = m \, B_\textrm{micro}$ küresel yığınına ulaşmak için *gradyan biriktirme*, küresel yığını $m$ adet ardışık mikro yığına böler, bunların gradyanlarını biriktirir (her mikro yığının ortalama kaybını $m$ değerine bölerek) ve sonunda optimize ediciyi bir kez çalıştırır.

<!--en:4cb30a07-->
Gradyan biriktirme tek bir büyük yığınla aynı aritmetik işlemleri yapsa da ilkinden sonraki her mikro yığın mevcut gradyan biriktiricisini ve yeni gradyanı okuyup toplamlarını yazar ($12N$ bayt bellek trafiği); buna karşılık mikro yığının kendisi $n$ belirteç üzerinde $6Nn$ FLOP gerçekleştirir. Tepe hesaplama süresine kıyasla bu biriktirici trafiğinin maliyeti şöyledir:

<!--en:45e40acb-->
Burada $I^* = P/\beta$ sırt noktasıdır (:numref:`sec_perf_model`). tf32 ($I^* = 82$) ve $n = 1{,}024$ belirteçlik mikro yığınlar için bu ek yük, biriktirme yapan $m - 1$ mikro yığının her birinde ~%16 düzeyindedir; $n = 4{,}096$ belirteçte ise %4 seviyesine düşer.

<!--en:bf3c5453-->
2 blokluk GPT modelimiz üzerinde 4096 belirteci 1 yığın olarak işlemekle 1024 belirteçlik $m = 4$ mikro yığın halinde işlemek arasındaki hem sayısal eşdeğerliği hem de bellek ve süre ek yükünü doğruluyoruz:

<!--en:31bd2f6f-->
Ağırlıkların üzerindeki tepe bellek yaklaşık yarıya iner (çünkü $4N = 0.77$ GiB kalıcı gradyanlar mikro yığınlar boyunca ayrılmış kalırken aktivasyon belleği dörtte birine düşer) ve adım süresi biriktirici toplamaları ile daha küçük mikro yığınlardaki biraz daha düşük Tensor Core verimliliği nedeniyle %10–20 artar. Bu nedenle en uygun mikro yığın daima belleğe sığan en büyük mikro yığındır.

<!--en:e9e15d84-->
## Bellek Tekniği Seçimi

<!--en:f6230ec4-->
:numref:`tab_mp-techniques`, bellek tekniklerini her birini gerektiren belirtiye göre özetler.

<!--en:f18fdde4-->
:Belirtiye göre bellek teknikleri, :eqref:`eq_mp-budget` ile verilen bütçe üzerindeki etkileri ve maliyetleri.

<!--en:1f1ef127-->
| Belirti | Teknik | Belleğe etkisi | Maliyet |

<!--en:7dea8a7f-->
| Matris çarpımları adım süresine egemen | bf16 karma hassasiyet | Aktivasyonlar $\times 0.6$, ağırlık kopyaları için sabit durum $+2N$ | 8 bitlik anlamlı kısım yuvarlaması (fp16 ayrıca kayıp ölçekleme gerektirir) |

<!--en:e53d652a-->
| İşe yarar bir mikro yığın belleğe sığmıyor | Aktivasyon kontrol noktası | Blok başına saklanan aktivasyonlar $a$ yerine $4d$ bayt/belirteç | Fazladan bir ileri geçiş (~%25–33 daha fazla süre) |

<!--en:bb4dd239-->
| Çıktı katmanı ve kayıp belleğe egemen | Parçalı çapraz entropi kaybı | Her seferinde tek bir belirteç parçası için $a_\textrm{out}$ ve $\Delta$ | Çıktı izdüşümünden fazladan bir geçiş (~%3 FLOP) |

<!--en:a1b222f3-->
| Küresel yığın mikro yığın kapasitesini aşıyor | Gradyan biriktirme | Yok; küresel yığın $m$ kat büyür | $2I^*/n$ biriktirici trafiği; mikro yığın başına tekrarlanan ağırlık okumaları |

<!--en:c352707d-->
| $16N$ parametre durumu tek başına kartı dolduruyor | Ağırlıkları, gradyanları ve optimize edici durumunu parçalama (:numref:`sec_sharding`) | $k$ adet GPU'nun her birinde $16N/k$ | GPU'lar arası toplu iletişim |

<!--en:f5931152-->
Tek bir RTX 4090 üzerindeki 1 milyar parametreli GPT modelimizde bf16 karma hassasiyet, kontrol noktası alma olmadan 1024 belirteçlik iki veya üç diziyi sığdırır ve 256 mikro yığını biriktirmek 524 288 belirteçlik bir küresel yığına ulaşır. Ancak belirteç başına $6N$ FLOP hesabıyla tek bir küresel adım $3.2 \times 10^{15}$ FLOP gerektirir; bu da tek kartta adım başına en az 19 s veya 100 000 adım (52 milyar belirteç) için üç haftadan uzun süre demektir. Tek bir GPU, GPT modelimizin bir adımını bellekte tutabilir; fakat eğitimi tamamlamak birden çok GPU gerektirir (:numref:`sec_multi_gpu`).

<!--en:30ac03ff-->
## Özet

<!--en:6d3927bb-->
Eğitim adımı belleği sabit bir parametre terimi (fp32 Adam için $16N$ bayt, bf16 ağırlık kopyalarıyla $18N$ bayt) ile belirteç başına bir aktivasyon terimine ayrılır. Üç türev kuralı uyarınca (doğrusal katmanlar girdileri, eleman bazlı fonksiyonlar girdi veya çıktıları, çarpımlar her iki çarpanı tutar), kaynaştırılmış bir SwiGLU Transformer bloğu belirteç başına ~$20d$ değer saklar ve çapraz entropi kaybı $V$ adet log-olasılık tutar; tepe bellek, kayıp katmanındaki geri geçiş geçici tensörleri nedeniyle bu sayımı aşabildiğinden onu ayrıca ölçeriz. Karma hassasiyet toplam bellek kapasitesini neredeyse değiştirmeden Tensor Core birimleri üzerinde matris çarpımlarını hızlandırır; aktivasyon kontrol noktası ~%25 ek süre karşılığında yalnızca blok girdilerini (belirteç başına $4d$ bayt) saklar; gradyan biriktirme ise belleğe sığan mikro yığınlardan büyük küresel yığınlar oluşturarak $2I^*/n$ oranında bir biriktirici trafiği ekler.

<!--en:2294243a-->
## Alıştırmalar

<!--en:6a9ac8d8-->
1. **Tepe belleğin düştüğü yer.** :numref:`fig_memory_anatomy`, bir eğitim adımının tepe noktasını geri geçişin başlangıcına yerleştirir. Her katmanın parametrelerinin $w$ bayt kapladığı ve ileri geçişinin $a$ bayt aktivasyon sakladığı $n$ özdeş katmandan oluşan bir dizilimi ele alın. Geri geçiş başladığında hiçbir gradyanın bulunmadığını ve her katmanın geri geçişinin kendi $a$ baytlık aktivasyonunu serbest bırakıp $w$ baytlık parametre gradyanı ayırdığını varsayın.
    1. Geri geçiş $n$ katmanın $j$ tanesini işledikten sonra aktivasyonların ve gradyanların tuttuğu bayt miktarını yazın. Tepe noktasının $a > w$ olduğunda geri geçişin başında, $a < w$ olduğunda ise sonunda yer aldığını gösterin.
    1. GPT modelimizin bir bloğu ~$12d^2$ parametre barındırır ve belirteç başına ~$20d$ adet fp32 değeri saklar. Adım başına hangi belirteç sayısının üzerinde tepe nokta geri geçişin başlangıcında yer alır?
    1. $m$ mikro yığın üzerinde gradyan biriktirme yapılırken ilk mikro yığının gradyanları sonraki mikro yığınlar çalışırken ayrılmış kalır. Biriktirmeli durumdaki tepe belleği ve biriktirmenin tepe belleği tek bir tam yığın adımının altına indirdiği $m$ değerlerini bulun.
   :exlabel:`ex_mp-peak`

<!--en:39dc01fc-->
2. [code] **Optimize edici adımı belleği.** :numref:`subsec_mp-measuring` içindeki iki blokluk GPT modelini üç farklı `torch.optim.Adam` yapılandırmasıyla oluşturun: `foreach=False`, varsayılan ayar ve `fused=True`.
    1. Her optimize ediciyle iki adım çalıştırın. İkinci adımda `opt.step()` sırasında ayrılan tepe ek bayt miktarını $4N$ gradyan boyutu biriminden ölçün.
    1. Bu üç ölçümü, her bir gerçekleştirimin parametre tensörlerini nasıl güncellediğinden (her seferinde tek tensör, toplu çoklu tensör eleman bazlı işlemler veya tek bir kaynaştırılmış çekirdek) yola çıkarak açıklayın. Optimize edici adımı bir eğitim adımının genel tepe belleğini ne zaman belirleyebilir?

<!--en:7183ce76-->
2. [code] **Optimize edici adımı belleği.** :numref:`subsec_mp-measuring` içindeki derlenmiş gradyan hesabını `optax.adam` kullanarak tam bir Adam güncellemesine genişletin.
    1. Adımı 512 belirteç için derleyin ve `memory_analysis()` çıktısındaki `argument_size_in_bytes`, `output_size_in_bytes` ile `temp_size_in_bytes` değerlerini $4N$ biriminden raporlayın.
    1. Parametreleri ve optimize edici durumunu kapsayan `donate_argnums` ile yeniden derleyin, `alias_size_in_bytes` değerini raporlayın ve arabellek bağışının tepe belleği nasıl değiştirdiğini açıklayın.

<!--en:c12d2ed9-->
3. **Biriktirme altında gradyan kırpma.** Gradyanı $\tau$ normuna kırpmak, $\mathbf{g}$ vektörünü $\mathbf{g} \min(1, \tau / \|\mathbf{g}\|)$ ile değiştirir. Toplamları $\mathbf{g}$ küresel yığın gradyanını verecek biçimde $1/m$ ile ölçeklenmiş mikro yığın gradyanları $\mathbf{g}_1, \ldots, \mathbf{g}_m$ olsun.
    1. Bir döngü her $\mathbf{g}_i$ gradyanını biriktiriciye eklemeden önce kırparsa biriken gradyanın ulaşabileceği en büyük norm nedir ve mikro yığın bazlı kırpma ne zaman küresel kırpmayla örtüşür?
    1. $S$ çarpanlı fp16 kayıp ölçeklemesi altında biriktirici, son mikro yığından sonra $S \mathbf{g}$ değerini tutar. Döngü $S$ ölçeğini geri alma, kırpma ve adım atma işlemlerini hangi sırayla yapmalıdır? Mikro yığınlar arasında $S$ değişirse ne ters gider?

<!--en:f0c6f35e-->
4. [code] **fp16 gradyan penceresi.** ● fp16 biçiminin 5 bitlik üssü ona $2^{-14}$ ile 65 504 arasında normal sayılar ve $2^{-24}$ değerine kadar alt normal sayılar sağlar. Kayıp ölçekleme :cite:`Micikevicius.Narang.Alben.ea.2018`, `backward()` öncesinde kaybı $S$ ile çarpar ve sonrasında gradyanları $S$ değerine böler. Gerçek fp32 referans gradyanlarıyla :numref:`subsec_mp-mixed` içindeki `mlp`, `X_mlp` ve `y_mlp` nesnelerini kullanarak:
    1. Sıfırdan farklı tüm referans gradyan elemanları üzerinden $\log_2 |g|$ histogramını çizin ve ölçeklenmiş $Sg$ elemanlarının %99.9 kadarını fp16 normal aralığına yerleştiren $S$ ölçek çarpanlarını bulun.
    1. $S = 2^0, 2^2, \ldots, 2^{24}$ değerleri için `torch.autocast('cuda', dtype=torch.float16)` altında gradyanları hesaplayın, $S$ ölçeğini geri alın ve $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$ bağıl hatasını çizin. Aynı işlemi `torch.bfloat16` ile tekrarlayın. $S$ değerinin hangi penceresinde fp16, bf16 biçiminden daha doğrudur ve neden?
    1. Yığın boyutu 2048'den 32 768'e çıkarsa geçerli $S$ penceresi nasıl kayar?

<!--en:3a0107f7-->
4. [code] **fp16 gradyan penceresi.** ● fp16 biçiminin 5 bitlik üssü ona $2^{-14}$ ile 65 504 arasında normal sayılar ve $2^{-24}$ değerine kadar alt normal sayılar sağlar. Kayıp ölçekleme :cite:`Micikevicius.Narang.Alben.ea.2018`, türev öncesinde kaybı $S$ ile çarpar ve sonrasında gradyanları $S$ değerine böler. Gerçek fp32 referans gradyanlarıyla :numref:`subsec_mp-mixed` içindeki `mlp_params`, `X_mlp`, `y_mlp` ve `loss_fn` nesnelerini kullanarak:
    1. Sıfırdan farklı tüm referans gradyan elemanları üzerinden $\log_2 |g|$ histogramını çizin ve ölçeklenmiş $Sg$ elemanlarının %99.9 kadarını fp16 normal aralığına yerleştiren $S$ ölçek çarpanlarını bulun.
    1. $S = 2^0, 2^2, \ldots, 2^{24}$ değerleri için `jnp.float16` ile gradyanları hesaplayın, $S$ ölçeğini geri alın ve $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$ bağıl hatasını çizin. Aynı işlemi `jnp.bfloat16` ile tekrarlayın. $S$ değerinin hangi penceresinde fp16, bf16 biçiminden daha doğrudur ve neden?
    1. Yığın boyutu 2048'den 32 768'e çıkarsa geçerli $S$ penceresi nasıl kayar?

<!--en:32a07fbf-->
5. [code] **Seçici yeniden hesaplama.** ● Blok bazlı kontrol noktası her bloğun yalnızca girdisini saklar. `checkpoint` fonksiyonunun `context_fn` argümanı üzerinden `torch.utils.checkpoint.create_selective_checkpoint_contexts` geçirmek, seçilen işlemlerin (örneğin `torch.ops.aten.mm.default`) çıktılarını önbelleğe alır ve geri kalanları yeniden hesaplar.
    1. GPT modelimizin tek bir bloğu için üç politika altında saklanan tensörleri ve yeniden hesaplanan matris çarpımlarını listeleyin: tam blok bazlı kontrol noktası, her `mm` çıktısını önbelleğe alma ve FFN kapı ile yukarı izdüşümü dışındaki tüm `mm` çıktılarını önbelleğe alma.
    1. Son iki politikayı :numref:`subsec_mp-checkpointing` içindeki 4 blokluk dizilim üzerinde gerçekleştirin ve belirteç başına saklanan baytları, tepe belleği ve adım süresini karşılaştırın.
   :exlabel:`ex_mp-selective`

<!--en:44364a75-->
5. [code] **Seçici yeniden hesaplama.** ● `jax.checkpoint`, ağırlık matrisi çarpımlarının çıktılarını saklayıp eleman bazlı işlemleri yeniden hesaplayan `jax.checkpoint_policies.dots_with_no_batch_dims_saveable` gibi bir `policy` argümanı kabul eder.
    1. GPT modelimizin tek bir bloğu için kontrol noktasız, varsayılan `jax.checkpoint` ve `dots_with_no_batch_dims_saveable` durumlarında saklanan artıkları ve yeniden hesaplanan matris çarpımlarını `jax.ad_checkpoint.print_saved_residuals` ile doğrulayarak listeleyin.
    1. Bu politikayı :numref:`subsec_mp-checkpointing` içindeki 4 blokluk kıyaslamaya ekleyin ve belirteç başına saklanan baytları, planlanan tepe belleği ve adım süresini karşılaştırın.
   :exlabel:`ex_mp-selective`

<!--en:46a8d21a-->
6. [extended] **Parçalar halinde kayıp hesabı.** ●● Blok bazlı kontrol noktası altında GPT modelimizin çıktı katmanı ve çapraz entropi kaybı, belirteç başına $V = 50{,}257$ log-olasılığı ve bunların gradyanlarını somutlaştırdığı için 18 bloğun toplamından daha fazla bellek kullanır.
    1. Çıktı izdüşümü ve çapraz entropi kaybını belirteçleri $n_c = 1024$ boyutlu parçalar halinde işleyecek biçimde yazın; logitler ve log-olasılıkların aynı anda yalnızca tek bir parça için var olması amacıyla her parçayı bir kontrol noktasıyla sarın. Kayıp ve gradyanların parçasız sürümle eşleştiğini doğrulayın.
    1. Blok bazlı kontrol noktası ve parçalı kayıp ile 24 GiB kapasiteli bir kart üzerindeki 18 blokluk GPT modelimizin en büyük mikro yığın boyutunu tahmin edin; ardından 2 blokluk GPT üzerinde belirteç başına bellek eğimini ve adım süresini ölçün.
   :exlabel:`ex_mp-chunked-loss`

<!--en:3ec681b7-->
[Tartışmalar](https://d2l.discourse.group/t/36790)

<!--en:8963bac5-->
Bellek hiyerarşisi, hassasiyet ve kontrol noktası alma<br>**parametre ve aktivasyon bütçeleri · karma hassasiyet (`bf16`/`tf32`) · aktivasyon kontrol noktası · gradyan biriktirme**

<!--en:5ada6313-->
::: {.slide title="1 Milyar Parametreli GPT Veri Görmeden 24 GiB Belleğin 15'ini Doldurur"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:b2e03f3d-->
- **Sabit parametre durumu ($16N = 15.1\text{ GiB}$):** 18 blokluk ve 1 milyar parametreli bir GPT'de `fp32` ağırlıklar ($4N$), gradyanlar ($4N$) ve Adam momentleri ($8N$), $24\text{ GiB}$ kapasiteli RTX 4090 üzerinde yalnızca $8.9\text{ GiB}$ yer bırakır.

<!--en:f2c10b3e-->
- **Belirteç başına aktivasyonlar ($\sim 3\text{--}4\text{ MiB/tok}$):** 18 bloğun ileri geçiş aktivasyonlarını tutmak mikro yığın başına $1{,}024$ belirteçlik yalnızca **2–3 diziye** izin verir.

<!--en:e1cca555-->
- **Yığın açığını kapatmak:** $0.5\text{M+}$ belirteçlik küresel yığınlara ulaşmak karma hassasiyet, aktivasyon kontrol noktası ve gradyan biriktirme gerektirir.

<!--en:b4948744-->
::: {.slide title="Sabit Eğitim Durumu: Adam ile Parametre Başına 16 Bayt"}

<!--en:689800b4-->
[Parametre Belleği]{.kicker}

<!--en:296a64c2-->
Model parametreleri, gradyanlar ve optimize edici durumunun kapladığı bellek yalnızca parametre sayısı $N$, optimize edici seçimi ve hassasiyete bağlıdır; yığın boyutuna asla bağlı değildir:

<!--en:35341447-->
| Optimize edici ve hassasiyet yapılandırması | Parametre başına saklanan diziler | Bayt / param | 1.01B GPT durumu |

<!--en:d1c7b31e-->
| **Yalın SGD (`float32`)** | Ağırlık ($4\text{ B}$) + gradyan ($4\text{ B}$) | $8\text{ B}$ | $7.5\text{ GiB}$ |

<!--en:6effbed1-->
| **SGD + momentum (`float32`)** | Ağırlık + gradyan + hız ($4\text{ B}$) | $12\text{ B}$ | $11.3\text{ GiB}$ |

<!--en:2329f2cf-->
| **Adam / AdamW (`float32`)** | Ağırlık + gradyan + 1. ve 2. momentler ($8\text{ B}$) | **$16\text{ B}$** | **$15.1\text{ GiB}$** |

<!--en:fa514dd9-->
| **Adam, karma hassasiyet (`bf16`)** | Dördü de `fp32` ($16\text{ B}$) + `bf16` ağırlık kopyası ($2\text{ B}$) | **$18\text{ B}$** | **$17.0\text{ GiB}$** |

<!--en:d32982ca-->
::: {.slide title="Aktivasyon Yaşam Döngüsü: Geri Geçiş Başında Tepe Bellek"}

<!--en:e4fb8700-->
[Aktivasyon Belleği]{.kicker}

<!--en:ebadfbc5-->
- **İleri geçişte birikim, geri geçişte serbest bırakma:** Her ileri katman kendi geri VJP hesabının ihtiyaç duyduğu aktivasyonları saklar; geri yayılım sırasında her katman parametre gradyanlarını üretirken sakladığı aktivasyonları tüketip serbest bırakır.

<!--en:4310cb60-->
- **Belleğin tepe yaptığı yer:** Ayrılan toplam bellek tam **ileri kayıp hesabından geri geçişin başlangıcına geçildiği anda** en yüksek değerine ulaşır.

<!--en:6e9ca554-->
::: {.slide title="Saklanan Aktivasyonları Yöneten Üç Türev Kuralı"}

<!--en:1bce2285-->
[Geri Yayılım Depolaması]{.kicker}

<!--en:dfccf841-->
- **Doğrusal katman ($\mathbf{Y} = \mathbf{X}\mathbf{W}$):** Ağırlık gradyanı $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ ifadesi $\mathbf{X}$ ile çarpım yaptığından $\mathbf{X}$ girdisini saklamak zorundadır.

<!--en:104f3254-->
- **Eleman bazlı doğrusal olmayan dönüşüm ($\mathbf{y} = f(\mathbf{x})$):** $f'(\mathbf{x})$ türevini hesaplamak için $\mathbf{x}$ girdisini (veya $\mathbf{y}$ çıktısını) saklar.

<!--en:30c8a8bb-->
- **Hadamard çarpımı ($\mathbf{z} = \mathbf{p} \odot \mathbf{q}$):** **Hem** $\mathbf{p}$ **hem de** $\mathbf{q}$ çarpanını saklar; SwiGLU katmanının tek başına dört gizli vektör ($\approx 10.7d$ değer/belirteç) tutmasının nedeni budur.

<!--en:114f4d96-->
::: {.slide title="Bir Transformer Bloğunun Çetelesi: Belirteç Başına ~20d Değer"}

<!--en:87933759-->
[Belirteç Başına Çetele]{.kicker}

<!--en:e4ccda04-->
- **Normalleştirmeler ve dikkat ($8d\text{--}9d$):** İki RMSNorm ve artık bağlantı girdileri $4d$ saklarken kaynaştırılmış FlashAttention ($T \times T$ matrisinden kaçınarak) $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}$ tensörlerini ($4d\text{--}5d$) saklar.

<!--en:48502b17-->
- **SwiGLU FFN ($\approx 10.7d$):** $\frac{8}{3}d$ genişliğinde $\mathbf{g}$ kapısını, $\textrm{SiLU}(\mathbf{g})$ değerini, $\mathbf{u}$ yukarı izdüşümünü ve çarpımlarını saklayarak her bloğu **$a \approx 18.7d\text{--}20d$** düzeyine (`fp32` biçiminde $149\text{--}160\text{ KiB/tok}$) taşır.

<!--en:637359c8-->
- **Çıktı başlığı ($a_{\textrm{out}} + \Delta$):** Son normalleştirme, $V$ adet `fp32` log-olasılık ($212\text{ KiB/tok}$) ve ölçülen tepe belleğin bu sayımın üzerinde gösterdiği $\Delta$ fazlalığı.

<!--en:a3355120-->
::: {.slide title="Saklanan Baytların Doğrulanması: Kaynaştırılmış Blok Başına 18.7d" only="pytorch"}

<!--en:d876201b-->
[Autograd Depolama Kancası]{.kicker}

<!--en:13b32ee9-->
`torch.autograd.graph.saved_tensors_hooks` bağlayıp 1 ile 2 dizi ve 1 ile 2 blok arasındaki farkları alarak tek bir bloğun ($a$) ve çıktı başlığının ($a_{\textrm{out}}$) belirteç başına sakladığı tam bayt sayısını ayrıştırıyoruz:

<!--en:7d0ef0b7-->
- **Kuramla bire bir uyum:** PyTorch; `scaled_dot_product_attention`, `RMSNorm` ve `F.silu` işlemlerini tekil kaynaştırılmış çekirdekler olarak çalıştırdığından her blok kuramsal alt sınır olan **$18.7d = 149\text{ KiB/token}$** değerini saklar.

<!--en:637865ed-->
::: {.slide title="Saklanan Baytların Doğrulanması: Kaynaştırılmamış Artıklar ve XLA" only="jax"}

<!--en:89a2d393-->
[VJP Artık Çetelesi]{.kicker}

<!--en:517e7e7f-->
XLA derlemesinden önce `jax.vjp` çağrısının döndürdüğü ham VJP artıklarını inceleyip 1 ile 2 dizi ve 1 ile 2 blok arasında fark almak, derlenmemiş artık ayak izini ölçer:

<!--en:65ebe162-->
- **Ham `jax.vjp` neden $29.0d$ ($232\text{ KiB/token}$) kaydeder:** `nnx.RMSNorm` ve `jax.nn.silu` Python içinde bileşik eleman bazlı ifadeler olarak yazıldığından bunların iç ara dizileri derlenmemiş VJP ağacında görünür (XLA daha sonra `jax.jit` sırasında bunların çoğunu kaynaştırıp yeniden hesaplar).

<!--en:33097bb3-->
::: {.slide title="24 GiB Bir GPU Üzerinde Adım Bellek Bütçesi"}

<!--en:0531592f-->
[Bellek Bütçesi]{.kicker}

<!--en:fab1402d-->
Sabit parametre durumunu (gradyanlar mikro yığınlar boyunca kalıcı olduğunda $16N$ bayt), belirteç başına $a$ baytlık $L$ blok ve belirteç başına $a_{\textrm{out}}$ baytlık çıktı başlığıyla birleştirmek $n$ belirteç için toplam bellek bütçesini verir:

<!--en:082055f1-->
- **Sabit parametre tabanı ($N = 1.01 \times 10^9$):** $16N = 15.1\text{ GiB}$ tutar; $24\text{ GiB}$ kapasiteli RTX 4090 üzerinde aktivasyonlar ve geri geçiş geçici tensörleri için yalnızca $M_{\textrm{GPU}} - 16N = \mathbf{8.9\text{ GiB}}$ kalır.

<!--en:2f073487-->
- **En yüksek mikro yığın belirteç sayısı ($L = 18$ blok):** $La + a_{\textrm{out}} \approx 2.8\text{--}4.3\text{ MiB/token}$ düzeyinde tek bir mikro yığına en fazla **$2{,}000\text{--}3{,}200$ belirteç** ($1{,}024$ uzunluğunda 2 veya 3 dizi) sığabilir.

<!--en:2a7f20b3-->
- **Derinliği ikiye katlayıp 36 bloğa çıkarmak ($N = 1.92\text{B}$):** Sabit durumu $16N = 28.6\text{ GiB} > 24\text{ GiB}$ değerine taşır; $16N$ durumunu birden çok GPU'ya parçalamadan (§{sec_sharding}) tek bir belirteç bile sığmaz.

<!--en:6b60deb1-->
::: {.slide title="Ölçülen Tepe Bellek: 8V Çapraz Entropi Fazlalığı" only="pytorch"}

<!--en:b0470c61-->
[Tepe Bellek ve Çetele]{.kicker}

<!--en:45ae52a1-->
2 blokluk bir GPT üzerinde $1{,}024$ ile $8{,}192$ belirteç arasında gerçek tepe belleği (`torch.cuda.max_memory_allocated`) ölçmek, saklanan aktivasyon çetelesinin üzerinde ek bir $\Delta \approx 393\text{ KiB/token}$ yükünü ortaya çıkarır:

<!--en:71f36b1e-->
- **Ek $393\text{ KiB/token}$ nereden gelir:** `backward()` çağrısının en başında, tüm ileri geçiş aktivasyonları ve saklanan $V$ adet log-olasılık hâlâ canlıyken çapraz entropi geri geçişi $V = 50{,}257$ genişliğinde iki adet `float32` gradyan tensörü oluşturur (log-olasılıklar ve logitler için: $2 \times 4V = 8V \approx 393\text{ KiB/token}$).

<!--en:7de684d1-->
::: {.slide title="XLA memory_analysis() ile Planlanan Tepe Bellek" only="jax"}

<!--en:b0470c61-2-->
[Tepe Bellek ve Çetele]{.kicker}

<!--en:733cae82-->
JAX içinde XLA, statik arabellek atamalarını önceden planlar; `ShapeDtypeStruct` yer tutucuları üzerinde `compile().memory_analysis()` sorgulamak tek bir GPU tensörü bile ayırmadan tepe belleği öngörür:

<!--en:2d7f2cfb-->
- **Plan sayımla örtüşür:** $4{,}096$ ile $8{,}192$ belirteç arasında planlanan tepe bellek yaklaşık $690\text{ KiB/token}$ büyür; bu değer ham VJP sayımındaki $692\text{ KiB}$ ($2 \times 29d$ artı çıktı başlığı) ile aynı olduğundan $\Delta \approx 0$ olur ve sayım doğrudan bütçe yerine geçer.

<!--en:113f4caf-->
::: {.slide title="İleri Geçiş, Geri Geçiş ve Adım Boyunca Bellek Zaman Çizelgesi" only="pytorch"}

<!--en:53e9a906-->
[Bellek Ayırıcı İzi]{.kicker}

<!--en:2a61ecbb-->
$4{,}096$ belirteç üzerindeki bir Adam adımı boyunca her CUDA önbellekli bellek ayırıcı olayını kaydetmek, aktivasyonların ve gradyanların testere dişi biçimindeki yaşam döngüsünü görselleştirir:

<!--en:b969d80e-->
- **Üç belirgin evre:** Bellek $12N$ düzeyinde (ağırlıklar + iki Adam momenti) başlar, **ileri geçiş** sırasında bloklar boyunca merdiven gibi tırmanır, logitlerde ve ilk **geri geçiş** kayıp gradyanlarında sıçrama yapar, aktivasyonlar serbest bırakıldıkça basamak basamak iner ve **optimize edici adımı** sırasında kısa süreli geçici arabellekler ayırır.

<!--en:ea73696e-->
::: {.slide title="Karma Hassasiyet: Ana fp32 Durumu ve bf16 Hesaplama"}

<!--en:ecb40386-->
[Karma Hassasiyet]{.kicker}

<!--en:51338541-->
- **`bfloat16` ($2\text{ B}$) ile doğrusal katman ve dikkat matris çarpımları:** Tensor Core iş hacmini iki katına çıkararak $165\text{ TFLOP/s}$ düzeyine taşır ve blok başına aktivasyon depolamasını $\sim 40\%$ azaltır.

<!--en:abc82dc4-->
- **`float32` ($4\text{ B}$) ile ana durum ve indirgemeler:** Küçük güncellemelerin ($\eta g \sim 10^{-5}w$) sıfıra yuvarlanmasını önler ve RMSNorm, artık bağlantı ile çapraz entropi doğruluğunu korur.

<!--en:cbb7eb5b-->
- **Kayıp ölçekleme gerekmez:** `bfloat16`, `float32` biçiminin 8 bitlik üs alanını ($\sim 10^{\pm 38}$ aralığı) paylaşır.

<!--en:701a8a6a-->
::: {.slide title="bf16 Blok Aktivasyonlarını %40 Azaltır Ama 2N Durum Ekler"}

<!--en:77e24226-->
[Hassasiyet ve Kapasite]{.kicker}

<!--en:d75918ce-->
`bfloat16` karma hassasiyette blok başına iki artık akış girdisi `float32` ($4\text{ B}$) olarak kalırken saklanan $\sim 20d$ vektörün diğer $18$ tanesi `bfloat16` ($2\text{ B}$) biçimine düşer; bu da `float32` blok aktivasyon boyutunun $(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$ katını öngörür:

<!--en:3bad8630-->
- **Toplam belirteç kapasitesi neden çok az büyür ($\sim 15\text{--}27\%$):** Adım sırasında `bfloat16` ağırlık kopyalarını önbelleğe almak sabit parametre belleğini $16N = 15.1\text{ GiB}$ düzeyinden $18N = 17.0\text{ GiB}$ düzeyine çıkarır (aktivasyon payını $8.9 \to 7.0\text{ GiB}$ seviyesine daraltır) ve büyük `float32` kayıp log-olasılıkları ($a_{\textrm{out}}$) küçülmez.

<!--en:58b27eb4-->
::: {.slide title="Tensor Core Hızlanması: Skaler fp32, tf32 ve bf16 Karşılaştırması"}

<!--en:3f095723-->
[Hassasiyet ve İş Hacmi]{.kicker}

<!--en:c78cfbc1-->
Karma hassasiyet öncelikle bir **hız** iyileştirmesidir. Hesaplama sınırlı, 3 katmanlı ve 8192 genişlikli bir MLP'nin tek bir SGD adımını kıyaslamak ($1.1 \times 10^{12}\text{ FLOPs/step}$; hesaplama tabanı $82.6\text{ TFLOP/s}$ hızında $13.3\text{ ms}$ ve $165.2\text{ TFLOP/s}$ hızında $6.7\text{ ms}$, artı `fp32` SGD güncellemesi için $1.3\text{ ms}$), Tensor Core yürütmesini 16 bitlik işlenenlerden ayırır:

<!--en:46c13e10-->
- **Skaler `fp32` $\to$ Tensor Core `tf32` ($\sim 1.5\times$):** Aynı $82.6\text{ TFLOP/s}$ kuramsal tavan ve 32 bitlik depolama korunur; ancak Tensor Core karo komutları skaler ALU birimlerindeki $\sim 60\%$ kullanımına karşılık $\sim 90\%$ kullanım oranına ulaşır.

<!--en:7b5ae469-->
- **Tensor Core `tf32` $\to$ `bf16` ($1.5\text{--}1.75\times$):** Matris çarpımı süresi yarıya inerek $\sim 6.7\text{ ms}$ olurken bant genişliği sınırlı `fp32` SGD güncellemesi ($1.3\text{ ms}$) ve ağırlık tür dönüşümleri sabit kalır.

<!--en:8a4c6133-->
::: {.slide title="Aktivasyon Kontrol Noktası: O(L) Girdi, Tek Canlı Blok"}

<!--en:777658c7-->
[Aktivasyon Kontrol Noktası]{.kicker}

<!--en:4bb996ef-->
- **İleri geçiş:** $L = 18$ blok sınırının her birinde yalnızca `fp32` girdiyi saklar ($2.7\text{ MiB/tok}$ yerine $18 \times 8\text{ KiB} = \mathbf{144\text{ KiB/tok}}$).

<!--en:014cd40b-->
- **Geri geçiş:** $\ell$ bloğu üzerinden geri yayılım yapmadan hemen önce $\ell$ bloğunun ileri geçişini yeniden çalıştırır; böylece $\le 33\%$ ek FLOP karşılığında aynı anda yalnızca **1 bloğun** iç aktivasyonlarını ($a$) canlı tutar.

<!--en:2fbd2f14-->
::: {.slide title="Hassasiyet ve Kontrol Noktasına Göre Belirteç Kapasitesi"}

<!--en:c78a0932-->
[Kapasite Karşılaştırması]{.kicker}

<!--en:d94f017b-->
18 blokluk ve 1 milyar parametreli GPT modelimiz için $M(n) \le 24\text{ GiB}$ koşulunu değerlendirmek, kontrol noktası almanın aktivasyon kapasitesini nasıl dönüştürdüğünü gösterir:

<!--en:fc2624b9-->
- **$3\times$ üzeri daha büyük mikro yığınlar:** Blok bazlı kontrol noktası kapasiteyi $\sim 2{,}800$ belirteçten **$\sim 10{,}000\text{--}15{,}000$ belirtece** genişletir.

<!--en:77c1f35c-->
- **Şaşırtıcı etkileşim:** Tam blok bazlı kontrol noktası altında `bf16`, ek $2N = 1.9\text{ GiB}$ `bf16` ağırlık kopyaları (ve PyTorch içinde daha büyük çıktı katmanı ile kayıp) yeniden hesaplanan tekil bloğun sağladığı tasarrufa ağır bastığından `fp32` biçiminden *daha az* belirteç sığdırır.

<!--en:74dda592-->
::: {.slide title="Kontrol Noktası Ölçümü: Belirteç Başına 40 KiB ve +%25 Süre"}

<!--en:38d4e3d0-->
[Kontrol Noktası Kıyaslaması]{.kicker}

<!--en:da563da9-->
4 blokluk bir dizilimde (`float32` biçiminde $d = 2048$) kontrol noktası alma yalnızca $4$ blok girdisini ve son çıktıyı saklar ($5 \times 4d = 40\text{ KiB/token}$):

<!--en:d9957b97-->
- **Tam depolama ve ılımlı ek yük:** Saklanan baytlar tam $40\text{ KiB/token}$ tahminine düşer, tepe bellek keskin biçimde azalır ve adım süresi yalnızca **$\sim 25\%$** artar (kaynaştırılmış geri çekirdekler eleman bazlı yeniden hesaplamayı emdiği için $33\%$ FLOP sınırının altında kalır).

<!--en:c9c4191c-->
::: {.slide title="Seçici Yeniden Hesaplama ve Parçalı Çapraz Entropi Kaybı"}

<!--en:7c61c4c7-->
[Hedefli Yeniden Hesaplama]{.kicker}

<!--en:1d050890-->
Blok bazlı kontrol noktası 18 bloğun tamamını $144\text{ KiB/token}$ düzeyine indirdiğinde kalan darboğazları iki iyileştirme hedefler:

<!--en:ab201ab3-->
- **Seçici yeniden hesaplama (Korthikanti vd., 2022):** Matris çarpımları bir bloğun FLOP sayısının çoğunu alırken eleman bazlı işlemler (SwiGLU katmanının $\sim 5d$ etkinleştirilmiş kapısı ve çarpımı veya kaynaştırılmamış $T \times T$ dikkat puanları) aktivasyon baytlarının çoğunu kaplar. `mm` çıktılarını önbelleğe alıp yalnızca ucuz eleman bazlı işlemleri yeniden hesaplamak neredeyse sıfır ek FLOP ile ciddi bellek tasarrufu sağlar.

<!--en:5e1bf855-->
- **Parçalı çıktı izdüşümü ve çapraz entropi kaybı:** Çıktı logitleri ve kayıp ($a_{\textrm{out}} + \Delta \approx 605\text{ KiB/token}$) artık belirteç başına **kontrol noktalı 18 bloğun toplamından $4\times$ daha fazla bellek** kullandığından çıktı izdüşümü ve çapraz entropiyi bir kontrol noktası içinde $1{,}024$ belirteçlik parçalar üzerinde hesaplamak, yalnızca $2dV / (6N) \approx 3\%$ ek FLOP karşılığında $V$ genişliğindeki sıçramayı ortadan kaldırır.

<!--en:8a2795f9-->
::: {.slide title="Gradyan Biriktirme ve 2I*/n Trafik Ek Yükü"}

<!--en:21a8cff2-->
[Gradyan Biriktirme]{.kicker}

<!--en:81c1314d-->
- **Büyük küresel yığınlara ulaşmak ($B_{\textrm{global}} = m\,B_{\textrm{micro}}$):** Adam adımını bir kez atmadan önce $n$ belirteçlik $m$ ardışık mikro yığın boyunca $\frac{1}{m}\nabla\mathcal{L}_i$ gradyanlarını toplar.

<!--en:22c48356-->
- **$2I^*/n$ trafik vergisi:** Her mikro yığın eski gradyanları ($4N$) ve yeni gradyanları ($4N$) okuyup toplamlarını ($4N$) yazar; daima fazladan kontrol noktası alma gerektirmeden sığan en büyük $n$ mikro yığınını kullanın.

<!--en:daa4fdef-->
::: {.slide title="Biriktirme Ölçümü: Yarıya İnen Tepe Bellek, Tam Gradyanlar"}

<!--en:0f3f0df9-->
[Biriktirme Kıyaslaması]{.kicker}

<!--en:e15ef5d1-->
2 blokluk GPT modelimizde $4{,}096$ belirteci $1{,}024$ belirteçlik $m = 4$ mikro yığına bölmek, aktivasyon belleğini dörtte birine indirirken tam yığın gradyanını bire bir yeniden üretir:

<!--en:b4997332-->
- **Tepe bellek ve adım süresi:** Ağırlıkların üzerindeki tepe bellek yaklaşık yarıya iner ($4N = 0.77\text{ GiB}$ kalıcı gradyan arabelleği artı $1{,}024$ belirteçlik aktivasyon) ve adım süresi $2I^*/n$ tahminine uygun biçimde $\sim 10\text{--}18\%$ artar.

<!--en:e7c89f71-->
::: {.slide title="Kavram Kontrolü: Bellek Bütçeleri, Yeniden Hesaplama ve Biriktirme"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:8ad5e826-->
Bu bölümün bellek ve süre formüllerini 18 blokluk, 1 milyar parametreli GPT modelimiz ($d = 2048$, `bf16` sırt noktası $I^* = 164\text{ FLOP/byte}$) için iki tasarım sorusuna uygulayın:

<!--en:65729c2b-->
1. Tek bir $24\text{ GiB}$ RTX 4090 üzerinde `bfloat16` biçiminde $524{,}288$ belirteçlik bir küresel yığın istediğimizi varsayalım. **2 dizilik** mikro yığınlar ($n = 2{,}048$ belirteç, $m = 256$) kontrol noktası alma *olmadan* sığarken **4 dizilik** mikro yığınlar ($n = 4{,}096$ belirteç, $m = 128$) blok bazlı kontrol noktası ($\sim 25\%$ yeniden hesaplama ek yükü) gerektirir. Küresel adımı hangi reçete daha hızlı tamamlar?

<!--en:d974a683-->
2. $6N\text{ FLOPs/token}$ ve $165\text{ TFLOP/s}$ tepe hızda, tek bir RTX 4090 üzerinde $524{,}288$ belirteçlik bir küresel adımın en kısa hesaplama süresi nedir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:e453d95f-->
1. **Kontrol noktasız 2 dizi ($m = 256$) daha hızlıdır:** Biriktirici ek yükü $\frac{2 I^*}{n} = \frac{2 \times 164}{2048} \approx \mathbf{16\%}$ olurken kontrol noktalı 4 dizi $8\%$ biriktirici ek yüküne ek olarak $\sim 25\%$ yeniden hesaplama bedeli öder ($\approx \mathbf{33\%}$ toplam ek yük). Yeterince büyük bir mikro yığın zaten sığıyorsa kontrol noktası almayı asla açmayın.

<!--en:7b26f5c7-->
2. **$6 \times (1.01 \times 10^9) \times 524{,}288 \approx 3.18 \times 10^{15}\text{ FLOPs/step}$**; $100\%$ tepe kullanımda en az **$\ge 19.2\text{ s/step}$** (biriktirmeyle $\sim 22\text{ s}$) veya $100{,}000$ adım için 25 günden uzun sürer. Tek bir GPU adımı bellekte tutabilir ama eğitimi bitirmek birden çok GPU gerektirir.

<!--en:1dfabcaf-->
::: {.slide title="Özet: Bellek Dağılımı ve Optimizasyon Teknikleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:72bbff5b-->
| Teknik / bileşen | Adım belleği $M(n)$ üzerindeki etkisi | Süre / hesaplama maliyeti | Ne zaman kullanılır |

<!--en:902599cc-->
| **Sabit Adam durumu** | $16N\text{ B}$ (`fp32`), $18N\text{ B}$ (`bf16`) | Adım başına sabit | Temel parametre + gradyan + 2 moment arabelleği |

<!--en:588f79c8-->
| **Blok aktivasyonları ($a$)** | $\approx 20d$ değer/belirteç ($160\text{ KiB}$ `fp32`) | Temel ileri/geri geçiş | Doğrusal girdiler ($4d$) + dikkat ($4d$) + SwiGLU ($11d$) |

<!--en:2615a70a-->
| **`bf16` karma hassasiyet** | Blok aktivasyonları $\times 0.6$, durum $+2N$ | **$1.5\text{--}1.75\times$ daha hızlı** | Tensor Core GPU'larda her zaman (kayıp ölçekleme gerekmez) |

<!--en:d473abf8-->
| **Blok kontrol noktası** | Blok depolaması $La \to L \cdot 4d + a$ | $+25\text{--}33\%$ adım süresi | İşe yarar $n$ mikro yığını $M_{\textrm{GPU}}$ içine sığmadığında |

<!--en:a178e4a6-->
| **Parçalı çapraz entropi** | $V$ genişlikli $a_{\textrm{out}} + 8V$ tepesini kaldırır | $+3\%$ FLOP ($2dV$) | $V$ sözcük dağarcığı kontrol noktalı belleğe egemen olduğunda |

<!--en:a3500e18-->
| **Gradyan biriktirme** | $B_{\textrm{global}} = m \, B_{\textrm{micro}}$ yığınını $M(B_{\textrm{micro}})$ bellekte çalıştırır | $+\frac{2I^*}{n}$ biriktirici trafiği | Sınırlı GPU'larda büyük küresel yığınlara ulaşmak için |
