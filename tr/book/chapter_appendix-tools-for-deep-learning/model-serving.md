<!--en:6d566a4e-->
# Model Sunumu

<!--en:d8564eaf-->
Bu kitaptaki dil modelleri metni bir not defterinde, hücreyi çalıştıran kişi için her seferinde tek bir istem işleyerek üretti. Bunun yerine yüz iş arkadaşınızın istedikleri her an aynı dil modeline istek gönderdiğini düşünelim. GPU bu isteklere ikişer saniyeden arka arkaya yanıt verirse sonuncu iş arkadaşınız üç dakikadan fazla bekler. Bir modeli çağırmak ile onu hizmet olarak sunmak arasında neyin değişmesi gerekir?

<!--en:4b845d92-->
Model sunumu, tek bir hızlandırıcının aynı anda pek çok istek üzerinde çalışmasını sağlar. Bir belirteç üretmek ağırlıkları ve anahtar-değer önbelleğini bellekten okur (:numref:`sec_hardware_buyers`). Tüm istekler ağırlıkları paylaştığından, aynı adımda birçok isteği birlikte ilerleten bir motor, bellek etkin her isteğin önbelleğini tutabildiği sürece ağırlıkları hepsi için tek bir kez okur. İşe kullanıcıların fark ettiği gecikme ölçütleriyle başlıyor, Kasım 2026 itibarıyla yerel ve sunucu motorlarını inceliyor ve bu motorları hızlı kılan teknikleri açıklıyoruz.

<!--en:8e52e143-->
## İş Yükleri ve Gecikme Ölçütleri

<!--en:94a4c9ff-->
Bir sohbet asistanının kullanıcısı iki gecikmeyi hisseder: ilk sözcük belirene kadar geçen bekleme süresi ve ardından gelen sözcüklerin akış hızı. Birincisi, isteğin ulaşmasından itibaren ölçülen **ilk belirtece kadar geçen süredir** (TTFT). Boşta duran bir sunucuda bu süreye tüm istem belirteçlerini paralel işleyen ve hesaplama sınırlı olan *ön doldurma* baskındır. İkincisi ise dizi ve adım başına tek bir belirteç üreten ve bellek bant genişliği sınırlı olan *kod çözmenin* baskın olduğu **çıktı belirteci başına süredir** (TPOT). Tüm kullanıcılar üzerinden toplanan saniyedeki belirteç sayısı olan iş hacmi bu iki ölçütle ödünleşim içindedir.

<!--en:776644ad-->
![İstem ön doldurma paraleldir ve çoğu zaman hesaplama yoğundur; otoregresif kod çözme ise dizi başına bir belirteç ilerler ve bellek aktarımını zorlar.](../img/tools-prefill-decode.svg)

<!--en:bb6f6412-->
Hangi sayıların önemli olduğu iş yüküne bağlıdır ve kullanılacak aracı da iş yükü seçer:

<!--en:112f3221-->
:Sunum iş yükleri ve örnek başlangıç noktaları (Kasım 2026 itibarıyla)

<!--en:8d76a1b1-->
| İş yükü | Optimizasyon hedefi | Başlangıç noktası |

<!--en:763f96de-->
| Kendi makinenizde kişisel asistan | basitlik, gizlilik | Ollama / LM Studio (llama.cpp), Mac cihazlarda MLX |

<!--en:4f415ada-->
| Çevrim dışı toplu puanlama | ABD doları başına iş hacmi | vLLM çevrim dışı kipi |

<!--en:10d53be5-->
| Tek bir uygulamanın API'si | işletilebilirlik | kimlik doğrulamalı küçük bir vekil sunucu arkasında vLLM |

<!--en:72e8b470-->
| Çok kullanıcılı / etmen tabanlı hizmet | bir SLO altında yararlı iş hacmi | vLLM veya SGLang, ardından büyük ölçekte NVIDIA Dynamo |

<!--en:1776ee70-->
| Sabit NVIDIA filosunda en yüksek iş hacmi | GPU başına iş hacmi | TensorRT-LLM |

<!--en:179436d5-->
Bir hizmet düzeyi hedefi (SLO), TTFT değerinin 1 s altında kalması gibi bir gecikme hedefi koyar. Üretim ortamındaki asıl ölçüt, hedefini de tutturarak tamamlanan isteklerin hızı olan *yararlı iş hacmidir* (goodput). Aşırı yüklenme ham iş hacmini yükseltirken yararlı iş hacmini çökertebilir; çünkü istekler hedeflerini kaçırana dek kuyrukta bekler.

<!--en:f9145fc0-->
## Yerel Sunum

<!--en:8aed1fd9-->
Tek kullanıcılı bir dizüstü bilgisayarda veya iş istasyonunda temel sorular modelin belleğe sığıp sığmadığı ve ne kadar hızlı yanıt verdiğidir. Pek çok yerel çıkarım aracı **llama.cpp** motorunu ve onun **GGUF** dosya biçimini kullanır; topluluk depoları da açık ağırlıklı modellerin GGUF dönüşümlerini yaygın olarak yayımlar. Kullanıcılar llama.cpp motoruna çoğunlukla bir sarmalayıcı üzerinden ulaşır:

<!--en:aff32ff0-->
* **Ollama**, llama.cpp ve Apple Silicon üzerinde ayrıca MLX üzerine inşa edilir. `ollama run qwen3:8b` komutu bir modeli indirir, önbelleğe alır ve `http://localhost:11434/v1` adresinde OpenAI uyumlu bir API ile sunar.

<!--en:3137bd3e-->
* **LM Studio**, modelin ne kadarının GPU'ya yükleneceğini denetleme olanağıyla aynı motorları grafiksel bir arayüzün arkasında sunar.

<!--en:ea40b5fd-->
* **MLX**, Apple'ın dizi çerçevesidir. `mlx-lm` paketi Apple Silicon üzerinde modelleri çalıştırır ve ince ayar yapar; Hugging Face üzerindeki `mlx-community` topluluğu ise dönüştürülmüş binlerce model yayımlar.

<!--en:7bed0d9f-->
Yaygın GGUF nicemlemeleri arasında `Q4_K_M` (ağırlık başına yaklaşık 4.9 bit), `Q5_K_M` (yaklaşık 5.7) ve `Q8_0` (yaklaşık 8.5) yer alır. Qwen3-8B modelinin 8.2 milyar parametresi için `Q4_K_M` biçimi $8.2 \times 10^9 \times 4.9 / 8
\approx 5.0$ GB yer tutar; bu değer Ollama'nın 5.2 GB boyutundaki `qwen3:8b` indirmesine çok yakındır. Buradaki 4.9 bit değeri Llama 3.1 8B üzerinde ölçülmüştür ve `Q4_K_M` tensörlerin modele bağlı bir payını daha yüksek hassasiyette korur. Tam 32 768 belirteçlik bir bağlamın bf16 önbelleği neredeyse bir o kadar daha bellek ekler. Daha yüksek bitli biçimler kaliteyi genellikle daha iyi korur; etkiyi kendi göreviniz üzerinde ölçün. Kod çözme hızı en fazla bellek bant genişliğinin belirteç başına okunan bayt sayısına bölümü kadardır; dolayısıyla her ek bit bellek kadar hız maliyetine de yol açar. Yaygın kural, önce nicemlenmiş ağırlıkları önbelleğe de yer bırakacak şekilde belleğe sığan en büyük modeli, ardından hâlâ sığan en yüksek bitli biçimi seçmektir.

<!--en:ba7a933e-->
## Sunucu Motorları

<!--en:2dd63b8c-->
### Açık Kaynaklı ve NVIDIA Motorları

<!--en:518ac29a-->
Paylaşımlı bir sunucu, istekleri bir arada zamanlayan bir motora ihtiyaç duyar. Açık kaynaklı bir GPU sunucusu için **vLLM**; sürekli yığınlama, sayfalanmış KV önbellek yönetimi, önek önbellekleme, tensör paralelliği, nicemlenmiş model desteği ve OpenAI uyumlu sunucuyu tek bir komutta sağlar:

<!--en:4c2eaadf-->
**SGLang** onun en yakın muadilidir. *RadixAttention* :cite:`Zheng.Yin.Xie.ea.2024` mekanizması, önbelleğe alınan anahtar ve değerleri istekler arasında paylaşılan bir radiks ağacında tutar; sistem istemli sohbet, aynı belgeler üzerinde erişim veya etmen çağrı ağaçları gibi pek çok isteğin uzun önekleri paylaştığı durumlarda bu yapı büyük yarar sağlar. Her iki proje de hızla gelişiyor ve birden fazla hızlandırıcı arka ucunu destekliyor; birini seçmeden önce kendi istem uzunluğu ve eşzamanlılık dağılımlarınız üzerinde ikisini de kıyaslayın.

<!--en:469cf17d-->
NVIDIA araçları taşınabilirlik yerine donanıma özgü optimizasyonu seçer. **TensorRT-LLM**, daha fazla kurulum zahmeti karşılığında durağan durum iş hacmini artırabilen NVIDIA ayarlı çekirdeklerle modelleri PyTorch üzerinde çalıştırır. **Dynamo** ise arka uç olarak vLLM, SGLang veya TensorRT-LLM kullanarak çok sayıda GPU'yu ve düğümü eşgüdümler. Ön doldurma ile kod çözmeyi ayrı GPU havuzlarında çalıştırır ve her isteği işçi yüküne ve işçinin o istem önekinin ne kadarını halihazırda önbelleğinde tuttuğuna göre yönlendirir. Bu araçlar veri merkezi ölçeğinde önem kazanır; birkaç GPU üzerinde tek başına vLLM veya SGLang daha yalındır.

<!--en:70576e59-->
### Ortak İstemci API'si

<!--en:31d9815b-->
Bir uygulama dizüstü bilgisayardan sunucuya taşındığında yeniden yazılmaya ihtiyaç duymamalıdır. Bu araçların pek çoğu OpenAI sohbet tamamlama API'sini gerçekleştirir; böylece yalnızca temel adres ve model adı değiştirilerek aynı istemci kodu yerel bir Ollama kurulumunu, kendi vLLM sunucunuzu veya ticari bir sağlayıcıyı hedefleyebilir:

<!--en:9bc909dd-->
Aynı istekleri kabul eden sunucular bunlara yine de farklı yanıtlar verebilir: belirteçleme, örnekleme varsayılanları, yapılandırılmış çıktı desteği, akış davranışı ve belirteç sayımı sunucudan sunucuya değişir. Küçük bir uyumluluk testi bulundurun ve motor değiştirmeden önce yeniden çalıştırın.

<!--en:d7830a37-->
## Motor Teknikleri

<!--en:fd3ff5d4-->
Birbiriyle birleştirilebilir dört teknik bu motorların hızının büyük bölümünü açıklar.

<!--en:a5e13069-->
**Sürekli yığınlama.** Statik bir yığın en yavaş üyesini bekler. Sürekli yığınlama ise kod çözme adımları arasında yeni istekleri kabul edip bitenleri çıkararak yığını neredeyse sürekli dolu tutar:

<!--en:62053be5-->
![Aşağıdaki oyuncak zamanlayıcıda olduğu gibi 5, 2, 7 ve 3 çıktı belirteçli isteklere hizmet veren iki yığın yuvası. Statik yığınlama her yığını en uzun üyesine kadar doldurur; sürekli yığınlama ise boşalan yuvayı bir sonraki adımda yeniden doldurur ve işi 12 adım yerine 9 adımda tamamlar.](../img/tools-continuous-batching.svg)

<!--en:08e1a195-->
Aşağıdaki oyuncak zamanlayıcı bu ana fikri birkaç satırda yakalar. :exref:`ex_model-serving-arrivals` alıştırması bunu geliş zamanları ve bir bellek bütçesiyle genişletir:

<!--en:142f2586-->
**Sayfalanmış KV önbelleği.** Etkin her dizinin anahtar-değer önbelleği uzunluğuyla birlikte büyür. vLLM'in PagedAttention :cite:`Kwon.Li.Zhuang.ea.2023` yöntemi bu alanı tıpkı sanal bellek gibi sabit boyutlu bloklar halinde ayırır ve bir zamanlar yığın boyutlarını sınırlayan bellek parçalanmasını neredeyse tamamen ortadan kaldırır. Kapasite planlaması buradan doğrudan çıkar: GPU belleği ağırlıkların *yanı sıra* eşzamanlı her dizinin önbelleğini de tutmalıdır. Dolayısıyla tek bir istek için belleğe sığan bir model yüksek eşzamanlılık altında belleği aşabilir.

<!--en:ce8ea209-->
**Önek önbellekleme.** İki istek belirteçlenmiş bir öneki (aynı sistem istemini, aynı belgeyi) paylaştığında, önbelleğe alınan anahtar ve değerleri bir kez hesaplanıp yeniden kullanılabilir:

<!--en:fd767b0c-->
![Önek önbelleği KV durumunu yalnızca belirteçlenmiş önekler eşleştiğinde yeniden kullanır, ardından her isteğin kendine özgü sonekini hesaplar.](../img/tools-prefix-cache.svg)

<!--en:a9671e2b-->
Bazı ticari API'ler sağlayıcıya göre değişen kurallar altında önbelleğe alınmış girdi belirteçleri için daha düşük ücret alır. Paylaşılan ve değişmeyen içeriği istemin değişken kısmından önceye yerleştirmek böylece hem ön doldurma süresinden hem de maliyetten tasarruf sağlar.

<!--en:761e9843-->
**Kurgusal kod çözme ve nicemleme.** Küçük bir taslak model birkaç belirteç önerir, hedef model ise bunları tek bir paralel geçişte doğrular. Önerilerin çoğu kabul edildiğinde bu yöntem hedef dağılımı bozmadan kod çözmeyi hızlandırır. Nicemleme ise kod çözme sırasında okunan bayt sayısını düşürür: ağırlık başına daha az bayt, en düşük bit genişliklerinde kalite bozulana dek saniyede daha fazla belirteç demektir. Güncel NVIDIA tensör çekirdekleri FP8 (Hopper ve Ada nesillerinden itibaren) ve NVFP4 (Blackwell neslinden itibaren) biçimlerini destekler; ayrıca vLLM ve SGLang 4 bit AWQ ağırlıklarını da yükler. Yerel ortamda GGUF biçimleri aynı rolü üstlenir.

<!--en:b10e1541-->
## İşletim

<!--en:f5398fb9-->
Bir portu dinleyen bir motor, paylaşımlı bir hizmetin ihtiyaç duyduğu denetimlerden hâlâ yoksundur. Kimlik doğrulamayı, TLS şifrelemesini ve hız sınırlarını motorun önündeki bir vekil sunucuya koyun ve motorun kendi portunu dışarıya açmayın. Kabul denetimi, istekleri bellek yetersizliği hatası aldıktan sonra değil, bellek tükenmeden *önce* reddetmeli veya kuyruğa almalıdır. Terk edilen üretimlerin hesaplama tüketmeyi bırakması için istemci iptallerini motora iletin. TTFT, TPOT ve uçtan uca gecikmeyi kapalı döngü istemci ortalamaları olarak değil, gerçekçi geliş örüntüleri altında p50 ve p95 yüzdelikleri olarak ölçün. Ham istemleri varsayılan olarak günlüğe kaydetmekten kaçının. Model, belirteçleyici, nicemleme ve motor sürümlerini birlikte sabitleyin: daha hızlı çalışan ama farklı yanıt veren bir sunucu başka bir sistemdir; bu nedenle yeni sürümleri gecikme kadar görev kalitesine göre de denetleyerek devreye alın.

<!--en:e0a2b9d7-->
Artık bir modelin ve kullanıcı önbelleklerinin bir karta sığıp sığmayacağını ve önce hangi motorun denenmesi gerektiğini tahmin edebilirsiniz. Bir sunucunun yük altında istekleri nasıl kabul edip sıralaması gerektiği ise açık bir sorudur; alıştırmalardaki benzetimciler bu konuyu araştırır.

<!--en:30ac03ff-->
## Özet

<!--en:bcb43b23-->
Sunum gecikmesi, ilk belirtece kadar geçen süreyi (TTFT) belirleyen hesaplama sınırlı ön doldurma ile çıktı belirteci başına süreyi (TPOT) belirleyen bant genişliği sınırlı kod çözme olarak ikiye ayrılır; yerel ortamda Ollama, LM Studio veya MLX seçeneklerinden paylaşımlı hizmetlerde vLLM veya SGLang'a ve büyük NVIDIA filolarında Dynamo destekli TensorRT-LLM'e kadar iş yüküne uygun motoru seçin. Yerelde GGUF biçimlerindeki, sunucularda ise AWQ, FP8 veya NVFP4 biçimlerindeki nicemleme, en düşük bit genişliklerinde kalite bozulana dek tasarruf edilen ağırlık baytlarını doğrudan daha hızlı belirteç üretimine dönüştürür. Modern motorlar sürekli yığınlamayı, sayfalanmış KV önbelleklerini, önek önbelleklemeyi ve kurgusal kod çözmeyi bir araya getirirken, ne kadar önek durumunun yeniden kullanılabileceğini istemci tarafındaki istem sıralaması belirler. OpenAI uyumlu sohbet tamamlama API'si istemci kodunu yerel ve bulut sunucuları arasında taşınabilir tutsa da ince davranış farkları nedeniyle motor değiştirmeden önce küçük bir uyumluluk testi çalıştırmak gerekir. Son olarak bellek kapasitesi model ağırlıklarının yanında eşzamanlı her kullanıcının KV önbelleğini de barındırmalıdır; üretim ortamındaki kurulumlar ise kabul denetimi, istemci iptal yayılımı, kuyruk gecikmesi izleme ve birlikte sabitlenmiş model ile motor sürümleri gerektirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:6088e58b-->
1. **Yığın boyutu sınırları.** `vllm serve Qwen/Qwen3-8B` komutu, bf16 ağırlıkları $B_w = 16.4$ GB yer kaplayan, $L = 36$ katmana ve $d_h = 128$ boyutlu $H_\textrm{kv} = 8$ anahtar-değer başına sahip bir modeli sunar. Önbelleği de bf16 biçiminde saklanır. Bu modeli bellek bant genişliği $\beta = 3.35$ TB/s ve yoğun bf16 hızı 989 TFLOP/s olan bir H100 SXM üzerinde sunun (:numref:`tab_gpu_specs`). Bir kod çözme adımı tüm yığın için ağırlıkları bir kez ve etkin her dizinin önbelleğini okur. Her biri önbellekte $n$ belirteç tutan $b$ dizi için adım süresi ve dolayısıyla her dizinin çıktı belirteci başına süresi yaklaşık olarak şöyledir:

   $$t(b) = \frac{B_w + b\, n\, B_\textrm{kv}}{\beta},$$

   burada $B_\textrm{kv}$ belirteç başına önbellek boyutudur.
    1. Her katman her anahtar-değer başı ve belirteç için bir anahtar ve bir değer vektörü saklar; dolayısıyla $B_\textrm{kv} = 2 \cdot L \cdot H_\textrm{kv} \cdot
       d_h \cdot (\textrm{bytes per element})$ olur (:numref:`sec_kv-cache`). $B_\textrm{kv}$ değerini hesaplayın. $n = 2048$ ve $b \in \{1, 8, 64, 256\}$ için TPOT değerini ve $b / t(b)$ iş hacmini bulun. $b$ büyüdükçe iş hacmi hangi değere yaklaşır ve bunu $t(b)$ ifadesindeki hangi terim belirler? 8.2 milyar parametre için parametre ve belirteç başına 2 FLOP sayın ve bf16 hızıyla karşılaştırarak $b = 256$ noktasındaki adımın hâlâ bellek trafiğiyle sınırlı olduğunu doğrulayın.
    1. Etkileşimli bir hizmet en fazla 20 ms TPOT vaat ediyor. Çalıştırabileceği en büyük yığın boyutu nedir? :numref:`tab_serving_workloads` içindeki çevrim dışı bir puanlama işi bunun yerine hangi yığını seçerdi ve neden?
    1. Motorun ağırlıklar ve önbellek için kartın 72 GB'ını kullandığını ve dizilerin ortalama 2048 belirteç tuttuğunu varsayın. Sayfalanmış önbelleklerden önce sunucular her istek için en büyük uzunluğu kadar tek bir bitişik bölge ayırırdı. Her dizi 32 768 belirteçlik `--max-model-len` alanını ayırdığında belleğe kaç dizi sığar? Ayrılan önbelleğin hangi kesri gerçekte belirteç durumlarını tutar? :citet:`Kwon.Li.Zhuang.ea.2023` bu tür sistemlerde %20.4 ile %38.2 arasında değerler ölçmüştür. Sizin bulduğunuz kesir neden daha düşüktür? Önbellek 16 belirteçlik bloklar halinde ayrıldığında kaç dizi sığar? Kısmen dolu blokların boşa harcadığı belleğe üst sınır koyun.
    1. İki tahsis şemasının her birinde etkileşimli hizmetin yığın boyutunu hangi sınır belirler: bellek mi, yoksa TPOT hedefi mi?
   :exlabel:`ex_model-serving-batch-limits`

<!--en:20d06a0f-->
1. [code] **Uyumluluk testi.** :numref:`subsec_model-serving-contract`, motor değiştirmeden önce küçük bir uyumluluk testi çalıştırılmasını önerir.
    1. :numref:`subsec_model-serving-contract` içindeki `openai` istemcisini kullanarak dört denetim çalıştıran ve hangilerinin geçtiğini raporlayan bir `conformance(base_url, model)` fonksiyonu yazın. Her denetim boş olmayan bir `content` alanı da şart koşmalıdır. Birincisi, 0 sıcaklığındaki özdeş iki istek aynı metni döndürmelidir. İkincisi, `max_tokens=8` parametreli bir istek `"length"` değerine eşit `finish_reason` ile bitmeli ve `usage` içinde en fazla 8 tamamlama belirteci bildirmelidir. Üçüncüsü, modelden `stop=["7"]` ile 1'den 20'ye kadar saymasını isteyen bir istek 7 rakamını içermeyen bir metin döndürmelidir. Dördüncüsü, 0 sıcaklığında `stream_options={"include_usage": True}` ile gönderilen akışlı bir istek, birleştirilmiş içeriği ve son `usage` alanı akışsız aynı istekle bire bir aynı olan parçalar üretmelidir. Testi CPU üzerinde çalışan `qwen3:0.6b` gibi küçük bir modelle Ollama üzerinde ve seçeceğiniz ikinci bir OpenAI uyumlu sunucu üzerinde çalıştırın. Hangi denetimler başarısız olur ve neden?
    1. Bir vLLM sunucusunda birinci denetim sunucu boştayken geçer, ancak başka istemciler istek gönderirken ara sıra başarısız olur. Sıcaklık 0 iken hiçbir örnekleme yapılmaz. Bu başarısızlığı açıklayın.
    1. İki sunucu aynı modeli aynı belirteçleyiciyle yükleyip aynı iletileri aldığı halde birkaç belirteç farklı `usage.prompt_tokens` değerleri bildiriyor. İki olası neden belirtin. Böyle bir fark faturalandırmanın ötesinde istemci için neden önemlidir?

<!--en:269bd065-->
1. [code] **Bir etmen için önek önbelleği.** Bir kodlama etmeni modeli 30 kez çağırıyor. İlk istem 20 000 belirteçlik bir sistem istemi ve depo bağlamı içeriyor. Sonraki her istem önceki istemi tekrarlıyor ve sonuna modelin önceki yanıtı ile araç sonucundan oluşan 1000 belirteç ekliyor.
    1. Önek önbelleklemesi olmadan ve daha önceki her istemi saklayan bir önbellekle motor 30 çağrı boyunca toplam kaç istem belirtecine ön doldurma yapmalıdır? Bir sağlayıcı önbelleğe alınmış belirteçler için girdi fiyatının onda birini alıyor. Önbelleksiz girdi faturasının hangi kesri geriye kalır?
    1. vLLM yalnızca tam blokları önbelleğe alır ve her bloğu bir önceki bloğun anahtarı ile bloğun kendi belirteç kimliklerinin bir özetiyle adresler. Bu şemayı 16 belirteçlik bloklarla, hesaplanacak belirteç sayısını döndüren ve yeni tam blokları `cache` kümesine ekleyen bir `prefill_tokens(cache, tokens)` fonksiyonu olarak gerçekleştirin. Etmeni rastgele belirteç kimlikleriyle benzetimleyin ve sonucu ilk alt problemdeki sayımınızla karşılaştırın. Bir bloğun anahtarı neden bir önceki bloğun anahtarını da içerir?
    1. Etmen çerçevesi sistem isteminin ilk satırına saniye hassasiyetinde güncel saati yazıyor. Benzetimi yeniden çalıştırın. Zaman damgası bunun yerine nereye konmalıdır?
    1. Bir erişim uygulaması paylaşılan bir sistem isteminin ardına 50 belgeden üçünü ilgi sırasına göre yerleştiriyor. İki istek aynı üç belgeyi farklı sıralarda getiriyor. İkinci istek hangi blokları yeniden kullanır? Yeniden kullanımı yükselten bir sıralama önerin ve bunun neyden ödün verdiğini belirtin.

<!--en:59bb69c7-->
1. [code] **Gelişler ve bellek bütçesi.** ● `timeline` oluşturan hücreyi zamanın kod çözme adımları halinde ilerlediği bir benzetimciye genişletin. $i$. istek $a_i$ adımında gelir, $P_i$ belirteçlik bir isteme sahiptir ve kabul edildiği adımdan itibaren adımda bir tane olmak üzere $T_i$ belirteç üretir. Sunucu en fazla 64 diziyi aynı anda çalıştırır ve en fazla 32 768 belirteçlik önbellek tutar; her dizi kendi istemini ve o ana dek ürettiği belirteçleri bellekte tutar. Gelişleri adımda ortalama $\lambda$ istek veren bir Poisson sürecinden çekin; $P_i$ değerini düzgün dağılımla alt sınırı 100 ve üst sınırı 1,000, $T_i$ değerini ise ortalaması 200 olan üstel bir değişkene bir eklenip aşağı yuvarlanmış ve `max_tokens = 1024` ile sınırlandırılmış olarak çekin. İlk belirtece kadar geçen süreyi geliş anından üretilen ilk belirtece kadar adım cinsinden ölçün.
    1. Önbellek istem artı bir isteğin ihtiyaç duyabileceği en yüksek miktar olan `max_tokens` değerini tutabildiğinde istekleri ilk gelen ilk hizmet alır sırasıyla kabul edin. Halihazırda 50 istek bekliyorsa yeni gelen isteği reddedin. $\lambda \in \{0.05, 0.1, 0.15, 0.2\}$ için adım başına üretilen belirteç sayısını, p50 ve p95 TTFT değerlerini ve reddedilme oranını raporlayın.
    1. Bunun yerine bir isteği, önbellek istem artı bir belirteci tutabildiği her durumda kabul edin. Etkin diziler önbelleği aştığında en son kabul edileni kesintiye uğratın, önbelleğini boşaltın ve yeniden kabul edildiğinde önbelleğini baştan hesaplaması için kuyruğun en başına geri koyun. Ölçümleri tekrarlayın. Benzetimci ön doldurma için süre yazmaz. Gerçek bir sunucuda yeniden hesaplama hangi kaynağı harcar; önbelleği CPU belleğine takas etmek bunun yerine hangi kaynağı harcardı? Ön doldurma için süre yazmak ilk alt problemle yaptığınız karşılaştırmayı nasıl değiştirirdi?
    1. Kuyruğu kalan belirteç sayısına göre en kısa olan önce gelecek biçimde sıralayın ve $\lambda = 0.2$ değerinde her iki kabul kuralını da çalıştırın. Bu sıralamayı tüm isteklerin p95 TTFT değeri ve en uzun çıktılı %5 isteğin p95 TTFT değeri üzerinde ilk gelen ilk hizmet alır sırasıyla karşılaştırın.
    1. Bir sunucu `max_tokens` sınırını bilir ama $T_i$ değerini bilmez. Kuyruğu bunun yerine neye göre sıralayabilir ve üçüncü alt problemdeki kazancın ne kadarını korumasını beklersiniz?
   :exlabel:`ex_model-serving-arrivals`

<!--en:da8f655b-->
1. **Kurgusal örnekleme.** ● :citet:`Leviathan.Kalman.Matias.2023` çalışmasının kurgusal kod çözme yönteminde, sonraki belirteç dağılımı $q$ olan bir taslak model $x \sim q$ belirtecini önerir ve sonraki belirteç dağılımı $p$ olan hedef model bunu $\min(1, p(x) / q(x))$ olasılıkla kabul eder. Reddedilme durumunda belirteç bunun yerine şu artık dağılımdan çekilir:

   $$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_{x'} \max(0, p(x') - q(x'))}.$$

    1. Üretilen belirtecin $p$ dağılımına uyduğunu ve kabul olasılığının $\beta = \sum_x \min(p(x), q(x))$ olduğunu gösterin.
    1. Her turda taslak model arka arkaya $\gamma$ belirteç önerir ve hedef modelin tek bir geçişi bunların tümünü puanlar. Hedef model ilk redde kadar kabul edilen belirteçleri ve ardından (bir redden sonra $p'$ dağılımından veya tüm $\gamma$ belirteç kabul edildiğinde $p$ dağılımından çekilen) kendisinin bir belirtecini üretir. $\alpha$, ilk alt problemdeki kabul olasılığı $\beta$ değerinin dizi konumları üzerindeki ortalaması olsun ve her taslak belirtecin bağımsız olarak $\alpha$ olasılıkla kabul edildiğini varsayın. Bir turun beklenti anlamında $(1 - \alpha^{\gamma + 1}) / (1 - \alpha)$ belirteç ürettiğini gösterin. Bir taslak adımı hedef adım süresinin $c$ kesri kadar, puanlama geçişi ise bir hedef adımı kadar sürsün. Yalın kod çözmeye göre beklenen hızlanmayı türetin ve $c = 0.05$ ile $\alpha \in \{0.6, 0.8, 0.9\}$ için en iyi $\gamma$ değerini bulun.
    1. Puanlama geçişi yalnızca bellek trafiğiyle sınırlı kaldığı sürece bir hedef adımı kadar sürer. Bir sunucu $b$ diziyi birlikte çözer ve her dizi tur başına $\gamma + 1$ konumu puanlar. Önbelleği ihmal edin, ağırlıkları bf16 biçiminde saklayın ve parametre ile belirteç başına 2 FLOP sayın. $\gamma = 4$ için :exref:`ex_model-serving-batch-limits` alıştırmasındaki H100 üzerinde geçiş hangi $b$ değerinin üzerinde hesaplama sınırlı hale gelir? Bu sonuç tek bir kullanıcıya kıyasla yoğun bir sunucuda kurgusal kod çözme hakkında ne ima eder?

<!--en:5335d342-->
1. [extended] **Yük altında yararlı iş hacmi.** ●● :exref:`ex_model-serving-arrivals` alıştırmasındaki benzetimcinizi, ağırlıklar ve sayfalanmış önbellek için 72 GB ayrılmış :exref:`ex_model-serving-batch-limits` alıştırmasındaki H100 üzerinde çalışan Qwen3-8B için saati kod çözme adımları yerine saniye cinsinden işleyen bir benzetimciye dönüştürün. Bir adım, $p$ istem belirtecini ve birlikte toplam $K$ önbellekli belirteç tutan $b$ kod çözme dizisinin her biri için birer belirteci işler. $N$ parametre, yoğun bf16 hızı $F$ ve :exref:`ex_model-serving-batch-limits` alıştırmasındaki gösterimle adım süresi şöyledir:

   $$t_\textrm{step} = \max\left(\frac{2N(p + b)}{F}, \frac{B_w + K B_\textrm{kv}}{\beta}\right),$$

   bu ifade dikkat puanlarının FLOP maliyetini ihmal eder. İstekler saniyede $\lambda$ istek hızında bir Poisson süreciyle gelir; istem uzunlukları 500 ile 4000 belirteç arasında düzgün dağılımlıdır, çıktı uzunlukları ise ortalaması 250 olan üstel bir değişkene bir eklenip aşağı yuvarlanmış ve 2048 ile sınırlandırılmıştır. Bir istek, TTFT süresi en fazla 1 s ve çıktı belirteçleri arasındaki ortalama süre olan TPOT değeri en fazla 50 ms olduğunda yararlı iş hacmine sayılır.
    1. Kabul edilen her isteme tek bir adım içinde tam ön doldurma yapın. Benzetimden önce $t_\textrm{step}$ üzerinden doygunluk hızını tahmin edin. Ardından $\lambda$ hızını hafif yükten doygunluğun oldukça ötesine kadar tarayın ve saniyedeki istek cinsinden iş hacmi ile yararlı iş hacmini çizdirin. Yararlı iş hacmi hangi noktada tepe yapar ve tahmininizle nasıl karşılaştırılır?
    1. Uzun bir istemin tam ön doldurması, kod çözmekte olan her dizinin bir sonraki belirtecini geciktirir. Bir adımdaki belirteç sayısını (kod çözme belirteçleri dahil) bir bütçeyle sınırlayan ve istemi birkaç adıma yayan parçalı ön doldurmayı gerçekleştirin :cite:`Agrawal.Kedia.Panwar.ea.2024`. Belirteç bütçeleri olarak 512, 2,048, ayrıca 8192 değerleri için taramayı tekrarlayın. Hangi bütçe yararlı iş hacmini en büyütür? Yanıt iki SLO hedefine nasıl bağlıdır?
    1. TTFT hedefi artık karşılanamayacak duruma gelir gelmez isteği reddeden bir kabul denetimi ekleyin. Bu denetim doygunluğun ötesinde yararlı iş hacmini nasıl değiştirir? Kabul denetimi olmadığında iş hacmi yüksek kalırken yararlı iş hacminin neden çöktüğünü açıklayın.
    1. Her istemcinin 10 s sonra isteğini terk edip bir kez daha gönderdiğini varsayın. Sunucu terk edilen istekleri üretmeyi sürdürdüğünde ve onları iptal ettiğinde yararlı iş hacmini karşılaştırın.
    1. Reddedilen istekleri de hedefi kaçırmış sayarak gelen tüm isteklerin en az %90'ının her iki SLO hedefini de karşıladığı en yüksek istek hızını ve buna ulaşan yapılandırmayı belirtin.

<!--en:75a07f82-->
[Tartışmalar](https://d2l.discourse.group/t/36847)

<!--en:fbd44802-->
Model sunumu: ön doldurma ve kod çözme, sürekli yığınlama, PagedAttention ve SLO hedefleri<br>**TTFT ve TPOT · yararlı iş hacmi · GGUF ve AWQ/FP8 · vLLM ve SGLang · sürekli yığınlama · PagedAttention · önek önbellekleme · kurgusal kod çözme**

<!--en:925423d1-->
::: {.slide title="Tek Kullanıcılı Not Defterlerinden Çok Kullanıcılı Sunuma"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:bbb39ad7-->
- **Ardışık sunum neden çöker?** İki saniyelik 100 isteği arka arkaya çalıştırmak, ağırlıkları 100 ayrı kez bellekten akıtırken ($98\%$ ALU boşta) 100. kullanıcıyı **3 dakikadan fazla** bekletir.

<!--en:f16e4aae-->
- **Dinamik yığınlama kod çözmeyi neden dönüştürür?** Eşzamanlı $b$ kullanıcıyı birlikte ilerletmek $16.4\text{ GB}$ model ağırlıklarını tüm $b$ kullanıcı için **adımda tek bir kez** okur ve iş hacmini $30\text{--}50\times$ katına çıkarır.

<!--en:ce006152-->
::: {.slide title="Üretimin İki Evresi: Ön Doldurma ve Kod Çözme"}

<!--en:0a9c33e3-->
[İş Yükü Anatomisi]{.kicker}

<!--en:5f8df57e-->
Her üretici istek, kullanıcıların doğrudan hissettiği iki gecikme ölçütüne karşılık gelen fiziksel olarak farklı iki hesaplama rejiminden geçer:

<!--en:0bd5a4e7-->
- **1. İstem ön doldurma $\to$ İlk belirtece kadar geçen süre (TTFT):**
  - Başlangıç KV önbelleğini doldurmak üzere tüm $p$ istem belirtecini paralel işler.
  - Aritmetik yoğunluğu yüksektir (**hesaplama sınırlı**); ilk sözcük belirene kadar geçen bekleme süresini belirler.

<!--en:79e9d361-->
- **2. Otoregresif kod çözme $\to$ Çıktı belirteci başına süre (TPOT):**
  - Adım ve etkin dizi başına bir yeni belirteç üretir.
  - Aritmetik yoğunluğu düşüktür (**bellek bant genişliği sınırlı**); akan metnin okuma hızını belirler ($\text{tok/s} = 1/\text{TPOT}$).

<!--en:4e0e602c-->
::: {.slide title="Gecikme SLO Hedefleri, Ham İş Hacmi ve Yararlı İş Hacmi"}

<!--en:bb40f9ca-->
[Üretim Ölçütleri]{.kicker}

<!--en:cc5cde65-->
- **Hizmet düzeyi hedefleri (SLO):** Hem ilk belirtece kadar geçen süreyi (örneğin $\text{TTFT} \le 1.0\text{ s}$) hem de çıktı belirteci başına süreyi ($\text{TPOT} \le 50\text{ ms}$ veya kullanıcı başına $\ge 20\text{ tok/s}$) sınırlar.

<!--en:b3ee6d35-->
- **Yararlı iş hacmi ve ham iş hacmi:** Aşırı yük altında kuyruk derinliği patlar; bu nedenle ham belirteç/s hızı $100\%$ tepe değerine yakın kalsa bile **yararlı iş hacmi (SLO uyumlu istek/s) sıfıra doğru çöker**.

<!--en:f211de96-->
::: {.slide title="Sunum Yığınını İş Yüküyle Eşleştirme (Kasım 2026)"}

<!--en:ec4fd786-->
[Motor Manzarası]{.kicker}

<!--en:8221a62b-->
- **Yerel ve çevrim dışı toplu işleme:** Tek kullanıcılı yerel gizlilik için **Ollama / LM Studio** (`llama.cpp` GGUF) veya **MLX**; veri kümesi puanlamasında ABD doları başına belirteci en büyütmek için **vLLM çevrim dışı kipini** kullanın.

<!--en:ef593be1-->
- **Çevrim içi API'ler ve veri merkezi filoları:** Düşük gecikmeli çok kullanıcılı hizmetler için **vLLM** veya **SGLang** (RadixAttention önek ağacı); ayrıştırılmış çok düğümlü filolar için **NVIDIA Dynamo + TensorRT-LLM** kullanın.

<!--en:32def55e-->
::: {.slide title="Yerel Sunum Motorları ve GGUF Nicemlemesi"}

<!--en:faa801e1-->
[Tek Kullanıcılı Çıkarım]{.kicker}

<!--en:472fe4f7-->
- **Qwen3-8B ($8.2\text{B}$) GGUF bellek ayak izleri:** `Q4_K_M` ($\sim 4.9\text{ bits/w}$) $\sim 5.2\text{ GB}$, `Q5_K_M` $\sim 5.8\text{ GB}$ ve `Q8_0` $\sim 8.7\text{ GB}$ yer kaplar.

<!--en:73b8563b-->
- **Kapasite + hız + KV önbelleği:** 4 bit ağırlıklar 8 bite kıyasla 1 yığınlı kod çözme hızını neredeyse ikiye katlar ve 16 GB'lık bir kartta 32K BF16 KV önbelleği ($\sim 4.8\text{ GB}$) için yer bırakır.

<!--en:1ee27c3c-->
::: {.slide title="Yığınlanmış Kod Çözme Aritmetiği ve TPOT Tavanı"}

<!--en:240528a6-->
[Çok Kullanıcılı Çatı Çizgisi]{.kicker}

<!--en:9ba668f9-->
- **H100 üzerinde Qwen3-8B (BF16) ($\beta = 3.35\text{ TB/s}$, $n = 2{,}048$):** $b$ değerini $1 \to 64$ aralığında ölçeklemek TPOT süresini yalnızca $2.1\times$ artırırken ($5.0 \to 10.7\text{ ms}$) iş hacmini **$30\times$** katlar ($201 \to 6{,}000\text{ tok/s}$).

<!--en:fb596ed5-->
- **SLO ve KV tavanı:** $20\text{ ms}$ düzeyindeki bir TPOT SLO hedefi yığın boyutunu $b_{\max} = 167$ ($8{,}350\text{ tok/s}$) ile sınırlar ve $\beta/(n B_{\text{kv}}) \approx 11{,}090\text{ tok/s}$ olan KV önbellek tavanına yaklaşır.

<!--en:3e94836c-->
::: {.slide title="Sunucu Motorları: vLLM, SGLang, TensorRT-LLM, Dynamo"}

<!--en:1951c28f-->
[Çok Kullanıcılı Mimariler]{.kicker}

<!--en:b3d9f40a-->
- **vLLM ve SGLang:** vLLM; PagedAttention, sürekli yığınlama ve OpenAI uyumlu sunumu (`vllm serve`) standartlaştırır; SGLang'ın **RadixAttention** yapısı ise çok turlu etmenler için KV önbelleklerini bir radiks ağacında saklar.

<!--en:b040a898-->
- **TensorRT-LLM ve NVIDIA Dynamo:** TensorRT-LLM donanıma ayarlı FP8/NVFP4 çekirdekleri derlerken, Dynamo öneke duyarlı yönlendirmeyle **ön doldurma ve kod çözmeyi ayrı GPU havuzlarına** ayırır.

<!--en:56561445-->
::: {.slide title="OpenAI API Sözleşmesi ve Uyumluluk Testi"}

<!--en:64d679f3-->
[Taşınabilir İstemci Kodu]{.kicker}

<!--en:8c938eaf-->
Yerel ve sunucu motorları OpenAI Sohbet Tamamlama şemasını gerçekleştirdiği için istemci uygulamaları yalnızca `base_url` ve `model` değiştirerek dizüstündeki Ollama'dan buluttaki vLLM kümesine geçebilir:

<!--en:2297e73e-->
- **Aynı API şemaları davranışta neden ayrışır?**
  - Farklı sohbet şablonu Jinja boşlukları ve BOS belirteçleri `usage.prompt_tokens` sayısını kaydırır ve bağlam bütçesini farklı tüketir.
  - Akış kullanım parçaları (`stream_options`), `stop` dizgesi kırpması ve yapılandırılmış çıktı dilbilgisi motorları sunucuya göre değişir.
  - **Yığın boyutuna bağlı belirlenimsizlik:** `temperature=0` seçilse bile yoğun bir vLLM sunucusu istekleri değişken yığın şekillerinde gruplar; bu da kayan nokta indirgeme sırasını birbirine yakın argmax eşitliklerini çevirecek kadar değiştirir.

<!--en:651358c8-->
::: {.slide title="Sürekli Yığınlama: Statik Dolgu İsrafını Giderme"}

<!--en:315be2e8-->
[Motor Tekniği 1]{.kicker}

<!--en:beca1164-->
Statik yığınlama en uzun üretim bitene kadar $b$ isteği birbirine kilitler ve kısa yanıtlar erken bittiğinde GPU yuvalarını boşa harcar:

<!--en:e2374378-->
- **Yineleme düzeyinde zamanlama (sürekli yığınlama):**
  - *Her bir kod çözme adımının* sonunda motor `<eos>` üreten veya `max_tokens` sınırına ulaşan dizileri denetler.
  - Biten diziler KV önbellek bloklarını serbest bırakarak hemen çıkar; kuyrukta bekleyen istekler hemen bir sonraki adımda yığına girer.

<!--en:f04035e4-->
- **2 yuvada `[5, 2, 7, 3]` çıktı belirteçli isteklerin sonucu:** Sürekli yığınlama dört isteğin tamamını **12 yerine 9 kod çözme adımında** bitirir ($25\%$ daha az adım; yuva doluluğu $71\%$ düzeyinden $94\%$ düzeyine çıkar).

<!--en:9c345563-->
::: {.slide title="Sürekli Yığınlama Zamanlayıcısını Kodda Benzetimleme"}

<!--en:86fa69b7-->
[Çalıştırılabilir Zamanlayıcı]{.kicker}

<!--en:956d53cb-->
On satırlık Python kodu, yineleme düzeyindeki bir sürekli yığınlama döngüsünün çekirdek durum makinesini yakalar:

<!--en:24d8be3d-->
- **Adım adım yuva doldurma:**
  - Adım 1 `(5, 2)` ile başlar. 2 adım sonra 2 belirteçlik istek biter (geriye `(3,)` kalır) ve 7 belirteçlik istek hemen 2. yuvayı alır (`(3, 7)`).
  - İlk istek 5. adımda bittiğinde son 3 belirteçlik istek, 4 belirteci kalan 7 belirteçlik isteğin yanına katılır (`(4, 3)`) ve en sonda yalnızca 1 tek doluluklu kuyruk adımı kalır.

<!--en:0a78e147-->
::: {.slide title="PagedAttention ve KV Önbelleği Kapasite Planlaması"}

<!--en:993f397d-->
[Motor Tekniği 2]{.kicker}

<!--en:e64996d6-->
- **Bitişik ayırma israfı (`max_len=32,768`):** $55.6\text{ GB}$ boş H100 VRAM içinden dizi başına $4.83\text{ GB/seq}$ ayırarak yalnızca **$b = 11$ dizi** sığdırır ve $n = 2{,}048$ uzunluğunda ayrılan KV belleğinin $93.7\%$ kadarını boş bırakır.

<!--en:065fdfad-->
- **PagedAttention (16 belirteçlik sanal bloklar):** $2.36\text{ MB}$ boyutlu blokları talep üzerine ayırır ($< 0.7\%$ iç israf); eşzamanlı kapasiteyi **$16.7\times$ artırarak $b = 184$ diziye** çıkarır ve böylece önce $20\text{ ms}$ TPOT SLO kısıtı ($b = 167$) bağlayıcı olur.

<!--en:ae76088e-->
::: {.slide title="Önek Önbellekleme ve Önbellek İsabeti İçin İstem Mühendisliği"}

<!--en:8cc6044e-->
[Motor Tekniği 3]{.kicker}

<!--en:724274b8-->
İstekler bire bir aynı başlangıç belirteç dizisini (sistem yönergeleri, az örnekli şablonlar veya depo bağlamı) paylaştığında, **önek önbellekleme** ön doldurmayı yeniden çalıştırmadan önceden hesaplanmış KV bloklarını yeniden kullanır:

<!--en:d13f2600-->
- **Zincirleme blok özetleme:** Nedensel özdikkatte belirteç gösterimleri kendisinden önceki her belirtece bağlı olduğundan, her 16 belirteçlik blok $\text{hash}(\text{parent\_block\_key}, \text{token\_ids})$ anahtarıyla adreslenir.

<!--en:adcaf5c9-->
- **30 turlu kodlama etmeni ($20\text{K}$ temel bağlam + tur başına eklenen $1\text{K}$):**
  - Önbelleksiz ön doldurma $\sum_{k=0}^{29} (20 + k)\text{K} = \mathbf{1{,}035{,}000\text{ tokens}}$ hesaplar.
  - Önek önbellekleme yalnızca $20\text{K} + 29 \times 1\text{K} = \mathbf{49{,}000\text{ tokens}}$ hesaplar (**$21\times$ daha az ön doldurma işi**).

<!--en:ec27b42a-->
- **İstem tasarım kuralı:** Bir sistem isteminin 1. satırına asla saniye hassasiyetinde zaman damgası koymayın; koyarsanız özet zinciri 0. bloktan itibaren geçersiz kalır. Değişken üst verileri istemin *sonuna* yerleştirin.

<!--en:a89d9df7-->
::: {.slide title="Kurgusal Kod Çözme ve Sunucu Nicemlemesi"}

<!--en:8f14c006-->
[Motor Tekniği 4]{.kicker}

<!--en:99ef6cb8-->
- **Taslak üretme ve paralel doğrulama:** Küçük bir taslak model $q$ ($c \ll 1$ maliyetli) $\gamma$ belirteç önerir; tek bir hedef geçişi $p$ tüm $\gamma+1$ belirteci paralel doğrulayarak tam hedef dağılımı korur ($\alpha=0.8, \gamma=4, c=0.05$ için $2.80\times$ hızlanma).

<!--en:82cb739c-->
- **Yoğun sunucu uyarısı:** Paralel doğrulama yalnızca bellek sınırlı rejimde bedavadır; H100 ($I^* \approx 295$) üzerinde $b > 295/(\gamma+1) = 59$ olan her yığın hesaplama sınırlı hale gelir.

<!--en:cd977368-->
::: {.slide title="Parçalı Ön Doldurma, Kabul Denetimi ve İşletim"}

<!--en:804dd38b-->
[Üretim Güvenilirliği]{.kicker}

<!--en:b1542776-->
- **Parçalı ön doldurma:** Uzun 16K istemleri sabit adım bütçelerine (örneğin adımda $2{,}048$ belirteç) böler ve etkin kod çözme belirteçlerini aynı adıma bindirerek ön doldurma patlamalarının TPOT süresini sıçratmasını önler.

<!--en:b4716b67-->
- **Kabul, iptal ve birlikte sabitleme:** Kuyruk derinliği TTFT SLO hedefini aştığında yeni gelenleri erken reddedin, kopan HTTP akışlarını durdurun, öne TLS/kimlik doğrulama/hız sınırı vekili koyun ve `(model_sha, tokenizer, quant, engine)` dörtlüsünü birlikte sabitleyin.

<!--en:d16e92a8-->
::: {.slide title="Kavram Kontrolü: KV Önbelleği, Yığınlama ve Önek Yeniden Kullanımı"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:a2fc0fd0-->
Sunum sistemleri aritmetiğinizi şu üç senaryoda sınayın:

<!--en:9a741ecd-->
1. Erişim destekli üretim (RAG) yapan bir hizmette paylaşılan 2000 belirteçlik sistem isteminin ardından 50 belgelik derlemden getirilen 3 belge geliyor. İstek 1 `[Doc A, Doc B, Doc C]`, İstek 2 ise `[Doc B, Doc A, Doc C]` getiriyor. Blok özetlemeli önek önbellekleme altında İstek 2 hangi KV bloklarını yeniden kullanır ve önbellek isabetini nasıl artırabilirsiniz?

<!--en:040a11d1-->
2. Qwen3-8B sunan H100 kartımızda ($n = 2{,}048$ ortalama bağlam, $72\text{ GB}$ bellek bütçesi) hizmet $\text{TPOT} \le 20\text{ ms}$ SLO hedefi uyguluyor ($b_{\max,\text{SLO}} = 167$). Bitişik `max_model_len=32768` tahsisi ($b_{\max,\text{mem}} = 11$) ile PagedAttention ($b_{\max,\text{mem}} = 184$) altında her bir durumda yığın boyutunu hangi kısıt sınırlar?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:e857af46-->
1. İstek 2 **yalnızca 2000 belirteçlik sistem istemini** yeniden kullanır. 2001. konumda `Doc A` yerine `Doc B` oturduğu için 2001. belirteçten itibaren her blok özeti değişir. Getirilen belgeleri **kurallı kimlik sırasına** (`[Doc A, Doc B, Doc C]`) dizmek, ilgi sırasına bağlı konumsal yanlılıktan ödün vererek alt kümeler baştaki belgeleri paylaştığında tam önek yeniden kullanımına olanak tanır.

<!--en:609faaad-->
2. **Bitişik ayırma** altında **önce bellek kapasitesi bağlayıcı olur** ($11 \ll 167$; GPU aç kalır). **PagedAttention** altında ise bellek $184$ diziyi tutabildiğinden $b = 167$ noktasında **önce $20\text{ ms}$ TPOT gecikme SLO hedefi bağlayıcı olur**.

<!--en:a2cd1cc1-->
::: {.slide title="Kavram Kontrolü: KV Önbelleği, Yığınlama ve Önek Yeniden Kullanımı (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:4b0228ef-->
3. Taslak maliyeti $c = 0.05$, kabul oranı $\alpha = 0.8$ ve $\gamma = 4$ taslak belirteci olan kurgusal kod çözmede, standart 1 yığınlı kod çözmeye kıyasla beklenen hızlanma nedir?

<!--en:23db34b8-->
**Yanıt:**

<!--en:19f1302a-->
3. Tur başına beklenen belirteç sayısı $= (1 - 0.8^5) / (1 - 0.8)$ $= 0.67232 / 0.2 = \mathbf{3.362\text{ tokens}}$ ve geçen süre $1 + 4(0.05) = \mathbf{1.20\text{ target steps}}$ olduğundan **$\mathbf{2.80\times}$ hızlanma** elde edilir.

<!--en:40b7a0d2-->
::: {.slide title="Özet: Model Sunum Sistemleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:9096ab99-->
| Sunum bileşeni | Fiziksel / algoritmik ilke | Üretim mühendisliği kuralı |

<!--en:986a80e3-->
| **Ön doldurma ve kod çözme** | Ön doldurma paralel ve hesaplama sınırlıdır; kod çözme ardışık ve bant genişliği sınırlıdır | Ön doldurmayı tensör çekirdekleri ve önek önbelleklemesiyle, kod çözmeyi yığınlama ve nicemlemeyle optimize edin |

<!--en:6c5590a7-->
| **Yığınlanmış kod çözme ölçeklemesi** | $t(b) = (B_w + b \, n \, B_{\text{kv}}) / \beta$ | KV önbellek bant genişliği $b \, n \, B_{\text{kv}}$ veya TPOT SLO hedefi $b$ değerini sınırlayana dek yığınlama $B_w$ ağırlık okumalarını amorti eder |

<!--en:09713019-->
| **Sürekli yığınlama** | Her kod çözme adımında biten dizileri çıkarıp yuvaları yeniden doldurur | Statik dolgu boşluklarını ortadan kaldırır ve GPU yuva doluluğunu yükseltir |

<!--en:e99d33b4-->
| **PagedAttention** | KV önbelleğini talep üzerine 16 belirteçlik sanal bloklarla ayırır | $\sim 90\%+$ bitişik ayırma israfını gidererek eşzamanlı yığın kapasitesini $> 10\times$ büyütür |

<!--en:0f1b10f1-->
| **Önek önbellekleme** | Eşleşen zincirleme blok özetleri boyunca KV bloklarını yeniden kullanır | Durağan sistem istemlerini ve kurallı bağlamı dinamik zaman damgalarından veya kullanıcı sorgularından *önceye* yerleştirin |

<!--en:f5d4a93f-->
| **Yararlı iş hacmi ve kabul** | Aşırı yük kuyrukları şişirir; ham iş hacmi yüksek kalırken yararlı iş hacmi çöker | Parçalı ön doldurma, TTFT tabanlı erken kabul denetimi ve istemci iptal yayılımı kullanın |
