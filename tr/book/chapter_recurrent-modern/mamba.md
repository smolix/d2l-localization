<!--en:74dd50bf-->
# Seçici Durum Uzayı Modelleri

<!--en:71a1a449-->
:numref:`sec_ssm` içindeki S4D katmanı $k$ gecikmesindeki her belirtece bire bir aynı biçimde davranır: $k$ adım önceki bir girdi ister bir paragrafın anahtar adı ister bir virgül olsun, mevcut çıktıya sabit $K_k$ evrişim ağırlığıyla katkıda bulunur. Doğal dil *içeriğe dayalı seçim* gerektirir: çoğu belirteç hızla atılabilirken, birkaç kritik belirtecin güçlü biçimde yazılması ve tümceden tümceye değişen konumlarda yüzlerce adım boyunca tutulması gerekir. Bir durum uzayı modeli neyi ne kadar süreyle koruyacağına belirteç belirteç karar verebilir mi?

<!--en:3df61953-->
Önceki bölümlerdeki iki modelin her biri yanıtın yarısını taşır:

<!--en:d6694381-->
- `MinGRU` (:numref:`sec_linear-recurrence`) sönümleme geçidini mevcut girdi belirtecinden hesapladığı için bir belirteci koruyup bir sonrakinin üzerine yazabilir; ancak geçitleri tek adımlık yarı ömürle başlar ve her kanal yalnızca tek bir skaler durum tutar.

<!--en:f8e4f3e1-->
- `S4D` (:numref:`sec_ssm`) kanal başına $N$ durum boyunca $1$ ile $\sim 700$ adım arasına yayılan yarı ömürlerle başlar; ancak dinamikleri zamanla değişmezdir.

<!--en:c765368b-->
:citet:`Gu.Dao.2023` çalışmasının Mamba mimarisiyle sunduğu *seçici* durum uzayı modelleri bu ikisini birleştirir: ayrıklaştırılmış SSM'nin $\Delta_t$ adım büyüklüğü, $\mathbf{B}_t$ yazma vektörü ve $\mathbf{C}_t$ okuma vektörüyle birlikte mevcut $\mathbf{x}_t$ girdisinin bir fonksiyonu haline gelir. $\Delta_t \to 0$ seçimi durumu dondurur ve bilgi taşımayan bir dolgu belirtecini yok sayar; $\Delta_t$ değerini büyük seçmek ise önemli bir belirteci yazar ve durumun daha önce tuttuğu bilgiyi sönümler. Dinamikler artık adıma göre değiştiğinden FFT evrişimi uygulanamaz; ancak :numref:`sec_linear-recurrence` içindeki paralel birleşmeli tarama katmanı yine $O(\log_2 T)$ turda eğitir. Aşağıda seçici kopyalama üzerinde `S4D` ve `MinGRU` modellerini kıyaslıyor, 1 durumlu seçici bir SSM'nin matematiksel olarak bir `MinGRU` geçidine eşdeğer olduğunu gösteriyor, bellek açısından verimli özel bir geri taramayla (`adjoint_scan`) `SelectiveSSM` ve `Mamba` katmanlarını kuruyor, eğitilmiş bir Mamba katmanının durumunu nasıl doldurduğunu inceliyor ve onu bayt düzeyinde WikiText-103 üzerinde değerlendiriyoruz.

<!--en:f8143667-->
## Seçici Kopyalama

<!--en:7291086b-->
:citet:`Gu.Dao.2023` tarafından önerilen yapay *seçici kopyalama* kıyaslaması, içeriğe bağlı korumayı yalıtır (:numref:`fig_selective_copy`). Kurulumumuzda bir dizi, içine $4$ işaretli simgenin (`2..9` belirteçlerinden tekdüze çekilen) *rastgele* konumlara yerleştirildiği $1{,}024$ dolgu belirtecinden (`0`) ve sondaki $4$ sorgu belirtecinden (`1`) oluşur. $j$. sorgu belirtecinde modelin $j$. işaretli simgeyi sırasıyla çıktı olarak vermesi gerekir (şans doğruluğu $1/8 = 0.125$). Simge konumları diziden diziye rastgele değiştiğinden, girdileri yalnızca $T - s$ gecikmesine göre ağırlıklandıran zamanla değişmez herhangi bir süzgeç başarısız olmak zorundadır.

<!--en:07424092-->
![Seçici kopyalama görevi. Renkli gösterilen birkaç işaretli simge, diziden diziye değişen konumlarda gri dolgu belirteçlerinin arasına dağılır; sorgu belirteçlerinde modelin simgeleri sırasıyla çıktı olarak vermesi gerekir.](../img/mdl-modernrnn-selective-copy.svg)

<!--en:6f064d9f-->
Modelleri seçici kopyalama üzerinde değerlendirmek için `train_copy`, `d2l.train_queries` kullanarak bir ağı 1500 Adam adımı boyunca (`lr=3e-3`, yığın boyutu 64) eğitir ve 1024 yeni test dizisi üzerinde sorgu doğruluğunu değerlendirir:

<!--en:dd4944da-->
Sarmalayıcı `copy_runs`, bir mimariyi `num_runs=2` bağımsız rastgele tohumla eğitir, parametre sayısını ve test doğruluklarını yazdırır ve eğitilmiş modelleri döndürür:

<!--en:24462ae2-->
Önce dizi karıştırıcısı olarak zamanla değişmez `d2l.S4D` ile girdi seçici `d2l.MinGRU` katmanlarını kullanarak $d = 48$ genişliğinde iki bloklu `d2l.SeqLM` modellerini karşılaştırıyoruz:

<!--en:ecb89d7b-->
Öngörüldüğü gibi zamanla değişmez `S4D` şans düzeyi yakınında ($\le 0.20$) kalırken, girdi seçici `minGRU` çalıştırmaya bağlı olarak yaklaşık $0.75$ ile $0.95$ arasına ulaşır. Tek adımlık geçit yarı ömürleriyle başlamasına (:numref:`sec_ssm` içindeki 1000 adımlı sabit gecikmeli geri çağırmada bu yüzden başarısız olmuştu) karşın `minGRU` modelinin burada neden başarılı olduğuna dikkat edin: seçici kopyalamada işaretli simgeler zaman zaman sorguların yakınına düşer ve geçitlere simgeleri giderek daha uzun dolgu aralıkları boyunca tutmayı öğreten kısa ufuklu gradyanlar sağlar (Alıştırma :exref:`ex_mamba-short-memories`).

<!--en:c7b30ca8-->
## Seçici Dinamikler

<!--en:13ac8514-->
### Girdiye Bağlı Adım Büyüklükleri

<!--en:d15b8501-->
Seçici SSM katmanını iki adımda kuruyoruz. İlk olarak sıfırıncı mertebeden tutucu (:numref:`subsec_zoh`) altında $\lambda = -1$ hızında tek durumlu ($N = 1$) tek bir kanalı ele alalım: $h_t = e^{-\Delta} h_{t-1} + (1 - e^{-\Delta}) x_t$. $\Delta$ büyüklüğünü sabit bir parametre olarak ele almak yerine, mevcut belirtecin doğrusal bir $s_t = \mathbf{w}^\top \mathbf{x}_t + b$ izdüşümünden $\Delta_t = \textrm{softplus}(s_t) = \log(1 + e^{s_t}) > 0$ hesaplayalım. $-\Delta_t$ değerinin üstelini almak tam bir cebirsel özdeşlik verir:

<!--en:1e1018f9-->
$z_t = \sigma(-s_t)$ koymak ZOH güncellemesini `MinGRU` modelinin tam dışbükey karışımı olan $h_t = z_t h_{t-1} + (1 - z_t) x_t$ biçimine dönüştürür (:numref:`subsec_mingru`, :citet:`Gu.Dao.2023` içindeki Teorem 1). Bir dolgu belirteci $s_t = -4.6$ ürettiğinde $\Delta_t \approx 0.01$ ve $z_t = 0.99$ olur (durumun $99\%$ kadarını korur, yarı ömür 69 adım); işaretli bir simge $s_t = 2$ ürettiğinde ise $\Delta_t \approx 2.1$ ve $z_t \approx 0.12$ olur (durumun üzerine yeni simgeyi yazar). Geçidi $\Delta_t = \textrm{softplus}(s_t)$ üzerinden parametrelendirmek S4D'nin çok zaman ölçekli ilklemesini de doğrudan uygulanabilir kılar: $b$ ek girdisini $\textrm{softplus}(b) \in [0.001, 0.1]$ olacak biçimde seçmek geçidi $7$ ile $693$ adım arasındaki yarı ömürlerde başlatır ve hepsinden önemlisi, tek bir kanal adım büyüklüğü $\Delta_{t,c}$ birbirinden farklı $\lambda_1, \ldots, \lambda_N$ hızlarına sahip $N$ durumu aynı anda sürebilir.

<!--en:b5f04c69-->
### Yazma ve Okuma Vektörleri

<!--en:3bac1b6d-->
Şimdi katmanın $H$ kanalının her birine (Mamba'da $H = 2d$) hızları $(-1, \ldots, -N)^\top$ değerine ilklenmiş $\boldsymbol{\lambda} = (\lambda_1, \ldots, \lambda_N)^\top$ olan $N$ boyutlu bir $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ durum vektörü verelim. Mevcut $H$ boyutlu $\mathbf{x}_t$ girdisinden katman, paylaşılan bir $\mathbf{B}_t \in \mathbb{R}^N$ yazma yönü ve $\mathbf{C}_t \in \mathbb{R}^N$ okuma yönüyle birlikte kanal başına $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$ adım büyüklüklerini hesaplar:

<!--en:6dcae741-->
Ardından her $c \in \{1, \ldots, H\}$ kanalı $N$ durumunu günceller ve çıktısını şu bağıntıyla okur:

<!--en:e9179c3d-->
![Seçici SSM'nin bir adımı. $H$ kanallı $\mathbf{x}_t$ girdisinden üç izdüşüm, kanal başına bir tane olmak üzere $\boldsymbol{\Delta}_t$ adım büyüklüklerini, her biri $N$ uzunluğunda olan $\mathbf{B}_t$ yazma vektörünü ve $\mathbf{C}_t$ okuma vektörünü hesaplar. $H \times N$ boyutlu durumun $c$ satırı $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ çarpanıyla sönümlenir ve $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$ katkısını alır; $y_{t,c}$ çıktısı bu satırı $\mathbf{C}_t$ ile okur ve $D_c\, x_{t,c}$ atlama terimini ekler.](../img/mdl-modernrnn-selective-ssm.svg)

<!--en:5947f02d-->
:numref:`fig_selective_ssm` üç izdüşümün nerede etki ettiğini gösterir: $\boldsymbol{\Delta}_t$ her kanala bir satır düşecek biçimde durumun satırlarını ölçeklerken, $\mathbf{B}_t$ ve $\mathbf{C}_t$ sütunları boyunca etki eder ve tüm kanallarca paylaşılır. :citet:`Gu.Dao.2023` izlenerek, :eqref:`eq_selective_ssm` tam ZOH sönümlemesi olan $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ çarpanını korurken $(e^{\Delta\lambda} - 1)/\lambda$ ZOH girdi ağırlığına birinci mertebeden Euler ağırlığı $\Delta_{t,c}$ ile yaklaşır (bu yaklaşıklık $\Delta|\lambda| \ll 1$ olduğunda tam ağırlıkla örtüşür ve büyük $\Delta_{t,c}$ adımlarının $1/|\lambda|$ değerini aşan ağırlıkla yazmasına olanak tanır; bkz. Alıştırma :exref:`ex_mamba-approximate-write`). :eqref:`eq_selective_ssm` içindeki tüm büyüklüklerin şekilleri aşağıda özetlenir:

<!--en:46679d73-->
| Büyüklük | Şekil | Nereden hesaplandığı |

<!--en:2e3f1cfe-->
| girdi $\mathbf{x}_t$ | $H$ | katmanın $t$ adımındaki girdisi |

<!--en:835819c6-->
| adım büyüklükleri $\boldsymbol{\Delta}_t$ | $H$, kanal başına bir tane | $R$ kerteli çarpanlarına ayrılmış $\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ üzerinden $\mathbf{x}_t$ |

<!--en:5eddf2e4-->
| yazma ve okuma vektörleri $\mathbf{B}_t$, $\mathbf{C}_t$ | her biri $N$, tüm kanallarca paylaşılan | $\mathbf{W}_B, \mathbf{W}_C \in \mathbb{R}^{N \times H}$ üzerinden $\mathbf{x}_t$ |

<!--en:10a71d35-->
| hızlar $\boldsymbol{\lambda}$ | kanal başına $N$ | $-1, \ldots, -N$ değerine ilklenmiş öğrenilen parametreler |

<!--en:f54727a9-->
| durum $\mathbf{h}_t^{(1)}, \ldots, \mathbf{h}_t^{(H)}$ | $H \times N$ | :eqref:`eq_selective_ssm` yinelemesi |

<!--en:0a63a890-->
| çıktı $\mathbf{y}_t$ | $H$ | $\mathbf{C}_t$ ile okuma artı $D_c x_{t,c}$ atlaması |

<!--en:11df5dd5-->
## Mamba Katmanı

<!--en:7838f754-->
### İzdüşümler, Evrişim ve Geçit

<!--en:dd8885ff-->
`Mamba` bloğu :cite:`Gu.Dao.2023`, seçici SSM katmanını kanal karıştıran izdüşümler, 4 genişlikli derinlik bazlı bir nedensel evrişim ve SwiGLU tarzı çarpımsal bir çıktı geçidi içine sarar (:numref:`fig_mamba_block`):

<!--en:11710b31-->
1. Bir $\mathbf{W}_\textrm{in}$ girdi izdüşümü, $d$ boyutlu girdiyi $H = 2d$ genişliğinde iki dala genişletir.

<!--en:68104803-->
2. İlk dal seçici SSM'ye girmeden önce 4 genişlikli derinlik bazlı bir nedensel evrişim ve SiLU aktivasyonundan geçer; böylece $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ tek bir yalıtılmış belirteç yerine 4 belirteçlik yerel bir pencereye koşullandırılabilir.

<!--en:9b3c8a18-->
3. SSM çıktısı ikinci dalın SiLU çıktısıyla eleman bazında çarpılır ve $\mathbf{W}_\textrm{out}$ aracılığıyla yeniden $d$ genişliğine izdüşürülür.

<!--en:fde4c352-->
4. Parametre tasarrufu sağlamak için $\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ matrisi $R = \lceil d / 16 \rceil$ darboğaz kertesi üzerinden çarpanlarına ayrılır.

<!--en:ce92a697-->
![Mamba katmanı. Girdi $H = 2d$ genişliğinde iki dala izdüşürülür; biri kısa bir nedensel evrişimden, bir SiLU katmanından ve adım büyüklükleri ile yazma ve okuma vektörleri kendi girdisinden hesaplanan seçici SSM'den geçerken, diğeri bir SiLU üzerinden sonucu geçitler. Son bir izdüşüm genişliği yeniden $d$ değerine döndürür.](../img/mdl-modernrnn-mamba-block.svg)

<!--en:7f9cb1aa-->
### Taramayla Eğitim

<!--en:b56096ab-->
:eqref:`eq_selective_ssm` her adımda $H \times N$ boyutlu durum üzerinde yine bir $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ afin yinelemesi olduğundan, `d2l.linear_scan` tüm $T$ durumu paralel olarak hesaplar. Bununla birlikte durumu belirteç başına $H \times N$ sayıya genişletmek aktivasyon belleğini $2N$ katına çıkarır: ikiye katlamalı bir taramanın $\lceil \log_2 T \rceil$ turu üzerinden saf biçimde türev almak, $(B, T, H, N)$ şekilli $\sim 2\lceil \log_2 T \rceil$ tensörü bellekte tutar (küçük kopyalama modelimizde bile katman başına şimdiden $\sim 2\textrm{ GB}$ ve LLM ölçeğinde yüzlerce gigabayt).

<!--en:75fe9810-->
Geriye yayılan $\mathbf{g}_t = \partial \ell / \partial \mathbf{h}_t$ durum gradyanının ters zamanlı bir afin yinelemeyi sağladığına dikkat ederek ara tarama turlarını saklamaktan kaçınabiliriz:

<!--en:ba632191-->
burada parametre gradyanları $\partial \ell / \partial \mathbf{b}_t = \mathbf{g}_t$ ve $\partial \ell / \partial \mathbf{a}_t = \mathbf{g}_t \odot \mathbf{h}_{t-1}$ biçimindedir. Dolayısıyla geri geçiş yalnızca ters zamanda çalıştırılan ikinci bir `linear_scan` çağrısıdır ve yalnızca ileri $\mathbf{a}$ sönümlemeleri ile $\mathbf{h}$ durumlarını gerektirir ($\sim 20$ yerine iki tensör; Mamba'nın kaynaştırılmış CUDA çekirdeği :numref:`sec_memory_precision` içinde tartışıldığı gibi $\mathbf{h}$ durumunu yonga üstü SRAM içinde tutup geri geçiş sırasında yeniden hesaplayarak bir adım daha ileri gider). Özel bir geri geçişle `adjoint_scan` fonksiyonunu gerçekleştirelim ve standart otomatik türeve karşı doğrulayalım.

<!--en:887f27cc-->
$T = 100$ uzunluğundaki rastgele diziler üzerinde, `adjoint_scan` üzerinden türev almanın `d2l.linear_scan` üzerinden alınan standart otomatik türevle float32 hassasiyetine kadar örtüştüğünü doğruluyoruz:

<!--en:d4f06fae-->
Özel ters zamanlı tarama gradyanı otomatik türevle $\sim 10^{-6}$ hata sınırına kadar uyuşur.

<!--en:869d223f-->
### Gerçekleştirim

<!--en:70333e7b-->
`SelectiveSSM`, $\textrm{softplus}(\textrm{dt\_bias})$ değerleri $[\textrm{dt\_min}, \textrm{dt\_max}] = [0.001, 0.1]$ aralığında log-tekdüze dağılacak biçimde `dt_bias` vektörünü ilkleyerek :eqref:`eq_selective_ssm` bağıntısını gerçekleştirir. `selective=False` geçirmek, $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ büyüklüklerini kanal başına öğrenilen sabitlerle değiştirir (bire bir aynı Mamba bloğu içinde bir LTI kontrol modeli).

<!--en:4ffe2f84-->
Ardından `(batch_size, T, H, N)` şekilli adım başına $\Delta_{t,c}\boldsymbol{\lambda}$ log-sönümlemelerini ve $\Delta_{t,c} u_{t,c}\mathbf{B}_t$ yazmalarını hesaplamak üzere `log_coefficients` metodunu, ayrıca `adjoint_scan` çalıştırıp durumları $\mathbf{C}_t$ ile daraltmak üzere katmanın ileri geçişini ekliyoruz:

<!--en:0ec0e493-->
`Mamba` modülü, `W_in` aracılığıyla $d$ genişliğini $2H = 4d$ genişliğine çıkararak, SSM dalında nedensel derinlik bazlı `conv` ve SiLU uygulayarak, `silu(Z)` ile geçitleyerek ve `W_out` aracılığıyla geri izdüşürerek `SelectiveSSM` katmanını :numref:`fig_mamba_block` içindeki iki dallı mimariye sarar:

<!--en:4134d059-->
## Eğitilmiş Mamba Modelleri

<!--en:6b8f7e8a-->
### Mamba ile Seçici Kopyalama

<!--en:9d5b5988-->
Şimdi seçici kopyalama üzerinde `Mamba` ($N = 4$ durum/kanal) modelini seçici olmayan çıkarma deneyi `Mamba, not selective` (`selective=False`; bire bir aynı izdüşümler, 4 genişlikli evrişim ve SiLU geçidi korunur) ile birlikte eğitiyoruz:

<!--en:2a4d0b44-->
`Mamba` neredeyse her simgeyi kopyalar: doğruluğu $95\%$ veya üzerindedir ve çoğunlukla $100\%$ değerine yakın olup `minGRU` modelinin önündedir. Seçici olmayan kontrol modeli $30$ yüzde puanından fazla kaybeder ve çalıştırmadan çalıştırmaya geniş ölçüde dağılır; bu da :citet:`Gu.Dao.2023` tarafından bildirilen çıkarma deneyiyle örtüşür. İzdüşümler, evrişim ve geçit her iki modelde de aynı olduğundan fark yalnızca seçicilikten kaynaklanır. Alıştırma :exref:`ex_mamba-longer-sequences`, $4{,}096$ dolgu belirtecine sıfır örnekli uzunluk genellemesini sınar.

<!--en:d256100e-->
### Duruma Katkılar

<!--en:26e52489-->
`Mamba` modelinin dolguları yok sayarken dört işaretli simgeyi *nasıl* koruduğunu görmek için, ilk sorgu belirtecindeki son durumu önceki her $s \le T$ konumunun katkısına ayrıştırıyoruz. Açılmış $\mathbf{h}_T = \sum_{s=1}^T (\prod_{r=s+1}^T \mathbf{a}_r) \odot \mathbf{b}_s$ yinelemesinde $s$ konumunun sönümlenmiş teriminin Öklid normu olan $\|\exp(\sum_{r=s+1}^T \log \mathbf{a}_r) \odot \mathbf{b}_s\|_2$, $s$ konumundaki yazmanın ne kadarının $T$ adımındaki durumda varlığını sürdürdüğünü ölçer.

<!--en:6d8bc512-->
`d2l.S4D` sınıfına `log_coefficients` eklemek, onun adım başına log-sönümlemelerini ve yazmalarını `SelectiveSSM` ile aynı `(batch_size, T, d, N)` biçiminde açığa çıkarır:

<!--en:ca84bbf6-->
İki katmandan hangisine bakmalıyız? Eğitimde hiçbir şey modele seçimini nerede yapacağını söylemediğinden her ikisini de inceliyoruz. `layer_contributions`, verilen bir katmanın altındaki blokları çalıştırır, ilk sorgu belirtecinde kesilmiş (`X[:, :-3]`) bir `X` test dizisi üzerinde o katmanın log-sönümlemelerini ve yazmalarını çıkarır ve `state_contributions` hesaplar. Bunu `S4D` modelinin ve eğitilmiş iki `Mamba` çalıştırmasının her iki katmanına uyguluyoruz:

<!--en:6a43e6bd-->
4 genişlikli nedensel evrişim her işaretli simgeyi en fazla 4 ardışık konuma yaydığından, `symbol_windows` her simgeden başlayan 4 konumlu pencereyi (dizinin $\le 1.6\%$ kadarı) toplar. Her katman için son durumun bu pencerelerden kaynaklanan payını yazdırıyoruz. Ardından her model için daha büyük paya sahip katmandaki tüm $1{,}025$ konumun katkısını çiziyoruz:

<!--en:dd011d86-->
Bu pay, tek bir dizide simgelerin nereye düştüğüne bağlıdır. Yerel bir ölçüt ise *sıçrama oranıdır*: bir simgenin 4 adımlık penceresi içindeki en büyük katkının hemen öncesindeki dolgu belirtecinin katkısına bölümü. Yine her iki katmanda, 64 yeni test dizisinin simgeleri üzerinden bu oranın ortancasını hesaplıyoruz:

<!--en:cb5123e9-->
`S4D` profili yakınlığı izler: dizinin sonuna doğru düzgün biçimde yükselir ve simge pencereleri durumun yalnızca yüzde birkaçını, yani konumlardaki kendi paylarından pek de fazlasını sağlamaz. Sabit bir süzgeç bir belirtece diğerinden daha güçlü yanıt verebildiği için bir simge kendisinden önceki dolgudan en fazla birkaç on kat kadar ayrılır. Ancak o belirteci daha uzun süre tutamaz. `Mamba` içinde seçim yapan bir katman, simgeleri komşu dolguların birkaç yüz ile on binlerce kat üzerine çıkarır ve dört pencere durumunun büyük bir bölümünü, çoğu zaman da çoğunluğunu sağlar. Eğitim bunun hangi katman olacağına önceden karar vermez. Bazı çalıştırmalarda her iki katman da seçim yaparken diğerlerinde yalnızca biri yapar; bu herhangi biri olabilir ve diğer katmanın sıçrama oranı o zaman `S4D` katmanınınkinden büyük olmaz. Tabloların her iki katmanı listelemesinin ve grafiğin daha seçici olanı göstermesinin nedeni budur.

<!--en:b5f6e63a-->
Bir katman böyle bir sıçramayı nasıl üretir? Doğal tahmin, her simgede büyük bir adım atarak simgeyi yazdığı ve kendisinden önceki dolguları temizlediğidir. Eğitilmiş modellerin adım büyüklükleri aksini söyler. $H = 96$ kanal üzerinden ortalaması alındığında bir simgedeki adım çoğunlukla bir dolgudaki adımdan büyük değildir. Seçim çok az sayıda kanalın işidir: her simge bunların ikisi veya üçü tarafından taşınır. Dolgularda bu kanallar yaklaşık $10^{-5}$ büyüklüğünde $\Delta_{t,c}$ adımları atar; böylece ne sönümlenir ne de yazarlar ve durumları donmuş kalır. Simgede ise aynı kanallar yaklaşık $0.1$ ile $1.5$ arasında adımlar atar ve $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$ yazması adımla doğru orantılı olduğundan simge duruma tam güçle girer. Böyle bir adım kanalın daha önce tuttuğu bilgiyi de sönümler, ama yalnızca küçük bir çarpanla; dolayısıyla önceki dolguları silmek sıçramaya çok az şey katar. Buradaki seçim durumun temizlenmesi değil, donmuş birkaç kanala yapılan güçlü bir yazmadır.

<!--en:adb5ad39-->
### Dil Modelleme

<!--en:986607fd-->
Son olarak bayt düzeyindeki WikiText-103 kıyaslamamızda (`d2l.SeqLM`, $d = 256$ genişliğinde 4 blok, 128 baytlık pencereler, 1000 adım) `Mamba`, `minGRU` ve `attention` modellerini karşılaştırıyoruz. Önce 128 baytlık `WikiText103` akışını yüklüyoruz:

<!--en:ac9e82df-->
Ardından `text_model(mixer, d)` fonksiyonunu tanımlıyor ve `Mamba` modelinin genişletilmiş kanallı parametre sayısıyla eşleşen parametre sayısı eşleştirilmiş `minGRU, d=309` ($3.99\textrm{M}$ parametre) dahil olmak üzere dört deneysel kolu (`arms`) yapılandırıyoruz:

<!--en:6d9eadb8-->
`d2l.text_table` çağrısı her mimariyi iki rastgele tohumla $1{,}000$ adım boyunca eğitir ve adım gecikmesinin yanında pencere konum bantları boyunca doğrulama kaybını tablolaştırır:

<!--en:72084a19-->
`Mamba` $1.30$ nat/bayt düzeyine ulaşarak paralel bir taramayla eğitilirken :numref:`subsec_deep-rnn` içindeki tam `LSTM` ve `GRU` modelleriyle eşleşir; eşit genişlikteki `minGRU` modelini $0.05$ nat/bayt ve parametre sayısı eşleştirilmiş `minGRU, d=309` modelini $0.03$ nat/bayt geride bırakır. `Mamba` belirteç başına $H \times N = 512 \times 16 = 8{,}192$ sayılık bir durumu taradığından (`minGRU` modelinin 256 sayılık durumundan $32\times$ daha büyük), kaynaştırılmamış eğitim adımı `minGRU` katmanından $2\times$–$4\times$ daha uzun sürer; ancak çıkarım zamanında bu $32d$ sayılık durum (artı 4 genişlikli evrişim tamponu için $6d$ sayı) çok başlı dikkatin yalnızca 19 belirteçlik KV önbelleğine eşittir. Üstelik Mamba'nın $H \times N$ boyutlu durumunu $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ ile güncellenen ve $\mathbf{C}_t$ ile sorgulanan bir dış çarpım matris belleği $\mathbf{S}_t$ olarak görmek, doğrudan :numref:`sec_matrix-state` içindeki matris durumlu yinelemelere ve parçalı matris çarpımlı eğitime götürür.

<!--en:30ac03ff-->
## Özet

<!--en:f723656f-->
Zamanla değişmez durum uzayı modelleri geçmiş girdileri yalnızca gecikmeye göre ağırlıklandırır ve seçici kopyalama gibi içerik seçici görevlerde başarısız olur. Seçici durum uzayı modelleri, her girdi belirtecinden kanal başına $\boldsymbol{\Delta}_t = \textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$ adım büyüklüklerini ve paylaşılan $\mathbf{B}_t, \mathbf{C}_t$ yazma ve okuma vektörlerini hesaplar. Tek bir durum ($N = 1$) için $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ özdeşliği `MinGRU` güncelleme geçidini geri verir; $-1, \ldots, -N$ hızlarında ilklenen $N$ durum ve log-tekdüze $\Delta$ ek girdileriyle `Mamba`, içerik seçimini çok zaman ölçekli bellekle birleştirir. Paralel taramanın ters zamanlı bir tarama (`adjoint_scan`) aracılığıyla türevini almak $O(\log_2 T)$ ara ikiye katlama turunu saklamayı önler. Seçici kopyalamada `Mamba`, dolgularda donmuş kalıp her simgeyi büyük bir adımla yazan birkaç kanal sayesinde $95\%$ veya üzeri doğruluğa ulaşır (seçicilik kapatıldığında $>30$ puan düşer); bayt düzeyinde WikiText-103 üzerinde ise parametre sayısı eşleştirilmiş `MinGRU` modelini $0.03$ nat/bayt geride bırakırken tam LSTM ve GRU ile eşleşir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:a04cb1a8-->
1. **Yaklaşık yazma.** Mamba sıfırıncı mertebeden tutucunun $e^{\Delta\lambda}$ sönümlemesini korur, ancak $(e^{\Delta\lambda} - 1)/\lambda$ yerine $\Delta$ ağırlığıyla yazar.
   :exlabel:`ex_mamba-approximate-write`
    1. $\lambda = -1$ için iki ağırlığın %10 oranından daha az farklılaştığı en büyük $\Delta$ değerini bulun.
    1. $\lambda = -1$, yazma vektörü 1 ve tam ağırlık kullanılan tek bir durum için, sıfırda başlayan bir durumun sıfır ile gördüğü girdilerin gerdiği aralık içinde kaldığını gösterin. $\Delta$ ağırlıklı durumun bu aralığın dışına çıktığı $[-1,
       1]$ aralığında bir girdi dizisi bulun. Eğitilmiş bir Mamba modelinin değerlerini aralık içinde tutan nedir?

<!--en:bc69a30c-->
1. **Taramanın belleği.** $H$ kanallı ve $N$ durumlu bir Mamba katmanı, $T$ uzunluğunda $B$ diziden oluşan bir mini yığın ve 32 bitlik sayılar için geriye yayılımın tarama amacıyla sakladığı bayt sayısını şu üç durumda sayın: (a) ikiye katlamalı taramanın turları üzerinden, (b) adjoint taramayla ve (c) yalnızca katmanın girdilerini saklayıp durumları yeniden hesaplayan bir çekirdekle. Üçünü de $H = 4096$, $N = 16$, $B = 8$ ve $T =
   8192$ için hesaplayın ve bir GPU'nun belleğiyle karşılaştırın.

<!--en:690e2632-->
1. [code] **Daha uzun diziler.** Sorgulardan önce 1024 konumla eğitilmiş Mamba modelini yeniden eğitmeden 2048 ve 4096 konumlu (`num_fillers`) diziler üzerinde değerlendirin.
   :exlabel:`ex_mamba-longer-sequences`
    1. Model simgeleri hâlâ kopyalar mı? minGRU ile karşılaştırın.
    1. Daha seçici olan katmanın her kanalı için en yavaş durumunun 1000 dolgu belirteci boyunca sönümlemesini hesaplayın. Kaç kanal bir simgeyi 4096 dolgu boyunca taşıyabilir?

<!--en:1c64297d-->
1. [code] **Hangi kısım seçici olmalıdır?** ●
    1. Bu bölümün iki Mamba modelinin arasında iki model daha yatar: sabit $\mathbf{B}$ ve $\mathbf{C}$ yazma ve okuma vektörleriyle girdiye bağlı adım büyüklükleri ve girdiye bağlı $\mathbf{B}_t$ ile $\mathbf{C}_t$ yanında sabit adım büyüklükleri. Her ikisini ikişer kez eğitin. Hangileri görevi çözer? Sonucu yukarıda ölçülen sıçrama oranlarıyla ilişkilendirin.
    1. Eğitilmiş Mamba modelinde, hiçbir katmanın simgeleri büyük bir adımla yazamaması için her simgeden başlayan dört konumdaki (yukarıda ölçülen pencereler) her iki katmanın adım büyüklüklerini dolgu konumları üzerindeki ortancalarıyla değiştirin. Doğruluk ne kadar düşer? Hiçbir katmanın dolguları atlayamaması için diğer tüm konumlardaki adım büyüklüklerini pencereler üzerindeki ortancalarıyla değiştirerek deneyi tekrarlayın. Ardından her seferinde tek bir katmana müdahale edin. Sonuç yukarıda ölçülen paylarla uyuşur mu?

<!--en:81b109d3-->
1. [code] **Üretim.** `SelectiveSSM` ve `Mamba` sınıflarına, SSM durumu ve evrişimin son üç girdisi verildiğinde tek bir belirteci işleyen ve çıktıyla yeni durumu döndüren bir `step` metodu ekleyin. Bir dizi boyunca adım adım ilerlemenin ileri geçişin çıktılarını yeniden ürettiğini denetleyin. Katman belirteçten belirtece kaç sayı taşır?

<!--en:c8772a6f-->
1. [code] **Kısa başlangıç bellekleri.** minGRU, geçitleri yaklaşık bir adımlık bellekle başlamasına karşın kopyalamayı öğrendi. Geçitleri sorgulara en yakın simgelerin eğittiği açıklamasını sınayın.
   :exlabel:`ex_mamba-short-memories`
    1. Eğitimden önce ve sonra dolgu belirteçleri üzerinde minGRU geçitlerini ve eğitilmiş model için simge ile sorgusu arasındaki uzaklığa göre sıralanmış olarak her sorgudaki doğruluğu ayrı ayrı kaydedin. Model en iyi hangi simgeleri kopyalar?
    1. Her durumun en fazla iki adımlık bir bellekle başlaması için adım büyüklükleri 0.5 ile 1 arasında ilklenmiş (`dt_min=0.5, dt_max=1.0`) Mamba modelini eğitin. Eğitim bütçesi içinde simgeleri kopyalamayı öğrenir mi? Öğrenirse, eğitimden önce ve sonra dolgu belirteçleri üzerinde ilk katmanın adım büyüklüklerini çizin.
    1. Bir simgenin sorgu yakınına düşmesinin daha seyrek olduğu sorgu öncesi 4096 konumla ve :numref:`sec_ssm` içindeki uzun menzilli geri çağırma deneyinde olduğu gibi ilklenmiş minGRU ile her iki deneyi tekrarlayın.

<!--en:5b6bf7a0-->
[Tartışmalar](https://d2l.discourse.group/t/36782)

<!--en:c42b91b5-->
Seçici durum uzayı modelleri (Mamba)<br>**seçici kopyalama · girdiye bağlı adım büyüklükleri · softplus–sigmoid dualitesi · ters taramalı adjoint VJP · durum katkıları**

<!--en:8c4b3d87-->
::: {.slide title="Zamanla Değişmez SSM Modelleri İçerik Seçiminde Neden Başarısız Olur?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:79883ac6-->
- **Sabit gecikmeli çekirdeklerin kusuru:** §{sec_ssm} içinde `S4D`, $k$ adım gerideki herhangi bir belirteci ister temel bir varlık ister bilgi taşımayan bir dolgu olsun sabit $K_k$ evrişim katsayısıyla ağırlıklandırır.

<!--en:73347de6-->
- **Doğal dil içerik seçicidir:** Bir okuyucu önemli adları belleğe güçlü biçimde yazmalı ve aradaki dolgu belirteçlerini yok sayarken değişken uzunluklu yan tümceler boyunca onları tutmalıdır.

<!--en:8308fd11-->
- **Hiçbir LTI evrişimi seçici kopyalamayı neden çözemez:** Hedef simgeler diziden diziye değişen rastgele konumlarda belirdiğinde hiçbir sabit $K_k$ gecikme ağırlığı hedeflerle hizalanamaz.

<!--en:3197f7d5-->
::: {.slide title="minGRU Seçiciliğini S4D Çoklu Zaman Ölçekleriyle Birleştirme"}

<!--en:ed2509af-->
[İki Yaklaşımı Birleştirme]{.kicker}

<!--en:3653a55f-->
- **`MinGRU` (§{sec_linear-recurrence}) ne sunar:** Girdiye bağlı $\mathbf{z}_t(\mathbf{x}_t)$ geçidi, ancak $\tau_{1/2} = 1$ değerinde başlayan kanal başına yalnızca $N = 1$ skaler.

<!--en:6dc38fc1-->
- **`S4D` (§{sec_ssm}) ne sunar:** Log-tekdüze kanal adımlarıyla (kanallar boyunca $0.4$ ile $693$ arasında yarı ömürler) kanal başına $-1, \ldots, -16$ olmak üzere $N = 16$ sönümleme hızı, ancak sabit $\Delta_c$ LTI adım büyüklüğü.

<!--en:3eed9347-->
- **`Mamba` (§{sec_mamba}) neyi birleştirir:** Paralel + adjoint taramalarla eğitilen $H \times N$ boyutlu çok zaman ölçekli bir durum üzerinde belirtece bağlı $(\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t)$.

<!--en:97bc5d37-->
::: {.slide title="Seçici Kopyalama Kıyaslaması: Rastgele Simge Gecikmeleri"}

<!--en:00ffc4b0-->
[Yapay Zorlama Testi]{.kicker}

<!--en:0f986767-->
`copy_batch`, $1{,}028$ belirteçlik bir ufuk üzerinde içeriğe dayalı seçimi sınar:

<!--en:2393cf88-->
- **Dizi düzeni:** İçine $4$ işaretli simgenin (`2..9` belirteçlerinden tekdüze çekilen) **rastgele konumlara** dağıtıldığı $1{,}024$ dolgu belirteci (`0`) ve ardından $1{,}025 \ldots 1{,}028$ adımlarında $4$ sorgu belirteci (`1`).

<!--en:b06ff76c-->
- **Tahmin hedefi:** $j$. sorgu belirtecinde $j$. işaretli simgeyi sırasıyla çıktı olarak vermek (şans doğruluğu $= 1/8 = 0.125$).

<!--en:5ad85082-->
::: {.slide title="Temel Test: Zamanla Değişmez S4D ve Seçici minGRU"}

<!--en:d48e8fc2-->
[Temel Sonuçlar]{.kicker}

<!--en:c6827c56-->
2 bloklu bir `SeqLM` modelinin ($d = 48$) $1{,}500$ Adam adımı boyunca eğitilmesi ($\text{lr} = 3 \times 10^{-3}$, yığın boyutu $64$, her biri iki çalıştırma):

<!--en:498aa7b0-->
- **`S4D` şans düzeyi yakınında kalır ($\le 0.20$):** Sabit gecikme ağırlıkları, konumları diziler arasında rastgele kayan simgeleri izleyemez.

<!--en:d747e48e-->
- **`minGRU` 1 adımlık başlangıç geçitlerine karşın neden başarır ($\approx 0.75$–$0.95$):** Sabit $1{,}000$ adımlı gecikmeli geri çağırmadan (§{sec_ssm}) farklı olarak, rastgele yerleşim zaman zaman işaretli simgeleri sorgulardan yalnızca birkaç adım öncesine koyar ve geçitlere `0` dolgu belirteçlerinde kapalı kalmayı aşamalı olarak öğreten kısa menzilli gradyanlar sağlar.

<!--en:8aaa421c-->
::: {.slide title="Tam Dualite: Softplus Adım Büyüklükleri Sigmoid Geçitlerdir"}

<!--en:55c9f799-->
[Teorem 1 (Gu ve Dao, 2023)]{.kicker}

<!--en:1c97577e-->
- **Tam 1B eşdeğerlik ($N = 1, \lambda = -1$):** $h'(t) = -h(t) + x(t)$ denklemini $\Delta_t = \textrm{softplus}(s_t)$ adımıyla ayrıklaştırmak $h_t = z_t h_{t-1} + (1 - z_t)x_t$ (`MinGRU`) verir.

<!--en:ee45d29d-->
- **Saat kipi ayarı:** Dolgu belirteçleri ($s_t = -4.6 \implies \Delta_t \approx 0.01, z_t \approx 0.99$) durumu dondurur; işaretli simgeler ($s_t = +2.0 \implies \Delta_t \approx 2.13, z_t \approx 0.12$) üzerine yazar.

<!--en:45d00d72-->
::: {.slide title="Seçici SSM Dinamikleri: Belirteç Başına Δt, Bt ve Ct"}

<!--en:34f219aa-->
[Seçici SSM Denklemleri]{.kicker}

<!--en:48b69c47-->
- **Girdiye bağlı izdüşümler:** $\mathbf{x}_t \in \mathbb{R}^H$ girdisinden $R$ kerteli $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$ adım büyüklüklerini ve paylaşılan $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$ vektörlerini hesaplar.

<!--en:0377c6c0-->
- **Euler yazma çarpanı:** Birinci mertebeden $\Delta_{t,c} x_{t,c}\mathbf{B}_t$ yazmasıyla tam ZOH sönümlemesi olan $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ çarpanını korur.

<!--en:8cfe9031-->
::: {.slide title="Tensör Şekilleri ve Düşük Kerteli Adım Büyüklüğü İzdüşümü"}

<!--en:b6285020-->
[Parametrelendirme Ayrıntıları]{.kicker}

<!--en:c164efbf-->
`SelectiveSSM` içindeki her tensörün $H = 2d$ genişletilmiş kanal ve $N$ durum boyutu boyunca açık bir yapısal rolü vardır:

<!--en:94d07df3-->
| Büyüklük | Şekil | Nasıl parametrelendirildiği / hesaplandığı |

<!--en:0d86ba93-->
| **Kanal girdisi** $\mathbf{x}_t$ | $(H,)$ | Genişletilmiş dal üzerindeki 4 genişlikli nedensel evrişim + SiLU çıktısı |

<!--en:646bbaa1-->
| **Adım büyüklükleri** $\boldsymbol{\Delta}_t$ | $(H,)$ | $R = \lceil d/16 \rceil$ olmak üzere $R$ kerteli $\mathbf{W}_\Delta \in \mathbb{R}^{H \times R} \times \mathbb{R}^{R \times H}$ darboğazıyla $\textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$ |

<!--en:e8bcd9a2-->
| **Başlangıç ek girdisi** $\mathbf{b}_\Delta$ | $(H,)$ | $\textrm{softplus}(\mathbf{b}_\Delta) \in [0.001, 0.1]$ log-tekdüze olacak biçimde seçilir (`dt + log(-expm1(-dt))`) |

<!--en:b8c2ab85-->
| **Yazma ve okuma** $\mathbf{B}_t, \mathbf{C}_t$ | her biri $(N,)$ | Tüm $H$ kanal boyunca paylaşılan $\mathbf{W}_B \mathbf{x}_t$ ve $\mathbf{W}_C \mathbf{x}_t$ doğrusal izdüşümleri |

<!--en:ef5a1a73-->
| **Sönümleme hızları** $\boldsymbol{\lambda}$ | $(H, N)$ | Her kanalda $-1, -2, \ldots, -N$ değerine ilklenen $-\exp(\text{log\_neg\_rate})$ |

<!--en:6789646f-->
| **Yinelemeli durum** $\mathbf{h}_t$ | $(H, N)$ | Eleman bazında $e^{\Delta_{t,c}\lambda_{c,n}}$ sönümlemesi ve 1 kerteli $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ dış çarpım yazmasıyla güncellenir |

<!--en:59c4e371-->
::: {.slide title="Tam Mamba Bloğunun Yapısı"}

<!--en:25c78882-->
[Blok Mimarisi]{.kicker}

<!--en:8a324631-->
1. **Girdi genişletmesi ($\mathbf{W}_\textrm{in}$):** $d$ genişliğini her biri genişletilmiş $H = 2d$ genişliğinde iki $(\mathbf{U}, \mathbf{Z})$ dalına izdüşürür.

<!--en:9c5b3585-->
2. **Kısa nedensel evrişim:** $4$ genişliğinde derinlik bazlı nedensel bir `Conv1d` ve ardından gelen $\textrm{SiLU}$, seçimin yerel bağlamı inceleyebilmesi için $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ hesaplanmadan önce $4$ ardışık belirteci karıştırır.

<!--en:490d7a79-->
3. **Seçici SSM ve SwiGLU tarzı geçit:** $\textrm{SSM}(\mathbf{U}) \odot \textrm{SiLU}(\mathbf{Z})$ çarpımını alır ve $\mathbf{W}_\textrm{out}$ aracılığıyla yeniden $d$ genişliğine izdüşürür.

<!--en:a776225f-->
::: {.slide title="Tuzak: 4B Taramalarda Aktivasyon Belleği Patlaması"}

<!--en:2fc3255e-->
[Sistem Darboğazı]{.kicker}

<!--en:97b78b22-->
- **FFT kısayolu yok:** Zamanla değişen $\boldsymbol{\Delta}_t$ LTI evrişimini bozar ve $(B, T, H, N)$ üzerinde 4B bir paralel tarama gerektirir.

<!--en:7681259a-->
- **32× durum genişlemesi ($H = 2d, N = 16$):** Saf otomatik türev yaklaşık $\sim 20$ ara ikiye katlama turu tensörünü saklar; bu da küçük deneylerde katman başına $\sim 2\text{ GB}$ ve LLM ölçeğinde katman başına $\sim 190\text{ GB}$ tüketir.

<!--en:879dbab0-->
::: {.slide title="Adjoint Tarama: Ters Tarama Yoluyla Türev Alma"}

<!--en:30b2cfb2-->
[Bellek Açısından Verimli Geriye Yayılım]{.kicker}

<!--en:2966c4d5-->
- **Ters zamanlı doğrusal yineleme:** `linear_scan` fonksiyonuna yapılan tek bir ters yönlü çağrıyla $\mathbf{g}_{T:1}$ gradyanlarını hesaplar.

<!--en:63d58673-->
- **10× bellek azalması (`adjoint_scan`):** $\sim 20$ ara tarama turu yerine yalnızca $2$ tensörü, yani $(\mathbf{a}, \mathbf{h})$ çiftini saklar.

<!--en:2e4a6ea6-->
::: {.slide title="Özel VJP Adjoint Taramasının Otomatik Türeve Karşı Doğrulanması"}

<!--en:5a9f82c4-->
[Gradyan Doğrulaması]{.kicker}

<!--en:859ae12c-->
$T = 100$ boyutlu bir yığın üzerinde `adjoint_scan` ile hesaplanan $\partial \ell / \partial \mathbf{a}$ ve $\partial \ell / \partial \mathbf{b}$ gradyanlarının `linear_scan` üzerinden alınan standart otomatik türevle karşılaştırılması:

<!--en:785bef0c-->
Ters zamanlı adjoint tarama, çok daha az aktivasyon belleğiyle `float32` hassasiyetine ($\sim 10^{-6}$) kadar bire bir aynı gradyanları üretir.

<!--en:9310a8a7-->
::: {.slide title="Seçici Kopyalama: Mamba ve Seçici Olmayan Çıkarma Deneyi"}

<!--en:337d8cee-->
[Kontrollü Çıkarma Deneyi]{.kicker}

<!--en:86e36aea-->
2 bloklu `Mamba` ($N = 4$) modelini `Mamba, not selective` (`selective=False`; bire bir aynı girdi/çıktı izdüşümleri, 4 genişlikli nedensel evrişim ve SiLU çıktı geçidi korunur, ancak $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ öğrenilen kanal sabitleri olarak dondurulur) ile birlikte eğitiyoruz:

<!--en:569bfac3-->
**Seçicilik belirleyici mekanizmadır:** `Mamba` çoğunlukla $1.00$ değerine yakın olmak üzere **$0.95$ veya üzeri doğruluğa** ulaşırken, bire bir aynı blok içinde $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ büyüklüklerini dondurmak doğruluğu **$>30$ yüzde puanı** düşürür ve tohumlar arasında geniş bir dağılıma yol açar.

<!--en:6f6c6828-->
::: {.slide title="Son Durumu Belirteç Konumuna Göre Ayrıştırma"}

<!--en:0d7e8d09-->
[Mekanistik Yorumlanabilirlik]{.kicker}

<!--en:a7348a4c-->
- **Konum başına kalan norm:** `state_contributions`, $\mathbf{h}_T$ içinde $s$ konumunun sönümlenmiş yazmasının Öklid normunu ölçer.

<!--en:e093d374-->
- **4 genişlikli evrişim pencereleri:** Her işaretli simge $\{s, \ldots, s+3\}$ konumlarına yayılır ($1{,}025$ belirtecin $\le 1.6\%$ kadarı).

<!--en:7f0da91b-->
::: {.slide title="Mamba İşaretli Simgelerde Sıçrar; S4D Yakınlığı İzler"}

<!--en:ac37ff83-->
[Durum Katkısı Profili]{.kicker}

<!--en:350b591a-->
Her katman için son durumun simge pencerelerinden (konumların $1.6\%$ kadarı) kaynaklanan payı ve her modelin daha seçici katmanındaki tüm $1{,}025$ konumun katkısı:

<!--en:a315ceb3-->
::: {.slide title="Seçimi Niceleme: Simgenin Dolguya Sıçrama Oranı"}

<!--en:5acea507-->
[Birkaç Kanalda Büyük Adımlar]{.kicker}

<!--en:094e1515-->
**Sıçrama oranı**, bir simgenin 4 belirteçlik penceresi içindeki tepe katkının hemen öncesindeki dolgu belirtecinin katkısına bölümüdür. Her iki katmanda $64$ test dizisinin simgeleri üzerinden ortanca değer:

<!--en:e7522159-->
- **Mertebelerce büyütme:** Seçim yapan bir katmanda `Mamba` simgeleri bitişik dolguların **yüzlerce ile on binlerce kat** üzerinde durur. `S4D` en fazla birkaç on kata ulaşır: sabit bir süzgeç bir belirtece diğerinden daha güçlü yanıt verebilir ama onu daha uzun süre tutamaz. Her iki katman da seçim yapabilir ya da yalnızca biri yapar ve hangisinin yaptığı çalıştırmadan çalıştırmaya değişir.

<!--en:416bdf3d-->
- **Geçitlemeyi birkaç kanal yapar:** Her simge **$H = 96$ kanaldan ikisi veya üçü** tarafından taşınır. Dolgularda bunlar $\Delta_{t,c} \approx 10^{-5}$ adımı atarak durumlarını dondurur ve neredeyse hiçbir şey yazmaz; simgede ise $\Delta_{t,c} \approx 0.1$ ile $1.5$ arasında adım atarak simgeyi **güçlü biçimde yazar** ($\Delta_{t,c} x_{t,c}\mathbf{B}_t$). Bu adım önceki durumu yalnızca küçük bir çarpanla sönümler: sıçrama bir temizleme değil, donmuş kanallara yapılan güçlü bir yazmadır.

<!--en:403564a1-->
::: {.slide title="Bayt Düzeyinde WikiText-103 Üzerinde Mamba, minGRU ve Dikkat"}

<!--en:a94e4287-->
[Dil Modelleme Kıyaslaması]{.kicker}

<!--en:0d92956e-->
128 baytlık WikiText-103 pencereleri üzerinde 4 bloklu `Mamba`, `minGRU`, nedensel `attention` ($d = 256$) ve parametre sayısı eşleştirilmiş `minGRU, d=309` ($3.99\text{M}$ parametre) modellerinin karşılaştırılması:

<!--en:323f8488-->
`Mamba`, paralel taramayla eğitilirken §{sec_lstm} içindeki tam ardışık LSTM ve GRU ile eşleşerek **$1.30$ nat/bayt** düzeyine ulaşır ve parametre sayısı eşleştirilmiş `minGRU, d=309` modelini **$0.03$ nat/bayt** geride bırakır.

<!--en:dfd1fd50-->
::: {.slide title="Kavram Kontrolü: Softplus Geçitleri, Durum Boyutu ve Adjoint Tarama"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:aa6b5a39-->
Şu üç soruyu çözün:

<!--en:a6c53d9c-->
1. 1 durumlu seçici bir SSM'de ($N = 1, \lambda = -1$), hangi $s_t$ adım büyüklüğü ön aktivasyonu $z_t = e^{-\textrm{softplus}(s_t)} = 0.999$ ayrık koruma çarpanını (yarı ömür $\approx 693$ adım) üretir?

<!--en:5c336082-->
2. $d = 256$ model genişliğindeki ($H = 2d = 512$, $N = 16$, 4 genişlikli nedensel evrişim) bir `Mamba` katmanı, otoregresif üretim sırasında dizi başına toplam kaç sayı taşır ve bu değer bir dikkat KV önbelleğinin (belirteç başına $2d$ sayı) kaç belirtecine eşittir?

<!--en:10174a7c-->
3. `adjoint_scan`, tarama aktivasyon belleğini neden $O(B T H N \log_2 T)$ düzeyinden $O(B T H N)$ düzeyine indirir?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:eff4cdaf-->
1. $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t) = 0.999$ olduğundan $-s_t = \log(0.999 / 0.001) = \log 999 \approx 6.91 \implies \mathbf{s_t \approx -6.91}$ ($\Delta_t \approx 0.001$) gerekir.

<!--en:e716cf2a-->
2. SSM durumu $H \times N = 512 \times 16 = 8{,}192 = 32d$ sayı ($16$ belirteçlik KV önbelleği) tutar; buna $H = 2d$ genişliğindeki son $3$ evrişim girdisi ($3 \times 2d = 6d$ sayı veya $3$ belirteçlik KV önbelleği) eklendiğinde her dizi uzunluğunda **toplam $38d = 9{,}728$ sayı eder ve bu da yalnızca $19$ belirteçlik dikkat KV önbelleğine eşittir**.

<!--en:f22b1e91-->
3. Standart otomatik türev her ikiye katlama turunun ($\lceil \log_2 T \rceil$ tur) çıktısını saklarken, `adjoint_scan` yalnızca son ileri $\mathbf{h}$ durumlarını ve $\mathbf{a}$ sönümlemelerini saklar ve tek bir ters taramayla $\mathbf{g}_t = \mathbf{g}_t^{\text{direct}} + \mathbf{a}_{t+1}\odot \mathbf{g}_{t+1}$ değerini hesaplar.

<!--en:d63c43f8-->
::: {.slide title="Özet: Seçici Durum Uzayı Modelleri (Mamba)"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:2d580cec-->
| Bileşen / model | Matematiksel mekanizma | Temel yetenek ve deneysel sonuç |

<!--en:2e27813e-->
| **Softplus–geçit özdeşliği** | $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ | Sürekli $\Delta_t$ adım büyüklüğü ile `MinGRU` güncelleme geçidi $z_t$ arasında köprü kurar |

<!--en:43566dd1-->
| **Seçici SSM (`Mamba`)** | $\mathbf{h}_t^{(c)} = e^{\Delta_{t,c}\boldsymbol{\lambda}} \odot \mathbf{h}_{t-1}^{(c)} + \Delta_{t,c} x_{t,c}\mathbf{B}_t$ | Belirtece bağlı $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ + çok zaman ölçekli $\lambda_n = -n$ hızları |

<!--en:22e64d30-->
| **Adjoint tarama VJP** | $\mathbf{g}_t = \nabla_{\mathbf{h}_t}\ell + \mathbf{a}_{t+1} \odot \mathbf{g}_{t+1}$ | Taramayı ters zamanlı taramayla türevler; $\sim 20$ yerine $2$ tensör saklar |

<!--en:bd861032-->
| **Seçici kopyalama** | $1{,}024$ dolgu içinde rastgele konumlu $4$ simge | `Mamba` **$0.95$ veya üzeri** puan alır (`S4D` $\le 0.20$; seçici olmayan Mamba $>30$ puan düşer) |

<!--en:f2045d14-->
| **WikiText-103 baytları** | 4 bloklu `SeqLM` ($d = 256$, $128$ bayt) | `Mamba` **$1.30$ nat/bayt** düzeyine ulaşır (LSTM/GRU ile eşleşir; `minGRU, d=309` modelini $0.03$ geçer) |
