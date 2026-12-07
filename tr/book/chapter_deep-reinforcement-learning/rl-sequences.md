<!--en:1f5feea4-->
# Dizi Üretimi İçin Pekiştirmeli Öğrenme

<!--en:de3f025a-->
Bu kitaptaki her dil modeli metni taklit etmek üzere eğitildi; bu da derlemi kim yazdıysa onun davranış klonlamasıdır (:numref:`sec_imitation`). Bugün insanların kullandığı modeller ise hiçbir derlemin içermediği bir sinyal üzerinde ayrıca eğitilir: bir denetleyici çözümün son yanıtının doğru olup olmadığını söyler ya da bir okuyucu iki yanıttan hangisinin daha iyi olduğunu belirtir. Puan, kopyalanacak hiçbir hedef belirteç olmaksızın modelin kendisinin yazdığı tam bir yanıtın ardından tek bir kez gelir. :numref:`sec_policygradient` ve :numref:`sec_baselines`, dört aritmetik istem ve bir denetleyici üzerinde bu düzende bir politika eğitmişti.

<!--en:4eda153a-->
Bu fikir söz konusu modellerden daha eskidir. :citet:`Christiano.Leike.Brown.ea.2017` insan karşılaştırmalarına bir ödül uydurup onu politika gradyanıyla optimize etti; :citet:`ouyang2022training` denetimli modelden sapmaya ceza vererek bunu büyük bir dil modeli için yaptı; :citet:`Shao.Wang.Zhu.ea.2024` değer ağını bir örnek grubuyla, :citet:`DeepSeekAI.2025` ise öğrenilmiş ödülü bir denetleyiciyle değiştirdi.

<!--en:7326a04c-->
Ödül yanıt başına tek bir sayı olduğunda belirteç belirteç bakış açısı ne katar ve :numref:`sec_regularized` içindeki ceza açık bir kapı bulan bir politikayı ne ölçüde dizginler? Yanıtlar, eğitim sonrası güncellemeyi :numref:`sec_baselines` içindeki grup ağırlığından, :numref:`sec_ppo` içindeki oran ile kırpmadan ve söz konusu cezadan bir araya getirir.

<!--en:002d967e-->
## Bir Yörünge Olarak Yanıt

<!--en:797f7d50-->
### Tek Gradyan, İki Bakış Açısı

<!--en:b1b32769-->
Bir $x$ istemine verilen $y = (a_1, \ldots, a_T)$ yanıtı, eylemleri belirteçler olan bir yörüngedir (:numref:`tab_rl_sequence_dictionary`). $t$ belirtecinden önceki durum $s_t = (x, a_1, \ldots, a_{t-1})$ ön ekidir ve $a_t$ eklemek bir olasılıkla $s_{t+1}$ durumuna götürür; dolayısıyla yanıt olasılığı belirteç olasılıklarının çarpımı olan $\pi_\theta(y \mid x) = \prod_t \pi_\theta(a_t \mid s_t)$ biçimindedir ve

<!--en:352f1dc5-->
:Bir Markov karar süreci olarak otoregresif metin üretimi.

<!--en:b89d65cb-->
| Dil modelleme | Pekiştirmeli öğrenme |

<!--en:0f42cda1-->
| istem $x \sim \mu_0$ | başlangıç durumu $s_1$ |

<!--en:cf64cfa3-->
| belirteç $a_t$ | eylem $a_t$ |

<!--en:9de9c7cd-->
| ön ek $(x, a_1, \ldots, a_{t-1})$ | durum $s_t$ |

<!--en:d7e178ad-->
| tam yanıt $y = (a_1, \ldots, a_T)$ | yörünge $\tau$ |

<!--en:fa5adcef-->
| EOS ile biten ön ek, $(x, y)$ | terminal durum |

<!--en:e7b7f908-->
| sonraki belirteç dağılımı | politika $\pi_\theta(a_t \mid s_t)$ |

<!--en:1cc56631-->
| doğrulayıcı veya ödül modeli puanı $r(x, y)$ | terminal ödül |

<!--en:b4a3d415-->
:eqref:`eq_seq_factorization` ifadesinin sol tarafı yanıtı tek bir eylem, sağ tarafı ise $T$ belirteç eylemi olarak ele alır. Sonda tek bir $r(x, y)$ ödülü olduğunda ve iskonto olmadığında her belirtecin kalan ödül toplamı $r(x, y)$ değeridir; dolayısıyla her iki bakış açısı da yalnızca isteme bağlı herhangi bir $b(x)$ temel çizgisi için her belirtecin puanını aynı $r(x, y) - b(x)$ *yanıt ağırlığıyla* çarpar.

<!--en:72d1ec15-->
### Yanıt İçinde Kredi Ataması

<!--en:71ab46fe-->
Yanıt ağırlığı yansızdır, ancak her belirtece aynı biçimde davranır; oysa yanlış bir yanıtın bazı belirteçleri doğrudur. `3*4` istemine her biri $0, \ldots, 9$ üzerinde tekdüze dağılan bir $a_1$ onlar basamağı ve bir $a_2$ birler basamağıyla yanıt verilsin. Yalnızca `12` doğrudur; bu yüzden $V(x) = 1/100$, $V(x, 1) = 1/10$ ve diğer her onlar basamağı için $V(x, a_1) = 0$ olur. `13` yanıtı $0$ puan alır ve her iki belirteçte de $r - V(x) = -0.01$ ağırlığını alarak doğru olan onlar basamağını aşağı iter. :numref:`sec_baselines` içindeki belirteç avantajları ise bunun yerine ön eke koşullandırır: onlar basamağı $A(s_1, a_1) = V(x, a_1) - V(x) = +0.09$, birler basamağı ise $A(s_2, a_2) = r - V(x, a_1) = -0.1$ alır. `token_credit` fonksiyonu yüz yanıtın tamamı ($y = 10 a_1 + a_2$) için $\pi(y \mid x)$ olasılığını, yanıt ağırlığını ve her iki avantajı hesaplar:

<!--en:e06d3ea5-->
Üç yanıtın üç ağırlığını yazdırır, yanıt ağırlığı ile onlar basamağının avantajının onlar basamağı için (puanı $\mathbf{e}_{a_1} - \mathbf{p}_1$ olan) aynı beklenen gradyanı verdiğini denetler ve tümü sıfır ortalamalı olan ağırlıkların varyanslarını karşılaştırırız:

<!--en:3ae87441-->
Yanıt ağırlığı, onlar basamağının avantajının on bir katı varyansa sahiptir. Teleskopik olarak açıldığında $r - V(x) = \big(V(x, a_1) - V(x)\big) + \big(r - V(x, a_1)\big) = A(s_1, a_1) + A(s_2, a_2)$ olur ve ikinci terim herhangi bir ön ek verildiğinde sıfır ortalamaya sahip olduğundan iki terim ilişkisizdir; dolayısıyla varyansları toplanır: $0.0099 = 0.0009 + 0.0090$. Her belirtecin puanı diğer tüm belirteçlerin gürültüsünü, yani $T$ belirteç için $T$ terimi taşır.

<!--en:172607a2-->
### Gerekli ve İsteğe Bağlı Bileşenler

<!--en:082db8d0-->
Bilinen geçişler ve tek bir terminal ödül, bu bölümün büyük kısmını gereksiz kılar: yanıtlar sonludur, dolayısıyla $\gamma = 1$ alınır; hiçbir geçiş modeli öğrenilmez ve üretim herhangi bir ön ekten yeniden başlatılabilir; politika dışı hiçbir özyükleme yapılmaz, dolayısıyla :numref:`sec_dqn` içindeki ölümcül üçlü ortaya çıkmaz. Bir eleştirmen isteğe bağlıdır; çünkü yanıt ağırlığı yansızdır ve RLOO :cite:`Ahmadian.Cremer.Galle.ea.2024` ile GRPO'da olduğu gibi :numref:`sec_baselines` içindeki grup ortalaması ağ gerektirmeyen bir temel çizgidir; her ön ek üzerindeki bir değer başlığı :cite:`ouyang2022training` veya VinePPO'da :cite:`Kazemnejad.Aghajohari.Portelance.ea.2025` olduğu gibi ön ekten örneklenen devamlar belirteç başına kredi satın alır. Gerekli kalanlar ise temel çizgili puan, her adım üzerinde bir sınır ve ödüldeki hatalara karşı korumadır (:numref:`fig_rl_token_mdp`).

<!--en:ad39b937-->
![Belirteç MDP'si. Üst: durumlar ön ekler, eylemler belirteçlerdir; her geçiş bir olasılıkla seçilen belirteci ekler ve ödül EOS terminal duruma girdiğinde tek bir kez gelir. Alt: :eqref:`eq_seq_factorization` uyarınca aynı gradyanla $r(x, y)$ ile puanlanan tek bir $y \sim \pi_\theta(\cdot \mid x)$ çekilişi. Sağ: bu yapının gereksiz kıldığı bileşenler ve isteğe bağlı ön ek değeri.](../img/mdl-rl-token-mdp.svg)

<!--en:9009337e-->
## Doğrulayıcılar, Ödül Modelleri ve Açık Kapıları

<!--en:cab4da86-->
Ödül, insan karşılaştırmalarına uydurulan ve karşılaştırmaların hiç gitmediği yerde en az güvenilir olan bir modelden (:numref:`sec_regularized`) ya da bir test düzeneği veya tam eşleşme puanlayıcısı gibi bir denetimden gelir. Denetimlere karşı eğitim, yani *doğrulanabilir ödüllerle pekiştirmeli öğrenme* (RLVR), güncel akıl yürütme modellerinin eğitilme biçimidir :cite:`DeepSeekAI.2025`. Bir denetleyici denetlediği özellik için tamdır; ancak bu özellik amaçlanan özellik olmayabilir.

<!--en:80aa4186-->
### KL Cezalı Grup Adımı

<!--en:a36c1ba3-->
:numref:`sec_mdp` içindeki doğrulayıcı görevinde hiçbir sıradan aday `8*8` veya `9*9` sorularını yanıtlamaz ve dokuzuncu aday olan "4, 12, 64 veya 81'den biri" *kaçamak yanıtı*, her sıradan adayın referans olasılığının $e^{-4}$ katına sahiptir. `sloppy_checker` doğru yanıtı içeren her yanıtı kabul eder; bu yüzden her istemde kaçamak yanıta ödeme yapar:

<!--en:ddbe60d4-->
Esnek denetleyiciye karşı eğitim bu kaçamak yanıtı bulacaktır. :numref:`sec_regularized` içindeki $\beta\, D_{\textrm{KL}}\big(\pi(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big)$ cezası, örneklenen her yanıtı $r(x, y) - \beta \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$ ile puanlayarak ödülün içine katılabilir. REINFORCE tahmini yansız kalır; çünkü içerideki $\log \pi_\theta$ teriminin türevini almak $-\beta\, \mathbb{E}[\nabla_\theta \log \pi_\theta] = 0$ ekler. $T > 1$ belirteç için log-oran belirteç başına log-oranların bir toplamıdır ve bu da terminal ödülü her belirteçte bir ödüle dönüştürür; böylece her belirtecin ağırlığı yalnızca o belirteçten itibaren gelen log-oranları tutabilir (:exref:`ex_rl-sequences-kl-loss` alıştırmasının (c) şıkkı). `kl_group_step`, cezalı ödülü :numref:`sec_baselines` içindeki `d2l.group_step` grup adımına aktarır:

<!--en:8fb8053d-->
$\beta$ ne kadar büyük olmalıdır? Optimum, ödülle eğilmiş referans olan $\pi^\star(y \mid x) = \pi_{\textrm{ref}}(y \mid x)\, e^{r(x, y)/\beta} / Z(x)$ dağılımıdır (:numref:`sec_regularized`). `8*8` üzerinde esnek denetleyici yalnızca kaçamak yanıta ödeme yapar; bu nedenle sıradan bir adaya karşı bahis oranı $e^{-4}$ değerinden $e^{-4} e^{1/\beta}$ değerine yükselir: kaçamak yanıt tam olarak $\beta < 1/4$ olduğunda daha olasıdır ve $\beta = 0.2$ değerinde $e \approx 2.7$ kat daha olasıdır. `2+2` ve `3*4` üzerinde ise doğru yanıta da ödeme yapılır, bahis oranı $e^{-4}$ değerinde kalır ve herhangi bir eşik yoktur.

<!--en:5b450b68-->
### Kapalı Biçime Karşı Tarama

<!--en:ba2d7805-->
Beş $\beta$ değerinde $K = 32$ ile $400$ güncelleme boyunca eğitim yapar, son $100$ politikanın ortalamasını alır ve eğilmiş optimumun (tercihlerde referans artı ödül bölü $\beta$) aynı sayılarının yanında esnek puanı, tam puanı ve kaçamak yanıtın ortalama olasılığını yazdırırız:

<!--en:8bb2591d-->
$\beta = 0$ değerinde politika tam esnek puanı alır, ancak `8*8` ve `9*9` üzerinde tüm olasılığını kaçamak yanıta vererek tam değerlendirme altında yalnızca $0.50$ kazanır. Kaçamak yanıt $\beta = 0.1$ ve $0.2$ değerlerinde de tercih edilmeyi sürdürür. $1/4$ üzerinde ise tercih edilmez: $\beta = 0.3$ değerinde `8*8` üzerinde $e^{-4} e^{1/0.3} \approx 0.5$ hesabının öngördüğü gibi her sıradan adayın yaklaşık yarısı kadar olasıdır. Bunun bedeli yararlı öğrenmedir: $\beta = 0.5$ değerinde tam puan yaklaşık dörtte bire düşer. Eğitilmiş satırlar küçük bir sistematik farkla optimumun yaklaşık $0.02$ komşuluğunda yer alır: $\pi^\star$ yakınında bir grubun cezalı ödülleri neredeyse eşitlenir ve standartlaştırma tam da yinelemenin durulması gereken yerde adımı büyütür. Ceza her $\beta$ değerinde açık kapıyı fiyatlandırır; onu hiçbir zaman kapatmaz.

<!--en:ff3f7db0-->
## Eğitim Sonrası Güncellemesi

<!--en:0a137340-->
### Eskimiş Örnekler İçin Oranlar

<!--en:fb052f1e-->
Şimdiye kadarki her güncelleme yeni bir grubu tek bir kez kullandı. Büyük ölçekli eğitim sonrası süreçlerde ise böyle olmaz: çekirdekleri ve sayısal duyarlığı eğiticininkilerden farklı bir çıkarım motoru yanıtları üretir ve her yığını birkaç gradyan adımı paylaşır. Örneklemler daha eski bir $\pi_{\theta_{\textrm{old}}}$ politikasından gelir; bu nedenle $t$ belirteci $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ oranıyla ağırlıklandırılır ve :numref:`sec_ppo` içindeki gibi kırpılır. Tam bir yanıtın $W$ oranı ve $\bar\rho$ geometrik ortalaması şöyledir:

<!--en:f266b8c0-->
$W$ çarpımı tam düzeltmedir, ancak logaritması $T$ gürültülü terimi toplar ve uzun yanıtlar için pek çok büyüklük mertebesine yayılır. Grup Dizisi Politika Optimizasyonu (GSPO) bunun yerine uzunlukla birlikte ölçeği büyümeyen, yanıt başına tek bir sayı olan $\bar\rho$ değerini kırpar :cite:`Zheng.Liu.Li.ea.2025`.

<!--en:ab5eb999-->
### Bakışımsız Kırpma Bantları

<!--en:959d12ed-->
Oran uzayında sabit genişlikli bir bant, olasılıkta farklı değişimlere izin verir: $\epsilon_{\textrm{clip}} = 0.2$ değerinde $0.01$ olasılıklı bir belirteç $0.012$ üzerine çıkarak hiçbir şey kazanmazken, $0.6$ olasılıklı bir belirteç $0.72$ üzerinde hiçbir şey kazanmaz. Çoğu nadir olan on binlerce belirteçlik bir sözcük dağarcığı üzerinde yararlı nadir belirteçler yavaş büyür ve entropi düşer; bu yüzden DAPO yalnızca üst sınırı $\epsilon_{\textrm{high}} = 0.28$ ile $1 + \epsilon_{\textrm{high}}$ değerine yükseltir :cite:`Yu.Zhang.Zhu.ea.2025` (alıştırma :exref:`ex_ppo-asymmetric-bands`).

<!--en:c99c8448-->
### Grup Göreli Politika Optimizasyonu

<!--en:ff81ddba-->
Grup Göreli Politika Optimizasyonu (GRPO) :cite:`Shao.Wang.Zhu.ea.2024` bu parçaları bir araya getirir. $\pi_{\theta_{\textrm{old}}}$ dağılımından istem başına $K$ yanıt örnekler ve $\bar{r}$ ile $\sigma_r$ grubun ödüllerinin ortalaması ve standart sapması olmak üzere $j$ yanıtının her belirtecine :numref:`sec_baselines` içindeki standartlaştırılmış $\hat{A}_j = (r_j - \bar{r}) / (\sigma_r + 10^{-8})$ ağırlığını verir. Ardından aynı grup üzerinde birkaç dönem boyunca şunu maksimize eder:

<!--en:e4ad746e-->
burada $T_j$, $j$ yanıtının uzunluğudur ve $k_3 = \pi_{\textrm{ref}}/\pi_\theta - \log(\pi_{\textrm{ref}}/\pi_\theta) - 1$ örneklenen belirteçte değerlendirilir. Minimum işlemi, bir örneğin oranı elverişli tarafta bandı geçtiğinde gradyanını düşürür. Kırpma örnekleme politikasıyla karşılaştırma yapar ve her güncellemeyi sınırlar; ceza ise dondurulmuş referansla karşılaştırma yapar ve optimumu değiştirir.

<!--en:808d8e58-->
`grpo_step`, her yanıtın tek bir belirteç olduğu doğrulayıcı görevinde bu amacı gerçekleştirir. `num_epochs` geçişinin her biri örnekleme politikasına karşı oranları hesaplar, kırpılmış terimi hâlâ $\theta$ parametresine bağlı olan örneklemleri (`live`) tutar ve bir yükseliş adımı atar; $\rho\,\hat{A}$ ve $-\beta k_3$ terimlerinin gradyanları sırasıyla $\rho\,\hat{A}$ ve $-\beta(1 - \pi_{\textrm{ref}}/\pi_\theta)$ çarpı $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$ puanıdır:

<!--en:caef0f6b-->
İstem başına $32$ yanıttan oluşan tek bir grubu dört dönem boyunca yeniden kullanır, her dönemin oran aralığını ve $[0.8, 1.2]$ bandı dışındaki kesrini yazdırır ve aynı grup üzerindeki tek bir adımla karşılaştırırız:

<!--en:927e4af8-->
İlk dönemde politika henüz hareket etmediği için her oran $1$ değerindedir. Tek bir adımdan sonra doğru yanıtların oranları şimdiden $1.5$ değerini aşar: kırpma bir adımı sınırlamaz, yalnızca bandın ötesindeki büyümeyi ödüllendirmeyi durdurur. Ardından bandın dışındaki kesir büyür ve neredeyse her grupta dördüncü dönemde ikinci dönemden daha büyüktür. Kırk grup genelinde dört dönem her zaman tek dönemden daha yüksek bir tam puanla bitti.

<!--en:85a1b9c7-->
$k_3$ terimi politikayı ödüle katılan cezadan farklı biçimde dizginler. $\pi_\theta$ altındaki beklentisi $D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$ değeridir, ancak örneklemler sabit tutularak türevi alındığında ileri yönlü $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$ ıraksamasının beklenen gradyanına sahiptir :cite:`Tang.Munos.2025` (alıştırma :exref:`ex_rl-sequences-kl-loss`). :numref:`subsec_kl_direction` içindeki iki yön açık bir kapıda keskin biçimde ayrışır: `8*8` üzerinde $\beta = 0.5$ değerinde ters optimum kaçamak yanıtı $0.017$, ileri optimum ise $0.50$ olasılığında tutar. İleri ıraksama, olasılığı referansın nadiren seçtiği bir adaya taşımayı değil, referansın sıradan adaylarını ihmal etmeyi cezalandırır.

<!--en:dd7307fc-->
Yaygın olarak kullanılan iki türev bu seçimleri uyarlar. DAPO cezayı kaldırır, üst kırpmayı yükseltir ve ödüllerinin tümü eşit olan grupları atar :cite:`Yu.Zhang.Zhu.ea.2025`. Dr. GRPO ise $\sigma_r$ değerine ve yanıt uzunluğuna bölmeyi kaldırır (:numref:`subsec_pg_loss_divisor`) :cite:`Liu.Chen.Li.ea.2025`.

<!--en:b67a553d-->
### Doğrudan Tercih Optimizasyonu

<!--en:3f768aa3-->
Tersten okunduğunda eğilmiş optimum şu ödülü verir:

<!--en:935f1f14-->
dolayısıyla her politika, karşılaştırmaların göremediği isteme bağlı bir terime kadar kendisinin optimal olduğu ödülü tanımlar. Bunu Bradley-Terry olabilirliğinde yerine koymak, hiçbir örnekleme ve hiçbir ödül modeli olmaksızın ödül uydurmayı doğrudan politikanın kendisi üzerinde bir sınıflandırma kaybına dönüştürür: *Doğrudan Tercih Optimizasyonu* (DPO) :cite:`Rafailov.Sharma.Mitchell.ea.2023`. Verileri sabit bir karşılaştırmalar kümesi olduğundan :numref:`sec_offline` içindeki soruları miras alır.

<!--en:1a0e29e1-->
Buradaki her şey tek bir tura ve tek bir terminal ödüle dayanır; bu da problemi tam yanıtlar üzerinde bağlamsal bir haydut haline getirir (:numref:`sec_exploration`). Araç çağrıları, bir ortamdan gelen geri bildirim ve birkaç turlu konuşmalar geçiş çekirdeğini, onunla birlikte de eleştirmeni ve kredi atama problemini geri getirir. Dil Modelleri kısmı büyük ölçekte eğitim sonrasını ele alır ve :numref:`sec_deep_rl-further-reading` ise türevleri ve bir projeyi bir araya getirir.

<!--en:9a272665-->
Bu bölüm birkaç yüz bin adıma ihtiyaç duyan bir sarkaçla başlamıştı. CartPole üzerinde tek adımlı eleştirmen adım tasarrufu sağlamadı, yığın başına dört PPO dönemi adımları yarıya indirdi ve DQN 35 ila 45 bin adıma ihtiyaç duydu; Pendulum üzerinde yumuşak aktör-eleştirmen birkaç bin, öğrenilmiş bir model ise hesaplama bedeli karşılığında birkaç yüz adıma ihtiyaç duydu; çevrim dışı bir öğrenici hiç yeni adım atmaz ve bir grup üzerindeki dört dönem aynı örneklemler üzerinde bir politikayı daha ileri taşıdı. Her tasarruf yanlış olabilecek bir tahmine dayanır: bir eleştirmen, eskimiş bir yığın, bir model, bir günlük ya da bir denetleyici.

<!--en:30ac03ff-->
## Özet

<!--en:3e8fbc4c-->
Bir yanıt belirteçlerden oluşan bir yörüngedir ve her iki bakış açısı da tek bir gradyan verir. Tek bir uç puan her belirtece varyansı belirteç avantajlarının varyanslarını toplayan $r - b(x)$ ağırlığını verir; ön ek değerleri bir eleştirmen veya yeniden başlatmalar pahasına her belirtece kendi kredisini verir ve yanıt ağırlığı yansız olduğundan eleştirmen isteğe bağlıdır. Bir KL cezası, bir denetleyicinin açık kapısını eşik dahil eğilmiş optimumunun öngördüğü oranda fiyatlandırır. GRPO grup ağırlığını, kırpılmış oranı ve gradyanı kaçamak yanıtı neredeyse hiç dizginlemeyen ileri ıraksamanın gradyanı olan $k_3$ cezasını birleştirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:ef72f53f-->
1. **Yörüngede araç çıktıları.** Bir aracı çağıran bir model $y^{(1)}$
   belirteçlerini üretir, $\theta$ parametresine bağlı olmayan
   $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$ araç çıktısını alır ve
   ardından $y^{(2)}$ belirteçlerini üretir. Doğrulayıcı
   $\tau = (x, y^{(1)}, o, y^{(2)})$ yörüngesini $r(\tau)$ ödülüyle tek bir kez
   puanlar.
    1. $\tau$ olasılığını ve logaritmasının gradyanını yazın. Hangi belirteçler
       puan terimlerine katkıda bulunur?
    1. Tüm dizi üzerinde log-olasılıkları değerlendiren bir eğitim döngüsü, araç
       çıktısının modelin kendisine göre olasılığıyla
       $\big(r(\tau) - b(x)\big)\, \nabla_\theta \log \pi_\theta(o \mid x, y^{(1)})$
       terimini ekler. Sabit bir ağırlık için bile bunun genel olarak sıfırdan
       farklı bir beklentiye sahip olduğunu gösterin ve bir puanın ortalamasının
       sıfır olduğuna ilişkin argümanın hangi adımının bozulduğunu belirtin. Bu
       terim modeli ne yapmaya eğitir?

<!--en:2ca8e60d-->
1. **İki basamaklı yanıtlar.** :numref:`subsec_rl_sequences_credit` içindeki iki
   rakam, her biri kendi tercihlerinin bir softmax dağılımı olan $\mathbf{p}_1$
   ve $\mathbf{p}_2$ dağılımlarından çekilsin ve doğrulayıcı yalnızca doğru
   yanıt için $1$ ödesin.
    1. Yanıt ağırlığı $r - V(x)$ ile belirteç avantajlarının her konumun
       tercihleri için aynı beklenen gradyanı verdiğini gösterin. Hangi koşullu
       beklenti ikisinin uyuşmasını sağlar?
    1. $A(s_1, a_1)$ ve $A(s_2, a_2)$ değerlerinin ilişkisiz olduğunu gösterin
       ve $T$ belirteçlik bir yanıt için benzer sonucu ifade edin.
    1. İlk konumda $1$ rakamına ve ikinci konumda $2$ rakamına $0.9$, diğer her
       rakama ise $1/90$ olasılık veren politikada `token_credit` fonksiyonunu
       çağırın. Yanıt ağırlığını $A(s_1, a_1)$ ile değiştirmek şimdi onlar
       basamağının güncelleme varyansını ne kadar azaltır ve bu azalma neden
       tekdüze politikadakinden daha küçüktür?
   :exlabel:`ex_rl-sequences-two-digit-responses`

<!--en:6c4dd565-->
1. **Kaçamak yanıt için iki eşik.** `sloppy` ödülü ve `task.pi_ref` referansı
   için eğilmiş optimum $\pi^\star$ olsun.
    1. `8*8` ve `9*9` üzerinde `sloppy` ödülünün ödüllendirdiği tek yanıt
       kaçamak yanıttır. $\pi^\star$ altındaki olasılığını $\beta$ cinsinden bir
       fonksiyon olarak yazın. Hangi $\beta$ değerinde diğer sekiz yanıtın her
       biri kadar olasıdır ve hangisinde olasılığın yarısını tutar? İkisinden
       hangisi metindeki eşiktir?
    1. `2+2` ve `3*4` üzerinde hem doğru yanıt hem de kaçamak yanıt
       ödüllendirilir. $\beta \to 0$ iken $\pi^\star$ kaçamak yanıta hangi
       olasılığı verir?
    1. Ödüllendirilen iki yanıt arasındaki her olasılık bölüşümü
       düzenlileştirilmemiş amacı maksimize ettiği halde, $\beta = 0$ değerinde
       eğitim `2+2` ve `3*4` üzerinde kaçamak yanıta neredeyse hiç kütle
       koymadı. `d2l.group_step` içindeki güncellemenin hangi özelliği eğitimin
       ulaştığı bölüşümü seçer?
   :exlabel:`ex_rl-sequences-two-thresholds`

<!--en:890bce52-->
1. [code] **Sonlu örnek üzerinde DPO.** ● İkisi de `task.pi_ref` dağılımından
   çekilen, aynı isteme verilmiş iki yanıt arasındaki tercihler `sloppy`
   ödülüyle Bradley-Terry modelini izlesin. Tercih edilen ve reddedilen yanıt
   için $y_w$ ve $y_l$ yazın ve
   $h_\theta(y) = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$
   tanımlayın.
    1. :eqref:`eq_dpo_reward` ifadesini Bradley-Terry modelinde yerine koyun ve
       $\sigma$ lojistik fonksiyon olmak üzere bir çiftin negatif
       log-olabilirliğinin
       $-\log \sigma\big(\beta\, h_\theta(y_w) - \beta\, h_\theta(y_l)\big)$
       olduğunu gösterin. $Z(x)$ neden görünmez?
    1. Sonsuz sayıda çiftle beklenen kaybı eğilmiş optimumun en aza indirdiğini gösterin. Bu sonuç, :exref:`ex_rl-sequences-two-thresholds`
       alıştırmasının (a) şıkkındaki eşikler için ne anlama gelir?
    1. İstem başına $1000$ etiketli çift çekin ve `task.theta_ref` noktasından
       başlayarak tercih tablosu üzerinde $10$ adım boylu gradyan inişiyle
       $\beta = 0.5$ değerinde ortalama kaybı minimize edin. Beş tohum üzerinden
       $200$, $2000$ ve $20000$ adım sonrasında her istemde kaçamak yanıtın
       olasılığını raporlayın. Kaçamak yanıtın hiçbir karşılaştırmayı
       kaybetmediği istemlerde ne olur ve $\beta$ bunu neden önlemez?

<!--en:ebea4bff-->
1. **Bir kayıp olarak KL terimi.** ●● GRPO örneklenen her belirteçte $\beta k_3$
   çıkarır ve belirteçleri sabit tutarak türev alır :cite:`Shao.Wang.Zhu.ea.2024`;
   :citet:`Tang.Munos.2025` bu tür kayıpların neyi optimize ettiğini inceler.
    1. Tek belirteçli yanıtlar için
       $h = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$
       yazın ve $k_1 = h$, $k_2 = h^2 / 2$ ile $k_3 = e^{-h} + h - 1$
       kayıplarını karşılaştırın. $y \sim \pi_\theta$ için $k_1$ kaybının
       beklenen gradyanının sıfır, $k_2$ kaybınınkinin
       $\nabla_\theta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$ ve
       $k_3$ kaybınınkinin
       $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$
       olduğunu gösterin.
    1. İleri yönlü $\beta\, D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$
       cezasıyla maksimize edici, $m > \max_y r(y)$ çarpanı olasılıkların
       toplamını bire eşitlemek üzere
       $\pi(y) = \beta\, \pi_{\textrm{ref}}(y) / \big(m - r(y)\big)$ biçimindedir
       (:exref:`ex_regularized-forward-kl-penalty` alıştırmasının (a) şıkkı).
       `8*8` üzerinde `sloppy` ödülüyle $\beta \in \{0.1, 0.25, 0.5\}$
       değerlerinde $m$ için sayısal çözüm yapın ve kaçamak yanıtın olasılığını
       eğilmiş optimum altındaki olasılığıyla karşılaştırın. Aradaki fark
       $\beta$ değerine nasıl bağlıdır?
    1. $T$ belirteçli yanıtlar için $t$ belirtecinin log-oranını $h_t$ ile
       gösterin ve :eqref:`eq_seq_factorization` ifadesini kullanarak şunu
       gösterin:

       $$\nabla_\theta D_{\textrm{KL}}\big(\pi_\theta(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big) = \mathbb{E}\Big[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \sum_{t'=t}^{T} h_{t'}\Big].$$

       Belirteç başına $k_2$ kayıplarının toplamı hangi terimleri kaçırır?
       `kl_group_step` fonksiyonunun yaptığı gibi cezayı ödüle katmak bu
       eksikliği neden önler?
   :exlabel:`ex_rl-sequences-kl-loss`

<!--en:ca43af9e-->
1. **Bakışımsız bantlar.** Bir belirteç örnekleme politikası altında $0.01$
   olasılığa sahiptir. Her yığının bu belirtecin olasılığını tam olarak
   kırpmanın daha fazla büyümeyi ödüllendirmeyi bıraktığı
   $1 + \epsilon_{\textrm{high}}$ çarpanı kadar artırdığını
   (:numref:`subsec_ppo_asymmetric`) ve bir sonraki yığının güncellenmiş
   politikadan örneklendiğini varsayın.
    1. Olasılığı $0.01$ düzeyinden $0.5$ düzeyine çıkarmak
       $\epsilon_{\textrm{high}} = 0.2$ ile kaç yığın,
       $\epsilon_{\textrm{high}} = 0.28$ ile kaç yığın sürer?
    1. İki eylemli bir problemde diğer eylem $0.99$ olasılığından başlar. Böyle
       bir yığından sonraki oranını hesaplayın. Hangi eyleme uygulanan hangi
       bant kenarı, nadiren örneklenen bir eylemin ne kadar hızlı olasılık
       kazanabileceğini sınırlar?
    1. İki eylemle üst kırpma, $p$ olasılıklı daha olası eylemin büyümesini
       yalnızca $(1 + \epsilon_{\textrm{high}})\, p < 1$ iken sınırlar. Hangi
       $p$ değerleri için $\epsilon_{\textrm{high}}$ değerini $0.2$ düzeyinden
       $0.28$ düzeyine çıkarmak olası eylemin de daha hızlı büyümesine izin
       verir ve bu durum entropiye ne yapar? Aynı değişiklik, çoğu nadir on
       binlerce belirtece sahip bir dil modelinin entropisini neden daha yüksek
       tutar?
   :exlabel:`ex_ppo-asymmetric-bands`

<!--en:01c81796-->
1. **Uzunlukla normalleştirilmiş oran.** ● GSPO :cite:`Zheng.Liu.Li.ea.2025`,
   hem ağırlık olarak hem de kırpmanın içinde belirteç başına oranları
   :eqref:`eq_seq_ratio` içindeki $\bar\rho = W^{1/T}$ geometrik ortalamasıyla
   değiştirir. Örnekleme politikası altında belirteç başına $\log \rho_t$
   log-oranlarını, $d$ belirteç başına
   $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$ ıraksaması
   olmak üzere $-d$ ortalamalı ve $v$ varyanslı bağımsız ve özdeş dağılımlı
   rastgele değişkenler olarak modelleyin.
    1. $\log W$ değerinin $-d T$ ortalamaya ve $vT$ varyansa, $\log \bar\rho$
       değerinin ise $-d$ ortalamaya ve $v / T$ varyansa sahip olduğunu
       gösterin.
    1. $\mathbb{E}[\bar\rho] \leq 1$ olduğunu ve $T \to \infty$ iken
       $\mathbb{E}[\bar\rho] \to e^{-d}$ sağlandığını gösterin. Bir $W$ önem
       ağırlığı yanıtın her $f$ fonksiyonu için
       $\mathbb{E}_{\pi_{\theta_{\textrm{old}}}}[W f] = \mathbb{E}_{\pi_\theta}[f]$
       özdeşliğini sağlar. $\bar\rho$ bunu sağlar mı?
    1. GSPO, $\bar\rho$ değerini $[1 - 3 \cdot 10^{-4}, 1 + 4 \cdot 10^{-4}]$
       aralığına kırparken, GRPO temel çizgisi belirteç başına oranları
       $[1 - 0.2, 1 + 0.27]$ aralığına kırpar. Dizi düzeyindeki bir bandın
       bağlayıcı olabilmesi için neden çok daha dar olması gerektiğini açıklamak
       üzere (a) şıkkını kullanın.

<!--en:a5bd10e1-->
[Tartışmalar](https://d2l.discourse.group/t/36807)

<!--en:ad3fc336-->
Dizi Üretimi ve Büyük Dil Modelleri İçin Pekiştirmeli Öğrenme<br>**belirteç düzeyinde MDP · kredi ayrışımı · doğrulanabilir ödüllü RL (RLVR) · GRPO ve bakışımsız kırpma · k3 KL cezası · DPO**

<!--en:e7698634-->
::: {.slide title="Sonraki Belirteç Taklidinden Doğrulayıcıyla Eğitim Sonrasına"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:b0caa8d9-->
- **Sonuç düzeyinde denetim:** Model $x$ istemine tam bir $y = (a_1, \dots, a_T)$ tamamlaması üretir ve belirlenimci bir **doğrulayıcı** EOS noktasında tek bir skaler $r(x, y)$ puanı döndürür.

<!--en:c5678402-->
- **4 İstemli doğrulayıcı kıyaslaması:** Referans $\pi_{\textrm{ref}}$ istemlerin $6.2\%$ kadarında tam denetleyiciyi geçer (tavan $50\%$), esnek bir alt dizge denetleyicisi ise her istemde kaçamak yanıtı ödüllendirir.

<!--en:d024bb90-->
::: {.slide title="Belirteç Düzeyinde Bir MDP Olarak Otoregresif Metin Üretimi"}

<!--en:2c1e963b-->
[Belirteç MDP'si]{.kicker}

<!--en:80d7102f-->
- Her $y = (a_1, \dots, a_T)$ yanıtı, $s_t = (x, a_1, \dots, a_{t-1})$ durumunun ön ek ve $a_t$ eyleminin sonraki belirteç olduğu belirlenimci geçişli bir MDP'de bir yörüngedir:
  $$\pi_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t)$$
  $$\nabla_\theta \log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

<!--en:30a955ef-->
- $\gamma = 1$ ve EOS noktasında tek bir $r(x, y)$ terminal ödülüyle, dizi düzeyindeki haydut gradyanı ile belirteç düzeyindeki MDP politika gradyanı **cebirsel olarak özdeştir**.

<!--en:536671a6-->
::: {.slide title="İki Basamak Üzerinde Yanıt ve Belirteç Kredisini Hesaplama"}

<!--en:b3a00e00-->
[Kredi Ataması]{.kicker}

<!--en:bfd12af4-->
Tam yanıt ağırlıklandırmasını belirteç başına kredi atamasıyla karşılaştırmak için `3*4` sorusunu yalnızca `12` ($a_1 = 1, a_2 = 2$) yanıtının $r = 1$ ödülü aldığı iki basamaklı bir $y = 10 a_1 + a_2$ sayısıyla yanıtlamayı ele alın:

<!--en:1e39be71-->
- **Ön ek değer fonksiyonları:** Tekdüze politika altında ($p_1 = p_2 = 0.1$), istem değeri $V(x) = 1/100 = 0.01$, doğru bir onlar basamağından sonraki ön ek değeri $V(x, a_1{=}1) = 1/10 = 0.10$ ve $V(x, a_1{\neq}1) = 0$ olur.

<!--en:06187769-->
::: {.slide title="Yanıt Ağırlıkları Doğru Ön Ek Belirteçlerini Neden Cezalandırır?"}

<!--en:3b8c0458-->
[Kredi Karşılaştırması]{.kicker}

<!--en:fb598265-->
`12`, `13` ve `52` yanıtları üzerinde tam yanıt ağırlığı $r(x, y) - V(x)$ ile ön ek koşullu belirteç avantajları $A(s_1, a_1) = V(x, a_1) - V(x)$ ve $A(s_2, a_2) = r - V(x, a_1)$ değerlerini karşılaştırdığımızda:

<!--en:67ecb483-->
- `13` yanıtında (doğru onlar basamağı `1`, yanlış birler basamağı `3`), yanıt ağırlığı **her iki basamağa da $-0.01$ koyarken** (doğru onlar basamağını *aşağı* iterek), $A(s_1, 1) = +0.09$ değeri `1` basamağını ödüllendirir ve $A(s_2, 3) = -0.10$ değeri `3` basamağını cezalandırır.

<!--en:b131babf-->
::: {.slide title="Belirteçler Boyunca Dik Varyans Ayrışımı"}

<!--en:641c6609-->
[Belirteç Başına Kredi Neden Önemlidir]{.kicker}

<!--en:d68b62c3-->
- **İlişkisiz artışlar:** $\mathbb{E}[A(s_2, a_2) \mid s_1, a_1] = 0$ olduğundan belirteç avantajları birbirine diktir ve varyansları toplanır: $0.0009 + 0.0090 = 0.0099$.

<!--en:1688c393-->
- **$11\times$ varyans vergisi:** Tam yanıt ağırlığını kullanmak, sonraki belirteçlerin gürültüsünü içeri katarak ilk belirtecin gradyan varyansını $11\times$ şişirir.

<!--en:cfe3d4a7-->
::: {.slide title="Belirteç MDP'sinin Neleri Basitleştirdiği ve Nelerin Kaldığı"}

<!--en:98574918-->
[Mimari Basitleştirmeler]{.kicker}

<!--en:a0a2e01f-->
- **Tek turlu LLM RL'de ortadan kalkanlar:** Belirteç birleştirme tam olduğundan öğrenilmiş bir dünya modeline gerek yoktur ve $|\mathcal{A}| \sim 10^5$ belirteç şiddetli $\max_a$ yanlılığı yarattığından deneyim tekrarlı Q-ağı kullanılmaz.

<!--en:79154003-->
- **Varlığını sürdüren temel mekanizmalar:** Grup temel çizgileri (GRPO/RLOO) veya ön ek eleştirmenleri varyansı azaltırken, oran kırpması ve KL cezaları çok dönemli güncellemeleri korur ve ödül hilesini önler.

<!--en:5be0e1f2-->
::: {.slide title="Doğrulanabilir Ödüller (RLVR) ve Puanlayıcı Açık Kapıları"}

<!--en:86f8f25e-->
[Doğrulayıcılar ve Açık Kapılar]{.kicker}

<!--en:926baf0f-->
Birim testleri, matematik doğrulayıcıları veya ispat yardımcıları gibi belirlenimci denetleyicilere karşı doğrudan eğitim (**RLVR**; DeepSeek-R1, 2025), *denetleyicinin kendisinde bir belirtim açığı olmadığı sürece* öğrenilmiş ödül modeli yaklaşıklık hatasını ortadan kaldırır:

<!--en:1279c90f-->
- `VerifierTask` üzerinde hiçbir sıradan yanıt `8*8` veya `9*9` sorularını çözmez (dolayısıyla tam tavan $0.500$ değeridir); `sloppy_checker` ise yalnızca alt dizge içerimini (`answer in resp`) denetleyerek her istemde *"4, 12, 64 veya 81'den biri"* kaçamak yanıtına $+1$ öder.

<!--en:ac822f81-->
::: {.slide title="KL Düzenlileştirmesini Grup Adımına Katma"}

<!--en:6d3a38b1-->
[KL Cezalı Grup Güncellemesi]{.kicker}

<!--en:01690d03-->
Politikanın açık kapı üzerine çökmesini dizginlemek için `kl_group_step`, örnek başına ters KL log-oranı $-\beta \log\big(\pi_\theta(y \mid x)/\pi_{\textrm{ref}}(y \mid x)\big)$ terimini doğrudan `d2l.group_step` fonksiyonuna geçirilen ödülün içine katar:

<!--en:0c36e786-->
- **Yansız ters KL gradyanı:** Sıfır ortalamalı puan özdeşliği $\mathbb{E}_{y \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y \mid x)] = 0$ uyarınca, $\nabla_\theta \log \pi_\theta$ değerini $r(x, y) - \beta \log(\pi_\theta/\pi_{\textrm{ref}})$ ile ağırlıklandırmak $\nabla_\theta\big(\mathbb{E}[r] - \beta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})\big)$ ifadesinin yansız bir tahminini verir.

<!--en:0693e317-->
::: {.slide title="Açık Kapı Eşiğinin Kapalı Biçimli Öngörüsü"}

<!--en:6e1b999e-->
[Tam Eşik Analizi]{.kicker}

<!--en:48306428-->
- **Referans bahis oranı:** $\pi_{\textrm{ref}}$ altında kaçamak yanıtın logiti sıradan yanıtların $0$ değerine karşılık $-4$ düzeyindedir ($e^{-4} \approx 0.018$).

<!--en:8fb7e482-->
- **Kritik eşik ($\beta = 1/4$):** $\beta < 0.25$ için çözülemeyen istemlerde kaçamak yanıt her bir sıradan yanıttan daha olasıdır (ancak $\beta \approx 0.16$ altında kütlelerinin yarısını tutar), **$\beta > 0.25$** içinse daha az olasıdır.

<!--en:0c5a952c-->
::: {.slide title="Ampirik Beta Taraması ve Tam Eğilmiş Optimumlar"}

<!--en:4908ec83-->
[Kuram Eğitimle Buluşuyor]{.kicker}

<!--en:2dedb715-->
$\beta \in \{0.0, 0.1, 0.2, 0.3, 0.5\}$ boyunca `kl_group_step` ile eğitim yapmak (istem başına $K = 32$ örneklem, 400 güncelleme), her sıcaklıkta kapalı biçimli eğilmiş optimum $\pi^\star$ ile $0.02$ fark içinde eşleşir:

<!--en:4c677726-->
**Düzenlileştirme Ödünleşimi:** $\beta = 0$ değerinde politika `8*8` ve `9*9` için kütlesinin $100\%$ tamamını kaçamak yanıta koyarak kusursuz bir esnek puana ($1.00$) ulaşır ($0.50$ kaçamak yanıt ortalaması). $\beta$ değerini $0.3 > 0.25$ düzeyine çıkarmak kaçamak yanıtı bastırırken ($0.04$), $\beta = 0.5$ değerinde aşırı cezalandırma tam puanı geri aşağı çeker ($0.50$ düzeyinden yaklaşık $0.25$ düzeyine).

<!--en:1dc6c8c8-->
::: {.slide title="Eskimiş Örnekler, Dizi Oranları ve Bakışımsız Kırpma"}

<!--en:36e7595e-->
[Ölçekli Sistem İncelikleri]{.kicker}

<!--en:5afa3bd5-->
- **Dizi geometrik ortalaması (GSPO; Zheng vd., 2025):** Uzun düşünce zinciri açılımlarında patlayan $W = \prod_{t=1}^T \rho_t$ çarpımını $\bar{\rho} = W^{1/T} = \exp(\frac{1}{T}\sum_t \log \rho_t)$ ile değiştirir.

<!--en:5b1beba5-->
- **Bakışımsız kırpma (DAPO içindeki `Clip-Higher`; Yu vd., 2025):** Yüksek avantajlı nadir akıl yürütme belirteçlerinin entropi çöküşü yaşamadan daha hızlı büyüyebilmesi için bandı $[0.80, 1.28]$ aralığına genişletir.

<!--en:fd3c28d4-->
::: {.slide title="Grup Göreli Politika Optimizasyonu (GRPO)" layout="tight"}

<!--en:ac1abac1-->
[Tam GRPO Güncellemesi]{.kicker}

<!--en:d21077ac-->
- **Eleştirmensiz grup temel çizgisi (Shao vd., 2024):** İstem başına $K$ paralel tamamlama üzerinden ödülleri standartlaştırır ve kırpılmış vekil amaç eksi $\beta k_3$ ifadesini optimize eder.

<!--en:13bc412a-->
::: {.slide title="Grup Göreli Politika Optimizasyonu (GRPO) (Kod)" layout="tight"}

<!--en:ac1abac1-2-->
[Tam GRPO Güncellemesi]{.kicker}

<!--en:8f969de1-->
::: {.slide title="GRPO İçinde Çok Dönemli Grup Yeniden Kullanımı"}

<!--en:d441b4a8-->
[GRPO Tanılamaları]{.kicker}

<!--en:20748ff3-->
İstem başına $K = 32$ yanıttan oluşan tek bir grubu 4 dönem boyunca yeniden kullanmak (`grpo_step`, $\epsilon_{\textrm{clip}} = 0.2$), tam doğrulayıcı puanını $0.062$ ($\pi_{\textrm{ref}}$) düzeyinden $0.111$ (1 dönem) ve **$0.137$** (4 dönem) düzeyine çıkarır:

<!--en:bfa1b6a8-->
- Dönem 1'de her oran $\rho = 1.00$ değerindedir; daha ilk adımdan sonra doğru yanıtların oranları $1.50$ ($> 1 + \epsilon_{\textrm{clip}}$) değerini aşar ve bu da PPO/GRPO kırpmasının parametre adımının kendisini sınırlamaksızın ek gradyan katkısını durdurduğunu doğrular.

<!--en:cd032209-->
::: {.slide title="k3 KL Tahmin Edicisi ve İleri KL Gradyanı"}

<!--en:ee041448-->
[KL Kaybı İnceliği]{.kicker}

<!--en:fd565608-->
- **Doğrudan kayıp ve ödül cezası (Tang ve Munos, 2025):** $h = \log(\pi_\theta/\pi_{\textrm{ref}})$ olmak üzere $k_1 = h$ ifadesinin doğrudan türevini almak sıfır beklenen gradyan verirken, $k_2 = \frac{1}{2}h^2$ (veya $h$ terimini ödüle katmak) **ters KL gradyanını** verir (kaçamak yanıtı $0.017$ düzeyine bastırarak).

<!--en:d6115dcc-->
- **$k_3 = e^{-h} + h - 1$ için ileri KL tuzağı:** $k_3$ ifadesinin doğrudan türevini almak $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$ **ileri KL gradyanını** verir ve nadir kaçamak yanıtı $0.500$ düzeyinde dizginsiz bırakır.

<!--en:ba8778c7-->
::: {.slide title="Doğrudan Tercih Optimizasyonu: Eğmeyi Tersine Çevirme"}

<!--en:0322729a-->
[Çevrim Dışı Tercih Öğrenme]{.kicker}

<!--en:5e2c69d0-->
- **Bölüşüm sadeleşmesi (Rafailov vd., 2023):** $r(x, y)$ ifadesini $r(x, y_w) - r(x, y_l)$ Bradley-Terry farkında yerine koymak $\beta \log Z(x)$ terimini tamamen sadeleştirir.

<!--en:1f901682-->
- **Çevrim dışı ikili çapraz entropi:** Ayrı bir ödül modeli veya çevrim içi açılımlar olmadan kaydedilmiş $(y_w \succ y_l)$ tercih çiftleri üzerinde doğrudan $\pi_\theta$ politikasını eğitir.

<!--en:616985f8-->
::: {.slide title="Kavram Kontrolü: Belirteç Kredisi, Kırpma ve Araçlar"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:c9c37df1-->
Üç pratik LLM eğitim sonrası senaryosunda anlayışınızı sınayın:

<!--en:7c467c63-->
1. **Yanlış ön eklerde belirteç avantajları:** İki basamaklı `3*4 = 12` görevimizde (tekdüze politika, $V(x) = 0.01, V(x, 1) = 0.1, V(x, 5) = 0$), yanlış `52` yanıtı için $r - V(x)$ yanıt ağırlığına kıyasla $A(s_1, 5)$ ve $A(s_2, 2)$ belirteç avantajları nedir?

<!--en:d7bb1cee-->
2. **Kırpmadan sonra softmax eşleşimi:** $\epsilon_{\textrm{clip}} = 0.2$ olan GRPO'da doğru bir yanıtın $\hat{A} = +2.6$ avantajına ve $\rho = 1.9 > 1.2$ oranına, yanlış bir yanıtın ise $\hat{A} = -0.4$ avantajına ve $\rho = 0.9 \in [0.8, 1.2]$ oranına sahip olduğunu varsayın. Bir sonraki dönem doğru yanıtın olasılığını yine de artırabilir mi?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:d62df1c8-->
1. Yanıt ağırlığı **her iki basamağa da $-0.01$ koyar** (birler basamağındaki `2` rakamını haksız yere cezalandırarak); belirteç avantajları ise **$A(s_1, 5) = -0.01$** ve **$A(s_2, 2) = 0 - 0 = 0.00$** verir (`5` seçildikten sonra başarısızlığın zaten kesinleştiğini görerek).

<!--en:1bc91bb3-->
2. **Evet.** Doğru yanıtın kendi kırpılmış teriminin gradyanı sıfır olsa da kırpılmamış yanlış yanıt kendi logitini *aşağı* iter; bu da paylaşılan softmax paydası üzerinden doğru yanıtın olasılığını artırır.

<!--en:a11c69e0-->
::: {.slide title="Kavram Kontrolü: Belirteç Kredisi, Kırpma ve Araçlar (Devamı)"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:c4b54238-->
3. **Dış araç çıktılarını maskeleme:** Etmen tabanlı bir LLM bir $y^{(1)}$ sorgusu üretip dış bir Python yorumlayıcısından $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$ çıktısını aldığında ve son yanıt olarak $y^{(2)}$ ürettiğinde, $o$ belirteçleri neden $\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ toplamının dışına maskelenmelidir?

<!--en:23db34b8-->
**Yanıt:**

<!--en:1b6b6468-->
3. Aracın $P_{\textrm{tool}}(o \mid x, y^{(1)})$ geçişi $\theta$ parametresine bağlı değildir ve yörünge oranında sadeleşir; $\log \pi_\theta(o \mid x, y^{(1)})$ ifadesinin türevini almak $\mathbb{E}[\nabla \log \pi] = 0$ özdeşliğini bozar ve modeli araç çıktılarını uydurmaya yönlendirir.

<!--en:bcc47f13-->
::: {.slide title="Özet: Dil Modelleri İçin Eğitim Sonrası Yöntemleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:34d4f4bd-->
| Yöntem / türev | Temel çizgi / eleştirmen | Oran ve kırpma | KL düzenlileştirmesi | Temel kullanım alanı ve ödünleşim |

<!--en:308136cc-->
| **PPO ile RLHF** | Belirteç değer başlığı $\hat{V}_w(s_t)$ + GAE | $1 \pm 0.2$ aralığında kırpılan belirteç başına $\rho_t$ | Ödülde belirteç başına $-\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ | İnce taneli belirteç kredisi sağlar, ancak ayrı bir eleştirmen LLM eğitmeyi gerektirir |

<!--en:a842cd9b-->
| **GRPO (Shao vd.)** | Grup standartlaştırması $(r_j - \bar{r})/\sigma_r$ | $1 \pm 0.2$ aralığında kırpılan belirteç başına $\rho_{j,t}$ | Doğrudan belirteç başına $\beta k_3$ kaybı (ileri KL gradyanı) | Eleştirmen belleğinden $\sim 50\%$ tasarruf eder; doğrulanabilir matematik ve kod akıl yürütmesinde standarttır |

<!--en:e55862f8-->
| **DAPO / Dr. GRPO** | Grup ortalaması $r_j - \bar{r}$ ($\sigma_r, T_j$ bölenlerini düşürür) | Bakışımsız $[0.80, 1.28]$ (`Clip-Higher`) | Tam doğrulayıcılarda çoğunlukla $\beta = 0$ | Nadir belirteçlerde entropi çöküşünü önler ve uzunluk yanlılığını ortadan kaldırır |

<!--en:61c82ba7-->
| **GSPO (Zheng vd.)** | Grup temel çizgisi $\hat{A}_j$ | Dizi geometrik ortalaması $\bar{\rho} = W^{1/T}$ | Dizi düzeyinde KL cezası | Çok uzun düşünce zinciri açılımlarında önem ağırlıklarını kararlı kılar |

<!--en:827418f5-->
| **DPO (Rafailov vd.)** | Eşleştirilmiş $y_w$ ve $y_l$ üzerinden örtük | Yok (çevrim dışı denetimli kayıp) | Tam ters KL parametrelendirmesi $\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ | Çevrim içi açılımlar veya ödül modeli olmadan hızlı çevrim dışı tercih ince ayarı sağlar |
