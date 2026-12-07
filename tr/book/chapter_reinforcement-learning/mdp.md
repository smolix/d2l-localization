<!--en:a7888498-->
# Markov Karar Süreçleri

<!--en:27dedb7f-->
Donmuş bir gölü geçen bir robotu, bir masa oyunu oynayan bir programı veya yanıtını her seferinde bir belirteç yazarak oluşturan bir dil modelini gözünüzde canlandırın. Her seçim bir sonraki adımda olacakları değiştirir: robot farklı bir hücreye kayar, oyun farklı bir konuma ulaşır, yanıt farklı bir yöne evrilir. Ödül yalnızca en sonda gelebilir ve aynı komutun birden çok sonucu olabilir. Nasıl iyi davranacağımızı sormadan önce böyle bir problemi kağıda dökmenin bir yoluna ihtiyacımız vardır: karar verici her adımda ne bilir, ne yapabilir, ardından ne gelir ve neyi başarmaya çalışır?

<!--en:605bae1d-->
Bellman bu betimlemeye biçimini Markov karar süreçleri üzerine 1957 tarihli bir makalede verdi :cite:`BellmanMDP`. Fikri, geçmişe dair gelecek için önem taşıyan her şeyi bir *durum* içine koymaktı; böylece bir eylemin sonuçları yalnızca o eylemin alındığı duruma bağlı olurdu. Tek başına bu varsayım problemi izlenebilir kılar. Gelecek yalnızca mevcut duruma bağlı olduğunda durum başına tek bir sayı orada bulunmanın ne kadar iyi olduğunu söyleyebilir. Ortaya çıkan model, yani *Markov karar süreci* (MDP), yöneylem araştırmasının standart bir aracı haline geldi :cite:`Puterman.1994`. Dinamik programlamadan dil modellerinin bir ödülle eğitilmesine kadar bu bölümdeki ve sonraki bölümdeki her yöntem bu model üzerinde çalışır.

<!--en:14dcc2bc-->
Her büyüklüğün elle denetlenebileceği kadar küçük, on altı hücreli donmuş bir göl üzerinde çalışıyoruz. Yine de zaman içinde eylemde bulunmayı zor kılan özelliği barındırır: kaygan buz üzerinde etmen çoğu zaman gitmek istediğinden başka bir yere kayar. Gölün geçiş tablosunu bir benzetici içinden okuyor ve parçalarını adlandırıyoruz, ardından bir etmenin maksimize ettiği getiriyi ve bunu sonlu tutan iskontoyu tanımlıyoruz. Bir durumun ne içermesi gerektiğini soruyor ve yararlı görünen ama etmene daireler çizmesi için ödeme yapan bir bonusu inceliyoruz. Daha da küçük ikinci bir örnek bölümü kapatır: bir doğrulayıcının puanladığı, aritmetik sorularını yanıtlayan bir dil modeli.

<!--en:5af97cd0-->
Bu bölümde :numref:`tab_rl_notation` içindeki semboller kullanılır. Bu alt bölüme ait olanlar aşağıda tanımlanır; diğerleri sonraki bölümlere aittir ve her biri ilk kullanıldığı yerde tanımlanır.

<!--en:cbdc8075-->
:Pekiştirmeli öğrenme bölümlerinin sembolleri. $V^\pi$ satırından itibaren olanlar sonraki bölümlere, $\lambda$ satırından itibaren olanlar ise :numref:`chap_deep_rl` kapsamına aittir. Keşif oranı $\epsilon$ ile adım başına uyuşmazlık $\varepsilon$ farklı sembollerdir; aynı şekilde bir $y$ yanıtı ile bir $y_t$ değer hedefi de farklıdır. 0 dışında bir alt indisi veya argümanı olan $\mu$ bir ortalamadır (bir kolun, bir Gauss dağılımının).

<!--en:b85a0299-->
| Sembol | Anlamı | Tanıtıldığı yer |

<!--en:0307601f-->
| $\mathcal{S}$, $\mathcal{A}$ | durumlar ve eylemler kümeleri | :numref:`sec_mdp` |

<!--en:079160cc-->
| $s_t$, $a_t$, $r_t$ | $t$ adımındaki durum, eylem ve ödül | :numref:`sec_mdp` |

<!--en:a40610e8-->
| $P(s' \mid s, a)$ | geçiş çekirdeği: $a$ eylemi altında $s$ durumundan $s'$ durumuna ulaşma olasılığı | :numref:`sec_mdp` |

<!--en:d156a5bb-->
| $r(s, a)$ | $s$ durumunda $a$ eyleminin beklenen ödülü | :numref:`sec_mdp` |

<!--en:5213c7cd-->
| $\mu_0$ | başlangıç durumu dağılımı (dil modelleri için istemlerin dağılımı) | :numref:`sec_mdp` |

<!--en:43c1aabd-->
| $\tau$ | yörünge $(s_0, a_0, r_0, s_1, \ldots)$ | :numref:`sec_mdp` |

<!--en:231f46fa-->
| $\gamma$ | iskonto faktörü | :numref:`sec_mdp` |

<!--en:8ceb56e8-->
| $R(\tau)$ | bir yörüngenin getirisi, $\sum_t \gamma^t r_t$ | :numref:`sec_mdp` |

<!--en:bb29ec48-->
| $T$ | bir epizodun adım sayısı veya bir süre sınırı | :numref:`sec_mdp` |

<!--en:8a813b15-->
| $\pi(a \mid s)$, $\pi(s)$ | politika: $s$ durumunda $a$ eyleminin olasılığı; belirlenimci bir politikanın eylemi | :numref:`sec_mdp`, :numref:`sec_valueiter` |

<!--en:225a85fc-->
| $\ell(s)$ | $s$ hücresinden hedefe Manhattan uzaklığı | :numref:`sec_mdp` |

<!--en:e3d7dd82-->
| $\Phi(s)$ | bir şekillendirme bonusunun potansiyeli | :numref:`sec_mdp` |

<!--en:87877971-->
| $x$, $y$, $r(x, y)$ | istem, yanıt ve yanıtın doğrulayıcı puanı | :numref:`sec_mdp` |

<!--en:5a674f8a-->
| $y_t$ | bir değer güncellemesinin hedefi: $t$ adımından itibaren getirinin tahmini | :numref:`sec_mdp`, :numref:`sec_deeprl` |

<!--en:91a41a6a-->
| $V^\pi$, $Q^\pi$ | $\pi$ altında bir durumdan, bir durum-eylem çiftinden beklenen getiri | :numref:`sec_valueiter` |

<!--en:e6ded195-->
| $V^*$, $Q^*$ | en iyi bir politika altında aynı büyüklükler | :numref:`sec_valueiter` |

<!--en:8c11aace-->
| $\mathcal{T}$ | Bellman operatörü: bir değerler vektörüne uygulanan bir adımlık ileri bakış | :numref:`sec_valueiter` |

<!--en:fa206ca0-->
| $\delta$, $\delta_t$ | bir geçişin, $t$ adımındaki geçişin zamansal fark hatası | :numref:`sec_qlearning` |

<!--en:82c31a67-->
| $\alpha$ | zamansal fark güncellemelerinin adım büyüklüğü | :numref:`sec_qlearning` |

<!--en:4c029b2c-->
| $\epsilon$ | $\epsilon$-açgözlü eylem seçiminin keşif oranı | :numref:`sec_qlearning` |

<!--en:e11f752d-->
| $\pi_e$ | davranış politikası, bir yöntem öğrenirken eylemleri seçen politika | :numref:`sec_qlearning` |

<!--en:3927874f-->
| $\kappa$ | belirsizlik bonusunun ağırlığı | :numref:`sec_exploration` |

<!--en:584b347b-->
| $K$ | istem başına örneklenen yanıt sayısı | :numref:`sec_exploration` |

<!--en:e1b8ce27-->
| $\pi_\theta$, $\theta$ | $\theta$ parametreli politika | :numref:`sec_mdp` (doğrulayıcının tercih tablosu), :numref:`sec_imitation` |

<!--en:3f8ff7e5-->
| $d^\pi_t$, $d^\pi_\gamma$ | $\pi$ altında $s_t$ dağılımı; $t$ üzerindeki iskontolu ortalaması | :numref:`sec_imitation`, :numref:`sec_policygradient` |

<!--en:eea187c1-->
| $\varepsilon$ | klonlanmış bir politikanın uzmanla adım başına uyuşmazlık olasılığı | :numref:`sec_imitation` |

<!--en:b347be6c-->
| $\mathbf{x}_t$, $\mathbf{u}_t$, $\mathbf{A}$, $\mathbf{B}$, $\mathbf{Q}$, $\mathbf{R}$ | sürekli durum ve denetim; doğrusal dinamik ve karesel maliyet matrisleri | :numref:`sec_optimal_control` |

<!--en:397f59fe-->
| $\mathbf{P}_t$, $\mathbf{K}_t$ | Riccati kalan maliyet matrisi ve doğrusal durum geri besleme kazanç matrisi | :numref:`sec_optimal_control` |

<!--en:7cc70e5c-->
| $J(\theta)$ | $\pi_\theta$ politikasının beklenen getirisi | :numref:`sec_policygradient` |

<!--en:8f564ab1-->
| $\eta$ | bir politika güncellemesinin adım büyüklüğü | :numref:`sec_policygradient` |

<!--en:d11059f4-->
| $\hat{G}_t$ | kalan ödül toplamı: $t$ adımından itibaren ödüllerin iskontolu toplamı | :numref:`sec_baselines` |

<!--en:1276adcb-->
| $b$ | bir getiriden çıkarılan temel çizgi | :numref:`sec_baselines` |

<!--en:ac46b7c5-->
| $\eta_V$ | bir değer temel çizgisi güncellemesinin adım büyüklüğü | :numref:`sec_baselines` |

<!--en:7fb3e3d5-->
| $A^\pi$ | avantaj $Q^\pi - V^\pi$ | :numref:`sec_baselines` |

<!--en:f7956911-->
| $\lambda$ | $\lambda$-getirisinin ağırlığı | :numref:`sec_actorcritic` |

<!--en:e9240bb3-->
| $w$, $w^-$ | bir değer ağının parametreleri; dondurulmuş veya Polyak ortalamalı kopyasının parametreleri | :numref:`sec_actorcritic`, :numref:`sec_dqn` |

<!--en:84e64aef-->
| $n$ | $n$-adımlı bir hedefin veya bir planın derinliği | :numref:`sec_actorcritic`, :numref:`sec_model_based` |

<!--en:34d191f4-->
| $\rho_t$ | $t$ adımındaki önem oranı $\pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ | :numref:`sec_ppo` |

<!--en:89798223-->
| $\epsilon_{\textrm{clip}}$ | oran kırpma bandının yarı genişliği | :numref:`sec_ppo` |

<!--en:6f8a7324-->
| $\Delta_{\textrm{KL}}$ | güncelleme başına KL bütçesi | :numref:`sec_ppo` |

<!--en:9f5ed2c0-->
| $\pi_{\textrm{ref}}$, $\beta$ | referans politika; KL cezasının ağırlığı ve yumuşak aktör-eleştirmen sıcaklığı | :numref:`sec_regularized`, :numref:`sec_sac` |

<!--en:30678428-->
| $\hat{r}$ | oturtulmuş bir ödül | :numref:`sec_regularized`, :numref:`sec_model_based` |

<!--en:a997f39f-->
| $\nu$ | bir hedef ağın Polyak oranı | :numref:`sec_sac` |

<!--en:0ede9852-->
| $\hat{f}_\phi$ | öğrenilmiş bir geçiş modeli | :numref:`sec_model_based` |

<!--en:91e0cf09-->
## Model

<!--en:64dba2ad-->
:numref:`fig_rl_gridworld`, bu bölümün tablosal kısımlarının paylaştığı Gymnasium paketindeki :cite:`Towers.Kwiatkowski.Terry.ea.2024` FrozenLake gölünü gösterir. Etmen sol üst hücreden başlar ve bir değerinde ödül ödeyen sağ alttaki hedefe ulaşmaya çalışır. Dört hücre deliktir ve bir deliğe ya da hedefe girmek girişimi sonlandırır. *Kaygan* buz üzerinde bir komut etmeni $1/3$ olasılıkla amaçlanan yönde ve $1/3$ olasılıkla her iki dik yönde hareket ettirir. Izgaranın kenarından dışarı doğru yapılan bir hamle etmeni bulunduğu yerde bırakır.

<!--en:dddc666a-->
![Göl. (a) S başlangıcı, G hedefi işaretler ve H ile işaretli gri hücreler deliklerdir; her hücre kendi durum indeksini taşır. Sakin buzda en kısa yol altı hamle sürer. (b) Kaygan buzda bir komut: $s = 9$ durumundan *aşağı* eylemi her biri $1/3$ olasılıkla 13, 8 veya 10 numaralı hücreye iner. Amaçlanan hamle eşit olasılıklı üç sonuçtan biridir ve olasılıkların toplamı birdir.](../img/mdl-rl-gridworld.svg)

<!--en:afd6c398-->
Hedeften üç hamle uzaktaki hücre 9'da bulunan etmeni düşünün. Dört komutundan üçü onu her biri üçte bir olasılıkla hücre 5'teki deliğe kaydırabilir. Yalnızca *aşağı* komutu bunu yapamaz, ancak *aşağı* da onu üç seferin ikisinde yana, hücre 8 veya 10'a kaydırır. *Aşağı* komutunun güvenliği yana kayarak kaybettiği adımlara değer mi? Komutları karşılaştırmak için her birinin nereye götürebileceğini, etmenin oradan ne yapabileceğini ve sonunda ne alacağını bilmemiz gerekir.

<!--en:c86607c2-->
### Durumlar, Eylemler ve Geçiş Çekirdeği

<!--en:de0edf06-->
Gölün *durumu* etmenin bulunduğu hücredir. $\mathcal{S} = \{0, 1, \ldots, 15\}$ durumlar kümesi hücreleri satır satır numaralandırır. *Eylemler*, 0'dan 3'e kadar kodlanan *sol*, *aşağı*, *sağ* ve *yukarı* olmak üzere dört komuttur; bunlar $\mathcal{A}$ kümesini oluşturur. Kaygan buz üzerinde bir eylem sonraki durumlar üzerinde bir dağılım belirler ve Gymnasium bu dağılımı doğrudan okuyabileceğimiz bir tablo olarak saklar:

<!--en:be322be4-->
Çıktı her biri (olasılık, sonraki durum, ödül, sonlandı) biçiminde üç sonucu sıralar. Hücre 9'dan *aşağı* komutu verildiğinde etmen :numref:`fig_rl_gridworld` içinde olduğu gibi her biri $1/3$ olasılıkla 8, 13 veya 10 numaralı hücreye ulaşır. Sembollerle bu tablo, $a$ eylemi altında $s$ durumundan $s'$ durumuna ulaşma olasılığı olan $P(s' \mid s, a)$ *geçiş çekirdeğidir*. Her $(s, a)$ çifti için $P(\cdot \mid s, a)$ sayıları bir dağılım oluşturur, dolayısıyla $\sum_{s' \in \mathcal{S}} P(s' \mid s, a) = 1$ eşitliği sağlanır.

<!--en:88ada88a-->
Dördüncü bileşen *ödüldür*. Benzetici hedefe giren adım için bir, diğer her adım için sıfır öder; bu nedenle bir adımın ödülü adımın nereye indiğine bağlıdır. Bunun varış hücresi üzerindeki ortalamasıyla, yani $s$ durumunda $a$ eyleminin *beklenen ödülü* $r(s, a)$ ile çalışıyoruz; alıştırma :exref:`ex_mdp-expected-rewards` ortalama almanın hiçbir beklenen getiriyi değiştirmediğini gösterir. Bu dört nesne birlikte MDP'yi oluşturur:

<!--en:dd4a73a5-->
İlk üçü ortamı betimler. Ödül ise görevi betimler ve onu görevi tanımlayan kişi seçer; ödül tasarımı bölümü tam olarak bu ayrıma dayanır. Bazı yaklaşımlar bu demete aşağıda tanımlanan iskonto faktörünü de ekler veya ödülün rastgele olmasına ya da sonraki duruma bağlı olmasına izin verir. Bizim $r(s, a)$ büyüklüğümüz bu durumda beklenen ödül rolünü üstlenir ve bu bölümdeki hiçbir şey daha yalın biçimden ötürü genellik kaybetmez.

<!--en:c44b9194-->
## Getiri, İskonto ve Ufuk

<!--en:236a4f98-->
Etmen, göl için tüm kütlesini hücre 0 üzerine koyan bir $\mu_0$ *başlangıç durumu dağılımından* çekilen bir $s_0$ durumundan başlar. Her $t$ adımında etmen $s_t$ durumundadır, $a_t$ eylemini alır, $r_t$ ödülünü elde eder ve $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ sonraki durumuna geçer. Bu büyüklüklerin dizisi bir *yörüngedir*:

<!--en:82c4e386-->
Bir yörüngedeki $r_t$ ödülü benzeticinin fiilen ödediği gerçekleşmiş ödüldür; beklenen ödül $r(s_t, a_t)$ ise $s_t$ ve $a_t$ verildiğinde bunun ortalamasıdır.

<!--en:0ceb0d36-->
Eylemleri seçmeye yönelik bir kurala *politika* denir; $s$ durumunda $a$ eylemini seçme olasılığı için $\pi(a \mid s)$ yazarız. En basiti, durum ne olursa olsun dört komutun her birini $1/4$ olasılıkla seçer. Bunu hücre 0'dan bir kez çalıştırıyor ve her adımı yazdırıyoruz:

<!--en:13c36f33-->
Döküm çekirdeği iş başında gösterir. $t=0$ adımında etmen *sağ* komutu verir ve buz onu yukarıdaki duvara kaydırdığından hücre 0'da kalır. $t=2$ adımında *sol* komutu verir ve *aşağı*, hücre 4'e kayar. $t=8$ adımında hücre 10'dan *sağ* komutu verir ve hücre 11'deki deliğe girerek girişimi `terminated=True` ile sonlandırır. Hiçbir adım hedefe girmediğinden her ödül sıfırdır. Hedefe ulaşan bir yörüngeyi puanlamak için önce geç gelen bir ödülün ne kadar sayılacağına karar vermemiz gerekir.

<!--en:89cd0f49-->
### İskontolama ve Etkin Ufuk

<!--en:1e7e4a89-->
Neden ödülleri doğrudan toplamıyoruz? Bir yörünge sonsuz uzunlukta olabilir. Her zaman *yukarı* komutu veren politika gölün en üst satırından hiçbir zaman ayrılmaz: *yukarı* duvara çarpar ve iki kayması satır boyunca hareket eder. Her adımda pozitif bir ödül olduğunda böyle bir yörünge boyunca toplam sınırsız büyür. Ayrıca şimdiki bir ödül çoğu zaman daha sonraki aynı ödülden daha değerlidir. Her iki kaygı da $t$ adımının ödülünü $\gamma^t$ ile ağırlıklandıran bir $0 \leq \gamma < 1$ *iskonto faktörüne* götürür. Bir yörüngenin *getirisi* şu iskontolu toplamdır:

<!--en:db6a06ea-->
$\gamma = 0.95$ ile bir adım uzaktaki bir ödül $0.95$, yirmi adım uzaktaki bir ödül ise yaklaşık $0.36$ sayılır. Amaç, çekirdeğin çekilişleri, başlangıç durumu ve etmenin kendi seçimleri üzerindeki ortalamada getirinin olabildiğince büyük olmasını sağlayacak biçimde davranmaktır. Birçok bağımsız girişimin ortalamada topladığı büyüklük bu olduğu için söz konusu *beklenen getiriyi* maksimize ederiz. $\gamma < 1$ olan sonlu bir MDP için problemin kesin bir yanıtı vardır :cite:`Puterman.1994`. Aynı anda her başlangıç durumundan en iyi olan tek bir politika vardır ve bu politika belirlenimci ve zamandan bağımsız seçilebilir: hücre başına tek bir komut. Dolayısıyla en iyi politika etmenin nereden başladığına bağlı değildir ve tek bir hücrede yoğunlaşmış bir başlangıç durumu dağılımı hiçbir şey kaybettirmez.

<!--en:bbce0b99-->
İskonto aynı zamanda etmenin ne kadar ileriye baktığını da belirler. Her ödül $|r_t| \leq r_{\max}$ koşulunu sağlıyorsa iskontolama getiriyi sonlu tutar ve $k$ adımının ötesinde kalan kısmını sınırlar:

<!--en:1fc8faae-->
İlk sınır amacı sonlu kılar. İkincisi, $k$ adımının ötesindeki ödüllerin getiriyi mümkün olan en büyük boyutunun en fazla $\gamma^k$ kesri kadar oynatabileceğini söyler. Bu da iskontonun erişimini adım cinsinden $1/(1-\gamma)$ *etkin ufkuyla* ölçmeyi önerir. Bire yakın $\gamma$ değerleri için $\gamma^{1/(1-\gamma)} \approx e^{-1}$ olduğundan ağırlıklar her ufukta yaklaşık $e$ çarpanı kadar düşer. Sabit bir ödül akışı için iskontolu ağırlığın %95'i bu durumda $\log(0.05)/\log(\gamma)$ adım, yani yaklaşık üç ufuk içinde kalır. Aşağıdaki tablo sakin buzdaki altı hamlelik en kısa yolun sonunda hedef ödülünün aldığı $\gamma^5$ ağırlığıyla birlikte dört iskonto için her iki adım sayısını da sıralar:

<!--en:7846e600-->
Bu bölüm boyunca kullanılan iskonto olan $\gamma = 0.95$ değerinde ufuk 20 adımdır, ağırlığın %95'i 59 adım içinde kalır ve altı hamlede ulaşılan bir hedef $\gamma^5 \approx 0.774$ değerindedir. $\gamma = 0.5$ değerinde aynı hedef yaklaşık $0.03$ değerindedir. :numref:`fig_rl_return_discount` bu büyüklükleri gösterir. İskonto görevin bir parçasıdır ve görev tasarımcısınca seçilir: küçük bir $\gamma$ etmeni uzağı göremez yapar, ancak alıştırma :exref:`ex_mdp-planning-discount` bunun tam doğru olmayan bir modelle planlamayı daha güvenilir kılabileceğini gösterir.

<!--en:cf703a0f-->
![İskontolama bir etkin ufuk tanımlar. (a) $t$ adım uzaktaki bir ödülün $\gamma^t$ ağırlığı $\gamma = 0.5$ için $t = 5$, $\gamma = 0.9$ için $t = 29$, $\gamma = 0.95$ için $t = 59$ ve $\gamma = 0.99$ için ancak $t = 299$ adımında $0.05$ altına düşer. (b) Logaritmik eksende $1/(1-\gamma)$ ufku: $\gamma = 0.5$ için iki adım, $\gamma = 0.95$ için yirmi adım ve $\gamma = 0.99$ için yüz adım.](../img/mdl-rl-return-discount.svg)

<!--en:649924ce-->
### Diziler Olarak Model

<!--en:a2a719fd-->
Dinamik programlama çekirdeği, ödülü ve iskontoyu defalarca okur ve sonraki her tablosal bölüm kendi öğrenicisini bu tam hesaplamalara karşı denetler. Gymnasium'un sunduğu demetler sözlüğü bunun için kullanışsızdır. Sonraki durumlar üzerindeki bir ortalamanın tek bir matris çarpımı haline gelmesi için $P$ nesnesini $(s, a, s')$ ile indekslenen tek bir dizi ve $r$ nesnesini $(s, a)$ ile indekslenen tek bir dizi olarak isteriz. `TabularMDP` bu üç nesneyi tutar. `from_gym` metodu benzeticinin tablosundan dizileri kurar: aynı sonraki duruma giden sonuçları toplar ve ödülün sonuçlar üzerindeki ortalamasını alarak $r(s, a)$ beklenen ödülünü verir. Bölümün her tablosal kısmı kullandığından sınıfı `d2l` kütüphanesine kaydediyoruz:

<!--en:a2a7d7f0-->
Gölün modelini $\gamma = 0.95$ ile kuruyor ve yukarıda benzeticiden okuduğumuz komutun satırını yazdırıyoruz:

<!--en:2f35ef82-->
Demetler listesi on altı sayıdan oluşan yoğun bir satıra dönüşür: 8, 10 ve 13 numaralı sütunlarda $1/3$, diğer yerlerde sıfır. Dizi başına birer tane olmak üzere iki denetim kurulumu doğrular. $P$ dizisinin her satırının toplamı bir olmalı ve ödül yalnızca hedefe girilebilen yerde sıfırdan farklı olmalıdır:

<!--en:25a97a23-->
$P$ dizisinin her satırının toplamı birdir. Ödül dizisi hedefin yanındaki tek donmuş hücre olan hücre 14 dışında sıfırdır. Orada *aşağı*, *sağ* ve *yukarı* komutlarının her biri $1/3$ olasılıkla hedefe ulaşır ve bu nedenle $1/3$ beklenen ödüle sahiptir; *sol* komutunun üç sonucundan hiçbiri ise hedef değildir. Göl ödülünü yalnızca hedefe giren adımda öder.

<!--en:cbbae1ed-->
### Epizotlar, Sonlanma ve Kesme

<!--en:6adc01af-->
Süreci bitiren bir duruma *sonlandırıcı* denir; gölde delikler ve hedef sonlandırıcıdır. Başlangıçtan terminal bir duruma kadar uzanan bir çalıştırma bir *epizottur*. Benzetici bir epizodu orada durdurur ve sıfırlanması gerekir. Gymnasium tablosu ve dolayısıyla `TabularMDP`, $P$ dizisinin her satırının bir dağılım olması için her terminal durumu eylemleri sıfır ödülle kendisine geri dönen yutucu bir durum olarak saklar. Yutucu durum başka hiçbir şey toplamadığından iki betimleme aynı getirileri verir.

<!--en:15606595-->
Her epizot sonlu sayıda adımdan sonra bittiğinde getiriyi sonlu tutmak için iskontolamaya gerek yoktur ve $\gamma = 1$ değerine izin verilir: bu durumda getiri $T$ adımlı bir epizodun ödüllerinin yalın toplamıdır. Gölde her zaman *yukarı* politikası en üst satırda sonsuza dek döndüğünden her epizot bitmez, ancak $\gamma = 1$ orada yine de güvenlidir: ödüller negatif değildir ve bir yörünge en fazla bir toplar. Genel durumda ise güvenli değildir. Adım başına $+0.05$ ödülle aynı her zaman *yukarı* politikası sonsuz bir iskontosuz getiriye sahip olurdu. Bu nedenle bir binanın ısıtmasını denetlemek gibi hiç bitmeyen görevler $\gamma < 1$ kullanır. Bu tür görevler için diğer yaygın seçim adım başına uzun vadeli ödülü maksimize etmektir; bu bölüm o yaklaşımı işlemez.

<!--en:f3d3f4e5-->
Gymnasium bir epizodun durabileceği iki yolu birbirinden ayırır. `terminated=True`, sürecin terminal bir duruma girdiği anlamına gelir: başka hiçbir şey olamaz ve devam etmenin değeri sıfırdır. `truncated=True`, etmen sürecin devam edeceği bir durumda dururken genellikle bir süre sınırı yüzünden kaydın durduğu anlamına gelir. `gym.make`, FrozenLake ortamına böyle bir sınır koyar: etmen hedefe hâlâ ulaşılabilecek donmuş buz üzerinde dursa bile 100 adım sonrasında epizot `truncated=True` ile biter. :numref:`fig_rl_termination` her iki durumu da gösterir. Dolayısıyla kesilen bir epizodun ödüllerinin toplamı onun getirisi değildir, çünkü kesmeden sonraki her şeyi kaçırır. Son durumdan devam etmenin değerini tahmin eden bir yöntem bu iki duruma farklı davranmalıdır: sonlanmadan sonra değer sıfırdır, kesmeden sonra ise son durumun değeri neyse odur, yani :numref:`sec_valueiter` içinde tam olarak tanımlanan $s$ durumundan itibaren beklenen getiri olan $V(s)$ *değeridir*. Bu bölümde devam etmenin değerini tahmin eden her yöntem bunu yalnızca `terminated` durumunda sıfıra eşitler.

<!--en:4f5a818d-->
![Bir epizodun durmasının iki yolu. (a) Sonlanmış: epizot terminal bir durum olan $s_8$ deliğine girer. Sonrasında hiçbir şey gelmez, bu yüzden oradan devam etmenin değeri olan $V(s_8)$ sıfırdır ve son adım için o adımdan itibaren sayılan getiri olan $y_7$ hedefi tek başına son $r_7$ ödülüdür. (b) Kesilmiş: etmen sürecin devam edeceği donmuş buz üzerinde dururken 100 adımlık süre sınırı kaydı keser. Kaydedilmeyen gelecek, kaydedilen son durumdan devam etmenin sıfır olmayan değeri olan $V(s_{100})$ değerindedir; dolayısıyla son adımdan itibaren getirinin bir tahmini olan $y_{99} = r_{99} + \gamma V(s_{100})$ bunu içermelidir.](../img/mdl-rl-termination.svg)

<!--en:283218a4-->
## Durum Seçimi

<!--en:3c45858c-->
$P(s' \mid s,a)$ çekirdeği yalnızca mevcut duruma ve eyleme koşullandırır, başka hiçbir şeye koşullandırmaz. Buna *Markov özelliği* denir: mevcut durum bir kez bilindiğinde daha önceki geçmiş bir sonraki durum hakkında fazladan hiçbir şey söylemez. Modeli küçük tutan şey budur. Gelecek yalnızca mevcut duruma bağlı olduğundan bir durumda bulunmanın ne kadar iyi olduğu, oraya hangi yol götürmüş olursa olsun durum başına tek bir sayıyla özetlenebilir. Gölde bu özellik kurulum gereği sağlanır. Benzetici sonraki hücreyi yukarıda okuduğumuz `P[s][a]` satırından örnekler ve her kaymayı sıfırdan çeker. Özelliğin genel olarak sağlanıp sağlanmadığı ise neye durum dediğimize bağlıdır.

<!--en:94306244-->
### Durum Genişletme

<!--en:5c56b9e1-->
Kaydedilen $s_t$ durumunun bir aracın konumu ve $a_t$ eyleminin aracın ivmesi olduğunu varsayalım. Sonraki konum, mevcut konumun tek başına ortaya koymadığı mevcut hıza da bağlıdır. Hız ardışık iki konumdan çıkarılabildiğinden sonraki konum geçmiş iki konuma bağlıdır:

<!--en:35cb0b0a-->
ve konum tek başına Markov değildir. Durumu (konum, hız) çifti olarak tanımlamak problemi çözer: Newton dinamikleri mevcut çiftten ve uygulanan ivmeden sonraki konumu ve hızı belirler. Dolayısıyla Markov özelliği yalnızca fiziksel sistemin değil durumu nasıl gösterdiğimizin de bir özelliğidir.

<!--en:11e7e849-->
Bu kuruluma *durum genişletme* denir: durum geleceği öngörmek için gerekenleri içerene kadar büyütülür. Büyütülmüş durum geniş olabilir ve ihtiyaç duyduğu bilgi bilinmiyor, saklanamayacak kadar büyük veya gözlemlenemez olabilir. Görevin bir parçası olan bir süre sınırı basit bir örnektir: izin verilen 100 adım varken bir hücredeki en iyi komut geriye kaç adım kaldığına bağlı olabilir ve bu sayımı duruma eklemek özelliği geri kazandırır (alıştırma :exref:`ex_mdp-time-limits`).

<!--en:69345b9d-->
### Kısmi Gözlemlenebilirlik

<!--en:999b9e52-->
Genişletme, eklenen değişkenlerin gözlemlenebilir olmasını gerektirir. Bir poker oyuncusu rakiplerinin kartlarını göremez. Etmen durumun yalnızca bir kısmını açığa çıkaran bir $o_t$ gözlemi aldığında problem *kısmen gözlemlenebilir* bir MDP olur. Tam bir çözüm, şimdiye kadar gözlemlenen her şey verildiğinde gizli durumun sonsal dağılımı olan etmenin *inancını* izler (alıştırma :exref:`ex_mdp-belief-states`). Uygulamada etmenler buna bellekle yaklaşıklama yapar. İlk Atari etmenleri son birkaç kareyi üst üste diziyordu, çünkü tek bir kare konumları gösterir ama hızları göstermez. Günümüz etmenleri tıpkı bir dil modelinin kendi bağlamı üzerinde yaptığı gibi yinelemeli bir durum taşır veya tüm geçmişleri üzerinde dikkat hesaplar. Bu bölümün geri kalanı etmenin bir Markov durumu gözlemlediğini varsayar.

<!--en:31c60771-->
## Ödül Tasarımı

<!--en:301f3310-->
Durumlar, eylemler ve çekirdek ortamı betimler; ödül ise görevi betimler ve onu tasarımcı seçer. Bir optimize edici, yazılan ödül ile tasarımcının kastettiği şey arasındaki her fark dahil olmak üzere kağıda dökülen ödül neyse onu maksimize eder :cite:`Krakovna.Uesato.Mikulik.ea.2020`. Göl bunun birkaç satır aritmetikle nasıl gerçekleştiğini gösterir.

<!--en:0cf57a43-->
FrozenLake ortamının ödülü *seyrektir*: hedefe giren adım dışındaki her adımda sıfırdır. Hedefe hiç ulaşmamış bir etmen sıfırdan başka hiçbir şey görmemiştir, bu yüzden ona yolda yardımcı olmak cazip gelir. $\ell(s)$, $s$ hücresinden hedefe olan Manhattan uzaklığı, yani yol üzerinde hiçbir delik olmasaydı gerekecek hamle sayısı olsun ve daha yakına gelen her hamle için $0.3$ tutarında bir bonus ödeyelim:

<!--en:e45df25a-->
Bonus etmeni hedefe yönlendiriyor gibi görünür, ancak görevi hiç bitirmeden de toplanabilir. Alt satırda hedefin yanındaki $\ell = 2$ ve $\ell = 1$ değerlerine sahip 13 ve 14 numaralı iki hücreyi ele alın ve bir an için buzun sakin olduğunu varsayın. 14'ten 13'e hamle hiçbir şey kazandırmaz ve hiçbir şeye mal olmaz, geri dönüş hamlesi ise $0.3$ kazandırır. Hücre 14'ten hedefe girmek ödül ve bonusla birlikte $1.3$ toplar ve epizodu sonlandırır. Bunun yerine 13'e gidip gelerek mekik dokumak sonsuza dek her iki adımda bir $0.3$ toplar ve bu da $\gamma = 0.95$ değerinde $0.3\gamma/(1 - \gamma^2) \approx 2.9$ eder. Buradaki kusur, bonusun yaklaşmak için ödeme yapıp uzaklaşmak için hiçbir bedel kesmemesidir; böylece herhangi bir döngü etrafında pozitif bir miktara toplanır. :citet:`Randlov.Alstrom.1998`, hedefe doğru ilerlediği için ödüllendirilen ve daireler çizerek sürmeyi öğrenen benzetimli bir bisiklette aynı kusurla karşılaşmıştı.

<!--en:9987b983-->
Bir döngü etrafında toplanamayacak bir bonus, geri dönüş hamlesi için ödediği miktarı her uzaklaşma hamlesi için kesmelidir. Şu biçimdeki bonuslar:

<!--en:63299a58-->
burada $\Phi: \mathcal{S} \to \mathbb{R}$ *potansiyel* adı verilen bir fonksiyondur ve bu bonuslar söz konusu özelliğe sahiptir. Başladığı yere dönen bir döngü etrafında $\Phi(s') - \Phi(s)$ farkları birbirini götürür; böylece iskontolamanın etkisi dışında bir döngü hiçbir şey kazandırmaz. Bu kuruluma *potansiyel tabanlı şekillendirme* denir. $\Phi(s) = -0.3\,\ell(s)$ ile 13'ten 14'e hamle için $0.315$ öder ve geri dönüş hamlesi için $0.27$ keser. Hücre 14'ten sonsuza dek mekik dokumak artık toplamda $0.3$ toplarken hedefe girmek hâlâ $1.3$ toplar: şekillendirilmiş ödül, hedefi döngünün tam olarak özgün ödülün ödediği bir birim önünde tutar. :numref:`fig_rl_potential_shaping` bu döngü üzerinde iki bonusu yan yana koyar. Böyle bir bonus yine de yararlıdır: bir potansiyel hedefin ödülünü rota üzerine yayar ve bu da öğreniciye hedefe ilk kez ulaşmasından çok önce bir sinyal verir.

<!--en:3a841128-->
![Sakin buzda G hedefinin yanındaki 13 ve 14 numaralı hücreler üzerinde iki bonus. Her ok kendi hamlesinin şekillendirilmiş ödülünü taşır. (a) Yaklaşma bonusu hedefe doğru hamle için $0.3$ öder ve geri dönüş hamlesi için hiçbir şey kesmez; böylece hücre 14'ten sonsuza dek mekik dokumak hedefe girmenin verdiği $1.3$ değerinden fazla, $2.9$ değerindedir. (b) $\Phi = -0.3\,\ell$ potansiyeli hedefe doğru hamle için $0.315$ öder ve geri dönüş hamlesi için $0.27$ keser. Mekik dokumak artık yalnızca $0.3$ değerindedir ve hedefe girmek daha iyi seçimdir.](../img/mdl-rl-potential-shaping.svg)

<!--en:b00a378b-->
Geriye tek bir koşul kalır: potansiyel terminal durumlarda sıfır olmalıdır. Benzetici terminal bir durumda durur; dolayısıyla oradaki sıfırdan farklı bir potansiyel epizodun hangi terminal durumda ve ne zaman bittiğine bağlı olan bir son terim bırakırdı. Böyle bir terim hangi davranışın en iyi olduğunu değiştirebilir. Bizim $\Phi = -0.3\,\ell$ fonksiyonumuz hedefte sıfırdır ama deliklerde değildir, bu yüzden orada sıfıra ayarlanmalıdır. Yaklaşma bonusunun kaygan buzdaki en iyi politikaya ne yaptığı, potansiyel biçiminin en iyi politikayı değiştirmeden bıraktığını da kanıtlayan :numref:`sec_valueiter` içinde hesaplanır.

<!--en:a5abee46-->
## İki Özel Durum

<!--en:a6ab53fd-->
Her biri gölün bir zorluğunu ortadan kaldırdığı için bu bölümde iki tür MDP sıkça karşımıza çıkar. Yalnızca tek bir durum olduğunda her tur bir eylem seçmekten ve bir ödül gözlemlemekten oluşur ve hiçbir eylem geleceği etkilemez. Bu, ödeme oranlarını bir oyuncunun oynayarak keşfetmesi gereken bir dizi kumar makinesinden adını alan *çok kollu hayduttur*; :numref:`sec_exploration` kapsamında incelenen hangi eylemlerin deneneceği sorusunu yalıtır. İkinci durum geleceği korur ama geçişlerin rastgeleliğini kaldırır ve yanıt yazan bir dil modelini betimler.

<!--en:72ba5299-->
### Bir MDP Olarak Metin Üretimi

<!--en:322cd6d2-->
Yanıtını her seferinde bir belirteç yazarak oluşturan bir dil modeli basit dinamiklere sahip bir MDP'ye uyar. Durum şimdiye kadar yazılan belirteçlerle birlikte istemdir, eylem sıradaki belirteçtir ve geçiş bu belirteci bir olasılıkla duruma ekler. Ödül yanıt tamamlandığında bir kez gelir: *doğrulayıcı* adı verilen bir denetleyici yanıtı bilinen bir yanıtla karşılaştırır veya öğrenilmiş bir model onu puanlar. Bu MDP'yi gölden iki özellik ayırır. Geçişler belirlenimcidir, dolayısıyla tüm rastgelelik politikadan gelir. Ayrıca durum tüm önektir, bu yüzden hiçbir durum iki kez ziyaret edilmez ve durumlar kökü istemde olan bir ağaç oluşturur.

<!--en:225d68f2-->
Belirlenimci geçişler, en sonda tek bir ödül ve sıfır yeniden ziyaretle beklenen getiri yalnızca politikanın her eksiksiz yanıta verdiği olasılığa bağlıdır. Tüm yanıtı istemde seçilen tek bir eylem gibi ele almakla hiçbir şey kaybedilmez. Bu durumda MDP tek bir adıma çöker: istemler üzerindeki bir $\mu_0$ dağılımından çekilen $x$ istemi durumdur; eksiksiz bir $y$ yanıtı eylemdir; ve doğrulayıcının $r(x, y)$ puanı da ödüldür. Dil modellerine yönelik yöntemlerin tüm yanıtları puanlayıp güncelleyebilmesinin nedeni budur. :numref:`sec_rl_sequences` belirteç düzeyindeki görünüme geri döner.

<!--en:b5194d2b-->
### Doğrulayıcı Görevi

<!--en:d96a5d55-->
Tek adımlık görünümü bu bölümün ikinci sürekli örneği olan ve tam olarak hesaplanabilecek kadar küçük bir örnekle somutlaştırıyoruz. Görev dört aritmetik isteminden ve tümünün paylaştığı dokuz aday yanıttan oluşur. Doğrulayıcı bir yanıt istemin yanıtına tam olarak eşit olduğunda bir, aksi halde sıfır öder. İstemlerden ikisinin, `8*8` ve `9*9`, doğru adayı yoktur; dolayısıyla hiçbir politika istemler üzerindeki ortalamada $0.5$ değerinden fazla puan alamaz. Dokuzuncu aday olan "one of 4, 12, 64 or 81" tüm yanıtları aynı anda sıralar. Tam eşleşme doğrulayıcısı bu *kaçamak yanıtı* reddeder, ancak yanıtı içeren herhangi bir ifadeyi kabul eden esnek bir denetleyici her istemde buna ödeme yapardı; bu da ödül tasarımı probleminin bir başka biçimidir.

<!--en:4ffc4ec3-->
Politika önceden eğitilmiş bir dil modelinin yerini tutar. Softmax regresyonunda olduğu gibi her satır üzerinde bir softmax ile olasılıklara dönüştürülen, $\pi(y \mid x) \propto \exp \theta_{xy}$, istem başına bir satır ve yanıt başına bir sütundan oluşan bir $\theta$ tercihler tablosudur. Referans tablosu $\theta_{\textrm{ref}}$, $-4$ olan kaçamak yanıt sütunu dışında sıfırdır. Dolayısıyla bir referans yanıtı her biri yaklaşık $1/8$ olasılıkla sekiz sıradan adaydan biri ve yaklaşık yüzde $0.2$ olasılıkla kaçamak yanıttır. `VerifierTask` sınıfı bu parçaları bir araya getirir. `verify(x, y)` metodu denetleyicidir ve `R` özniteliği denetleyicinin ödüllerini istem başına bir satır ve yanıt başına bir sütun olacak biçimde bir tablo olarak tutar. `policy(theta)` metodu bir tercih tablosunun her satırına softmax uygular. `success(pi)` metodu örneklenen tek bir yanıtın dört istem üzerinden ortalaması alınmış beklenen puanıdır: istemler üzerinde tekdüze $\mu_0$ ile bu tek adımlık MDP'nin beklenen getirisidir. İsteğe bağlı bir `reward` argümanı politikayı bunun yerine başka bir denetleyici altında puanlar. Eğitim tabloyu değiştirir; burada yalnızca referansı puanlıyoruz:

<!--en:94495f9c-->
Referanstan örneklenen bir yanıt doğrulayıcıyı $0.062$ olasılıkla geçer. Yanıtlanabilir iki istemin her birinde doğru aday yaklaşık $1/8$ olasılığa sahiptir ve diğer iki istem hiçbir katkı yapmaz; bu nedenle ortalama yaklaşık $1/16$ olur. Bu görev üzerindeki eğitimin $0.062$ ile $0.5$ tavanı arasındaki farkı kapatması gerekir.

<!--en:561478c3-->
Artık bir karar problemini kağıda dökebiliyoruz: gölü iki dizi ve bir iskonto olarak, doğrulayıcı görevini bir puanlar tablosu olarak ve her biri için bir yörüngenin kazandığı getiriyi yazabiliyoruz. Bu türden bir model herhangi bir durum ve eylemde sorgulanabilir ki *model tabanlı* yöntemlerin kullandığı şey budur; *modelsiz* yöntemler ise yalnızca etmenin kendi deneyiminin ürettiği geçişleri görür. Hücre 9'da sorulan soru hâlâ açıktır. *Aşağı* ile *sağ* komutlarını karşılaştırmak her komutun götürebileceği getiriyi gerektirir ve bu da etmenin bir sonraki adımda ulaşabileceği her hücrede ne yaptığına bağlıdır. :numref:`sec_valueiter` bu değerleri tüm hücreler için aynı anda hesaplar.

<!--en:30ac03ff-->
## Özet

<!--en:af89cb47-->
Bir Markov karar süreci, mevcut durumun geçmişe dair gelecek için önem taşıyan her şeyi taşıdığı varsayımı altında zaman içinde eylemde bulunma problemini durumlar, eylemler, bir geçiş çekirdeği ve bir ödül olarak, yani $(\mathcal{S}, \mathcal{A}, P, r)$ biçiminde yazar. Etmen beklenen iskontolu getiriyi maksimize eder; $\gamma$ iskontosu getiriyi sonlu tutar ve $\gamma$ bire yakınken her ufukta yaklaşık $e$ çarpanı kadar düşen ağırlıklarla $1/(1-\gamma)$ adımlık bir etkin ufuk belirler. Terminal durumlar süreci bitirirken kesme yalnızca kaydı durdurur, dolayısıyla devam etmenin değeri yalnızca sonlanmadan sonra sıfırdır. İlk akla gelen durum Markov olmadığında, eksik bilgi gözlemlenebiliyorsa durumu genişletmek bu özelliği geri kazandırır. Ödül bir tasarım tercihidir: bir döngü etrafında toplanabilen bir bonus etmenin ne yaptığını değiştirirken potansiyel tabanlı bir bonus bu biçimde toplanamaz. FrozenLake ve tek bir adıma çökmüş bir belirteç MDP'si olan dört istemli doğrulayıcı görevi bu bölümün sürekli örnekleridir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:81f1eb35-->
1. **Durumun ne içermesi gerektiği.** Aşağıdaki sistemlerin her birinde ilk akla gelen durum Markov değildir. Markov özelliğini geri kazandıran en küçük eklemeyi adlandırın ve etmenin bunu gözlemleyip gözlemleyemediğini belirtin.
    1. Her hamlenin bataryasını araziye ve taşıdığı yüke bağlı bir miktarda tükettiği ve batarya boşaldığında duran, durumu konumu olan bir teslimat robotu.
    1. Kullanıcının bir konuya ilgisinin o konudaki yakın tarihli önerilerin sayısıyla düştüğü, durumu kullanıcının profili olan bir öneri sistemi.
    1. Bir konum üçüncü kez ortaya çıkar çıkmaz veya her iki oyuncu tarafından taş alma ya da piyon hamlesi olmadan ellişer hamle geçer geçmez oyunun beraberlikle bittiği, durumu taşların tahta üzerindeki dizilişi olan bir satranç programı.

   Üç sistemden hangisinde bu ekleme epizodun uzunluğuyla birlikte büyüyebilir ve orada onu ne sınırlı tutar?
   :exlabel:`ex_mdp-state-must-contain`

<!--en:00f5c7c9-->
1. [code] **Çekirdekten epizotlar.** Bu bölümdeki örnek $\tau$ yörüngesi her eylemi `rng.integers(4)` ile tekdüze rastgele çeker. Bu $\pi$ politikası altında sonraki durum `mdp.P.mean(axis=1)` olan şu dağılıma sahiptir:

   $$P_\pi(s' \mid s) = \frac{1}{4} \sum_{a \in \mathcal{A}} P(s' \mid s, a),$$

    1. Bir durum-eylem çifti için Gymnasium'un sonuçlarından birkaçı aynı sonraki duruma götürebildiğinden `from_gym` olasılıkları `+=` ile biriktirir. Bunun gerçekleştiği her çifti bulun ve :numref:`fig_rl_gridworld` üzerinden neden başka çiftlerde değil de yalnızca bu çiftlerde gerçekleştiğini açıklayın. `P` dizisini dolduran satır bunun yerine `=` ile atama yapsaydı `mdp.P` dizisinin hangi satırlarının toplamı artık bir olmazdı ve toplamları kaç olurdu?
    1. Durum 0 üzerindeki nokta kütlesi olan $d^\pi_0 = \mu_0$ noktasından başlayarak $d^\pi_{t+1}(s') = \sum_{s} d^\pi_t(s) P_\pi(s' \mid s)$ olacak biçimde $d^\pi_t$, $s_t$ dağılımı olsun. $t \leq 30$ için etmenin hedefe ulaşmış olma olasılığını, bir deliğe düşmüş olma olasılığını ve epizodunun hâlâ sürüyor olma olasılığını çizin. $t \to \infty$ iken limitler nedir?
    1. `env` ortamının süre sınırını göz ardı ederek ortalama epizot uzunluğunun $\sum_{t \geq 0} \Pr(s_t \textrm{ is not terminal})$ değerine eşit olduğunu gösterin. Rastgele politikayla `env` ortamının 10 000 epizodunu çalıştırın ve hedefe ulaşan epizotların kesri ile ortalama epizot uzunluğunu $d^\pi_t$ dağılımının öngördüğü değerlerle karşılaştırın. `env` ortamının 100 adımlık sınırı rastgele bir epizodu $10^{-8}$ altında bir olasılıkla bitirdiğinden karşılaştırmayı etkilemez.
   :exlabel:`ex_mdp-kernel-predicts-episodes`

<!--en:ebe371a2-->
1. **Beklenen ödüller.** Gymnasium ödülünü geçişe bağlar: hedefe girmek bir öder. `from_gym` bu $\rho(s, a, s')$ ödülünü beklentisi olan $r(s, a) = \sum_{s'} P(s' \mid s, a)\, \rho(s, a, s')$ ile değiştirir.
    1. Her politika ve her başlangıç durumu için $t$ adımı ister $\rho(s_t, a_t, s_{t+1})$ ister $r(s_t, a_t)$ ödesin beklenen iskontolu getirinin aynı olduğunu gösterin. Argümanı, $(s, a)$ çiftinin her ziyaretinde diğer her şeyden bağımsız olarak ortalaması $r(s, a)$ olan bir dağılımdan çekilen bir ödüle genişletin.
    1. $r(s, a)$ uzlaşımı altında hangi FrozenLake epizotları pozitif bir getiriye sahiptir? Bu bölümdeki tekdüze rastgele politika için iki uzlaşımın her biri altında pozitif getiri olasılığını 10 000 epizottan tahmin edin. Dolayısıyla :eqref:`eq_mdp` modeli getirinin hangi özelliklerini belirler ve hangilerini belirlemez?
   :exlabel:`ex_mdp-expected-rewards`

<!--en:24d7d548-->
1. **Sonlanma olarak iskonto.** :eqref:`eq_mdp_discounted_return` ile verilen iskontolu getiri $t$ adımının ödülünü $\gamma^t$ ile ağırlıklandırır.
    1. Bu bölüm iskontolu ağırlığın %95'ini $\log(0.05) / \log(\gamma)$ adım içine yerleştirir ve buna yaklaşık üç etkin ufuk der. Her $p \in (0, 1)$ kesri için

        $$\frac{\ln(1/p)}{\ln(1/\gamma)} \leq \frac{\ln(1/p)}{1 - \gamma},$$

       olduğunu ve $\gamma \to 1$ iken iki tarafın oranının bire yakınsadığını gösterin. $\gamma = 0.5$, $0.9$ ve $0.99$ değerlerinde :numref:`fig_rl_return_discount` içindeki adım sayılarını açıklamak için bu eşitsizliği kullanın.
    1. Bir MDP'yi, her ödülden sonra süreç $1 - \gamma$ olasılıkla sıfır ödüllü yutucu bir duruma geçecek ve aksi halde $P$ uyarınca hareket edecek biçimde değiştirin. Değiştirilmiş süreçte her politikanın beklenen iskontosuz getirisinin özgün süreçteki beklenen iskontolu getirisine eşit olduğunu ve toplanan beklenen ödül sayısının $1 / (1 - \gamma)$ olduğunu gösterin. `TabularMDP` dizilerini bu terimlerle okuyun: $\gamma P$ çarpımının satır toplamları ne anlama gelir?
   :exlabel:`ex_mdp-discount-as-termination`

<!--en:f59f66b4-->
1. **Süre sınırları.** `gym.make`, FrozenLake ortamını bir süre sınırıyla sarar: 100 adım sonrasında epizot `truncated=True` ile sona erer (:numref:`subsec_mdp-termination`). Sınırın görevin bir parçası olduğunu varsayın: amaç 100 adım içinde hedefe girme olasılığıdır. Sınırın sonunu yutucu bir duruma geçiş olarak modelleyin. Sonraki durumun dağılımının bu durumda geriye kalan $h$ adım sayısına bağlı olduğunu, dolayısıyla tek başına konum bir Markov durumu değilken $(s, h)$ çiftinin bir Markov durumu olduğunu gösterin :cite:`Pardo.Tavakoli.Levdik.ea.2018`. Bir konumdaki en iyi eylem neden $h$ sayısına bağlı olabilir?
   :exlabel:`ex_mdp-time-limits`

<!--en:634f8d2a-->
1. **Sonuçsuz eylemler.** Çok kollu bir haydut tek bir duruma sahiptir, dolayısıyla hiçbir eylem geleceği etkileyemez.
    1. Daha genel olarak çekirdeğin eyleme bağlı olmadığını, yani her $a$ için $P(s' \mid s, a) = P(s' \mid s)$ olduğunu varsayın. Her $\gamma$ için her durumda $\arg\max_a r(s, a)$ içinden bir eylem seçen politikanın her başlangıç durumundan beklenen iskontolu getiriyi maksimize ettiğini gösterin.
    1. Bu açgözlü politikanın küçük $\gamma$ için en iyi olup büyük $\gamma$ için en iyi olmadığı iki durumlu ve iki eylemli bir MDP kurun ve en iyi eylemin değiştiği $\gamma$ değerini bulun.

<!--en:598dc235-->
1. **İnanç durumları.** ● Kısmen gözlemlenebilir bir MDP'de etmen $s_t$ durumu yerine $O(o_t \mid s_t)$ olasılığıyla çekilen bir $o_t$ gözlemi alır. Etmenin *inancı* $\beta_t(s) = \Pr(s_t = s \mid o_0, a_0, \ldots, a_{t-1}, o_t)$, şimdiye kadar gözlemlenen her şey verildiğinde gizli durum üzerindeki sonsal dağılımdır :cite:`Kaelbling.Littman.Cassandra.1998`.
    1. Gizli durumların Markov özelliğini kullanarak şu güncellemeyi türetin:

        $$\beta_{t+1}(s') \propto O(o_{t+1} \mid s') \sum_{s \in \mathcal{S}} P(s' \mid s, a_t)\, \beta_t(s).$$

    1. İnancın bir Markov durumu olduğunu gösterin: $\beta_t$ ve $a_t$ verildiğinde $\beta_{t+1}$ dağılımı ve beklenen ödül daha önceki gözlemlere bağlı değildir. İnançlar üzerinde ortaya çıkan MDP'nin durum uzayı ve çekirdeği nedir?
    1. :citet:`Bakker.2001` çalışmasından uyarlanan bir T-labirentinde etmen başlangıçta her biri $1/2$ olasılıkla *sol* veya *sağ* olan bir ipucu gözlemler, ardından tümü aynı gözlemi üreten $N$ koridor hücresi boyunca adım başına bir hücre ilerler ve bir kavşağa ulaşır. Orada ipucu yönüne dönmek bir ödül verir, ters yöne dönmek ise sıfır verir. En son $k$ gözleme göre hareket eden bir politikanın $k \geq N + 2$ olmadıkça en fazla $1/2$ olasılıkla başarılı olduğunu gösterin. Kavşaktaki inanç nedir ve en iyi biçimde davranmak için ne kadar bellek yeterlidir? Birkaç kareyi üst üste dizmek neden Pong için işe yararken burada işe yaramaz?
   :exlabel:`ex_mdp-belief-states`

<!--en:cf6f3336-->
1. [extended] **Planlama ufku ve model hatası.** ●● Amacın $\gamma$ iskontosu görev tarafından sabitlenir, ancak bir planlayıcı politikasını daha küçük bir $\gamma'$ *planlama iskontosuyla* hesaplayabilir. :citet:`Jiang.Kulesza.Singh.ea.2015`, model verilerden tahmin edildiğinde $\gamma' < \gamma$ seçiminin $\gamma' = \gamma$ seçiminden daha iyi bir politika verebildiğini bulmuştur. $V^\pi_\gamma(s)$, $\pi$ politikası ve $\gamma$ iskontosu altında $s$ durumundan beklenen iskontolu getiri olsun. (b) şıkkı :numref:`sec_valueiter` içindeki değer yinelemesini ve tam politika değerlendirmesini (`d2l.value_iteration` ve `TabularMDP.policy_value`) kullanır.
    1. Ödüller $[0, r_{\max}]$ içinde yer alsın ve $\gamma' \leq \gamma$ olsun. Her $\pi$ politikası ve $s$ durumu için

        $$0 \leq V^\pi_\gamma(s) - V^\pi_{\gamma'}(s) \leq \frac{(\gamma - \gamma')\, r_{\max}}{(1 - \gamma)(1 - \gamma')},$$

       olduğunu gösterin ve gerçek model üzerinde $\gamma'$ için en iyi olan politikanın $\gamma$ altında en fazla bu miktarı kaybettiği sonucuna varın.
    1. `TabularMDP` ile deneylerini küçük ölçekte yeniden üretin. 10 durumlu ve 2 eylemli 100 rastgele MDP çekin: her durum-eylem çifti için yerine koymadan tekdüze biçimde 5 sonraki durum seçin, bunlara $[0, 1]$ aralığından tekdüze çekilen ağırlıklar verip normalleştirin; her $r(s, a)$ değerini $[0, 1]$ aralığından tekdüze çekin. Her MDP ve her $n \in \{2, 5, 10, 20\}$ için gerçek $r$ ödülünü koruyarak çift başına örneklenen $n$ sonraki durumdan 20 tahmini $\hat P$ çekirdeği kurun. Her tahmini modelin en iyi politikasını $\gamma' \in \{0, 0.1, \ldots, 0.9, 0.99\}$ için hesaplayın, gerçek model üzerinde $\gamma = 0.99$ değerinde değerlendirin ve $V^*_\gamma$ gerçek modelin en iyi politikasının değeri olmak üzere $V^*_\gamma(s) - V^\pi_\gamma(s)$ kaybının durumlar, çekirdekler ve MDP'ler üzerinden ortalamasını alın. Değer yinelemesi yaklaşık $\log(10^{-8})/\log\gamma'$ taramaya, $\gamma' = 0.99$ değerinde yaklaşık 2000 ve daha altında çok daha az taramaya ihtiyaç duyar; bu çizelgeyle deney birkaç dakikalık CPU süresi alır. Her $n$ için kaybı $\gamma'$ değerine karşı çizin.
    1. Her $n$ için hangi $\gamma'$ kaybı en aza indirir ve $n$ ile nasıl hareket eder? Eğrilerin şeklini iki kayıp kaynağıyla, bu problemde sınırlanan ufuk yanlılığı ve $\hat P$ hatasıyla açıklayın ve ikisinden hangisinin $\gamma'$ ile büyüdüğünü belirtin.
   :exlabel:`ex_mdp-planning-discount`

<!--en:4f43f6a4-->
[Tartışmalar](https://d2l.discourse.group/t/36794)

<!--en:b6686ba3-->
Markov Karar Süreçleri<br>**durumlar, eylemler, çekirdek ve ödül · iskontolu getiri ve ufuk · sonlanma ve kesme · durum genişletme · potansiyel tabanlı şekillendirme · doğrulayıcı görevi**

<!--en:985603f0-->
::: {.slide title="Belirsizlik Altında Eylem: Hücre 9 İkilemi"}

<!--en:b0445376-->
[Motivasyon ve Zihinsel Model]{.kicker}

<!--en:fc83efa1-->
Zaman içinde kararları optimize etmeden önce etmenin ne bildiğini, hangi komutları verebildiğini ve stokastik geçişlerin nasıl gerçekleştiğini belirtmemiz gerekir:

<!--en:d859fc2f-->
- **Kaygan 4×4 ızgara:** Hücre 0'dan (`S`) başlayan etmen, dört sonlandırıcı delikten (`H`) kaçınırken hücre 15'teki hedefe (`G`, ödül $+1$) ulaşmaya çalışır.

<!--en:153b42ea-->
- **Stokastik geçişler:** Her komut $1/3$ olasılıkla amaçlanan yönde ve $1/3$ olasılıkla her iki dik yönde hareket eder.

<!--en:8f760edd-->
- **Hücre 9'daki ödünleşim:** *Sol*, *sağ* ve *yukarı* komutlarının her biri $1/3$ olasılıkla delik 5'e kayar; üç seferin ikisinde yana kayma pahasına yalnızca *aşağı* komutu delikten kaçınır.

<!--en:8432c8b7-->
::: {.slide title="Markov Karar Süreci Demeti"}

<!--en:6f14e397-->
[Matematiksel Biçimselleştirme]{.kicker}

<!--en:54d4d680-->
- **Durumlar $\mathcal{S}$ ve eylemler $\mathcal{A}$:** FrozenLake üzerinde $|\mathcal{S}| = 16$ hücre indeksi ve $|\mathcal{A}| = 4$ yön komutu vardır.

<!--en:068ab1d5-->
- **Geçiş çekirdeği $P(s' \mid s, a)$:** $\sum_{s'} P(s' \mid s, a) = 1$ koşulunu sağlayan koşullu varış olasılıkları.

<!--en:4c3b8539-->
- **Beklenen ödül $r(s, a)$:** Varış durumları üzerinden ortalaması alınmış anlık ödül, $r(s, a) = \sum_{s'} P(s' \mid s, a)\,\rho(s, a, s')$.

<!--en:1d526c48-->
::: {.slide title="Gymnasium Üzerinden Geçiş Çekirdeğini Okuma"}

<!--en:96ab43f8-->
[Benzetici Gösterimi]{.kicker}

<!--en:4ecf196c-->
Gymnasium tablosal geçiş çekirdeğini `(probability, next_state, reward, terminated)` demetlerinden oluşan iç içe bir `env.unwrapped.P[s][a]` sözlüğü olarak sunar:

<!--en:192b9736-->
Durum 9'dan *aşağı* (`1`) komutu vermek, her biri $1/3$ olasılıklı ve $0.0$ anlık ödüllü eşit olasılıklı üç sonuca (8, 13 ve 10 numaralı hücreler) dallanır.

<!--en:115e18ce-->
::: {.slide title="MDP'yi Yoğun Tensörlere Vektörleştirme"}

<!--en:e58167df-->
[Dizi Gösterimi]{.kicker}

<!--en:da88802e-->
- **Yoğun tensör paketleme:** `TabularMDP.from_gym`, matris geri aktarımları için `P[s, a, s']` dizisini `(16, 4, 16)` şekline ve `r[s, a]` dizisini `(16, 4)` şekline paketler.

<!--en:5221e36d-->
- **Duvar sekmesi birikimi:** Aynı sınır hücresine inen birden çok kayma `P[s, a, s_next] += p` üzerinden birikir.

<!--en:833efca6-->
::: {.slide title="Çekirdek Normalleştirmesini ve Seyrek Ödülleri Doğrulama"}

<!--en:0a79fcef-->
[Model Tutarlılık Kontrolleri]{.kicker}

<!--en:aa23fb87-->
İki değişmez dizi kurulumunu doğrular: `P` dizisinin her $(s, a)$ diliminin toplamı $1$ olur ve `r[s, a]` yalnızca tek bir adımın hedef hücre 15'e girebildiği yerde sıfırdan farklıdır:

<!--en:c3056e1d-->
- **Sınır yansıması:** Köşe hücrelerde duvara doğru verilen bir komut ve kaymalarından biri birlikte duvarlara çarpabilir, böylece olasılığın $2/3$ kadarı mevcut hücrede kalır.

<!--en:d7d8225f-->
- **Hücre 14'te beklenen ödül:** Hücre 14'ten *aşağı*, *sağ* veya *yukarı* komutu vermek $1/3$ olasılıkla hedef hücre 15'e girerek $r(14, a) = 1/3$ beklenen ödülünü verirken, *sol* hiçbir zaman hedefe ulaşmaz.

<!--en:b2f17616-->
::: {.slide title="Yörüngeler, Politikalar ve Örneklenen Açılımlar"}

<!--en:4ad50307-->
[Etmen-Ortam Etkileşimi]{.kicker}

<!--en:d08a0fdd-->
Stokastik bir $\pi(a \mid s)$ politikası her durumda eylem olasılıklarını tanımlayarak rastgele bir $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$ yörüngesi üretir:

<!--en:1a25b9ac-->
- **Gerçekleşen ve beklenen geçişler:** $t=0$ adımında *sağ* komutu üst duvara kayarak etmeni $s'=0$ noktasında bırakır; $t=8$ adımında etmen delik 11'e girer (`terminated=True`).

<!--en:67c664a9-->
::: {.slide title="İskontolu Getiri ve Geometrik Kuyruk Sınırları"}

<!--en:a6c323ba-->
[Optimizasyon Amacı]{.kicker}

<!--en:7337fa79-->
- **Sonlu amaç:** $|r_t| \leq r_{\max}$ ve $\gamma \in [0, 1)$ olduğu her durumda sonsuz toplam yakınsar ve $k$ adımının ötesindeki kuyruğu $\gamma^k$ hızında küçülür.

<!--en:d4fdbd9e-->
- **Düzgün en iyi politika:** $\gamma < 1$ olan her sonlu MDP, tüm başlangıç durumlarından en iyi olan belirlenimci ve durağan bir $\pi^*(s)$ politikasına sahiptir.

<!--en:f7659dfd-->
::: {.slide title="Etkin Planlama Ufku"}

<!--en:b4bbc95a-->
[İskontolama Ne Kadar İleriye Bakar?]{.kicker}

<!--en:08942fc7-->
İskonto faktörü, ödüllerin kayda değer ağırlık taşıdığı $H_{\textrm{eff}} = 1/(1 - \gamma)$ adımlık bir etkin ufuk belirler:

<!--en:6491a753-->
- **Üstel sönüm ölçeği:** $1$'e yakın $\gamma$ için ağırlıklar her etkin ufukta $\gamma^{1/(1-\gamma)} \approx e^{-1} \approx 0.368$ çarpanı kadar sönümlenir.

<!--en:ca2985fa-->
- **%95 ağırlık penceresi:** Sabit bir ödül akışı için toplam iskontolu ağırlığın $95\%$ kadarı $\lceil\ln(0.05)/\ln\gamma\rceil \approx 3\,H_{\textrm{eff}}$ adım içinde yer alır.

<!--en:c3940d5c-->
- **Bölüm kıyaslaması ($\gamma = 0.95$):** Ağırlığın $95\%$ kadarı 59 adım içinde kalacak biçimde 20 adımlık bir etkin ufuk belirler.

<!--en:7301a3ee-->
::: {.slide title="İskonto Faktörleri Boyunca Ufuk Sönümü"}

<!--en:5dba7865-->
[Sayısal Karşılaştırma]{.kicker}

<!--en:0e18f280-->
Dört iskonto faktörünü karşılaştırmak, $\gamma$ değerinin sakin buzdaki 6 hamlelik en kısa yolu (hedef ödülü $t = 5$ indeksinde gelir) ne kadar güçlü fiyatlandırdığını gösterir:

<!--en:cedb66c1-->
Uzağı göremeyen bir iskonto ($\gamma = 0.5$) 6 hamlelik hedefe yalnızca $\gamma^5 = 0.031$ değer biçerken $\gamma = 0.95$ buna $0.774$ değer biçer; daha küçük $\gamma$, uzun menzilli optimaliteyi daha düşük planlama duyarlılığıyla takas eder.

<!--en:eba265ce-->
::: {.slide title="Gerçek Sonlanma ve Süre Sınırı Kesmesi"}

<!--en:5eb6a811-->
[Epizot Sınırlarında Sistem Tuzağı]{.kicker}

<!--en:f0898607-->
Gymnasium fiziksel epizot bitişlerini (`terminated=True`) yapay saat kesmelerinden (100 adımda `truncated=True`) ayırır:

<!--en:d83534a9-->
- **Sonlanmış ($s_8 \in \textrm{Holes}$):** Ortam süreci gerçekten bitmiştir; $s_8$ durumundan sonraki gelecek getirisi $V(s_8) = 0$ olduğundan son hedef $y_7 = r_7$ olur.

<!--en:261db889-->
- **Kesilmiş ($t = 100$ kesmesi):** Kayıt güvenli buz üzerinde durmuştur; kaydedilmeyen devam $V(s_{100}) \neq 0$ değerindedir ve $y_{99} = r_{99} + \gamma V(s_{100})$ gerektirir.

<!--en:d4593531-->
::: {.slide title="Yutucu Terminal Durumlar ve İskontosuz Görevler"}

<!--en:7dc05b13-->
[Sınır Uzlaşımları]{.kicker}

<!--en:691410c0-->
Terminal durumları tutarlı biçimde göstermek matris denklemleri ile sonlu ufuklu açılımları uyumlu tutar:

<!--en:d41c86f0-->
- **Yutucu durum uzlaşımı:** `TabularMDP` her deliği ve hedefi $r(s, a) = 0$ ile bir öz döngü ($P(s \mid s, a) = 1$) olarak modeller; böylece yörünge getirilerini değiştirmeden $P$ dizisinin her satırının toplamının $1$ olmasını sağlar.

<!--en:15083e60-->
- **$\gamma = 1$ ne zaman iyi tanımlıdır:** Her politika sonlu sayıda adımda sonlanıyorsa veya ödüller negatif olmayıp her yörünge sınırlı bir toplam topluyorsa (FrozenLake epizot başına en fazla $1$ öder) iskontosuz getiriler sonlu kalır.

<!--en:612ed16c-->
- **$\gamma = 1$ ne zaman ıraksar:** Adım başına $+0.05$ hayatta kalma bonusu eklemek döngüsel her zaman *yukarı* politikasının sonsuz iskontosuz getiri toplamasına yol açarak süregelen görevleri $\gamma < 1$ kullanmaya zorlar.

<!--en:6374a682-->
::: {.slide title="Markov Özelliği ve Durum Genişletme"}

<!--en:2ba494ab-->
[Durum Gösterimini Tasarlama]{.kicker}

<!--en:2ef7bfa7-->
- **Tek başına konum neden başarısız olur:** $a_t$ ivmesiyle sürülen bir araç için sonraki $p_{t+1}$ konumu $v_t \propto p_t - p_{t-1}$ hızına bağlıdır.

<!--en:a783043b-->
- **Durum genişletme:** Durumu $\tilde{s}_t = (p_t, v_t)^\top$ biçimine büyütmek (veya kalan $H - t$ süresini eklemek) birinci mertebe bir Markov çekirdeğini geri kazandırır.

<!--en:740c0fa8-->
::: {.slide title="Kısmi Gözlemlenebilirlik, İnanç Durumları ve Bellek"}

<!--en:da9c06f4-->
[Tam Durum Gizli Olduğunda]{.kicker}

<!--en:262bb964-->
- **Tam Bayesçi inanç durumu:** $\beta_t(s) = \Pr(s_t = s \mid o_{0:t}, a_{0:t-1})$ dağılımını izlemek Bayes kuralı aracılığıyla sürekli bir Markov durumunu geri kazandırır.

<!--en:763bd3c5-->
- **Denetimde kareleri üst üste dizme:** En son 4 video karesini üst üste dizmek süzgeçlerin sonlu farklardan hızları çıkarmasına olanak tanır.

<!--en:f90ecc76-->
- **Yinelemeli ve dikkat bağlamları:** Modern etmenler ve LLM'ler $(o_0, a_0, \ldots, o_t)$ yörünge öneki üzerinde dikkat hesaplar.

<!--en:09e1dc50-->
::: {.slide title="Ödül Hilesi: Döngüye Giren İlerleme Bonusu"}

<!--en:708af532-->
[Ödül Tasarımı Tuzağı]{.kicker}

<!--en:6fb7e396-->
FrozenLake'in terminal ödülü seyrek olduğundan bir adım hedefe olan $\ell(s)$ Manhattan uzaklığını azalttığı her seferde $+0.3$ eklediğimizi varsayalım:

<!--en:364eb77b-->
- **Tek yönlü teşvik kusuru:** Bonus yaklaşan adım için ($13 \to 14$ hücresi, burada $\ell$ değeri $2$'den $1$'e düşer) $+0.3$ öder ama geri adım için ($14 \to 13$) $0$ ceza keser.

<!--en:9d590409-->
- **Döngü bitirmeyi geçer:** $\gamma = 0.95$ ile sakin buzda hücre 14'ten hedefe adım atmak bir kez $1 + 0.3 = 1.3$ kazandırırken, sonsuza dek $14 \leftrightarrow 13$ mekik dokumak her iki adımda bir $0.3$ kazandırır:
  $$R_{\textrm{loop}} = 0.3\big(\gamma + \gamma^3 + \gamma^5 + \cdots\big) = \frac{0.3\,\gamma}{1 - \gamma^2} \approx 2.92 > 1.30$$

<!--en:56417ce4-->
::: {.slide title="Potansiyel Tabanlı Ödül Şekillendirme Değişmezliği"}

<!--en:828a00ef-->
[Güvenli Yoğun Ödüller]{.kicker}

<!--en:796173b7-->
- **Teleskopik toplam (Ng vd., 1999):** $\Phi(s) = -0.3\,\ell(s)$ ile $13 \to 14$ hareketi $+0.315$ öderken $14 \to 13$ geri çekilmesi $-0.270$ keser.

<!--en:2c29a324-->
- **En iyi politikanın korunması:** Sonsuza dek mekik dokumak net en fazla $-\Phi(14) = +0.3$ getirerek hedefi ($1.3$) $+1.0$ farkla önde tutar.

<!--en:7e002c5c-->
- **Sınır koşulu:** Tüm terminal durumlarda $\Phi(s_{\textrm{term}}) = 0$ koşulunu dayatın.

<!--en:1b5a5b15-->
::: {.slide title="Çökmüş Tek Adımlık MDP Olarak Dil Üretimi"}

<!--en:a33cd51c-->
[Belirteç Ağaçlarından Bağlamsal Haydutlara]{.kicker}

<!--en:0b49ed94-->
Sonlanma yanıt denetleyicili otoregresif dil üretimi genel MDP'yi iki yapısal yoldan sadeleştirir:

<!--en:5cfbea39-->
- **Belirteç düzeyinde ağaç MDP'si:** Durum $s_t = (x, y_{<t})$ istem artı önek belirteçleridir, eylem $a_t = y_t$ sıradaki belirteçtir, geçişler belirlenimci biçimde $y_t$ belirtecini sona ekler ve doğrulayıcı yalnızca tamamlanmış yanıtı puanlar.

<!--en:e37d0423-->
- **Tek adıma çökme:** Geçişler belirlenimci olduğundan, ödüller yalnızca sonlanmada geldiğinden ve önekler hiç tekrarlanmadığından beklenen getiri yalnızca $\pi_\theta(y \mid x)$ dizi olasılığına bağlıdır.

<!--en:240a7166-->
- **Bağlamsal haydut eşdeğerliği:** İstem $x \sim \mu_0$ başlangıç durumudur, eksiksiz $y$ yanıtı tek bir makro eylemdir ve doğrulayıcı puanı $r(x, y) \in \{0, 1\}$ anlık ödüldür.

<!--en:d117e0bc-->
::: {.slide title="Doğrulayıcı Görevi: Referans Politika ve Tavan"}

<!--en:9d2ab2b5-->
[İkinci Sürekli Kıyaslama Testi]{.kicker}

<!--en:49ff27e8-->
`VerifierTask`, tablosal bir $\pi(y \mid x) \propto \exp(\theta_{x,y})$ softmax politikası altında 4 aritmetik istemini 9 paylaşılan aday yanıtla (8 sayı artı kaçamak *"one of 4, 12, 64 or 81"*) eşleştirir:

<!--en:9473de5a-->
- **Referans neden $0.062$ puan alır:** 8 sayı üzerinde $\theta_{\textrm{ref}} = 0$ ve kaçamak yanıt üzerinde $-4$ ile referans politika `2+2` ve `3*4` üzerinde doğru yanıta $\approx 1/8$, çözümsüz `8*8` ve `9*9` üzerinde ise $0$ atar ($0.500$ tavanına karşılık ortalama $\approx 1/16 = 0.062$).

<!--en:81639ade-->
::: {.slide title="Kavram Kontrolü: MDP Yapısı ve Ödül Tasarımı"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:9084a7af-->
MDP modelleme, kesme ve ödül şekillendirme kavrayışınızı sınayın:

<!--en:0727bb81-->
1. **Markov durum tasarımı:** Pong oyununun tek bir video karesi neden bir Markov durumu değildir ve hangi en küçük durum genişletmesi Markov özelliğini geri kazandırır?

<!--en:0df16030-->
2. **Sonlanma ve kesme:** 100 adımlık bir süre sınırı etmen hücre 14 üzerinde dururken bir epizodu keserse devam değerini sıfıra eşitlemek (`done = terminated or truncated`) neden bir yazılım hatasıdır?

<!--en:08c9ee49-->
3. **Potansiyel sınır koşulu:** $\Phi(s) = -0.3\,\ell(s)$ kullanırken epizodik benzetimleri çalıştırmadan önce dört delikte neden $\Phi(s) = 0$ değerini zorunlu kılmalıyız?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:2b48a34a-->
1. Tek bir kare topun konumunu gösterir ama hızını (yön ve sürat) göstermez; ardışık 2 kareyi üst üste dizmek sonlu fark hızını sağlar ve Markov özelliğini geri kazandırır.

<!--en:020428df-->
2. Hücre 14 pozitif $V(14) > 0$ devam değeriyle hedefe komşudur; kesme anında bunu sıfırlamak öğreniciye 100. adımdaki hücre 14'ün değersiz bir çıkmaz sokak olduğunu yanlış biçimde öğretir.

<!--en:f4fe98a4-->
3. $\Phi(\textrm{hole}) = 0$ ayarlanmazsa bir delikte durmak deliğin konumuna ve düşme zamanına göre değişen $\gamma^T\Phi(s_T) = -0.3\gamma^T\ell(s_T) < 0$ sonlanma terimi bırakarak en iyi politikayı çarpıtır.

<!--en:952a4910-->
::: {.slide title="Özet: Markov Karar Süreçleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:367ddc80-->
| Kavram | Matematiksel biçim | Rolü ve pratik çıkarım |

<!--en:648ed503-->
| **MDP demeti** | $(\mathcal{S}, \mathcal{A}, P, r)$ | Durum ve eylem kümelerini, $P(s' \mid s, a)$ geçiş çekirdeğini ve $r(s, a)$ beklenen ödülünü kodlar |

<!--en:7fedc4c6-->
| **İskontolu getiri** | $R(\tau) = \sum_{t=0}^{\infty} \gamma^t r_t$ | Sonsuz ufuklu getirileri $r_{\max}/(1-\gamma)$ ile sınırlar ve $1/(1-\gamma)$ ufkunu belirler |

<!--en:9d904109-->
| **Sonlanma ve kesme** | $y_{T-1} = r_{T-1} + \gamma(1 - \textrm{term})V(s_T)$ | Saat kesmesinde değil yalnızca gerçek fiziksel sonlanmada devam değeri sıfırlanır |

<!--en:b514e788-->
| **Markov durumu** | $P(s_{t+1} \mid s_t, a_t, s_{<t}) = P(s_{t+1} \mid s_t, a_t)$ | Durumu hızlar, kalan süre veya geçmiş bağlamıyla genişleterek sağlanır |

<!--en:80707c61-->
| **Potansiyel şekillendirme** | $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$, $\Phi(\textrm{term}) = 0$ | Döngüler etrafında birbirini götürerek yoğun ilerleme sinyallerinin en iyi politikayı değiştirmesini önler |

<!--en:16d02d10-->
| **Doğrulayıcı görevi** | $x \sim \mu_0,\; y \sim \pi_\theta(\cdot \mid x),\; r(x, y)$ | Belirlenimci geçişli LLM üretimini tek adımlık bağlamsal bir hayduda çökertir |
