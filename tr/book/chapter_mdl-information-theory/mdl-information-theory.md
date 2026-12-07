<!--en:adf410d9-->
# Entropi, Çapraz Entropi ve KL Iraksaması

<!--en:f457903e-->
Bir sınıflandırıcı eğitilirken ilk incelediğimiz şey kayıp eğrisidir ve biçimini okumayı hızla öğreniriz: düşen bir eğri iyi haberdir, düzleşen bir eğri ise kuşku uyandırır. Düşey eksenindeki sayıları yorumlamak ise daha zordur. Şimdiye kadar bunlardan yalnızca birini açıklayabiliyoruz. On sınıflı yeni ilklenmiş bir sınıflandırıcı yaklaşık $2.30$ düzeyinde bir kayıp raporlar; :numref:`sec_mlp-implementation` bu değeri eğitilmemiş bir ağ üzerinde sağlama ölçütü olarak kullanmıştı. Bu sayı $\ln 10$ değeridir: model on sınıfın tamamını hala eşit olasılıklı görürken on etiketten birini adlandırmanın maliyetidir. Eğrinin diğer ucu ise daha derin sorular doğurur. $0.6$ değerindeki bir nihai kayıp iyi midir? Bir eğri yataylaştığında bu plato eğitimdeki bir hatadan mı kaynaklanır, yoksa verinin kaçınılmaz bir özelliği midir? Ve etiketlerin bir kısmı yanlışsa herhangi bir modelin inebileceği en düşük kayıp nedir?

<!--en:28fe09f3-->
Çapraz entropi kaybı, modelin gerçekte meydana gelen $y$ etiketi karşısında ne kadar şaşırdığını ölçen $-\log q(y)$ değerinin ortalamasıdır. Bu ortalama doğal olarak iki parçaya ayrılır. İlki *entropidir*: etiketlerin gerçek dağılımını halihazırda bilen birinin yaşadığı ortalama şaşkınlık. Entropiyi bizzat verinin kendisi sabitlediğinden hiçbir model onu azaltamaz. İkinci parça ise *Kullback-Leibler (KL) ıraksamasıdır*: gerçek dağılım yerine kusurlu bir model kullanmanın yol açtığı fazladan şaşkınlık. Hiçbir zaman negatif olmaz ve yalnızca model gerçek dağılımla eşleştiğinde sıfırlanır. Dolayısıyla bir kayıp değeri ancak bu indirgenemez tabana göre değerlendirilebilir.

<!--en:0e108da0-->
Bu fikirlerden ikisiyle bir önceki bölümde zaten karşılaşmıştık: maksimum olabilirlik bir çapraz entropiyi en küçükler (:numref:`subsec_mdl-nll-crossentropy`) ve Gibbs eşitsizliği olarak bilinen sonuca göre KL ıraksaması asla negatif olmaz (:numref:`subsec_mdl-max-entropy-derivation`). Orada bu olgular birer araç olarak görev yapmıştı, burada ise ana konumuzdur. Entropinin yalnızca evet/hayır sorularını saydığı bir iskambil destesi ve dört sembollü bir kaynakla başlıyoruz. Oradan dağılım çiftlerini karşılaştırmaya geçiyor, sınıflandırıcımıza dönerek kayıp tabanını buluyor ve son olarak hedefler yumuşatıldığında ya da sonuçlar sürekli gerçel sayılar olduğunda nelerin değiştiğini inceliyoruz.

<!--en:7d145ddb-->
Logaritmanın tabanı yalnızca bir birim seçimidir: $2$ tabanı bilgiyi *bit* cinsinden, $e$ tabanı ise *nat* cinsinden ölçer. Sayısal kütüphanelerde ve raporlanan eğitim kayıplarında kullanılan `log` doğal logaritmasıyla uyumlu olacak biçimde **bölüm boyunca nat cinsinden çalışıyoruz**. Evet/hayır sorularını sayarken bit daha kullanışlı olduğundan, entropi için $H_2$ örneğinde olduğu gibi bit cinsinden büyüklükleri $2$ alt simgesiyle işaretliyoruz. Bir bit $\ln 2 \approx 0.693$ nata eşittir. :numref:`tab_mdl-it-notation` bu bölüm boyunca kullanılan sembolleri bir araya getirir.

<!--en:0c3e62aa-->
:Bilgi teorisi bölümünün sembolleri. $H_b(p)$ ikili entropisi bir rastgele değişkenin değil, bir sayının fonksiyonudur. $I(X;Y)$ karşılıklı bilgisi ve son beş satır ilerleyen bölümlerde tanımlanır.

<!--en:1f8afa60-->
| Sembol | Anlamı | Birim |

<!--en:a4ac8c20-->
| $I(x) = -\log p(x)$ | $x$ sonucunun öz-bilgisi veya şaşırtıcılığı; uzlaşım gereği harf $I(X;Y)$ karşılıklı bilgisiyle paylaşılır | nat |

<!--en:ee222ec3-->
| $H(X)$, $H(P)$ | ayrık bir rastgele değişkenin veya dağılımın entropisi; $H_2$ ve $\textrm{CE}_2$ örneklerindeki $2$ alt simgesi bit birimini gösterir | nat |

<!--en:7bbb2df2-->
| $H_b(p)$ | tura olasılığı $p$ olan bir paranın ikili entropisi | nat |

<!--en:afd824fa-->
| $h(X)$ | sürekli bir rastgele değişkenin diferansiyel entropisi | nat, $X$ birimine bağlıdır |

<!--en:288cf38b-->
| $D_{\textrm{KL}}(P \Vert Q)$ | $P$ dağılımından $Q$ dağılımına KL ıraksaması | nat |

<!--en:75c1fada-->
| $\textrm{CE}(P, Q)$ | $P$ dağılımından $Q$ dağılımına çapraz entropi | nat |

<!--en:c0862614-->
| $k$ | sınıf sayısı, yani sonuç kümesinin büyüklüğü | |

<!--en:b51256c3-->
| $n$ | örnek sayısı veya bir mesajdaki sembol sayısı; $\mathbb{R}^n$ içindeki boyut | |

<!--en:1561cbed-->
| $\mathbf{p}$, $\mathbf{q}$ | $k$ sınıf üzerindeki olasılık vektörleri: sırasıyla gerçek dağılım ve model | |

<!--en:51aa484c-->
| $\mathbf{z}$ | $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$ bağıntısındaki logitler | |

<!--en:841b4dfe-->
| $\epsilon$ | etiket yumuşatma kütlesi; ilerleyen bölümlerde bir gürültü değişkeni | |

<!--en:3cc400e1-->
| $\tau$ | sıcaklık | |

<!--en:6f2a81a8-->
| $\rho$ | etiket gürültüsü oranı: kaydedilen bir etiketin temiz sınıftan farklı olma olasılığı | |

<!--en:ad75907d-->
| $H(X \mid Y)$, $I(X;Y)$ | koşullu entropi, karşılıklı bilgi | nat |

<!--en:f4713f11-->
| $D_f(P \Vert Q)$ | $f$ ıraksama fonksiyonuna sahip f-ıraksaması | |

<!--en:0b3c9cbe-->
| $T$ | eleştirmen: iki dağılım altındaki ortalamaları bir ıraksamayı sınırlayan fonksiyon | |

<!--en:ef4a119e-->
| $g$ | bir integral olasılık metriğinin test fonksiyonu | |

<!--en:80a4a113-->
| $\gamma$ | iki dağılımın eşleştirmesi, yani taşıma planı | |

<!--en:da40b878-->
| $N$ | karşılaştırılan iki örneklemin her birindeki nokta sayısı; karşıtsal bir yığındaki aday sayısı | |

<!--en:6d941be0-->
## Bilgi ve Entropi

<!--en:af667dcc-->
### Öz-Bilgi

<!--en:d09c1777-->
Yeni karıştırılmış bir iskambil destesi hakkında dört bildirimi ele alalım. "Bir kart görüyorum" hiçbir bilgi taşımaz, çünkü olay kesindir. "Bir kupa görüyorum" sonucu eşit olasılıklı dört renkten birine daraltır, "Maça üçlüsü" eşit olasılıklı $52$ karttan birini tekler ve tüm destenin dizilişini bildirmek olası $52!$ dizilişten birini belirler. Bir olay ne kadar düşük olasılıklıysa onu gözlemleyerek o kadar çok şey öğreniriz. Shannon :cite:`Shannon.1948` bu fikri $p(x)$ olasılıkla gerçekleşen bir $x$ sonucunun *öz-bilgisi* ile nicelleştirdi:

<!--en:3873a44b-->
Bu büyüklüğe :numref:`subsec_info_theory_basics` içinde kullanılan terimle sonucun *şaşırtıcılığı* da denir: bir sonucu ne kadar az bekliyorsak bizi o kadar çok şaşırtır. Önemli bir nokta olarak şaşkınlık olasılığı kim atadıysa ona aittir; dolayısıyla kendinden emin biçimde yanılan bir model sıradan olayları son derece şaşırtıcı bulur. Kesin bir olay sıfır bilgi taşır ve bir sonucun olasılığını yarıya indirmek şaşırtıcılığına $\ln 2$ nat (bir bit) ekler. İlk üç kart bildirimi sırasıyla $0$, $\ln 4 \approx 1.39$ ve $\ln 52 \approx 3.95$ nat taşır. Bir bitin adil bir yazı-tura atışından kazanılan bilgi olduğu bit biriminde ise sırasıyla $0$, $2$ ve $5.70$ bit taşırlar.

<!--en:25909466-->
Neden logaritma seçiyoruz? Üç özellik istiyoruz: kesin bir olay sıfır bilgi taşısın, daha nadir olaylar daha çok bilgi taşısın ve bağımsız iki olayın bilgisi toplansın. Bağımsız olasılıklar çarpıldığından üçüncü koşul $I(p_1 p_2) = I(p_1) + I(p_2)$ biçimini alır. Bu özdeşliği sağlayan azalan fonksiyonlar yalnızca $-\log p$ fonksiyonunun pozitif katlarıdır (:citet:`Csiszar.2008`; Alıştırma :exref:`ex_mdl-information-theory-show-that-self-information` ispatı adım adım işler). Sabit çarpanı seçmek yalnızca birimi seçmektir.

<!--en:6835bc6a-->
![$p$ olasılığının bir fonksiyonu olarak nat cinsinden $I(x) = -\log p(x)$ öz-bilgisi. Kesin olaylar ($p = 1$) sıfır bilgi taşır, yansız bir para ($p = \tfrac{1}{2}$) $\ln 2 \approx 0.693$ nat taşır ve $p \to 0$ iken eğri ıraksar.](../img/mdl-it-self-info-curve.svg)

<!--en:68cafe39-->
:numref:`fig_mdl-self-info-curve` bu eğriyi çizer: azalan ve dışbükeydir, $p = 1$ noktasında sıfıra değer ve $p \to 0$ iken ıraksar. Dördüncü kart bildirimi, yani tüm destenin sırası bu eğrinin çok uzağında, $\ln 52!$ noktasında yer alır. 68 basamaklı $52!$ tam sayısını hiç oluşturmadan log-gama fonksiyonu üzerinden $\ln 52! = \ln \Gamma(53)$ ile değerini hesaplayabiliriz.

<!--en:e47ec18e-->
Karıştırılmış bir destenin dizilişini belirtmek $156$ nat, yani kabaca $226$ adil yazı-tura atışı kadar bilgi taşır.

<!--en:87229dba-->
### Entropi

<!--en:64fccc31-->
Bir şaşırtıcılığı ancak sonuç geldikten sonra hesaplayabiliriz. Öncesinde ise ortalama olarak ne kadar şaşırmayı beklediğimizi sorabiliriz. $X$, $p_i$ olasılıkla $x_i$ değerini alan ayrık bir rastgele değişken olsun. *Entropisi*, sonucunun beklenen öz-bilgisidir:

<!--en:92d985a1-->
burada süreklilikle ($t \to 0$ iken $t \log t \to 0$) gerekçelendirilen $0 \log 0 = 0$ uzlaşımı kullanılır: imkânsız bir sonuç hiçbir katkı yapmaz. Entropi yalnızca $X$ değişkeninin $P$ dağılımına bağlı olduğundan $H(P)$ ile $H(X)$ yazılışlarını birbirinin yerine kullanırız.

<!--en:7890b09e-->
Sonlu bir küme üzerinde bit cinsinden entropinin somut bir işlemsel anlamı vardır: iyi bir soru sorucunun sonucu bulmak için ihtiyaç duyduğu ortalama evet/hayır sorusu sayısını sayar. Dört sembol $a, b, c, d$ üzerindeki $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$ dağılımını ele alalım. Bu örneği bölüm boyunca sürdürecek ve tüm olasılıkları $\tfrac12$ sayısının kuvvetleri olduğundan ona *ikili kesirli kaynak* adını vereceğiz. İyi bir soru sorucu önce "Sonuç $a$ mı?" diye sorarak vakaların yarısında işi bitirir. Değilse "Sonuç $b$ mi?" ve ardından "Sonuç $c$ mi?" diye sorar; burada "hayır" yanıtı geriye yalnızca $d$ seçeneğini bırakır. Beklenen soru sayısı şöyledir:

<!--en:25406378-->
bu değer bit cinsinden entropiyle bire bir eşleşir: $H_2(P) = \tfrac12 \log_2 2 + \tfrac14 \log_2 4 + 2 \cdot \tfrac18 \log_2 8
= 1.75$ bit ya da $1.213$ nat. Her sonuç kendi bit cinsinden öz-bilgisi olan $\log_2(1/p_i)$ soruda bulunur.

<!--en:5f7a2ea5-->
Buna karşılık olasılıkları göz ardı eden bir soru sorucu önce "Sonuç $a$ veya $b$ mi?", ardından "İkisinden hangisi?" diye sorarak her seferinde $2$ soruya ihtiyaç duyar. Bir soru sorma stratejisinin kılık değiştirmiş bir ikili kod olduğuna dikkat edin: evet için $1$, hayır için $0$ yazdığınızda bir sonucu belirleyen yanıtlar dizisi onun kod sözcüğüne, burada $a$, $b$, $c$ ve $d$ için sırasıyla $1$, $01$, $001$ ve $000$ dizgilerine dönüşür. Burada ortalama soru sayısı entropiyle tam eşleşti çünkü her olasılık $\tfrac12$ sayısının bir kuvvetiydi. Kodların diliyle :numref:`sec_mdl-coding-compression` bu sayının hedeften hiçbir zaman fazla uzaklaşmadığını ispatlar: sonlu bir küme üzerindeki herhangi bir dağılım için en iyi strateji ortalama $H_2$ ile $H_2 + 1$ arasında soruya ihtiyaç duyar.

<!--en:90789fe9-->
Kodda `entropy` fonksiyonu sıfır olasılıkları maskeleyerek $0 \log 0 = 0$ kuralını gerçekleştirir. İkili kesirli kaynaktan başlayarak bölüm boyunca bu fonksiyonu yeniden kullanacağız.

<!--en:d2e90601-->
Fonksiyon, sorularla saydığımız $1.75$ bit değerini döndürür.

<!--en:cdf9c16c-->
$0 \le p_i \le 1$ olduğundan her $-p_i \log p_i$ terimi negatif değildir; böylece yalnızca nokta kütlesi (sonucu kesin olan bir değişken) için eşitlik sağlanmak üzere $H(X) \ge 0$ olur. Ayrıca entropinin sonuçların sayısal değerlerine veya adlarına değil, yalnızca olasılıklar listesine bağlı olduğuna dikkat edin. İkili kesirli olasılıklarla $1$, $100$, $10^6$ ve $10^9$ değerlerini alan bir değişkenin entropisi yine $1.75$ bittir.

<!--en:5c4e12c1-->
### Bileşik ve Koşullu Entropi

<!--en:6f122b6c-->
Makine öğrenmesinde bir etiket her zaman bir girdiyle eşleşmiş olarak, bir karakter ise kendisinden önceki metnin ardından gelir. Bu nedenle hem iki değişkenin birlikte entropisine hem de biri bilindiğinde diğerinde geriye kalan entropiye ihtiyacımız vardır. İlki yeni hiçbir kavram gerektirmez: bileşik olasılık kütle fonksiyonu $p(x, y)$ olan bir $(X, Y)$ çifti sonuçları sıralı ikililer olan tek bir rastgele değişkenden ibarettir, dolayısıyla *bileşik entropisi* $H(X, Y) = -\mathbb{E}[\log p(X, Y)]$ olur. *Koşullu entropi* ise $X$ gözlendikten sonra $Y$ içinde kalan ortalama şaşırtıcılıktır:

<!--en:3f380818-->
burada $H(Y \mid X = x)$, $p(\cdot \mid x)$ koşullu dağılımının entropisidir. $\log p(x, y) = \log p(x) + \log p(y \mid x)$ olduğundan her iki tarafın beklentisini almak entropi için *zincir kuralını* verir:

<!--en:a0115464-->
Sözle ifade edersek bir çiftin entropisi, birinci değişkenin entropisi ile birinci bilindiğinde ikincide kalan belirsizliğin toplamıdır. Art arda uygulandığında zincir kuralı $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_1, \ldots, X_{i-1})$ bağıntısını verir: bir dizinin entropisi, her biri kendisinden önceki tüm sembollere koşullandırılmış sembol entropilerinin toplamıdır. Bir dil modeli de metni tam olarak aynı soldan sağa sırayla, her seferinde bir sembol tahmin ederek modeller.

<!--en:68d4519e-->
Sorular oyunu bu özdeşliği doğrudan örnekler. $X$ ilk soru olan "Sonuç $a$ mı?" sorusunun yanıtı, $Y$ ise ikili kesirli kaynağın sonucu olsun. Yanıt adil bir para atışı gibi olduğundan $H_2(X) = 1$ bittir. "Evet" yanıtından sonra sorulacak hiçbir şey kalmaz ($0$ bit). "Hayır" yanıtından sonra sonuç $(\tfrac12, \tfrac14, \tfrac14)$ olasılıklarıyla $b$, $c$ veya $d$ olur ve bunun entropisi $1.5$ bittir. İki yanıt üzerinden ortalama almak $H_2(Y \mid X) = \tfrac12 \cdot 0 + \tfrac12 \cdot 1.5 = 0.75$ bit verir. Zincir kuralı uyarınca $H_2(X, Y) = 1 + 0.75 = 1.75$ bit bulunur: ilk yanıt bir bit sağlar, kalan sorular ise geri kalanını tamamlar. Olması gerektiği gibi bu toplam $H_2(Y)$ değerine eşittir: $Y$ sonucunu bilmek $X$ yanıtını eksiksiz belirlediğinden $H(X \mid Y) = 0$ olur ve ters sıradaki zincir kuralı $H(X, Y) = H(Y) + 0$ biçimini alır.

<!--en:d4d2990c-->
### Sonlu Küme Üzerinde Maksimum Entropi

<!--en:f2d1aae7-->
$k$ sonuçlu bir değişkenin entropisi en fazla ne kadar büyük olabilir? En küçük durum olan tek bir yazı-tura atışıyla başlayalım. Tura olasılığı $p$ olan bir Bernoulli değişkeni şu *ikili entropiye* sahiptir:

<!--en:58797f63-->
bu ifade bir rastgele değişkenin değil, skaler $p$ sayısının bir fonksiyonudur. :numref:`fig_mdl-bernoulli-entropy` bu eğriyi çizer. Sonucun kesin olduğu $p \in \{0, 1\}$ noktalarında entropi sıfırlanır ve adil parada, $H_b(\tfrac12) = \ln 2 \approx 0.693$ nat değerinde zirve yapar. $p = 0.1$ olan hileli bir paranın sonucu tahmin etmek çok daha kolay olduğu için $H_b(0.1) \approx 0.325$ nat entropisi vardır.

<!--en:fa354ae4-->
![Nat cinsinden $H_b(p)$ ikili entropisi; $\ln 2 \approx 0.693$ nat değerinde zirve yaptığı $p = \tfrac{1}{2}$ etrafında simetriktir. Deterministik $p = 0$ ve $p = 1$ uç noktalarında sonuç şaşkınlık taşımaz ve entropi sıfırlanır. Eğri içbükeydir: herhangi bir kiriş eğrinin altında kalır.](../img/mdl-it-bernoulli-entropy.svg)

<!--en:afd29438-->
Eğrinin içbükey olduğuna dikkat edin: herhangi iki noktasını birleştiren kiriş eğrinin altında kalır. Eğri tekdüze parada zirve yapar ve aynı ilke sonlu sayıda her sonuç kümesi için geçerlidir. $X$ en fazla $k$ farklı değer alıyorsa:

<!--en:14279248-->
ve eşitlik ancak ve ancak $X$ tüm $k$ değer üzerinde tekdüze dağılımlı olduğunda sağlanır. Tekdüze dağılım olasılık kütlesini olabildiğince eşit yayarak sonucu tahmin edilmesi en zor hale getirir. Dört sonuç için üst sınır $\log_2 4 = 2$ bittir ve ikili kesirli kaynağın $1.75$ bit değerinin $0.25$ bit üzerinde oturur. İspatı kısa bir süre için Gibbs eşitsizliği kurulana dek erteliyoruz; o noktada ispat tek bir satır sürecektir. Söz konusu eşitsizlik iki dağılımı karşılaştırdığından şimdi dağılımları karşılaştırmaya geçiyoruz.

<!--en:9d469bf5-->
## KL Iraksaması ve Çapraz Entropi

<!--en:3e606c39-->
### Kullback-Leibler Iraksaması

<!--en:d5e71d28-->
Bir $Q$ modelinin gerçek bir $P$ dağılımını ne kadar kötü temsil ettiğini ölçmek istediğimizi varsayalım. Bilgi teorisi bu soruyu *göreli entropi* olarak da bilinen *Kullback-Leibler (KL) ıraksamasıyla* yanıtlar :cite:`Kullback.Leibler.1951`: sonuçlar gerçekte $P$'den çekilirken $Q$ modeline inanan birinin yaşadığı ortalama fazladan şaşırtıcılık. Sorular oyununda bit cinsinden KL ıraksaması, tam sayı sorulara yuvarlama farkına kadar, $Q$ için tasarlanmış bir stratejinin $P$'den çekilen sonuçlar üzerinde ihtiyaç duyduğu ortalama fazladan soru sayısıdır. $P$ ve $Q$ dağılımlarının olasılık kütle fonksiyonları (veya yoğunlukları) $p$ ve $q$ olsun. $P$'den $Q$ dağılımına KL ıraksaması şöyledir:

<!--en:7257bc6e-->
Beklenti içindeki büyüklük $\log p(x) - \log q(x) = (-\log q(x)) - (-\log p(x))$ farkıdır; yani $Q$ modeline inananın şaşırtıcılığı eksi $P$ dağılımına inananın şaşırtıcılığıdır. $Q$ bir sonucu olduğundan düşük tahmin ettiğinde ($q(x) < p(x)$) pozitif, $Q$ olduğundan yüksek tahmin ettiğinde ise negatiftir. KL ıraksaması bu farkın gerçek $P$ dağılımı altında ortalamasını alır.

<!--en:491eea98-->
Hem örnekleri hem de payı $P$ sağladığından tanım asimetriktir: genel olarak $D_{\textrm{KL}}(P\|Q) \neq D_{\textrm{KL}}(Q\|P)$ olur. $0 \log(0/q) = 0$ uzlaşımı uyarınca $p(x) = 0$ olan sonuçlar hiçbir katkı yapmaz. Buna karşılık herhangi bir sonuç için $p(x) > 0$ iken $q(x) = 0$ ise $D_{\textrm{KL}}(P\|Q) = +\infty$ olur.

<!--en:0d345e6f-->
Küçük bir sayısal örnek tanımı somutlaştırır ve bu örneği bölümün geri kalanı boyunca sürdüreceğiz. Üç sonuç üzerinde gerçek dağılım $P = (0.6, 0.3, 0.1)$ ve model $Q = (0.2, 0.5, 0.3)$ olsun. Bu durumda:

<!--en:d08211c5-->
ters yön ise $D_{\textrm{KL}}(Q\|P) = 0.365$ nat verir. Bit cinsinden iki yön $0.571$ ve $0.527$ değerleridir. Yalnızca birbirinden farklı çıkmakla kalmazlar; ilk değer bize $Q$ modeline inanan bir soru sorucunun $P$'den çekilen uzun sonuç dizileri üzerinden ortalama alındığında sonuç başına gerekenden $0.57$ soru daha fazla sorduğunu da söyler.

<!--en:82b781df-->
Aşağıda, tıpkı `entropy` içinde yaptığımız gibi $P$'nin sıfır olasılıklarını maskeleyerek $0 \log 0 = 0$ kuralını gerçekleştiren ayrık KL ıraksaması kodu yer alıyor. Fonksiyonu örnek çiftimiz üzerinde her iki yönde ve ayrıca üçüncü sonucu imkânsız ilan eden bir $Q' = (0.5, 0.5, 0)$ modeli üzerinde değerlendiriyoruz.

<!--en:443ec452-->
Akılda tutulması gereken satır ikincisidir. $Q'$ modeli onda bir sıklıkta gerçekleşen bir sonuca sıfır olasılık atar ve KL ıraksaması sonsuz çıkar: bir olayı imkânsız ilan eden model, o olay gerçekleştiğinde sonsuz ölçüde şaşırır.

<!--en:0f9d1ad9-->
### Gibbs Eşitsizliği

<!--en:767a295a-->
Ortalama fazladan şaşırtıcılık herhangi bir durumda negatif çıkabilir mi? Çıkabilseydi yanlış bir model ortalama olarak bizzat gerçeğin kendisinden daha az şaşırırdı. Gibbs eşitsizliği :cite:`Gibbs.1902` bunu kesin olarak dışlar: hiçbir model ortalamada gerçeği geçemez. Bundan sonra gelen her şey bu sonuca dayandığı için onu içbükey bir fonksiyonun ortalamasını almanın bir sonucu olarak eksiksiz ispatlıyoruz. Herhangi bir içbükey $f$ fonksiyonu ve sonlu ortalamalı herhangi bir $X$ rastgele değişkeni için *Jensen eşitsizliği* şunu söyler:

<!--en:332c8906-->
Sözle ifade edersek önce ortalamayı alıp sonra $f$ uygulamak daha büyük değeri verir. $X$ iki değer aldığında bu ifade yalnızca :numref:`fig_mdl-bernoulli-entropy` içindeki kirişin eğrinin altında kaldığını söylemekten ibarettir. $f$ kesin içbükeyse eşitlik yalnızca $X$ bir olasılıkla sabit olduğunda sağlanır (:numref:`subsec_mdl-jensen` genel durumu ispatlar). Bizim Jensen eşitsizliğine kesin içbükey olan tek bir fonksiyon, logaritma için ihtiyacımız vardır: bir ortalamanın logaritması en az logaritmaların ortalaması kadardır.

<!--en:17cce663-->
**Önerme (Gibbs eşitsizliği).** *Aynı uzay üzerindeki herhangi iki $P$ ve $Q$ dağılımı için,*

<!--en:43ed68a2-->
*ve eşitlik ancak ve ancak $P = Q$ olduğunda sağlanır.*

<!--en:7c669841-->
**İspat.** $p(x) > 0$ olan bir $x$ için $q(x) = 0$ ise ıraksama $+\infty$ olur ve ispatlanacak bir şey kalmaz; dolayısıyla aksi durumu varsayalım. Iraksamayı $x \sim P$ altında $\log(q(x)/p(x))$ ifadesinin ortalamasının eksisi olarak yeniden yazalım ve logaritmaya Jensen eşitsizliğini uygulayalım:

<!--en:bbce3aab-->
Baştaki eksi işareti Jensen'in "en fazla" yönünü "en az" yönüne çevirir. İspatın geri kalanı ikinci satırda gerçekleşir. Beklenti $P$'nin desteği, yani $p(x) > 0$ olan sonuçlar kümesi üzerinden alınır. $p(x)$ çarpanları sadeleşir ve geriye o desteğin toplam $Q$-olasılığı, yani en fazla $1$ olan ve dolayısıyla negatif logaritması negatif olmayan bir sayı kalır. Sürekli yoğunluklar için toplamların yerini integraller alarak aynı adımlar geçerliliğini korur. Eşitliğin sağlanması için her iki eşitsizliğin de sıkı olması gerekir. Logaritma kesin içbükey olduğundan birincisi yalnızca $P$-hemen her $x$ için (yani $P$-olasılığı sıfır olan bir kümenin dışında) $q(x)/p(x)$ oranı bir $c$ sabitine eşit olduğunda eşitlik verir; ikincisi ise $Q(\textrm{supp}\,P) = 1$ olmasını gerektirir. Ardından $q = c\,p$ eşitliğini $P$'nin desteği üzerinde toplamak (veya integralini almak) $c = 1$ olmasını, dolayısıyla (yoğunluklar için yine sıfır olasılıklı bir küme dışında) $q = p$ eşitliğini zorunlu kılar. $\blacksquare$

<!--en:cd80021e-->
İspat tek bir fikre dayanır. Gerçek dağılım üzerinden ortalaması alındığında $q/p$ oranı en fazla $1$ olur; dolayısıyla logaritmasının ortalaması en fazla $0$ çıkar ve eşitlik yalnızca $q/p$ hiç değişmediğinde (yani $q = p$ olduğunda) sağlanır. Bir model yalnızca doğru olduğunda hiçbir fazladan şaşırtıcılığa uğramaz.

<!--en:47eed681-->
Gibbs eşitsizliği ispatsız bıraktığımız tekdüze üst sınırı anında çözer. $k$ sonuç üzerindeki herhangi bir $P$ dağılımı ve aynı küme üzerindeki $U$ tekdüze dağılımı için $D_{\textrm{KL}}(P\|U) = \sum_i p_i \log(k\,p_i) = \log k - H(P)$ olur; bu fark negatif değildir ve yalnızca $P = U$ olduğunda sıfırlanır.

<!--en:f0fcdff1-->
Aynı zamanda koşullandırmanın ortalama anlamda entropiyi artıramayacağını da ispatlar. Bir $(X, Y)$ çiftinin bileşik dağılımını marjinallerinin çarpımıyla karşılaştıralım. Log-oran $\log \frac{p(x, y)}{p(x)\,p(y)} = \log p(y \mid x) - \log p(y)$ olup bileşik dağılım altındaki beklentisi $H(Y) - H(Y \mid X)$ değeridir. Bu beklenti bir KL ıraksaması olduğundan,

<!--en:edffd633-->
ve eşitlik ancak ve ancak $X$ ile $Y$ bağımsız olduğunda gerçekleşir. Ortalama olarak $X$ değişkenini bilmek $Y$ değişkenini hiçbir zaman daha belirsiz kılmaz. Ne var ki *belirli* bir gözlem bunu yapabilir. $X = 1$ olayının beşte bir sıklıkta gerçekleştiği bir durumda $X = 0$ iken $Y$'nin kesinlikle yazı geldiğini, $X = 1$ iken ise adil bir para olduğunu varsayalım. Genel toplamda $Y$, $0.1$ olasılıkla tura gelir; dolayısıyla $H(Y) = H_b(0.1) \approx 0.325$ nattır. $X = 1$ gözlemlemek $Y$ hakkındaki belirsizliğimizi $\ln 2 \approx 0.693$ nata yükseltir, ancak koşullu entropi $X$ değişkeninin her iki sonucu üzerinden ortalama alarak $H(Y)$ değerinin yarısından bile küçük olan $H(Y \mid X) = 0.2 \cdot 0.693 \approx 0.139$ nat değerini verir.

<!--en:a20658a9-->
### Çapraz Entropi

<!--en:f5ee3160-->
Sınıflandırıcılar KL ıraksamasının yakın bir akrabasıyla eğitilir. $P$'den $Q$ modeline *çapraz entropi*, $P$'den çekilen sonuçlar üzerinde $Q$ modeline inanan birinin yaşadığı ortalama şaşırtıcılıktır:

<!--en:cd24a0c6-->
$H(P)$ sonlu olduğu sürece geçerli bir işlem olarak beklentinin içinde $\log p(x)$ ekleyip çıkarmak, modelin şaşırtıcılığını gerçek dağılımın kendi entropisi ile fazlalık ıraksamanın toplamına ayırır:

<!--en:06c9ac1b-->
Dolayısıyla çapraz entropi, indirgenemez bir entropi tabanı ile negatif olmayan bir fazlalığın toplamıdır: Gibbs eşitsizliği gereği $\textrm{CE}(P, Q) \ge H(P)$ sağlanır ve eşitlik ancak ve ancak $Q = P$ olduğunda gerçekleşir. Örnek çiftimiz için $\textrm{CE}(P, Q) = -(0.6 \ln 0.2 + 0.3 \ln 0.5 + 0.1 \ln 0.3) = 1.294$ nat ve $H(P) = 0.898$ nattır; aralarındaki $0.396$ nat farkı daha önce hesapladığımız KL ıraksamasıdır. $H(P)$ değeri $Q$ modeline bağlı olmadığından çapraz entropiyi $Q$ bakımından en küçüklemek KL ıraksamasını en küçüklemeye eşdeğerdir. Ayrık veriler üzerinde maksimum olabilirlik tam olarak bunu yapar: ortalama negatif log-olabilirliği deneysel veri dağılımından modele doğru çapraz entropidir (:numref:`subsec_mdl-nll-crossentropy`).

<!--en:34d1a24b-->
:numref:`fig_mdl-code-length-bars` bu ayrışımı ikili kesirli $P$ kaynağı ve $U = (\tfrac14, \tfrac14, \tfrac14, \tfrac14)$ tekdüze modeli için sorular oyununda gösterir. $P$'ye uyarlanmış sorular sormak ortalama $H_2(P) = 1.75$ soru gerektirir. Tekdüze strateji altında iki sabit soru sormak $\textrm{CE}_2(P, U) = 2$ soru alır, dolayısıyla israf $D_{\textrm{KL}}(P\|U) = 0.25$ bittir. Bir soru sorma stratejisi ikili bir kod olduğundan aynı sayılar sembol başına bit cinsinden ortalama kod sözcüğü uzunluklarıdır. (Bu özel çift için ters yönlü $D_{\textrm{KL}}(U\|P)$ ıraksaması da tesadüfen $0.25$ bite eşittir; KL ıraksamasının asimetrik olduğunu göstermek için daha önce farklı bir çift kullanmamızın nedeni budur.)

<!--en:a0762d01-->
![$P = (\tfrac{1}{2}, \tfrac{1}{4}, \tfrac{1}{8}, \tfrac{1}{8})$ ikili kesirli kaynağı ve $U$ tekdüze modeli için bit cinsinden :eqref:`eq_mdl-ce_decomp` ayrışımı. $P$'ye uyarlanmış sorular sormak ortalama $H_2(P) = 1.75$ soru alır, iki sabit soru sormak $\textrm{CE}_2(P, U) = 2.0$ tutar ve aradaki israf $D_{\textrm{KL}}(P\|U) = 0.25$ bittir.](../img/mdl-it-code-length-bars.svg)

<!--en:d7a5f8ef-->
### KL Iraksaması İçin Zincir Kuralı

<!--en:0e352f05-->
Entropi bir çift boyunca ikiye ayrılır: $(X, Y)$ içindeki şaşkınlık, $X$ içindeki şaşkınlık ile $Y$ içinde kalan şaşkınlığın toplamıdır (:numref:`subsec_mdl-joint-conditional-entropy`). KL ıraksaması da aynı nedenle aynı biçimde ayrılır. $p(x, y) = p(x)\,p(y \mid x)$ ve $q(x, y) = q(x)\,q(y \mid x)$ olarak çarpanlarına ayrılan iki bileşik dağılım $P_{X,Y}$ ve $Q_{X,Y}$ olsun. Bu durumda $p(x, y)/q(x, y)$ oranının logaritması iki terimin toplamıdır ve $P_{X,Y}$ altında beklenti almak KL ıraksaması için *zincir kuralını* verir:

<!--en:e75ed93a-->
Çifte ilişkin yanlış bir model önce $X$ hakkındaki hatasının, ardından ortalama olarak $X$ bilindiğinde $Y$ hakkındaki hatasının bedelini öder. Ortalamanın model üzerinden değil, gerçek $P_X$ üzerinden alındığına dikkat edin. Bu özdeşlik tek satırlık bir cebir işlemidir, ancak kitabın geri kalanı onun üç sonucuna dayanır.

<!--en:d426c390-->
Birincisi, KL ıraksaması bağımsız koordinatlar üzerinde toplanır. $X$ ve $Y$ hem $P$ hem de $Q$ altında bağımsızsa koşullu terim artık $x$ değerine bağlı olmaz ve çiftin ıraksaması iki ıraksamanın toplamına eşit çıkar. Böylece örnek çiftimizden yapılan on bağımsız çekiliş $P$ ile $Q$ dağılımlarını $10 \cdot 0.396 = 3.96$ nat ayırır; uzun örneklemlerin iki dağılımı kısa örneklemlerden çok daha iyi ayırt etmesinin nedeni budur. İkincisi, koşullu terim Gibbs eşitsizliği gereği negatif olmadığından iki bileşik dağılım arasındaki ıraksama en az marjinalleri arasındaki ıraksama kadardır. Bir değişkeni çöpe atmak iki dağılımı ayırt etmeyi yalnızca zorlaştırabilir. Gizil değişkenli modeller buna dayanır: veri ve gizil değişkenler üzerindeki ortak ıraksama bir sabit farkıyla hesaplayabildikleri amaç fonksiyonudur ve yalnızca veri üzerindeki ıraksamayı koşullu terim, yani kanıt alt sınırı açığı (:numref:`sec_mdl-latent-em-elbo`) kadar aşar. Üçüncüsü, kuralı bir diziye tekrar tekrar uygulamak şu ifadeyi verir:

<!--en:7bf29762-->
böylece otoregresif bir modelin tüm bir dizi üzerindeki fazlalık kaybı, tekil adımlardaki fazlalık kayıplarının toplamına eşit olur. Dolayısıyla her sonraki belirteci iyi tahmin etmek dizinin tamamını iyi modellemekle aynı görevdir ve :numref:`subsec_mdl-perplexity` her dil modelinin kaybını alttan sınırlamak için bu ayrışımı kullanır.

<!--en:996ce8b6-->
## Sınıflandırma Kaybı

<!--en:fce7da77-->
$k$ sınıflı bir sınıflandırma probleminde tek bir örnek için hedef, tüm kütlesini kaydedilen $y$ etiketine koyan one-hot dağılımıdır; model ise tahmini bir $\mathbf{q} = (q_1, \ldots, q_k)$ dağılımı üretir. İkisi arasındaki :eqref:`eq_mdl-ce_def` çapraz entropisi tek bir terime, yalnızca modelin gözlenen etiketteki şaşırtıcılığı olan $-\log q_y$ ifadesine çöker. Etiketleri $y_i$ ve tahminleri $\mathbf{q}_i$ olan $n$ örnek üzerinden ortalaması alındığında bu ifade *çapraz entropi kaybını* verir:

<!--en:4f10b806-->
ve nat cinsinden ölçülür. Derin öğrenme çerçeveleri bu kaybı doğrudan softmax çıktısı $\mathbf{q}$ olan normalleştirilmemiş puanlardan, yani *logitlerden* ($\mathbf{z}$) hesaplar. Önce olasılıkları oluşturmak büyük logitlerde üst taşmaya, çok negatif logitlerde ise $\log 0$ alt taşmasına yol açabileceği için içeride sayısal açıdan kararlı bir log-softmax uygularlar (:numref:`subsec_softmax-implementation-revisited`; :numref:`subsec_mdl-stable-softmax` kararlı biçimi türetir). İzleyen alt bölümlerde bu kaybın verideki gürültü, olasılık kalibrasyonu ve yumuşatılmış hedefler hakkında bize neler söylediğini açacağız.

<!--en:0b39acbd-->
### İndirgenemez Kayıp

<!--en:ccb51b6b-->
Bölümün başında bazı etiketler yanlış olduğunda kaybın ne kadar düşebileceğini sormuştuk. Sabit bir eğitim kümesi üzerinde yanıt bilgi verici değildir: veri kümesini ezberleyecek kadar büyük bir ağ yanlış olanlar da dahil kaydedilmiş her etikete uyum sağlayabilir ve eğitim kaybını sıfıra doğru sürebilir. Soru ancak modelin daha önce görmediği taze örnekler üzerinde gerçek bir anlam kazanır ve orada one-hot hedef gerçeğin tamamı değildir. Gerçek verilerde etiket nadiren girdinin deterministik bir fonksiyonudur: gerçek bir belirsizlik ya da etiketleme hataları nedeniyle aynı görüntü farklı etiketler alabilir. Bir $\mathbf{x}$ girdisi için gerçek, etiketinin içinden çekildiği koşullu dağılımdır ve kaydedilen etiket bu dağılımdan çekilmiş tek bir örnektir.

<!--en:b8998ea3-->
$\mathbf{x}$ girdisi ile $y \in \{1, \ldots, k\}$ etiketinin ortak bir dağılım izlediğini, $p(\cdot \mid \mathbf{x})$ ifadesinin etiketin gerçek koşullu dağılımı ve $q(\cdot \mid \mathbf{x})$ ifadesinin herhangi bir modelin tahmini olduğunu varsayalım. Taze örneklerin sayısı büyüdükçe ortalama kayıpları $(\mathbf{x}, y)$ üzerindeki beklentisine yakınsar; buna *anakütle kaybı* adını veriyoruz. Hiçbir model bu anakütle kaybını girdi verildiğinde etiketin ortalama entropisinin altına indiremez.

<!--en:ab014162-->
**Önerme (indirgenemez sınıflandırma kaybı).** *Herhangi bir modelin anakütle çapraz entropi kaybı şu eşitsizliği sağlar:*

<!--en:5c9a8584-->
*ve eşitlik ancak ve ancak hemen her $\mathbf{x}$ için (yani sıfır olasılıklı bir kümenin dışındaki tüm girdiler için) $q(\cdot \mid \mathbf{x}) = p(\cdot \mid
\mathbf{x})$ olduğunda gerçekleşir.*

<!--en:18283561-->
**İspat.** $\mathbf{x}$ üzerinde koşullandıralım. $y$ üzerindeki iç beklenti $\textrm{CE}(p(\cdot \mid \mathbf{x}), q(\cdot \mid \mathbf{x}))$ çapraz entropisidir; dolayısıyla :eqref:`eq_mdl-ce_decomp` ayrışımı her $\mathbf{x}$ noktasında noktasal olarak uygulanır (tüm entropiler sonludur ve en fazla $\log k$ değerindedir). $\mathbf{x}$ üzerinden dış beklentiyi almak özdeşliği verir. Gibbs eşitsizliği gereği her KL terimi negatif değildir ve negatif olmayan terimlerin ortalaması ancak ve ancak hemen hepsi sıfır olduğunda sıfırlanır. $\blacksquare$

<!--en:ea089feb-->
Bu taban, girdi verildiğinde etiketin koşullu entropisidir (:numref:`subsec_mdl-joint-conditional-entropy`). Verinin içsel bir özelliğidir: hiçbir mimari, ek eğitim verisi ya da daha uzun eğitim takvimi onu düşüremez. Bu bölümdeki tüm sonuçlar arasında bir kayıp eğrisine her baktığınızda aklınızda tutmanız gereken sonuç budur. Üç durum bunun ne anlama geldiğini örnekler:

<!--en:e39c5dfb-->
* Tekdüze dağılım tahmininde bulunan bir model etiketlerden bağımsız olarak her girdide $\ln k$ çapraz entropiye uğrar ve $k = 10$ için tanıdık $2.30$ nat değerini verir.

<!--en:1941d01f-->
* Etiket girdinin deterministik bir fonksiyonu olduğunda her $H(p(\cdot \mid \mathbf{x}))$ sıfırdır ve kusursuz bir model $0$ kayba ulaşır.

<!--en:c3aabe82-->
* Simetrik etiket gürültüsü altında temiz sınıfı girdi belirlerken, kaydedilen etiket $1 - \rho$ olasılıkla temiz sınıfla ve kalan $k - 1$ sınıfın her biriyle $\rho/(k-1)$ olasılıkla eşleşir. Her girdide koşullu entropi $H = -(1-\rho)\log(1-\rho) - \rho\log\tfrac{\rho}{k-1} = H_b(\rho) + \rho\log(k-1)$ değeridir. $\rho = 0.1$ ve $k = 10$ için bu taban $0.325 + 0.220 = 0.545$ nattır. $1 - \rho > \rho/(k-1)$ sağlandığı sürece temiz sınıfı tahmin etmek optimal kalır; dolayısıyla ulaşılabilir en yüksek doğruluk $1 - \rho$ (burada $90\%$) olur.

<!--en:5e6488a0-->
Bir sonraki hücreyi çalıştırmadan önce durup bu gürültülü ortamda temiz sınıfa $0.99$ olasılık atayan kendinden emin bir tahmin edicinin kaybını tahmin edin. Onda dokuz kez haklıdır ve her seferinde neredeyse emindir. Kod bu tahmin ediciyi tekdüze tahmin ediciyle ve gerçek $q = p$ koşullu dağılımını raporlayan *Bayes tahmin edicisiyle* karşılaştırır.

<!--en:c69a5e60-->
Aşırı özgüvenli tahmin edici tabanın oldukça üzerinde, $0.689$ düzeyinde bir kayba uğrar: ters çevrilmiş her etiket onu hazırlıksız yakalar ve yüksek özgüveni ters dönmüş onda birlik etiket diliminde geri kalanlardan kazandığından çok daha fazlasına mal olur. Tabana yalnızca Bayes tahmin edicisi ulaşır.

<!--en:afb0a593-->
Artık girişteki soruyu yanıtlayabiliriz: $0.6$ değerindeki bir nihai kayıp iyi midir? Tabanın sıfır olduğu temiz etiketlerde $0.6$ daha iyi bir model için hala bolca alan bırakır. Oysa bu gürültülü etiketlerde tabanın $0.06$ nat yakınına oturur ve neredeyse hiç pay bırakmaz. Tabandaki bir plato yalnızca verinin bir özelliğidir; yalnızca tabanın üzerindeki bir plato modelin veya eğitiminin bir sınırına işaret eder. Tüm bunların taze veriler için geçerli olduğunu unutmayın. Ayrılmış bir bölünmede tabanın *altındaki* bir kayıp daha iyi bir modelden kaynaklanamaz; Alıştırma :exref:`ex_mdl-information-theory-label-noise-floor` bunun neye işaret ettiğini sorar.

<!--en:2439503e-->
Şimdiye kadar kayıp tabanını tek bir ceza fonksiyonu ($-\log q_y$), değiştirilmemiş one-hot etiketler ve sayılabilir sonuçlar için türettik. Bu bölümün geri kalanında diğer cezaları, yumuşatılmış hedefleri ve sürekli gerçel değerli sonuçları inceleyerek bu üç varsayımı sırayla gevşetiyoruz.

<!--en:b6613594-->
### Uygun Puanlama Kuralları

<!--en:0113616e-->
Kayıp tabanına yalnızca gerçek koşullu olasılıklarla ulaşılır; bir sınıflandırıcının çıktılarını olasılık olarak yorumlamak istiyorsak tam olarak aradığımız özellik budur. Karar teorisi bu özelliğe bir ad verir. Bir *puanlama kuralı*, gerçekte $y$ sınıfı meydana geldiğinde $\mathbf{q}$ olasılık vektörünü raporlamanın karşılığında bir $S(\mathbf{q}, y)$ cezası keser. Doğruyu raporlamak optimalse kural *uygundur*: etiketler $\mathbf{p}$ dağılımını izlediğinde $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ beklenen cezası $\mathbf{q} = \mathbf{p}$ raporlanarak en küçüklenir. Doğru rapor tek en küçükleyiciyse kural *kesin uygundur*. Çapraz entropi kaybı $S(\mathbf{q}, y) = -\log q_y$ *log puanıdır* ve Gibbs eşitsizliği onun kesin uygun olduğunu gösterir: beklenen cezası $\textrm{CE}(\mathbf{p}, \mathbf{q})$ olup tek minimumuna $\mathbf{q} = \mathbf{p}$ noktasında ulaşır.

<!--en:5459c1ec-->
Sonuç olarak gerçek dağılımı içerecek kadar zengin bir model sınıfı üzerindeki anakütle optimumunda, çapraz entropiyle eğitilen bir sınıflandırıcı gerçek koşullu olasılıkları çıktı olarak üretir. Özellikle tahminleri *kalibredir*: modelin belirli bir sınıf için $0.8$ olasılık tahmin ettiği tüm girdiler arasında o sınıf gerçekten zamanın $80\%$ kadarında meydana gelir. (Sonlu bir eğitim kümesi ya da kısıtlı bir model sınıfı pratikte eğitilmiş bir ağı yine de kalibrasyonu bozuk bırakabilir.)

<!--en:6cf3c037-->
Log puanı tek kesin uygun puanlama kuralı değildir. $S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$ ile tanımlanan *Brier puanı* da kesin uygundur ve log puanının aksine $-\log q_y$ değerinin ıraksadığı özgüvenli hatalara sınırlı bir ceza uygular :cite:`Gneiting.Raftery.2007`. Alıştırma :exref:`ex_mdl-information-theory-scoring-rule-is-strictly` onun fazlalık cezasını hesaplar ve ilk bakışta makul görünen fakat uygun olmadığı ortaya çıkan bir kuralı inceler.

<!--en:b3b9e624-->
### Etiket Yumuşatma

<!--en:d5d86cc2-->
Şimdiye dek eğitim hedefimiz one-hot etiket oldu. Onu daha yumuşak bir hedefle değiştirmek hem kaybın logitlerden ne istediğini hem de tabanının nerede yattığını değiştirir ve bunu yapmanın pratik bir nedeni vardır. One-hot hedefler bir softmax katmanının fiilen üretemeyeceği bir şey talep eder: doğru sınıfa $1$ olasılık atamak onun logitinin diğer tüm logitlerden sonsuz ölçüde büyük olmasını gerektirir. Sonuç olarak kaybın sonlu bir en küçükleyicisi yoktur ve gradyan inişi eğitim sürdüğü müddetçe logitleri birbirinden uzaklaştırmaya devam eder. *Etiket yumuşatma* :cite:`Szegedy.Vanhoucke.Ioffe.ea.2016`, $\mathbf{e}_y$ one-hot hedefini tüm $k$ sınıf üzerindeki tekdüze dağılımın $\epsilon$ kadarlık kesriyle karıştırarak bu sorunu çözer:

<!--en:307f1981-->
Bu hedef altında doğru sınıf $1 - \epsilon +
\epsilon/k$, diğer her sınıf ise $\epsilon/k$ olasılık alır. Eğitim amacı bu yumuşatılmış hedefe karşı hesaplanan alışılmış $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ çapraz entropisidir (:numref:`sec_training_recipes` içinde kullanılan kaybın aynısı). Minimumuna $\mathbf{q} = \mathbf{p}^\epsilon$ noktasında ulaşır ve bir softmax bunu doğru sınıfın logiti ile rakip her logit arasındaki sonlu bir farkla sağlar:

<!--en:0285be0d-->
$k = 10$ sınıf ve $\epsilon = 0.1$ için bu optimal logit farkı $\ln 91 \approx 4.51$ değeridir ve optimumdaki kayıp yumuşatılmış hedefin entropisine, yani $H(\mathbf{p}^\epsilon) = 0.500$ nata eşittir.

<!--en:ccc7fd3d-->
Yumuşatma olmadığında logitlerin ne kadar hızlı sürüklendiğini görmek öğreticidir. Logitleri sıfırdan başlayan ve $1$ adım büyüklüğünde gradyan inişiyle güncellenen tek bir örneği ele alalım. Çapraz entropinin logitlere göre gradyanı $\mathbf{q} - \mathbf{p}^\epsilon$ vektörüdür. One-hot hedefle tüm yanlış sınıflar eşit kalır ve her adım doğru sınıf ile diğerleri arasındaki $g$ farkını $(1 - q_y) + q_j = k/(e^g + k - 1)$ kadar açar; $g$ büyüdüğünde bu miktar yaklaşık $k e^{-g}$ olur. $g$ değerini $k e^{-g}$ kadar artırmak $e^g$ sayısını $e^{k e^{-g}} \approx 1 + k e^{-g}$ ile çarpar ve böylece her adımda $e^g$ değerine kabaca $k$ ekler. Dolayısıyla $t$ adım sonunda $e^g \approx kt$ ya da $g \approx \ln(kt)$ bekleriz. Fark büyümeyi asla durdurmaz, ancak büyümesi logaritmiktir: on kat fazla adım yalnızca $\ln 10 \approx 2.30$ ekler. $10{,}000$ adım sonunda $g \approx \ln 10^5 \approx 11.51$ bekleriz. Bir sonraki hücre bu gradyan inişini hem yumuşatmasız hem de yumuşatmalı olarak çalıştırır.

<!--en:5b2a77f6-->
One-hot hedeflerle logit farkı sırasıyla $4.29$, $6.87$, $9.21$ ve $11.51$ değerlerine ulaşır. $\ln(kt)$ yaklaşıklığımız $4.61$, $6.91$, $9.21$ ve $11.51$ öngörür: gerçek fark ($k e^{-g}$ yaklaşıklığının hala kaba kaldığı başta) tahminin biraz altında başlar ve $1{,}000$ adımdan itibaren iki ondalık basamağa kadar uyuşur. Bu sırada kayıp sıfıra hiç ulaşmadan azar azar aşağı inmeyi sürdürür. Eğitim kümesine tam uyum sağlayacak kadar büyük bir sinir ağında bu sınırsız sürüklenme, büyümeye devam eden ağırlıklar ve yanlış etiketlenmiş olanlar da dahil her eğitim örneğinde $1$ değerine yakın tahmin olasılıkları olarak kendini gösterir. Buna karşılık $\epsilon = 0.1$ ile fark $100$. adıma gelindiğinde $4.51$ değerine yerleşip orada sabit kalırken kayıp $0.500$ düzeyinde durulur.

<!--en:977615e9-->
Eğitimin artık sonlu bir optimumu vardır, ancak yumuşatılmış bir model dikkatle yorumlanmalıdır. Yumuşatılmış hedefi hatasız tahmin ettiğinde bile eğitim kaybı sıfır yerine $H(\mathbf{p}^\epsilon)$ düzeyinde düzleşir. Üstelik çıktıları artık gerçek koşullu olasılıklar değildir: hiçbir sınıf $1 - \epsilon + \epsilon/k$ (burada $0.91$) üzerinde olasılık alamaz. Uygulamada standart seçim $\epsilon = 0.1$ değeridir ve :numref:`sec_training_recipes` içindeki eğitim tarifi de bunu benimser. Alıştırma :exref:`ex_mdl-information-theory-label-smoothing` etiket yumuşatmanın yanlış sınıfların logitlerine ne yaptığını araştırır.

<!--en:19e6ffa3-->
### Bilgi Damıtma

<!--en:9ca9621d-->
Yumuşak hedefler eğitilmiş başka bir modelden de gelebilir. *Bilgi damıtma* :cite:`Hinton.Vinyals.Dean.2015`, kompakt bir *öğrenci* ağını daha büyük bir *öğretmen* ağını taklit edecek biçimde eğitir[, dil modellerine :numref:`sec_lm_distillation` içinde uygulanan bir yaklaşım]{.content-visible when-profile="staging"}. Öğrenci one-hot bir etiket üzerinde eğitilmek yerine öğretmenin sınıflar üzerindeki tam olasılık dağılımı üzerinde eğitilir. Elle yazılmış bir "2" rakamının bir "0" rakamına kıyasla "7" rakamına çok daha fazla benzediği gerçeği, one-hot etiketin çöpe attığı bir bilgidir; bu bilgi öğretmenin yanlış sınıflara ait logitlerinde yaşar. (Alıştırma :exref:`ex_mdl-information-theory-label-smoothing` etiket yumuşatmayla eğitilmiş bir öğretmenin bu bilgiyi neden daha az aktardığını sorar.)

<!--en:052d96e4-->
Her sabit hedef dağılımda olduğu gibi öğrenci bizzat hedefi yeniden ürettiğinde kayıp en küçüklenir; bu nedenle :eqref:`eq_mdl-ce_decomp` ayrışımı burada yeni bir şey eklemez. Açıklama gerektiren şey, ilk bakışta keyfi görünen bir çarpan taşıyan kayıp ölçeğidir.

<!--en:c08a9951-->
İyi eğitilmiş bir öğretmenin softmax çıktıları neredeyse one-hot olduğundan yanlış sınıflara atadığı olasılıklar genellikle öğrenci üzerinde kayda değer bir çekim uygulayamayacak kadar küçüktür. Bu nedenle softmax uygulamadan önce logitleri bir $\tau > 0$ *sıcaklığına* bölerek her iki dağılımı da *yumuşatırız*:

<!--en:a6a1e311-->
$\tau > 1$ seçmek logitler arasındaki farkları sıkıştırır ve olasılık kütlesini yanlış sınıflara doğru kaydırır. Damıtma kaybı, yumuşatılmış bu dağılımlar arasındaki KL ıraksamasının $\tau^2$ ile çarpılmış halidir:

<!--en:7577611f-->
Bu kayıp ancak ve ancak öğrenci yumuşatılmış öğretmenle eşleştiğinde sıfırlanır. $\tau^2$ çarpanına neden ihtiyaç duyulduğunu görmek için ölçeklenmemiş KL teriminin bir öğrenci logitine göre türevini alalım. Yalnızca $-\sum_j p_j^{(\tau)} \log q_j^{(\tau)}$ çapraz entropi kısmı öğrenciye bağlıdır ve $\tau$ sıcaklığındaki bir log-softmax fonksiyonunun türevi $1/\tau$ ile ölçeklenmiş tanıdık softmax-eksi-hedef ifadesidir:

<!--en:28fdebbc-->
Böylece her öğrenci logiti, o sınıf için öğrencinin ve öğretmenin yumuşatılmış olasılıkları arasındaki farkın $\tau$ değerine bölümü kadar itilir.

<!--en:35d18054-->
Yüksek sıcaklıklarda bu olasılık farkı da küçülür. Ortalama logit $\bar z$ değerini çıkarmak softmax sonucunu değiştirmez ve büyük $\tau$ için $e^{(z_j - \bar z)/\tau} \approx 1 + (z_j - \bar z)/\tau$ ifadesini birinci mertebeye kadar açabiliriz. Ortalanmış $z_j - \bar z$ sapmalarının toplamı sıfır olduğundan softmax paydası yaklaşık $k$ olur ve $\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \tfrac{1}{k}\big(1 + (z_j - \bar z)/\tau\big)$ verir. Sonuç olarak $q_j^{(\tau)} - p_j^{(\tau)}$ farkı $1/\tau$ gibi, ölçeklenmemiş gradyan ise $1/\tau^2$ gibi küçülür:

<!--en:b5e7b760-->
Kaybı $\tau^2$ ile çarpmak bu sönümlenmeyi sadeleştirir ve $\tau$ değişirken gradyan büyüklüğünü kabaca sabit tutar. Bu kararlılık pratikte vazgeçilmezdir, çünkü damıtma kaybı nadiren tek başına kullanılır: çoğunlukla kesin etiketler üzerindeki standart çapraz entropi kaybına sabit bir ağırlıkla eklenir. $\tau^2$ çarpanı olmasaydı $\tau$ değerini ayarlamak farkında olmadan iki kaybın göreli ağırlığını değiştirirdi. Bu çarpan sayesinde sıcaklık yalnızca öğrencinin öğretmendeki küçük yanlış sınıf olasılıklarını ne ölçüde göreceğini denetler.

<!--en:de80765b-->
Bu ölçeklemeyi $(5, 2, -1)$ öğretmen logitleri ve $(3, 3, 0)$ öğrenci logitleri üzerinden sayısal olarak doğrulayalım. Her iki vektörün de ortalaması $2$ olduğundan gradyanın $\tau^2$ katı, normu $0.816$ olan $\tfrac13\big((1, 1, -2) - (3, 0, -3)\big) = (-0.667, 0.333, 0.333)$ vektörüne yakınsamalıdır. Aşağıdaki hücrede beş sıcaklık boyunca ölçeklenmemiş KL teriminin gradyanını otomatik türevle hesaplıyor ve $\tau^2$ ile çarpmadan önceki ve sonraki normunu karşılaştırıyoruz.

<!--en:b9baa118-->
$\tau^2$ çarpanı olmadan gradyan çöker: normu $\tau = 1$ değerindeki $0.64$ düzeyinden $\tau = 20$ değerinde kabaca üç yüz kat küçülerek $0.0021$ düzeyine düşer ve $\tau$ değerinin son ikiye katlanışı, tıpkı $1/\tau^2$ kuralının öngördüğü gibi normu yaklaşık dörde böler. Çarpan eklendiğinde norm $0.64$ ile $0.92$ arasında kalır. $0.816$ asimptotik limitini hafifçe aşar, $\tau = 5$ yakınında zirve yapar ve ardından $1/\tau$ mertebesinde bir hızla yavaşça geri çekilir ($\tau = 20$ noktasında hala $0.854$ okunur). Ayrıca $\tau = 1$ olduğunda kaybın alışılmış KL ıraksamasına indirgendiğine, (entropisi sıfır olan) one-hot bir öğretmen için ise alışılmış çapraz entropi kaybına dönüştüğüne, dolayısıyla standart gözetimli eğitimin özel bir durum olduğuna dikkat edin.

<!--en:113ca48a-->
## Yoğunluklar İçin Entropi ve KL Iraksaması

<!--en:ca753667-->
Şimdiye kadar her sonuç ayrık ve sayılabilirdi. Buna karşılık bir regresyon hedefi bir olasılık yoğunluğuyla betimlenen gerçel bir sayıdır, dolayısıyla toplamlar integrale dönüşür. KL ıraksaması bu geçişten bozulmadan çıkar, oysa entropi çıkmaz: sürekli entropi negatif değer alabilir ve değişkenin hangi birimle ölçüldüğüne bağlıdır. Sonuç olarak sürekli bir modelin negatif log-olabilirlik kaybı sıfırın altına düşebilir ve veriyi yeniden ölçeklediğimiz her seferde tabanı kayar. Mutlak anlamını koruyan şey tabanın üzerindeki fazlalık ve onunla birlikte aynı veri üzerinde değerlendirilen herhangi iki model arasındaki kayıp farkıdır. (İlk okumada bu üç alt bölümü atlayıp bölümün son paragrafından devam edebilirsiniz.)

<!--en:b3cc656e-->
### Diferansiyel Entropi

<!--en:e38956d6-->
Yoğunluğu $p$ olan sürekli bir $X$ rastgele değişkeni için ayrık entropideki toplamı integralle değiştirmek *diferansiyel entropiyi* verir:

<!--en:88a68453-->
Bu büyüklük beklenen negatif log-yoğunluktur ve yoğunluk değerleri olasılık değildir: $1/x$ birimi taşırlar ve $1$ değerini kolayca aşabilirler. İkisi oldukça farklı davrandığı için diferansiyel entropiyi ayrık $H$ entropisinden ayırmak üzere küçük $h$ harfini kullanıyoruz.

<!--en:e85bb139-->
En yalın örnek bunun nedenini şimdiden gösterir. $[0, a]$ üzerindeki tekdüze yoğunluk aralık boyunca $1/a$ değerine eşittir; dolayısıyla $h = -\int_0^a \tfrac1a \log \tfrac1a \,dx = \log a$ olur. $a = \tfrac12$ olduğunda bu ifade $-\ln 2 \approx -0.693$ nat, yani hiçbir ayrık dağılımın asla sahip olamayacağı negatif bir entropi verir. Daha da kötüsü, aynı uzunluğu metre yerine santimetre cinsinden ölçmek $a$ sayısını $100$ ile çarpar ve alttaki belirsizlik hiç değişmediği halde $h$ değerine $\ln 100 \approx 4.61$ nat ekler.

<!--en:463498b7-->
Herhangi bir düzgün değişken değiştirmede de aynı türden bir kayma yaşanır. $y = g(x)$ türevi $g'$ olan tersinir bir fonksiyonsa $Y$ değişkeninin $g(x)$ noktasındaki yoğunluğu $p_X(x)/\lvert g'(x)\rvert$ olur ve dolayısıyla:

<!--en:16e0f1db-->
Rastgele bir $\mathbf{x} \in \mathbb{R}^n$ vektörü için hem tanım hem de bu dönüşüm kuralı, $\mathbb{R}^n$ üzerinde bir integralle ve $\lvert g'\rvert$ yerine geçen $\lvert\det \partial g/\partial \mathbf{x}\rvert$ Jacobi determinantıyla bire bir aynı biçimi korur. Bir değişkeni germek diferansiyel entropisini artırırken sıkıştırmak entropiyi sınırsızca aşağı çeker. :numref:`subsec_mdl-gaussian-max-entropy` içinde türeteceğimiz üzere standart sapması $\sigma$ olan bir Gauss dağılımının diferansiyel entropisi $h = \tfrac12 \log(2\pi e \sigma^2)$ olup $\sigma < (2\pi e)^{-1/2} \approx 0.24$ olduğu anda negatife döner.

<!--en:e477902f-->
Neyse ki KL ıraksaması birimlere yönelik bu duyarlılığı paylaşmaz. Hem $p$ veri yoğunluğuna hem de bir $q$ model yoğunluğuna aynı değişken değiştirmeyi uygularsak her ikisi de aynı Jacobi çarpanına bölünür ve bu çarpan $p/q$ oranının içinde sadeleşir. Bu nedenle KL ıraksaması tersinir yeniden parametrelendirmelere karşı değişmezdir. Örneğin $a_1 \le a_2$ olmak üzere $[0, a_1]$ üzerindeki $p_1$ ve $[0, a_2]$ üzerindeki $p_2$ gibi iki tekdüze yoğunluk için $\int p_1 \log(p_1/p_2)\,dx = \log(a_2/a_1)$ bulunur: $a_1 = \tfrac12$ ve $a_2 = 1$ için bu değer ister metre ister santimetre cinsinden ölçülsün $\ln 2 \approx 0.693$ nattır. Sürekli bir modeli eğitmekte kullanılan $-\mathbb{E}_P[\log q]$ çapraz entropisi $h$ ile aynı sabit kadar kayar ve bu sabit modele bağlı olmadığından hem gradyanlar hem de en küçükleyici değişmeden kalır. $h(p)$ sonlu olduğu her durumda :eqref:`eq_mdl-ce_decomp` ayrışımı $H$ yerine $h$ konulduğunda geçerliliğini korur; böylece yoğunluklar için maksimum olabilirlik anakütle düzeyinde $D_{\textrm{KL}}(p\|q_{\boldsymbol\theta})$ değerini en küçükler.

<!--en:0de1c3a5-->
Diferansiyel entropinin ince kutulama altında ayrık entropinin doğrudan limiti olmadığına da dikkat edin. Gerçel doğruyu $\Delta$ genişlikli hücrelere parçalayalım ve $X_\Delta$ değişkeni $X$ noktasının hangi hücreye düştüğünü kaydetsin. $i$ hücresinin içindeki bir $x_i$ noktası için $P(X_\Delta = i) \approx p(x_i)\Delta$ olur ve:

<!--en:995c2b26-->
bu yakınsama Riemann toplamlarının integrallere yakınsamasına yetecek kadar düzgün her $p$ için (örneğin $p$ sürekli olduğunda ve hem $p$ hem de $p \log p$ Riemann anlamında integrallenebilir olduğunda) geçerlidir. Daha ince bir ızgara her zaman daha fazla evet/hayır sorusu gerektirdiğinden ayrık $H(X_\Delta)$ entropisinin kendisi $\log(1/\Delta)$ gibi ıraksar; $h(X)$ ise bu büyüme çıkarıldıktan sonra geriye kalan sonlu kayma miktarıdır. $\Delta = \tfrac18$ ile $[0, 1]$ üzerindeki tekdüze yoğunlukta sekiz hücrenin tamamı eşit olasılıklıdır, böylece $H_2(X_\Delta) = 3$ bit ve $\log_2 \Delta = -3$ olup toplamları $0 = h$ verir. Alıştırma :exref:`ex_mdl-information-theory-quantized-entropy` bu limiti ispatlar ve bir Gauss üzerinde sayısal olarak sınar.

<!--en:772dd800-->
### Gauss Dağılımları Arasında KL Iraksaması

<!--en:29339f9e-->
Bir regresyon modeli belirsizliğiyle birlikte gerçel bir sayıyı tahmin ettiğinde çoğunlukla bir Gauss çıktısı, yani bir ortalama ve bir varyans üretir. Böyle bir modeli veriyle ya da iki Gauss modelini birbiriyle karşılaştırmak, temiz bir kapalı forma sahip olan iki Gauss arasındaki KL ıraksamasını gerektirir. $P = \mathcal{N}(\mu_1, \sigma_1^2)$ ve $Q = \mathcal{N}(\mu_2, \sigma_2^2)$ için:

<!--en:44fe2e47-->
Bu formül standart sapmaların log-oranını, her ikisi de modelin $\sigma_2^2$ varyansına göre ölçülen $P$ varyansı ve karesel ortalama hatasıyla birleştirir. Gibbs eşitsizliğinin garanti ettiği üzere negatif değildir ve yalnızca $\mu_1 = \mu_2$ ile $\sigma_1 = \sigma_2$ olduğunda sıfırlanır. Ayrıca $\sigma_1$ ile $\sigma_2$ ifadeye farklı biçimlerde girdiği için gözle görülür biçimde asimetriktir. Alıştırma :exref:`ex_mdl-information-theory-gaussian-kl` bu ifadeyi doğrudan tanımdan türetir.

<!--en:1472a758-->
En yalın durumla başlayalım: eşit varyanslarla birim ortalama kayması, $P = \mathcal{N}(0, 1)$ ve $Q = \mathcal{N}(1, 1)$. Burada formül her iki yönde de $(\mu_1 - \mu_2)^2/(2\sigma^2) = \tfrac12$ nata indirgenir. Şimdi bunun yerine varyansların farklı olmasına izin verelim: $P = \mathcal{N}(0, 1)$ ve $Q = \mathcal{N}(0, 4)$, yani $\sigma_2 = 2$ alalım. Yerine koyduğumuzda $D_{\textrm{KL}}(P\|Q) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$ nat çıkarken ters yön $2.5$ kattan daha büyük olan $D_{\textrm{KL}}(Q\|P) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ nat değerini verir.

<!--en:91cb02d2-->
:numref:`fig_mdl-kl-integrand` her ıraksamanın nereden kaynaklandığını gözler önüne serer. Her iki yönde de integrand iki yoğunluğun kesiştiği $|x| = (8 \ln 2/3)^{1/2} \approx 1.36$ noktasında işaret değiştirir. (a) panelinde geniş model dar veriyi açıklar: merkezde fazla şaşırır ($|x| < 1.36$, $+0.424$ katkı) ve kuyruklarda gerçek dağılımdan biraz daha az şaşırır ($-0.106$ katkı). (b) panelinde ise dar model geniş veriyi açıklamak zorundadır: merkez $-0.240$ katkı yaparken dar modelin gerçekte meydana gelen sonuçlara çok küçük olasılık atadığı kuyruklar $+1.046$ gibi ağır bir katkı yapar.

<!--en:746d7dbb-->
![$\mathcal{N}(0,1)$ ile $\mathcal{N}(0,4)$ arasındaki KL ıraksamasının kaynağı. (a) Geniş modelle açıklanan dar dağılım: pozitif bir merkez ve hafif negatif kuyruklar toplamda $0.318$ nat verir. (b) Dar modelle açıklanan geniş dağılım: dar modelin az olasılık atadığı kuyruklar $-0.24$ değerindeki merkeze karşılık $1.05$ nat katkı yaparak toplamda $0.807$ üretir. Her iki yönde de işaret $|x| = 1.36$ noktasında değişir.](../img/mdl-it-kl-integrand.svg)

<!--en:ae0a3365-->
Dar bir model geniş veri karşısında, geniş bir modelin dar veri karşısında şaşırdığından çok daha fazla şaşırır. Genel olarak KL ıraksaması bir modeli neredeyse olanaksız saydığı sonuçlar gerçekleştiğinde ağır biçimde cezalandırır, ancak model yalnızca hiç veri görünmeyen bölgelere fazladan olasılık yaydığında ılımlı kalır. Bu asimetrinin üretici modelleri bir yönde veya diğer yönde uydurmak açısından ne anlama geldiği :numref:`sec_mdl-fwd-vs-rev-kl` içinde incelenir.

<!--en:843e8264-->
Tanım aynı zamanda kapalı form bulunmadığında KL ıraksamasını tahmin etmenin genel bir yolunu da önerir: $P$ dağılımından örnekler çekin ve $\log p(x) - \log q(x)$ farkının ortalamasını alın. İleride örneklem tabanlı tahminlere dayanacağımız için bu Gauss çifti üzerinde ne kadar doğru olduklarını denetlemeye değer. Bir sonraki hücre hem kapalı formu hem de standart hatasıyla birlikte Monte Carlo tahmin edicisini gerçekleştirir.

<!--en:757f5f39-->
Ortalama kayması durumunda tahmin edicinin doğruluğunu önceden öngörebiliriz. Log-oran $\log p(x) - \log q(x) = \tfrac12 - x$ olup $P$ altında varyansı $1$ değeridir; dolayısıyla $n = 2 \cdot 10^5$ örneğin ortalaması $1/\sqrt{n} = 0.0022$ standart hataya sahiptir.

<!--en:30101f12-->
Ne var ki farklı varyanslı çiftte iki yönü tahmin etmek eşit derecede kolay değildir. İşaret farkına kadar her ikisi de aynı $\ln 2 - \tfrac38 x^2$ fonksiyonunun ortalamasını alır, ancak biri dar Gauss dağılımından örneklerken diğeri $x^2$ teriminin dört kat fazla dalgalandığı geniş Gauss dağılımından örnekler. Her üç ıraksamayı da tahmin edip kontrol edelim.

<!--en:b2eb0f54-->
Standart hatalar $0.0022$, $0.0012$ ve $0.0047$ çıkar ve her tahmin kapalı formun birkaç standart hata komşuluğuna düşer. Geniş Gauss dağılımından örnekleyen yönün tersine kıyasla dört kat daha gürültülü olduğuna, yani aynı doğruluğa ulaşmak için on altı kat fazla örnek gerektirdiğine dikkat edin. :numref:`fig_mdl-kl-integrand` içindeki (b) paneli nedenini açıklar: bu ıraksamanın büyük bölümü log-oranın büyük ve örneklerin seyrek olduğu kuyruklardan gelir. Aynı örnekleme güçlüğüyle :numref:`sec_mdl-mi-estimation` içinde çok daha büyük ölçekte karşılaşacağız.

<!--en:4b8f970a-->
### Maksimum Entropi ve Gauss Dağılımı

<!--en:e4c863ce-->
Sonlu bir küme üzerinde belirsizliği tekdüze dağılım en büyükler. Gerçel doğru üzerinde hangi yoğunluk aynı rolü oynar? Hiçbir kısıt olmadığında hiçbiri oynamaz: hiçbir yoğunluk tüm $\mathbb{R}$ üzerinde tekdüze olamaz ve bir yoğunluğu yaymak diferansiyel entropisini sınırsızca yükseltir. Bunun yerine bir Gauss modelinin raporladığı iki momenti, $\mu$ ortalamasını ve $\sigma^2$ varyansını sabitlediğimizi varsayalım. Bu iki momente sahip tüm yoğunluklar arasında en büyük diferansiyel entropiye Gauss dağılımı sahiptir. Tam bu kesin anlamda Gauss gürültü modeli en az varsayımı yapan modeldir: yalnızca bir ortalamaya ve bir varyansa bağlanır, başka hiçbir şeye bağlanmaz.

<!--en:bc1a80ec-->
İspat, tek bir ince farkla tekdüze üst sınır için kurduğumuz tek satırlık argümanı yansıtır. Ayrık durumda $-\log u(x) = \log k$ tüm sonuçlar boyunca sabitti; böylece her $P$ dağılımı tekdüze modele karşı aynı $\log k$ çapraz entropisine sahipti. Burada $\mu$ ortalamalı ve $\sigma^2$ varyanslı Gauss yoğunluğunu $\varphi$ ile gösterelim. Şaşırtıcılığı olan $-\log \varphi(x) = \tfrac{1}{2}\log(2\pi\sigma^2) + \tfrac{(x-\mu)^2}{2\sigma^2}$ artık sabit değildir, ama $x$ değişkeninin karesel bir fonksiyonudur ve karesel bir fonksiyonun beklentisi $P$ dağılımına yalnızca sabitlediğimiz iki moment üzerinden bağlıdır. Ortalaması $\mu$ ve varyansı $\sigma^2$ olan her $P$ yoğunluğu için:

<!--en:5046add7-->
Çarpıcı biçimde $\varphi$ yoğunluğuna olan çapraz entropi veriyi bu türden hangi $P$ yoğunluğunun ürettiğine bağlı değildir. $P = \varphi$ seçmek çapraz entropiyi entropiye indirger; dolayısıyla bu sabit, daha önce alıntıladığımız kapalı form olan Gauss dağılımının kendi diferansiyel entropisidir. Aynı momentlere sahip başka herhangi bir $P$ yoğunluğu için ($H$ yerine $h$ ile) :eqref:`eq_mdl-ce_decomp` ayrışımı ve Gibbs eşitsizliği şunu verir:

<!--en:13244b51-->
ve eşitlik ancak ve ancak $P = \mathcal{N}(\mu, \sigma^2)$ olduğunda sağlanır. ($h(P) = -\infty$ ise eşitsizlik kendiliğinden geçerlidir.) Bu sınırdaki $D_{\textrm{KL}}(P\|\varphi)$ açığının doğrudan bir yorumu da vardır: veri Gauss olmadığında mümkün olan en iyi Gauss modelinin uğradığı fazlalık kayıptır (Alıştırma :exref:`ex_mdl-information-theory-gaussian-excess`).

<!--en:fdf340d7-->
Tekdüze dağılım ve Gauss dağılımı tek bir ilkenin iki örneğidir. Bir aday yoğunluğun şaşırtıcılığı kısıtları sağlayan her dağılım altında aynı sabite ortalanıyorsa, o aday bunların tümü arasında entropiyi en büyükler. :numref:`subsec_mdl-max-entropy-derivation` bu sonucu keyfi istatistiklerin beklentileri üzerindeki kısıtlar için tam genelliğiyle kurar; orada en büyükleyen dağılımlar bir üstel aile oluşturur. Negatif olmayan $\{0, 1, 2, \ldots\}$ tam sayıları üzerindeki geometrik dağılım üçüncü bir örnektir: şaşırtıcılığı sonuç cinsinden afindir, bu yüzden verilen bir ortalamaya sahip negatif olmayan tam sayılar üzerindeki tüm dağılımlar arasında entropiyi en büyükler.

<!--en:e665849e-->
Bir adım geri çekilip hangi soruların açık kaldığına bakalım. Daha önce ayrık $Q'$ modeli gerçekte meydana gelen bir sonuca sıfır olasılık atayarak KL ıraksamasını sonsuz yapmıştı; :numref:`fig_mdl-kl-integrand` içindeki dar Gauss da neredeyse olanaksız saydığı kuyruklarda ıraksamasının çoğunu biriktirerek buna yaklaşmıştı. Birkaç rastgele sayıyı bir görüntüye eşleyen üretici bir model tüm olasılık kütlesini piksel uzayı içindeki ince bir yüzeye yerleştirir. Gerçek veri tam olarak o yüzeyin üzerinde yatmıyorsa yüzey verinin hemen yanından da geçse kilometrelerce uzağından da geçse KL ıraksaması sonsuzdur. :numref:`sec_mdl-divergences-distances`, $p/q$ yoğunluk oranından kurulan her ıraksamanın bu körlüğü paylaştığını gösterir ve :numref:`sec_mdl-test-functions-transport` yakını uzaktan hala ayırabilen karşılaştırma ölçüleri geliştirir. İkinci bir soru daha da yakında bekler. Daha önce evet/hayır sorularını sayıp bunları ikili kod sözcükleri olarak okumuştuk, ancak bunu yalnızca şaşırtıcılıkları tam sayı bit olan bir ikili kesirli kaynak için yapmıştık. :numref:`sec_mdl-coding-compression` keyfi kaynaklar için kodlar kurar ve gerçek bir sıkıştırıcının entropiye ne kadar yaklaşabileceğini sorar.

<!--en:30ac03ff-->
## Özet

<!--en:5e2d16a0-->
Bir çapraz entropi kaybı modelin veri üzerindeki ortalama şaşırtıcılığını ölçer. Hiçbir modelin düşüremeyeceği veri entropisi ile Gibbs eşitsizliği gereği hiçbir zaman negatif olmayan ve yalnızca gerçek dağılımda sıfırlanan, veriden modele doğru KL ıraksamasının toplamına ayrışır. Dolayısıyla her kayıp değeri, taze veri üzerinde yalnızca gerçek koşullu olasılıkların ulaşabileceği indirgenemez tabanına, yani girdi verildiğinde etiketin koşullu entropisine göre değerlendirilmelidir. Girdi etiketi tek türlü belirlediğinde bu taban sıfırdır; $\rho$ oranında simetrik etiket gürültüsü altında ise $H_b(\rho) + \rho \log(k-1)$ değerini alır.

<!--en:638f85df-->
Bit cinsinden sonlu bir kaynağın entropisi bir sonucu belirlemek için gereken ortalama evet/hayır sorusu sayısına (bir soru farkına kadar) eşittir ve $k$ sonuç için en fazla $\log_2 k$ olur. Hedefleri yumuşatmak optimumu kaydırır: etiket yumuşatma pozitif bir kayıp tabanıyla sonlu bir optimal logit farkı yaratırken, bilgi damıtma sıcaklık değiştikçe gradyan ölçeğini sabit tutan $\tau^2$ çarpanıyla yumuşatılmış bir öğretmeni eşleştirir. Sürekli yoğunluklarda diferansiyel entropi negatif olabilir ve ölçüm birimleriyle kayar; buna karşılık hem KL ıraksaması hem de çapraz entropinin en küçükleyicisi değişmez kalır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:fe1ed2af-->
1. **Öz-bilginin tekliği.** ● Öz-bilginin ölçek farkına kadar tek olduğunu gösterin: $(0, 1]$ üzerinde kesin azalan bir $I(p)$ fonksiyonu tüm $p_1, p_2 \in (0, 1]$ için $I(1) = 0$ ve $I(p_1 p_2) = I(p_1) + I(p_2)$ sağlıyorsa bir $c > 0$ sabiti için $I(p) = -c \log p$ olur. $t \geq 0$ için $g(t) = I(e^{-t})$ fonksiyonu üzerinden çalışın.
   :exlabel:`ex_mdl-information-theory-show-that-self-information`

<!--en:d24c9049-->
1. [code] **Etiket gürültüsü tabanı.** $k$ sınıf üzerindeki etiketler girdiden bağımsız olarak $1-\rho$ olasılıkla doğrudur, aksi durumda ise diğer $k-1$ sınıf üzerinde tekdüze dağılımlıdır.
    1. Temiz etiketin girdinin bir fonksiyonu olduğunu varsayın. Herhangi bir sınıflandırıcının anakütle çapraz entropisinin en az $H_b(\rho) + \rho\log(k-1)$ olduğunu, optimal tahminin gürültülü koşullu dağılımın kendisi olduğunu ve $1 - \rho > \rho/(k-1)$ sağlandığında optimal doğruluğun $1-\rho$ olduğunu gösterin.
    1. $k = 10$ ve $\rho = 0.05, 0.1, 0.2$ için bu tabanı hesaplayın.
    1. Bir meslektaşınız her bölünmesinde $10\%$ oranında bu tür gürültü bulunduğu bilinen 10 sınıflı bir veri kümesi üzerinde $0.40$ nat doğrulama kaybı raporluyor. Olası açıklamaları sıralayın ve tabanın bunlardan hangilerini dışladığını, hangilerini dışlamadığını belirtin.
    1. Eğitim ve test etiketlerinin $10\%$ kadarı bu şekilde değiştirilmiş Fashion-MNIST üzerinde :numref:`sec_softmax_scratch` içindeki softmax regresyonunu eğitin. Test kaybını $0.545$ ile ve test doğruluğunu $90\%$ ile karşılaştırın. Aradaki fark büyüktür. Fashion-MNIST (a) şıkkındaki hangi varsayımı ihlal eder, doğrusal modelin kendi hatası ne ekler ve gerçekten geçerli olan tabanı nasıl tahmin edebilirsiniz?
   :exlabel:`ex_mdl-information-theory-label-noise-floor`

<!--en:89192a16-->
1. **Diğer puanlama kuralları.** Bir $S(\mathbf{q}, y)$ puanlama kuralı, $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ beklenen cezası tek biçimde $\mathbf{q} = \mathbf{p}$ noktasında en küçükleniyorsa kesin uygundur. Log puanı için bu özellik Gibbs eşitsizliğidir.
    1. $S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$ ile tanımlanan beklenen Brier puanının doğru raporun beklenen Brier puanını $\|\mathbf{q} - \mathbf{p}\|^2$ kadar aştığını, dolayısıyla Brier puanının kesin uygun olduğunu gösterin :cite:`Gneiting.Raftery.2007`.
    1. $S(\mathbf{q}, y) = -q_y$ doğrusal puanı gözlenen sınıfa verilen olasılığı ödüllendirir. Beklenen cezasını hangi rapor en küçükler? Doğrusal puan uygun mudur? Etiketi $0.6$ olasılıkla sınıf $1$ ve $0.4$ olasılıkla sınıf $2$ olan bir girdi için bu puanla eğitilen bir sınıflandırıcı ne raporlar?
   :exlabel:`ex_mdl-information-theory-scoring-rule-is-strictly`

<!--en:67265319-->
1. **Belirsiz girdilerde etiket yumuşatma.** ● Etiket yumuşatma :eqref:`eq_mdl-label-smoothing-target` hedefiyle eğitim yapar.
    1. Eğitim dağılımında bir $\mathbf{x}$ girdisi $p(y \mid \mathbf{x})$ olasılıkla $y$ etiketini taşıyor. Bu girdi için beklenen yumuşatılmış kaybın $\mathbf{q}^*(\cdot \mid \mathbf{x}) = (1 - \epsilon)\,
       p(\cdot \mid \mathbf{x}) + \tfrac{\epsilon}{k}\mathbf{1}$ seçimiyle en küçüklendiğini gösterin. $\mathbf{q}^*$ üzerinden $p(\cdot \mid \mathbf{x})$ nasıl geri kazanılabilir? En küçükleyicinin bir sınıfa atayabileceği en büyük olasılık nedir?
    1. Logitleri $\mathbf{z}$ ve $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$ olan tek bir örnek için $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ kaybının $z_j$ değişkenine göre gradyanı $q_j - p^\epsilon_j$ değeridir. $\epsilon > 0$ için her durağan noktada tüm yanlış sınıf logitlerinin birbirine eşit olduğunu gösterin.
    1. One-hot hedeflerle ($\epsilon = 0$) bir yanlış sınıf logitine göre gradyan $q_j$ olur ve kaybın durağan noktası yoktur. Tek bir örneğin logitleri üzerindeki gradyan inişinin yine de iki yanlış sınıf logiti arasındaki farkı küçülttüğünü gösterin ve $q_y \to 1$ iken bu büzülmenin neden duraksadığını açıklayın. Bir ağda tüm örneklerin logitleri ortak özniteliklerden hesaplanır. Bu nedenle $\epsilon = 0$ ile yapılan eğitimden yanlış sınıf logitleri arasındaki hangi farklar sağ çıkabilir? $\epsilon > 0$ ile eğitmek bunları neden ortadan kaldırır?
    1. :citet:`Muller.Kornblith.Hinton.2019`, etiket yumuşatmayla eğitilen öğretmenlerin :eqref:`eq_mdl-distill-loss` damıtma kaybı altında daha zayıf öğrenciler ürettiğini gözlemler. Bu gözlemi (b) ve (c) şıklarının sonuçlarıyla açıklayın.
   :exlabel:`ex_mdl-information-theory-label-smoothing`

<!--en:720a9793-->
1. [code] **Yüksek sıcaklıkta damıtma.** ● :citet:`Hinton.Vinyals.Dean.2015` makalelerinin Bölüm 2.1 kısmında yüksek sıcaklıkta damıtmanın sıfır ortalamalı logitleri karesel hatayla eşleştirmeye indirgendiğini belirtir.
    1. $\sum_j p_j u_j = 0$ olacak biçimde $q_j = p_j(1 + u_j)$ yazın ve $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) = -\sum_j p_j \log(1 + u_j)$ ifadesini ikinci mertebeye kadar açarak şunu elde edin:

       $$
       D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) =
       \frac{1}{2}\sum_j \frac{(q_j - p_j)^2}{p_j}
       + O\big(\|\mathbf{q} - \mathbf{p}\|^3\big).
       $$

       Bu açılımı :numref:`subsec_mdl-distillation` içindeki büyük-$\tau$ için $\mathrm{softmax}(\mathbf{z}/\tau)$ yaklaşıklığıyla birleştirerek $\tau \to \infty$ iken şunu gösterin:

       $$
       \tau^2 D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\big)
       \to \frac{1}{2k} \sum_{j=1}^k
       \Big(\big(z^{\textrm{stu}}_j - \bar z^{\textrm{stu}}\big)
       - \big(z^{\textrm{tea}}_j - \bar z^{\textrm{tea}}\big)\Big)^2.
       $$

    1. :numref:`subsec_mdl-distillation` içindeki `z_tea` $= (5, 2, -1)$ ve `z_stu` $= (3, 3, 0)$ logitleriyle $\tau = 1, 2, 5, 10, 100$ için $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ değerini hesaplayın ve limitle karşılaştırın.
    1. Düşük sıcaklıkta hangi öğretmen logitlerinin kayıp üzerinde neredeyse hiç etkisi yoktur? :citet:`Hinton.Vinyals.Dean.2015` bunun hem bir üstünlük hem de bir sakınca olabileceğini savunur. Öğretmenin kendi çapraz entropi eğitiminin bu logitlere ne yaptığına dayanarak her iki taraf için birer argüman verin.
   :exlabel:`ex_mdl-information-theory-distillation-high-temperature`

<!--en:bd46fede-->
1. [code] **Diferansiyel entropi karşısında nicemlenmiş entropi.** $X$ değişkeninin yoğunluğu $p$ olsun ve $X_\Delta$, hangi $[i\Delta, (i+1)\Delta)$ hücresinin $X$ değerini içerdiğini kaydetsin.
    1. $p$ sürekli olduğunda ve $p$ ile $p \log p$ Riemann anlamında integrallenebilir olduğunda $\Delta \to 0$ iken $H(X_\Delta) + \log \Delta \to h(X)$ yakınsamasını gösterin. İntegraller için ortalama değer teoremi uyarınca hücre içindeki bir $x_i$ noktası için $P(X_\Delta = i) = p(x_i)\Delta$ yazın.
    1. $\Delta = \tfrac18$ ile $[0, 1]$ üzerindeki tekdüze yoğunluk için limiti elle doğrulayın. $\Delta = 0.3$ gibi $1$ sayısını tam bölmeyen bir hücre genişliğinde ne olur?
    1. Hücre olasılıkları için Gauss dağılım fonksiyonunu kullanarak $\Delta = 0.5, 0.1, 0.01$ ile $X \sim \mathcal{N}(0, 1)$ için $H(X_\Delta) + \log \Delta$ toplamını sayısal olarak hesaplayın ve $h = \tfrac12\log(2\pi e) \approx 1.4189$ nat değeriyle karşılaştırın. ($\Delta = 0.5$ değerinde $1.4292$ bulmalısınız.)
    1. $\Delta \to 0$ iken $H(X_\Delta)$ neden tek başına ıraksar? Bir regresyon hedefi $\Delta$ genişlikli hücrelere kutulanıyor ve bir softmax sınıflandırıcısıyla tahmin ediliyor. Kaybı en iyi durumda hangi büyüklüğe yaklaşır ve sürekli bir modelin negatif log-yoğunluğuyla karşılaştırılabilmesi için buna ne eklenmelidir?
   :exlabel:`ex_mdl-information-theory-quantized-entropy`

<!--en:9851aa0d-->
1. **Gauss KL ıraksaması.** $P = \mathcal{N}(\mu_1, \sigma_1^2)$ olsun.
    1. $\mathbb{E}_{x\sim P}[\log p(x) - \log q(x)]$ beklentisini açıkça yazıp $\mathbb{E}_{x \sim P}[x] = \mu_1$ ve $\mathbb{E}_{x\sim P}[(x-\mu_1)^2] = \sigma_1^2$ özelliklerini kullanarak :eqref:`eq_mdl-gaussian_kl` kapalı formunu türetin.
    1. $Q$ dağılımının ortalaması $\mu_1 + \delta$ ve standart sapması $\sigma_1 e^{\eta}$ olsun. Hem $D_{\textrm{KL}}(P\|Q)$ hem de $D_{\textrm{KL}}(Q\|P)$ ifadelerini $\delta$ ve $\eta$ cinsinden ikinci mertebeye kadar açın. İki yön ilk kez hangi mertebede farklılaşır?
    1. $P = \mathcal{N}(0, 1)$ ve $Q = \mathcal{N}(0, 4)$ için ikinci mertebe yaklaşıklığı hesaplayın ve iki yönün $0.318$ ile $0.807$ nat olan tam değerleriyle karşılaştırın.
   :exlabel:`ex_mdl-information-theory-gaussian-kl`

<!--en:ad8edede-->
1. **Bir Gauss modelinin fazlalık kaybı.** Bir regresyon modeli, yoğunluğu $P$ olan, $\mu$ ortalamalı, $\sigma^2$ varyanslı ve sonlu diferansiyel entropili bir hedef için $\mathcal{N}(m, s^2)$ Gauss dağılımını raporluyor.
    1. $\textrm{CE}(P, \mathcal{N}(m, s^2))$ değerinin en küçük değerini $m = \mu$ ve $s^2 = \sigma^2$ noktasında aldığını ve bu en iyi Gauss modelinin $h(P)$ tabanını, $\varphi$ yoğunluğu $\mathcal{N}(\mu, \sigma^2)$ dağılımına ait olmak üzere $D_{\textrm{KL}}(P\|\varphi) = h(\varphi) - h(P)$ kadar aştığını gösterin.
    1. Varyansı $a^2/12$ olan $[0, a]$ üzerindeki tekdüze yoğunluk için ve varyansı $2b^2$, diferansiyel entropisi $1 + \log(2b)$ olan $\tfrac{1}{2b} e^{-|x|/b}$ Laplace yoğunluğu için bu fazlalığı hesaplayın. (Yaklaşık $0.176$ ve $0.072$ nat bulmalısınız.)
    1. Her iki yanıt da $a$ veya $b$ ölçeğine bağlı değildir. Hesaplama yapmadan, :numref:`subsec_mdl-differential-entropy` içinde birim değişimi hakkında söylenenlerden yola çıkarak nedenini açıklayın.
    1. Verilen bir varyans için en büyük entropiye Gauss dağılımı sahiptir, dolayısıyla hiçbir yoğunluğun tabanı daha yüksek değildir. Peki en büyük bir fazlalık da var mıdır? $\mu \pm \sigma$ iki noktasının yakınında yoğunlaşan yoğunlukları düşünün. Yanıtınız iyi ayrılmış iki modlu bir hedef için kurulan Gauss modeli hakkında ne söyler?
   :exlabel:`ex_mdl-information-theory-gaussian-excess`

<!--en:0846e3a3-->
[Tartışmalar](https://d2l.discourse.group/t/1104)

<!--en:231af68f-->
Entropi, Çapraz Entropi ve KL Iraksaması<br>**öz-bilgi · Shannon entropisi · Gibbs eşitsizliği · indirgenemez kayıp · etiket yumuşatma · damıtma**

<!--en:2747c0b4-->
::: {.slide title="Kayıp Eğrisindeki Sayılar Gerçekte Ne Anlama Gelir?"}

<!--en:d0ab186a-->
[Motivasyon ve Temel Soru]{.kicker}

<!--en:bf6b1c51-->
- **Eğitilmemiş 10 sınıflı taban çizgisi ($\ln 10 \approx 2.30$ nat):** Tekdüze tahmin ($q_j = 1/10$) örnek başına $2.30$ nat şaşkınlık doğurur.

<!--en:31b00edb-->
- **Temiz ve gürültülü tabanlar ($0$ karşısında $0.545$ nat):** Temiz deterministik etiketlerin tabanı $0$ iken $10\%$ simetrik etiket gürültüsü indirgenemez bir $H(Y \mid X) = 0.545$ nat tabanı yaratır.

<!--en:b1547b3b-->
- **Platoları tanılama:** $0.60$ nattaki bir plato temiz etiketlerde zayıftır, ancak $10\%$ etiket gürültüsü altında Bayes optimal değerinin $0.055$ nat yakınındadır.

<!--en:214ee31a-->
::: {.slide title="Öz-Bilgi Olay Şaşırtıcılığını Nicelleştirir"}

<!--en:ea40a500-->
[Öz-Bilgi]{.kicker}

<!--en:153b9b66-->
$p(x)$ olasılıklı bir $x$ sonucunu gözlemleyerek ne kadar bilgi kazanırız?

<!--en:352711ee-->
- **Shannon'ın üç koşulu:**
  1. Kesin bir olay ($p = 1$) sıfır şaşkınlık taşır: $I(1) = 0$.
  2. Daha nadir olaylar kesin olarak daha fazla şaşkınlık taşır: $I(p)$ değeri $p$ ile azalır.
  3. Bağımsız olayların şaşkınlığı toplamsaldır: $I(p_1 p_2) = I(p_1) + I(p_2)$.

<!--en:7b8c6f2f-->
- **Tek matematiksel çözüm:** Ölçek seçimi (logaritma tabanı) farkına kadar bu aksiyomları sağlayan tek fonksiyon **öz-bilgidir** (ya da *şaşırtıcılık*):
  $$I(x) = -\log p(x)$$

<!--en:c4e40c65-->
- **Birimler:** $e$ tabanı bilgiyi **nat** cinsinden, $2$ tabanı ise **bit** cinsinden ölçer ($1\text{ bit} = \ln 2 \approx 0.693\text{ nats}$).

<!--en:4982250d-->
::: {.slide title="Ölçekler Boyunca Şaşırtıcılık Hesabı: 52! Kart"}

<!--en:76cb8e63-->
[Uygulamada Öz-Bilgi]{.kicker}

<!--en:8af76847-->
Şaşırtıcılık, sayısal taşma yaşamadan tekil yazı-tura atışlarından devasa kombinatoryal uzaylara logaritmik olarak ölçeklenir:

<!--en:78135b6e-->
| Karıştırılmış bir desteden gözlem | Olasılık $p(x)$ | Nat cinsinden şaşırtıcılık ($-\ln p$) | Bit cinsinden şaşırtıcılık ($-\log_2 p$) |

<!--en:ea9e5a05-->
| "Bir kart görüyorum", kesin olay | $1$ | $0.00$ | $0.00$ |

<!--en:1bf22cbf-->
| "Bir kupa görüyorum", 4 renkten 1'i | $1/4$ | $\ln 4 \approx 1.39$ | $2.00$ |

<!--en:6a4cd7d0-->
| "Maça üçlüsü", 52 karttan 1'i | $1/52$ | $\ln 52 \approx 3.95$ | $5.70$ |

<!--en:26a23c69-->
| 52 kartlık destenin tam sıralaması | $1/52!$ | $\ln \Gamma(53) \approx 156.36$ | $225.58$ |

<!--en:b46e4dba-->
::: {.slide title="Shannon Entropisi Beklenen Öz-Bilgidir"}

<!--en:423e0ace-->
[Ayrık Entropi]{.kicker}

<!--en:6b02d1b8-->
$p_i$ olasılıklı ayrık bir $X \sim P$ rastgele değişkeni için **Shannon entropisi** beklenen şaşırtıcılıktır:

<!--en:269bc5a8-->
- **Sıfır olasılık kuralı ($0\log 0 = 0$):** İmkânsız olaylar beklenen şaşkınlığa sıfır katkı yapar.

<!--en:15ad163d-->
- **Aralık ve değişmezlik:** $0 \le H(P) \le \log k$ (ancak ve ancak deterministikse $0$, tekdüzeyse $\log k$); sonuç değerlerine değil yalnızca $\mathbf{p}$ vektörüne bağlıdır.

<!--en:c92fdd5a-->
::: {.slide title="İşlemsel Anlam: Optimal Evet/Hayır Soruları"}

<!--en:b6e6576d-->
[Entropi ve İkili Kodlar]{.kicker}

<!--en:3ba89a05-->
Sonlu bir küme üzerinde bit cinsinden $H_2(P)$, optimal bir stratejinin bir sonucu belirlemek için ihtiyaç duyduğu ortalama evet/hayır sorusu sayısını sayar:

<!--en:1c681f23-->
- **İkili kesirli kaynak:** Dört sembol $\{a, b, c, d\}$ üzerinde şaşırtıcılıkları $(1, 2, 3, 3)$ bit olan $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$ dağılımını alın.

<!--en:7f743b89-->
- **Uyarlamalı soru sorma stratejisi:** Önce *"Sonuç $a$ mı?"* diye sorun (zamanın $50\%$ kadarında oyunu $1$ soruda çözer), ardından *"Sonuç $b$ mi?"*, sonra *"Sonuç $c$ mi?"* (`1`, `01`, `001`, `000` kod sözcüklerini üretir):
  $$\mathbb{E}[\text{questions}] = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac18 \cdot 3 + \tfrac18 \cdot 3 = 1.75\text{ bits} = H_2(P)$$

<!--en:fbbbc818-->
::: {.slide title="Bileşik Entropi, Koşullu Entropi ve Zincir Kuralı"}

<!--en:a3dae932-->
[Çiftler ve Diziler]{.kicker}

<!--en:e267c4e6-->
$\log p(x, y) = \log p(x) + \log p(y \mid x)$ olduğundan beklenti almak ortak belirsizliği toplamsal olarak ayrıştırır:

<!--en:17e36b1d-->
- **Otoregresif dizi zincir kuralı:** $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$.

<!--en:89cf9a72-->
- **İkili kesirli sağlama:** *"Sonuç $a$ mı?"* sorusu $H_2(X) = 1.00$ bit kullanır ve geriye $H_2(Y \mid X) = \tfrac12(0) + \tfrac12(1.5) = 0.75$ bit bırakarak toplamda $1.75$ bit verir.

<!--en:3184a07a-->
::: {.slide title="İkili Entropi ve Tekdüze Üst Sınır"}

<!--en:f9b6fa37-->
[Maksimum Ayrık Entropi]{.kicker}

<!--en:d9f7276e-->
$k$ sonuç üzerindeki ayrık bir rastgele değişken en fazla ne kadar belirsiz olabilir?

<!--en:b446d1c2-->
- **İkili entropi fonksiyonu:** Tura olasılığı $p \in [0, 1]$ olan bir Bernoulli parası için:
  $$H_b(p) = -p \log p - (1-p)\log(1-p)$$

<!--en:a7152e61-->
- **Kesin içbükeylik ve tepe noktası:** $H_b(p)$ deterministik $p \in \{0, 1\}$ uç noktalarında sıfırlanır ve tek tepe noktasına $p = \tfrac12$ adil parasında, $H_b(\tfrac12) = \ln 2 \approx 0.693$ nat ($1$ bit) değerinde ulaşır.

<!--en:08faf7e5-->
- **Genel $k$ sonuçlu tavan:** $k$ sonuç üzerindeki her $P$ dağılımı $H(P) \le \log k$ sağlar ve eşitlik ancak ve ancak $P$ tekdüze olduğunda ($p_i = 1/k$) gerçekleşir.

<!--en:36d8d4ed-->
::: {.slide title="KL Iraksaması Ortalama Fazladan Şaşırtıcılığı Ölçer"}

<!--en:09699190-->
[Kullback-Leibler Iraksaması]{.kicker}

<!--en:1f496139-->
Verilerin gerçek $P$ dağılımından çekildiğini ama olasılıkları bir $Q$ modeliyle değerlendirdiğimizi varsayalım. **KL ıraksaması** (ya da *göreli entropi*) $P$ altındaki fazladan şaşırtıcılığımızın ortalamasını alır:

<!--en:26c4dd28-->
- **Bit cinsinden işlemsel anlam:** $D_{\textrm{KL}}^{(2)}(P \| Q)$, sonuçlar gerçekte $P$ dağılımını izlerken soru sorma stratejisini $Q$ için tasarlamanın yol açtığı sembol başına beklenen *fazladan* evet/hayır sorusu sayısıdır.

<!--en:ec1ea8fa-->
- **Örnek çift üzerinde açık hesap:** $P = (0.6, 0.3, 0.1)$ ve $Q = (0.2, 0.5, 0.3)$ için:
  $$D_{\textrm{KL}}(P \| Q) = 0.6 \ln\frac{0.6}{0.2} + 0.3 \ln\frac{0.3}{0.5} + 0.1 \ln\frac{0.1}{0.3} = 0.659 - 0.153 - 0.110 = 0.396\text{ nats}$$

<!--en:132a9c8a-->
- **Doğal asimetri:** Gerçek dağılım ile modelin rollerini ters çevirmek $D_{\textrm{KL}}(Q \| P) = 0.365\text{ nats} \neq D_{\textrm{KL}}(P \| Q)$ verir.

<!--en:309abea8-->
::: {.slide title="KL Asimetrisi ve Sıfır Olasılık Cezası"}

<!--en:2889fd05-->
[Kodda KL Iraksaması]{.kicker}

<!--en:d3ce88e9-->
$p(x) > 0$ olan yerde $q'(x) = 0$ ise $-\log q'(x)$ şaşırtıcılığı sonsuzdur ve $D_{\textrm{KL}}(P \| Q') = +\infty$ olur:

<!--en:b27a8d8d-->
**Softmax Neden Asla Sıfır Çıktısı Vermez:** Tüm sonlu $z_j$ logitleri için $e^{z_j} > 0$ olduğundan bir softmax sınıflandırıcısı her yerde $q_j > 0$ garanti eder ve sonsuz KL kaybından kaçınır.

<!--en:6ccb87ee-->
::: {.slide title="Gibbs Eşitsizliği: Hiçbir Model Gerçeği Geçemez"}

<!--en:2a08e6cc-->
[Temel Teorem]{.kicker}

<!--en:47c40450-->
Herhangi iki $P$ ve $Q$ dağılımı için **Gibbs eşitsizliği**, eşitlik ancak ve ancak $P = Q$ olduğunda sağlanmak üzere $D_{\textrm{KL}}(P \| Q) \ge 0$ olduğunu söyler:

<!--en:7c4015cb-->
- **Jensen adımı:** Kesin içbükey $\log$ fonksiyonu $-\mathbb{E}_P[\log(q/p)] \ge -\log\mathbb{E}_P[q/p] = -\log Q(\textrm{supp}\,P) \ge 0$ sınırını verir.

<!--en:96b1bc61-->
- **Eşitlik belgesi:** Kesin içbükeylik $\textrm{supp}\,P$ boyunca $q(x)/p(x) = 1$ olmasını zorunlu kılar, dolayısıyla $P = Q$ çıkar.

<!--en:e950ac5b-->
::: {.slide title="Gibbs Eşitsizliğinin İki Doğrudan Sonucu"}

<!--en:db351716-->
[Tekdüze Sınır ve Koşullandırma]{.kicker}

<!--en:cf547a8c-->
Gibbs eşitsizliği entropinin iki temel özelliğini birer satırda çözer:

<!--en:3c783b04-->
- **1. Tekdüze dağılım ayrık entropiyi en büyükler ($H(P) \le \log k$):**
  $k$ sonuç üzerindeki herhangi bir $P$ dağılımını $U = (1/k, \ldots, 1/k)$ tekdüze dağılımıyla karşılaştırın:
  $$0 \le D_{\textrm{KL}}(P \| U) = \sum_{i=1}^k p_i \log\frac{p_i}{1/k} = \log k - H(P) \implies H(P) \le \log k$$

<!--en:8bb3fb03-->
- **2. Koşullandırma ortalama anlamda entropiyi asla artırmaz ($H(Y \mid X) \le H(Y)$):**
  $p_{X,Y}$ bileşik dağılımını marjinallerin bağımsız çarpımı olan $p_X p_Y$ ile karşılaştırın:
  $$H(Y) - H(Y \mid X) = \mathbb{E}_{p_{X,Y}}\!\left[\log\frac{p(x, y)}{p(x)p(y)}\right] = D_{\textrm{KL}}(p_{X,Y} \,\|\, p_X p_Y) \ge 0$$
  *(Not: Nadir bir $X=1$ göstergesinin normalde deterministik olan bir paranın adil olduğunu açığa çıkarmasında olduğu gibi tek bir $X = x$ gerçekleşmesi yine de $H(Y \mid X = x) > H(Y)$ verebilir.)*

<!--en:4387eed4-->
::: {.slide title="Çapraz Entropi Entropi Artı KL Toplamına Ayrışır"}

<!--en:0b7af27d-->
[Kayıp Ayrışımı]{.kicker}

<!--en:76c7f62f-->
$P$'den $Q$ modeline **çapraz entropi**, $P$'den çekilen veriler üzerinde $Q$ modelinin yaşadığı ortalama şaşırtıcılıktır:

<!--en:f0122dde-->
- **Tam toplamsal ayrışım:** $\textrm{CE}(P, Q) = -\mathbb{E}_P[\log q(x)]$ içinde $\log p(x)$ ekleyip çıkarmak şu ifadeyi verir:
  $$\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$$

<!--en:23de2e96-->
- **MLE neden KL'yi en küçükler:** $H(P)$ veri entropisi $\boldsymbol{\theta}$ model parametrelerine bağlı olmadığından $\textrm{CE}(P, Q_{\boldsymbol{\theta}})$ değerini en küçüklemek $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ değerini en küçüklemekle özdeştir.

<!--en:13897af5-->
- **Örnek dağılımlar:** $(P, Q)$ üzerinde $1.294 = 0.898 + 0.396$ nat; ikili kesirli kaynak ile tekdüze $U$ üzerinde $2.00 = 1.75 + 0.25$ bit.

<!--en:36ed8790-->
::: {.slide title="One-Hot Sınıflandırma ve Kararlı Log-Softmax"}

<!--en:2ea46926-->
[Gözetimli Sınıflandırma Kaybı]{.kicker}

<!--en:1014f8e1-->
$k$ sınıflı sınıflandırmada genel çapraz entropi formülü eğitim kaybımıza nasıl dönüşür?

<!--en:ebf33364-->
- **Tek örnek kaybı:** Kaydedilen bir $y \in \{1, \ldots, k\}$ etiketi için deneysel hedef one-hot $\mathbf{e}_y$ vektörüdür; dolayısıyla $\textrm{CE}(\mathbf{e}_y, \mathbf{q}) = -\sum_{j=1}^k \mathbf{1}(j = y)\log q_j = -\log q_y$ olur.

<!--en:412b6af3-->
- **Veri kümesi deneysel NLL değeri:** $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ biçimindeki $n$ eğitim örneği üzerinden ortalama almak şu kaybı verir:
  $$\mathcal{L}_{\textrm{CE}} = -\frac{1}{n}\sum_{i=1}^n \log q_{i, y_i}$$

<!--en:13badb2c-->
- **LogSumExp ile sayısal kararlılık:** Önce $q_j = e^{z_j}/\sum_\ell e^{z_\ell}$ oluşturmak büyük logitlerde üst taşmaya, negatif logitlerde ise $\log 0 = -\infty$ alt taşmasına yol açar. Çerçeveler doğrudan log-uzayında $m = \max_\ell z_\ell$ kadar kaydırma yapar:
  $$\log q_y = (z_y - m) - \log \sum_{\ell=1}^k e^{z_\ell - m}$$

<!--en:94d3803f-->
::: {.slide title="İndirgenemez Sınıflandırma Kaybı Tabanı"}

<!--en:e64ac5df-->
[Anakütle Kaybı Ayrışımı]{.kicker}

<!--en:6090a944-->
Taze $(\mathbf{x}, y) \sim P$ test örnekleri üzerinde anakütle çapraz entropisi, koşullu etiket entropisi artı beklenen KL toplamına ayrılır:

<!--en:452e0aa6-->
- **Tek küresel optimum:** $H(Y \mid X)$ değerine ancak ve ancak hemen her yerde $q(\cdot \mid \mathbf{x}) = p(\cdot \mid \mathbf{x})$ olduğunda ulaşır.

<!--en:6db37113-->
- **Simetrik gürültü tabanı ($\rho$ oranı, $k$ sınıf):** $H(Y \mid X) = H_b(\rho) + \rho\log(k - 1)$.

<!--en:adfa136f-->
::: {.slide title="Simetrik Etiket Gürültüsü ve Aşırı Özgüven Maliyeti"}

<!--en:a1ecbdd8-->
[Çözümlü Örnek: %10 Etiket Gürültüsü]{.kicker}

<!--en:55195f9c-->
$k = 10$ sınıf ve $\rho = 0.1$ etiket gürültüsüyle taban $H_b(0.1) + 0.1 \ln 9 = 0.325 + 0.220 = 0.545$ nattır. Bu gürültülü test dağılımı üzerinde üç tahmin ediciyi karşılaştırın:

<!--en:d99dbb04-->
**Aşırı Özgüven Neden Zarar Verir:** Temiz sınıfa $0.99$ tahmin eden bir sınıflandırıcı mümkün olan en yüksek $90\%$ doğruluğa ulaşır, ancak ters dönen her $10\%$ etiket $-\ln(0.01/9) = 6.80$ nat şaşkınlık yarattığı için $0.689$ nat kayba uğrar.

<!--en:da17232c-->
::: {.slide title="Kesin Uygun Puanlama Kuralları ve Kalibrasyon"}

<!--en:20e5bbeb-->
[Karar Teorisi ve Kalibrasyon]{.kicker}

<!--en:24b153a2-->
- **Kesin uygun puanlama kuralı:** Beklenen puanı $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ tek biçimde $\mathbf{q} = \mathbf{p}$ raporlanarak en küçüklenen (böylece kalibre olasılıkları garanti eden) bir $S(\mathbf{q}, y)$ cezasıdır.

<!--en:450a208e-->
- **Log puanı ($-\log q_y$):** Gerçek dağılım üzerindeki fazlalığı $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) \ge 0$ olur; $q_y \to 0$ iken ıraksayarak özgüvenli hataları ağır cezalandırır.

<!--en:f643e758-->
- **Brier puanı ($\sum_j(q_j - \mathbf{1}_{j=y})^2$):** Gerçek dağılım üzerindeki fazlalığı $\|\mathbf{q} - \mathbf{p}\|_2^2 \ge 0$ olur; $q_y = 0$ olduğunda bile $2$ ile üstten sınırlıdır.

<!--en:be2d474a-->
::: {.slide title="Etiket Yumuşatma Sonlu Optimal Fark Yaratır"}

<!--en:a1a64269-->
[Yumuşatılmış Hedefler]{.kicker}

<!--en:4887a82b-->
One-hot hedeflerle ($\mathbf{e}_y$) $q_y = 1$ değerine ulaşmak sonsuz bir $z_y - z_j \to \infty$ logit farkı gerektirir ve sınırsız ağırlık büyümesi ile aşırı özgüvene yol açar. **Etiket yumuşatma**, $\mathbf{e}_y$ vektörünü $\epsilon \in (0, 1)$ tekdüze kütlesiyle karıştırır:

<!--en:d89249ab-->
- **Sonlu optimal logit farkı:** $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ değerini en küçüklemek $q_y = 1 - \epsilon + \epsilon/k$ ve $q_j = \epsilon/k$ ($j \neq y$) atar; softmax buna sonlu bir farkta ulaşır:
  $$z_y - z_j = \log\frac{1 - \epsilon + \epsilon/k}{\epsilon/k} = \log\!\left(1 + \frac{k(1 - \epsilon)}{\epsilon}\right)$$

<!--en:a768790a-->
- **Somut sayılar ($k = 10, \epsilon = 0.1$):** Optimal logit farkı $\ln 91 \approx 4.51$ olur, tahmin edilen en yüksek olasılık $0.91$ ile sınırlanır ve eğitim kaybı $0$ yerine $H(\mathbf{p}^\epsilon) = 0.500$ natta düzleşir.

<!--en:b35c6005-->
::: {.slide title="One-Hot ve Yumuşatılmış Hedefler Altında Logit Sürüklenmesi"}

<!--en:1edfba85-->
[Gradyan Dinamiği]{.kicker}

<!--en:2d529053-->
Tek bir örnek üzerinde gradyan inişi altında ($\nabla_{\mathbf{z}} \textrm{CE} = \mathbf{q} - \mathbf{p}^\epsilon$), one-hot bir hedef ($\epsilon = 0$) her adımda $g_t$ logit farkını $\approx k e^{-g_t}$ kadar açarak $g_t \approx \ln(kt)$ logaritmik sürüklenmesine yol açarken, $\epsilon = 0.1$ farkı $\ln 91 = 4.51$ değerinde durdurur:

<!--en:4d8f3e7d-->
::: {.slide title="Bilgi Damıtma ve Sıcaklık Ölçeklemesi"}

<!--en:20e325c8-->
[Öğretmen-Öğrenci Damıtması]{.kicker}

<!--en:aeb207dd-->
**Bilgi damıtmada** kompakt bir $\mathbf{z}^{\textrm{stu}}$ öğrenci ağı, her iki dağılımı $\tau > 0$ sıcaklığıyla yumuşatarak öğretmenin yanlış sınıf olasılıklarındaki örtük bilgiyi eşleştirmek üzere eğitilir:

<!--en:a6111841-->
- **Neden $\tau^2$ ile çarpılır?** Ölçeklenmemiş $D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ kaybının $z_j^{\textrm{stu}}$ öğrenci logitine göre gradyanı $\frac{1}{\tau}(q_j^{(\tau)} - p_j^{(\tau)})$ değeridir.

<!--en:719c4e82-->
- **Yüksek sıcaklık Taylor açılımı ($\tau \gg 1$):** $\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \frac{1}{k}(1 + \frac{z_j - \bar{z}}{\tau})$ açılımı olasılık farkının $1/\tau$ gibi küçüldüğünü, dolayısıyla ölçeklenmemiş gradyanın $1/\tau^2$ hızıyla sönümlendiğini gösterir:
  $$\frac{\partial}{\partial z_j^{\textrm{stu}}} D_{\textrm{KL}}\!\left(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\right) \approx \frac{1}{k\tau^2}\Big(\big(z_j^{\textrm{stu}} - \bar{z}^{\textrm{stu}}\big) - \big(z_j^{\textrm{tea}} - \bar{z}^{\textrm{tea}}\big)\Big)$$

<!--en:e2f2149f-->
::: {.slide title="Kodda τ² Gradyan Ölçeklemesinin Doğrulanması"}

<!--en:8d8183a3-->
[Damıtma Sayısal Analizi]{.kicker}

<!--en:ec627a5b-->
$\tau^2$ çarpanı olmadan $\tau$ sıcaklığını $1$ değerinden $20$ değerine çıkarmak damıtma gradyan normunu $300\times$ küçültür ($0.64$ düzeyinden $0.0021$ düzeyine); $\tau^2$ ile çarpmak gradyan büyüklüğünü sıfır ortalamalı logit eşleştirme limitinin yakınında sabit tutar:

<!--en:40154215-->
::: {.slide title="Diferansiyel Entropi Koordinat Birimleriyle Kayar"}

<!--en:005cc84b-->
[Sürekli Rastgele Değişkenler]{.kicker}

<!--en:87af9b7f-->
Yoğunluğu $p(x)$ olan sürekli bir $X$ rastgele değişkeni için **diferansiyel entropi** $h(X) = -\int p(x)\log p(x)\,dx$ integralidir. Ayrık $H(X)$ entropisinin aksine diferansiyel entropi ne negatif olmayandır ne de ölçek değişmezdir:

<!--en:61995073-->
- **Negatif değerler ve birim duyarlılığı:** $X \sim \mathrm{Unif}[0, a]$ için $p(x) = 1/a$ yoğunluğu $h(X) = \log a$ verir. $a = \tfrac12\text{ m}$ iken $h(X) = -\ln 2 \approx -0.693$ nat çıkar; aynı uzunluğu santimetre cinsinden kaydetmek ($a = 50\text{ cm}$) $\ln 100 \approx 4.61$ nat ekler.

<!--en:b41ed89e-->
- **Değişken değiştirme yasası:** Herhangi bir düzgün bire bir örten $\mathbf{y} = g(\mathbf{x})$ dönüşümü altında Jacobi determinantı $h$ değerini kaydırır:
  $$h(g(\mathbf{X})) = h(\mathbf{X}) + \mathbb{E}\big[\log |\det Dg(\mathbf{X})|\big]$$

<!--en:5d73723f-->
- **Nicemleme limiti ve KL değişmezliği:** $X$ değişkenini $\Delta$ genişlikli hücrelere kutulamak $\Delta \to 0$ iken $H(X_\Delta) + \log \Delta \to h(X)$ verir. $D_{\textrm{KL}}(P \| Q) = \int p(x)\log\frac{p(x)}{q(x)}\,dx$ içinde Jacobi çarpanları $p/q$ oranında sadeleşir; dolayısıyla **KL ıraksaması koordinat yeniden ölçeklemesine karşı bütünüyle değişmezdir**.

<!--en:0bf88c1c-->
::: {.slide title="Tek Değişkenli Gauss Dağılımları Arasında KL Iraksaması"}

<!--en:abb8289b-->
[Kapalı Form ve Kuyruk Asimetrisi]{.kicker}

<!--en:3442f48a-->
İki Gauss dağılımı olan $P = \mathcal{N}(\mu_1, \sigma_1^2)$ ve $Q = \mathcal{N}(\mu_2, \sigma_2^2)$ karşılaştırıldığında tam bir kapalı form elde edilir:

<!--en:b4b97bcb-->
- **Tam Gauss KL formülü:**
  $$D_{\textrm{KL}}(P \| Q) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}$$

<!--en:8b5e1fef-->
- **Geniş model ve dar veri:** $D_{\textrm{KL}}(\mathcal{N}(0, 1) \| \mathcal{N}(0, 4)) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$ nat.

<!--en:9c3ee9ef-->
- **Dar model ve geniş veri:** $D_{\textrm{KL}}(\mathcal{N}(0, 4) \| \mathcal{N}(0, 1)) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ nat ($|x| > 1.36$ için ağır kuyruk şaşırtıcılığı nedeniyle $2.5\times$ daha büyüktür).

<!--en:af8b22e8-->
::: {.slide title="Monte Carlo KL Tahmini ve Maksimum Entropi"}

<!--en:0c49d67f-->
[Örnekleme Varyansı ve Gauss Optimalliği]{.kicker}

<!--en:1ecd928f-->
$n = 2 \times 10^5$ örneklemden $D_{\textrm{KL}}(P \| Q)$ değerini tahmin etmek, ıraksama seyrek kuyruklarda yaşadığı için geniş Gauss dağılımından örneklerken $4\times$ daha gürültülüdür (eşit hassasiyet için $16\times$ daha fazla örnek gerekir):

<!--en:e599512c-->
**Gauss Maksimum Entropi Teoremi:** $-\log \varphi(x) = \tfrac12\log(2\pi\sigma^2) + \frac{(x-\mu)^2}{2\sigma^2}$ Gauss şaşırtıcılığı karesel olduğundan, $\mu$ ortalamalı ve $\sigma^2$ varyanslı *her* $P$ yoğunluğu için $\textrm{CE}(P, \varphi) = \tfrac12\log(2\pi e\sigma^2) = h(\varphi)$ olur. Dolayısıyla eşitlik ancak ve ancak $P = \mathcal{N}(\mu, \sigma^2)$ olduğunda sağlanmak üzere $h(P) = h(\varphi) - D_{\textrm{KL}}(P \| \varphi) \le \tfrac12\log(2\pi e\sigma^2)$ elde edilir.

<!--en:6d441018-->
::: {.slide title="Kavram Kontrolü: Entropi, Gürültü Tabanları ve Birimler"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:8a68ba3a-->
Aşağıdaki üç tanılayıcı hesaplamayı yapın:

<!--en:75723d69-->
1. **Eğitilmemiş taban çizgisi:** Yeni ilklenmiş tekdüze bir sınıflandırıcı $3$ sınıfta nat cinsinden ve $10$ sınıfta bit cinsinden hangi çapraz entropi kaybını raporlar?

<!--en:5bbf3a9e-->
2. **Kuşkulu doğrulama kaybı:** Her bölünmesinde $20\%$ simetrik etiket gürültüsü bulunan 10 sınıflı bir veri kümesinde indirgenemez anakütle kaybı tabanı nedir? Bir meslektaşınız $0.40$ nat doğrulama kaybı raporlarsa ne sonuca varmanız gerekir?

<!--en:47905f59-->
3. **Sürekli hedefleri yeniden ölçeklemek:** Yetişkin boy uzunlukları yaklaşık $\sigma = 0.07\text{ m}$ standart sapmalı bir Gauss dağılımına sahiptir. Boylar santimetreye çevrildiğinde $h(X)$ diferansiyel entropisine ve $D_{\textrm{KL}}(P \| Q)$ değerine ne olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:570cf6c8-->
1. **Eğitilmemiş taban çizgisi:** $3$ sınıf için $\ln 3 \approx 1.10\text{ nats}$; $10$ sınıf için $\log_2 10 = \frac{\ln 10}{\ln 2} \approx 3.32\text{ bits}$ ($2.30\text{ nats}$).

<!--en:2b8467bc-->
2. **Gürültü tabanı:** $H_b(0.2) + 0.2\ln 9 = 0.500 + 0.439 = 0.940\text{ nats}$ (en yüksek doğruluk $80\%$). $0.40 < 0.940$ düzeyindeki bir doğrulama kaybı daha iyi bir modelden gelemez; veri sızıntısına ya da temizlenmiş doğrulama etiketlerine işaret eder.

<!--en:727f5886-->
3. **Birimler:** Metre cinsinden $h = \tfrac12\ln(2\pi e) + \ln 0.07 = 1.42 - 2.66 = -1.24\text{ nats}$. Santimetreye çevirmek $\sigma$ değerini $100$ ile çarparak $\ln 100 = 4.61\text{ nats}$ ekler ve $+3.36\text{ nats}$ verir; buna karşılık $D_{\textrm{KL}}(P \| Q)$ hiçbir biçimde değişmez.

<!--en:ce4150a6-->
::: {.slide title="Özet: Bilgi Teorisi Büyüklükleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:4f747513-->
| Büyüklük | Matematiksel tanım | Aralık ve değişmezlik | Derin öğrenmedeki rolü |

<!--en:96643d3c-->
| **Öz-bilgi** | $I(x) = -\log p(x)$ | $[0, \infty]$; bağımsız olaylarda toplamsal | Tek örnek negatif log-olabilirlik kaybı |

<!--en:f2ee06ff-->
| **Ayrık entropi** | $H(P) = -\sum_{i=1}^k p_i \log p_i$ | $[0, \log k]$; tekdüze $U$ dağılımında zirve yapar | İndirgenemez kayıp tabanı $H(Y \mid X)$; beklenen soru sayısı |

<!--en:74edb845-->
| **Diferansiyel entropi** | $h(P) = -\int p(x)\log p(x)\,dx$ | $(-\infty, \infty)$; $\mathbb{E}[\log|\det Dg|]$ kadar kayar | Sabit varyansta $\tfrac12\log(2\pi e\sigma^2)$ Gauss maksimum entropisi |

<!--en:41a5a6e6-->
| **KL ıraksaması** | $D_{\textrm{KL}}(P \| Q) = \mathbb{E}_P[\log(p/q)]$ | $[0, \infty]$; $0 \iff P = Q$; ölçek değişmez | Fazladan şaşırtıcılık; model uyuşmazlığı cezası |

<!--en:ac8a245c-->
| **Çapraz entropi** | $\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$ | $[H(P), \infty]$; kesin uygun log puanı | Sınıflandırıcılar ve LLM'ler için standart eğitim amacı |

<!--en:dda6b1e2-->
| **Etiket yumuşatma** | $\mathbf{p}^\epsilon = (1-\epsilon)\mathbf{e}_y + (\epsilon/k)\mathbf{1}$ | Optimal logit farkı $\log(1 + k(1-\epsilon)/\epsilon)$ | Sınırsız logit sürüklenmesini ve aşırı özgüveni önler |

<!--en:ab9390b1-->
| **Damıtma kaybı** | $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ | Tüm $\tau > 0$ boyunca $\mathcal{O}(1)$ gradyan ölçeği | Öğretmenden yanlış sınıflara ait örtük bilgiyi aktarır |
