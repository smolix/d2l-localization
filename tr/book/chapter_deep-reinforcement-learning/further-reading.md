<!--en:7902ddfd-->
# İleri Okuma

<!--en:c45e1dc7-->
Bu bölümün her alt bölümü tek bir yöntemi öğretti ve küçük bir görev üzerinde ölçtü. Güncel bir makaleyi açan bir okur bu yöntemlerin çeşitlemeleriyle karşılaşır ve bunların çoğu tek bir şeyi değiştirir: güncellemenin bir ayrıntısını, güncellemenin kullanabileceği veriyi veya neyi kısıtladığını. Bu sayfa bir okurun en sık karşılaşacağı çeşitlemeleri bölüm sırasıyla, her birinin ele aldığı problem ve neyi değiştirdiğiyle birlikte adlandırır; başvuru kaynakları ve :numref:`sec_rl_sequences` eğitim sonrası döngüsünü eksiksiz kuran bir projeyle sona erer.

<!--en:e16fc97d-->
## Uygulamada Politika Optimizasyonu

<!--en:3a647a0d-->
:numref:`sec_ppo` içindeki PPO CartPole tavanına ulaşır; ancak daha zor görevlerde yayımlanmış sonuçları yeniden üreten bir gerçekleştirim, makalelerin nadiren belirttiği pek çok küçük tercihte ondan ayrılır. :citet:`Huang.Dossa.Raffin.ea.2022` bunların 37 tanesini referans kodun satırlarına kadar izledi. Güncellemeyi en çok değiştirenler şunlardır:

<!--en:e3d9467b-->
| ayrıntı | neyi değiştirir |

<!--en:d331c4dc-->
| gözlem ve ödül normalleştirmesi | hareketli istatistikler ağın girdilerini ve eleştirmenin hedeflerini birim ölçek yakınında tutar |

<!--en:b34efdf3-->
| mini yığın başına avantaj normalleştirmesi | :numref:`sec_baselines` içindeki yığın bazlı standartlaştırmanın her mini yığına uygulanması |

<!--en:2cfda119-->
| sıfıra doğru tavlanan öğrenme oranı | eğitim sona ererken daha küçük adımlar |

<!--en:203d32d7-->
| dik ilkleme, küçük politika başlığı | ilk politika neredeyse tekdüzedir, böylece ilk oranlar 1 yakınında kalır |

<!--en:d2749ec0-->
| küresel gradyan normunun kırpılması | parametre uzayındaki her adım üzerinde de bir üst sınır |

<!--en:d6bc0311-->
| aktör ve eleştirmen için tek kayıp | :numref:`sec_ppo` önce eleştirmeni uyumlandırırken burada politika, değer ve entropi terimleri her mini yığın geçişini paylaşır |

<!--en:2b7af87a-->
| değer kaybı kırpılması | eleştirmenin değişimi üzerinde bazı gerçekleştirimlerde bulunan, bazılarında bulunmayan bir kırpma bandı |

<!--en:eadfa0d7-->
| yaklaşık KL üzerinden erken durdurma | ölçülen KL bir eşiği geçtiğinde yığının dönemleri sona erer |

<!--en:daea6e43-->
İki çalışma bunlardan hangilerinin gerçekten önemli olduğunu ölçtü. :citet:`Engstrom.Ilyas.Santurkar.ea.2020`, bu ayrıntılar olmadığında PPO oranlarının kırpma bandının dışına serbestçe çıktığını ve aynı ayrıntılar verilen TRPO'nun yaklaşık PPO kadar iyi başarım gösterdiğini, dolayısıyla PPO'nun üstünlüğünün büyük kısmının amaç fonksiyonunun çevresindeki koddan geldiğini buldu. :citet:`Andrychowicz.Raichuk.Stanczyk.ea.2021`, bu tür tercihlerden oluşan bir ızgara üzerinde yüz binlerce etmen eğitip sonuçları önerilere dönüştürdü: gözlemleri normalleştirmek çoğu görevde işe yararken, iki çalışma da değer kaybı kırpılmasının faydasını görmedi. Bakımı yapılan tek dosyalık bir gerçekleştirimi :numref:`sec_ppo` ile yan yana okumak bu tabloyu koda dönüştürür.

<!--en:973bddb1-->
PPO makalesi adımı sınırlamak için ikinci bir yol daha sunar :cite:`Schulman.Wolski.Dhariwal.ea.2017`: eski politikadan sapma üzerine konan ve hedef KL değerini aşan bir yığından sonra ağırlığı iki katına çıkarılıp altında kalan bir yığından sonra yarıya indirilen bir KL cezası. Deneylerinde kırpmadan daha kötü sonuç verdi, ancak :numref:`sec_regularized` içinde sabit bir referansa uygulanan cezanın yakın akrabasıdır.

<!--en:f4fdeda7-->
Dağıtık eğitimde birçok aktör, öğrenicinin birkaç güncelleme gerisinde kalan politika kopyalarıyla veri toplar. IMPALA'nın V-trace hedefi :cite:`Espeholt.Soyer.Munos.ea.2018`, :numref:`sec_actorcritic` içindeki $n$ adımlı hedefleri bir değerinde kesilmiş önem oranlarıyla düzeltir. Kesme işlemi varyansı sınırlı tutar; karşılığında hedefler aktörlerin politikası ile öğrenicininki arasında yer alan bir politikanın değerini tahmin eder.

<!--en:a0168576-->
Benzeticinin kendisi GPU üzerinde çalıştığında binlerce ortam paralel ilerler ve maliyet örnek sayısından ziyade duvar saati süresidir :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`. Çok büyük yığınlı ve alan rastgeleleştirmeli PPO bu durumda bacaklı ve becerikli robotlar için standart reçetedir :cite:`Rudin.Hoeller.Reist.ea.2022`; adımlar gerçek donanım üzerinde atıldığında ise aşağıdaki politika dışı ve model tabanlı yöntemler tercih edilir.

<!--en:af00877e-->
## DQN Sonrası Değer Öğrenmesi

<!--en:eeb56867-->
:numref:`sec_dqn` içindeki DQN on binlerce CartPole adımına ihtiyaç duyar ve gürültülü tahminler üzerinden aldığı maksimum aşırı tahmin üretir. Ardıllarının her biri tek bir parçayı değiştirir. Çok adımlı bir hedef, :numref:`sec_actorcritic` içindeki $n$ adımlı getiriyi Q-öğrenmesi hedefinin içine yerleştirir; böylece bir ödül önceki durumlara daha az güncellemede ulaşır. Öncelikli deneyim tekrarı :cite:`Schaul.Quan.Antonoglou.ea.2016`, geçişleri TD hatalarıyla orantılı örnekler ve bunun yol açtığı yanlılığı geri almak için geçişleri yeniden ağırlıklandırır. Düellocu ağ (dueling network) :cite:`Wang.Schaul.Hessel.ea.2016`, çıktıyı bir durum değeri ile eylem başına avantajlara ayırır; böylece paylaşılan değer her eylemin geçişlerinden öğrenir.

<!--en:a747ee68-->
Dağılımsal yöntemler, dağılımlar için yazılmış bir Bellman denklemiyle getirinin yalnızca ortalamasını değil tüm dağılımını öğrenir :cite:`Bellemare.Dabney.Munos.2017`. :citet:`Lyle.Castro.Bellemare.2019` tablolu ve doğrusal ortamlarda bunların öğrendiği beklenen değerlerin sıradan güncellemeninkilerle aynı olduğunu, dolayısıyla kazançlarının daha zengin hedefin derin bir ağı eğitme biçiminden kaynaklandığını gösterdi. Rainbow :cite:`Hessel.Modayil.vanHasselt.ea.2018`, aralarında :numref:`sec_dqn` içindeki çift tahmin edicinin de bulunduğu bu değişikliklerden altısını birleştirdi. Atari üzerindeki ablasyon öncelikli tekrarı ve çok adımlı hedefleri en önemli parçalar, çift tahmin ediciyi ve düellocu başlığı ise en az önemli parçalar olarak sıraladı. Daha sonraki bir bulgu da Lyle vd. ile aynı yönü işaret eder: skaler hedefi ayrıklaştırılmış bir getirinin komşu kutularına yayılarak çapraz entropi kaybıyla eğitilen bir eleştirmen, karesel kaybın ölçeklenemediği büyük ağlara ölçeklenir :cite:`Farebrother.Orbay.Vuong.ea.2024`. Aşağıda yer alan Dreamer ve TD-MPC2 değer fonksiyonlarını böyle bir kayıpla eğitir.

<!--en:8ed574de-->
:citet:`vanHasselt.Doron.Strub.ea.2018`, pek çok ayar altında eğitilen epizodik derin Q-ağlarında :numref:`sec_dqn` içindeki ölümcül üçlünün ne sıklıkla sorun çıkardığını ölçtü. Sınırsız ıraksama nadirdi, ancak bir süreliğine ulaşılabilir tüm getirilerin üzerine çıkan tahminler yaygındı; çok adımlı hedefler ve hedef ağlar bu tür olayları seyrekleştirdi. Yakın tarihli iki tasarım ise :numref:`sec_dqn` onarımlarını tamamen bırakır. PQN :cite:`Gallici.Fellows.Ellis.ea.2025` ağ içinde katman normalleştirmesi kullanarak paralel birçok ortamdan gelen yığınlar üzerinde eğitim yapar ve ne tekrar tamponu ne de hedef ağ kullanır. Akış yöntemleri :cite:`Elsayed.Vasan.Mahmood.2024` gözlemleri ve ödülleri normalleştirip her güncellemenin büyüklüğünü sınırladıktan sonra her geçişten geldiği anda tek bir kez öğrenir. Dolayısıyla deneyim tekrarı ve dondurulmuş kopya, ilişkili veriler ve hareketli hedefler için tek onarım değil, onarımlardan biridir.

<!--en:6ccc93a2-->
## 2018'den Beri Sürekli Denetim

<!--en:6a0c1161-->
TD3 :cite:`Fujimoto.vanHoof.Meger.2018`, belirlenimci aktörü kendi eleştirmeninin hatalarına tırmanan DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016` üzerinde üç değişiklik yaptı: :numref:`sec_sac` içinde benimsenen ikiz eleştirmenler, eleştirmenlerden daha seyrek güncellenen bir aktör ve aktörün eleştirmendeki dar bir tepeyi istismar edememesi için hedef eyleme eklenen gürültü.

<!--en:5e87cef5-->
O zamandan bu yana kaydedilen ilerlemenin çoğu, eleştirmen tahminlerinin kontrolden çıkmasına izin vermeden ortam adımı başına daha fazla gradyan adımı atmaktan, yani :numref:`sec_sac` içindeki güncelleme oranını artırmaktan geldi. REDQ :cite:`Chen.Wang.Zhou.ea.2021` geniş bir eleştirmen topluluğu tutar ve bunlardan rastgele seçilen bir ikilinin minimumunu alarak adım başına çok sayıda güncellemeyi sürdürür. DroQ :cite:`Hiraoka.Imagawa.Hashimoto.ea.2022` topluluğun yerine iki eleştirmende seyreltme ve katman normalleştirmesi koyar. CrossQ :cite:`Bhatt.Palenicek.Belousov.ea.2024` ise istisnadır: adım başına tek güncellemeyle REDQ başarımını yakalar ve hedef ağ kullanmaz; eleştirmeni yığın normalleştirmesi kullanır ve her ikisinin de aynı istatistikleri görmesi için mevcut ile sonraki durum-eylem çiftlerini ağdan tek bir yığın halinde geçirir. BRO :cite:`Nauman.Ostaszewski.Jankowski.ea.2024` eleştirmeni katman normalleştirmeli geniş bir artık ağa ölçeklendirir ve iyimser keşif ekler. PQN ile ortak payda, eleştirmenin içindeki normalleştirmedir.

<!--en:dbd6958e-->
Güncelleme oranının önündeki tek engel aşırı tahmin değildir. :citet:`Nikishin.Schwarzer.DOro.ea.2022` yüksek oranlarda eğitilen etmenlerin en erken verilerine aşırı uyum sağladığını ve sonrasında gelenlerden iyi öğrenemediğini (öncelik yanlılığı), tekrar tamponunu koruyarak ağları belirli aralıklarla sıfırlamanın ise öğrenme yeteneğini geri kazandırdığını buldu. Bu tür sıfırlamalarla güncelleme oranı, getiriler iyileşmeyi bırakmadan önce çok daha yukarı çekilebilir :cite:`DOro.Schwarzer.Nikishin.ea.2023`.

<!--en:4671e4cb-->
## Modeller, Hayal Gücü ve Arama

<!--en:ef7763ae-->
:numref:`sec_model_based` içindeki planlayıcı gerçek adım başına binlerce model değerlendirmesi harcar ve modeline yalnızca verilerin yakınında güvenir; aşağıdaki yöntemler öğrenilmiş bir modeli farklı biçimde kullanır. Dyna :cite:`Sutton.1990`, :numref:`sec_qlearning` içindeki sayım modelinin gerçek adımlar arasında Q-öğrenmesi güncellemelerini sürmesi gibi, modelsiz bir öğrenici için fazladan geçişler hayal etmek üzere modeli kullanır. MBPO :cite:`Janner.Fu.Zhang.ea.2019` hayal edilen açılımları kısa tutar (tekrar tamponundaki durumlardan dallanan birkaç adım) ve bunları yumuşak aktör-eleştirmenin yığınlarına karıştırır; böylece modelin biriken hatası küçük kalır. Önceki başlıktaki REDQ model kullanmadan MBPO'nun örneklem verimliliğini yakaladı; bu da MBPO kazancının büyük bölümünün gerçek adım başına daha fazla güncellemeden geldiğine işaret eder.

<!--en:ae2866c9-->
PETS :cite:`Chua.Calandra.McAllister.ea.2018` olasılıksal ağlardan oluşan bir topluluk uyumlandırır ve çapraz entropi yöntemiyle bu topluluktan alınan örnekler üzerinden planlama yapar. Üyeler verinin yoğun olduğu yerde uzlaşır, diğer yerlerde ayrışır; dolayısıyla aralarındaki uyuşmazlık bir plana nerede güvenilmemesi gerektiğini işaretler. Dreamer :cite:`Hafner.Pasukonis.Ba.ea.2025` görüntülerden öğrenilmiş bir gizil uzayda dinamiklerin yinelemeli bir modelini öğrenir ve pek çok alanda tek bir hiperparametre ayarıyla aktörünü ve eleştirmenini tamamen hayal edilen gizil yörüngeler üzerinde eğitir.

<!--en:4ca316a1-->
Öğrenilmiş bir değerle arama yapmak :numref:`sec_model_based` döngüsünü kapatır. AlphaZero :cite:`Silver.Schrittwieser.Simonyan.ea.2017,Silver.Hubert.Schrittwieser.ea.2018` modeli olarak oyunun kurallarıyla ve yapraklarda bir değer ağıyla arama yapar ve aramanın tercihlerini politikaya damıtır. MuZero :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020` gözlemleri değil yalnızca ödülleri, değerleri ve politikaları tahmin eden bir model öğrenir ve onun içinde arama yapar. TD-MPC2 :cite:`Hansen.Su.Wang.2024` gizil bir modelde kısa ufuklar üzerinde planlama yapar ve her planı öğrenilmiş bir değerle kapatır.

<!--en:e1a51a38-->
Çevrim dışı öğrenicinin verinin seyrek olduğu bölgelerde modele güvenmemesi koşuluyla, hiçbir yeni verinin toplanamadığı durumlarda da öğrenilmiş bir model yardımcı olur. MOPO :cite:`Yu.Thomas.Yu.ea.2020` ve MOReL :cite:`Kidambi.Rajeswaran.Netrapalli.ea.2020`, bir model topluluğunun uyuşmazlığa düştüğü yerlerde hayal edilen ödülleri cezalandırır: bu, :numref:`sec_offline` kötümserliğinin bir modele uygulanmış halidir.

<!--en:ddb2a44d-->
## Büyük Ölçekte Çevrim Dışı Yöntemler

<!--en:3e2199a9-->
:numref:`sec_offline` içindeki ceza, kayıtlardaki bir durum-eylem çiftinin sayımının kareköküyle küçülür. Sürekli eylemlerde öğrenilmiş bir politikanın önerdiği neredeyse her eylemin sayımı sıfırdır; bu yüzden derin çevrim dışı yöntemler sayımın yerine bir ağın tahmin edebileceği bir büyüklük koyar. Neyi kısıtladıklarına göre birbirlerinden ayrılırlar:

<!--en:0812710f-->
| yöntem | neyi kısıtlar | nasıl |

<!--en:03f34a7b-->
| BCQ :cite:`Fujimoto.Meger.Precup.2019` | politikanın seçebileceği eylemleri | kaydedilmiş eylemlerin üretici bir modeli adaylar önerir ve politika bunlar arasından seçim yapar |

<!--en:617d5a47-->
| CQL :cite:`Kumar.Zhou.Tucker.ea.2020` | değerleri | bir kayıp terimi politikanın eylemlerinde $Q$ değerini düşürürken kaydedilmiş eylemlerde yükseltir |

<!--en:6727e182-->
| IQL :cite:`Kostrikov.Nair.Levine.2022` | geri aktarımın hangi eylemleri sorguladığını | $V$, yalnızca kaydedilmiş eylemler üzerinden $Q$ değerinin bir üst beklentilik dilimine uyumlandırılır ve politika avantaj ağırlıklı regresyonla çıkarılır |

<!--en:d4c9ebf6-->
| TD3+BC :cite:`Fujimoto.Gu.2021` | politikanın veriye uzaklığını | TD3 aktör kaybına bir davranış klonlama terimi eklenir |

<!--en:4facf895-->
Diğer aile olan getiri koşullu dizi modelleri, sınırlarıyla birlikte :numref:`sec_offline` içinde tartışılır.

<!--en:bb6913cb-->
Bu yöntemlerin çoğu bir Gauss politikası veya belirlenimci bir politika uyumlandırır; oysa gösterimler çoğu kez bu şekle sahip değildir: insan operatörler aynı görevi birkaç yoldan çözer ve iki yola uyumlandırılan tek bir Gauss dağılımı bunların ortalamasını alarak kimsenin seçmediği bir eylem üretir. Difüzyon politikaları :cite:`Chi.Feng.Du.ea.2023` aynı anda birden çok tepeyi temsil edebilen :numref:`chap_diffusion` üretici modelleriyle gösterimleri kopyalar ve robotikte davranış klonlamanın olağan biçimi haline geldi. Çevrim dışı yöntemler böyle bir modeli politika olarak alıp yukarıdaki gibi kayıtlara doğru kısıtlar :cite:`Wang.Hunt.Zhou.2023` ve bunu çoğu kez aşağıda anlatılan çevrim içi ince ayar izler.

<!--en:136660bc-->
Pek çok uygulamada hem geçmiş kayıtlar vardır hem de az miktarda yeni veri toplanabilir. Cal-QL :cite:`Nakamoto.Zhai.Singh.ea.2023` kötümser değerleri hiçbir zaman kayıt politikası gibi bir referans politikanın değerlerinin altına düşmeyecek biçimde kalibre eder; bu da aşırı düşük değerlerin çevrim içi ince ayar başladığında yol açacağı getiri düşüşünü ortadan kaldırır. RLPD :cite:`Ball.Smith.Kostrikov.ea.2023` çevrim dışı eğitimi atlar ve her yığının yarısını kayıtlardan çekip önceki başlıklarda anlatılan normalleştirilmiş eleştirmenleri kullanarak en baştan çevrim içi bir politika dışı öğrenici çalıştırır.

<!--en:9fa65a88-->
## Eğitim Sonrası Çeşitlemeleri

<!--en:f4229ff7-->
:numref:`sec_rl_sequences`, eğitim sonrası güncellemesini :numref:`sec_baselines` grup ağırlığından, PPO'nun kırpılmış oranından ve :numref:`sec_regularized` KL cezasından bir araya getirir ve DAPO, Dr. GRPO ile GSPO yöntemlerini adlandırır. Akıl yürütme modelleri ölçeğinde eğitildiğinde :cite:`Shao.Wang.Zhu.ea.2024,DeepSeekAI.2025`, bu güncelleme tek belirteçli görevin gösteremeyeceği sorunlarla karşılaştı ve söz konusu çeşitlemeler bunlara yanıt verir. DAPO :cite:`Yu.Zhang.Zhu.ea.2025` kaybın ortalamasını önce her yanıt içinde almak yerine bir yığındaki tüm belirteçler üzerinden alır (böylece uzun bir yanıt kendi uzunluğuyla orantılı ağırlık taşır) ve uzunluk sınırında kesilen yanıtların ödülünü şekillendirir. Dr. GRPO :cite:`Liu.Chen.Li.ea.2025` kaldırdığı iki bölme işlemine bağlı iki yanlılığı izler: yanıt uzunluğuna bölmek uzun yanlış yanıtların belirteç başına cezasını küçülterek eğitimin bunları uzatmasına yol açar; grubun standart sapmasına bölmek ise en büyük ağırlığı grupları neredeyse tamamen doğru veya tamamen yanlış olan istemlere verir. GSPO :cite:`Zheng.Liu.Li.ea.2025`, belirteç bazlı oranları özellikle gürültülü olan büyük uzman karışımı modellerinin kararlılığı için geliştirildi.

<!--en:11549c34-->
Süreç ödülleri ödülün nereden geldiğini değiştirir. :citet:`Lightman.Kosaraju.Burda.ea.2024` bireysel akıl yürütme adımlarına ait insan etiketleri üzerinde bir ödül modeli eğitti ve bu model çözümleri yalnızca nihai yanıtlar üzerinde eğitilmiş bir modelden daha iyi değerlendirdi. Öğrenilmiş bir süreç ödülü tıpkı :numref:`sec_rl_sequences` içindeki önek değerleri gibi her adıma kendi kredisini verir ve beraberinde :numref:`sec_regularized` içinde ölçülen öğrenilmiş ödüle özgü istismar edilebilir hataları getirir.

<!--en:9d0a786d-->
## Bölümün Ötesi

<!--en:05b55ee2-->
Bu iki bölümdeki dört varsayım geçerliliğini yitirebilir. Birkaç etmen aynı anda öğrendiğinde her birinin ortamı diğerlerini içerir ve hiçbir şey durağan değildir; aramayla birleştirilmiş öz oyun (self-play), teke tek limitsiz pokerde insanüstü oyuna ulaştı :cite:`Brown.Sandholm.2017`. Etmen durum yerine gözlemleri gördüğünde :numref:`sec_mdp` Markov özelliği bozulur ve politika belleğe, yinelemeli bir ağa veya durumlar üzerinde bir inanç dağılımına ihtiyaç duyar :cite:`Kaelbling.Littman.Cassandra.1998`. Görevler değiştiğinde bir etmen birkaç epizottan yeni bir göreve uyum sağlamayı (üst öğrenme) ya da aralarından seçim yapan bir üst politikayla birlikte birçok adım boyunca işleyen alt politikaları (hiyerarşik öğrenme) öğrenebilir. Ödüller rastgele eylemlerin neredeyse hiçbir zaman ulaşamayacağı kadar seyrek olduğunda $\epsilon$-açgözlü keşif ve entropi bonusu fazla yavaş keşfeder ve etmenin henüz görmediklerini araması gerekir. Bir ağ :numref:`sec_exploration` bonusuna dönüştürülecek ziyaret sayımları tutmadığından, derin yöntemler bunun yerine bir ağın sağlayabileceği bir büyüklük koyar: bir yoğunluk modelinin sözde sayımı :cite:`Bellemare.Srinivasan.Ostrovski.ea.2016`, bir sonraki durumu tahmin eden bir ağın hatası :cite:`Pathak.Agrawal.Efros.ea.2017` ya da sabit rastgele bir ağın çıktısını tahmin etme hatası :cite:`Burda.Edwards.Storkey.ea.2019`; bunların her biri etmenin deneyiminin seyrek olduğu yerlerde ödüle eklenir. Alternatif olarak etmen bütün bir epizot boyunca değer fonksiyonları topluluğundan rastgele çekilen bir üyeyi izler ve üyeler verinin seyrek olduğu bölgelerde uyuşmazlığa düşer :cite:`Osband.Blundell.Pritzel.ea.2016`. Murphy'nin genel değerlendirmesi :cite:`Murphy.2025` bu dört alanı da tarar.

<!--en:2619697c-->
## Başvuru Metinleri, Kıyaslamalar ve Kod Tabanları

<!--en:a398a79c-->
:numref:`chap_reinforcement_learning` içindeki temel kaynakların (CleanRL tek dosyalık gerçekleştirimleri :cite:`Huang.Dossa.Ye.ea.2022` ve PPO gerçekleştirim ayrıntıları kataloğu :cite:`Huang.Dossa.Raffin.ea.2022` dahil) yanı sıra aşağıdaki kaynaklar bu bölümün belirli alt bölümlerine eşlik eder:

<!--en:4ec45e61-->
- Sutton ve Barto'nun kitabında :cite:`Sutton.Barto.2018` Bölüm 11–13, :numref:`sec_actorcritic` içindeki $\lambda$-getirisi ile uygunluk izlerini, bunların üzerine kurulan aktör-eleştirmen yöntemlerini ve üç bileşeninden biri çıkarıldığında nelerin ispatlanabildiğiyle birlikte :numref:`sec_dqn` içindeki ölümcül üçlüyü işler; Bölüm 8 ise Dyna'yı ve öğrenilmiş bir modelle planlamayı (:numref:`sec_model_based`) geliştirir.

<!--en:5ced3d7c-->
- :citet:`Engstrom.Ilyas.Santurkar.ea.2020` kontrollü çalışması :numref:`sec_ppo` içeriğine eşlik eder: kod düzeyindeki tercihler eşitlendiğinde PPO ve TRPO neredeyse aynı başarımı gösterir; dolayısıyla PPO'nun pratik üstünlüğünün büyük bölümü amaç fonksiyonunun söz etmediği ayrıntılardan gelir.

<!--en:13768bd2-->
- [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) :cite:`Raffin.Hill.Gleave.ea.2021`, PPO (:numref:`sec_ppo`), DQN (:numref:`sec_dqn`) ve SAC (:numref:`sec_sac`) için ortam bazında ayarlanmış hiperparametreler sunar.

<!--en:79721658-->
- [rliable](https://github.com/google-research/rliable) :cite:`Agarwal.Schwarzer.Castro.ea.2021`, az sayıda tohum üzerinden derin pekiştirmeli öğrenme çalıştırmalarını karşılaştırmak için katmanlı bootstrap güven aralıkları ve başarım profilleri sağlar.

<!--en:47df5cc5-->
- :citet:`Levine.Kumar.Tucker.ea.2020` tarama makalesi, :numref:`sec_offline` konusunu tablolu tanılamadan derin çevrim dışı yöntemlere taşır.

<!--en:8307001c-->
- [The RLHF Book](https://rlhfbook.com/) :cite:`Lambert.2026`, güncellemesini :numref:`sec_regularized` ve :numref:`sec_rl_sequences` içinde bir araya getirdiğimiz eğitim sonrası yöntemlerini tam dil modelleri ölçeğinde geliştirir.

<!--en:2c81a0f1-->
## Proje

<!--en:99499977-->
:numref:`sec_rl_sequences` eğitim sonrası güncellemesini bir araya getirir ve tek bir gruba uygular. Bu proje onun etrafındaki eğitim döngüsünü kurar ve bölümün tam olarak hesaplayabildiği sonuçlara karşı doğrular.

<!--en:01c88719-->
1. **Görev.** Doğru yanıtların `04`, `12`, `64` ve `81` olması için :numref:`sec_rl_sequences` içinde olduğu gibi iki rakam belirteciyle yanıtlanan doğrulayıcı görevinin dört istemini kullanın. Politika, istem başına onlar basamağı için ve istem ile onlar basamağı çifti başına birler basamağı için tutulan bir tercihler tablosudur; referans tekdüzedir.

<!--en:254869dd-->
2. **Güncelleme.** `grpo_step` fonksiyonunu iki belirteçli yanıtlara genişletin. Her istem için 16 yanıttan oluşan bir grup örnekleyin, belirteç log-olasılıklarını saklayın ve ödülleri grup içinde standartlaştırın. Ardından grubun belirteçleri üzerinden ortalaması alınmış $\epsilon_{\textrm{clip}} = 0.2$ kırpılmış belirteç bazlı vekil amaç eksi :numref:`sec_rl_sequences` içindeki $k_3$ teriminin $\beta$ katı üzerinde 1 adım büyüklüğüyle $E$ dönem gradyan çıkışı çalıştırın; her dönemin kırpılma oranını kaydedin.

<!--en:f1987787-->
3. **Kontroller.** İlk dönemde her oran 1 değerine eşittir ve kırpılma oranı sıfırdır; dolayısıyla $E = 1$ iken güncelleme grup içinde standartlaştırılmış ağırlıklı REINFORCE adımıdır.

<!--en:78a18370-->
4. **Yeniden kullanım ölçütü.** $\beta = 0$ ve aynı adım büyüklüğüyle grup başına dört dönem, denediğiniz her tohumda tek dönemin ihtiyaç duyduğu örneklenmiş yanıt sayısının yaklaşık yarısıyla 0.9 başarı oranına ulaşmalı, bu sırada kırpılma oranı birinci dönemden dördüncü döneme yükselmelidir.

<!--en:dd0af492-->
5. **Ceza ölçütü.** :numref:`sec_rl_sequences` içindeki esnek denetleyicili tek belirteçli doğrulayıcı görevinde :numref:`sec_baselines` içindeki birini dışarıda bırak ağırlığını ve $\beta = 1/2$ değerini kullanın ve politika durağanlaşana kadar eğitin. $k_3$ kaybı altında dengeleme çözümü olasılığın yaklaşık yarısını ters yönlü KL amaç fonksiyonunun maksimize edicisi olan `8*8` üzerinde tutmalıdır (alıştırma :exref:`ex_rl-sequences-kl-loss`); ceza ödülün içine katıldığında ise eğik optimum olan yüzde ikinin altında kalmalıdır. Bu iki sayı için neden birini dışarıda bırak ağırlığına ihtiyaç duyulduğunu ve grup standartlaştırmasının neyi değiştireceğini açıklayın.

<!--en:829dcf23-->
[Tartışmalar](https://d2l.discourse.group/t/36873)
