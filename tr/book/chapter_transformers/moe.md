<!--en:34366326-->
# Uzmanlar Karışımı (MoE)

<!--en:24e56bf8-->
Yoğun bir Transformer modelinde (:numref:`sec_scaling-laws`) her belirteç her parametreyi kullanır: $N \approx 12 L d^2$ model kapasitesini iki katına çıkarmak eğitim maliyetini ($6 N$ FLOP/belirteç) iki katına çıkarır ve çıkarım hesaplamasını ($2 N$ FLOP/belirteç) da iki katına çıkarır. Bir modelin saklanan parametre kapasitesi $N_{\textrm{total}}$ değerini, belirteç başına yürütülen etkin parametreler $N_{\textrm{active}}$ değerini büyütmeden artırabilir miyiz?

<!--en:bd9da652-->
:numref:`sec_transformer-block` içinden anımsanacağı üzere ileri beslemeli ağ, yoğun bir bloğun parametrelerinin üçte ikisini ($12 d^2$ içinden $8 d^2$) tutar ve her $\mathbf{x} \in \mathbb{R}^d$ belirteç vektörü üzerinde bağımsız biçimde **konuma göre** hareket eder. **Seyrek Uzmanlar Karışımı (MoE)** katmanı :cite:`Jacobs.Jordan.Nowlan.ea.1991,Shazeer.Mirhoseini.Maziarz.ea.2017,Lepikhin.Lee.Xu.ea.2021,fedus2022switch` bu bağımsızlıktan yararlanır (:numref:`fig_moe-layer`): bir bloğun tek FFN katmanını $E$ paralel FFN **uzmanından** oluşan $\{\textrm{FFN}_1, \dots, \textrm{FFN}_E\}$ bankasıyla değiştirir ve her $\mathbf{x}$ belirtecini yalnızca en yüksek puanlı top-$k$ uzmanına ($1 \le k \ll E$) göndermek için hafif sıklet doğrusal bir $\mathbf{W}_r \in \mathbb{R}^{d \times E}$ **yönlendiricisi** kullanır.

<!--en:248a3558-->
## Koşullu Hesaplama: Saklanan ve Etkin Parametreler

<!--en:aa179bba-->
Her bloğun $P_{\textrm{attn}}$ dikkat parametresine, $w$ ara genişlikli $E$ yönlendirmeli SwiGLU uzmanına (uzman başına $P_{\textrm{exp}} = 3 d w$ parametre) ve her zaman etkin $E_{\textrm{shared}}$ paylaşılan uzmana :cite:`Dai.Deng.Zhao.ea.2024` sahip olduğu $L$ katmanlı bir MoE Transformer modelinde, $E + E_{\textrm{shared}}$ uzmanın tümü bellekte saklanmalıdır ($N_{\textrm{total}}$), ancak her belirteç yalnızca $k + E_{\textrm{shared}}$ uzmanı yürütür ($N_{\textrm{active}}$):

<!--en:85cc1f35-->
$N_{\textrm{total}}$ ve $N_{\textrm{active}}$ büyüklükleri farklı sistem kaynaklarını yönetir:

<!--en:da877742-->
- **Belirteç başına FLOP sayısı (eğitim ve ön doldurma)** **$N_{\textrm{active}}$** ile ölçeklenir ($C_{\textrm{train}} \approx 6 N_{\textrm{active}} D$).

<!--en:ba734586-->
- **VRAM kapasitesi** **$N_{\textrm{total}}$** ile ölçeklenir; çünkü tüm $E$ uzman aygıt belleğinde bulunmalıdır.

<!--en:df01466a-->
- **Yığınlı kod çözme bant genişliği:** $B = 1$ yığın boyutunda bir belirteç HBM'den yalnızca $k$ uzmanı akıtır ($N_{\textrm{active}}$ ağırlık baytı). Ancak $B$ belirteçlik bir yığın boyunca farklı belirteçler farklı uzmanları etkinleştirir: $B \gg E / k$ olduğunda neredeyse tüm $E$ uzmana yığındaki en az bir belirteç dokunur; dolayısıyla her kod çözme adımı $2 B N_{\textrm{active}}$ FLOP gerçekleştirirken HBM'den neredeyse **$N_{\textrm{total}}$** ağırlık baytı akıtır.

<!--en:eb75457c-->
## Uzmanlar Karışımı Katmanı

<!--en:3e736b30-->
### Top-$k$ Yönlendirme

<!--en:6534e9aa-->
Her $\mathbf{x} \in \mathbb{R}^d$ belirteci için yönlendirici $\mathbf{p}(\mathbf{x}) = \textrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$ olasılıklarını hesaplar, en yüksek puanlı $k$ uzmandan oluşan $T(\mathbf{x}) \subset \{1, \dots, E\}$ kümesini seçer, ham olasılıklarını $g_e(\mathbf{x}) = p_e(\mathbf{x})$ ağırlıkları olarak korur (bunları $T(\mathbf{x})$ üzerinde yeniden normalleştirmek top-1 yönlendiriciyi gradyansız bırakırdı; Alıştırma :exref:`ex_moe-router-gradient`) ve ağırlıklı toplamı oluşturur:

<!--en:2c19b664-->
![Belirteç başına ikisi etkin olan sekiz uzmanlı bir uzmanlar karışımı katmanı. Yönlendirici her uzmanı puanlar. En olası iki uzman çalışır ve çıktıları olasılıklarıyla ağırlıklandırılarak toplanır. Diğer altı uzman saklanır ancak bu belirteç için hiçbir iş yapmaz.](../img/mdl-transformers-moe.svg)

<!--en:5ed65233-->
### Belirteçlerin Sabit Kapasiteli Uzman Tamponlarına Dağıtılması

<!--en:307a0d85-->
Derlenmiş veya dağıtık eğitimde her $e \in \{1, \dots, E\}$ uzmanı, $n$ belirteçlik bir yığın için $S = \lceil \gamma \cdot n k / E \rceil$ yuvalık sabit kapasiteli bir tamponu önceden ayırır; burada $n k / E$ uzman başına tam dengeli yüktür ve $\gamma \ge 1$ **kapasite faktörüdür** ($\gamma = E$ seçimi $S = n k$ belirleyerek düşürmeyi devre dışı bırakır). $e$ uzmanını $S$ adetten fazla belirteç-uzman ataması hedeflerse, fazla atamalar **düşürülür** (:eqref:`eq_moe-layer` toplamına sıfır katkıda bulunur; böylece bu belirteçler çevreleyen bloğun artık atlama bağlantısından geçer). :numref:`fig_mdl-transformers-moe-capacity`, bu dağıtım boyunca altı belirteci izler.

<!--en:2f9ece0f-->
![Kapasite faktörü $\gamma = 1.25$ (uzman başına $S = 4$ yuva) ile altı belirtecin her biri top-2 seçimiyle dört uzmana dağıtılması. Atamalar uzman başına belirteç sırasıyla kuyruğa girer. Uzman 1'e yapılan beşinci ve altıncı atamalar onun $S$ yuvasını aşar ve düşürülür; böylece 5 ve 6 numaralı belirteçler yalnızca ikinci uzmanlarını alır. Tüm atamaları düşürülen bir belirteç yalnızca artık bağlantısını korur.](../img/mdl-transformers-moe-capacity.svg)

<!--en:95562f67-->
`MoELayer` yönlendiriciyi, $S$ yuvalık tamponlara dağıtımı ve düşürme kuralını gerçekleştirir:

<!--en:1c2d7f25-->
İki küçük yardımcı işlev olan `moe_layers(model)` ve `active_params(model)`, bir ağdaki tüm `MoELayer` alt modüllerini toplar ve tek bir belirtecin ileri geçişine kaç parametrenin katıldığını (uzman bankasının $k / E$ kadarı artı tüm paylaşılan parametreler) sayar:

<!--en:d1b18641-->
`d2l.TransformerBlock` (:numref:`sec_transformer-block`) bir `ffn_factory` kancası kabul ettiğinden, yoğun FFN katmanını 8 uzmanlı Top-2 bir `MoELayer` ile değiştirmek tek bir lambda geçirmeyi gerektirir:

<!--en:25f1d284-->
## Yönlendirme Çökmesi ve Yük Dengeleme

<!--en:b9e50d4b-->
### Dengesiz Yük ve Pozitif Geri Besleme

<!--en:93613a2b-->
Daha ilkleme aşamasında bile rastgele yönlendirici ağırlıkları bazı uzmanlara diğerlerinden daha fazla belirteç gönderir. Yük dengeleme mekanizması olmayan eğitim sırasında bir **pozitif geri besleme döngüsü** bu asimetriyi **yönlendirme çökmesine** :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017` yükseltir: 1. adımda hangi uzmanlar daha çok belirteç alırsa onlar daha büyük gradyan güncellemeleri alır, 2. adımda dil modelleme kaybını daha hızlı düşürür ve 3. adımda $\nabla_{\mathbf{W}_r}\mathcal{L}$ gradyanınca daha yüksek yönlendirici logitleriyle ödüllendirilir. Denetlenmeden bırakıldığında bu döngü, birkaç uzmanın top-$k$ yuvalarının çoğunu tutması, diğerlerinin ise herhangi bir şey öğrenemeyecek kadar az belirteç almasıyla sonuçlanabilir.

<!--en:d4a80d0c-->
### İki Çözüm: Yardımcı Dengeleme Kaybı ve Kayıpsız Ek Girdi Denetleyicisi

<!--en:7c05ef14-->
1. **Switch yardımcı yük dengeleme kaybı** :cite:`fedus2022switch`: $n$ belirteçlik bir yığında $e$ uzmanına dağıtılan yönlendirilmiş yuvaların deneysel oranı $f_e = \frac{1}{n k} \sum_{t=1}^n \mathbb{I}[e \in T(\mathbf{x}_t)]$ ve $e$ uzmanına atanan ortalama yönlendirici olasılığı $\bar{p}_e = \frac{1}{n}\sum_{t=1}^n p_e(\mathbf{x}_t)$ olsun. Eğitim kaybına $\alpha \mathcal{L}_{\textrm{aux}}$ eklemek, burada

   $$
   \mathcal{L}_{\textrm{aux}} \;=\; E \sum_{e=1}^{E} f_e \, \bar{p}_e,
   $$
   :eqlabel:`eq_moe-aux`

   ağır yüklü uzmanlardaki (büyük $f_e$) yüksek $\bar{p}_e$ olasılığını cezalandırır ve tüm $e$ için $f_e = 1/E$ olduğunda en küçük değeri olan $\mathcal{L}_{\textrm{aux}} = 1$ düzeyine ulaşır.

<!--en:847f4a3b-->
2. **Kayıpsız dinamik yönlendirici ek girdisi denetimi** (:citet:`Wang.Gao.Zeng.ea.2024`, DeepSeek-V3 içinde kullanılır :cite:`Liu.Feng.Xue.ea.2024`): $\nabla \mathcal{L}_{\textrm{aux}}$ uzmanlaşmanın dil modelleme kaybını düşüreceği durumlarda bile belirteç temsillerini birörnek yönlendirmeye ittiğinden, bu yöntem yükü yardımcı bir gradyan olmadan dengeler (DeepSeek-V3 bunun yanında yalnızca çok küçük bir dizi bazlı denge kaybı tutar). Bunun yerine her uzman, *yalnızca* top-$k$ seçiminin içine eklenen ($T(\mathbf{x}) = \textrm{argtop}_k(\mathbf{p}(\mathbf{x}) + \mathbf{b})$, böylece $g_e(\mathbf{x})$ kapılama ağırlıklarını yansız bırakan) türevlenemez bir $b_e$ seçim yanlılığı (ek girdisi) tutar ve bu değer her adımdan sonra $\eta_b$ hızlı bir işaret denetleyicisiyle güncellenir:

   $$
   b_e \;\leftarrow\; b_e \;+\; \eta_b \, \textrm{sign}\!\left(\frac{1}{E} - f_e\right).
   $$
   :eqlabel:`eq_moe-bias`

<!--en:26e114bc-->
### Yük Dengeleme Yöntemlerinin Karşılaştırması

<!--en:3f0fa347-->
`MoELayer` sınıfına `balance(rate)` ekliyor ve WikiText-103 üzerinde 800 adım boyunca 2 bloklu bayt düzeyinde bir `GPT` ($E = 8, k = 1$; her uzman tam genişlikli bir FFN olduğundan 1 etkin uzman 1 yoğun FFN'ye eşit olur) üzerinde beş yapılandırmayı karşılaştırıyoruz: (1) ilkleme, (2) dengeleme yok, (3) **dondurulmuş yönlendirici** kontrolü (çökmenin yönlendirici-uzman geri beslemesi gerektirip gerektirmediğini sınamak için), (4) Switch yardımcı kaybı ($\alpha = 0.01$) ve (5) kayıpsız ek girdi denetimi ($\eta_b = 10^{-2}$):

<!--en:3c250a3e-->
Doğrulama kümesinde yönlendirme dengesini incelemek için `evaluate_moe`, doğrulama çapraz entropisini, uzman başına sıralanmış belirteç paylarını ve düşürülen atamaların oranını kaydederken; `measure`, yapılandırılan kapasite faktöründeki doğrulama kaybını kırpılmamış bir tamponla ($S = n k$, sıfır düşürme) karşılaştırır:

<!--en:f152b65b-->
Ardından `WikiText103` kümesini yüklüyor ve `capacity_factor=None` olduğunda yoğun bir FFN, aksi durumda 8 uzmanlı Top-1 bir `MoELayer` kullanan $d = 128$ genişliğinde 2 bloklu bayt düzeyinde bir `GPT` olan `small_gpt` ile dondurulmuş yönlendirici kontrol kolumuz için `freeze_router` yardımcısını tanımlıyoruz:

<!--en:7a6ad75b-->
Sürücü işlev `balancing_run`, seçilen bir dengeleme rejimi altında $\gamma = 1.25$ kapasite faktörlü yeni bir `small_gpt` modelini `num_steps=800` adım boyunca eğitir ve `measure` özetini döndürür:

<!--en:43f73fe0-->
Beş dengeleme kolunun her birini iki bağımsız tohumla çalıştırmak, doğrulama kayıplarını (tampon düşürmeli ve düşürmesiz), en yüksek uzman yükünü ve düşürme oranlarını tablolaştırır:

<!--en:faf6c013-->
Her iki MoE katmanı üzerinden ortalaması alınmış sıralı uzman belirteç paylarını birörnek $1/8 = 12.5\%$ referans çizgisine karşı çizdirmek, her iki dengeleme mekanizmasının da yönlendirme çökmesini nasıl önlediğini görselleştirir:

<!--en:178bd4bc-->
Dengeleme olmadan (`no balancing`), en yoğun 3 uzman yönlendirilen tüm belirteçlerin yaklaşık $70\%$ kadarını yakalarken en boşta kalan uzman neredeyse hiç belirteç almaz ve $\gamma = 1.25$ kapasite faktörü altında tüm atamaların dörtte biri ile üçte biri düşürülür. Yönlendiriciyi dondurmak (`frozen router`) biraz daha az çarpık sonuçlanır, ancak henüz eğitilmemiş model (`initialization`) zaten dengelenmemiş model kadar çarpıktır; dolayısıyla bu ölçekte çarpıklığın büyük kısmı uzman öğrenmesi ile yönlendirici güncellemeleri arasındaki geri beslemeden ziyade girdilerden kaynaklanır ve satır başına iki çalıştırma bu ikisini ayıramaz (Alıştırma :exref:`ex_moe-feedback`). Hem Switch yardımcı kaybı hem de kayıpsız ek girdi denetleyicisi her uzmanı ideal $1/E = 12.5\%$ payının yakınında tutar (en yoğun uzman bunun iki katının altında kalır ve $\gamma = 1.25$ değerinde en fazla yüzde birkaç atama düşürülür).

<!--en:d9f18bcb-->
## Uzmanlar Karışımı Dil Modelleri

<!--en:dc45bb73-->
### Eşleştirilmiş Etkin Parametrelerde MoE GPT ve Yoğun GPT

<!--en:a5bbc824-->
WikiText-103 üzerinde 6000 eğitim adımı boyunca dengeli 8 uzmanlı Top-1 MoE GPT modelimizi ($N_{\textrm{active}} = 0.43\textrm{M}$, $N_{\textrm{total}} = 2.26\textrm{M}$), **birebir aynı etkin parametrelere ve belirteç başına FLOP sayısına** sahip yoğun bir GPT modeliyle ($N_{\textrm{active}} = N_{\textrm{total}} = 0.43\textrm{M}$) karşılaştırmak, seyrek koşullu kapasitenin IsoFLOP üstünlüğünü ortaya koyar:

<!--en:7cad27bf-->
Her iki modelin iki bağımsız çalıştırmasını Switch yardımcı kaybıyla ($\alpha = 0.01$) $6{,}000$ adım boyunca eğitmek ve her $250$ adımda bir doğrulama kaybını değerlendirmek, seyrek modelin yoğun temel modeli ne zaman geride bıraktığını izler:

<!--en:cfcab959-->
MoE modeli yoğun modelin gerisinde başlar, ilk 2000 adım içinde onu yakalayıp geçer ve belirteç başına aynı FLOP maliyetinde doğrulama çapraz entropisinde yaklaşık 0.05 nat daha düşük bir değerle tamamlar.

<!--en:44ce90f9-->
### Yayımlanmış Modellerde İnce Taneli ve Paylaşılan Uzmanlar

<!--en:8ddbd8ab-->
Son dönem öncü MoE aileleri (:numref:`tab_moe-experts`), Mixtral 8x7B modelinin kaba 8 uzmanlı Top-2 tarifini iki yolla inceltir (:numref:`fig_moe-fine-grained`):

<!--en:0bb64234-->
1. **İnce taneli uzman bölümlemesi:** Tam genişlikli $E$ uzmanın her birini $w / m$ genişliğinde $m$ uzmana bölmek ve her belirteci $m E$ uzmandan $m k$ tanesine yönlendirmek, hem saklanan hem de etkin parametre sayısını değiştirmeden birbirinden farklı etkin uzman kombinasyonlarının sayısını artırır; örneğin $m = 4$ için $\binom{16}{2} = 120$ değerinden $\binom{64}{8} \approx 4.4 \times 10^9$ düzeyine çıkarır. Yayımlanmış modeller daha da ileri giderek $4$–$8$ tanesi etkin olan $128$–$256$ uzman kullanır; bu da etkin oranı ayrıca düşürür.

<!--en:173fe92a-->
2. **Paylaşılan uzmanlar** :cite:`Dai.Deng.Zhao.ea.2024`: Yönlendirme olmaksızın *her* belirteç üzerinde çalışan $E_{\textrm{shared}} \ge 1$ dar uzman ayırmak, ortak dilbilgisel ve biçimsel dönüşümleri paylaşılan uzmanların üstlenmesini sağlar; böylece yönlendirmeli uzmanlar gereksiz tekrara düşmeden uzmanlaşabilir.

<!--en:af320cbc-->
![Aynı uzman parametrelerini harcamanın üç yolu. Her kutu bir uzmandır, genişliği boyutuyla orantılıdır ve vurgulanan uzmanlar tek bir belirteç için seçilenlerdir. Üstte: bir belirtecin 2 tanesini kullandığı 16 uzman. Ortada: çeyrek genişlikte 64 uzman olarak aynı parametreler; bir belirteç bunların 8 tanesini kullanır. Altta: dar uzmanlardan biri her belirtecin kullandığı paylaşılan bir uzmana dönüşür ve her belirteç kalan 63 uzmandan 7 tanesini seçer. Her üç satır da belirteç başına aynı sayıda parametreyi saklar ve kullanır.](../img/mdl-transformers-moe-fine.svg)

<!--en:1192adf1-->
:Yayımlanmış MoE dil modellerinin yönlendirmeli uzman yapılandırmaları.

<!--en:09647520-->
| Model | Katman başına uzman ($E$) | Etkin $k$ | Uzman genişliği / $d$ | Paylaşılan uzman | Saklanan / etkin parametreler |

<!--en:8775ba36-->
| Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` | 8 | 2 | 3.5 | yok | 46.7B / 12.9B = 3.6 |

<!--en:45fd708e-->
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | 256 | 8 | 0.29 | 1 | 671B / 37B = 18 |

<!--en:a43da2b6-->
| Qwen3-235B :cite:`Yang.Li.Yang.ea.2025` | 128 | 8 | 0.38 | yok | 235B / 22B = 11 |

<!--en:477bf832-->
| gpt-oss-120b :cite:`OpenAI.2025` | 128 | 4 | 1.0 | yok | 117B / 5.1B = 23 |

<!--en:30ac03ff-->
## Özet

<!--en:e431bc08-->
**Uzmanlar Karışımı (MoE)** katmanları (:eqref:`eq_moe-layer`), yoğun bir FFN katmanını $E$ yönlendirmeli uzman FFN ile değiştirir ve belirteç başına yalnızca en üst $k \ll E$ uzmanı etkinleştirerek **saklanan parametreleri $N_{\textrm{total}}$** (bellek kapasitesi) **etkin parametrelerden $N_{\textrm{active}}$** (belirteç başına FLOP sayısı) ayırır. Yük dengeleme olmadan uzman kullanımı ağır biçimde çarpıktır: bu çarpıklığın büyük kısmı daha ilklemede mevcuttur ve yönlendirici ile uzmanlar arasındaki pozitif geri besleme bunu **yönlendirme çökmesine** yükseltebilir; buna karşılık hem **Switch yardımcı kaybı** $\mathcal{L}_{\textrm{aux}} = E \sum_e f_e \bar{p}_e$ (:eqref:`eq_moe-aux`) hem de **kayıpsız dinamik yönlendirici ek girdileri** $b_e \leftarrow b_e + \eta_b \textrm{sign}(1/E - f_e)$ (:eqref:`eq_moe-bias`) uzman yüklerini $1/E$ yakınında tutar. Eşleştirilmiş etkin parametrelerde ve eğitim FLOP sayısında dengeli bir MoE dil modeli, yoğun bir GPT modelinden daha düşük doğrulama çapraz entropisine ulaşır. Son dönem açık ağırlıklı MoE mimarileri (:numref:`tab_moe-experts`), kombinatoryal uzmanlaşmayı genişletmek için uzmanları ayrıca **ince taneli** bankalara ($E \in [128, 256], k \in [4, 8]$) böler ve çoğu zaman bunun yanına her zaman etkin bir **paylaşılan uzman** ekler (:numref:`fig_moe-fine-grained`).

<!--en:2294243a-->
## Alıştırmalar

<!--en:db75659d-->
1. **$k = 1$ ve $k > 1$ yeniden normalleştirmesi altında yönlendirici gradyanı.** Pek çok MoE katmanı seçilen olasılıkları toplamlarına bölerek yeniden normalleştirir: $g_e(\mathbf{x}) = p_e(\mathbf{x}) / \sum_{j \in T(\mathbf{x})} p_j(\mathbf{x})$.
   1. Aynı yeniden normalleştirmeyi $k = 1$ iken uygularsanız $g_{e^*}(\mathbf{x}) = p_e(\mathbf{x}) / p_e(\mathbf{x}) \equiv 1$ değerinin sabit kaldığını, dolayısıyla $\partial \textrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ olduğunu ve yönlendiricinin hiçbir zaman görev kaybı gradyanı almadığını gösterin.
   2. `MoELayer` sınıfımızın seçilen her uzmanı kendi ham olasılığıyla ağırlıklandırarak (Switch Transformer :cite:`fedus2022switch` içinde olduğu gibi $g_{e^*}(\mathbf{x}) = p_{e^*}(\mathbf{x})$ olacak biçimde) bundan kaçındığını kod üzerinde doğrulayın.
   :exlabel:`ex_moe-router-gradient`

<!--en:e3657d89-->
2. **Switch yardımcı kaybının minimumu ve gradyanı.** $f_e$ teriminin gradyan durdurulmuş bir sabit olarak ele alındığı ve $\sum_e \bar{p}_e = 1$ olduğu $\mathcal{L}_{\textrm{aux}} = E \sum_{e=1}^E f_e \bar{p}_e$ (:eqref:`eq_moe-aux`) ifadesini inceleyin.
   1. $t$ belirtecinin yönlendirici logiti $s_{t,e} = (\mathbf{x}_t \mathbf{W}_r)_e$ değişkenine göre $\partial \mathcal{L}_{\textrm{aux}} / \partial s_{t,e}$ türevini hesaplayın ve bunun ancak ve ancak tüm deneysel yükler eşit olduğunda ($f_1 = \dots = f_E = 1/E$) sıfırlandığını gösterin.
   2. Cauchy-Schwarz eşitsizliği aracılığıyla $\bar{p}_e = f_e$ iken $\mathcal{L}_{\textrm{aux}} \ge 1$ olduğunu, eşitliğin ancak ve ancak $f_e = 1/E$ olduğunda sağlandığını kanıtlayın ve tam tek uzman çökmesi ($f_1 = \bar{p}_1 = 1$) altındaki en büyük değeri olan $E$ değerini bulun.

<!--en:318fbb8d-->
3. **Pozitif geri beslemeyi girdi dağılımı çarpıklığından ayırma.** `balancing_run` içinde `frozen router` kolunu $100, 200, 400, 800$ adımlarında `no balancing` ile karşılaştırın. Yeni ilklenmiş modelin en yoğun uzman payından (bayt düzeyindeki modelimizde zaten yaklaşık üçte bir düzeyindedir) başlayarak, eğitilebilir yönlendiricinin en yoğun uzman payı ayırt etmeye yetecek sayıda tohum üzerinden dondurulmuş yönlendiricininkinden daha uzağa gidiyor mu ve erken adımlarda tüm uzmanların özdeş çıktılar üretmesi için tüm uzman çıktı izdüşümlerini (`W_2`) sıfırla ilklerseniz ne olur?
   :exlabel:`ex_moe-feedback`

<!--en:e5a146b3-->
4. **Kayıpsız ek girdi denetleyicisinin adım büyüklüğü dinamikleri.** `balancing_run` işlevini `bias_rate` $\eta_b \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ değerleriyle çalıştırın ve eğitim adımları boyunca en yoğun uzman payını ve doğrulama kaybını çizdirin. Aşırı büyük bir denetleyici adım büyüklüğü ($\eta_b = 10^{-1}$) neden uzman yüklerinin adımdan adıma salınmasına yol açar?
   :exlabel:`ex_moe-bias-controller`

<!--en:41fd2669-->
5. **Çok küçük veri rejiminde MoE modelinin aşırı öğrenmesi.** 6000 adımlık `dense` ile `MoE` karşılaştırmasını (:numref:`subsec_moe-gpt`) tekrarlayın, ancak modellerin aynı metnin üzerinden yüzlerce kez geçmesi için `data.train` kümesini yalnızca ilk $65{,}536$ baytıyla ($64\textrm{ KB}$) sınırlandırın. Hem `dense` hem de `MoE` için eğitim kaybını ve doğrulama kaybını çizdirin: her ikisi de belirteç başına birebir aynı FLOP sayısını kullandığı halde $2.26\textrm{M}$ parametreli MoE neden küçük derlemi $0.43\textrm{M}$ parametreli yoğun modelden çok daha hızlı ezberler ve daha erken aşırı öğrenmeye başlar?
   :exlabel:`ex_moe-data-regime`

<!--en:6fc416a1-->
6. **Sabit bütçede paylaşılan uzmanlar ve ince taneli ayrıntı düzeyi.** $w$ genişliğinde her zaman etkin 1 paylaşılan uzmanı ve $w$ genişliğinde $E$ yönlendirmeli uzmandan Top-$k$ tanesini çalıştıran bir `SharedMoELayer` gerçekleştirin ve eşleştirilmiş saklanan ve etkin uzman genişliğinde (blok başına $16 \times 170$ saklanan, $2 \times 170$ etkin) `small_gpt` içindeki üç FFN yapılandırmasını karşılaştırın: (a) kaba $E = 8, k = 1, w = 340$, (b) orta $E = 16, k = 2, w = 170$ ve (c) ince + paylaşılan $E_{\textrm{shared}} = 1, E = 15, k = 1, w = 170$. 800 adım sonundaki doğrulama kayıplarını karşılaştırın.
   :exlabel:`ex_moe-granularity`

<!--en:1af279af-->
[Tartışmalar](https://d2l.discourse.group/t/36779)

<!--en:273e2ae0-->
Seyrek Uzmanlar Karışımı (MoE) Transformer Mimarileri<br>**saklanan ve etkin kapasite · top-k yönlendirme · sabit kapasiteli tamponlar · yardımcı kayıp ve ek girdi denetimi · ince taneli ve paylaşılan uzmanlar**

<!--en:af715f66-->
::: {.slide title="Kapasite ile FLOP Sayısı Arasındaki Kilitlenmeyi Kırmak"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:27131ec9-->
- **Yoğun Transformer:** Her belirteç her ağırlık matrisiyle çarpılır ($N_{\text{active}} = N_{\text{total}}$).

<!--en:c9350e15-->
- **Seyrek uzmanlar karışımı (MoE):** Her bloğun FFN katmanını ($12d^2$ parametrenin $8d^2$ kadarı) $E$ paralel FFN **uzmanından** oluşan bir bankayla değiştirir ve her belirteci yalnızca kendi top-$k$ uzmanına yönlendirir ($1 \le k \ll E$).

<!--en:e552c184-->
- **Öncü ölçek:** `DeepSeek-V3`, belirteç başına yalnızca **$37\text{B}$** parametreyi etkinleştirirken **$671\text{B}$** parametre saklar.

<!--en:91b963aa-->
::: {.slide title="Bir Uzmanlar Karışımı Katmanı İçinde Top-k Yönlendirme"}

<!--en:77065343-->
[MoE Katmanı Anatomisi]{.kicker}

<!--en:2904a6ec-->
- **Doğrusal yönlendirici ($\mathbf{W}_r \in \mathbb{R}^{d \times E}$):** $\mathbf{x} \in \mathbb{R}^d$ belirtecini $\mathbf{p}(\mathbf{x}) = \mathrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$ uzman olasılıklarına eşler.

<!--en:9c114451-->
- **Seyrek top-$k$ seçimi:** En yüksek puanlı $k$ uzmanın $\mathcal{T}_k(\mathbf{x}) \subset \{1, \dots, E\}$ indeks kümesini seçer ve ağırlıklı toplamı oluşturur:
  $$\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x}) \, \mathrm{FFN}_e(\mathbf{x})$$

<!--en:61921192-->
- **Seçilmeyen uzmanlarda sıfır iş:** Kalan $E - k$ uzman, $\mathbf{x}$ belirteci için tek bir FLOP bile gerçekleştirmeden bellekte bekler.

<!--en:7267810b-->
::: {.slide title="Saklanan (N_total) ve Etkin (N_active) Parametreler"}

<!--en:90b25bbf-->
[Parametre Muhasebesi]{.kicker}

<!--en:daa4bf74-->
$w$ ara genişlikli $E$ yönlendirmeli SwiGLU uzmanına (uzman başına $3 d w$ ağırlık) ve her zaman etkin $E_{\text{shared}}$ paylaşılan uzmana sahip $L$ bloklu bir MoE modelinde:

<!--en:9636f9fa-->
| Kaynak / darboğaz | Belirleyen büyüklük | Neden |

<!--en:87c40101-->
| **Eğitim ve ön doldurma FLOP sayısı** | **$N_{\text{active}}$** | Her belirteç yalnızca $k + E_{\text{shared}}$ uzmanı yürütür ($C \approx 6 N_{\text{active}} D$) |

<!--en:778bb19f-->
| **GPU VRAM kapasitesi** | **$N_{\text{total}}$** | Tüm $E + E_{\text{shared}}$ uzman aygıt HBM belleğinde bulunmalıdır |

<!--en:330811ea-->
| **Yığınlı kod çözme bant genişliği** | **$N_{\text{active}} \to N_{\text{total}}$** | $B \gg E/k$ yığın boyutunda belirteçlerin birleşimi neredeyse tüm $E$ uzmana dokunur |

<!--en:3dc567eb-->
::: {.slide title="Yönlendirici Ayrık Top-k Seçimi Üzerinden Nasıl Öğrenir?"}

<!--en:f575a4a5-->
[Yönlendirici Gradyanları]{.kicker}

<!--en:0da5a734-->
- **Türevlenebilir $p_e(\mathbf{x})$ kapısı:** Seçilen her $e \in \mathcal{T}_k(\mathbf{x})$ uzmanı için zincir kuralı skaler $p_e(\mathbf{x})$ ağırlığı üzerinden türev alır:
  $$\frac{\partial \mathcal{L}}{\partial p_e(\mathbf{x})} = \bigl(\nabla_{\mathrm{MoE}(\mathbf{x})} \mathcal{L}\bigr)^\top \mathrm{FFN}_e(\mathbf{x})$$

<!--en:3ce8554a-->
- **Kritik $k = 1$ yeniden normalleştirme tuzağı:** **$k = 1$** iken yeniden normalleştirirseniz $g_{e^*} = p_{e^*} / p_{e^*} \equiv 1$ olur; bu da $\partial \mathrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ sonucunu verir ve yönlendirici hiçbir zaman öğrenemez.

<!--en:bbbf4e86-->
::: {.slide title="Sabit Kapasiteli Tamponlar ve Belirteç Düşürme"}

<!--en:e69063d2-->
[Derlenmiş Dağıtım]{.kicker}

<!--en:83ebf274-->
- **Statik tampon kapasitesi $S$ ($\gamma \ge 1$):** Derlenmiş GPU/TPU çekirdekleri $(E, S, d)$ şeklinde statik bir tamponu şu kapasiteyle ayırır:
  $$S = \left\lceil \gamma \cdot \frac{n k}{E} \right\rceil$$
  burada $\gamma = 1.25$, birörnek yükün üzerinde $25\%$ esneme payı sağlar.

<!--en:8af8fa7c-->
- **Taşma ve belirteç düşürme:** Kuyruk konumu $\text{rank} \ge S$ olan her atama kukla bir taşma yuvasına düşürülür ve artık akış üzerinden değişmeden geçer.

<!--en:672a83d2-->
::: {.slide title="Vektörleştirilmiş Dağıtım, Yığınlı SwiGLU ve Toplama" only="pytorch"}

<!--en:c6695647-->
[MoELayer Gerçekleştirimi]{.kicker}

<!--en:43ebfe90-->
`MoELayer.forward` her belirtecin kuyruk konumunu one-hot birikimli toplamlarla numaralandırır, belirteçleri `buf` içine dağıtır (`E * S` yuvasını kukla taşma yutağı olarak kullanarak), tüm $E$ uzmanı tek bir yığınlı `bmm` ile çalıştırır ve sonuçları geri toplar:

<!--en:b4d27d1a-->
::: {.slide title="Vektörleştirilmiş Dağıtım, Yığınlı SwiGLU ve Toplama" only="jax"}

<!--en:c6695647-2-->
[MoELayer Gerçekleştirimi]{.kicker}

<!--en:ea3ed559-->
`MoELayer.__call__` her belirtecin kuyruk konumunu one-hot birikimli toplamlarla numaralandırır, belirteçleri `buf` içine dağıtır (`mode='drop'` sınır dışı `E * S` yuvasını yok sayar), tüm $E$ uzmanı paralel çalıştırır ve sonuçları geri toplar (`mode='fill', fill_value=0`):

<!--en:5088346f-->
::: {.slide title="MoELayer Katmanını TransformerBlock İçine Takma"}

<!--en:c6695647-3-->
[MoELayer Gerçekleştirimi]{.kicker}

<!--en:a9080f6a-->
::: {.slide title="Dengesiz Yönlendirme Neden Oluşur: Çarpıklık ve Geri Besleme"}

<!--en:cb26526d-->
[Yönlendirme Çökmesi]{.kicker}

<!--en:fbf5fe9d-->
- **1. Girdi dağılımı çarpıklığı ($t = 0$):** Sık geçen baytlar (`' '` karakteri WikiText-103 kümesinin $18.9\%$ kadarıdır ve $\gamma / E = 15.6\%$ oranını aşar) ve paylaşılan ortalama temsiller başlangıç logitlerini 1–2 uzmana doğru iter.

<!--en:5ab3ab07-->
- **2. Zengin daha zengin olur pozitif geri beslemesi:** En yoğun uzmanlar daha fazla gradyan güncellemesi alır, kaybı daha hızlı düşürür ve $\nabla_{\mathbf{W}_r}\mathcal{L}$ gradyanınca daha yüksek $p_e(\mathbf{x})$ ile ödüllendirilir; bu da boşta kalan uzmanları öğrenemeyecek kadar az belirteçle bırakabilir.

<!--en:6c9e9e07-->
::: {.slide title="Çözüm 1: Switch Yardımcı Yük Dengeleme Kaybı"}

<!--en:be4be804-->
[Yardımcı Kayıpla Dengeleme]{.kicker}

<!--en:2e72ebb6-->
- Switch Transformer (Fedus vd., 2022) bir $\alpha \mathcal{L}_{\text{aux}}$ yardımcı cezası ($\alpha = 0.01$) ekler:
  $$\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e \, \bar{p}_e$$

<!--en:269efbe3-->
- $f_e$ gradyan durdurulmuş, $\bar{p}_e$ ise türevlenebilir olduğundan $\partial \mathcal{L}_{\text{aux}} / \partial \bar{p}_e = E f_e$ aşırı yüklü uzmanları ($f_e > 1/E$) aşağı iter ve birörnek yönlendirme altında en küçük değeri olan $\mathcal{L}_{\text{aux}} = 1$ düzeyine ulaşır.

<!--en:6e564aec-->
::: {.slide title="Çözüm 2: Kayıpsız Dinamik Yönlendirici Ek Girdisi Denetimi"}

<!--en:10321f9c-->
[Kayıpsız Dengeleme]{.kicker}

<!--en:89ca26c4-->
- **DeepSeek-V3 kayıpsız ek girdi denetleyicisi (Wang vd., 2024):**
  $$\mathcal{T}_k(\mathbf{x}) = \operatorname{argtop}_k\bigl(\mathbf{p}(\mathbf{x}) + \mathbf{b}\bigr), \qquad b_e \leftarrow b_e + \eta_b \, \mathrm{sign}\!\left(\frac{1}{E} - f_e\right)$$

<!--en:5e3ccfba-->
- $\sum_{e \in \mathcal{T}_k} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ toplamındaki $p_e(\mathbf{x})$ kapılama ağırlıklarını tamamen yansız bırakırken (sıfır gradyan girişimi) *yalnızca* $\operatorname{argtop}_k$ seçim eşiğini kaydırır.

<!--en:d41c67a5-->
::: {.slide title="WikiText-103 Üzerinde Beş Yönlendirme Rejiminin Karşılaştırması"}

<!--en:76b1be05-->
[Yük Dengeleme Bileşen Analizi]{.kicker}

<!--en:d448e109-->
2 bloklu, 8 uzmanlı Top-1 bayt düzeyinde bir GPT modelini ($d = 128, \gamma = 1.25$) beş yönlendirme yapılandırması boyunca (her biri iki tohumla) $800$ adım eğitiyoruz:

<!--en:060e7293-->
- **Dengelenmemiş ve başlangıç çarpıklığı:** Hem `initialization` hem de `no balancing`, tek başına en yoğun uzmana eşit payın $2.4\text{--}3.9\times$ katını (tüm belirteçlerin $30\%\text{--}49\%$ kadarını) gönderir ve atamaların **$20\%\text{--}36\%$** kadarını düşürür.

<!--en:acd2e83c-->
- **Her iki çözüm de çökmeyi giderir:** Hem `auxiliary loss` ($\alpha = 0.01$) hem de `bias controller` ($\eta_b = 0.01$) en yoğun uzmanı ideal payın $2\times$ katının altında tutar, en fazla yüzde birkaç atama düşürür ve doğrulama kaybını yaklaşık **$0.1\text{--}0.25\text{ nats/byte}$** düşürür.

<!--en:83d09c9d-->
::: {.slide title="Yöntemler Arasında Uzman Yük Paylarının Görselleştirilmesi"}

<!--en:b9b5f205-->
[Yük Dağılımı]{.kicker}

<!--en:f83096b3-->
- **Sıralı uzman payları (en yoğun uzman 1'den en boş uzman 8'e):** `no balancing` (`C0`) altında ilk 3 uzman belirteçlerin yaklaşık $70\%$ kadarını alırken en boş uzman neredeyse hiç almaz.

<!--en:1703a36c-->
- **Dengeli kullanım ($1/8 = 12.5\%$):** Hem Switch yardımcı kaybı (`C1`) hem de kayıpsız ek girdi denetleyicisi (`C2`), tüm 8 uzman boyunca birörnek $12.5\%$ kullanımın yatay siyah çizgisine sıkıca tutunur.

<!--en:8142aabb-->
::: {.slide title="IsoFLOP Kurulumu: 8 Uzmanlı MoE ve Eşleştirilmiş Yoğun GPT"}

<!--en:0be646cb-->
[Kontrollü Kıyaslama Kurulumu]{.kicker}

<!--en:46779968-->
Seyrek koşullu kapasite, **birebir aynı etkin parametrelerde ve belirteç başına FLOP sayısında** yoğun bir Transformer modelini geçer mi? 2 bloklu yoğun GPT modelimizi $6{,}000$ adım ($49\text{M}$ bayt) boyunca 8 uzmanlı Top-1 MoE GPT ($\gamma = 2$) ile karşılaştırıyoruz:

<!--en:3865b339-->
- **Özdeş etkin hesaplama ($0.43\text{M}$ etkin parametre/belirteç):** Her belirteç her iki modelde de birebir aynı sayıda dikkat ve FFN matris çarpımı yürütür.

<!--en:9ebf95a8-->
- **$5.3\times$ saklanan parametre kapasitesi:** MoE modeli, erken aşamadaki sık bayt patlamalarının hiçbir atamayı düşürmemesi için $\gamma = 2$ kapasite faktörü kullanırken $2.26\text{M}$ parametre (katman başına $1$ yerine $8$ uzman FFN) saklar.

<!--en:1b75025a-->
::: {.slide title="Özdeş Etkin FLOP Sayısında MoE Yoğun GPT Modelini Geçer"}

<!--en:b8b7c7a0-->
[IsoFLOP Öğrenme Eğrileri]{.kicker}

<!--en:e2a002ac-->
- **Erken ısınma gecikmesi ($0\text{--}1{,}500$ adımları):** MoE modeli biraz geride başlar; çünkü $8$ uzmanın her biri adım başına gradyan güncellemelerinin yalnızca $\sim 1/8$ kadarını görür ve çıktısı $p_e(\mathbf{x}) \approx 1/8$ ile ölçeklenir.

<!--en:672714c0-->
- **Kesişim ve $\sim 0.05\text{-nat}$ kazanç:** İlk $2{,}000$ adım içinde uzmanlaşmış uzmanlar yoğun FFN modelini yakalayıp geçer ve tohumlar genelinde **$0.05\text{ nats/byte}$ daha düşük** kayıpla bitirir; bu kazanç yoğun bir modelin FLOP sayısını üç katına çıkarmaya denktir.

<!--en:13d5aabe-->
::: {.slide title="İnce Taneli Uzman Bölümlemesi ve Paylaşılan Uzmanlar"}

<!--en:e7ab229e-->
[Modern MoE Tasarımı]{.kicker}

<!--en:96680bd3-->
- **1. İnce taneli bölümleme (DeepSeekMoE, Dai vd. 2024):** Tam genişlikli $E = 16$ uzmanı ($k = 2$) çeyrek genişlikli $m E = 64$ uzmana ($m k = 8$) bölmek, hem saklanan hem de etkin parametreleri değiştirmeden etkin kombinasyonları $\binom{16}{2} = 120$ değerinden $\binom{64}{8} \approx 4.4 \times 10^9$ düzeyine yükseltir.

<!--en:9777922c-->
- **2. Her zaman etkin paylaşılan uzmanlar:** *Her* belirteç üzerinde çalışacak $E_{\text{shared}} \ge 1$ uzman ayırmak, yönlendirmeli uzmanların tekrardan kaçınması için ortak sözdizimsel dönüşümleri soğurur.

<!--en:0fb83113-->
::: {.slide title="Öncü Açık Ağırlıklı MoE Modellerinin Uzman Yapılandırmaları"}

<!--en:3ec0f888-->
[Öncü Modellerin Karşılaştırması]{.kicker}

<!--en:d27b198d-->
- **Kaba yönlendirme (Mixtral 8x7B, 2024):** Tam genişlikli $E = 8$ uzman, top-$2$ etkin ($47\text{B}$ toplam / $13\text{B}$ etkin, $3.6\times$ kapasite oranı).

<!--en:a603e28f-->
- **İnce taneli uzmanlar (Qwen3, DeepSeek-V3, gpt-oss):** Top-$4$ veya top-$8$ yönlendirmeli $128\text{--}256$ dar uzman ($w/d \in [0.29, 1.0]$), **$11\times\text{--}23\times$ saklanan/etkin kapasite oranına** ulaşır; DeepSeek-V3 bir paylaşılan uzman ekler.

<!--en:ea4ae731-->
::: {.slide title="Kavram Kontrolü: MoE Kapasitesi, Kayıp ve Veri Bütçeleri"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:7c4e6378-->
Şu üç MoE tasarım hesaplamasını adım adım yapın:

<!--en:0dbfb6ae-->
1. **Etkin uzman oranı:** Bir katman $w$ genişliğinde $E = 64$ yönlendirmeli uzman içerir, belirteç başına $k = 6$ uzmanı etkinleştirir ve aynı $w$ genişliğinde her zaman etkin $E_{\text{shared}} = 2$ paylaşılan uzman içerir. Tek bir belirteç için katmanın uzman parametrelerinin kaçta kaçı çalışır?

<!--en:01eade3f-->
2. **Switch yardımcı kaybının hesaplanması:** $4$ uzmanlı bir katmanda ($E = 4$), bir mini yığın yuvaların $50\%$ kadarını uzman 1'e ($f_1 = \bar{p}_1 = 1/2$) ve her birine $1/6$ düşecek biçimde uzman 2, 3 ve 4'e ($f_e = \bar{p}_e = 1/6$) yönlendirir. $\mathcal{L}_{\text{aux}} = E \sum_{e=1}^4 f_e \bar{p}_e$ değeri nedir?

<!--en:76c26a90-->
3. **Uzman başına görülen belirteçler:** $6{,}000$ adımlık WikiText-103 çalıştırmamızda (adım başına $64 \times 128 = 8{,}192$ bayt), yoğun FFN katmanından ve 8 uzmanlı Top-1 bir MoE katmanının her dengeli uzmanından kaç eğitim baytı geçer?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:0d4880a8-->
1. **$(k + E_{\text{shared}}) / (E + E_{\text{shared}}) = (6 + 2) / (64 + 2) = 8 / 66 \approx \mathbf{12.1\%}$** (artı hafif sıklet $d \times 64$ yönlendirici matrisi).

<!--en:8f149bd5-->
2. **$\mathcal{L}_{\text{aux}} = 4 \times \bigl(\frac{1}{2}\cdot\frac{1}{2} + 3 \cdot \frac{1}{6}\cdot\frac{1}{6}\bigr) = 4 \times \bigl(\frac{1}{4} + \frac{1}{12}\bigr) = 4 \times \frac{1}{3} \approx \mathbf{1.333}$** (dengeli minimum olan $1.000$ değerinin üzerinde).

<!--en:8e804441-->
3. Yoğun FFN üzerinden **$6{,}000 \times 8{,}192 \approx \mathbf{49.2\text{M}\text{ bytes}}$** geçerken, her Top-1 uzman yalnızca $49.2\text{M} / 8 \approx \mathbf{6.1\text{M}\text{ bytes}}$ görür; bu da MoE modellerinin çok küçük veri kümelerinde neden hızla aşırı öğrendiğini ve büyük ön eğitim derlemleri gerektirdiğini açıklar.

<!--en:98a07d21-->
::: {.slide title="Özet: Seyrek Uzmanlar Karışımı Transformer Mimarileri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:b3f25dfb-->
- **Top-$k$ koşullu hesaplama:** $\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ ifadesi saklanan kapasite $N_{\text{total}}$ ile belirteç başına FLOP sayısı $N_{\text{active}}$ büyüklüğünü birbirinden ayırır.

<!--en:c795ea8c-->
- **Statik tamponlar ve dengeleme:** Sabit $S = \lceil \gamma n k / E \rceil$ kapasitesi artı Switch yardımcı kaybı veya kayıpsız dinamik $b_e$ ek girdi denetimi.

<!--en:b0be0b78-->
- **İnce taneli uzmanlar:** $E \to mE, k \to mk$ bölünmesi öncü MoE modellerinin ortak örüntüsüdür; DeepSeek-V3 bir paylaşılan uzman ekler.
