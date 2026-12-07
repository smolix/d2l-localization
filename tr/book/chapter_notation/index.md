<!--en:168ab129-->
# Gösterim

<!--en:dbaf2a9a-->
Açık ve tutarlı bir gösterim; doğrusal cebir, kalkülüs, olasılık, optimizasyon ve modern sinir ağı mimarilerine uzanan bir kitap boyunca matematiksel fikirleri koda bağlamayı çok daha kolaylaştırır. Bu kitap boyunca tekdüze bir tipografik hiyerarşiye bağlı kalıyoruz: küçük eğik harfler ($x$) skalerleri, kalın küçük harfler ($\mathbf{x}$) vektörleri, kalın büyük harfler ($\mathbf{X}$) matrisleri, tırnaksız büyük harfler ($\mathsf{X}$) yüksek mertebeli tensörleri, kaligrafik harfler ($\mathcal{X}$) kümeleri ve büyük eğik harfler ($X$) rastgele değişkenleri gösterir.

<!--en:3a7674bd-->
Aşağıdaki başvuru listelerinde *"bir"* belgisiz sözcüğü genel bir tipografik uzlaşımı belirtirken (örneğin "$x$: bir skaler" ifadesi küçük eğik harflerin genel olarak skalerleri temsil ettiği anlamına gelir), *"bir"* kullanılmadan verilen belirli tanımlar "$\mathbb{R}$: gerçek sayılar kümesi" örneğinde olduğu gibi belirli ve sabit bir anlam taşıyan sembolleri gösterir.

<!--en:38fc2576-->
Alfabe sonlu olduğundan birkaç standart harf alt alanlar arasında birden fazla anlam taşır. Her durumda sembolün sözdizimsel biçimi ve bağlamı anlam belirsizliğini giderir: örneğin sigmoid fonksiyonu $\sigma(\cdot)$ parantez içinde bir argüman alır, bir standart sapma olan $\sigma_X$ alt simge olarak bir rastgele değişken taşır, bir tekil değer olan $\sigma_i(\mathbf{X})$ indislidir ve bir matrise uygulanır, bir difüzyon modelinin gürültü çizelgesi olan $\sigma_t$ ise $t$ zamanıyla indislenir. Olası belirsizlikleri aşağıda açıkça belirtiyoruz. Daha geniş bir alana özgü sözcük dağarcığı tanıtan bölümler ayrıca özel bir gösterim çizelgesiyle açılır; bunlar arasında optimizasyon (:numref:`tab_mdl-opt-notation`), bilgi teorisi (:numref:`tab_mdl-it-notation`), dinamik (:numref:`tab_mdl-dyn-notation`), pekiştirmeli öğrenme (:numref:`tab_rl_notation`), üretici çekişmeli ağlar (:numref:`tab_gan_notation`) ve difüzyon modelleri (:numref:`tab_diffusion-notation`) yer alır. Bu bölümün son kısımları çeşitli ileri konuların temel gösterimini özetler.

<!--en:b543a219-->
## Sayısal Nesneler

<!--en:1553b069-->
* $x$: bir skaler

<!--en:6f7adca9-->
* $\mathbf{x}$: bir vektör (varsayılan olarak sütun vektörü)

<!--en:9039f3bc-->
* $(x_1, \ldots, x_n)$: satır içinde yazılan, $x_1, \ldots, x_n$ elemanlarına sahip sütun vektörü; akan metinde bir matris satırı da "$(0, 1, 2)$ ve $(3, 4, 5)$ satırları" örneğindeki gibi aynı biçimde yazılır

<!--en:c4155746-->
* $\mathbf{X}$: bir matris

<!--en:5382b6c0-->
* $\mathsf{X}$: ikiden fazla eksene sahip bir tensör

<!--en:a6b889b3-->
* $\mathbf{I}$: boyutu bağlamdan belirlenen birim matris (ana köşegeni üzerinde $1$ ve diğer her yerde $0$ bulunan kare matris)

<!--en:8a2976ff-->
* $\mathbf{0}$, $\mathbf{1}$: boyutu bağlamdan belirlenen, tüm elemanları sıfır olan ve tüm elemanları bir olan vektörler

<!--en:e6f5ea3a-->
* $x_i$: $\mathbf{x}$ vektörünün $i^\textrm{th}$ elemanı

<!--en:fba12516-->
* $x_{ij}$, $[\mathbf{X}]_{i,j}$: $\mathbf{X}$ matrisinin $i$ satırı ve $j$ sütunundaki elemanı

<!--en:fcd1b3c7-->
## Küme Kuramı

<!--en:66d52d87-->
* $\mathcal{X}$: bir küme

<!--en:53f0b6d2-->
* $\mathbb{R}$: gerçek sayılar kümesi

<!--en:0bb19b3c-->
* $\mathbb{R}^n$: $n$ boyutlu gerçek vektörler kümesi

<!--en:a77cb2f0-->
* $\mathbb{R}^{a\times b}$: $a$ satırlı ve $b$ sütunlu gerçek matrisler kümesi

<!--en:2af64644-->
* $|\mathcal{X}|$: $\mathcal{X}$ kümesinin kardinalitesi (eleman sayısı)

<!--en:add2aa69-->
* $\mathcal{A}\cup\mathcal{B}$: $\mathcal{A}$ ve $\mathcal{B}$ kümelerinin birleşimi

<!--en:288bba92-->
* $\mathcal{A}\cap\mathcal{B}$: $\mathcal{A}$ ve $\mathcal{B}$ kümelerinin kesişimi

<!--en:b3f689c6-->
* $\mathcal{A}\setminus\mathcal{B}$: küme farkı ($\mathcal{A}$ kümesinin $\mathcal{B}$ kümesine ait olmayan elemanları)

<!--en:c7827ae0-->
## Fonksiyonlar ve Operatörler

<!--en:fb5d3c14-->
* $f(\cdot)$: bir fonksiyon

<!--en:e82af5d0-->
* $\log(\cdot)$: doğal logaritma ($e$ tabanında)

<!--en:d1fa7655-->
* $\log_2(\cdot)$: $2$ tabanında logaritma

<!--en:102e2f62-->
* $\exp(\cdot)$: üstel fonksiyon

<!--en:75fcc17d-->
* $\sigma(\cdot)$: lojistik sigmoid fonksiyonu, $\sigma(x) = 1/(1 + e^{-x})$

<!--en:3108b61c-->
* $\mathrm{softmax}(\mathbf{o})$: elemanları $\exp(o_i) / \sum_j \exp(o_j)$ olan softmax vektörü

<!--en:5be09752-->
* $\mathbf{1}(\cdot)$: gösterge fonksiyonu; Boole argümanı doğru olduğunda $1$, aksi halde $0$ değerine eşittir (bir argüman almasıyla tüm elemanları bir olan $\mathbf{1}$ vektöründen ayrılır)

<!--en:734d3617-->
* $\operatorname{argmax}_x f(x)$, $\operatorname{argmin}_x f(x)$: $f(x)$ değerini maksimize veya minimize eden bir $x$ değeri

<!--en:83e60b16-->
* $\sum$: bir elemanlar topluluğu üzerinden toplama

<!--en:06207a7e-->
* $\prod$: bir elemanlar topluluğu üzerinden çarpma

<!--en:dcdf5e98-->
* $O(\cdot)$: $O(n^2)$ işlem maliyeti örneğindeki gibi sabit bir çarpana kadar asimptotik bir üst sınır

<!--en:6fe9b800-->
* $\propto$: orantılılık (iki taraf ilgilenilen değişkenden bağımsız sabit bir çarpan kadar farklıdır)

<!--en:1a4dc64e-->
* $\stackrel{\textrm{def}}{=}$: sol taraftaki sembolün tanımı gereği eşitlik

<!--en:24e95e8f-->
## Doğrusal Cebir

<!--en:2b69e940-->
* $(\cdot)^\top$: bir vektörün veya matrisin devriği

<!--en:8e257c98-->
* $\mathbf{X}^{-1}$: $\mathbf{X}$ kare matrisinin tersi

<!--en:f758a663-->
* $\mathbf{X}^{+}$: $\mathbf{X}$ matrisinin Moore-Penrose sözde tersi

<!--en:8069dc7a-->
* $\langle \mathbf{x}, \mathbf{y} \rangle$: $\mathbf{x}$ ve $\mathbf{y}$ vektörlerinin iç (nokta) çarpımı; $\mathbf{x}^\top \mathbf{y}$ biçiminde de yazılır

<!--en:cc0f7397-->
* $\odot$: Hadamard (eleman bazında) çarpımı

<!--en:2e0e7e5c-->
* $[\cdot, \cdot]$: vektörlerin veya matrislerin bitiştirilmesi

<!--en:f5af0971-->
* $\|\cdot\|_p$: $\ell_p$ vektör normu

<!--en:b1629f49-->
* $\|\cdot\|$: Öklid ($\ell_2$) normu

<!--en:b6102a93-->
* $\|\mathbf{X}\|_2$: $\mathbf{X}$ matrisinin en büyük tekil değerine eşit olan spektral (operatör) normu

<!--en:59374292-->
* $\|\mathbf{X}\|_F$: $\mathbf{X}$ matrisinin elemanlarının $\ell_2$ normuna eşit olan Frobenius normu

<!--en:c08cca10-->
* $\|\mathbf{X}\|_*$: $\mathbf{X}$ matrisinin tekil değerlerinin toplamına eşit olan nükleer (iz) normu

<!--en:83a161a4-->
* $\operatorname{diag}(\mathbf{x})$: ana köşegeni üzerinde $\mathbf{x}$ vektörünün elemanları bulunan köşegen matris

<!--en:67f2c341-->
* $\operatorname{rank}\mathbf{X}$, $\operatorname{tr}\mathbf{X}$, $\det\mathbf{X}$: $\mathbf{X}$ matrisinin kertesi, izi ve determinantı

<!--en:02170e28-->
* $\lambda_i$, $\lambda_{\max}(\mathbf{X})$: bir kare matrisin bir özdeğeri ve simetrik bir $\mathbf{X}$ matrisinin en büyük özdeğeri

<!--en:e198b385-->
* $\sigma_i(\mathbf{X})$: $\mathbf{X}$ matrisinin $i^\textrm{th}$ en büyük tekil değeri ($\sigma(\cdot)$ sigmoid fonksiyonuyla karıştırılmamalıdır)

<!--en:26003fb6-->
* $\kappa(\mathbf{X})$: $\mathbf{X}$ matrisinin sıfırdan farklı en büyük tekil değerinin en küçüğüne oranına eşit olan koşul sayısı

<!--en:6381befc-->
* $\rho(\mathbf{X})$: bir $\mathbf{X}$ kare matrisinin özdeğerleri arasındaki en büyük mutlak değere (modüle) eşit olan spektral yarıçapı (aşağıdaki $\rho(X, Y)$ korelasyon katsayısıyla karıştırılmamalıdır)

<!--en:c322f183-->
* $\mathbf{X}\succeq 0$, $\mathbf{X}\succ 0$: simetrik $\mathbf{X}$ matrisinin pozitif yarı tanımlı ($\mathbf{X}\succeq 0$) veya pozitif tanımlı ($\mathbf{X}\succ 0$) olması

<!--en:60cfb36d-->
## Kalkülüs

<!--en:bdb91049-->
* $\frac{dy}{dx}$, $f'(x)$: $y$ değişkeninin $x$ değişkenine göre türevi ve $f$ fonksiyonunun $x$ noktasında hesaplanan türevi

<!--en:f952525c-->
* $\frac{\partial y}{\partial x}$: $y$ değişkeninin $x$ değişkenine göre kısmi türevi

<!--en:dcee0dfb-->
* $\nabla_{\mathbf{x}} y$: $y$ skalerinin $\mathbf{x}$ vektörüne göre gradyanı

<!--en:33e03308-->
* $\mathbf{J}$, $\frac{\partial \mathbf{f}}{\partial \mathbf{x}}$: vektör değerli $\mathbf{f}$ fonksiyonunun $\mathbf{x}$ vektörüne göre Jacobi matrisi

<!--en:fb49d508-->
* $\nabla^2 f$: $f$ fonksiyonunun ikinci mertebeden kısmi türevlerini içeren Hesse matrisi

<!--en:36e0899e-->
* $\nabla \cdot \mathbf{f}$, $\Delta f$: $\mathbf{f}$ vektör alanının diverjansı ve $f$ skaler fonksiyonunun Laplace operatörü

<!--en:8785498d-->
* $\int_a^b f(x) \,dx$: $f$ fonksiyonunun $x$ değişkenine göre $a$ alt sınırından $b$ üst sınırına belirli integrali

<!--en:7704e7ef-->
* $\int f(x) \,dx$: $f$ fonksiyonunun $x$ değişkenine göre belirsiz integrali (ters türevi)

<!--en:41832806-->
## Olasılık ve Bilgi Teorisi

<!--en:f4e1706c-->
* $X$: bir rastgele değişken

<!--en:ff5c8c1d-->
* $P$: bir olasılık dağılımı

<!--en:7c064ec6-->
* $X \sim P$: $X$ rastgele değişkeninin $P$ dağılımını izlemesi

<!--en:23431f0e-->
* $P(X=x)$: $X$ rastgele değişkeninin $x$ değerini alması olayına atanan olasılık

<!--en:3e1deb21-->
* $P(X \mid Y)$: $Y$ verildiğinde $X$ rastgele değişkeninin koşullu olasılık dağılımı

<!--en:e56da4d5-->
* $p(\cdot)$: $P$ dağılımıyla ilişkili bir olasılık yoğunluk fonksiyonu (PDF) veya olasılık kütle fonksiyonu (PMF)

<!--en:c24c492c-->
* $\mathbb{E}[X]$: $X$ rastgele değişkeninin beklentisi

<!--en:ea850fe5-->
* $\mathbb{E}_{x \sim P}[f(x)]$: $x$, $P$ dağılımından çekildiğinde $f(x)$ ifadesinin beklentisi

<!--en:cf0c9ffa-->
* $X \perp Y$: $X$ ve $Y$ rastgele değişkenlerinin istatistiksel olarak bağımsız olması

<!--en:a55dcb48-->
* $X \perp Y \mid Z$: $Z$ verildiğinde $X$ ve $Y$ rastgele değişkenlerinin koşullu bağımsız olması

<!--en:3fcde23b-->
* $\sigma$, $\sigma_X$: genel olarak bir standart sapma ve özel olarak $X$ rastgele değişkeninin standart sapması

<!--en:ffbcd637-->
* $\textrm{Var}(X)$: $X$ rastgele değişkeninin $\sigma^2_X$ değerine eşit olan varyansı

<!--en:b0dc3197-->
* $\textrm{Cov}(X, Y)$: $X$ ve $Y$ rastgele değişkenlerinin kovaryansı

<!--en:c0c96095-->
* $\boldsymbol{\Sigma}$: bir kovaryans matrisi

<!--en:5956b357-->
* $\rho(X, Y)$: $X$ ile $Y$ arasındaki, $\frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$ değerine eşit olan Pearson korelasyon katsayısı

<!--en:c7936b1c-->
* $\mathcal{N}(\mu, \sigma^2)$: $\mu$ ortalamalı ve $\sigma^2$ varyanslı tek değişkenli Gauss (normal) dağılımı; $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ bunun çok değişkenli biçimini gösterir

<!--en:72798c23-->
* $H(X)$, $h(X)$: ayrık bir $X$ rastgele değişkeninin Shannon entropisi ve sürekli bir $X$ rastgele değişkeninin diferansiyel entropisi

<!--en:b99715fd-->
* $I(X; Y)$: $X$ ve $Y$ rastgele değişkenleri arasındaki karşılıklı bilgi

<!--en:0509fe36-->
* $D_{\textrm{KL}}(P\|Q)$: $P$ dağılımından $Q$ dağılımına Kullback-Leibler (KL) ıraksaması (göreli entropi)

<!--en:1927e1b8-->
## Veri, Modeller ve Eğitim

<!--en:a07a11bd-->
* $n$: bir veri kümesindeki örnek sayısı

<!--en:03fa9b0e-->
* $d$: girdi özniteliklerinin sayısı (bir örneğin boyutluluğu)

<!--en:16ce3abd-->
* $\mathbf{x}^{(i)}$, $y^{(i)}$: $i^\textrm{th}$ örneğin öznitelik vektörü ve hedef etiketi

<!--en:0107d01d-->
* $\mathcal{D}$: $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$ gibi bir veri kümesi

<!--en:75138db0-->
* $\mathbf{X} \in \mathbb{R}^{n \times d}$: her satıra bir örnek gelecek biçimde düzenlenmiş bir tasarım matrisi veya mini yığın matrisi

<!--en:7a656ac6-->
* $\mathcal{B}$: $|\mathcal{B}|$ büyüklüğünde bir örnek mini yığını

<!--en:c096f8d5-->
* $\hat{y}$: bir modelin $y$ hedefi için tahmini

<!--en:63bf8d44-->
* $\mathbf{w}$, $b$: doğrusal bir modelin ağırlık vektörü ve skaler ek girdisi

<!--en:288190d2-->
* $\mathbf{W}^{(\ell)}$, $\mathbf{b}^{(\ell)}$: $\mathbf{W}^{(1)}$ örneğindeki gibi $\ell$ katmanının ağırlık matrisi ve ek girdi vektörü

<!--en:18bbe889-->
* $\theta$, $\boldsymbol{\theta}$: bir modelin parametreleri (tek bir vektörde toplandığında kalın $\boldsymbol{\theta}$ olarak yazılır)

<!--en:e3d2f287-->
* $l$, $\ell$: örnek başına bir kayıp fonksiyonu

<!--en:c50e10e7-->
* $L$: bir veri kümesi veya mini yığın üzerinden ortalaması alınmış ampirik kayıp

<!--en:bcd6dd8e-->
* $\eta$: gradyan tabanlı bir optimize edicinin öğrenme oranı (adım büyüklüğü)

<!--en:08a8c7c8-->
* $\lambda$: bir $\frac{\lambda}{2}\|\mathbf{w}\|^2$ $\ell_2$ ağırlık sönümü cezasının düzenlileştirme gücü

<!--en:77407414-->
* $t$, $T$: ayrık veya sürekli bir $t$ zaman adımı ve bir dizinin toplam $T$ uzunluğu

<!--en:6bdec9b0-->
* $\mathbf{x}_t$, $\mathbf{h}_t$: $t$ zaman adımındaki girdi ve gizli durum

<!--en:8eac3302-->
## Dikkat ve Transformer'lar

<!--en:f1492a82-->
Bu semboller :numref:`chap_attention` içinde tanıtılır; :numref:`chap_transformers` boyunca ve onun üzerine kurulan sonraki bölümlerde kullanılır.

<!--en:e1817408-->
* $\mathbf{q}$, $\mathbf{k}_i$, $\mathbf{v}_i$: bir sorgu vektörü ve $i$ öğesinin anahtar ile değer vektörleri (:numref:`sec_queries-keys-values`)

<!--en:0dc2f7fe-->
* $a(\mathbf{q}, \mathbf{k})$: ölçeklendirilmiş nokta çarpımı dikkati için kullanılan $\mathbf{q}^\top \mathbf{k} / \sqrt{d}$ gibi bir dikkat puanlama fonksiyonu

<!--en:80c27aca-->
* $\alpha(\mathbf{q}, \mathbf{k}_i)$: tüm anahtarlar üzerindeki puanlara softmax fonksiyonu uygulanarak elde edilen ve $i$ anahtarına atanan dikkat ağırlığı

<!--en:53bf7480-->
* $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$: ölçeklendirilmiş nokta çarpımı dikkatinin $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$ ifadesine gönderdiği, her satırda bir tane olacak biçimde üst üste dizilmiş $n$ sorgu, $m$ anahtar ve $m$ değer matrisleri (:numref:`sec_attention-scoring-functions`)

<!--en:f54ed6a4-->
* $d$, $d_v$: sorguların ve anahtarların boyutu (genişliği) ($d$) ile değerlerin boyutu ($d_v$)

<!--en:3c50e9f1-->
* $H$, $d_h$: dikkat başı sayısı ve baş başına boyut, $d_h = d/H$ (:numref:`sec_multihead-attention`)

<!--en:c58b3d4a-->
## Durum Uzayı Modelleri

<!--en:a2a7e4cc-->
Bu semboller :numref:`chap_modern_rnn` içinde tanıtılır.

<!--en:5c0964d0-->
* $\mathbf{A}$, $\mathbf{B}$, $\mathbf{C}$, $D$: bir durum uzayı modelinin durum geçiş matrisi, girdi izdüşümü, çıktı okuması ve doğrudan geçiş (atlama) terimi (:numref:`subsec_state-space`)

<!--en:b0759425-->
* $N$: kanal başına gizil durum boyutu

<!--en:403dc13d-->
* $\lambda_n$: karşılık gelen durum bileşeni adım başına $e^{\Delta \lambda_n}$ oranında sönümlenen köşegen bir durum matrisinin $n^\textrm{th}$ köşegen elemanı (hızı)

<!--en:e3625723-->
* $\Delta$, $\Delta_t$: ayrıklaştırma adım büyüklüğü (:numref:`subsec_zoh`) ve Mamba içindeki girdiye bağlı (seçici) karşılığı (:numref:`sec_mamba`)

<!--en:c55e8f68-->
* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$: $\mathbf{v}_t \mathbf{k}_t^\top$ dış çarpımlarıyla güncellenen ve bir $\mathbf{q}_t$ sorgusuyla okunan matris değerli bir yinelemeli durum (:numref:`sec_matrix-state`); burada anahtar boyutu, $d_v$ değer boyutunun yanında $d_k$ olarak yazılır

<!--en:34b5c20e-->
* $\beta_t$: delta güncelleme kuralının yazma şiddeti (öğrenme oranı) (:numref:`sec_deltanet`)

<!--en:cbe6efec-->
## Pekiştirmeli Öğrenme

<!--en:c96e7fff-->
Bu semboller :numref:`chap_reinforcement_learning` ve :numref:`chap_deep_rl` genelinde kullanılır; :numref:`tab_rl_notation` her sembolün tanımlandığı yerle birlikte eksiksiz bir döküm sunar.

<!--en:599d1165-->
* $\mathcal{S}$, $\mathcal{A}$: durum uzayı ve eylem uzayı

<!--en:001349d1-->
* $s_t$, $a_t$, $r_t$: $t$ zaman adımındaki durum, eylem ve skaler ödül

<!--en:44054002-->
* $P(s' \mid s, a)$: $a$ eylemi altında $s$ durumundan $s'$ durumuna geçiş olasılığını veren Markov geçiş çekirdeği

<!--en:06cd841a-->
* $r(s, a)$: $s$ durumunda $a$ eylemini seçmenin beklenen anlık ödülü

<!--en:279ca80d-->
* $\gamma$: iskonto faktörü, $\gamma \in [0, 1)$

<!--en:21544d8c-->
* $\tau$, $R(\tau)$: bir $(s_0, a_0, r_0, s_1, \ldots)$ yörüngesi ve iskontolu getirisi $R(\tau) = \sum_t \gamma^t r_t$

<!--en:ac408b2c-->
* $\pi(a \mid s)$: $s$ durumunda $a$ eylemini seçme olasılığını veren stokastik bir politika; belirlenimci bir politika için $\pi(s)$ seçilen eylemi gösterir

<!--en:5f6b338a-->
* $\pi_\theta$, $J(\theta)$: $\theta$ parametreli bir politika ve beklenen iskontolu getirisi

<!--en:2e31653a-->
* $V^\pi(s)$, $Q^\pi(s, a)$: $\pi$ politikası altındaki durum-değer ve eylem-değer fonksiyonları ($s$ durumundan başlayarak ve $s$ durumunda $a$ eylemini seçtikten sonra başlayarak beklenen getiri)

<!--en:a7e33bab-->
* $V^*$, $Q^*$: en iyi durum-değer ve eylem-değer fonksiyonları

<!--en:32e96a75-->
* $A^\pi(s, a)$: avantaj fonksiyonu, $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$

<!--en:dc80fa03-->
* $\delta_t$: $t$ adımındaki zamansal fark (TD) hatası

<!--en:c3a2bb6c-->
* $\epsilon$: $\epsilon$-açgözlü eylem seçimindeki keşif olasılığı

<!--en:f351aaeb-->
## Üretici Çekişmeli Ağlar

<!--en:f1166b6a-->
Bu semboller :numref:`chap_gans` kapsamındadır; :numref:`tab_gan_notation` her sembolü tanımlandığı yerle ve literatürdeki yaygın alternatifleriyle birlikte sıralar.

<!--en:4bbfd87f-->
* $p$, $q$, $m$: gerçek veri yoğunluğu, üreticinin model yoğunluğu ve bunların eşit karışımı $m = \tfrac12(p + q)$

<!--en:823ac510-->
* $x \sim p$, $x' \sim q$: veri dağılımından çekilen gerçek bir örnek ve üreticiden çekilen yapay bir örnek

<!--en:4d71ce16-->
* $y$: bir örneğin ikili kaynak etiketi (gerçek veri için $y = 1$ ve üretilen örnekler için $y = 0$)

<!--en:e87417c0-->
* $z$, $G$: gizil gürültü değişkeni ve $x' = G(z)$ çıktısını üreten üretici ağ

<!--en:36103bee-->
* $D$: eleştirmenin (veya ayırt edicinin) gerçeklik logiti; öyle ki $\sigma(D(x))$, $x$ örneğinin gerçek olma tahminî olasılığını temsil eder

<!--en:08d42f7f-->
* $V$: minimaks logaritmik kayıp oyununun değer fonksiyonu

<!--en:e8ec8891-->
* $\rho = p/q$, $\lambda = \log \rho$: olabilirlik oranı (yoğunluk oranı) ve logaritmik yoğunluk oranı

<!--en:20f2df45-->
* $\eta = p/(p + q)$: bir örneğin gerçek olmasına ilişkin Bayes açısından en iyi sınıf sonsal olasılığı (:numref:`chap_gans` kapsamında optimize edici adım büyüklüğünün $\eta$ yerine $h$ olarak yazıldığına dikkat edin)

<!--en:180c1813-->
* $f$, $D_f$: bir ıraksama fonksiyonu ve onun $f$-ıraksaması

<!--en:2d61659e-->
* $\Phi$, $d_{\mathrm{Rp}}$: eşleştirme (göreli) amacı ve en iyi eleştirmendeki değeri

<!--en:f0ad3ecb-->
* $\gamma$, $R_1$, $R_2$: gradyan cezası ağırlığı ile gerçek veri ($R_1$) ve üretilen örnekler ($R_2$) üzerinde hesaplanan sıfır merkezli gradyan cezaları

<!--en:29b79ea9-->
* $c$: sınıf etiketi veya metin istemi gibi bir koşullama değişkeni

<!--en:f23c6307-->
## Difüzyon Modelleri

<!--en:03ec2647-->
Bu semboller :numref:`chap_diffusion` kapsamındadır ve :numref:`chap_mdl-dynamics` (:numref:`tab_mdl-dyn-notation`) uzlaşımlarıyla uyumludur. Bu kitap boyunca tek ve birleşik bir zaman yönü kullanıyoruz: temiz veri $t = 0$ anında, saf gürültü $t = 1$ anında yer alır ve üretici örnekleyiciler $t = 1$ anından $t = 0$ anına doğru geriye doğru integral alır. (Bazı akış eşleştirme makalelerinin bu uzlaşımı tersine çevirdiğine dikkat edin; bkz. :numref:`sec_diffusion-gaussian-paths`.) İlgili semboller, makalelerin bunlar için kullandığı gösterimlerle birlikte :numref:`tab_diffusion-notation` içinde bir araya getirilmiştir.

<!--en:4467f835-->
* $\mathbf{x}_0$, $\boldsymbol{\epsilon}$: temiz bir veri noktası ve bağımsız bir standart Gauss gürültü vektörü, $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$

<!--en:e2a8f576-->
* $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$: bir Gauss olasılık yolu boyunca $t \in [0, 1]$ anındaki gürültülü durum

<!--en:cafaa6cb-->
* $\alpha_t$, $\sigma_t$: yol boyunca sinyal ve gürültü çizelgesi katsayıları (bir öğrenme oranından veya verinin standart sapmasından farklıdır)

<!--en:65ffe1b2-->
* $\bar\alpha_t = \alpha_t^2$, $\beta(t)$: varyansı koruyan yolun karesel sinyal katsayısı ve hızı (:numref:`sec_diffusion-gaussian-paths`)

<!--en:fe3627af-->
* $k$, $T$, $\beta_k$: DDPM zincirinin bir adımı, adım sayısı ve $k$ adımında eklenen varyans (:numref:`sec_diffusion-gaussian-paths`)

<!--en:1806198a-->
* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$: temiz verideki ($t=0$) $+\infty$ değerinden saf gürültüdeki ($t=1$) $-\infty$ değerine monoton olarak azalan logaritmik sinyal-gürültü oranı (log-SNR)

<!--en:83b101f7-->
* $p_t$, $\nabla \log p_t$: $t$ anında $\mathbf{x}_t$ değişkeninin marjinal yoğunluğu ve skor fonksiyonu

<!--en:871a4b2a-->
* $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol{\epsilon}}$: bir gürültü giderme ağının tahmin ettiği $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ ve $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ sonsal beklentileri

<!--en:3d2c85b6-->
* $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol{\theta}}$, $\hat{\mathbf{u}}$: örnekleri yol boyunca taşıyan olasılık akışı hız alanı, onu yaklaşıkamak üzere eğitilen $\boldsymbol{\theta}$ parametreli bir sinir ağı ve bu ağın tahmin ettiği hız

<!--en:1a3753de-->
* $\bar{\mathbf{x}} = \mathbf{x}_t / \alpha_t$, $\bar\sigma = \sigma_t / \alpha_t$: her Gauss yolunun $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma \boldsymbol{\epsilon}$ biçimini aldığı ve örnekleyicilerin adımlarını attığı koordinatlar (:numref:`sec_diffusion-integration`); burada üst çizgi $\bar\alpha_t = \alpha_t^2$ ifadesinde gösterdiği kareyi değil, $\alpha_t$ ile bölmeyi ifade eder

<!--en:90803d42-->
* $\mathbf{v} = \alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0$: $\mathbf{v}$-tahminindeki hedef vektör (:numref:`sec_diffusion-gaussian-paths`)

<!--en:ee4944bd-->
* $\tilde{\mathbf{u}}$: sınıflandırıcısız kılavuzlamalı hız alanı (:numref:`subsec_diffusion-images-guided`)

<!--en:853446e5-->
* $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$, $\mathbf{u}_{\textrm{ref}}$: $t$ ile $s$ zamanları arasındaki ortalama hız ve az adımlı damıtım kayıplarında kullanılan referans hız (bir öğretmen modelin $\hat{\mathbf{u}}$ tahmini ya da $\boldsymbol{\epsilon} - \mathbf{x}_0$ koşullu hızı) (:numref:`sec_diffusion-few-step`)

<!--en:0c6982e3-->
* $c$, $\gamma$: bir koşullama sinyali ve kılavuzlama ölçeği (:numref:`subsec_diffusion-images-guided`)

<!--en:75498650-->
[Tartışmalar](https://d2l.discourse.group/t/25)
