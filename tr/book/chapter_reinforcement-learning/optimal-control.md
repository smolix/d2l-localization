<!--en:e68f4615-->
# Optimal Denetim, LQR ve Model Öngörülü Denetim

<!--en:25f0563b-->
Dinamik programlama (:numref:`sec_valueiter`) kaygan gölü Bellman optimalite denklemi her hücrede sağlanana dek on altı durum değerinden oluşan bir tabloyu tarayarak çözdü ve Q-öğrenmesinden davranış klonlamaya kadar o zamandan beri gördüğümüz her yöntem durum başına bir tablo satırı tuttu. Peki durum :numref:`sec_mdp` içindeki araçta olduğu gibi konumlardan, açılardan ve hızlardan oluşan sürekli bir $\mathbf{x}_t \in \mathbb{R}^d$ vektörü olduğunda ve eylem bilinen $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ dinamikleri üzerinden etki eden sürekli bir $\mathbf{u}_t \in \mathbb{R}^m$ kontrolü olduğunda ne olur? Izgaralar ölçeklenmez: $d$ koordinatın her birini $100$ kutuya bölmek $100^d$ hücre üretir; bu da Bellman'ın *boyutsallık lanetidir* :cite:`BellmanDPBook`.

<!--en:2d9364b2-->
Denetim kuramı bu problemi sürekli durum ve eylem uzaylarında derin pekiştirmeli öğrenmeden çok önce, :citet:`Kalman.1960` çalışmasına dayanan cebirsel bir gözlemden başlayarak çözdü. Geçiş dinamikleri durum ve denetimde doğrusal olduğunda ve tek adımlık maliyet her ikisinde karesel olduğunda Bellman'ın geriye doğru dinamik programlaması her adımda değer fonksiyonunun karesel biçimini korur. $100^d$ elemanlı bir tablo yerine tam değer fonksiyonu $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$, $d(d+1)/2$ bağımsız sayıya sahip simetrik bir $d \times d$ matrisi olan $\mathbf{P}_t$ ile parametrelendirilir. Bellman geri aktarımı *Riccati özyinelemesine* indirgenir ve en iyi politika doğrusal bir durum geri besleme yasası olan $\mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t$ biçimini alır: *doğrusal-karesel düzenleyici* (LQR) :cite:`Kalman.1960,Anderson.Moore.2007`.

<!--en:347d1d6a-->
Çoğu fiziksel sistem doğrusal değildir ve eyleyiciler doyuma ulaşır. İki fikir LQR yöntemini doğrusal olmayan sürekli denetime genişletir ve modern yörünge optimizasyonu ile robotiğin omurgasını oluşturur :cite:`Tedrake.2023,Bertsekas.2025`. İlk olarak *yinelemeli LQR* (iLQR) :cite:`Li.Todorov.2004`, aday bir yörünge etrafında doğrusal olmayan dinamikleri tekrar tekrar doğrusallaştırır ve maliyeti kareselleştirerek ileri geçişte yörüngeyi iyileştirmek üzere geri geçişte zamanla değişen bir LQR problemi çözer. İkinci olarak *model öngörülü denetim* (MPC) :cite:`Rawlings.Mayne.Diehl.2017`, sonlu ufuklu yörünge optimizasyonunu kapalı döngü bir politikaya dönüştürür: her $t$ adımında ölçülen mevcut $\mathbf{x}_t$ durumundan başlayarak kayan bir ileri bakış ufku üzerinde denetim problemini yeniden çözer, yalnızca ilk $\mathbf{u}_{t|t}^*$ denetimini uygular ve $t+1$ adımında yeniden planlar. Bu bölüm LQR, iLQR ve kayan ufuklu MPC yöntemlerini geliştirerek yerel doğrusal geri beslemenin nerede yeterli olduğunu, doğrusal olmayan enerji pompalamanın nerede gerektiğini ve MPC'nin :numref:`sec_model_based` içindeki öğrenilmiş sinirsel dinamiklerle planlamaya nasıl zemin hazırladığını gösterir.

<!--en:ad8ea4d7-->
## Doğrusal-Karesel Düzenleme

<!--en:f01a288f-->
### Durum Uzayı Dinamikleri ve Karesel Maliyetler

<!--en:fc623c45-->
Denetim gösteriminde sürekli bir durum $\mathbf{x}_t \in \mathbb{R}^d$ ve bir eylem (veya denetim girdisi) $\mathbf{u}_t \in \mathbb{R}^m$ olarak yazılır. Pekiştirmeli öğrenme bir $r(\mathbf{x}_t, \mathbf{u}_t)$ ödülünü maksimize ederken, optimal denetim bir $c(\mathbf{x}_t, \mathbf{u}_t) = -r(\mathbf{x}_t, \mathbf{u}_t)$ aşama maliyetini en aza indirir. Ayrık zamanlı doğrusal bir sistem şöyle evrilir:

<!--en:7c80c399-->
burada $\mathbf{A} \in \mathbb{R}^{d \times d}$ durum geçiş matrisi ve $\mathbf{B} \in \mathbb{R}^{d \times m}$ denetim girdisi matrisidir (:numref:`sec_mdl-odes-solvers` içindeki doğrusal ODE'lerin ayrık zamanlı karşılığı). Hedef durum $\mathbf{x} = \mathbf{0}$ orijinidir. $H$ adımlık sonlu bir ufuk üzerinde toplam karesel maliyeti en aza indiririz:

<!--en:8e23e83b-->
burada $\mathbf{Q} \succeq \mathbf{0}$ ve $\mathbf{Q}_H \succeq \mathbf{0}$ simetrik pozitif yarı tanımlı $d \times d$ durum maliyet matrisleri, $\mathbf{R} \succ \mathbf{0}$ ise simetrik pozitif tanımlı $m \times m$ kontrol maliyet matrisidir. $\mathbf{R} \succ \mathbf{0}$ koşulunu istemek büyük kontrol çabalarının her zaman pozitif bir ceza taşımasını sağlar; böylece $\mathbf{u}_t$ üzerindeki tek adımlık minimizasyonun biricik bir sonlu çözümü olur.

<!--en:6f1c41ad-->
### Tam Sürekli Dinamik Programlama ve Riccati Özyinelemesi

<!--en:be89e91c-->
$V_t(\mathbf{x})$, $t \in \{0, \ldots, H\}$ adımında $\mathbf{x}$ durumundan itibaren en iyi kalan maliyet olsun. $t = H$ sonlanma adımında geriye hiçbir kontrol kalmaz ve $\mathbf{P}_H = \mathbf{Q}_H$ olmak üzere $V_H(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_H \mathbf{x}$ olur. $t+1$ adımından $t$ adımına geriye doğru ilerlerken Bellman optimalite denkleminin (:numref:`sec_valueiter`) sonlu ufuklu biçimi şunu ifade eder:

<!--en:1458829c-->
Geriye doğru tümevarımla simetrik pozitif yarı tanımlı bir $\mathbf{P}_{t+1} \succeq \mathbf{0}$ matrisi için $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top \mathbf{P}_{t+1} \mathbf{x}'$ olduğunu varsayalım. $\mathbf{x}' = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$ ifadesini yerine koymak parantez içindeki $Q_t(\mathbf{x}, \mathbf{u})$ eylem-değer fonksiyonunu $\mathbf{u}$ cinsinden kesin dışbükey bir karesel biçime açar:

<!--en:b406a119-->
$\mathbf{u}$ değişkenine göre gradyanı sıfıra eşitlemek,

<!--en:36c6c7ef-->
biricik en iyi denetimi kapalı biçimde verir:

<!--en:92801560-->
$\mathbf{u} = -\mathbf{K}_t \mathbf{x}$ ifadesini $Q_t(\mathbf{x}, \mathbf{u})$ içinde yeniden yerine koymak, $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ fonksiyonunun tamamen karesel kaldığını doğrular; burada $\mathbf{P}_t$ geriye doğru *ayrık zamanlı Riccati özyinelemesine* uyar:

<!--en:bad37c53-->
Özyineleme $\mathbf{P}_H = \mathbf{Q}_H$ matrisinden geriye doğru bir kez çalışır ve bunu yapmak için hiçbir duruma ihtiyaç duymaz. Sistemi çalıştırmak bundan sonra ucuzdur: :numref:`fig_rl_lqr_loop` içinde gösterildiği gibi her adımda denetleyici $\mathbf{x}_t$ durumunu ölçer ve saklanan bir kazançla çarpar.

<!--en:5e9dfeb3-->
![Kapalı döngüde LQR. Denetleyici ölçülen $\mathbf{x}_t$ durumunu $-\mathbf{K}_t$ kazancıyla çarpar, sistem (denetim terimleriyle *tesis*) sonraki durumla yanıt verir ve sırası geldiğinde o durum da ölçülür. Tüm kazançlar döngü başlamadan önce geriye doğru Riccati özyinelemesiyle hesaplanır.](../img/mdl-rl-lqr-loop.svg)

<!--en:f92e6997-->
:eqref:`eq_lqr_gain` ve :eqref:`eq_riccati_recursion` bağıntılarının üç özelliği vurgulanmaya değerdir:

<!--en:b3867507-->
1. **Boyutsallık laneti yoktur:** Her Bellman geri aktarımı sonsuz bir $\mathbb{R}^m$ eylem uzayı ve tüm $\mathbb{R}^d$ durumları üzerindeki minimizasyonu $\mathbf{P}_{t+1}$ üzerinde $O(d^3 + m^3)$ matris işlemiyle değiştirir.

<!--en:984fbcb8-->
2. **Doğrusal geri besleme kazancı:** En iyi $\pi_t^*(\mathbf{x}) = -\mathbf{K}_t \mathbf{x}$ politikası durumda doğrusaldır ve $\mathbf{K}_t \in \mathbb{R}^{m \times d}$ kazanç matrisi başlangıç durumu $\mathbf{x}_0$ değerine değil yalnızca $(\mathbf{A}, \mathbf{B}, \mathbf{Q}, \mathbf{R})$ dörtlüsüne bağlıdır.

<!--en:f5827be8-->
3. **Belirlilik eşdeğerliği:** Geçişe kovaryansı $\boldsymbol{\Sigma}$ olan sıfır ortalamalı bağımsız $\mathbf{w}_t$ gürültüsü eklense bile ($\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$), $\mathbb{E}[\mathbf{w}_t^\top \mathbf{P}_{t+1}(\mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t)]$ çapraz terimi sıfırlanır ve en iyi geri besleme matrisi $\mathbf{K}_t$ hiç değişmeden değer fonksiyonuna yalnızca $\textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ sabitini ekler (alıştırma :exref:`ex_optimal-control-certainty-equivalence`).

<!--en:02354bfa-->
$H \to \infty$ ufku büyürken (standart denetlenebilirlik ve gözlemlenebilirlik koşulları altında), $\mathbf{P}_t$ matrisi *Ayrık Cebirsel Riccati Denkleminin* (DARE) durağan bir $\mathbf{P}_\infty$ çözümüne yakınsar ve zamandan bağımsız $\mathbf{u}_t = -\mathbf{K}_\infty \mathbf{x}_t$ denetleyicisi $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ matrisinin her özdeğeri kesin biçimde birim çemberin içinde kalacak, yani $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) < 1$ olacak biçimde kapalı döngü $\mathbf{x}_{t+1} = (\mathbf{A} - \mathbf{B}\mathbf{K}_\infty)\mathbf{x}_t$ dinamiklerini kararlı hale getirir.

<!--en:b52bbe6e-->
### Çift İntegratör

<!--en:48209fb7-->
`riccati_lqr` fonksiyonunu :numref:`sec_mdp` içindeki durum genişletme örneğinde yer alan araç üzerinde sınıyoruz: durumu $\mathbf{x}_t = (p_t, v_t)^\top$ (konum ve hız), kontrolü $u_t$ (ivme) ve zaman adımı $\Delta t = 0.1$ olan bir doğru boyunca hareket eden birim kütle. Newton yasalarına göre $p_{t+1} = p_t + v_t \Delta t + \frac{1}{2} u_t \Delta t^2$ ve $v_{t+1} = v_t + u_t \Delta t$ olur. Konum ve hız sapmalarını $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ ile cezalandırıyor ve $\mathbf{R} = [r_u]$ içindeki $r_u \in \{0.01, 0.10, 1.00\}$ denetim çabası ağırlığını tarıyoruz:

<!--en:593574f7-->
Üç denetim çabası cezası altında $\mathbf{x}_0 = (1, 0)^\top$ başlangıcından itibaren kapalı döngü $p_t$ konum yörüngelerini de çizebiliriz:

<!--en:deb10f65-->
Durağan $u_t^* = -k_p p_t - k_v v_t$ geri besleme yasasının iki bileşenine bakın: dinamik programlama, $k_p$ kazancıyla $p_t$ konum hatasına karşı iten ve $k_v$ kazancıyla $v_t$ hızını sönümleyen bir *oransal-türevsel* (PD) denetleyiciyi kendiliğinden türetir. Denetim çabası ucuz olduğunda ($R = 0.01$), LQR durum normunu her adımda $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) = 0.761$ hızında daraltan atılgan $\mathbf{K}_\infty = [7.613, 4.585]$ kazançları seçer; denetim çabası pahalı olduğunda ($R = 1.00$), $\rho = 0.930$ daralma hızına ve daha yüksek birikimli $V_0(\mathbf{x}_0) = \mathbf{x}_0^\top \mathbf{P}_\infty \mathbf{x}_0$ maliyetine ($6.02$ karşısında $P_{00} = 15.00$) sahip yumuşak $\mathbf{K}_\infty = [0.930, 1.395]$ ivmeleri kullanır.

<!--en:38ae19ce-->
## Doğrusal Olmayan Bir Sistemi Denge Noktası Etrafında Doğrusallaştırma

<!--en:d141faa3-->
### `Pendulum-v1` Ortamının Analitik Doğrusallaştırılması

<!--en:5ba48bcf-->
Şimdi bu bölümün geri kalanı ve :numref:`chap_deep_rl` boyunca bize eşlik edecek fiziksel bir kıyaslama testini ele alalım: ters sarkaç (`Pendulum-v1`). Kütlesi $m = 1$ ve uzunluğu $l = 1$ olan katı bir çubuk $g = 10$ yerçekimi altında bir ucundan mafsallanır ve sınırlı bir $u_t \in [-2, 2]$ motor torkuyla sürülür. Sürekli durumu $\mathbf{x}_t = (\vartheta_t, \dot\vartheta_t)^\top$ şeklindedir; burada $\vartheta_t$ dik düşeyden ölçülen açı ($\vartheta = 0$ dik, $\vartheta = \pi$ dümdüz aşağı sarkan) ve $\dot\vartheta_t \in [-8, 8]$ açısal hızdır. Yatay konumdaki ($\vartheta = \pi/2$) tepe yerçekimi torku $mgl/2 = 5 > 2$ olduğundan motor *eksik tahriklidir*: çubuğu en alttan en tepeye tek bir itişte doğrudan kaldıramaz. $\Delta t = 0.05\text{ s}$ süreli bir benzetici adımı boyunca yarı örtük Euler geçişi $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ şöyledir:

<!--en:4ad09bd2-->
ve açısal hız $[-8, 8]$ aralığına kırpılır. Her adım $c(\vartheta_t, \dot\vartheta_t, u_t) = \vartheta_t^2 + 0.1\,\dot\vartheta_t^2 + 0.001\,u_t^2$ karesel aşama maliyetine yol açar ($\vartheta_t$ açısı $[-\pi, \pi]$ aralığına sarılmış olup $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ ve $\mathbf{R} = [[0.001]]$ matrislerine karşılık gelir) veya eşdeğer biçimde $r_t = -c(\vartheta_t, \dot\vartheta_t, u_t)$ ödülünü yayar. Standart kıyaslama epizotları $200$ adım ($10\text{ s}$) boyunca çalışır: kontrolsüz bir sarkaç yaklaşık $-1{,}200$ ile $-1{,}500$ arasında puan alırken, çubuğu yukarı savurup dik biçimde dengede tutan bir denetleyici kıyaslama testinin rastgele başlangıç durumları üzerinde ortalama yaklaşık $-200$ veya daha iyi puan alır. Burada doğrudan :eqref:`eq_pendulum_discrete` ile verilen bilinen hareket denklemleriyle planlama yapıyoruz; :numref:`sec_deeprl`, :numref:`sec_sac` ve :numref:`sec_model_based`, etmenin fiziği bilmeden eylemde bulunması veya bir dinamik modeli öğrenmesi gerektiğinde tam olarak bu sarkaç kıyaslamasına geri dönecektir.

<!--en:8552cd51-->
Sıfır tork $u^* = 0$ ile dik $\mathbf{x}^* = (0, 0)^\top$ duruşu bir sabit noktadır: $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$. Herhangi bir $(\bar{\mathbf{x}}, \bar{u})$ referans çiftinin yakınında birinci mertebe bir Taylor açılımı doğrusal olmayan geçişe $\delta\mathbf{x}_t = \mathbf{x}_t - \bar{\mathbf{x}}$ ve $\delta u_t = u_t - \bar{u}$ sapmaları cinsinden yerel bir doğrusal modelle yaklaşıklama yapar:

<!--en:87d91525-->
:eqref:`eq_pendulum_discrete` ifadesinin $(\vartheta_t, \dot\vartheta_t)$ ve $u_t$ değişkenlerine göre türevini almak $\partial\dot\vartheta_{t+1}/\partial\vartheta_t = \frac{3g}{2l}\cos(\vartheta_t)\Delta t$ ve $\partial\dot\vartheta_{t+1}/\partial u_t = \frac{3}{ml^2}\Delta t$ bağıntılarını verir:

<!--en:6ff9e26c-->
Dik sabit noktada açık döngü Jacobi matrisi $\mathbf{A}$, kararsız bir $\lambda_1 = 1.2133 > 1$ özdeğerine sahiptir: :numref:`sec_mdl-odes-solvers` içindeki faz portresinde görüldüğü gibi her küçük eğilme adım başına $21\%$ oranının üzerinde üstel olarak büyür. Riccati özyinelemesini `Pendulum-v1` maliyet matrisleri $\mathbf{Q} = \textrm{diag}(1, 0.1)$ ve $\mathbf{R} = [[0.001]]$ ile çözmek, kapalı döngü özdeğerlerinin her ikisini de birim çemberin içine ($\lambda_1 = 0.8537, \lambda_2 = 0.2467$) çeken $\mathbf{K}_\infty = [19.693, 5.263]$ geri besleme kazancını üretir.

<!--en:929b3736-->
### Tork Doyumu ve Çekim Havzası

<!--en:bf42e44a-->
Motor torku $[-2, 2]$ aralığına kırpıldığında bu doğrusal denetleyici sarkacı tepeden ne kadar uzakta yakalayabilir? Sarkacı aşağı çeken yerçekimi torku $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$ iken motor en fazla $|u| = 2$ sağlar. $|\vartheta| > \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$) olur olmaz yerçekimi motorun tepe tutma torkunu aşar. Durağan haldeki beş $\vartheta_0$ başlangıç açısından tam doğrusal olmayan sarkaç üzerinde kırpılmış $u_t = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}_t, -2, 2)$ LQR politikasını sınıyoruz:

<!--en:e0b29754-->
Statik tutma eşiğinin içinde ($\vartheta_0 = 0.20$ ve $0.40\text{ rad}$), doğrusal LQR sıfıra yakın maliyetle (getiriler $-0.32$ ve $-2.97$) sarkacı doğrudan dik konuma ($\vartheta_{200} = 0.000$) sürer. Bu eşiğin hemen dışında ($\vartheta_0 = 0.50\text{ rad}$), tam negatif $u = -2$ torku düşüşü durduramaz ve çubuk 200 adım sonrasında hâlâ en alt noktadan salınmayı sürdürür (getiri $-770.94$). Eşiğin ötesinde sonuç artık $\vartheta_0$ açısından monoton değildir. $0.60\text{ rad}$ değerinden çubuk aynı şekilde düşer, ancak birkaç salınımdan sonra kırpılmış denetleyicinin yakalayabileceği kadar yavaş yukarı çıkar (getiri $-546.37$). Bu denetim değil şanstır. En alt noktadan ($\vartheta_0 = \pi$) doğrusal denetleyici $-1471.86$ kazanır ve hiçbir zaman tepeye ulaşamaz. Motor eksik tahrikli olduğundan ($u_{\max} = 2 < 5$), $\vartheta_0 = \pi$ noktasından yukarı savurmak *enerji pompalama* gerektirir: kinetik ve potansiyel enerji biriktirmek üzere bir yönde itmek, sarkaç en alt noktadan geri salınırken torku tersine çevirmek ve ancak çubuk üst yakalama havzasına tırmandığında dik dengelemeye geçmek.

<!--en:6782f321-->
## Yinelemeli LQR ile Doğrusal Olmayan Yörünge Optimizasyonu

<!--en:eaf66320-->
### Bir Yörünge Boyunca Doğrusallaştırma

<!--en:7af0af04-->
$(\mathbf{0}, 0)$ noktasındaki tek bir doğrusallaştırma $\vartheta_0 = \pi$ konumundan başlayan bir salınım boyunca doğrusal olmayan sin$(\vartheta)$ eğriliği hakkında hiçbir şey bilmez. Diferansiyel dinamik programlamanın :cite:`Mayne.1966` bir Gauss-Newton türevi olan *yinelemeli doğrusal-karesel düzenleme* (iLQR) :cite:`Li.Todorov.2004`, bunun yerine tüm bir nominal yörünge etrafında doğrusallaştırma yapar.

<!--en:38d13582-->
Sert kırpma köşeleri olmadan $u_t \in [-2, 2]$ tork sınırını düzgün biçimde dayatmak için kısıtsız bir $v_t \in \mathbb{R}$ denetim değişkeni aracılığıyla $u_t = 2\tanh(v_t)$ parametrelendirmesi yapıyoruz. Herhangi bir $\bar{v}_{0:H-1}$ nominal denetim dizisi ve gerçek doğrusal olmayan $\mathbf{x}_{t+1} = f(\mathbf{x}_t, v_t)$ dinamikleri altındaki $\bar{\mathbf{x}}_{0:H}$ ileri açılımı verildiğinde (aşağıdaki yukarı savurmanın hiç ulaşmadığı hız kırpması olmadan), iLQR yönteminin her yinelemesi iki geçiş yapar:

<!--en:afcc99c6-->
1. **$(\bar{\mathbf{x}}_{0:H}, \bar{v}_{0:H-1})$ boyunca geriye doğru Riccati geçişi:** Her $t = H-1, \ldots, 0$ adımında yerel $\mathbf{A}_t = \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}_t, \bar{v}_t)$ ve $\mathbf{B}_t = \frac{\partial f}{\partial v}(\bar{\mathbf{x}}_t, \bar{v}_t)$ Jacobi matrislerini hesaplayın ve aşama maliyeti gradyanları $(\boldsymbol{\ell}_{\mathbf{x},t}, \ell_{v,t})$, Hesse matrisleri $(\mathbf{L}_{\mathbf{x}\mathbf{x},t}, \ell_{vv,t})$ ile sonraki adımın değer gradyanı $\mathbf{v}_{\mathbf{x},t+1}$ ve Hesse matrisi $\mathbf{V}_{\mathbf{x}\mathbf{x},t+1}$ üzerinden $\delta Q_t(\delta\mathbf{x}_t, \delta v_t)$ eylem-değer tedirgimesinin ikinci mertebe bir Taylor yaklaşıklamasını oluşturun:

   $$
   \begin{aligned}
   \mathbf{q}_{\mathbf{x},t} &= \boldsymbol{\ell}_{\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \qquad q_{v,t} = \ell_{v,t} + \mathbf{B}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \\
   \mathbf{Q}_{\mathbf{x}\mathbf{x},t} &= \mathbf{L}_{\mathbf{x}\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \qquad \mathbf{q}_{v\mathbf{x},t} = \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \\
   q_{vv,t} &= \ell_{vv,t} + \mu + \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{B}_t,
   \end{aligned}
   $$

   burada $\mu > 0$ bir Levenberg-Marquardt sönümleme terimidir. $\delta v_t$ üzerinden en aza indirmek açık döngü bir $k_t = -q_{v,t}/q_{vv,t}$ ileri besleme adımını ve yerel bir $\mathbf{K}_t = -\mathbf{q}_{v\mathbf{x},t}/q_{vv,t}$ doğrusal geri besleme kazancını verir.

<!--en:361fe6f1-->
2. **Geri izlemeli doğru aramasıyla ileri açılım:** Doğrusal model yalnızca $(\bar{\mathbf{x}}_t, \bar{v}_t)$ yakınında doğru olduğundan $\alpha \in \{1, 1/2, 1/4, \ldots\}$ adım büyüklüğüyle *gerçek doğrusal olmayan dinamikleri* ileriye doğru koştururuz,

   $$
   \begin{aligned}
   v_t^{\textrm{new}} &= \bar{v}_t + \alpha\, k_t + \mathbf{K}_t(\mathbf{x}_t^{\textrm{new}} - \bar{\mathbf{x}}_t), \\
   \mathbf{x}_{t+1}^{\textrm{new}} &= f(\mathbf{x}_t^{\textrm{new}}, v_t^{\textrm{new}}),
   \end{aligned}
   $$
   :eqlabel:`eq_ilqr_forward`

   ve gerçek doğrusal olmayan yörünge maliyetini düşüren ilk $\alpha$ değerini kabul ederiz.

<!--en:d6d8b592-->
Yörünge maliyetinin bir tasarım ayrıntısı öğreticidir. $\vartheta_0 = \pi$ noktasından enerji pompalamak için sarkacın $\vartheta = 0$ yönüne hızla geri savrulmadan önce karşı tarafta $\vartheta > \pi$ bölgesine salınması gerekir. Erken her $t$ adımına ağır bir karesel $\vartheta_t^2$ cezası koyarsak yerel bir gradyan yöntemi geri salınım sırasında $\vartheta_t^2$ arttığı için $0$ noktasından uzağa salınmayı reddeder. Salınım aşamasında durum maliyetini hafif ($t < H - 20$ için $q_{\textrm{run}} = 0.02$) ve son yakalama penceresinde ağır ($t \geq H - 20$ için $q_T = 100$) ağırlıklandırmak, iLQR yönteminin erken adımları enerji pompalamak ve son adımları çubuğu $(\vartheta, \dot\vartheta) = (0, 0)$ konumuna kilitlemek için kullanmasına olanak tanır:

<!--en:6c2fa944-->
En alttaki $(\pi, 0)$ noktasından 35 yinelemede iLQR'nin keşfettiği yörüngeye bakın:

<!--en:eae7aee9-->
- **Adım 0 ila 10 (ilk geri salınım):** $\vartheta_{10} = 2.652\text{ rad}$ konumuna doğru sola iter ($u_0 = -1.782$).

<!--en:cfc48410-->
- **Adım 10 ila 30 (enerji pompalama aşaması):** Torku tersine çevirir ($u_{10} = +0.965 \to u_{20} = +1.681$) ve kütleçekimsel potansiyel enerji depolamak üzere sarkacı en alt noktadan geçirerek diğer taraftaki $\vartheta_{30} = 4.038\text{ rad}$ konumuna sürer.

<!--en:dc509d95-->
- **Adım 30 ila 60 (savurma ve yakalama aşaması):** Torku yeniden tersine çevirir ($u_{30} = -1.807 \to u_{40} = -1.832$), en alt noktadan $5.7\text{ rad/s}$ hıza kadar geçer ve yatay konumu ($\vartheta_{40} = 1.567\text{ rad}$) aşıp dik yakalama havzasına ($\vartheta_{50} = 0.375\text{ rad}$) tırmanırken hâlâ $\dot\vartheta_{40} = -4.440\text{ rad/s}$ hızla hareket eder; ardından tepede düzgün biçimde fren yaparak durur ($\vartheta_{60} = 0.0009\text{ rad}$, $\vartheta_{80} = 0.0001\text{ rad}$, $u_{80} = 0.000$).

<!--en:7e6e2474-->
Bu plan yerel bir en iyi çözümdür ve onu en iyi yukarı savurma planıyla karıştırmamalıyız. Her iLQR yinelemesi kendisine verilen yörüngeyi iyileştirir, dolayısıyla sonuç başlangıç kontrol dizisine bağlıdır. `ilqr_swingup` ilk 15 adım boyunca küçük bir itişten ($\bar{v}_t = 0.2$) ve sonrasında sıfırdan, sabit bir $\mu$ sönümlemesiyle başlar. Bu itiş önemlidir: $\bar{v} = 0$ değerinden başlatıldığında aynı 35 yineleme çubuğu tepede durağan hale getirmez. Başlangıç tahminine olan bu bağımlılık aşağıda yeniden karşımıza çıkar ve bir denetleyicinin bir darbeden sonra toparlanıp toparlanamayacağını belirler.

<!--en:64648dcc-->
## Kayan Ufuklu Model Öngörülü Denetim

<!--en:0701b5a3-->
### Açık Döngü Planları, Yerel Geri Besleme Tüpleri ve Çevrim İçi Yeniden Planlama

<!--en:a4d41115-->
En iyi bir $(\bar{\mathbf{x}}_{0:H}, \bar{u}_{0:H-1})$ yörüngesi henüz gürbüz bir denetleyici değildir. Planı üç biçimde yürütebiliriz:

<!--en:474eb915-->
1. **Açık döngü yürütme:** Önceden hesaplanan $\bar{u}_t$ dizisini gerçek $\mathbf{x}_t$ durumuna karşı kör biçimde uygulayın. Dik duruş kararsız bir eyer noktası olduğundan küçük bir bozucu etki veya sayısal sürüklenme bile yörüngeyi rotadan çıkarır.

<!--en:2f4c7d72-->
2. **Zamanla değişen LQR (TV-LQR) izlemesi:** iLQR yönteminin son geri geçişi sırasında hesaplanan yerel $\mathbf{K}_t$ geri besleme matrislerini kullanarak $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$ uygulayın. Bu yöntem sıfır çevrim içi planlama maliyetiyle nominal yörüngeyi yerel bir doğrusal geri besleme tüpüyle çevreler, ancak güçlü bir darbe $\mathbf{x}_t$ durumunu tüpün dışına, yeni bir yukarı savurma pompalamasının gerektiği bir bölgeye iterse başarısız olur.

<!--en:2f5b9dfe-->
3. **Kayan ufuklu model öngörülü denetim (MPC):** Her $t$ zaman adımında gerçek $\mathbf{x}_t$ durumunu gözlemleyin, $\mathbf{x}_t$ noktasından başlayan bir ileri bakış penceresi üzerinde sonlu ufuklu denetim problemini (önceki adımın planını bir adım kaydırarak sıcak başlatılmış biçimde) yeniden çözün, *yalnızca ilk* $u_{t|t}^*$ *denetimini* uygulayın ve $t+1$ adımında tekrarlayın :cite:`Rawlings.Mayne.Diehl.2017`.

<!--en:1b060e36-->
Bizim `mpc_action` fonksiyonumuz üçüncü şemanın iki ayrıntısını karara bağlar. Birincisi pencerenin uzunluğudur. Kaydırılmış plan kendisinden önceki plandan bir adım daha kısadır; dolayısıyla pencere nominal planın 80 adımından başlar ve onunla birlikte küçülür. Geriye `H_min` $= 25$ adım kaldığında plan sıfırlarla dolgulanır ve pencere o uzunlukta kaymayı sürdürür. İkinci ayrıntı sıcak başlatma başarısız olduğunda ne yapılacağıdır. iLQR yerel bir yöntem olduğundan sıcak başlatılmış bir plan, eski yörünge artık tepeye götürmese bile o yörüngenin yakınında kalır. Yeniden optimize edilen plan dik konumdan $0.2\text{ rad}$ değerinden daha uzakta biterse `mpc_action` onu atar ve `ilqr_swingup` fonksiyonunun varsayılan olarak kullandığı başlangıç itişinden itibaren `H_mpc` $= 60$ adım ($3\text{ s}$) üzerinde yeni bir yukarı savurma planlar.

<!--en:64104767-->
Sarkaç tam yatay konumu geçip dik yakalama havzasına doğru tırmanırken $t = 45$ adımında dış bir $\Delta\dot\vartheta \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ açısal hız darbesi sarkaca çarptığında $\mathbf{x}_0 = (\pi, 0)$ noktasından itibaren $T = 120$ adım boyunca üç denetleyicinin tümünü karşılaştırıyoruz:

<!--en:a744764b-->
:numref:`fig_rl_optimal_control` bu bölümün üç aşamasını yan yana koyar: dik denge etrafındaki yerel LQR değer eşyükselti eğrileri ve tork doyumu sınırı, $(\vartheta, \dot\vartheta)$ faz düzlemindeki iLQR enerji pompalama yörüngesi ve $t = 45$ adımındaki güçlü $\Delta\dot\vartheta = +2.2\text{ rad/s}$ darbesi altında bozucu etki bastırma yörüngeleri.

<!--en:f1f9ce22-->
![Yerel LQR'den kayan ufuklu MPC'ye optimal denetim. (a) Dik LQR kalan maliyet eşyükselti eğrileri $V_\infty(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_\infty\mathbf{x}$ ve statik tutma sınırı $|\vartheta| \leq \arcsin(2/5) \approx 0.412\text{ rad}$ (noktalı çizgi): $\vartheta_0 = 0.40\text{ rad}$ noktasından başlamak orijine yakınsarken (mavi eğri), $\vartheta_0 = 0.50\text{ rad}$ motor torkunu $|u| \leq 2$ doyuma ulaştırır ve düşerek uzaklaşır (turuncu kesikli çizgi). (b) $(\vartheta, \dot\vartheta)$ faz düzleminde 80 adımlık iLQR yukarı savurma yörüngesi; en alt noktadan hızla dik $(0, 0)$ dengesine savrulmadan önce $(\pi, 0)$ konumundan $\vartheta_{30} = 4.04\text{ rad}$ açısına enerji pompalar. (c) $t = 45$ adımında ($2.25\text{ s}$, dikey noktalı çizgi) $\Delta\dot\vartheta = +2.2\text{ rad/s}$ darbesi çarptığında sarılmış $\vartheta_t$ açısı: açık döngü ve TV-LQR başarısız olurken kayan ufuklu MPC yeni bir yukarı savurma planlar ve $\vartheta = 0$ noktasına geri döner.](../img/mdl-rl-optimal-control.svg)

<!--en:c494df1b-->
Sarkaç kıyaslamamızdaki üç bozucu etki düzeyi üç denetleyiciyi net biçimde birbirinden ayırır:

<!--en:827bdd9c-->
- **Bozucu etki yok ($\Delta\dot\vartheta = 0.0$):** Üçü de sarkacı yukarı savurarak 120 adım boyunca $-332$ ile $-334$ arasında getiri kazanır. Bu değerler iki nedenden ötürü kıyaslama testi için belirtilen $-200$ düzeyinin altındadır. Kıyaslama testi rastgele başlangıçlar üzerinden ortalama alırken biz en kötü durum olan en alt noktadan başlıyoruz. Ayrıca iLQR getiriyi puanlayan sarkaç ödülünü değil, salınım sırasında hafif bir durum ağırlığına sahip kendi yörünge maliyetini en aza indirir. $t=80$ sonrasındaki son 40 adım boyunca açık döngü kararsız eyer noktasında $\vartheta_{120} = +0.075\text{ rad}$ değerine sürüklenmeye başlarken TV-LQR ve MPC $\vartheta_{120} = 0.000\text{ rad}$ değerini korur.

<!--en:bf667b07-->
- **Orta düzey bozucu etki ($\Delta\dot\vartheta = +0.5\text{ rad/s}$):** Açık döngü yürütme önceden hesaplanmış çizelgesinden sarsılarak çıkar, geri aşağı düşer ve $\vartheta_{120} = -2.939\text{ rad}$ değerinde biter (getiri $-502.3$). Hem TV-LQR ($\vartheta_{120} = -0.001\text{ rad}$, getiri $-333.9$) hem de MPC ($\vartheta_{120} = +0.000\text{ rad}$, getiri $-331.7$) itişi sönümler ve çubuğu dik konuma kilitler.

<!--en:9ba62eeb-->
- **Güçlü bozucu etki ($\Delta\dot\vartheta = +2.2\text{ rad/s}$):** Darbe yukarı tırmanışı durdurur ve sarkacı en alt noktaya doğru geri düşmeye gönderir. TV-LQR'nin eski nominal yörünge etrafındaki doğrusal geri beslemesi torkunu doyuma ulaştırır ve başarısız olur ($\vartheta_{120} = +1.959\text{ rad}$, getiri $-797.9$); çünkü toparlanmak eski yörüngenin doğrusal komşuluğunda bulunmayan yeni bir yukarı savurma pompalaması gerektirir. MPC sarkacı dik dengeye geri getirir ($\vartheta_{120} = 0.000\text{ rad}$, getiri $-558.2$) ve bunu yeniden tohumlama kuralına borçludur. Darbe adımında sıcak başlatılan plan tepeyi kaçırır, böylece `mpc_action` bozucu etki sonrası durumdan yeni bir yukarı savurma planlar ve oradan itibaren onu izler. Yalnızca sıcak başlatmadan yeniden planlama yapmak toparlanamazdı, çünkü sıcak başlatılan plan eski yörüngenin yakınında kalır.

<!--en:d06401f6-->
### Klasik Denetimden Pekiştirmeli Öğrenmeye

<!--en:ef0d2db7-->
:numref:`tab_control_vs_rl` klasik optimal denetim ile pekiştirmeli öğrenme arasındaki sözlüğü özetler ve bu bölümün gelecek kısımları ile :numref:`chap_deep_rl` içeriğinin LQR ve iLQR yöntemlerinin her varsayımını nasıl gevşettiğini gösterir:

<!--en:de521a8c-->
:Klasik optimal denetim ile pekiştirmeli öğrenme arasındaki köprü.

<!--en:b095358b-->
| Kavram | Klasik optimal denetim | Pekiştirmeli öğrenme |

<!--en:feae8bf9-->
| Değişkenler | durum $\mathbf{x}_t \in \mathbb{R}^d$, denetim $\mathbf{u}_t \in \mathbb{R}^m$ | durum $s_t \in \mathcal{S}$, eylem $a_t \in \mathcal{A}$ |

<!--en:a470ed08-->
| Amaç | birikimli maliyeti en aza indirmek $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ | beklenen iskontolu getiriyi maksimize etmek $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$ |

<!--en:97fdce49-->
| Değer fonksiyonu | kalan maliyet $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ (LQR) | durum değeri $V^\pi(s)$ veya eylem değeri $Q^\pi(s, a)$ |

<!--en:23e91ca9-->
| Bellman geri aktarımı | Riccati özyinelemesi :eqref:`eq_riccati_recursion` | Bellman beklenti / optimalite operatörü (:numref:`sec_valueiter`) |

<!--en:34993305-->
| Bilinen doğrusal olmayan fizik $f$ | gradyan tabanlı yörünge optimizasyonu (iLQR / DDP) + MPC | ağaç araması veya örnekleme tabanlı MPC (:numref:`sec_model_based`) |

<!--en:555994e6-->
| Bilinmeyen dinamikler, öğrenilmiş $\hat{f}_\phi$ | sistem tanılama + belirlilik eşdeğerli MPC | rastgele atış / CEM ile model tabanlı pekiştirmeli öğrenme (:numref:`sec_model_based`) |

<!--en:a912dbc4-->
| Bilinmeyen dinamikler, modelsiz | modelsiz uyarlamalı denetim | politika gradyanı (:numref:`sec_policygradient`, :numref:`sec_deeprl`), PPO (:numref:`sec_ppo`), DQN (:numref:`sec_dqn`), SAC (:numref:`sec_sac`) |

<!--en:a9ae8950-->
$f$ dinamikleri bilinmediğinde ve bir geçiş modeli oturtmadan eylemde bulunulması gerektiğinde geriye doğru Riccati geçişinin ihtiyaç duyduğu $\mathbf{A}_t = \partial f/\partial \mathbf{x}$ ve $\mathbf{B}_t = \partial f/\partial \mathbf{u}$ Jacobi matrislerini hesaplayamayız. :numref:`sec_policygradient`, stokastik bir $\pi_\theta(a \mid s)$ politikasının bunun yerine kendi örneklediği eylemlerin log-olasılığının türevini alarak bu bilinmeyen türevleri nasıl aştığını gösterir.

<!--en:30ac03ff-->
## Özet

<!--en:74c7b621-->
Doğrusal $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t$ dinamikleri ve karesel $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$ maliyetleri için Bellman'ın geriye doğru dinamik programlaması sürekli uzayda tam bir kapalı biçimli çözüme sahiptir: kalan maliyet kareseldir, $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$, burada $\mathbf{P}_t$ geriye doğru Riccati özyinelemesine uyar ve en iyi politika doğrusal $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ geri besleme denetleyicisidir (LQR). Doğrusal olmayan bir sistemi analitik Jacobi matrisleri aracılığıyla kararsız bir sabit nokta etrafında doğrusallaştırmak eyleyiciyle sınırlı yakalama havzası içindeki durumları kararlı kılar, ancak eksik tahrikli yukarı savurma pompalaması gerektiğinde havzanın dışında başarısız olur. Yinelemeli LQR (iLQR) nominal bir yörünge etrafında dinamikleri tekrar tekrar doğrusallaştırıp maliyeti kareselleştirerek geriye doğru Riccati geçişleri ve ileri doğrusal olmayan açılımlarla çok aşamalı enerji pompalama yörüngeleri keşfeder. Açık döngü bir planı yürütmek bozucu etkiler altında başarısız olur ve sabit bir yörünge etrafındaki zamanla değişen LQR geri beslemesi yalnızca küçük tedirgimeleri karşılar; kayan ufuklu model öngörülü denetim (MPC) ise her adımda sonlu ufuklu problemi mevcut durumdan yeniden çözer ve büyük bozucu etkiler yepyeni bir yörüngeyi zorunlu kıldığında bile toparlanır.

<!--en:2294243a-->
## Alıştırmalar

<!--en:dc95d141-->
1. **Riccati geri aktarımında tam kareye tamamlama.** $\mathbf{S}_{t+1} = \mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B}$ ve $\mathbf{K}_t = \mathbf{S}_{t+1}^{-1}\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}$ yazın.
    1. Çarpımı açarak her $\mathbf{x} \in \mathbb{R}^d$ ve $\mathbf{u} \in \mathbb{R}^m$ için

       $$Q_t(\mathbf{x}, \mathbf{u}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + (\mathbf{u} + \mathbf{K}_t\mathbf{x})^\top \mathbf{S}_{t+1}(\mathbf{u} + \mathbf{K}_t\mathbf{x}),$$

       olduğunu gösterin; burada $\mathbf{P}_t$, :eqref:`eq_riccati_recursion` ile verilir.
    1. $\mathbf{S}_{t+1} \succ \mathbf{0}$ olduğunu, $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}$ değerinin $Q_t(\mathbf{x}, \mathbf{u})$ fonksiyonunun biricik küresel minimize edicisi olduğunu ve $\mathbf{P}_t \succeq \mathbf{0}$ olduğunu çıkarmak için $\mathbf{R} \succ \mathbf{0}$ ve $\mathbf{P}_{t+1} \succeq \mathbf{0}$ özelliklerini kullanın.
    1. Kararlı hale getirilmiş Joseph biçimini doğrulayın:

       $$\mathbf{P}_t = \mathbf{Q} + \mathbf{K}_t^\top\mathbf{R}\mathbf{K}_t + (\mathbf{A} - \mathbf{B}\mathbf{K}_t)^\top\mathbf{P}_{t+1}(\mathbf{A} - \mathbf{B}\mathbf{K}_t),$$

       ve $\mathbf{K}_t$ keyfi bir $\mathbf{K}$ geri besleme matrisiyle değiştirildiğinde bile sağ taraftaki her terimin neden açıkça pozitif yarı tanımlı olduğunu açıklayın.

<!--en:feed7733-->
1. **Toplamsal Gauss gürültüsü altında belirlilik eşdeğerliği.** :eqref:`eq_lqr_dynamics` ile verilen doğrusal dinamiklerin $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$ olacak biçimde $\mathbb{E}[\mathbf{w}_t\mathbf{w}_t^\top] = \boldsymbol{\Sigma}$ kovaryanslı bağımsız sıfır ortalamalı $\mathbf{w}_0, \ldots, \mathbf{w}_{H-1}$ gürültü vektörleriyle tedirgendiğini varsayın.
    1. Geriye doğru tümevarımla en iyi kalan maliyetin $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + c_t$ olduğunu kanıtlayın; burada $\mathbf{P}_t$ bire bir aynı belirlenimci :eqref:`eq_riccati_recursion` Riccati özyinelemesine uyar ve $c_t = \sum_{k=t+1}^{H} \textrm{tr}(\mathbf{P}_k \boldsymbol{\Sigma})$ olur.
    1. En iyi geri besleme politikası $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ ifadesinin $\boldsymbol{\Sigma}$ gürültü kovaryansına bağlı olmadığı sonucuna varın. Gürültü çarpımsal olduğunda, yani $\mathbf{x}_{t+1} = (\mathbf{A} + \tilde{\mathbf{A}}_t)\mathbf{x}_t + (\mathbf{B} + \tilde{\mathbf{B}}_t)\mathbf{u}_t$ biçiminde olduğunda bu belirlilik eşdeğerliği özelliği nerede bozulur?
   :exlabel:`ex_optimal-control-certainty-equivalence`

<!--en:36b5f72e-->
1. [code] **Denetlenebilirlik ve sonsuz ufuk limiti.** $d$ durumlu doğrusal bir $(\mathbf{A}, \mathbf{B})$ sistemi, $\mathcal{C} = [\mathbf{B}, \mathbf{A}\mathbf{B}, \ldots, \mathbf{A}^{d-1}\mathbf{B}]$ denetlenebilirlik matrisi $d$ tam satır kertesine sahipse *kontrol edilebilirdir*.
    1. $\mathbf{x}_0 = \mathbf{0}$ durumundan başlandığında $d$ adım sonrasında ulaşılan durumun $\mathbf{x}_d = \mathcal{C}\,[\mathbf{u}_{d-1}^\top, \mathbf{u}_{d-2}^\top, \ldots, \mathbf{u}_0^\top]^\top$ olduğunu, dolayısıyla $\mathcal{C}$ matrisinin tam satır kertesine sahip olmasının $\mathbb{R}^d$ içindeki her hedef duruma $d$ adımda ulaşmak için gerek ve yeter koşul olduğunu gösterin.
    1. Çift integratör $(\mathbf{A}_{\textrm{di}}, \mathbf{B}_{\textrm{di}})$ ve doğrusallaştırılmış dik sarkaç $(\mathbf{A}_p, \mathbf{B}_p)$ için $\textrm{rank}(\mathcal{C})$ ve $\det(\mathcal{C})$ değerlerini hesaplayın.
    1. Ayrıklaşmış kararsız bir $\mathbf{A} = \textrm{diag}(1.2, 0.8), \mathbf{B} = [0, 1]^\top$ sisteminin ilk koordinatında $\mathbf{B}_{\textrm{un}} = [0, 0]^\top$ ayarlayın ve $H \in \{10, 50, 100\}$ için `riccati_lqr` çalıştırın. $H \to \infty$ iken $\mathbf{P}_0$ matrisinin hangi elemanı ıraksar ve neden?

<!--en:62e380fc-->
1. [code] **Enerji şekillendirme ve yörünge optimizasyonu.** Klasik doğrusal olmayan denetim genellikle bir sarkacı, dik durağan $(\vartheta=0, \dot\vartheta=0)$ dengesinde $E^* = \frac{1}{2}mgl = 5$ ve en altta $(\vartheta=\pi, \dot\vartheta=0)$ için $-5$ değerine eşit olan toplam mekanik enerjisini $E(\vartheta, \dot\vartheta) = \frac{1}{6}ml^2\dot\vartheta^2 + \frac{1}{2}mgl\cos\vartheta$ kontrol ederek yukarı savurur :cite:`Tedrake.2023`.
    1. Sürekli zamanlı sürtünmesiz yörüngeler boyunca ($\ddot\vartheta = \frac{3g}{2l}\sin\vartheta + \frac{3}{ml^2}u$) enerjinin zamana göre değişim hızının $\dot E = u\dot\vartheta$ olduğunu, dolayısıyla $k_E > 0$ ile $u = -k_E (E - E^*)\dot\vartheta$ torku uygulamanın $\dot\vartheta \neq 0$ olduğu her durumda $(E - E^*)^2$ büyüklüğünü monoton biçimde aşağı sürdüğünü gösterin.
    1. `pendulum_step` üzerinde $|\textrm{wrap}(\vartheta)| > 0.35$ olduğunda (küçük bir başlangıç itişi $u_0 = 2$ ile) kırpılmış $u = \textrm{clip}(-k_E (E - E^*)\dot\vartheta, -2, 2)$ enerji pompalaması uygulayan ve $|\textrm{wrap}(\vartheta)| \leq 0.35$ olur olmaz dik LQR denetleyicisi $u = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}, -2, 2)$ yasasına geçen melez bir denetleyici gerçekleştirin. $(\pi, 0)$ noktasından 200 adımlık getirisini iLQR getirisiyle karşılaştırın.

<!--en:3ae20b74-->
1. [code] **MPC'de ufuk uzunluğu ve sonlanma maliyeti.** `mpc_action` kaydırılmış planı en az `H_min` $= 25$ adım üzerinde yeniden optimize eder ve bu plan tepeyi kaçırdığında `H_mpc` $= 60$ adım ($3\text{ s}$) üzerinde yeni bir yukarı savurma planlar.
    1. Bu bölümdeki $\Delta\dot\vartheta = +2.2$ deneyini `H_mpc` $\in \{15, 25, 40, 60\}$ ile tekrarlayın. Hangi ufuklar için MPC sarkacı tepeye geri getirir? Bunları nominal yukarı savurmanın tepeye ulaşmak için ihtiyaç duyduğu adım sayısıyla karşılaştırın ve kısa bir ufkun planlayıcıyı neden en alt nokta yakınında hapsettiğini açıklayın.
    1. `ilqr_swingup` içindeki $q_T \mathbf{Q}_{\textrm{base}}$ sonlanma maliyet matrisini dik dengede `riccati_lqr` tarafından hesaplanan sonsuz ufuklu $\mathbf{P}_\infty$ DARE matrisiyle değiştirin. Halihazırda dik havza içinde bulunan başlangıç durumları ($|\vartheta_0| \leq 0.35$) için $\mathbf{x}_H^\top \mathbf{P}_\infty \mathbf{x}_H$ sonlanma maliyetli kayan ufuklu bir LQR denetleyicisinin ileri bakış tek bir adım, yani $H = 1$ olduğunda bile *tam* sonsuz ufuklu en iyi $\mathbf{u}_t^* = -\mathbf{K}_\infty \mathbf{x}_t$ denetimini ürettiğini gösterin.

<!--en:b2493278-->
1. **Pontryagin eşdurumları ve değer gradyanları.** $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ düzgün belirlenimci bir sistem ve $J = \sum_{t=0}^{H-1} c(\mathbf{x}_t, \mathbf{u}_t) + c_H(\mathbf{x}_H)$ olsun. $\mathbf{x}_{t+1} - f(\mathbf{x}_t, \mathbf{u}_t) = \mathbf{0}$ kısıtları için (*eşdurumlar* veya *eşlenikler* adı verilen) $\boldsymbol{\lambda}_1, \ldots, \boldsymbol{\lambda}_H \in \mathbb{R}^d$ Lagrange çarpanlarını tanımlayın.
    1. Geriye doğru eşlenik denklemini

       $$\boldsymbol{\lambda}_H = \nabla_{\mathbf{x}} c_H(\mathbf{x}_H), \qquad \boldsymbol{\lambda}_t = \nabla_{\mathbf{x}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{A}_t^\top \boldsymbol{\lambda}_{t+1},$$

       ve $\nabla_{\mathbf{u}_t} J = \nabla_{\mathbf{u}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{B}_t^\top \boldsymbol{\lambda}_{t+1}$ gradyanını türetmek için $\mathcal{L} = J + \sum_{t=0}^{H-1} \boldsymbol{\lambda}_{t+1}^\top (f(\mathbf{x}_t, \mathbf{u}_t) - \mathbf{x}_{t+1})$ Lagrange fonksiyonunun $\mathbf{x}_t$ ve $\mathbf{u}_t$ değişkenlerine göre türevini alın :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`.
    1. Geriye doğru eşlenik özyinelemesini `ilqr_swingup` fonksiyonunun geri geçişindeki birinci mertebe $\mathbf{v}_{\mathbf{x},t}$ ve $q_{v,t}$ vektörleriyle (ve :numref:`sec_bptt` içindeki zamanda geri yayılımla) karşılaştırın. iLQR'nin ikinci mertebe $\mathbf{V}_{\mathbf{x}\mathbf{x},t}$ Hesse özyinelemesi birinci mertebe zamanda geri yayılımın ötesinde ne ekler?

<!--en:5c578ac8-->
[Tartışmalar](https://d2l.discourse.group/t/36887)

<!--en:964cfee6-->
Optimal Denetim, LQR ve Model Öngörülü Denetim<br>**doğrusal-karesel düzenleme · geriye doğru Riccati özyinelemesi · yerel doğrusallaştırma · yinelemeli LQR · kayan ufuklu MPC**

<!--en:0fe41d6b-->
::: {.slide title="Sürekli Durum Uzayları ve Bellman'ın Laneti"}

<!--en:b0445376-->
[Motivasyon ve Zihinsel Model]{.kicker}

<!--en:519a32a5-->
- **Boyutsallık laneti:** $d$ durum koordinatının her birini $100$ kutuya ayrıklaştırmak $100^d$ ızgara hücresi gerektirir ($d = 14$ olan 7 eklemli bir robot kolu için $10^{28}$).

<!--en:5f7aa81b-->
- **Kalman'ın cebirsel içgörüsü (1960):** Doğrusal dinamikler ve karesel aşama maliyetleri, yalnızca $d(d+1)/2$ biricik matris elemanına sahip tam karesel bir $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ değer fonksiyonunu korur.

<!--en:becc2d74-->
::: {.slide title="Doğrusal-Karesel Düzenleyici (LQR) Problemi"}

<!--en:e82de56e-->
[Doğrusal Dinamikler ve Karesel Maliyetler]{.kicker}

<!--en:b1606d16-->
- **Dinamikler ve cezalar:** $\mathbf{A}, \mathbf{B}$ durum evrimini yönetir; $\mathbf{Q} \succeq \mathbf{0}$ durum hatasını cezalandırır ve $\mathbf{R} \succ \mathbf{0}$ kontrol çabasını kesin olarak cezalandırır.

<!--en:7be432e0-->
::: {.slide title="Tam Sürekli Dinamik Programlama"}

<!--en:3b1a2852-->
[Bellman Geri Aktarımını Açma]{.kicker}

<!--en:f853f082-->
$t = H$ ($\mathbf{P}_H = \mathbf{Q}_H$) adımından geriye doğru tümevarımla $t+1$ adımındaki kalan maliyetin karesel, yani $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top\mathbf{P}_{t+1}\mathbf{x}'$ olduğunu varsaydığımızda Bellman optimalite denklemi şu biçimi alır:

<!--en:100e9be2-->
- **$\mathbf{u}$ cinsinden kesin dışbükey karesel biçim:** Parantez içindeki $Q_t(\mathbf{x}, \mathbf{u})$ eylem-değer ifadesini açmak $\mathbf{x}$ cinsinden karesel terimler, $2\mathbf{u}^\top\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x}$ çapraz terimleri ve $\mathbf{u}^\top(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u}$ karesel kontrol terimi olarak gruplanır.

<!--en:7d5edaaf-->
- **Birinci mertebe optimalite:** $\nabla_{\mathbf{u}} Q_t(\mathbf{x}, \mathbf{u}) = 2(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u} + 2\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x} = \mathbf{0}$ eşitlemek geri aktarımı kapalı biçimde analitik olarak çözer.

<!--en:4f00e5de-->
::: {.slide title="Geriye Doğru Riccati Özyinelemesi ve Kazanç Matrisi"}

<!--en:bcdef964-->
[Kapalı Biçimli Doğrusal Durum Geri Beslemesi]{.kicker}

<!--en:757c5394-->
- **Üç yapısal özellik:** (1) Adım başına $O(d^3 + m^3)$; (2) $\mathbf{K}_t$ başlangıç durumu $\mathbf{x}_0$ değerinden bağımsızdır; (3) toplamsal Gauss gürültüsü $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$, $\mathbf{K}_t$ matrisini değiştirmez (*belirlilik eşdeğerliği*).

<!--en:0e33df82-->
::: {.slide title="Çift İntegratör: LQR Bir PD Denetleyici Türetir" layout="tight"}

<!--en:5bb47a6b-->
[Sonsuz Ufuklu Durağan Geri Besleme]{.kicker}

<!--en:01b93a7d-->
::: {.slide title="Çift İntegratör: LQR Bir PD Denetleyici Türetir (Devamı)" layout="tight"}

<!--en:5bb47a6b-2-->
[Sonsuz Ufuklu Durağan Geri Besleme]{.kicker}

<!--en:1453b7fd-->
$u_t$ ivmesiyle sürülen 1B bir $\mathbf{x}_t = (p_t, v_t)^\top$ aracına `riccati_lqr` uygulamak bir oransal-türevsel (PD) denetleyiciyi, $u_t^* = -k_p p_t - k_v v_t$, kendiliğinden türetir:

<!--en:20e15f8f-->
- **Asimptotik kararlılık:** $H \to \infty$ iken $\mathbf{P}_t \to \mathbf{P}_\infty$ (Ayrık Cebirsel Riccati Denklemi) olur ve $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ matrisinin tüm özdeğerlerini kesin olarak birim çemberin içine ($\rho < 1$) yerleştirir.

<!--en:c047ff2f-->
::: {.slide title="Denetim Çabası Cezası ve Sönümleme Hızı"}

<!--en:4db807b3-->
[Çift İntegratörün Kapalı Döngü Yörüngeleri]{.kicker}

<!--en:338b2db6-->
$\mathbf{x}_0 = (1, 0)^\top$ başlangıç konumundan $R \in \{0.01, 0.10, 1.00\}$ denetim cezasını taramak, $\mathbf{R}$ matrisinin eyleyici çabasını yakınsama hızıyla nasıl takas ettiğini gösterir:

<!--en:b0cb2959-->
- **Ucuz denetim ($R = 0.01$):** Yüksek $\mathbf{K}_\infty = [7.613, 4.585]$ kazançları durum hatasını hızla daraltır ($\rho = 0.761$, değer $P_{00} = 6.02$).

<!--en:071055c2-->
- **Pahalı denetim ($R = 1.00$):** Yumuşak $\mathbf{K}_\infty = [0.930, 1.395]$ kazançları yavaşça fren yapar ($\rho = 0.930$, değer $P_{00} = 15.00$).

<!--en:33c15fab-->
::: {.slide title="Pendulum-v1 Sürekli Denetim Kıyaslaması"}

<!--en:0a6dd942-->
[Doğrusal Olmayan Denetim Kıyaslaması]{.kicker}

<!--en:5981ea43-->
- **Ciddi eksik tahrik:** Motor torku $u_t \in [-2, 2]$ aralığına kırpılırken yatay konumdaki ($\vartheta = \pi/2$) tepe yerçekimi torku $\frac{1}{2}mgl = 5 > 2$ değerindedir.

<!--en:347d6790-->
- **Aşama maliyeti ve dengeleme çıtası:** $c_t = \vartheta_t^2 + 0.1\,\dot{\vartheta}_t^2 + 0.001\,u_t^2$; rastgele oyun $\approx -1{,}200$ puan alırken yukarı savurma ve dengeleme rastgele başlangıçlar üzerinde ortalama **yaklaşık $-200$ veya daha iyi** puan alır.

<!--en:58f3bf72-->
::: {.slide title="Doğrusal Olmayan Fiziği Denge Noktasında Doğrusallaştırma"}

<!--en:97b94b3f-->
[Birinci Mertebe Taylor Yaklaşıklaması]{.kicker}

<!--en:87cbcc76-->
Bir sabit nokta $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$ yakınındaki düzgün doğrusal olmayan bir $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ sistemi için birinci mertebe Taylor açılımı $(\delta\mathbf{x}_t, \delta u_t)$ cinsinden yerel bir doğrusal model verir:

<!--en:550f9f3d-->
- **`Pendulum-v1` dik dengesi:** $u^* = 0$ ile $(\vartheta^*, \dot{\vartheta}^*) = (0, 0)$ noktasında $\sin\vartheta_t \approx \vartheta_t$ yaklaşıklaması kararsız tepe eyer noktası etrafında tam bir $(\mathbf{A}_p, \mathbf{B}_p)$ yerel doğrusal modeli verir.

<!--en:f8ac0d72-->
::: {.slide title="Yerel LQR ile Dik Sarkacı Kararlı Kılma"}

<!--en:d8688f4d-->
[Kararsız Özdeğerleri Birim Çemberin İçine Kaydırma]{.kicker}

<!--en:c7255ef2-->
`Pendulum-v1` ortamının $\vartheta = 0$ dik dengesindeki tam $(\mathbf{A}_p, \mathbf{B}_p)$ Jacobi matrislerini hesaplamak ve Riccati özyinelemesini çalıştırmak eyer noktasını kararlı hale getirir:

<!--en:8e266f8d-->
- **Açık döngü kararsızlığı ve kapalı döngü kararlılığı:** Açık döngü Jacobi matrisi kararsız bir $\lambda_1 = 1.2133 > 1$ özdeğerine sahiptir (eğilmeler her adımda $21\%$ büyür); LQR kazancı $\mathbf{K}_\infty = [19.693, 5.263]$ her iki özdeğeri de birim çemberin içine ($0.8537$ ve $0.2467$) çeker.

<!--en:36d0f5ab-->
::: {.slide title="Yerel LQR'nin Başarısız Olduğu Yer: Tork Doyumu"}

<!--en:8da34ba4-->
[Eksik Tahrik ve Yakalama Havzası]{.kicker}

<!--en:94fe11da-->
Yerçekimi sarkacı $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$ torkuyla aşağı çekerken motor $|u_t| \leq 2$ ile kırpılmıştır ve bu da $|\vartheta| = \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$) düzeyinde bir statik tutma sınırı koyar:

<!--en:0c650c16-->
- **Keskin havza eşiği:** $\vartheta_0 = 0.20$ veya $0.40\text{ rad}$ noktasından başladığında kırpılmış doğrusal LQR çubuğu yakalar ve $\vartheta_{200} = 0.000\text{ rad}$ konumunda dengeler.

<!--en:ce823331-->
- **Havza dışında başarısızlık:** $\vartheta_0 = 0.50\text{ rad}$ ($5\sin 0.50 = 2.40 > 2$) değerinde veya en alttan ($\vartheta_0 = \pi$) başlandığında tam $u = -2$ torku yerçekimini durduramaz; yukarı savurmak çok salınımlı **enerji pompalama** gerektirir. $0.60\text{ rad}$ açısından da çubuk düşer ve yalnızca birkaç salınımdan sonra şans eseri yakalanır.

<!--en:b2e8a7f7-->
::: {.slide title="Yinelemeli LQR (iLQR): Yörünge Doğrusallaştırması"}

<!--en:99799131-->
[Gauss-Newton Yörünge Optimizasyonu]{.kicker}

<!--en:fce7b53d-->
- **Düzgün tork sıkıştırma:** $u_t = 2\tanh(v_t)$ dönüşümü $u_t \in (-2, 2)$ sınırını türevlenebilir biçimde dayatır.

<!--en:ef69c0d5-->
- **Geriye doğru Riccati + ileri doğru araması:** Zamanla değişen $(\mathbf{A}_t, \mathbf{B}_t)$ Jacobi matrislerini hesaplayın, $(k_t, \mathbf{K}_t)$ için geriye doğru çözün ve geri izlemeli $\alpha$ ile gerçek doğrusal olmayan fiziği ileri koşturun.

<!--en:fe085d34-->
::: {.slide title="iLQR Çok Aşamalı Enerji Pompalamayı Keşfeder" layout="tight"}

<!--en:87b66eb8-->
[En Alttan Doğrusal Olmayan Yukarı Savurma]{.kicker}

<!--en:ae54042f-->
Sarkık $(\pi, 0)$ dengesinden 35 yinelemede iLQR, $H = 80$ adım ($4.0\text{ s}$) üzerinde üç aşamalı bir yukarı savurma ve yakalama yörüngesi keşfeder:

<!--en:f71d0087-->
- **Adım 0–10 (geri salınım):** $\vartheta_{10} = 2.65\text{ rad}$ konumuna doğru sola iter ($u_0 = -1.78$).

<!--en:70870944-->
- **Adım 10–30 (enerji pompalama aşaması):** En alt noktadan $\vartheta_{30} = 4.04\text{ rad}$ konumuna salınmak için torku tersine çevirir ($u_{20} = +1.68$).

<!--en:40ab622b-->
- **Adım 30–80 (savurma ve yakalama aşaması):** Torku yeniden tersine çevirir ($u_{40} = -1.83$), yukarı çıkarken hâlâ $\dot{\vartheta}_{40} = -4.44\text{ rad/s}$ hızla ilerler ve $\vartheta_{80} = 0.0001\text{ rad}$ konumunda fren yaparak durur.

<!--en:db3d3971-->
::: {.slide title="iLQR Çok Aşamalı Enerji Pompalamayı Keşfeder (Devamı)"}

<!--en:87b66eb8-2-->
[En Alttan Doğrusal Olmayan Yukarı Savurma]{.kicker}

<!--en:53bae74d-->
Sarkık başlangıçtan yakalanmış dik duruma kadar her 10 adımda bir yukarı savurma yörüngesi:

<!--en:f5f1f813-->
::: {.slide title="Açık Döngü, TV-LQR ve Kayan Ufuklu MPC Karşılaştırması"}

<!--en:845a98a8-->
[Yörünge Planlarından Kapalı Döngü Denetime]{.kicker}

<!--en:f72870f8-->
1. **Açık döngü ($u_t = \bar{u}_t$):** Önceden hesaplanan torkları $\mathbf{x}_t$ durumuna karşı kör biçimde uygular; herhangi bir darbe kararsız tepe eyer noktasının düşmesine yol açar.

<!--en:90d2aeaa-->
2. **TV-LQR ($v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$):** Sıfır çevrim içi maliyetle yolu yerel bir geri besleme tüpüyle sarar, ancak tüpün dışına itilirse başarısız olur.

<!--en:11787734-->
3. **Kayan ufuklu MPC:** Kaydırılmış plandan sıcak başlatarak her adımda ölçülen $\mathbf{x}_t$ durumundan iLQR problemini yeniden çözer, $u_{t|t}^*$ kontrolünü uygular ve $t+1$ adımında yeniden planlar. Sıcak başlatılan plan tepeyi kaçırırsa 60 adımlık yeni bir yukarı savurma planlar.

<!--en:14f9d41a-->
::: {.slide title="t = 45 Adımındaki Bir Darbe Altında Bozucu Etki Bastırma" layout="tight"}

<!--en:16d9137a-->
[Açık Döngü, TV-LQR ve MPC Sınaması]{.kicker}

<!--en:44b82a94-->
$t = 45$ adımında (sarkaç tam yakalama havzasına doğru tırmanırken) dış bir $\Delta\dot{\vartheta} \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ açısal hız darbesi uygulamak üç denetleyiciyi birbirinden ayırır:

<!--en:6990b962-->
::: {.slide title="t = 45 Adımındaki Bir Darbe Altında Bozucu Etki Bastırma (Devamı)" layout="tall-output"}

<!--en:16d9137a-2-->
[Açık Döngü, TV-LQR ve MPC Sınaması]{.kicker}

<!--en:8097d6eb-->
Her darbe altında her denetleyicinin son açısı ve getirisi:

<!--en:38c7aac4-->
::: {.slide title="Faz Portreleri ve Güçlü Darbelerden Toparlanma"}

<!--en:caa4028d-->
[Çevrim İçi Yeniden Planlama Neden Vazgeçilmezdir?]{.kicker}

<!--en:1c64d539-->
Aşağıdaki üç paneli karşılaştırmak yerel LQR, yörünge optimizasyonu ve kayan ufuklu yeniden planlamanın nasıl bir araya geldiğini gösterir:

<!--en:b7118125-->
- **Orta düzey darbe ($\Delta\dot{\vartheta} = +0.5$):** Açık döngü düşerken ($\vartheta_{120} = -2.94$), hem TV-LQR hem de MPC tedirgimeyi doğrusal tüpün içinde sönümler ($\vartheta_{120} = 0.000$).

<!--en:4cb7cdc2-->
- **Güçlü darbe ($\Delta\dot{\vartheta} = +2.2$):** Yukarı tırmanışı durdurur; TV-LQR eski plan etrafındaki doğrusal geri beslemesini doyuma ulaştırıp başarısız olurken ($\vartheta_{120} = +1.96$), **MPC sıcak başlatılan planının tepeyi kaçırdığını görür, yeni bir yukarı savurma tohumlar ve $\vartheta_{120} = 0.000$ dengesini geri kurar**.

<!--en:6f19a7bd-->
::: {.slide title="Klasik Optimal Denetim ve Pekiştirmeli Öğrenme"}

<!--en:92be91c3-->
[Topluluklar Arası Birleştirici Sözlük]{.kicker}

<!--en:933f09ed-->
- **Değişkenler ve amaç:** Optimal kontrol $(\mathbf{x}_t, \mathbf{u}_t) \in \mathbb{R}^d \times \mathbb{R}^m$ üzerinde $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ aşama maliyetini en aza indirir; pekiştirmeli öğrenme $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$ iskontolu getirisini maksimize eder.

<!--en:726d12c5-->
- **Geri aktarımlar:** $\mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ üzerindeki Riccati özyinelemesi, $V(s), Q(s, a)$ üzerindeki $\mathcal{T}$ Bellman operatörünü yansıtır.

<!--en:49549736-->
- **Bilinmeyen fizik:** Sistem tanılama + MPC, doğrudan model tabanlı pekiştirmeli öğrenmeye (§{sec_model_based}) ve modelsiz politika gradyanlarına (§{sec_policygradient}) köprü kurar.

<!--en:46bca58d-->
::: {.slide title="Kavram Kontrolü: LQR, iLQR ve MPC"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:b28f9f39-->
Riccati geri aktarımları, tork doyumu ve kayan ufuklu denetim konusundaki sezginizi sınayın:

<!--en:799e1572-->
1. **Riccati boyutsallığı:** $d = 36$ durum boyutuna sahip insansı bir robot için eksen başına $10$ kutulu kaba bir ızgara ile simetrik $\mathbf{P}_t$ Riccati matrisi kaçar eleman gerektirir?

<!--en:8b11b9a3-->
2. **Belirlilik eşdeğerliği:** Sıfır ortalamalı Gauss rüzgar esintileri $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ doğrusal çift integratörü $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$ biçiminde tedirgerse en iyi $\mathbf{K}_t$ geri besleme kazancı nasıl değişir?

<!--en:7699d875-->
3. **TV-LQR ve MPC:** TV-LQR $t = 45$ adımındaki $+0.5\text{ rad/s}$ darbesinden neden toparlanabildiği halde $+2.2\text{ rad/s}$ darbesi altında tamamen başarısız oldu?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:be245716-->
1. 10 kutulu bir ızgara $10^{36}$ hücre gerektirirken $\mathbf{P}_t \in \mathbb{R}^{36 \times 36}$ yalnızca $d(d+1)/2 = 36 \times 37 / 2 = 666$ biricik sayıya sahiptir.

<!--en:3b675c10-->
2. $\mathbf{K}_t$ hiç değişmez. $\mathbb{E}[(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})^\top\mathbf{P}_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})]$ içinde $\mathbf{w}$ cinsinden doğrusal çapraz terim sıfırlanır ve $\mathbb{E}[\mathbf{w}^\top\mathbf{P}_{t+1}\mathbf{w}] = \textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ yalnızca $\mathbf{u}$ kontrolünden bağımsız bir sabit ekler.

<!--en:3e196cab-->
3. $+0.5\text{ rad/s}$ itişi çubuğu nominal yörünge etrafındaki yerel doğrusal tüpün içinde tutarken $+2.2\text{ rad/s}$ darbesi onu torkun doyuma ulaştığı ve (MPC tarafından yeniden planlanan) yepyeni çok salınımlı bir enerji pompalamasının gerektiği alt bölgeye geri düşürdü.

<!--en:bf971734-->
::: {.slide title="Özet: Klasik Optimal Denetim Yöntemleri"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:a026a255-->
| Yöntem | Dinamik ve maliyet modeli | Politika biçimi ve yetenekler |

<!--en:44776645-->
| **Sonlu/sonsuz LQR** | Doğrusal $\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$, karesel $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$ | Geriye doğru Riccati özyinelemesiyle tam doğrusal geri besleme $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ |

<!--en:2f6b126b-->
| **Yerel denge LQR** | $(\mathbf{x}^*, u^*)$ sabit noktasında $(\mathbf{A}, \mathbf{B})$ Jacobi doğrusallaştırması | Eyleyici doyum sınırları içinde kararsız dengeleri yerel olarak kararlı kılar |

<!--en:7c20eacc-->
| **Yinelemeli LQR (iLQR)** | Nominal açılım boyunca zamanla değişen $(\mathbf{A}_t, \mathbf{B}_t)$ Jacobi matrisleri | Geriye doğru Riccati + doğru aramasıyla doğrusal olmayan çok salınımlı yörüngeleri keşfeder |

<!--en:405cc2b2-->
| **TV-LQR izleme** | Nominal $(\bar{\mathbf{x}}_t, \bar{v}_t)$ etrafında doğrusal tedirgime tüpü | Küçük bozucu etkiler için kapalı döngü geri besleme $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$ |

<!--en:43d673c8-->
| **Kayan ufuklu MPC** | Sonlu ufuklu optimizasyonu $\mathbf{x}_t$ durumundan çevrim içi yeniden çözer | Küresel kapalı döngü toparlanma; büyük darbelerden sonra yeni yukarı savurmalar planlar |
