<!--en:f389f79e-->
# Transformer Bloğu

<!--en:243267c5-->
Özdikkat (:numref:`chap_attention`), dizi konumları arasında bilgiyi karıştırır: her belirtecin çıktısı, dikkat yönelttiği konumlardaki değer vektörlerinin ağırlıklı bir ortalamasıdır. Ancak tek başına bir dikkat katmanı, ağırlıklı toplamın çevresinde yalnızca doğrusal izdüşümler ($W_Q, W_K, W_V, W_O$) uygular. Konuma göre bir doğrusal olmama, artık bağlantılar ve normalleştirme olmadan dikkat katmanlarını üst üste dizmek belirteç başına hiyerarşik öznitelikler kuramaz veya sinyalleri onlarca katman boyunca güvenilir biçimde iletemez.

<!--en:dd0fd990-->
**Transformer bloğu** :cite:`Vaswani.Shazeer.Parmar.ea.2017`, çok başlı dikkati konuma göre bir **ileri beslemeli ağ (FFN)** ile eşleştirir, her alt katmanı toplamsal bir **artık bağlantıyla** :cite:`He.Zhang.Ren.ea.2016` sarar ve aktivasyonları **katman normalleştirmesiyle** kararlı kılar (:numref:`fig_transformer-block`). Üç tasarım yükseltmesi modern blokları 2017 tarihli özgün Transformer modelinden ayırır:

<!--en:b735c7dc-->
1. **Normalleştirme yerleşimi:** Normalleştirmeyi doğrudan artık akışın üzerinden (**son normalleştirme**) her alt katmanın girdisine (**ön normalleştirme**) taşımak, derinlik boyunca zayıflamayan bir birim yolu korur.

<!--en:e85f95c2-->
2. **Normalleştirme biçimi:** Ortalaması merkezlenmiş `LayerNorm` yerine karekök ortalama kare normalleştirmesi (**`RMSNorm`**) ve isteğe bağlı baş başına **sorgu-anahtar normalleştirmesi (`QK-Norm`)** kullanmak, aktivasyonları ve dikkat logitlerini daha az bellek bant genişliği ek yüküyle sınırlar.

<!--en:9135e9ae-->
3. **Kapılı ileri beslemeli ağlar:** İki matrisli ReLU/GELU MLP ($d_{\textrm{ff}} = 4d$) yerine kapılı bir **`SwiGLU`** ağı ($d_{\textrm{ff}} \approx \frac{8}{3}d$) kullanmak, birebir aynı $8d^2$ parametre ve FLOP bütçesinde temsil kalitesini iyileştirir.

<!--en:36d515b2-->
## Bir Transformer Bloğunun Bileşenleri

<!--en:4f960f94-->
Bir Transformer bloğu paylaşılan bir $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$ **artık akışı** üzerinde çalışır (:numref:`sec_what-attention-computes`). $\mathbf{X}$ üzerine yazmak yerine ardışık iki alt katman akıştan okur, bir güncelleme hesaplar ve sonucunu akışa geri ekler:

<!--en:dcd98a4b-->
- **Çok başlı dikkat (belirteç karıştırma)** dizi konumlarının etkileşime girdiği tek yerdir: her belirteç diziyi sorgular (:numref:`sec_multihead-attention`) ve getirilen bağlam vektörünü kendi akışına ekler.

<!--en:76a8fffb-->
- **Konuma göre ileri beslemeli ağ (kanal karıştırma)** aynı MLP'yi her $\mathbf{x}_i \in \mathbb{R}^d$ belirteç vektörüne bağımsız olarak uygular ve dikkatin biriktirdiği öznitelikleri dönüştürür. Yoğun bir bloğun parametrelerinin kabaca üçte ikisi FFN içinde bulunur.

<!--en:dcf28fc1-->
Modern Transformer mimarilerinin kullandığı **ön normalleştirme** düzeninde (:numref:`fig_transformer-block`), her alt katman güncellemesini hesaplamadan önce kendi girdisini normalleştirir:

<!--en:dc8e315a-->
![Transformer bloğu: dikkat ve konuma göre bir FFN artık akıştan okur ve sonuçlarını akışa geri ekler. Solda, 2017 düzeni: normalleştirme her toplamadan sonra doğrudan akışın üzerinde oturur. Sağda, modern düzen: normalleştirme her dalın üzerine taşınır ve akış girdiden çıktıya kesintisiz ilerler.](../img/mdl-transformers-block-anatomy.svg)

<!--en:3e8d0762-->
## Normalleştirme

<!--en:b8348ffb-->
### Ön Normalleştirme ve Son Normalleştirme

<!--en:4e2ee620-->
2017 tarihli özgün Transformer :cite:`Vaswani.Shazeer.Parmar.ea.2017` ve BERT :cite:`Devlin.Chang.Lee.ea.2018`, her toplamadan sonra normalleştirmeyi *doğrudan artık akışın üzerine* yerleştiren **son normalleştirme** düzenini kullandı:

<!--en:a76eb4ef-->
Modern mimariler neden :eqref:`eq_postln-block` düzeninden :eqref:`eq_preln-block` düzenine geçti? `pre_norm` bayrağı iki düzen arasında geçiş yapan yalın bir `MiniBlock` bloğu kullanarak tek bir adım bile eğitmeden aradaki farkı doğrudan ilkleme aşamasında görebiliriz:

<!--en:bc2135a5-->
### İlklemede Sinyal Yayılımı ve Belirteç Çökmesi

<!--en:11e790d5-->
Birim varyanslı rastgele belirteç vektörlerinden oluşan bir $\mathbf{X}^{(0)} \in \mathbb{R}^{B \times n \times d}$ yığınını yeni ilklenmiş $L = 32$ bloktan geçirdiğimizi düşünelim. Aşağıdaki `signal_stats` işlevi, yığındaki her ağırlık matrisini 2017 Transformer modelindeki gibi Xavier ilklemesiyle ya da `std` verilmişse $\mathcal{N}(0, \textrm{std}^2)$ elemanlarıyla sıfırdan çeker. Her $\ell \in \{1, \dots, L\}$ bloğunda üç büyüklüğü izleriz:

<!--en:bdc8c7f7-->
1. $\mathbf{X}^{(\ell)}$ tensörünün tüm elemanları boyunca **akış standart sapması**;

<!--en:57f46e3e-->
2. $n$ dizi konumu boyunca standart sapma olarak ölçülen **belirteç yayılımı** (tüm $n$ belirteç aynı vektöre çökerse sıfırlanır) ve

<!--en:50534d1d-->
3. Yığının en üstündeki birim skaler kayıptan geriye akan $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ **sorgu gradyanı normu**:

<!--en:c29f371c-->
Son normalleştirme derinlik boyunca belirteç çeşitliliğini neden yitirir? Her belirteci tüm belirteçlerin paylaştığı kısım ile kendine özgü kısma ayırın: $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$; burada $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$, $n$ konum üzerindeki ortalamadır (:numref:`fig_mdl-transformers-token-collapse`). İlklemede dikkat ağırlıkları birörneğe yakındır; bu nedenle her belirteç neredeyse aynı $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ güncellemesini alır: sapmalar birbirini götürür ve yalnızca ortalama aktarılır. İki izdüşümün her biri girdisinin uzunluğunun karesini $g^2 = d\sigma^2$ ile çarpar (burada $\sigma^2$ bir ağırlık elemanının varyansıdır) ve rastgele $\mathbf{u}$ vektörü $\boldsymbol{\mu}$ vektörüne neredeyse diktir. Dolayısıyla paylaşılan kısmın enerjisi $1 + g^4$ çarpanıyla büyürken sapmalar olduğu gibi kalır. Ardından gelen normalleştirme bunu onaramaz. Her belirteci aynı çarpanla yeniden ölçekleyerek akışın uzunluğunu geri kazandırır, ancak ortalama ile sapmalar arasındaki dengeyi geri getirmez.

<!--en:9a6bb650-->
![Tek bir son normalleştirme bloğunda belirteç çökmesi. Her belirteç paylaşılan $\boldsymbol{\mu}$ ortalaması ile kendine ait $\boldsymbol{\delta}_i$ sapmasına ayrılır. Birörneğe yakın dikkat her belirtece aynı $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ güncellemesini ekler; böylece yalnızca ortalama büyür. Ardından gelen normalleştirme tüm belirteçleri tek bir çarpanla yeniden ölçekler ve bu da sapmaları küçültür. $\mathbf{u}$ vektörünün $\boldsymbol{\mu}$ kadar uzun ve çarpanın $1/\sqrt{2}$ olduğu Xavier ilklemesi ($g = 1$) için çizilmiştir.](../img/mdl-transformers-token-collapse.svg)

<!--en:1e4e7366-->
Paylaşılan enerjinin belirtece özgü enerjiye oranı $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_i \|\boldsymbol{\delta}_i\|^2$ olsun. Her blok $\rho$ oranını $1 + g^4$ ile çarpar. Akış normunun sapmalarda yatan kesri olan belirteç yayılımı $s = (1 + \rho)^{-1/2}$ olur ve bağımsız rastgele $n$ belirteç $\rho_0 = 1/(n-1)$ değerinden başlar. Dolayısıyla $k$ bloktan sonra şunu bekleriz:

<!--en:f7e9a4c4-->
Ortalama baskın hale geldiğinde yayılım blok başına $1/\sqrt{1 + g^4}$ çarpanıyla küçülür; bu değer Xavier ilklemesi ($g = 1$) altında $1/\sqrt{2}$ olur. FFN katmanı :eqref:`eq_collapse-rate` içinde yer almaz. FFN her belirteç üzerinde ayrı ayrı çalışır ve ortalamayı sapmalardan ayırt edemez; bu yüzden ikisinin oranını çok az değiştirir (Alıştırma :exref:`ex_transformer-block-ffn-width-rounding`).

<!--en:6e39a545-->
Ön normalleştirme altında (:eqref:`eq_preln-block`), artık akış hiçbir zaman bir normalleştirme paydasına bölünmez: $L$ bloğu açmak $\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{2L} \mathbf{U}^{(\ell)}$ doğrudan toplamını verir. $2L$ bağımsız alt katman çıktısı akışa varyans eklediğinden, ölçeklenmemiş ön normalleştirme akışının RMS değeri derinlikle $\sqrt{1 + 2\ell\sigma^2}$ olarak büyür (tüm $2L$ alt katmanın bıraktığı toplam varyansı herhangi bir $L$ derinliğinde $O(1)$ düzeyinde tutmak için GPT-2 :cite:`Radford.Wu.Child.ea.2019`, :numref:`sec_gpt` içinde gerçekleştirdiğimiz ve Alıştırma :exref:`ex_transformer-block-stream-variance` içinde sınadığımız üzere her bloğun artık çıktı izdüşümleri `W_o` ve `W_2` için ilkleme standart sapmasını $1/\sqrt{2L}$ ile ölçekler). Öte yandan son normalleştirmede BERT :cite:`Devlin.Chang.Lee.ea.2018`, tüm doğrusal ağırlıkları daha küçük bir $\sigma = 0.02$ standart sapmasıyla ilkleyerek ($d = 256$ için $g^2 \approx 0.10$ ve $g^4 \approx 0.01$ olacak biçimde) :eqref:`eq_collapse-rate` çökmesini yavaşlatır. Bu üç yapılandırmayı (`post-norm`, `pre-norm` ve `post-norm, std 0.02`) 32 blok boyunca karşılaştıralım:

<!--en:66cc7b98-->
$k = 1, \ldots, 32$ blokları boyunca ölçülen belirteç yayılımını, iki son normalleştirme kolu için :eqref:`eq_collapse-rate` tahminiyle (noktalı, $n = 64$) yan yana çizdiriyoruz:

<!--en:93166c88-->
Standart Xavier son normalleştirmesi (`post-norm`) altında belirteç yayılımı :eqref:`eq_collapse-rate` tahminini yakından izleyerek blok 32'ye gelindiğinde neredeyse sıfıra ($\sim 10^{-4}$) çöker: dizideki tüm belirteçler neredeyse özdeş vektörlere sıkışmıştır. Ölçülen eğri noktalı eğrinin biraz altında seyreder; bu da FFN katmanının küçük katkısıdır. Son normalleştirme ilklemesini küçültmek (`post-norm, std 0.02`), blok başına daralmayı 32 blok boyunca belirteç yayılımını koruyacak ölçüde yavaşlatır. Ön normalleştirme (`pre-norm`) de buna tamamen bağışık değildir; çünkü onun dikkat alt katmanları da paylaşılan ortalamaya ekleme yapar. Ancak akışı derinlikle büyüdüğü için her güncelleme bir öncekinden daha hafif kalır ve yayılım yavaşça azalır: Xavier ölçeğinde bile 32 bloktan sonra üçte birinden fazlası korunur (akış RMS değeri ise $1/\sqrt{2L}$ çıktı izdüşümü ölçeklemesiyle eşleştirilmediği sürece $\sqrt{L}$ gibi büyür; Alıştırma :exref:`ex_transformer-block-stream-variance`).

<!--en:f45fd701-->
### İlklemede Gradyanlar

<!--en:f7555db1-->
Belirteç çökmesi ileri geçişin bir özelliğidir, ancak hangi ağırlıkların öğrenebileceğini de belirler. $\ell \in \{1, \dots, 32\}$ blok indeksi boyunca sorgu izdüşümünün $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ gradyan normunu çizdiriyoruz:

<!--en:32430eb0-->
`post-norm` düzeninde sorgu gradyanı blok 1'de $10^{-2}$ civarıyla en büyüktür ve blok 32'de yaklaşık $10^{-9}$ düzeyine düşer. Bu durum, kayıptan en uzaktaki katmanların en az gradyan aldığı derin bir MLP'deki kaybolan gradyanların tam tersidir. Gradyan dönüş yolunda kaybolmaz; derin blokların ileri giderken gördüğü şey yüzünden kaybolur: bir bloğa giren belirteçler neredeyse çakıştığında her anahtar aynı puanı alır ve her değer aynıdır; dolayısıyla bir sorguyu oynatmak çıktıda hiçbir şeyi değiştirmez. Buna bağlı olarak sorgu gradyanı belirteç yayılımının karesiyle küçülür (bir çarpan puanların yalnızca $\boldsymbol{\delta}_i$ sapmaları üzerinden farklılaşmasından, ikinci çarpan ise değerlerin öyle olmasından gelir) ve anahtar gradyanı da onunla birlikte küçülür. Diğer ağırlıklar bundan etkilenmez. Blok 32'de `W_v` ve `W_o` gradyanları `post-norm` ile `pre-norm` düzenlerinde aynı büyüklük mertebesindedir (yukarıda her kol için yazdırılan son satır).

<!--en:8351bfcd-->
`pre-norm` düzeninde, $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(\ell)} = I + \cdots$ içindeki $I$ birim terimi gradyanı kayıptan her bloğa taşır. Onun sorgu gradyanı da birörnek değildir: belirteç yayılımı yavaşça azaldıkça yığın boyunca yaklaşık 30 kat düşer. Ancak son normalleştirmenin altı büyüklük mertebesinden fazla kaybettiği yerde $10^{-3}$ üzerinde kalır. :citet:`xiong2020layer`, ilklemede son normalleştirmeli Transformer modellerinin farklı bir dengesizliğini, yani çıktıya yakın parametrelerdeki büyük gradyanları inceler ve son normalleştirmeli eğitimin neden bir öğrenme oranı ısınmasına bağlı olduğunu, ön normalleştirmenin ise ısınma olmadan eğitilebildiğini gösterir.

<!--en:bb93ce31-->
### RMSNorm

<!--en:032a9029-->
Standart LayerNorm (:numref:`sec_batch_norm`), her $\mathbf{x} \in \mathbb{R}^d$ belirteç vektörünü kendi $\mu = \frac{1}{d}\sum_j x_j$ ortalamasıyla merkezler, standart sapmasıyla ölçekler ve öğrenilmiş $\boldsymbol{\gamma}$ kazancı ile $\boldsymbol{\beta}$ ek girdisini uygular. :citet:`Zhang.Sennrich.2019`, ortalama merkezlemenin ve toplamsal ek girdinin eğitim kararlılığına çok az katkıda bulunduğunu gösterdi: önemli olan karekök ortalama kare büyüklüğünü normalleştirmektir. $\mu$ ve $\boldsymbol{\beta}$ terimlerini atmak **RMSNorm** katmanını verir:

<!--en:d9879676-->
burada $\boldsymbol{\gamma} \in \mathbb{R}^d$ birlerle ilklenir ve $\epsilon = 10^{-5}$ alınır. RMSNorm belirteç başına hem ortalama hem de varyans yerine yalnızca tek bir $\frac{1}{d}\sum_j x_j^2$ kareler ortalaması indirgemesi hesapladığından, LayerNorm doğruluğunu yakalarken daha az bellek indirgemesi gerçekleştirir:

<!--en:cbbe1c47-->
### Sorgu-Anahtar Normalleştirmesi (QK-Norm)

<!--en:beb09a8e-->
Ön normalleştirme dikkat alt katmanına giren $\mathbf{X}$ girdisini normalleştirir, ancak dikkatin içinde $\mathbf{Q} = \textrm{Norm}(\mathbf{X})\mathbf{W}_q$ sorguları ve $\mathbf{K} = \textrm{Norm}(\mathbf{X})\mathbf{W}_k$ anahtarları öğrenilmiş $\mathbf{W}_q, \mathbf{W}_k$ izdüşüm matrisleriyle çarpılır. Eğitim sırasında $\mathbf{W}_q$ ve $\mathbf{W}_k$ matrislerinin tekil değerleri büyürse, ölçeklendirilmiş nokta çarpımı logitleri $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ ağırlık ölçeğiyle karesel olarak büyür ve softmax fonksiyonunu gradyanlarının kaybolduğu one-hot doygunluğuna iter :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`.

<!--en:37339a69-->
**QK-Norm**, dikkat puanlarını hesaplamadan hemen önce $\mathbf{Q}$ ve $\mathbf{K}$ tensörlerine baş başına $d_h$ genişliğinde `RMSNorm` uygular. Cauchy-Schwarz eşitsizliği gereğince birim RMS'li iki vektörün nokta çarpımı $d_h$ ile sınırlıdır; dolayısıyla $\|\mathbf{W}_q\|$ ve $\|\mathbf{W}_k\|$ ne kadar büyürse büyüsün ölçekli $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ logiti büyüklükçe $\sqrt{d_h}$ ile sınırlı kalır (ve rastgele doğrultular için birim varyansa sahiptir):

<!--en:3cc4f5fd-->
QK-Norm olmadan $Q$ ve $K$ tensörleri $\lambda = 4\times$ ve $\lambda = 16\times$ ölçeklendiğinde logit standart sapması karesel olarak sıçrar ($\approx 16$ ve $\approx 256$) ve softmax entropisi sıfıra doğru çöker; $Q$ ve $K$ üzerine `rms_norm` uygulandığında ise logit yayılımı ve dikkat entropisi ağırlık ölçeğine karşı tamamen değişmez kalır.

<!--en:ca6d3eb0-->
## İleri Beslemeli Ağ: GELU'dan SwiGLU'ya

<!--en:d639a04d-->
Özgün Transformer ileri beslemeli ağı, kanal genişliğini $d$ değerinden $d_{\textrm{ff}} = 4d$ değerine genişleten, eleman bazında bir aktivasyon uygulayan (:citet:`Vaswani.Shazeer.Parmar.ea.2017` içinde $\textrm{ReLU}$, GPT-2 ve BERT içinde $\textrm{GELU}$) ve tekrar $d$ boyutuna izdüşüren iki katmanlı bir MLP'dir:

<!--en:b0fa6e7c-->
ve $2 \cdot d \cdot 4d = 8d^2$ ağırlık parametresi kullanır.

<!--en:f916b73a-->
:citet:`Dauphin.Fan.Auli.ea.2017` ve :citet:`Shazeer.2020` çalışmalarını izleyen modern Transformer mimarileri, :eqref:`eq_ffn` ifadesini ek girdisiz bir **SwiGLU** kapılı doğrusal birimiyle değiştirir; bu birim, $\mathbf{W}_2$ ile tekrar $\mathbb{R}^d$ uzayına izdüşürmeden önce $\textrm{SiLU}$ aktivasyonlu bir $\mathbf{x}\mathbf{W}_g$ kapı izdüşümü ($\textrm{SiLU}(z) = z \sigma(z)$) ile doğrusal bir $\mathbf{x}\mathbf{W}_1$ yukarı izdüşümünün eleman bazında çarpımını alır:

<!--en:618dc43c-->
`SwiGLU` katmanı $d \times d_{\textrm{ff}}$ ($\mathbf{W}_g, \mathbf{W}_1$) ve $d_{\textrm{ff}} \times d$ ($\mathbf{W}_2$) şeklinde *üç* matris kullandığından, $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ belirlemek $3 d d_{\textrm{ff}} \approx 8d^2$ sonucunu verir ve $4d$ genişlikli GELU MLP'nin hem parametre sayısını hem de FLOP sayısını eşleştirir:

<!--en:68a0e4ca-->
## Yapılandırılabilir Bir `TransformerBlock`

<!--en:8df01549-->
Şimdi ön normalleştirme veya son normalleştirme yerleşimini (`pre_norm`), `RMSNorm` veya `LayerNorm` seçimini (`norm`), `SwiGLU` veya `GELU` FFN türünü (`act`), ek girdi anahtarını (`bias`) ve takılabilir `attn_factory` ile `ffn_factory` kancalarını (bunlar ilerleyen kısımların bloğu yeniden yazmadan :numref:`sec_gpt` içinde nedensel RoPE dikkatini veya :numref:`sec_moe` içinde Uzmanlar Karışımı katmanlarını takmasına olanak tanır) birleştiren `TransformerBlock` sınıfını kuruyoruz:

<!--en:bb6567af-->
### Parametre Sayısı

<!--en:e774321e-->
$d = 256, H = 8$ ayarında varsayılan modern bloğu (`RMSNorm`, `SwiGLU`, `bias=False`) 2017/GPT-2 türevleriyle (`GELU`, `LayerNorm`, `bias=True`) karşılaştırmak, her yapılandırmanın $\approx 12 d^2 = 786{,}432$ parametre (dikkatte $4d^2$ ve FFN içinde $8d^2$) tuttuğunu doğrular:

<!--en:30ac03ff-->
## Özet

<!--en:d646c5ec-->
Bir **Transformer bloğu**, **belirteç karıştırmayı** (dizi konumları boyunca çok başlı dikkat) **kanal karıştırmadan** ($d$ öznitelik boyunca konuma göre ileri beslemeli ağ) ayırır ve her iki güncellemeyi de paylaşılan bir artık akışa ekler. **Ön normalleştirme** (:eqref:`eq_preln-block`) yalnızca her alt katmanın girdisini normalleştirerek artık akışı kesintisiz bir birim yolu olarak bırakırken, **son normalleştirme** (:eqref:`eq_postln-block`) doğrudan akışın kendisini normalleştirir; Xavier ölçeğinde derin bir son normalleştirme yığını belirteçler arası farkları üstel hızda kaybeder (:eqref:`eq_collapse-rate`) ve üst bloklarının sorgu ile anahtar gradyanlarını aç bırakır; buna karşılık her bloğun artık çıktı izdüşümlerini (`W_o` ve `W_2`) $1/\sqrt{2L}$ ile ölçeklemek ön normalleştirme akış varyansını keyfî $L$ derinliği boyunca $O(1)$ düzeyinde tutar. Modern bloklar, LayerNorm'un ortalama çıkarmasını ve toplamsal ek girdisini atan **RMSNorm** (:eqref:`eq_rmsnorm`) katmanını, izdüşüm ağırlıklarındaki büyümeden bağımsız olarak dikkat logitlerini Cauchy-Schwarz eşitsizliği üzerinden sınırlamak üzere baş başına **QK-Norm** ile eşleştirir. Son olarak **SwiGLU** (:eqref:`eq_swiglu`), standart bir FFN'nin $8d^2$ parametre ve FLOP bütçesini eşleştirecek biçimde iki matrisli $4d$ ileri beslemeli ağı $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ genişliğinde üç matrisli kapılı bir çarpımla değiştirir.

<!--en:2294243a-->
## Alıştırmalar

<!--en:ede77121-->
1. **RMSNorm'un ölçek değişmezliği ve Jacobi matrisi.** $\mathbf{y} = \textrm{RMSNorm}(\mathbf{x})$ işleminin $\epsilon = 0$ ve $\boldsymbol{\gamma} = \mathbf{1}$ ile :eqref:`eq_rmsnorm` içindeki gibi davrandığını varsayın.
   1. Her $c > 0$ skaleri için $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$ olduğunu gösterin.
   2. Jacobi matrisinin $J(\mathbf{x}) = \frac{\sqrt{d}}{\|\mathbf{x}\|_2}\bigl(\mathbf{I} - \frac{\mathbf{x}\mathbf{x}^\top}{\|\mathbf{x}\|_2^2}\bigr)$ olduğunu göstermek için $\mathbf{y} = \sqrt{d}\, \mathbf{x} / \|\mathbf{x}\|_2$ ifadesinin türevini alın ve $J(\mathbf{x})\mathbf{x} = \mathbf{0}$ olduğunu doğrulayın. $\mathbf{x}$ vektörüne paralel herhangi bir radyal bozulma neden $J(\mathbf{x})$ matrisinin sıfır uzayında yer almak zorundadır?

<!--en:c581ee64-->
2. **Açılmış artık akış ve gradyan birim yolu.** $L$ bloklu bir ön normalleştirme yığınının $2L$ alt katmanını $f_1, f_2, \dots, f_{2L}$ olarak numaralandırın; burada tek indeksler dikkat alt katmanları, çift indeksler ise FFN alt katmanlarıdır.
   1. $\mathbf{X}^{(L)}$ tensörünü açıkça $\mathbf{X}^{(0)} + \sum_{m=1}^{2L} f_m(\textrm{Norm}(\mathbf{X}^{(m-1)/2}))$ biçiminde yazmak için :eqref:`eq_preln-block` ifadesini açın.
   2. $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(0)}$ türevini $2L$ adet Jacobi matrisinin çarpımı olarak yazmak için zincir kuralını uygulayın, baş terimleri açın ve ortaya çıkan $\mathbf{I}$ birim terimini her çarpanın soldan $J_{\textrm{Norm}}$ ile çarpıldığı son normalleştirme çarpımıyla karşılaştırın.

<!--en:a9c38797-->
3. **`TransformerBlock` içinde QK-Norm.** `d2l.MultiHeadAttention` sınıfını saran ve dikkat puanlarını hesaplamadan önce baş başına sorgulara ve anahtarlara `d // h` genişliğinde bir RMSNorm uygulayan bir `attn_factory` yazın. İzdüşüm ağırlıkları $4\times$ (veya $16\times$) ile çarpılmış 16 bloklu bir yığın üzerinde dikkat entropisinin sıfırdan uzak sınırlı kaldığını doğrulayın.

<!--en:9cad4238-->
4. **Derinlik boyunca akış varyansı bütçesi.** Ön normalleştirme düzeninde her alt katman artık akışa bir güncelleme ekler. `signal_stats` işlevini `W_o` ve `W_2` matrisleri $0.02/\sqrt{2L}$ standart sapmayla, diğer tüm matrisler ise $0.02$ standart sapmayla çekilecek biçimde değiştirin ve bunu $L \in \{8, 16, 32, 64\}$ için tüm matrislerin $0.02$ standart sapmayla çekildiği durumla karşılaştırın. Ölçekleme olmadan son akış RMS değerinin $L$ ile büyüdüğünü, $1/\sqrt{2L}$ kuralı altında ise sabite yakın kaldığını doğrulayın.
   :exlabel:`ex_transformer-block-stream-variance`

<!--en:b6f90639-->
5. **Belirteç çökme hızı.** :eqref:`eq_collapse-rate` tahmininde, yalnızca dikkat alt katmanının belirteçler arasında karıştırma yaptığı, FFN katmanının ise konuma göre çalıştığı gerekçesiyle FFN için bir çarpan bulunmaz.
   1. `MiniBlock` sınıfını dikkat alt katmanı atlanacak ($\mathbf{H} = \textrm{Norm}(\mathbf{X})$) ve yalnızca son normalleştirmeli FFN çalışacak biçimde değiştirin ve `signal_stats(pre_norm=False)` çağrısını yeniden çalıştırın (artık hiçbir dikkat ağırlığı kullanılmadığından gradyan satırlarını kaldırın). 32 bloktan sonra ne kadar belirteç yayılımı kalır?
   2. Şimdi FFN katmanını atlayın ve dikkat alt katmanını tutun. $k = 8, 16, 32$ noktalarında ölçülen yayılım :eqref:`eq_collapse-rate` tahminine ne kadar yaklaşır?
   3. Yalnızca FFN içeren yığın yine de biraz daralır. GELU işlevinin hangi özelliği konuma göre çalışan bir ağın tüm belirteçlerin paylaştığı küçük bir vektör eklemesine yol açar?
   :exlabel:`ex_transformer-block-ffn-width-rounding`

<!--en:3cce5cba-->
[Tartışmalar](https://d2l.discourse.group/t/36774)

<!--en:26de144d-->
Transformer Bloğu: Ön Normalleştirme, SwiGLU ve Sinyal Yayılımı<br>**artık akış · ön normalleştirme ve son normalleştirme · belirteç çökmesi · RMSNorm ve QK-Norm · SwiGLU · 12d² sayımı**

<!--en:ddf34141-->
::: {.slide title="Yalnızca Dikkat Katmanlarını Üst Üste Dizmek Derinlikte Neden Başarısız Olur?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:3bca3ab5-->
- **Belirteç başına doğrusal olmama yok:** Dikkat katmanları arasında konuma göre bir FFN olmadığında doğrusal izdüşümler her belirtecin kanalları üzerinde tek bir düşük kerteli eşlemeye çöker.

<!--en:e7849f3e-->
- **Belirteç çökmesi ve aç kalan gradyanlar:** Xavier ilklemeli $L = 32$ son normalleştirme bloğunu üst üste dizmek belirteç yayılımını $\sim 10^{-4}$ düzeyine çökertir ve blok 32'nin sorgu gradyanlarını, yani $\|\partial \mathcal{L} / \partial \mathbf{W}_q^{(32)}\|_F$ normunu $\sim 10^{-9}$ değerine düşürür.

<!--en:fd196e07-->
::: {.slide title="Artık Akış Üzerinde Belirteç Karıştırma ve Kanal Karıştırma"}

<!--en:37774c41-->
[Blok Anatomisi]{.kicker}

<!--en:a9005933-->
- **Paylaşılan artık akış $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$:** Temsillerin üzerine yazmak yerine her alt katman akıştan okur, $\mathbb{R}^{B \times n \times d}$ içinde bir güncelleme hesaplar ve bunu geri ekler.

<!--en:b15b71b1-->
- **Çok başlı dikkat (belirteç karıştırma):** $1, \dots, n$ dizi konumlarının haberleştiği *tek* operatördür ($4d^2$ parametre).

<!--en:87e27c8f-->
- **Konuma göre FFN (kanal karıştırma):** Her $\mathbf{x}_i \in \mathbb{R}^d$ belirteç vektörüne bağımsız olarak özdeş bir MLP uygulayarak dikkatin topladığı bağlamı dönüştürür ($8d^2$ parametre, yani bloğun üçte ikisi).

<!--en:03cf153e-->
::: {.slide title="Normalleştirme Yerleşimi: Son Normalleştirme ve Ön Normalleştirme"}

<!--en:c0dae5ea-->
[Normalleştirme Yerleşimi]{.kicker}

<!--en:ba828e07-->
- **Son normalleştirme (2017 / BERT):** Normalleştirmeyi doğrudan ana artık akışın üzerine yerleştirir:
  $$\mathbf{H} = \mathrm{Norm}_1(\mathbf{X} + \mathrm{Attn}(\mathbf{X})), \quad \mathbf{Y} = \mathrm{Norm}_2(\mathbf{H} + \mathrm{FFN}(\mathbf{H}))$$

<!--en:62335f5d-->
- **Ön normalleştirme (GPT-2 / Llama / Qwen):** Ana akışın kesintisiz ilerlemesi için normalleştirmeyi her alt katmanın girdi dalına taşır:
  $$\mathbf{H} = \mathbf{X} + \mathrm{Attn}(\mathrm{Norm}_1(\mathbf{X})), \quad \mathbf{Y} = \mathbf{H} + \mathrm{FFN}(\mathrm{Norm}_2(\mathbf{H}))$$

<!--en:755cfb88-->
::: {.slide title="Son Normalleştirme ve Ön Normalleştirme İki Satır Kodla Ayrılır"}

<!--en:ce0f4436-->
[Gerçekleştirim]{.kicker}

<!--en:5d873470-->
Tanılayıcı `MiniBlock` sınıfımız her iki yerleşim için özdeş ağırlıklar kullanır ve yalnızca `norm1` ile `norm2` katmanlarının artık toplamı mı yoksa dal girdilerini mi sardığını değiştirir:

<!--en:45f2a54f-->
Eğitilmemiş $L$ bloklu bir yığın gerekirci bir rastgele işlev olduğundan, her iki yerleşimin ilklemede ($t = 0$) sinyal varyansını, belirteçler arası çeşitliliği ve gradyanları nasıl yaydığını ölçebiliriz.

<!--en:8041dbf5-->
::: {.slide title="Son Normalleştirme Derinlik Boyunca Belirteçleri Neden Birbirine Sıkıştırır?"}

<!--en:7b76940e-->
[Belirteç Çökmesinin Mekanizması]{.kicker}

<!--en:6d16f412-->
- Her $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$ belirteç vektörünü $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ dizi ortalamasına ve belirtece özgü $\boldsymbol{\delta}_i$ sapmasına ayrıştırın.

<!--en:b1fd1ba4-->
- **Rastgele dikkat $\boldsymbol{\mu}$ bileşenini güçlendirir:** Birörnek başlangıç ağırlıkları her belirtece $\mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ eklerken $\boldsymbol{\delta}_i$ sapmaları birbirini götürür.

<!--en:517d8b6d-->
- **Son normalleştirme aşağı doğru yeniden ölçekler:** Her belirteci aynı çarpana bölmek akışın uzunluğunu geri kazandırır, ancak her katmanda $\boldsymbol{\delta}_i$ sapmasını $\boldsymbol{\mu}$ ortalamasına göre küçültür (`LayerNorm` belirteçleri değil, *kanalları* merkezler).

<!--en:c5b14f15-->
::: {.slide title="Belirteç Çökmesinin Üstel Hızını Tahmin Etme"}

<!--en:de057a66-->
[Matematiksel Türetim]{.kicker}

<!--en:ee777553-->
- Ortak belirteç enerjisinin ayrık belirteç enerjisine oranı $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_{i=1}^n \|\boldsymbol{\delta}_i\|^2$ olsun; böylece bağıl belirteç yayılımı $s = (1 + \rho)^{-1/2}$ olur.

<!--en:8ba6b756-->
- İzdüşüm başına $g^2 = d\sigma^2$ varyans kazancıyla her son normalleştirme bloğu $\rho \mapsto (1 + g^4)\rho$ büyümesini üretir:
  $$s_k \approx \left(1 + \frac{(1 + g^4)^k}{63}\right)^{-1/2}$$

<!--en:f722f38b-->
::: {.slide title="Ölçülen Belirteç Yayılımı Analitik Yasayla Eşleşir"}

<!--en:63718f6d-->
[Deneysel Doğrulama]{.kicker}

<!--en:0a5054d9-->
- **Son normalleştirme + Xavier (`C0`):** Belirteç yayılımı derinlik boyunca üstel olarak azalır ve blok 32'ye gelindiğinde $\sim 10^{-4}$ düzeyine düşer (`GELU` işlevinin pozitif ortalaması FFN içinde de küçük bir paylaşılan vektör eklediği için yalnızca dikkati içeren noktalı eğrinin biraz altındadır).

<!--en:c1be2f73-->
- **Son normalleştirme + $\mathcal{N}(0, 0.02^2)$ (`C2`):** Küçük ağırlıklar $g^4 \approx 0.01$ tutarak $d = 256$ genişlikte 32 katman boyunca belirteç yayılımını $0.97$ düzeyinde korur.

<!--en:f14628e7-->
- **Ön normalleştirme + Xavier (`C1`):** Büyük Xavier ağırlıklarıyla ($g = 1$) bile ön normalleştirme üstel çökme olmadan belirgin bir belirteç çeşitliliğini ($s_{32} \approx 0.37$) korur.

<!--en:0c156638-->
::: {.slide title="Tuzak: Sabit 0.02 Ağırlık Ölçeği Model Genişliğiyle Büyür"}

<!--en:af5b852a-->
[Genişlik Ölçekleme Tuzağı]{.kicker}

<!--en:131ee3a1-->
- Eleman varyansı sabit $\sigma^2 = 0.02^2$ olan $\mathbf{W} \in \mathbb{R}^{d \times d}$ için izdüşüm başına varyans kazancı $d$ genişliğiyle doğrusal büyür:
  $$g^2 = d \sigma^2 = 0.0004\,d$$

<!--en:42e34be6-->
- Sabit bir $\sigma = 0.02$ yalnızca $d \ll 2{,}500$ için küçüktür; öncü model genişliklerinde ($d = 4{,}096$), $g^2 = 1.64 > 1$ son normalleştirmeli yığınları Xavier ilklemesinden bile daha hızlı çökertir.

<!--en:ab1747ed-->
::: {.slide title="Belirteç Çökmesi Sorgu ve Anahtar Gradyanlarını Aç Bırakır"}

<!--en:f410a91e-->
[Geriye Sinyal Yayılımı]{.kicker}

<!--en:a02928ae-->
- **Üst katmanlarda $\mathbf{W}_q, \mathbf{W}_k$ için kaybolan gradyanlar:** Blok 32'ye gelen $\mathbf{x}_1, \dots, \mathbf{x}_n$ belirteçleri neredeyse özdeş olduğunda $\mathbf{W}_q$ veya $\mathbf{W}_k$ matrisini küçükçe değiştirmek tüm dikkat puanlarını eşit kaydırır ve softmax ağırlıklı ortalamasını değiştirmeden bırakır ($\|\nabla_{\mathbf{W}_q^{(32)}} \mathcal{L}\|_F \sim 10^{-9}$).

<!--en:96c2d2a6-->
- **Geriye doğru sönümlenme değildir:** Son normalleştirmede $\mathbf{W}_q$ gradyanı blok 1'de en büyüktür ($\sim 10^{-2}$) ve belirteç yayılımının karesiyle küçülür; blok 32'deki $\mathbf{W}_v$ ve $\mathbf{W}_o$ gradyanları büyüklük mertebesi bakımından ön normalleştirmeyle eşleşir. **Ön normalleştirme** (`C1`) 32 blok boyunca altı büyüklük mertebesinden fazla değil, yaklaşık 30 kat kaybeder.

<!--en:887544c3-->
::: {.slide title="Açılmış Ön Normalleştirme Akışı ve 1/√(2L) Artık Ölçeklemesi"}

<!--en:ee2de8be-->
[Ön Normalleştirme Varyans Denetimi]{.kicker}

<!--en:88fa45c7-->
- $L$ adet ön normalleştirme bloğunu açmak kesintisiz bir birim otoyolu ortaya koyar:
  $$\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{L} \bigl(\mathrm{Attn}_\ell(\mathrm{Norm}(\mathbf{X}^{(\ell-1)})) + \mathrm{FFN}_\ell(\mathrm{Norm}(\mathbf{H}^{(\ell)}))\bigr)$$

<!--en:d265f579-->
- **GPT-2'nin $1/\sqrt{2L}$ ölçekleme kuralı:** Blok başına iki artık yazma matrisinin (`W_o` ve `W_2`) başlangıç standart sapmasını $1/\sqrt{2L}$ ile ölçeklemek, birikimli akış varyansını herhangi bir $L$ derinliğinde $\sum_{m=1}^{2L} \frac{\sigma^2}{2L} = \sigma^2 = O(1)$ düzeyinde tutar.

<!--en:6bdb215e-->
::: {.slide title="RMSNorm: Hız İçin Ortalama Merkezlemeden Vazgeçme"}

<!--en:d25cce71-->
[Normalleştirme Biçimi]{.kicker}

<!--en:2925b450-->
Zhang ve Sennrich (2019), `LayerNorm` kararlılığının $\mu = \frac{1}{d}\sum_j x_j$ kanal ortalamasını merkezlemekten ziyade karekök ortalama kare büyüklüğünü sınırlamaktan kaynaklandığını gösterdi:

<!--en:10844088-->
**Ölçek ve kaydırma değişmezliği:** Her iki norm da pozitif yeniden ölçeklemeye ($\mathbf{x} \mapsto 3\mathbf{x}$) karşı değişmezdir; buna karşılık sabit bir kaydırma eklemek ($\mathbf{x} \mapsto \mathbf{x} + 10$) `RMSNorm` çıktısını değiştirirken `LayerNorm` çıktısını değiştirmez. $\mu$ ve $\boldsymbol{\beta}$ terimlerini atmak belirteç başına HBM üzerinde bir indirgeme geçişi tasarruf ettirir.

<!--en:36fa3566-->
::: {.slide title="Sorgu-Anahtar Normalleştirmesi (QK-Norm) Logitleri Sınırlar"}

<!--en:0821ecab-->
[Dikkat Kararlılığı]{.kicker}

<!--en:f7c75717-->
- **Karesel logit patlaması:** Eğitim sırasında $\mathbf{W}_q$ ve $\mathbf{W}_k$ spektral normları $\lambda$ oranında büyürse, $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ dikkat logitleri **$\lambda^2$** oranında büyüyerek softmax fonksiyonunu doygunluğa sokar.

<!--en:0d385a2e-->
- **Baş başına `QK-Norm`:** Sorgulara ve anahtarlara $d_h$ genişliğinde `RMSNorm` uygulamak $\|\hat{\mathbf{q}}_i\|_2 = \|\hat{\mathbf{k}}_j\|_2 = \sqrt{d_h}$ eşitliğini zorunlu kılarak katı bir Cauchy-Schwarz sınırı dayatır:
  $$\frac{|\hat{\mathbf{q}}_i^\top \hat{\mathbf{k}}_j|}{\sqrt{d_h}} \le \sqrt{d_h}$$

<!--en:71030f11-->
::: {.slide title="QK-Norm Altında Deneysel Logit ve Entropi Değişmezliği"}

<!--en:7a0e5db5-->
[QK-Norm Doğrulaması]{.kicker}

<!--en:18b06421-->
$n = 64$ rastgele belirteç ($d_h = 64$, birörnek entropi $\ln 64 \approx 4.16$ nat) üzerinde $\mathbf{W}_q$ ve $\mathbf{W}_k$ matrislerini $\lambda \in \{1, 4, 16\}$ ile ölçeklemek softmax çökmesini ve `QK-Norm` toparlanmasını gösterir:

<!--en:1175030b-->
::: {.slide title="QK-Norm Logit Yayılımını ve Entropiyi Sabit Tutar"}

<!--en:7a0e5db5-2-->
[QK-Norm Doğrulaması]{.kicker}

<!--en:df5cff3c-->
`QK-Norm` olmadan $16\times$ ağırlık büyümesi logit standart sapmasını $16^2 = 256\times$ şişirir ve dikkat entropisini $\approx 0.01\text{--}0.03$ nat düzeyine (one-hot) çökertir; `QK-Norm` ile logit yayılımı ($\approx 1.0$) ve entropi ($\approx 3.7$) tamamen değişmez kalır.

<!--en:ef75e1ef-->
::: {.slide title="Anahtar-Değer Belleği Olarak İleri Beslemeli Ağ"}

<!--en:d1fa7d93-->
[Kanal Karıştırma]{.kicker}

<!--en:30ec0071-->
- İki katmanlı FFN'yi $\mathbf{W}_1$ matrisinin $\mathbf{w}_{1,j} \in \mathbb{R}^d$ sütunları ve $\mathbf{W}_2$ matrisinin $\mathbf{w}_{2,j} \in \mathbb{R}^d$ satırları cinsinden yazmak içerik adresli bir bellek bankasını ortaya koyar (Geva vd., 2021):
  $$\mathrm{FFN}_{\mathrm{GELU}}(\mathbf{x}) = \sum_{j=1}^{4d} \mathrm{GELU}(\mathbf{x}^\top \mathbf{w}_{1,j})\, \mathbf{w}_{2,j}$$

<!--en:62aa7037-->
- **Baskın parametre payı:** İki adet $d \times 4d$ matrisi $8d^2$ parametre tutar (GPT-2 Small içinde blok başına $3{,}072$ algılayıcı yuvası).

<!--en:c3d7788e-->
::: {.slide title="GELU MLP'lerden Kapılı SwiGLU Ağlarına"}

<!--en:05e292cd-->
[Kapılı İleri Beslemeli Ağlar]{.kicker}

<!--en:0e6886c9-->
- Modern Transformer mimarileri iki matrisli `GELU` MLP'yi ek girdisiz kapılı bir **`SwiGLU`** ağıyla değiştirir (Shazeer, 2020):
  $$\mathrm{FFN}_{\mathrm{SwiGLU}}(\mathbf{x}) = \bigl(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot (\mathbf{x}\mathbf{W}_1)\bigr)\mathbf{W}_2$$

<!--en:091bf24c-->
- **$8d^2$ bütçesini eşleştirme:** Gizli genişliği $4d$ değerinden $d_{\text{ff}} = \operatorname{round}(\frac{8}{3}d)$ değerine küçültmek, 3 matrisli parametre sayısını $3 \times d \times \frac{8}{3}d = 8d^2$ düzeyinde tutar.

<!--en:37fb06bc-->
::: {.slide title="Parametre Sayısı Eşleştirilmiş Tek Sınıfta Her İki FFN Türevi"}

<!--en:12e5b97f-->
[FeedForward Gerçekleştirimi]{.kicker}

<!--en:aea5dd9f-->
`FeedForward` modülümüz birebir aynı $8d^2$ parametre ve FLOP bütçesinde $4d$ `GELU` MLP ile $\frac{8}{3}d$ `SwiGLU` ağı arasında temiz biçimde geçiş yapar:

<!--en:9ff50588-->
$d = 256$ için `act='gelu'` seçimi $2 \times 256 \times 1024 = 524{,}288$ parametre kullanırken, `act='swiglu'` seçimi $3 \times 256 \times 683 = 524{,}544$ parametre kullanır ($\frac{8}{3}\cdot 256 = 682.67 \to 683$ yuvarlaması nedeniyle $8.004\,d^2$).

<!--en:61b15b2f-->
::: {.slide title="Tek Yapılandırılabilir TransformerBlock ve Parametre Sayımı"}

<!--en:3deca60b-->
[Birleşik Blok ve Sayım]{.kicker}

<!--en:a4a7966c-->
`TransformerBlock`, her zaman $\approx 12d^2$ parametre tutarak `norm` (`'rms'` veya `'layer'`), `act` (`'swiglu'` veya `'gelu'`), `pre_norm`, `bias` ve takılabilir `attn_factory` / `ffn_factory` kancalarını birleştirir:

<!--en:c0bba112-->
**$12d^2$ pratik kuralı:** $H_{\text{kv}} = H$ olan her yoğun blokta çok başlı dikkat **$4d^2$** parametre ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$) ve FFN **$8d^2$** parametre tutar; böylece katman başına toplam **$12d^2$** (GPT-2'nin $d = 768$ genişliğinde blok başına $7.08\text{M}$) elde edilir.

<!--en:f4f3c16f-->
::: {.slide title="Kavram Kontrolü: Bir Transformer Bloğu Tasarlama"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:38a668a3-->
Aşağıdaki üç tasarım sorusunu çözün:

<!--en:361209a4-->
1. **Adil olmayan bileşen analizi tuzağı:** Bir araştırmacı $d = 768$ genişlikte bir $4d$ `GELU` FFN katmanını bir `SwiGLU` FFN ile değiştirir, ancak gizli genişliği $4d = 3{,}072$ değerinden $\frac{8}{3}d = 2{,}048$ değerine değiştirmeyi unutur. Blok başına yanlışlıkla kaç fazladan parametre eklemiştir?

<!--en:7a60198c-->
2. **`QK-Norm` ölçeklemesi:** `QK-Norm` olmadan $\mathbf{W}_q$ ve $\mathbf{W}_k$ matrislerini $\lambda = 8$ ile çarpmak dikkat logiti standart sapmasını hangi çarpanla ölçekler? `QK-Norm` ile bu çarpan nedir?

<!--en:77c416a9-->
3. **Derinlik ölçeklemesi:** 32 bloklu bir ön normalleştirme modelinde GPT-2, $\mathbf{W}_o$ ve $\mathbf{W}_2$ matrislerinin başlangıç standart sapmasını hangi çarpanla ölçekler?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:ca381658-->
1. **Blok başına $+4d^2 \approx 2.36\text{M}$ fazladan parametre** ($8d^2 = 4.72\text{M}$ karşısında $12d^2 = 7.08\text{M}$, yani FFN boyutunda $50\%$ artış); bu da mimari kalitesini model kapasitesiyle karıştırır.

<!--en:fb855a40-->
2. `QK-Norm` olmadan **$\lambda^2 = 64\times$** (softmax çıktısını one-hot doygunluğuna sürer); `QK-Norm` ile **$1\times$ (değişmez)**.

<!--en:8bcfa971-->
3. **$1 / \sqrt{2L} = 1 / \sqrt{64} = 1/8 = 0.125$**; tüm $2L = 64$ artık dalın varyans toplamını $O(1)$ düzeyinde tutar.

<!--en:94e38d41-->
::: {.slide title="Özet: Transformer Bloğunun Anatomisi ve Kararlılığı"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:315df129-->
- **Belirteç karıştırma ($4d^2$) + kanal karıştırma ($8d^2$):** Çok başlı dikkat ve `SwiGLU` FFN ($d_{\text{ff}} = \frac{8}{3}d$) blok başına toplam $12d^2$ parametre eder.

<!--en:ad760aa0-->
- **Ön normalleştirme + $1/\sqrt{2L}$ çıktı ölçeklemesi:** Birikimli akış varyansını $L$ derinliği boyunca $O(1)$ düzeyinde tutarken birim gradyan otoyolunu korur.

<!--en:19742837-->
- **`RMSNorm` ve `QK-Norm`:** Hızlı ölçek normalleştirmesi ve Cauchy-Schwarz logit sınırı ($\le \sqrt{d_h}$).
