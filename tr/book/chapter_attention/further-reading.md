<!--en:7902ddfd-->
# İleri Okuma

<!--en:7ca3a29b-->
Önceki bölümler her katman bileşeni için temsili birer tasarım geliştirdi: softmax tablo araması (:numref:`sec_queries-keys-values`), ölçeklendirilmiş nokta çarpımı puanlaması ve maskeleme (:numref:`sec_attention-scoring-functions`), çok başlı ve gruplu sorgu özdikkati (:numref:`sec_multihead-attention`), konumsal kodlamalar (:numref:`sec_positional-information`), döşemeli çevrim içi softmax (:numref:`sec_attention-at-scale`), kayan pencereli ve doğrusal dikkat (:numref:`sec_windowed-linear-attention`) ve mekanistik devreler (:numref:`sec_what-attention-computes`). Bu bölüm yakından ilişkili çeşitlemeleri, modern açık ağırlıklı modellerdeki mimari iyileştirmeleri ve birincil literatürü inceler.

<!--en:f9243964-->
## Tablo Araması ve Normalleştirilmesi

<!--en:eacf96f0-->
### İlişkisel Bellek Olarak Dikkat

<!--en:7ac2ec98-->
:citet:`Ramsauer.Schafl.Lehner.ea.2021`, bir softmax dikkat adımının saklanan örüntüleri anahtar/değer satırları olan sürekli bir *modern Hopfield ağının* tek bir güncellemesine karşılık geldiğini göstererek softmax dikkatini klasik ilişkisel belleklere bağlar. Ters sıcaklık (çekirdek regresyonunda $1/\sigma^2$, nokta çarpımı dikkatinde $1/\sqrt{d}$), sabit noktaların tekil saklanan örüntüler mi (yüksek ters sıcaklık) yoksa birden fazla örüntü üzerindeki yarı kararlı ortalamalar mı (düşük ters sıcaklık) olacağını belirler. Yazarlar bu bakış açısıyla BERT gibi önceden eğitilmiş kodlayıcılardaki erken katmanların ağırlıklı olarak geniş ortalama alma rejiminde, daha derin katmanların ise keskin erişim rejiminde çalıştığını gözlemler. Uyarlamalı çekirdek bant genişlikleri :cite:`Silverman86`, sorguya veya dikkat başına bağlı softmax sıcaklıklarına karşılık gelir.

<!--en:43012c03-->
### Monoton Hizalama

<!--en:f1a68df5-->
:citet:`Bahdanau.Cho.Bengio.2014` makine çevirisi için kısıtsız içerik tabanlı hizalamayı sunmadan bir yıl önce :citet:`Graves.2013`, el yazısı sentezi için türevlenebilir bir *monoton* konum tabanlı dikkat mekanizması tanımlayarak ortalama konumları her kalem darbesiyle monoton biçimde ilerleyen bir Gauss pencereleri karışımını parametreleştirmişti; bu tümevarımsal yanlılık konuşma ve el yazısı için uygundur (:cite:`rabiner1993fundamentals`) ancak çevirideki sözcük sırası devriklikleri için fazla kısıtlayıcıdır (:numref:`subsec_learned-alignment`).

<!--en:eeca9527-->
### Toplamı Bir Olması Gerekmeyen Ağırlıklar

<!--en:2a2284eb-->
Bir softmax satırının toplamı bir olmak zorunda olduğundan ilgili anahtarı bulunmayan bir sorgu olasılık kütlesini çoğu zaman başlangıç belirtecine, yani :numref:`subsec_cross-attention-alignment` ve :numref:`sec_what-attention-computes` içindeki *dikkat yutağına* boşaltır (ayrıca bkz. :numref:`subsec_kv-cache-sinks`). :citet:`Sun.Chen.Kolter.ea.2024` dikkat yutaklarını artık akışta örtük ek girdi terimleri gibi davranan devasa aykırı aktivasyonlarla ilişkilendirirken :citet:`Barbero.Arroyo.Gu.ea.2025` bu yutakların etkisiz bir hedef sunarak derin ve uzun bağlamlı Transformer modellerinde temsil çöküşünü önlediğini savunur.

<!--en:ce9a76df-->
Yakın dönemli birkaç tasarım, başların bir girdi belirteci yutağına gerek duymadan boşta kalabilmesi için birim toplam kısıtını gevşetir:

<!--en:09c2859d-->
* **Sigmoid dikkat** :cite:`Ramapuram.Danieli.Dhekane.ea.2025`, satır bazındaki softmax işlemini $-\log n$ kadar ötelenmiş eleman bazında bir lojistik sigmoid ile değiştirerek ağırlıkları $1/(n + 1)$ civarında ilkler.

<!--en:749a28e7-->
* Qwen3-Next :cite:`Qwen.Team.2025` modelinde kullanılan **kapılı dikkat** :cite:`Qiu.Wang.Zheng.ea.2025`, her başın softmax çıktısını girdiye bağlı bir sigmoid kapısıyla çarpar.

<!--en:20df9920-->
* `gpt-oss` :cite:`OpenAI.2025` içinde kullanılan **öğrenilebilir yutak logitleri**, softmax paydasına ilişkili değer vektörü bulunmayan eğitilebilir bir sanal anahtar puanı ekler.

<!--en:8a6f1e90-->
* **Diferansiyel dikkat** :cite:`Ye.Dong.Xia.ea.2025`, ilgisiz anahtarlar üzerindeki ortak kipli arka plan ağırlığını sadeleştirmek üzere baş başına iki softmax dağılımının farkını alır.

<!--en:c599fa90-->
## Özdikkat ve Dikkat Başları

<!--en:56792267-->
### Kökenler ve Baş Fazlalığı

<!--en:98988fa9-->
Özdikkat; :citet:`Vaswani.Shazeer.Parmar.ea.2017` izdüşümlü çok başlı özdikkati Transformer mimarisinde birleştirmeden önce *dizi içi dikkat* yinelemelerinden :cite:`Cheng.Dong.Lapata.2016`, doğal dil çıkarımı için yinelemesiz ayrıştırılabilir dikkatten :cite:`Parikh.Tackstrom.Das.ea.2016` ve çeşitlilik cezalı çok satırlı tümce gömmelerinden :cite:`Lin.Feng.Santos.ea.2017` evrilmiştir.

<!--en:c8e64bf8-->
Tek karışım darboğazını aşmak için birden fazla baş şart olsa da (:numref:`subsec_one-mixture-bottleneck`) eğitilmiş modeller test aşamasında çoğu zaman önemli ölçüde baş fazlalığı sergiler: :citet:`Michel.Levy.Neubig.2019` ve :citet:`Voita.Talbot.Moiseev.ea.2019`, BERT ve sinirsel makine çevirisi modellerindeki başların büyük bir kesrinin eğitim sonrasında çok az performans kaybıyla budanabildiğini, geriye konumsal, sözdizimsel ve seyrek sözcük başlarından oluşan bir çekirdeğin kaldığını göstermiştir. Modern mimarilerde parametre ve önbellek verimliliği, gruplu sorgu dikkati aracılığıyla daha eğitim öncesinde sağlanır (:numref:`subsec_kv-head-sharing`, :numref:`sec_kv-cache-reduction`).

<!--en:d5ac1b26-->
## Konumlar

<!--en:1d6cd3d9-->
### Öğrenilen Bağıl Konumlar

<!--en:b7c78f35-->
RoPE öncesinde bağıl konum farkları; fark başına eğitilebilir anahtar gömmeleriyle :cite:`shaw2018self`, Music Transformer modelindeki kaydırmalı indislenmiş bağıl logitlerle :cite:`huang2018music` veya T5 modelindeki logaritmik uzaklık bölmeli skaler ek girdilerle :cite:`raffel2020exploring` modele ekleniyordu. ALiBi öğrenilen bölmeleri sabit doğrusal eğimlerle değiştirdi; RoPE ise parametresiz koordinat döndürmeleriyle yalnızca konum farkına bağlı tam puan bağımlılığını elde etti.

<!--en:fe39c899-->
### Eğitilmiş Modellerde RoPE

<!--en:ac7d606f-->
Açık ağırlıklı modeller daha uzun bağlamları desteklemek amacıyla RoPE taban frekansı $b$ değerini kademeli olarak artırmıştır: Llama 2 modelindeki $b = 10^4$ değerinden Llama 2 Long :cite:`Xiong.Liu.Molybog.ea.2024` ve Llama 3 :cite:`Grattafiori.Dubey.Jauhri.ea.2024` modellerinde $5 \times 10^5$ değerine, Gemma 3 :cite:`Gemma.Team.2025` modelinin genel katmanlarında ise $10^6$ değerine çıkılmıştır. $b$ değerini büyütmek daha fazla koordinat çiftini dalga boyu eğitim penceresini aşan yavaş rejime kaydırır (:numref:`subsec_pos-context-extension`). :citet:`Barbero.Vitvitskyi.Perivolaropoulos.ea.2025`, eğitilmiş modellerin yüksek frekanslı RoPE çiftlerini konumsal başlar (örneğin önceki belirteç başları) için, düşük frekanslı çiftleri ise neredeyse konumdan bağımsız anlamsal kanallar olarak kullandığını gösterir; bu bulgu, anlamsal kanalların aşırı uzaklıklarda kaymaması için en düşük frekansları tamamen sıfırlayan *p-RoPE* tasarımını motive eder. YaRN :cite:`Peng.Quesnelle.Fan.ea.2024` ötesindeki eğitim sonrası bağlam uzatma için *LongRoPE* :cite:`Ding.Zhang.Zhang.ea.2024`, bağlam pencerelerini 2M belirtece kadar genişletmek üzere boyut başına yeniden ölçekleme çarpanları üzerinde evrimsel arama kullanır.

<!--en:7bbb09f7-->
### Uzunluk Genellemesi ve Uzun Bağlam Kullanımı

<!--en:ad37b40d-->
:citet:`Chi.Fan.Rudnicky.ea.2023`, ALiBi yönteminin etkin alıcı alanını çözümleyerek :numref:`subsec_pos-experiment` içindeki düz şaşkınlık dışdeğerlemesinin uzun menzilli erişimden ziyade yerel pencerelemeyi yansıttığı yönündeki bulgumuzu doğrular. Konumsal kodlama içermeyen nedensel modellerde (NoPE, :cite:`Haviv.Ram.Press.ea.2022`) :citet:`Wang.Ji.Wu.ea.2024`, dikkat entropisinin dizi uzunluğuyla büyüdüğünü ve baş başına sıcaklık ölçeklemesiyle dengelenebildiğini gösterir; bu mekanizma Llama 4 :cite:`Meta.2025` modelinin NoPE genel katmanlarında çıkarım aşamasında kullanılır. Son olarak uzun belgeler üzerindeki düşük toplam şaşkınlık, tüm pencere boyunca etkin erişimi garanti etmez: :citet:`Liu.Lin.Hewitt.ea.2024`, ilgili olgular uzun bir bağlamın başı veya sonu yerine ortasında yer aldığında doğruluğun belirgin biçimde düştüğü *"ortada kaybolma"* olgusunu ortaya koyar[ (bkz. :numref:`sec_lm_long_context`)]{.content-visible when-profile="staging"}.

<!--en:a4651e26-->
## Maliyet

<!--en:b1ef82f1-->
### Erken Dönem Doğrusal Karmaşıklıklı Yaklaşıklıklar

<!--en:8871cfcf-->
FlashAttention öncesinde çok sayıda mimari $n \times n$ boyutlu dikkat matrisini yaklaşık olarak hesaplamıştır: *Performer* :cite:`Choromanski.Likhosherstov.Dohan.ea.2021` üstel çekirdeği yaklaşıklamak için pozitif dik rastgele öznitelikler kullanmış; *Linformer* :cite:`Wang.Li.Khabsa.ea.2020` düşük kerteli dizi izdüşümleri uygulamış; *Reformer* :cite:`Kitaev.Kaiser.Levskaya.2020` yerelliğe duyarlı kıyımlamadan yararlanmış; *Longformer* :cite:`beltagy2020longformer` ile *Sparse Transformer* :cite:`child2019generating` ise yerel pencereleri adım aralıklı veya genel belirteçlerle birleştirmiştir (:citet:`Tay.Dehghani.Bahri.ea.2020` tarafından kapsamlı biçimde derlenmiştir).

<!--en:d25e4a5d-->
### Yayımlanmış Modellerde Pencereler ve İçeriğe Uyarlamalı Seyreklik

<!--en:b8f5bee0-->
Mistral 7B :cite:`Jiang.Sablayrolles.Mensch.ea.2023` her katmanda kayan pencere uygularken (daha sonra :cite:`Mistral.AI.2023` içinde bırakılmıştır) sonraki mimariler yerel pencereleri periyodik genel katmanlarla nöbetleşe dizmiştir: Gemma 2 :cite:`Gemma.Team.2024` içinde 1:1, Gemma 3 içinde 5:1 ($w = 1{,}024$, :cite:`Gemma.Team.2025`), `gpt-oss` :cite:`OpenAI.2025` içinde $w = 128$ ile 1:1 ve Llama 4 :cite:`Meta.2025` içinde NoPE genel katmanlarıyla eşleştirilmiş parçalı yerel katmanlar kullanılmıştır.

<!--en:baf89503-->
Sabit konumsal pencerelerin ötesinde, uzun bağlamlı eğitim ve kod çözme için donanımla uyumlu *içerik tabanlı seyrek dikkat* yaklaşımları ortaya çıkmıştır[\ (:numref:`sec_lm_sparse_attention`)]{.content-visible when-profile="staging"}; bunlar arasında *Native Sparse Attention* (NSA, :cite:`Yuan.Gao.Dai.ea.2025`), *Mixture of Block Attention* (MoBA, :cite:`Lu.Jiang.Liu.ea.2025`) ve *DeepSeek Sparse Attention* :cite:`Liu.Mei.Lin.ea.2025` yer alır.

<!--en:97c18b6a-->
### FlashAttention-2, FlashAttention-3 ve FlexAttention

<!--en:ab2274d2-->
FlashAttention :cite:`Dao.Fu.Ermon.ea.2022` çalışmasının ardından *FlashAttention-2* :cite:`Dao.2024`, sorgu dizisi boyutu boyunca paralelleştirme yapar ve normalleştirmeyi anahtar döngüsünün sonuna erteler. Hopper GPU'larda *FlashAttention-3* :cite:`Shah.Bikshandi.Zhang.ea.2024`, eşzamansız Tensor Core matris çarpımlarını warp-özelleştirilmiş softmax üs alma işlemleriyle örtüştürür ve bağdaşımsız dik ön döndürmeler aracılığıyla FP8 biçimini destekler. *FlexAttention* :cite:`Dong.Feng.Guessous.ea.2025` keyfi puan değiştirme kapanışlarını ve blok maskelerini kaynaştırılmış Triton çekirdeklerine derlerken paralel KV önbelleği kod çözme çekirdekleri[\ (:numref:`sec_lm_decode_kernels`)]{.content-visible when-profile="staging"} anahtar eksenini bölüp kısmi $(m_B, s_B, \mathbf{o}_B)$ durumlarını çevrim içi softmax ile indirger.

<!--en:9352878e-->
### Kapılı Yinelemeler ve Melez Mimariler

<!--en:aa39988b-->
Modern doğrusal dikkat türevleri bellek kapasitesi sorununu :numref:`chap_modern_rnn` içinde işlenen iki geliştirmeyle ele alır: (1) veriye bağlı unutma geçitleri (*Gated Linear Attention*, :cite:`Yang.Wang.Shen.ea.2024`, :numref:`sec_matrix-state`) ve (2) hata düzeltici delta güncellemeleri (*DeltaNet*, :cite:`Schlag.Irie.Schmidhuber.2021,Yang.Wang.Zhang.ea.2024` ve *Gated DeltaNet*, :cite:`Yang.Kautz.Hatamizadeh.2024`, :numref:`sec_deltanet`). Üretim mimarileri tam ilişkisel geri çağırmayı korumak amacıyla bu yinelemeli katmanları periyodik tam softmax dikkat katmanlarıyla (tipik olarak 4 katmanda 1 ila 8 katmanda 1 oranında) birleştirir :cite:`Qwen.Team.2025,Kimi.Team.2025b,MiniMax.2025` (:numref:`sec_hybrids`).

<!--en:8aefd574-->
## Büyük Modellerde Devreler

<!--en:8e9f08c5-->
### Aktivasyon Yamalama, Üst Üste Binme ve Açıklanabilirlik

<!--en:cc29e811-->
Sıfır/ortalama kazımasının (:numref:`subsec_head-ablation`) ötesine geçmek üzere *aktivasyon yamalama*, nedensel yolları yalıtmak için temiz bir çalıştırmadan alınan aktivasyonları bozulmuş bir çalıştırmaya yerleştirir :cite:`Meng.Bau.Andonian.ea.2022,Wang.Variengien.Conmy.ea.2023`; bu işlem ACDC :cite:`Conmy.MavorParker.Lynch.ea.2023` veya birinci mertebeden *atıf yamalaması* :cite:`Nanda.2023,Kramar.Lieberum.Shah.ea.2024,Zhang.Nanda.2024,Heimersheim.Nanda.2024` ile otomatikleştirilir. Öznitelik sayısı artık akış boyutlarını aştığında (*üst üste binme*, :cite:`Elhage.Hume.Olsson.ea.2022`), *seyrek otokodlayıcılar* ve atıf çizgeleri çok anlamlı yönleri tek anlamlı özniteliklere ayrıştırır [(:numref:`sec_lm_interpretability`)]{.content-visible when-profile="staging"} :cite:`Bricken.Templeton.Batson.ea.2023,Cunningham.Ewart.Riggs.ea.2024,Ameisen.Lindsey.Pearce.ea.2025`. Bu müdahaleci araçlar, dikkat ağırlıklarının güvenilir açıklamalar oluşturup oluşturmadığı konusunda :citet:`Jain.Wallace.2019` ile :citet:`Wiegreffe.Pinter.2019` arasındaki klasik tartışmayı da çözüme kavuşturur.

<!--en:04fc81e2-->
### Bir Algoritma Olarak Bağlam İçinde Öğrenme

<!--en:6777c59d-->
Tümevarım başı kopyalamasının yanı sıra :cite:`Olsson.Elhage.Nanda.ea.2022`, bağlam içi regresyon aileleri üzerinde eğitilen Transformer modelleri ileri geçişlerinde doğrudan gradyan inişini, ridge regresyonunu ve en küçük kareler çözücülerini gerçekleştirebilir :cite:`Garg.Tsipras.Liang.ea.2022,Oswald.Niklasson.Randazzo.ea.2023,Akyurek.Schuurmans.Andreas.ea.2023`; bununla birlikte genel metin ön eğitiminin örtük gradyan inişini ne ölçüde ortaya çıkardığı tartışılmaya devam etmektedir :cite:`Shen.Mishra.Khashabi.2024`.

<!--en:60b0333c-->
## Önerilen Kaynaklar

<!--en:e8dd6d7a-->
* **Görsel giriş kaynakları:** 3Blue1Brown, [*Attention in Transformers, Step-by-Step*](https://www.3blue1brown.com/lessons/attention) (2024); Jay Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/) (2018); Peter Bloem, [*Transformers from Scratch*](https://peterbloem.nl/blog/transformers) (2019); Lilian Weng, [*The Transformer Family Version 2.0*](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/) (2023).

<!--en:429e8694-->
* **Temel ve devre odaklı monografiler:** Elhage vd., [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html) (2021); Olsson vd., [*In-Context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (2022); Weiss, Goldberg ve Yahav, [*Thinking Like Transformers*](https://arxiv.org/abs/2106.06981) (2021) ile Sasha Rush tarafından hazırlanan eşlikçi kaynak [*Transformer Puzzles*](https://github.com/srush/Transformer-Puzzles).

<!--en:8beae255-->
[Tartışmalar](https://d2l.discourse.group/t/36852)
