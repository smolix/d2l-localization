<!--en:7902ddfd-->
# İleri Okuma

<!--en:66927834-->
Bu bölümde kurulan mimariler ortak bir tasarımı paylaşır: ön normalleştirmeli bir artık akış (:numref:`sec_transformer-block`), nedensel veya çift yönlü çok başlı dikkat (:numref:`sec_gpt`, :numref:`sec_transformer`), başlar, belirteçler veya kanallar boyunca sıkıştırılmış bir anahtar-değer önbelleği (:numref:`sec_kv-cache`) ve yoğun biçimde (:numref:`sec_scaling-laws`) ya da seyrek uzman yönlendirmesiyle (:numref:`sec_moe`) ölçeklendirilen ileri beslemeli katmanlar. Bu bölüm, söz konusu temellerin üzerine inşa edilen önemli mimari çeşitlemeleri ve araştırma yönelimlerini tarar.

<!--en:caa58cfa-->
## Normalleştirme Konumu ve Artık Akış Çeşitlemeleri

<!--en:85ee2203-->
Ön normalleştirme (her alt katmandan önce `RMSNorm`), çıktıdan ilk katmana kadar sönümlenmemiş bir birim yol koruduğu için çoğu modern Transformer modelinde varsayılan tercihtir (:numref:`sec_transformer-block`). Bununla birlikte çok derin modellerde veya uzun FP16/BF16 eğitim çalıştırmalarında normalleştirilmemiş bir artık akış derinlik boyunca büyük aktivasyon normları biriktirebilirken, dikkat puanı büyüklükleri softmax doyuma ulaşana kadar yukarı kayabilir. Bu sorunu iki iyileştirme ailesi ele alır (:numref:`fig_norm-taxonomy`):

<!--en:70d88e79-->
![Bir $f$ alt katmanı çevresine normalleştirme yerleştirmenin dört yolu: son-LN doğrudan artık akışın kendisini normalleştirir; ön-LN yalnızca alt katman girdisini normalleştirir; alt katman sonrası normalleştirme (OLMo 2) akışa geri eklemeden önce yalnızca alt katman çıktısını normalleştirir; Peri-LN (Sandwich-LN, Gemma 3) ise hem alt katman girdisini hem de alt katman çıktısını normalleştirir.](../img/mdl-transformers-norm-taxonomy.svg)

<!--en:ee13b226-->
- **Alt katman çıktısı normalleştirmesi (Sandwich-LN / Peri-LN) ve son normalleştirme çeşitlemeleri.** Her alt katmanın hem girdisini hem de çıktısını normalleştirmek ($x + \operatorname{Norm}(f(\operatorname{Norm}(x)))$), birim atlama bağlantısını bozmadan her artık güncellemenin büyüklüğünü sınırlar; bu örüntü CogView :cite:`Ding.Yang.Hong.ea.2021` ve Gemma 2/3 :cite:`Gemma.Team.2024,Gemma.Team.2025` modellerinde kullanılır. OLMo 2 :cite:`OLMo.2025` bunun yerine RMSNorm işlemini her alt katmanın çıktısına taşır ($x + \operatorname{Norm}(f(x))$) ve bunu QK-Norm ile birleştirerek toplama sonrası normalleştirmeyle birim yolu perdelemeden artık akış büyümesini sınırlar.

<!--en:98fd5eb8-->
- **Sorgu-anahtar normalleştirmesi (QK-Norm).** $QK^\top / \sqrt{d_h}$ hesabından önce baş başına sorgulara ve anahtarlara RMSNorm uygulamak (:numref:`subsec_qk-norm`), artık akış büyümesinden bağımsız olarak Cauchy-Schwarz eşitsizliği uyarınca softmax öncesi logitleri sınırlar :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`. Bu yaklaşım ViT-22B, Gemma 3, Qwen3 ve OLMo 2 modellerinde standarttır.

<!--en:e0c720ff-->
- **Derinlik ölçekli son normalleştirme ve yumuşak tavanlı logitler.** DeepNorm :cite:`Wang.Ma.Dong.ea.2024`, Post-LN bloğunu korur ancak atlama yolunu derinliğe bağlı açık bir sabitle ağırlıklandırır ($\alpha = (2L)^{1/4}$ ile $\operatorname{Norm}(\alpha x + f(x))$) ve kol ağırlıklarının ilklemesini $\beta = (8L)^{-1/4}$ çarpanıyla küçültür. Her iki adım da güncellemeleri akışa kıyasla küçük tutarak Post-LN Transformer modellerini 1000 katmana kadar kararlı kılar. Alternatif olarak Gemma 2, dikkat logitlerini ve son logitleri pürüzsüz tanh yumuşak tavanlamayla ($c \tanh(z / c)$) sınırlar; ancak daha yeni modellerde QK-Norm dikkat logiti yumuşak tavanlamasının yerini büyük ölçüde almıştır.

<!--en:9ff7da3e-->
## İleri Beslemeli Ağlar ve Aktivasyon Fonksiyonları

<!--en:d954cc7d-->
Özgün Transformer, $d_{\textrm{ff}} = 4d$ ara genişliğine sahip iki matrisli bir ReLU ileri beslemeli ağ kullanıyordu :cite:`Vaswani.Shazeer.Parmar.ea.2017`. GPT-2 ve BERT, ReLU yerine GELU kullandı :cite:`Hendrycks.Gimpel.2016`. :citet:`Shazeer.2020` çalışmasını takiben günümüzdeki dil modellerinin neredeyse tamamı kapılı doğrusal birimler :cite:`Dauphin.Fan.Auli.ea.2017`, yani **SwiGLU** (SiLU kapısı) veya **GeGLU** (GELU kapısı) kullanır; üç izdüşüm matrisinin ($W_{\textrm{gate}}, W_{\textrm{up}}, W_{\textrm{down}}$) kapısız bir $4d$ FFN katmanının $8d^2$ parametre ve FLOP bütçesiyle eşleşmesi için $d_{\textrm{ff}} \approx \frac{8}{3}d$ ara genişliği donanım dostu bir 128 veya 256 katına yuvarlanır (:numref:`sec_transformer-block`). Çok büyük genişliklerde **paralel Transformer blokları** (PaLM :cite:`chowdhery2022palm`, ViT-22B :cite:`Dehghani.Djolonga.Mustafa.ea.2023`), dikkat ile FFN hesabını aynı normalleştirilmiş girdiden paralel olarak yürütür ($x + \operatorname{Attn}(\operatorname{Norm}(x)) + \operatorname{FFN}(\operatorname{Norm}(x))$); böylece dikkat ve FFN girdi izdüşümlerinin tek bir büyük matris çarpımında birleştirilmesine olanak tanır.

<!--en:0ca03e62-->
## Uzun Bağlamlı Çıkarım ve Önbellek Sıkıştırma

<!--en:f2465935-->
Kod çözme aşaması bellek bant genişliğiyle sınırlı olduğundan (:numref:`subsec_kv-cache-prefill-decode`), anahtar-değer önbelleği trafiğini azaltmak verimli model sunumunun merkezinde yer alır:

<!--en:bfef77ed-->
- **Gruplu sorgu dikkati ve çok başlı gizil dikkat.** Çoklu sorgu dikkati (MQA) :cite:`Shazeer.2019` ve gruplu sorgu dikkati (GQA) :cite:`Ainslie.Lee-Thorp.Jong.ea.2023`, anahtar ve değer başlarını sorgu başı grupları arasında paylaştırır (:numref:`sec_kv-cache-reduction`). DeepSeek-V2 :cite:`DeepSeek-AI.2024` ile tanıtılan ve DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` içinde korunan **çok başlı gizil dikkat (MLA)**, anahtarları ve değerleri bellekte önbelleğe alınan düşük boyutlu tek bir $c_t^{\textrm{KV}} \in \mathbb{R}^{d_c}$ ($d_c \ll H d_h$) gizil vektörüne ortaklaşa izdüşürerek düşük kerteli KV sıkıştırmasını (:numref:`subsec_kv-cache-low-rank`) genelleştirir; kod çözme sırasında döner konumsal kodlamaların ağırlık soğurmayla uyumlu kalması için de bunu ayrıştırılmış düşük boyutlu bir RoPE anahtar vektörüyle eşleştirir.

<!--en:0dafd3cd-->
- **Kayan pencereler, dikkat yutakları ve melez yığınlar.** Yakın geçmişteki belirteçlerden oluşan kayan bir pencerenin yanında başlangıçtaki istem belirteçlerini tutmak (**StreamingLLM** :cite:`Xiao.Tian.Chen.ea.2024`, :numref:`subsec_kv-cache-sinks`), softmax paydasının fazla olasılık kütlesini baştaki "yutak" belirteçleri üzerinde soğurması sayesinde akışlı çıkarım sırasında üretim kalitesini korur. Yakın dönemdeki pek çok mimari, yerel kayan pencereli dikkat katmanlarını tam küresel nedensel dikkat katmanlarıyla (Gemma 3 içinde küresel katman başına beş yerel katman, gpt-oss içinde almaşık katmanlar) veya doğrusal zamanlı durum uzayı / yinelemeli katmanlarla (:numref:`chap_modern_rnn`) art arda yerleştirir.

<!--en:776959da-->
- **Spekülatif kod çözme.** $m$ aday belirteci paralel olarak doğrulamak tek bir belirtecin kodunu çözmekle neredeyse aynı bellek bant genişliği maliyetine sahip olduğundan (:numref:`subsec_kv-cache-prefill-decode`), **spekülatif kod çözme** :cite:`Leviathan.Kalman.Matias.2023,Chen.Borgeaud.Irving.ea.2023` $m$ belirteç önermek için hızlı bir taslak model (veya hedef modele eklenmiş çoklu belirteç tahmin başları) kullanır ve tam hedef dağılımını koruyan bir ret örneklemesi kuralıyla bunları hedef modelin tek bir ileri geçişinde doğrular.

<!--en:777177e0-->
## Kodlayıcılar, Çapraz Dikkat ve Görü Omurgaları

<!--en:cdf6bdea-->
- **Çift yönlü kodlayıcılar ve erişim.** Açık uçlu üretime nedensel kod çözücüler hakim olsa da yoğun metin gömmeleri, yeniden sıralama ve belirteç düzeyinde sınıflandırma için çift yönlü kodlayıcılar (:numref:`sec_transformer`) temel işgücü olmayı sürdürür. RoBERTa :cite:`Liu.Ott.Goyal.ea.2019` ve DeBERTa :cite:`He.Liu.Gao.ea.2021`, BERT'in maskeli dil modelleme ön eğitim tarifini iyileştirirken; ModernBERT :cite:`Warner.Chaffin.Clavie.ea.2024` modern ön normalleştirme, RoPE, SwiGLU ve dolgusuz FlashAttention yığınını çift yönlü kodlayıcılara taşır.

<!--en:b9998588-->
- **Görü Transformer'ları ve hiyerarşik melezler.** Orta ölçekli verilerde ViT modellerini verimli biçimde eğitmek; güçlü veri artırma ve düzenlileştirmeye (DeiT :cite:`touvron2021training`), özgözetimli maskeli yama tahminine (MAE :cite:`he2022masked`) veya özdamıtmaya (DINOv2 :cite:`Oquab.Darcet.Moutakanni.ea.2024`) ve iki boyutlu döner konum gömmelerine dayanır. Çok ölçekli öznitelik haritaları gerektiren yoğun tahmin görevleri (nesne algılama, bölütleme) için Swin Transformer modelleri :cite:`liu2021swin` özdikkati hiyerarşik bir piramit boyunca kaydırılmış yerel iki boyutlu pencerelerle sınırlandırırken, ConvNeXt :cite:`liu2022convnet` Transformer bloğu tasarım tercihlerini saf derinlik ayrılabilir evrişimli ağlara geri aktarır.

<!--en:66531f99-->
## Ölçekleme Yasaları ve Uzmanlar Karışımı Tasarımı

<!--en:cfbf9027-->
- **Hesaplama açısından en iyi ve çıkarım duyarlı ölçekleme.** :citet:`kaplan2020scaling`, dil modeli çapraz entropi kaybının model boyutu $N$, veri kümesi boyutu $D$ ve hesaplama bütçesi $C$ ile kuvvet yasası uyarınca ölçeklendiğini ilk kez ortaya koydu. :citet:`hoffmann2022training` (Chinchilla), sabit ön eğitim hesaplama bütçesinde $N$ ve $D$ eşit oranda ölçeklendiğinde ($D \approx 20 N$) eğitim kaybının minimize edildiğini IsoFLOP eğrileriyle gösterdi. Modern açık ağırlıklı modeller (15T belirteç üzerinde eğitilen Llama 3 8B veya Qwen3 gibi), eğitim hesaplamasını toplam yaşam boyu çıkarım maliyetine karşı amorti etmek amacıyla daha küçük modelleri Chinchilla oranının (:numref:`sec_scaling-laws`) çok ötesinde bilinçli olarak fazla eğitir :cite:`Sardana.Portes.Doubov.ea.2024`.

<!--en:bca33215-->
- **Seyrek uzmanlar karışımı.** Top-$K$ gürültülü kapılama :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`, GShard :cite:`Lepikhin.Lee.Xu.ea.2021` ve Switch Transformer :cite:`fedus2022switch` çalışmalarının üzerine inşa edilen modern MoE modelleri esas olarak taneciklilik bakımından ayrışır (:numref:`sec_moe`): Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` her belirteci tam genişlikli 8 uzmandan 2 tanesine yönlendirirken, Qwen3 :cite:`Yang.Li.Yang.ea.2025` ve DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` yüzden fazla dar uzman arasından 8 tanesini seçer. DeepSeek-V3 ayrıca her zaman etkin bir paylaşılan uzman ekler :cite:`Dai.Deng.Zhao.ea.2024` ve yükünü geriye yalnızca çok küçük bir yardımcı ceza bırakarak esasen uzman bazlı dinamik yönlendirici ek girdileriyle dengeler :cite:`Wang.Gao.Zeng.ea.2024`. Yoğun kontrol noktaları da her uzmanı eğitilmiş yoğun FFN ağırlıklarından ilkleyip ön eğitimi sürdüren **seyrek yukarı dönüştürme** (sparse upcycling) :cite:`Komatsuzaki.Puigcerver.Lee-Thorp.ea.2023` yoluyla MoE modellerine dönüştürülebilir.

<!--en:1a8fd496-->
[Tartışmalar](https://d2l.discourse.group/t/36853)
