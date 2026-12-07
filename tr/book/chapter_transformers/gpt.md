<!--en:e6e75e3c-->
# Yalnızca Kod Çözücülü Dil Modelleri (GPT)

<!--en:944e72b3-->
Tek bir `TransformerBlock` (:numref:`sec_transformer-block`), $d$ boyutlu belirteç temsillerinden oluşan bir diziyi aynı $(B, T, d)$ şekilli bir diziye eşler. Üst üste dizilmiş nedensel Transformer bloklarını otoregresif bir **Üretici Ön Eğitimli Transformer (GPT)** modeline :cite:`Radford.Narasimhan.Salimans.ea.2018,Radford.Wu.Child.ea.2019,brown2020language` dönüştürmek için $L$ bloğu iki sınır katmanı arasına sarıyoruz (:numref:`fig_gpt-stack`):

<!--en:262e4135-->
1. **Girdi gömmesi:** Bir $\mathbf{E} \in \mathbb{R}^{V \times d}$ belirteç gömme tablosu, ayrık $x_1, \dots, x_T \in \{0, \dots, V-1\}$ belirteç kimliklerini $\mathbb{R}^d$ içindeki vektörlere eşler (dikkat içinde döner konum gömmeleri kullanılmadığında isteğe bağlı olarak öğrenilmiş $\mathbf{P} \in \mathbb{R}^{T_{\max} \times d}$ mutlak konum gömmelerini ekler).

<!--en:d5a9b5f5-->
2. **Son normalleştirme ve dil modelleme başı:** $L$ adet nedensel `TransformerBlock` katmanının ardından bir son normalleştirme katmanı $\mathbf{H}^{(L)}$ artık akışını kararlı kılar ve doğrusal bir baş, çıktı izdüşüm ağırlıklarını $\mathbf{E}$ girdi gömme tablosuna **bağlayarak** :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017` her $t$ konumunu $\mathbf{Z} = \textrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$ sonraki belirteç logitlerine izdüşürür.

<!--en:81ff1f71-->
## Bloklardan Dil Modeline

<!--en:fd61d568-->
![Aşağıdan yukarıya bir GPT. Bir $\mathbf{E}$ tablosu belirteç kimliklerini artık akışa gömer; $L$ adet nedensel `TransformerBlock` katmanı akıştan okur ve akışa yazar; bir son normalleştirme ve devrik $\mathbf{E}^\top$ tablosu her konumun vektörünü sözcük dağarcığı üzerindeki logitlere dönüştürür. Burada gösterilen modern yapılandırma her dikkat katmanının içinde sorguları ve anahtarları RoPE ile döndürür; GPT-2 ise bunun yerine en altta bir kez öğrenilmiş konum vektörleri ekler.](../img/mdl-transformers-gpt-stack.svg)

<!--en:b237ddab-->
Her bloğun içinde `CausalAttention` sorgu, anahtar ve değer izdüşümlerini birleştirir, **gruplu sorgu dikkatini** (`num_kv_heads` $\le$ `num_heads`, :numref:`sec_multihead-attention`) destekler, isteğe bağlı olarak sorguları ve anahtarları **RoPE** (`rope=True`, :numref:`sec_positional-information`) ile döndürür ve $t$ konumunun yalnızca $s \le t$ konumlarına dikkat yöneltmesi için nedensel maskeyi uygular:

<!--en:e7d6e73a-->
`GPT` sınıfımız `num_blks` adet yapılandırılabilir `TransformerBlock` modülünü üst üste dizer (varsayılan olarak `norm='rms'`, `act='swiglu'`, `pos='rope'`, `pre_norm=True` kullanırken GPT-2'nin `norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True` ayarlarını da destekler) ve çıktı izdüşümünü `token_emb` belirteç gömme tablosuna bağlar:

<!--en:84d78175-->
GPT-2 :cite:`Radford.Wu.Child.ea.2019` ve :numref:`subsec_signal-propagation` izlenerek `init_weights`, doğrusal katman ve gömme ağırlıklarını $\mathcal{N}(0, 0.02^2)$ dağılımından çekerken her bloğun iki artık çıktı izdüşümünü (`attention.W_o` ve `ffn.W_2`) $1 / \sqrt{2L}$ çarpanıyla ölçeklendirir:

<!--en:fb50dd93-->
## WikiText-103 Üzerinde Bayt Düzeyinde GPT Eğitimi

<!--en:9cc86c11-->
Sıfırdan yaptığımız deneyleri kendi içinde bütünlüklü ve belirteçleyici yapaylıklarından arınmış tutmak için $T = 128$ bayt uzunluklu $B = 64$ pencereden oluşan mini yığınlar kullanarak (adım başına $8{,}192$ belirteç) doğrudan **WikiText-103** :cite:`Merity.Xiong.Bradbury.ea.2016` ham UTF-8 baytları ($V = 256$) üzerinde eğitim yapıyoruz:

<!--en:814b7e8f-->
Ayrıca eğitime hazır, yeni ilklenmiş bir `GPT` kuran kullanışlı bir `gpt(...)` kurucu fonksiyonu tanımlıyoruz:

<!--en:866ed5c7-->
`gpt`, modeli GPU'ya taşır, `torch.compile` ile derler ve fp32 matris çarpımlarının tf32 tensör çekirdeklerini kullanmasına izin verir.

<!--en:5817e1c3-->
`gpt`, her model için `d2l.get_key()` üzerinden yeni rastgele ağırlıklar çeker.

<!--en:733fa8be-->
### Otoregresif Amaç

<!--en:95a106fa-->
Bir $\mathbf{x} = (x_1, \dots, x_T)$ girdi penceresi ve kaydırılmış $\mathbf{y} = (x_2, \dots, x_{T+1})$ hedef penceresi verildiğinde nedensel maske, çıktı logitlerinin $t$ satırının ($\mathbf{z}_t \in \mathbb{R}^V$) yalnızca $(x_1, \dots, x_t)$ dizisine bağlı olmasını sağlar. Eğitim, tüm $T$ konum genelinde ortalama çapraz entropi kaybını paralel olarak minimize eder:

<!--en:c6c365dc-->
İlkleme anında, henüz hiçbir öğrenme gerçekleşmeden önce model her bayta yaklaşık olarak tekdüze $1/V$ olasılığı atar; bu nedenle başlangıç çapraz entropi kaybı $\ln V = \ln 256 \approx 5.55$ nat/bayt değerine yakındır. İlk olarak $5 \times 5$ boyutlu bir alt üçgensel nedensel maskenin yanında kaydırılmış bir `(X[0], Y[0])` girdi-hedef pencere çiftini inceliyoruz:

<!--en:9498ccb7-->
Yeni ilklenmiş 6 bloklu `GPT` modelimizi ($\approx 4.79\textrm{M}$ parametre) bir doğrulama mini yığını üzerinde değerlendirmek, eğitilmemiş çapraz entropisinin $\ln 256 \approx 5.55$ nat/bayt değerine yakın olduğunu doğrular:

<!--en:ce741cf0-->
### Eğitim Tarifi (`LMOptimizer`)

<!--en:e2373fd9-->
Modern LLM ön eğitimi; **AdamW** (:numref:`sec_adam`, varsayılan olarak standart $\beta_1 = 0.9, \beta_2 = 0.999$ momentum parametreleriyle veya büyük yığınlı çalıştırmalarda $\beta_2 = 0.95$ ile), **seçici ağırlık sönümü** ($\lambda = 0.1$ ağırlık sönümünü yalnızca iki boyutlu doğrusal izdüşüm matrislerine uygulayıp gömmeleri, ek girdileri ve tek boyutlu normalleştirme ölçeklerini muaf tutarak), **doğrusal ısınmayı izleyen kosinüs öğrenme oranı azaltımı** (:numref:`sec_scheduler`) ve **küresel gradyan normu kırpma** ($\|\nabla \mathcal{L}\|_2 \le 1.0$) bileşenlerini eşleştirir:

<!--en:eaaa29d2-->
6 bloklu bayt düzeyindeki `GPT` modelimizi ($d = 256, H = 8, L = 6$, $\approx 4.8\textrm{M}$ parametre) 1000 adım ($\approx 8.2\textrm{M}$ bayt) boyunca eğitmek, doğrulama çapraz entropisini İngilizce Vikipedi metninin hem ampirik tekli (unigram) entropisinin ($3.17$ nat/bayt) hem de ampirik ikili (bigram) entropisinin ($2.45$ nat/bayt) oldukça altına indirir:

<!--en:43e6d2c9-->
Karşılaştırma ölçütü olarak, 6 bloklu Transformer modelinin yerel karakter istatistiklerinin ne kadar ötesine geçtiğini doğrulamak üzere doğrudan eğitim derleminin ilk $10\textrm{M}$ baytından ampirik tekli ve ikili bayt entropilerini hesaplıyoruz:

<!--en:37066329-->
## Kontrollü Karşılaştırmalar

<!--en:4f14bb99-->
### Çalıştırmalar Arası Yayılım ve FFN Aktivasyonu (`SwiGLU` ve `GELU`)

<!--en:f68c6a84-->
Gerçek mimari iyileştirmeleri rastgele tohum gürültüsünden ayırmak için varsayılan `SwiGLU` modelimizin üç bağımsız tohumunu ve parametre sayısı eşleştirilmiş bir `GELU` modelinin (`act='gelu'`) üç tohumunu eğitiyoruz:

<!--en:34a102dc-->
Rastgele tohumlar arasındaki çalıştırmadan çalıştırmaya değişim yalnızca $\sim 0.01$ nat/bayt düzeyindeyken, `SwiGLU` aynı parametre ve FLOP bütçesinde `GELU` modelini tutarlı biçimde $\sim 0.06$ nat/bayt farkla geçer.

<!--en:1f5e6636-->
`train_lm` ile :numref:`sec_transformer-block` içindeki diğer tasarım tercihini, yani normalleştirmenin konumunu da sınayabiliriz. İlkleme anında :numref:`subsec_signal-propagation`, `init_weights` fonksiyonunun kullandığı $0.02$ ağırlık ölçeğinde son normalleştirmede hiçbir sorun bulmamıştı: belirteçler birbirinden ayrı kalır ve sorgu gradyanları korunur. Son normalleştirmenin aynı derecede iyi *eğitilip eğitilmediği* ise ayrı bir sorudur. Aynı modeli son normalleştirmeli bloklarla (`pre_norm=False`) üç kez eğitiyoruz: 500 ısınma adımıyla, ana çalıştırmanın 100 adımıyla ve ısınmasız olarak. Tepe öğrenme oranı her üçünde de ana çalıştırmanınkiyle aynıdır:

<!--en:538ce59d-->
Yanıt ısınmaya bağlıdır. Ön normalleştirmeli modeli bayt başına yaklaşık $1.34$ nat düzeyine kadar eğiten 100 ısınma adımıyla son normalleştirmeli model $3.17$ değerinde kalır; ısınmasız çalıştırma da aynı yerde biter. Bu sayıyı daha önce görmüştük: yukarıda hesaplanan tekli entropidir; yani bu iki model yalnızca her baytın ne sıklıkla geçtiğini öğrenmiş, kendisinden önce gelen baytlar hakkında hiçbir şey öğrenememiştir. Başlangıçtaki güncellemeler fazla büyüktür. Öğrenme oranı birkaç adım içinde tepe değerine çıktığında dikkat ve FFN alt katmanlarının çıktıları, eklendikleri normalleştirilmiş artık akıştan çok daha büyük hale gelir. Normalleştirmelerin ardından her belirteç neredeyse aynı son vektöre sahip olur ve her konumda aynı vektör bulunduğunda yalnızca bayt sıklıkları tahmin edilebilir. Belirteçleri yeniden birbirinden ayırabilecek gradyanlar da belirteç yayılımıyla birlikte küçüldüğünden (:numref:`subsec_signal-propagation`) eğitim bir daha toparlanamaz.

<!--en:eae6523d-->
500 ısınma adımında alt katman çıktıları akıştan küçük kalır ve son normalleştirmeli model ön normalleştirmeli modelin biraz gerisinde, bayt başına yaklaşık $1.38$ nat düzeyine kadar eğitilir. Dolayısıyla ön normalleştirme için yeterli olan ısınma son normalleştirme için yeterli değildir. Sınırın tam olarak nerede yattığını söyleyemeyiz: keskin bir sınır yoktur ve ara ısınma uzunluklarında bazı çalıştırmalar eğitilirken bazıları çöker. Bu davranış, :citet:`xiong2020layer` çalışmasının özgün Transformer için bildirdiği davranıştır: son normalleştirme uzun bir ısınmaya ihtiyaç duyarken, ön normalleştirme ısınma olmadan da eğitilir ve daha hızlı yakınsar.

<!--en:64302a93-->
### Eşleştirilmiş Yinelemeli Temel Modelle Karşılaştırma

<!--en:b3e05a88-->
**Aynı parametre sayısı** ($d_{\textrm{rnn}} = 1920$, $\approx 4.7\textrm{M}$ parametre) ve eğitim adımı verildiğinde 6 bloklu `GPT` modelimiz yinelemeli dil modeliyle (`d2l.RNNLM`, :numref:`sec_rnn-scratch`) karşılaştırıldığında nasıl bir başarım gösterir? RNN öğrenme oranını $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ kümesi üzerinde tarıyor ve doğrulama kaybını $t \in \{0, \dots, 127\}$ pencere konumunun bir fonksiyonu olarak karşılaştırıyoruz (`loss_by_position`):

<!--en:ce65c29b-->
Şimdi her $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ aday tepe öğrenme oranında iki `RNNLM` tohumu eğitiyor ve en iyi yinelemeli çalıştırmayı $t \in \{0, 1, 4, 16, 64, 127\}$ pencere konumları boyunca `GPT` ile karşılaştırıyoruz:

<!--en:ff339a19-->
Yalnızca tek baytlık bağlamın mevcut olduğu $t = 0$ konumunda `GPT` ve `RNNLM` neredeyse aynı kayıpla başlar. Daha fazla ön ek bağlamı kullanılabilir hale geldikçe ($t \to 127$), özdikkat geçmişi $t$ ardışık yinelemeli adımdan sıkıştırmak yerine önceki herhangi bir baytı $O(1)$ sıçramada okuduğu için Transformer'ın doğrulama kaybı RNN'ninkinden çok daha dik düşer.

<!--en:dd17b6a9-->
## Modelden Örnekleme

<!--en:0adf0f45-->
Otoregresif üretim (`GPT.generate`) her seferinde bir belirteç ekler: her adımda mevcut ön eki modelden geçirir, son konumun $\mathbf{z}_t$ logitlerini bir $\tau > 0$ **sıcaklık** değerine böler, isteğe bağlı olarak en yüksek **top-$k$** logit dışındaki tüm logitleri $-\infty$ değerine maskeler :cite:`Fan.Lewis.Dauphin.2018` ve bir sonraki belirteci $\textrm{softmax}(\mathbf{z}_t / \tau)$ dağılımından örnekler ($\tau \to 0$ limiti olan açgözlü kod çözme, `top_k=1` durumudur):

<!--en:1411ac05-->
`'The history of the '` dizisinin 120 baytlık devamlarını üç `(temperature, top_k)` ayarı altında örneklemek, daha düşük sıcaklığın ve top-$k$ filtrelemenin yerel tutarlılık uğruna çeşitlilikten nasıl ödün verdiğini gösterir:

<!--en:55654c67-->
## Ön Eğitimli GPT-2 (`124M`) Modelinin Yüklenmesi

<!--en:f0f02b4c-->
`GPT` sınıfımız `norm='layer'`, `act='gelu'`, `pos='learned'` ve `bias=True` seçeneklerini desteklediğinden, OpenAI'ın 124M parametreli **GPT-2 Small** mimarisini ($V = 50{,}257, d = 768, H = 12, L = 12, T_{\max} = 1024$) örnekleyebilir ve resmî `model.safetensors` ağırlıklarını ve bayt düzeyinde BPE belirteçleyicisini (`gpt2_tokenizer`) doğrudan yükleyebilir:

<!--en:7b9fd19b-->
:OpenAI'ın GPT-2 `safetensors` kontrol noktası anahtarları ile `GPT` modülü özniteliklerimiz arasındaki eşleme (`Conv1D` ağırlıkları `(in, out)` şeklindedir).

<!--en:c5fb60ea-->
| Kontrol noktası tensörü | `GPT` özniteliği | Not |

<!--en:1ca501b3-->
| `wte.weight` | `token_emb` | Çıktı başıyla paylaşılır (`V x d`) |

<!--en:eb6ceffb-->
| `wpe.weight` | `pos_emb` | 1024 öğrenilmiş konum vektörü |

<!--en:313df5ab-->
| `h.i.ln_1`, `h.i.ln_2` | `blks[i].norm1`, `blks[i].norm2` | Dikkat öncesi ve FFN öncesi LayerNorm katmanları |

<!--en:e3970ec6-->
| `h.i.attn.c_attn` | `blks[i].attention.W_qkv` | Birleşik QKV (`Conv1D`) |

<!--en:69291e63-->
| `h.i.attn.c_proj` | `blks[i].attention.W_o` | Çıktı izdüşümü (`Conv1D`) |

<!--en:003065c0-->
| `h.i.mlp.c_fc`, `h.i.mlp.c_proj` | `blks[i].ffn.W_1`, `blks[i].ffn.W_2` | İki katmanlı GELU MLP (`Conv1D`) |

<!--en:98bf1e30-->
| `ln_f` | `norm` | Çıktı başından önceki son LayerNorm |

<!--en:4824c297-->
`nn.Linear` ağırlıkları `(out, in)` olarak saklar; bu nedenle `load_gpt2` her `Conv1D` ağırlığının devriğini alır.

<!--en:8859f6c7-->
Bir `nnx.Linear` çekirdeği `Conv1D` yerleşimi olan `(in, out)` şeklindedir; bu nedenle `load_gpt2` ağırlıkları değiştirmeden kopyalar.

<!--en:b438f4fa-->
Yüklenen kontrol noktasını, *The Time Machine* metninin açılış paragrafındaki çapraz entropisini hesaplayarak ($\approx 3.9$ nat/belirteç veya şaşkınlık $\approx 49$) ve metin devamları üreterek doğruluyoruz:

<!--en:1c822607-->
Ön eğitimli ağırlıklar doğrulandıktan sonra, gerekirci bir devam elde etmek üzere açgözlü kod çözme (`top_k=1`) kullanarak `gpt2.generate` yöntemine istem verebiliriz:

<!--en:b394b9f9-->
40 alt sözcük belirteci boyunca olasılıksal top-$k$ örneklemeye (`temperature=0.8, top_k=50`) geçmek akıcı ve çeşitli bir tamamlama üretir:

<!--en:02e337a2-->
## Modern Tarif

<!--en:2b297386-->
2019 tarihli `load_gpt2()` yapılandırmasını varsayılan `GPT` modelimizle karşılaştırmak, modern açık ağırlıklı yalnızca kod çözücülü dil modellerini tanımlayan dört temel yükseltmeyi öne çıkarır (:numref:`tab_modern-recipe`):

<!--en:1a5e47de-->
1. **Normalleştirme:** `LayerNorm` yerine ek girdisiz ön normalleştirmeli `RMSNorm` (:numref:`subsec_rmsnorm`); çoğunlukla baş başına **QK-Norm** (:numref:`subsec_qk-norm`) veya alt katman çıktısı normalleştirmesiyle (OLMo 2, Gemma 3) eşleştirilir.

<!--en:db5a8885-->
2. **Konumlar:** Sabit bir öğrenilmiş `wpe` konum tablosu yerine her dikkat katmanının içinde **Döner Konum Gömmeleri (RoPE)** (:numref:`sec_positional-information`).

<!--en:14c0d153-->
3. **İleri beslemeli ağ:** İki katmanlı `GELU` MLP yerine ek girdisiz kapılı **`SwiGLU`** (veya `GeGLU`).

<!--en:13a78e81-->
4. **Çıkarım önbelleği ve kapasite ölçekleme:** KV önbelleğini küçültmek için **gruplu sorgu dikkati (GQA)**, **kayan pencereli dikkat** veya **düşük kerteli gizil sıkıştırma (MLA)** (:numref:`sec_kv-cache`) ve belirteç başına FLOP sayısını artırmadan toplam parametre sayısını ölçeklemek için **Uzmanlar Karışımı (MoE)** katmanları (:numref:`sec_moe`).

<!--en:6e007488-->
:Teknik raporlarında bildirildiği şekliyle 2023–2025 yılları arasındaki yedi açık ağırlıklı model ailesinin mimarileri. Dikkat ve önbellek: :numref:`sec_kv-cache-reduction`. Normalleştirme: :numref:`sec_transformer-block`. Konumlar: :numref:`sec_positional-information`. Uzmanlar karışımı: :numref:`sec_moe`.

<!--en:ccbb7ecb-->
| Model | Dikkat ve önbellek | Normalleştirme | Konumlar | FFN | Yoğun veya MoE |

<!--en:bd862735-->
| Mistral 7B (2023) :cite:`Jiang.Sablayrolles.Mensch.ea.2023` | GQA $32{:}8$; kayan pencere 4096 | RMSNorm, ön | RoPE, taban $10^4$ | SwiGLU | Yoğun |

<!--en:da1f1d7c-->
| Llama 3 (2024) | GQA $32{:}8$ (8B), $64{:}8$ (70B), $128{:}8$ (405B) | RMSNorm, ön | RoPE, taban $5 \times 10^5$ | SwiGLU | Yoğun |

<!--en:dcc4d5fa-->
| Qwen3 (2025) :cite:`Yang.Li.Yang.ea.2025` | GQA: $64{:}8$ yoğun (32B), $64{:}4$ MoE (235B-A22B) | RMSNorm, ön; QK-norm | RoPE, taban $10^6$; YaRN | SwiGLU | Yoğun ve MoE: 128 uzman, 8 etkin |

<!--en:b5734b4e-->
| OLMo 2/3 (2024/25) :cite:`OLMo.2025,OLMo3.2025` | MHA (7B), GQA (32B); OLMo 3: 4 katmanın 3'ünde 4096 pencere | Alt katman çıktılarında RMSNorm; QK-norm | RoPE | SwiGLU | Yoğun |

<!--en:b51c73e1-->
| DeepSeek-V3 (2024) :cite:`Liu.Feng.Xue.ea.2024` | MLA: 512 boyutlu gizil vektöre sıkıştırılmış KV | RMSNorm, ön | Ayrık RoPE (64 boyutlu paylaşılan anahtar) | SwiGLU | MoE: 256 uzman + 1 paylaşılan, 8 etkin |

<!--en:d498fb36-->
| Gemma 3 (2025) :cite:`Gemma.Team.2025` | GQA; yerel:küresel $5{:}1$, pencere 1024 | RMSNorm, ön ve son; QK-norm | RoPE, taban $10^6$ küresel, $10^4$ yerel | GeGLU | Yoğun |

<!--en:d9ddcc60-->
| gpt-oss (2025) :cite:`OpenAI.2025` | GQA $64{:}8$; dönüşümlü katmanlarda 128 pencere; öğrenilmiş yutaklar | RMSNorm, ön | RoPE; YaRN | SwiGLU, kırpılmış | MoE: 128 veya 32 uzman, 4 etkin |

<!--en:30ac03ff-->
## Özet

<!--en:db030636-->
**Yalnızca kod çözücülü bir GPT**, bir $\mathbf{E} \in \mathbb{R}^{V \times d}$ belirteç gömme tablosu ile son normalleştirme ve ağırlık bağlı $\mathbf{E}^\top$ çıktı izdüşümü arasına $L$ adet nedensel `TransformerBlock` katmanı yerleştirerek tüm $T$ dizi konumundaki sonraki belirteç logitlerini tek bir paralel ileri geçişte tahmin eder (:eqref:`eq_gpt-loss`). **AdamW** (ağırlık sönümünü seçici biçimde iki boyutlu matrislere uygulayarak), doğrusal ısınma, kosinüs sönümlemesi ve gradyan kırpma (`LMOptimizer`) ile eğitim, 4.8M parametreli bayt düzeyindeki `GPT` modelimizi 1000 adım içinde İngilizce metnin ikili entropisinin oldukça altına indirir. Eşleştirilmiş parametre sayısı ve hesaplama bütçesindeki kontrollü karşılaştırmalarda `SwiGLU`, $0.01$ natlık tohum yayılımına karşılık `GELU` modelini yaklaşık $0.06$ nat/bayt farkla geçer ve `GPT`, daha derin $t$ bağlam konumlarında eşleştirilmiş bir `RNNLM` karşısında giderek açılan bir üstünlük kurar. Güncel açık ağırlıklı LLM'ler (:numref:`tab_modern-recipe`) bu ön normalleştirmeli `RMSNorm` + `RoPE` + `SwiGLU`/`GeGLU` tarifini paylaşır; başlıca farkları ise KV önbelleğini nasıl sıkıştırdıkları (:numref:`sec_kv-cache`) ve yoğun FFN'yi bir Uzmanlar Karışımı ile değiştirip değiştirmedikleridir (:numref:`sec_moe`).

<!--en:2294243a-->
## Alıştırmalar

<!--en:57d0fb9f-->
1. **Eğitim tarifinin (`LMOptimizer`) bileşen analizi.** `LMOptimizer` dört bileşeni birleştirir: seçici ağırlık sönümü (yalnızca iki boyutlu ağırlık matrislerinde $\lambda = 0.1$), doğrusal ısınma (100 adım), kosinüs sönümlemesi ve küresel gradyan kırpma ($\|\nabla \mathcal{L}\|_2 \le 1.0$). Her seferinde bir bileşeni devre dışı bırakarak 6 bloklu bayt düzeyindeki `GPT` modelimizi 1000 adım boyunca eğitin: (a) gömmeler ve RMSNorm kazançları dâhil *tüm* parametrelere ağırlık sönümü uygulama, (b) ısınma olmadan (`warmup=0`), (c) sabit öğrenme oranı (tüm eğitim boyunca `lr=2e-3`) ve (d) gradyan kırpma olmadan. Tek başına hangi değişiklik doğrulama kaybına en çok zarar verir?
   :exlabel:`ex_gpt-recipe`

<!--en:15ac0867-->
2. **GPT-2 kontrol noktası tensör eşlemesinin denetimi.** GPT-2 `model.safetensors` dosyası 148 ağırlık/ek girdi tensörü (ve ayrıca 12 eski nedensel maske tamponu `h.i.attn.bias`) barındırır. `d2l.num_params(gpt2)` değerinin dosyadaki 148 parametre tensörünün toplam eleman sayısına ($124{,}439{,}808$) eşit olduğunu doğrulayan kısa bir denetim yazın ve çerçevenizin doğrusal katman ağırlık yerleşiminden yola çıkarak yükleme sırasında `c_attn.weight` tensörünün devriğinin alınıp alınmaması gerektiğini açıklayın.
   :exlabel:`ex_gpt-checkpoint-mismatches`

<!--en:99c816e7-->
3. **Sıfır katmanlı bağlı gömme temel modeli ($L = 0$).** `num_blks=0` ayarlı `GPT` modelini ele alın: girdi belirteci $x_t$, $\mathbf{e}_{x_t}$ olarak gömülür, `RMSNorm` ile normalleştirilir ve $\mathbf{z}_t \propto \mathbf{e}_{x_t} \mathbf{E}^\top$ logitlerini üretmek üzere $\mathbf{E}^\top$ ile nokta çarpımına sokulur.
   1. 0 bloklu bir model hangi istatistiksel dil modeli sınıfını ($n$-gram mertebesini) temsil edebilir?
   2. $\mathbf{E}$ matrisinin tüm satırları eşit norma sahipse girdi ve çıktı gömmelerini bağlamak ($\mathbf{W}_{\textrm{LM}} = \mathbf{E}^\top$), $\mathbf{E}\mathbf{E}^\top$ simetrik matrisini neden en büyük köşegen değerini $x_{t+1} = x_t$ seçimine atamaya zorlar ve bağsız ya da 1 bloklu model bu simetriyi nasıl kırar?
   :exlabel:`ex_gpt-tied-head`

<!--en:eafdc1b3-->
4. **Belirteçleyiciler arasında bayt başına bit karşılaştırması (bayt düzeyinde GPT ve BPE GPT-2).** Bayt düzeyinde bir model çapraz entropiyi nat/bayt cinsinden bildirirken, GPT-2 çapraz entropiyi nat/alt sözcük belirteci cinsinden bildirir.
   1. `enc.encode` çağrısının $N_T$ alt sözcük belirtecine ayırdığı $N_B$ UTF-8 baytlık herhangi bir metin parçasında, belirteç başına ortalama negatif log-olabilirliği $\mathcal{L}_{\textrm{tok}}$ (nat/belirteç cinsinden) olan bir alt sözcük modelinin tam **bayt başına bit** değerinin $\textrm{bpb} = \frac{N_T \, \mathcal{L}_{\textrm{tok}}}{N_B \ln 2}$ olduğunu gösterin.
   2. WikiText-103 doğrulama kümesinin ilk 10 000 baytı üzerinde hem 4.8M parametreli bayt düzeyindeki `model` örneğimizi hem de ön eğitimli 124M parametreli `gpt2` modelini bayt başına bit cinsinden değerlendirin.
   :exlabel:`ex_gpt-bits-per-byte`

<!--en:25995c8e-->
5. **Top-$p$ (çekirdek) örneklemesi.** `GPT.generate` yöntemini, sıcaklıkla ölçeklenmiş olasılıkları azalan sırada sıralayan ve birikimli olasılığı $p$ değerini aşan en küçük ön ekin ötesindeki belirteçleri maskeleyen isteğe bağlı bir `top_p` argümanıyla ($0 < p < 1$) :cite:`Holtzman.Buys.Du.ea.2020` genişletin. `"Alan Turing theorized that computers would"` istemi üzerinde `top_p=0.9, temperature=0.8` ile filtresiz `temperature=1.2` kullanarak `gpt2` tamamlamalarını karşılaştırın.

<!--en:637cae41-->
6. **QK-Norm ile öğrenme oranı kararlılığı.** 6 bloklu bayt düzeyindeki `GPT` modelimizi $\eta \in \{2\times 10^{-3}, 6\times 10^{-3}, 1.5\times 10^{-2}\}$ tepe öğrenme oranları boyunca standart `CausalAttention` ile ve `CausalAttention.qkv` içinde `q` ve `k` tensörlerine `RMSNorm(d_h)` uygulayan bir türevle (:numref:`subsec_qk-norm`) eğitin. QK-Norm en yüksek kararlı öğrenme oranını nasıl kaydırır?
   :exlabel:`ex_gpt-qk-norm-sensitivity`

<!--en:02c69a8b-->
[Tartışmalar](https://d2l.discourse.group/t/36775)

<!--en:a300e618-->
Yalnızca Kod Çözücülü Dil Modelleri (GPT)<br>**nedensel yığın ve bağlı gömmeler · bayt düzeyinde ön eğitim · SwiGLU ve RNN temel modelleri · örnekleme · GPT-2 yükleme · modern tarif**

<!--en:d95e6fda-->
::: {.slide title="T Uzunluklu Tek Bir Pencere T Tahmin Problemini Eğitir"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:c814502d-->
- Otoregresif bir dil modeli dizi olasılığını $P(x_{1:T+1}) = \prod_{t=1}^T P(x_{t+1} \mid x_{1:t})$ zincir kuralıyla çarpanlarına ayırır.

<!--en:8899f996-->
- **Paralel öğretici zorlama:** $1, \dots, T$ uzunluklu ön ekler için $T$ ayrı ileri geçiş çalıştırmak yerine **yalnızca kod çözücülü bir GPT**, nedensel maske altında tüm $T$ ön ek tahminini **tek bir paralel ileri geçişte** puanlar.

<!--en:74e8b455-->
::: {.slide title="GPT Mimarisi: Gömmeler, Nedensel Yığın ve Bağlı Baş"}

<!--en:c12b0ef7-->
[Mimariye Genel Bakış]{.kicker}

<!--en:aa875cfc-->
- **Girdi gömmesi ($\mathbf{E} \in \mathbb{R}^{V \times d}$):** Ayrık $x_1, \dots, x_T$ belirteç kimliklerini $\mathbb{R}^{B \times T \times d}$ içindeki başlangıç artık akış vektörlerine eşler.

<!--en:2505e568-->
- **Nedensel Transformer yığını ($L$ blok):** Her `TransformerBlock` akışa nedensel özdikkat ve konumsal bir FFN uygular.

<!--en:29167e93-->
- **Son normalleştirme ve ağırlık bağlı çıktı başı ($\mathbf{E}^\top$):** Normalleştirilmiş akış vektörlerini $\mathbf{Z} = \mathrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$ sözcük dağarcığı logitlerine izdüşürür ve $\mathbf{E}$ tablosunu yeniden kullanarak $V d$ parametre tasarrufu sağlar (GPT-2 Small modelinde $38.6\text{M}$).

<!--en:f6e0f154-->
::: {.slide title="RoPE ve GQA ile Birleştirilmiş Nedensel Özdikkat"}

<!--en:d731f9ec-->
[Nedensel Dikkat]{.kicker}

<!--en:50e1ad04-->
- **Birleştirilmiş QKV izdüşümü:** $\mathbf{X}$ girdisini tek bir $\mathbf{W}_{qkv} \in \mathbb{R}^{d \times (d + 2 H_{\text{kv}} d_h)}$ matrisiyle çarpar ve $H$ sorgu başı ile $H_{\text{kv}} \le H$ anahtar-değer başına böler.

<!--en:87cd8898-->
- **RoPE + nedensel maske (`is_causal=True`):** Sorguları ve anahtarları konum açılarına göre döndürür ve $\partial \mathbf{z}_t / \partial \mathbf{x}_s = \mathbf{0}$ olması için $s > t$ konumlarını $-\infty$ değerine maskeler.

<!--en:05975dd2-->
::: {.slide title="Konumsal Bilgi: Öğrenilmiş Tablolar ve RoPE"}

<!--en:caa96def-->
[Konumsal Kodlamalar]{.kicker}

<!--en:55e78ab5-->
- **`pos='learned'` (GPT-2, 2019):** Yığının en altında bir kez `pos_emb` ($T_{\max} \times d$) tablosundan bir $\mathbf{p}_t \in \mathbb{R}^d$ arama satırı ekler; $T_{\max} = 1{,}024$ noktasında sert bir üst sınır vardır.

<!--en:c7ff61d5-->
- **`pos='rope'` (Varsayılan / Llama / Qwen):** Önceden hesaplanmış `d2l.rope_tables(T, head_width)` tablolarını kullanarak *her* dikkat katmanının içinde $(\mathbf{q}_t, \mathbf{k}_s)$ çiftini döndürür ve $32\text{K}$–$1\text{M}$ belirtece ölçeklenen göreli puanlar üretir.

<!--en:832273c2-->
::: {.slide title="On Satırda Tam GPT İleri Geçişi" only="pytorch"}

<!--en:cb6399b9-->
[İleri Geçiş Gerçekleştirimi]{.kicker}

<!--en:3194b30b-->
`(batch, T)` şekilli `X` belirteç kimlikleri verildiğinde `GPT.forward`, her konumda eşzamanlı olarak `(batch, T, V)` şekilli sonraki belirteç logitlerini döndürür:

<!--en:d104e599-->
Çıktı izdüşümünü `self.token_emb.weight` ağırlığına bağlamak, nadir belirteçlerin hem girdi ön ekinde göründüklerinde hem de softmax paydasında karşılaştırıldıklarında gradyan güncellemesi almasını sağlar.

<!--en:98568517-->
::: {.slide title="On Satırda Tam GPT İleri Geçişi" only="jax"}

<!--en:cb6399b9-2-->
[İleri Geçiş Gerçekleştirimi]{.kicker}

<!--en:4f084454-->
`(batch, T)` şekilli `X` belirteç kimlikleri verildiğinde `GPT.__call__`, her konumda eşzamanlı olarak `(batch, T, V)` şekilli sonraki belirteç logitlerini döndürür:

<!--en:4b3ce629-->
Çıktı izdüşümünü `self.token_emb.attend` aracılığıyla bağlamak, nadir belirteçlerin hem girdi ön ekinde göründüklerinde hem de softmax paydasında karşılaştırıldıklarında gradyan güncellemesi almasını sağlar.

<!--en:1dd498d7-->
::: {.slide title="Derinlik Ölçekli Ağırlık İlklemesi (1/√(2L))"}

<!--en:1580e77b-->
[İlkleme]{.kicker}

<!--en:ddce39a5-->
- `init_weights`, gömmeleri ve izdüşümleri $\mathcal{N}(0, 0.02^2)$ dağılımından çeker ve iki artık yazma matrisini (`W_o`, `W_2`) $1/\sqrt{2L}$ çarpanıyla ölçeklendirir.

<!--en:54bfb32a-->
- Ön normalleştirmeli akışa yazan $2L$ alt katman bulunduğundan bu ölçekleme, başlangıç akış varyansını 1. bloktan itibaren gömme varyansının yakınında tutar.

<!--en:63091fa0-->
::: {.slide title="Otoregresif Çapraz Entropi Amacı"}

<!--en:f6f8a32f-->
[Eğitim Amacı]{.kicker}

<!--en:b5d924cb-->
$\mathbf{x} = (x_1, \dots, x_T)$ girdi penceresi ve kaydırılmış $\mathbf{y} = (x_2, \dots, x_{T+1})$ hedefleri verildiğinde eğitim, tüm $B \times T$ konum genelinde ortalama negatif log-olabilirliği minimize eder:

<!--en:d40cd8f4-->
::: {.slide title="WikiText-103 Üzerinde Bayt Düzeyinde Dil Modelleme"}

<!--en:327a54bd-->
[Derlem ve İlkleme Kontrolü]{.kicker}

<!--en:5174a181-->
**WikiText-103** derleminin $270\text{M}$ ham UTF-8 baytı üzerinde 6 bloklu bayt düzeyinde bir `GPT` ($V = 256, d = 256, H = 8, L = 6, T = 128$, $4.79\text{M}$ parametre) eğitiyoruz:

<!--en:279360d5-->
**Eğitim öncesi tutarlılık denetimi:** Adım $0$'da rastgele logitler her bayta yaklaşık olarak tekdüze $1/256$ olasılığı atar; bu nedenle başlangıç kaybı ($5.5\text{--}5.7\text{ nats/byte}$), $\ln 256 \approx 5.55\text{ nats/byte}$ değerine yakındır.

<!--en:6116d67d-->
::: {.slide title="Modern Ön Eğitim Optimize Edicisi (LMOptimizer)"}

<!--en:821003f6-->
[Optimizasyon Tarifi]{.kicker}

<!--en:63fe4672-->
- `LMOptimizer`; AdamW ($\eta_{\max} = 2 \times 10^{-3}$), doğrusal ısınma + kosinüs azaltımı ve küresel gradyan kırpma ($\le 1.0$) bileşenlerini birleştirir:
  $$\eta_t = \eta_{\max} \cdot \frac{1}{2}\Bigl(1 + \cos\bigl(\pi \tfrac{t - t_w}{S - t_w}\bigr)\Bigr)$$

<!--en:f55885ee-->
- **Seçici ağırlık sönümü (yalnızca 2B matrislerde $\lambda = 0.1$):** Gömmeleri (`*emb*`), 1B `RMSNorm` kazançlarını ve ek girdileri muaf tutar.

<!--en:f9117ee3-->
::: {.slide title="Eğitim Eğrisi ve Ampirik Entropi Ölçütleri"}

<!--en:cba18bb6-->
[Eğitim Sonuçları]{.kicker}

<!--en:995f03af-->
- **Hızlı yakınsama:** $1{,}000$ adımda ($8.2\text{M}$ bayt, derlemin $\sim 3\%$ kadarı), doğrulama çapraz entropisi $\approx 5.6$ değerinden **$1.34\text{ nats/byte}$** ($\approx 1.93\text{ bits/byte}$) düzeyine düşer.

<!--en:40c26715-->
- **Aynı baytlar üzerinde sayım tabanlı kıyaslamalar:**
  - Tekdüze tahmin ($\ln 256$): **$5.55\text{ nats/byte}$**
  - Ampirik tekli sıklıklar: **$3.17\text{ nats/byte}$**
  - Ampirik ikili geçişler: **$2.45\text{ nats/byte}$**

<!--en:fc6f082c-->
::: {.slide title="Eğitim Eğrisi ve Ampirik Entropi Ölçütleri (Devamı)"}

<!--en:cba18bb6-2-->
[Eğitim Sonuçları]{.kicker}

<!--en:c9c6f0e7-->
Tekli ve ikili ölçütler, ilk $10\text{M}$ eğitim baytı üzerinden alınan yalın sayımlardır:

<!--en:02569252-->
::: {.slide title="Kontrollü Bileşen Analizi: Tohum Yayılımı ve SwiGLU Kazancı"}

<!--en:29a2cbee-->
[Deneysel Titizlik]{.kicker}

<!--en:7f34a42f-->
Gerçek mimari iyileştirmeleri rastgele ilkleme gürültüsünden ayırt etmek için `act='swiglu'` ayarının üç bağımsız tohumunu ve parametre sayısı eşleştirilmiş `act='gelu'` ayarının üç tohumunu eğitiyoruz:

<!--en:3accbf68-->
- **Sıkı tekrarlanabilirlik:** Üç rastgele tohum genelinde doğrulama kaybı **$0.01\text{ nats/byte}$ değerinden daha az** değişir.

<!--en:9c1c50a4-->
- **İstatistiksel olarak net `SwiGLU` üstünlüğü:** Özdeş parametre sayısında ($4.79\text{M}$) ve adım süresinde `SwiGLU`, `GELU` modelini **$\sim 0.06\text{ nats/byte}$** farkla (tohum yayılımının $> 5\times$ katı) geçer.

<!--en:314fd56a-->
- **Son normalleştirme kolu:** Aynı 100 ısınma adımıyla veya ısınmasız `pre_norm=False` blokları tekli entropide, yani **$3.17\text{ nats/byte}$** değerinde kalır: alt katman çıktıları normalleştirilmiş akışı aşar, tüm belirteçler aynı vektöre çöker ve eğitim toparlanamaz. 500 ısınma adımıyla son normalleştirme, ön normalleştirmenin ($1.34$) biraz gerisinde yaklaşık $1.38$ düzeyine kadar eğitilir.

<!--en:cab31162-->
::: {.slide title="Parametre Sayısı Eşleştirilmiş Yinelemeli Modelle Karşılaştırma"}

<!--en:05a118e8-->
[Transformer ve RNNLM]{.kicker}

<!--en:d5a89296-->
Üç öğrenme oranı üzerinde eşleştirilmiş bir `d2l.RNNLM` ($d_{\text{rnn}} = 1{,}920$, $4.74\text{M}$ parametre) eğitiyor ve $t \in \{0, 1, 4, 16, 64, 127\}$ pencere konumuna göre doğrulama kaybını inceliyoruz:

<!--en:2416d618-->
**Fark neden $t$ bağlam konumuyla açılır:** $t = 0$ noktasında (1 baytlık bağlam) her iki model de yaklaşık $2.5\text{ nats}$ elde eder (ikili sınır $2.45$ değerindedir). $t = 16 \dots 127$ aralığına gelindiğinde RNN, geçmişin $t$ ardışık $\tanh$ adımından sıkışması gerektiği için yaklaşık $1.4\text{ nats}$ düzeyinde düzleşirken, `GPT` önceki herhangi bir bayta $O(1)$ sıçramada doğrudan dikkat yöneltir (yaklaşık $1.3\text{ nats}$).

<!--en:690e79ce-->
::: {.slide title="Otoregresif Kod Çözme: Sıcaklık ve Top-k"}

<!--en:80006646-->
[Örnekleme Mekaniği]{.kicker}

<!--en:4a09287d-->
- Her kod çözme adımında `GPT.generate`, $\mathbf{z}_t \in \mathbb{R}^V$ logitlerini **$\tau > 0$ sıcaklığıyla** ölçeklendirir ve en yüksek **top-$k$** adaya budar:
  $$p_v = \frac{\exp(z_{t,v} / \tau)}{\sum_{u \in \mathcal{V}_k} \exp(z_{t,u} / \tau)}$$

<!--en:c56ebfd4-->
::: {.slide title="Otoregresif Kod Çözme: Sıcaklık ve Top-k (Devamı)"}

<!--en:80006646-2-->
[Örnekleme Mekaniği]{.kicker}

<!--en:6e268d0e-->
$\tau = 0.7, k = 8$ olasılık kütlesini temiz İngilizce sözcükler üzerinde yoğunlaştırırken, $\tau = 2.0$ anlamsız dizilere doğru düzleşir:

<!--en:64c4534e-->
::: {.slide title="Ön Eğitimli OpenAI GPT-2 Small (124M) Modelinin Yüklenmesi"}

<!--en:532c94b7-->
[Kontrol Noktası Yükleme]{.kicker}

<!--en:96082955-->
- GPT-2'nin 2019 ayarlarını (`norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True`) `d2l.GPT` sınıfına geçirmek birebir **GPT-2 Small** mimarisini örnekler:

<!--en:a2d4aab0-->
::: {.slide title="Tuzak: PyTorch İçinde Conv1D Ağırlıklarının Devriğini Alma" only="pytorch"}

<!--en:704e16fe-->
[Ağırlık Yerleşimi Tuzağı]{.kicker}

<!--en:3c51e097-->
OpenAI'ın özgün TensorFlow GPT-2 kodu, ağırlık matrislerini `(in_features, out_features)` olarak saklayan `Conv1D` katmanları kullanırken PyTorch'un `nn.Linear` katmanı `(out_features, in_features)` saklar:

<!--en:99cc9585-->
**Sessiz hata tehlikesi:** `c_proj` kare `(768, 768)` şekline sahip olduğundan `.T` işlemini unutmak tüm şekil denetimlerinden hatasız geçer; devriği alınmış matrisi yalnızca gerçek metin üzerindeki bir şaşkınlık kontrolü yakalar.

<!--en:4b5b80fb-->
::: {.slide title="JAX İçinde Conv1D ve nnx.Linear Yerleşimlerini Eşleştirme" only="jax"}

<!--en:704e16fe-2-->
[Ağırlık Yerleşimi Tuzağı]{.kicker}

<!--en:0f5cbe6e-->
OpenAI'ın özgün TensorFlow GPT-2 kodu, ağırlık matrislerini `(in_features, out_features)` olarak saklayan `Conv1D` katmanları kullanıyordu; bu da Flax'ın `nnx.Linear` katmanının birebir çekirdek yerleşimidir:

<!--en:bc0819c5-->
**Sessiz hata tehlikesi:** Bir çerçevenin doğrusal ağırlıkları `(in, out)` mu yoksa `(out, in)` olarak mı sakladığını unutmak, `c_proj` `(768, 768)` gibi kare izdüşümleri şekil hatası üretmeden sessizce bozar; yüklenen kontrol noktalarını her zaman ayrılmış veri üzerindeki şaşkınlıkla doğrulayın.

<!--en:6ee29397-->
::: {.slide title="Yüklenen GPT-2 Small Modelini Şaşkınlık ve Metin ile Doğrulama"}

<!--en:23e12e5c-->
[Kontrol Noktası Doğrulaması]{.kicker}

<!--en:ed3b2023-->
Yüklenen `124.4M` parametreli `gpt2` modelini *The Time Machine* üzerinde değerlendirmek, belirteç başına $3.89\text{ nats}$ çapraz entropi (birörnek tahmindeki $50{,}257$ değerine kıyasla şaşkınlık $e^{3.89} \approx 49$) ve tutarlı açgözlü/örneklenmiş devamlar verir:

<!--en:520559a1-->
::: {.slide title="GPT-2 Small Modelinden Açgözlü ve Örneklenmiş Devamlar"}

<!--en:23e12e5c-2-->
[Kontrol Noktası Doğrulaması]{.kicker}

<!--en:0a8c9a1a-->
::: {.slide title="Modern Açık Ağırlıklı LLM'lerin Mimari Tarifi"}

<!--en:3ec0f888-->
[Öncü Modellerin Karşılaştırması]{.kicker}

<!--en:7901b569-->
- Başlıca her açık ağırlıklı yalnızca kod çözücülü model ailesi (2023–2025) varsayılan `GPT` omurgamızı (`RMSNorm`, `RoPE`, `SwiGLU`) paylaşır.

<!--en:2320b78c-->
- **Farklılaşmanın iki öncü ekseni:**
  1. **KV önbelleği sıkıştırması (§{sec_kv-cache}):** GQA ($32{:}8$ veya $64{:}8$), $5{:}1$ yerel/küresel pencereler (Gemma 3) veya düşük kerteli MLA (DeepSeek-V3).
  2. **FFN seyrekliği (§{sec_moe}):** Yoğun `SwiGLU` ile ince taneli MoE ($128$–$256$ uzman) karşılaştırması.

<!--en:fa3aece6-->
::: {.slide title="Kavram Kontrolü: Parametreler, Şaşkınlık ve Simetri"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:4ef5ca81-->
Üç somut hesaplamayla anlayışınızı sınayın:

<!--en:63d671b9-->
1. **GPT-2 Medium boyutlandırması:** GPT-2 Medium modelinde $L = 24$ blok, $d = 1024$ genişlik, $V = 50{,}257$ sözcük dağarcığı, $T_{\max} = 1024$ öğrenilmiş konum ve ağırlık bağlı bir baş bulunur. Toplam parametre sayısını tahmin edin.

<!--en:eaf8bb5f-->
2. **Etkin dallanma çarpanı olarak şaşkınlık:** Bayt düzeyindeki GPT modelimiz $1.35\text{ nats/byte}$ değerine ulaşırken GPT-2 Small *The Time Machine* üzerinde $3.89\text{ nats/token}$ elde eder. Her bir kayıp eşit olasılıklı kaç seçeneğe karşılık gelir?

<!--en:845adf55-->
3. **Sıfır katmanlı ağırlık bağlama tuzağı:** `num_blks=0` ise ve $\mathbf{E}$ matrisinin tüm satırları birim norma sahipse, $\mathbf{z}_t = \mathbf{e}_{x_t}\mathbf{E}^\top$ ifadesinde en yüksek logiti her zaman hangi sonraki $x_{t+1}$ belirteci alır?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:41a969fa-->
1. **$\approx 355\text{M}$ parametre:** Bloklarda $24 \times 12(1024)^2 \approx 302.0\text{M}$ $+ 50{,}257 \times 1024 \approx 51.5\text{M}$ `token_emb` içinde $+ 1.0\text{M}$ `pos_emb` içinde.

<!--en:6f4822f9-->
2. Bayt modelimiz için $256$ bayt arasından **$e^{1.35} \approx 3.9$ bayt**; GPT-2 için $50{,}257$ arasından **$e^{3.89} \approx 49$ alt sözcük belirteci**.

<!--en:c7bc7e4a-->
3. **$x_{t+1} = x_t$ (mevcut belirtecin tekrarı):** Simetrik Gram matrisi $\mathbf{E}\mathbf{E}^\top$, $\mathbf{e}_i^\top \mathbf{e}_j$ çarpımını $j = i$ köşegeninde en büyük yapar. Dikkat ve FFN katmanları bu simetriyi kırar.

<!--en:8312f4f3-->
::: {.slide title="Özet: Yalnızca Kod Çözücülü Bir GPT Oluşturma ve Eğitme"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:a933f8f2-->
- **Nedensel yığın ve bağlı baş:** Birleşik $\mathbf{W}_{qkv}$, RoPE, alt üçgensel maske ve paylaşılan $\mathbf{E} \in \mathbb{R}^{V \times d}$, tüm $T$ ön ek tahminini tek geçişte eğitir.

<!--en:5bf8b1b5-->
- **`1/√(2L)` ilkleme ve `LMOptimizer`:** Yalnızca 2B ağırlık sönümü ve ısınma + kosinüs sönümlemesi kullanan AdamW, $1{,}000$ adımda $1.34\text{ nats/byte}$ değerine ulaşır.

<!--en:9c33501a-->
- **Kontrollü temel modeller ve GPT-2 yükleme:** `SwiGLU`, `GELU` modelini $0.06\text{ nats}$ farkla geçer; resmî `124M` GPT-2 ağırlıklarını doğrudan yükler.
