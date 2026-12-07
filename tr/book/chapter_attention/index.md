<!--en:837bd13b-->
# Dikkat

<!--en:86a1bc05-->
:numref:`chap_rnn` içindeki yinelemeli modeller bir diziyi her seferinde bir belirteç okuyarak işler ve gördükleri her şeyi sabit boyutlu bir gizli duruma sıkıştırır. Uzun bir belgenin sonuna yakın bir tahmin ilk paragraftaki bir ayrıntıya bağlıysa yinelemeli ağın bu ayrıntıya ihtiyaç duyulacağını bilmeden çok önce onu gizli durumuna yazmış olması gerekir. Geçmişi tek bir vektöre sıkıştırmak yerine bir ağ her konumda bir temsil tutup yalnızca mevcut tahminin gerektirdiği bilgiyi geri getirebilir mi?

<!--en:07ae40d2-->
*Dikkat* tam olarak bunu yapar. Her aramada mevcut konumun ne aradığını temsil eden bir *sorgu* vektörü, her aday konumdaki bir *anahtar* vektörüne karşı puanlanır. Softmax fonksiyonu bu puanları toplamı bir olan negatif olmayan ağırlıklara dönüştürür ve katman bu konumlarda saklanan *değer* vektörlerinin ağırlıklı ortalamasını döndürür. Ağırlıklı ortalama pürüzsüz olduğundan gradyan inişi; sorguları, anahtarları ve değerleri üreten izdüşümleri uçtan uca eğitebilir. Bu tür birkaç aramayı paralel çalıştırmak *çok başlı dikkati* verir. Kod çözücünün her kaynak sözcüğe doğrudan başvurabilmesi amacıyla sinirsel makine çevirisi için ortaya konan dikkat :cite:`Bahdanau.Cho.Bengio.2014`, Transformer mimarisinde konumları karıştıran tek işlem haline gelmiştir :cite:`Vaswani.Shazeer.Parmar.ea.2017`.

<!--en:ffdd19f3-->
Yinelemeyi tüm çiftler arası aramayla değiştirmek üç yeni güçlük doğurur:

<!--en:1cf1e970-->
1. **Sıra körlüğü:** Ağırlıklı toplam, girdilerinin permütasyonlarına karşı değişmezdir; bu nedenle konumsal bilginin açıkça eklenmesi gerekir.

<!--en:b0f30b52-->
2. **Karesel ölçeklenme:** $n$ belirtecin tüm çiftlerini puanlamak $O(n^2)$ işlem ve bellek gerektirir; bu da hem bellek erişimine duyarlı tam çekirdekleri hem de karesel altı yaklaşıklıkları motive eder.

<!--en:4e253e03-->
3. **Mekanistik yorumlama:** Dikkat ağırlıkları bir başın *nereden* okuduğunu gösterir, katmanlar boyunca *hangi* fonksiyonu hesapladığını göstermez.

<!--en:4bce203b-->
İlk üç bölüm katmanı inşa eder: türevlenebilir anahtar–değer araması (:numref:`sec_queries-keys-values`), ölçeklendirilmiş nokta çarpımı puanlaması ve boole maskeleme (:numref:`sec_attention-scoring-functions`) ile çok başlı özdikkat (:numref:`sec_multihead-attention`). :numref:`sec_positional-information` mutlak, döner (RoPE) ve bağıl (ALiBi) konumsal kodlamalar aracılığıyla dizi sırasını ele alır. Sonraki iki bölüm hesaplama ölçeğine odaklanır: :numref:`sec_attention-at-scale` $n \times n$ boyutlu puan matrisini bellekte açıkça oluşturmaktan kaçınan döşemeli çevrim içi softmax çekirdeklerini (FlashAttention) türetir ve :numref:`sec_windowed-linear-attention` kayan pencereli ile doğrusal dikkat çeşitlemelerini inceler. Son olarak :numref:`sec_what-attention-computes` artık akış, QK/OV ayrışımları ve iki katmanlı tümevarım başları üzerinden eğitilmiş dikkat devrelerini çözümlerken :numref:`sec_attention-further-reading` uzantıları ve birincil literatürü tarar.

<!--en:41cabfbb-->
Doğrudan :numref:`chap_transformers` konusuna geçmek isteyen okurların yalnızca ilk dört bölümü ve :numref:`sec_what-attention-computes` başındaki artık akış formülasyonunu okuması yeterlidir; hesaplama maliyetine ilişkin bölümler :numref:`sec_kv-cache` ve :numref:`chap_modern_rnn` ile birlikte okunabilir.

<!--en:bb504911-->
Dikkat Mekanizmaları: Türevlenebilir İçerik Tabanlı Erişim<br>**sorgular, anahtarlar ve değerler · ölçeklendirilmiş nokta çarpımı · çok başlı dikkat ve GQA · RoPE ve ALiBi · FlashAttention · doğrusal dikkat · devreler**

<!--en:359d614e-->
::: {.slide title="Sabit Boyutlu Durum Darboğazlarından Doğrudan Aramaya"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:451a4c71-->
- **Yinelemeli darboğaz:** $n = 1{,}024$ belirteç okuyan $d = 768$ genişlikli bir model (küçük GPT-2), $O(n)$ adımlı bir gradyan zinciri boyunca $1{,}024 \times 768 \approx 786{,}000$ sayılık geçmişi $768$ kayan noktalı sayıya sıkıştırır.

<!--en:4aaa32a2-->
- **İçerik tabanlı erişim:** Her konumda bir temsil tutar ve ilgili bağlama ihtiyaç anında erişir.

<!--en:68e80f47-->
- **Türevlenebilir yumuşak arama:** Süreksiz veritabanı eşleştirmesini, geriye yayılımla uçtan uca eğitilebilen softmax ağırlıklı bir değer ortalamasıyla değiştirir.

<!--en:91807bca-->
::: {.slide title="Temel Yapıtaşı: Sorgular, Anahtarlar ve Değerler"}

<!--en:053f73b8-->
[Temel Mekanizma]{.kicker}

<!--en:8abcaa58-->
- **Üç ayrı rol:** Her arama, bir $\mathbf{q} \in \mathbb{R}^d$ **sorgusunu** (mevcut konumun ne aradığı) $m$ adet $\mathbf{k}_i \in \mathbb{R}^d$ **anahtarıyla** (her aday konumun ne sunduğu) karşılaştırır.

<!--en:79df554e-->
- **Dışbükey değer karıştırma:** Uyumluluk puanları $a(\mathbf{q}, \mathbf{k}_i)$ bir softmax fonksiyonundan geçerek toplamı $1$ olan negatif olmayan $\alpha_i$ ağırlıklarını oluşturur:
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$$

<!--en:92664e51-->
- **Paralel başlar:** Tek bir arama bir dikkat **başı** oluşturur; $H$ başı yan yana çalıştırmak bir belirtecin aynı anda birden fazla argümanı getirmesini sağlar.

<!--en:058f7782-->
![Yumuşak arama bir sorguyu anahtarlara karşı puanlar ve değerlerin dışbükey bir birleşimini döndürür.](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}

<!--en:04721d10-->
::: {.slide title="Tüm Çiftler Arası Aramanın Doğurduğu Üç Güçlük"}

<!--en:a83731ae-->
[Mimari Ödünleşimler]{.kicker}

<!--en:1763c6c1-->
- **1. Sıra körlüğü:** $\sum_i \alpha_i \mathbf{v}_i$ ağırlıklı toplamı permütasyona karşı değişmezdir ve sözcük sırasını yok sayar; bu durum mutlak tabloları, **RoPE** veya **ALiBi** yöntemlerini gerektirir (**§{sec_positional-information}**).

<!--en:d74f2d0e-->
- **2. Karesel maliyet:** $n$ belirtecin tüm çiftlerini puanlamak $\Theta(n^2 d)$ FLOPs ve yalın gerçekleştirimde $O(n^2)$ bellek ($n=128\text{K}$ için $64\text{ GiB}$) gerektirir; bu durum **FlashAttention** (**§{sec_attention-at-scale}**), pencereler ve **doğrusal dikkati** (**§{sec_windowed-linear-attention}**) motive eder.

<!--en:022fa63b-->
- **3. Mekanistik saydamsızlık:** Dikkat ağırlıkları bir başın *nereye* baktığını gösterir, **QK/OV devreleri** aracılığıyla artık akış boyunca *hangi* fonksiyonu hesapladığını göstermez (**§{sec_what-attention-computes}**).

<!--en:0ff6467b-->
::: {.slide title="§{num:chap_attention} Numaralı Bölümün Mimarisi ve Yol Haritası"}

<!--en:99e0030a-->
[Bölüm Yol Haritası]{.kicker}

<!--en:c19c3523-->
- **1. aşama, katmanın inşası (§§{sec_queries-keys-values}–§{num:sec_multihead-attention}):** Yumuşak anahtar–değer araması, Nadaraya–Watson çekirdek ortaklaması, $1/\sqrt{d}$ ölçeklendirilmiş nokta çarpımı puanlaması, Boole maske cebiri, çok başlı dikkat ve gruplu sorgu dikkati.

<!--en:6adc4d8f-->
- **2. aşama, dizi sırası (§{sec_positional-information}):** Permütasyona eşdeğişim, sinüzoidal döndürmeler, **RoPE**, **ALiBi** ve sıfır atışlı bağlam uzatma.

<!--en:7bce3df4-->
- **3. ve 4. aşama, ölçek ve devreler (§§{sec_attention-at-scale}–§{num:sec_what-attention-computes}):** Blok bazlı çevrim içi softmax (**FlashAttention**), kayan pencereler, doğrusal dikkat yinelemeleri ve iki katmanlı **tümevarım başları**.

<!--en:72b72fbb-->
::: {.slide title="Çalışan Kıyaslamalar ve Çalışma Rehberi"}

<!--en:05adf916-->
[Pedagojik Omurga]{.kicker}

<!--en:5bb5449d-->
Her bölüm savlarını çalıştırılabilir bir kıyaslama üzerinde sınar ve referans bir küçük GPT-2 başı üzerinde ($d = 768, H = 12, d_h = 64$) tam FLOPs ve bayt sayımlarını yapar:

<!--en:d79273b6-->
| Bölüm | Çalıştırılabilir kıyaslama / model | Temel nicel çıkarım |

<!--en:ba5609c8-->
| **§{sec_queries-keys-values}–§{num:sec_attention-scoring-functions}** | Nadaraya–Watson 1B regresyon; `ToyAligner` permütasyon görevi | $\sigma$ bant genişliği ve $1/\sqrt{d}$ çarpanı gradyan doygunluğunu önleyen softmax sıcaklıkları gibi davranır |

<!--en:2e74e22e-->
| **§{sec_multihead-attention}** | *"Alice gave Bob the book"*; Gauss **ikisini de kopyala** görevi | Tek baş $\ge 1/2$ bağıl MSE hatasına uğrar; iki baş aynı $4d^2$ parametreyle $\sim 10^{-7}$ düzeyine iner |

<!--en:d443cbff-->
| **§{sec_positional-information}** | WikiText-103 baytları üzerinde `TinyCharLM` ($n = 128$ $\to$ $512$) | RoPE aralık içinde en düşük şaşkınlığı verir ($7.3$); yavaş çift aradeğerlemesi $4\times$ bağlamı onarır |

<!--en:446d11f9-->
| **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** | Parçalı çevrim içi softmax; $n = 32\text{K}$ uzunluğa kadar kaynaştırılmış Flash/FlexAttention | Çevrim içi softmax belleği $O(n^2)$ düzeyinden $O(n)$ düzeyine indirir; $w = 128$ penceresi $> 30\times$ hızlanma sağlar |

<!--en:e6b7ec00-->
| **§{sec_what-attention-computes}** | Değişken periyotlu yinelenen rastgele örüntülerde `TinyCharLM` | İki blok bağlam içi tümevarımı öğrenir ($\sim 90\%$ doğruluk); tek blok $\sim 10\%$ düzeyinde takılır |

<!--en:fd9600fe-->
**§{num:chap_transformers} numaralı bölüme hızlı geçiş:** **§{sec_queries-keys-values}–§{num:sec_positional-information}** bölümlerini ve **§{sec_what-attention-computes}** başındaki artık akış girişini okuyun; **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** bölümlerini KV önbellekleme ve modern RNN'lerle birlikte inceleyin.
