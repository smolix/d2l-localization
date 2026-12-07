<!--en:1581b396-->
# Melez Mimariler

<!--en:533910c4-->
Bu bölümdeki her model, geçitlerden seçici dinamiklere ve hata düzelten delta kurallarına kadar sabit boyutlu bir durumun *nasıl* güncelleneceğini geliştirdi; ancak hiçbiri durum boyutunun izin verdiğinden daha fazla bilgi saklayamaz. Bir kullanıcı isteme 64 ürün kodu ve fiyattan oluşan bir tablo yapıştırıp bunlardan 20 tanesini sorduğunda, bir Transformer tam KV önbelleğine geri dönüp bakarak ilgili belirteçleri bire bir getirir; oysa tamamen yinelemeli bir modelin elinde yalnızca hangi öğelerin sorgulanacağını bilmeden önce sabit durumuna sıkıştırdığı bilgi vardır. Bağlam içi erişim (az örnekli istemleme, erişim destekli üretim ve kod düzenlemede), sabit durumlu dizi modellerinin sert bir tavana çarptığı yerdir.

<!--en:0346fd25-->
Üretimde kullanılan yinelemeli dil modellerinin benimsediği çözüm pragmatiktir: yinelemeli blokların arasına küçük bir oranda tam dikkat katmanı serpiştirmek. Aşağıda sabit durumlu geri çağırma üzerinde iki temel sınır koyuyor (bilgi kuramsal bir bit sayma sınırı ve anahtar örtüşmesi üzerinde Welch'in geometrik alt sınırı), çok sorgulu ilişkisel geri çağırma ve bayt düzeyinde WikiText-103 üzerinde saf `GatedDeltaNet`, saf dikkat ve bir `GA` melezini karşılaştırıyor, bitişik anahtar ve değer belirteçlerini eşleştiren kısa derinlik bazlı evrişimi çıkararak etkisini ölçüyor, 256K bağlam uzunluğunda çıkarım KV önbelleği tasarrufunu niceliyor ve bu bölümde ele alınan tüm dizi belleklerini özetliyoruz.

<!--en:ddc7e40e-->
## Sabit Boyutlu Bir Durumun Sınırları

<!--en:91d6275e-->
### Bit Sayma

<!--en:d2b37c26-->
Güvercin yuvası ilkesine göre, her biri $b$ bit ile saklanan $M$ sayıdan oluşan bir durumun en fazla $2^{Mb}$ farklı yapılandırması vardır. Boyutu $V$ olan bir sözcük dağarcığından çekilen $k$ belirteçlik olası tüm $V^k$ diziyi ayırt edip yeniden üretebilmek için durumun şu koşulu sağlaması gerekir :cite:`Jelassi.Brandfonbrener.Kakade.ea.2024`:

<!--en:b2c5104b-->
Dolayısıyla sabit bir durumun geri çağırabileceği en fazla belirteç sayısı $M$ durum boyutuyla doğrusal olarak büyür ve $T$ bağlam uzunluğundan tamamen bağımsızdır; oysa bir Transformer modelinin KV önbelleği $T$ ile doğrusal büyür ve hiçbir zaman doyuma ulaşmaz.

<!--en:515f812f-->
Uygulamada doğrusal matris bellekler, ham bit sayılarını doldurmadan çok önce geometrik bir sınıra çarpar. Aşağıdaki ilişkisel geri çağırma karşılaştırmamızda bir dizi, anahtarları 128 simgeden ve değerleri 4 simgeden çekilen en fazla 64 çift saklar (en fazla $128 \times 2 = 256$ bit tablo bilgisi veya 64 değer için $64 \times 2 = 128$ bit); buna karşılık $4 \times 4$ boyutlu float32 durumlara sahip 8 başlı iki `GatedDeltaNet` katmanı $256 \times 32 = 8{,}192$ bit, yani gereken bit sayısının $30\times$ katından fazlasını tutar. Bir matris bellek neden ham bit sayısının çok altında çift kaybetmeye başlar?

<!--en:30455f5b-->
### Örtüşen Anahtarlar

<!--en:f3d79c22-->
Bir $\mathbf{S} \in \mathbb{R}^{d_v \times d_k}$ matris başı ister toplamsal olarak (:numref:`sec_matrix-state`) ister en küçük kareler uyumuna doğru delta kuralıyla (:numref:`sec_deltanet`) güncellensin, keyfi değerler için tam doğrusal $\mathbf{S}\mathbf{k}_j = \mathbf{v}_j$ okuması saklanan anahtarların doğrusal bağımsız olmasını gerektirir ve $\mathbb{R}^{d_k}$ uzayı en fazla $d_k$ doğrusal bağımsız vektör barındırır. Saklanan anahtar sayısı $m$, baş boyutu $d_k$ değerini aştığında eğitim bunları nasıl seçerse seçsin anahtarlar *örtüşmek zorundadır*.

<!--en:7ccf6cc0-->
**Önerme (Welch sınırı).** $m > d_k$ olmak üzere $\mathbf{k}_1, \ldots, \mathbf{k}_m$, $\mathbb{R}^{d_k}$ içinde birim vektörler olsun. Bu durumda birbirinden farklı tüm $i \neq j$ çiftleri üzerindeki ortalama karesel iç çarpım en az şöyledir :cite:`Welch.1974`:

<!--en:3abeca33-->
**İspat.** $\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$ olsun. İzi $\sum_{i=1}^m \|\mathbf{k}_i\|^2 = m$ olduğundan $d_k$ özdeğerinin toplamı $m$ değerine eşittir. Cauchy–Schwarz eşitsizliğine göre, $\|\mathbf{G}\|_F^2 = \sum_{i,j} (\mathbf{k}_i^\top \mathbf{k}_j)^2$ değerine eşit olan özdeğer karelerinin toplamı en az $m^2 / d_k$ olur. $(\mathbf{k}_i^\top \mathbf{k}_i)^2 = 1$ olan $m$ köşegen terimi çıkarıldığında, köşegen dışı $m(m - 1)$ çift boyunca toplam en az $m^2 / d_k - m = m(m - d_k)/d_k$ kalır. $\blacksquare$

<!--en:832c8baa-->
Boyutu $d_k = 4$ olan bir başta $m = 64$ birim anahtarın ortalama karesel örtüşmesi en az $60 / (4 \times 63) \approx 0.24$ olmak zorundadır; bu da rastgele birim vektörlerden ($1/d_k = 0.25$) neredeyse ayırt edilemez. Başı $d_k = 16$ değerine genişletmek Welch tabanını $48 / (16 \times 63) \approx 0.05$ düzeyine indirir.

<!--en:77e4b707-->
Bu sonuç, çok sorgulu ilişkisel geri çağırma üzerinde iki belirgin deneysel iz öngörür:

<!--en:26dc9108-->
1. Saf bir `GatedDeltaNet` dizisi, saklanan çift sayısı $n$ durum kapasitesini aştıkça başarım kaybedecek; sabit $d = 32$ genişliğinde katman başına durum elemanlarını dört katına çıkarmak ise ($8 \times 4^2 = 128$ değerinden $2 \times 16^2 = 512$ değerine) bu düşüşü yaklaşık $4\times$ daha yüksek çift yüklerine kaydıracaktır.

<!--en:58a79148-->
2. İki yinelemeli bloktan yalnızca birini tam nedensel dikkatle (`GA`) değiştirmek kapasite düşüşünü tamamen ortadan kaldıracaktır; çünkü dikkat katmanı önbelleğinde her belirteci korur.

<!--en:cd1044c9-->
## Tek Dikkat Katmanıyla Geri Çağırma

<!--en:df9a25d5-->
### Dört Model

<!--en:4d445b3a-->
Çok sorgulu ilişkisel geri çağırma (`num_keys=128`, `num_values=4`, yükler $n \in \{4, 8, 16, 32, 64\}$) üzerinde iki bloklu dört `d2l.SeqLM` modelini ($d = 32$) sınıyoruz:

<!--en:f339b3bb-->
- **`Gated DeltaNet` (`GG`):** boyutu 4 olan 8 baş (katman başına $128$ durum elemanı);

<!--en:16ef808a-->
- **`Gated DeltaNet, 4x state` (`GG, num_heads=2`):** boyutu 16 olan 2 baş (katman başına $512$ durum elemanı, aynı parametre sayısı);

<!--en:febf868e-->
- **`attention` (`AA`):** $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ üzerinde aynı 4 genişlikli derinlik bazlı nedensel evrişime sahip ve konumsal kodlama içermeyen (`rope=False`) 2 başlı nedensel dikkat (`d2l.AttentionMixer`);

<!--en:5c822ac4-->
- **`hybrid` (`GA`):** blok 1 içinde `GatedDeltaNet` ve ardından blok 2 içinde `AttentionMixer`.

<!--en:214b301b-->
### Geri Çağırma Taraması

<!--en:dfe57736-->
`d2l.train_recall` ile her mimariyi iki rastgele tohumla 2000 güncelleme boyunca eğitiyor ve çift yükleri genelinde doğruluğu değerlendiriyoruz.

<!--en:04afeb82-->
Şimdi her kolun iki çalıştırması boyunca geri çağırma eğrilerinin ortalamasını alıyor ve doğruluğu saklanan çift sayısı $n \in \{4, 8, 16, 32, 64\}$ değerinin bir fonksiyonu olarak çiziyoruz:

<!--en:a5d956ab-->
Her iki öngörü de doğrulanır:

<!--en:aa25a4c0-->
1. **`GatedDeltaNet` içinde durum kapasitesi ölçeklenmesi:** Katman başına 128 durum elemanıyla (`GG`) geri çağırma oranı 4 çiftte yaklaşık $1.00$ düzeyinden 32 çiftte $0.6$ ile $0.7$ arasına ve 64 çiftte yaklaşık $0.5$ düzeyine düşer. Durumu katman başına 512 elemana dört kat büyütmek (`Gated DeltaNet, 4x state`), 32 çifte kadar geri çağırma oranını $1.00$ yakınında tutar. 64 çiftte ise çalıştırmaya bağlı olarak yaklaşık $0.8$ ile $1.0$ arasında olmak üzere çiftlerin çoğunu geri çağırır.

<!--en:30b597ae-->
2. **Tek bir dikkat katmanı tam geri çağırmayı geri kazandırır:** Hem `attention` (`AA`) hem de `hybrid` (`GA`), her çalıştırmada 64 çifte kadarki tüm yüklerde $1.00$ geri çağırma oranına ulaşarak :citet:`Waleffe.Byeon.Riach.ea.2024` tarafından bildirilen büyük ölçekli bulguları yansıtır.

<!--en:564d270c-->
### Kısa Evrişim

<!--en:b22823a2-->
Yinelemeli ve dikkat tabanlı karıştırıcılarımızın önüne neden 4 genişlikli derinlik bazlı bir nedensel evrişim ekledik? İlişkisel geri çağırmada her değer, $t - 1$ belirtecindeki anahtarının hemen *ardından* $t$ belirtecinde gelir. Yerel belirteç karıştırması olmadan (`conv_width=1`), $t$ adımındaki tek bir matris durumlu katman yalnızca değer belirtecini görür ve onu bir önceki anahtar belirtecine bağlayamaz. `GG` içinde `conv_width=1` ayarlayarak evrişimi çıkarıp etkisini inceleyelim:

<!--en:667dd67d-->
4 genişlikli nedensel evrişimi kaldırmak her bir yükte geri çağırma başarımını düşürür (yaklaşık $10$ ile $35$ yüzde puanı arasında düşürerek 4 çiftlik geri çağırmayı bile $0.8$ ile $0.9$ arasına indirir).

<!--en:a2021b28-->
## Eşit Boyutta Dil Modelleme

<!--en:13387905-->
Saf `GatedDeltaNet` (`GGGG`), 3'e 1 oranlı bir melez (`GGGA`) ve saf nedensel `attention` (`AAAA`), bayt düzeyindeki WikiText-103 kıyaslamamızda (`d2l.SeqLM`, $d = 256$ genişliğinde 4 blok) nasıl karşılaştırılır? Bu soruyu iki kez soruyoruz: önce bu bölüm boyunca kullanılan 128 baytlık pencerelerde, ardından daha uzun bir bağlamın sabit durumu büyüyen önbellekten ayırıp ayırmadığını görmek için 1024 baytlık pencerelerde. Bir model uzak bağlamı kullanmayı eğitimin geç aşamalarında öğrendiğinden, her iki seferde de önceki bölümlerdeki 1000 adım yerine 8000 adım boyunca eğitim yapıyoruz. Dolayısıyla aşağıdaki kayıplar önceki metin tablolarındakilerden daha düşüktür ve onlarla doğrudan karşılaştırılamaz.

<!--en:ce088511-->
### Kısa Pencereler

<!--en:48587b4d-->
Önce 128 baytlık `WikiText103` veri kümesini yüklüyoruz:

<!--en:e4be558e-->
Karşılaştırmanın adil olması için bir kola daha ihtiyacı vardır. Mamba, geçitli doğrusal dikkat ve Gated DeltaNet modellerinin tümü yinelemelerinden önce komşu belirteçleri 4 genişlikli bir nedensel evrişimle karıştırırken, metin karşılaştırmalarımızdaki dikkat karıştırıcısında böyle bir evrişim yoktu. Dolayısıyla `GatedDeltaNet` modelinin `attention` karşısındaki üstünlüğü bellekten ziyade evrişimden kaynaklanıyor olabilir. Geri çağırma deneyinde yaptığımız gibi dördüncü bir kolda dikkat mekanizmasına da aynı evrişimi veriyoruz.

<!--en:52d2eb8f-->
Bu amaçla `text_model(layout, d)` fonksiyonu, karıştırıcıları
`'G'` (`GatedDeltaNet`, 4 baş),
`'A'` (`AttentionMixer`, 8 baş),
`'C'` (4 genişlikli nedensel evrişimin arkasındaki aynı dikkat) ve
`'R'` (aşağıdaki daha uzun pencereler için bir `GRU`) harflerinden oluşan dört harfli bir `layout` dizgesini izleyen 4 bloklu bir `d2l.SeqLM` kurar:

<!--en:d3490b2b-->
`d2l.text_table` aracılığıyla $d = 256$ genişliğinde
`'GGGG'`,
`'GGGA'`,
`'AAAA'` ve
`'CCCC'` modellerinin her birini 8000 adım boyunca ikişer çalıştırmayla eğitiyoruz:

<!--en:83039a31-->
128 baytlık pencerelerde dört koldan üçü birbirine yakın tamamlar: `Gated DeltaNet` bayt başına yaklaşık $1.16$ nat düzeyinde, `GGGA` melezi ve evrişimli dikkat ise yaklaşık $1.15$ düzeyindedir. Yalnızca evrişimsiz `attention` yaklaşık $0.03$ geride, $1.18$ düzeyinde ayrılır. Bu uzunlukta kayba yerel sözdizimi baskındır: bir pencerenin ilk 16 baytından sonra kayıp neredeyse hiç değişmez (:numref:`subsec_deep-rnn`); bu nedenle tablo çoğunlukla bir karıştırıcının komşu baytları ne kadar iyi birleştirdiğini ölçer.

<!--en:43b6a5d3-->
Böylece yalın dikkatin tüm açığını evrişim açıklar. Evrişim eklendiğinde dikkat, melez modelle aynı düzeye gelir. Her ikisi de `Gated DeltaNet` modelinin en fazla $0.01$ önündedir; bu da aynı kolun iki çalıştırmasını birbirinden ayıran fark kadar olduğundan buradan bir sıralama çıkarmıyoruz. Kısa pencerelerde ne matris belleğin ne de önbelleğin yerel karıştırmanın açıklamadığı bir üstünlüğü vardır ve melez modelin tek dikkat katmanı ölçebildiğimiz hiçbir ek katkı sağlamaz. Bu katman, uzun menzilli tam aramanın gerektiği yerlerde önem kazanır (Alıştırma :exref:`ex_hybrids-recall-in-text`). Peki pencereler yeterince uzadığında gerçek metin üzerinde önemli hale gelir mi?

<!--en:d343be28-->
### Uzun Pencereler

<!--en:ebd23841-->
128 baytlık pencereler, sabit bir durumun büyüyen bir önbellek karşısında ne kaybettiğini ya da bir vektör durumunun matris bellek karşısında ne kaybettiğini gösteremez. Bu nedenle 1024 baytlık pencereler üzerinde dört karıştırıcı eğitiyoruz: bir `GRU` dizisi
(`'RRRR'`), `Gated DeltaNet`, `GGGA` melezi ve evrişimli dikkat. Yığın boyutu 64 değerinden 8 değerine düşürülür; böylece her adım yine aynı sayıda bayt ve 8000 adım aynı miktarda metin görür.

<!--en:70047655-->
Bir pencere üzerindeki ortalama, her modelin pencerenin neresinde kazanç sağladığını gizler. Tüm bağlamını kullanan bir model konum büyüdükçe iyileşmeyi sürdürürken, yalnızca yakın baytları özetleyen bir model erken aşamada iyileşmeyi durdurur. İkisini ayırt etmek için, iki çalıştırmanın doğrulama kaybını 16–31 baytlarından 512–1023 baytlarına kadar uzunluğu ikiye katlanan $[a, 2a)$ konum bantları üzerinde ortalıyoruz:

<!--en:1ca8c683-->
Daha uzun pencereler, her iki uzunlukta da eğittiğimiz tüm modellere yardımcı olur. 128 baytlık pencerelerdeki $1.16$ ve $1.15$ değerlerine karşılık, `Gated DeltaNet` $1.11$ ile $1.12$ arasında ve melez model $1.07$ ile $1.08$ arasında tamamlar. Evrişimli dikkat çoğu çalıştırmada yaklaşık $1.07$ düzeyinde biter. Aşağıda açıklayacağımız bir nedenden ötürü beş çalıştırmadan yaklaşık biri bunun yerine $1.12$ yakınında biter. `GRU` $1.09$ değerine ulaşır. Pencereyi tek başına adım adım işlediği için, bir sonraki en yavaş kolun adım başına süresinin yaklaşık iki katı veya daha fazlasıyla açık ara en yavaş koldur.

<!--en:481c9327-->
Kısa pencerelerde başa baş olan üç kol artık aynı düzeyde değildir ve tablonun sütunları nerede ayrıldıklarını gösterir. Bir pencerenin ilk 128 baytından son 512 baytına kadar `GRU` kaybı yaklaşık $0.07$, `Gated DeltaNet` kaybı ise yaklaşık $0.08$ düşer. Melez model yaklaşık $0.13$, dikkat ise çoğu çalıştırmada yaklaşık $0.16$ kazanır. Grafik bu kazancın yerini daha yakından belirler. 127. bayta kadar sabit durumlar yerini korur: `GRU` her bantta en düşüktür, dikkat ilk bantlarda en yüksektir ve melez model saf `Gated DeltaNet` modelinden ayırt edilemez. 128. baytın ötesinde `GRU` ve `Gated DeltaNet` çok az ek kazanç sağlar; son banda kadar bu kazanç yaklaşık $0.03$ düzeyindedir. Melez model düşmeye devam eder. 128. baytta `Gated DeltaNet` modelini geride bırakır ve 256. bayttan itibaren `GRU` modelinin de altına iner. 512–1023 baytlarında `Gated DeltaNet` modelinin yaklaşık $0.05$, `GRU` modelinin ise yaklaşık $0.02$ önündedir. Tüm bu üstünlük dördüncü bloğundaki tek dikkat katmanından gelir.

<!--en:7de36247-->
Her çalıştırmada olmasa da en fazla düşüşü dikkat gösterir. Çoğu çalıştırmada bayt 512–1,023, yani son bant üzerinde $1.03$ ile $1.04$ arasında tamamlayarak melez modelin yaklaşık $0.02$ önüne geçer ve dört modelin en iyisi olur. Beş çalıştırmadan yaklaşık biri geride kalır. Genel olarak $1.12$ civarında ve son bantta yaklaşık $1.10$ düzeyinde tamamlar; yani `Gated DeltaNet` modelinden daha iyi değildir. Grafik tablodaki iki çalıştırmanın ortalamasını gösterdiğinden, bunlardan biri böyle bir çalıştırma olduğunda dikkat eğrisi melez modelin altında değil üstünde biter.

<!--en:4d86a6c5-->
İki çalıştırma türü tek bir olayla birbirinden ayrılır. İlk yaklaşık bin adım boyunca tüm çalıştırmalar aynı eğitim kaybını izler. Çoğu çalıştırmada kayıp daha sonra 1000 ile 5000 arasındaki bir adımda aniden yaklaşık $0.05$ düşer. Geride kalan bir çalıştırma ise düzgün biçimde azalır ve bu düşüşü hiç göstermez. Söz konusu düşüş, dikkatin kopyalamayı öğrendiği andır. Metin kendini tekrar eder: bir ad, bir tarih veya bir ifade çoğu zaman bir kilobayt içinde yeniden geçer. Az önce okuduğu baytların daha önceki geçişini bulan ve orada onları izleyen baytı tahmin eden bir model bu tür her tekrarda kazanç sağlar. :citet:`Olsson.Elhage.Nanda.ea.2022` bu devreyi *tümevarım başı* (induction head) olarak adlandırır; bununla :numref:`sec_what-attention-computes` içinde karşılaşmıştık. Bunu doğrudan sınayabiliriz. Aynı 512 baytlık parçayı iki kez içeren pencerelerde, düşüşünü yaşamış bir çalıştırma ikinci kopyayı birincinin kaybının $0.6$ ile $0.8$ katı arasında tahmin eder. Geride kalan bir çalıştırma ise tüm 8000 adım boyunca her iki kopyayı da neredeyse aynı kayıpla tahmin eder. Bir pencerenin kopyalanacak pek bir şeyin bulunmadığı ilk 128 baytında bu iki çalıştırma türü birbirinden ayırt edilemez.

<!--en:4ae70aed-->
Geride kalan bir çalıştırma kararsız değildir. Kaybı ıraksamaz ve gradyanları diğer çalıştırmalarınki kadar büyüktür. Yalnızca geç kalmıştır. Devrenin oluştuğu adım rastgele tohuma göre değişir ve kosinüs çizelgesi yaklaşık adım 6,000, yani son çeyrek sonrasında çok az öğrenme oranı bıraktığından, o ana kadar devreyi oluşturmamış bir çalıştırma bunu hiç oluşturamaz. Kısa evrişim geri çağırma görevinde olduğu gibi burada da yardımcı olur: evrişim olmadan çoğu çalıştırma 5000. adıma kadar hiçbir düşüş göstermez. Başka öğrenme oranları, ağırlık sönümsüz eğitim ve farklı sayıda dikkat başı da denedik. Kaçırmalar bir durumda seyrekleşti ama hiçbirinde tamamen kaybolmadı. Ağın tek başına pek işe yaramayan parçalardan bir devre kurması gerektiğinde bu tür ani düşüşler olağandır ve iki mimariyi sıralamadan önce birden fazla tohumla eğitim yapmak için iyi bir nedendir.

<!--en:eafdd120-->
Öyleyse uzun bir bağlam ve yeterli eğitimle metin, geri çağırma görevinin gösterdiği olgunun daha yumuşak bir biçimini sergiler. Uzak baytlardan en çok büyüyen önbellek yararlanır, üç yinelemeli katman arasındaki tek bir dikkat katmanı bu kazancın önemli bir bölümünü geri kazanır ve tek başına sabit durum en az kazancı sağlar. 128 baytlık pencerelerde kullanılacak uzak bayt yoktur; kısa pencereli tablonun bunu gösterememesinin nedeni budur.

<!--en:2f913eb3-->
## Çıkarım Belleği

<!--en:e1f1db72-->
Otoregresif üretim sırasında dizi başına bellek hem en büyük sunum yığın boyutunu hem de bellek bant genişliğiyle sınırlı kod çözme hızını belirler:

<!--en:15134214-->
- **Gruplanmış sorgulu dikkat katmanı** (16 bitlik kayan noktalı sayılarda boyutu $d_\textrm{head} = 128$ olan $n_\textrm{kv} = 8$ anahtar-değer başı): *belirteç başına* $2 \times n_\textrm{kv} \times d_\textrm{head} \times 2 = 4\textrm{ KB}$ saklar ve $T = 128\textrm{K}$ belirteçte katman başına $512\textrm{ MB}$ büyüklüğüne ulaşır.

<!--en:430070c6-->
- **Yinelemeli / matris durumlu katman** (örneğin 16 bitlik kayan noktalı sayılarda $8{,}192$ kanallı ve $128$ durum boyutlu, $4{,}096$ genişliğindeki Mamba-2): *bağlam uzunluğundan bağımsız olarak* sabit $8{,}192 \times 128 \times 2 = 2\textrm{ MB}$ saklar (yalnızca $512$ belirteç sonra dikkat katmanının KV önbelleği tarafından geçilir).

<!--en:b79cac3d-->
Melez bir mimaride yalnızca dikkat katmanları büyüyen bir KV önbelleği biriktirir (:numref:`fig_hy-cache`). 4 dikkat katmanına sahip 32 katmanlı bir model (Jamba :cite:`Lieber.Lenz.Bata.ea.2024` mimarisindeki gibi 8 katmanda 1), 256K belirteçlik önbelleği $32\textrm{ GB}$ düzeyinden $4\textrm{ GB}$ düzeyine indirirken, Qwen3-Next :cite:`Qwen.Team.2025` ve Kimi Linear :cite:`Kimi.Team.2025b` gibi 3'e 1 oranlı Gated DeltaNet melezleri KV önbelleğini $4\times$ küçültür.

<!--en:13c29e5e-->
![Gruplanmış sorgulu dikkat (boyutu 128 olan 8 anahtar-değer başı) ve Mamba-2 boyutlu yinelemeli durumlara sahip 32 katmanlı bir model için 16 bitlik sayılarda bağlam uzunluğuna karşı üretim sırasında dizi başına tutulan bellek. Bir Transformer önbelleği 256K belirteçte 32 GB düzeyine ulaşır; tamamen yinelemeli bir model her uzunlukta 64 MB düzeyinde kalır; 4 dikkat katmanlı bir melez ise Transformer önbelleğinin sekizde birini tutar.](../img/mdl-modernrnn-hybrid-cache.svg)

<!--en:a459749c-->
## Bölümdeki Belleklerin Karşılaştırılması

<!--en:26f760e5-->
:numref:`tab_hy-memories`, bu bölümde kurulan her dizi karıştırıcısını nedensel dikkat ve melez modelle birlikte karşılaştırır ($d$ model genişliğini, $N$ durum boyutunu, $H = 2d$ Mamba'daki genişletilmiş kanalları, $h$ baş sayısını ve $T$ dizi uzunluğunu gösterir).

<!--en:2a9162ec-->
:Bu bölümün bellekleri. Metin: bayt düzeyinde WikiText-103 üzerinde bayt başına nat cinsinden doğrulama kaybı, 128 baytlık pencereler, model başına iki çalıştırma; parametre sayıları parantez içindedir. Bu bölümdeki modeller 8000 adım boyunca, diğerleri ise 1,000, yani bin adım boyunca eğitildi; dolayısıyla yalnızca aynı adım sayısına sahip kayıplar karşılaştırılabilir. 8000 adımdan sonra 1024 baytlık pencerelerde evrişimli dikkat çoğu çalıştırmada melez modelin, GRU'nun ve Gated DeltaNet'in önünde yer alır.

<!--en:a5ea812f-->
| Bellek | Üretimde katman başına durum | Eğitim | Yapay görev | Metin |

<!--en:88b2912a-->
| LSTM, GRU | $2d$, $d$ | adım adım ardışık | bire yakın başlayan geçitler bir simgeyi 200 adım korur; yarımda başlatıldığında 50 adıma kalmadan kaybeder | 1.29 ile 1.30 arası (4.3 M, 3.8 M) |

<!--en:0ae789be-->
| minGRU | $d$ | tarama | 100 adımdan sonra şans düzeyinde; S4D zaman ölçekleriyle 1000 adımdan sonra geri çağırır | 1.34 ile 1.35 arası (2.8 M) |

<!--en:25e70d9e-->
| S4D | $dN$ | evrişim veya tarama | 1000 adımdan sonra geri çağırır; seçici kopyalamada en fazla beşte bir | eğitilmedi |

<!--en:9a79917b-->
| Mamba | $HN$ | tarama | seçici kopyalamada 0.98 veya üzeri | 1.30 (4.0 M) |

<!--en:c50f8233-->
| geçitli doğrusal dikkat | $d^2/h$ | parçalar | 128 elemanla 64 çiftin yaklaşık yarısı, 512 elemanla daha fazlası | eğitilmedi |

<!--en:b595eddd-->
| Gated DeltaNet | $d^2/h$ | üçgensel çözümlü parçalar | üzerine yeniden yazılan anahtarların 0.95 veya fazlası, geçitli doğrusal dikkatin yaklaşık 0.9 değerine karşılık | 8000 adımdan sonra 1.16 (3.6 M) |

<!--en:d7787a68-->
| dikkat | $2dT$ | tüm konumlar üzerinde kaynaştırılmış dikkat | her yükte her çift | 1.38 ile 1.39 arası; 8000 adımdan sonra 1.18 ve 4 genişlikli evrişimle 1.15 (3.3 M) |

<!--en:932de43b-->
| melez | yinelemeli durumlar artı dikkat katmanı başına $2dT$ | her ikisi | iki bloktan birinde dikkatle her çift | 8000 adımdan sonra 1.15 (3.5 M) |

<!--en:4dd42c83-->
Sütunlar boyunca okumak tasarım ödünleşimlerini özetler:

<!--en:bf16ff18-->
- Keyfi geçmiş belirteçlerin tam aramasının gerekmediği **düşük güçlü akış veya sürekli duyarga/ses işleme** için klasik geçitli yinelemeler veya seçici SSM'ler tıkız $O(1)$ durumlu işleme sağlar.

<!--en:b787eadd-->
- **Uzun bağlamlı temel modeller** için parça-paralel delta kuralı matris yinelemelerini (`GatedDeltaNet`) veya seçici SSM'leri (`Mamba-2`) küçük bir oranda tam dikkat katmanıyla ($1{:}3$ ile $1{:}7$ arası) nöbetleşe dizmek; paralel doğrusal zamanlı eğitimi, $4\times$–$8\times$ daha küçük çıkarım KV önbelleklerini ve içerik adreslenebilir tam geri çağırmayı bir araya getirir.

<!--en:30ac03ff-->
## Özet

<!--en:ca8a0f99-->
Her biri $b$ bitlik $M$ sayıdan oluşan sabit boyutlu bir durum en fazla $2^{Mb}$ geçmişi ayırt edebilir ($V$ sözcük dağarcığından $k$ belirteci geri çağırmak için $Mb \ge k \log_2 V$). Matris durumlu katmanlarda kapasite daha da erken bir aşamada geometri tarafından kısıtlanır: Welch sınırına göre, $\mathbb{R}^{d_k}$ içindeki $m > d_k$ birim anahtarın ortalama karesel örtüşmesi en az $(m - d_k)/(d_k(m - 1))$ olmak zorundadır; bu da hem toplamsal hem de delta kuralı güncellemeleri altında anahtarlar arası girişime yol açar. Çok sorgulu ilişkisel geri çağırmada saf bir `GatedDeltaNet` modeli çift sayısı durum elemanlarını aştığında başarım kaybederken, durum elemanlarını dört katına çıkarmak kapasiteyi orantılı olarak ölçekler ve tek bir yinelemeli bloğu tam dikkatle değiştirmek (`GA`) tüm yüklerde $100\%$ geri çağırmayı geri kazandırır. Bitişik anahtar ve değer belirteçlerinin tek bir katman içinde bağlanabilmesi için karıştırıcının önündeki 4 genişlikli nedensel evrişim vazgeçilmezdir. Bayt düzeyindeki metinde farklar daha küçüktür ve pencere uzunluğuna bağlıdır. 128 baytlık pencerelerde `Gated DeltaNet`, melez model ve evrişimli dikkat 8000 adımdan sonra bayt başına yaklaşık $0.01$ nat fark içinde tamamlar; yalın dikkatin yaklaşık $0.03$ olan açığı aynı evrişime kavuştuğunda ortadan kalkar. 1024 baytlık pencerelerde modeller 128. baytın ötesinde ayrılır: çoğu çalıştırmada uzak bağlamdan en çok dikkat yararlanır, onu melez model izler ve saf `Gated DeltaNet` en az kazancı sağlar. Üretim sırasında melez modelin yalnızca dikkat katmanları büyüyen bir KV önbelleği gerektirir ve çıkarım önbellek belleğini dikkat katmanlarının oranıyla doğru orantılı olarak küçültür.

<!--en:2294243a-->
## Alıştırmalar

<!--en:4cd5dd58-->
1. **Sayma sınırı.** Bir model $V$ boyutlu bir sözcük dağarcığından $k$ belirteçlik bir dizgeyi okur ve ardından onu yeniden üretmek zorundadır.
    1. Okuma ile yazma arasındaki durumu $b$ bitlik $M$ sayıdan oluşan ve çıktısı bu durumun gerekirci bir fonksiyonu olan bir model için :eqref:`eq_hy-counting` eşitsizliğini ispatlayın.
    1. Bunun yerine, dizge tekdüze çekildiğinde modelin en fazla $\epsilon$ olasılıkla yanlış bir dizge üretebileceğini varsayın. $Mb \ge k \log_2 V + \log_2(1 - \epsilon)$ olduğunu gösterin. (İpucu: her durumun doğru biçimde kodunu çözebildiği dizgeleri sayın.)
    1. 16 bitlik sayılarda her biri 2 MB büyüklüğünde 48 Mamba-2 durum katmanına sahip bir model, 50 000 sözcüklük bir dağarcıktan en fazla kaç belirteci kopyalayabilir? Uygulamada bu boyuttaki hiçbir model neden bu sınıra yaklaşamaz?

<!--en:5b29ceba-->
1. **Çok sayıda kullanıcı için bellek.** 80 GB belleğe sahip bir GPU, belleğinin 16 GB kadarı ağırlıklara ayrıldıktan sonra :numref:`fig_hy-cache` içindeki önbellek boyutlarına sahip 32 katmanlı bir modele hizmet verir.
    1. GPU; Transformer, 4 dikkat katmanlı melez model ve yinelemeli model ile aynı anda 128K belirteçlik kaç diziye hizmet verebilir?
    1. Daha az anahtar-değer başına sahip gruplanmış sorgulu dikkat ve önbellek için 8 bitlik sayılar kullanmak önbelleği ayrı ayrı yarıya indirir. Her ikisini de Transformer ve melez modele uygulayın ve sayımı tekrarlayın. Bu iki değişiklikten hangisi melez modelin yinelemeli durumlarını da küçültebilir ve her iki değişiklikten sonra bu durumlar melez modelin belleğinin ne kadarlık payını alır?

<!--en:f1e0b0a0-->
1. **Örtüşme ve eğitim.**
    1. Eğitim, bir başın anahtarlarını rastgele anahtarlardan ne kadar daha iyi yapabilir? :eqref:`eq_hy-welch` sınırını rastgele birim anahtarların ortalama karesel örtüşmesi olan $1/d_k$ değerine bölün ve 4, 8, 16 ve 32 boyutlarındaki 64 anahtar için oranı hesaplayın. Bu başların hangilerinde eğitilmiş anahtarlar rastgele olanlardan açıkça daha iyi olabilir?
    1. [code] Taramadaki küçük Gated DeltaNet modelini 4000 ve 8000 güncellemeyle eğitin (`d2l.train_recall` içindeki `num_updates`). 32 ve 64 çiftteki geri çağırma oranı melez modelinkine yaklaşır mı? Yanıt, küçük modelin eğitim eksikliği mi yoksa kapasite eksikliği mi çektiği konusunda ne söyler?
    1. [code] Anahtarları olası 64 ve 512 anahtar arasından çekin (`recall_model` sözcük dağarcığı eşleşecek biçimde değiştirilmiş `num_keys`). Bir dizi yine en fazla 64 çift saklar. Olası anahtarların sayısı geri çağırma oranını neden değiştirebilir?

<!--en:98942848-->
1. [code] **Dikkat nerede ve ne kadar olmalı?**
    1. Dikkat katmanı ilk blokta yer alan `AG` melezini eğitin ve geri çağırma başarımını `GA` ile karşılaştırın. Dikkat katmanının konumu önemli midir? Her anahtarı kendisini izleyen değerle hangi katmanın bir araya getirebileceğini düşünün.
    1. Aynı genişlikte dört bloklu `GGGG`, `GGGA` ve `GAGA` modellerini eğitin. İki ek yinelemeli katman geri çağırma eğrisini katman başına dört kat durumun taşıdığı kadar ileri taşır mı ve dört katman arasındaki tek bir dikkat katmanı yine her çifti geri çağırır mı?

<!--en:4eaa1cad-->
1. [code] **Metinde geri çağırma.** Bayt düzeyindeki WikiText-103 doğrulama pencerelerinde, baytı aynı pencerede daha önce geçmiş en az sekiz baytlık bir dizgeyi tamamlayan konumları işaretleyin.
   :exlabel:`ex_hybrids-recall-in-text`
    1. Eğitilmiş Gated DeltaNet, melez ve dikkat modellerinin (`trained`) işaretli konumlardaki ve diğer tüm konumlardaki kaybını karşılaştırın. Dikkatin geri çağırmadaki üstünlüğü metnin kendini tekrar ettiği yerlerde ortaya çıkar mı?
    1. 512 baytlık pencerelerle tekrarlayın (adım başına daha az pencereyle `num_steps=512`). İşaretli konumların payı ve bununla birlikte modeller arasındaki fark nasıl değişir?

<!--en:4e181a9c-->
1. [code] **Kopyalama devresinin oluşumunu izleme.** İkinci yarısı ilk yarısını tekrar eden 1024 baytlık doğrulama pencereleri oluşturun. Evrişimli dikkati (`'CCCC'`) sıradan 1024 baytlık pencereler üzerinde eğitin ve her 250 adımda bir eğitim kaybı ile tekrarlı pencerelerin ikinci yarısındaki kaybın ilk yarısındaki kayba oranını kaydedin.
    1. Oran hangi adımda 1 değerinin altına düşer ve eğitim kaybı da aynı adımda düşer mi?
    1. Birkaç farklı rastgele tohumla tekrarlayın. Düşüş adımı ne kadar değişir ve 8000 adım içinde hiç düşüş göstermeyen bir çalıştırma nasıl görünür?

<!--en:8eef31cf-->
[Tartışmalar](https://d2l.discourse.group/t/36785)

<!--en:f2eef1a1-->
Melez mimariler: yinelemeyi küresel dikkatle birleştirme<br>**bilgi ve Welch kapasite sınırları · Gated DeltaNet + dikkat melezleri · yerel evrişim bağlaması · KV önbelleği ölçeklenmesi**

<!--en:2ecef890-->
::: {.slide title="Sabit Boyutlu Her Durum Neden Bağlam İçi Bir Tavana Çarpar?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:72330d61-->
- **Sorgu öncesi sıkıştırma sınırı:** Sabit bir yinelemeli $\mathbf{S}_t$ durumu, hangi $20$ anahtarın sorgulanacağını henüz bilmeden *önce* tüm $64$ istem çiftini sıkıştırmak zorundadır.

<!--en:f385eadb-->
- **Sorgu sonrası dikkat araması:** Tam dikkat, $O(T)$ bellek maliyetiyle tam rastgele erişim için ham KV tablosunu korur.

<!--en:64d6b809-->
- **Melez ilkesi:** Her 3–7 yinelemeli katman arasına 1 seyrek dikkat katmanı serpiştirilir.

<!--en:477dfd88-->
::: {.slide title="Sınır 1: Bilgi Kuramsal Bit Sayma Sınırı"}

<!--en:9225a70c-->
[Güvercin Yuvası Kapasite Sınırı]{.kicker}

<!--en:84e1b112-->
- **Bol ham bit:** 2 katmanlı `GG` modelimiz ($4 \times 4$ boyutlu $8$ baş) **$8{,}192$ `float32` biti** tutarken, dört değerli $64$ yanıt yalnızca **$128$ bit** taşır ($>30\times$ daha küçük).

<!--en:81f3e58b-->
- **Doğrusal cebirsel darboğaz:** Matris bellekler, ham kayan nokta bitlerini tüketmeden çok önce $d_k$ kertesini doyurur.

<!--en:af9ab242-->
::: {.slide title="Sınır 2: Doğrusal Bağımsızlık ve Welch Örtüşme Sınırı"}

<!--en:67ff6741-->
[Geometrik Kapasite Sınırı]{.kicker}

<!--en:43fc1db2-->
- **$d_k$ kerteli Gram açığı:** $\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$ matrisinin izi $m$ ve kertesi $\le d_k$ olduğundan Cauchy–Schwarz eşitsizliği $\|\mathbf{G}\|_F^2 \ge m^2 / d_k$ koşulunu zorunlu kılar.

<!--en:ed7abb7a-->
- **Evrensel doğrusal taban:** *Her* doğrusal $\mathbf{y} = \mathbf{S}\mathbf{q}$ matris okuması (`GLA`, `DeltaNet`, `Longhorn`) için geçerlidir.

<!--en:50d16e95-->
::: {.slide title="Welch Sınırı Eğitilmiş Anahtar Gömmeleri İçin Ne Öngörür?"}

<!--en:76f3550d-->
[Kuramdan Deneye]{.kicker}

<!--en:4e528ce1-->
- **$d_k = 4, m = 64$ değerinde:** Welch alt sınırı ($0.2381$), rastgele örtüşmenin ($1/4 = 0.2500$) **$95.2\%$** kadarıdır ve gradyan inişine çapraz karışmayı azaltmak için neredeyse sıfır alan bırakır.

<!--en:9f7dd6d6-->
- **$d_k = 16, m = 64$ değerinde:** Welch sınırı $5\times$ düşerek **$0.0476$** olur ve sabit $d = 32$ model genişliğinde baş genişliği dört katına çıktığında $4\times$ kapasite sıçraması öngörür.

<!--en:f2fe10a9-->
::: {.slide title="İlişkisel Geri Çağırmada Dört Adet 2 Bloklu Mimari"}

<!--en:9e700cb8-->
[Kontrollü Deney Tasarımı]{.kicker}

<!--en:e9d725ef-->
- **Eşleştirilmiş 2 bloklu dört dizi ($d = 32$):**
  1. `GG` ($4 \times 4 = 128$ kayan noktalı sayı/katman boyutlu $8$ baş).
  2. `GG, 4x state` ($16 \times 16 = 512$ kayan noktalı sayı/katman boyutlu $2$ baş, aynı parametre sayısı).
  3. `AA` ($2$ tam nedensel dikkat katmanı).
  4. `GA` melezi (`GatedDeltaNet` $\to$ `Attention`, $50\%$ KV önbelleği).

<!--en:de42743a-->
::: {.slide title="Çok Sorgulu İlişkisel Geri Çağırma: 4 ile 64 Arası Anahtar–Değer Çifti"}

<!--en:64d6cfe8-->
[Geri Çağırma Taraması Sonuçları]{.kicker}

<!--en:a2c88975-->
İki eğitim çalıştırması boyunca ortalama geri çağırma ($n \in \{4, 8, 16, 32, 64\}$ çift yükleri arasında döngü yapan $2{,}000$ AdamW güncellemesi; şans düzeyi $= 0.25$):

<!--en:6b690235-->
::: {.slide title="1 Dikkat Katmanı Tavanı Kaldırır; 4x Durum İse Kaydırır"}

<!--en:c77cc3d1-->
[Geri Çağırma Taramasını Yorumlama]{.kicker}

<!--en:82085b9d-->
- **4× durum ölçeklenmesi (`GG` ile `GG, 4x state` karşılaştırması):** Baş elemanlarını katman başına $128$ değerinden $512$ kayan noktalı sayıya dört kat büyütmek, eşit parametre sayısında 64 çiftlik geri çağırmayı **$\approx 0.5$ düzeyinden $0.8$ ile $1.0$ arasına** çıkarır.

<!--en:402264f7-->
- **Kısa evrişim neden önemlidir:** Bitişik $(k_i, v_i)$ belirteçleri, $t$ adımındaki $\mathbf{v}_t \mathbf{k}_t^\top$ dış çarpımının her iki belirteci birbirine bağlayabilmesi için 4 genişlikli nedensel evrişim gerektirir.

<!--en:7a04e18f-->
::: {.slide title="4 Genişlikli Nedensel Evrişim Neden Vazgeçilmezdir?"}

<!--en:6a14c4c2-->
[Yerel Belirteç Bağlama Çıkarma Deneyi]{.kicker}

<!--en:72ec7701-->
`conv_width=1` ayarlayarak `GatedDeltaNet` önündeki $4$ genişlikli derinlik bazlı nedensel evrişimi kaldırırsak ne olur?

<!--en:f7fcc268-->
- **`conv_width=1` neden $4$ çiftte bile başarısız olur:** Dizi biçimimizde $k_i$ anahtar belirteci $t - 1$ adımında, onun $v_i$ değer belirteci ise $t$ adımında gelir. Yerel alıcı alan karıştırması olmadan (`conv_width=1`), $t$ adımının $(\mathbf{k}_t, \mathbf{v}_t)$ doğrusal izdüşümleri yalnızca $v_i$ değer belirtecini görür ve tek bir katman içinde onu bir önceki $k_i$ anahtar belirtecine bağlayamaz.

<!--en:fd076d67-->
- **4 genişlikli nedensel evrişim bitişik belirteçler arasında köprü kurar:** Ardışık $4$ adımı $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ içine karıştırmak, $t$ adımının tek bir dış çarpım yazmasında $t-1$ konumundan $\mathbf{k}_t$ ve $t$ konumundan $\mathbf{v}_t$ çıkarmasını sağlar.

<!--en:cf8d94f5-->
::: {.slide title="WikiText-103 Baytları: GGGG, GGGA Melezi ve Dikkat"}

<!--en:a94e4287-->
[Dil Modelleme Kıyaslaması]{.kicker}

<!--en:29631af3-->
$8{,}000$ adım boyunca eğitilen 128 baytlık WikiText-103 pencereleri üzerinde 4 bloklu, 256 genişlikli `Gated DeltaNet` (`GGGG`), 3'e 1 oranlı `hybrid` (`GGGA`, blok 4 içinde dikkat), saf nedensel `attention` (`AAAA`) ve aynı 4 genişlikli nedensel evrişimin arkasındaki dikkat (`CCCC`) modellerinin karşılaştırılması:

<!--en:9802655d-->
::: {.slide title="1024 Baytlık Pencerelerde Konuma Göre Kayıp"}

<!--en:57295c4b-->
[Daha Uzun Bağlam Bellekleri Ayırır]{.kicker}

<!--en:d236f68a-->
- **Kurulum:** $8{,}000$ adım boyunca $8 \times 1{,}024$ baytlık pencere yığını (adım başına aynı bayt sayısı), $[a, 2a)$ konum bandına göre iki çalıştırma üzerinden ortalanmış.

<!--en:5929cb61-->
- **Sabit durumlar düzleşir:** `GRU` $127$. bayta kadar öndedir; ancak hem `GRU` hem de `GGGG` $128$. bayttan sonra yalnızca $\approx 0.03$ kazanır.

<!--en:c923c49f-->
- **Melez model düşmeye devam eder:** Başta `GGGG` ile eşleşir, ardından $512$–$1{,}023$ baytlarında onun $\approx 0.05$ ve `GRU` modelinin $\approx 0.02$ önüne geçer.

<!--en:ad38d092-->
- **Dikkat:** Bir tümevarım başı oluştuğunda son bantta $1.03$–$1.04$ düzeyine ulaşır (yaklaşık 5 çalıştırmadan 1'i $1.10$ yakınında takılarak ortalamayı yükseltir).

<!--en:f1f12e79-->
::: {.slide title="Tuzak: Kısa Pencere Kaybı Erişim Açıklarını Gizler"}

<!--en:18254037-->
[Kıyaslama İçgörüsü]{.kicker}

<!--en:7f1ade24-->
- **Kısa pencere kaybı (`T = 128`, $8{,}000$ adım):** `GGGG` ($\approx 1.16$ nat/bayt), `GGGA` ve evrişimli dikkat (her ikisi de $\approx 1.15$) birlikte tamamlar; yalın `AAAA` yalnızca yerel karıştırma eksikliğinden ötürü $1.18$ düzeyinde geride kalır. Kayıp 16. bayttan sonra neredeyse hiç değişmez ve geri çağırma hakkında hiçbir şey söylemez.

<!--en:f8393b56-->
- **Uzun menzilli geri çağırma (`m = 64` çift, 2 blok):** `GG` ($d_k = 4$) $\approx 50\%$ düzeyinde doyuma ulaşırken, `GA` melezi **$100\%$ geri çağırma** başarır. $1{,}024$ baytlık pencerelerde 3:1 oranlı `GGGA` (**$1.07$–$1.08$ nat/bayt**), KV önbelleğinin yalnızca $25\%$ kadarıyla `GGGG` ($1.11$–$1.12$) modelinin önüne geçer.

<!--en:0b21d20b-->
::: {.slide title="Çıkarım Belleği Ölçeklenmesi: GQA Önbelleği ve Sabit Durum"}

<!--en:b3ae404e-->
[Sunum ve Üretim Ayak İzi]{.kicker}

<!--en:a571b209-->
Büyük ölçekte otoregresif kod çözme sırasında ($16$ bitlik `float16` / `bfloat16`), dizi başına bellek en büyük yığın boyutunu ve bellek bant genişliği gecikmesini belirler:

<!--en:7970f877-->
| Katman türü (genişlik $d = 4{,}096$, $16$ bitlik kayan noktalı sayılar) | Katman başına bellek formülü | $T = 512$ iken | $T = 128\text{K}$ iken | $T = 256\text{K}$ iken |

<!--en:325f8875-->
| **Gruplanmış sorgulu dikkat ($8$ KV başı $\times 128$)** | $2 \times 8 \times 128 \times 2\text{ B} \times T = 4\text{ KB} \times T$ | $2\text{ MB}$ | **$512\text{ MB}$** | **$1{,}024\text{ MB}$** |

<!--en:8a85ab9d-->
| **Mamba-2 / Gated DeltaNet ($8{,}192 \times 128$ durum)** | $8{,}192 \times 128 \times 2\text{ B} = \mathbf{2\text{ MB}}$ | $2\text{ MB}$ | **$2\text{ MB}$** | **$2\text{ MB}$** |

<!--en:3011f202-->
- **512 belirteçte kesişim:** $T = 128\text{K}$ belirtece gelindiğinde tek bir GQA katmanının KV önbelleği, yinelemeli bir matris durumundan **$256\times$ daha büyüktür** ($512\text{ MB}$ karşısında $2\text{ MB}$).

<!--en:78405c97-->
::: {.slide title="Öncü Melez Mimarilerde KV Önbelleği Tasarrufu"}

<!--en:63291912-->
[32 Katmanlı Bellek Ölçeklenmesi]{.kicker}

<!--en:98786d71-->
- **$256\text{K}$ belirteçte 32 katmanlı Transformer:** *dizi başına* $32 \times 1\text{ GB} = \mathbf{32\text{ GB}}$ KV önbelleği.

<!--en:ef94f472-->
- **8'de 1 melez (Jamba, $4$ dikkat + $28$ Mamba katmanı):** $4 \times 1\text{ GB} + 28 \times 2\text{ MB} \approx \mathbf{4.06\text{ GB}}$ (**$8\times$ azalma**).

<!--en:66a9717b-->
- **4'te 1 melez (Qwen3-Next ve Kimi Linear, 3:1 Gated DeltaNet + dikkat):** Bağlam içi tam erişimi korurken KV önbelleğini **$4\times$** küçültür.

<!--en:2f3fd5d4-->
::: {.slide title="§{num:chap_modern_rnn} Kapsamındaki Dizi Karıştırıcılarının Ana Karşılaştırması (1/2)"}

<!--en:9f67ec88-->
[Mimari Sentez]{.kicker}

<!--en:3a4b938d-->
| Dizi karıştırıcısı | Üretim durumu / katman | Paralel eğitim yöntemi | Temel yapay test sonucu | WikiText-103 ($d=256$) |

<!--en:9e15ea00-->
| **LSTM / GRU (§{sec_lstm})** | $2d$ / $d$ | Ardışık ($T$ adım) | $+5$ koruma geçidi ek girdisiyle $T=200$ geri çağırmada $1.00$ | **$1.29$–$1.30$** ($4.3\text{M}$ / $3.8\text{M}$) |

<!--en:234f6699-->
| **minGRU (§{sec_linear-recurrence})** | $d$ | Birleşmeli tarama | S4D zaman ölçekleriyle $T=1000$ geri çağırmada $1.00$ | $1.34$–$1.35$ ($2.8\text{M}$) |

<!--en:8d6f322e-->
| **S4D (§{sec_ssm})** | $dN$ | FFT evrişimi veya tarama | $T=1000$ sabit gecikmede $1.00$; seçici kopyalamada $\le 0.20$ | yok |

<!--en:b8959ea8-->
| **Mamba (§{sec_mamba})** | $HN$ ($H=2d$) | Tarama + adjoint tarama | $1{,}024$ adımlı seçici kopyalamada **$0.98+$** | **$1.30$** ($4.0\text{M}$) |

<!--en:7b2a412f-->
::: {.slide title="§{num:chap_modern_rnn} Kapsamındaki Dizi Karıştırıcılarının Ana Karşılaştırması (2/2)"}

<!--en:9f67ec88-2-->
[Mimari Sentez]{.kicker}

<!--en:3a4b938d-2-->
| Dizi karıştırıcısı | Üretim durumu / katman | Paralel eğitim yöntemi | Temel yapay test sonucu | WikiText-103 ($d=256$) |

<!--en:70bdef49-->
| **Geçitli doğrusal dikkat (§{sec_matrix-state})** | $d^2 / h$ | Parçalı GEMM + tarama | Geri çağırma $\propto d^2/h$ ölçeklenir; yeniden bağlanan anahtarları üst üste bindirir | yok |

<!--en:c68b89c5-->
| **Gated DeltaNet (§{sec_deltanet})** | $d^2 / h$ | Parçalı çözüm + tarama | Kısa aralıklı yeniden bağlanan anahtarlarda **$0.96+$**; $n \gg d_k$ iken doyuma ulaşır | $8{,}000$ adımda $1.16$ ($3.6\text{M}$) |

<!--en:b23b6c83-->
| **Nedensel dikkat** | $2dT$ | Flash / kaynaştırılmış GEMM | Tüm çift yüklerinde **$1.00$**; $O(T^2)$ hesaplama ve $O(T)$ önbellek | $1.38$–$1.39$; $8{,}000$ adımda $1.18$, evrişimle $1.15$ ($3.3\text{M}$) |

<!--en:bb3f09ac-->
| **Melez (`GA` / `GGGA`, §{sec_hybrids})** | Sabit durumlar + seyrek $2dT$ | Parçalı + dikkat | $4\times$–$8\times$ daha küçük önbellekle tüm çift yüklerinde **$1.00$** | $8{,}000$ adımda $1.15$ ($3.5\text{M}$) |

<!--en:3d44b09b-->
::: {.slide title="Hangi Dizi Mimarisi Ne Zaman Seçilmeli?"}

<!--en:da2e254b-->
[Tasarım İlkeleri]{.kicker}

<!--en:91c3daab-->
- **Sınırsız akış ve uç cihazlar (`Mamba` / `S4D` / `GRU`):** Adım başına kesinlikle sabit $O(1)$ bellek ve gecikme gerektiren ses, robotik ve duyarga akışları için en iyisidir.

<!--en:827315dd-->
- **Uzun bağlamlı temel modeller (3:1 veya 7:1 melez):** Parçalı `GatedDeltaNet` / `Mamba-2` katmanlarını seyrek GQA katmanlarıyla nöbetleşe dizmek hızlı ön doldurma, $4\times$–$8\times$ daha küçük KV önbellekleri ve $100\%$ tam erişim sağlar.

<!--en:448e0ba9-->
::: {.slide title="Kavram Kontrolü: Welch Sınırı ve Melez Bellek"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:8bf0cb0e-->
Şu üç bütünleştirici hesaplamayı yapın:

<!--en:57e6de21-->
1. Welch sınırına göre, boyutu $d_k = 8$ olan bir baştaki $m = 33$ birim anahtar arasında olası en küçük ortalama karesel iç çarpım, rastgele birim anahtarlarla karşılaştırıldığında kaçtır?

<!--en:b94f69bc-->
2. $80\text{ GB}$ belleğe sahip bir GPU, $16\text{ GB}$ model ağırlığını tutar ve çıkarım önbellekleri için $64\text{ GB}$ yer bırakır. $T = 128\text{K}$ belirteçte (GQA katmanı başına $512\text{ MB}$, yinelemeli katman başına $2\text{ MB}$), 32 katmanlı bir Transformer ile $4$ dikkat katmanına sahip 32 katmanlı bir melez model aynı anda kaç adet $128\text{K}$ belirteçlik diziye hizmet verebilir?

<!--en:001c263c-->
3. `conv_width=1` ayarlı 1 katmanlı bir matris bellek, anahtarlar ve değerler ardışık $(t-1, t)$ belirteçlerinde geldiğinde neden başarısız olur?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:02cabb8f-->
1. Welch tabanı: $\frac{33 - 8}{8 \times (33 - 1)} = \frac{25}{256} \approx \mathbf{0.0977}$ (rastgele birim anahtarlar için $1/8 = \mathbf{0.1250}$ değeriyle karşılaştırıldığında).

<!--en:28816659-->
2. **32 katmanlı Transformer:** $32 \times 0.5\text{ GB} = 16\text{ GB/seq} \implies 64 / 16 = \mathbf{4\text{ sequences}}$. **32 katmanlı melez ($4$ dikkat + $28$ yinelemeli):** $4 \times 512\text{ MB} + 28 \times 2\text{ MB} \approx 2.10\text{ GB/seq} \implies \lfloor 64 / 2.10 \rfloor = \mathbf{30\text{ sequences}}$ ($7.5\times$ daha yüksek eşzamanlı sunum).

<!--en:519d77a9-->
3. `conv_width=1` olduğunda $t$ adımındaki $\mathbf{k}_t$ ve $\mathbf{v}_t$ yalnızca değer belirteci olan $x_t$ girdisinin fonksiyonudur; dolayısıyla $\mathbf{v}_t \mathbf{k}_t^\top$ hiçbir zaman $x_{t-1}$ anahtar belirtecini görmez; 4 genişlikli nedensel evrişim $(x_{t-1}, x_t)$ ikilisini aynı adıma karıştırır.

<!--en:dee6e157-->
::: {.slide title="Özet: Melez Mimariler ve Sabit Durum Sınırları"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:4b65ddb8-->
| İlke / bileşen | Matematiksel / mimari sonuç | Uygulamadaki sonucu |

<!--en:dd6ef74c-->
| **Bit sayma sınırı** | $M b \ge k \log_2 V \implies k_{\max} = O(M)$ | Sabit durumlu geri çağırma kapasitesi $T$ bağlam uzunluğundan bağımsızdır |

<!--en:02bb44ae-->
| **Welch örtüşme sınırı** | $m > d_k$ için $\operatorname{mean}_{i \neq j}(\mathbf{k}_i^\top \mathbf{k}_j)^2 \ge \frac{m - d_k}{d_k(m - 1)}$ | Saklanan anahtarlar $d_k$ baş genişliğini aştığında doğrusal matris okuması bozulur |

<!--en:dbca6bfa-->
| **Durum genişliği ölçeklenmesi** | $d_h \times d_h$ boyutlu $h$ baş $d \cdot d_h$ eleman tutar | Sabit $d$ genişliğinde $d_h$ baş boyutunu dört katına çıkarmak çift geri çağırma kapasitesini dört katına çıkarır |

<!--en:1f9b5645-->
| **Kısa nedensel evrişim** | QKV öncesinde 4 genişlikli derinlik bazlı nedensel `Conv1d` | Bitişik anahtar ve değer belirteçlerini tek bir matris yazmasında bağlamak için vazgeçilmezdir |

<!--en:ec37e5bd-->
| **Yineleme–dikkat melezi** | 3:1 veya 7:1 `GatedDeltaNet` / `Mamba-2` + GQA | $128\text{K}$–$256\text{K}$ KV önbelleklerini $4\times$–$8\times$ küçültürken $100\%$ ilişkisel geri çağırmayı geri kazandırır |
