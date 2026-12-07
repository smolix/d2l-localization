<!--en:42004d3c-->
# Metinden Belirteçlere

<!--en:e4bd986c-->
Bu bölümde modellediğimiz dizilerin çoğu metindir; bu da :numref:`sec_sequence` içindeki yapay sayısal seride bulunmayan bir güçlük doğurur: sinir ağları sayı vektörleri üzerinde çalışırken metin ham bir karakter dizgesi olarak gelir. Herhangi bir dil modelini eğitmeden önce bir dizgeyi *belirteçlere* ($x_t$ gözlemleri olarak ele alınan atomik birimlere) nasıl böleceğimize ve her belirteci sayısal bir indise nasıl eşleyeceğimize karar vermemiz gerekir. Görünüşte sıradan olan bu ön işleme tercihinin geniş kapsamlı sonuçları vardır: modelin gömme ve çıktı katmanlarının boyutunu, okuduğu her belgenin dizi uzunluğunu ve hatta aritmetik gibi görevlerin ne kadar zor hale geleceğini belirler. *The Time Machine* metnini tek tek karakterlere bölmek bir modeli yaklaşık 170 000 zaman adımında ilerlemeye zorlar; tam sözcüklere bölmek ise yaklaşık 4600 farklı sözcüğün her biri için bir çıktı sınıfı gerektirirken eğitim sırasında görülmeyen her sözcükte yine kırılır. Bu nedenle her modern dil modeli kendine özgü bir belirteçleyiciyle birlikte sunulur ve belirteçleyiciyi modelin ayrılmaz bir parçası olarak düşünmek en doğrusudur.

<!--en:0cf745c7-->
İşe sözcük dağarcığı boyutu ile dizi uzunluğu arasındaki ödünleşimin zıt uçlarında yer alan karakter düzeyinde ve sözcük düzeyinde belirteçlemeyi karşılaştırarak başlıyoruz. Ardından evrensel bir taban alfabe olarak ham baytlara iniyor ve GPT model ailesinin temelindeki şema olan *bayt çifti kodlaması* (byte pair encoding, BPE) ile doğrudan veriden bir alt sözcük dağarcığı öğreniyoruz :cite:`Sennrich.Haddow.Birch.2015,Radford.Wu.Child.ea.2019`. Sıfırdan gerçekleştirimimiz yalnızca birkaç düzine Python satırından oluşsa da GPT-2'nin üretim belirteçleyicisini belirteç belirteç yeniden üretir.

<!--en:ffe055fe-->
## Veri Kümesini Okuma

<!--en:90bc618b-->
Bu bölüm boyunca temel derlemimiz H. G. Wells'in 30 000 sözcüğü biraz aşan kısa romanı [The Time Machine](http://www.gutenberg.org/ebooks/35) olacaktır. Gerçek dünyadaki ön eğitim derlemleri trilyonlarca belirtece ulaşsa da bu veri kümesi saniyeler içinde belirteçlenebilecek kadar küçük kalırken doğal dilin istatistiksel özelliklerini sergileyecek kadar zengindir. Aşağıdaki `_download` metodu kitabı indirir ve ham metni tek bir dizgeye okur.

<!--en:66eff95e-->
Klasik NLP hatları ham metni sert biçimde normalleştirirdi: noktalama işaretlerini soyar, tüm harfleri küçük harfe çevirir ve temizlenen dizgeyi ancak ondan sonra belirteçlere bölerdi. Aşağıdaki karakter ve sözcük düzeyindeki karşılaştırmalar ile bu hatları hâlâ kullanan sonraki bölümler için burada basit bir normalleştirme adımını koruyoruz. Yine de böylesi bir ön işleme kuşkusuz kabadır: bilgilendirici sinyalleri atar (büyük harf kullanımı "Bill" ile "bill" sözcüklerini birbirinden ayırır) ve hangi karakterlerin önemli olduğuna dair kırılgan varsayımları modele gömer. Buna karşılık bu bölümün ilerleyen kısmında kuracağımız bayt düzeyindeki belirteçleyici hiçbir normalleştirme gerektirmez.

<!--en:01d7b970-->
## Karakterler, Sözcükler ve Baytlar

<!--en:34f9ac63-->
### Karakterler ve Sözcükler

<!--en:a1fe1c54-->
Bir dizi modeli her zaman adımında bir belirteç işlediği için en doğal iki belirteç tercihi tek tek karakterler ve tam sözcüklerdir. Karakterlerden başlayarak her ikisini de inceleyelim.

<!--en:a951d158-->
Boşluklardan bölmek ise sözcük belirteçleri üretir. Her iki şema için de hem *farklı* belirteç türlerinin sayısını (sözcük dağarcığı boyutunu belirler) hem de derlemdeki toplam belirteç sayısını (dizi uzunluğunu belirler) sayıyoruz.

<!--en:0726a1b2-->
Normalleştirilmiş metnimizin karakter düzeyinde belirteçlenmesi yalnızca 27 simge gerektirir ve hiçbir zaman bilinmeyen bir harfle karşılaşmaz; ancak kısa romanı 170 000'den fazla zaman adımına yayarak özne ile yüklem arasındaki uyum gibi her uzun menzilli bağımlılığı onlarca adıma uzanmaya zorlar. Sözcük düzeyinde belirteçleme aynı metni her biri çok daha fazla anlamsal içerik taşıyan yaklaşık beşte biri kadar belirtece sıkıştırır. Ne var ki bu kısa romanda bile sözcüklere bölmek şimdiden binlerce farklı tür üretir ve sözcük dağarcığı derlemle birlikte durmaksızın büyür: her özel ad, dizgi hatası ve çekim eki ("traveller", "travellers", "travelled") çoğu yalnızca bir veya iki kez geçen kendi ayrı elemanını talep eder (:numref:`sec_language-model`). Daha da kötüsü eğitim kümesinde bulunmayan her sözcük test zamanında *sözcük dağarcığı dışı* (out-of-vocabulary, OOV) kalır. :numref:`fig_granularity_spectrum` bu temel ödünleşimi gösterir: sözcük dağarcığını büyütmek ortaya çıkan dizileri kısaltır ve temel tasarım sorusu bu yelpazenin neresinde çalışılacağıdır. Alt sözcük belirteçleyicileri bu çalışma noktasını esnek biçimde seçmemize olanak tanır; bu bölümün geri kalanının büyük kısmı böyle bir belirteçleyici kurmaya ayrılmıştır.

<!--en:1e311f6c-->
![Tek bir ödünleşim eğrisi üzerinde belirteçleme ayrıntı düzeyleri: daha büyük bir sözcük dağarcığı aynı metni daha az belirteçle kodlar. Baytlar hiçbir zaman sözcük dağarcığı dışında kalmaz; sabit bir sözcük listesi ise kalır. Bayt çifti kodlaması bu iki uç arasında aradeğerleme yapar.](../img/mdl-rnn-granularity-spectrum.svg)

<!--en:8f882c15-->
### Belirteçlerden İndislere

<!--en:b40f45a7-->
Alt sözcüklere geçmeden önce kitabın ilerleyen birkaç bölümünün hâlâ kullandığı klasik hattı tamamlayalım. Sinir ağları dizgeler yerine tamsayı indisler üzerinde çalıştığı için karakter ve sözcük hatları, en sıktan en nadire doğru sıralanmış her farklı belirtece bir indis atayan ve görülmeyen belirteçleri ayrılmış bir `<unk>` elemanına eşleyen bir *sözcük dağarcığı* nesnesine dayanır. `min_freq` değerinden daha az geçen nadir belirteçler de sözcük dağarcığını derli toplu tutmak için budanabilir ve aynı şekilde `<unk>` belirtecine döner.

<!--en:98b95586-->
`Vocab` sınıfını sınamak için karakter `tokens` listemiz üzerinde bir sözcük dağarcığı kuruyor, ilk on karakteri tamsayı `indices` değerlerine eşliyor ve `vocab.to_tokens` ile tersine çeviriyoruz.

<!--en:30f6b85e-->
`build` kolaylık metodu bu klasik hattın tamamını (ön işleme, belirteçleme ve indisleme) sözcük dağarcığıyla birlikte tamsayı indislerinden oluşan derlemi döndüren tek bir çağrıda paketler.

<!--en:84fad0b7-->
### Bayt Olarak Metin

<!--en:bfad48b9-->
Karakterler ile sözcükler arasında pürüzsüzce aradeğerleme yapabilmek için önce olası her dizgeyi temsil edebilen bir taban alfabeye ihtiyacımız vardır. Karakterlerin kendisi bu rol için şaşırtıcı biçimde elverişsizdir: Unicode; yazı sistemleri, ayırıcı işaretler, matematiksel simgeler ve emojiler genelinde yaklaşık 150 000 karakter tanımlar; dolayısıyla yalın İngilizcenin dışına çıktığımız anda karakter düzeyindeki bir sözcük dağarcığı küçük olmaktan çıkar. Modern belirteçleyiciler bir basamak daha aşağı iner. Bir bilgisayarda saklanan her dizge sonuçta neredeyse evrensel olarak UTF-8 olmak üzere bir karakter kodlaması altında *baytlardan* oluşan bir dizi olarak temsil edilir. Tek bir bayt yalnızca $2^8 = 256$ değerden birini aldığı için bayt düzeyindeki bir taban sözcük dağarcığı yalnızca 256 simge içerir ve *hiçbir zaman* sözcük dağarcığı dışı bir girdiyle karşılaşamaz: hangi dilde olursa olsun noktalama işaretleri, kod veya yazım hatalarıyla birlikte her dizge temiz biçimde baytlara ayrışır.

<!--en:0550ea91-->
UTF-8 bu evrenselliği standart ASCII karakterleri için bir bayt, daha az yaygın yazı sistemleri ve simgeler içinse en fazla dört bayt kullanan değişken uzunluklu bir kodlamayla sağlar.

<!--en:50447afd-->
Bu evrensel alfabenin bedeli dizi uzunluğudur. Kısa romanımız yaklaşık 180 000 bayta genişler (sözcük başına beşten fazla belirteç) ve "é" gibi aksanlı harfler iki bayt, Çince karakterler üç bayt, emojiler ise dört bayt gerektirdiğinden ham bayt dizileri İngilizce dışı metinleri daha da fazla uzatır. Bundan sonra anlatacağımız her şey baytların evrenselliğini korurken dizileri yeniden yönetilebilir uzunluklara sıkıştırır.

<!--en:0740b647-->
## Bayt Çifti Kodlaması

<!--en:f151afb2-->
### Birleştirme Kuralı

<!--en:bc4f8f56-->
Bayt çifti kodlaması (BPE) bir sıkıştırma şeması olarak doğdu: en sık geçen bitişik bayt çiftini yeni bir simgeyle değiştirin ve tekrarlayın :cite:`Gage.1994`. :citet:`Sennrich.Haddow.Birch.2015` makine çevirisi için alt sözcük birimleri elde etmek amacıyla aynı kuralı sözcüklerin içindeki karakterlere uyguladı; GPT-2 ise onu yeniden ham baytlara döndürdü :cite:`Radford.Wu.Child.ea.2019`. Bizim kuracağımız sürüm bayt düzeyindeki bu türevdir. Yöntem 256 adet tek baytlık simgeyle başlar ve sözcük dağarcığını açgözlü biçimde büyütür: her yinelemede eğitim derlemindeki her bitişik belirteç *çiftini* sayar, en sık geçen çifti tek bir yeni belirteçte birleştirir ve sözcük dağarcığı hedef boyutuna ulaşana kadar bunu tekrarlar. Her birleştirme derlemi tam olarak değiştirdiği geçiş sayısı kadar kısalttığından BPE, öğrenilen sözcük dağarcığı derlemin en yaygın tekrarlayan parçalarının bir sözlüğünü oluşturan açgözlü bir sıkıştırma algoritması gibi çalışır.

<!--en:3b03658c-->
Algoritmayı elle izlemek davranışını saydam hale getirir. Sekiz geçiş boyunca beş farklı sözcük içeren küçük bir örnek derlemi ele alalım:

<!--en:cd91f443-->
Ham derlem 32 bayt uzunluğundadır. En sık geçen bitişik çift, ("hug", "pug" ve "hugs" içinde) altı kez görünen (`u`, `g`) çiftidir; dolayısıyla ilk birleştirme yeni `ug` belirtecini tanıtır. Her yerde `ug` koyulduktan sonra en sık geçen bitişik çift (`h`, `ug`) olur ve süreç şöyle devam eder:

<!--en:4f534139-->
| adım | en sık çift | sayım | yeni belirteç | derlem uzunluğu |

<!--en:1065ebcb-->
| 0    | (baytlardan başlangıç) |       |           | 32            |

<!--en:b22df729-->
| 2    | `h`, `ug`          | 4 (eşitlik) | `hug`   | 22            |

<!--en:100f36fb-->
| 3    | `hug`, `' '`       | 3 (eşitlik) |
`'hug '` | 19           |

<!--en:3617e964-->
Adım 2 ve 3'ün eşitlik içerdiğine dikkat edin: 2. adımda (`ug`, `' '`) çifti de dört kez görünürken, (`' '`, `p`) ve (`' '`, `hug`) çiftleri de üç kez görünür, yani adım

<!--en:a5f32a6e-->
3. Standart uzlaşıyı izleyerek eşitlikleri derlemde en erken geçen çift lehine bozuyoruz.

<!--en:3b721bca-->
Bu izlemeden doğrudan iki önemli özellik ortaya çıkar. Birincisi, birleştirmeler aşamalı olarak birleşir: `hug` belirteci `h` ve `ug` parçalarından oluştuğu için öğrenilen sözcük dağarcığı bayt alfabesi üzerinde bir *birleştirme ağacı* tanımlar (:numref:`fig_merge_tree`) ve öğrenilen birleştirmelerin yeniden oynatılmasıyla görülmemiş her metnin bölümlenmesine olanak tanır. Örneğin "hugs" sözcüğü temiz biçimde `hug` ve `s` olarak ikiye ayrılırken, nadir "bun" sözcüğü üç ham bayt olarak kalır; öğrenilen birleştirmelerin dokunmadığı her alt dizge doğrudan tek tek baytlara geri döner. İkincisi, 3. adım bir sözcüğü *sondaki boşluğuyla* kaynaştırmıştır. Sondaki boşluk tek başına zararsız olsa da sonraki birleştirmelerin izleyen sözcüğün başlangıcını da buna eklemesini hiçbir şey engellemez. Gerçek bir derlemde kısıtsız BPE kolayca çok sözcüklü belirteçler üretir; bu kusuru birazdan gidereceğiz.

<!--en:45609f10-->
![Örnek derlem üzerinde öğrenilen ilk üç birleştirme bayt alfabesi üzerinde bir ağaç oluşturur. Yeni metin bu ağacı yeniden kullanır: "hugs" iki belirtece dönüşürken görülmemiş parçalar baytlara geri döner.](../img/mdl-rnn-merge-tree.svg)

<!--en:869d223f-->
### Gerçekleştirim

<!--en:a3e669f7-->
BPE algoritmasını üç özlü parçada gerçekleştiriyoruz. İlk olarak `BPETokenizer` sınıfı belirteçleyicinin durumunu tutar: 0 ile 255 arasındaki belirteç kimlikleri ham baytları temsil eder ve öğrenilen her birleştirme sıradaki uygun tamsayı kimliğini alır; böylece kimlikler aynı zamanda birleştirme *öncelik sırası* (rank) işlevi görür (daha küçük bir kimlik daha erken bir birleştirmeyi gösterir). `merges` sözlüğü birleştirilen her kimlik çiftini yeni kimliğine eşlerken `vocab` her kimliği karşılık gelen bayt dizgesine eşler. `byte_ids` ile birlikte `pattern` ve `specials` argümanları bu bölümün ilerleyen kısımlarında devreye girer ve şimdilik göz ardı edilebilir. Ayrıca ön belirteçleme için gereken Unicode karakter sınıflarını (örneğin herhangi bir harf için `\p{L}`) destekleyen ve Python'un standart `re` modülünün bir uzantısı olan `regex` paketini içe aktarıyoruz.

<!--en:13755e1e-->
Hem eğitim hem de kodlama tek bir çekirdek işleme dayanır: bitişik bir hedef kimlik çiftinin her geçişini birleştirilmiş belirtecinin kimliğiyle değiştirmek. `_merge` yardımcı fonksiyonu soldan sağa tarama yapar; `pair` her eşleştiğinde `new_id` değerini yazıp iki adım ilerler, aksi durumda bir kimliği kopyalar. Sonuç olarak `aaa` dizgesi üzerinde (`a`, `a`) çifti örtüşmeli biçimde değil solda bir kez değiştirilir.

<!--en:83cbadc7-->
Eğitim elle izlediğimiz döngünün aynısını tekrarlar: tüm bitişik çiftleri say, en sık geçen çifti her yerde birleştir ve ortaya çıkan kuralı kaydet. Tıpkı elle izlemede olduğu gibi eşitlikler ilk görülen çift lehine bozulur; Python'daki `max` fonksiyonunun tam davranışı da budur. Pratik bir optimizasyon olarak özdeş metin parçaları yalnızca bir kez saklanır ve çift sayımları parçanın derlemdeki sıklığıyla ağırlıklandırılır. Ön belirteçlemeden önce tüm derlem 1 ağırlıklı tek bir parçadır; ön belirteçleme metni sözcüklere böldükten sonra ise yaygın bir sözcük binlerce kez yerine yalnızca bir kez işlenir. Üretim ortamındaki BPE eğiticileri her birleştirmenin çevresinde çift sayımlarını artımlı güncelleyerek bir adım daha ileri gider; burada açıklığı hıza tercih ederek her adımdan sonra yeniden sayım yapıyoruz.

<!--en:99666d17-->
`BPETokenizer` sınıfını örnek derlemimiz üzerinde üç birleştirme (`vocab_size=256 + 3`) için eğitip `toy_tok.merges` sözlüğünü incelemek yukarıda elle izlediğimiz üç birleştirme adımını bire bir yeniden üretir:

<!--en:1e377853-->
### Kodlama ve Kod Çözme

<!--en:42f1fc34-->
Eğitim bir birleştirme tablosu üretir. Yeni bir metni *kodlamak* için ham UTF-8 baytlarından başlar ve tabloda hiçbir bitişik çift kalmayana kadar en düşük birleştirme sırasına sahip bitişik çifti tekrar tekrar birleştiririz. Dikkat edilirse kodlama hiçbir zaman derlem sayımlarına bakmayıp yalnızca birleştirme sıralarına başvurur; dolayısıyla öğrenilen tablonun saf bir fonksiyonudur: **belirteçleyici tamamen birleştirme sıralarıyla tanımlanır**. Önce en düşük sıralı birleştirmeyi uygulamak eğitimi aslına sadık biçimde yeniden izler; çünkü her eğitim birleştirmesi daha önceki tüm birleştirmelerin zaten uygulandığı metin üzerinde öğrenilmiştir (alıştırmalarda biçimselleştirilen bir özellik). Kod çözme ise daha da basittir: her belirteç kimliği doğrudan bir bayt dizisine eşlendiği için baytları uç uca ekler ve üretici bir modelin yaydığı eksik ya da bozuk herhangi bir bayt dizisinin istisna fırlatmak yerine zarif biçimde bozulması için `errors='replace'` kullanarak UTF-8 olarak çözeriz.

<!--en:042232d7-->
Örnek belirteçleyicide kodlama elle izlememizle örtüşür ve kod çözme özgün dizgeyi temiz biçimde geri kazanır.

<!--en:c8647434-->
### The Time Machine Üzerinde Eğitim

<!--en:7bc2c991-->
BPE'nin gerçek düzyazıdan ne öğrendiğini görmek için onu *The Time Machine* üzerinde eğitiyoruz. Belirteç listeleri ve üretilen metin parçaları çoğu zaman basılı bir sayfanın genişliğini aştığından hem burada hem de kitabın geri kalanında kullanmak üzere uzun satırları düzenli biçimde saran küçük bir yazdırma yardımcısı tanımlıyoruz.

<!--en:ad3d29b1-->
Şimdi doğrudan kısa romanın ham ve normalleştirilmemiş metni üzerinde 1024 belirteçlik bir sözcük dağarcığı eğitiyoruz. İlk birleştirmeler yaygın harf çiftlerini yakalarken son birleştirmeler Wells'in düzyazısındaki tam sözcükleri bir araya getirir. Bununla birlikte aşağıda kodlanan örnekteki belirteçlerden biri boşluklarıyla birlikte iki sözcüklü `"Time Traveller "` bileşiğidir; bu yapay oluşumu birazdan inceleyeceğiz.

<!--en:892969d4-->
Sözcük dağarcığını büyüttükçe bir dizi ne kadar kısalır? Birleştirmeler tam öğrenildikleri sırayla numaralandırıldığı için aynı derlem üzerinde eğitilen daha küçük herhangi bir BPE sözcük dağarcığı, daha büyük olanın bir *önekidir*: yalnızca kimliği $|\mathcal{V}|$ değerinin kesin altında kalan birleştirmeleri tutmak, eğitimi $|\mathcal{V}|$ boyutunda durdursaydık elde edeceğimiz belirteçleyiciyi bire bir yeniden üretir. Böylece tek bir eğitim çalıştırması 256 ile 4096 arasındaki sözcük dağarcığı boyutlarını taramamıza olanak tanır. Aşağıda kısa romanın ilk 10 000 karakteri üzerinde belirteç başına bayt cinsinden sıkıştırmayı ölçüyoruz (:exref:`ex_text-sequence-pretok-ablation` alıştırması ayrılmış metni değerlendirir).

<!--en:6b224def-->
Sözcük dağarcığının her iki katına çıkışı sıkıştırmada yaklaşık sabit bir kazanç sağlar; dolayısıyla belirteç başına bayt sayısı sözcük dağarcığı boyutuyla yaklaşık logaritmik büyür. Bu ölçeklenme doğrudan açgözlü birleştirme kuralından kaynaklanır: `"e "`, `"th"` ve `"d "` gibi erken birleştirmelerin her biri binlerce geçişi tek simgeye indirirken 4000. birleştirme yalnızca birkaç geçişi indirir. Yine de bu eğriyi 50 000 ila 200 000 belirteçlik üretim sözcük dağarcıklarına körü körüne uzatmamaya dikkat etmeliyiz. Belirteçleyiciyi eğitmek için kullanılan aynı metin üzerinde değerlendirme yaptığımız ve 4096 belirteçlik sözcük dağarcığı *The Time Machine* metnine özgü sözcük ve kalıpları ezberlediği için grafiğimizin üst ucu olduğundan iyimser görünür. Genel İngilizce düzyazıda üretim sözcük dağarcıkları aşağıda doğrulayacağımız üzere genellikle belirteç başına dört ila beş bayt (kabaca sözcük başına bir belirteç) elde eder ve ek kapasitelerini daha nadir sözcüklere, kaynak koduna ve (`o200k_base` gibi çok dilli sözcük dağarcıklarında) diğer dillere ayırır.

<!--en:9a635a30-->
### Ön Belirteçleme

<!--en:dfebb894-->
`"Time Traveller "` bileşiği münferit bir örnek değildir. Gerçek sözcük parçalarının yanı sıra kısıtsız belirteçleyicimiz sözcük sınırlarını aşan onlarca belirteç biriktirir:

<!--en:d2f34409-->
`"of the "` gibi çok sözcüklü birleştirmeler eğitim metnini sıkıştırmaya yardımcı olsa da kırılgan bileşiklerdir: sözcük dağarcığı yuvalarını sabit kalıplara harcarken bileşen sözcüklerine ait istatistiksel kanıtı parçalarlar (çünkü `"of"` artık birbirinden farklı pek çok belirtece dağılmış halde görünür). Bu nedenle her üretim BPE belirteçleyicisi birleştirmeden önce bir *ön belirteçleme* aşaması ekler. Bir düzenli ifade önce girdi dizgesini parçalara böler; birleştirmelerin parça sınırlarını asla aşmaması için BPE yalnızca her parçanın *içinde* eğitilir ve uygulanır. `BPETokenizer.GPT2_PATTERN` olarak saklanan GPT-2 kalıbı :cite:`Radford.Wu.Child.ea.2019` beş daldan oluşur:

<!--en:9c18fa5f-->
Bu kalıp bilinçli üç uzlaşıyı kodlar: boşluk bilgisinin sözcüğün kendisiyle birlikte taşınması için her sözcük *baştaki boşluğunu* korur (`"the "` yerine `" the"`); sayıların ve simgelerin sözcüklerle kaynaşmaması için harfler, rakamlar ve noktalama işaretleri ayrı parçalara ayrılır; yaygın İngilizce kısaltmalar ise bağımsız parçalar olarak koparılır.

<!--en:d9fa855a-->
Ön belirteçlemeyi etkinleştirmek için `BPETokenizer` sınıfına `pattern` argümanını geçmek yeterlidir; :numref:`fig_pretok_pipeline` ham metinden belirteç kimliklerine uzanan tam hattı gösterir. Kısıtsız çalıştırmayla karşılaştırıldığında sınır aşan tüm bileşikler kaybolur ve bu sözcük dağarcığı yuvaları baştaki boşluklarıyla eşleşmiş tam sözcüklere açılır. En erken birleştirmeler artık sık geçen harfleri baştaki boşluklara bağlar (`" t"`, `" a"`) veya yaygın harf çiftlerini birleştirir (`"he"`, `"in"`).

<!--en:024dd1ef-->
![Gerçek bir cümle üzerinde iş başında ön belirteçleme. Düzenli ifade önce metni parçalara ayırır: baştaki boşluklarıyla sözcükler, rakam dizilimleri ve noktalama işaretleri. Ardından BPE birleştirmeleri her parçanın içinde uygulanır ve parça sınırlarını asla aşamaz.](../img/mdl-rnn-pretokenization-pipeline.svg)

<!--en:0d1dd5e3-->
## Özel Belirteçler

<!--en:613a6f50-->
Eğitim ve sunum hatları metnin kendisinden ziyade *altyapı* açısından anlam taşıyan küçük bir denetim belirteçleri kümesine de ihtiyaç duyar: `<pad>` kısa dizileri ortak bir yığın uzunluğuna doldurur, `<bos>` dizinin başlangıcını işaretler ve `<eos>` modelin üretimin bittiğini bildirmesini sağlar (:numref:`sec_decoding` içindeki kod çözücüler durma işareti olarak bunu izler). `BPETokenizer` sınıfımız bu özel kimlikleri BPE aralığının *üzerine* yerleştirir; bu, sıradan metnin hiçbir zaman kazara özel bir belirtece kodlanamamasını sağlayan bilinçli bir güvenlik değişmezidir. Aksi takdirde içinde doğrudan `"<eos>"` karakterleri geçen herhangi bir belge veya kullanıcı iletisi modelin girdi akışına bir denetim sinyali sızdırabilirdi; bu da güvenilmeyen kullanıcı metninin sistem yönergesi olarak yorumlandığı klasik bir *istem enjeksiyonu* (prompt injection) yoludur. Bu doğrultuda `encode` metodumuz, çağıran taraf açıkça `allow_special=True` geçmedikçe özel belirteç dizgelerini sıradan baytlar olarak ele alır ve `tiktoken` kütüphanesinin (varsayılan olarak hata fırlatan) `allowed_special` korumasını yansıtır.

<!--en:3e924bc0-->
## Gerçek Dünyada Belirteçleyiciler

<!--en:13fb945d-->
### Üretim Belirteçleyicisinin Sıra Tablosu

<!--en:e91f65e7-->
GPT ailesi ve 3. sürümden itibaren Llama dahil yaygın kullanımdaki dil modellerinin çoğu bire bir bu ilkeler doğrultusunda kurulmuş, yalnızca çok daha büyük derlemler üzerinde eğitilmiş bayt düzeyinde BPE belirteçleyicilerine dayanır. GPT-2'nin belirteçleyicisi :cite:`Radford.Wu.Child.ea.2019`, ön belirteçleme düzenli ifadesi ve özel belirteç kaydıyla eşleştirilmiş olarak her belirtecin bayt dizisini birleştirme sırasına eşleyen tıkız bir arama tablosu halinde saklanır; içinde hiçbir sinir ağı yoktur. (WordPiece veya Unigram gibi diğer alt sözcük aileleri, rakip bölümlemeler arasından seçim yapmak için ek olarak metin normalleştirme kurallarını veya belirteç olasılıklarını saklar.) OpenAI'ın `tiktoken` kütüphanesi GPT-2'nin sıra tablosunu doğrudan içerir. Aşağıda `_mergeable_ranks` başındaki alt çizginin adı kütüphane sürümleri arasında değişebilecek bir iç özniteliğe işaret ettiğini belirterek tek baytlar ile öğrenilmiş birleştirmeler arasındaki sınırın tam iki yanındaki elemanları inceliyoruz.

<!--en:0c9ba6a8-->
0 ile 255 arasındaki sıralar permütasyona uğramış bir düzende tek tek baytlara karşılık gelir (GPT-2 önce yazdırılabilir ASCII karakterlerini listeler); 256. sıradan itibaren ise eğitim sırasına göre öğrenilmiş birleştirmeler yer alır. Bu yerleşim `BPETokenizer` sınıfımızla bire bir aynıdır. Dikkat çekici biçimde GPT-2'nin 40 gigabaytlık web metninden öğrendiği ilk dört birleştirme (`" t"`, `" a"`, `"he"` ve `"in"`), `bpe` belirteçleyicimizin on dokuzuncu yüzyıldan kalma tek bir kısa romandan öğrendiği ilk dört birleştirmeyle özdeştir; bu da en sık İngilizce karakter örüntülerinin kararlılığını yansıtır.

<!--en:587543e0-->
### Gerçekleştirimimizi Doğrulama

<!--en:74a96cb3-->
Bir BPE belirteçleyicisi tamamen sıra tablosuyla belirlendiğinden GPT-2'nin yayımlanmış sıralarını doğrudan kendi `BPETokenizer` kodlayıcımıza yükleyebiliriz. Her sıra bir belirteç kimliği haline gelir ve 256 adet tek baytlık eleman bayt permütasyonunu tanımlar. Yayımlanan tablo her belirteci oluşturan ebeveyn çifti yerine yalnızca son baytlarını kaydettiği için geriye tam iki parça kalana kadar belirtecin baytları üzerinde daha düşük sıralı tüm birleştirmeleri yeniden oynatarak her birleştirme çiftini yeniden kurarız. Aşağıdaki yeniden kurma ayrıntılarına göz gezdirilebilir; asıl önemli nokta hemen ardından gelen doğrulama hücresidir.

<!--en:0b549eb7-->
Düzyazı, sayılar, aksanlı karakterler, para birimi simgeleri ve bir emojiyi harmanlayan bir test paragrafında kodlayıcımız `tiktoken` ile belirteç belirteç eşleşir; bu doğrulama kitap her derlendiğinde otomatik olarak denetlenir.

<!--en:46a264d8-->
Büyük üretim sözcük dağarcıkları *The Time Machine* metnini ne kadar iyi sıkıştırır? Aşağıda 1024 belirteçlik belirteçleyicimizi GPT-2'nin 50 257 belirteçlik sözcük dağarcığı ve GPT-4o modelinin kullandığı yaklaşık 200 000 belirteçlik `o200k_base` sözcük dağarcığı ile karşılaştırıyoruz.

<!--en:8fb08157-->
Sözcük dağarcığımız 50 ila 200 kat daha küçük olmasına rağmen özellikle bu kısa roman üzerinde eğitildiği için onların sıkıştırma oranının yaklaşık üçte ikisine ulaşır. Her istatistiksel model gibi bir belirteçleyici de kendi eğitim dağılımının bir sıkıştırma modelidir ve kurulduğu derleme benzeyen metinlerde en iyi başarımı gösterir.

<!--en:08b3018d-->
### Doğurganlık, Rakamlar ve Arızalı Belirteçler

<!--en:d678a6cb-->
Bir belirteçleyicinin belirli bir dilde sözcük başına harcadığı ortalama belirteç sayısına *doğurganlık* (fertility) denir. GPT-2'nin belirteçleyicisi ağırlıklı olarak İngilizce web metni üzerinde eğitildiği için bire bir aynı cümleyi üç dile çevirmek çarpıcı biçimde farklı belirteç sayıları verir:

<!--en:643966f8-->
GPT-2'nin belirteçleyicisi altında İngilizce sözcük başına yaklaşık bir belirtece karşılık Yunanca bir sözcük yaklaşık yedi belirteç tüketir (her Yunan harfi iki UTF-8 baytı alır ve çok az Yunanca birleştirme öğrenilmiştir). Sonuç olarak 1024 belirteçlik bir bağlam penceresi yaklaşık 900 İngilizce sözcük alırken yalnızca yaklaşık 140 Yunanca sözcük alır; bu da İngilizce dışı kullanıcılar için çıkarımı hem daha yavaş hem de daha pahalı hale getirir. Buna karşılık çok dilli `o200k_base` sözcük dağarcığı Yunanca doğurganlığını sözcük başına yaklaşık iki belirtece indirir.

<!--en:acbdc9fa-->
Sayılar, ince belirteçleme ayrıntılarının bir modelin neyi öğrenmesi gerektiğini nasıl dönüştürdüğünü ortaya koyar. GPT-2 rakam dizilerini BPE sık parçaları nerede keşfettiyse oradan bölerken, daha yeni belirteçleyiciler bölümlemenin daha tekbiçimli olması için ön belirteçleme sırasında rakam parçalarını üç karakterle sınırlar:

<!--en:9877d26f-->
Buna rağmen iki bölümleme de rakamları sağdan sola birler, onlar ve yüzler olarak gruplayan konumsal aritmetik sütunlarıyla hizalanmaz. Soldan sağa üç basamak sınırı altında `"12345678"` dizgesi `"123"`, `"456"` ve `"78"` olarak bölünür ve dil modelini hizasız sınırlar boyunca elde taşıma yapmaya zorlar. Bu uyumsuzluk dil modellerindeki aritmetik hatalarının iyi bilinen bir nedenidir ve standart binlik ayırıcılar eklemenin (`"12,345,678"`) sayısal görevleri neden kolaylaştırabildiğini açıklamaya yardımcı olur.

<!--en:f40d0a75-->
Son olarak bir sözcük dağarcığı elemanı yalnızca modelin eğitim sırasında ona ne kadar maruz kaldığı ölçüde güvenilirdir. Erken dönem GPT-2 ve GPT-3 sözcük dağarcıkları, *belirteçleyicinin* eğitim derleminde kendine ait bir birleştirme kazanacak kadar sık geçen ama *dil modelinin* ön eğitim verilerinde büyük ölçüde bulunmayan `" SolidGoldMagikarp"` adlı bir Reddit kullanıcı adı gibi belirteçler içeriyordu. Böylesi bir *arızalı belirteç* (glitch token), gömme vektörü neredeyse hiç gradyan güncellemesi almamış olsa bile kullanıcı istemlerinden yine üretilebilir; erken modeller bunu tekrarlamaları istendiğinde çoğu kez kaçamak yanıtlar veya ilgisiz sözcükler üretmiştir.

<!--en:30ac03ff-->
## Özet

<!--en:59f62e29-->
Bir belirteçleyici ham metin ile sinir ağlarının tükettiği tamsayı dizileri arasında köprü kurar. Sözcük dağarcığı boyutu, dizi uzunluğu ile çıktı katmanı boyutu arasındaki temel ödünleşimi yönetirken sabit sözcük dağarcıkları ek olarak görülmeyen sözcüklerde kırılır. Bayt düzeyinde BPE 256 adet tek baytlık simgeyle başlayarak sözcük dağarcığı dışı girdileri tamamen ortadan kaldırır ve hedef sözcük dağarcığı boyutuna ulaşılana kadar en sık bitişik belirteç çiftlerini açgözlü biçimde birleştirir. Kodlama öğrenilen birleştirmeleri kesin öncelik sırasıyla yeniden oynattığından birleştirme tablosu tek başına belirteçleyiciyi tanımlar. Uygulamada bir ön belirteçleme düzenli ifadesi birleştirmelerin sözcük sınırlarını aşmasını önler ve sıradan metnin bunları sentezleyememesi için özel denetim belirteçlerine BPE aralığının üzerinde kimlikler atanır. GPT-2'nin üretim belirteçleyicisi daha büyük ölçekte bire bir bu yapıyı izler ve gerçekleştirimimiz onu belirteç belirteç yeniden üretir; diller arasında değişen doğurganlığı, rakam bölme tuhaflıkları ve arızalı belirteçleri doğrudan eğitim verisinin ve birleştirme kurallarının sonuçlarıdır. Bir sonraki bölümde bir belirteçleyicinin ürettiği belirteç dizilerini modellemeye geçiyoruz.

<!--en:2294243a-->
## Alıştırmalar

<!--en:055c6be0-->
1. **Sıraya göre kodlama.** `vocab_size=258` olan bir `BPETokenizer` nesnesinin tam olarak iki birleştirme öğrendiğini varsayın: 256 kimliğiyle (`b`, `c`) ve ardından 257 kimliğiyle (`a`, `b`). `_encode_chunk` metodunun *sıra kuralı* her zaman uygulanabilir en düşük sıralı birleştirmeyi uygular. *En soldaki kuralı* ise her zaman birleştirme tablosunda görünen en soldaki bitişik çifti birleştirir.
    1. "abc" dizgesini iki kuralın her biri altında bölümleyin.
    1. Eğitim derlemindeki her "abc" geçişinin eğitim sonundaki bölümlemesini verin ve hangi kuralın bununla uyuştuğunu belirtin.

<!--en:01946aa2-->
1. [code] **Özel belirteç gidiş dönüşü.** :numref:`subsec_special-tokens`, sıradan metnin özel belirteçleri hiçbir zaman üretememesi için bunları BPE kimlik aralığının üzerine yerleştirir. `specials` listesi üç varsayılan belirtece `<sep>` belge ayırıcısını ekleyen bir `BPETokenizer` kurun ve `raw_text` üzerinde eğitin. `x`, `<sep>` ile birleştirilmiş iki kısa belge olsun.
    1. `x` metnini bir kez `allow_special=True` ile ve bir kez onsuz kodlayın; her iki kimlik dizisinin de kod çözüldüğünde `x` metnini verdiğini kontrol edin.
    1. Kodu çözülmüş metni bir kez `allow_special=True` ile ve bir kez onsuz yeniden kodlayın. Yeniden kodlamaların her biri bir önceki alt problemdeki iki kimlik dizisinden hangisini yeniden üretir? Bunun, bir modelin çıktısının kodunu çözüp daha sonra metni yeniden girdi olarak besleyen bir hat için ne anlama geldiğini belirtin.
    1. Özel bir dizge onu içermesine izin verilmeyen bir metinde göründüğünde `tiktoken` bir hata fırlatırken `encode` dizgeyi düz baytlar olarak ele alır. Her iki politikanın da tercih edilir olduğu birer durum verin.

    *Andrej Karpathy, [minbpe](https://github.com/karpathy/minbpe/blob/master/exercise.md), Adım 4 kaynağından uyarlanmıştır.*

<!--en:201710d9-->
1. [code] **Rakam parçalama.** "1234+5678=", "1234+567=" ve "567+678=" toplama istemlerini ve bunların toplamları olan "6912", "1801" ve "1245" dizgelerini `tiktoken` kütüphanesinin `gpt2` ve `o200k_base` kodlamalarıyla belirteçleyin; her sayının belirteç sınırlarını açıkça yazın.
    1. `o200k_base` kodlamasının üç basamak sınırı altında her rakam belirtecini kapsadığı basamak değerleriyle (birler, onlar, yüzler, binler) etiketleyin. Her istem için iki toplananın ve toplamın eşleşen konumlardaki belirteçlerinin aynı basamak değerlerini kapsayıp kapsamadığını belirtin. Kapsamadıklarında belirteç belirteç toplama yapan bir model için neyin ters gittiğini açıklayın.
    1. Belirteçleri basamak değeriyle hizalayan bir ön belirteçleme kuralı önerin ve kuralınızın bir sakıncasını belirtin.

<!--en:3f0c9434-->
1. **Arızalı belirteçler.** :numref:`subsec_fertility-digits-glitch` arızalı bir belirteci, belirteçleyicinin eğitim derleminde sık geçen ama dil modelinin derleminde nadir kalan bir dizgeye bağlar.
    1. `BPETokenizer.train` birleştirme kuralı böyle bir dizgeyi neden birkaç parça yerine tek bir belirtece dönüştürür ve ön belirteçleme belirtecin kapsamını sabitlemede nasıl bir rol oynar?
    1. Eğitilmiş gömme tablosu ve modelin eğitim derlemi verildiğinde arızalı belirteçleri işaretleyen bir sınama önerin ve iki girdiden her birinin ne katkı sağladığını belirtin.

<!--en:8a0696c5-->
1. [code] **Ön belirteçleme ablasyonu.** ● `raw_text` metnini ilk %90'ı ve son %10'u olarak ikiye ayırın. İlk kısım üzerinde yalnızca kalıp bakımından farklılaşan 4096 belirteçlik iki belirteçleyici eğitin: biri `big` belirteçleyicisinin eğitildiği gibi kalıpsız, diğeri `BPETokenizer.GPT2_PATTERN` ile.
    1. Her belirteçleyicinin öğrendiği en uzun 20 belirteci listeleyin ve birden çok sözcüğe yayılanları işaretleyin.
    1. İkisinden hangisinin ilk kısmı daha iyi sıkıştırdığını ölçün ve sonucu birleştirme kuralı cinsinden açıklayın.
    1. Son %10'luk kısım üzerinde her iki belirteçleyicinin belirteç başına bayt değerini ölçün. Bu ayrılmış metin üzerinde hangi belirteçleyici sıkıştırmasının daha büyük bir kesrini kaybeder ve hangisi onu daha iyi sıkıştırır? Her iki yanıtı da listelediğiniz belirteçlerle ilişkilendirin.
   :exlabel:`ex_text-sequence-pretok-ablation`

<!--en:a79a5e6c-->
[Tartışmalar](https://d2l.discourse.group/t/115)

<!--en:72fc827f-->
[Tartışmalar](https://d2l.discourse.group/t/3857)

<!--en:2e3bf10e-->
[Tartışmalar](https://d2l.discourse.group/t/3858)

<!--en:68c9fff8-->
[Tartışmalar](https://d2l.discourse.group/t/18011)

<!--en:b880710c-->
Metinden Belirteçlere<br>**karakterler ve sözcükler · UTF-8 baytları · bayt çifti kodlaması (BPE) · birleştirme ağaçları · düzenli ifade ön belirteçlemesi · özel belirteçler · üretim belirteçleyicileri**

<!--en:c5df1d38-->
::: {.slide title="Belirteçleme Neden Modelin Ayrılmaz Bir Parçasıdır?"}

<!--en:687ed302-->
[Motivasyon ve Temel Zihinsel Model]{.kicker}

<!--en:6c0bcf33-->
- **Gömme ve çıktı parametre ayak izi:** $\mathcal{V}$ içindeki her belirteç $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ tablosunda bir satır ve $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$ matrisinde bir sütun talep eder (§{sec_rnn} RNN parametrelerimizin $89\%$ kadarı).

<!--en:765544b8-->
- **Etkin bağlam ufku ($T$):** *The Time Machine* metnini karakterlere bölmek $173{,}428$ zaman adımı üreterek özne–yüklem uyumunu onlarca yinelemeli güncellemeye yayılmaya zorlar.

<!--en:4625272f-->
- **Açık sözcük dağarcığı gürbüzlüğü:** $32{,}775$ tam sözcüğe ($4{,}579$ tür) bölmek test zamanında görülmeyen her sözcükte (*sözcük dağarcığı dışı*, OOV) kırılır; alt sözcük BPE sıfır OOV ile aradeğerleme yapar.

<!--en:43257b51-->
::: {.slide title="The Time Machine Metnini Okuma ve Normalleştirme"}

<!--en:ddf983e8-->
[Derlem Hattı]{.kicker}

<!--en:f0ecf98e-->
Temel derlemimiz H. G. Wells'in *The Time Machine* eseridir (~30 000 sözcük, 178 979 UTF-8 bayt). Klasik karakter/sözcük hatları metni sert biçimde normalleştirirken bayt düzeyindeki BPE belirteçleyicimiz `raw_text` verisini kayıpsız işler:

<!--en:87e5f770-->
::: {.slide title="The Time Machine Metnini Okuma ve Normalleştirme (Devamı)"}

<!--en:ddf983e8-2-->
[Derlem Hattı]{.kicker}

<!--en:25194be8-->
**Sert normalleştirme neden kırılgandır:** ASCII dışı karakterleri soymak ve büyük-küçük harf ayrımını kapatmak (`re.sub('[^A-Za-z]+', ' ', text).lower()`) noktalama işaretlerini, sayıları, kod sözdizimini ve özel ad ayrımlarını (*"Bill"* ile *"bill"*) siler.

<!--en:be62a7e9-->
::: {.slide title="Ayrıntı Düzeyi Ödünleşimi: Karakterler ve Sözcükler"}

<!--en:b4667169-->
[Yelpazenin İki Ucu]{.kicker}

<!--en:07ad7c79-->
Karakter düzeyinde ve sözcük düzeyinde belirteçleme, $|\mathcal{V}|$ sözcük dağarcığı boyutu ile $T$ derlem dizi uzunluğu arasındaki ödünleşim eğrisinin zıt uçlarında yer alır:

<!--en:4a151020-->
- **Karakterler ($|\mathcal{V}| = 27$, $T = 173{,}428$):** Çok küçük çıktı katmanı ve bilinmeyen ASCII harfi olmaması avantajdır; ancak tek tek belirteçlerin neredeyse hiç anlamsal içerik taşımadığı $5.3\times$ daha uzun diziler üretir.

<!--en:2ee31384-->
- **Sözcükler ($|\mathcal{V}| = 4{,}579$, $T = 32{,}775$):** Anlamsal açıdan zengin belirteçlerle tıkız diziler sunar; ancak çekim ekleri (*"traveller"*, *"travellers"*, *"travelled"*) sayımları parçalar ve görülmeyen test sözcükleri sözcük dağarcığı dışında (OOV) kalır.

<!--en:9435dd87-->
::: {.slide title="Klasik İndisleme: Vocab ve `<unk>` Geri Dönüşü"}

<!--en:dd7219fe-->
[Klasik Sözcük ve Karakter Dağarcıkları]{.kicker}

<!--en:3bf46470-->
- **`<unk>` çöküşü:** Nadir (`< min_freq`) veya görülmeyen her sözcüğü `0 (<unk>)` indisine eşlemek biçimbilimsel kökleri siler ve değerlendirme sırasında açık bir karakter kodlama cezası doğurur (§{sec_language-model}).

<!--en:004dc7d1-->
::: {.slide title="UTF-8 Baytları: Evrensel 256 Simgeli Taban Alfabe"}

<!--en:9629dbf7-->
[Bayt Olarak Metin]{.kicker}

<!--en:60b487f9-->
- **Sıfır OOV güvencesi:** Bir bayt $2^8 = 256$ değer aldığından herhangi bir yazı sistemindeki her dizge, kod veya emoji kayıpsız biçimde `0..255` kimliklerine ayrışır.

<!--en:6bfa9556-->
- **Değişken bayt genişliği:** UTF-8; ASCII için 1 bayt, Latin ayırıcı işaretleri/Yunanca için 2 bayt, CJK için 3 bayt ve emoji için 4 bayt harcar (kısa roman genelinde $178{,}979$ bayt).

<!--en:49380f49-->
::: {.slide title="Bayt Çifti Kodlaması (BPE): Açgözlü Çift Birleştirme"}

<!--en:8c1c33a5-->
[BPE Algoritması]{.kicker}

<!--en:015fa25a-->
- **Yinelemeli açgözlü sıkıştırma (Sennrich vd., 2016):** 256 adet tek baytlık belirteçten (`0..255`) başlayın. Her adımda bitişik tüm belirteç çiftlerini sayın, en sık geçen çifti yeni bir belirteç kimliğinde (`256, 257, ...`) birleştirin ve $|\mathcal{V}|$ boyutuna ulaşana dek tekrarlayın.

<!--en:bb1a1b0b-->
- **Derlem uzunluğu azalması:** Sayımı $c$ olan bir çifti her yerde değiştirmek eğitim dizisini $c$ belirteç kısaltır (`'aaa'` gibi dizilimlerdeki öz örtüşmeler hariç).

<!--en:6c684c8a-->
- **Birleştirme sırası olarak belirteç kimlikleri:** Kimlikler sırayla (`256, 257, ...`) atandığı için bir belirtecin tamsayı kimliği, birleştirmesinin öğrenildiği tam öncelik sırasını kaydeder.

<!--en:9ec3102d-->
::: {.slide title="Aşamalı Birleştirme Ağaçları ve Bayta Geri Dönüş"}

<!--en:82d8ec4e-->
[Alt Sözcük Genellemesi]{.kicker}

<!--en:29e155ff-->
Sonraki birleştirmeler daha önceki birleştirmelerin ürettiği belirteçleri bir araya getirdiği için (`'h'` +
`'ug'` $\to$
`'hug'`), eğitilmiş bir BPE sözcük dağarcığı kökleri 256 ham baytta bulunan ikili **birleştirme ağaçlarından** oluşan bir koleksiyon tanımlar:

<!--en:0682a310-->
- **Biçimbilimsel birleşim:** Görülmemiş veya çekimli metinde `"hugs"` sözcüğü 1. birleştirmeyi (`u`+`g` $\to$ `ug`) ve 2. birleştirmeyi (`h`+`ug` $\to$ `hug`) yeniden oynatarak temiz biçimde kök + sonek `[b'hug', b's']` olarak bölümlenir.

<!--en:121714ff-->
- **Zarif bayta geri dönüş:** Nadir `"bun"` sözcüğü öğrenilmiş hiçbir birleştirmeyi paylaşmadığından `<unk>` belirtecine çökmek yerine üç ayrı bayt belirteci `[b'b', b'u', b'n']` olarak kalır.

<!--en:0ad0d1d2-->
::: {.slide title="Soldan Sağa Çift Birleştirme Adımını Gerçekleştirme"}

<!--en:c8bf2621-->
[Sıfırdan Gerçekleştirim]{.kicker}

<!--en:c737813e-->
BPE eğitimi ve kodlaması tek bir temel işlemi paylaşır: `_merge(ids, pair, new_id)`:

<!--en:42fa0a88-->
- **Soldan sağa örtüşmeyen anlambilim:** `(ids[i], ids[i + 1]) == pair` sağlandığı her yerde `new_id` ekler ve `i += 2` kadar ilerleriz; böylece `[a, a, a]` üzerinde `(a, a)` çiftini birleştirmek örtüşen çiftler yerine `[aa, a]` verir.

<!--en:1b4a0f4f-->
- **`BPETokenizer` içindeki durum yerleşimi:** `self.vocab` her `0..vocab_size-1` kimliğini kendi ham `bytes` dizisine eşlerken (`vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]`), `self.merges` sözlüğü `(id_a, id_b) -> new_id` eşlemesini tutar.

<!--en:b840324c-->
::: {.slide title="Sıklık Ağırlıklı Parçalarla BPE Eğitimi"}

<!--en:c8bf2621-2-->
[Sıfırdan Gerçekleştirim]{.kicker}

<!--en:fb8b38f2-->
`vocab_size - 256` birleştirmeyi eğitmek için benzersiz ön belirteçli parçaları `collections.Counter` aracılığıyla bir kez sayar ve bir parça içindeki her bitişik çifti o parçanın derlem sıklığı `w` ile ağırlıklandırırız:

<!--en:f9185cbd-->
**Parçaları tekilleştirmek neden önemlidir?** Düzenli ifade ön belirteçlemesi bir derlemi sözcük parçalarına böldükten sonra `" the"` gibi sık bir sözcük binlerce kez görünür; çift sayımlarını `w` parça sıklığıyla ağırlıklandırmak her yinelemede `" the"` parçasını binlerce kez yerine bir kez işler.

<!--en:be5e8c60-->
::: {.slide title="Yeni Metni Kesin Birleştirme Sırasıyla Kodlama"}

<!--en:c7da86fb-->
[Kodlama ve Kod Çözme İşleyişi]{.kicker}

<!--en:6921f43a-->
::: {.slide title="Yeni Metni Kesin Birleştirme Sırasıyla Kodlama (Devamı)"}

<!--en:c7da86fb-2-->
[Kodlama ve Kod Çözme İşleyişi]{.kicker}

<!--en:fa0e51df-->
Keyfi bir bayt parçasını kodlamak için `_encode_chunk`, `self.merges` içinde hiçbir bitişik çift kalmayana dek **en düşük birleştirme sırasına** (en küçük `new_id`) sahip bitişik çifti tekrar tekrar birleştirir:

<!--en:c7394c96-->
- **Birleştirme tablosu belirteçleyicinin kendisidir:** Kodlama hiçbir zaman derlem sayımlarına başvurmaz, yalnızca birleştirme sıralarına bakar.

<!--en:28a64250-->
- **Sıra düzeni neden zorunludur:** Eğitim sırasında $r$ birleştirmesi, $< r$ olan tüm birleştirmelerin *zaten* tüketildiği diziler üzerinde öğrenilmiştir; önce en düşük sıralı çifti uygulamak eğitimi aslına sadık biçimde yeniden izler.

<!--en:a658ca52-->
::: {.slide title="Kısıtsız BPE Wells'in Kısa Romanında Ne Öğrenir?"}

<!--en:27c2d927-->
[Düzyazı Üzerinde Deneysel Davranış]{.kicker}

<!--en:e3ed9e4d-->
Doğrudan *The Time Machine* ham metni üzerinde 1024 belirteçlik bir BPE sözcük dağarcığı ($1024 - 256 = 768$ birleştirme) eğitmek, sık bigramlardan alana özgü sözcüklere doğru net bir ilerleyiş ortaya koyar:

<!--en:215f957a-->
- **En erken birleştirmeler (`256..263`):** Yaygın İngilizce harf çiftleri ve sondaki boşluklu bitişler (`b'e '`, `b'th'`, `b't '`, `b'in'`, `b'd '`, `b'er'`).

<!--en:03b4d7c7-->
- **Son birleştirmeler (`1016..1023`):** Sondaki boşluklarıyla birlikte sözcük kökleri ve tam sözcükler (`b'ering '`, `b'door'`, `b'after '`).

<!--en:8fb6d105-->
- **Kusura dikkat edin:** `[b'Time Traveller ']` belirteci iki ayrı sözcüğü ve sondaki boşluğu tek bir sözcük dağarcığı elemanında kaynaştırmıştır.

<!--en:eebc07b5-->
::: {.slide title="Sözcük Dağarcığı Boyutuyla Logaritmik Sıkıştırma Ölçeklenmesi"}

<!--en:9401b14d-->
[Sıkıştırma ve Sözcük Dağarcığı Kapasitesi]{.kicker}

<!--en:e577d933-->
BPE kimlikleri eğitim sırasına göre ardışık atadığından 4096 belirteçlik bir çalıştırmadan yalnızca kimliği $< |\mathcal{V}|$ olan birleştirmeleri tutmak $|\mathcal{V}|$ boyutundaki tam belirteçleyiciyi verir:

<!--en:b73e8d96-->
- **Her ikiye katlamada logaritmik kazanç:** $256 \to 4{,}096$ aralığında belirteç başına UTF-8 bayt sayısını $\log |\mathcal{V}|$ değerine karşı çizmek neredeyse düz bir doğru verir: $|\mathcal{V}|$ boyutunun her ikiye katlanışı yaklaşık $0.7$–$1$ bayt/belirteç ekler.

<!--en:afddaa28-->
- **Azalan marjinal sayımlar:** 256 numaralı birleştirme binlerce `b'e '` geçişini tek simgeye indirirken 4095 numaralı birleştirme yalnızca birkaç geçişi indirir.

<!--en:136b7699-->
- **Alan içi aşırı öğrenme uyarısı:** 4096 birleştirme kısa romana özgü ifadeleri ezberlediği için eğitim metni üzerinde değerlendirme yapmak büyük $|\mathcal{V}|$ değerlerini olduğundan parlak gösterir.

<!--en:15b5ac8f-->
::: {.slide title="Kısıtsız BPE Neden Sözcük Sınırlarından Sızar?"}

<!--en:46fc583e-->
[Ön Belirteçleme Motivasyonu]{.kicker}

<!--en:17deb797-->
Sınır kısıtları olmadığında 1024 belirteçlik sözcük dağarcığımızda öğrenilen 768 birleştirmenin 78'i birden çok sözcük arasındaki iç boşluğu aşar:

<!--en:d8434300-->
- **Çok sözcüklü belirteçler neden genellemeye zarar verir:** `'of the '`,
  `'in the '` ve
  `'to the '` için harcanan yuvalar içerik sözcüklerini temsil edemez ve `"of"` sözcüğü kendisini neyin izlediğine bağlı olarak onlarca uyumsuz belirteç kimliğine parçalanır.

<!--en:b76b3b77-->
::: {.slide title="Kısıtsız BPE Neden Sözcük Sınırlarından Sızar? (Devamı)"}

<!--en:46fc583e-2-->
[Ön Belirteçleme Motivasyonu]{.kicker}

<!--en:ab94b41d-->
- **GPT-2'nin 5 dallı düzenli ifadesi (`GPT2_PATTERN`):**
  Kısaltmaları (`'s`,
  `'ve`,
  `'ll`) ayırır, her **baştaki boşluğu** kendisini izleyen harf dizilimine (` ?\p{L}+`) veya rakam dizilimine (` ?\p{N}+`) bağlar, noktalama işaretlerini (` ?[^\s\p{L}\p{N}]+`) yalıtır ve BPE birleştirmelerini kesin olarak her parçanın *içiyle* sınırlar.

<!--en:d86510d0-->
::: {.slide title="Üretim BPE'sinde Düzenli İfade Ön Belirteçleme Hattı"}

<!--en:ad007263-->
[Ön Belirteçlemeli BPE Sonuçları]{.kicker}

<!--en:6abd8e1e-->
`pattern=BPETokenizer.GPT2_PATTERN` geçmek sınır aşan her bileşiği ortadan kaldırır ve bu sözcük dağarcığı yuvalarını baştaki boşluklu tam sözcüklere yeniden tahsis eder:

<!--en:d6fbb701-->
- **Sınır aşan sıfır birleştirme:** `len(crossers)` değeri $78 \to 0$ düzeyine düşer ve yerini `' Traveller'`,
  `' Machine'` ve
  `' Morlocks'` gibi temiz tam sözcük belirteçleri alır.

<!--en:333fda5b-->
- **Baştaki boşluk uzlaşısı:** En erken birleştirmeler `b' t'`, `b' a'`, `b'he'`, `b'in'` olur; önceki boşluğu sözcüğün başlangıcına eklediği için kod çözme hiçbir zaman sezgisel boşluk eklemeye ihtiyaç duymaz.

<!--en:75138c95-->
::: {.slide title="Özel Denetim Belirteçleri ve İstem Enjeksiyonu Güvenliği"}

<!--en:9df4157a-->
[Altyapı ve Güvenlik Değişmezleri]{.kicker}

<!--en:8d2eebaa-->
- **BPE birleştirmelerinin üzerinde kimlik yalıtımı:** Özel belirteçler (`<pad>`, `<bos>`, `<eos>`) `1024..1026` kimliklerinde yer alır; böylece sıradan bayt birleştirmeleri hiçbir zaman bir denetim kimliği sentezleyemez.

<!--en:43015c2e-->
- **Açık `allow_special` koruması:** Varsayılan olarak (`allow_special=False`), `"<bos>"` dizgesi 5 ham ASCII baytı `[60, 98, 111, 115, 62]` olarak kodlanır ve denetim belirteçleriyle istem enjeksiyonunu engeller.

<!--en:8f43cf9f-->
::: {.slide title="GPT-2 Üretim Sıra Tablosunun İçi (tiktoken)"}

<!--en:d90a67d3-->
[Üretim Doğrulaması]{.kicker}

<!--en:498776e8-->
Üretim ortamındaki bayt düzeyinde BPE belirteçleyicileri (GPT-2/3/4, Llama 3) hiçbir sinir ağı ağırlığı saklamaz; yalnızca bir bayt dizgesi $\to$ sıra sözlüğünü, ön belirteçleme düzenli ifadesini ve özel belirteç eşlemesini tutar:

<!--en:f9b081ab-->
- **Evrensel İngilizce istatistikleri:** GPT-2'nin 40 GB WebText üzerinde eğitilen ilk dört birleştirmesi (`256..259` sıralarındaki `b' t'`, `b' a'`, `b'he'`, `b'in'`), belirteçleyicimizin 1895 tarihli tek bir kısa romandan öğrendiği ilk dört birleştirmeyle **özdeştir**.

<!--en:c10788fa-->
- **Tam eşlik:** GPT-2'nin 50 257 sırasını `BPETokenizer.from_tiktoken('gpt2')` içine yüklemek düzyazı, ondalık sayılar, ayırıcı işaretler, para birimi simgeleri ve emojiler genelinde `tiktoken` ile belirteç belirteç eşleşir.

<!--en:4de4ee11-->
::: {.slide title="Alan İçi ve Genel Üretim Sıkıştırma Oranları"}

<!--en:1cd90361-->
[Belirteçleyiciler ve Diller Arası Doğurganlık]{.kicker}

<!--en:5769150b-->
1024 belirteçlik kısa roman belirteçleyicimizi OpenAI'ın 50 binlik `gpt2` ve 200 binlik `o200k_base` (GPT-4o) sözcük dağarcıklarıyla karşılaştırmak alan sıkıştırmasını ve diller arası **doğurganlığı** (sözcük başına belirteç) öne çıkarır:

<!--en:c1a4e08a-->
- **Alana uyum:** 1 binlik alan içi BPE modelimiz $2.72$ bayt/belirteç düzeyine ulaşarak kendisinden $50\times$ ve $200\times$ daha büyük sözcük dağarcıklarının ($4.06$ ve $4.20$ bayt/belirteç) sıkıştırmasının yaklaşık üçte ikisini yakalar.

<!--en:69eb5960-->
- **Çok dilli doğurganlık vergisi:** İngilizce merkezli `gpt2` altında İngilizce için $1.14$ değerine karşılık Yunanca **sözcük başına $7.33$ belirteç** gerektirir (sabit bir bağlam penceresine $6.4\times$ daha az metin sığar ve çıkarım maliyeti $6.4\times$ artar); çok dilli `o200k_base` Yunanca doğurganlığını $1.89$ düzeyine indirir.

<!--en:f030f707-->
::: {.slide title="Tuzaklar: Basamak Değeri Hizasızlığı ve Arızalı Belirteçler"}

<!--en:d4bc3e62-->
[Pratik Sistem Tuzakları]{.kicker}

<!--en:474a4782-->
Alt sözcük belirteçleme tercihleri modern büyük dil modellerinin ünlü iki davranışsal tuhaflığını doğrudan açıklar:

<!--en:dfb80c58-->
- **Aritmetik ve soldan sağa rakam parçalama:** `o200k_base` rakam dizilimlerini soldan sağa 3 karakterle sınırlayarak `"12345678"` dizgesini sağdan sola konumsal basamak değerleriyle (`12,345,678`) uyumsuz biçimde `['123', '456', '78']` olarak böler ve elde işlemlerini tutarsız belirteç sınırları boyunca kaymaya zorlar.

<!--en:373db615-->
- **Arızalı belirteçler (`' SolidGoldMagikarp'`):** Bir dizge (yüksek hacimli bir Reddit kullanıcı adı gibi) *belirteçleyicinin* eğitim taramasında sık geçip *dil modelinin* ön eğitim derleminden süzüldüğünde tek bir belirteç kimliği (`43453`) alır ve $\mathbf{E}_{43453}$ gömme satırı test zamanında rastgele ilklenmiş halde kalır.

<!--en:8e30207a-->
::: {.slide title="Kavram Kontrolü: BPE Sıra Düzeni, Düzenli İfade ve Doğurganlık"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:1d1aa995-->
BPE kodlama işleyişine ve üretim ön belirteçlemesine ilişkin kavrayışınızı sınayın:

<!--en:1b186310-->
1. **Sıra düzeni ve en soldaki çift:** Bir BPE belirteçleyicisinin sırasıyla iki birleştirme öğrendiğini varsayın: `('b', 'c') -> 256` (sıra 256) ve ardından `('a', 'b') -> 257` (sıra 257). `"abc"` dizgesi (a) doğru en düşük sıra kuralı ile (b) saf en soldaki uygulanabilir çift kuralı altında nasıl bölümlenir? Hangisi eğitim sonuyla eşleşir?

<!--en:707f2b15-->
2. **GPT-2 ön belirteçleme izi:** BPE birleştirmeleri çalışmadan önce `BPETokenizer.GPT2_PATTERN`, `"I've got 1234 cats!"` cümlesini tam olarak hangi parçalara böler?

<!--en:f1ba4425-->
3. **Bağlam penceresi kapasitesi:** Bir LLM 1024 belirteçlik bir bağlam penceresine sahipse ve `gpt2` belirteçleyicisini kullanıyorsa (İngilizce doğurganlığı $1.14$ belirteç/sözcük, Yunanca doğurganlığı $7.33$ belirteç/sözcük), tek bir bağlam penceresine kabaca kaç İngilizce sözcük ve kaç Yunanca sözcük sığar?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:a9d9cabd-->
1. **(a) En düşük sıra kuralı:** Önce `('b', 'c')` çiftini (sıra 256 < 257) birleştirerek `['a', 'bc']` (`[97, 256]`) üretir ve eğitimle eşleşir (eğitimde `('a', 'b')` henüz sayılmadan önce
  her `'bc'` zaten birleştirilmişti). **(b) En soldaki kuralı:** Hatalı biçimde önce `('a', 'b')` çiftini birleştirerek `['ab', 'c']` üretir.

<!--en:0ae1eea9-->
2. **Altı parça:** `['I', "'ve", ' got', ' 1234', ' cats', '!']` (kısaltma ayrılır, baştaki boşluk her sözcüğe ve rakam dizilimine bağlanır, sondaki noktalama işareti yalıtılır).

<!--en:92e74664-->
3. **~898 İngilizce sözcüğe karşılık ~140 Yunanca sözcük:** İngilizcede $1024 / 1.14 \approx 898$ sözcük sığarken Yunancada $1024 / 7.33 \approx 140$ sözcük sığar; etkin bağlam uzunluğunda $6.4\times$ azalma yaşanır.

<!--en:af43e260-->
::: {.slide title="Özet: Belirteçleme Şemalarının Karşılaştırması"}

<!--en:408fcbdb-->
[Temel Çıkarımlar]{.kicker}

<!--en:6eb2bee8-->
| Belirteçleme Şeması | Taban Alfabe | Sözcük Dağarcığı Boyutu $|\mathcal{V}|$ (*Time Machine*) | Dizi Uzunluğu $T$ | Sözcük Dağarcığı Dışı (OOV) Davranışı | Başlıca Mimari Ödünleşim |

<!--en:01233e9d-->
| **Karakter düzeyinde** | Normalleştirilmiş ASCII / Unicode karakterler | $27$ (normalleştirilmiş) ile $\sim 150\textrm{k}$ (Unicode) arası | $173{,}428$ | ASCII üzerinde yok; görülmeyen Unicode yazı sistemlerinde kırılır | Çok küçük softmax katmanı; ancak diziler $5\times$ daha uzundur ve anlamsal olarak zayıftır |

<!--en:cc6d03f5-->
| **Sözcük düzeyinde** | Boşlukla ayrılmış sözcük türleri | $4{,}579 + \texttt{<unk>}$ (derlemle sınırsız büyür) | $32{,}775$ | Görülmeyen sözcükler `<unk>` içine çöker | Kısa diziler; ancak devasa softmax katmanı ve ağır OOV/çekim seyrekliği |

<!--en:791b42e3-->
| **Ham UTF-8 baytları** | Tekil baytlar `0..255` | $256$ (değişmez evrensel) | $178{,}979$ | Her dildeki her dizgede **sıfır OOV** | Evrensel kapsama; ancak $5.5\times$ daha uzun diziler (ASCII dışı için $2\text{--}4\times$ ek uzama) |

<!--en:4b1d8442-->
::: {.slide title="Özet: Belirteçleme Şemalarının Karşılaştırması (Devamı)"}

<!--en:408fcbdb-2-->
[Temel Çıkarımlar]{.kicker}

<!--en:6eb2bee8-2-->
| Belirteçleme Şeması | Taban Alfabe | Sözcük Dağarcığı Boyutu $|\mathcal{V}|$ (*Time Machine*) | Dizi Uzunluğu $T$ | Sözcük Dağarcığı Dışı (OOV) Davranışı | Başlıca Mimari Ödünleşim |

<!--en:fcd4993c-->
| **Kısıtsız BPE** | UTF-8 baytları + açgözlü çift birleştirmeleri | Seçilen hiperparametre (örneğin $1{,}024$) | $\sim 62{,}000$ | **Sıfır OOV** (görülmeyen kökler baytlara döner) | Boşlukların üzerinden aşırı birleştirme yapar (`'of the '`), tek sözcük istatistiklerini parçalar |

<!--en:913d123b-->
| **Ön belirteçlemeli BPE (GPT-2 / Llama 3)** | Düzenli ifade parçaları + bayt düzeyinde BPE + yüksek kimlikli özeller | $1{,}024 + 3$ (örnek modelimiz) veya $50\textrm{k}\text{--}200\textrm{k}$ (üretim) | $65{,}741$ ($2.72$ B/belirteç) | **Sıfır OOV** + istem enjeksiyonuna karşı güvenli özel belirteçler | Dizi sıkıştırmasını, softmax maliyetini ve açık sözcük dağarcığını dengeleyen endüstri standardı |
