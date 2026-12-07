<!--en:325423f8-->
# Transformer Mimarileri

<!--en:e785897f-->
:numref:`chap_attention`, çok başlı dikkat katmanını, konumsal kodlamaları ve uzun bağlamlara ölçeklenen dikkat türevlerini geliştirdi. Bununla birlikte dikkat tek başına yalnızca bir belirteç karıştırma operatörüdür: belirteç başına doğrusal olmayan dönüşümler, artık bağlantılar ve normalleştirme olmadan dikkat katmanlarını üst üste dizmek eğitilebilir bir derin ağ vermez. Bu bölüm, dikkati eksiksiz **Transformer** mimarilerinde bir araya getirir :cite:`Vaswani.Shazeer.Parmar.ea.2017` ve bu mimarilerin nasıl eğitildiğini, sunulduğunu ve ölçeklendiğini inceler.

<!--en:2bb20a08-->
Nedensel yığını sıfırdan kurup eğiterek başlıyoruz. :numref:`sec_transformer-block`, ön normalleştirmeli bir artık akış (`RMSNorm` ve `SwiGLU`) içinde çok başlı dikkati konuma göre bir ileri beslemeli ağla eşleştirerek artık izdüşüm ölçeklemesinin ($1/\sqrt{2L}$) ve sorgu-anahtar normalleştirmesinin sinyal normlarını ve dikkat logitlerini derinlik boyunca neden sınırlı tuttuğunu gösterir. :numref:`sec_gpt`, bu nedensel blokları belirteç gömmeleri ile ağırlık bağlı bir dil modelleme başı arasına üst üste dizer, bayt düzeyinde bir GPT modelini WikiText-103 üzerinde eşleştirilmiş bir yinelemeli temel modele karşı eğitir, sıcaklık ve top-$k$ örneklemesini incelemek üzere ön eğitimli GPT-2 ağırlıklarını (`124M`) yükler ve modern açık ağırlıklı LLM'lerin paylaştığı mimari tarifi damıtır (:numref:`sec_modern-recipe`). Naif otoregresif üretim her adımda tüm ön eki yeniden hesapladığından, :numref:`sec_kv-cache` anahtar-değer önbelleğini tanıtır, donanım çatı çizgisi üzerinde hesaplama sınırlı ön doldurma ile bellek bant genişliği sınırlı kod çözmeyi karşılaştırır ve önbelleği baş sayısı (gruplu sorgu ve çoklu sorgu dikkati), kanal genişliği (düşük kerteli anahtar-değer izdüşümleri) ve dizi uzunluğu (dikkat yutaklı kayan pencereler) boyunca sıkıştırır.

<!--en:77ccb35a-->
Her görev nedensel metin üretimi değildir. :numref:`sec_transformer`, nedensel kod çözücüleri maskeli dil modelleme ile eğitilen çift yönlü kodlayıcılarla :cite:`Devlin.Chang.Lee.ea.2018` ve sabit boyutlu gizil darboğazlar dâhil :cite:`Jaegle.Gimeno.Brock.ea.2021` çapraz dikkatle birbirine bağlanan diziden diziye kodlayıcı-kod çözücülerle karşılaştırır. Ardından :numref:`sec_vision-transformer`, örtüşmeyen piksel yamalarını belirteç gömmelerine izdüşürerek çift yönlü kodlayıcıyı doğrudan görüntülere uygular :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` ve öğrenilmiş iki boyutlu konumsal yapıyı ve veri verimliliğini parametre sayısı eşleştirilmiş bir ResNet ile kıyaslar.

<!--en:fe1fa0b4-->
Son olarak ölçekleme ve koşullu hesaplamaya yöneliyoruz. :numref:`sec_scaling-laws`, parametreleri ($N \approx 12 L d^2$) ve eğitim FLOP sayılarını ($C \approx 6 N D$) sayar, 15 modelli bir ızgara eğitir, IsoFLOP eğrilerini ve hesaplama açısından en uygun bölüşümü çizmek için yayımlanmış Chinchilla kuvvet yasası uyumlarını :cite:`kaplan2020scaling,hoffmann2022training` kullanır ve yaşam boyu çıkarım maliyetinin modern ön eğitimi neden Chinchilla parametre başına belirteç oranının çok ötesinde eğitilmiş daha küçük modellere ittiğini açıklar. :numref:`sec_moe`, yoğun ileri beslemeli ağı yönlendirmeli uzmanlardan oluşan bir bankayla değiştirerek saklanan parametre kapasitesini belirteç başına FLOP sayısından ayırır :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017,fedus2022switch`, yardımcı kayıplı dengelemeyi kayıpsız yönlendirici ek girdisi denetimiyle karşılaştırır :cite:`Wang.Gao.Zeng.ea.2024` ve :numref:`sec_transformers-further-reading` normalleştirme yerleşimi, gizil dikkat ve spekülatif kod çözme genelindeki uzantıları tarar.

<!--en:e6c857bf-->
Transformer Mimarileri: Tek Bloktan Öncü Mimarilere<br>**artık akış · ön normalleştirme ve SwiGLU · GPT · KV önbelleği ve çatı çizgisi · kodlayıcılar ve ViT · ölçekleme yasaları · Uzmanlar Karışımı**

<!--en:296b0aa1-->
::: {.slide title="Dikkat Tek Başına Neden Yeterli Değildir?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:8fb6c38e-->
- **Belirteç başına doğrusal olmama eksikliği:** Konuma göre bir FFN olmadan üst üste dizilmiş dikkat katmanları her belirteç vektörü içinde hiyerarşik doğrusal olmayan öznitelikler sentezleyemez.

<!--en:5b46cad7-->
- **Derinlik kararsızlığı ve bant genişliği duvarları:** Derin yığınlar ön normalleştirmeli artık akışlar gerektirir ve üretim aşaması tüm $12 L d^2$ blok ağırlığını ve KV önbelleğini HBM üzerinden akıtır.

<!--en:4068a1dd-->
::: {.slide title="§{num:chap_transformers} Numaralı Bölümün Dört Mimari Sütunu"}

<!--en:c7d201c1-->
[Mimari Yol Haritası]{.kicker}

<!--en:253ff008-->
- **1. Kur ve eğit (§§{sec_transformer-block}–§{num:sec_gpt}):** Ön normalleştirme, `RMSNorm`, `QK-Norm`, $1/\sqrt{2L}$ ölçeklemesi, `SwiGLU` ve yalnızca kod çözücülü GPT ön eğitimi.

<!--en:af465b30-->
- **2. Sun ve sıkıştır (§{sec_kv-cache}):** KV önbellekleme, çatı çizgisi analizi, GQA, düşük kerteli MLA ve dikkat yutakları.

<!--en:a69656bd-->
- **3. Yeniden bağla ve ölçekle (§§{sec_transformer}–§{num:sec_moe}):** Kodlayıcılar, çapraz dikkat, ViT yamaları, Chinchilla ölçekleme yasaları ve seyrek Uzmanlar Karışımı (MoE).

<!--en:bf119ab2-->
::: {.slide title="§{num:chap_transformers} Numaralı Bölüm Boyunca Somut Tek GPU Kıyaslamaları"}

<!--en:ff9e6bb1-->
[İşleyen Örnekler]{.kicker}

<!--en:b30403f7-->
- Bu bölümdeki her mimari mekanizma, tek bir GPU üzerinde dakikalar içinde eğitilen veya profili çıkarılan tekrarlanabilir modeller üzerinde doğrulanır:

<!--en:f8ebc089-->
- **Uçtan uca doğrulama:** 32 katmanlı ilkleme denetimlerinden ve bayt düzeyinde WikiText-103 ön eğitiminden RTX 4090 çatı çizgisi profillemeye, 15 modelli ölçekleme ızgarasına ve 8 uzmanlı MoE yönlendirmesine kadar.

<!--en:9913bfa1-->
::: {.slide title="2017 Transformer Modelinden Modern Tarife"}

<!--en:688e3215-->
[Modern Tarif]{.kicker}

<!--en:aeced3fa-->
- Bu bölümdeki her model, varsayılanları öncü açık ağırlıklı LLM'lerle (`RMSNorm`, `RoPE`, `SwiGLU`, GQA/MLA, MoE) eşleşen tek bir parametreli kurucunun örneğidir.

<!--en:b3f79a21-->
- **Sırada (§{sec_transformer-block} Transformer Bloğu):** Ön normalleştirme yerleşimi, `RMSNorm`, `QK-Norm` ve `SwiGLU` belirteç çökmesini nasıl önler ve gradyanları derinlik boyunca nasıl dengeli tutar.
