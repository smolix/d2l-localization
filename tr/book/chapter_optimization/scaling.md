<!--en:5a3beed9-->
# Yukarı Ölçekleme

<!--en:408dded7-->
Sinir ağları küçük ölçekte geliştirilir ve büyük ölçekte devreye alınır. Milyarlarca parametreli bir ön eğitim çalıştırması öğrenme oranları üzerinde ızgara araması yapmayı kaldıramadığından uygulayıcılar hiperparametreleri aynı mimari ailesinden küçük bir **vekil model** üzerinde ayarlar ve hedef ölçeğe aktarır.

<!--en:4a3d2cb3-->
Derin öğrenme çerçevelerinde varsayılan olarak kullanılan **standart parametrelendirme** (SP) altında, katman ağırlıkları $1/\text{fan-in}$ varyansıyla ilklenir ve tüm katmanlar tek bir küresel $\eta$ öğrenme oranını paylaşır; bu durumda en uygun öğrenme oranı *model genişliği boyunca aktarılamaz*. Katman genişliği $n$ arttıkça tek bir Adam adımı gizli katman ön aktivasyonlarını $O(\eta n)$ mertebesinde değiştirir; çünkü $\Delta\mathbf{W}\,\mathbf{h}$ matris-vektör çarpımındaki $n$ terim, gelen $\mathbf{h}$ aktivasyonlarıyla işaret bakımından hizalanır. Sonuç olarak model genişledikçe en uygun öğrenme oranı aşağı doğru kayar.

<!--en:c36434dd-->
**Maksimal Güncelleme Parametrelendirmesi** ($\mu\text{P}$, :citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`), her katmanın öğrenme oranını ve çıktı çarpanını kendi *gelen bağlantı sayısı* (fan-in) ile *giden bağlantı sayısı* (fan-out) büyümesine göre ölçekleyerek bu kaymayı ortadan kaldırır ve $n \to \infty$ genişlik limitinde her gizli katmanın $\Theta(1)$ büyüklüğünde öznitelik güncellemeleri görmesini güvence altına alır. Bu bölümde $64\times$ genişliğindeki bir MLP genişlik aralığında ($n = 128$ değerinden $8{,}192$ değerine) SP altındaki öğrenme oranı kaymasını ölçecek, ilk adım ölçekleme kuralını türetecek, $\mu\text{P}$ kurallarını gerçekleştirip tek adımlık **koordinat denetimiyle** :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024` doğrulayacak, genişlikler arasında sıfır örnekli öğrenme oranı aktarımını gösterecek ve kuralları Transformer'lara, spektral normlu optimize edicilere ve derinliğe genişleteceğiz.

<!--en:bcccc463-->
## Standart Parametrelendirme Altında Öğrenme Oranı ve Genişlik

<!--en:af4af4fc-->
### Bir Genişlik Ailesi ve Öğrenme Oranı Kayması

<!--en:7589d0a5-->
Fashion-MNIST üzerinde gizli genişliği $n$, $\{128, 512, 2048, 8192\}$ değerleri arasında ($1.35 \times 10^5$ parametreden $1.41 \times 10^8$ parametreye) değişen üç gizli katmanlı bir ReLU MLP ele alalım. Her ağırlık matrisinin $n$ ile nasıl ölçeklendiğine dikkat edin:

<!--en:1835b8eb-->
* **Girdi katmanı (`fc_in`, $784 \to n$):** Gelen bağlantı sayısı sabittir ($784$), giden bağlantı sayısı $n$ ile büyür.

<!--en:f8c39e60-->
* **Gizli katmanlar (`fc_h1`, `fc_h2`, $n \to n$):** Hem gelen hem giden bağlantı sayısı $n$ ile büyür.

<!--en:3875366a-->
* **Çıktı okuma katmanı (`fc_out`, $n \to 10$):** Gelen bağlantı sayısı $n$ ile büyür, giden bağlantı sayısı sabittir ($10$).

<!--en:c63cee1e-->
Standart parametrelendirme altında her ağırlık matrisi $\mathcal{N}(0, 1/\text{fan-in})$ dağılımından ilklenir, ek girdiler sıfıra ayarlanır ve tüm parametreler tek bir $\eta$ Adam öğrenme oranını paylaşır. Önce $60{,}000$ Fashion-MNIST eğitim görüntüsünü düzleştirip normalleştirerek hızlandırıcıya yüklüyoruz:

<!--en:7e2c9b92-->
Ardından tüm parametrelerde tek bir Adam öğrenme oranı ve $\text{fan-in}^{-1/2}$ standart sapmasıyla ilklenen $784 \to n \to n \to n \to 10$ katmanlarına sahip `MLP(width)` modelini tanımlıyoruz:

<!--en:f6247999-->
En uygun öğrenme oranının $n$ genişliğiyle nasıl değiştiğini ölçmek üzere `train_mlp`, `arch(width)` modelini $400$ Adam adımı ($b = 512$) boyunca eğitir ve son $50$ adımın ortalama kaybını (ıraksayan çalıştırmalar için $2.5$ ile sınırlandırılmış olarak) döndürür:

<!--en:e97b1233-->
`sweep`, `print_optimum` ve `plot_sweep` yardımcıları genişlik, öğrenme oranı ve tohumlardan oluşan bir ızgara boyunca `train_mlp` fonksiyonunu değerlendirir, en uygun $\eta^\star(n)$ öğrenme oranının $n$ karşısındaki log–log eğimini uydurur ve tohum ortalamalı kayıp eğrilerini çizdirir:

<!--en:cf023828-->
Şimdi iki ortak tohum üzerinden $n \in \{128, 512, 2048, 8192\}$ genişlikleri ve logaritmik aralıklı $10$ öğrenme oranı $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ boyunca `MLP` üzerinde `sweep` çalıştırıyoruz:

<!--en:5b165635-->
Standart parametrelendirme altında genişlik büyüdükçe U biçimli kayıp eğrileri düzenli biçimde sola kayar: en uygun öğrenme oranı $16$–$32\times$ düşer ($128$ genişlikteki $\sim 3.9 \times 10^{-3}$ düzeyinden $8{,}192$ genişlikte $\sim 1$–$2 \times 10^{-4}$ düzeyine; $-0.7$ ile $-0.8$ arasında bir log–log eğimi). $128$ genişliğin en uygun öğrenme oranını doğrudan $8{,}192$ genişlikli modele uygulamak modeli kendi eğrisinin kararsız sağ kolunda çok yukarı iter ve $1{,}000\times$ daha büyük parametre sayısının kazancını tamamen siler.

<!--en:73940d49-->
### İlk Adam Adımında En Uygun Öğrenme Oranı Kayması

<!--en:97b482bf-->
$\eta^\star$ oranının $n$ genişliğiyle neden düşmesi gerektiğini görmek için $\mathbf{h} \in \mathbb{R}^n$ aktivasyon vektörünü $\mathbf{z} = \mathbf{W}\mathbf{h}$ çıktısına eşleyen kare bir $\mathbf{W} \in \mathbb{R}^{n \times n}$ gizli ağırlık matrisini ele alalım. İlkleme anında $W_{ij} \sim \mathcal{N}(0, 1/n)$ dağılımı $\mathbf{h}$ vektöründen bağımsız olduğundan her $z_i$ koordinatı $n$ değerinden bağımsız $\Theta(1)$ varyansına sahiptir.

<!--en:f9c50bae-->
Geri yayılımlı çıktı gradyanı $\boldsymbol{\delta} = \partial \ell / \partial \mathbf{z}$ olan tek bir örnek için ağırlık gradyanı $\mathbf{G} = \boldsymbol{\delta}\mathbf{h}^\top$ dış çarpımıdır. $1$. adımda Adam'ın yanlılığı düzeltilmiş güncellemesi $\Delta\mathbf{W} = -\eta\,\operatorname{sign}(\mathbf{G}) = -\eta\,\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$ olur. Aynı $\mathbf{h}$ aktivasyon vektörü üzerinde değerlendirildiğinde $z_i$ ön aktivasyonundaki kayma şöyle bulunur:

<!--en:9c11ca1e-->
burada $\overline{|h|} = \frac{1}{n}\sum_{j=1}^n |h_j| = \Theta(1)$ mertebesindedir. $\Delta W_{ij}$ ile $h_j$ ilintili olduğundan toplamdaki $n$ terimin tamamı aynı işareti paylaşır ve rastgele işaretli ilkleme terimleri gibi birbirini götürmek ($O(\sqrt{n})$) yerine uyumlu biçimde üst üste eklenir ($O(n)$). $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ öznitelik güncellemesini $n$ genişliğine karşı değişmez tutmak için gelen bağlantı sayısı $n$ olan bir gizli matrisin öğrenme oranı **$\eta \propto 1/n$** kuralıyla ölçeklenmelidir (log–log eğimi $-1$; tam MLP üzerindeki $-0.7$ ila $-0.8$ deneysel eğimi, $n \times n$ gizli matrisler ile gelen bağlantı sayısı sabit girdi katmanı ve ek girdiler arasındaki uzlaşmayı yansıtır).

<!--en:4f96f93f-->
## Maksimal Güncelleme Parametrelendirmesi ($\mu\text{P}$)

<!--en:566a00a4-->
### $\mu\text{P}$ Ölçekleme Kuralları

<!--en:3045c227-->
Farklı gelen bağlantı ölçeklemelerine sahip katmanlara tek bir küresel öğrenme oranı dayatmak yerine **Maksimal Güncelleme Parametrelendirmesi** ($\mu\text{P}$, :citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`), $m = n / n_{\text{base}}$ **genişlik çarpanı** aracılığıyla her katmanı bir referans **temel genişlik** $n_{\text{base}}$ değerine göre ölçekler (:numref:`tab_mup-rules`):

<!--en:eeb982ac-->
1. **Girdi ağırlıkları ve tek boyutlu ek girdiler/normlar (sabit gelen bağlantı sayısı):** $1/\text{fan-in}$ başlangıç varyansını ve $\eta$ öğrenme oranını değiştirmeden tutun.

<!--en:e7f61de5-->
2. **Gizli matrisler (gelen ve giden bağlantı sayısı $\propto n$):** $1/\text{fan-in} = 1/n$ başlangıç varyansını koruyun ve her genişlikte $(\eta / m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ olması için Adam öğrenme oranını **$\eta / m$** olarak ölçekleyin.

<!--en:7ed835f9-->
3. **Çıktı okuma matrisi (gelen bağlantı sayısı $\propto n$, sabit giden bağlantı sayısı):** Hem $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ hem de $\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$ çıktı logitlerine $n$ ilintili terimi topladığından $\mathbf{W}_{\text{out}}$ elemanları $O(1/\sqrt{n})$ yerine $O(1/n)$ büyüklüğünde olmalıdır. Ölçeklenmemiş ağırlık ilkleme varyansını $1/n_{\text{base}}$ değerinde sabitlemek, ileri geçişte çıktı logitlerini **$1/m$** ile çarpmak ve Adam öğrenme oranını $\eta$ değerinde tutmak hem etkin çıktı ağırlıklarının hem de güncellemelerinin $O(1/n)$ olarak ölçeklenmesini sağlayarak her genişlikte $\Theta(1)$ logit güncellemeleri üretir.

<!--en:d90f09c6-->
:$m = n/n_{\textrm{base}}$ genişlik çarpanıyla $n_{\textrm{base}}$ temel genişliğine göre Adam için Maksimal Güncelleme Parametrelendirmesi ($\mu\text{P}$) kuralları.

<!--en:6387d4da-->
| Parametre grubu | Başlangıç varyansı | Adam öğrenme oranı | İleri geçiş çarpanı |

<!--en:7b26e829-->
| Girdi ağırlıkları ve tüm ek girdiler | $1/\textrm{fan-in}$ (ek girdi değeri $0$) | $\eta$ | $1$ |

<!--en:61e6392f-->
| Gizli matrisler ($n \times n$) | $1/\textrm{fan-in} = 1/n$ | $\eta / m$ | $1$ |

<!--en:eb55f245-->
| Çıktı okuma katmanı ($n \times d_{\text{out}}$) | $1/n_{\textrm{base}}$ | $\eta$ | $1/m$ |

<!--en:47f4466b-->
*(`base_width=8192` seçmek en büyük genişlik olan $n = 8{,}192$ noktasında `MuMLP` modelini `MLP` ile özdeş kılarak yukarıdaki SP taramasıyla doğrudan karşılaştırmaya olanak tanır; üretimde ise `base_width` küçük vekil genişliğe ayarlanır ve $m > 1$ hedef modele doğru yukarı ölçekler.)*

<!--en:f9ef91fe-->
### Koordinat Denetimi ve Öğrenme Oranı Aktarımı

<!--en:a1745e33-->
Bir tarama başlatmadan önce bir $\mu\text{P}$ gerçekleştirimini doğrulamak için **koordinat denetimi** :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024`, $n \in \{128, 256, \ldots, 8192\}$ genişlikleri boyunca tek bir Adam adımı atar ve `activations` ile `coord_check` aracılığıyla her katmanın ortalama mutlak aktivasyonunu $\overline{|h_\ell|}$ ölçer:

<!--en:e4399e60-->
$128$ genişliğin en uygun öğrenme oranı `lr_128` değerinde yedi genişlik ($n \in \{128, 256, \ldots, 8192\}$) boyunca standart parametrelendirmeli `MLP` üzerinde `coord_check` çalıştırmak genişlikle birlikte şiddetli aktivasyon patlamasını ortaya koyar:

<!--en:f73ce608-->
Temel genişlik öğrenme oranı `lr_base` değerinde `MuMLP` üzerinde bire bir aynı tek adımlık `coord_check` denetimini çalıştırmak, $\mu\text{P}$ kurallarının her üç gizli katmanı ve çıktı logitlerini genişlikler boyunca değişmez tuttuğunu doğrular:

<!--en:c4ffb6a5-->
SP (`MLP`) altında $2$. katman, $3$. katman ve çıktı logitleri en büyük genişliklerde sırasıyla $O(n)$, $O(n^2)$ ve $O(n^3)$ büyümesine yaklaşır (tek bir adım sonrasında logitler $128$ genişlikten $8{,}192$ genişliğe yaklaşık $1{,}000\times$ yükselir). $\mu\text{P}$ (`MuMLP`) altında ise her katmanın aktivasyon ve logit ölçeği yedi genişliğin tamamında düz kalır.

<!--en:331675f0-->
$400$ adımlık öğrenme oranı taramasını $\mu\text{P}$ altında yinelemek, en uygun öğrenme oranının $64\times$ genişlik aralığının tamamında hizalandığını doğrular:

<!--en:31e73122-->
Son olarak hem SP hem de $\mu\text{P}$ altında dar $128$ genişlikli vekil üzerinde ayarlanan öğrenme oranını aktarmak ile doğrudan $8{,}192$ genişlikte ayar yapmak arasında $8{,}192$ genişlikte ulaşılan eğitim kaybını karşılaştırıyoruz:

<!--en:27fd3c74-->
$\mu\text{P}$ altında $\eta^\star(n)$ değerinin log–log eğimi SP altındaki $-0.7$ veya daha dik değerinden sıfır yakınına çöker ($64\times$ genişlik aralığı boyunca optimum en fazla bir ızgara adımı oynar): $128$ genişlikte ayarlanan öğrenme oranını doğrudan $8{,}192$ genişliğe aktarmak, SP altındaki $0.10\text{--}0.15$ natlık cezaya karşılık yalnızca $\le 0.003$ nat alt-uygunluk doğurur (tohum gürültüsünün oldukça altında).

<!--en:e827a369-->
## Transformer'lara ve Spektral Optimize Edicilere Uzantılar

<!--en:69e119cb-->
### Bir Transformer İçin $\mu\text{P}$ Kuralları

<!--en:268db817-->
Model boyutu $d$ ve genişlik çarpanı $m = d / d_{\text{base}}$ olan `TinyLM` (:numref:`subsec_tinylm`) gibi bir Transformer mimarisine $\mu\text{P}$ uygulamak, dikkat logitleri için ek bir kuralla birlikte bire bir aynı gelen/giden bağlantı sınıflandırmasını izler (:numref:`tab_mup-transformer`): öğrenilen sorgu ve anahtar vektörleri eğitim sırasında hizalandığından $d_k \propto d$ baş boyutu üzerindeki $\mathbf{q}^\top\mathbf{k}$ iç çarpımları $O(d_k)$ mertebesinde büyür ve dikkatin $1/d_k$ ile ölçeklenmesini gerektirir (standart $1/\sqrt{d_k}$ ölçeklemesine göre ek bir $1/\sqrt{m}$ çarpanı :cite:`Yang.Hu.Babuschkin.ea.2022`).

<!--en:dce81039-->
:Adam altında bir Transformer için Maksimal Güncelleme Parametrelendirmesi ($\mu\text{P}$) kuralları ($m = d/d_{\textrm{base}}$).

<!--en:5544c29e-->
| Bileşen | Ölçekleme gerekçesi | $\mu\text{P}$ kuralı |

<!--en:b2ca103d-->
| Gömmeler, 1B ek girdiler, LayerNorm ölçek/kaydırmaları | Sabit gelen bağlantı sayısı (tablodan arama veya eleman bazlı) | Öğrenme oranı $\eta$ |

<!--en:b7eead8a-->
| İç blok matrisleri (`qkv`, `proj`, `mlp1`, `mlp2`) | Hem gelen hem giden bağlantı sayısı $\propto d$ | Öğrenme oranı $\eta/m$, ilkleme varyansı $1/\text{fan-in}$ |

<!--en:bacec1e1-->
| Çıktı okuma başlığı `head` | Gelen bağlantı sayısı $\propto d$, sabit sözcük dağarcığı boyutu $V$ | İlkleme varyansı $1/d_{\text{base}}$, logitler $\times 1/m$, öğrenme oranı $\eta$ |

<!--en:9233479a-->
| Dikkat iç çarpım puanları | Hizalanmış $d_k$ boyutlu vektörlerin iç çarpımı | Puanları $1/d_k$ ile ölçekleyin (ek $1/\sqrt{m}$ çarpanı) |

<!--en:0594f77c-->
| Artık dallar ($L$ derinliği de büyüdüğünde) | Artık akışta $L$ dal çıktısı toplanır | Her dalı $L_{\text{base}}/L$ ile çarpın (:numref:`subsec_scaling-depth`) |

<!--en:4f055d08-->
### Spektral Ölçekleme Koşulu ve Muon

<!--en:b6a05429-->
:citet:`Yang.Simon.Bernstein.2023` çalışmasının gösterdiği üzere tüm $\mu\text{P}$ kuralları tek bir operatör normu ilkesi altında birleştirilebilir: $\|\mathbf{h}\|_2 = \Theta(\sqrt{d_{\text{in}}})$ olan $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ vektörünü $\|\mathbf{z}\|_2 = \Theta(\sqrt{d_{\text{out}}})$ olan $\mathbf{z} \in \mathbb{R}^{d_{\text{out}}}$ vektörüne eşleyen bir katmanda eleman bazlı $\Theta(1)$ aktivasyonlarını ve güncellemelerini korumak, hem $\mathbf{W}$ ağırlık matrisinin hem de $\Delta\mathbf{W}$ güncellemesinin aşağıdaki spektral norma sahip olmasını gerektirir:

<!--en:fa248568-->
Kare bir $n \times n$ gizli matris için :eqref:`eq_spectral_condition` bağıntısı $\|\Delta\mathbf{W}\|_2 = \Theta(1)$ koşulunu dayatır. Adam altında kerte-$1$ bir işaret güncellemesi $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n)$ normuna sahiptir ve $\eta \propto 1/n$ gerektirir. Muon altında (:numref:`sec_muon`) dikleştirilmiş $\mathrm{NS}_5(\cdot)$ güncellemesi yapısı gereği birim spektral norma sahiptir; $\sqrt{d_{\text{out}}/d_{\text{in}}}$ ile ölçeklendiğinde :cite:`Bernstein.2025` öğrenme oranı hiçbir $1/m$ düzeltmesine gerek kalmadan genişlikler arasında doğrudan aktarılır (:numref:`sec_muon` içindeki AdamW ile eşleştirilmiş $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$ çarpanı ise $\Theta(\eta\sqrt{n})$ spektral normuna sahiptir ve bu yüzden $\eta \propto 1/\sqrt{n}$ olarak ölçeklenir; Alıştırma :exref:`ex_scaling-spectral`).

<!--en:868a1b58-->
### Derinlik, Ağırlık Sönümü ve Sonlu Boyut

<!--en:9e0d2250-->
Şimdiye dek yalnızca genişliği değiştirdik. Gerçek bir yukarı ölçekleme katman da ekler ve AdamW altında ağırlık sönümünün öğrenme oranına yapılan değişikliği izlemesi gerekir. Her ikisi de kendine özgü bir kurala ihtiyaç duyar.

<!--en:dba6e1cd-->
Önce derinliği ele alalım. $L$ artık bloktan oluşan bir ağda artık akış $L$ dal çıktısının toplamıdır. Her dal $\Theta(1)$ katkı yaparsa toplam $L$ ile büyür; her blok çıktıyı hareket ettirdiğinden tek bir optimize edici adımının etkisi de aynı biçimde büyür. Çözüm logit çarpanıyla aynı biçimdedir: her artık dalı $(L_{\text{base}}/L)^{\alpha}$ ile çarpmak. Bunun için iki üs önerilir. $\alpha = 1/2$ seçiminde dal çıktıları ilkleme anında oldukları gibi bağımsız rastgele terimler biçiminde toplanır :cite:`Bordelon.Noci.Li.ea.2024,Yang.Yu.Zhu.ea.2024`. $\alpha = 1$ seçiminde ise eğitim aralarında ilinti kurduktan sonra dönüştükleri gibi hizalanmış terimler biçiminde toplanır. Okuma katmanına $1/\sqrt{n}$ değil de $1/n$ çarpanını veren argüman da buydu. :citet:`Dey.Zhang.Noci.ea.2025`, Transformer'larda $L$ büyüdükçe her bloğun öznitelik öğrenmeyi sürdürmesini yalnızca $\alpha = 1$ seçiminin sağladığını ve bu durumda öğrenme oranının genişlikte olduğu gibi derinlik boyunca da aktarıldığını bulur.

<!--en:b1564ca7-->
Sırada ağırlık sönümü vardır. AdamW altında $\tau = 1/(\eta\lambda)$ sönüm zaman ölçeği ağırlıkların kendi denge normlarına ne kadar hızlı yaklaştığını belirler (:numref:`sec_adam`). Bir katmanın öğrenme oranını $m$ değerine bölüp $\lambda$ parametresine dokunmayan bir kural o katmanın $\tau$ zaman ölçeğini $m$ kat büyütür; dolayısıyla geniş model, üzerinde ayar yapıldığı küçük modelden farklı biçimde düzenlileştirilmiş olur. Tutarlı bir seçim $\tau$ değerini sabit tutmaktır: $\eta$ oranının $m$ değerine bölündüğü her yerde $\lambda$ katsayısını $m$ ile çarpın :cite:`Wang.Aitchison.2025`.

<!--en:05fb4210-->
Son olarak bu kuralların tamamı yalnızca sonsuz boyut limitinde tamdır. Uygulamadaki genişliklerde optimum yine de biraz kayar; kendi taramamızda bir ızgara adımı oynamıştı. Bu nedenle aktarılan bir öğrenme oranı hedef boyutta yapılacak bir taramanın ikamesi olarak değil, dar bir taramanın merkezi olarak kullanılmalıdır.

<!--en:30ac03ff-->
## Özet

<!--en:21fa2891-->
Standart parametrelendirme altında tek bir Adam adımı gelen bağlantı sayısı $n$ olan bir gizli katmanın çıktısını $\Theta(\eta n)$ mertebesinde değiştirerek ağ genişledikçe en uygun $\eta^\star(n)$ öğrenme oranının aşağı kaymasına neden olur. **Maksimal Güncelleme Parametrelendirmesi** ($\mu\text{P}$) gizli matris öğrenme oranlarını $1/m$ ($m = n/n_{\text{base}}$ olmak üzere) ile ölçekler, logitleri $1/m$ ile ölçeklerken çıktı katmanı ilkleme varyansını $1/n_{\text{base}}$ değerinde sabitler ve Transformer dikkat puanlarını $1/d_k$ ile ölçekleyerek genişlikler arasında $\Theta(1)$ öznitelik güncellemelerine ve sıfır örnekli öğrenme oranı aktarımına ulaşır. Tek adımlık bir **koordinat denetimi**, geometrik olarak artan bir genişlik dizisi boyunca bir optimize edici adımından sonra katman aktivasyon büyüklüklerinin düz kaldığını doğrular. Hiperparametre aktarımını tam ölçek büyütmelere genişletmek ek olarak artık dalları derinlikle $L_{\text{base}}/L$ oranında ölçekler ve katman öğrenme oranları değiştikçe $\tau = 1/(\eta\lambda)$ AdamW sönüm zaman ölçeğini sabit tutarak hedef ölçekteki dar taramaların çevresinde merkezlenebileceği asimptotik bir dayanak sağlar.

<!--en:2294243a-->
## Alıştırmalar

<!--en:eb385a8a-->
1. [code] **Koordinat denetimiyle bozuk $\mu\text{P}$ kurallarını tanılama.** `MuMLP` içinde `base_width=128` ayarlayın ve `lr_128` oranında `coord_check` kullanarak kasıtlı üç hatayı teker teker sınayın: (a) $1/m$ logit çarpanını atlamak, (b) $\eta/m$ gizli öğrenme oranı ölçeklemesini atlamak ve (c) gizli öğrenme oranını $\eta/m^2$ ile ölçeklemek. `coord_check` denetiminin hangi hataları anında yakaladığını ve güncellemeleri aşırı küçültmenin ($\eta/m^2$) saptanması için neden çok adımlı bir kayıp taraması gerektiğini belirleyin.
   :exlabel:`ex_scaling-breaking-mup`

<!--en:2edbcc08-->
1. [code] **Referans temel genişliğin etkisi.** $\{128, 512, 2048, 8192\}$ genişlikleri boyunca `base_width=128` ile $\mu\text{P}$ taramasını yeniden çalıştırın, $\eta^\star(n)$ değerinin log–log eğiminin sıfır yakınında kaldığını doğrulayın ve $8{,}192$ genişlikteki kayıp farkını hangi sabit oranın (girdi-gizli katman öğrenme oranı oranı mı yoksa başlangıç logit ölçeği mi) açıkladığını belirleyin.
   :exlabel:`ex_scaling-base`

<!--en:539b6328-->
1. **Katmanlar ve optimize ediciler genelinde spektral norm koşulu.** ● :eqref:`eq_spectral_condition` koşulunu kullanarak :numref:`tab_mup-rules` içindeki $\mu\text{P}$ kurallarının kerte-$1$ bir Adam adımı altında girdi, gizli ve çıktı katmanlarına $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ spektral normlu güncellemeler verdiğini doğrulayın ve `TinyLM` modelinin dört blok matrisi üzerinde Muon (:numref:`sec_muon`) için gereken $\eta$ genişlik ölçeklemesini türetin.
   :exlabel:`ex_scaling-spectral`

<!--en:8547f990-->
1. [code] **`TinyLM` üzerinde $\mu\text{P}$ ve koordinat denetimi gerçekleştirimi.** ● `d_model` $\in \{64, 128, 256, 512, 1024\}$ (`num_heads=2`, `base_width=64`) boyunca `d2l.TinyLM` modeline :numref:`tab_mup-transformer` kurallarını uygulayın ve $\eta = 3 \times 10^{-3}$ değerinde tek adımlık bir koordinat denetimiyle tüm alt katman çıktı ve logit büyüklüklerinin genişlikle düz kaldığını doğrulayın.
   :exlabel:`ex_scaling-tinylm`

<!--en:599e7d9e-->
[Tartışmalar](https://d2l.discourse.group/t/36766)

<!--en:0d4ec1de-->
Genişlik parametrelendirmesi ve μP ölçeklemesi<br>**standart parametrelendirme kayması · uyumlu ilk Adam adımı · Maksimal Güncelleme Parametrelendirmesi (μP) · koordinat denetimi · spektral ölçekleme**

<!--en:a9b4c0e7-->
::: {.slide title="Ağlar Genişledikçe Vekil Öğrenme Oranları Neden Başarısız Olur?"}

<!--en:e02fdbdc-->
[Motivasyon]{.kicker}

<!--en:0ec76e5d-->
- **Standart parametrelendirme (SP) kayması:** Adam'ı dar bir vekil üzerinde ayarlayıp ($n = 128$, $\eta^\star \approx 3.9 \times 10^{-3}$) $64\times$ daha geniş bir ağa ($n = 8{,}192$) aktarmak, $\eta^\star$ oranı $16\times$ aşağı kaydığı için $1{,}000\times$ parametre artışının tüm kazancını siler (yeniden ayarlanan $\approx 0.23$ kayba karşılık $\approx 0.34$).

<!--en:cb5655ed-->
- **Maksimal Güncelleme Parametrelendirmesi ($\mu\text{P}$, Yang vd., 2022):** Katman öğrenme oranlarını ve okuma çarpanlarını $m = n/n_{\text{base}}$ ile ölçekleyerek $\eta^\star$ değerinin genişlikler arasında sıfır örnekli aktarılmasını sağlar.

<!--en:a92db96d-->
::: {.slide title="Ağ Genişlikleri Boyunca Gelen ve Giden Bağlantı Büyümesi"}

<!--en:66082fdf-->
[Katman Sınıflandırması]{.kicker}

<!--en:5fa92e00-->
$n \in \{128, 512, 2048, 8192\}$ boyunca $784 \to n \to n \to n \to 10$ yapısındaki 3 gizli katmanlı ReLU MLP modelimizde dört doğrusal katman üç ayrı ölçekleme sınıfına girer:

<!--en:06963a03-->
- **1. Girdi katmanı (`fc_in`, $784 \to n$):** Gelen bağlantı sayısı sabittir ($784$); yalnızca giden bağlantı sayısı $n$ ile büyür.

<!--en:c0cdd7e7-->
- **2. Gizli katmanlar (`fc_h1`, `fc_h2`, $n \to n$):** **Hem gelen hem giden bağlantı sayısı $n$ ile büyür**.

<!--en:ca2b2b6e-->
- **3. Çıktı okuma katmanı (`fc_out`, $n \to 10$):** **Gelen bağlantı sayısı $n$ ile büyür**; giden bağlantı sayısı sabittir ($10$).

<!--en:9e3df0b0-->
- **Standart parametrelendirme (SP):** Her ağırlık matrisini $\mathcal{N}(0, 1/\text{fan-in})$ ile, ek girdileri $0$ ile ilkler ve tüm katmanlara tek bir küresel $\eta$ Adam öğrenme oranı atar.

<!--en:98d8af54-->
::: {.slide title="SP Altında En Uygun Öğrenme Oranı 16–32× Aşağı Kayar"}

<!--en:fac34e8c-->
[SP Kaymasını Ölçme]{.kicker}

<!--en:efdd57f4-->
- $n \in \{128, 512, 2048, 8192\}$ genişlikleri için $400$ adım boyunca ($b = 512$, $2$ tohum) logaritmik aralıklı $10$ öğrenme oranı $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ üzerinde Adam taraması:
  - Genişlik $n$ değeri $64\times$ ($128 \to 8{,}192$) arttıkça U biçimli kayıp eğrileri düzenli olarak sola kayar.
  - En uygun öğrenme oranı **$-0.7$ ila $-0.8$** log–log eğimiyle **$16\text{--}32\times$** düşer.
  - Genişlik $8{,}192$ olduğunda $128$ genişliğin optimumu eğrinin kararsız sağ duvarında çok yukarıda kalır.

<!--en:78770f42-->
::: {.slide title="İlkleme Θ(1) İken Adam'ın 1. Adımı Neden Θ(ηn) Olur?"}

<!--en:dee534f1-->
[Uyumlu ve Uyumsuz Toplamlar]{.kicker}

<!--en:405a434c-->
- **İlkleme anında (uyumsuz rastgele işaretler $\to \Theta(1)$):** $W_{ij} \sim \mathcal{N}(0, 1/n)$ dağılımı $h_j = \Theta(1)$ değerinden bağımsızdır; bu yüzden $z_i = \sum_{j=1}^n W_{ij}h_j$ kareler toplamıyla $\operatorname{Var}(z_i) = \Theta(1)$ verir.

<!--en:668c78db-->
- **1 Adam adımından sonra (hizalanmış işaretler $\to \Theta(\eta n)$):** $\Delta\mathbf{W} = -\eta\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$ her işareti $\mathbf{h}$ ile hizalar:
  $$(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\,\operatorname{sign}(\delta_i)\sum_{j=1}^n |h_j| = -\eta\,\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$$

<!--en:abc1acbb-->
::: {.slide title="Gelen Bağlantı Yasası: Tek Adam Adımı Çıktıları Θ(ηn) Kaydırır"}

<!--en:f63f6636-->
[Nicel Ölçekleme Dökümü]{.kicker}

<!--en:c9a3266a-->
$|h_j| > 0$ olan $n$ terimin tamamı aynı işaretle toplandığından tek bir Adam adımı bir gizli birimin ön aktivasyonunu başlangıçtaki $\Theta(1)$ ölçeğine göre $\Theta(\eta n)$ kadar değiştirir:

<!--en:d1d6637e-->
| Gizli genişlik $n$ | `fc_h1`, `fc_h2`, `fc_out` gelen bağlantı sayısı | $\eta = 2^{-8} \approx 0.0039$ değerinde ilk adım öznitelik kayması $\eta n$ | Sabit $\eta = 0.0039$ altındaki rejim |

<!--en:6babbe25-->
| **$n = 128$** | $128$ | $0.50\times$ aktivasyon ölçeği | Kararlı öznitelik iyileştirmesi |

<!--en:7dde032b-->
| **$n = 512$** | $512$ | $2.00\times$ aktivasyon ölçeği | Orta büyüklükte adım |

<!--en:7433560c-->
| **$n = 2{,}048$** | $2{,}048$ | $8.00\times$ aktivasyon ölçeği | Başlangıç temsilini aşar |

<!--en:652c441d-->
| **$n = 8{,}192$** | $8{,}192$ | **$32.0\times$ aktivasyon ölçeği** | **Yıkıcı katman patlaması** |

<!--en:c70c90f7-->
**Gizli öğrenme oranları neden $1/n$ olarak ölçeklenmelidir:** Genişlikler boyunca $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ değişmezliğini korumak, gelen bağlantı sayısı $n$ olan her gizli matrisin Adam öğrenme oranını **$\eta_{\text{hidden}} \propto 1/n$** (log–log eğimi $-1$) biçiminde ölçeklemeyi gerektirir.

<!--en:8fd9dce5-->
::: {.slide title="Adam İçin Maksimal Güncelleme Parametrelendirmesi (μP) Kuralları"}

<!--en:9d201f65-->
[Katman Bazlı Üç Kural]{.kicker}

<!--en:07670065-->
- $m = n / n_{\text{base}}$ genişlik çarpanıyla $n_{\text{base}}$ temel genişliğine göre $\mu\text{P}$ (Yang vd., 2022), $m \to \infty$ iken her katmanın aktivasyonlarını ve güncellemelerini $\Theta(1)$ mertebesinde tutar:
  - **1. Girdi ağırlıkları ve 1B ek girdiler:** İlkleme varyansı $1/\text{fan-in}$, Adam öğrenme oranı $\eta$.
  - **2. Gizli matrisler ($n \times n$):** İlkleme varyansı $1/n$, ölçeklenmiş Adam öğrenme oranı **$\eta / m$**.
  - **3. Çıktı okuma katmanı ($n \to d_{\text{out}}$):** İlkleme varyansı **$1/n_{\text{base}}$**, Adam öğrenme oranı $\eta$, ileri geçiş çarpanı **$1/m$**.

<!--en:d8939ca9-->
::: {.slide title="Çıktı Katmanında Ortalama Alma (1/n) ve Temel Genişlik"}

<!--en:4d5ce1ee-->
[Çıktı Ölçeklemesi ve Referans Dayanağı]{.kicker}

<!--en:536ba6fc-->
- **1. Okuma ağırlığı güncellemesi $\frac{1}{m}\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$:** İşaretçe hizalanmış $n$ terimi toplar; logitleri $m = n/n_{\text{base}}$ değerine bölmek $\eta$ öğrenme oranında logit güncellemesini $\Theta(1)$ tutar.

<!--en:1dcaade6-->
- **2. Gelen öznitelik güncellemesi $\frac{1}{m}\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$:** Hizalanmış $\Delta\mathbf{h}$, $|\frac{1}{m}W_{\text{out},ij}|$ büyüklüğünde $n$ terimi toplar; ölçeklenmemiş ilkleme varyansını $1/n_{\text{base}}$ değerinde tutmak etkin ağırlıkları $O(1/n)$ yapar ve toplamı $\Theta(1)$ düzeyinde korur.

<!--en:48fe6108-->
- **Temel genişlik $n_{\text{base}}$:** $n = n_{\text{base}}$ ($m = 1$) noktasında $\mu\text{P}$, SP ile bire bir çakışır.

<!--en:b975586f-->
::: {.slide title="15 Satır Kodla μP Gerçekleştirimi"}

<!--en:7387d4d7-->
[Standart Parametrelendirmeden Alt Sınıf Türetme]{.kicker}

<!--en:33500d1b-->
- `base_width=8192` ($n = 8{,}192$ noktasında $m = 1$) seçmek en geniş ağda `MuMLP` modelini `MLP` ile özdeş kılar; böylece her iki tarama da $n = 8{,}192$ noktasında bire bir aynı dayanağı paylaşır:
  - **Kural 3 (`__init__`):** Varyansın $\frac{1}{n} \cdot \frac{n}{n_{\text{base}}} = \frac{1}{n_{\text{base}}}$ olması için ($1/\sqrt{n}$ standart sapmasıyla ilklenen) `fc_out` ağırlıklarını $\sqrt{m} = \sqrt{n / n_{\text{base}}}$ ile çarpın.
  - **Kural 3 (`forward`):** `fc_out` içine giren öznitelikleri $m$ değerine bölün.
  - **Kural 2 (`configure_adam`):** Gizli matris öğrenme oranını `lr / self.m` olarak ayarlayın.

<!--en:0cab36e2-->
::: {.slide title="Tek Adımlık Koordinat Denetimi: SP O(n³) Hızıyla Patlar"}

<!--en:52ccdc68-->
[Eğitimden Önce Ölçeklemeyi Doğrulama]{.kicker}

<!--en:18cd5ae7-->
- **Koordinat denetimi** (Yang vd., 2022), $n \in \{128, 256, \ldots, 8192\}$ genişlikleri boyunca tek bir mini yığın üzerinde **1 Adam adımı** atar ve her katmanın ortalama mutlak aktivasyonunu $\overline{|h_\ell|}$ çizdirir.

<!--en:d06cb3c5-->
- **Standart parametrelendirme (`MLP`) altında:**
  - **Katman 1 (`fc_in`, gelen bağlantı sayısı $784$):** Tüm genişliklerde düzdür ($\Theta(1)$).
  - **Katman 2 (`fc_h1`, gelen bağlantı sayısı $n$):** Genişlikle doğrusal olarak **$O(n)$** hızında büyür (eğim $+1$).
  - **Katman 3 (`fc_h2`):** Katman 2'nin girdi patlamasını kendi $O(n)$ güncellemesiyle katlayarak **$O(n^2)$** hızında büyür (eğim $+2$).
  - **Çıktı logitleri (`fc_out`):** Genişlik aralığı boyunca yaklaşık $1{,}000\times$ yükselerek en büyük genişliklerde **$O(n^3)$** mertebesine yaklaşır (eğim $+3$).

<!--en:9bd53b1e-->
::: {.slide title="μP Altında Her Katmanın Koordinat Denetimi Düzdür"}

<!--en:286aad5d-->
[Genişlikten Bağımsız Öznitelik Güncellemeleri]{.kicker}

<!--en:9e229c1a-->
- $n \in \{128, 256, \ldots, 8192\}$ boyunca `MuMLP` üzerinde bire bir aynı 1 adımlık koordinat denetimini çalıştırmak **tamamen düz dört eğri** üretir (her katmanda ve her genişlikte $\Theta(1)$).

<!--en:f71d1e81-->
- **Unutulmaması gereken tanılama bakışımsızlığı:**
  - Koordinat denetiminde yükselen eğriler hatalı bir $\mu\text{P}$ gerçekleştirimini (örneğin $1/m$ logit ölçeğini veya $\eta/m$ gizli öğrenme oranını unutmayı) anında **ele verir**.
  - Düz eğriler *patlayan* güncellemeleri ($\gg \Theta(1)$) eler; ancak aşırı küçültülmüş bir öğrenme oranı da ($\eta/m^2$ gibi) ağırlıklar ilkleme noktasından neredeyse hiç kıpırdamadığı için 1 adım sonunda düz görünür.

<!--en:3ebfccd2-->
::: {.slide title="μP Altında Genişlikler Boyunca Sıfır Örnekli Öğrenme Oranı Aktarımı"}

<!--en:bafccee3-->
[64× Genişlik Aralığında Hizalanmış Optimumlar]{.kicker}

<!--en:64f9204f-->
- $\mu\text{P}$ altında $n \in \{128, 512, 2048, 8192\}$ boyunca $400$ adımlık öğrenme oranı taramasının yinelenmesi:
  - U biçimli eğriler artık $64\times$ genişlik aralığının tamamında (135K ile 141M parametre arası) **dikey olarak hizalanır**.
  - En uygun $\eta^\star(n)$ değerinin log–log eğimi SP altındaki yaklaşık $-0.7$ değerinden **sıfır yakınına**, en fazla yaklaşık $0.2$ düzeyine çöker (optimum her genişlikte $2.4 \times 10^{-4}$ noktasında veya bir ızgara adımı komşuluğunda kalır).
  - Daha geniş ağlar bire bir aynı ortak öğrenme oranında kesin biçimde daha düşük eğitim kaybına ulaşır.

<!--en:857d3391-->
::: {.slide title="Aktarım Cezasını Nicelleştirme: SP ve μP"}

<!--en:a5e071c9-->
[Vekilden Hedefe Aktarımın Maliyeti]{.kicker}

<!--en:0ac8c2e6-->
- $8{,}192$ genişlikte yeniden ayar yapmak yerine $1{,}000\times$ daha küçük olan $128$ genişlikli vekil üzerinde ayarlanan öğrenme oranını kullandığımızda $8{,}192$ genişlikte ne kadar kayıp bedeli öderiz?
  - **SP altında:** **$0.09\text{--}0.15$ nat** kaybeder ($\approx 0.23$ yerine $\approx 0.34$) ve dar $128$ genişlikli vekilin kendisinden daha iyi bir sonuç veremez.
  - **$\mu\text{P}$ altında:** Yalnızca **$\le 0.003$ nat** kaybeder (her iki durumda da $\approx 0.23$) ve tohum gürültüsünden ayırt edilemez.

<!--en:5a39ad1e-->
- Ayrıca $\mu\text{P}$ altında daha dar vekil ağların $\eta^\star$ noktasının sağında daha erken yükseldiğine ($\eta/m$ adım büyüklüğü $\eta = \sqrt{n}/n_{\text{base}}$ noktasında $1/\sqrt{n}$ başlangıç ağırlık büyüklüğüne ulaştığından) dikkat edin; dolayısıyla dar vekil üzerinde kararlı olan bir oranın geniş hedef üzerinde de kararlı olacağı güvence altındadır.

<!--en:73610737-->
::: {.slide title="μP Kurallarını Transformer'lara Genişletme: 1/d_k Dikkat Kuralı"}

<!--en:0ad718a6-->
[Transformer Parametrelendirmesi]{.kicker}

<!--en:b0391a2b-->
- **Gömmeler ve 1B normlar/ek girdiler (gelen bağlantı sayısı $= 1$):** Standart ilkleme, tam $\eta$ AdamW öğrenme oranı.

<!--en:3d100eed-->
- **İç 2B matrisler (`qkv`, `proj`, `mlp`):** İlkleme varyansı $1/\text{fan-in}$, ölçeklenmiş AdamW öğrenme oranı **$\eta / m$** ($m = d/d_{\text{base}}$).

<!--en:ad107758-->
- **Okuma başlığı `head` ($d \to V$):** İlkleme varyansı $1/d_{\text{base}}$, ileri geçiş logitleri **$\times 1/m$**, öğrenme oranı $\eta$.

<!--en:182b8649-->
- **Dikkat puanları ($d_k \propto d$ üzerinden $\mathbf{q}^\top\mathbf{k}$):** Hizalanmış $\Delta\mathbf{q}, \Delta\mathbf{k}$ güncellemeleri $d_k$ uyumlu çarpımı ($\Theta(d_k)$) topladığından $1/\sqrt{d_k}$ yerine **$1/d_k$** ile ölçekleyin.

<!--en:95cd604b-->
::: {.slide title="Spektral Koşul: ||ΔW||₂ = Θ(√(d_out/d_in))"}

<!--en:578f5191-->
[Operatör Normu Birleştirmesi]{.kicker}

<!--en:7fa0410b-->
- **Evrensel spektral koşul (Yang, Simon ve Bernstein, 2023):** $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ ve $\mathbf{z} = \mathbf{W}\mathbf{h} \in \mathbb{R}^{d_{\text{out}}}$ aktivasyonlarını eleman başına $\Theta(1)$ mertebesinde tutmak şu koşulu gerektirir:
  $$\|\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right), \quad \|\Delta\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right)$$

<!--en:f5699c24-->
- **Adam'ın 1. adımı kerte-1 işaret dış çarpımıdır:** $\|\Delta\mathbf{W}\|_2 = \eta\|\mathbf{s}\|_2\|\mathbf{t}\|_2 = \Theta(\eta\sqrt{d_{\text{out}}d_{\text{in}}})$ olur ve bu ifade ancak ve ancak **$\eta \propto 1/d_{\text{in}}$** olduğunda $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ ile eşleşir.

<!--en:ee382d10-->
::: {.slide title="Spektral Optimize Ediciler İçin Genişlik Ölçeklemesi (Muon ve AdamW)"}

<!--en:3afb9cbc-->
[Güncelleme Spektral Normlarını Karşılaştırma]{.kicker}

<!--en:7832438a-->
- $n \times n$ boyutlu bir gizli matris için $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{n/n}) = \Theta(1)$ koşulunu aramak, $\eta$ oranının $n$ genişliğiyle nasıl ölçekleneceğini belirler:
  - **AdamW:** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n) \implies$ **$\eta \propto 1/n$** ($\eta/m$).
  - **Muon ($0.2\sqrt{n}\,\mathrm{NS}_5$):** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta\sqrt{n}) \implies$ **$\eta \propto 1/\sqrt{n}$** ($\eta/\sqrt{m}$).
  - **Spektral ölçekli Muon ($\sqrt{d_{\text{out}}/d_{\text{in}}}\,\mathrm{NS}_5$):** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta) \implies$ **$\eta = \Theta(1)$** ($1/m$ çarpanı olmadan doğrudan aktarılır).

<!--en:72d1c9ec-->
::: {.slide title="Kavram Kontrolü: Uyumlu Toplamlar, Koordinat Denetimleri ve μP"}

<!--en:929b7671-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:98667bb9-->
Genişlik parametrelendirmesi bilginizi üç somut problem üzerinde sınayın:

<!--en:c12733f2-->
1. **SP altında genişliği ikiye katlamak:** Sabit bir $\eta$ Adam öğrenme oranında MLP modelimizin gizli genişliğini $n$ iki katına çıkarırsanız ilk Adam adımı (a) `fc_in` ($784 \to n$) girdi matrisinin, (b) `fc_h1` ($n \to n$) gizli matrisinin ve (c) `fc_out` ($n \to 10$) okuma matrisinin çıktısını hangi çarpanla değiştirir?

<!--en:a870f9d8-->
2. **Bozuk bir koordinat denetimini okumak:** $m = n/n_{\text{base}} \ge 1$ ile $\mu\text{P}$ gerçekleştirirken gizli matris öğrenme oranını $\eta/m$ yapmayı hatırlıyor ama çıktı logitlerini $m$ değerine bölmeyi unutuyorsunuz. 1 adımlık koordinat denetimindeki 4 eğri nasıl görünür?

<!--en:557b98b6-->
**Yanıtlar:**

<!--en:b57ef8f1-->
1. 1. adım bir katmanın çıktısını $\Theta(\eta \cdot \text{fan-in})$ kadar kaydırır: (a) `fc_in` sabit $784$ $\to$ **$1\times$ (değişmez)** gelen bağlantı sayısına sahiptir; (b) `fc_h1` ve (c) `fc_out` katmanlarının her ikisi de $n$ $\to$ **$2\times$ daha büyük kayma** üretir.

<!--en:c317d270-->
2. Katman 1, 2 ve 3 (`h1`, `h2`, `h3`) **tamamen düz ($\Theta(1)$)** kalırken, $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ çarpımı $1/m$ böleni olmadan hizalanmış $n$ terimi topladığı için **çıktı logit eğrisi genişlikle doğrusal olarak $O(n)$ hızında büyür (eğim $+1$)**.

<!--en:aed1d2bd-->
::: {.slide title="Kavram Kontrolü: Gizli Öğrenme Oranlarını Genişlikle Ölçekleme"}

<!--en:929b7671-2-->
[Anlayışınızı Sınayın]{.kicker}

<!--en:11fd7a6d-->
3. **Öğrenme oranlarını $n = 128$ genişlikten $n = 2{,}048$ genişliğe ($m = 16$) indirmek:** Ağı $16\times$ genişletirken (a) $\mu\text{P}$ ile Adam altında, (b) $0.2\sqrt{\max(m,n)}$ çarpanlı Muon altında ve (c) $\sqrt{d_{\text{out}}/d_{\text{in}}}$ çarpanlı Muon altında gizli matris öğrenme oranı hangi çarpana bölünmelidir?

<!--en:23db34b8-->
**Yanıt:**

<!--en:67a49071-->
3. $16\times$ genişletme ($m = 16$) için: (a) Adam $\mu\text{P}$ oranı **$m = 16\times$** değerine böler; (b) AdamW ölçekli Muon oranı **$\sqrt{m} = 4\times$** değerine böler; (c) operatör ölçekli Muon oranı **$1\times$ değerine böler (değişiklik yok)**.

<!--en:74d2891e-->
::: {.slide title="Özet: Genişlik Parametrelendirmesi ve μP Ölçeklemesi"}

<!--en:c5a222f8-->
[Temel Çıkarımlar]{.kicker}

<!--en:eaf9cd77-->
| Kavram / kural | Matematiksel mekanizma | $n$ genişliğine göre ölçekleme ($m = n/n_{\text{base}}$) | Uygulamalı mühendislikteki rolü |

<!--en:5f7b6c9b-->
| **SP ilk adım kayması** | $(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$ | Hizalanmış $n$ işaretin uyumlu toplamı $\Theta(\eta n)$ olarak büyür | $n=128 \to 8{,}192$ aralığında $\eta^\star(n)$ oranının $16\text{--}32\times$ aşağı kaymasına yol açar |

<!--en:8e8b183f-->
| **$\mu\text{P}$ gizli katman kuralı** | İlkleme varyansı $1/n$, Adam öğrenme oranı $\eta / m$ | $(\eta/m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ | İç $n \times n$ matrislerdeki $O(n)$ gelen bağlantı toplamını sadeleştirir |

<!--en:91432ff5-->
| **$\mu\text{P}$ çıktı katmanı kuralı** | İlkleme varyansı $1/n_{\text{base}}$, ileri logitler $\times 1/m$, oran $\eta$ | Etkin ağırlıklar ve güncellemeler $O(1/n)$ olarak ölçeklenir | Hem $\Delta\mathbf{W}_{\text{out}}\mathbf{h}$ hem de $\mathbf{W}_{\text{out}}\Delta\mathbf{h}$ terimini $\Theta(1)$ tutar |

<!--en:e70900c8-->
| **1 adımlık koordinat denetimi** | 1 adım sonra $n \in \{128, \ldots, 8192\}$ karşısında $\overline{|h_\ell|}$ çizdirin | SP $O(n), O(n^2), O(n^3)$ hızıyla patlar; $\mu\text{P}$ düzdür | Eksik $\mu\text{P}$ çarpanlarını eğitimden önce saniyeler içinde yakalar |

<!--en:40a09169-->
| **Spektral koşul** | $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ | Adam ($\eta \propto 1/n$) ve Muon ($\eta \propto 1/\sqrt{n}$ veya $1$) kurallarını birleştirir | Küçük vekillerden sıfır örnekli hiperparametre aktarımına olanak tanır |
