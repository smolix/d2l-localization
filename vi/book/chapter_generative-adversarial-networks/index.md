<!--en:4c69064d-->
# Mạng đối kháng sinh

<!--en:ff27bff3-->
Giả sử ta lấy mẫu một vector ngẫu nhiên 100 chiều $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ và truyền nó qua mạng nơ-ron $G(\mathbf{z})$ để sinh ra một bức ảnh. Viết một bộ sinh như vậy chỉ mất vài dòng mã; huấn luyện nó mới là thách thức thực sự. Không giống các bộ phân loại hay các mô hình ngôn ngữ tự hồi quy vốn cực đại hóa log hợp lý của nhãn hoặc token quan sát được, bộ sinh trực tiếp xác định một phân phối ẩn trên ảnh mà không có mật độ tường minh $q(\mathbf{x})$ để cực đại hóa. Làm thế nào để huấn luyện một mô hình sinh khi ta có thể lấy mẫu từ nó nhưng không thể tính hàm hợp lý của nó?

<!--en:9cc971e5-->
Ta đã thấy một bộ phân loại có thể so sánh hai phân phối chỉ từ các mẫu như thế nào. Khi hiệu chỉnh dịch chuyển hiệp biến trong :numref:`subsec_covariate-shift-correction`, ta đã huấn luyện một bộ phân loại nhị phân để phân biệt đầu vào huấn luyện với đầu vào kiểm tra, và logit tối ưu của nó khôi phục lại log tỷ số mật độ giữa hai phân phối. :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` đã biến phép so sánh hai mẫu này thành nguyên lý huấn luyện mô hình sinh: trong *mạng đối kháng sinh* (GAN), một *bộ phân biệt* (hay *bộ phê bình*) $D$ được huấn luyện để phân biệt dữ liệu thật với các mẫu sinh, trong khi *bộ sinh* $G$ được huấn luyện để tạo ra các mẫu mà bộ phân biệt không thể phân biệt được với dữ liệu thật. Thông qua gradient của bộ phân biệt, bộ sinh học được nơi nào các mẫu của nó đang xuất hiện quá nhiều hoặc quá ít so với phân phối dữ liệu, mà không cần viết tường minh bất kỳ hàm mật độ nào trong hai phân phối.

<!--en:3a0ca300-->
Mặc dù các mô hình khuếch tán và khớp dòng (:numref:`chap_diffusion`) phần lớn đã thay thế GAN độc lập trong bài toán tổng hợp ảnh đa dụng, các hàm mục tiêu đối kháng vẫn là thành phần cốt lõi của những hệ thống sinh hiện đại, dùng để huấn luyện bộ tự mã hóa tiềm ẩn đứng sau các mô hình khuếch tán tiềm ẩn, các bộ tổng hợp âm thanh nơ-ron và các bộ sinh một bước được chưng cất từ mô hình thầy khuếch tán nhiều bước.

<!--en:97299268-->
Chương này phát triển mô hình hóa đối kháng qua ba giai đoạn. Ta bắt đầu với các hàm mục tiêu và phân kỳ: :numref:`sec_basic_gan` suy dẫn bộ phân biệt mất mát log tối ưu, phân kỳ Jensen–Shannon của nó và mất mát bộ sinh không bão hòa; :numref:`sec_gan_objectives` tổng quát hóa khuôn khổ này sang các phân kỳ $f$ và các độ đo xác suất tích phân (độ lệch trung bình cực đại và khoảng cách Wasserstein-1); còn :numref:`sec_gan_relativistic` giới thiệu các bộ phê bình ghép cặp tương đối tính (RpGAN) dựa trên xếp hạng Bradley–Terry. Tiếp theo, :numref:`sec_gan_convergence` nghiên cứu động lực huấn luyện cực tiểu–cực đại trên mô hình Dirac-GAN, chỉ ra vì sao các bước cập nhật không điều chuẩn lại xoay vòng hoặc xoắn ốc ra xa, và bằng cách nào các lượng phạt gradient tâm không ($R_1$ và $R_2$) ổn định hóa công thức R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`. Cuối cùng, :numref:`sec_dcgan` và :numref:`sec_gan_conditional` mở rộng quy mô các kiến trúc tích chập và có điều kiện theo phép chiếu sang bài toán tổng hợp ảnh cùng các thước đo đánh giá trên không gian đặc trưng (FID, KID cùng precision và recall dựa trên $k$-NN), trong khi :numref:`sec_gan_beyond` giải thích cách các bộ phê bình đối kháng ngăn hiện tượng nhòe mờ do lấy trung bình có điều kiện trong chưng cất khuếch tán, bộ tách token ảnh và bộ tổng hợp tiếng nói.

<!--en:5f1d3268-->
## Ký hiệu {.unnumbered}

<!--en:12d973c1-->
:numref:`tab_gan_notation` tóm tắt các ký hiệu được sử dụng xuyên suốt chương này. Các phân kỳ và entropy được đo bằng đơn vị nat và tuân theo :numref:`chap_mdl-information-theory`: $D_{\textrm{KL}}$ ký hiệu phân kỳ Kullback–Leibler, $\mathrm{JS}$ là phân kỳ Jensen–Shannon, $H$ là entropy vi phân hoặc rời rạc, và $H_b(t)$ là entropy nhị phân của phân phối Bernoulli có tham số $t$.

<!--en:bdf56af1-->
:Ký hiệu dùng trong chương này.

<!--en:e31ebed0-->
| ký hiệu | ý nghĩa | xuất hiện lần đầu | ký hiệu thay thế phổ biến |

<!--en:800c3ddf-->
| $p$, $q$, $m = \tfrac12(p + q)$ | mật độ dữ liệu, bộ sinh và hỗn hợp cân bằng | :numref:`sec_basic_gan` | $p_{\textrm{data}}$, $p_g$ |

<!--en:3f5823cd-->
| $x \sim p$, $x' \sim q$; $y \in \{0, 1\}$ | mẫu thật, mẫu sinh và nhãn nguồn ($1$ = thật) | :numref:`sec_basic_gan` | |

<!--en:a1a1f280-->
| $z \in \mathbb{R}^{d_z}$, $G$ | vector tiềm ẩn và mạng bộ sinh ($x' = G(z)$) | :numref:`sec_basic_gan` | |

<!--en:86426113-->
| $D$; $V(D)$ | logit độ chân thực của bộ phê bình/bộ phân biệt; hàm giá trị cực tiểu–cực đại | :numref:`sec_basic_gan` | |

<!--en:4ad45273-->
| $\rho = p/q$, $\lambda = \log(p/q)$ | tỷ số mật độ và log tỷ số mật độ | :numref:`sec_basic_gan` | |

<!--en:b3a5ee6c-->
| $w_{\textrm{sat}}$, $w_{\textrm{ns}}$, $w_{\textrm{Rp}}$ | trọng số gradient bộ sinh trên từng mẫu (bão hòa, không bão hòa, tương đối tính) | :numref:`sec_basic_gan`, :numref:`sec_gan_relativistic` | |

<!--en:36ed181b-->
| $\eta = p/(p + q)$ | xác suất hậu nghiệm lớp Bayes $P(y = 1 \mid x)$ | :numref:`sec_gan_objectives` | |

<!--en:6dccf4fe-->
| $\ell$, $L(\eta)$, $\Delta_\ell(p, q)$ | hàm thưởng lề, rủi ro Bayes có điều kiện và độ chênh rủi ro Bayes | :numref:`sec_gan_objectives` | |

<!--en:c0a0882c-->
| $D_f(p \,\|\, q)$; $k(x, x')$ | phân kỳ $f$ với hàm lồi $f$; hàm hạt nhân xác định dương | :numref:`sec_gan_objectives` | |

<!--en:a28ded29-->
| $\Phi(D)$, $d_{\mathrm{Rp}}(p, q)$ | hàm mục tiêu ghép cặp tương đối tính và phân kỳ ghép cặp | :numref:`sec_gan_relativistic` | |

<!--en:c7f6845e-->
| $R_1$, $R_2$; $\gamma$ | lượng phạt gradient tâm không tại mẫu thật và mẫu sinh; trọng số phạt | :numref:`sec_gan_convergence` | |

<!--en:27a93164-->
| $c$, $e_c$, $\phi(x)$ | biến điều kiện, embedding điều kiện và biểu diễn đặc trưng | :numref:`sec_dcgan`, :numref:`sec_gan_conditional` | |

<!--en:61f230be-->
Mạng đối kháng sinh<br>**ước lượng mật độ ẩn · trò chơi hai mẫu cực tiểu–cực đại · phân kỳ $f$ và IPM · động lực xoay và lượng phạt gradient · sinh có điều kiện và bộ phê bình tri giác**

<!--en:84462dec-->
::: {.slide title="Huấn luyện bộ sinh ẩn không cần hàm hợp lý"}

<!--en:86e68ef5-->
[Bài toán trọng tâm]{.kicker}

<!--en:42ff4ccf-->
Một **bộ sinh ẩn** lấy mẫu vector tiềm ẩn $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$ ($d_z = 100$) và tạo ra ảnh $\mathbf{x}' = G(\mathbf{z}) \in \mathbb{R}^{d_x}$ chỉ trong một lượt lan truyền xuôi, qua đó xác định quy trình lấy mẫu mà không có mật độ khả tính $q(\mathbf{x})$ để cực đại hóa:

<!--en:65e2309c-->
- **Miền giá trên đa tạp ít chiều:** Ánh xạ $100$ tọa độ tiềm ẩn sang $784$ (Fashion-MNIST) hoặc $12{,}288$ (ảnh RGB cỡ $64 \times 64$) điểm ảnh tập trung các mẫu sinh trên một bề mặt mỏng không có mật độ Lebesgue.

<!--en:885abde9-->
- **Vì sao hàm hợp lý gây hiểu nhầm (Theis và cộng sự, 2016):** Trộn mật độ thực với $99\%$ nhiễu theo $\tilde{p} = 0.01\,p_{\textrm{data}} + 0.99\,p_{\textrm{noise}}$ thỏa mãn $\log \tilde{p}(\mathbf{x}) \ge \log p_{\textrm{data}}(\mathbf{x}) - \log 100$, tức chỉ kém mô hình tối ưu trong phạm vi $4.6$ nat (trên tổng số hàng nghìn nat đối với ảnh) dù phát ra tới $99\%$ nhiễu thuần túy.

<!--en:c68320d4-->
- **Ý tưởng cốt lõi:** Thay việc tính hàm hợp lý bằng một **bộ phê bình hai mẫu** học được $D$ trực tiếp kiểm tra các mẫu sinh.

<!--en:94639566-->
::: {.slide title="Phân loại hai mẫu như bài toán ước lượng tỷ số mật độ"}

<!--en:fa562a5e-->
[Cơ chế cốt lõi]{.kicker}

<!--en:7d022792-->
Goodfellow và cộng sự (2014) đã biến bài toán phân loại nhị phân hai mẫu thành nguyên lý huấn luyện mô hình sinh bằng cách đặt **bộ sinh** $G$ đối đầu với **bộ phân biệt (bộ phê bình)** $D$:

<!--en:f1fa3993-->
- **Trò chơi hai mẫu cân bằng:** Gán nhãn các mẫu thật $x \sim p$ bằng $y = 1$ và các mẫu sinh $x' = G(z) \sim q$ bằng $y = 0$, mỗi nguồn có xác suất tiên nghiệm $\frac{1}{2}$.

<!--en:798e5da2-->
- **Bộ phê bình tối ưu khôi phục log tỷ số mật độ:** Cực tiểu hóa mất mát log nhị phân thu được xác suất hậu nghiệm Bayes $\sigma(D^\star(x)) = \frac{p(x)}{p(x) + q(x)}$, nên logit tối ưu là:
  $$D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$$

<!--en:88707ffb-->
- **Gradient không cần mật độ:** Lan truyền ngược qua $D$ đẩy các mẫu sinh $x' = G(z)$ đi lên dọc theo $\nabla_x D(x')$, dịch chuyển khối lượng xác suất từ những vùng xuất hiện quá mức ($q > p \implies D^\star < 0$) về những vùng còn thiếu ($p > q \implies D^\star > 0$).

<!--en:c2d36363-->
::: {.slide title="Ba trục thiết kế của mọi trò chơi đối kháng"}

<!--en:69ffac88-->
[Khuôn khổ thống nhất]{.kicker}

<!--en:657ede69-->
- **Vì sao cực tiểu–cực đại cổ điển bị bão hòa:** Khi các mẫu sinh trượt khỏi miền giá của dữ liệu, $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ bị san phẳng tại $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ nat với gradient triệt tiêu.

<!--en:5dfbaa42-->
- **Ba hướng điều chỉnh trực giao:** Mọi hàm mục tiêu GAN đều thay đổi đại lượng mà bộ phê bình ước lượng ($D^\star(\lambda)$ so với hàm chứng nhân $T$), cách chấm điểm mẫu (đơn mẫu so với ghép cặp Bradley–Terry) hoặc cách điều chuẩn gradient bộ phê bình ($R_1 + R_2$).

<!--en:90fe55c9-->
- **Công thức R3GAN hiện đại (Huang và cộng sự, 2024):** Kết hợp xếp hạng theo cặp (`RpGAN`) với lượng phạt tâm không $R_1 + R_2$ để tắt dần động lực xoay mà không cần BatchNorm.

<!--en:adf10ab6-->
::: {.slide title="Lộ trình chương số §{num:chap_gans}: lý thuyết, động lực và hệ thống"}

<!--en:88710d83-->
[Lộ trình kiến trúc và toán học]{.kicker}

<!--en:f8aad7b5-->
- **Phần I – Hàm mục tiêu và phân kỳ (§§{sec_basic_gan}–§{num:sec_gan_relativistic}):** Từ ước lượng tỷ số mật độ dùng mất mát log ($D^\star = \log(p/q)$) và trọng số không bão hòa ($2\,D_{\textrm{KL}}(m \,\|\, p)$) đến các phân kỳ $f$, IPM ($W_1$, MMD) và ghép cặp tương đối tính ($d_{\mathrm{Rp}}$).

<!--en:5d265cc3-->
- **Phần II – Động lực và sự hội tụ (§{sec_gan_convergence}):** Vì sao các bước cực tiểu–cực đại không phạt lại quay quanh quỹ đạo hoặc xoắn ốc ra ngoài trên Dirac-GAN, và cách lượng phạt tâm không $R_1 + R_2$ dịch chuyển các trị riêng của ma trận Jacobi sang nửa mặt phẳng trái mở.

<!--en:03c5e235-->
- **Phần III – Ảnh, điều kiện hóa và ứng dụng (§§{sec_dcgan}–§{num:sec_gan_beyond}):** DCGAN so với các mạng khung không chuẩn hóa, FID/KID và precision/recall dựa trên $K$-NN, bộ phê bình chiếu và chưng cất khuếch tán (ADD/DMD2).

<!--en:72b72fbb-->
::: {.slide title="Các bài toán kiểm chuẩn xuyên suốt và hướng dẫn học tập"}

<!--en:05adf916-->
[Mạch sư phạm]{.kicker}

<!--en:2d86ef20-->
- **Phân phối Gauss 2D và hỗn hợp có mật độ chính xác (§{sec_basic_gan}–§{num:sec_gan_relativistic}):** Đối chiếu logit của bộ phê bình với nghiệm giải tích $\lambda(x) = \log(p(x)/q(x))$ và đo độ khớp của bộ sinh chính xác theo đơn vị nat của $D_{\textrm{KL}}(q \,\|\, p)$ và $\mathrm{JS}(p, q)$.

<!--en:ea8a9616-->
- **Lưới 25 phân phối Gauss cỡ $5 \times 5$ (§{sec_gan_convergence}):** Tách biệt xem xếp hạng theo cặp hay lượng phạt gradient $R_1 + R_2$ mới là yếu tố loại bỏ hiện tượng bỏ sót mode.

<!--en:4e8f8ee1-->
- **Tổng hợp ảnh và sinh có điều kiện (§{sec_basic_gan}, §{sec_dcgan}–§{num:sec_gan_conditional}):** Fashion-MNIST ($28 \times 28$), hình sprite Pokémon ($64 \times 64$) và CIFAR-10 gồm 10 lớp ($32 \times 32$).

<!--en:9c0b1285-->
- **Hồi quy hai mode và chưng cất (§{sec_gan_beyond}):** Bài toán kiểm chuẩn hai dải $x = c \pm 1 + 0.05\,\xi$ với mô hình thầy khử nhiễu có nghiệm dạng đóng chính xác.

<!--en:e9d832ba-->
::: {.slide title="Kiểm tra khái niệm: định hướng bài toán đối kháng"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:d36a1bfa-->
Hãy kiểm tra trực giác của bạn qua ba tình huống nền tảng từ phần tổng quan chương:

<!--en:ba1c76c2-->
1. **Đọc logit của bộ phê bình tối ưu:** Một bộ phê bình mất mát log tối ưu trả về $D^\star(x_1) = 1.2$ tại điểm $x_1$ và $D^\star(x_2) = -2.0$ tại điểm $x_2$. Tỷ số mật độ $p(x)/q(x)$ tại mỗi điểm bằng bao nhiêu, và bộ sinh nên giảm mật độ mẫu ở gần điểm nào?

<!--en:97370dc0-->
2. **Chẩn đoán ba chế độ lỗi:** Trong quá trình huấn luyện, bạn quan sát thấy: (a) các mẫu sinh nằm rất xa dữ liệu và gradient của bộ sinh gần như bằng không; (b) cả hai mất mát dao động quanh mức cân bằng trong khi các mẫu sinh quay vòng theo chu kỳ; (c) yêu cầu sinh ảnh *"chim"* lúc nào cũng trả về đúng một con chim điển hình duy nhất. Cơ chế nào trong chương giải quyết từng triệu chứng trên?

<!--en:557b98b6-->
**Đáp án:**

<!--en:0ece88d0-->
1. Vì $D^\star(x) = \log(p(x)/q(x))$, ta có $p(x_1)/q(x_1) = e^{1.2} \approx \mathbf{3.32}$ (dữ liệu thật dày đặc gấp $3.3\times$) và $p(x_2)/q(x_2) = e^{-2.0} \approx \mathbf{0.135}$ (bộ sinh quá dày đặc gấp $\approx 7.4\times$). Bộ sinh phải chuyển khối lượng xác suất ra khỏi **$x_2$** để hướng về **$x_1$**.

<!--en:11e01bae-->
2. **(a)** Dùng **mất mát bộ sinh không bão hòa** (§{sec_basic_gan}) hoặc bộ phê bình trơn/có phạt (§{sec_gan_objectives}) để các mẫu bị bác bỏ ($D(x') \ll 0$) vẫn giữ được trọng số gradient đơn vị. **(b)** Thêm **lượng phạt gradient tâm không $R_1 + R_2$** (§{sec_gan_convergence}) và trung bình trượt hàm mũ (**EMA**, §{sec_dcgan}) để tắt dần động lực xoay cực tiểu–cực đại. **(c)** Đo **recall dựa trên $K$-NN theo từng lớp** (§{sec_gan_conditional}) nhằm phát hiện hiện tượng sụp đổ mode nội lớp vốn bị che khuất bởi độ gióng hàng phân loại cao.

<!--en:a8dec3da-->
::: {.slide title="Tóm tắt: ký hiệu cốt lõi và tổng hợp chương"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:203ebc5e-->
- **Miền hai mẫu và log tỷ số:** Mẫu thật $x \sim p$ và mẫu sinh $x' = G(z) \sim q$ tạo nên hỗn hợp cân bằng $m = \frac{1}{2}(p + q)$, với mục tiêu bộ phê bình tối ưu $\lambda(x) = \log(p(x)/q(x))$ và hậu nghiệm Bayes $\eta(x) = \sigma(\lambda(x))$.

<!--en:6a8cae73-->
- **Trọng số bộ sinh trên từng mẫu:** Co giãn lại $\nabla_\theta D(G_\theta(z))$ bằng $w_{\textrm{sat}} = \sigma(D(x'))$, $w_{\textrm{ns}} = \sigma(-D(x'))$ hoặc đại lượng bất biến dịch chuyển $1 - w_{\textrm{Rp}} = \mathbb{E}_p[\sigma(D(x) - D(x'))]$.

<!--en:be63adec-->
- **Tắt dần quanh điểm cân bằng:** Lượng phạt tâm không $R_1 + R_2 = \frac{\gamma}{2}(\mathbb{E}_p\|\nabla_x D\|^2 + \mathbb{E}_q\|\nabla_{x'} D\|^2)$ triệt tiêu tại $q = p$ ($\nabla_x D^\star = \mathbf{0}$) đồng thời ổn định hóa các quỹ đạo cực tiểu–cực đại.
