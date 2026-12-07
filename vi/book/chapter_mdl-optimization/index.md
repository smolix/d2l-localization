<!--en:16ebb42e-->
# Tối ưu hóa

<!--en:38ad263e-->
Mọi mạng nơ-ron trong cuốn sách này đều được huấn luyện bằng cùng một vòng lặp cơ bản: tính gradient của hàm mất mát, bước một bước theo hướng ngược lại rồi lặp lại. Trong :numref:`chap_optimization`, chúng ta đã quan sát bằng thực nghiệm tác dụng của động lượng, cỡ bước thích nghi và lịch tốc độ học đối với vòng lặp ấy trên các mạng thực tế, đồng thời để ngỏ ba câu hỏi. Vì sao tồn tại một mức trần cứng cho tốc độ học? Vì sao một bước đi nằm an toàn dưới mức trần ấy vẫn có thể tiến triển chậm chạp đến sốt ruột? Và vì sao nhiễu gradient ngăn không cho quá trình huấn luyện hội tụ hẳn?

<!--en:8b34c7c6-->
Lý thuyết tối ưu hóa gắn từng câu hỏi trên với hình học của hàm mục tiêu. Độ cong dốc nhất ấn định cỡ bước an toàn lớn nhất; tỷ số giữa độ cong dốc nhất và độ cong thoải nhất quyết định số bước lặp; còn tính lồi quyết định liệu một điểm dừng có phải là tối ưu toàn cục hay không. Xuyên suốt chương này, ta luôn quay lại mặt bát hẹp $\tfrac12(x_1^2 + 1000\,x_2^2)$, dốc gấp một nghìn lần theo một phương so với phương kia: một cỡ bước giữ được sự ổn định dọc theo vách dốc lại chỉ nhích nhẹ điểm lặp dọc theo đáy thung lũng thoải. Nếu :numref:`chap_optimization` tập trung vào thực hành và đo đạc, thì chương này cung cấp các chứng minh khép kín cùng bức tranh hình học nền tảng.

<!--en:209bc91b-->
Chương mở ra theo ba phần. Dưới gradient chính xác, :numref:`sec_mdl-gradient-based-optimization` chứng minh mức trần cỡ bước và số lượng vòng lặp, đồng thời chỉ ra cách động lượng thay tỷ số độ cong bằng căn bậc hai của nó, trong khi :numref:`sec_mdl-convexity` xác lập khi nào điểm dừng là cực tiểu toàn cục; nằm giữa hai mục đó, :numref:`sec_mdl-curvature-methods` trình bày phương pháp Newton, tựa Newton và miền tin cậy vốn chủ động mô hình hóa độ cong. Chuyển sang gradient nhiễu, :numref:`sec_mdl-stochastic-gradient-methods` giải thích vì sao SGD cỡ bước cố định chững lại ở sàn nhiễu tỷ lệ thuận với cỡ bước, còn :numref:`sec_mdl-adaptive-stochastic-methods` kiểm nghiệm phép co giãn theo từng tọa độ và AdamW đối chiếu với động lượng quả cầu nặng. Cuối cùng, :numref:`sec_mdl-constrained-optimization-duality` và :numref:`sec_mdl-lagrangian-duality` phát triển điều kiện KKT, phép chiếu, bước cận kề và đối ngẫu đứng sau ngân sách chuẩn (:numref:`sec_weight_decay`), còn :numref:`sec_mdl-numerical-stability-conditioning` phân tích độ chính xác dấu phẩy động, triệt tiêu chữ số có nghĩa và tính điều kiện (:numref:`sec_numerics`).

<!--en:a64aa2fc-->
Chúng ta giả định người đọc đã quen thuộc với gradient và ma trận Hesse (:numref:`sec_mdl-multivariable_calculus`) cũng như phân rã trị riêng (:numref:`sec_mdl-eigendecompositions`). Vì hàm mất mát của mạng học sâu không trơn toàn cục mà cũng không lồi, các định lý ở đây đóng vai trò mô hình cục bộ mà giới hạn áp dụng sẽ được từng mục nêu rõ; các phương pháp điểm trong và tách toán tử được điểm qua trong :numref:`sec_mdl-optimization-further-reading`.

<!--en:5f1d3268-->
## Ký hiệu {.unnumbered}

<!--en:b82469ac-->
Xuyên suốt chương này, ta tuân theo các quy ước tóm tắt trong :numref:`tab_mdl-opt-notation`. Mỗi mục nhắc lại những ký hiệu dùng nhiều nhất của mình, còn ký hiệu riêng cho từng mục sẽ được giới thiệu ngay nơi nó xuất hiện lần đầu.

<!--en:a81b9720-->
:Các ký hiệu của chương tối ưu hóa. Ngôi sao $\star$ đánh dấu giá trị tối ưu và dấu hoa thị $*$ đánh dấu liên hợp lồi. Các ma trận được in đậm.

<!--en:204b3fa2-->
| Ký hiệu | Ý nghĩa |

<!--en:49e186c6-->
| $f$, $\ell(\mathbf{w})$ | hàm mục tiêu; mất mát huấn luyện theo hàm của các trọng số |

<!--en:df138c29-->
| $\mathbf{x}^\star$, $f^\star$ | một điểm cực tiểu và giá trị cực tiểu |

<!--en:24179639-->
| $\nabla f$, $\nabla^2 f$, $\mathbf{g}_k$ | gradient, ma trận Hesse; gradient (hoặc gradient ngẫu nhiên) dùng tại bước $k$ |

<!--en:c5aa368b-->
| $L$, $\mu$ | hằng số trơn và hằng số lồi mạnh, $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ |

<!--en:95d715eb-->
| $\kappa = L/\mu$; $\kappa(\mathbf{A})$ | số điều kiện của bài toán; của ma trận, $\sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$ |

<!--en:ed4d4734-->
| $\lambda_i$, $\lambda_{\max}(\mathbf{A})$ | các trị riêng của ma trận Hesse hoặc của ma trận $\mathbf{A}$ trong hàm bậc hai |

<!--en:e8b62e6e-->
| $\eta$, $\beta$ | cỡ bước (tốc độ học); hệ số động lượng |

<!--en:fea0fdff-->
| $k$, $t$ | chỉ số bước lặp; bước của bộ tối ưu trong các phương pháp thích nghi |

<!--en:87b65958-->
| $\epsilon$ | độ chính xác mục tiêu; trong Adam là hằng số giữ cho phép chia hữu hạn |

<!--en:d63c6b79-->
| $n$, $d$, $\mathcal{B}$, $b$ | số mẫu dữ liệu; số biến; một minibatch và kích thước của nó |

<!--en:5aaef151-->
| $\boldsymbol{\Sigma}$ | ma trận hiệp phương sai của gradient trên từng mẫu |

<!--en:78ad6c38-->
| $\mathbf{m}_t$, $\mathbf{v}_t$; $\beta_1$, $\beta_2$ | ước lượng mômen bậc nhất và bậc hai của Adam; hệ số suy giảm của chúng |

<!--en:d73d4dd2-->
| $\mathbf{P}$ | ma trận tiền điều kiện: bước cập nhật là $-\eta\,\mathbf{P}^{-1}\mathbf{g}$ |

<!--en:4f3048e3-->
| $g_i$, $h_j$ | các ràng buộc bất đẳng thức $g_i(\mathbf{x}) \le 0$; các ràng buộc đẳng thức $h_j(\mathbf{x}) = 0$ |

<!--en:ca9eefa8-->
| $\lambda$, $\nu$ | nhân tử của ràng buộc bất đẳng thức và đẳng thức; $\lambda$ cũng là trọng số của số hạng suy giảm trọng số $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ |

<!--en:ff8754d1-->
| $\mathcal{L}$, $q$ | hàm Lagrange; hàm đối ngẫu |

<!--en:4cce05c1-->
| $p^\star$, $d^\star$ | giá trị tối ưu của bài toán gốc và bài toán đối ngẫu |

<!--en:0578cae4-->
| $f^*$ | liên hợp lồi của $f$ |

<!--en:a986ab6b-->
| $\Pi_C$, $\mathrm{prox}_\psi$ | phép chiếu Euclid lên tập $C$; toán tử cận kề của $\psi$ |

<!--en:d6b729a4-->
| $u$, $\varepsilon_{\mathrm{mach}}$ | đơn vị làm tròn và epsilon máy của định dạng dấu phẩy động, $u = \varepsilon_{\mathrm{mach}}/2$ |

<!--en:4901a14e-->
Toán cho học sâu: tối ưu hóa<br>**tính trơn · số điều kiện · động lượng · độ cong · tính lồi · nhiễu ngẫu nhiên · tiền điều kiện · đối ngẫu · tính toán số**

<!--en:6c116032-->
::: {.slide title="Ba câu hỏi mà mọi vòng lặp huấn luyện đều để ngỏ"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:5e9d67b7-->
- **Vì sao có mức trần cứng cho cỡ bước?** Bước vượt quá $2/L$ dọc theo phương dốc nhất sẽ vọt lố qua vách thung lũng và làm tăng mất mát.

<!--en:127c121a-->
- **Vì sao các bước an toàn lại bò chậm?** Khi các độ cong chênh nhau theo tỷ số $\kappa = L/\mu$, vách dốc nhất kìm hãm $\eta$ trong khi phương thoải nhất gần như đứng yên.

<!--en:35f258cb-->
- **Vì sao nhiễu minibatch dừng lại phía trên $f^\star$?** SGD cỡ bước hằng hội tụ vào một quả cầu nhiễu dừng có mất mát $\propto \eta\sigma^2/b$.

<!--en:ee854171-->
::: {.slide title="Bài toán chuẩn xuyên suốt: thung lũng có điều kiện xấu"}

<!--en:311edefe-->
[Sợi chỉ đỏ thống nhất]{.kicker}

<!--en:1bc16447-->
Ta kiểm nghiệm mọi định lý trên hàm $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ ($\mu = 1, L = 1000, \kappa = 1000$):

<!--en:278d6061-->
- **Quy luật co giãn bậc nhất:** GD cỡ bước cố định cần $6{,}908$ bước ($O(\kappa)$), trong khi động lượng quả cầu nặng và Nesterov chỉ cần $315$–$508$ bước ($O(\sqrt{\kappa})$).

<!--en:c7a78c17-->
- **Tiền điều kiện so với phép quay:** Phương pháp Newton chính xác hoàn tất sau $1$ bước. Adam căn chỉnh trục đạt $f < 10^{-8}$ sau $22$–$48$ bước, bài kiểm tra mà GD mất tới $6{,}160$ bước, nhưng phép quay $45^\circ$ phá vỡ phép co giãn chéo.

<!--en:09955639-->
- **Sàn nhiễu ngẫu nhiên:** SGD cỡ bước hằng ($\eta = 10^{-3}, \sigma^2 = 1$) chững lại tại mức mất mát $7.5 \times 10^{-4}$.

<!--en:df538ea7-->
::: {.slide title="Cấu trúc chương số §{num:chap_mdl-optimization}: ba phần cốt lõi"}

<!--en:99e0030a-->
[Lộ trình chương]{.kicker}

<!--en:e26d048f-->
- **Phần I: gradient chính xác và hình học (§§{sec_mdl-gradient-based-optimization}–§{num:sec_mdl-convexity}):** Bổ đề giảm $L$-trơn, quy luật động lượng $\kappa$ so với $\sqrt{\kappa}$, phương pháp Newton/BFGS/miền tin cậy và các đảm bảo tính lồi.

<!--en:f19071c4-->
- **Phần II: phương pháp ngẫu nhiên và thích nghi (§§{sec_mdl-stochastic-gradient-methods}–§{num:sec_mdl-adaptive-stochastic-methods}):** Quy luật phương sai $1/b$, sàn nhiễu dừng, lịch Robbins–Monro, AdamW và tiền điều kiện ma trận (K-FAC, Muon).

<!--en:d86b44fa-->
- **Phần III: ràng buộc, đối ngẫu và tính toán số (§§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}):** Điều kiện KKT, phép chiếu, thuật toán cận kề ISTA, đối ngẫu Fenchel và tính điều kiện dấu phẩy động.

<!--en:8a49cc84-->
::: {.slide title="Các đại lượng toán học cốt lõi và ký hiệu"}

<!--en:edb10563-->
[Tra cứu ký hiệu]{.kicker}

<!--en:77ffc341-->
- **Độ cong và số điều kiện:**
  - $L$, $\mu$: Trần độ trơn và sàn lồi mạnh, $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$.
  - $\kappa = L/\mu$: Số điều kiện của bài toán; với ma trận $\mathbf{A}$, $\kappa(\mathbf{A}) = \sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$.
  - $\mathbf{P}$: Ma trận tiền điều kiện đổi thang bước đi thành $-\eta \mathbf{P}^{-1}\mathbf{g}_k$.

<!--en:931f118c-->
- **Trạng thái ngẫu nhiên và thích nghi:**
  - $\boldsymbol{\Sigma}$, $b$: Hiệp phương sai gradient từng mẫu và kích thước minibatch (công suất nhiễu $\operatorname{tr}\boldsymbol{\Sigma}/b$).
  - $\mathbf{m}_t, \mathbf{v}_t$: Trung bình trượt mômen bậc nhất và bậc hai với hệ số suy giảm $\beta_1, \beta_2$.

<!--en:982b93c9-->
- **Ràng buộc, đối ngẫu và toán tử:**
  - $g_i(\mathbf{x}) \le 0$, $h_j(\mathbf{x}) = 0$: Các ràng buộc bất đẳng thức và đẳng thức với nhân tử $\lambda_i \ge 0$ và $\nu_j$.
  - $\mathcal{L}$, $q$, $p^\star$, $d^\star$: Hàm Lagrange, hàm đối ngẫu, tối ưu gốc và tối ưu đối ngẫu ($d^\star \le p^\star$).
  - $f^*$, $\Pi_C$, $\mathrm{prox}_\psi$: Liên hợp lồi, phép chiếu Euclid lên $C$ và toán tử cận kề.

<!--en:bbf53d98-->
- **Độ chính xác dấu phẩy động:**
  - $\varepsilon_{\mathrm{mach}} = 2^{-p}$, $u = 2^{-p-1}$: Epsilon máy và đơn vị làm tròn cho $p$ bit phần định trị.

<!--en:15d021a2-->
::: {.slide title="Cách đọc chương này"}

<!--en:123f19cf-->
[Hướng dẫn học tập]{.kicker}

<!--en:b0bf7ff5-->
- **Phần lõi thiết yếu (§{sec_mdl-gradient-based-optimization} và §{sec_mdl-convexity}):** Bắt đầu từ đây để nắm trần cỡ bước $2/L$, mức tăng tốc động lượng $\sqrt{\kappa}$, cận dưới tiếp tuyến, bất đẳng thức Jensen và tốc độ hội tụ toàn cục.

<!--en:cd160025-->
- **Các công cụ chủ lực trong học sâu (§{sec_mdl-stochastic-gradient-methods} và §{sec_mdl-adaptive-stochastic-methods}):** Đọc tiếp để hiểu sàn nhiễu SGD, lịch cosin/WSD, tính bất biến thang đo của Adam, AdamW tách rời suy giảm trọng số và Muon.

<!--en:a87c8e25-->
- **Chuyên đề sâu tra cứu theo nhu cầu (§{sec_mdl-curvature-methods}, §§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}):** Tham khảo khi cần L-BFGS/miền tin cậy, KKT/phép chiếu/ISTA, đối ngẫu Fenchel và tính ổn định số `bf16`.
