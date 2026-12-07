<!--en:25a68c1e-->
# Động lực học: phương trình vi phân và dòng sinh

<!--en:5b5ca6dc-->
Một mạng phần dư cộng thêm một lượng cập nhật nhỏ vào đầu vào ở mỗi tầng, hạ gradient dịch chuyển các trọng số từng bước xuống dốc, còn mô hình khuếch tán biến nhiễu thành bức ảnh dọc theo một trường vector học được. Cả ba đều là phép rời rạc hóa của các phương trình vi phân, tức những quy tắc quy định tốc độ biến thiên của trạng thái. Hai câu hỏi thực tiễn nảy sinh ngay lập tức: một bộ lấy mẫu có thể dùng ít đến bao nhiêu bước, và làm thế nào ta học được hướng vận tốc hay hàm điểm chỉ từ các ảnh mẫu?

<!--en:557aa4ba-->
Cộng nhiễu dần dần vào ảnh huấn luyện sẽ giải đáp câu hỏi thứ hai theo chiều ngược lại. Dù từng hạt nhiễu lang thang một cách khó đoán, mật độ của toàn bộ đám mây lại tiến hóa hoàn toàn tất định, và đảo ngược quá trình tiến hóa ấy sẽ biến nhiễu Gauss quay trở lại thành dữ liệu. Các chương trước dừng lại trước ngưỡng của bộ máy này: lan truyền ngược lấy đạo hàm trên một đồ thị tính toán cố định chứ không phải qua nghiệm của một ODE, lý thuyết xác suất tĩnh không theo dõi các mật độ chuyển động, còn các số gia Brown cỡ $\sqrt{\Delta t}$ phá vỡ quy tắc dây chuyền thông thường.

<!--en:67dc6f1b-->
Chương này mở ra qua ba chặng. Chặng thứ nhất khảo sát các ODE tất định dịch chuyển từng trạng thái đơn lẻ một cách chính xác và bằng phương pháp số: mode tắt dần nhanh nhất đặt trần cho kích thước bước của hạ gradient cùng mọi bộ giải Runge–Kutta hiện (:numref:`sec_mdl-euler-runge-kutta`), trong khi các quỹ đạo vận chuyển thẳng hơn cho phép sinh mẫu chỉ với vài bước (:numref:`sec_mdl-rectified-flow`). Trên chặng đường đó, các ODE tuyến tính có cưỡng bức sinh ra hệ thức truy hồi của mô hình không gian trạng thái (:numref:`subsec_mdl-ode-driven-linear`, :numref:`sec_ssm`), còn mạng phần dư sâu (:numref:`sec_resnet`) chuyển tiếp sang ODE nơ-ron và dòng chuẩn hóa liên tục (:numref:`sec_mdl-neural-odes-cnf`). Chặng thứ hai dùng giải tích ngẫu nhiên để khôi phục quy tắc dây chuyền (:numref:`sec_mdl-sdes`) và theo dõi mật độ đám mây thông qua phương trình Fokker–Planck, qua đó chỉ ra rằng phép đảo ngược thời gian chỉ cần biết *hàm điểm* $\nabla \log p_t$ (:numref:`sec_mdl-fokker-planck-probability-flow`). Chặng thứ ba dùng hồi quy bình phương tối thiểu trên các cặp dữ liệu làm nhiễu hoặc nội suy để học trực tiếp hàm điểm hay vận tốc biên mà không cần nhãn trường vận tốc chuẩn (:numref:`sec_mdl-score-matching-diffusion-flow`, :numref:`sec_mdl-flow-matching-transport`).

<!--en:518ab661-->
Bạn đọc muốn đi thẳng tới :numref:`chap_diffusion` có thể bỏ qua phương pháp liên hợp liên tục (:numref:`sec_mdl-adjoint-method`) và vận chuyển tối ưu (:numref:`sec_mdl-ot-connection`) trong lần đọc đầu tiên. Phần lớn thí nghiệm tại đây kiểm tra các bộ lấy mẫu trên những trường vector dạng đóng để tách biệt rõ sai số rời rạc hóa. Chúng ta giả định người đọc đã quen với phân tích trị riêng (:numref:`sec_mdl-eigendecompositions`), ma trận Jacobi (:numref:`subsec_mdl-jacobian`) và phép lấy điều kiện trên phân phối Gauss, mà không đòi hỏi lý thuyết độ đo.

<!--en:5f1d3268-->
## Ký hiệu {.unnumbered}

<!--en:a2267486-->
:numref:`tab_mdl-dyn-notation` liệt kê các ký hiệu xuất hiện xuyên suốt từ mục này sang mục khác. Mỗi mục đều nhắc lại những ký hiệu cần dùng và định nghĩa riêng các chữ cái chỉ xuất hiện cục bộ một lần. Khi một chữ cái trong bảng mang hai ý nghĩa khác nhau, hàng tương ứng sẽ ghi rõ phạm vi áp dụng của từng nghĩa.

<!--en:78248bb3-->
:Ký hiệu cho chương động lực học.

<!--en:969fc472-->
| Ký hiệu | Ý nghĩa | Xuất hiện đầu tiên tại |

<!--en:812595bb-->
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | trạng thái và đạo hàm theo thời gian của nó | :numref:`sec_mdl-odes-solvers` |

<!--en:b5c29849-->
| $\mathbf x_0$ | trạng thái tại $t=0$: điểm đầu của quỹ đạo; trong quá trình làm nhiễu là một điểm dữ liệu | :numref:`sec_mdl-odes-solvers` |

<!--en:ad7aa4f0-->
| $\mathbf f(\mathbf x,t)$ | trường vector của ODE; trường trôi của SDE | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-sdes` |

<!--en:ffce713d-->
| $\Phi_t$; $\Phi_{s\to t}$ | ánh xạ dòng, $\Phi_t(\mathbf x_0)=\mathbf x(t)$; ánh xạ đưa trạng thái tại thời điểm $s$ sang trạng thái tại thời điểm $t$ | :numref:`sec_mdl-odes-solvers` |

<!--en:5ba1410a-->
| $L$ | hằng số Lipschitz của trường $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:eaf73320-->
| $T$ | thời điểm cuối (chân trời thời gian) | :numref:`sec_mdl-odes-solvers` |

<!--en:1d00be30-->
| $\mathbf A$; $\lambda_j=a_j+\mathrm i\,b_j$; $\mathbf V$, $\boldsymbol\Lambda$ | ma trận của trường tuyến tính $\dot{\mathbf x}=\mathbf A\mathbf x$; các trị riêng của nó; ma trận chứa các vector riêng và ma trận đường chéo chứa các trị riêng | :numref:`sec_mdl-odes-solvers` |

<!--en:4fe1fce3-->
| $\lambda$ | một trị riêng của $\mathbf A$ hoặc của ma trận Jacobi; trong các bộ lấy mẫu ngược thời gian là hệ số nhân $\lambda g$ của biên độ nhiễu được bơm vào | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:6d5a6d1a-->
| $\mathbf K$ | ma trận $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ của phép quay $\dot{\mathbf x}=\mathbf K\mathbf x$ | :numref:`sec_mdl-odes-solvers` |

<!--en:0435ba08-->
| $\mathbf J$ | ma trận Jacobi của $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:010cff50-->
| $\mathbf x^\star$ | điểm bất động của trường, $\mathbf f(\mathbf x^\star)=\mathbf 0$; đối với dòng gradient là điểm tới hạn của hàm mất mát | :numref:`sec_mdl-odes-solvers` |

<!--en:f0264de4-->
| $\mathbf u(t)$, $\mathbf B$ | tín hiệu đầu vào và ma trận đi kèm trong $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ | :numref:`sec_mdl-odes-solvers` |

<!--en:39bf118f-->
| $h$, $t_n=nh$, $\mathbf x_n$ | kích thước bước (viết là $\Delta t$ trong :numref:`sec_mdl-sdes` và :numref:`sec_mdl-fokker-planck-probability-flow`), lưới thời gian, trạng thái tại $t_n$ (nghiệm chính xác hoặc điểm lặp của bộ giải) | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:1ec22aa7-->
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | bước cập nhật chính xác khi giữ cố định đầu vào trên khoảng $h$, $\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | :numref:`sec_mdl-odes-solvers` |

<!--en:13ffa0e2-->
| $R(z)$, $z=h\lambda$ | hàm ổn định của một bộ giải | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:faee3d21-->
| $\varepsilon_n$ | sai số toàn cục $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:abda2338-->
| $\mathcal L$, $\eta$, $\mathbf H$ | hàm mất mát, tốc độ học, ma trận Hesse | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:303f859c-->
| $N$ | tổng số bước tới thời điểm cuối: các bước bộ giải $n=1,\ldots,N$ với $Nh=T$ (hai mục đầu cũng dùng chữ $n$ cho số lượng này); trong :numref:`sec_mdl-score-matching-diffusion-flow` còn chỉ số mức nhiễu $t=1,\ldots,N$ của DDPM | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:cd91af6e-->
| $\boldsymbol\theta$ | tham số của mạng | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:80068c08-->
| $\mathbf a(t)$ | trạng thái liên hợp | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:7240586f-->
| $p_t$ | mật độ của trạng thái tại thời điểm $t$ | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:4bc87d8f-->
| $\boldsymbol\epsilon$ | trong :numref:`sec_mdl-neural-odes-cnf` là vector thăm dò ngẫu nhiên của bộ ước lượng vết; từ :numref:`sec_mdl-sdes` trở đi là nhiễu chuẩn tắc Gauss như trong $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$, mà :numref:`sec_mdl-flow-matching-transport` còn viết là $\mathbf x_1$ cho đầu mút nhiễu | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |

<!--en:5d65b758-->
| $\mathbf X_t$ ($X_t$ trong một chiều) | trạng thái của quá trình ngẫu nhiên tại thời điểm $t$ (biến ngẫu nhiên); $\mathbf x$ là một giá trị cụ thể mà nó nhận | :numref:`sec_mdl-sdes` |

<!--en:67e1a8a6-->
| $\mathbf W_t$ | chuyển động Brown | :numref:`sec_mdl-sdes` |

<!--en:38783c60-->
| $g$, $g(t)$; $\mathbf G$ | biên độ nhiễu của SDE (hệ số khuếch tán), hằng số hoặc phụ thuộc thời gian; ma trận nhiễu | :numref:`sec_mdl-sdes` |

<!--en:7745aba9-->
| $\theta$ | tốc độ hồi quy của quá trình OU $dX=-\theta X\,dt+g\,dW$; trong ví dụ vô hướng của :numref:`sec_mdl-neural-odes-cnf` là tham số của $\dot x=\theta x$ | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |

<!--en:b708859e-->
| $\alpha_t$, $\sigma_t$ | hệ số trung bình và độ lệch chuẩn của $\mathbf X_t$ khi biết $\mathbf X_0$; $\sigma_t$ là mức nhiễu | :numref:`sec_mdl-sdes` |

<!--en:9116a1ed-->
| $\phi$ | một hàm trơn của trạng thái: hàm trong bổ đề Itô và hàm thử đứng sau phương trình Fokker–Planck (ở chỗ khác chỉ góc) | :numref:`sec_mdl-sdes` |

<!--en:fcaf06cd-->
| $\psi$ | một trường vô hướng trơn trong phần kiến thức cơ sở giải tích vector | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d47a0041-->
| $\mathbf s_t=\nabla\log p_t$; $\mathbf s_{\boldsymbol\theta}$ | hàm điểm; hàm điểm học được | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0d1ec1c3-->
| $\mathbf u_t$; $\mathbf u_{\boldsymbol\theta}$ | trường vận tốc vận chuyển mật độ $p_t$ (vận tốc dòng xác suất), không liên quan tới đầu vào $\mathbf u(t)$; trường vận tốc học được | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-flow-matching-transport` |

<!--en:89139d0b-->
| $\mathbf j$ | dòng mật độ xác suất | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:fff21276-->
| $\bar t=T-t$ | đồng hồ đảo ngược thời gian | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:2518d8d3-->
| $w_k$, $r_k(\mathbf x)$, $v_k$ | trọng số trộn, xác suất thành phần hậu nghiệm, phương sai từng thành phần | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d7526930-->
| $\beta(t)$; $\beta_t$, $\bar\alpha_t$ | tốc độ nhiễu của SDE bảo toàn phương sai; lịch nhiễu của DDPM xấp xỉ $\beta(t)$ nhân kích thước bước (viết là $\beta_k$ ở :numref:`sec_mdl-sdes`), cùng tích lũy $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$ tương ứng với $\alpha_t^2$ của ta | :numref:`sec_mdl-sdes`; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:c6687a99-->
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | tọa độ DDIM: điểm co giãn lại $\mathbf x_t/\sqrt{\bar\alpha_t}$ và tỷ số nhiễu trên tín hiệu $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0175a508-->
| $w(t)$; $\gamma$ | trọng số của mức nhiễu $t$ trong hàm mất mát; hệ số dẫn hướng | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:32b140c1-->
| $\pi$ | ghép cặp: phân phối đồng thời của các cặp dữ liệu và nhiễu | :numref:`sec_mdl-flow-matching-transport` |

<!--en:cc94fe75-->
| $\mathrm i$, $\mathbf I$ | đơn vị ảo (chữ đứng), ma trận đơn vị | xuyên suốt |

<!--en:109c4cb5-->
Động lực học: phương trình vi phân, dòng ngẫu nhiên và vận chuyển<br>**ODE và bộ giải · ODE nơ-ron · SDE Itô · PDE Fokker–Planck · khớp hàm điểm · khớp dòng**

<!--en:525812b2-->
::: {.slide title="Vì sao học sâu cần động lực học thời gian liên tục"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:739b4546-->
- **Kiến trúc mạng và bộ tối ưu hóa dưới dạng bước Euler:** Một khối ResNet $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}(\mathbf{x}_l)$ ($h=1$) và hạ gradient $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla\mathcal{L}$ ($h=\eta$) đều là các bước Euler tiến của một ODE, bị chặn trên bởi $\eta < 2/\lambda_{\max}(\mathbf{H})$.

<!--en:d38a9c2d-->
- **Lấy mẫu sinh bằng cách đảo ngược nhiễu:** Cộng thêm các xung nhiễu Brown ($\sim \sqrt{dt}$) làm trơn $p_t(\mathbf{x})$ một cách tất định qua PDE Fokker–Planck, cho phép đảo ngược quá trình từ $\mathcal{N}(\mathbf{0}, \mathbf{I})$ quay về $p_{\text{data}}$.

<!--en:52e627fa-->
::: {.slide title="Lộ trình toán học ba chặng của chương số §{num:chap_mdl-dynamics}"}

<!--en:c8dfc67f-->
[Cấu trúc của chương]{.kicker}

<!--en:6cc56c3f-->
- **Chặng 1: ODE tất định và dòng (§§{sec_mdl-odes-solvers}–§{num:sec_mdl-neural-odes-cnf}):** Tính duy nhất nghiệm Picard–Lindelöf, hàm mũ ma trận $e^{\mathbf{A}t}$, miền ổn định Runge–Kutta $R(h\lambda)$, ODE liên hợp liên tục và quy tắc vết Liouville $\frac{d}{dt}\log p_t = -\operatorname{tr}\mathbf{J}$.

<!--en:fd6d1ff6-->
- **Chặng 2: Giải tích ngẫu nhiên và dòng mật độ (§§{sec_mdl-sdes}–§{num:sec_mdl-fokker-planck-probability-flow}):** Biến thiên bậc hai $(dW)^2 = dt$, bổ đề Itô, hạt nhân Gauss của quá trình OU, PDE Fokker–Planck, SDE ngược của Anderson và ODE dòng xác suất.

<!--en:6aa66c40-->
- **Chặng 3: Học các trường sinh (§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}):** Khớp hàm điểm qua khử nhiễu của Vincent, công thức Tweedie, DDPM/DDIM, khớp dòng có điều kiện và Reflow.

<!--en:23ef19e0-->
::: {.slide title="Bài toán chuẩn xuyên suốt làm trụ cột cho toàn chương"}

<!--en:05adf916-->
[Mạch sư phạm]{.kicker}

<!--en:eee4fa07-->
- **ODE tuyến tính và ODE cứng:** Điểm hút xoắn ốc phẳng ($\lambda = -0.5 \pm \mathrm{i}$) và hệ tắt dần hai mode cứng ($\mathrm{diag}(-50, -1)$) dùng để kiểm nghiệm $e^{\mathbf{A}t}$, bậc chính xác của RK4, phương trình liên hợp và trần kích thước bước hiện.

<!--en:0f0792e5-->
- **Bài toán chuẩn ngẫu nhiên và đa đỉnh:** SDE Ornstein–Uhlenbeck ($dX = -\theta X\,dt + g\,dW$) và hỗn hợp Gauss hai đỉnh dùng để kiểm nghiệm hạt nhân chuyển chính xác, hàm điểm, SDE ngược và sải bước DDIM.

<!--en:83aba0c8-->
- **Bài toán chuẩn vận chuyển 2D:** Phân phối hai vầng trăng khuyết ghép với $\mathcal{N}(\mathbf{0}, \mathbf{I})$ dùng để kiểm tra các đoạn cắt nhau, ngưỡng sàn CFM $C$ và hiệu quả làm thẳng quỹ đạo của Reflow.

<!--en:3cbdd1b1-->
::: {.slide title="Phương trình thống nhất: hạt, mật độ và đảo ngược thời gian"}

<!--en:39418420-->
[Từ điển cốt lõi]{.kicker}

<!--en:9e3e68f4-->
- **SDE thuận và ngược:** Phương trình $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ đảo ngược thời gian qua $d\mathbf{X} = [\mathbf{f} - g^2\nabla\log p_t]\,dt + g\,d\bar{\mathbf{W}}$.

<!--en:30d78ab6-->
- **ODE dòng xác suất tất định:** Phương trình $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\nabla\log p_t(\mathbf{x})$ có cùng mọi phân phối biên $p_t(\mathbf{x})$.

<!--en:ea5f1305-->
- **Đồng nhất thức then chốt:** Viết lại $\tfrac12 g^2\Delta p_t = \nabla\cdot(p_t \cdot \tfrac12 g^2\nabla\log p_t)$ biến khuếch tán Laplace thành vận chuyển tất định dọc theo trường hàm điểm.

<!--en:09587a8c-->
::: {.slide title="Kiến thức tiên quyết và lộ trình đọc chương số §{num:chap_mdl-dynamics}"}

<!--en:123f19cf-->
[Hướng dẫn học tập]{.kicker}

<!--en:dcabe51c-->
- **Kiến thức toán học tiên quyết:** Phân tích trị riêng và chuẩn phổ (§{chap_mdl-linear-algebra}), ma trận Jacobi nhiều biến, toán tử phân kỳ và tích phân từng phần (§{chap_mdl-calculus}), cùng kỳ vọng có điều kiện của phân phối Gauss (§{chap_mdl-probability-statistics}). Không yêu cầu lý thuyết độ đo.

<!--en:f4de0fea-->
- **Lộ trình tối ưu hóa và SSM (§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}):** Bao gồm rời rạc hóa giữ bậc không chính xác cho mô hình không gian trạng thái (Mamba/S4), hiện tượng tăng trưởng quá độ phi chuẩn tắc trong động lượng và tính cứng số trong hạ gradient.

<!--en:07b6eb34-->
- **Lộ trình nhanh tới mô hình khuếch tán và dòng:** Hãy đọc **§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}** về dòng và bộ giải Runge–Kutta, **§{sec_mdl-sdes}** về bổ đề Itô và hạt nhân Ornstein–Uhlenbeck, **§{sec_mdl-fokker-planck-probability-flow}** về SDE ngược thời gian cùng ODE dòng xác suất, rồi **§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}** về khớp hàm điểm và khớp dòng.

<!--en:6fc2ec71-->
- **Chuyên đề nâng cao tự chọn:** Bạn có thể bỏ qua phương pháp liên hợp liên tục (**§{sec_mdl-neural-odes-cnf}**) và lý thuyết vận chuyển tối ưu Wasserstein (**§{sec_mdl-flow-matching-transport}**) trong lần đọc đầu tiên hướng tới sinh ảnh.
