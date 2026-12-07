<!--en:a7b5ef60-->
# Đường đi Gauss: khuếch tán và khớp dòng

<!--en:e59b98e2-->
Như :numref:`sec_diffusion-denoising` đã chỉ ra, một mức nhiễu đơn lẻ $\sigma$ không thể đồng thời đảm nhận cả việc trộn đều giữa các mode lẫn việc sinh mẫu sắc nét: khi $\sigma$ nhỏ, các chuỗi Langevin bị mắc kẹt trong những mode ban đầu, còn khi $\sigma$ lớn, chúng trộn qua lại giữa các mode nhưng lại lấy mẫu từ một mật độ đã bị làm mờ nặng. Cách khắc phục là nối phân phối dữ liệu tại $t = 0$ với phân phối Gauss chuẩn tắc tại $t = 1$ dọc theo một *đường đi Gauss* (Gaussian path) liên tục $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$, rồi bước ngược từ vùng nhiễu cao về mức nhiễu bằng không.

<!--en:43450d3c-->
Mô hình xác suất khuếch tán khử nhiễu (DDPM) :cite:`ho2020denoising`, mô hình dựa trên hàm điểm :cite:`song2019generative,song2021score` và *khớp dòng* (flow matching) :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` đều huấn luyện một mạng duy nhất có điều kiện theo thời gian xuyên suốt các mức $t \in [0, 1]$ bằng hồi quy bình phương tối thiểu. Vì mọi mục tiêu huấn luyện thông dụng (điểm sạch $\mathbf{x}_0$, nhiễu $\boldsymbol\epsilon$, hàm điểm $\nabla \log p_t(\mathbf{x}_t)$, vận tốc $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ và vận tốc góc $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$) đều là hàm affine của $\mathbf{x}_t$ và kỳ vọng hậu nghiệm $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$, một mạng đã huấn luyện trên bất kỳ mục tiêu nào trong số đó cũng hoàn toàn xác định tất cả các mục tiêu còn lại. Trong mục này, ta định nghĩa các đường đi Gauss tiêu chuẩn cùng chiếc đồng hồ chung là log tỷ số tín hiệu trên nhiễu (log-SNR), kiểm chứng lấy mẫu Langevin tôi luyện trên hàm điểm chính xác, suy ra khớp dòng có điều kiện cùng từ điển chuyển đổi mục tiêu, và kiểm tra các mạng đã huấn luyện đối chiếu với sàn mất mát chính xác trên hỗn hợp ba mode.

<!--en:117b7e12-->
## Đường đi từ dữ liệu tới nhiễu

<!--en:3c6efd83-->
Muốn đi qua toàn bộ các mức nhiễu, trước hết ta cần xếp các mức đó thành một dãy liên tiếp được đánh nhãn theo thời gian.

<!--en:253436b9-->
### Tín hiệu, nhiễu và log-SNR

<!--en:befcb7b0-->
Điểm nhiễu ở mục trước, $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$, trở thành một đường đi ngay khi cho $\sigma$ tăng dần theo thời gian. Đường đi này giữ nguyên biên độ dữ liệu và để nhiễu phình lên cho tới khi dữ liệu trở nên không đáng kể. Phương sai của nó tăng không giới hạn nên có tên là đường đi *bùng nổ phương sai* (variance-exploding – VE). Một mạng hoạt động trên đường đi này phải tiếp nhận các đầu vào có độ lớn tăng vọt theo mức nhiễu, khiến cùng một bộ trọng số vừa phải xử lý đầu vào cỡ đơn vị, vừa phải xử lý đầu vào lớn gấp năm mươi lần như trong mô hình ảnh CIFAR-10 của Song và Ermon. Vì lẽ đó, hầu hết các mô hình hiện đại đều thu nhỏ dữ liệu khi nhiễu tăng lên nhằm giữ mọi đầu vào quanh cỡ đơn vị. Một *đường đi Gauss* là cặp hàm $\alpha_t$ và $\sigma_t$ trên $t \in [0, 1]$ xác định điểm nhiễu

<!--en:cef8d225-->
xuất phát từ $(\alpha_0, \sigma_0) = (1, 0)$. Khác với đường đi VE, hai đường đi thông dụng dưới đây đều kết thúc tại nhiễu thuần túy $(\alpha_1, \sigma_1) = (0, 1)$, hoặc sát mức đó.

<!--en:8c9c9e7e-->
Đường đi *bảo toàn phương sai* (variance-preserving – VP) của DDPM :cite:`ho2020denoising` giữ $\alpha_t^2 + \sigma_t^2 = 1$, nhờ vậy dữ liệu có phương sai đơn vị sẽ giữ nguyên phương sai đơn vị dọc cả đường đi. Tốc độ nhiễu $\beta(t) = \beta_{\min} + (\beta_{\max} - \beta_{\min})\, t$ tăng tuyến tính từ $\beta_{\min} = 0.1$ lên $\beta_{\max} = 20$ ấn định tốc độ làm quên dữ liệu. Trong mỗi khoảng thời gian vô cùng bé $dt$, tín hiệu đánh mất một phần $\beta(t)\, dt$ phương sai của nó, nên phần phương sai còn giữ lại bằng hàm mũ của trừ tích phân tốc độ:

<!--en:ab10fa46-->
Hai con số $0.1$ và $20$ không phải chọn ngẫu nhiên. Đó chính là phương sai bước đầu tiên và bước cuối cùng của DDPM, $10^{-4}$ và $0.02$, nhân với $1{,}000$ bước của chuỗi, và tiểu mục tiếp theo sẽ chỉ rõ cách các bước rời rạc chuyển thành tốc độ liên tục. Ở cuối đường đi, $\bar\alpha_1 = e^{-10.05} \approx 4 \cdot 10^{-5}$, đủ sát nhiễu thuần túy cho mọi mục đích thực tế. Theo dõi xuyên thời gian, một điểm trên đường đi VP thực hiện quá trình Ornstein–Uhlenbeck – tức bước đi ngẫu nhiên có lực kéo về gốc tọa độ (:numref:`sec_mdl-ornstein-uhlenbeck`) – trên một chiếc đồng hồ chạy ngày càng nhanh: cả lực kéo lẫn phương sai nhiễu bơm vào đều tỷ lệ với $\beta(t)$, vốn lớn gấp hai trăm lần ở cuối đường đi so với lúc khởi đầu.

<!--en:163cbdaa-->
Đường đi *tuyến tính* của khớp dòng và dòng chỉnh lưu :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` kẻ một đoạn thẳng nối trực tiếp từ mỗi điểm dữ liệu sạch tới vector nhiễu của nó:

<!--en:8c23b723-->
Đây là đường đi đơn giản nhất kết thúc chính xác tại nhiễu thuần túy, trong đó mỗi mẫu di chuyển dọc theo đoạn thẳng của mình với tốc độ không đổi. Chính sự đơn giản ấy đã đưa nó trở thành đường đi mặc định của chương này cũng như của nhiều mô hình sinh ảnh từ năm 2024 :cite:`Esser.Kulal.Blattmann.ea.2024`.

<!--en:f286d3e4-->
Khi nào thì hai đường đi khác nhau, xét tại hai thời điểm khác nhau, lại cung cấp cùng một lượng thông tin cho bộ khử nhiễu? Mọi điều bộ khử nhiễu có thể suy luận từ $\mathbf{x}_t$ chỉ phụ thuộc vào tỷ số giữa tín hiệu và nhiễu, đo bằng đại lượng *log-SNR* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$. Để thấy rõ vì sao, ta nhân điểm nhiễu với hệ số $c = 1/(\alpha_t + \sigma_t)$. Hai hệ số trong $c\alpha_t \mathbf{x}_0 + c\sigma_t \boldsymbol\epsilon$ có tổng bằng một, nên kết quả thu được chính là một điểm nằm trên đường đi tuyến tính tại thời điểm $\sigma_t/(\alpha_t + \sigma_t)$ với đúng cùng tỷ số tín hiệu trên nhiễu đó. Phép nhân với một hằng số đã biết không làm mất đi thông tin nào, nên điểm đã co giãn mang lượng thông tin hệt như $\mathbf{x}_t$.

<!--en:3f7ff6f1-->
Do đó, hai đường đi bất kỳ khi đọc tại những thời điểm có cùng giá trị $\lambda$ đều chứa lượng thông tin như nhau về điểm sạch, và log-SNR đóng vai trò chiếc đồng hồ chung mà mọi đường đi cùng chia sẻ. Đồng hồ này chạy từ $+\infty$ tại dữ liệu xuống tới $-\infty$ tại nhiễu thuần túy. Đường đi tuyến tính quét hết toàn bộ trục đó, còn đường đi VP dừng lại gần $\lambda = -10$. Chọn một đường đi thực chất chỉ là chọn tốc độ trôi của chiếc đồng hồ này, qua đó quyết định quá trình huấn luyện và lấy mẫu sẽ phân bổ thời gian vào vùng nhiễu nào.

<!--en:ae0b988f-->
Lớp `GaussianPath` lưu giữ $\alpha_t$ và $\sigma_t$, tính log-SNR và lấy mẫu $\mathbf{x}_t$. Các hàm khởi tạo của nó xây dựng đường đi VP, đường đi tuyến tính cùng một đường đi thứ ba là đường đi cosin mà ta sẽ gặp ngay dưới đây.

<!--en:fb556c3a-->
Tại $t = 0.5$, đường đi tuyến tính chứa tín hiệu và nhiễu với tỷ lệ bằng nhau, $\lambda = 0$. Vậy đường đi VP đang ở đâu vào thời điểm đó?

<!--en:8dc7e12e-->
Đi được nửa chặng thời gian, đường đi VP đã gần như toàn là nhiễu với $\alpha = 0.28$ và $\lambda \approx -2.5$, và tới $t = 0.9$ nó chỉ còn giữ lại hai phần trăm tín hiệu so với mức mười phần trăm của đường đi tuyến tính. Nó cắt qua mốc $\lambda = 0$ ngay gần $t = 0.26$, nghĩa là dành tới ba phần tư tổng thời gian ở vùng nhiễu áp đảo (:numref:`fig_diffusion-paths`).

<!--en:247b1a8c-->
![Hai đường đi Gauss trên cùng một đồng hồ. (a) Hệ số tín hiệu $\alpha_t$ (nét liền) và hệ số nhiễu $\sigma_t$ (nét đứt) của đường đi bảo toàn phương sai với $\beta(t)$ tăng từ $0.1$ lên $20$, cùng đường đi tuyến tính. (b) Giá trị log-SNR $\lambda_t$ của chúng, cắt ngưỡng trong đoạn $[-10, 10]$. Đường đi bảo toàn phương sai tiến vào vùng nhiễu áp đảo sớm hơn rất nhiều.](../img/mdl-diffusion-paths.svg)

<!--en:0828cb12-->
Đối với ảnh kích thước nhỏ, cách phân bổ này khá lãng phí. :citet:`Nichol.Dhariwal.2021` nhận thấy trên các ảnh có cạnh $32$ và $64$ điểm ảnh, chặng cuối trong lịch nhiễu của DDPM đóng góp rất ít vì nội dung bức ảnh đã bị xóa nhòa từ lâu trước khi chạm mốc $t = 1$. *Đường đi cosin* của họ đặt $\alpha_t = \cos\frac{\pi t}{2}$ (sai khác một độ lệch nhỏ sát đầu dữ liệu) và $\sigma_t = \sin\frac{\pi t}{2}$. Đây vẫn là một đường đi VP, nhưng $\bar\alpha_t$ của nó giảm gần như tuyến tính ở quãng giữa và biến thiên chậm ở cả hai đầu mút, giúp giảm thời gian tiêu tốn ở vùng mà bức ảnh đã biến mất hoàn toàn.

<!--en:d3d09605-->
::: {.callout-important title="Đồng hồ thời gian"}

<!--en:3405696a-->
Xuyên suốt cuốn sách, dữ liệu nằm tại $t = 0$ và nhiễu nằm tại $t = 1$, còn mọi bộ lấy mẫu đều chạy ngược từ $t = 1$ xuống $0$. Các bài báo về khớp dòng đảo ngược chiều thời gian (:numref:`fig_mdl-dyn-time-conventions`): để đối chiếu, hãy thay $t$ của họ bằng $1 - t$, đọc nhiễu $\mathbf{x}_0$ của họ là $\boldsymbol\epsilon$ của ta, dữ liệu $\mathbf{x}_1$ của họ là $\mathbf{x}_0$ của ta và đổi dấu mọi vector vận tốc.

<!--en:d41b94e3-->
Các bài báo về khuếch tán thường viết cùng một đại lượng bằng nhiều bộ ký hiệu khác nhau. :numref:`tab_diffusion-notation` dùng để tra cứu: bảng tổng hợp các ký hiệu mà chương này sử dụng từ đây trở đi cùng cách viết tương ứng trong các bài báo. Bạn có thể lướt qua bảng này trong lần đọc đầu và quay lại đối chiếu mỗi khi gặp ký hiệu lạ trong một bài báo.

<!--en:4c3b244e-->
:Ký hiệu của chương mô hình khuếch tán. Các mục sau sẽ bổ sung thêm một vài ký hiệu riêng tại nơi chúng xuất hiện.

<!--en:2b476dec-->
| ký hiệu | ý nghĩa | cách viết trong các bài báo |

<!--en:def4f6de-->
| $t \in [0, 1]$ | thời gian dọc theo đường đi: dữ liệu tại $0$, nhiễu tại $1$ | dữ liệu tại $t = 1$ trong khớp dòng; chỉ số bước nguyên trong DDPM |

<!--en:d072ade3-->
| $\mathbf{x}_0$, $\boldsymbol\epsilon$, $\mathbf{x}_t$ | điểm sạch, nhiễu Gauss chuẩn tắc, điểm bị nhiễu | $\mathbf{x}_1$ cho dữ liệu, $\mathbf{x}_0$ cho nhiễu trong khớp dòng |

<!--en:088543ae-->
| $\alpha_t$, $\sigma_t$ | hệ số tín hiệu và hệ số nhiễu của đường đi | $\sqrt{\bar\alpha_t}$, $\sqrt{1 - \bar\alpha_t}$ trong DDPM (nơi $\alpha_t$ ký hiệu $1 - \beta_t$) |

<!--en:18f265d1-->
| $\bar\alpha_t = \alpha_t^2$, $\beta(t)$ | bình phương hệ số tín hiệu của đường đi VP, tốc độ nhiễu của nó | |

<!--en:14ea50d1-->
| $k$, $T$, $\beta_k$ | bước của chuỗi DDPM, tổng số bước, phương sai bơm thêm ở bước $k$ | viết $t$ thay cho $k$ |

<!--en:da3d49e5-->
| $\lambda_t$ | log-SNR, $\log(\alpha_t^2 / \sigma_t^2)$ | $-\gamma(t)$ trong VDM |

<!--en:8a878b57-->
| $\sigma$, $\tilde\sigma_i$ | mức nhiễu của đường đi VE; mức thứ $i$ trên thang nhiễu | $\sigma_i$ thay cho $\tilde\sigma_i$ |

<!--en:18056bbe-->
| $p_t$, $\nabla \log p_t$ | mật độ của $\mathbf{x}_t$, hàm điểm của nó | |

<!--en:15afdbac-->
| $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$ | kỳ vọng hậu nghiệm của $\mathbf{x}_0$ và $\boldsymbol\epsilon$ khi biết $\mathbf{x}_t$; thêm chỉ số dưới $\boldsymbol\theta$ là dự đoán của mạng cho chúng | $D_{\boldsymbol\theta}$ (bộ khử nhiễu), $\boldsymbol\epsilon_{\boldsymbol\theta}$ |

<!--en:4b025bf8-->
| $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol\theta}$ | vận tốc biên của đường đi; mạng dự đoán vận tốc đó | $u_t$, $v_t$ trong khớp dòng với dấu ngược lại |

<!--en:f4675ca1-->
| $\mathbf{v}$ | $\alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$, mục tiêu của dự đoán $\mathbf{v}$ | |

<!--en:37344ce8-->
| $\pi_k$, $\boldsymbol\mu_k$, $s$ | trọng số, kỳ vọng và độ lệch chuẩn của các thành phần hỗn hợp (ở đây $k$ đánh chỉ số thành phần) | |

<!--en:a14e6867-->
### Chuỗi DDPM

<!--en:ffadd2bb-->
Đường đi VP ban đầu không ra đời dưới dạng một đường đi liên tục. :citet:`ho2020denoising` định nghĩa một chuỗi Markov gồm $T$ bước nhỏ, mỗi bước co nhẹ điểm hiện tại và cộng thêm một chút nhiễu,

<!--en:e0b3ac0d-->
với các vector Gauss chuẩn tắc độc lập $\boldsymbol\epsilon_k$ và phương sai từng bước $\beta_k \in (0, 1)$. Mỗi bước ánh xạ phương sai đơn vị sang phương sai đơn vị, và vì các nhiễu là những biến Gauss độc lập nên $k$ bước liên tiếp gộp lại thành một lần lấy mẫu duy nhất,

<!--en:e5d22fe0-->
trong đó phần tín hiệu còn giữ lại bằng tích các hệ số co của toàn bộ các bước đã qua (:numref:`sec_mdl-ddpm-discretized-sde` trình bày phép quy nạp chi tiết). Biểu thức dạng đóng này giải thích vì sao quá trình huấn luyện không bao giờ phải mô phỏng tuần tự cả chuỗi: bất kỳ trạng thái $\mathbf{x}_k$ nào cũng chỉ cách $\mathbf{x}_0$ đúng một phép lấy mẫu Gauss.

<!--en:212aee69-->
Đặt các bước tại những mốc thời gian $t_k = k/T$ và chọn $\beta_k = 1 - \bar\alpha_{t_k} / \bar\alpha_{t_{k-1}}$. Khi đó tích rút gọn kiểu lồng nhau về đúng $\bar\alpha_{t_k}$, nên chuỗi rời rạc chính là đường đi VP đọc trên một lưới thời gian. Trên lưới mịn, $\beta_k \approx \beta(t_k)/T$, nghĩa là phương sai bước và tốc độ nhiễu thực chất là cùng một đại lượng tính theo mỗi bước hoặc trên mỗi đơn vị thời gian. :numref:`fig_diffusion-forward-reverse` minh họa chuỗi thuận và chuỗi ngược mà quá trình sinh mẫu vận hành.

<!--en:be27e92e-->
![Mô hình đồ thị của một mô hình khuếch tán. Quá trình thuận (trên) là một chuỗi Markov cố định gồm các phép chuyển tiếp Gauss đi từ dữ liệu $\mathbf{x}_0$ tới nhiễu $\mathbf{x}_T$; quá trình ngược (dưới) là một chuỗi các phép chuyển tiếp Gauss học được với kỳ vọng do mạng nơ-ron dự đoán.](../img/mdl-diffusion-forward-reverse.svg)

<!--en:403f6572-->
Phương thức `grid` liệt kê $\alpha$ và $\sigma$ tại các mốc thời gian cách đều nhau đi từ đầu nhiễu về đầu dữ liệu – lưới mặc định cho các bộ lấy mẫu trong chương này.

<!--en:b92badcf-->
Đường đi của ta cho ra các phương sai bước bằng bao nhiêu khi $T = 1000$? Từ quan hệ $\beta_k \approx \beta(t_k)/T$, ta kỳ vọng khoảng $10^{-4}$ ở bước đầu tiên và $0.02$ ở bước cuối cùng. Vì lưới liệt kê thời gian từ phía đầu nhiễu lùi về, các phần tử đầu tiên của nó thuộc về bước cuối cùng của quá trình thuận.

<!--en:ab9e594f-->
Các phương sai bước tăng dần từ $1.1 \cdot 10^{-4}$ lên $0.0198$, rất sát với lịch tuyến tính từ $10^{-4}$ đến $0.02$ của Ho và cộng sự. Sau một nghìn bước, dữ liệu gốc chỉ còn sống sót một hệ số $\sqrt{\bar\alpha_T} \approx 0.007$.

<!--en:4d881b37-->
### Tôi luyện qua các mức nhiễu

<!--en:465970f9-->
Liệu việc đi xuyên qua nhiều mức nhiễu có làm được điều mà một mức nhiễu đơn lẻ bó tay không? Vì hàm điểm của hỗn hợp làm mờ đã biết chính xác dưới dạng đóng, ta có thể kiểm tra ngay ý tưởng này trước khi huấn luyện bất kỳ mạng nào bằng cách bước dọc xuống đường đi VE của mục trước. Ta chạy quy tắc cập nhật Langevin $\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\nabla \log p(\mathbf{x}) + \sqrt{h}\,\boldsymbol\xi$ ở :numref:`sec_diffusion-denoising` với nhiễu Gauss mới $\boldsymbol\xi$, hạ dần qua một *thang nhiễu* gồm mười mức $\tilde\sigma_i$ chia đều theo thang logarit từ $3$ xuống $0.05$. Mỗi mức thực hiện $100$ bước trên hàm điểm chính xác và nối tiếp ngay tại vị trí mà mức trước đó dừng lại. Kích thước bước $h_i = 0.1\, \tilde\sigma_i^2$ co lại theo bình phương mức nhiễu để biên độ nhiễu bơm vào mỗi bước, $\sqrt{h_i} \approx 0.3\, \tilde\sigma_i$, luôn giữ tỷ lệ cố định so với độ mờ hiện tại.

<!--en:0ba4115e-->
Nhóm đối chứng tiêu dùng cùng tổng cộng $1{,}000$ bước đó nhưng đặt toàn bộ tại mức nhiễu mịn nhất với kích thước bước $h = 0.05$ của mục trước. Bước nhảy này lớn gấp hai trăm lần bước của thang nhiễu ở cùng mức mịn nhất, tạo mọi cơ hội thuận lợi cho nhóm đối chứng vượt qua thung lũng ngăn cách. Cả hai đều xuất phát từ chung $2{,}000$ điểm lấy mẫu từ $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$. Nếu ý tưởng tôi luyện là đúng, thang nhiễu sẽ đáp xuống gần tỷ lệ trọng số $0.5$, $0.3$ và $0.2$, còn nhóm đối chứng sẽ chia đều khoảng một phần ba cho mỗi mode.

<!--en:01b045a9-->
Kết quả cho thấy thang nhiễu đáp xuống trong phạm vi sai số khoảng $0.03$ quanh trọng số thực, chỉ để lọt từ một đến hai phần trăm điểm lạc nằm xa mọi mode so với mức khoảng một phần trăm của chính dữ liệu gốc. Ngược lại, nhóm đối chứng tái tạo đúng độ trải quanh từng mode nhưng giữ nguyên tỷ lệ trọng số của các điểm khởi phát, xấp xỉ một phần ba mỗi mode. Tỷ lệ phân bổ giữa các mode được định đoạt ngay ở những mức nhiễu thô, nơi mật độ đã làm trơn không còn thung lũng ngăn cách; các mức nhiễu mịn về sau chỉ làm nhiệm vụ gọt sắc nét từng mode. Một mô hình khuếch tán cũng phân chia công việc dọc theo đường đi của nó theo đúng nguyên lý ấy. Không hề có mạng nơ-ron nào tham gia ở đây, nên thí nghiệm này kiểm chứng thuần túy bản thân ý tưởng toán học – bất cứ sai sót nào phát sinh về sau đều thuộc về lỗi của mạng xấp xỉ.

<!--en:ecf581e1-->
Cơ chế *động lực học Langevin tôi luyện* (annealed Langevin dynamics) này chính là bộ lấy mẫu của mô hình sinh đầu tiên thuộc họ khuếch tán – mạng hàm điểm có điều kiện theo nhiễu của :citet:`song2019generative`. Một mạng duy nhất nhận mức nhiễu làm đầu vào và được huấn luyện bằng khớp hàm điểm qua khử nhiễu tại mọi bậc của thang, đánh trọng số theo $\tilde\sigma_i^2$ (:numref:`sec_mdl-score-based-generative-modeling`). Các mức nhiễu, kích thước bước và số bước mỗi bậc khi ấy đều phải chọn thủ công, một việc rất nhạy cảm trong không gian nhiều chiều (Bài tập :exref:`ex_gaussian-paths-ladder-spacing`). Đường đi liên tục thay thế mười bậc rời rạc đó bằng một dải liên tục, và một mạng duy nhất phải học trọn vẹn toàn bộ dải ấy.

<!--en:11f4f331-->
## Hồi quy lên trường biên

<!--en:ff244abe-->
Một mạng duy nhất sẽ phục vụ mọi điểm trên đường đi. Trước hết ta quyết định mạng cần học đại lượng gì tại đó, rồi tìm một bài toán hồi quy giúp dạy mạng mà không cần biết trước đáp án.

<!--en:784ef711-->
### Mục tiêu có điều kiện và trường biên

<!--en:846890c0-->
Mạng ở mục trước đã học hàm điểm tại một mức nhiễu duy nhất, và qua công thức của Tweedie cũng học luôn kỳ vọng hậu nghiệm của điểm sạch, $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$. Tại mọi thời điểm, đối tượng duy nhất này cho biết hàm điểm và chỉ hướng di chuyển cho một điểm nhiễu. Nó phụ thuộc vào toàn bộ phân phối dữ liệu nên chưa biết trước. Tuy nhiên, nếu lấy điều kiện thêm theo cả điểm sạch thì bài toán trở nên tầm thường: khi đã biết $\mathbf{x}_0$, dự đoán tốt nhất cho $\mathbf{x}_0$ chính là $\mathbf{x}_0$.

<!--en:700fa94a-->
Bộ lấy mẫu cần biết phải dịch chuyển một điểm nhiễu theo hướng nào, vì vậy ta hãy yêu cầu mạng dự đoán trực tiếp điều đó. Một điểm sạch cùng một mẫu nhiễu di chuyển với *vận tốc có điều kiện* (conditional velocity) là $\dot{\mathbf{x}}_t = \dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$; trên đường đi tuyến tính, đại lượng này là hằng số $\boldsymbol\epsilon - \mathbf{x}_0$. Nhiều điểm như vậy cùng đi qua một vị trí $\mathbf{x}$ cho trước tại thời điểm $t$, mỗi điểm hướng theo một phía riêng, và toàn bộ đám mây tại đó di chuyển với vận tốc trung bình của chúng,

<!--en:8ea71d08-->
tức *vận tốc biên* (marginal velocity). Ở nơi chỉ một điểm sạch duy nhất có thể sinh ra $\mathbf{x}$, đó chính là vận tốc của điểm ấy; ở nơi có nhiều điểm sạch khả dĩ, đó là trung bình có trọng số theo mức độ hợp lý của từng điểm.

<!--en:c50f192d-->
Đối với mô hình hỗn hợp, trường này tính được chính xác. Khi biết thành phần mode, $\mathbf{x}_0$ và $\boldsymbol\epsilon$ tuân theo phân phối Gauss đồng thời với $\mathbf{x}_t$, nên kỳ vọng có điều kiện của chúng là hàm tuyến tính theo $\mathbf{x}_t$, và hàm `velocity` lấy trung bình các kỳ vọng đó trên các mode theo xác suất hậu nghiệm của từng mode.

<!--en:c7c18f28-->
Với dữ liệu thực, ta không thể tính trực tiếp trường này nhưng vẫn có thể học nó. Bình phương tối thiểu khôi phục kỳ vọng có điều kiện, nên ta học một kỳ vọng có điều kiện bằng cách hồi quy lên chính đại lượng nằm bên trong kỳ vọng đó. Đó cũng là cách khớp hàm điểm qua khử nhiễu khôi phục hàm điểm. Đối với vận tốc, phép hồi quy này dẫn đến hàm mất mát *khớp dòng có điều kiện* (conditional flow matching), chỉ khác phép hồi quy lên trường biên chưa biết một hằng số $C$ không phụ thuộc vào mạng:

<!--en:83f84269-->
Hai vế có cùng điểm cực tiểu, nên một mạng được huấn luyện trên vận tốc theo từng mẫu sẽ học được vận tốc biên (:numref:`sec_mdl-flow-matching` trình bày chứng minh). Ta không bao giờ cần biết $\mathbf{u}_t$ để học nó, giống hệt như bộ khử nhiễu không cần biết trước hàm điểm. :numref:`fig_diffusion-blueprint` minh họa cả hai góc nhìn trên mô hình hỗn hợp. Khi cố định $\mathbf{x}_t = \mathbf{x}$, vận tốc có điều kiện $\boldsymbol\epsilon - \mathbf{x}_0$ của đường đi tuyến tính bằng $(\mathbf{x} - \mathbf{x}_0)/t$, và hình vẽ biểu diễn giá trị đối của nó, tức hướng di chuyển của bộ lấy mẫu.

<!--en:42e2bbc2-->
![Góc nhìn có điều kiện và góc nhìn biên của đường đi tuyến tính trên mô hình hỗn hợp, được tính chính xác. (a) Đường đi có điều kiện của một điểm sạch $\mathbf{x}_0$ thuộc mode có trọng số lớn nhất: các đường tròn bán kính $2\sigma_t$ quanh $\alpha_t\mathbf{x}_0$ tại năm thời điểm từ $0$ đến $1$. (b) Đường đi biên: các đường đồng mức của $p_t$ tại cùng các thời điểm đó. (c) Trường có điều kiện $-(\mathbf{x} - \mathbf{x}_0)/t$ tại $t = 0.5$, hướng về điểm sạch duy nhất ấy. (d) Trường biên $-\mathbf{u}_{0.5}(\mathbf{x})$, trung bình hậu nghiệm của các trường có điều kiện.](../img/mdl-diffusion-blueprint.svg)

<!--en:9dfdc739-->
Hàm `target` tính mục tiêu theo từng mẫu trên bất kỳ đường đi nào, và đoạn mã huấn luyện bên dưới yêu cầu nó trả về vận tốc. Hàm `rates` cung cấp $\dot\alpha_t$ và $\dot\sigma_t$ bằng vi phân chế độ thuận, nhờ vậy không đường đi nào cần viết tay đạo hàm. Các loại mục tiêu khác cùng hàm `x0_eps` dùng để đổi dự đoán ngược lại thành $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ sẽ được xét ở tiểu mục tiếp theo.

<!--en:66bb77c0-->
Toàn bộ phương pháp giờ gói gọn trong một ô mã. Mỗi bước lấy mới $512$ điểm từ phân phối hỗn hợp kèm một thời điểm và một vector nhiễu cho từng điểm, rồi hồi quy `TimeMLP` – mạng nhỏ ở mục trước nhận tọa độ điểm cùng các đặc trưng hình sin theo thời gian – lên vận tốc có điều kiện của đường đi tuyến tính. Quá trình huấn luyện chạy $40{,}000$ bước Adam với tốc độ học suy giảm theo cosin và duy trì trung bình trượt của trọng số với chu kỳ bán rã $700$ bước. Bộ trọng số lấy trung bình này làm mượt nhiễu của các bước cuối và chính là bộ trọng số được ta đánh giá bên dưới. Vì mỗi batch đều được sinh mới nên không có tập huấn luyện cố định nào để ghi nhớ, khác với $2{,}000$ điểm cố định ở mục trước (Bài tập :exref:`ex_gaussian-paths-memorization` khảo sát chuyện gì xảy ra khi có tập cố định như vậy). Mỗi mạng chỉ mất khoảng một đến hai phút huấn luyện trên một GPU.

<!--en:7f25a388-->
Mỗi điểm trên đường cong là trung bình của $400$ bước. Giá trị mất mát chững lại gần mức $5$ chỉ sau vài nghìn bước, cao hơn hẳn số không. Phải chăng mạng đã bị kẹt? Ta sẽ thấy rằng không mạng nào có thể làm tốt hơn thế đáng kể.

<!--en:af092958-->
### Các mục tiêu tương đương

<!--en:787aa193-->
Mạng của DDPM dự đoán nhiễu, còn một số mạng khác dự đoán điểm sạch. Lựa chọn này có làm thay đổi điều mạng học được hay không? Tại một $\mathbf{x}_t$ cố định, đây không phải là các đại lượng khác nhau. Lấy kỳ vọng hậu nghiệm hai vế của :eqref:`eq_diffusion-gaussian-path` cho ta $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$ với $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$, nên biết đại lượng này sẽ suy ra đại lượng kia.

<!--en:174daa88-->
Hàm điểm là góc nhìn thứ ba của cùng một đối tượng. Công thức của Tweedie ở mục trước cho biết $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla \log p_\sigma(\tilde{\mathbf{x}})$ đối với $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$. Ta áp dụng công thức này với $\alpha_t \mathbf{x}_0$ đóng vai trò điểm sạch và $\sigma_t$ là mức nhiễu. Khi đó $\alpha_t \hat{\mathbf{x}}_0 = \mathbf{x}_t + \sigma_t^2 \nabla \log p_t(\mathbf{x}_t)$, và hàm điểm là

<!--en:a1bb298f-->
Hàm điểm hướng từ $\mathbf{x}_t$ về kỳ vọng hậu nghiệm đã co giãn, đồng thời chính là dự đoán nhiễu chia cho $-\sigma_t$.

<!--en:bc3c1057-->
Vận tốc biên ở :eqref:`eq_diffusion-marginal-velocity` bằng $\dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$; khử $\hat{\mathbf{x}}_0$ giữa biểu thức này và hàm điểm cho ta đồng nhất thức hàm điểm – vận tốc

<!--en:dfb44afe-->
Trên đường đi tuyến tính, nơi $\dot\alpha_t = -1$ và $\dot\sigma_t = 1$, đồng nhất thức này có dạng

<!--en:ccc4dfbd-->
Vận tốc bằng một bội số đã biết của tọa độ điểm cộng với một bội số đã biết của hàm điểm, cả hai đều do đường đi ấn định. Mô hình vận tốc thực chất là mô hình hàm điểm dưới một lớp áo khác.

<!--en:0d89d092-->
Nhiều mô hình ảnh sử dụng mục tiêu thứ năm là *dự đoán $\mathbf{v}$* :cite:`Salimans.Ho.2022`, với $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$. Trên đường đi VP, ta có thể viết $\alpha_t = \cos\phi_t$ và $\sigma_t = \sin\phi_t$; khi đó $\mathbf{v} = d\mathbf{x}_t/d\phi_t$ là vận tốc theo đơn vị góc thay vì theo đơn vị thời gian. Trên đường đi cosin khi bỏ qua độ dịch nhỏ, $\phi_t = \pi t/2$ nên $\mathbf{v}$ bằng $2/\pi$ lần vận tốc (Bài tập :exref:`ex_gaussian-paths-v-to-velocity`). Salimans và Ho đưa ra mục tiêu này cho các bộ lấy mẫu rất ít bước – vốn truy vấn mạng chủ yếu ở vùng tỷ số tín hiệu trên nhiễu thấp. Tại đó, dự đoán nhiễu chỉ cho lại điểm sạch sau khi chia cho một $\alpha_t$ rất nhỏ, trong khi $\mathbf{v}$ khôi phục điểm sạch mà không cần phép chia nào.

<!--en:dabe2726-->
Cả năm mục tiêu đều là hàm affine của $\mathbf{x}_t$ và một kỳ vọng hậu nghiệm duy nhất, với các hệ số chỉ phụ thuộc vào đường đi và thời điểm. Ta gọi kỳ vọng hậu nghiệm chính xác là *bộ tiên tri* (oracle) – bộ dự đoán mà một mạng hoàn hảo sẽ học được bất kể mục tiêu nào – và gọi các phép quy đổi giữa các mục tiêu là *từ điển* (dictionary). :numref:`tab_mdl-score-noise-velocity` liệt kê đầy đủ từ điển này. Hàm `target` đọc từ điển theo chiều xuôi, từ $(\mathbf{x}_0, \boldsymbol\epsilon)$ sang bất kỳ loại mục tiêu nào, còn `x0_eps` được định nghĩa ngay bên cạnh ở trên đọc theo chiều ngược lại, từ dự đoán thuộc bất kỳ loại nào về $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$. Do đó, một mạng được huấn luyện trên một mục tiêu sẽ xác định cả năm mục tiêu, và một mạng được huấn luyện trên đường đi khác cũng vậy khi được đọc tại thời điểm có cùng log-SNR.

<!--en:43947d35-->
Ta hãy quan sát từ điển này tại một điểm cụ thể. Với phân phối hỗn hợp, hàm `oracle` trả về chính xác $\hat{\mathbf{x}}_0$ và $\hat{\boldsymbol\epsilon}$, nên bất kỳ hàm mất mát hay bộ lấy mẫu nào cũng có thể dùng nó thay cho mạng. Tại điểm $(0.5, -0.5)$ trên đường đi VP ở $t = 0.5$, nơi $\alpha = 0.28$ và $\sigma = 0.96$, ta in ra mọi mục tiêu. Dòng cuối co giãn điểm đó theo hệ số $1/(\alpha + \sigma)$ sang đường đi tuyến tính tại thời điểm có cùng log-SNR là $t = 0.773$, rồi tính trường chính xác `velocity` tại đấy – một công thức khác tại một điểm khác. Kết quả thu được phải bằng $\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$, giá trị mà hai dòng đầu đã cho phép ta nhẩm trước.

<!--en:7d695d89-->
Điểm sạch được dự đoán tại $(0.29, -0.98)$, nằm bên trong tam giác tạo bởi ba tâm $(-2.5, -1.5)$, $(2.5, -1.5)$ và $(0, 2.5)$ chứ không sát tâm nào, bởi tại $\alpha = 0.28$ phân phối hậu nghiệm vẫn trải trên cả ba mode. Hàm điểm bằng dự đoán nhiễu chia cho $-0.96$, còn trường của đường đi tuyến tính trả về $(0.15, 0.75) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$. Năm mục tiêu trên hai đường đi đều xuất phát từ một kỳ vọng hậu nghiệm duy nhất.

<!--en:3f0cfe1d-->
Vậy ta nên huấn luyện theo mục tiêu nào? Một mạng đạt tới bộ tiên tri sẽ không bận tâm. Nhưng mạng thực tế không đạt tới đó, và hai yếu tố thực tiễn sẽ quyết định. Thứ nhất, bộ dự đoán nhiễu không cho biết gì về điểm sạch tại trạng thái nhiễu thuần túy, nơi $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ gặp phép chia cho 0, nên nó phù hợp với những đường đi có $\alpha_t$ luôn dương như VP. Thứ hai, các mục tiêu đánh trọng số thời gian khác nhau. Trên đường đi tuyến tính, mất mát vận tốc bằng mất mát nhiễu nhân trọng số $1/(1 - t)^2$ và bằng mất mát điểm sạch nhân trọng số $1/t^2$ (Bài tập :exref:`ex_gaussian-paths-prediction-targets`), nên sai số bình phương đồng đều theo vận tốc tương ứng với sai số nhiễu nhỏ ở đầu nhiễu và sai số điểm sạch nhỏ ở gần dữ liệu. Trong thực tế có ba cặp chiếm ưu thế: vận tốc trên đường đi tuyến tính, $\mathbf{v}$ trên đường đi cosin và nhiễu trên đường đi VP. Không lựa chọn nào trong ba là sai, và từ điển cho phép chuyển đổi qua lại giữa chúng.

<!--en:364e2a34-->
*Hàm mất mát đơn giản* của DDPM :cite:`ho2020denoising` hồi quy lên nhiễu:

<!--en:e3539b04-->
Hàm điểm theo từng mẫu – tức hàm điểm của mật độ có điều kiện $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ của $\mathbf{x}_t$ khi biết $\mathbf{x}_0$ – bằng $-\boldsymbol\epsilon/\sigma_t$, nên hàm mất mát đơn giản chính là khớp hàm điểm qua khử nhiễu tại mọi mức nhiễu với trọng số $\sigma_t^2$ (:numref:`sec_mdl-ddpm-discretized-sde`). Ho và cộng sự đã suy ra hàm này từ một cận biến phân trên hàm hợp lý rồi lược bỏ các trọng số theo $t$ của cận đó vì mẫu sinh ra trông đẹp hơn khi bỏ trọng số. Mô hình thứ hai của ta giữ đúng lựa chọn của DDPM – mục tiêu nhiễu trên đường đi VP – và không thay đổi bất cứ chi tiết nào khác.

<!--en:8b6bf4ab-->
Nếu cả hai mạng đều huấn luyện tốt, từ điển khẳng định rằng chúng nắm giữ cùng một kỳ vọng hậu nghiệm dù khác đường đi và khác mục tiêu. Sàn mất mát cho phép ta kiểm chứng điều này.

<!--en:576df726-->
### Sàn mất mát

<!--en:43d1e1e1-->
Vì sao mất mát vận tốc lại đi ngang quanh mức $5$? Mỗi mục tiêu đều chứa thành phần nhiễu riêng của mẫu đó, thứ mà không mạng nào có thể dự đoán chỉ từ $\mathbf{x}_t$. Ngay cả bộ tiên tri cũng phải chịu phương sai có điều kiện của mục tiêu lấy trung bình dọc theo đường đi. *Sàn mất mát* (loss floor) này – mà mục trước đã gặp tại một mức nhiễu đơn lẻ – chính là hằng số $C$ trong :eqref:`eq_diffusion-cfm-loss`. Khi cố định $\mathbf{x}_t$, nhiễu bằng $(\mathbf{x}_t - \alpha_t \mathbf{x}_0)/\sigma_t$, nên mọi mục tiêu đều có dạng $c_t \mathbf{x}_0$ cộng một hàm của $\mathbf{x}_t$, và sàn của nó tại thời điểm $t$ là

<!--en:d848d5fb-->
Điểm sạch có $c_t = 1$, nhiễu có $c_t = -\alpha_t/\sigma_t$, còn vận tốc trên đường đi tuyến tính có $c_t = -1/t$. Các mục tiêu chỉ khác nhau ở mức độ phóng đại cùng một phương sai hậu nghiệm.

<!--en:7112c213-->
Ở gần đầu dữ liệu, ta có thể tính nhẩm con số này. Tại $t = 0.1$, các mode vẫn cách xa nhau so với độ lớn của nhiễu, nên phân phối hậu nghiệm xấp xỉ phân phối hậu nghiệm của một mode Gauss đơn lẻ với phương sai $s^2 \sigma_t^2 / (\alpha_t^2 s^2 + \sigma_t^2)$ trên mỗi tọa độ. Nhân với $c_t^2$ rồi lấy tổng trên hai tọa độ, ta thu được sàn nhiễu $2\alpha_t^2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$ và sàn vận tốc $2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$ của đường đi tuyến tính (nơi $\sigma_t = t$). Với $s = 0.5$, đường đi VP ($\alpha = 0.95$, $\sigma = 0.32$) có sàn nhiễu khoảng $1.37$, còn đường đi tuyến tính ($\alpha = 0.9$, $\sigma = 0.1$) có sàn vận tốc bằng $2.35$.

<!--en:e2a625ea-->
Ô mã bên dưới đo từng sàn trên một triệu mẫu ngẫu nhiên tại ba thời điểm cũng như trung bình theo $t$, kèm sai số chuẩn. Mất mát của bất kỳ mạng nào cũng tách thành phần sàn cộng với bình phương khoảng cách trung bình giữa dự đoán của mạng và dự đoán của bộ tiên tri, bởi sai số của bộ tiên tri không tương quan với mọi hàm của $\mathbf{x}_t$. Vì thế ô mã đo trực tiếp phần dư của mạng lấy trung bình trọng số so với sàn thông qua khoảng cách ấy (cột `excess`), đồng thời in kèm mất mát huấn luyện của $1{,}000$ bước cuối ngay bên cạnh (cột `train loss`). Dòng cuối đọc mạng vận tốc như một bộ dự đoán nhiễu trên đường đi VP: hàm `eps_from_velocity` chuyển từng điểm sang đường đi tuyến tính tại cùng mức log-SNR, truy vấn mạng vận tốc tại đó rồi đổi câu trả lời sang $\hat{\boldsymbol\epsilon}$ bằng `x0_eps`.

<!--en:7f80245f-->
Các giá trị sàn tại $t = 0.1$ khớp với ước lượng giải tích một mode của ta trong phạm vi $0.01$. Dọc theo đường đi, hai sàn biến thiên ngược chiều nhau: sàn nhiễu lớn nhất gần $t = 0$ (nơi nhiễu nhỏ không thể phân biệt với phương sai nội tại của mode) và giảm xuống $0.002$ tại $t = 0.9$, trong khi sàn vận tốc tăng lên $\approx 9$ tại $t = 0.9$ trước khi dừng ở $\operatorname{tr}\textrm{Cov}[\mathbf{x}_0]$ tại $t = 1$ (Bài tập :exref:`ex_gaussian-paths-loss-floor`). Khi lấy trung bình theo $t \sim U(0, 1)$, hai sàn chênh nhau một bậc độ lớn ($0.54$ cho nhiễu so với $4.9$ cho vận tốc) do hệ số co giãn mục tiêu $c_t^2$ và nhịp đồng hồ khác nhau của hai đường đi.

<!--en:da58ebf7-->
Cả hai mạng sau huấn luyện đều chạm tới sàn lý thuyết của mình: sai số bình phương trung bình so với bộ tiên tri chính xác (`excess`) là $0.0002$ ở mạng nhiễu và $0.001$ ở mạng vận tốc, thấp hơn nhiều so với sai số chuẩn Monte Carlo của chính phép ước lượng sàn. Hơn nữa, khi mạng vận tốc trên đường đi tuyến tính được truy vấn như bộ dự đoán nhiễu VP qua `eps_from_velocity`, nó đạt đúng cùng mức mất mát ($0.540$) và phần dư ($0.0002$) như mạng được huấn luyện trực tiếp trên mục tiêu nhiễu VP. Cả hai mạng đã học cùng một kỳ vọng hậu nghiệm nền tảng. (Mục tiêu hàm điểm thô $-\boldsymbol\epsilon/\sigma_t$ chia sàn nhiễu cho $\sigma_t^2$ nên phân kỳ khi $t \to 0$; đó là lý do các mạng hàm điểm nhân mục tiêu DSM với trọng số $\sigma_t^2$, đưa bài toán về dự đoán nhiễu.) Biến các trường đã học này thành mẫu sinh mới là chủ đề của :numref:`sec_diffusion-integration`.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:759327f9-->
Đường đi Gauss $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ nội suy giữa dữ liệu sạch tại $t = 0$ và nhiễu Gauss tại $t = 1$, và mọi đường đi như vậy đều dùng chung một đồng hồ chính tắc cho bởi log tỷ số tín hiệu trên nhiễu $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$. Tôi luyện qua nhiều mức nhiễu giải quyết thế tiến thoái lưỡng nan của một mức nhiễu đơn lẻ, bởi các mức nhiễu cao xác lập trọng số toàn cục giữa các mode qua những thung lũng đã được làm trơn, còn các mức nhiễu thấp làm sắc nét từng mode. Hồi quy lên các mục tiêu có điều kiện theo từng mẫu ($\mathbf{x}_0$, $\boldsymbol\epsilon$, $-\boldsymbol\epsilon/\sigma_t$, $\mathbf{v}$ hoặc $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$) huấn luyện mạng xuất ra kỳ vọng có điều kiện tương ứng khi biết $\mathbf{x}_t$; vì cả năm mục tiêu đều là hàm affine của $\mathbf{x}_t$ và $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$, một bộ dự đoán đã huấn luyện duy nhất xác định được cả năm mục tiêu trên bất kỳ đường đi Gauss nào. Cuối cùng, mọi hàm mục tiêu hồi quy theo từng mẫu đều có một sàn mất mát dương $c_t^2\, \mathbb{E}\operatorname{tr}\textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$ phát sinh từ mẫu nhiễu chưa quan sát được, do đó độ chính xác của bộ dự đoán phải được đo bằng phần mất mát dư phía trên sàn này thay vì mất mát huấn luyện thô.

<!--en:2294243a-->
## Bài tập

<!--en:30930e21-->
1. **Từ $\mathbf{v}$ sang vận tốc.** Tại điểm $\mathbf{x} = (0.5, -0.5)$ trên đường đi VP ở $t = 0.5$, nơi $\alpha_t = 0.28$ và $\sigma_t = 0.96$, phần bài học đã in ra dự đoán chính xác $\hat{\mathbf{v}} = (-0.15, 0.88)$.
    1. Trên đường đi VP, $\alpha_t^2 + \sigma_t^2 = 1$. Hãy chứng minh rằng $\hat{\mathbf{x}}_0 = \alpha_t \mathbf{x} - \sigma_t \hat{\mathbf{v}}$ và $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x} + \alpha_t \hat{\mathbf{v}}$, rồi tính tay để khôi phục các giá trị $\hat{\mathbf{x}}_0$ và $\hat{\boldsymbol\epsilon}$ đã in. Làm tròn đầu vào đến hai chữ số thập phân gây sai số khoảng $0.01$.
    1. Đặt $\alpha_t = \cos\phi_t$ và $\sigma_t = \sin\phi_t$. Hãy chứng minh rằng vận tốc bằng $\mathbf{u}_t = \dot\phi_t\, \mathbf{v}$, nghĩa là $\mathbf{v}$ là vận tốc theo đơn vị góc, và suy ra hệ số $2/\pi$ của đường đi cosin.
    1. Đối với đường đi VP của mục này, hãy chứng minh rằng $\dot\phi_t = \beta(t)\, \alpha_t / (2 \sigma_t)$. Hãy tính giá trị của nó tại $t = 0.5$ và khôi phục vận tốc đã in $(-0.22, 1.29)$ từ $\hat{\mathbf{v}}$ trong phạm vi sai số làm tròn của ý đầu.
   :exlabel:`ex_gaussian-paths-v-to-velocity`

<!--en:78362d2f-->
1. **Các mục tiêu vận tốc, nhiễu và điểm sạch.** Trên đường đi tuyến tính, hãy lấy kỳ vọng hậu nghiệm của $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$.
    1. Hãy chứng minh rằng vận tốc biên vừa bằng $(\mathbf{x} - \hat{\mathbf{x}}_0)/t$ vừa bằng $(\hat{\boldsymbol\epsilon} - \mathbf{x})/(1 - t)$.
    1. Theo ý đầu, sai số trong $\hat{\mathbf{x}}_0$ truyền sang vận tốc sau khi chia cho $t$, còn sai số trong $\hat{\boldsymbol\epsilon}$ bị chia cho $1 - t$. Ở gần đầu mút nào của đường đi thì mỗi dự đoán trở thành nguồn ước lượng vận tốc kém chất lượng, và điều này giải thích thế nào việc không bao giờ truy vấn mô hình nhiễu tại $\alpha = 0$? (Bài tập :exref:`ex_mdl-flow-matching-transport-target-conditioning` trong :numref:`sec_mdl-flow-matching-transport` phân tích chi tiết sự lan truyền sai số giữa mọi mục tiêu trên đường đi cosin.)
    1. Hãy chứng minh rằng mất mát vận tốc của $\mathbf{u}_{\boldsymbol\theta} = (\mathbf{x} - \hat{\mathbf{x}}_{0,\boldsymbol\theta})/t$ bằng mất mát điểm sạch $\mathbb{E}\|\hat{\mathbf{x}}_{0,\boldsymbol\theta} - \mathbf{x}_0\|^2$ nhân trọng số $1/t^2$, còn mất mát vận tốc của $\mathbf{u}_{\boldsymbol\theta} = (\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \mathbf{x})/(1 - t)$ bằng mất mát nhiễu nhân trọng số $1/(1 - t)^2$. Khớp dòng nhấn mạnh những khoảng thời gian nào so với từng hàm mất mát không trọng số nói trên?
   :exlabel:`ex_gaussian-paths-prediction-targets`

<!--en:ee1080ed-->
1. [code] **Sàn mất mát.** Hãy sử dụng `oracle` và `floor_and_excess`.
    1. Hãy vẽ đồ thị sàn của mục tiêu vận tốc trên đường đi tuyến tính và của mục tiêu nhiễu trên đường đi VP theo $t$ trên một lưới trong $(0, 1)$. Mỗi sàn đạt giá trị lớn nhất ở đâu? Giá trị mất mát huấn luyện in ra là trung bình trên $1{,}000$ minibatch gồm $512$ điểm; hãy ước lượng sai số chuẩn của nó từ `losses_v`, rồi so sánh với độ chênh lệch giữa mất mát huấn luyện đã in và sàn.
    1. Gọi $\boldsymbol\Sigma$ là ma trận hiệp phương sai của phân phối hỗn hợp với các trị riêng $\kappa_1, \kappa_2$. Đối với dữ liệu Gauss có cùng hiệp phương sai này, hãy chứng minh rằng sàn vận tốc trên đường đi tuyến tính tại thời điểm $t$ bằng $\sum_i \kappa_i / \big((1 - t)^2 \kappa_i + t^2\big)$. Hãy vẽ thêm đường cong này vào đồ thị và giải thích vì sao nó không thể nằm thấp hơn sàn của phân phối hỗn hợp. Vì sao hai sàn trùng nhau ở cả hai đầu mút của đường đi?
    1. Mục tiêu hàm điểm $-\boldsymbol\epsilon/\sigma_t$ có sàn bằng sàn của mục tiêu nhiễu chia cho $\sigma_t^2$. Hãy tính giá trị này trên đường đi VP tại $t = 0.01$, $0.1$ và $0.5$, đồng thời giải thích vì sao không mạng nào được huấn luyện trực tiếp trên mục tiêu này với $t$ phân phối đều trên $(0, 1)$.
    1. Mất mát huấn luyện của mô hình nhiễu chỉ bằng khoảng một phần mười của mô hình vận tốc. Có phải nó là mô hình tốt hơn không? Tại các thời điểm VP $t \in \{0.1, 0.5, 0.9\}$, hãy đo sai số của từng mạng so với bộ tiên tri theo một đơn vị chung là $\mathbb{E}\|\hat{\mathbf{x}}_0 - \hat{\mathbf{x}}_0^\star\|^2$, trong đó $\hat{\mathbf{x}}_0^\star$ lấy từ `oracle`. Hãy quy đổi `ema_eps` bằng `vp.x0_eps`, và quy đổi `ema_v` bằng `eps_from_velocity` tiếp nối bởi $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$. Hãy dùng các hệ số $c_t$ trong bài học để giải thích vì sao mất mát thô lại khác nhau nhiều đến vậy. Phép so sánh nào mới xếp hạng đúng hai mô hình: mất mát thô, phần dư phía trên sàn hay sai số tính theo đơn vị chung?

    *Phần (d) phỏng theo CMU 10-799, [Homework 2](https://kellyyutonghe.github.io/10799S26/assets/pdf/hw2.pdf) (Spring 2026), Question 3(a).*
   :exlabel:`ex_gaussian-paths-loss-floor`

<!--en:c888bbb3-->
1. **Khoảng cách bậc thang ở số chiều cao.** ● Giả sử dữ liệu chỉ gồm một điểm duy nhất tại gốc tọa độ của $\mathbb{R}^d$, sao cho $p_{\tilde\sigma} = \mathcal{N}(\mathbf{0}, \tilde\sigma^2 \mathbf{I})$, và bậc thang nhiễu tăng theo cấp số nhân với tỷ số $q = \tilde\sigma_{i-1}/\tilde\sigma_i > 1$.
    1. Hãy chứng minh rằng $r = \|\mathbf{x}\|$ với $\mathbf{x} \sim p_{\tilde\sigma}$ thỏa mãn $\mathbb{E}[r^2] = d\tilde\sigma^2$ và $\textrm{Var}[r^2] = 2d\tilde\sigma^4$, từ đó suy ra $r$ xấp xỉ tuân theo $\mathcal{N}(\tilde\sigma\sqrt d, \tilde\sigma^2/2)$ khi $d$ lớn.
    1. Một chuỗi rời mức $i - 1$ cùng một mẫu từ $p_{\tilde\sigma_{i-1}}$ sẽ bước vào mức $i$ tại bán kính nằm trong khoảng $\tilde\sigma_{i-1}(\sqrt d \pm 3/\sqrt 2)$ với xác suất cao. Hãy chứng minh rằng $p_{\tilde\sigma_i}$ đặt khối lượng xác suất $\Phi\big(\sqrt{2d}(q - 1) + 3q\big) - \Phi\big(\sqrt{2d}(q - 1) - 3q\big)$ lên khoảng này, trong đó $\Phi$ là hàm phân phối chuẩn tắc. Vì sao khối lượng gần bằng 0 lại đồng nghĩa với việc chuỗi khởi đầu mức mới tại vùng mà mạng hầu như chưa từng thấy đầu vào huấn luyện nào?
    1. :citet:`Song.Ermon.2020` chọn $q$ sao cho khối lượng này xấp xỉ một phần hai. Hãy giải tìm $q$ tại $d = 3072$ – số chiều của ảnh CIFAR-10 – và đếm số mức từ $\tilde\sigma = 50$ xuống $0.01$. Hãy so sánh kết quả với con số $232$ mức trong mô hình CIFAR-10 của họ.
    1. Mức cao nhất cũng phải đủ thô để gộp các mode lại với nhau. Hai thành phần Gauss bằng nhau đặt tại $\pm\mu$ với phương sai $v$ chỉ có một mode duy nhất khi và chỉ khi $\mu^2 \le v$ (Bài tập :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` trong :numref:`sec_mdl-fokker-planck-probability-flow`). Hãy áp dụng tiêu chuẩn này cho hai mode phía dưới của phân phối hỗn hợp để ước lượng mức nhiễu mà tại đó chúng gộp làm một, rồi so sánh với mức đỉnh bằng $3$ của bậc thang.
   :exlabel:`ex_gaussian-paths-ladder-spacing`

<!--en:827c8cfd-->
5. [code] **Nghiệm tối ưu chính xác sẽ ghi nhớ dữ liệu.** Một tập huấn luyện hữu hạn tự bản thân nó là một phân phối – hỗn hợp của các khối lượng điểm – và trường vận tốc chính xác của nó hoàn toàn xác định. :citet:`Bertrand.Gagneux.Massias.ea.2025` xuất phát từ nhận xét rằng đi theo trường chính xác này từ nhiễu sẽ tái tạo đúng các điểm huấn luyện, rồi đặt câu hỏi vì sao mạng được huấn luyện lại khái quát hóa thay vì chỉ ghi nhớ.
    1. Hãy lấy $64$ điểm từ phân phối hỗn hợp và huấn luyện `TimeMLP(256, 3)` bằng `regression_loss(linear, 'velocity')` trên các batch chỉ lấy từ những điểm này.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` là phân phối thực nghiệm (truyền thêm cả tham số `device`), và phương thức `velocity` của nó là trường chính xác với $t > 0$. Hãy đi theo trường này cũng như theo mạng đã huấn luyện từ cùng $2{,}000$ điểm xuất phát Gauss chuẩn tắc với $100$ bước thẳng $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$ tại $t = 1, 0.99, \ldots, 0.01$. Với cả hai tập mẫu thu được, hãy vẽ biểu đồ tần suất khoảng cách tới điểm huấn luyện gần nhất.
    1. Trường nào tái tạo lại tập huấn luyện và trường nào sinh ra các điểm mới? Bertrand và cộng sự lập luận rằng nhiễu trong mục tiêu hồi quy không phải là nguyên nhân giúp mạng khái quát hóa. Hãy lặp lại hai ý đầu với $1{,}024$ điểm huấn luyện và mô tả sự thay đổi của hai biểu đồ tần suất.
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:fca5f435-->
5. [code] **Nghiệm tối ưu chính xác sẽ ghi nhớ dữ liệu.** Một tập huấn luyện hữu hạn tự bản thân nó là một phân phối – hỗn hợp của các khối lượng điểm – và trường vận tốc chính xác của nó hoàn toàn xác định. :citet:`Bertrand.Gagneux.Massias.ea.2025` xuất phát từ nhận xét rằng đi theo trường chính xác này từ nhiễu sẽ tái tạo đúng các điểm huấn luyện, rồi đặt câu hỏi vì sao mạng được huấn luyện lại khái quát hóa thay vì chỉ ghi nhớ.
    1. Hãy lấy $64$ điểm từ phân phối hỗn hợp và huấn luyện `TimeMLP(256, 3)` bằng `regression_loss(linear, 'velocity')` trên các batch chỉ lấy từ những điểm này.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` là phân phối thực nghiệm, và phương thức `velocity` của nó là trường chính xác với $t > 0$. Hãy đi theo trường này cũng như theo mạng đã huấn luyện từ cùng $2{,}000$ điểm xuất phát Gauss chuẩn tắc với $100$ bước thẳng $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$ tại $t = 1, 0.99, \ldots, 0.01$. Với cả hai tập mẫu thu được, hãy vẽ biểu đồ tần suất khoảng cách tới điểm huấn luyện gần nhất.
    1. Trường nào tái tạo lại tập huấn luyện và trường nào sinh ra các điểm mới? Bertrand và cộng sự lập luận rằng nhiễu trong mục tiêu hồi quy không phải là nguyên nhân giúp mạng khái quát hóa. Hãy lặp lại hai ý đầu với $1{,}024$ điểm huấn luyện và mô tả sự thay đổi của hai biểu đồ tần suất.
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:d430f574-->
[Thảo luận](https://d2l.discourse.group/t/36888)

<!--en:790b9f7c-->
Đường đi xác suất Gauss: khuếch tán và khớp dòng<br>**lịch VP, tuyến tính và cosin · đồng hồ log-SNR · thang Langevin tôi luyện · khớp dòng có điều kiện · từ điển chuyển đổi mục tiêu · sàn mất mát**

<!--en:e9c23ed7-->
::: {.slide title="Vì sao cần một dải liên tục các mức nhiễu"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:c9abeec0-->
- **Nhiễu cao ($\sigma \gg s$) giải quyết trọng số toàn cục:** Khi phép làm mờ Gauss lấp đầy các thung lũng sâu $10\text{--}12$ nat giữa các mode, quỹ đạo thiết lập đúng tỷ lệ mode $0.5 / 0.3 / 0.2$.

<!--en:2a165f12-->
- **Nhiễu thấp ($\sigma \ll s$) giải quyết hình học cục bộ:** Khi $\sigma \to 0$, $\nabla\log p_\sigma \to \nabla\log p$, kéo các điểm tụ chặt vào tâm từng mode.

<!--en:fd62e17e-->
- **Đường đi liên tục thống nhất:** Nội suy $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ trên $t \in [0, 1]$ và huấn luyện **một mạng có điều kiện theo thời gian** cho mọi thang đo.

<!--en:0f8fd40c-->
::: {.slide title="Động lực học Langevin tôi luyện trên hàm điểm chính xác"}

<!--en:ab836e82-->
[Kiểm chứng nguyên lý trước khi huấn luyện mạng]{.kicker}

<!--en:54c11b0e-->
Trước khi huấn luyện mạng nơ-ron, ta kiểm nghiệm cơ chế tôi luyện đa thang đo bằng hàm điểm chính xác của hỗn hợp $\nabla \log p_{\tilde\sigma}$ hạ dần qua thang cấp số nhân gồm 10 mức nhiễu $\tilde\sigma_i \in [3.0, 0.05]$ ($100$ bước mỗi mức, kích thước bước $h_i = 0.1\tilde\sigma_i^2$):

<!--en:9adaa085-->
- **Một mức mịn duy nhất ($1{,}000$ bước tại $\tilde\sigma = 0.05$):** Các chuỗi bị kẹt trong các mode ban đầu, trả về trọng số chia đều $\approx [0.33, 0.33, 0.33]$.

<!--en:f82645c9-->
- **Mười mức tôi luyện ($10 \times 100$ bước):** Các mức thô trộn qua thung lũng đã làm trơn còn các mức mịn gọt sắc từng mode, khôi phục $[0.50, 0.30, 0.20]$ với sai số $\pm 0.03$ và chỉ $\approx 1.5\%$ điểm lạc.

<!--en:8f8e15ee-->
- **Vì sao chuyển từ thang rời rạc sang đường đi liên tục:** Tinh chỉnh thủ công các mức rời rạc $\tilde\sigma_i$ và bước nhảy $h_i$ trong không gian nhiều chiều rất mong manh; đường đi liên tục $t \in [0, 1]$ thay thế thang bằng một ODE hoặc SDE trơn.

<!--en:b19a953c-->
::: {.slide title="Đường đi xác suất Gauss: VE, VP và tuyến tính"}

<!--en:c6d70f98-->
[Các lịch nội suy quá trình thuận]{.kicker}

<!--en:124fd6f7-->
Trong khi đường đi bùng nổ phương sai (VE) $\tilde{\mathbf{x}}_t = \mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ để chuẩn đầu vào phình gấp năm mươi lần, các lịch hiện đại co hệ số tín hiệu $\alpha_t$ khi nhiễu $\sigma_t$ tăng để đầu vào luôn giữ cỡ $O(1)$:

<!--en:c9cd8648-->
- **Bảo toàn phương sai (VP / DDPM):** Áp đặt $\alpha_t^2 + \sigma_t^2 = 1$ thông qua tốc độ nhiễu tuyến tính $\beta(t) = 0.1 + 19.9t$:
  $$\bar\alpha_t = \alpha_t^2 = \exp\!\Big(-\int_0^t \beta(r)\,dr\Big)$$

<!--en:b689d64e-->
- **Đường đi tuyến tính (khớp dòng / dòng chỉnh lưu):** Nối $\mathbf{x}_0$ tới $\boldsymbol\epsilon$ bằng đoạn thẳng đi với tốc độ hằng trên $t \in [0, 1]$: $\alpha_t = 1 - t$ và $\sigma_t = t$.

<!--en:187b8cae-->
::: {.slide title="Đồng hồ chung: log tỷ số tín hiệu trên nhiễu"}

<!--en:7a28b62e-->
[Tính tương đương giữa các lịch nhiễu]{.kicker}

<!--en:810385e5-->
- **Co giãn chính xác về đường đi tuyến tính:** Chia $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ cho $\alpha_t + \sigma_t$ ($c = 1/(\alpha_t + \sigma_t)$) sẽ đưa điểm đó về đúng đường đi tuyến tính tại mốc $t_{\textrm{lin}} = \sigma_t/(\alpha_t + \sigma_t)$ với cùng giá trị log-SNR $\lambda_t$.

<!--en:c8d4a14b-->
- **Lịch nhiễu = tái tham số hóa thời gian:** Mọi đường đi Gauss đều đi qua cùng một họ phân phối duy nhất đánh chỉ số bởi $\lambda \in (-\infty, +\infty)$ và chỉ khác nhau ở tốc độ đồng hồ.

<!--en:5603f1a9-->
::: {.slide title="So sánh đồng hồ VP, tuyến tính và cosin trong mã nguồn"}

<!--en:27488ad1-->
[Nhịp độ lịch nhiễu]{.kicker}

<!--en:5387826d-->
Tính `GaussianPath.vp()` và `GaussianPath.linear()` tại $t \in \{0.1, 0.5, 0.9\}$ cho thấy hai lịch phân bổ thời gian dọc trục log-SNR khác nhau ra sao:

<!--en:ebf2f702-->
**Vì sao Nichol và Dhariwal (2021) đưa ra lịch cosin:** Đường đi VP dùng $\beta$ tuyến tính cắt mốc $\lambda_t = 0$ (tín hiệu và nhiễu cân bằng) ngay tại $t \approx 0.26$, tiêu tốn $74\%$ thời gian ở vùng nhiễu áp đảo. **Đường đi cosin** $\alpha_t \approx \cos(\pi t / 2)$ trải tốc độ suy giảm log-SNR đều hơn nhiều trên đoạn $[0, 1]$.

<!--en:6d0cc269-->
::: {.slide title="Chuỗi Markov DDPM là đường đi VP trên lưới rời rạc"}

<!--en:afbfa960-->
[Quá trình thuận thời gian rời rạc]{.kicker}

<!--en:f064a467-->
Ho và cộng sự (2020) định nghĩa DDPM như một chuỗi Markov $T$ bước, co trạng thái đi $\sqrt{1 - \beta_k}$ và bơm nhiễu Gauss độc lập $\sqrt{\beta_k}\,\boldsymbol\epsilon_k$ ở mỗi bước $k = 1, \ldots, T$:

<!--en:68ddb002-->
- **Phân phối biên $k$ bước dạng đóng:** Vì các biến Gauss độc lập cộng gộp phương sai, hợp thành $k$ bước rút gọn thành một phép lấy mẫu duy nhất từ $\mathbf{x}_0$ với $\bar\alpha_k = \prod_{j=1}^k (1 - \beta_j)$:
  $$\mathbf{x}_k = \sqrt{\bar\alpha_k}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_k}\,\boldsymbol\epsilon$$

<!--en:b44a98ac-->
- **Huấn luyện không cần chạy chuỗi:** Quá trình huấn luyện không bao giờ mô phỏng tuần tự $k$ bước – mọi $\mathbf{x}_k$ đều được lấy mẫu với chi phí $O(1)$ từ cặp $(\mathbf{x}_0, \boldsymbol\epsilon)$.

<!--en:fc190140-->
::: {.slide title="Trường vận tốc có điều kiện so với trường vận tốc biên"}

<!--en:49a0efea-->
[Công thức khớp dòng]{.kicker}

<!--en:b6a4afd3-->
- **Vận tốc có điều kiện $\dot{\mathbf{x}}_t = \dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon$:** Vận tốc của từng cặp đơn lẻ (trên đường đi tuyến tính là $\boldsymbol\epsilon - \mathbf{x}_0$); các dây cung của những cặp khác nhau cắt chéo nhau khắp không gian.

<!--en:e743313d-->
- **Trường vận tốc biên $\mathbf{u}_t(\mathbf{x})$:** Vận tốc lấy trung bình hậu nghiệm trên mọi quỹ đạo đi qua $(\mathbf{x}, t)$, xác định một trường vector đơn trị vận chuyển mật độ $p_t$.

<!--en:e02863a8-->
::: {.slide title="Trực quan hóa trường có điều kiện và trường biên"}

<!--en:b511f6e4-->
[Bức tranh hình học trên hỗn hợp 2D]{.kicker}

<!--en:4a7ceddf-->
Trên hỗn hợp ba mode, cả đường đi có điều kiện của một điểm $p_t(\mathbf{x} \mid \mathbf{x}_0)$ lẫn trường vận tốc biên đầy đủ $\mathbf{u}_t(\mathbf{x})$ đều vẽ được dưới dạng đóng:

<!--en:6cf2eeb2-->
- **(a) Đường đi có điều kiện:** Các đường tròn giãn nở bán kính $2\sigma_t$ có tâm tại $\alpha_t\mathbf{x}_0$ ứng với một điểm dữ liệu $\mathbf{x}_0$ duy nhất.

<!--en:25d7c4dd-->
- **(b) Mật độ biên $p_t$:** Khi $t$ chạy từ $0$ tới $1$, ba mode nhọn hòa nhập dần thành một phân phối Gauss chuẩn tắc duy nhất $\mathcal{N}(\mathbf{0}, \mathbf{I})$.

<!--en:621b6423-->
- **(c) Trường có điều kiện $-(\mathbf{x} - \mathbf{x}_0)/t$:** Luôn chĩa thẳng về điểm dữ liệu huấn luyện đơn lẻ $\mathbf{x}_0$ đó.

<!--en:c18b19b5-->
- **(d) Trường biên $-\mathbf{u}_t(\mathbf{x})$:** Lấy trung bình trên mọi điểm sạch khả dĩ theo trọng số $p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$, hướng trơn tru vào cả ba mode.

<!--en:e0c02b4c-->
::: {.slide title="Hồi quy khớp dòng có điều kiện (CFM)"}

<!--en:fd47286a-->
[Huấn luyện không cần biết trước trường biên]{.kicker}

<!--en:d360e3a3-->
- **Đồng nhất thức khớp dòng có điều kiện (Lipman và cộng sự, 2022):** Lấy điều kiện trên $\mathbf{x}_t$ tách hàm mất mát thành sai số so với trường biên cộng với sàn phương sai $C$ không phụ thuộc vào $\boldsymbol\theta$.

<!--en:77d1a4a2-->
- **Gradient trùng khớp:** Vì $\nabla_{\boldsymbol\theta} C = \mathbf{0}$, chạy SGD trên các cặp ngẫu nhiên $(\mathbf{x}_0, \boldsymbol\epsilon)$ có kỳ vọng gradient trùng khít với hồi quy trực tiếp vào trường biên lý tưởng chưa biết $\mathbf{u}_t(\mathbf{x}_t)$.

<!--en:aa14f0c8-->
::: {.slide title="Huấn luyện mạng vận tốc trong năm dòng mã"}

<!--en:5e1f4461-->
[Lập trình và hội tụ]{.kicker}

<!--en:7ec8f50e-->
Huấn luyện `TimeMLP(256, 3)` trên đường đi tuyến tính lấy các batch mới gồm $512$ điểm hỗn hợp, thời gian đều $t \sim U(0, 1)$ và nhiễu $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ trong $40{,}000$ bước Adam:

<!--en:0075f2ce-->
- **Mục tiêu theo từng mẫu:** Trên đường đi tuyến tính, `path.target('velocity', x0, eps, t)` đơn giản là `eps - x0`.

<!--en:6797a842-->
- **Đặc trưng thời gian hình sin:** `TimeMLP` nhúng $t \in [0, 1]$ tại các tần số nhân hình học từ $1$ đến $64\,\text{rad}$ để các mức nhiễu lân cận vẫn phân biệt rõ.

<!--en:f07a8405-->
- **Vì sao mất mát đi ngang gần $4.9$?** Đường cong huấn luyện giảm nhanh rồi đi ngang cao hơn hẳn 0 – không phải vì quá trình huấn luyện bị đình trệ, mà vì sàn phương sai bất khả quy $C$.

<!--en:6734bd4c-->
::: {.slide title="Từ điển mục tiêu: năm góc nhìn của cùng một bộ tiên tri"}

<!--en:5c6ea3ae-->
[Hàm điểm, nhiễu, điểm sạch, v và vận tốc]{.kicker}

<!--en:3cd3cdc1-->
- **Một bộ tiên tri hậu nghiệm, năm hệ tọa độ:** Vì kỳ vọng có điều kiện có tính tuyến tính, hai kỳ vọng hậu nghiệm $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ và $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ xác định trọn vẹn cả năm mục tiêu:
  - **Hàm điểm:** $\nabla\log p_t(\mathbf{x}_t) = -\hat{\boldsymbol\epsilon}/\sigma_t$
  - **Vận tốc góc:** $\hat{\mathbf{v}} = \alpha_t\hat{\boldsymbol\epsilon} - \sigma_t\hat{\mathbf{x}}_0$
  - **Vận tốc biên:** $\mathbf{u}_t = \dot\alpha_t\hat{\mathbf{x}}_0 + \dot\sigma_t\hat{\boldsymbol\epsilon}$

<!--en:c80048fb-->
::: {.slide title="Đồng nhất thức hàm điểm – vận tốc trên các đường đi"}

<!--en:7ce64d8a-->
[Kết nối mô hình hàm điểm và khớp dòng]{.kicker}

<!--en:884f5937-->
- **Đường đi tuyến tính ($\alpha_t = 1 - t, \sigma_t = t$):** $\mathbf{u}_t(\mathbf{x}) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0 = -\frac{\mathbf{x} + t\nabla\log p_t(\mathbf{x})}{1 - t}$.

<!--en:7fcb7149-->
- **Đường đi VP ($\alpha_t^2 + \sigma_t^2 = 1$):** $\mathbf{u}_t(\mathbf{x}) = -\frac{1}{2}\beta(t)\big(\mathbf{x} + \nabla\log p_t(\mathbf{x})\big)$.

<!--en:1d837a58-->
- **Nhận xét chính:** Mạng vận tốc trong khớp dòng và mô hình khuếch tán dựa trên hàm điểm học chính cùng một đối tượng trong các hệ tọa độ khác nhau.

<!--en:67e46e69-->
::: {.slide title="Kiểm chứng từ điển mục tiêu tại một điểm đơn lẻ"}

<!--en:8b60e5c1-->
[Chuyển đổi giữa các đường đi trong mã nguồn]{.kicker}

<!--en:83f3e74a-->
Tại $\mathbf{x} = (0.5, -0.5)$ trên đường đi VP ở $t = 0.5$ ($\alpha_t = 0.28, \sigma_t = 0.96$), ta truy vấn hàm chính xác `oracle` của phân phối hỗn hợp cho cả năm mục tiêu rồi chuyển điểm đó sang đường đi tuyến tính:

<!--en:547993ad-->
::: {.slide title="Điều kiện số thực tế: mục tiêu nào hợp với đường đi nào?"}

<!--en:9124a48a-->
[Khác biệt về tính ổn định số và trọng số]{.kicker}

<!--en:e1aacb23-->
- **Điểm kỳ dị chia cho 0 tại nhiễu thuần túy ($\alpha_1 = 0$):** Dự đoán nhiễu (`'eps'`) tái tạo $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$, dẫn đến phép chia cho $\alpha_t \to 0$ trên các lịch đạt tới nhiễu thuần túy chính xác (do đó `'eps'` cần đường đi VP với $\alpha_1 \approx 0.007 > 0$).

<!--en:45fc0d25-->
- **Vận tốc và dự đoán $\mathbf{v}$ có điều kiện số tốt:** Vận tốc tuyến tính ($\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\hat{\mathbf{u}}$) và dự đoán $\mathbf{v}$ theo cosin ($\hat{\mathbf{x}}_0 = \alpha_t\mathbf{x}_t - \sigma_t\hat{\mathbf{v}}$) tái tạo $\hat{\mathbf{x}}_0$ mà không cần chia cho $\alpha_t$.

<!--en:3f84af8c-->
::: {.slide title="Hàm mất mát đơn giản của DDPM so với trọng số khớp hàm điểm"}

<!--en:e80f6bb1-->
[Thống nhất lịch sử phát triển]{.kicker}

<!--en:06b82d3c-->
Mỗi họ mô hình khuếch tán sinh cột mốc đều tương ứng với một lựa chọn đường đi, một mục tiêu trong từ điển và một cách đánh trọng số thời gian:

<!--en:c8778e0b-->
| Họ mô hình sinh | Đường đi thuận | Mục tiêu hồi quy | Quan hệ với khớp hàm điểm qua khử nhiễu |

<!--en:9e9beb07-->
| **NCSN** (Song và Ermon, 2019) | VE ($\alpha_t = 1, \tilde\sigma_i$) | Hàm điểm $-\boldsymbol\epsilon/\tilde\sigma_i$ | Đánh trọng số bởi $\tilde\sigma_i^2$, đưa mất mát về $\mathbb{E}\|\tilde\sigma_i\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon\|^2$ |

<!--en:8ef92214-->
| **DDPM** (Ho và cộng sự, 2020) | VP ($\alpha_t^2 + \sigma_t^2 = 1$) | Nhiễu $\boldsymbol\epsilon$ | $L_{\textrm{simple}} = \mathbb{E}\|\boldsymbol\epsilon - \boldsymbol\epsilon_{\boldsymbol\theta}(\mathbf{x}_t, t)\|^2 = \mathbb{E}\big[\sigma_t^2\|\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon/\sigma_t\|^2\big]$ |

<!--en:9d0564c8-->
| **Dự đoán $\mathbf{v}$** (Salimans và Ho, 2022) | VP cosin ($\cos\frac{\pi t}{2}$) | Vận tốc góc $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | Bằng $(2/\pi)\,\mathbf{u}_t$; điều kiện số tốt tại $\alpha_1 = 0$ |

<!--en:b0307b42-->
| **Khớp dòng** (Lipman và cộng sự, 2022) | Tuyến tính ($1 - t, t$) | Vận tốc $\boldsymbol\epsilon - \mathbf{x}_0$ | Bằng $\frac{1}{(1-t)^2}\|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$; tốc độ hằng dọc quỹ đạo thẳng |

<!--en:36de75c4-->
::: {.slide title="Sàn mất mát giải tích theo mục tiêu và thời gian"}

<!--en:4517f4a7-->
[Vì sao mất mát huấn luyện không bao giờ về 0]{.kicker}

<!--en:780cff5e-->
- **Mọi mục tiêu đều có dạng $c_t\mathbf{x}_0 + f(\mathbf{x}_t)$ khi cố định $\mathbf{x}_t$:** Vì vậy sàn mất mát bất khả quy của mọi mục tiêu đều bằng $c_t^2$ nhân với vết ma trận hiệp phương sai hậu nghiệm.

<!--en:0d58c2e7-->
- **Giải thích mức chênh lệch đi ngang $9\times$ ($4.91$ so với $0.54$):** Vận tốc tuyến tính ($c_t = -1/t$) đi ngang ở $\approx 4.91$ trong khi nhiễu VP ($c_t = -\alpha_t/\sigma_t$) đi ngang ở $\approx 0.54$: hai mục tiêu được nhân tỷ lệ bởi $c_t^2$ khác nhau và hai đường đi vận hành theo hai đồng hồ khác nhau.

<!--en:e362f24d-->
::: {.slide title="Đo phần mất mát dư phía trên sàn bộ tiên tri chính xác"}

<!--en:00cefcbf-->
[Kiểm chứng tính tương đương giữa các đường đi]{.kicker}

<!--en:5f5fdec9-->
Dùng $10^6$ mẫu Monte Carlo, ta phân rã mất mát của mạng vận tốc tuyến tính đã huấn luyện (`ema_v`) và mạng nhiễu VP (`ema_eps`) thành sàn bộ tiên tri chính xác cộng với sai số dư của mạng $\mathbb{E}\|\text{net} - \text{oracle}\|^2$:

<!--en:fdec55ee-->
**Cả hai mạng học cùng một kỳ vọng hậu nghiệm:** Sai số dư của chúng so với bộ tiên tri đều $\le 0.001$ (nhỏ hơn sai số chuẩn Monte Carlo), và truy vấn mạng vận tốc đường đi tuyến tính như bộ dự đoán nhiễu VP qua `eps_from_velocity` khớp với `ema_eps` đến bốn chữ số thập phân (mất mát $0.540$, phần dư $0.0002$).

<!--en:c479528d-->
::: {.slide title="Cạm bẫy: so sánh trực tiếp mất mát huấn luyện thô giữa các mục tiêu"}

<!--en:3761e17b-->
[Chẩn đoán thực hành]{.kicker}

<!--en:826bb660-->
Vì sàn mất mát co giãn theo $c_t^2$, giá trị mất mát huấn luyện thô trong khuếch tán và khớp dòng ẩn chứa ba cạm bẫy chẩn đoán trái trực giác:

<!--en:ea419047-->
- **Bẫy 1: Đi ngang ở mức cao $\neq$ dưới khớp:** Mất mát khớp dòng vận tốc đi ngang ở $4.9$ và mất mát nhiễu DDPM đi ngang ở $0.54$ *đều* nằm trong khoảng $0.001$ tính từ bộ tiên tri tối ưu Bayes.

<!--en:3ece2ef1-->
- **Bẫy 2: Mất mát thô thấp hơn $\neq$ mô hình tốt hơn:** Chênh lệch $9\times$ giữa $4.9$ và $0.54$ đến từ hệ số phóng đại $c_t^2$ ($1/t^2$ so với $\alpha_t^2/\sigma_t^2$) và nhịp đồng hồ khác nhau của hai đường đi. Các mô hình huấn luyện trên mục tiêu hoặc lịch khác nhau phải được so sánh trong **cùng một đơn vị mục tiêu chung** (chẳng hạn $\mathbb{E}\|\hat{\mathbf{x}}_0 - \mathbf{x}_0\|^2$ tại cùng mức log-SNR $\lambda$) hoặc qua chất lượng mẫu sinh.

<!--en:7811cdc7-->
- **Bẫy 3: Ghi nhớ tập dữ liệu hữu hạn:** Nghiệm tối ưu thực nghiệm trên tập dữ liệu nhỏ gồm $N$ điểm chính là kỳ vọng hậu nghiệm chính xác của $N$ khối lượng delta Dirac – nghiệm này ghi nhớ nguyên xi các mẫu huấn luyện (Bài tập 17.2.5); mạng nơ-ron khái quát hóa được là nhờ thiên kiến quy nạp của kiến trúc làm trơn trường vận tốc trong không gian.

<!--en:16e1ee8b-->
::: {.slide title="Kiểm tra khái niệm: đồng hồ log-SNR và chuyển đổi mục tiêu"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:9db8c264-->
Hãy kiểm tra mức độ nắm vững các đường đi xác suất Gauss và từ điển mục tiêu:

<!--en:be4d8ffe-->
1. **Thời điểm nửa tín hiệu, nửa nhiễu ($\lambda_t = 0$):** Tại thời điểm $t \in [0, 1]$ nào thì phương sai tín hiệu bằng phương sai nhiễu ($\alpha_t^2 = \sigma_t^2$, tức $\lambda_t = 0$) trên đường đi tuyến tính so với đường đi VP có $\log \bar\alpha_t = -(0.1t + 9.95t^2)$?

<!--en:93edb066-->
2. **Co giãn giữa các đường đi:** Tại $t = 0.5$, đường đi VP có $\alpha_{0.5} = 0.28$ và $\sigma_{0.5} = 0.96$. Thời điểm $t_{\textrm{lin}}$ nào trên đường đi tuyến tính có cùng log-SNR, và phải nhân điểm VP $\mathbf{x}_{0.5}$ với số vô hướng $c$ bằng bao nhiêu để chuyển sang đường đi tuyến tính?

<!--en:d6e71d06-->
3. **Sàn nhiễu tại hai đầu mút:** Trên phân phối hỗn hợp 2D ($d = 2$), vì sao sàn dự đoán nhiễu VP tiến về $2$ khi $t \to 0$ và tiến về $0$ khi $t \to 1$?

<!--en:557b98b6-->
**Đáp án:**

<!--en:52fd2ea3-->
1. **Tuyến tính:** $1 - t = t \implies \mathbf{t = 0.50}$. **VP:** $\bar\alpha_t = 0.5 \implies 0.1t + 9.95t^2 = \log 2 \approx 0.693 \implies \mathbf{t \approx 0.26}$ (VP dành $74\%$ thời gian trong vùng nhiễu áp đảo).

<!--en:df941d4a-->
2. **Thời điểm tuyến tính tương ứng:** $t_{\textrm{lin}} = \frac{\sigma}{\alpha + \sigma} = \frac{0.96}{0.28 + 0.96} \approx \mathbf{0.773}$, với hệ số co giãn $c = \frac{1}{\alpha + \sigma} = \frac{1}{1.24} \approx \mathbf{0.806}$.

<!--en:4bd08c7b-->
3. Khi $t \to 1$, $\mathbf{x}_t \approx \boldsymbol\epsilon$ nên $\boldsymbol\epsilon$ gần như được biết chính xác ($\text{floor} \to \mathbf{0}$). Khi $t \to 0$, lượng nhiễu nhỏ $\sigma_t\boldsymbol\epsilon$ không thể phân biệt với độ trải nội tại của từng mode, nên $\hat{\boldsymbol\epsilon} \to \mathbf{0}$ và $\mathbb{E}\|\boldsymbol\epsilon - \mathbf{0}\|^2 = d = \mathbf{2}$.

<!--en:ceceb553-->
::: {.slide title="Tóm tắt: đường đi Gauss và các mục tiêu tương đương"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:d35f4855-->
| Khái niệm / đường đi | Định nghĩa toán học | Tính chất / bất biến chính | Vai trò thực tiễn trong khuếch tán |

<!--en:5d475d12-->
| **Bảo toàn phương sai (VP)** | $\mathbf{x}_t = \sqrt{\bar\alpha_t}\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\boldsymbol\epsilon$ | $\alpha_t^2 + \sigma_t^2 = 1$; chuỗi DDPM rời rạc trên lưới | Giữ đầu vào phương sai đơn vị ở phương sai đơn vị; $\alpha_1 \approx 0.007 > 0$ |

<!--en:37badb4d-->
| **Đường đi tuyến tính (khớp dòng)** | $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | Quỹ đạo có điều kiện thẳng; vận tốc $\boldsymbol\epsilon - \mathbf{x}_0$ | Đạt đúng nhiễu thuần túy $(\alpha_1 = 0, \sigma_1 = 1)$ với tốc độ hằng |

<!--en:3a3111df-->
| **Đồng hồ log-SNR** | $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ | Giảm đơn điệu từ $+\infty$ xuống $-\infty$ | Đồng hồ chính tắc căn chỉnh mọi đường đi Gauss qua $c = 1/(\alpha_t + \sigma_t)$ |

<!--en:8b54fe1f-->
| **Khớp dòng có điều kiện** | $\mathbb{E}\big[\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon)\|^2\big]$ | Bằng sai số biên $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta} - \mathbf{u}_t\|^2 + C$ | Học vận tốc biên $\mathbf{u}_t(\mathbf{x})$ từ các cặp theo từng mẫu |

<!--en:d2b0ed5f-->
| **Từ điển mục tiêu** | $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \nabla \log p_t, \hat{\mathbf{v}}, \mathbf{u}_t$ | Đều là hàm affine theo $\mathbf{x}_t$ và $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ | Chuyển đổi mọi bộ dự đoán đã huấn luyện qua lại giữa các mục tiêu và lịch |

<!--en:20419ccb-->
| **Sàn mất mát bất khả quy** | $c_t^2\,\mathbb{E}[\operatorname{tr}\mathrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)]$ | $\approx 0.54$ (nhiễu VP) so với $\approx 4.9$ (vận tốc tuyến tính) | Giải thích vùng đi ngang cao của mất mát; xếp hạng mô hình theo phần dư trên sàn |
