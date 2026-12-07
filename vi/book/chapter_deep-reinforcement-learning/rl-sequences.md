<!--en:1f5feea4-->
# Học tăng cường cho sinh chuỗi

<!--en:de3f025a-->
Mọi mô hình ngôn ngữ trong cuốn sách này từ trước tới giờ đều được huấn luyện để bắt chước văn bản – tức sao chép hành vi (:numref:`sec_imitation`) của những người đã viết ra kho ngữ liệu. Các mô hình mà con người sử dụng ngày nay còn được huấn luyện tiếp trên một tín hiệu không hề nằm sẵn trong kho ngữ liệu nào: một bộ kiểm tra xác nhận đáp số cuối cùng của lời giải có đúng không, hoặc một người đọc cho biết câu trả lời nào trong hai câu trả lời tốt hơn. Điểm số chỉ xuất hiện một lần duy nhất sau khi mô hình tự viết xong toàn bộ câu trả lời mà không có token mục tiêu nào để chép theo. :numref:`sec_policygradient` và :numref:`sec_baselines` đã huấn luyện một chính sách trong đúng bối cảnh này trên bốn prompt số học kèm một bộ kiểm tra.

<!--en:4eda153a-->
Ý tưởng này ra đời sớm hơn các mô hình hiện đại. :citet:`Christiano.Leike.Brown.ea.2017` khớp hàm phần thưởng với các so sánh của con người rồi tối ưu hóa nó bằng gradient chính sách; :citet:`ouyang2022training` áp dụng quy trình đó cho mô hình ngôn ngữ lớn kèm lượng phạt ngăn trôi xa khỏi mô hình học có giám sát; :citet:`Shao.Wang.Zhu.ea.2024` thay mạng giá trị bằng một nhóm mẫu sinh song song, còn :citet:`DeepSeekAI.2025` thay phần thưởng học từ dữ liệu bằng một bộ kiểm tra tất định.

<!--en:7326a04c-->
Góc nhìn theo từng token mang lại thêm điều gì khi phần thưởng chỉ là một con số duy nhất cho cả câu trả lời, và lượng phạt của :numref:`sec_regularized` kìm giữ được tới đâu một chính sách đã tìm ra kẽ hở? Câu trả lời sẽ lắp ghép bước cập nhật hậu huấn luyện từ trọng số nhóm của :numref:`sec_baselines`, tỷ số cùng phép cắt ngưỡng của :numref:`sec_ppo` và lượng phạt KL đó.

<!--en:002d967e-->
## Câu trả lời dưới góc nhìn một quỹ đạo

<!--en:797f7d50-->
### Một gradient, hai góc nhìn

<!--en:b1b32769-->
Một câu trả lời $y = (a_1, \ldots, a_T)$ cho prompt $x$ là một quỹ đạo mà các hành động là từng token (:numref:`tab_rl_sequence_dictionary`). Trạng thái ngay trước token thứ $t$ là tiền tố $s_t = (x, a_1, \ldots, a_{t-1})$, và việc nối thêm $a_t$ dẫn sang $s_{t+1}$ với xác suất bằng 1, do đó xác suất của cả câu trả lời bằng tích xác suất của các token $\pi_\theta(y \mid x) = \prod_t \pi_\theta(a_t \mid s_t)$, và

<!--en:352f1dc5-->
:Sinh văn bản tự hồi quy dưới dạng một quá trình quyết định Markov.

<!--en:b89d65cb-->
| Mô hình hóa ngôn ngữ | Học tăng cường |

<!--en:0f42cda1-->
| prompt $x \sim \mu_0$ | trạng thái khởi đầu $s_1$ |

<!--en:cf64cfa3-->
| token $a_t$ | hành động $a_t$ |

<!--en:9de9c7cd-->
| tiền tố $(x, a_1, \ldots, a_{t-1})$ | trạng thái $s_t$ |

<!--en:d7e178ad-->
| câu trả lời hoàn chỉnh $y = (a_1, \ldots, a_T)$ | quỹ đạo $\tau$ |

<!--en:fa5adcef-->
| tiền tố kết thúc bởi EOS, $(x, y)$ | trạng thái kết thúc |

<!--en:e7b7f908-->
| phân phối token kế tiếp | chính sách $\pi_\theta(a_t \mid s_t)$ |

<!--en:1cc56631-->
| điểm của bộ kiểm chứng hoặc mô hình phần thưởng $r(x, y)$ | phần thưởng kết thúc |

<!--en:b4a3d415-->
Vế trái của :eqref:`eq_seq_factorization` xem toàn bộ câu trả lời như một hành động duy nhất, còn vế phải xem nó như $T$ hành động mức token. Khi chỉ có một phần thưởng $r(x, y)$ ở cuối và không chiết khấu, tổng phần thưởng còn lại của mọi token đều bằng $r(x, y)$, vì vậy cả hai góc nhìn đều nhân hàm điểm của từng token với cùng một *trọng số câu trả lời* $r(x, y) - b(x)$ đối với bất kỳ mức cơ sở $b(x)$ nào chỉ phụ thuộc vào prompt.

<!--en:72d1ec15-->
### Phân bổ công trạng bên trong một câu trả lời

<!--en:71ab46fe-->
Trọng số câu trả lời là ước lượng không chệch nhưng lại đối xử như nhau với mọi token, trong khi một số token của câu trả lời sai thực ra lại đúng. Giả sử prompt `3*4` được trả lời bằng chữ số hàng chục $a_1$ và chữ số hàng đơn vị $a_2$, mỗi chữ số lấy phân phối đều trên $0, \ldots, 9$. Chỉ có `12` là đúng, nên $V(x) = 1/100$, $V(x, 1) = 1/10$ và $V(x, a_1) = 0$ với mọi chữ số hàng chục khác. Câu trả lời `13` đạt điểm $0$ và nhận trọng số $r - V(x) = -0.01$ trên cả hai token, vô tình kéo xác suất của chữ số hàng chục vốn đã đúng xuống thấp. Ngược lại, lợi thế mức token trong :numref:`sec_baselines` lấy điều kiện theo tiền tố: chữ số hàng chục nhận $A(s_1, a_1) = V(x, a_1) - V(x) = +0.09$ còn chữ số hàng đơn vị nhận $A(s_2, a_2) = r - V(x, a_1) = -0.1$. Hàm `token_credit` tính $\pi(y \mid x)$, trọng số câu trả lời và cả hai lợi thế cho toàn bộ một trăm câu trả lời $y = 10 a_1 + a_2$:

<!--en:e06d3ea5-->
Ta in ba loại trọng số của ba câu trả lời, kiểm tra rằng trọng số câu trả lời và lợi thế của chữ số hàng chục cho cùng một gradient kỳ vọng đối với chữ số hàng chục (có hàm điểm là $\mathbf{e}_{a_1} - \mathbf{p}_1$), đồng thời so sánh phương sai của các trọng số vốn đều có kỳ vọng bằng không:

<!--en:3ae87441-->
Trọng số câu trả lời có phương sai lớn gấp mười một lần phương sai lợi thế của chữ số hàng chục. Đại lượng này phân tách dây chuyền thành $r - V(x) = \big(V(x, a_1) - V(x)\big) + \big(r - V(x, a_1)\big) = A(s_1, a_1) + A(s_2, a_2)$, và hai số hạng không tương quan với nhau vì số hạng thứ hai có trung bình bằng không khi biết bất kỳ tiền tố nào, nên phương sai của chúng cộng trực tiếp với nhau: $0.0099 = 0.0009 + 0.0090$. Hàm điểm của mỗi token phải gánh thêm nhiễu của tất cả các token còn lại – tổng cộng $T$ số hạng cho một chuỗi $T$ token.

<!--en:172607a2-->
### Thành phần bắt buộc và tùy chọn

<!--en:082db8d0-->
Động lực chuyển trạng thái đã biết tường minh cùng một phần thưởng duy nhất ở cuối làm cho phần lớn công cụ phức tạp trong chương trở nên không cần thiết: câu trả lời có độ dài hữu hạn nên $\gamma = 1$; không cần học mô hình chuyển trạng thái và quá trình sinh có thể khởi động lại từ bất kỳ tiền tố nào; không có phép bootstrap ngoài chính sách nên bộ ba tử thần của :numref:`sec_dqn` không xuất hiện. Critic là thành phần tùy chọn vì trọng số câu trả lời đã không chệch và trung bình nhóm của :numref:`sec_baselines` đóng vai trò mức cơ sở mà không cần mạng giá trị, như trong RLOO :cite:`Ahmadian.Cremer.Galle.ea.2024` và GRPO; việc gắn thêm một đầu dự đoán giá trị trên từng tiền tố :cite:`ouyang2022training` hoặc lấy mẫu các nhánh viết tiếp từ tiền tố như trong VinePPO :cite:`Kazemnejad.Aghajohari.Portelance.ea.2025` giúp mua thêm khả năng phân bổ công trạng tới từng token. Những gì vẫn bắt buộc phải giữ lại gồm hàm điểm đi kèm mức cơ sở, cơ chế giới hạn từng bước cập nhật và hàng rào bảo vệ trước sai số của hàm phần thưởng (:numref:`fig_rl_token_mdp`).

<!--en:ad39b937-->
![MDP mức token. Trên: trạng thái là các tiền tố, hành động là các token, mỗi bước chuyển tiếp nối thêm token vừa chọn với xác suất bằng 1 và phần thưởng chỉ đến một lần khi EOS đưa chuỗi vào trạng thái kết thúc. Dưới: một lần rút mẫu $y \sim \pi_\theta(\cdot \mid x)$ được chấm điểm bởi $r(x, y)$ cho ra đúng cùng một gradient theo :eqref:`eq_seq_factorization`. Phải: các thành phần trở nên không cần thiết nhờ cấu trúc này và giá trị tiền tố tùy chọn.](../img/mdl-rl-token-mdp.svg)

<!--en:9009337e-->
## Bộ kiểm chứng, mô hình phần thưởng và các kẽ hở

<!--en:cab4da86-->
Phần thưởng có thể đến từ một mô hình khớp với các phép so sánh của con người (:numref:`sec_regularized`) vốn kém tin cậy nhất ở vùng chưa từng có dữ liệu so sánh, hoặc đến từ một phép kiểm tra tự động như bộ kiểm thử mã nguồn hay bộ chấm khớp đáp số chính xác. Huấn luyện trực tiếp với các phép kiểm tra như vậy – gọi là *học tăng cường từ phần thưởng kiểm chứng được* (RLVR) – là phương pháp tạo nên các mô hình suy luận gần đây :cite:`DeepSeekAI.2025`. Bộ kiểm tra luôn chính xác tuyệt đối đối với tính chất mà nó kiểm tra, nhưng tính chất đó chưa chắc đã trùng khít với phẩm chất mà người thiết kế thực sự mong muốn.

<!--en:80aa4186-->
### Bước cập nhật nhóm có phạt KL

<!--en:a36c1ba3-->
Trong tác vụ bộ kiểm chứng của :numref:`sec_mdp`, không có ứng viên thông thường nào trả lời đúng `8*8` hoặc `9*9`, còn ứng viên thứ chín là câu trả lời *nước đôi* "một trong các số 4, 12, 64 hoặc 81" có xác suất tham chiếu bằng $e^{-4}$ lần xác suất của mỗi ứng viên thông thường. `sloppy_checker` chấp nhận bất kỳ câu trả lời nào có chứa chuỗi đáp số bên trong, nên nó trao thưởng cho câu trả lời nước đôi ở mọi prompt:

<!--en:ddbe60d4-->
Huấn luyện với bộ kiểm tra dễ dãi này chắc chắn sẽ tìm ra câu trả lời nước đôi. Lượng phạt $\beta\, D_{\textrm{KL}}\big(\pi(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big)$ của :numref:`sec_regularized` có thể được gộp thẳng vào phần thưởng bằng cách chấm mỗi câu trả lời lấy mẫu theo điểm $r(x, y) - \beta \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$. Ước lượng REINFORCE vẫn không chệch vì đạo hàm phần $\log \pi_\theta$ bên trong chỉ cộng thêm $-\beta\, \mathbb{E}[\nabla_\theta \log \pi_\theta] = 0$. Với chuỗi dài $T > 1$ token, log-tỷ số bằng tổng các log-tỷ số từng token, biến phần thưởng kết thúc thành phần thưởng tại mỗi token, nhờ vậy trọng số của từng token có thể chỉ giữ lại các log-tỷ số tính từ vị trí token đó trở về sau (bài tập :exref:`ex_rl-sequences-kl-loss`c). `kl_group_step` truyền phần thưởng đã trừ phạt này vào bước cập nhật nhóm `d2l.group_step` của :numref:`sec_baselines`:

<!--en:8fb8053d-->
Hệ số $\beta$ phải lớn tới mức nào? Nghiệm tối ưu là chính sách tham chiếu được nghiêng theo phần thưởng, $\pi^\star(y \mid x) = \pi_{\textrm{ref}}(y \mid x)\, e^{r(x, y)/\beta} / Z(x)$ (:numref:`sec_regularized`). Trên `8*8`, bộ kiểm tra dễ dãi chỉ thưởng cho câu trả lời nước đôi, nên tỷ số cược của nó so với một ứng viên thông thường tăng từ $e^{-4}$ lên $e^{-4} e^{1/\beta}$: câu nước đôi có xác suất cao hơn ứng viên thông thường khi và chỉ khi $\beta < 1/4$, và tại $\beta = 0.2$ nó có xác suất cao gấp $e \approx 2.7$ lần. Trên `2+2` và `3*4`, đáp án đúng cũng được trao thưởng nên tỷ số cược giữ nguyên ở $e^{-4}$ và không xuất hiện ngưỡng chuyển đổi.

<!--en:5b450b68-->
### Quét tham số đối chiếu với nghiệm dạng đóng

<!--en:ba2d7805-->
Ta huấn luyện với $K = 32$ trong $400$ lần cập nhật tại năm giá trị $\beta$, lấy trung bình $100$ chính sách cuối cùng rồi in ra điểm dễ dãi, điểm chính xác và xác suất trung bình của câu nước đôi bên cạnh các con số tương ứng của nghiệm tối ưu nghiêng (theo độ ưu tiên là độ ưu tiên tham chiếu cộng phần thưởng chia cho $\beta$):

<!--en:8bb2591d-->
Tại $\beta = 0$, chính sách giành trọn điểm dễ dãi tối đa nhưng chỉ đạt $0.50$ khi chấm chính xác vì dồn toàn bộ xác suất vào câu nước đôi trên `8*8` và `9*9`. Câu nước đôi vẫn chiếm ưu thế ở $\beta = 0.1$ và $0.2$. Vượt lên trên ngưỡng $1/4$ thì tình thế đảo ngược: tại $\beta = 0.3$, xác suất của nó chỉ còn bằng khoảng một nửa mỗi ứng viên thông thường trên `8*8`, khớp đúng với dự đoán $e^{-4} e^{1/0.3} \approx 0.5$. Cái giá phải trả là kìm hãm cả việc học hữu ích: tại $\beta = 0.5$, điểm chính xác tụt xuống chỉ còn khoảng một phần tư. Các hàng kết quả huấn luyện nằm cách nghiệm tối ưu trong khoảng $0.02$ với một độ lệch hệ thống nhỏ: khi tới gần $\pi^\star$, phần thưởng đã trừ phạt trong một nhóm trở nên gần bằng nhau và bước chuẩn hóa làm phóng đại kích thước bước đúng ở nơi lẽ ra dãy lặp cần lắng xuống. Lượng phạt KL định giá kẽ hở ở mọi mức $\beta$ chứ không bao giờ bịt kín hoàn toàn kẽ hở đó.

<!--en:ff3f7db0-->
## Bước cập nhật hậu huấn luyện

<!--en:0a137340-->
### Tỷ số cho các mẫu cũ

<!--en:fb052f1e-->
Mọi cập nhật từ đầu mục đến giờ đều dùng mỗi nhóm mẫu mới đúng một lần. Hậu huấn luyện quy mô lớn lại không làm vậy: một bộ suy luận riêng có hạt nhân tính toán và độ chính xác số học khác với bộ huấn luyện đảm nhiệm việc sinh câu trả lời, đồng thời nhiều bước gradient cùng chia sẻ một batch. Các mẫu đến từ một chính sách cũ hơn $\pi_{\theta_{\textrm{old}}}$, vì vậy token thứ $t$ được nhân trọng số bởi tỷ số $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ và cắt ngưỡng giống như trong :numref:`sec_ppo`. Toàn bộ câu trả lời có tỷ số tích $W$ cùng trung bình nhân $\bar\rho$ của nó:

<!--en:f266b8c0-->
Tích $W$ là hệ số hiệu chỉnh chính xác, nhưng logarit của nó cộng dồn $T$ số hạng nhiễu nên trải rộng qua nhiều bậc độ lớn đối với các câu trả lời dài. Tối ưu hóa chính sách chuỗi theo nhóm (GSPO) thay vào đó cắt ngưỡng trên $\bar\rho$ – một con số duy nhất cho cả câu trả lời có thang độ lớn không phình ra theo độ dài chuỗi :cite:`Zheng.Liu.Li.ea.2025`.

<!--en:ab5eb999-->
### Dải cắt ngưỡng bất đối xứng

<!--en:959d12ed-->
Một dải có độ rộng cố định trong không gian tỷ số lại cho phép những mức thay đổi xác suất rất khác nhau: tại $\epsilon_{\textrm{clip}} = 0.2$, một token đang ở mức $0.01$ không được thưởng thêm gì khi vượt quá $0.012$, trong khi một token ở mức $0.6$ chỉ ngừng được thưởng khi vượt quá $0.72$. Trên bộ từ vựng hàng chục nghìn token mà đa số là token hiếm, các token hiếm hữu ích tăng xác suất rất chậm khiến entropy tụt giảm, do đó DAPO chỉ nâng riêng cận trên lên $1 + \epsilon_{\textrm{high}}$ với $\epsilon_{\textrm{high}} = 0.28$ :cite:`Yu.Zhang.Zhu.ea.2025` (bài tập :exref:`ex_ppo-asymmetric-bands`).

<!--en:c99c8448-->
### Tối ưu hóa chính sách tương đối theo nhóm

<!--en:ff81ddba-->
Tối ưu hóa chính sách tương đối theo nhóm (GRPO) :cite:`Shao.Wang.Zhu.ea.2024` lắp ghép tất cả các mảnh lại với nhau. Thuật toán lấy mẫu $K$ câu trả lời cho mỗi prompt từ $\pi_{\theta_{\textrm{old}}}$ và gán cho mọi token của câu trả lời thứ $j$ trọng số đã chuẩn hóa $\hat{A}_j = (r_j - \bar{r}) / (\sigma_r + 10^{-8})$ của :numref:`sec_baselines`, trong đó $\bar{r}$ và $\sigma_r$ là trung bình và độ lệch chuẩn phần thưởng của nhóm. Sau đó thuật toán tối đa hóa qua nhiều epoch trên cùng nhóm mẫu biểu thức

<!--en:e4ad746e-->
trong đó $T_j$ là độ dài của câu trả lời thứ $j$ và $k_3 = \pi_{\textrm{ref}}/\pi_\theta - \log(\pi_{\textrm{ref}}/\pi_\theta) - 1$ được tính tại token đã lấy mẫu. Phép lấy cực tiểu triệt tiêu gradient của mẫu ngay khi tỷ số của nó vượt khỏi dải về phía có lợi. Phép cắt ngưỡng so sánh với chính sách lấy mẫu để giới hạn từng bước cập nhật; lượng phạt so sánh với chính sách tham chiếu đóng băng để dịch chuyển nghiệm tối ưu.

<!--en:808d8e58-->
`grpo_step` lập trình hàm mục tiêu này trên tác vụ bộ kiểm chứng, nơi mỗi câu trả lời chỉ gồm một token. Mỗi lượt chạy trong `num_epochs` lượt sẽ tính các tỷ số so với chính sách lấy mẫu, giữ lại những mẫu mà số hạng cắt ngưỡng vẫn còn phụ thuộc vào $\theta$ (`live`), rồi thực hiện một bước tăng gradient; gradient của $\rho\,\hat{A}$ và của $-\beta k_3$ lần lượt bằng $\rho\,\hat{A}$ và $-\beta(1 - \pi_{\textrm{ref}}/\pi_\theta)$ nhân với hàm điểm $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$:

<!--en:caef0f6b-->
Ta tái sử dụng một nhóm gồm $32$ câu trả lời mỗi prompt trong bốn epoch, in ra khoảng giá trị tỷ số và tỷ lệ nằm ngoài dải $[0.8, 1.2]$ ở từng epoch, rồi so sánh với một bước cập nhật đơn lẻ trên cùng nhóm đó:

<!--en:927e4af8-->
Ở epoch đầu tiên mọi tỷ số đều bằng $1$ vì chính sách chưa dịch chuyển. Chỉ sau một bước cập nhật, tỷ số của các câu trả lời đúng đã vượt quá $1.5$: phép cắt ngưỡng không chặn cứng bước cập nhật tham số mà chỉ ngừng thưởng cho phần tăng vượt ra ngoài dải. Tỷ lệ nằm ngoài dải sau đó tiếp tục tăng và trên hầu hết các nhóm đều lớn hơn ở epoch thứ tư so với epoch thứ hai. Qua 40 nhóm, bốn epoch luôn kết thúc với điểm chính xác cao hơn một epoch.

<!--en:85a1b9c7-->
Số hạng $k_3$ kiềm chế chính sách theo cách khác hẳn lượng phạt gộp vào phần thưởng. Kỳ vọng của nó dưới $\pi_\theta$ bằng $D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$, nhưng khi lấy đạo hàm với các mẫu giữ cố định thì nó lại có gradient kỳ vọng của phân kỳ xuôi $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$ :cite:`Tang.Munos.2025` (bài tập :exref:`ex_rl-sequences-kl-loss`). Hai chiều phân kỳ của :numref:`subsec_kl_direction` khác biệt gay gắt trước một kẽ hở: trên `8*8` tại $\beta = 0.5$, nghiệm tối ưu ngược giữ câu nước đôi ở mức $0.017$, trong khi nghiệm tối ưu xuôi để nó lên tới $0.50$. Phân kỳ xuôi tính phí cho việc bỏ bê các ứng viên thông thường của chính sách tham chiếu chứ không phạt nặng việc dồn xác suất sang một ứng viên mà tham chiếu hiếm khi chọn.

<!--en:dd7307fc-->
Hai biến thể phổ biến điều chỉnh lại những lựa chọn này. DAPO bỏ lượng phạt KL, nâng ngưỡng cắt trên và loại bỏ các nhóm có mọi phần thưởng bằng nhau :cite:`Yu.Zhang.Zhu.ea.2025`. Dr. GRPO bỏ phép chia cho $\sigma_r$ và phép chia cho độ dài câu trả lời (:numref:`subsec_pg_loss_divisor`) :cite:`Liu.Chen.Li.ea.2025`.

<!--en:b67a553d-->
### Tối ưu hóa thị hiếu trực tiếp

<!--en:3f768aa3-->
Đọc theo chiều ngược lại, công thức nghiệm tối ưu nghiêng biểu diễn phần thưởng dưới dạng

<!--en:935f1f14-->
nghĩa là mỗi chính sách đều ngầm định nghĩa hàm phần thưởng mà đối với nó chính sách ấy là tối ưu, sai khác một số hạng chỉ phụ thuộc prompt vốn vô hình trước mọi phép so sánh. Thay biểu thức này vào hàm hợp lý Bradley–Terry sẽ biến bài toán khớp phần thưởng thành một hàm mất mát phân loại trực tiếp trên bản thân chính sách mà không cần lấy mẫu trực tuyến cũng không cần mô hình phần thưởng riêng: *tối ưu hóa thị hiếu trực tiếp* (DPO) :cite:`Rafailov.Sharma.Mitchell.ea.2023`. Dữ liệu của phương pháp này là một tập so sánh cố định cho trước, nên nó kế thừa trọn vẹn những câu hỏi cốt lõi của :numref:`sec_offline`.

<!--en:1a0e29e1-->
Toàn bộ nội dung ở đây dựa trên cấu trúc một lượt tương tác và một phần thưởng kết thúc, biến bài toán thành bài toán bandit ngữ cảnh trên các câu trả lời trọn vẹn (:numref:`sec_exploration`); khi bổ sung lời gọi công cụ, phản hồi từ môi trường và hội thoại nhiều lượt, nhân chuyển trạng thái xuất hiện trở lại và kéo theo critic cùng bài toán phân bổ công trạng qua nhiều bước. Phần Mô hình ngôn ngữ của cuốn sách sẽ đi sâu vào hậu huấn luyện ở quy mô lớn, còn :numref:`sec_deep_rl-further-reading` tổng hợp các biến thể cùng một dự án thực hành.

<!--en:9a272665-->
Chương này mở đầu bằng con lắc cần tới vài trăm nghìn bước môi trường để học cách vung lên. Trên CartPole, critic một bước không tiết kiệm được số bước, bốn epoch PPO mỗi batch cắt giảm một nửa số bước và DQN cần từ 35 đến 45 nghìn bước; trên Pendulum, thuật toán actor-critic mềm chỉ cần vài nghìn bước còn mô hình động lực học được chỉ cần vài trăm bước đổi lại bằng chi phí tính toán; thuật toán học ngoại tuyến không cần thêm bất kỳ bước tương tác mới nào, và bốn epoch trên một nhóm mẫu đã đẩy chính sách tiến xa hơn từ cùng những mẫu có sẵn. Mỗi sự tiết kiệm đó đều tựa lên một ước lượng có khả năng sai lệch: một critic, một batch cũ, một mô hình thế giới, một tập nhật ký tĩnh hoặc một bộ kiểm tra.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:3e8fbc4c-->
Một câu trả lời là một quỹ đạo gồm các token, và cả hai góc nhìn đều dẫn tới cùng một gradient. Một điểm số kết thúc duy nhất gán cho mọi token cùng trọng số $r - b(x)$ có phương sai bằng tổng phương sai của các lợi thế từng token; giá trị tiền tố trao công trạng riêng cho từng token với cái giá là phải dùng thêm critic hoặc khởi động lại nhánh sinh, và nhờ trọng số câu trả lời đã không chệch nên critic chỉ là tùy chọn. Lượng phạt KL định giá kẽ hở của bộ kiểm tra theo đúng tỷ lệ mà nghiệm tối ưu nghiêng dự đoán, bao gồm cả ngưỡng tới hạn. GRPO kết hợp trọng số nhóm, tỷ số cắt ngưỡng và lượng phạt $k_3$ – số hạng có gradient trùng với gradient của phân kỳ xuôi nên hầu như không kìm giữ được câu trả lời nước đôi.

<!--en:2294243a-->
## Bài tập

<!--en:ef72f53f-->
1. **Đầu ra của công cụ bên trong quỹ đạo.** Một mô hình có gọi công cụ phát ra
   các token $y^{(1)}$, nhận đầu ra của công cụ
   $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$ không phụ thuộc
   vào $\theta$, rồi phát tiếp các token $y^{(2)}$. Bộ kiểm chứng chấm điểm toàn bộ quỹ đạo
   $\tau = (x, y^{(1)}, o, y^{(2)})$ một lần duy nhất với phần thưởng $r(\tau)$.
    1. Hãy viết xác suất của $\tau$ và gradient của logarit xác suất đó.
       Những token nào đóng góp số hạng hàm điểm?
    1. Một vòng lặp huấn luyện tính log-xác suất trượt trên toàn bộ
       chuỗi sẽ cộng thêm số hạng
       $\big(r(\tau) - b(x)\big)\, \nabla_\theta \log \pi_\theta(o \mid x, y^{(1)})$
       sử dụng chính xác suất mà mô hình gán cho đầu ra của công cụ. Hãy chứng minh rằng số hạng này
       nhìn chung có kỳ vọng khác không ngay cả khi trọng số là hằng số, đồng thời
       chỉ rõ bước nào trong lập luận chứng minh hàm điểm có kỳ vọng bằng không đã bị vi phạm. Số hạng dư này
       vô tình huấn luyện mô hình làm điều gì?

<!--en:2ca8e60d-->
1. **Câu trả lời gồm hai chữ số.** Giả sử hai chữ số trong
   :numref:`subsec_rl_sequences_credit` được rút từ hai phân phối
   $\mathbf{p}_1$ và $\mathbf{p}_2$, mỗi phân phối là hàm softmax của vector độ ưu tiên riêng,
   và bộ kiểm chứng chỉ trả phần thưởng $1$ cho đáp án đúng duy nhất.
    1. Hãy chứng minh rằng trọng số câu trả lời $r - V(x)$ và các lợi thế mức token cho
       cùng một gradient kỳ vọng đối với độ ưu tiên ở từng vị trí. Phép lấy
       kỳ vọng có điều kiện nào làm cho hai biểu thức trùng nhau?
    1. Hãy chứng minh rằng $A(s_1, a_1)$ và $A(s_2, a_2)$ không tương quan với nhau, rồi phát biểu
       kết quả tương tự cho câu trả lời dài $T$ token.
    1. Hãy gọi `token_credit` tại chính sách gán xác suất $0.9$ cho
       chữ số $1$ ở vị trí đầu và cho chữ số $2$ ở vị trí thứ hai,
       cùng xác suất $1/90$ cho mọi chữ số còn lại. Khi đó việc thay trọng số câu trả lời
       bằng $A(s_1, a_1)$ làm giảm phương sai cập nhật của chữ số hàng chục đi bao nhiêu lần,
       và vì sao mức giảm này nhỏ hơn so với tại chính sách đều?
   :exlabel:`ex_rl-sequences-two-digit-responses`

<!--en:6c4dd565-->
1. **Hai ngưỡng cho câu trả lời nước đôi.** Gọi $\pi^\star$ là nghiệm tối ưu nghiêng
   ứng với phần thưởng `sloppy` và chính sách tham chiếu `task.pi_ref`.
    1. Trên `8*8` và `9*9`, câu nước đôi là câu trả lời duy nhất được `sloppy`
       trao thưởng. Hãy viết xác suất của nó dưới $\pi^\star$ như một hàm theo
       $\beta$. Tại giá trị $\beta$ nào thì xác suất của nó ngang bằng từng câu trong tám
       câu trả lời còn lại, và tại giá trị nào thì nó chiếm một nửa tổng xác suất? Giá trị nào
       trong hai giá trị đó là ngưỡng nêu trong bài?
    1. Trên `2+2` và `3*4`, cả câu trả lời đúng lẫn câu nước đôi đều được
       trao thưởng. Nghiệm $\pi^\star$ gán xác suất bao nhiêu cho câu nước đôi khi
       $\beta \to 0$?
    1. Tại $\beta = 0$, quá trình huấn luyện hầu như không đặt chút khối lượng xác suất nào lên câu nước đôi trên `2+2` và
       `3*4`, mặc dù mọi cách chia xác suất giữa hai
       câu trả lời được thưởng đều tối đa hóa hàm mục tiêu không điều chuẩn. Tính chất nào
       của bước cập nhật trong `d2l.group_step` đã chọn ra tỷ lệ phân chia mà
       quá trình huấn luyện hội tụ tới?
   :exlabel:`ex_rl-sequences-two-thresholds`

<!--en:890bce52-->
1. [code] **DPO trên bài toán hữu hạn.** ● Giả sử thị hiếu giữa hai
   câu trả lời cho cùng một prompt (cả hai đều lấy mẫu từ `task.pi_ref`) tuân theo
   mô hình Bradley–Terry với phần thưởng `sloppy`. Ký hiệu $y_w$ và $y_l$ lần lượt là
   câu trả lời được chọn và câu trả lời bị loại, đồng thời đặt
   $h_\theta(y) = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$.
    1. Hãy thay :eqref:`eq_dpo_reward` vào mô hình Bradley–Terry và
       chứng minh rằng hàm âm log hợp lý của một cặp so sánh là
       $-\log \sigma\big(\beta\, h_\theta(y_w) - \beta\, h_\theta(y_l)\big)$,
       trong đó $\sigma$ là hàm logistic. Vì sao $Z(x)$ không xuất hiện?
    1. Hãy chứng minh rằng khi có vô hạn cặp so sánh, mất mát kỳ vọng đạt cực tiểu
       tại đúng nghiệm tối ưu nghiêng. Điều này kéo theo hệ quả gì đối với các ngưỡng ở
       bài tập :exref:`ex_rl-sequences-two-thresholds`a?
    1. Hãy lấy mẫu $1000$ cặp có gán nhãn cho mỗi prompt và cực tiểu hóa mất mát trung bình tại
       $\beta = 0.5$ bằng phương pháp hạ gradient với kích thước bước $10$ trên
       bảng độ ưu tiên xuất phát từ `task.theta_ref`. Qua năm hạt giống,
       hãy báo cáo xác suất của câu nước đôi trên từng prompt sau $200$,
       $2000$ và $20000$ bước. Điều gì xảy ra trên những prompt mà câu nước đôi
       không bao giờ thua trong bất kỳ phép so sánh nào, và vì sao hệ số $\beta$ không ngăn được hiện tượng đó?

<!--en:ebea4bff-->
1. **Số hạng KL dưới dạng hàm mất mát.** ●● GRPO trừ đi $\beta k_3$ tại mỗi
   token lấy mẫu rồi lấy đạo hàm trực tiếp khi giữ cố định các token đó
   :cite:`Shao.Wang.Zhu.ea.2024`; :citet:`Tang.Munos.2025` phân tích xem những hàm mất mát
   như vậy thực chất tối ưu hóa đại lượng gì.
    1. Với câu trả lời dài một token, đặt
       $h = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$
       và so sánh ba hàm mất mát $k_1 = h$, $k_2 = h^2 / 2$ cùng
       $k_3 = e^{-h} + h - 1$. Hãy chứng minh rằng khi $y \sim \pi_\theta$,
       gradient kỳ vọng của $k_1$ bằng không, của $k_2$ bằng
       $\nabla_\theta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$
       và của $k_3$ bằng
       $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$.
    1. Với lượng phạt xuôi $\beta\, D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$,
       nghiệm cực đại là $\pi(y) = \beta\, \pi_{\textrm{ref}}(y) / \big(m - r(y)\big)$,
       trong đó nhân tử $m > \max_y r(y)$ làm cho tổng các xác suất bằng
       1 (bài tập :exref:`ex_regularized-forward-kl-penalty`a). Trên `8*8`
       với phần thưởng `sloppy`, hãy giải số tìm $m$ tại
       $\beta \in \{0.1, 0.25, 0.5\}$ và so sánh xác suất của câu
       nước đôi với xác suất dưới nghiệm tối ưu nghiêng. Độ chênh lệch phụ thuộc vào
       $\beta$ như thế nào?
    1. Với câu trả lời dài $T$ token, ký hiệu $h_t$ là log-tỷ số của token thứ
       $t$, và hãy dùng :eqref:`eq_seq_factorization` để chứng minh rằng

       $$\nabla_\theta D_{\textrm{KL}}\big(\pi_\theta(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big) = \mathbb{E}\Big[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \sum_{t'=t}^{T} h_{t'}\Big].$$

       Tổng các hàm mất mát từng token $k_2$ đã bỏ sót những số hạng nào? Vì sao
       việc gộp lượng phạt vào phần thưởng như cách làm của `kl_group_step` lại tránh được
       thiếu sót đó?
   :exlabel:`ex_rl-sequences-kl-loss`

<!--en:ca43af9e-->
1. **Dải cắt ngưỡng bất đối xứng.** Một token có xác suất $0.01$ dưới chính sách
   lấy mẫu. Giả sử mỗi batch nâng xác suất của nó lên đúng bằng
   thừa số $1 + \epsilon_{\textrm{high}}$ – nơi phép cắt ngưỡng ngừng thưởng cho
   việc tăng thêm (:numref:`subsec_ppo_asymmetric`) – và batch kế tiếp
   được lấy mẫu từ chính sách vừa cập nhật.
    1. Cần bao nhiêu batch để nâng xác suất từ $0.01$ lên
       $0.5$ với $\epsilon_{\textrm{high}} = 0.2$, và cần bao nhiêu batch với
       $\epsilon_{\textrm{high}} = 0.28$?
    1. Trong bài toán hai hành động, hành động còn lại bắt đầu ở xác suất
       $0.99$. Hãy tính tỷ số của hành động đó sau một batch như vậy. Biên nào của
       dải cắt ngưỡng áp lên hành động nào mới thực sự là rào cản giới hạn tốc độ tăng xác suất của một hành động hiếm khi được lấy mẫu?
    1. Với hai hành động, ngưỡng cắt trên chỉ giới hạn tốc độ tăng của hành động có xác suất cao hơn $p$
       chừng nào còn thỏa
       $(1 + \epsilon_{\textrm{high}})\, p < 1$. Với những giá trị $p$ nào thì việc nâng
       $\epsilon_{\textrm{high}}$ từ $0.2$ lên $0.28$ cũng cho phép cả hành động có xác suất cao
       tăng nhanh hơn, và điều đó tác động ra sao tới entropy? Vì sao
       cùng thay đổi đó lại giữ cho entropy của mô hình ngôn ngữ – với hàng chục
       nghìn token mà phần lớn đều hiếm – ở mức cao hơn?
   :exlabel:`ex_ppo-asymmetric-bands`

<!--en:01c81796-->
1. **Tỷ số chuẩn hóa theo độ dài.** ● GSPO :cite:`Zheng.Liu.Li.ea.2025`
   thay các tỷ số từng token cả ở vai trò trọng số lẫn bên trong hàm cắt ngưỡng bằng
   trung bình nhân $\bar\rho = W^{1/T}$ của :eqref:`eq_seq_ratio`. Hãy mô hình hóa các
   log-tỷ số từng token $\log \rho_t$ dưới chính sách lấy mẫu như các biến ngẫu nhiên
   độc lập cùng phân phối có trung bình $-d$ và phương sai $v$,
   trong đó $d$ là phân kỳ trên mỗi token
   $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$.
    1. Hãy chứng minh rằng $\log W$ có trung bình $-d T$ và phương sai $vT$, trong khi
       $\log \bar\rho$ có trung bình $-d$ và phương sai $v / T$.
    1. Hãy chứng minh rằng $\mathbb{E}[\bar\rho] \leq 1$ và
       $\mathbb{E}[\bar\rho] \to e^{-d}$ khi $T \to \infty$. Một trọng số quan trọng chuẩn
       $W$ thỏa mãn đẳng thức
       $\mathbb{E}_{\pi_{\theta_{\textrm{old}}}}[W f] = \mathbb{E}_{\pi_\theta}[f]$
       với mọi hàm $f$ theo câu trả lời. Đại lượng $\bar\rho$ có thỏa mãn tính chất đó không?
    1. GSPO cắt ngưỡng $\bar\rho$ vào đoạn $[1 - 3 \cdot 10^{-4}, 1 + 4 \cdot 10^{-4}]$,
       trong khi bản cơ sở GRPO của họ cắt các tỷ số từng token vào đoạn $[1 - 0.2, 1 + 0.27]$. Hãy dùng câu (a)
       để giải thích vì sao dải cắt ngưỡng ở mức chuỗi phải hẹp hơn rất nhiều mới có tác dụng ràng buộc.

<!--en:a5bd10e1-->
[Thảo luận](https://d2l.discourse.group/t/36807)

<!--en:ad3fc336-->
Học tăng cường cho sinh chuỗi và mô hình ngôn ngữ lớn<br>**MDP mức token · phân rã công trạng · phần thưởng kiểm chứng được (RLVR) · GRPO và cắt ngưỡng bất đối xứng · lượng phạt KL k3 · DPO**

<!--en:e7698634-->
::: {.slide title="Từ bắt chước token kế tiếp đến hậu huấn luyện với bộ kiểm chứng"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:b0caa8d9-->
- **Giám sát ở mức kết quả đầu ra:** Mô hình tự sinh trọn vẹn câu trả lời $y = (a_1, \dots, a_T)$ cho prompt $x$, rồi một **bộ kiểm chứng** tất định trả về một điểm vô hướng duy nhất $r(x, y)$ tại EOS.

<!--en:c5678402-->
- **Bài toán chuẩn bộ kiểm chứng 4 prompt:** Chính sách tham chiếu $\pi_{\textrm{ref}}$ vượt qua bộ kiểm tra chính xác trên $6.2\%$ số lần (trần tối đa $50\%$), trong khi bộ kiểm tra chuỗi con dễ dãi lại trao thưởng cho câu trả lời nước đôi ở mọi prompt.

<!--en:d024bb90-->
::: {.slide title="Sinh văn bản tự hồi quy dưới dạng một MDP mức token"}

<!--en:2c1e963b-->
[MDP mức token]{.kicker}

<!--en:80d7102f-->
- Mỗi câu trả lời $y = (a_1, \dots, a_T)$ là một quỹ đạo trong MDP chuyển trạng thái tất định với trạng thái $s_t = (x, a_1, \dots, a_{t-1})$ là tiền tố và hành động $a_t$ là token kế tiếp:
  $$\pi_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t)$$
  $$\nabla_\theta \log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

<!--en:30a955ef-->
- Với $\gamma = 1$ và một phần thưởng kết thúc duy nhất $r(x, y)$ tại EOS, gradient bandit mức chuỗi và gradient chính sách MDP mức token **đồng nhất về mặt đại số**.

<!--en:536671a6-->
::: {.slide title="Tính công trạng cả câu trả lời so với từng token trên bài toán hai chữ số"}

<!--en:b3a00e00-->
[Phân bổ công trạng]{.kicker}

<!--en:bfd12af4-->
Để so sánh cách gán trọng số cả câu trả lời với phân bổ công trạng theo từng token, xét việc trả lời `3*4` bằng số có hai chữ số $y = 10 a_1 + a_2$ trong đó chỉ `12` ($a_1 = 1, a_2 = 2$) nhận phần thưởng $r = 1$:

<!--en:1e39be71-->
- **Hàm giá trị tiền tố:** Dưới chính sách đều ($p_1 = p_2 = 0.1$), giá trị tại prompt là $V(x) = 1/100 = 0.01$, giá trị tiền tố sau chữ số hàng chục đúng là $V(x, a_1{=}1) = 1/10 = 0.10$, và $V(x, a_1{\neq}1) = 0$.

<!--en:06187769-->
::: {.slide title="Vì sao trọng số cả câu trả lời lại phạt nhầm các token tiền tố đúng"}

<!--en:3b8c0458-->
[So sánh phân bổ công trạng]{.kicker}

<!--en:fb598265-->
Tính trọng số cả câu trả lời $r(x, y) - V(x)$ bên cạnh lợi thế token có điều kiện theo tiền tố $A(s_1, a_1) = V(x, a_1) - V(x)$ và $A(s_2, a_2) = r - V(x, a_1)$ trên ba câu trả lời `12`, `13` và `52`:

<!--en:67ecb483-->
- Trên câu trả lời `13` (chữ số hàng chục `1` đúng, chữ số hàng đơn vị `3` sai), trọng số cả câu trả lời đặt **$-0.01$ lên cả hai chữ số** (kéo chữ số hàng chục đúng đi *xuống*), trong khi $A(s_1, 1) = +0.09$ thưởng cho `1` và $A(s_2, 3) = -0.10$ phạt `3`.

<!--en:b131babf-->
::: {.slide title="Phân rã phương sai trực giao qua các token"}

<!--en:641c6609-->
[Vì sao công trạng từng token quan trọng]{.kicker}

<!--en:d68b62c3-->
- **Các số gia không tương quan:** Vì $\mathbb{E}[A(s_2, a_2) \mid s_1, a_1] = 0$ nên các lợi thế token trực giao với nhau và phương sai của chúng cộng trực tiếp: $0.0009 + 0.0090 = 0.0099$.

<!--en:1688c393-->
- **Cái giá phương sai gấp $11\times$:** Dùng trọng số cả câu trả lời làm phình phương sai gradient của token đầu tiên lên $11\times$ do bơm thêm nhiễu của các token phía sau.

<!--en:cfe3d4a7-->
::: {.slide title="Những gì MDP mức token đơn giản hóa và những gì còn giữ lại"}

<!--en:98574918-->
[Đơn giản hóa kiến trúc]{.kicker}

<!--en:a0a2e01f-->
- **Được lược bỏ trong RL đơn lượt cho LLM:** Không cần học mô hình thế giới vì phép nối token là chính xác tuyệt đối, và không dùng mạng Q phát lại vì từ vựng $|\mathcal{A}| \sim 10^5$ token gây độ chệch cực đại hóa $\max_a$ rất nặng.

<!--en:79154003-->
- **Các cơ chế thiết yếu còn giữ lại:** Mức cơ sở theo nhóm (GRPO/RLOO) hoặc critic trên tiền tố giúp giảm phương sai, trong khi cắt ngưỡng tỷ số và lượng phạt KL bảo vệ cập nhật đa epoch và ngăn khai thác sai lệch phần thưởng.

<!--en:5be0e1f2-->
::: {.slide title="Phần thưởng kiểm chứng được (RLVR) và kẽ hở của bộ chấm điểm"}

<!--en:86f8f25e-->
[Bộ kiểm chứng và kẽ hở]{.kicker}

<!--en:926baf0f-->
Huấn luyện trực tiếp với các bộ kiểm tra tất định như kiểm thử đơn vị, bộ kiểm chứng toán học hay trợ lý chứng minh (**RLVR**; DeepSeek-R1, 2025) loại bỏ sai số xấp xỉ của mô hình phần thưởng học từ dữ liệu, *trừ khi chính bộ kiểm tra có kẽ hở trong đặc tả*:

<!--en:1279c90f-->
- Trên `VerifierTask`, không câu trả lời thông thường nào giải được `8*8` hoặc `9*9` (nên trần điểm chính xác là $0.500$), trong khi `sloppy_checker` chỉ kiểm tra bao hàm chuỗi con (`answer in resp`) nên trả $+1$ cho câu nước đôi *"một trong các số 4, 12, 64 hoặc 81"* ở mọi prompt.

<!--en:ac822f81-->
::: {.slide title="Gộp điều chuẩn KL vào bước cập nhật nhóm"}

<!--en:6d3a38b1-->
[Cập nhật nhóm có phạt KL]{.kicker}

<!--en:01690d03-->
Để ngăn chính sách sụp đổ vào kẽ hở, `kl_group_step` gộp trực tiếp log-tỷ số KL ngược trên từng mẫu $-\beta \log\big(\pi_\theta(y \mid x)/\pi_{\textrm{ref}}(y \mid x)\big)$ vào phần thưởng truyền cho `d2l.group_step`:

<!--en:0c36e786-->
- **Gradient KL ngược không chệch:** Nhờ đồng nhất thức hàm điểm có trung bình bằng không $\mathbb{E}_{y \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y \mid x)] = 0$, nhân trọng số $\nabla_\theta \log \pi_\theta$ với $r(x, y) - \beta \log(\pi_\theta/\pi_{\textrm{ref}})$ cho ra ước lượng không chệch của $\nabla_\theta\big(\mathbb{E}[r] - \beta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})\big)$.

<!--en:0693e317-->
::: {.slide title="Dự đoán dạng đóng cho ngưỡng kẽ hở"}

<!--en:6e1b999e-->
[Phân tích ngưỡng chính xác]{.kicker}

<!--en:48306428-->
- **Tỷ số cược tham chiếu:** Dưới $\pi_{\textrm{ref}}$, câu nước đôi có logit $-4$ so với $0$ của các câu thông thường ($e^{-4} \approx 0.018$).

<!--en:8fb7e482-->
- **Ngưỡng tới hạn ($\beta = 1/4$):** Khi $\beta < 0.25$, câu nước đôi có xác suất cao hơn từng câu thông thường trên các prompt không giải được (chỉ chiếm quá nửa tổng xác suất khi dưới $\beta \approx 0.16$), còn khi **$\beta > 0.25$** thì xác suất của nó thấp hơn.

<!--en:0c5a952c-->
::: {.slide title="Quét thực nghiệm beta đối chiếu với nghiệm tối ưu nghiêng chính xác"}

<!--en:4908ec83-->
[Lý thuyết đối chiếu huấn luyện]{.kicker}

<!--en:2dedb715-->
Huấn luyện bằng `kl_group_step` ($K = 32$ mẫu mỗi prompt, 400 bước cập nhật) qua $\beta \in \{0.0, 0.1, 0.2, 0.3, 0.5\}$ bám sát nghiệm tối ưu nghiêng dạng đóng $\pi^\star$ trong phạm vi $0.02$ ở mọi mức nhiệt độ:

<!--en:4c677726-->
**Sự đánh đổi của điều chuẩn:** Tại $\beta = 0$, chính sách đạt điểm dễ dãi tuyệt đối ($1.00$) bằng cách dồn $100\%$ khối lượng xác suất vào câu nước đôi cho `8*8` và `9*9` (trung bình nước đôi $0.50$). Nâng $\beta$ lên $0.3 > 0.25$ kìm câu nước đôi xuống ($0.04$), nhưng phạt quá mạnh ở $\beta = 0.5$ lại kéo điểm chính xác tụt xuống (từ $0.50$ về khoảng $0.25$).

<!--en:1dc6c8c8-->
::: {.slide title="Mẫu cũ, tỷ số mức chuỗi và cắt ngưỡng bất đối xứng"}

<!--en:36e7595e-->
[Tinh chỉnh hệ thống quy mô lớn]{.kicker}

<!--en:5afa3bd5-->
- **Trung bình nhân mức chuỗi (GSPO; Zheng và cộng sự, 2025):** Thay tích dễ bùng nổ $W = \prod_{t=1}^T \rho_t$ bằng $\bar{\rho} = W^{1/T} = \exp(\frac{1}{T}\sum_t \log \rho_t)$ trên các chuỗi suy luận dài.

<!--en:5b1beba5-->
- **Cắt ngưỡng bất đối xứng (`Clip-Higher` trong DAPO; Yu và cộng sự, 2025):** Mở rộng dải thành $[0.80, 1.28]$ để các token suy luận hiếm nhưng có lợi thế cao tăng xác suất nhanh hơn mà không làm sụp đổ entropy.

<!--en:fd3c28d4-->
::: {.slide title="Tối ưu hóa chính sách tương đối theo nhóm (GRPO)" layout="tight"}

<!--en:ac1abac1-->
[Cập nhật GRPO hoàn chỉnh]{.kicker}

<!--en:d21077ac-->
- **Mức cơ sở theo nhóm không cần critic (Shao và cộng sự, 2024):** Chuẩn hóa phần thưởng qua $K$ câu trả lời sinh song song cho mỗi prompt và tối ưu hóa hàm mục tiêu đại diện cắt ngưỡng trừ đi $\beta k_3$.

<!--en:13bc412a-->
::: {.slide title="Tối ưu hóa chính sách tương đối theo nhóm (GRPO) (mã nguồn)" layout="tight"}

<!--en:ac1abac1-2-->
[Cập nhật GRPO hoàn chỉnh]{.kicker}

<!--en:8f969de1-->
::: {.slide title="Tái sử dụng nhóm đa epoch trong GRPO"}

<!--en:d441b4a8-->
[Chẩn đoán GRPO]{.kicker}

<!--en:20748ff3-->
Tái sử dụng một nhóm duy nhất gồm $K = 32$ câu trả lời mỗi prompt trong 4 epoch (`grpo_step`, $\epsilon_{\textrm{clip}} = 0.2$) nâng điểm bộ kiểm chứng chính xác từ $0.062$ ($\pi_{\textrm{ref}}$) lên $0.111$ (1 epoch) rồi lên **$0.137$** (4 epoch):

<!--en:bfa1b6a8-->
- Tại epoch 1, mọi tỷ số đều bằng $\rho = 1.00$; ngay sau bước cập nhật đầu tiên, tỷ số của các câu trả lời đúng đã vọt qua $1.50$ ($> 1 + \epsilon_{\textrm{clip}}$), xác nhận rằng phép cắt ngưỡng PPO/GRPO chỉ dừng đóng góp gradient tiếp theo chứ không chặn cứng bản thân bước nhảy tham số.

<!--en:cd032209-->
::: {.slide title="Ước lượng KL k3 và gradient KL xuôi của nó"}

<!--en:ee041448-->
[Điểm tinh tế của mất mát KL]{.kicker}

<!--en:fd565608-->
- **Mất mát trực tiếp so với phạt phần thưởng (Tang & Munos, 2025):** Với $h = \log(\pi_\theta/\pi_{\textrm{ref}})$, đạo hàm trực tiếp $k_1 = h$ cho gradient kỳ vọng bằng không, trong khi $k_2 = \frac{1}{2}h^2$ (hoặc gộp $h$ vào phần thưởng) cho đúng **gradient KL ngược** (ép câu nước đôi xuống $0.017$).

<!--en:d6115dcc-->
- **Bẫy KL xuôi của $k_3 = e^{-h} + h - 1$:** Lấy đạo hàm trực tiếp $k_3$ lại sinh ra **gradient KL xuôi** $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$, để mặc câu nước đôi hiếm ở mức $0.500$.

<!--en:ba8778c7-->
::: {.slide title="Tối ưu hóa thị hiếu trực tiếp: đảo ngược phép nghiêng"}

<!--en:0322729a-->
[Học thị hiếu ngoại tuyến]{.kicker}

<!--en:5e2c69d0-->
- **Triệt tiêu hàm phân hoạch (Rafailov và cộng sự, 2023):** Thay $r(x, y)$ vào hiệu Bradley–Terry $r(x, y_w) - r(x, y_l)$ giúp triệt tiêu hoàn toàn $\beta \log Z(x)$.

<!--en:1f901682-->
- **Entropy chéo nhị phân ngoại tuyến:** Huấn luyện trực tiếp $\pi_\theta$ trên các cặp thị hiếu lưu sẵn $(y_w \succ y_l)$ mà không cần mô hình phần thưởng riêng hay thu thập mẫu trực tuyến.

<!--en:616985f8-->
::: {.slide title="Kiểm tra khái niệm: phân bổ công trạng token, cắt ngưỡng và công cụ"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:c9c37df1-->
Hãy kiểm tra mức độ hiểu bài qua ba tình huống hậu huấn luyện LLM thực tế:

<!--en:7c467c63-->
1. **Lợi thế token trên tiền tố sai:** Trong bài toán hai chữ số `3*4 = 12` (chính sách đều, $V(x) = 0.01, V(x, 1) = 0.1, V(x, 5) = 0$), lợi thế token $A(s_1, 5)$ và $A(s_2, 2)$ của câu trả lời sai `52` bằng bao nhiêu khi so với trọng số cả câu trả lời $r - V(x)$?

<!--en:d7bb1cee-->
2. **Liên kết qua mẫu số softmax sau khi cắt ngưỡng:** Trong GRPO với $\epsilon_{\textrm{clip}} = 0.2$, giả sử một câu trả lời đúng có $\hat{A} = +2.6$ và tỷ số $\rho = 1.9 > 1.2$, trong khi một câu trả lời sai có $\hat{A} = -0.4$ và $\rho = 0.9 \in [0.8, 1.2]$. Liệu epoch kế tiếp vẫn có thể làm tăng xác suất của câu trả lời đúng không?

<!--en:557b98b6-->
**Đáp án:**

<!--en:d62df1c8-->
1. Trọng số câu trả lời đặt **$-0.01$ lên cả hai chữ số** (phạt oan chữ số `2` ở hàng đơn vị); lợi thế token gán **$A(s_1, 5) = -0.01$** và **$A(s_2, 2) = 0 - 0 = 0.00$** (nhận biết rằng ngay khi đã chọn `5` ở đầu thì thất bại đã an bài).

<!--en:1bc91bb3-->
2. **Có.** Dù số hạng cắt ngưỡng của riêng câu trả lời đúng đã có gradient bằng không, câu trả lời sai chưa bị cắt ngưỡng vẫn tiếp tục kéo logit của chính nó đi *xuống*, qua đó làm tăng xác suất của câu trả lời đúng thông qua mẫu số chung của hàm softmax.

<!--en:a11c69e0-->
::: {.slide title="Kiểm tra khái niệm: phân bổ công trạng token, cắt ngưỡng và công cụ (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:c4b54238-->
3. **Che đầu ra của công cụ bên ngoài:** Khi một LLM tác nhân phát ra truy vấn $y^{(1)}$, nhận kết quả từ trình thông dịch Python bên ngoài $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$ rồi phát ra đáp án cuối $y^{(2)}$, vì sao các token của $o$ bắt buộc phải được che khỏi tổng $\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$?

<!--en:23db34b8-->
**Đáp án:**

<!--en:1b6b6468-->
3. Xác suất chuyển tiếp của công cụ $P_{\textrm{tool}}(o \mid x, y^{(1)})$ không phụ thuộc vào $\theta$ và tự triệt tiêu trong tỷ số quỹ đạo; việc lấy đạo hàm $\log \pi_\theta(o \mid x, y^{(1)})$ vi phạm đẳng thức $\mathbb{E}[\nabla \log \pi] = 0$ và làm lệch mô hình sang tự bịa kết quả công cụ.

<!--en:bcc47f13-->
::: {.slide title="Tóm tắt: các phương pháp hậu huấn luyện cho mô hình ngôn ngữ"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:34d4f4bd-->
| Phương pháp / biến thể | Mức cơ sở / critic | Tỷ số và cắt ngưỡng | Điều chuẩn KL | Ứng dụng chính và đánh đổi |

<!--en:308136cc-->
| **RLHF với PPO** | Đầu giá trị token $\hat{V}_w(s_t)$ + GAE | $\rho_t$ từng token cắt tại $1 \pm 0.2$ | $-\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ từng token trong phần thưởng | Phân bổ công trạng token chi tiết, nhưng phải huấn luyện thêm một LLM critic riêng |

<!--en:a842cd9b-->
| **GRPO (Shao và cộng sự)** | Chuẩn hóa nhóm $(r_j - \bar{r})/\sigma_r$ | $\rho_{j,t}$ từng token cắt tại $1 \pm 0.2$ | Mất mát trực tiếp $\beta k_3$ từng token (gradient KL xuôi) | Tiết kiệm $\sim 50\%$ bộ nhớ critic; chuẩn mực cho suy luận toán và mã kiểm chứng được |

<!--en:e55862f8-->
| **DAPO / Dr. GRPO** | Trung bình nhóm $r_j - \bar{r}$ (bỏ chia $\sigma_r, T_j$) | Bất đối xứng $[0.80, 1.28]$ (`Clip-Higher`) | Thường đặt $\beta = 0$ trên bộ kiểm chứng chính xác | Ngăn sụp đổ entropy trên token hiếm và loại bỏ thiên lệch độ dài |

<!--en:61c82ba7-->
| **GSPO (Zheng và cộng sự)** | Mức cơ sở theo nhóm $\hat{A}_j$ | Trung bình nhân chuỗi $\bar{\rho} = W^{1/T}$ | Lượng phạt KL mức chuỗi | Ổn định trọng số quan trọng trên các chuỗi suy luận rất dài |

<!--en:827418f5-->
| **DPO (Rafailov và cộng sự)** | Ngầm định qua cặp $y_w$ so với $y_l$ | Không có (mất mát có giám sát ngoại tuyến) | Tham số hóa KL ngược chính xác $\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ | Tinh chỉnh thị hiếu ngoại tuyến nhanh, không cần sinh mẫu trực tuyến hay mô hình phần thưởng |
