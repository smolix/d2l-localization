<!--en:7902ddfd-->
# Đọc thêm

<!--en:c45e1dc7-->
Mỗi mục trong chương này đã trình bày một phương pháp và đo đạc nó trên một bài toán nhỏ. Khi mở một bài báo gần đây, người đọc sẽ bắt gặp nhiều biến thể của những phương pháp ấy, và phần lớn chúng chỉ thay đổi một điểm: một chi tiết trong quy tắc cập nhật, nguồn dữ liệu mà phép cập nhật được phép dùng, hoặc đại lượng bị ràng buộc. Trang này điểm qua những biến thể dễ gặp nhất theo đúng trình tự các mục của chương – nêu rõ bài toán mà mỗi biến thể giải quyết cùng điểm thay đổi của nó – rồi khép lại bằng danh mục tài liệu tham khảo và một dự án xây dựng trọn vẹn vòng lặp hậu huấn luyện của :numref:`sec_rl_sequences`.

<!--en:e16fc97d-->
## Tối ưu hóa chính sách trong thực tế

<!--en:3a647a0d-->
Thuật toán PPO ở :numref:`sec_ppo` chạm trần CartPole dễ dàng, nhưng một bản lập trình tái tạo được kết quả công bố trên các bài toán khó hơn lại khác nó ở hàng loạt lựa chọn nhỏ hiếm khi được nêu trong bài báo. :citet:`Huang.Dossa.Raffin.ea.2022` đã truy vết 37 chi tiết như vậy tới tận từng dòng mã tham chiếu. Những chi tiết làm thay đổi phép cập nhật rõ rệt nhất gồm:

<!--en:e3d9467b-->
| chi tiết | điểm thay đổi |

<!--en:d331c4dc-->
| chuẩn hóa quan sát và phần thưởng | thống kê trượt giữ cho đầu vào mạng và mục tiêu của critic luôn quanh thang đo đơn vị |

<!--en:b34efdf3-->
| chuẩn hóa lợi thế theo từng minibatch | phép chuẩn hóa theo batch ở :numref:`sec_baselines`, áp dụng riêng trên từng minibatch |

<!--en:2cfda119-->
| giảm dần tốc độ học về không | bước cập nhật nhỏ dần khi quá trình huấn luyện đi về cuối |

<!--en:203d32d7-->
| khởi tạo trực giao, đầu ra chính sách nhỏ | chính sách ban đầu gần như phân bố đều, giữ các tỷ số xác suất đầu tiên sát mức 1 |

<!--en:d2749ec0-->
| gọt chuẩn gradient toàn cục | chặn thêm độ lớn của mọi bước đi trong không gian tham số |

<!--en:d6bc0311-->
| gộp chung một hàm mất mát cho actor và critic | các số hạng chính sách, giá trị và entropy dùng chung mỗi lượt lan truyền minibatch, trong khi :numref:`sec_ppo` khớp critic trước |

<!--en:2b7af87a-->
| cắt ngưỡng hàm mất mát giá trị | đặt dải cắt ngưỡng lên mức thay đổi của critic, có trong một số bản lập trình nhưng không có ở số khác |

<!--en:eadfa0d7-->
| dừng sớm theo KL xấp xỉ | kết thúc sớm các epoch trên một batch ngay khi độ phân kỳ KL đo được vượt ngưỡng |

<!--en:daea6e43-->
Hai công trình nghiên cứu đã đo lường xem chi tiết nào thực sự quan trọng. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` phát hiện rằng nếu bỏ các chi tiết ấy thì tỷ số xác suất của PPO vượt ra ngoài dải cắt ngưỡng rất tự do, và khi cấp cho TRPO cùng những chi tiết đó thì TRPO đạt hiệu năng ngang ngửa PPO – nghĩa là phần lớn ưu thế của PPO đến từ phần mã nguồn bao quanh hàm mục tiêu. :citet:`Andrychowicz.Raichuk.Stanczyk.ea.2021` huấn luyện hàng trăm nghìn tác nhân trên lưới tổ hợp các lựa chọn này rồi đúc kết thành khuyến nghị thực hành: chuẩn hóa quan sát có ích trên hầu hết tác vụ, còn cắt ngưỡng hàm mất mát giá trị không mang lại lợi ích ở cả hai nghiên cứu. Đọc một bản lập trình đơn tệp được bảo trì tốt song song với :numref:`sec_ppo` sẽ biến bảng trên thành mã nguồn cụ thể.

<!--en:973bddb1-->
Bài báo PPO gốc còn đề xuất cách thứ hai để chặn cỡ bước :cite:`Schulman.Wolski.Dhariwal.ea.2017`: phạt độ phân kỳ KL so với chính sách cũ, với hệ số phạt tăng gấp đôi sau mỗi batch vượt quá mức KL mục tiêu và giảm một nửa nếu chưa tới. Cách này kém hiệu quả hơn phép cắt ngưỡng tỷ số trong thí nghiệm của họ, nhưng lại có họ hàng rất gần với số hạng phạt neo về phân phối tham chiếu cố định ở :numref:`sec_regularized`.

<!--en:f4fdeda7-->
Trong huấn luyện phân tán, nhiều tiến trình actor thu thập dữ liệu bằng các bản sao chính sách trễ hơn bộ học trung tâm vài lần cập nhật. Mục tiêu V-trace của IMPALA :cite:`Espeholt.Soyer.Munos.ea.2018` hiệu chỉnh mục tiêu $n$ bước của :numref:`sec_actorcritic` bằng các tỷ số trọng số quan trọng bị cắt cụt ở mức một. Phép cắt cụt giữ cho phương sai bị chặn, đổi lại mục tiêu ước lượng giá trị của một chính sách trung gian nằm giữa chính sách của actor và chính sách của bộ học.

<!--en:a0168576-->
Khi bản thân trình mô phỏng chạy trực tiếp trên GPU, hàng nghìn môi trường cùng bước song song nên chi phí thực sự nằm ở thời gian chạy thực tế chứ không còn là số lượng mẫu :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`. Khi đó, PPO với kích thước batch rất lớn kết hợp ngẫu nhiên hóa miền trở thành công thức tiêu chuẩn cho robot có chân và điều khiển khéo léo :cite:`Rudin.Hoeller.Reist.ea.2022`, trong khi các phương pháp ngoài chính sách và dựa trên mô hình dưới đây được ưu tiên khi từng bước tương tác phải thực hiện trên phần cứng thật.

<!--en:af00877e-->
## Học giá trị sau DQN

<!--en:eeb56867-->
Mô hình DQN ở :numref:`sec_dqn` cần hàng chục nghìn bước trên CartPole, đồng thời phép lấy cực đại trên các ước lượng có nhiễu gây ước lượng quá cao. Các thuật toán kế nhiệm lần lượt sửa từng phần một. Mục tiêu nhiều bước đưa lợi tức $n$ bước của :numref:`sec_actorcritic` vào bên trong mục tiêu Q-learning, giúp phần thưởng lan truyền về các trạng thái trước đó qua ít lần cập nhật hơn. Phát lại có ưu tiên :cite:`Schaul.Quan.Antonoglou.ea.2016` lấy mẫu các bước chuyển tiếp tỷ lệ với sai số TD của chúng rồi đánh trọng số lại để khử độ chệch phát sinh. Kiến trúc mạng song đấu (dueling network) :cite:`Wang.Schaul.Hessel.ea.2016` tách đầu ra thành một giá trị trạng thái chung và lợi thế riêng của từng hành động, giúp nhánh giá trị chung học được từ bước chuyển tiếp của mọi hành động.

<!--en:a747ee68-->
Các phương pháp phân phối học toàn bộ phân phối xác suất của lợi tức thay vì chỉ học kỳ vọng, thông qua phương trình Bellman cho phân phối :cite:`Bellemare.Dabney.Munos.2017`. :citet:`Lyle.Castro.Bellemare.2019` chỉ ra rằng trong bối cảnh dạng bảng và tuyến tính, kỳ vọng mà chúng học được trùng khít với phép cập nhật thông thường, nên lợi thế thực sự đến từ cách mục tiêu giàu thông tin hơn dẫn dắt quá trình huấn luyện mạng sâu. Rainbow :cite:`Hessel.Modayil.vanHasselt.ea.2018` kết hợp sáu cải tiến trong số này, bao gồm cả bộ ước lượng kép của :numref:`sec_dqn`. Nghiên cứu cắt bỏ của Rainbow trên Atari xếp phát lại có ưu tiên và mục tiêu nhiều bước là hai thành phần quan trọng nhất, còn bộ ước lượng kép và đầu ra song đấu xếp cuối. Một phát hiện về sau củng cố cùng nhận định với Lyle và cộng sự: huấn luyện critic bằng hàm mất mát entropy chéo – dàn trải mục tiêu vô hướng sang các ngăn lân cận của lợi tức rời rạc hóa – mở rộng quy mô lên mạng lớn hiệu quả hơn hẳn hàm mất mát bình phương :cite:`Farebrother.Orbay.Vuong.ea.2024`. Dreamer và TD-MPC2 ở phần dưới đều huấn luyện hàm giá trị bằng hàm mất mát kiểu này.

<!--en:8ed574de-->
:citet:`vanHasselt.Doron.Strub.ea.2018` đã đo tần suất bộ ba tử thần của :numref:`sec_dqn` thực sự gây rắc rối trên các mạng Q sâu dưới nhiều cấu hình khác nhau. Hiện tượng phân kỳ vô hạn khá hiếm gặp, nhưng việc ước lượng vọt lên cao hơn mọi mức lợi tức khả dĩ trong một khoảng thời gian lại xảy ra thường xuyên; mục tiêu nhiều bước và mạng mục tiêu giúp giảm hẳn tần suất đó. Hai thiết kế gần đây thậm chí bỏ hoàn toàn cả hai cơ chế sửa lỗi của :numref:`sec_dqn`: PQN :cite:`Gallici.Fellows.Ellis.ea.2025` huấn luyện trên các batch thu từ nhiều môi trường song song kết hợp chuẩn hóa theo tầng bên trong mạng mà không dùng bộ đệm phát lại hay mạng mục tiêu; còn các phương pháp học theo luồng :cite:`Elsayed.Vasan.Mahmood.2024` học từ mỗi bước chuyển tiếp đúng một lần ngay khi nó tới, sau khi chuẩn hóa quan sát cùng phần thưởng và chặn độ lớn của từng bước cập nhật. Như vậy, bộ đệm phát lại và bản sao đóng băng chỉ là một giải pháp cho dữ liệu tương quan và mục tiêu di động, chứ không phải con đường duy nhất.

<!--en:6ccc93a2-->
## Điều khiển liên tục từ năm 2018

<!--en:6a0c1161-->
TD3 :cite:`Fujimoto.vanHoof.Meger.2018` đưa ba thay đổi vào DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016` (vốn dùng actor tất định leo trực tiếp lên các vùng sai số của critic): cặp critic song sinh mà :numref:`sec_sac` kế thừa, cập nhật actor thưa hơn cập nhật critic, và cộng thêm nhiễu vào hành động mục tiêu để actor không thể trục lợi các đỉnh nhọn hẹp của critic.

<!--en:5e87cef5-->
Phần lớn tiến bộ kể từ đó đến từ việc tăng số bước gradient trên mỗi bước môi trường – tức tỷ số cập nhật ở :numref:`sec_sac` – mà không để ước lượng của critic bùng nổ. REDQ :cite:`Chen.Wang.Zhou.ea.2021` duy trì một tổ hợp lớn gồm nhiều critic và lấy giá trị nhỏ nhất trên một cặp chọn ngẫu nhiên, nhờ đó chịu được rất nhiều bước cập nhật trên mỗi bước tương tác. DroQ :cite:`Hiraoka.Imagawa.Hashimoto.ea.2022` thay tổ hợp lớn đó bằng dropout và chuẩn hóa theo tầng chỉ trong hai critic. CrossQ :cite:`Bhatt.Palenicek.Belousov.ea.2024` là trường hợp ngoại lệ: nó sánh ngang hiệu năng của REDQ chỉ với một lần cập nhật mỗi bước và bỏ luôn mạng mục tiêu; critic của nó dùng chuẩn hóa theo batch và truyền cả cặp trạng thái–hành động hiện tại lẫn kế tiếp qua mạng trong cùng một batch để cả hai chia sẻ chung thống kê batch. BRO :cite:`Nauman.Ostaszewski.Jankowski.ea.2024` mở rộng critic thành mạng phần dư rộng có chuẩn hóa theo tầng kèm khám phá lạc quan. Điểm chung xuyên suốt nối các phương pháp này với PQN chính là kỹ thuật chuẩn hóa ngay bên trong mạng critic.

<!--en:dbd6958e-->
Ước lượng quá cao không phải là rào cản duy nhất đối với tỷ số cập nhật cao. :citet:`Nikishin.Schwarzer.DOro.ea.2022` nhận thấy các tác nhân huấn luyện ở tỷ số cập nhật lớn bị quá khớp vào lượng dữ liệu ban đầu rồi học rất kém từ dữ liệu thu thập về sau – gọi là thiên kiến ban đầu (primacy bias) – và việc định kỳ khởi tạo lại trọng số mạng trong khi giữ nguyên bộ đệm phát lại sẽ khôi phục khả năng học. Nhờ cơ chế khởi tạo lại này, ta có thể đẩy tỷ số cập nhật lên cao hơn nhiều trước khi lợi tức ngừng cải thiện :cite:`DOro.Schwarzer.Nikishin.ea.2023`.

<!--en:4671e4cb-->
## Mô hình thế giới, trí tưởng tượng và tìm kiếm

<!--en:ef7763ae-->
Bộ lập kế hoạch ở :numref:`sec_model_based` tiêu tốn hàng nghìn lần gọi mô hình cho mỗi bước thực tế và chỉ tin cậy mô hình ở vùng gần dữ liệu đã thấy; các phương pháp dưới đây khai thác mô hình học được theo những hướng khác. Dyna :cite:`Sutton.1990` dùng mô hình để tưởng tượng thêm các bước chuyển tiếp phụ trợ cho bộ học không mô hình, giống cách mô hình đếm tần suất ở :numref:`sec_qlearning` thúc đẩy các bước cập nhật Q-learning xen giữa những bước tương tác thật. MBPO :cite:`Janner.Fu.Zhang.ea.2019` giữ cho các quỹ đạo tưởng tượng thật ngắn – chỉ rẽ nhánh vài bước từ các trạng thái lấy trong bộ đệm phát lại – rồi trộn chúng vào batch huấn luyện của actor-critic mềm để sai số tích lũy của mô hình luôn nhỏ. REDQ ở chủ đề trước đã đạt hiệu quả mẫu ngang ngửa MBPO mà không cần mô hình động lực học, gợi ý rằng phần lớn lợi ích của MBPO thực chất đến từ việc thực hiện nhiều lần cập nhật hơn trên mỗi bước thực.

<!--en:ae2866c9-->
PETS :cite:`Chua.Calandra.McAllister.ea.2018` khớp một tổ hợp các mạng xác suất rồi lập kế hoạch qua các quỹ đạo lấy mẫu bằng phương pháp entropy chéo. Các thành viên trong tổ hợp đồng thuận ở vùng giàu dữ liệu và bất đồng ở vùng khác, nên mức độ bất đồng chính là dấu hiệu cảnh báo nơi không nên tin vào kế hoạch. Dreamer :cite:`Hafner.Pasukonis.Ba.ea.2025` học mô hình động lực học hồi tiếp trong không gian tiềm ẩn trực tiếp từ ảnh quan sát, rồi huấn luyện cả actor lẫn critic hoàn toàn trên các quỹ đạo tiềm ẩn tưởng tượng với một bộ siêu tham số duy nhất dùng chung cho nhiều miền bài toán.

<!--en:4ca316a1-->
Kết hợp tìm kiếm với hàm giá trị học được giúp khép kín vòng lặp của :numref:`sec_model_based`. AlphaZero :cite:`Silver.Schrittwieser.Simonyan.ea.2017,Silver.Hubert.Schrittwieser.ea.2018` tìm kiếm cây với luật trò chơi làm mô hình động lực và mạng giá trị đặt tại các nút lá, rồi chưng cất lựa chọn của bộ tìm kiếm ngược vào mạng chính sách. MuZero :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020` học một mô hình chỉ dự đoán phần thưởng, giá trị và chính sách chứ không tái tạo quan sát, rồi tìm kiếm trực tiếp trên đó. TD-MPC2 :cite:`Hansen.Su.Wang.2024` lập kế hoạch trên tầm nhìn ngắn trong mô hình tiềm ẩn và khép đuôi mỗi kế hoạch bằng một hàm giá trị học được.

<!--en:e1a51a38-->
Mô hình học được cũng phát huy tác dụng ngay cả khi không được phép thu thập thêm dữ liệu mới, miễn là bộ học ngoại tuyến biết hoài nghi mô hình ở những vùng thưa dữ liệu. MOPO :cite:`Yu.Thomas.Yu.ea.2020` và MOReL :cite:`Kidambi.Rajeswaran.Netrapalli.ea.2020` trừ phạt phần thưởng tưởng tượng tại những nơi tổ hợp mô hình bất đồng ý kiến: đó chính là nguyên lý bi quan của :numref:`sec_offline` áp dụng vào mô hình thế giới.

<!--en:ddb2a44d-->
## Phương pháp ngoại tuyến ở quy mô lớn

<!--en:3e2199a9-->
Số hạng phạt ở :numref:`sec_offline` giảm tỷ lệ nghịch với căn bậc hai số lần xuất hiện của cặp trạng thái–hành động trong nhật ký dữ liệu. Với không gian hành động liên tục, hầu như mọi hành động do chính sách học được đề xuất đều có số lần xuất hiện bằng không, nên các phương pháp học sâu ngoại tuyến thay phép đếm bằng một đại lượng mà mạng nơ-ron ước lượng được. Chúng khác nhau ở đối tượng bị ràng buộc:

<!--en:0812710f-->
| phương pháp | đối tượng bị ràng buộc | cách thực hiện |

<!--en:03f34a7b-->
| BCQ :cite:`Fujimoto.Meger.Precup.2019` | tập hành động mà chính sách được phép chọn | một mô hình sinh học từ hành động trong nhật ký đề xuất các ứng viên để chính sách chọn trong số đó |

<!--en:617d5a47-->
| CQL :cite:`Kumar.Zhou.Tucker.ea.2020` | các ước lượng giá trị | thêm số hạng mất mát kéo $Q$ xuống trên hành động của chính sách và nâng giá trị này lên trên hành động trong nhật ký |

<!--en:6727e182-->
| IQL :cite:`Kostrikov.Nair.Levine.2022` | tập hành động mà phép cập nhật ngược truy vấn | khớp $V$ theo phân vị kỳ vọng mức trên của $Q$ chỉ tính trên các hành động có trong nhật ký, rồi trích xuất chính sách bằng hồi quy có trọng số lợi thế |

<!--en:d4c9ebf6-->
| TD3+BC :cite:`Fujimoto.Gu.2021` | khoảng cách từ chính sách tới dữ liệu | cộng trực tiếp số hạng sao chép hành vi vào hàm mất mát actor của TD3 |

<!--en:4facf895-->
Họ phương pháp còn lại – các mô hình chuỗi có điều kiện theo lợi tức – được thảo luận cùng những giới hạn của chúng trong :numref:`sec_offline`.

<!--en:bb6913cb-->
Hầu hết các phương pháp trên khớp chính sách Gauss hoặc chính sách tất định, trong khi dữ liệu trình diễn của con người thường không có dạng đơn đỉnh như vậy: người vận hành có thể giải cùng một tác vụ theo nhiều cách khác nhau, và khớp một phân phối Gauss lên hai cách giải sẽ lấy trung bình thành một hành động ở giữa mà chẳng ai thực hiện. Chính sách khuếch tán :cite:`Chi.Feng.Du.ea.2023` sao chép dữ liệu trình diễn bằng các mô hình sinh của :numref:`chap_diffusion` vốn biểu diễn được nhiều đỉnh phân phối cùng lúc, nay đã trở thành dạng sao chép hành vi thông dụng trong robot học. Các phương pháp ngoại tuyến sau đó lấy mô hình khuếch tán làm chính sách và ràng buộc nó hướng về nhật ký dữ liệu như trên :cite:`Wang.Hunt.Zhou.2023`, thường nối tiếp bằng giai đoạn tinh chỉnh trực tuyến dưới đây.

<!--en:136660bc-->
Nhiều ứng dụng thực tế vừa có sẵn nhật ký dữ liệu vừa cho phép thu thập thêm một ít dữ liệu tương tác mới. Cal-QL :cite:`Nakamoto.Zhai.Singh.ea.2023` hiệu chuẩn các giá trị bi quan sao cho chúng không bao giờ tụt xuống thấp hơn giá trị của một chính sách tham chiếu (chẳng hạn chính sách ghi nhật ký), khắc phục cú sụt giảm lợi tức thường xảy ra khi bắt đầu chuyển sang tinh chỉnh trực tuyến từ các ước lượng giá trị bị ép quá thấp. RLPD :cite:`Ball.Smith.Kostrikov.ea.2023` bỏ qua hẳn bước tiền huấn luyện ngoại tuyến mà chạy bộ học ngoài chính sách trực tuyến ngay từ đầu, lấy một nửa mỗi batch từ nhật ký dữ liệu kết hợp với các mạng critic có chuẩn hóa đã nêu ở các chủ đề trước.

<!--en:9fa65a88-->
## Biến thể hậu huấn luyện

<!--en:f4229ff7-->
:numref:`sec_rl_sequences` lắp ghép phép cập nhật hậu huấn luyện từ trọng số nhóm của :numref:`sec_baselines`, tỷ số xác suất cắt ngưỡng của PPO và số hạng phạt KL của :numref:`sec_regularized`, đồng thời điểm tên DAPO, Dr. GRPO và GSPO. Khi huấn luyện ở quy mô của các mô hình suy luận lớn :cite:`Shao.Wang.Zhu.ea.2024,DeepSeekAI.2025`, phép cập nhật này vấp phải những vấn đề mà bài toán một token không bộc lộ được, và các biến thể trên ra đời để giải quyết chúng. DAPO :cite:`Yu.Zhang.Zhu.ea.2025` lấy trung bình hàm mất mát trên toàn bộ token của cả batch thay vì lấy trung bình trong từng câu trả lời trước, nhờ đó câu trả lời dài đóng góp tỷ lệ thuận với độ dài của nó, đồng thời định hình phần thưởng cho các câu trả lời bị cắt ở ngưỡng độ dài tối đa. Dr. GRPO :cite:`Liu.Chen.Li.ea.2025` chỉ ra hai độ chệch bắt nguồn từ chính hai phép chia mà nó loại bỏ: chia cho độ dài câu trả lời làm nhỏ mức phạt trên từng token của câu trả lời sai mà dài (khiến mô hình kéo dài câu trả lời sai), còn chia cho độ lệch chuẩn trong nhóm lại dồn trọng số lớn nhất vào những prompt mà cả nhóm trả lời gần như đúng hết hoặc sai hết. GSPO :cite:`Zheng.Liu.Li.ea.2025` được đề xuất nhằm giữ ổn định cho các mô hình hỗn hợp chuyên gia cỡ lớn, nơi tỷ số xác suất tính theo từng token biến động đặc biệt mạnh.

<!--en:11549c34-->
Phần thưởng theo quá trình làm thay đổi nguồn cấp tín hiệu thưởng. :citet:`Lightman.Kosaraju.Burda.ea.2024` huấn luyện mô hình phần thưởng trên nhãn con người chấm từng bước suy luận riêng lẻ, giúp đánh giá lời giải chuẩn xác hơn hẳn mô hình chỉ học từ đáp án cuối cùng. Phần thưởng quá trình học được phân bổ công trạng riêng cho từng bước giống như các giá trị tiền tố ở :numref:`sec_rl_sequences`, nhưng cũng kéo theo nguy cơ bị khai thác sai số của mô hình phần thưởng học được mà :numref:`sec_regularized` đã đo lường.

<!--en:9d0a786d-->
## Vượt ra ngoài phạm vi chương

<!--en:05b55ee2-->
Bốn giả thiết nền tảng của hai chương này có thể bị phá vỡ trong thực tế. Khi nhiều tác nhân cùng học một lúc, môi trường của mỗi tác nhân chứa các tác nhân còn lại nên không còn tính dừng; tự đối kháng kết hợp tìm kiếm đã đạt trình độ siêu việt trong trò poker không giới hạn đối đầu trực tiếp :cite:`Brown.Sandholm.2017`. Khi tác nhân chỉ nhìn thấy quan sát cục bộ thay vì trạng thái đầy đủ, tính chất Markov ở :numref:`sec_mdp` không còn đúng nữa, đòi hỏi chính sách phải có bộ nhớ, mạng hồi tiếp hoặc phân phối niềm tin trên không gian trạng thái :cite:`Kaelbling.Littman.Cassandra.1998`. Khi bản thân tác vụ thay đổi, tác nhân có thể học cách thích nghi nhanh với tác vụ mới chỉ sau vài lượt tương tác (học siêu cấp – meta-learning), hoặc học các chính sách con hoạt động qua nhiều bước đi kèm một chính sách cấp cao chọn giữa chúng (học phân cấp). Khi phần thưởng thưa tới mức hành động ngẫu nhiên hầu như không bao giờ chạm tới, khám phá $\epsilon$-tham lam và thưởng entropy trở nên quá chậm, buộc tác nhân phải chủ động tìm đến những vùng chưa từng thấy. Vì mạng nơ-ron không lưu bảng đếm số lần ghé thăm để chuyển thành phần thưởng khuyến khích như ở :numref:`sec_exploration`, các phương pháp học sâu thay thế bằng đại lượng mà mạng cung cấp được: số đếm giả từ mô hình mật độ :cite:`Bellemare.Srinivasan.Ostrovski.ea.2016`, sai số của một mạng dự đoán trạng thái kế tiếp :cite:`Pathak.Agrawal.Efros.ea.2017` hoặc sai số khớp đầu ra của một mạng ngẫu nhiên cố định :cite:`Burda.Edwards.Storkey.ea.2019` – cộng thêm vào phần thưởng ở những vùng tác nhân còn ít kinh nghiệm. Một hướng khác là cho tác nhân đi theo một thành viên chọn ngẫu nhiên từ tổ hợp nhiều hàm giá trị trong suốt cả lượt tương tác, tận dụng sự bất đồng giữa các thành viên ở vùng thưa dữ liệu :cite:`Osband.Blundell.Pritzel.ea.2016`. Tài liệu tổng quan của Murphy :cite:`Murphy.2025` khảo sát đầy đủ cả bốn hướng mở rộng này.

<!--en:2619697c-->
## Giáo trình tham khảo, bộ chuẩn đo và kho mã nguồn

<!--en:a398a79c-->
Bên cạnh các tài nguyên nền tảng của :numref:`chap_reinforcement_learning` (bao gồm các bản lập trình đơn tệp của CleanRL :cite:`Huang.Dossa.Ye.ea.2022` và danh mục chi tiết lập trình PPO :cite:`Huang.Dossa.Raffin.ea.2022`), những tài liệu sau đây đồng hành trực tiếp với từng mục cụ thể của chương này:

<!--en:4ec45e61-->
- Các chương 11 đến 13 của Sutton và Barto :cite:`Sutton.Barto.2018` trình bày lợi tức $\lambda$ và vết đủ điều kiện của :numref:`sec_actorcritic`, các phương pháp actor-critic xây dựng trên đó, cũng như bộ ba tử thần của :numref:`sec_dqn` cùng những kết quả chứng minh được khi bỏ đi một trong ba thành phần; chương 8 phát triển kiến trúc Dyna và lập kế hoạch với mô hình học được (:numref:`sec_model_based`).

<!--en:5ced3d7c-->
- Nghiên cứu đối chứng có kiểm soát của :citet:`Engstrom.Ilyas.Santurkar.ea.2020` đi kèm với :numref:`sec_ppo`: khi đồng nhất các lựa chọn ở tầng mã nguồn, PPO và TRPO đạt hiệu năng gần như tương đương, cho thấy phần lớn lợi thế thực nghiệm của PPO đến từ những chi tiết không được nhắc tới trong hàm mục tiêu.

<!--en:13768bd2-->
- Kho [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) :cite:`Raffin.Hill.Gleave.ea.2021` cung cấp sẵn bộ siêu tham số đã tinh chỉnh theo từng môi trường cho PPO (:numref:`sec_ppo`), DQN (:numref:`sec_dqn`) và SAC (:numref:`sec_sac`).

<!--en:79721658-->
- Thư viện [rliable](https://github.com/google-research/rliable) :cite:`Agarwal.Schwarzer.Castro.ea.2021` cung cấp khoảng tin cậy tái lấy mẫu bootstrap phân tầng và hồ sơ hiệu năng giúp so sánh đáng tin cậy các lượt chạy RL sâu khi chỉ có ít hạt giống ngẫu nhiên.

<!--en:47df5cc5-->
- Bài khảo sát của :citet:`Levine.Kumar.Tucker.ea.2020` nối tiếp :numref:`sec_offline` từ bước chẩn đoán dạng bảng sang các phương pháp học sâu ngoại tuyến hiện đại.

<!--en:8307001c-->
- Cuốn [The RLHF Book](https://rlhfbook.com/) :cite:`Lambert.2026` phát triển các phương pháp hậu huấn luyện ở quy mô mô hình ngôn ngữ hoàn chỉnh dựa trên phép cập nhật mà :numref:`sec_regularized` và :numref:`sec_rl_sequences` đã lắp ghép.

<!--en:2c81a0f1-->
## Dự án thực hành

<!--en:99499977-->
:numref:`sec_rl_sequences` đã lắp ghép công thức cập nhật hậu huấn luyện và áp dụng thử trên một nhóm mẫu đơn lẻ. Dự án này xây dựng trọn vẹn vòng lặp huấn luyện bao quanh phép cập nhật đó và kiểm chứng kết quả với nghiệm chính xác mà chương này tính được.

<!--en:01c88719-->
1. **Bài toán.** Sử dụng bốn prompt của tác vụ bộ kiểm chứng, trả lời bằng hai token chữ số như trong :numref:`sec_rl_sequences`, sao cho `04`, `12`, `64` và `81` là các câu trả lời đúng. Chính sách là một bảng độ ưu tiên cho chữ số hàng chục theo từng prompt và cho chữ số hàng đơn vị theo từng cặp prompt cùng chữ số hàng chục; chính sách tham chiếu là phân phối đều.

<!--en:254869dd-->
2. **Phép cập nhật.** Mở rộng `grpo_step` sang câu trả lời dài hai token. Với mỗi prompt, lấy mẫu một nhóm gồm 16 câu trả lời, lưu log-xác suất của từng token và chuẩn hóa phần thưởng trong nội bộ nhóm. Sau đó chạy $E$ epoch tăng gradient với cỡ bước bằng 1 trên hàm đại diện cắt ngưỡng theo từng token với $\epsilon_{\textrm{clip}} = 0.2$ (lấy trung bình trên toàn bộ token của nhóm) trừ đi $\beta$ nhân số hạng $k_3$ của :numref:`sec_rl_sequences`; ghi lại tỷ lệ cắt ngưỡng ở từng epoch.

<!--en:f1987787-->
3. **Kiểm tra đúng đắn.** Ở epoch đầu tiên, mọi tỷ số xác suất đều bằng 1 và tỷ lệ cắt ngưỡng bằng không, nên với $E = 1$ phép cập nhật trùng khít với bước REINFORCE dùng trọng số chuẩn hóa theo nhóm.

<!--en:78a18370-->
4. **Chỉ tiêu tái sử dụng dữ liệu.** Với $\beta = 0$ và giữ nguyên cỡ bước, chạy bốn epoch mỗi nhóm phải đạt tỷ lệ thành công 0.9 chỉ với khoảng một nửa tổng số câu trả lời lấy mẫu so với khi chạy một epoch trên mọi hạt giống bạn thử, đồng thời tỷ lệ cắt ngưỡng tăng dần từ epoch thứ nhất đến epoch thứ tư.

<!--en:dd0af492-->
5. **Chỉ tiêu cho số hạng phạt.** Trên tác vụ bộ kiểm chứng một token dùng bộ kiểm tra dễ dãi của :numref:`sec_rl_sequences`, hãy sử dụng trọng số bỏ một mẫu của :numref:`sec_baselines` với $\beta = 1/2$ và huấn luyện cho tới khi chính sách ổn định. Dưới hàm mất mát $k_3$, câu trả lời nước đôi phải giữ lại khoảng một nửa xác suất trên `8*8` – nghiệm cực đại hóa hàm mục tiêu khi chiều KL bị đảo ngược (xem bài tập :exref:`ex_rl-sequences-kl-loss`); trái lại, khi gộp thẳng lượng phạt vào phần thưởng thì xác suất đó phải nằm dưới hai phần trăm, đúng bằng nghiệm tối ưu nghiêng mũ. Hãy giải thích vì sao cần dùng trọng số bỏ một mẫu mới thu được đúng hai con số trên, và việc chuẩn hóa theo nhóm sẽ làm thay đổi điều gì.

<!--en:829dcf23-->
[Thảo luận](https://d2l.discourse.group/t/36873)
