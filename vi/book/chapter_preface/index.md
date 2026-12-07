<!--en:3c0e38c7-->
# Lời nói đầu

<!--en:468f88d3-->
## Lời nói đầu cho ấn bản thứ hai

<!--en:4cd42ef5-->
Nhìn lại chặng đường đã qua, ấn bản đầu tiên mang cảm giác như được viết ra ở một thế giới khác. Văn bản, hình vẽ và mã nguồn đều được chăm chút thủ công, các quy chuẩn biên tập được những đồng tác giả thực thi nghiêm ngặt, còn việc bổ sung một framework mới đòi hỏi đôi tay tài hoa của các chuyên gia – khi ấy là Anirudh Dagar (PyTorch và JAX) cùng Yuan Tang (TensorFlow). Khi cuốn sách vượt mốc 1000 trang và thu hút hàng trăm issue, pull request trên GitHub cùng bình luận trên Discourse, việc duy trì cập nhật toàn bộ dự án trở thành một công việc toàn thời gian. Hệ quả là khi tất cả các tác giả chuyển sang những chặng đường công tác mới, cuốn sách đã nằm yên suốt nửa thập kỷ. Rất nhiều tiền đề cốt lõi của sách – mã nguồn dễ tiếp cận, dạy học thông qua ví dụ thực tế và định dạng dựa trên notebook – đã vượt qua thử thách của thời gian và vẫn tươi mới nguyên vẹn như năm 2020. Khoảng một nửa nội dung sách vẫn giữ nguyên giá trị, trong khi những phần khác đã được thay thế bởi các bài toán, kỹ thuật và ứng dụng hấp dẫn hơn nhiều. Riêng phần mã nguồn – ngoại trừ cấu trúc thư viện D2L – thì không còn nhiều đoạn giữ được sự phù hợp, bởi cả phần cứng lẫn hệ sinh thái công cụ phần mềm đi kèm đều đã tiến những bước dài vượt bậc.

<!--en:5da87d86-->
Có hai sự kiện xảy ra vào năm 2026 thôi thúc tôi quay lại với dự án này và thử xem liệu có thể "tân trang" lại D2L hay không. Thứ nhất, tôi nhận được lời đề nghị từ một nhà xuất bản Hy Lạp xin phép dịch và in cuốn sách sang tiếng Hy Lạp. Điều đó cho tôi biết rằng, ngay cả sau năm năm kể từ lần nâng cấp gần nhất, cuốn sách vẫn còn nguyên giá trị tới mức có người sẵn sàng in mới hoàn toàn một ấn bản giấy. Thứ hai, như tất cả chúng ta đều chứng kiến trước đà tiến bộ thần tốc của AI tác nhân, các công cụ từ Anthropic, OpenAI và Google đã giúp những đợt cập nhật và sửa chữa diện rộng – vốn trước kia vượt quá khả năng chi trả về công sức – trở nên khả thi hơn gấp bội. Chúng giúp tôi nâng cấp toàn bộ mã nguồn bắt kịp các framework hiện đại, tích hợp những issue và pull request còn tồn đọng trên GitHub, rà soát các báo lỗi và góp ý trong những luồng thảo luận Discourse, đồng thời kiểm tra và chỉnh sửa tính nhất quán giữa mã nguồn, ngôn từ, thí nghiệm và công thức toán học. Hạ tầng xuất bản cũng được hiện đại hóa đồng bộ: cuốn sách nay sử dụng [Quarto](https://quarto.org) và [uv](https://docs.astral.sh/uv/), còn diễn đàn thảo luận được đặt trực tiếp trên máy chủ của [Discourse](https://d2l.discourse.group). Nhờ sự hỗ trợ của các tác nhân, tôi còn đảm bảo được rằng mọi framework đều đạt hiệu năng tương đương trên cùng một bài toán – chấm dứt cảnh tụt hậu hiệu năng do dùng sai biên dịch JIT, khác biệt trong khởi tạo trọng số, lịch tối ưu hóa hay việc cậy nhờ những hạt giống ngẫu nhiên "ma thuật". Đó là sự chỉn chu xa xỉ mà trước đây chúng tôi không thể nào gánh nổi, nhưng tôi tin rằng điều này nâng tầm chất lượng giảng dạy lên rõ rệt vì nó trình diễn những chuẩn mực thực hành tốt nhất cho từng framework xuyên suốt cuốn sách.

<!--en:5e8f780f-->
Song hành cùng các nâng cấp hạ tầng đó, bản thân nội dung cuốn sách cũng phát triển mạnh mẽ. Với quy mô hơn 3000 trang khi xuất ra PDF, cuốn sách đã vượt quá khuôn khổ một tập đơn lẻ và nay được tổ chức thành các phần mô-đun độc lập. Phần [Cơ bản](../chapter_basics/index.qmd) xây dựng nền tảng cốt lõi của học sâu và được thiết kế như một giáo trình trọn vẹn đồng hành cùng một môn học nhập môn. Phần [Chủ đề nâng cao](../chapter_advanced/index.qmd) đưa bạn đọc tiến sát biên giới nghiên cứu hiện thời trên nhiều mảng lớn, bao gồm [tối ưu hóa](../chapter_optimization/index.qmd), [mô hình không gian trạng thái](../chapter_recurrent-modern/index.qmd), [transformer](../chapter_transformers/index.qmd), [học tăng cường](../chapter_reinforcement-learning/index.qmd), [GAN](../chapter_generative-adversarial-networks/index.qmd) và [mô hình khuếch tán](../chapter_diffusion-models/index.qmd), mà không đào quá sâu vào riêng một ngách nào – điều vốn bất khả thi trước sự bùng nổ thông tin ở từng lĩnh vực. Phần [Toán cho học sâu](../chapter_mathematics-for-deep-learning/index.qmd) được mở rộng đáng kể để bao quát sâu hơn về [khuếch tán và dòng](../chapter_mdl-dynamics/index.qmd), [lý thuyết thông tin](../chapter_mdl-information-theory/index.qmd) và [tối ưu hóa](../chapter_mdl-optimization/index.qmd). Phần này hoàn toàn có thể dùng làm giáo trình cho một khóa toán nhập môn của ngành, giúp bù đắp phần kiến thức nền thường bị mặc nhiên xem là đã biết khi đọc bài báo khoa học (hoặc khi đọc một số chương trong chính cuốn sách này). Tôi chân thành cảm ơn Rasool Fakoor đã đóng góp các chương về học tăng cường và mô hình khuếch tán.

<!--en:2921bcf7-->
Vẫn còn rất nhiều việc ở phía trước. Phần [Mô hình ngôn ngữ](../chapter_language-models/index.qmd) hiện vẫn đang được biên soạn, và cuốn sách cũng chưa bao quát thị giác máy tính hiện đại (phần Mô hình ảnh hiện được giữ lại từ ấn bản đầu tiên), đồ họa máy tính, âm thanh, tiếng nói, học bán giám sát, cũng như chưa có phần trình bày chuyên sâu về các hệ thống tác nhân. Với thêm một chút thời gian, dồi dào token và sự biên tập kỹ lưỡng, vế sau (các tác nhân AI) sẽ đắc lực giúp tôi hoàn thiện vế trước (cuốn sách). Quy trình này cũng sẽ giúp cuốn sách luôn được cập nhật kịp thời mỗi khi có phát hiện khoa học mới hay kỹ thuật mới ra đời.

<!--en:12544c61-->
*Alex Smola, tháng Mười Một năm 2026*

<!--en:f8105d57-->
## Lời nói đầu cho ấn bản thứ nhất

<!--en:d55e23c5-->
Chỉ mới vài năm trước, chưa hề có những đội ngũ đông đảo các nhà khoa học học sâu phát triển sản phẩm và dịch vụ thông minh tại các tập đoàn lớn lẫn công ty khởi nghiệp. Khi chúng tôi mới bước chân vào lĩnh vực này, học máy chưa từng chiếm lĩnh trang nhất của các tờ nhật báo. Cha mẹ chúng tôi hoàn toàn không hình dung nổi học máy là gì, càng không hiểu vì sao chúng tôi lại chọn con đường ấy thay vì theo đuổi nghề y hay nghề luật. Học máy khi đó còn là một ngành học thuật thuần túy hướng tới tương lai xa, với tầm ảnh hưởng công nghiệp chỉ gói gọn trong một nhóm hẹp các ứng dụng thực tế như nhận dạng tiếng nói và thị giác máy tính. Hơn nữa, nhiều ứng dụng trong số ấy đòi hỏi lượng tri thức chuyên ngành đồ sộ tới mức chúng thường được xem là những lĩnh vực tách biệt hẳn, nơi học máy chỉ đóng vai trò một mắt xích nhỏ. Vào thời điểm đó, mạng nơ-ron – tiền thân của các phương pháp học sâu mà chúng tôi tập trung trình bày trong cuốn sách này – nhìn chung bị coi là đã lỗi thời.

<!--en:477fd141-->
Thế nhưng chỉ trong ít năm ngắn ngủi, học sâu đã làm cả thế giới kinh ngạc, thúc đẩy những bước tiến vũ bão trên hàng loạt lĩnh vực đa dạng như thị giác máy tính, xử lý ngôn ngữ tự nhiên, nhận dạng tiếng nói tự động, học tăng cường và tin sinh y học. Không dừng lại ở đó, thành công vang dội của học sâu trên vô số bài toán thực tiễn còn trở thành chất xúc tác thúc đẩy các hướng phát triển mới trong lý thuyết học máy và thống kê học. Với những thành tựu ấy trong tay, ngày nay chúng ta đã có thể chế tạo ô tô tự hành với mức độ tự chủ cao hơn bao giờ hết (dẫu vẫn thấp hơn mức mà một vài công ty quảng bá), xây dựng các hệ thống hội thoại biết gỡ lỗi mã nguồn bằng cách đặt câu hỏi làm rõ, và tạo ra những tác nhân phần mềm đánh bại các kỳ thủ xuất sắc nhất thế giới trong những trò chơi cờ bàn như cờ vây – kỳ tích từng được cho là phải hàng thập kỷ nữa mới đạt tới. Ngay lúc này, các công cụ ấy đang tạo sức ảnh hưởng ngày một sâu rộng lên nền công nghiệp và đời sống xã hội, làm thay đổi cách sản xuất phim ảnh, cách chẩn đoán bệnh tật và đóng vai trò ngày càng lớn trong các ngành khoa học cơ bản – từ vật lý thiên văn, mô hình hóa khí hậu, dự báo thời tiết cho tới y sinh học.

<!--en:7fd586dc-->
*Aston Zhang, Zach Lipton, Mu Li và Alex Smola, 2021*

<!--en:c9dfe567-->
## Giới thiệu về cuốn sách này

<!--en:6e4bdc5c-->
Cuốn sách này là nỗ lực của chúng tôi nhằm đưa học sâu trở nên gần gũi và dễ tiếp cận bằng cách truyền đạt đồng thời *khái niệm*, *bối cảnh* và *mã nguồn* ngay tại cùng một nơi.

<!--en:bc1c9331-->
### Phương tiện thống nhất kết hợp mã nguồn, toán học và HTML

<!--en:67f95cfd-->
Để bất kỳ công nghệ tính toán nào phát huy trọn vẹn tầm ảnh hưởng của mình, công nghệ đó phải được thấu hiểu tường tận, có tài liệu hướng dẫn chỉn chu và được hậu thuẫn bởi bộ công cụ trưởng thành, được bảo trì tốt. Những tư tưởng cốt lõi cần được chưng cất mạch lạc nhằm rút ngắn tối đa thời gian giúp người mới bắt kịp trình độ thực hành. Các thư viện hoàn thiện phải tự động hóa những tác vụ thường gặp, và mã nguồn mẫu cần đủ sáng sủa để người thực hành dễ dàng chỉnh sửa, áp dụng cũng như mở rộng các mô hình chuẩn theo nhu cầu riêng.

<!--en:d078b25b-->
Sự phát triển của các ứng dụng web động là một hình ảnh tương đồng rất rõ nét. Mặc dù những công ty như Amazon đã xây dựng thành công các ứng dụng web dựa trên cơ sở dữ liệu ngay từ thập niên 1990, tiềm năng rộng lớn của công nghệ này trong việc tiếp sức cho giới khởi nghiệp sáng tạo chỉ thực sự bùng nổ khi các web framework mạnh mẽ kèm tài liệu đầy đủ ra đời trong thập kỷ kế tiếp.

<!--en:765e3149-->
Khai mở tiềm năng của học sâu đặt ra những thách thức rất đặc thù vì bất kỳ ứng dụng đơn lẻ nào cũng quy tụ nhiều chuyên ngành khác nhau. Vận dụng học sâu đòi hỏi phải đồng thời nắm vững: (i) động lực đằng sau việc phát biểu bài toán theo một khuôn dạng cụ thể; (ii) biểu diễn toán học của mô hình đang xét; (iii) các thuật toán tối ưu hóa dùng để khớp mô hình với dữ liệu; (iv) những nguyên lý thống kê cho biết khi nào có thể kỳ vọng mô hình khái quát hóa tốt sang dữ liệu mới chưa từng gặp, cùng các quy trình thực tiễn để kiểm chứng khả năng khái quát hóa đó; và (v) các kỹ thuật hệ thống giúp huấn luyện mô hình hiệu quả, vượt qua những cạm bẫy của tính toán số và khai thác tối đa năng lực phần cứng sẵn có. Dạy đồng thời tư duy phản biện để đặt bài toán, công cụ toán học để giải quyết bài toán và kỹ năng phần mềm để lập trình lời giải ngay trong cùng một tài liệu là một bài toán đầy thách thức. Mục tiêu của chúng tôi ở cuốn sách này là xây dựng một nguồn học liệu thống nhất giúp những người thực hành tương lai nhanh chóng làm chủ lĩnh vực.

<!--en:d3a46cea-->
Khi chúng tôi khởi động dự án sách này, chưa có một tài liệu đơn lẻ nào đồng thời: (i) luôn bắt kịp các tiến bộ mới nhất, (ii) bao quát bề rộng của học máy hiện đại với chiều sâu kỹ thuật thỏa đáng và (iii) đan cài lối trình bày chặt chẽ của một giáo trình đại học với mã nguồn sạch, chạy được ngay của một tài liệu thực hành. Chúng tôi bắt gặp rất nhiều ví dụ mã nguồn minh họa cách dùng một framework học sâu cụ thể (chẳng hạn tính toán ma trận cơ bản trong TensorFlow) hoặc cách lập trình những kiến trúc nhất định (như LeNet, AlexNet hay ResNet) nằm rải rác khắp các bài blog và kho mã GitHub. Tuy nhiên, các ví dụ đó thường chỉ chỉ ra *làm thế nào* để lập trình một phương pháp mà bỏ ngỏ câu hỏi *vì sao* các lựa chọn thiết kế thuật toán ấy lại được đưa ra. Những bài viết tương tác – chẳng hạn trên [Distill](http://distill.pub) hoặc các trang blog cá nhân – khám phá trực quan một vài chủ đề chọn lọc nhưng chỉ chạm tới những góc nhỏ rời rạc của ngành và thường thiếu mã nguồn đi kèm. Trong khi đó, các giáo trình học sâu đã xuất bản – tiêu biểu như :citet:`Goodfellow.Bengio.Courville.2016`, một tài liệu khảo sát toàn diện nền tảng học sâu – lại không kết nối mô tả toán học với bản lập trình chạy được, khiến người đọc lúng túng khi muốn bắc cầu từ lý thuyết sang mã nguồn. Chưa kể quá nhiều học liệu chất lượng vẫn bị khóa sau bức tường thu phí của các nền tảng khóa học thương mại.

<!--en:77f09e2d-->
Vì thế, chúng tôi đặt mục tiêu tạo ra một nguồn tài liệu: (i) mở miễn phí cho tất cả mọi người; (ii) đủ chiều sâu kỹ thuật để làm bệ phóng trở thành nhà khoa học học máy ứng dụng; (iii) tích hợp mã nguồn chạy được chỉ rõ *cách* giải quyết bài toán trong thực tế; (iv) cho phép cập nhật nhanh chóng bởi cả nhóm tác giả lẫn cộng đồng rộng lớn; và (v) đi kèm một [diễn đàn thảo luận](https://d2l.discourse.group/c/5) để trao đổi tương tác về các chi tiết kỹ thuật và những câu hỏi mở.

<!--en:2fdf61b3-->
Những mục tiêu trên nhiều khi xung đột trực tiếp với nhau. Phương trình, định lý và trích dẫn khoa học được soạn thảo và sắp chữ đẹp nhất bằng LaTeX. Mã nguồn được diễn đạt tự nhiên nhất bằng Python. Còn trang web lại sống trong môi trường bản địa của HTML và JavaScript. Hơn nữa, chúng tôi muốn cùng một nội dung phải truy cập thuận tiện ngang nhau dưới dạng notebook thực thi được, sách in giấy, tệp PDF tải về và trang web tương tác. Vì chưa có quy trình xuất bản sẵn có nào đáp ứng trọn vẹn các yêu cầu ấy, chúng tôi đã tự lắp ghép quy trình riêng của mình (:numref:`sec_how_to_contribute`). Chúng tôi chọn GitHub làm nơi lưu trữ mã nguồn và điều phối đóng góp cộng đồng; chọn Markdown làm định dạng nguồn duy nhất pha trộn văn xuôi, công thức toán và mã lệnh – từ đó tự động sinh ra các Jupyter notebook; chọn Quarto làm bộ kết xuất và chọn Discourse làm nền tảng thảo luận. Dẫu không hệ thống nào hoàn hảo tuyệt đối, tổ hợp lựa chọn này tạo nên sự cân bằng hiệu quả giữa các yêu cầu khắt khe. Chúng tôi tin rằng *Dive into Deep Learning* là cuốn sách đầu tiên được xuất bản bằng một quy trình tích hợp như vậy.

<!--en:27b0d331-->
### Học qua thực hành

<!--en:cdf06e42-->
Nhiều giáo trình trình bày các khái niệm theo trình tự tuyến tính cứng nhắc, giải quyết cặn kẽ từng chủ đề tới tận cùng rồi mới bước sang chủ đề kế tiếp. Chẳng hạn, cuốn giáo trình kinh điển của :citet:`Bishop.2006` khảo sát từng chuyên đề kỹ lưỡng tới mức chỉ riêng việc đọc tới chương hồi quy tuyến tính đã đòi hỏi một khoản đầu tư công sức không hề nhỏ. Giới chuyên gia đặc biệt trân trọng cuốn sách ấy chính nhờ sự thấu triệt đó, nhưng cấu trúc này lại hạn chế khả năng tiếp cận đối với người mới bắt đầu.

<!--en:6dc8f980-->
Trong cuốn sách này, chúng tôi giảng dạy phần lớn khái niệm theo nguyên tắc *đúng lúc cần dùng*. Nói cách khác, bạn sẽ bắt gặp những ý tưởng mới ngay tại thời điểm chúng cần thiết để giải quyết một mục tiêu thực tế, cụ thể. Dù vẫn dành một chương mở đầu ngắn gọn cho các kiến thức tiên quyết thiết yếu như đại số tuyến tính và xác suất – kèm theo một phần phụ lục toán học toàn diện phục vụ nhu cầu đào sâu – chúng tôi muốn bạn trải nghiệm niềm hứng khởi khi tự tay huấn luyện thành công mô hình chạy được đầu tiên trước khi bận tâm tới những lý thuyết trừu tượng hơn.

<!--en:2c6f7130-->
Ngoại trừ một vài notebook mở đầu đóng vai trò khóa ôn tập cấp tốc về nền tảng toán học cơ bản, mỗi chương tiếp theo đều giới thiệu một lượng khái niệm mới vừa sức song hành cùng các ví dụ chạy được hoàn chỉnh trên những tập dữ liệu thực tế. Cách tiếp cận này đặt ra bài toán tổ chức không đơn giản: có những nhóm mô hình xét về logic nên gộp chung vào một notebook, trong khi một số ý tưởng khác lại sáng tỏ nhất khi chạy nối tiếp nhiều mô hình để đối sánh. Dẫu vậy, việc kiên trì theo đuổi nguyên tắc *mỗi ví dụ hoàn chỉnh, một notebook độc lập* mang lại lợi thế thực tiễn to lớn: giúp bạn dễ dàng tối đa khi khởi động dự án nghiên cứu hoặc kỹ thuật của riêng mình ngay trên nền mã nguồn của sách. Chỉ cần sao chép một notebook và bắt tay vào chỉnh sửa.

<!--en:9e130586-->
Xuyên suốt cuốn sách, chúng tôi đan xen mã nguồn thực thi được với cơ sở lý thuyết theo đúng nhu cầu từng bước. Theo nguyên tắc chung, chúng tôi ưu tiên trao công cụ vào tay bạn trước khi giải thích tỉ mỉ mọi chi tiết vận hành bên trong, rồi mới bồi đắp tầng lý thuyết sâu hơn sau khi bạn đã tận mắt thấy công cụ ấy hoạt động. Chẳng hạn, chúng tôi sử dụng *hạ gradient ngẫu nhiên* để huấn luyện các mô hình đầu tiên từ rất sớm trước khi phân tích lý thuyết vì sao thuật toán này lại hiệu quả đến vậy. Cách tiếp cận đó trang bị nhanh cho người thực hành bộ công cụ cần thiết để giải quyết công việc, đổi lại chỉ mong bạn tạm đặt niềm tin vào một vài lựa chọn sư phạm của chúng tôi trên chặng đường đi.

<!--en:9087e740-->
Chúng tôi cũng giảng dạy các khái niệm cốt lõi của học sâu bằng cách xây dựng từ đầu. Rất nhiều lần, chúng ta sẽ mở nắp capo để quan sát tận mắt những chi tiết tinh vi bên trong mô hình mà các framework học sâu hiện đại thường che khuất khỏi người dùng. Cách làm này xuất hiện đặc biệt thường xuyên ở các chương nền tảng, nơi chúng tôi muốn bạn hiểu tường tận mọi phép tính diễn ra bên trong một tầng mạng, một hàm mất mát hay một bộ tối ưu. Trong những trường hợp đó, chúng tôi thường xuyên trình bày song song hai bản lập trình cạnh nhau: một bản tự viết từ đầu chỉ dựa vào các phép toán tensor cơ bản và vi phân tự động, cùng một bản thứ hai ngắn gọn viết bằng API cấp cao của framework học sâu. Một khi đã giải thích thấu đáo cách một thành phần vận hành từ gốc rễ, chúng tôi sẽ chuyển sang dùng bản lập trình cấp cao của framework ở các chương tiếp theo.

<!--en:02bb71cd-->
### Nội dung và cấu trúc sách

<!--en:c15a8c5a-->
Cuốn sách mở đầu bằng ba chương giới thiệu ngắn: :numref:`chap_installation` hướng dẫn thiết lập môi trường để chạy mã nguồn, :numref:`chap_notation` tóm tắt các quy ước ký hiệu toán học và :numref:`chap_introduction` phác họa bức tranh toàn cảnh của học sâu. Phần còn lại của cuốn sách được chia thành bảy phần lớn, trong đó lộ trình kết nối của hai phần cốt lõi – Cơ bản và Chủ đề nâng cao – được sơ đồ hóa tại :numref:`fig_book_org`.

<!--en:eb0b5fab-->
![Cấu trúc cuốn sách. Mũi tên nối từ chương này sang chương khác biểu thị chương sau xây dựng dựa trên chương trước; mũi tên từ phần Cơ bản sang phần Chủ đề nâng cao biểu thị mọi chương thuộc phần Chủ đề nâng cao đều dựa trên nền tảng của phần Cơ bản. Các phần Mô hình ngôn ngữ, Mô hình ảnh và Kho lưu trữ không hiển thị trên sơ đồ.](../img/front-book-org.svg)

<!--en:579bc886-->
![Cấu trúc cuốn sách. Mũi tên nối từ chương này sang chương khác biểu thị chương sau xây dựng dựa trên chương trước; mũi tên từ phần Cơ bản sang phần Chủ đề nâng cao biểu thị mọi chương thuộc phần Chủ đề nâng cao đều dựa trên nền tảng của phần Cơ bản. Các phần Mô hình ngôn ngữ, Mô hình ảnh và Kho lưu trữ không hiển thị trên sơ đồ.](../img/front-book-org-staging.svg)

<!--en:8d86b3f8-->
* **Cơ bản**.
Trong :numref:`chap_preliminaries`, chúng tôi nhanh chóng trang bị cho bạn những kỹ năng tiên quyết thiết thực để thực hành học sâu: lưu trữ và thao tác dữ liệu dưới dạng tensor, tính đạo hàm tự động cũng như suy luận về xác suất và độ bất định. Tiếp đó, :numref:`chap_regression` và :numref:`chap_classification` khớp các mô hình tuyến tính vào dữ liệu, qua đó giới thiệu ba nguyên liệu cơ bản cấu thành hầu hết mọi phương pháp trong cuốn sách này: mô hình có tham số, hàm mất mát đo sai số của mô hình và thuật toán tối ưu hóa giúp giảm mất mát đó. :numref:`chap_perceptrons` đưa thêm các tầng ẩn để dựng nên mạng sâu, đồng thời đặt câu hỏi vì sao những mô hình chứa nhiều tham số đến vậy vẫn khái quát hóa được trên dữ liệu mới. :numref:`chap_computation` chuyển sang cơ chế phần mềm của học sâu: cách lắp ghép mô hình từ các mô-đun tái sử dụng được, cách khởi tạo, lưu trữ và tăng tốc tính toán trên GPU. Ba chương cuối của phần này đưa cấu trúc đặc thù của miền dữ liệu trực tiếp vào kiến trúc mạng: mạng nơ-ron tích chập (CNN) ở :numref:`chap_cnn` và :numref:`chap_modern_cnn` khai thác tính đối xứng không gian của hình ảnh, còn các mô hình chuỗi truy hồi ở :numref:`chap_rnn` nắm bắt trật tự tuần tự của văn bản và chuỗi thời gian. Năm chương đầu tiên nên được đọc lần lượt theo thứ tự; sau đó, các nhóm chương về hình ảnh và về chuỗi có thể đọc độc lập với nhau.

<!--en:bd4cacde-->
* **Chủ đề nâng cao**.
Các chương này phát triển tiếp từ nền móng của phần Cơ bản để xây dựng những kiến trúc và kỹ thuật huấn luyện đang được sử dụng ở tuyến đầu nghiên cứu hiện nay. Bạn có thể đọc chúng theo nhiều thứ tự khác nhau dựa trên các mũi tên chỉ quan hệ phụ thuộc trong :numref:`fig_book_org`. Nếu phần Cơ bản chủ yếu xem bộ tối ưu, lịch tốc độ học và kích thước batch như những công thức thực hành sẵn dùng, thì :numref:`chap_optimization` mổ xẻ lý do chúng hoạt động và cách chúng phải thích ứng khi mô hình mở rộng quy mô. :numref:`chap_attention` giới thiệu cơ chế *chú ý* – cho phép mỗi vị trí trong chuỗi truy xuất thông tin trực tiếp từ bất kỳ vị trí nào khác – và :numref:`chap_transformers` xếp chồng các tầng này thành kiến trúc transformer đứng sau các mô hình ngôn ngữ lớn hiện đại. :numref:`chap_modern_rnn` nhìn lại cơ chế hồi tiếp qua các mô hình không gian trạng thái, duy trì trạng thái kích thước cố định nhưng vẫn huấn luyện song song trên toàn bộ vị trí của chuỗi. :numref:`chap_performance` khảo sát những yếu tố giới hạn tốc độ của một bước huấn luyện trên một GPU đơn lẻ cũng như trên cụm nhiều GPU, lấy mạng transformer làm ví dụ xuyên suốt. :numref:`chap_reinforcement_learning` và :numref:`chap_deep_rl` chuyển từ học có giám sát sang các tác nhân học từ phần thưởng thông qua tương tác với môi trường, bắt đầu từ các bài toán dạng bảng đủ nhỏ để giải chính xác trước khi mở rộng quy mô bằng mạng nơ-ron. Cuối cùng, :numref:`chap_gans` và :numref:`chap_diffusion` giải quyết bài toán mô hình hóa sinh: tổng hợp dữ liệu mới thông qua trò chơi minimax giữa bộ sinh và bộ phân biệt, hoặc bằng cách học đảo ngược từng bước một quá trình làm nhiễu dữ liệu.

<!--en:75dc5fa1-->
* **Mô hình ngôn ngữ và Mô hình ảnh**.
[Phần Mô hình ngôn ngữ, hiện đang trong quá trình biên soạn, sẽ mở rộng các phương pháp của phần Chủ đề nâng cao sang các mô hình ngôn ngữ lớn hiện đại. Trong khi chờ các chương mới hoàn tất, phần này tạm lưu giữ hai chương xử lý ngôn ngữ tự nhiên từ ấn bản thứ nhất: tiền huấn luyện word embedding và BERT (:numref:`chap_nlp_pretrain`), cùng ứng dụng chúng vào phân tích sắc thái cảm xúc và suy luận ngôn ngữ tự nhiên (:numref:`chap_nlp_app`).]{.content-hidden when-profile="staging"}[Phần Mô hình ngôn ngữ, hiện đang trong quá trình biên soạn, mở rộng các phương pháp của phần Chủ đề nâng cao sang các mô hình ngôn ngữ lớn hiện đại: bộ mã hóa, embedding và truy xuất (:numref:`chap_lm_encoders`), tiền huấn luyện (:numref:`chap_lm_pretraining`), tinh chỉnh (:numref:`chap_lm_finetuning`), gióng hàng qua sở thích và phần thưởng kiểm chứng được (:numref:`chap_lm_rl`), tác nhân (:numref:`chap_lm_agents`) và phục vụ suy luận hiệu quả (:numref:`chap_lm_serving`).]{.content-visible when-profile="staging"} Phần Mô hình ảnh (:numref:`chap_cv`) trình bày phát hiện vật thể, phân đoạn ngữ nghĩa và truyền phong cách nơ-ron; phần này được kế thừa từ ấn bản thứ nhất và dự kiến sẽ được viết mới trong thời gian tới.

<!--en:2f126fdd-->
* **Toán cho học sâu**.
Phần phụ lục này phát triển hệ thống nền tảng toán học đứng sau nội dung chính của sách. Trong khi các chương chính nêu từng kết quả toán học gắn liền với trực giác sử dụng, chúng dẫn chiếu về đây cho các chứng minh đầy đủ, biến đổi chi tiết và bối cảnh sâu hơn. :numref:`chap_mdl-linear-algebra` trình bày phép chiếu hình học, phân rã trị riêng và phân rã giá trị kỳ dị; :numref:`chap_mdl-calculus` xây dựng đạo hàm nhiều biến, gradient và cơ chế vận hành của vi phân tự động. :numref:`chap_mdl-optimization` cung cấp các bảo đảm lý thuyết đằng sau những hiện tượng thực nghiệm quan sát được ở :numref:`chap_optimization`, chẳng hạn vì sao độ cong lại áp đặt cận trên lên tốc độ học. :numref:`chap_mdl-probability-statistics` bao quát ước lượng thống kê, suy luận Bayes và các cận khái quát hóa; :numref:`chap_mdl-information-theory` giải thích ý nghĩa đo lường của entropy chéo cùng cách so sánh các phân phối xác suất qua phân kỳ và vận chuyển tối ưu; còn :numref:`chap_mdl-dynamics` xây dựng hệ thống phương trình vi phân và quá trình ngẫu nhiên đứng sau các mô hình sinh dựa trên khuếch tán và dòng. Bạn đọc đã vững chủ đề nào có thể bỏ qua chương tương ứng hoặc dùng làm tài liệu tra cứu; với những bạn đọc khác, phần phụ lục này được thiết kế hoàn chỉnh như một cuốn giáo trình toán nhập môn độc lập.

<!--en:344d1818-->
* **Công cụ cho học sâu**.
:numref:`chap_appendix_tools` hướng dẫn các quy trình kỹ thuật thực tiễn: chạy notebook của sách trên máy cá nhân hoặc trên môi trường đám mây, lựa chọn và khởi tạo phần cứng GPU, mở rộng huấn luyện phân tán, triển khai phục vụ mô hình trong môi trường sản xuất và đóng góp nội dung cho cuốn sách này. Phần này cũng cung cấp tài liệu tra cứu API cho thư viện `d2l` (:numref:`sec_d2l`).

<!--en:3c985ab8-->
* **Kho lưu trữ**.
Phần cuối cùng lưu giữ các chương từ ấn bản thứ nhất không còn được tiếp tục mở rộng trong ấn bản này, bao gồm quá trình Gauss, tối ưu hóa siêu tham số và hệ thống gợi ý (từ :numref:`chap_gp` đến :numref:`chap_recsys`).

<!--en:96104f9f-->
### Mã nguồn

<!--en:b3a3b264-->
Hầu hết các mục trong cuốn sách này đều đi kèm mã nguồn thực thi được. Chúng tôi tin rằng nhiều trực giác cốt lõi trong học sâu được hình thành tốt nhất thông qua thực nghiệm trực tiếp: thử chỉnh sửa mã nguồn từng chút một rồi quan sát xem kết quả biến đổi ra sao. Lý tưởng nhất, hẳn ta đều mong có một lý thuyết toán học bao trùm cho biết trước tác động của mọi tinh chỉnh về kiến trúc hay siêu tham số. Thế nhưng trong thực tế, người làm học sâu thường xuyên phải tiến bước đi trước lý thuyết hình thức. Bất chấp tốc độ phát triển nhanh chóng, lời giải thích lý thuyết trọn vẹn cho hiệu quả của nhiều kỹ thuật vẫn còn bỏ ngỏ: công cụ toán học cần để mô tả các mạng phi tuyến mạnh rất phức tạp, khả năng khái quát hóa thường phụ thuộc vào những tính chất cấu trúc của dữ liệu thực vốn khó hình thức hóa đơn giản, và nỗ lực khảo sát lý thuyết có hệ thống cho các kiến trúc hiện đại vẫn đang rượt đuổi theo những khám phá thực nghiệm. Khi lý thuyết học sâu ngày càng chín muồi, chúng tôi rất mong được đưa thêm những hiểu biết hình thức sâu sắc hơn vào các ấn bản tương lai của cuốn sách.

<!--en:c86f10a2-->
Mã nguồn của sách được cung cấp trên tối đa bốn framework học sâu, mỗi framework hiển thị trong một thẻ tương tác riêng. Phần Cơ bản và phụ lục Toán cho học sâu được lập trình bằng PyTorch, JAX, TensorFlow và MXNet, trong khi phần Chủ đề nâng cao được lập trình bằng PyTorch và JAX. :numref:`chap_installation` giúp bạn chọn một framework phù hợp và thiết lập môi trường làm việc. Mọi notebook đều bắt đầu bằng một ô mã chuẩn chứa các câu lệnh nhập thư viện dùng chung, được giải thích tại :numref:`sec_preamble`. Để mạch văn luôn tập trung, chúng tôi chỉ hiển thị ô mở đầu đó một lần duy nhất tại mục ấy, giúp các mục về sau đi thẳng vào phần mã gắn với chủ đề đang bàn.

<!--en:bb3d4b26-->
Nhằm tránh lặp lại các đoạn mã khuôn mẫu qua nhiều chương, chúng tôi gom những hàm và lớp tái sử dụng được vào thư viện gọn nhẹ `d2l`. Xuyên suốt cuốn sách, các khối mã đánh dấu `#@save` (chẳng hạn hàm bổ trợ, lớp cơ sở hay các lệnh nhập chuẩn) đều được định nghĩa và giải thích một lần ngay trong bài viết, đồng thời tự động lưu vào gói `d2l` để các chương sau gọi trực tiếp qua `d2l`. Danh mục đầy đủ các hàm và lớp này có tại :numref:`sec_d2l`. Phần lõi độc lập với framework của thư viện `d2l` chỉ yêu cầu các lệnh nhập Python tiêu chuẩn sau:

<!--en:4b9cff6b-->
Bạn đang đọc ấn bản MXNet của cuốn sách này. Các bản lập trình bằng MXNet có sẵn cho phần Cơ bản và phụ lục Toán cho học sâu. Phần Chủ đề nâng cao – bắt đầu từ :numref:`chap_optimization` – được lập trình bằng PyTorch và JAX, vì vậy bạn có thể chuyển sang một trong hai thẻ đó khi đọc các chương nâng cao. Chúng tôi thực thi mã MXNet bằng bản dựng MXNet 2.0 được ghim cố định trong cấu hình môi trường ở :numref:`chap_installation`; nếu gặp xung đột phiên bản, vui lòng sử dụng đúng môi trường đã ghim đó. Nhánh MXNet của thư viện `d2l` bổ sung các lệnh nhập sau:

<!--en:d3fadea1-->
Bạn đang đọc ấn bản PyTorch của cuốn sách này – ấn bản cung cấp bản lập trình đầy đủ cho mọi chương. Chúng tôi thực thi mã nguồn bằng phiên bản PyTorch được ghim cố định trong cấu hình môi trường ở :numref:`chap_installation`. Vì các framework học sâu thay đổi rất nhanh, chúng tôi khuyến nghị sử dụng đúng môi trường đã ghim đó nếu bạn gặp bất kỳ sự thiếu tương thích nào với bản phát hành mới hơn. Nhánh PyTorch của thư viện `d2l` bổ sung các lệnh nhập sau:

<!--en:6a407cc8-->
Bạn đang đọc ấn bản TensorFlow của cuốn sách này. Các bản lập trình bằng TensorFlow có sẵn cho phần Cơ bản và phụ lục Toán cho học sâu. Phần Chủ đề nâng cao – bắt đầu từ :numref:`chap_optimization` – được lập trình bằng PyTorch và JAX, vì vậy bạn có thể chuyển sang một trong hai thẻ đó khi đọc các chương nâng cao. Chúng tôi thực thi mã nguồn bằng phiên bản TensorFlow được ghim cố định trong cấu hình môi trường ở :numref:`chap_installation`; vì các framework học sâu thay đổi rất nhanh, chúng tôi khuyến nghị sử dụng đúng môi trường đã ghim đó nếu gặp sự thiếu tương thích với bản phát hành mới hơn. Nhánh TensorFlow của thư viện `d2l` bổ sung các lệnh nhập sau:

<!--en:25e699d6-->
Bạn đang đọc ấn bản JAX của cuốn sách này – ấn bản cung cấp bản lập trình cho phần Cơ bản, phần Chủ đề nâng cao và phụ lục Toán cho học sâu. JAX vận hành bằng cách biến đổi các hàm Python tính toán số thuần khiết – tự động lấy đạo hàm, biên dịch và vector hóa chúng. Xuyên suốt cuốn sách, chúng tôi định nghĩa các mô hình mạng nơ-ron bằng mô-đun `nnx` của Flax và huấn luyện chúng bằng các bộ tối ưu từ Optax. Chúng tôi thực thi mã nguồn bằng các phiên bản hệ sinh thái JAX được ghim cố định trong cấu hình môi trường ở :numref:`chap_installation`; vì các thư viện này phát triển rất nhanh, chúng tôi khuyến nghị sử dụng môi trường đã ghim đó nếu gặp bất kỳ sự thiếu tương thích nào với bản phát hành mới hơn. Nhánh JAX của thư viện `d2l` bổ sung các lệnh nhập sau:

<!--en:3b7e757c-->
### Đối tượng bạn đọc

<!--en:3d43c720-->
Cuốn sách này được viết cho sinh viên đại học, học viên sau đại học, kỹ sư phần mềm và các nhà nghiên cứu muốn nắm vững học sâu hiện đại theo hướng thực hành chắc chắn. Vì chúng tôi xây dựng mọi khái niệm từ gốc rễ, người đọc không cần phải có kiến thức nền trước về học sâu hay học máy. Giải thích thấu đáo các phương pháp học sâu tất nhiên đòi hỏi cả toán học lẫn lập trình, song chúng tôi chỉ giả định mức nền tảng vừa phải về đại số tuyến tính, giải tích, xác suất và Python. Nếu bạn cần ôn lại bất kỳ kiến thức toán tiên quyết nào – hoặc muốn đào sâu hơn về mặt lý thuyết – phụ lục [Toán cho học sâu](../chapter_mathematics-for-deep-learning/index.qmd) bao quát hầu như toàn bộ công cụ toán học dùng trong sách. Trong các chương chính, chúng tôi nhất quán ưu tiên trực giác sáng rõ và tư tưởng cốt lõi hơn là tính tổng quát hình thức nặng nề.

<!--en:ab2899ee-->
Nếu bạn muốn đi xa hơn nữa vào nền tảng toán học, chúng tôi trân trọng giới thiệu một vài cuốn sách kinh điển: *Linear Analysis* của :citet:`Bollobas.1999` trình bày sâu sắc đại số tuyến tính và giải tích hàm; *All of Statistics* :cite:`Wasserman.2013` mang đến phần nhập môn súc tích, sáng sủa về suy luận thống kê; còn [giáo trình](https://www.amazon.com/Introduction-Probability-Chapman-Statistical-Science/dp/1138369918) và [khóa học](https://projects.iq.harvard.edu/stat110/home) về xác suất của Joe Blitzstein là những viên ngọc quý về nghệ thuật sư phạm. Cuối cùng, nếu bạn mới làm quen với Python, chúng tôi khuyên bạn nên thực hành qua một [tài liệu hướng dẫn Python](http://learnpython.org/) tương tác trước khi đi sâu vào mã nguồn.

<!--en:334b5836-->
### Notebook, trang web, GitHub và diễn đàn

<!--en:1cb5fffd-->
Toàn bộ các notebook thực thi được của cuốn sách có thể tải về từ [trang web D2L.ai](https://d2l.ai) và từ [kho mã GitHub](https://github.com/smolix/d2l-neu) của chúng tôi. Chúng tôi cũng duy trì một diễn đàn thảo luận cộng đồng sôi nổi tại [d2l.discourse.group](https://d2l.discourse.group/c/5); bất cứ khi nào có thắc mắc về một mục nào trong sách, bạn đều sẽ tìm thấy liên kết dẫn trực tiếp tới luồng thảo luận tương ứng ở ngay cuối notebook đó.

<!--en:37aeb2c1-->
## Lời cảm ơn

<!--en:2ea4ef65-->
Chúng tôi mang ơn hàng trăm cộng tác viên đã đóng góp cho cả hai ấn bản tiếng Anh và tiếng Trung. Họ đã góp sức hoàn thiện nội dung và gửi về nhiều ý kiến phản hồi quý báu. Cuốn sách này ban đầu được lập trình với MXNet làm framework chính. Chúng tôi cảm ơn Anirudh Dagar và Yuan Tang đã chuyển đổi phần lớn mã nguồn MXNet thời kỳ đầu sang các bản lập trình bằng PyTorch và TensorFlow tương ứng. Từ tháng Bảy năm 2021, chúng tôi thiết kế và lập trình lại cuốn sách bằng PyTorch, MXNet và TensorFlow, chọn PyTorch làm framework chính. Chúng tôi cảm ơn Anirudh Dagar đã chuyển đổi phần lớn mã nguồn PyTorch mới hơn sang bản lập trình JAX. Chúng tôi cảm ơn Gaosheng Wu, Liujun Hu, Ge Zhang và Jiehang Xie từ Baidu đã chuyển đổi phần lớn mã nguồn PyTorch mới sang bản lập trình PaddlePaddle cho ấn bản tiếng Trung. Chúng tôi cũng cảm ơn Shuai Zhang đã tích hợp khuôn mẫu LaTeX của nhà xuất bản vào quy trình xuất tệp PDF.

<!--en:5a5a5764-->
Trên GitHub, chúng tôi trân trọng cảm ơn từng cộng tác viên của ấn bản thứ nhất vì đã góp phần làm cho cuốn sách tốt đẹp hơn cho tất cả mọi người. Tên hoặc định danh GitHub của họ (liệt kê không theo thứ tự cụ thể) gồm:
alxnorden, avinashingit, bowen0701, brettkoonce, Chaitanya Prakash Bapat,
cryptonaut, Davide Fiocco, edgarroman, gkutiel, John Mitro, Liang Pu,
Rahul Agarwal, Mohamed Ali Jamaoui, Michael (Stu) Stewart, Mike Müller,
NRauschmayr, Prakhar Srivastav, sad-, sfermigier, Sheng Zha, sundeepteki,
topecongiro, tpdi, vermicelli, Vishaal Kapoor, Vishwesh Ravi Shrimali, YaYaB, Yuhong Chen,
Evgeniy Smirnov, lgov, Simon Corston-Oliver, Igor Dzreyev, Ha Nguyen, pmuens,
Andrei Lukovenko, senorcinco, vfdev-5, dsweet, Mohammad Mahdi Rahimi, Abhishek Gupta,
uwsd, DomKM, Lisa Oakley, Bowen Li, Aarush Ahuja, Prasanth Buddareddygari, brianhendee,
mani2106, mtn, lkevinzc, caojilin, Lakshya, Fiete Lüer, Surbhi Vijayvargeeya,
Muhyun Kim, dennismalmgren, adursun, Anirudh Dagar, liqingnz, Pedro Larroy,
lgov, ati-ozgur, Jun Wu, Matthias Blume, Lin Yuan, geogunow, Josh Gardner,
Maximilian Böther, Rakib Islam, Leonard Lausen, Abhinav Upadhyay, rongruosong,
Steve Sedlmeyer, Ruslan Baratov, Rafael Schlatter, liusy182, Giannis Pappas,
ati-ozgur, qbaza, dchoi77, Adam Gerson, Phuc Le, Mark Atwood, christabella, vn09,
Haibin Lin, jjangga0214, RichyChen, noelo, hansent, Giel Dops, dvincent1337, WhiteD3vil,
Peter Kulits, codypenta, joseppinilla, ahmaurya, karolszk, heytitle, Peter Goetz, rigtorp,
Tiep Vu, sfilip, mlxd, Kale-ab Tessera, Sanjar Adilov, MatteoFerrara, hsneto,
Katarzyna Biesialska, Gregory Bruss, Duy–Thanh Doan, paulaurel, graytowne, Duc Pham,
sl7423, Jaedong Hwang, Yida Wang, cys4, clhm, Jean Kaddour, austinmw, trebeljahr, tbaums,
Cuong V. Nguyen, pavelkomarov, vzlamal, NotAnotherSystem, J-Arun-Mani, jancio, eldarkurtic,
the-great-shazbot, doctorcolossus, gducharme, cclauss, Daniel-Mietchen, hoonose, biagiom,
abhinavsp0730, jonathanhrandall, ysraell, Nodar Okroshiashvili, UgurKap, Jiyang Kang,
StevenJokes, Tomer Kaftan, liweiwp, netyster, ypandya, NishantTharani, heiligerl, SportsTHU,
Hoa Nguyen, manuel-arno-korfmann-webentwicklung, aterzis-personal, nxby, Xiaoting He, Josiah Yoder,
mathresearch, mzz2017, jroberayalas, iluu, ghejc, BSharmi, vkramdev, simonwardjones, LakshKD,
TalNeoran, djliden, Nikhil95, Oren Barkan, guoweis, haozhu233, pratikhack, Yue Ying, tayfununal,
steinsag, charleybeller, Andrew Lumsdaine, Jiekui Zhang, Deepak Pathak, Florian Donhauser, Tim Gates,
Adriaan Tijsseling, Ron Medina, Gaurav Saha, Murat Semerci, Lei Mao, Levi McClenny, Joshua Broyde,
jake221, jonbally, zyhazwraith, Brian Pulfer, Nick Tomasino, Lefan Zhang, Hongshen Yang, Vinney Cavallo,
yuntai, Yuanxiang Zhu, amarazov, pasricha, Ben Greenawald, Shivam Upadhyay, Quanshangze Du, Biswajit Sahoo,
Parthe Pandit, Ishan Kumar, HomunculusK, Lane Schwartz, varadgunjal, Jason Wiener, Armin Gholampoor,
Shreshtha13, eigen-arnav, Hyeonggyu Kim, EmilyOng, Bálint Mucsányi, Chase DuBois, Juntian Tao,
Wenxiang Xu, Lifu Huang, filevich, quake2005, nils-werner, Yiming Li, Marsel Khisamutdinov,
Francesco "Fuma" Fumagalli, Peilin Sun, Vincent Gurgul, qingfengtommy, Janmey Shukla, Mo Shan,
Kaan Sancak, regob, AlexSauer, Gopalakrishna Ramachandra, Tobias Uelwer, Chao Wang, Tian Cao,
Nicolas Corthorn, akash5474, kxxt, zxydi1992, Jacob Britton, Shuangchi He, zhmou, krahets, Jie-Han Chen,
Atishay Garg, Marcel Flygare, adtygan, Nik Vaessen, bolded, Louis Schlessinger, Balaji Varatharajan,
atgctg, Kaixin Li, Victor Barbaros, Riccardo Musto, Elizabeth Ho, azimjonn, Guilherme Miotto, Alessandro Finamore,
Joji Joseph, Anthony Biel, Zeming Zhao, shjustinbaek, gab-chen, nantekoto, Yutaro Nishiyama, Oren Amsalem,
Tian-MaoMao, Amin Allahyar, Gijs van Tulder, Mikhail Berkov, iamorphen, Matthew Caseres, Andrew Walsh,
pggPL, RohanKarthikeyan, Ryan Choi và Likun Lei.

<!--en:0bec82b4-->
Chúng tôi trân trọng cảm ơn Amazon Web Services, đặc biệt là Wen-Ming Ye, George Karypis, Swami Sivasubramanian, Peter DeSantis, Adam Selipsky và Andrew Jassy vì sự hỗ trợ hào phóng dành cho quá trình biên soạn cuốn sách này. Nếu không có quỹ thời gian, nguồn lực tính toán, những cuộc trao đổi chuyên môn cùng đồng nghiệp và sự khích lệ bền bỉ ấy, cuốn sách này đã không thể ra đời. Trong suốt quá trình chuẩn bị bản thảo xuất bản, Nhà xuất bản Đại học Cambridge đã dành cho chúng tôi sự hỗ trợ xuất sắc. Chúng tôi cảm ơn biên tập viên phụ trách David Tranah vì sự tận tâm và phong cách làm việc chuyên nghiệp của ông.

<!--en:dc84a00f-->
### Những người đóng góp cho ấn bản thứ hai

<!--en:3945e89f-->
Chúng tôi cũng bày tỏ lòng biết ơn sâu sắc tới đông đảo thành viên cộng đồng đã báo lỗi đính chính, đề xuất làm rõ các chi tiết toán học và sư phạm, sửa liên kết hỏng và lỗi mã nguồn, hoặc gửi pull request trên khắp GitHub và diễn đàn thảo luận trong suốt bốn năm qua, bao gồm Abhishek Gupta (\@abhishek-gupta2707), Akshaya Bali (\@akshayabali), Alankrit (\@alankrit02), Alexhead (\@Alexhead), Amirhossein (\@amirhosein-mesbah), Andrey (\@v4lproik), Andrii Oriekhov (\@andriyor), Ankit Kumar Singh (\@ankitkumarsingh19091995), Ashwinpathak20 (\@ashwinpathak20), Avinash (\@avinashscs), Baptiste (\@baptiste-pasquier), Basti564 (\@Basti564), Berke (\@berkeoral), Bhavesh Laddagiri (\@bhaveshladdagiri), Bjoernenz (\@bjoernenz), Brian Bartoldson (\@bartoldson), Catalin (\@catalin-sipos), Chaitanya (\@chaitanyab2001), Cuong V. Nguyen (\@ncv), Daniel (\@dakenf), Daniel (\@dani2442), Danishjeet Singh (\@danishjeet), dark_master (\@Dark_Master), Dd3607 (\@Dd3607), Denis Kazakov (\@Denis-Kazakov), Dilip (\@DilipSCU), doc_karl (\@Doc_Karl), DomonkosNagy (\@DomonkosNagy), Dongryeol Lee (\@dongryeol-lee), Dr.rer.nat (\@Dr.rer.nat), Duc (\@nguyenduc1102), Ebad Sayed (\@ebadsayed), Elvis (\@elvisesp), Emmett (\@emmett9001), EnesBerkSak (\@EnesBerkSak), Eurus (\@Eurus-Holmes), Evan (\@evanmiller), Evgenii (\@kaiser179), Fardin (\@fardinabbasi), Fenilgandhi (\@fenilgandhi), Fredrick (\@FriskyFred), Fzyzcjy (\@fzyzcjy), Georgy (\@goshik92), Glenn (\@glennmatlin), GoodMan (\@GoodMan666), Hannes (\@hannesdornbusch), Haocong Wang (\@HaocongWang), HappyB1rd (\@HappyB1rd), Harsh (\@Harsh8604), HenryJia (\@HenryJia), Himanshu (\@himanshurawlani), HyeongjinKim (\@HyeongjinKim), Inaki (\@InakiLPP), James (\@james-Howard), Jayanth (\@jayanthjayanth), Jcbl1 (\@jcbl1), Jiawei He (\@h-jiawei), Jinyang (\@jinyangyuan), Joe (\@joekakone), Jon (\@jontonsoup4), Jonathan (\@JonathanRayner), Juanlu (\@Juanlu001), Juha (\@kamiju), kishan_kc (\@Kishan_KC), L. Jia (\@L.Jia), Legin (\@Legin2022), Lieven (\@lievengovaerts), Lin (\@Lin13579), Lockon (\@Lockon007), Lorenzoh (\@lorenzoh), Luohao (\@luohao-brian), Mahmood (\@mahmood-taghavi), Manimaran (\@Manimaran-T), Marc (\@MarcBresson), Mark (\@Mark1001), Martin (\@mjirik), Matthieu (\@matthieubulte), Mhamed (\@mhamedbenhadj), Michael (\@michael-fonder), Mieszko (\@Mieszko4), Minato (\@Minato-namikaze), Moises (\@moises-b2), MrDiver (\@MrDiver), Noam (\@noamgot), Notplus (\@notplus), OvO (\@OvO), Pan (\@pan-x-c), Phumtawan (\@Phumtawan), Piotrek (\@piotrek-k), prajwal_pitlehra (\@Prajwal_Pitlehra), Qaq (\@qaq), Ranis (\@ranisalt), Robert (\@robert-abc), Saketh (\@sakethram), Sam (\@SamFancher), Satvik (\@Satvik-Garg), Sepehr (\@sepehr-gh), Sepehr (\@sepehrnoey), Shichao (\@shichaoy), Shiva (\@shiva-sankaran), Smsxgz (\@smsxgz), Sravan (\@sravan-s), Stest2012 (\@stest2012), Tirth (\@Tirth27), Tushar (\@tusharmaurya), Verify (\@verify-code), Victor (\@victor-iyi), Wj (\@wj-Mcat), Xinyu (\@xinyu-dev) và Yibo (\@yibotongxue).

<!--en:dcd4d01d-->
Chúng tôi cũng gửi lời cảm ơn tới những bạn đọc sau đây vì sự tham gia tích cực, những ý kiến phản hồi và các cuộc trao đổi kỹ thuật sâu sắc trên diễn đàn cũng như kho mã nguồn:

<!--en:51702d68-->
Amritansh (\@Amritansh), Angad (\@Angad_Sandhu), anh_tuan_bui (\@Anh_Tuan_Bui), arijit_das (\@Arijit_Das), Artyom (\@artyompal), carlos_arriaga (\@Carlos_Arriaga), Daniel, David (\@d_c), Fan (\@Fan_Gu), Hanker (\@Hanker), Igor (\@igormorgado), Jeet (\@Jeet), Jonathan (\@jonathan-code-r), mahmoud_taha (\@Mahmoud_Taha), Marios (\@marios_g), Mark (\@Mark_Hall), max_ah (\@Max_Ah), Maxe (\@Maxe), Mugen (\@Mugen), Nishant (\@Nishant_Thakur), Porter (\@Porter), Raj (\@Raj), Rling (\@Rling) và Sansui (\@Sansui).

<!--en:dda32b61-->
[Thảo luận](https://d2l.discourse.group/t/18)

<!--en:db81ad28-->
[Thảo luận](https://d2l.discourse.group/t/20)

<!--en:dedd2dcd-->
[Thảo luận](https://d2l.discourse.group/t/186)

<!--en:ef35fe23-->
[Thảo luận](https://d2l.discourse.group/t/17963)

<!--en:473ac740-->
::: {.slide title="Nền tảng mã nguồn của D2L"}

<!--en:e6227312-->
Các notebook của D2L sử dụng chung các câu lệnh nhập thư viện và hàm bổ trợ từ gói `d2l`. Những khối mã đánh dấu `#@save` được xuất trực tiếp vào gói này để các notebook về sau tập trung trọn vẹn vào mô hình thay vì lặp lại mã thiết lập. Phần đầu của thư viện chỉ đơn giản gồm các lệnh nhập mô-đun và gắn chung vào tên gọi `d2l`:

<!--en:2cd285c2-->
::: {.slide title="Câu lệnh nhập theo từng framework"}

<!--en:c01956d1-->
Mỗi thẻ backend nhập thư viện tensor, các tầng mạng nơ-ron, các phép biến đổi dữ liệu và hàm tiện ích dùng xuyên suốt cuốn sách. Không gian tên công khai `d2l` được giữ nhất quán trong khi phần lập trình bên dưới chuyển đổi linh hoạt theo thẻ được chọn.

<!--en:6a7286e9-->
::: {.slide title="Cách đọc các notebook về sau"}

<!--en:7b48f6d3-->
- `#@save` có nghĩa là đoạn mã đó được đưa vào thư viện tái sử dụng `d2l`.

<!--en:761e50f3-->
- `#@tab` đánh dấu mã nguồn dành riêng cho từng backend gồm MXNet, PyTorch, TensorFlow hoặc JAX.

<!--en:1af7d3e0-->
- Đa số các chương giảng dạy thuật toán; lời nói đầu này giải thích nguồn gốc của những tên hàm và câu lệnh nhập dùng chung đó.
