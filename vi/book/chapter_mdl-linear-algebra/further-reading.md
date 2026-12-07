<!--en:7902ddfd-->
# Đọc thêm

<!--en:45df84d7-->
Mục này kết nối phần đại số tuyến tính được xây dựng trong chương với giải tích số, lý thuyết ma trận ngẫu nhiên và các ứng dụng trong học sâu, tiếp theo là danh sách chọn lọc các giáo trình và khóa học bao quát nội dung cốt lõi của chương. Nếu mối quan tâm chính của bạn là học sâu, hãy bắt đầu với phép chiếu ngẫu nhiên, các bộ giải lặp, ma trận ngẫu nhiên và độ sâu khả huấn luyện, cùng kỹ thuật phác thảo (sketching), sau đó chuyển thẳng tới hai mục cuối về cơ chế chú ý hạng thấp và các bộ tối ưu hóa theo chuẩn phổ. Không có phần nào khác trong cuốn sách phụ thuộc vào mục này.

<!--en:699aefbb-->
## Hình học và ánh xạ tuyến tính

<!--en:73d04265-->
### Tích vô hướng khác: phương pháp hạt nhân

<!--en:82d3bfd8-->
Quy tắc trung bình gần nhất ở :numref:`subsec_mdl-nearest-mean` phân loại một ảnh kiểm thử bằng cách so sánh nó với trung bình của hai lớp thông qua một tích vô hướng duy nhất, điều buộc biên quyết định phải là một siêu phẳng phẳng. Sự đơn giản đó thất bại mỗi khi một lớp có hình dạng cong hoặc tách thành nhiều cụm, chẳng hạn khi phân biệt áo phông với áo sơ mi. Các phương pháp hạt nhân giữ nguyên quy tắc hình học đó và chỉ thay đổi tích vô hướng: ta thay $\mathbf{x}\cdot\mathbf{x}_i$ bằng một hàm đo độ tương đồng $k(\mathbf{x},\mathbf{x}_i)$ tương ứng với một tích vô hướng thực thụ trong một không gian đặc trưng nào khác, có thể vô hạn chiều. Trung bình của mỗi lớp trở thành vector trung bình trong không gian ẩn đó, mỗi mẫu huấn luyện bỏ phiếu với trọng số $k(\mathbf{x},\mathbf{x}_i)$ và biên quyết định thu được có thể uốn cong tự do trong không gian đầu vào ban đầu. Câu hỏi những điểm huấn luyện nào thực sự cần trọng số khác không sẽ dẫn thẳng tới máy vector hỗ trợ (SVM). :citet:`Scholkopf.Smola.2002` mở đầu cuốn sách của mình bằng chính bộ phân loại này và xây dựng toàn bộ lý thuyết phương pháp hạt nhân từ đó.

<!--en:d94e6320-->
### Phép chiếu ngẫu nhiên

<!--en:ce2bf907-->
Ở :numref:`sec_mdl-geometry-linear-algebraic-ops`, ta đã thấy rằng các hướng ngẫu nhiên trong không gian nhiều chiều $\mathbb{R}^d$ gần như trực giao với nhau. Đáng ngạc nhiên là đặc điểm hình học kỳ lạ đó lại cho phép thu nhỏ số chiều của một tập dữ liệu mà hoàn toàn không cần nhìn vào dữ liệu. Bổ đề Johnson–Lindenstrauss :cite:`Johnson.Lindenstrauss.1984` đảm bảo rằng với mọi tập hợp gồm $n$ điểm, phép nhân với một ma trận ngẫu nhiên Gauss được co giãn thích hợp sang không gian $k$ chiều có bậc $\varepsilon^{-2}\log n$ sẽ bảo toàn tất cả $\binom{n}{2}$ khoảng cách từng đôi trong phạm vi hệ số $1\pm\varepsilon$ với xác suất cao. Khác với phân tích thành phần chính (:numref:`subsec_mdl-pca`), phép chiếu ngẫu nhiên hoàn toàn độc lập với dữ liệu, và số chiều đích $k$ thậm chí không phụ thuộc vào số chiều của không gian bao quanh $d$. Do đó, thủ thuật này phát huy hiệu quả rõ nhất khi $d$ lớn hơn rất nhiều so với $\varepsilon^{-2}\log n$. :citet:`Dasgupta.Gupta.2003` đưa ra một phép chứng minh cực kỳ ngắn gọn với các hằng số tường minh, trong khi :citet:`Vershynin.2018` đặt bổ đề này vào bức tranh rộng hơn của lý thuyết tập trung cho các vector ngẫu nhiên.

<!--en:ae60100d-->
### Giải hệ phương trình tuyến tính quy mô lớn

<!--en:2b99d2ca-->
Ở :numref:`subsec_mdl-numerical-issues`, ta đã giải các hệ phương trình tuyến tính bằng phân tích nhân tử LU và nhận xét rằng nghịch đảo của một ma trận thưa cỡ lớn thường là ma trận đặc. Vì sao phép khử Gauss có chọn phần tử trụ từng phần lại hoạt động đáng tin cậy đến vậy trong số học dấu phẩy động, dù vẫn tồn tại những ma trận bệnh lý trong trường hợp xấu nhất? :citet:`Trefethen.Bau.1997` đưa ra lời giải thích sáng tỏ cho khoảng cách giữa trường hợp xấu nhất và tính ổn định thực tế này, còn :citet:`Higham.2002` cung cấp phân tích chuẩn mực về sai số làm tròn.

<!--en:aaacf8de-->
Ở quy mô lớn, các bộ giải ma trận thưa không bao giờ lập tường minh $\mathbf{A}^{-1}$, và thường tránh luôn việc tạo ra các nhân tử LU đặc. Các phương pháp trực tiếp cho ma trận thưa sắp xếp lại thứ tự các ẩn một cách cẩn thận để quá trình khử tạo ra ít phần tử khác không mới nhất có thể. Các phương pháp lặp còn tiến xa hơn một bước và chỉ truy cập ma trận thông qua các tích ma trận–vector $\mathbf{A}\mathbf{x}$, rất giống phép lặp lũy thừa (:numref:`subsec_mdl-power-iteration`). Khi $\mathbf{A}$ đối xứng xác định dương, phương pháp gradient liên hợp của :citet:`Hestenes.Stiefel.1952` thu nhỏ sai số sau $k$ bước ít nhất theo hệ số $2\bigl((\sqrt\kappa-1)/(\sqrt\kappa+1)\bigr)^k$ trong chuẩn cảm sinh bởi $\mathbf{A}$, với $\kappa$ là số điều kiện từ :numref:`subsec_mdl-condition-number`. :citet:`Golub.Van-Loan.1996` trình bày chi tiết phương pháp gradient liên hợp cùng các biến thể họ hàng của nó.

<!--en:e7fb8fcf-->
### Thứ tự co rút và phân rã tensor

<!--en:f7838f1a-->
Ký hiệu `einsum` ở :numref:`subsec_mdl-einsum` chỉ định kết quả toán học của phép co rút nhiều tensor, nhưng để ngỏ thứ tự thực hiện các phép co rút từng cặp. Lựa chọn thứ tự đó có thể tạo ra chênh lệch khổng lồ: với các ma trận kích thước $n\times n$, việc tính $(\mathbf{A}\mathbf{B})\mathbf{x}$ tốn xấp xỉ $n^3$ phép nhân, trong khi $\mathbf{A}(\mathbf{B}\mathbf{x})$ chỉ tốn $2n^2$. Khi có nhiều thừa số tham gia, việc chọn thứ tự rẻ nhất trở thành bài toán tìm kiếm cách đặt dấu ngoặc, được `np.einsum(..., optimize=True)` và gói `opt_einsum` tự động hóa :cite:`Smith.Gray.2018`.

<!--en:efaab0e0-->
Ý tưởng xấp xỉ hạng thấp cũng mở rộng từ ma trận sang các tensor bậc cao hơn, dù đi kèm một rào cản đáng suy ngẫm. Một tensor ba chiều có thể viết thành tổng các tích ngoài hạng một $\mathbf{a}_i\otimes\mathbf{b}_i\otimes\mathbf{c}_i$ (phân rã CP), thành một tensor lõi nhỏ nhân với một ma trận nhân tử dọc theo từng chiều (phân rã Tucker), hoặc thành một chuỗi các tensor lõi ba chiều (chuỗi tensor – tensor train – của :citet:`Oseledets.2011`). Đáng tiếc là nhìn chung không có kết quả nào gọn đẹp như định lý Eckart–Young còn đúng cho tensor: việc xác định hạng CP là bài toán NP-khó, và xấp xỉ tốt nhất ở một hạng CP cho trước thậm chí có thể không tồn tại. Bài tổng quan của :citet:`Kolda.Bader.2009` là tài liệu hướng dẫn chuẩn mực về các phân rã CP, Tucker cùng các thuật toán tương ứng.

<!--en:058d0ee7-->
## Trị riêng và phổ

<!--en:e07275d5-->
### Tính trị riêng trong thực tế

<!--en:192071c2-->
Không tồn tại công thức căn thức cho nghiệm của đa thức tổng quát bậc từ năm trở lên, nên mọi bộ giải trị riêng thực tế đều phải dùng phép lặp. Tệ hơn nữa, không thư viện thực tế nào lập đa thức đặc trưng của :numref:`subsec_mdl-finding-eigenvalues`, bởi nghiệm của đa thức có thể nhạy cảm khủng khiếp trước những sai số làm tròn rất nhỏ ở các hệ số. Thay vào đó, hàm `eig` trước hết áp dụng các phép biến đổi đồng dạng trực giao để đưa ma trận về dạng Hessenberg (bằng không ở mọi vị trí phía dưới đường chéo phụ thứ nhất) với chi phí $O(n^3)$ phép toán. Sau đó nó chạy thuật toán QR có dịch chuyển: phân tích nhân tử $\mathbf{H}-\mu\mathbf{I}=\mathbf{Q}\mathbf{R}$, lập $\mathbf{R}\mathbf{Q}+\mu\mathbf{I}$ rồi lặp lại. Mỗi bước đều là một phép biến đổi đồng dạng nên các trị riêng không bao giờ thay đổi, trong khi các phần tử trên đường chéo phụ co dần về không và đường chéo chính hé lộ toàn bộ phổ (các cặp nghiệm phức liên hợp của ma trận thực hội tụ về các khối đường chéo kích thước $2\times 2$). Đối với ma trận đối xứng, dạng Hessenberg trở thành ma trận ba đường chéo, và `eigh` khai thác cấu trúc đó để tăng tốc đáng kể. :citet:`Trefethen.Bau.1997` suy dẫn thuật toán QR một cách sáng sủa từ phép lặp lũy thừa trên các không gian con, còn :citet:`Golub.Van-Loan.1996` cung cấp đầy đủ các chi tiết kỹ thuật triển khai thực tế.

<!--en:60662639-->
### Giả phổ và định lý ma trận Kreiss

<!--en:4f407776-->
Ở :numref:`subsec_mdl-pseudospectra`, ta đã thấy rằng đối với một ma trận không chuẩn tắc, việc các trị riêng nằm trọn bên trong đĩa đơn vị không ngăn được sự tăng trưởng quá độ rất lớn của $\|\mathbf{A}^k\|_2$. Định lý ma trận Kreiss chuyển trực giác hình ảnh của giả phổ thành một cận định lượng. Định nghĩa hằng số Kreiss là $K(\mathbf{A})=\sup_{|z|>1}(|z|-1)\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2$, định lý kẹp chuẩn lũy thừa trong trường hợp xấu nhất của mọi ma trận kích thước $n\times n$ vào khoảng $K(\mathbf{A})\le\sup_k\|\mathbf{A}^k\|_2\le e\,n\,K(\mathbf{A})$. Bạn có thể chứng minh cận dưới trong một bài tập ở :numref:`sec_mdl-spectra-in-practice`; cận trên đảm bảo rằng một ma trận có các đường giả phổ ôm sát đĩa đơn vị sẽ không thể xảy ra tăng trưởng quá độ không bị chặn. :citet:`Trefethen.Embree.2005` phát triển thấu đáo lý thuyết này, bao gồm cả ứng dụng kinh điển cho dòng chảy chất lưu chuyển sang trạng thái rối ngay cả khi mọi trị riêng tuyến tính hóa đều ổn định chặt.

<!--en:9172f9f3-->
### Thời gian trộn và khe phổ

<!--en:5fbf65b9-->
Trong chuỗi Markov hai trang web ở :numref:`sec_mdl-eigendecompositions`, khoảng cách tới phân phối dừng co lại theo hệ số 4 sau mỗi lần nhấp chuột vì trị riêng thứ hai bằng $1/4$. Một chuỗi Markov tổng quát cần bao nhiêu bước để trộn đều? Đối với một chuỗi thuận nghịch, gọi $\lambda_\star$ là mô-đun lớn nhất trong số tất cả các trị riêng khác $1$. Số bước cần thiết để tiến vào phạm vi khoảng cách biến thiên toàn phần $\varepsilon$ quanh phân phối dừng bị chặn cả trên lẫn dưới bởi các bội số của $1/(1-\lambda_\star)$, trong đó các hằng số phụ thuộc vào $\varepsilon$ và vào xác suất dừng nhỏ nhất. Đối với một chuỗi lười – chuỗi giữ nguyên trạng thái hiện tại với xác suất ít nhất bằng $1/2$ – mọi trị riêng đều không âm, nên $\lambda_\star$ đơn giản là trị riêng thứ hai $\lambda_2$. Khi đó, bất đẳng thức Cheeger liên kết khe phổ $1-\lambda_2$ từ cả hai phía với *độ dẫn* (conductance) của chuỗi, tức lưu lượng xác suất nhỏ nhất thoát ra khỏi bất kỳ tập con nào tính tương đối theo khối lượng dừng của tập con đó. Nói cách khác, bạn có thể đọc trực tiếp tốc độ hội tụ từ các cổ chai của đồ thị. :citet:`Levin.Peres.2017` trình bày lý thuyết này hết sức rõ ràng, song hành cùng các kết quả hội tụ mà :numref:`subsec_mdl-pagerank` trích dẫn từ :citet:`Horn.Johnson.2012`.

<!--en:5b7bc8fd-->
### Ma trận ngẫu nhiên và độ sâu khả huấn luyện

<!--en:8132756a-->
Ở :numref:`subsec_mdl-jacobian-products`, ta đã quan sát thấy bán kính phổ của ma trận Jacobi tại từng tầng riêng lẻ không kiểm soát được hành vi của một tích dài các ma trận Jacobi. Vậy điều gì quyết định liệu một mạng rất sâu có thể huấn luyện được ngay từ bước khởi tạo hay không? :citet:`Saxe.McClelland.Ganguli.2014` giải chính xác động lực học tập của các mạng tuyến tính sâu và chứng minh rằng trọng số khởi tạo trực giao giữ cho thời gian huấn luyện không phụ thuộc vào độ sâu, trong khi trọng số Gauss co giãn khiến việc học chậm dần khi độ sâu tăng lên. Mở rộng phân tích sang các mạng phi tuyến, :citet:`Pennington.Schoenholz.Ganguli.2017` sử dụng lý thuyết xác suất tự do để tính toàn bộ phân phối giá trị suy biến của ma trận Jacobi đầu vào–đầu ra. Họ chỉ ra rằng *đẳng cự động lực* (dynamical isometry), chế độ mà tại đó mọi giá trị suy biến tập trung sát quanh $1$, có thể đạt được với trọng số trực giao và hàm kích hoạt $\tanh$ nhưng không đạt được với ReLU, đồng thời các mạng khởi tạo trong chế độ này huấn luyện nhanh hơn đáng kể ở độ sâu lớn.

<!--en:71964f0e-->
### Phổ của các trọng số đã huấn luyện

<!--en:529080ae-->
Luật Marchenko–Pastur ở :numref:`subsec_mdl-sample-covariance-mp` mô tả phổ giá trị suy biến của một ma trận nhiễu độc lập thuần túy, vốn chính là diện mạo của các ma trận trọng số trong một mạng vừa mới khởi tạo. :citet:`Martin.Mahoney.2021` đối chiếu phổ trọng số của các mạng nơ-ron đã huấn luyện với đường cơ sở ma trận ngẫu nhiên này và nhận thấy quá trình huấn luyện tạo ra cả các điểm ngoại lai tách biệt lẫn một phần đuôi nặng tuân theo luật lũy thừa. Họ diễn giải số mũ phần đuôi đó như dấu ấn của cơ chế tự điều chuẩn ngầm. Tuy sự sai khác này so với luật Marchenko–Pastur xuất hiện nhất quán trên nhiều kiến trúc, việc dùng số mũ phần đuôi để xếp hạng chất lượng mô hình mà không đánh giá trên dữ liệu kiểm thử hiện vẫn dừng ở mức tương quan thực nghiệm hơn là một định lý đã được chứng minh.

<!--en:ca1c595c-->
## Cấu trúc hạng thấp vượt ra ngoài SVD cắt cụt

<!--en:74a64460-->
### Hoàn thiện ma trận và chuẩn hạt nhân

<!--en:89c3f7a7-->
Một ma trận xếp hạng phim có thể chỉ quan sát được vài phần trăm số phần tử, trong khi định lý Eckart–Young (:numref:`subsec_mdl-eckart-young`) lại đòi hỏi phải biết trước toàn bộ ma trận. Bài toán hoàn thiện ma trận bắc cầu qua khoảng trống này bằng cách cực tiểu hóa *chuẩn hạt nhân* $\|\mathbf{Z}\|_*=\sum_i\sigma_i$, đóng vai trò đại diện lồi cho hạng ma trận theo đúng cách chuẩn $\ell_1$ đại diện cho tính thưa của vector, dưới ràng buộc khớp mọi phần tử đã quan sát. :citet:`Candes.Recht.2009` chứng minh rằng bài toán tối ưu lồi này khôi phục chính xác ma trận hạng thấp ẩn bên dưới với xác suất cao từ số phần tử quan sát ngẫu nhiên ít hơn rất nhiều so với $n^2$, miễn là các vector suy biến của nó trải đều trên các tọa độ thay vì dồn vào một vài đỉnh nhọn. Thuật toán Soft-Impute :cite:`Mazumder.Hastie.Tibshirani.2010` giải phiên bản có phạt của bài toán này bằng cách luân phiên bước điền khuyết với bước cắt ngưỡng mềm trên các giá trị suy biến.

<!--en:b8f801e1-->
### Phân rã CUR và kỹ thuật phác thảo

<!--en:a57c7e9f-->
Tuy SVD cắt cụt tối ưu về sai số xấp xỉ, các vector suy biến của nó lại trộn lẫn toàn bộ các hàng và các cột với nhau khiến chúng rất khó diễn giải, đồng thời việc tính SVD đầy đủ của ma trận kích thước $m\times n$ tốn $O(mn\min(m,n))$ phép toán. Ngược lại, phân rã CUR xây dựng xấp xỉ từ chính các cột thực tế $\mathbf{C}$ và các hàng thực tế $\mathbf{R}$ của ma trận dữ liệu, nối với nhau qua một ma trận lõi nhỏ $\mathbf{U}$. Ở :numref:`subsec_mdl-eckart-young`, ta đã thấy chiến lược ngây thơ chọn các cột có chuẩn lớn nhất thua kém nặng nề so với SVD cắt cụt. :citet:`Mahoney.Drineas.2009` chỉ ra cách khắc phục: lấy mẫu các cột và hàng theo *điểm đòn bẩy* (leverage score), tức bình phương độ dài hình chiếu của chúng lên các vector suy biến hàng đầu, sẽ đạt sai số chỉ cách cận Eckart–Young một hệ số hằng nhỏ với xác suất cao.

<!--en:b110febd-->
Rộng hơn, thuật toán tìm miền giá trị ngẫu nhiên hóa ở :numref:`subsec_mdl-spectrum-control` :cite:`Halko.Martinsson.Tropp.2011` là một ví dụ của *phác thảo*: nhân một ma trận lớn với một ma trận ngẫu nhiên mảnh rồi giải bài toán trên bản phác thảo nhỏ hơn nhiều đó. :citet:`Woodruff.2014` tổng quan cách cùng ý tưởng này tăng tốc bài toán bình phương tối thiểu và hồi quy, trả về nghiệm nằm trong hệ số $1+\varepsilon$ so với nghiệm tối ưu từ một bản phác thảo có số hàng ít hơn hẳn tập dữ liệu gốc.

<!--en:660c6dd9-->
### Biến thể bộ thích nghi

<!--en:7c0a009a-->
LoRA (:numref:`subsec_mdl-low-rank-updates`) khởi tạo lượng cập nhật hạng thấp $\mathbf{B}\mathbf{A}$ với $\mathbf{B}=\mathbf{0}$ và $\mathbf{A}$ ngẫu nhiên, nghĩa là những bước gradient đầu tiên chỉ nhìn thấy đầu vào qua một không gian con ngẫu nhiên $k$ chiều không liên quan gì tới trọng số tiền huấn luyện. Nhiều biến thể điều chỉnh cách khởi tạo hoặc cách tham số hóa này theo những hướng rất đơn giản. PiSSA :cite:`Meng.Wang.Zhang.2024` khởi tạo $\mathbf{B}\mathbf{A}$ bằng SVD cắt cụt hạng $k$ của trọng số tiền huấn luyện rồi đóng băng phần dư, nhờ vậy quá trình tinh chỉnh lập tức thích nghi theo các hướng chính của ma trận gốc. DoRA :cite:`Liu.Wang.Yin.ea.2024` tách mỗi cột trọng số thành độ lớn vô hướng và hướng đơn vị, huấn luyện trực tiếp các độ lớn và chỉ áp dụng cập nhật hạng thấp lên các hướng.

<!--en:c20051e6-->
### Cấu trúc hạng thấp trong cơ chế chú ý

<!--en:b677cf9a-->
Cơ chế tự chú ý trên một chuỗi gồm $n$ token tạo ra một ma trận điểm số kích thước $n\times n$, và nhiều kiến trúc hiệu quả trong các chương về chú ý thay thế ma trận đó hoặc bộ nhớ đệm khóa–giá trị của nó bằng một phân tích nhân tử hạng thấp. Chú ý tuyến tính (:numref:`sec_windowed-linear-attention`) biểu diễn điểm chú ý dưới dạng tích vô hướng đặc trưng $\phi(\mathbf{q})\cdot\phi(\mathbf{k})$, qua đó chặn hạng của ma trận điểm số bởi số chiều đặc trưng. Chú ý tiềm ẩn đa đầu (:numref:`subsec_kv-cache-low-rank`) :cite:`DeepSeek-AI.2024` nén bộ nhớ đệm bằng cách chỉ lưu một vector tiềm ẩn số chiều thấp duy nhất cho mỗi token thay vì lưu khóa và giá trị riêng cho từng đầu chú ý. Linformer :cite:`Wang.Li.Khabsa.ea.2020` xuất phát từ quan sát thực nghiệm rằng các ma trận chú ý đã huấn luyện có các giá trị suy biến suy giảm nhanh, từ đó chiếu các khóa và giá trị dọc theo chiều độ dài chuỗi xuống một độ dài cố định.

<!--en:89b36b62-->
### Hướng giảm dốc nhất dưới các chuẩn khác

<!--en:48a7c0f1-->
Ở :numref:`subsec_mdl-orthogonalized-updates`, ta đã tính nhân tử cực $\mathbf{U}\mathbf{V}^\top$ của một ma trận gradient. Về mặt hình học, ma trận này chính là hướng giảm dốc nhất khi cỡ bước được đo bằng chuẩn phổ thay vì chuẩn Euclid. :citet:`Bernstein.Newhouse.2024` biến nhận xét đó thành một lăng kính thống nhất cho các bộ tối ưu hóa trong học sâu: khi tắt trung bình trượt, Adam thu gọn về hạ theo dấu (tức hạ dốc nhất dưới chuẩn $\ell_\infty$), còn Shampoo thu gọn về hạ dốc nhất dưới chuẩn phổ. Dưới góc nhìn này, việc chọn đúng chuẩn cho mỗi tầng là quyết định thiết kế cốt lõi, còn quy tắc cập nhật sẽ tự động suy ra từ đó. Bộ tối ưu hóa theo chuẩn phổ xây dựng trên ý tưởng này được phát triển ở :numref:`sec_muon`.

<!--en:4bf0c8ae-->
## Sách, khóa học và bài giảng

<!--en:f3e47eb0-->
**Sách**

<!--en:da56012a-->
- [Mathematics for Machine Learning](https://mml-book.github.io/) của Deisenroth, Faisal và Ong: giáo trình miễn phí mà các Chương 2 (Đại số tuyến tính), 3 (Hình học giải tích) và 4 (Phân rã ma trận) bao quát nội dung của chương này dưới góc nhìn học máy.

<!--en:b9fd7f74-->
- [Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares](https://web.stanford.edu/~boyd/vmls/) của Boyd và Vandenberghe: sách miễn phí kèm slide và mã nguồn được tổ chức xoay quanh bình phương tối thiểu và dữ liệu, kết hợp rất ăn ý với :numref:`sec_mdl-geometry-linear-algebraic-ops` và :numref:`sec_mdl-svd-low-rank`.

<!--en:8a9663f0-->
- [Introduction to Linear Algebra, 6th ed.](https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html) và [Linear Algebra and Learning from Data](https://math.mit.edu/~gs/learningfromdata/) của Gilbert Strang: cuốn nhập môn kinh điển được xây dựng quanh góc nhìn theo cột cùng bốn không gian con cơ bản, và cuốn sách đồng hành đặt trọng tâm vào SVD cho phân tích dữ liệu và tối ưu hóa.

<!--en:1bdf237e-->
- [Linear Algebra Done Right, 4th ed.](https://linear.axler.net/) của Sheldon Axler: giáo trình miễn phí trình bày về trị riêng, toán tử và định lý phổ mà không dựa vào định thức (:numref:`sec_mdl-eigendecompositions`).

<!--en:0fc9888a-->
- [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html) của Trefethen và Bau: tài liệu dễ tiếp cận về tính điều kiện, độ ổn định, phân tích QR và các thuật toán dấu phẩy động đứng sau `solve`, `eig` và `svd`.

<!--en:6eeb657c-->
**Khóa học và tài liệu hướng dẫn**

<!--en:ab5ecc55-->
- [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) và [MIT 18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) của Gilbert Strang: các khóa bài giảng trọn vẹn kèm ghi chú và bộ bài tập.

<!--en:72749a6f-->
- [Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) của 3Blue1Brown và [Singular Value Decomposition](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv) của Steve Brunton: chuỗi bài giảng trực quan về ánh xạ tuyến tính, định thức, vector riêng và phân tích SVD.

<!--en:f2a84ae3-->
- [Linear Algebra Review and Reference](https://cs229.stanford.edu/section/cs229-linalg.pdf) của Kolter và Do (Stanford CS229) cùng [Immersive Linear Algebra](http://immersivemath.com/ila/index.html) của Ström, Åström và Akenine-Möller.

<!--en:161de105-->
[Thảo luận](https://d2l.discourse.group/t/36856)
