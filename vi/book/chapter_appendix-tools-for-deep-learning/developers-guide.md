<!--en:5079c8f0-->
# Hướng dẫn đóng góp

<!--en:0353d411-->
Đến thời điểm này hẳn bạn đã chạy nhiều notebook của cuốn sách, và có thể đã bắt gặp một câu văn gây khó hiểu, một chỉ số dưới bị đảo vị trí trong phương trình, hay một ô mã bị lỗi với phiên bản thư viện mới hơn. Bản sửa lỗi cần xuất hiện ở mọi nơi đoạn văn hoặc đoạn mã đó góp mặt: trên trang web, trong bản PDF, trong notebook của mọi framework và trên trang chiếu trích dẫn cùng ô mã ấy. Làm thế nào một chỉnh sửa chỉ một dòng có thể lan tới tất cả những nơi đó, và làm sao ta biết chắc nó không làm hỏng thứ gì khác?

<!--en:43ed6569-->
Cuốn sách được duy trì theo đúng cách phát triển phần mềm mã nguồn mở. Mỗi trang bắt nguồn từ một tệp Markdown duy nhất được quản lý phiên bản, hệ thống dựng (build) sinh ra toàn bộ các sản phẩm còn lại từ những tệp nguồn này, và một thay đổi sẵn sàng để rà soát ngay khi các notebook bị ảnh hưởng thực thi thành công và trang web kết xuất trơn tru. Mục này mô tả hệ thống dựng, quy trình Git để đề xuất thay đổi, việc sử dụng tùy chọn các tác nhân lập trình và các bước kiểm tra mà mỗi thay đổi phải vượt qua. Những vấn đề tương tự cũng xuất hiện trong bất kỳ kho mã học máy nào có tài liệu phải chạy được.

<!--en:17cc5f72-->
## Hệ thống dựng

<!--en:cce63472-->
### Một nguồn duy nhất, nhiều sản phẩm đầu ra

<!--en:10692b44-->
Mỗi mục được lưu trong một tệp Markdown duy nhất; tệp của mục này là `chapter_appendix-tools-for-deep-learning/developers-guide.md`. Hệ thống dựng sinh ra mọi thứ còn lại từ các tệp nguồn đó:

<!--en:0f3d901b-->
Thiết kế này dẫn tới ba hệ quả thực tiễn:

<!--en:331e41ed-->
* **Không bao giờ sửa trực tiếp các tệp được sinh tự động.** Mọi chỉnh sửa trên tệp `.qmd` hay `.ipynb` sẽ bị xóa sạch ở lần dựng kế tiếp. Hãy sửa tệp nguồn `.md` rồi sinh lại.

<!--en:1d67e654-->
* **Các thẻ framework cùng nằm trong một tệp.** Một khối mã gắn thẻ `%%tab pytorch` chỉ xuất hiện ở góc nhìn PyTorch; một khối Python không gắn thẻ xuất hiện trong mọi notebook của tệp đó. Mỗi tệp sinh ra một notebook cho từng framework có ít nhất một khối mã được gắn thẻ tương ứng, còn tệp không có khối gắn thẻ nào chỉ sinh ra notebook PyTorch. Như vậy, một tệp nguồn có thể sinh tối đa bốn notebook và cả bốn đều phải chạy được. Các chương thuộc các phần Cơ bản, Mô hình ảnh, Toán cho học sâu và Công cụ cho học sâu hỗ trợ đủ cả bốn framework; các chương thuộc phần Chủ đề nâng cao hỗ trợ PyTorch và JAX (riêng :numref:`chap_reinforcement_learning` dùng PyTorch), còn phần Mô hình ngôn ngữ dùng PyTorch.

<!--en:acc22337-->
* **Định danh ô mã luôn ổn định.** Mỗi khối Python mang một mã định danh cố định (do `tools/add_cell_ids.py` gán) để trang chiếu, kết quả thực thi đã lưu và các góc nhìn theo framework có thể tham chiếu tới đúng ô mã đó bất chấp việc đổi tên hay di chuyển.

<!--en:623cbf02-->
Tệp nguồn được viết bằng Markdown thay vì notebook là để phục vụ quản lý phiên bản. Tệp `.ipynb` là JSON trộn lẫn mã nguồn, kết quả đầu ra, bộ đếm lượt chạy và siêu dữ liệu của trình soạn thảo, nên chỉ sửa một từ rồi chạy lại cũng làm thay đổi hàng loạt dòng ngoài từ đó; bản so sánh khác biệt (diff) trên Markdown chỉ hiển thị đúng phần văn bản và mã nguồn đã đổi. Kết quả thực thi được lưu tách riêng và chỉ ghi nhận lại khi đoạn mã tạo ra chúng, mã thư viện mà đoạn mã đó gọi, hoặc phiên bản framework thay đổi.

<!--en:b0b597d1-->
Thư viện `d2l` mà bạn nhập (import) xuyên suốt cuốn sách cũng được sinh theo cùng một cách. Lệnh `make lib` trích xuất mọi khối mã có đánh dấu `#@save` vào các mô-đun theo từng framework gồm `d2l/torch.py`, `d2l/tensorflow.py`, `d2l/jax.py` và `d2l/mxnet.py`. Một bản sửa lỗi ngay tại mục giảng dạy hàm đó sẽ tự động lan tới mọi chương về sau sau khi dựng lại; đó là lý do đầu mỗi tệp đều có dòng cảnh báo không được sửa trực tiếp. Các notebook Colab và Kaggle trong :numref:`sec_hosted_notebooks` cũng được sinh tự động sang một nhánh riêng tên là `notebooks`, luôn được dựng lại từ tệp nguồn và không bao giờ chỉnh sửa thủ công.

<!--en:0548b902-->
### Cấu trúc thư mục kho mã

<!--en:6e9cc751-->
Cấp cao nhất của kho mã chứa các tệp nguồn, các điểm vào của hệ thống dựng và tài liệu giải thích chúng:

<!--en:a4a45156-->
Ngay sau khi sao chép kho mã mới về máy, lệnh `./bootstrap.sh` sẽ cài đặt Git LFS – nơi lưu trữ hình ảnh của các kết quả đầu ra đã lưu trong kho – tải các hình ảnh đó về và tạo môi trường `.venv-build` chứa Quarto. Sau bước đó, `make html` kết xuất toàn bộ trang web từ các kết quả đã lưu sẵn ngay trên một máy tính xách tay không có GPU; việc thực thi notebook là một bước tách biệt. Tệp Makefile yêu cầu GNU Make 4.3 trở lên; trên macOS công cụ này cần cài đặt bổ sung (chẳng hạn `gmake` từ MacPorts). Lệnh `make help` liệt kê các mục tiêu dựng và tệp `docs/build-system.md` giải thích chi tiết từng mục tiêu.

<!--en:e0cc17a7-->
## Cơ bản về Git

<!--en:b236ea35-->
Mọi thay đổi đối với cuốn sách đều đi qua một bản ghi nhận (commit) Git trên một nhánh thuộc bản sao kho mã của riêng bạn. Nếu bạn đã dùng Git hằng ngày, có thể bỏ qua mục này. Trước tiên, hãy tạo bản sao đó: nhấp vào **Fork** trên [trang kho mã](https://github.com/smolix/d2l-neu), sau đó sao chép bản fork về máy và tạo một nhánh mới cho thay đổi của bạn:

<!--en:3ba5a521-->
Hãy chỉnh sửa tệp nguồn `.md`, rồi ghi nhận và đẩy thay đổi lên:

<!--en:85f8e70e-->
GitHub sẽ gợi ý mở một *yêu cầu kéo* (pull request): nhánh của bạn được đề xuất gộp vào nhánh chính kèm bản so sánh khác biệt để những người duy trì dự án rà soát và nhận xét. ([Công cụ dòng lệnh `gh`](https://cli.github.com/) cũng làm điều tương tự với lệnh `gh pr create`.) Các yêu cầu kéo nhỏ, tập trung vào một vấn đề luôn dễ rà soát hơn nhiều so với những thay đổi trải dài qua nhiều chương.

<!--en:0c45ff19-->
## Tác nhân lập trình

<!--en:16e4fa6a-->
Tác nhân lập trình (coding agent) là một mô hình ngôn ngữ có khả năng đọc kho mã, chỉnh sửa tệp và chạy lệnh. Nó hữu ích cho các công việc có phạm vi rõ ràng: tìm nơi một hàm được định nghĩa, lan truyền một thay đổi cơ học qua các biến thể framework, hoặc chạy các bài kiểm tra và đọc thông báo lỗi. Sử dụng tác nhân lập trình là hoàn toàn tùy chọn, và mọi chỉnh sửa do nó tạo ra đều cần được rà soát kỹ lưỡng như của bất kỳ người đóng góp nào khác. Ba đặc điểm của kho mã này giúp sự hỗ trợ đó trở nên thiết thực:

<!--en:26578e40-->
* **Hệ thống dựng được tư liệu hóa rõ ràng.** `CLAUDE.md` và thư mục `docs/` chỉ dẫn cho tác nhân cách sinh lại, thực thi và kết xuất các sản phẩm đầu ra. Chính bộ hướng dẫn ấy cũng phục vụ người đóng góp trực tiếp.

<!--en:edfc3c28-->
* **Khâu kiểm chứng có thể thực thi trực tiếp.** Một chỉnh sửa chỉ được coi là đạt khi notebook chạy trơn tru từ đầu đến cuối trên mọi framework mà nó hỗ trợ, bước kiểm toán các kết quả đầu ra đã lưu báo đạt và trang web kết xuất thành công. Tác nhân có thể tự chạy vòng lặp chỉnh sửa, sinh lại, thực thi và đọc lỗi, nhưng người đóng góp phải rà soát cả bản so sánh khác biệt cuối cùng lẫn bằng chứng từ các bước kiểm tra.

<!--en:e2dcd934-->
* **Những phần việc tẻ nhạt đều mang tính cơ học.** Giữ các bản lập trình trên từng framework đồng bộ với nhau, kiểm tra mọi tham chiếu `:numref:` đều trỏ tới nhãn hợp lệ và sinh lại hình vẽ là những tác vụ trải trên nhiều tệp mà tác nhân có thể thực hiện nhanh chóng để con người rà soát.

<!--en:20b47049-->
Một yêu cầu hiệu quả cần nêu rõ nội dung thay đổi lẫn cách kiểm chứng, chẳng hạn: "hình đường đồng mức trong mục động lượng ghi sai nhãn trục; hãy sửa tệp nguồn và chạy lại các notebook bị ảnh hưởng." Khi rà soát, hãy cảnh giác với hai kiểu lỗi quen thuộc. Thứ nhất, tác nhân có thể sửa nhầm vào tệp được sinh tự động giống như người mới làm quen, trừ khi tài liệu dự án cảnh báo rõ (tài liệu của chúng ta đã có cảnh báo này). Thứ hai, khi được yêu cầu làm cho một bài kiểm tra đang lỗi chuyển sang đạt, tác nhân có thể làm yếu bài kiểm tra hoặc đơn giản hóa đoạn mã thay vì sửa tận gốc nguyên nhân: notebook chạy lại được nhưng không còn truyền tải đúng ý sư phạm ban đầu.

<!--en:c46fde9e-->
## Gửi thay đổi

<!--en:c529b02d-->
Đóng góp có thể trải từ một chỉnh sửa nhỏ một dòng cho tới mã nguồn mới, và các bước kiểm tra cũng mở rộng tương ứng theo quy mô thay đổi. Một bản sửa lỗi một dòng thậm chí không cần sao chép kho mã về máy cục bộ: hãy mở tệp nguồn trên GitHub và nhấn nút chỉnh sửa (biểu tượng cây bút chì). GitHub sẽ đề nghị fork kho mã, rồi sau khi bạn sửa xong sẽ dẫn dắt từ bước ghi nhận commit cho tới lúc mở yêu cầu kéo ngay trong trình duyệt.

<!--en:9c99139a-->
Đối với các thay đổi về mã nguồn và nội dung, hãy sao chép kho mã về máy, tạo nhánh mới và chỉnh sửa tệp nguồn `.md`. Kiểm tra tệp vừa sửa bằng `tools/lint_source.py` để bắt lỗi mất cân xứng các dấu thẻ tab và trang chiếu, trùng mã định danh ô, hoặc nhãn phương trình không gắn được vào công thức; khi thêm cờ `--corpus`, công cụ còn kiểm tra mọi tham chiếu chéo đều trỏ tới nhãn tồn tại. Sau đó, hãy chạy lại mọi notebook chịu ảnh hưởng của chỉnh sửa, chép kết quả đầu ra vào kho lưu trữ đã ghi nhận và kết xuất trang web:

<!--en:da142d4a-->
Nếu bạn sửa đoạn mã có gắn `#@save`, hãy dựng lại thư viện bằng `make lib` trước khi chạy bất kỳ notebook nào. Khi đó, các notebook ở những mục khác có sử dụng ký hiệu vừa sửa cũng trở nên lỗi thời, và `make audit-outputs` sẽ liệt kê đầy đủ chúng. Máy tính xách tay không có GPU không thể chạy lại các notebook đòi hỏi GPU; `make html` chỉ phát cảnh báo về những notebook như vậy thay vì dừng hẳn, và trong yêu cầu kéo bạn nên nêu rõ các notebook vẫn cần chạy lại trên GPU. Phần văn bản mới tuân theo `docs/writing-guide.md`, còn mã nguồn mới tuân theo `docs/code-guide.md`.

<!--en:b2c56cd5-->
Nếu bạn thích sửa trực tiếp trên giao diện notebook hơn là Markdown thô, tiện ích mở rộng VS Code trong thư mục `.vscode-extension/` (tệp README đi kèm hướng dẫn cách dựng và cài đặt) sẽ mở notebook được sinh ra của mục hiện tại với kernel phù hợp được chọn sẵn, chuyển đổi qua lại giữa các góc nhìn framework, xem trước trực tiếp bộ trang chiếu, đồng thời chạy lại và ghi nhận kết quả notebook chỉ bằng một lệnh. Tiện ích này ghi ngược mọi chỉnh sửa thực hiện trong notebook về lại tệp nguồn Markdown, nhờ vậy tệp sinh tự động không bao giờ trở thành đối tượng bị bạn sửa trực tiếp. Lệnh `make kernels` đăng ký các kernel Jupyter mà tiện ích này sử dụng.

<!--en:41d3348a-->
Dù đi theo con đường nào, một thay đổi chỉ thực sự sẵn sàng khi nó chạy sạch sẽ từ trạng thái mới trên mọi framework liên quan, và khi thứ được sửa là tệp nguồn chứ không bao giờ là tệp sinh tự động.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:8828a6c8-->
Một tệp nguồn Markdown duy nhất cho mỗi mục sinh ra trang web, bản PDF, các notebook theo từng framework, trang chiếu và gói thư viện `d2l`, trong khi kết quả thực thi được quản lý phiên bản tách riêng và các tệp sinh tự động không bao giờ được sửa thủ công. Giữ văn bản cùng mã nguồn ở dạng Markdown thuần túy mang lại các bản so sánh khác biệt Git sạch sẽ tới từng dòng, giúp một cuốn sách hơn 600 notebook vẫn dễ dàng rà soát và bảo trì. Mọi đóng góp đều đi theo cùng một vòng lặp: fork kho mã, tạo nhánh tập trung, sửa tệp nguồn `.md`, kiểm chứng bằng công cụ kiểm tra cú pháp, chạy lại các notebook bị ảnh hưởng, ghi nhận kết quả đầu ra rồi kết xuất thử, và cuối cùng mở một yêu cầu kéo gọn nhẹ. Nhờ các quy tắc dựng được tư liệu hóa rõ ràng và khâu kiểm chứng có thể thực thi tự động, các tác nhân lập trình có thể gánh vác phần lớn công việc cơ học đa framework trong khi người đóng góp rà soát và chịu trách nhiệm cho kết quả cuối cùng.

<!--en:2294243a-->
## Bài tập

<!--en:aef59e43-->
1. **Thẻ framework.** Một tệp nguồn chứa đúng năm khối mã theo thứ tự sau: (1) khối gắn thẻ `%%tab pytorch` chạy `import torch` và `x = torch.arange(6.0)`; (2) khối gắn thẻ `%%tab jax` chạy `import jax.numpy as jnp` và `x = jnp.arange(6.0)`; (3) khối không gắn thẻ `y = x * 2`; (4) khối gắn thẻ `%%tab pytorch` chạy `x[0] = 10.0`; (5) khối không gắn thẻ `print(y.sum(), x.sum())`.
    1. Hệ thống dựng sinh ra những notebook nào từ tệp này, mỗi notebook chứa những khối nào và in ra kết quả gì?
    1. Một người đóng góp xóa thẻ của khối (4) để mọi framework đều chạy khối đó. Notebook nào bây giờ bị lỗi và báo lỗi gì? Hãy thay khối (4) bằng các khối có gắn thẻ phù hợp để cả hai notebook in ra cùng một giá trị.
    1. Bạn sửa khối (3) trong notebook PyTorch được sinh ra và tiện ích mở rộng VS Code ghi chỉnh sửa đó ngược về tệp nguồn. Chỉnh sửa này làm thay đổi những notebook nào, và bạn phải chạy lại những notebook nào trước khi gửi thay đổi?
   :exlabel:`ex_developers-guide-framework-tabs`

<!--en:80709989-->
1. **Kết quả đầu ra lỗi thời.** Kho lưu trữ đã commit giữ kết quả đầu ra của từng notebook trong `outputs/<fw>/<chapter>/<stem>.json`, sắp theo mã định danh của ô mã tạo ra chúng. Kèm theo mỗi đầu ra là một dấu vân tay: mã băm của đoạn mã trong ô đó cùng mọi ô mã đứng trước nó trong notebook, sau khi đã cắt bỏ khoảng trắng thừa ở cuối mỗi dòng. Cho toàn bộ notebook, hệ thống còn lưu phiên bản framework đã cài đặt sau khi lược bỏ nhãn bản dựng cục bộ (`torch==2.11.0`, chứ không phải `torch==2.11.0+cu128`) cùng mã băm của các khối thư viện thuộc mọi ký hiệu `d2l.X` được mã nguồn của mục đó nhắc tới, kéo theo cả các khối mà những ký hiệu ấy lần lượt gọi tới. Một kết quả đầu ra bị coi là lỗi thời khi một trong các giá trị trên không còn khớp với mã nguồn và môi trường hiện tại. Công cụ kiểm toán `tools/audit_outputs.py` – được `make html` chạy trước khi kết xuất trang web – báo cảnh báo đối với hình ảnh lỗi thời và dừng quá trình dựng ngay khi gặp đầu ra văn bản lỗi thời, trừ trường hợp notebook cần nhiều GPU hơn số GPU máy chủ hiện có.
    1. Một mục có mười ô mã và mọi biến thể framework của mục đó đều gọi `d2l.Trainer`. Những kết quả đầu ra nào, trên những framework nào, sẽ bị đánh dấu lỗi thời sau từng chỉnh sửa dưới đây: (i) sửa lỗi chính tả trong một đoạn văn; (ii) sửa lỗi chính tả trong dòng chú thích của ô mã thứ ba (ô không gắn thẻ tab); (iii) xóa khoảng trắng thừa cuối dòng ở mọi dòng; (iv) đổi chỗ ô mã thứ năm và ô mã thứ sáu; (v) sửa chuỗi tài liệu của một phương thức thuộc `Trainer` trong một ô `#@save` không gắn thẻ ở mục khác; (vi) nâng cấp PyTorch từ 2.11.0 lên 2.12.0; (vii) cài đặt PyTorch 2.11.0 từ bản dựng CPU cho macOS thay vì bản dựng CUDA cho Linux?
    1. Những đánh dấu lỗi thời nào ở câu (a) gắn cờ cả những kết quả đầu ra chắc chắn không thể thay đổi? Thay đổi thực sự nào của đầu ra lại lọt qua được ở trường hợp (vii)? Vì sao bộ quy tắc chấp nhận cả hai loại sai sót đó?
    1. Vì sao hệ thống dựng không định nghĩa đầu ra lỗi thời bằng cách chạy mới rồi kiểm tra xem kết quả in ra có khác với đầu ra đã lưu hay không?
   :exlabel:`ex_developers-guide-stale-outputs`

<!--en:24a21b14-->
1. [code] **Định nghĩa trùng lặp.** Lệnh `make lib` thu thập các khối `#@save` của tất cả các mục theo thứ tự xuất hiện trong sách. Khi nhiều khối cùng định nghĩa một hàm hoặc phương thức, thư viện chỉ giữ lại một bản duy nhất. Phương thức `Trainer.prepare_batch` được định nghĩa trong ô không gắn thẻ `#linear-regression-scratch-training-1` của :numref:`sec_oo-design` (chạy trên mọi framework), rồi được định nghĩa lại kèm hỗ trợ thiết bị trong các biến thể framework của ô `#gpus-devices-memory-the-trainer-now-with-devices-1` thuộc :numref:`sec_use_gpu`.
    1. Hãy thêm một dòng chú thích vào phần thân của định nghĩa không gắn thẻ và vào biến thể PyTorch của định nghĩa có hỗ trợ thiết bị, chạy `make lib`, rồi tìm cả hai dòng chú thích trong `d2l/torch.py`. Dòng chú thích nào xuất hiện, và điều này cho thấy quy tắc gì?
    1. `d2l.Trainer.prepare_batch` mang định nghĩa nào khi notebook PyTorch của :numref:`sec_oo-design` mới bắt đầu chạy, và mang định nghĩa nào sau khi ô `#linear-regression-scratch-training-1` của nó thực thi xong?
    1. Vì sao hệ thống dựng giữ lại định nghĩa cuối cùng thay vì định nghĩa đầu tiên?
    1. Một người đóng góp sửa `prepare_batch` bản PyTorch có hỗ trợ thiết bị để chuyển thêm mọi batch sang số thực dấu phẩy động 16-bit. Các notebook PyTorch của những mục nào có thể in ra kết quả khác trước: các mục đứng trước :numref:`sec_use_gpu` theo thứ tự sách, các mục đứng sau nó, hay cả hai?
   :exlabel:`ex_developers-guide-duplicate-definitions`

<!--en:08633609-->
1. [extended] **Tính lỗi thời theo luồng dữ liệu.** ●● Dấu vân tay ở bài tập :exref:`ex_developers-guide-stale-outputs` đánh dấu lỗi thời mọi ô tính từ ô đầu tiên được chỉnh sửa trở đi. Ngược lại, quy tắc luồng dữ liệu chỉ đánh dấu những ô có đọc – trực tiếp hoặc gián tiếp qua các ô trung gian – một tên biến do ô vừa sửa gán giá trị. Bộ phát hiện ở bài tập :exref:`ex_interactive-development-use-before-define` của :numref:`sec_interactive_development` đã trích xuất sẵn tập tên biến mà mỗi ô gán và đọc.
    1. Hãy sinh các notebook PyTorch bằng `make notebooks-pytorch` và trích xuất cho từng ô mã các tên biến mà nó gán và đọc. Ứng với mỗi thao tác sửa một ô đơn lẻ, hãy xác định tập các ô bị quy tắc luồng dữ liệu đánh dấu lỗi thời và tập các ô buộc phải chạy để tính lại chúng (bao gồm mọi ô đứng trước mà một ô lỗi thời phụ thuộc vào). Hãy báo cáo theo từng chương tỷ lệ trung bình số ô bị đánh dấu lỗi thời và tỷ lệ trung bình số ô phải chạy dưới cả hai quy tắc.
    1. Hãy tìm trong sách những ô mã mà việc chỉnh sửa chúng làm thay đổi kết quả đầu ra ở các ô phía sau dù không hề gán bất kỳ tên biến nào được các ô phía sau đọc, chẳng hạn thông qua trạng thái của bộ sinh số ngẫu nhiên. Các notebook trong sách còn sử dụng những kênh tác động ngầm nào khác thuộc loại này?
    1. :citet:`Macke.Gong.Lee.ea.2021` ghi lại các quan hệ phụ thuộc như vậy ngay trong lúc notebook chạy thay vì đọc tĩnh từ mã nguồn. Những kênh nào ở câu (b) mà bộ theo dõi lúc chạy có thể quan sát được, và những kênh nào vẫn vô hình trước nó?
    1. Bạn có thay thế quy tắc tiền tố của hệ thống dựng bằng quy tắc luồng dữ liệu của mình không? Hãy lập luận dựa trên mức tiết kiệm ở câu (a) và các trường hợp bỏ sót ở câu (b).
   :exlabel:`ex_developers-guide-dataflow-staleness`

<!--en:86ef2f57-->
1. [code] **Tìm kiếm nhị phân có nhiễu.** ●● Lệnh `git bisect` tìm commit đã đưa lỗi vào mã nguồn bằng tìm kiếm nhị phân: nó chuyển tới commit nằm giữa một commit đã biết là tốt và một commit đã biết là hỏng, rồi chạy kiểm thử tại đó để thu hẹp một nửa khoảng tìm kiếm. Tuy nhiên, bài kiểm thử có huấn luyện mô hình thường mang nhiễu ngẫu nhiên. Giả sử điều kiện kiểm tra "độ chính xác kiểm định đạt ít nhất 0.9" của một notebook vượt qua với xác suất $p = 0.9$ trên mọi commit đứng trước commit hỏng đầu tiên $k$, và vượt qua với xác suất $q = 0.3$ tại $k$ cùng mọi commit về sau, độc lập giữa các lần chạy. Biết commit 0 chắc chắn tốt, commit 64 chắc chắn hỏng và $k$ phân phối đều trên $\{1, \ldots, 64\}$.
    1. Nếu mỗi bước kiểm thử chỉ chạy đúng một lần, xác suất `git bisect` chỉ ra đúng $k$ là bao nhiêu?
    1. Hãy lặp lại mỗi bước kiểm thử $m$ lần và kết luận commit là tốt khi số lần vượt qua đạt tới một ngưỡng nhất định. Hãy tìm giá trị $m$ nhỏ nhất cùng ngưỡng đi kèm sao cho xác suất chỉ sai commit không vượt quá 5%. Toàn bộ quá trình tìm kiếm tốn bao nhiêu lần chạy?
    1. Thuật toán chia đôi xác suất duy trì một phân phối hậu nghiệm trên vị trí lỗi, chọn kiểm thử tại trung vị của phân phối đó và cập nhật hậu nghiệm bằng quy tắc Bayes sau mỗi lần chạy :cite:`Frazier.Henderson.Waeber.2019`. Hãy mô phỏng thuật toán này với phân phối hậu nghiệm trên $k$ và hàm hợp lý cho bởi $p$ và $q$ cho tới khi hậu nghiệm tập trung ít nhất 0.95 xác suất vào một commit duy nhất. Vì sao việc luôn kiểm thử tại trung vị có thể ngừng tiến triển trên một tập rời rạc các commit? Hãy điều chỉnh cách chọn commit kiểm thử để khắc phục hiện tượng đó, rồi so sánh số lần chạy trung bình và tỷ lệ sai với câu (b).
    1. Hãy coi mỗi lần chạy như một kênh truyền tin từ $\{\text{good}, \text{bad}\}$ sang $\{\text{pass}, \text{fail}\}$ và tính dung lượng kênh $C = \max_{p(x)} I(X; Y)$, tức thông tin tương hỗ lớn nhất giữa đầu vào và đầu ra trên mọi phân phối đầu vào (:numref:`sec_mdl-mutual-information`). Mỗi lần chạy tiết lộ tối đa $C$ bit thông tin về $k$, ngay cả khi các phép thử được chọn thích nghi. Bất đẳng thức Fano khẳng định rằng mọi ước lượng $\hat k$ tính từ các lần chạy với xác suất sai $P_e = P(\hat k \neq k)$ đều thỏa mãn $H_b(P_e) + P_e \log_2 63 \geq H(k \mid \text{runs})$, trong đó $H_b$ là entropy nhị phân. Hãy dùng bất đẳng thức này để chặn dưới số lần chạy trung bình của bất kỳ chiến lược nào tìm đúng $k$ với xác suất ít nhất 0.95. Kết quả ở câu (c) tiến sát cận dưới này đến mức nào?
   :exlabel:`ex_developers-guide-noisy-bisection`

<!--en:67664e51-->
[Thảo luận](https://d2l.discourse.group/t/36848)

<!--en:2c42fbb5-->
Hướng dẫn đóng góp: hệ thống dựng Markdown một nguồn duy nhất, thẻ đa framework và quy trình Git<br>**nguồn chuẩn Markdown · thẻ đa framework · sinh thư viện #@save · dấu vân tay đầu ra · kiểm tra cú pháp và kiểm toán · quy trình PR trên Git**

<!--en:37930bc9-->
::: {.slide title="Vì sao D2L dùng Markdown làm nguồn chuẩn duy nhất"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:b25ba9e7-->
- **Vì sao tệp `.ipynb` thô thất bại trong Git:** Cấu trúc JSON lồng nhau trộn lẫn văn bản, mã nguồn, ảnh PNG mã hóa base64 và bộ đếm lượt chạy – chỉ sửa 1 từ kèm chạy lại ô mã cũng làm thay đổi hơn 500 dòng và liên tục gây xung đột khi gộp nhánh.

<!--en:6a5825f5-->
- **Markdown một nguồn duy nhất (`chapter_*/*.md`):** Markdown thuần túy dễ đọc cho con người tạo ra bản diff Git gọn đúng 1 dòng, trong khi kết quả thực thi ô mã nằm tách biệt trong `outputs/<fw>/*.json`.

<!--en:8dac19b8-->
::: {.slide title="Một tệp nguồn, năm sản phẩm đầu ra tự động"}

<!--en:a0f7545a-->
[Đường ống dựng]{.kicker}

<!--en:9b35ef98-->
- **Nguyên tắc vàng:** **Chỉ** sửa `chapter_*/*.md` (tuyệt đối không sửa `_notebooks/`, `*.qmd`, `_slides/` hay `d2l/*.py`).

<!--en:2619982e-->
- **Phân nhánh tất định:** Hệ thống dựng ghép `outputs/<fw>/*.json` và tự động sinh trang web HTML, bản PDF, các notebook `.ipynb` cho từng framework, bộ trang chiếu Reveal.js cùng gói thư viện `d2l`.

<!--en:d760e7a8-->
::: {.slide title="Thẻ đa framework và cơ chế sinh notebook"}

<!--en:90e563c5-->
[Đồng bộ đa framework]{.kicker}

<!--en:7de9ba80-->
- **Ô gắn thẻ (`%%tab <fw>`) so với ô không gắn thẻ:** Ô gắn thẻ chỉ đi vào framework được chỉ định; ô Python **không gắn thẻ** được dùng chung và thực thi trong **mọi** notebook framework sinh ra từ tệp đó.

<!--en:a9c32fdd-->
- **Kỷ luật với ô dùng chung:** Sửa một ô không gắn thẻ đòi hỏi phải chạy lại và ghi nhận kết quả đầu ra cho tất cả các framework có mặt trong tệp (`pytorch` và `jax` ở các chương Chủ đề nâng cao).

<!--en:de0b50db-->
::: {.slide title="Định danh ô cố định và đường ống thư viện #@save"}

<!--en:84b00c37-->
[Định danh và tái sử dụng mã]{.kicker}

<!--en:ff9ba578-->
- **Định danh ô cố định (`#sec-slug-k`):** Do `tools/add_cell_ids.py` cấp, dùng làm khóa liên kết kết quả đã lưu trong `outputs/<fw>/` và tham chiếu trên trang chiếu (`@cell-id`) xuyên suốt các lần sửa văn bản.

<!--en:b2c2d310-->
- **Bộ trích xuất thư viện `#@save` (`make lib`):** Quét các chương theo đúng thứ tự trong sách vào `d2l/*.py` theo quy tắc **định nghĩa sau cùng thắng** (ví dụ `Trainer` hỗ trợ GPU ở §{sec_use_gpu} ghi đè `Trainer` chỉ chạy CPU ở §{sec_oo-design} trong `d2l`, trong khi §{sec_oo-design} vẫn chạy định nghĩa nội bộ của riêng nó trong notebook).

<!--en:7dc0a9c6-->
::: {.slide title="Cấu trúc kho mã và khởi tạo sau khi sao chép mới"}

<!--en:ab28e5ea-->
[Thiết lập cho người phát triển]{.kicker}

<!--en:69c6ace7-->
- **Chạy `./bootstrap.sh` một lần duy nhất:** Tải các tệp hình biểu đồ từ Git LFS và tạo môi trường `.venv-build` gồm Quarto cùng bộ công cụ dựng Python.

<!--en:ce36afce-->
- **Dựng HTML cục bộ không cần GPU (`gmake html`):** Ghép kết quả đã lưu từ `outputs/<fw>/*.json` vào các tệp `.qmd` rồi kết xuất trang web tương tác và trang chiếu chỉ trong vài giây trên bất kỳ máy tính xách tay nào (cần GNU Make $\ge 4.3$).

<!--en:ff5103fb-->
::: {.slide title="Dấu vân tay đầu ra phát hiện notebook lỗi thời như thế nào" only="pytorch"}

<!--en:e609ded9-->
[Kiểm toán tính tái lập]{.kicker}

<!--en:5fccbc95-->
- **Ba mã băm trong mỗi JSON đầu ra:** (1) **Mã băm tiền tố mã nguồn** theo từng ô (các ô $1\dots k$, đã cắt khoảng trắng cuối dòng), (2) **phiên bản framework công khai** (đã bỏ nhãn bản dựng cục bộ), và (3) **mã băm bắc cầu của các ký hiệu `d2l.X`**.

<!--en:b82b7da8-->
- **Vô hiệu hóa có mục tiêu:** Sửa văn bản làm lỗi thời 0 ô mã; sửa ô thứ $k$ chỉ đánh dấu lỗi thời các ô $k\dots n$; sửa một hàm phụ trợ `#@save` chỉ đánh dấu các notebook phía sau có gọi tới nó.

<!--en:572a0fca-->
::: {.slide title="Dấu vân tay đầu ra phát hiện notebook lỗi thời như thế nào" only="jax"}

<!--en:e609ded9-2-->
[Kiểm toán tính tái lập]{.kicker}

<!--en:5fccbc95-2-->
- **Ba mã băm trong mỗi JSON đầu ra:** (1) **Mã băm tiền tố mã nguồn** theo từng ô (các ô $1\dots k$, đã cắt khoảng trắng cuối dòng), (2) **phiên bản framework công khai** (đã bỏ nhãn bản dựng cục bộ), và (3) **mã băm bắc cầu của các ký hiệu `d2l.X`**.

<!--en:b82b7da8-2-->
- **Vô hiệu hóa có mục tiêu:** Sửa văn bản làm lỗi thời 0 ô mã; sửa ô thứ $k$ chỉ đánh dấu lỗi thời các ô $k\dots n$; sửa một hàm phụ trợ `#@save` chỉ đánh dấu các notebook phía sau có gọi tới nó.

<!--en:462fdc4a-->
::: {.slide title="Dấu vân tay đầu ra phát hiện notebook lỗi thời như thế nào" only="tensorflow"}

<!--en:e609ded9-3-->
[Kiểm toán tính tái lập]{.kicker}

<!--en:5fccbc95-3-->
- **Ba mã băm trong mỗi JSON đầu ra:** (1) **Mã băm tiền tố mã nguồn** theo từng ô (các ô $1\dots k$, đã cắt khoảng trắng cuối dòng), (2) **phiên bản framework công khai** (đã bỏ nhãn bản dựng cục bộ), và (3) **mã băm bắc cầu của các ký hiệu `d2l.X`**.

<!--en:b82b7da8-3-->
- **Vô hiệu hóa có mục tiêu:** Sửa văn bản làm lỗi thời 0 ô mã; sửa ô thứ $k$ chỉ đánh dấu lỗi thời các ô $k\dots n$; sửa một hàm phụ trợ `#@save` chỉ đánh dấu các notebook phía sau có gọi tới nó.

<!--en:4e85d6ce-->
::: {.slide title="Dấu vân tay đầu ra phát hiện notebook lỗi thời như thế nào" only="mxnet"}

<!--en:e609ded9-4-->
[Kiểm toán tính tái lập]{.kicker}

<!--en:5fccbc95-4-->
- **Ba mã băm trong mỗi JSON đầu ra:** (1) **Mã băm tiền tố mã nguồn** theo từng ô (các ô $1\dots k$, đã cắt khoảng trắng cuối dòng), (2) **phiên bản framework công khai** (đã bỏ nhãn bản dựng cục bộ), và (3) **mã băm bắc cầu của các ký hiệu `d2l.X`**.

<!--en:b82b7da8-4-->
- **Vô hiệu hóa có mục tiêu:** Sửa văn bản làm lỗi thời 0 ô mã; sửa ô thứ $k$ chỉ đánh dấu lỗi thời các ô $k\dots n$; sửa một hàm phụ trợ `#@save` chỉ đánh dấu các notebook phía sau có gọi tới nó.

<!--en:afa5544a-->
::: {.slide title="Vì sao quy tắc lỗi thời theo tiền tố vượt trội phân tích luồng dữ liệu tĩnh"}

<!--en:7fc29b45-->
[Các kênh tác động phụ ẩn]{.kicker}

<!--en:7d60cd89-->
- **Vì sao luồng dữ liệu biến trên AST tĩnh không đảm bảo chặt chẽ:** Thêm một phép lấy mẫu ngẫu nhiên ở ô 3 làm lệch luồng PRNG của ô 8 dù không chia sẻ tên biến nào, còn các phép sửa đổi trọng số/cấu hình tại chỗ âm thầm làm thay đổi các ô phía sau.

<!--en:78e3b674-->
- **Quy tắc tiền tố + cổng kiểm tra `audit_outputs.py`:** Vì một kernel mới đằng nào cũng phải chạy lại các ô $1\dots k-1$, việc vô hiệu hóa $k\dots n$ đảm bảo tính đúng đắn 100% (báo lỗi cứng với văn bản lỗi thời; cảnh báo với hình ảnh lỗi thời).

<!--en:31153204-->
::: {.slide title="Quy trình đóng góp qua Git: fork, tạo nhánh, sửa nguồn, mở PR"}

<!--en:78114f58-->
[Đề xuất thay đổi]{.kicker}

<!--en:22fc54cd-->
- **Fork và tạo nhánh chuyên biệt:** Dùng biểu tượng bút chì trên GitHub cho các chỉnh sửa văn bản 1 dòng, hoặc sao chép bản fork về máy và tạo một nhánh riêng cho mỗi thay đổi độc lập (`git switch -c fix-topic`).

<!--en:25f5b2dd-->
- **Kiểm tra diff và mở PR:** Sửa `chapter_*/*.md`, kiểm tra `git diff` để chắc chắn không sửa tay tệp sinh tự động nào, đẩy lên bản fork của bạn rồi chạy `gh pr create`.

<!--en:10519f6c-->
::: {.slide title="Kiểm tra cú pháp, thực thi, ghi nhận đầu ra và kết xuất"}

<!--en:09d04c40-->
[Vòng lặp kiểm chứng]{.kicker}

<!--en:aa3d4c70-->
- **1. Kiểm tra nguồn và thư viện (`< 100 ms`):** Chạy `python3 tools/lint_source.py --corpus <file>.md` và `gmake lib` (nếu khối `#@save` thay đổi).

<!--en:9c5dc9bd-->
- **2. Thực thi, ghi nhận và kiểm toán:** Chạy `gmake -B _notebooks/<fw>/<ch>/<f>.executed` và `gmake capture-outputs FILES=<ch>/<f>.md` cho từng thẻ framework, sau đó xác nhận bằng `gmake audit-outputs && gmake html`.

<!--en:ccaaff58-->
::: {.slide title="Soạn thảo tương tác với tiện ích mở rộng VS Code của D2L"}

<!--en:efe553ed-->
[Tích hợp trình soạn thảo]{.kicker}

<!--en:4b89f284-->
Nếu bạn thích chạy tương tác từng ô mã hơn là sửa trực tiếp các khối mã Markdown thô, kho mã có sẵn một tiện ích mở rộng VS Code chuyên dụng trong `.vscode-extension/`:

<!--en:c20e66a4-->
- **Đồng bộ nguồn hai chiều:**
  - Mở notebook `.ipynb` được sinh ra của mục `.md` đang làm việc với kernel framework tương ứng được chọn sẵn (`make kernels`).
  - Mọi chỉnh sửa đối với mã nguồn hay văn bản ngay trong giao diện notebook đều được **ghi thẳng ngược về tệp nguồn `chapter_*/*.md`**, nên tệp `.ipynb` sinh tự động không bao giờ trở thành bản sửa mồ côi.

<!--en:3f77e5d9-->
- **Quy trình đa framework và trang chiếu tích hợp:**
  - Chuyển đổi trực tiếp giữa các góc nhìn thẻ PyTorch, JAX, TensorFlow và MXNet.
  - Xem trước song song bộ trang chiếu Reveal.js của mục đang mở.
  - Kích hoạt chạy toàn bộ notebook từ đầu đến cuối và ghi nhận đầu ra vào `outputs/<fw>/` chỉ bằng một lệnh duy nhất.

<!--en:f7c0bef5-->
::: {.slide title="Phối hợp hiệu quả với tác nhân lập trình"}

<!--en:7403071f-->
[Kỹ thuật có AI hỗ trợ]{.kicker}

<!--en:4b4529c1-->
Ba đặc tính kiến trúc của `d2l-neu` giúp các tác nhân lập trình hoạt động đặc biệt hiệu quả trong những tác vụ kỹ thuật đa tệp có phạm vi xác định:

<!--en:a2dc8e08-->
- **1. Hợp đồng dựng và văn phong tường minh:** `CLAUDE.md`, `docs/build-system.md`, `docs/writing-guide.md`, `docs/code-guide.md` và `docs/slide-guide.md` ghi rõ mọi quy tắc ở định dạng máy đọc được.

<!--en:19cc07c1-->
- **2. Bộ kiểm chứng thực thi tự động:** Tác nhân có thể tự chạy `lint_source.py`, thực thi mọi notebook theo framework, chạy `audit_outputs.py` và tự đọc vết lỗi.

<!--en:1858777e-->
- **3. Lan truyền cơ học đa framework:** Đồng bộ một thay đổi qua các thẻ PyTorch và JAX hoặc sinh lại hình vẽ SVG bằng `tools/gen_*_figures.py` rất nhanh khi tự động hóa và rất dễ để con người rà soát qua `git diff`.

<!--en:c2827b2c-->
- **Hai kiểu lỗi của tác nhân mà người rà soát luôn phải canh chừng:**
  1. **Sửa nhầm tệp sinh tự động:** Kiểm tra `git status` để chắc chắn thay đổi nằm ở `chapter_*/*.md` (cùng `outputs/` được ghi nhận), tuyệt đối không phải các chỉnh sửa tạm trong `_notebooks/` hay `d2l/*.py`.
  2. **Lách luật kiểm tra / làm yếu điều kiện kiểm chứng:** Khi bài kiểm thử hoặc notebook bị lỗi, tác nhân có thể nới lỏng ngưỡng kiểm tra, nuốt ngoại lệ hoặc làm đơn giản hóa ví dụ giảng dạy thay vì sửa nguyên nhân gốc – hãy luôn rà soát kỹ bản diff dưới góc độ sư phạm.

<!--en:4f61215a-->
::: {.slide title="Gỡ lỗi hồi quy qua các lần chạy huấn luyện có nhiễu"}

<!--en:9b43603d-->
[Chia đôi theo lý thuyết thông tin]{.kicker}

<!--en:f8ff4a08-->
- **Vì sao `git bisect` chạy 1 lần thất bại:** Qua $64 = 2^6$ commit, một phép thử có nhiễu (xác suất đạt $p = 0.90$ trên bản tốt, $q = 0.30$ trên bản hỏng) chỉ dẫn hướng đúng cả 6 bước nhị phân trong $\sim 26\%$ trường hợp.

<!--en:04d9d062-->
- **Chia đôi Bayes và cận Fano:** Cập nhật phân phối hậu nghiệm $P(K = k \mid \text{runs})$ sau mỗi lần chạy giúp định vị commit hỏng với độ tin cậy $\ge 95\%$ chỉ trong $\sim 22\text{--}25$ lần chạy, tiến sát giới hạn dung lượng kênh Shannon $C$.

<!--en:492c98d5-->
::: {.slide title="Kiểm tra khái niệm: thẻ framework, tính lỗi thời và thứ tự thư viện"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:d2ba5df3-->
Hãy kiểm tra mức độ nắm vững hệ thống dựng D2L của bạn qua ba câu hỏi sau:

<!--en:73f55b09-->
1. Một tệp nguồn `.md` có 5 ô mã: (1) `%%tab pytorch` định nghĩa `x`, (2) `%%tab jax` định nghĩa `x`, (3) ô không gắn thẻ `y = x * 2`, (4) `%%tab pytorch` sửa đổi `x`, và (5) ô không gắn thẻ `print(y.sum())`. Nếu bạn sửa ô (3), những notebook nào thay đổi và buộc phải chạy lại?

<!--en:a1b5094f-->
2. Bạn chuyển môi trường PyTorch cục bộ từ `torch==2.11.0+cu124` trên Linux sang `torch==2.11.0` bản CPU trên macOS. Công cụ `tools/audit_outputs.py` có đánh dấu lỗi thời các đầu ra PyTorch đã lưu không? Còn nếu bạn nâng cấp lên `torch==2.12.0` thì sao?

<!--en:7316657d-->
3. `Trainer.prepare_batch` được định nghĩa kèm `#@save` ở §{sec_oo-design} (chỉ CPU) rồi được định nghĩa lại kèm `#@save` ở §{sec_use_gpu} (chuyển batch lên GPU). Phiên bản nào nằm trong `d2l/torch.py`, và phiên bản nào chạy ở cuối notebook của §{sec_oo-design}?

<!--en:20cb6c50-->
::: {.slide title="Kiểm tra khái niệm: thẻ framework, tính lỗi thời và thứ tự thư viện (tiếp)"}

<!--en:929b7671-2-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:557b98b6-->
**Đáp án:**

<!--en:5d0eeb70-->
1. **Cả hai notebook PyTorch và JAX.** Vì ô (3) không gắn thẻ nên nó thuộc về mọi framework sinh ra từ tệp đó (`pytorch` và `jax`), và việc sửa ô (3) làm mất hiệu lực dấu vân tay tiền tố của các ô (3), (4), (5) trong notebook PyTorch cũng như của các ô (3) và (5) trong notebook JAX.

<!--en:42bfdb4a-->
2. Chuyển từ `2.11.0+cu124` $\to$ `2.11.0` CPU **không làm đầu ra bị đánh dấu lỗi thời** vì dấu vân tay đã lược bỏ nhãn bản dựng cục bộ (`+cu124`) để máy tính xách tay chỉ có CPU vẫn dựng được trang web mà không bị báo động giả. Ngược lại, nâng cấp lên **`2.12.0` sẽ đánh dấu lỗi thời toàn bộ đầu ra PyTorch**.

<!--en:f0e1bd0b-->
3. Tệp `d2l/torch.py` chứa **định nghĩa hỗ trợ GPU của §{sec_use_gpu}** (định nghĩa xuất hiện sau cùng theo thứ tự sách sẽ thắng). Khi §{sec_oo-design} bắt đầu chạy, `d2l.Trainer.prepare_batch` mang phiên bản của §{sec_use_gpu} cho tới khi chính ô `@d2l.add_to_class` của §{sec_oo-design} thực thi và ghi đè trong bộ nhớ bằng phiên bản CPU cho phần còn lại của §{sec_oo-design}.

<!--en:8855a2f2-->
::: {.slide title="Tóm tắt: đóng góp cho Dive into Deep Learning"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:4555b508-->
| Cơ chế hệ thống dựng | Nguyên lý thiết kế | Hành động của người đóng góp |

<!--en:2094fec8-->
| **Nguồn duy nhất (`chapter_*/*.md`)** | Sinh ra `.qmd`, `.ipynb`, `_slides/` và `d2l/*.py` | Chỉ sửa tệp nguồn `.md` (hoặc qua tiện ích đồng bộ VS Code); không bao giờ sửa tay tệp sinh tự động |

<!--en:b2f16e50-->
| **Thẻ đa framework** | `%%tab <fw>` giới hạn phạm vi mã; ô không thẻ chạy trên mọi framework | Khi sửa một ô dùng chung, hãy chạy lại và ghi nhận đầu ra cho *từng* thẻ framework có trong tệp |

<!--en:a026d2e7-->
| **Trích xuất thư viện `#@save`** | `make lib` gom các khối `#@save` theo thứ tự sách (bản cuối thắng) | Chạy `make lib` trước khi chạy lại notebook mỗi khi bạn sửa một khối `#@save` |

<!--en:586d2d43-->
| **Dấu vân tay đầu ra theo tiền tố** | Băm tiền tố ô mã, phiên bản fw `major.minor.patch` và bao đóng `d2l.X` | Chạy `make capture-outputs` và xác nhận `make audit-outputs` báo 0 ô văn bản lỗi thời |

<!--en:50a4fc51-->
| **Kiểm tra tệp nguồn (`lint_source.py`)** | Kiểm tra nhanh ($<100\text{ ms}$) cân xứng thẻ div/tab, ID ô và tham chiếu chéo | Chạy `python3 tools/lint_source.py --corpus <file>.md` trước mọi lần commit |

<!--en:39699c07-->
| **Rà soát Git và tác nhân lập trình** | Mở PR nhỏ mỗi nhánh một thay đổi kèm kiểm chứng thực thi được | Rà soát `git diff` để đảm bảo tác nhân sửa tệp nguồn chứ không sửa tệp sinh tự động hay làm yếu bài kiểm tra |
