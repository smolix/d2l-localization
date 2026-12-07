<!--en:42004d3c-->
# Từ văn bản đến token

<!--en:e4bd986c-->
Phần lớn các chuỗi mà chúng ta mô hình hóa trong chương này là văn bản, kéo theo một thách thức không hề xuất hiện ở chuỗi số tổng hợp của :numref:`sec_sequence`: mạng nơ-ron vận hành trên các vector số, trong khi văn bản đi vào dưới dạng chuỗi ký tự thô. Trước khi có thể huấn luyện bất kỳ mô hình ngôn ngữ nào, ta phải quyết định cách phân đoạn chuỗi thành các *token* (những đơn vị nguyên tử được xem như quan sát $x_t$) và cách ánh xạ mỗi token sang một chỉ số số học. Lựa chọn tiền xử lý tưởng chừng đơn giản này lại có hệ quả sâu rộng: nó quyết định kích thước của tầng embedding và tầng đầu ra của mô hình, độ dài chuỗi của mọi tài liệu mà mô hình đọc, và thậm chí cả độ khó của những tác vụ như số học. Tách *The Time Machine* thành từng ký tự riêng lẻ buộc mô hình phải bước qua khoảng 170 000 bước thời gian; tách thành các từ nguyên vẹn lại đòi hỏi một hạng mục đầu ra cho mỗi từ trong khoảng 4600 từ phân biệt mà vẫn gãy đổ trước bất kỳ từ nào chưa từng gặp lúc huấn luyện. Vì lý do đó, mọi mô hình ngôn ngữ hiện đại đều đi kèm một bộ tách token chuyên biệt, và tốt nhất nên xem bộ tách token là một bộ phận cấu thành của chính mô hình.

<!--en:0cf745c7-->
Chúng ta bắt đầu bằng việc so sánh tách token cấp ký tự và cấp từ, vốn nằm ở hai đầu đối lập trên đường đánh đổi giữa kích thước từ vựng và độ dài chuỗi. Sau đó ta hạ xuống mức byte thô như một bảng chữ cái cơ sở phổ quát và học từ vựng từ con trực tiếp từ dữ liệu bằng *mã hóa cặp byte* (byte pair encoding, BPE), lược đồ nền tảng của họ mô hình GPT :cite:`Sennrich.Haddow.Birch.2015,Radford.Wu.Child.ea.2019`. Bản lập trình từ đầu của ta chỉ dài vài chục dòng mã Python nhưng tái tạo khớp từng token một với bộ tách token thực tế của GPT-2.

<!--en:ffe055fe-->
## Đọc tập dữ liệu

<!--en:90bc618b-->
Xuyên suốt chương này, kho ngữ liệu xuyên suốt của chúng ta là tiểu thuyết ngắn [The Time Machine](http://www.gutenberg.org/ebooks/35) của H. G. Wells với hơn 30 000 từ một chút. Mặc dù các kho ngữ liệu tiền huấn luyện thực tế lên tới hàng nghìn tỷ token, tập dữ liệu này vẫn đủ phong phú để bộc lộ các tính chất thống kê của ngôn ngữ tự nhiên trong khi đủ nhỏ để tách token chỉ trong vài giây. Phương thức `_download` dưới đây tải cuốn sách về và đọc văn bản thô thành một chuỗi duy nhất.

<!--en:66eff95e-->
Các quy trình xử lý ngôn ngữ tự nhiên cổ điển chuẩn hóa văn bản thô rất mạnh tay: loại bỏ dấu câu, chuyển toàn bộ chữ cái về chữ thường, rồi mới tách chuỗi đã làm sạch thành token. Chúng ta giữ lại một bước chuẩn hóa đơn giản ở đây để phục vụ phép so sánh cấp ký tự và cấp từ bên dưới, cũng như cho các mục sau vẫn dùng những quy trình đó. Tuy vậy, cách tiền xử lý như thế rõ ràng là thô thiển: nó vứt bỏ nhiều tín hiệu giàu thông tin (viết hoa giúp phân biệt "Bill" với "bill") và cài cứng những giả định mong manh về việc ký tự nào mới quan trọng. Ngược lại, bộ tách token cấp byte mà ta xây dựng ở đoạn sau của mục này không cần bất kỳ bước chuẩn hóa nào.

<!--en:01d7b970-->
## Ký tự, từ và byte

<!--en:34f9ac63-->
### Ký tự và từ

<!--en:a1fe1c54-->
Vì mô hình chuỗi xử lý một token ở mỗi bước thời gian, hai lựa chọn token tự nhiên nhất là từng ký tự riêng lẻ và các từ nguyên vẹn. Hãy lần lượt xem xét cả hai, bắt đầu từ ký tự.

<!--en:a951d158-->
Tách theo khoảng trắng sẽ tạo ra các token từ. Với mỗi lược đồ, chúng ta đếm cả số loại token *phân biệt* (quyết định kích thước từ vựng) lẫn tổng số token trong kho ngữ liệu (quyết định độ dài chuỗi).

<!--en:0726a1b2-->
Tách token cấp ký tự trên văn bản đã chuẩn hóa của chúng ta chỉ cần 27 ký hiệu và không bao giờ gặp chữ cái lạ, nhưng lại kéo giãn cuốn tiểu thuyết ngắn ra hơn 170 000 bước thời gian, buộc mọi phụ thuộc tầm xa như sự hòa hợp giữa chủ ngữ và động từ phải bắc cầu qua hàng chục bước. Tách token cấp từ nén cùng văn bản đó xuống chỉ còn khoảng một phần năm số token, mỗi token mang nhiều nội dung ngữ nghĩa hơn hẳn. Tuy nhiên, ngay cả trên cuốn tiểu thuyết ngắn này, việc tách thành từ đã sinh ra hàng nghìn loại từ phân biệt, và từ vựng cứ tiếp tục phình ra theo kho ngữ liệu: mọi tên riêng, lỗi chính tả và dạng biến tố ("traveller", "travellers", "travelled") đều chiếm một mục riêng, phần lớn chỉ xuất hiện một hoặc hai lần (:numref:`sec_language-model`). Tệ hơn nữa, bất kỳ từ nào vắng mặt trong tập huấn luyện đều rơi vào tình trạng *ngoài từ vựng* (out of vocabulary, OOV) ở thời điểm kiểm tra. :numref:`fig_granularity_spectrum` minh họa sự đánh đổi nền tảng này: mở rộng từ vựng giúp rút ngắn chuỗi thu được, và câu hỏi thiết kế trọng tâm là nên vận hành ở đâu trên phổ này. Các bộ tách token từ con cho phép ta chọn điểm vận hành đó một cách linh hoạt, và phần lớn thời lượng còn lại của mục này dành cho việc xây dựng một bộ tách token như vậy.

<!--en:1e311f6c-->
![Các mức độ mịn tách token trên cùng một đường cong đánh đổi: từ vựng lớn hơn mã hóa cùng văn bản bằng ít token hơn. Byte không bao giờ rơi ra ngoài từ vựng; danh sách từ cố định thì có. Mã hóa cặp byte nội suy giữa hai thái cực.](../img/mdl-rnn-granularity-spectrum.svg)

<!--en:8f882c15-->
### Từ token sang chỉ số

<!--en:b40f45a7-->
Trước khi chuyển sang từ con, hãy hoàn thiện quy trình cổ điển mà một số mục sau của cuốn sách vẫn sử dụng. Vì mạng nơ-ron vận hành trên chỉ số nguyên thay vì chuỗi ký tự, các quy trình cấp ký tự và cấp từ dựa vào một đối tượng *từ vựng* để gán cho mỗi token phân biệt một chỉ số, sắp xếp từ phổ biến nhất đến ít phổ biến nhất, và ánh xạ các token chưa gặp sang mục dành riêng `<unk>`. Các token hiếm xuất hiện ít hơn `min_freq` lần cũng có thể được tỉa bỏ để giữ từ vựng gọn nhẹ, đồng thời quy về `<unk>`.

<!--en:98b95586-->
Để kiểm tra `Vocab`, chúng ta xây dựng từ vựng trên danh sách `tokens` cấp ký tự, ánh xạ mười ký tự đầu tiên sang các chỉ số nguyên `indices`, rồi nghịch đảo chúng bằng `vocab.to_tokens`.

<!--en:30f6b85e-->
Phương thức tiện ích `build` đóng gói toàn bộ quy trình cổ điển này (tiền xử lý, tách token và đánh chỉ số) vào một lời gọi duy nhất trả về kho ngữ liệu gồm các chỉ số nguyên cùng với từ vựng của nó.

<!--en:84fad0b7-->
### Văn bản dưới dạng byte

<!--en:bfad48b9-->
Để nội suy trơn tru giữa ký tự và từ, trước hết ta cần một bảng chữ cái cơ sở có khả năng biểu diễn mọi chuỗi khả dĩ. Đáng ngạc nhiên là bản thân ký tự lại không mấy phù hợp cho vai trò này: Unicode định nghĩa khoảng 150 000 ký tự trải khắp các hệ chữ viết, dấu phụ, ký hiệu toán học và emoji, nên từ vựng cấp ký tự không còn nhỏ ngay khi ta bước ra ngoài tiếng Anh thuần túy. Các bộ tách token hiện đại hạ xuống thấp hơn một tầng nữa. Mọi chuỗi lưu trữ trên máy tính suy cho cùng đều được biểu diễn dưới dạng một dãy *byte* theo một bảng mã ký tự, gần như phổ biến tuyệt đối là UTF-8. Vì mỗi byte đơn chỉ nhận một trong $2^8 = 256$ giá trị, từ vựng cơ sở cấp byte chỉ chứa đúng 256 ký hiệu và *không bao giờ* gặp đầu vào ngoài từ vựng: bất kỳ chuỗi nào, ở bất kỳ ngôn ngữ nào, kèm đầy đủ dấu câu, mã nguồn hay lỗi gõ phím, đều phân rã gọn gàng thành các byte.

<!--en:0550ea91-->
UTF-8 đạt được tính phổ quát này nhờ cách mã hóa độ dài thay đổi, dùng một byte cho các ký tự ASCII chuẩn và tối đa bốn byte cho các hệ chữ viết cùng ký hiệu ít phổ biến hơn.

<!--en:50447afd-->
Cái giá của bảng chữ cái phổ quát này là độ dài chuỗi. Cuốn tiểu thuyết ngắn của chúng ta phình ra tới gần 180 000 byte (hơn năm token mỗi từ), và vì các chữ cái có dấu như "é" cần hai byte, chữ Hán cần ba byte còn emoji cần bốn byte, chuỗi byte thô còn kéo giãn văn bản phi tiếng Anh dài hơn nữa. Toàn bộ nội dung tiếp theo sẽ bảo toàn tính phổ quát của byte trong khi nén các chuỗi quay về độ dài dễ quản lý.

<!--en:0740b647-->
## Mã hóa cặp byte

<!--en:f151afb2-->
### Quy tắc gộp

<!--en:bc4f8f56-->
Mã hóa cặp byte (BPE) khởi đầu là một lược đồ nén dữ liệu: thay cặp byte liền kề xuất hiện nhiều nhất bằng một ký hiệu mới, rồi lặp lại :cite:`Gage.1994`. :citet:`Sennrich.Haddow.Birch.2015` đã áp dụng cùng quy tắc này cho các ký tự bên trong từ để thu được các đơn vị từ con cho dịch máy, và GPT-2 đưa nó quay trở lại với byte thô :cite:`Radford.Wu.Child.ea.2019`. Biến thể cấp byte này chính là thứ chúng ta sẽ xây dựng. Thuật toán bắt đầu từ 256 ký hiệu đơn byte và mở rộng từ vựng một cách tham lam: ở mỗi vòng lặp, nó đếm mọi *cặp* token liền kề trong kho ngữ liệu huấn luyện, gộp cặp phổ biến nhất thành một token mới duy nhất, rồi lặp lại cho tới khi từ vựng đạt kích thước mục tiêu. Vì mỗi phép gộp rút ngắn kho ngữ liệu đi đúng bằng số lần xuất hiện mà nó thay thế, BPE hoạt động như một thuật toán nén tham lam mà từ vựng học được tạo thành cuốn từ điển của những mảnh lặp lại phổ biến nhất trong kho ngữ liệu.

<!--en:3b03658c-->
Lần theo thuật toán bằng tay sẽ làm rõ hành vi của nó. Xét một kho ngữ liệu minh họa chứa năm từ phân biệt qua tám lần xuất hiện:

<!--en:cd91f443-->
Kho ngữ liệu thô dài 32 byte. Cặp liền kề phổ biến nhất là (`u`, `g`), xuất hiện sáu lần (bên trong "hug", "pug" và "hugs"), nên phép gộp đầu tiên đưa vào token mới `ug`. Sau khi thay thế `ug` ở mọi nơi, cặp liền kề phổ biến nhất trở thành (`h`, `ug`), và quá trình tiếp diễn:

<!--en:4f534139-->
| bước | cặp phổ biến nhất | số lần | token mới | độ dài kho ngữ liệu |

<!--en:1065ebcb-->
| 0    | (bắt đầu từ byte) |       |           | 32            |

<!--en:b22df729-->
| 2    | `h`, `ug`          | 4 (đồng hạng) | `hug`   | 22            |

<!--en:100f36fb-->
| 3    | `hug`, `' '`       | 3 (đồng hạng) | `'hug '` | 19           |

<!--en:3617e964-->
Lưu ý rằng bước 2 và bước 3 có sự đồng hạng: (`ug`, `' '`) cũng xuất hiện bốn lần ở bước 2, trong khi (`' '`, `p`) và (`' '`, `hug`) cũng xuất hiện ba lần ở bước

<!--en:a5f32a6e-->
3. Theo quy ước chuẩn, ta phá thế đồng hạng bằng cách ưu tiên cặp xuất hiện sớm nhất trong kho ngữ liệu.

<!--en:3b721bca-->
Hai tính chất quan trọng hiện ra trực tiếp từ vết chạy này. Thứ nhất, các phép gộp kết hợp theo cấu trúc phân cấp: vì `hug` được tạo thành từ `h` và `ug`, từ vựng học được xác định một *cây gộp* trên bảng chữ cái byte (:numref:`fig_merge_tree`), cho phép phân đoạn bất kỳ văn bản mới nào bằng cách phát lại các phép gộp đã học. Chẳng hạn, từ "hugs" tách gọn thành `hug` và `s`, trong khi từ hiếm "bun" giữ nguyên ba byte thô – bất kỳ chuỗi con nào không chịu tác động của các phép gộp đã học chỉ đơn giản quay về từng byte riêng lẻ. Thứ hai, hãy để ý rằng bước 3 đã gộp một từ với *khoảng trắng theo sau* của nó. Dù một khoảng trắng theo sau đứng riêng thì vô hại, không có gì ngăn các phép gộp kế tiếp gắn thêm phần đầu của từ tiếp theo vào. Trên kho ngữ liệu thực, BPE không ràng buộc rất dễ tạo ra các token gộp nhiều từ, một khiếm khuyết mà ta sẽ khắc phục ngay sau đây.

<!--en:45609f10-->
![Ba phép gộp đầu tiên học được trên kho ngữ liệu minh họa tạo thành một cây trên bảng chữ cái byte. Văn bản mới tái sử dụng cây này: "hugs" trở thành hai token, còn các mảnh chưa gặp quay về các byte đơn.](../img/mdl-rnn-merge-tree.svg)

<!--en:869d223f-->
### Lập trình

<!--en:a3e669f7-->
Chúng ta lập trình thuật toán BPE qua ba phần ngắn gọn. Đầu tiên, lớp `BPETokenizer` nắm giữ trạng thái của bộ tách token: các ID token từ 0 đến 255 biểu diễn byte thô, và mỗi phép gộp học được nhận ID nguyên kế tiếp còn trống, nhờ đó ID đồng thời đóng vai trò *hạng* gộp (ID nhỏ hơn cho biết phép gộp diễn ra sớm hơn). Từ điển `merges` ánh xạ mỗi cặp ID được gộp sang ID mới của chúng, còn `vocab` ánh xạ mỗi ID sang chuỗi byte tương ứng. Các đối số `pattern` và `specials`, cùng với `byte_ids`, sẽ phát huy tác dụng ở đoạn sau của mục này nên tạm thời có thể bỏ qua. Ta cũng nhập gói `regex`, một bản mở rộng của mô-đun chuẩn `re` trong Python có hỗ trợ các lớp ký tự Unicode (chẳng hạn `\p{L}` cho mọi chữ cái) cần thiết cho bước tiền tách token.

<!--en:13755e1e-->
Cả huấn luyện lẫn mã hóa đều dựa vào một thao tác cốt lõi duy nhất: thay mọi lần xuất hiện của một cặp ID liền kề mục tiêu bằng ID của token sau khi gộp. Hàm phụ trợ `_merge` quét từ trái sang phải, ghi `new_id` và nhảy hai vị trí mỗi khi `pair` khớp, hoặc chép một ID trong trường hợp ngược lại. Nhờ đó, trên chuỗi `aaa`, cặp (`a`, `a`) được thay một lần ở bên trái thay vì chồng lấp nhau.

<!--en:83cbadc7-->
Quá trình huấn luyện lặp lại đúng vòng lặp mà ta đã lần theo bằng tay: đếm mọi cặp liền kề, gộp cặp phổ biến nhất ở khắp nơi, rồi ghi nhận quy tắc thu được. Giống hệt vết chạy tay, trường hợp đồng hạng được xử lý bằng cách ưu tiên cặp nào gặp trước – đúng hành vi của hàm `max` trong Python. Một tối ưu thực tế là các khúc văn bản giống hệt nhau chỉ được lưu một lần, với số đếm cặp của chúng được nhân trọng số theo tần suất xuất hiện của khúc đó trong kho ngữ liệu. Trước khi tiền tách token, toàn bộ kho ngữ liệu là một khúc duy nhất có trọng số 1; một khi tiền tách token bẻ văn bản thành các từ, một từ phổ biến chỉ cần xử lý một lần thay vì hàng nghìn lần. Các bộ huấn luyện BPE thực tế còn tiến xa hơn bằng cách cập nhật gia tăng số đếm cặp xung quanh mỗi vị trí gộp; ở đây ta đơn giản đếm lại sau mỗi bước, đánh đổi tốc độ để lấy sự sáng rõ.

<!--en:99666d17-->
Huấn luyện `BPETokenizer` với ba phép gộp (`vocab_size=256 + 3`) trên kho ngữ liệu minh họa và kiểm tra `toy_tok.merges` sẽ tái tạo đúng ba bước gộp trong vết chạy bằng tay ở trên:

<!--en:1e377853-->
### Mã hóa và giải mã

<!--en:42f1fc34-->
Quá trình huấn luyện tạo ra một bảng gộp. Để *mã hóa* văn bản mới, ta xuất phát từ dãy byte UTF-8 thô của nó và lặp đi lặp lại việc gộp cặp liền kề có hạng gộp thấp nhất cho đến khi không còn cặp liền kề nào xuất hiện trong bảng. Hãy lưu ý rằng bước mã hóa chỉ tra cứu hạng gộp – không bao giờ dùng số đếm kho ngữ liệu – nên nó là một hàm thuần túy của bảng đã học: **bộ tách token được xác định hoàn toàn bởi các hạng gộp của nó**. Việc áp dụng phép gộp có hạng thấp nhất trước sẽ tái hiện trung thực quá trình huấn luyện, bởi mỗi phép gộp lúc huấn luyện đều được học trên văn bản mà mọi phép gộp sớm hơn đã được áp dụng hết (tính chất này được hình thức hóa trong phần bài tập). Giải mã còn đơn giản hơn nữa: mỗi ID token ánh xạ trực tiếp sang một dãy byte, nên ta chỉ việc nối các byte lại rồi giải mã theo UTF-8, kèm `errors='replace'` để bất kỳ dãy byte dở dang hay sai quy cách nào do mô hình sinh phát ra đều xử lý êm đẹp thay vì ném ngoại lệ.

<!--en:042232d7-->
Trên bộ tách token minh họa, bước mã hóa khớp với vết chạy tay và bước giải mã khôi phục trọn vẹn chuỗi ban đầu.

<!--en:c8647434-->
### Huấn luyện trên The Time Machine

<!--en:7bc2c991-->
Để xem BPE học được gì từ văn xuôi thực tế, ta huấn luyện nó trên *The Time Machine*. Vì danh sách token và các đoạn văn bản sinh ra thường vượt quá bề ngang trang in, trước tiên ta định nghĩa một hàm in phụ trợ nhỏ giúp ngắt dòng gọn gàng để sử dụng ở đây và xuyên suốt phần còn lại của cuốn sách.

<!--en:ad3d29b1-->
Bây giờ chúng ta huấn luyện một từ vựng gồm 1024 token trực tiếp trên văn bản thô chưa chuẩn hóa của cuốn tiểu thuyết ngắn. Những phép gộp sớm nhất nắm bắt các cặp chữ cái phổ biến, trong khi những phép gộp cuối cùng lắp ghép thành các từ nguyên vẹn trong văn xuôi của Wells. Tuy nhiên, hãy để ý rằng một token trong mẫu mã hóa dưới đây là tổ hợp gộp hai từ `"Time Traveller "`, bao gồm cả khoảng trắng – một hệ quả nhân tạo mà ta sẽ xem xét ngay tiếp theo.

<!--en:892969d4-->
Chuỗi sẽ ngắn đi bao nhiêu khi ta mở rộng từ vựng? Vì các phép gộp được đánh số theo đúng thứ tự học được, mọi từ vựng BPE nhỏ hơn đều là một *tiền tố* của từ vựng lớn hơn được huấn luyện trên cùng kho ngữ liệu: chỉ giữ lại các phép gộp có ID nhỏ hơn nghiêm ngặt $|\mathcal{V}|$ sẽ tái tạo chính xác bộ tách token mà ta thu được nếu dừng huấn luyện ở kích thước $|\mathcal{V}|$. Nhờ vậy, chỉ một lần chạy huấn luyện duy nhất đã cho phép ta quét các kích thước từ vựng từ 256 lên đến 4096. Dưới đây, chúng ta đo mức độ nén theo số byte trên mỗi token trên 10 000 ký tự đầu tiên của cuốn tiểu thuyết ngắn (bài tập :exref:`ex_text-sequence-pretok-ablation` đánh giá trên văn bản để riêng).

<!--en:6b224def-->
Mỗi lần nhân đôi kích thước từ vựng mang lại mức tăng độ nén gần như không đổi, nên số byte trên mỗi token tăng xấp xỉ theo hàm logarit của kích thước từ vựng. Quy luật tỷ lệ này xuất phát trực tiếp từ quy tắc gộp tham lam: những phép gộp đầu tiên như `"e "`, `"th"` và `"d "` thu gọn hàng nghìn lần xuất hiện mỗi phép, trong khi phép gộp thứ 4000 chỉ thu gọn vài lần xuất hiện. Tuy nhiên, ta cần thận trọng không ngoại suy đường cong này một cách mù quáng sang các từ vựng thực tế cỡ 50 000 đến 200 000 token. Đầu trên của đồ thị được tâng bốc vì ta đánh giá ngay trên chính văn bản dùng để huấn luyện bộ tách token, nơi từ vựng 4096 token đã ghi nhớ các từ và cụm từ đặc thù của *The Time Machine*. Trên văn xuôi tiếng Anh tổng quát, các từ vựng thực tế thường đạt bốn đến năm byte mỗi token – xấp xỉ một token mỗi từ – như ta sẽ kiểm chứng bên dưới, dành phần dung lượng dôi ra cho các từ hiếm hơn, mã nguồn và (ở các từ vựng đa ngữ như `o200k_base`) các ngôn ngữ khác.

<!--en:9a635a30-->
### Tiền tách token

<!--en:dfebb894-->
Tổ hợp `"Time Traveller "` hoàn toàn không phải trường hợp cá biệt. Bên cạnh những mảnh từ thực thụ, bộ tách token không ràng buộc của chúng ta tích tụ hàng chục token vắt ngang qua ranh giới từ:

<!--en:d2f34409-->
Mặc dù các phép gộp đa từ như `"of the "` giúp nén văn bản huấn luyện, chúng là những tổ hợp mong manh: chúng tiêu tốn chỗ trong từ vựng cho các cụm cố định đồng thời làm phân mảnh bằng chứng thống kê của từng từ thành phần (bởi `"of"` giờ đây nằm rải rác trong nhiều token phân biệt). Vì vậy, mọi bộ tách token BPE thực tế đều chèn thêm một bước *tiền tách token* trước khi gộp. Đầu tiên, một biểu thức chính quy cắt chuỗi đầu vào thành các khúc, rồi BPE chỉ được huấn luyện và áp dụng nghiêm ngặt *bên trong* từng khúc để các phép gộp không bao giờ vượt qua ranh giới khúc. Mẫu của GPT-2 :cite:`Radford.Wu.Child.ea.2019`, lưu dưới tên `BPETokenizer.GPT2_PATTERN`, gồm năm nhánh:

<!--en:9c18fa5f-->
Mẫu này mã hóa ba quy ước có chủ đích: mỗi từ giữ lại *khoảng trắng đứng trước* nó (`" the"` thay vì `"the "`) để khoảng cách đi kèm ngay với bản thân từ; chữ cái, chữ số và dấu câu được tách thành các khúc riêng biệt để số và ký hiệu không bao giờ dính vào từ; và các dạng viết rút gọn phổ biến trong tiếng Anh được tách riêng thành những khúc độc lập.

<!--en:d9fa855a-->
Để bật tiền tách token, ta chỉ cần truyền `pattern` vào `BPETokenizer`; :numref:`fig_pretok_pipeline` minh họa toàn bộ quy trình từ văn bản thô đến các ID token. So với lần chạy không ràng buộc, mọi tổ hợp vắt qua ranh giới đều biến mất, giải phóng các vị trí từ vựng đó cho những từ hoàn chỉnh đi kèm khoảng trắng đứng trước. Các phép gộp sớm nhất giờ đây gắn những chữ cái phổ biến vào khoảng trắng đứng trước (`" t"`, `" a"`) hoặc nối các cặp chữ cái thông dụng (`"he"`, `"in"`).

<!--en:024dd1ef-->
![Tiền tách token hoạt động trên một câu thực tế. Biểu thức chính quy trước hết cắt văn bản thành các khúc: từ kèm khoảng trắng đứng trước, dãy chữ số và dấu câu. Sau đó các phép gộp BPE được áp dụng bên trong từng khúc và không bao giờ vượt qua ranh giới khúc.](../img/mdl-rnn-pretokenization-pipeline.svg)

<!--en:0d1dd5e3-->
## Token đặc biệt

<!--en:613a6f50-->
Các quy trình huấn luyện và phục vụ mô hình còn cần một tập nhỏ các token điều khiển mang ý nghĩa đối với *hạ tầng* thay vì bản thân văn bản: `<pad>` đệm các chuỗi ngắn hơn cho bằng độ dài chung của batch, `<bos>` đánh dấu điểm bắt đầu chuỗi, và `<eos>` cho phép mô hình báo hiệu quá trình sinh văn bản đã kết thúc (các bộ giải mã trong :numref:`sec_decoding` theo dõi token này làm tín hiệu dừng). Lớp `BPETokenizer` của chúng ta đặt các ID đặc biệt này *phía trên* dải BPE – một bất biến an toàn có chủ đích nhằm đảm bảo văn bản thông thường không bao giờ vô tình mã hóa thành token đặc biệt. Nếu không, bất kỳ tài liệu hay tin nhắn người dùng nào chứa chuỗi ký tự `"<eos>"` theo nghĩa đen cũng có thể chèn trực tiếp tín hiệu điều khiển vào luồng đầu vào của mô hình, một con đường kinh điển của *tiêm nhiễm prompt* khi văn bản người dùng không tin cậy bị diễn giải thành chỉ dẫn hệ thống. Theo đó, phương thức `encode` của ta coi các chuỗi token đặc biệt là byte thông thường trừ khi nơi gọi truyền tường minh `allow_special=True`, phản chiếu chốt chặn `allowed_special` của `tiktoken` (vốn mặc định ném lỗi).

<!--en:3e924bc0-->
## Bộ tách token trong thực tế

<!--en:13fb945d-->
### Bảng hạng của một bộ tách token thực tế

<!--en:e91f65e7-->
Hầu hết các mô hình ngôn ngữ được triển khai rộng rãi, bao gồm họ GPT và Llama từ phiên bản 3 trở đi, đều dựa trên bộ tách token BPE cấp byte được xây dựng theo đúng hướng này, chỉ khác là được huấn luyện trên các kho ngữ liệu lớn hơn rất nhiều. Bộ tách token của GPT-2 :cite:`Radford.Wu.Child.ea.2019` được lưu gọn dưới dạng bảng tra ánh xạ dãy byte của mỗi token sang hạng gộp của nó, đi kèm biểu thức chính quy tiền tách token và sổ đăng ký token đặc biệt; bên trong nó hoàn toàn không có mạng nơ-ron nào. (Các họ từ con khác như WordPiece hay Unigram lưu thêm quy tắc chuẩn hóa văn bản hoặc xác suất token dùng để chọn giữa các cách phân đoạn cạnh tranh.) Thư viện `tiktoken` của OpenAI cung cấp trực tiếp bảng hạng của GPT-2. Dưới đây, chúng ta kiểm tra các mục nằm ngay sát ranh giới giữa byte đơn và các phép gộp học được – lưu ý rằng dấu gạch dưới mở đầu ở `_mergeable_ranks` cho biết đây là thuộc tính nội bộ có tên có thể thay đổi qua các bản phát hành thư viện.

<!--en:0c9ba6a8-->
Các hạng từ 0 đến 255 tương ứng với từng byte đơn theo một thứ tự hoán vị (GPT-2 liệt kê các ký tự ASCII in được lên trước), tiếp nối từ hạng 256 trở đi bởi các phép gộp đã học theo đúng thứ tự huấn luyện – cùng một bố cục với `BPETokenizer` của chúng ta. Đáng chú ý thay, bốn phép gộp đầu tiên của GPT-2 học từ 40 gigabyte văn bản web (`" t"`, `" a"`, `"he"` và `"in"`) trùng khớp hoàn toàn với bốn phép gộp đầu tiên mà `bpe` học từ một cuốn tiểu thuyết ngắn duy nhất của thế kỷ mười chín, phản ánh tính ổn định của những mẫu ký tự tiếng Anh phổ biến nhất.

<!--en:587543e0-->
### Kiểm chứng bản lập trình của chúng ta

<!--en:74a96cb3-->
Vì bộ tách token BPE được quy định trọn vẹn bởi bảng hạng của nó, ta có thể nạp thẳng bảng hạng công bố của GPT-2 vào bộ mã hóa `BPETokenizer` của chính mình. Mỗi hạng trở thành một ID token, và 256 mục đơn byte xác định phép hoán vị byte. Do bảng công bố chỉ ghi dãy byte cuối cùng của mỗi token chứ không lưu cặp cha đã tạo ra nó, ta khôi phục từng cặp gộp bằng cách phát lại mọi phép gộp có hạng thấp hơn trên dãy byte của token đó cho đến khi còn lại đúng hai mảnh. Chi tiết khôi phục bên dưới có thể đọc lướt; điểm mấu chốt nằm ở ô kiểm chứng ngay tiếp theo.

<!--en:0b549eb7-->
Trên một đoạn văn kiểm tra pha trộn văn xuôi, chữ số, ký tự có dấu, ký hiệu tiền tệ và emoji, bộ mã hóa của chúng ta khớp với `tiktoken` từng token một – một khẳng định được kiểm tra tự động mỗi khi cuốn sách này được biên dịch.

<!--en:46a264d8-->
Các từ vựng thực tế cỡ lớn nén *The Time Machine* tốt đến đâu? Dưới đây, chúng ta so sánh bộ tách token 1024 token của mình với từ vựng 50 257 token của GPT-2 và `o200k_base`, từ vựng khoảng 200 000 token được GPT-4o sử dụng.

<!--en:8fb08157-->
Dù từ vựng của chúng ta nhỏ hơn từ 50 đến 200 lần, nó vẫn đạt khoảng hai phần ba tỷ số nén của chúng vì được huấn luyện chuyên biệt trên cuốn tiểu thuyết ngắn này. Giống như bất kỳ mô hình thống kê nào, bộ tách token là một mô hình nén của phân phối huấn luyện và đạt hiệu quả cao nhất trên văn bản giống với kho ngữ liệu đã dùng để xây dựng nó.

<!--en:08b3018d-->
### Hệ số sinh sản, chữ số và token lỗi

<!--en:d678a6cb-->
Số lượng token trung bình mà một bộ tách token tiêu tốn cho mỗi từ trong một ngôn ngữ nhất định được gọi là *hệ số sinh sản* (fertility) của nó. Vì bộ tách token của GPT-2 được huấn luyện chủ yếu trên văn bản web tiếng Anh, việc dịch cùng một câu sang ba ngôn ngữ dẫn đến số lượng token chênh lệch rõ rệt:

<!--en:643966f8-->
Dưới bộ tách token của GPT-2, một từ tiếng Hy Lạp tiêu tốn khoảng bảy token (mỗi chữ cái Hy Lạp chiếm hai byte UTF-8 và rất ít phép gộp tiếng Hy Lạp được học), so với khoảng một token cho mỗi từ tiếng Anh. Hệ quả là một cửa sổ ngữ cảnh 1024 token chứa được khoảng 900 từ tiếng Anh nhưng chỉ khoảng 140 từ tiếng Hy Lạp, khiến quá trình suy luận vừa chậm hơn vừa đắt đỏ hơn đối với người dùng không sử dụng tiếng Anh. Ngược lại, từ vựng đa ngữ `o200k_base` kéo hệ số sinh sản tiếng Hy Lạp xuống còn khoảng hai token mỗi từ.

<!--en:acbdc9fa-->
Các con số cho thấy những chi tiết tách token tinh tế làm thay đổi điều mà mô hình phải học như thế nào. Trong khi GPT-2 cắt các dãy chữ số tại bất cứ đâu mà BPE tình cờ phát hiện ra các mảnh phổ biến, các bộ tách token mới hơn giới hạn mỗi khúc chữ số ở tối đa ba ký tự ngay trong bước tiền tách token để việc phân đoạn đồng đều hơn:

<!--en:9877d26f-->
Dẫu vậy, cả hai cách phân đoạn đều không thẳng hàng với các cột của phép tính số học theo vị trí, vốn nhóm chữ số từ phải sang trái thành hàng đơn vị, hàng chục và hàng trăm. Dưới giới hạn ba chữ số quét từ trái sang phải, `"12345678"` bị tách thành `"123"`, `"456"` và `"78"`, buộc mô hình ngôn ngữ phải thực hiện phép nhớ qua các ranh giới lệch nhau. Sự lệch pha này là một nguyên nhân quen thuộc gây ra lỗi tính toán ở các mô hình ngôn ngữ, đồng thời giúp giải thích vì sao việc chèn dấu phân cách hàng nghìn chuẩn (`"12,345,678"`) lại có thể làm các tác vụ số học trở nên dễ hơn.

<!--en:f40d0a75-->
Cuối cùng, một mục từ vựng chỉ đáng tin cậy tương ứng với mức độ mô hình được tiếp xúc với nó trong quá trình huấn luyện. Các từ vựng đời đầu của GPT-2 và GPT-3 chứa những token như `" SolidGoldMagikarp"` – một tên người dùng Reddit xuất hiện đủ nhiều trong kho ngữ liệu huấn luyện của *bộ tách token* để giành được một phép gộp riêng, nhưng lại hầu như vắng bóng trong dữ liệu tiền huấn luyện của *mô hình ngôn ngữ*. Một *token lỗi* (glitch token) như vậy vẫn có thể được tạo ra từ prompt của người dùng dù vector embedding của nó hầu như không nhận được cập nhật gradient nào; khi được yêu cầu lặp lại nó, các mô hình đời đầu thường phản hồi né tránh hoặc phát ra những từ chẳng liên quan.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:59f62e29-->
Bộ tách token bắc nhịp giữa văn bản thô và các chuỗi số nguyên mà mạng nơ-ron xử lý. Kích thước từ vựng của nó chi phối sự đánh đổi cốt lõi giữa độ dài chuỗi và kích thước tầng đầu ra, trong khi các từ vựng từ cố định còn gãy đổ trước những từ chưa gặp. BPE cấp byte bắt đầu từ 256 ký hiệu đơn byte, loại bỏ hoàn toàn đầu vào ngoài từ vựng, rồi tham lam gộp các cặp token liền kề phổ biến nhất cho tới khi đạt kích thước từ vựng mục tiêu. Vì bước mã hóa phát lại các phép gộp đã học theo đúng thứ tự hạng, riêng bảng gộp đã đủ xác định bộ tách token. Trong thực tế, một biểu thức chính quy tiền tách token ngăn các phép gộp vượt qua ranh giới từ, và các token điều khiển đặc biệt được gán ID nằm trên dải BPE để văn bản thông thường không thể tổng hợp ra chúng. Bộ tách token thực tế của GPT-2 tuân theo đúng cách xây dựng này ở quy mô lớn hơn, và bản lập trình của chúng ta tái tạo nó khớp từng token; hệ số sinh sản khác nhau giữa các ngôn ngữ, những nét kỳ quặc khi tách chữ số và các token lỗi của nó đều là hệ quả trực tiếp từ dữ liệu huấn luyện cùng quy tắc gộp. Trong mục tiếp theo, ta chuyển sang mô hình hóa các chuỗi token mà bộ tách token tạo ra.

<!--en:2294243a-->
## Bài tập

<!--en:055c6be0-->
1. **Mã hóa theo hạng.** Giả sử một `BPETokenizer` với `vocab_size=258` đã học đúng hai phép gộp: (`b`, `c`) có ID 256, rồi đến (`a`, `b`) có ID 257. *Quy tắc hạng* của `_encode_chunk` luôn áp dụng phép gộp khả dụng có hạng thấp nhất. *Quy tắc cực trái* luôn gộp cặp liền kề nằm bên trái nhất có mặt trong bảng gộp.
    1. Hãy phân đoạn chuỗi "abc" theo từng quy tắc trong hai quy tắc trên.
    1. Hãy cho biết cách phân đoạn mà mọi lần xuất hiện của "abc" trong kho ngữ liệu huấn luyện có được vào cuối quá trình huấn luyện, và nêu quy tắc nào khớp với kết quả đó.

<!--en:01946aa2-->
1. [code] **Vòng khép kín với token đặc biệt.** :numref:`subsec_special-tokens` đặt các token đặc biệt nằm trên dải ID BPE để văn bản thông thường không bao giờ sinh ra chúng. Hãy xây dựng một `BPETokenizer` có `specials` bổ sung thêm dấu phân tách tài liệu `<sep>` bên cạnh ba token mặc định, rồi huấn luyện nó trên `raw_text`. Gọi `x` là hai tài liệu ngắn được nối với nhau bằng `<sep>`.
    1. Hãy mã hóa `x` một lần có và một lần không có `allow_special=True`, rồi kiểm tra rằng cả hai dãy ID đều giải mã về `x`.
    1. Hãy mã hóa lại văn bản vừa giải mã một lần có `allow_special=True` và một lần không có đối số đó. Mỗi lần mã hóa lại tái tạo dãy ID nào trong hai dãy ở ý trước? Hãy nêu ý nghĩa của kết quả này đối với một quy trình giải mã đầu ra của mô hình rồi sau đó đưa văn bản ấy quay lại làm đầu vào.
    1. `tiktoken` ném lỗi khi một chuỗi đặc biệt xuất hiện trong văn bản không được phép chứa nó, trong khi `encode` coi chuỗi đó là các byte thông thường. Hãy nêu một tình huống mà mỗi chính sách tỏ ra ưu việt hơn.

    *Phỏng theo Andrej Karpathy, [minbpe](https://github.com/karpathy/minbpe/blob/master/exercise.md), Bước 4.*

<!--en:201710d9-->
1. [code] **Cắt khúc chữ số.** Hãy tách token các prompt phép cộng "1234+5678=", "1234+567=" và "567+678=" cùng các tổng của chúng là "6912", "1801" và "1245" bằng hai bảng mã `gpt2` và `o200k_base` của `tiktoken`, viết rõ ranh giới token của từng con số.
    1. Dưới giới hạn ba chữ số của `o200k_base`, hãy gắn nhãn cho mỗi token chữ số bằng các hàng giá trị (hàng đơn vị, hàng chục, hàng trăm, hàng nghìn) mà nó bao phủ. Với mỗi prompt, hãy cho biết liệu các token ở vị trí tương ứng của hai số hạng và của tổng có bao phủ cùng các hàng giá trị hay không. Hãy giải thích điều gì trục trặc đối với một mô hình cộng từng token một khi chúng không khớp nhau.
    1. Hãy đề xuất một quy tắc tiền tách token giúp căn chỉnh các token thẳng hàng với giá trị theo vị trí, và nêu một nhược điểm của quy tắc đó.

<!--en:3f0c9434-->
1. **Token lỗi.** :numref:`subsec_fertility-digits-glitch` lý giải token lỗi là hệ quả của một chuỗi xuất hiện thường xuyên trong kho ngữ liệu huấn luyện của bộ tách token nhưng lại hiếm trong kho ngữ liệu của mô hình ngôn ngữ.
    1. Vì sao quy tắc gộp của `BPETokenizer.train` biến một chuỗi như vậy thành một token duy nhất thay vì nhiều mảnh, và bước tiền tách token đóng vai trò gì trong việc ấn định phạm vi của token đó?
    1. Hãy đề xuất một phép kiểm tra giúp phát hiện các token lỗi khi cho trước bảng embedding đã huấn luyện và kho ngữ liệu huấn luyện của mô hình, đồng thời nêu đóng góp của từng đầu vào trong hai đầu vào đó.

<!--en:8a0696c5-->
1. [code] **Nghiên cứu cắt bỏ tiền tách token.** ● Hãy chia `raw_text` thành 90% đầu và 10% cuối. Trên phần đầu, hãy huấn luyện hai bộ tách token 4096 token chỉ khác nhau ở mẫu biểu thức chính quy: một bộ không dùng mẫu như cách `big` đã được huấn luyện, và một bộ dùng `BPETokenizer.GPT2_PATTERN`.
    1. Hãy liệt kê 20 token dài nhất mà mỗi bộ tách token học được, và đánh dấu những token trải dài qua nhiều hơn một từ.
    1. Hãy đo xem bộ nào trong hai bộ nén phần đầu tốt hơn, và giải thích kết quả dựa trên quy tắc gộp.
    1. Hãy đo số byte trên mỗi token của cả hai bộ tách token trên 10% cuối. Bộ tách token nào đánh mất tỷ lệ độ nén lớn hơn trên phần văn bản để riêng này, và bộ nào nén phần đó tốt hơn? Hãy liên hệ cả hai câu trả lời với danh sách các token mà bạn đã liệt kê.
   :exlabel:`ex_text-sequence-pretok-ablation`

<!--en:a79a5e6c-->
[Thảo luận](https://d2l.discourse.group/t/115)

<!--en:72fc827f-->
[Thảo luận](https://d2l.discourse.group/t/3857)

<!--en:2e3bf10e-->
[Thảo luận](https://d2l.discourse.group/t/3858)

<!--en:68c9fff8-->
[Thảo luận](https://d2l.discourse.group/t/18011)

<!--en:b880710c-->
Từ văn bản đến token<br>**ký tự so với từ · byte UTF-8 · mã hóa cặp byte (BPE) · cây gộp · tiền tách token bằng regex · token đặc biệt · bộ tách token thực tế**

<!--en:c5df1d38-->
::: {.slide title="Vì sao tách token là bộ phận cấu thành của mô hình"}

<!--en:687ed302-->
[Động lực và mô hình tư duy cốt lõi]{.kicker}

<!--en:6c0bcf33-->
- **Dung lượng tham số embedding và đầu ra:** Mỗi token trong $\mathcal{V}$ chiếm một hàng trong $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ và một cột trong $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$ ($89\%$ số tham số RNN trong §{sec_rnn} của chúng ta).

<!--en:765544b8-->
- **Tầm ngữ cảnh hiệu dụng ($T$):** Tách *The Time Machine* thành ký tự sinh ra $173{,}428$ bước thời gian, buộc sự hòa hợp chủ ngữ–động từ phải bắc cầu qua hàng chục lần cập nhật hồi tiếp.

<!--en:4625272f-->
- **Độ bền vững với từ vựng mở:** Tách thành $32{,}775$ từ nguyên vẹn ($4{,}579$ loại từ) sẽ gãy đổ trước bất kỳ từ mới nào (*ngoài từ vựng*, OOV) lúc kiểm tra; BPE từ con nội suy mượt mà với không trường hợp OOV nào.

<!--en:43257b51-->
::: {.slide title="Thu nạp và chuẩn hóa The Time Machine"}

<!--en:ddf983e8-->
[Quy trình xử lý kho ngữ liệu]{.kicker}

<!--en:f0ecf98e-->
Kho ngữ liệu xuyên suốt của chúng ta là *The Time Machine* của H. G. Wells (~30 000 từ, 178 979 byte UTF-8). Các quy trình ký tự/từ cổ điển chuẩn hóa văn bản mạnh tay, trong khi bộ tách token BPE cấp byte xử lý `raw_text` không mất mát thông tin:

<!--en:87e5f770-->
::: {.slide title="Thu nạp và chuẩn hóa The Time Machine (tiếp)"}

<!--en:ddf983e8-2-->
[Quy trình xử lý kho ngữ liệu]{.kicker}

<!--en:25194be8-->
**Vì sao chuẩn hóa mạnh tay lại mong manh:** Việc tước bỏ ký tự phi ASCII và gộp chữ hoa về chữ thường (`re.sub('[^A-Za-z]+', ' ', text).lower()`) xóa sạch dấu câu, chữ số, cú pháp mã nguồn và sự phân biệt danh từ riêng (*"Bill"* so với *"bill"*).

<!--en:be62a7e9-->
::: {.slide title="Đánh đổi độ mịn: ký tự so với từ"}

<!--en:b4667169-->
[Hai đầu của phổ biểu diễn]{.kicker}

<!--en:07ad7c79-->
Tách token cấp ký tự và cấp từ nằm ở hai thái cực đối lập trên đường cong đánh đổi giữa kích thước từ vựng $|\mathcal{V}|$ và độ dài chuỗi kho ngữ liệu $T$:

<!--en:4a151020-->
- **Ký tự ($|\mathcal{V}| = 27$, $T = 173{,}428$):** Tầng đầu ra cực nhỏ và không có chữ cái ASCII lạ, nhưng chuỗi dài gấp $5.3\times$ với từng token hầu như không mang ý nghĩa ngữ nghĩa.

<!--en:2ee31384-->
- **Từ ($|\mathcal{V}| = 4{,}579$, $T = 32{,}775$):** Chuỗi gọn với các token giàu ngữ nghĩa, nhưng các biến tố (*"traveller"*, *"travellers"*, *"travelled"*) làm phân mảnh số đếm và từ mới lúc kiểm tra bị rơi ra ngoài từ vựng (OOV).

<!--en:9435dd87-->
::: {.slide title="Đánh chỉ số cổ điển: lớp Vocab và cơ chế dự phòng `<unk>`"}

<!--en:dd7219fe-->
[Từ vựng từ và ký tự cổ điển]{.kicker}

<!--en:3bf46470-->
- **Sự sụp đổ vào `<unk>`:** Ánh xạ mọi từ hiếm (`< min_freq`) hoặc chưa từng gặp về chỉ số `0 (<unk>)` xóa bỏ gốc hình thái và phải chịu khoản phạt đánh vần từng ký tự tường minh khi đánh giá (§{sec_language-model}).

<!--en:004dc7d1-->
::: {.slide title="Byte UTF-8: bảng chữ cái cơ sở phổ quát gồm 256 ký hiệu"}

<!--en:9629dbf7-->
[Văn bản dưới dạng byte]{.kicker}

<!--en:60b487f9-->
- **Đảm bảo không có OOV:** Vì một byte nhận $2^8 = 256$ giá trị, mọi chuỗi thuộc bất kỳ hệ chữ viết, mã nguồn hay emoji nào đều phân rã không mất mát thành các ID `0..255`.

<!--en:6bfa9556-->
- **Độ rộng byte thay đổi:** UTF-8 dùng 1 byte cho ASCII, 2 byte cho chữ Latin có dấu/chữ Hy Lạp, 3 byte cho chữ Hán–Nhật–Hàn và 4 byte cho emoji ($178{,}979$ byte trên toàn bộ tiểu thuyết ngắn).

<!--en:49380f49-->
::: {.slide title="Mã hóa cặp byte (BPE): gộp cặp tham lam"}

<!--en:8c1c33a5-->
[Thuật toán BPE]{.kicker}

<!--en:015fa25a-->
- **Nén tham lam lặp (Sennrich và cộng sự, 2016):** Bắt đầu từ 256 token đơn byte (`0..255`). Ở mỗi bước, kiểm đếm mọi cặp token liền kề, gộp cặp xuất hiện nhiều nhất thành một ID token mới (`256, 257, ...`), và lặp lại cho đến khi đạt $|\mathcal{V}|$.

<!--en:bb1a1b0b-->
- **Giảm độ dài kho ngữ liệu:** Thay thế một cặp có số lần xuất hiện $c$ ở mọi nơi giúp rút ngắn chuỗi huấn luyện đi $c$ token (trừ các chỗ tự chồng lấp trên chuỗi lặp như `'aaa'`).

<!--en:6c684c8a-->
- **ID token chính là hạng gộp:** Vì các ID được gán tuần tự (`256, 257, ...`), ID nguyên của một token ghi lại đúng thứ tự hạng mà phép gộp của nó được học.

<!--en:9ec3102d-->
::: {.slide title="Cây gộp phân cấp và cơ chế dự phòng về byte"}

<!--en:82d8ec4e-->
[Khái quát hóa cấp từ con]{.kicker}

<!--en:29e155ff-->
Vì các phép gộp sau kết hợp những token do các phép gộp trước tạo ra (`'h'` + `'ug'` $\to$ `'hug'`), từ vựng BPE đã huấn luyện xác định một tập hợp các **cây gộp** nhị phân có gốc tại 256 byte thô:

<!--en:0682a310-->
- **Tổ hợp hình thái:** Trên văn bản mới hoặc có biến tố, `"hugs"` phát lại phép gộp 1 (`u`+`g` $\to$ `ug`) và phép gộp 2 (`h`+`ug` $\to$ `hug`), phân đoạn gọn gàng thành gốc từ + hậu tố `[b'hug', b's']`.

<!--en:121714ff-->
- **Dự phòng êm đẹp về byte:** Từ hiếm `"bun"` không chia sẻ phép gộp đã học nào, nên vẫn giữ nguyên ba token byte riêng lẻ `[b'b', b'u', b'n']` thay vì sụp về `<unk>`.

<!--en:0ad0d1d2-->
::: {.slide title="Lập trình bước gộp cặp từ trái sang phải"}

<!--en:c8bf2621-->
[Lập trình từ đầu]{.kicker}

<!--en:c737813e-->
Huấn luyện và mã hóa BPE dùng chung một thao tác nguyên thủy là `_merge(ids, pair, new_id)`:

<!--en:42fa0a88-->
- **Ngữ nghĩa không chồng lấp từ trái sang phải:** Mỗi khi `(ids[i], ids[i + 1]) == pair`, ta nối thêm `new_id` và tiến `i += 2`; do đó trên `[a, a, a]`, việc gộp `(a, a)` cho kết quả `[aa, a]` thay vì các cặp chồng lấp.

<!--en:1b4a0f4f-->
- **Bố cục trạng thái trong `BPETokenizer`:** `self.vocab` ánh xạ mỗi ID `0..vocab_size-1` sang dãy `bytes` thô của nó (`vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]`), còn `self.merges` ánh xạ `(id_a, id_b) -> new_id`.

<!--en:b840324c-->
::: {.slide title="Huấn luyện BPE với các khúc gắn trọng số tần suất"}

<!--en:c8bf2621-2-->
[Lập trình từ đầu]{.kicker}

<!--en:fb8b38f2-->
Để huấn luyện `vocab_size - 256` phép gộp, ta kiểm đếm các khúc tiền tách token duy nhất một lần qua `collections.Counter` và nhân trọng số mỗi cặp liền kề bên trong khúc với tần suất `w` của khúc đó trong kho ngữ liệu:

<!--en:f9185cbd-->
**Vì sao cần khử trùng lặp các khúc?** Một khi tiền tách token bằng regex chia kho ngữ liệu thành các khúc từ, một từ phổ biến như `" the"` xuất hiện hàng nghìn lần; nhân trọng số số đếm cặp theo tần suất khúc `w` giúp xử lý `" the"` chỉ một lần mỗi vòng lặp thay vì hàng nghìn lần.

<!--en:be5e8c60-->
::: {.slide title="Mã hóa văn bản mới tuân thủ nghiêm ngặt thứ tự hạng gộp"}

<!--en:c7da86fb-->
[Cơ chế mã hóa và giải mã]{.kicker}

<!--en:6921f43a-->
::: {.slide title="Mã hóa văn bản mới tuân thủ nghiêm ngặt thứ tự hạng gộp (tiếp)"}

<!--en:c7da86fb-2-->
[Cơ chế mã hóa và giải mã]{.kicker}

<!--en:fa0e51df-->
Để mã hóa một khúc byte bất kỳ, `_encode_chunk` lặp đi lặp lại việc gộp cặp liền kề có **hạng gộp thấp nhất** (`new_id` nhỏ nhất) cho tới khi không còn cặp liền kề nào xuất hiện trong `self.merges`:

<!--en:c7394c96-->
- **Bảng gộp chính là bộ tách token:** Quá trình mã hóa không bao giờ tra số đếm kho ngữ liệu, mà chỉ dùng hạng gộp.

<!--en:28a64250-->
- **Vì sao thứ tự hạng là bắt buộc:** Trong lúc huấn luyện, phép gộp $r$ được học trên các chuỗi mà mọi phép gộp $< r$ *đã* được thực hiện triệt để; áp dụng cặp có hạng thấp nhất trước sẽ tái hiện trung thực quá trình huấn luyện.

<!--en:a658ca52-->
::: {.slide title="BPE không ràng buộc học được gì trên tiểu thuyết của Wells"}

<!--en:27c2d927-->
[Hành vi thực nghiệm trên văn xuôi]{.kicker}

<!--en:e3ed9e4d-->
Huấn luyện từ vựng BPE 1024 token ($1024 - 256 = 768$ phép gộp) trực tiếp trên văn bản thô của *The Time Machine* cho thấy tiến trình rõ nét từ các cặp ký tự phổ biến tới những từ đặc thù miền:

<!--en:215f957a-->
- **Các phép gộp sớm nhất (`256..263`):** Các cặp chữ cái tiếng Anh thông dụng và đuôi từ kèm khoảng trắng theo sau (`b'e '`, `b'th'`, `b't '`, `b'in'`, `b'd '`, `b'er'`).

<!--en:03b4d7c7-->
- **Các phép gộp cuối cùng (`1016..1023`):** Các gốc từ và từ hoàn chỉnh kèm khoảng trắng theo sau (`b'ering '`, `b'door'`, `b'after '`).

<!--en:8fb6d105-->
- **Hãy lưu ý khiếm khuyết:** Token `[b'Time Traveller ']` đã gộp dính hai từ riêng biệt và một khoảng trắng theo sau thành một mục từ vựng duy nhất.

<!--en:eebc07b5-->
::: {.slide title="Quy luật nén tăng theo hàm logarit của kích thước từ vựng"}

<!--en:9401b14d-->
[Độ nén so với dung lượng từ vựng]{.kicker}

<!--en:e577d933-->
Vì BPE gán ID tuần tự theo thứ tự huấn luyện, chỉ giữ lại các phép gộp có ID $< |\mathcal{V}|$ từ lần chạy 4096 token sẽ cho ra chính xác bộ tách token cỡ $|\mathcal{V}|$:

<!--en:b73e8d96-->
- **Mức tăng logarit sau mỗi lần nhân đôi:** Vẽ số byte UTF-8 trên mỗi token theo $\log |\mathcal{V}|$ từ $256 \to 4{,}096$ tạo thành đường gần như thẳng: mỗi lần nhân đôi $|\mathcal{V}|$ tăng thêm khoảng $0.7$–$1$ byte/token.

<!--en:afddaa28-->
- **Số đếm cận biên giảm dần:** Phép gộp 256 thu gọn hàng nghìn lần xuất hiện của `b'e '`, trong khi phép gộp 4095 chỉ thu gọn vài lần xuất hiện.

<!--en:136b7699-->
- **Lưu ý về quá khớp trong miền:** Đánh giá trên chính văn bản huấn luyện sẽ ưu ái các $|\mathcal{V}|$ lớn vì 4096 phép gộp ghi nhớ những cụm từ riêng của cuốn tiểu thuyết.

<!--en:15b5ac8f-->
::: {.slide title="Vì sao BPE không ràng buộc tràn qua ranh giới từ"}

<!--en:46fc583e-->
[Động lực của tiền tách token]{.kicker}

<!--en:17deb797-->
Khi không có ràng buộc ranh giới, 78 trong số 768 phép gộp học được ở từ vựng 1024 token vắt ngang qua một khoảng trắng bên trong giữa nhiều từ:

<!--en:d8434300-->
- **Vì sao token đa từ làm hại khả năng khái quát hóa:** Các chỗ từ vựng tiêu vào `'of the '`, `'in the '` và `'to the '` không thể dùng để biểu diễn từ mang nội dung, đồng thời từ `"of"` bị phân mảnh thành hàng chục ID token không tương thích tùy thuộc vào từ theo sau nó.

<!--en:b76b3b77-->
::: {.slide title="Vì sao BPE không ràng buộc tràn qua ranh giới từ (tiếp)"}

<!--en:46fc583e-2-->
[Động lực của tiền tách token]{.kicker}

<!--en:ab94b41d-->
- **Biểu thức chính quy 5 nhánh của GPT-2 (`GPT2_PATTERN`):** Tách riêng các dạng viết rút gọn (`'s`, `'ve`, `'ll`), gắn mỗi **khoảng trắng đứng trước** vào dãy chữ cái theo sau (` ?\p{L}+`) hoặc dãy chữ số theo sau (` ?\p{N}+`), cô lập dấu câu (` ?[^\s\p{L}\p{N}]+`), và giới hạn các phép gộp BPE nghiêm ngặt *bên trong* từng khúc.

<!--en:d86510d0-->
::: {.slide title="Quy trình tiền tách token bằng regex trong BPE thực tế"}

<!--en:ad007263-->
[Kết quả BPE có tiền tách token]{.kicker}

<!--en:6abd8e1e-->
Truyền `pattern=BPETokenizer.GPT2_PATTERN` loại bỏ hoàn toàn mọi tổ hợp vắt qua ranh giới và phân bổ lại các vị trí từ vựng đó cho những từ hoàn chỉnh kèm khoảng trắng đứng trước:

<!--en:d6fbb701-->
- **Không còn token vượt ranh giới:** `len(crossers)` giảm từ $78 \to 0$, được thay bằng các token từ nguyên vẹn sạch sẽ như `' Traveller'`, `' Machine'` và `' Morlocks'`.

<!--en:333fda5b-->
- **Quy ước khoảng trắng đứng trước:** Các phép gộp sớm nhất trở thành `b' t'`, `b' a'`, `b'he'`, `b'in'` – gắn khoảng trắng phía trước vào đầu từ để bước giải mã không bao giờ cần quy tắc chèn khoảng trắng thủ công.

<!--en:75138c95-->
::: {.slide title="Token điều khiển đặc biệt và an toàn chống tiêm nhiễm prompt"}

<!--en:9df4157a-->
[Bất biến hạ tầng và bảo mật]{.kicker}

<!--en:8d2eebaa-->
- **Cô lập ID phía trên các phép gộp BPE:** Các token đặc biệt (`<pad>`, `<bos>`, `<eos>`) nằm tại các ID `1024..1026`, nên các phép gộp byte thông thường không bao giờ tổng hợp ra được ID điều khiển.

<!--en:43015c2e-->
- **Chốt chặn `allow_special` tường minh:** Theo mặc định (`allow_special=False`), `"<bos>"` được mã hóa thành 5 byte ASCII theo nghĩa đen `[60, 98, 111, 115, 62]`, chặn đứng việc tiêm nhiễm prompt bằng token điều khiển.

<!--en:8f43cf9f-->
::: {.slide title="Bên trong bảng hạng thực tế của GPT-2 (tiktoken)"}

<!--en:d90a67d3-->
[Kiểm chứng thực tế]{.kicker}

<!--en:498776e8-->
Các bộ tách token BPE cấp byte thực tế (GPT-2/3/4, Llama 3) không lưu trọng số nơ-ron nào – chỉ lưu từ điển ánh xạ chuỗi byte $\to$ hạng, biểu thức chính quy tiền tách token và bảng ánh xạ token đặc biệt:

<!--en:f9b081ab-->
- **Thống kê tiếng Anh phổ quát:** Bốn phép gộp đầu tiên của GPT-2 huấn luyện trên 40 GB WebText (`b' t'`, `b' a'`, `b'he'`, `b'in'` ở các hạng `256..259`) **giống hệt** bốn phép gộp đầu tiên mà bộ tách token của chúng ta học trên một cuốn tiểu thuyết ngắn năm 1895.

<!--en:c10788fa-->
- **Khớp tuyệt đối:** Nạp 50 257 hạng của GPT-2 vào `BPETokenizer.from_tiktoken('gpt2')` cho kết quả khớp `tiktoken` từng token một trên văn xuôi, số thập phân, dấu phụ, ký hiệu tiền tệ và emoji.

<!--en:4de4ee11-->
::: {.slide title="Tỷ số nén trong miền so với các bộ tách token thực tế đa dụng"}

<!--en:1cd90361-->
[Hệ số sinh sản liên bộ tách token và liên ngôn ngữ]{.kicker}

<!--en:5769150b-->
So sánh bộ tách token tiểu thuyết 1024 token của chúng ta với từ vựng `gpt2` 50k và `o200k_base` 200k (GPT-4o) của OpenAI làm nổi bật hiệu quả nén theo miền và **hệ số sinh sản** (số token trên mỗi từ) liên ngôn ngữ:

<!--en:c1a4e08a-->
- **Thích nghi miền:** BPE trong miền 1k của chúng ta đạt $2.72$ byte/token – xấp xỉ hai phần ba độ nén của các từ vựng lớn hơn $50\times$ và $200\times$ ($4.06$ và $4.20$ byte/token).

<!--en:69eb5960-->
- **Cái giá hệ số sinh sản đa ngữ:** Dưới `gpt2` thiên về tiếng Anh, tiếng Hy Lạp cần **$7.33$ token/từ** so với $1.14$ của tiếng Anh (lượng văn bản nhét vừa một cửa sổ ngữ cảnh cố định ít hơn $6.4\times$ và chi phí suy luận cao gấp $6.4\times$); từ vựng đa ngữ `o200k_base` cắt giảm hệ số sinh sản tiếng Hy Lạp xuống $1.89$.

<!--en:f030f707-->
::: {.slide title="Cạm bẫy: lệch hàng giá trị chữ số và token lỗi"}

<!--en:d4bc3e62-->
[Cạm bẫy hệ thống trong thực tế]{.kicker}

<!--en:474a4782-->
Những lựa chọn tách token từ con giải thích trực tiếp hai hành vi kỳ lạ nổi tiếng của các mô hình ngôn ngữ lớn hiện đại:

<!--en:dfb80c58-->
- **Số học và việc cắt khúc chữ số từ trái sang phải:** `o200k_base` giới hạn dãy chữ số tối đa 3 ký tự từ trái sang phải, tách `"12345678"` thành `['123', '456', '78']` – lệch với các hàng giá trị theo vị trí từ phải sang trái (`12,345,678`), buộc phép nhớ phải dịch qua các ranh giới token thiếu nhất quán.

<!--en:373db615-->
- **Token lỗi (`' SolidGoldMagikarp'`):** Khi một chuỗi (chẳng hạn tên người dùng Reddit có tần suất cao) xuất hiện dày đặc trong dữ liệu thu thập để huấn luyện *bộ tách token* nhưng lại bị lọc khỏi kho ngữ liệu tiền huấn luyện của *mô hình ngôn ngữ*, nó chiếm một ID token riêng (`43453`) mà hàng embedding $\mathbf{E}_{43453}$ vẫn giữ nguyên trạng thái khởi tạo ngẫu nhiên lúc kiểm tra.

<!--en:8e30207a-->
::: {.slide title="Kiểm tra khái niệm: thứ tự hạng BPE, regex và hệ số sinh sản"}

<!--en:929b7671-->
[Kiểm tra mức độ hiểu bài]{.kicker}

<!--en:1d1aa995-->
Hãy kiểm tra mức độ hiểu của bạn về cơ chế mã hóa BPE và tiền tách token thực tế:

<!--en:1b186310-->
1. **Thứ tự hạng so với cặp cực trái:** Giả sử bộ tách token BPE học hai phép gộp theo thứ tự: `('b', 'c') -> 256` (hạng 256) rồi đến `('a', 'b') -> 257` (hạng 257). Chuỗi `"abc"` được phân đoạn thế nào theo (a) quy tắc hạng thấp nhất đúng đắn so với (b) quy tắc ngây thơ luôn gộp cặp áp dụng được nằm bên trái nhất? Quy tắc nào khớp với trạng thái cuối quá trình huấn luyện?

<!--en:707f2b15-->
2. **Lần vết tiền tách token GPT-2:** `BPETokenizer.GPT2_PATTERN` cắt câu `"I've got 1234 cats!"` thành chính xác những khúc nào trước khi các phép gộp BPE chạy?

<!--en:f1ba4425-->
3. **Sức chứa cửa sổ ngữ cảnh:** Nếu một LLM có cửa sổ ngữ cảnh 1024 token và dùng bộ tách token `gpt2` (hệ số sinh sản tiếng Anh $1.14$ token/từ, tiếng Hy Lạp $7.33$ token/từ), khoảng bao nhiêu từ tiếng Anh so với bao nhiêu từ tiếng Hy Lạp nhét vừa một cửa sổ ngữ cảnh?

<!--en:557b98b6-->
**Đáp án:**

<!--en:a9d9cabd-->
1. **(a) Quy tắc hạng thấp nhất:** Gộp `('b', 'c')` (hạng 256 < 257) trước để tạo `['a', 'bc']` (`[97, 256]`), khớp với lúc huấn luyện (nơi mọi `'bc'` đã được gộp hết trước khi `('a', 'b')` từng được đếm). **(b) Quy tắc cực trái:** Gộp sai `('a', 'b')` trước thành `['ab', 'c']`.

<!--en:0ae1eea9-->
2. **Sáu khúc:** `['I', "'ve", ' got', ' 1234', ' cats', '!']` (phần rút gọn được tách riêng, khoảng trắng đứng trước gắn vào từng từ và dãy chữ số, dấu câu cuối được cô lập).

<!--en:92e74664-->
3. **~898 từ tiếng Anh so với ~140 từ tiếng Hy Lạp:** $1024 / 1.14 \approx 898$ từ bằng tiếng Anh, so với $1024 / 7.33 \approx 140$ từ bằng tiếng Hy Lạp – giảm $6.4\times$ độ dài ngữ cảnh hiệu dụng.

<!--en:af43e260-->
::: {.slide title="Tóm tắt: so sánh các lược đồ tách token"}

<!--en:408fcbdb-->
[Các ý chính của mục]{.kicker}

<!--en:6eb2bee8-->
| Lược đồ tách token | Bảng chữ cái cơ sở | Kích thước từ vựng $|\mathcal{V}|$ (*Time Machine*) | Độ dài chuỗi $T$ | Hành vi ngoài từ vựng (OOV) | Đánh đổi kiến trúc chính |

<!--en:01233e9d-->
| **Cấp ký tự** | Ký tự ASCII chuẩn hóa / Unicode | $27$ (đã chuẩn hóa) đến $\sim 150\textrm{k}$ (Unicode) | $173{,}428$ | Không có trên ASCII; gãy đổ trên hệ chữ Unicode chưa gặp | Tầng softmax cực nhỏ, nhưng chuỗi dài gấp $5\times$ và yếu về ngữ nghĩa |

<!--en:cc6d03f5-->
| **Cấp từ** | Các loại từ tách theo khoảng trắng | $4{,}579 + \texttt{<unk>}$ (không bị chặn theo kho ngữ liệu) | $32{,}775$ | Từ chưa gặp sụp về `<unk>` | Chuỗi ngắn, nhưng tầng softmax khổng lồ và thưa dữ liệu nghiêm trọng do OOV/biến tố |

<!--en:791b42e3-->
| **Byte UTF-8 thô** | Các byte đơn `0..255` | $256$ (phổ quát cố định) | $178{,}979$ | **Không có OOV** trên mọi chuỗi ở mọi ngôn ngữ | Độ phủ phổ quát, nhưng chuỗi dài gấp $5.5\times$ (dài thêm $2\text{--}4\times$ với ký tự phi ASCII) |

<!--en:4b1d8442-->
::: {.slide title="Tóm tắt: so sánh các lược đồ tách token (tiếp)"}

<!--en:408fcbdb-2-->
[Các ý chính của mục]{.kicker}

<!--en:6eb2bee8-2-->
| Lược đồ tách token | Bảng chữ cái cơ sở | Kích thước từ vựng $|\mathcal{V}|$ (*Time Machine*) | Độ dài chuỗi $T$ | Hành vi ngoài từ vựng (OOV) | Đánh đổi kiến trúc chính |

<!--en:fcd4993c-->
| **BPE không ràng buộc** | Byte UTF-8 + gộp cặp tham lam | Siêu tham số tùy chọn (ví dụ: $1{,}024$) | $\sim 62{,}000$ | **Không có OOV** (gốc từ mới quay về byte) | Gộp quá đà qua khoảng trắng (`'of the '`), làm phân mảnh thống kê từ đơn |

<!--en:913d123b-->
| **BPE có tiền tách token (GPT-2 / Llama 3)** | Khúc regex + BPE cấp byte + token đặc biệt ID cao | $1{,}024 + 3$ (của ta) hoặc $50\textrm{k}\text{--}200\textrm{k}$ (thực tế) | $65{,}741$ ($2.72$ B/tok) | **Không có OOV** + token đặc biệt an toàn trước tiêm nhiễm prompt | Chuẩn công nghiệp cân bằng giữa nén chuỗi, chi phí softmax và từ vựng mở |
