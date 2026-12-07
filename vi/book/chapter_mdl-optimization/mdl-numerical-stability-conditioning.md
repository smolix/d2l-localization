<!--en:19cb6299-->
# Tính ổn định số và tính điều kiện

<!--en:93276587-->
Mọi phép tính trong chương này từ đầu đến giờ đều chạy bằng số học dấu phẩy động, nhưng ta vẫn đọc kết quả như thể chúng là các số thực chính xác. Trong phần lớn trường hợp, giả định thuận tiện đó hoạt động trơn tru. Tuy nhiên, đôi khi giá trị mất mát huấn luyện bỗng biến thành `NaN`, hoặc một bộ giải hệ tuyến tính trả về kết quả trông hoàn toàn hợp lý nhưng thực chất lại sai lệch nghiêm trọng. Trong mục này, chúng ta đặt câu hỏi khi nào số học độ chính xác hữu hạn – chứ không phải thuật toán tối ưu hóa – quyết định đáp số nhận được, và ta có thể xử lý vấn đề đó như thế nào.

<!--en:a75f84f1-->
Hai ví dụ nhỏ cho thấy hai con đường mà rắc rối số học xuất hiện. Thứ nhất, ba logit $(1000, 1001, 1002)$ xác định một phép tính softmax hết sức bình thường với các xác suất $(0.09, 0.24, 0.67)$. Thế nhưng nếu ta tính trực tiếp theo đúng công thức sách giáo khoa, máy tính sẽ trả về ba giá trị `NaN`, ngay cả ở độ chính xác kép (fp64). Thứ hai, hàm `np.linalg.solve` khi áp dụng cho một hệ phương trình tuyến tính cỡ $12\times12$ lại trả về nghiệm sai lệch tới 30%, mặc dù đó là nghiệm chính xác của một hệ chỉ khác hệ ban đầu ở chữ số thập phân thứ mười bảy. Sự cố đầu tiên làm quá trình huấn luyện dừng đột ngột vì mất mát bằng `NaN`; sự cố thứ hai âm thầm lọt qua mà không hề bị phát hiện.

<!--en:0a0b2a1b-->
Hai sự cố này bắt nguồn từ những nguyên nhân khác hẳn nhau về bản chất. Công thức softmax ngây thơ phải đi qua số trung gian $e^{1000}$, một con số quá lớn vượt ngoài khả năng lưu trữ của mọi định dạng dấu phẩy động tiêu chuẩn, trong khi một cách viết lại tương đương về mặt đại số không bao giờ tạo ra $e^{1000}$ lại đạt độ chính xác tới vài đơn vị ở chữ số cuối cùng. Trái lại, hệ phương trình tuyến tính cỡ $12\times12$ kia nhạy cảm đến mức chỉ một sai số làm tròn ở chữ số thứ mười sáu của dữ liệu đầu vào cũng đủ làm dịch chuyển chữ số đầu tiên của nghiệm, và không một cách viết lại bộ giải nào có thể xóa bỏ độ nhạy cố hữu ấy.

<!--en:c6fc45f0-->
Để phân biệt hai tình huống này, trước hết chúng ta khảo sát cách máy tính lưu trữ số thực và lượng sai số phát sinh sau mỗi phép làm tròn. Tiếp đó, ta viết lại hàm softmax và entropy chéo sao cho chúng không bao giờ đi qua những con số vượt quá khả năng biểu diễn của định dạng, đồng thời viết lại công thức phương sai để không bao giờ phải trừ hai số lớn xấp xỉ bằng nhau. Sau đó, ta đưa vào một thước đo độ nhạy – số điều kiện của một hàm số – giúp tách bạch một thuật toán tồi với một bài toán khó tự thân. Cuối cùng, ta thấy số điều kiện của hệ tuyến tính chi phối đồng thời số chữ số chính xác mà bài toán bình phương tối thiểu giữ lại được và, giống như trong :numref:`sec_mdl-gradient-based-optimization`, số bước lặp mà phương pháp hạ gradient cần thực hiện. Nếu như :numref:`sec_numerics` trình bày cách các quy trình huấn luyện hiện đại vận dụng những định dạng độ chính xác thấp trong thực tế, thì tại đây ta lý giải vì sao các phép tính trên những định dạng đó thành công hay thất bại.

<!--en:f908a5f0-->
Ba ý tưởng quan trọng hơn bất kỳ công thức đơn lẻ nào: mô hình làm tròn tương đối cho số học dấu phẩy động, nguyên lý rằng một thuật toán bất ổn định đã dẫn dắt một bài toán có điều kiện tốt đi vòng qua một bước trung gian có điều kiện xấu, và cận liên hệ sai số nghiệm của bộ giải với độ nhạy của bài toán. Các tiểu mục bàn về thứ tự lấy tổng và điều chuẩn ridge có thể đọc lướt trong lần đọc đầu tiên.

<!--en:57f84458-->
## Số học dấu phẩy động

<!--en:b0a7f44b-->
### Biểu diễn và khoảng cách lưới

<!--en:d58287d2-->
Máy tính thực sự lưu trữ thứ gì khi ta yêu cầu nó lưu con số $1.1$? Cơ chế này dễ quan sát nhất trên một định dạng nhị phân minh họa chỉ giữ lại hai bit sau dấu chấm nhị phân. Giữa $1$ và $2$, định dạng này chỉ lưu được đúng bốn giá trị: $(1.00)_2=1$, $(1.01)_2=1.25$, $(1.10)_2=1.5$ và $(1.11)_2=1.75$. Nhân bốn giá trị này với các lũy thừa của hai sẽ lấp đầy những khoảng còn lại: $2, 2.5, 3, 3.5$ giữa $2$ và $4$, hay $0.5, 0.625, 0.75, 0.875$ giữa $0.5$ và $1$. Mỗi *quãng tám* (octave) – tức một nửa khoảng $[2^e, 2^{e+1})$ nằm giữa hai lũy thừa liên tiếp của hai – chứa đúng bốn giá trị, vì vậy khoảng cách tuyệt đối giữa hai số liền kề tăng gấp đôi mỗi khi độ lớn tăng gấp đôi.

<!--en:5990a4c7-->
Mọi số thực rơi vào giữa các điểm lưới đều được làm tròn về điểm lưới gần nhất: $1.1\mapsto1$ (sai số tương đối $-0.091$), $1.3\mapsto1.25$ (sai số $-0.038$) và $3.3\mapsto3.5$ (sai số $+0.061$). Các điểm nằm chính giữa hai nút lưới là trường hợp hòa, và số học tiêu chuẩn phân xử hòa bằng cách chọn điểm lân cận có bit cuối cùng bằng $0$: do đó trung điểm $1.125$ được làm tròn về $1$, ứng với sai số $-0.111$. Lưu ý rằng không có sai số tương đối nào vượt quá $1/8$. Phép làm tròn chỉ dịch chuyển một số tối đa nửa bước lưới, và trong mọi quãng tám, nửa bước lưới luôn bằng $1/8$ giá trị nhỏ nhất của quãng tám đó. :numref:`fig_mdl-opt-fp-number-line` phác họa lưới điểm này trên trục số thực.

<!--en:920b2144-->
![Các số dấu phẩy động trên trục số thực đối với định dạng minh họa có hai bit định trị (bốn giá trị trên mỗi quãng tám, $\varepsilon_{\mathrm{mach}}=1/4$, số chuẩn hóa nhỏ nhất bằng $0.25$). Khoảng cách tuyệt đối giữa hai điểm lân cận tăng gấp đôi tại mỗi lũy thừa của hai trong khi khoảng cách tương đối duy trì quanh $\varepsilon_{\mathrm{mach}}$. Phía dưới số chuẩn hóa nhỏ nhất, các số dưới chuẩn tiếp tục nối dài với cùng bước lưới cho tới không; sau nét đứt trục, các định dạng thực tế kết thúc tại ngưỡng tràn trên tương ứng (fp16 tại $65504$, fp32 tại khoảng $3.4\times10^{38}$).](../img/mdl-opt-fp-number-line.svg)

<!--en:963c18da-->
Các định dạng dấu phẩy động thực tế vận hành theo đúng nguyên tắc ấy, chỉ khác là có nhiều bit hơn. Một số dấu phẩy động là ký hiệu khoa học trong hệ cơ số hai với ngân sách cố định gồm $p$ chữ số nhị phân sau dấu chấm nhị phân,

<!--en:3312f236-->
được xác định bởi một bit dấu $s$, các bit *định trị* $b_1,\ldots,b_p$ và số mũ nguyên $e$ lấy từ một dải cố định. Số mũ quyết định dải độ lớn mà định dạng có thể biểu diễn, trong khi phần định trị quyết định độ chính xác tương đối của nó. Bên trong quãng tám $[2^e, 2^{e+1})$, các giá trị liền kề cách nhau một khoảng $2^{e-p}$. Khoảng cách từ $1$ tới số biểu diễn được kế tiếp, $\varepsilon_{\mathrm{mach}}=2^{-p}$, được gọi là *epsilon máy*; định dạng minh họa của ta có $p=2$ và $\varepsilon_{\mathrm{mach}}=1/4$.

<!--en:946ccf0c-->
Làm tròn một số thực $x$ về giá trị biểu diễn được gần nhất chỉ dịch chuyển nó tối đa nửa bước lưới, tức $2^{e-p-1}$. Vì $|x|\ge2^e$ trên toàn bộ quãng tám, sai số tương đối không vượt quá $2^{-p-1}$. Gọi một giá trị là *số chuẩn hóa* khi nó có dạng :eqref:`eq_mdl-opt-float-format` với số mũ nằm trong dải cho phép, mọi số thực $x$ làm tròn về một số chuẩn hóa đều thỏa mãn

<!--en:31669e4b-->
Diễn đạt bằng lời, mỗi phép làm tròn làm nhiễu con số tối đa một phần trên $2^{p+1}$: một phần trên $8$ với định dạng minh họa, khoảng một phần trên 17 triệu với fp32 ($p=23$) và một phần trên $256$ với bf16 ($p=7$). Cận $u$ được gọi là *đơn vị làm tròn*. Số học IEEE tiêu chuẩn làm tròn kết quả của mọi phép toán cơ bản về giá trị biểu diễn được gần nhất, do đó tổng tính được $x\oplus y$ bằng $(x+y)(1+\delta)$ với $|\delta|\le u$, và cam kết tương tự cũng đúng cho các phép $-$, $\times$ và $/$ :cite:`IEEE.754.2019,Goldberg.1991`.

<!--en:b6e3c76c-->
Mô hình sai số tương đối gọn gàng này có ba ngoại lệ. Kết quả lớn hơn mức tối đa mà định dạng lưu trữ được sẽ *tràn trên* thành $\infty$. Kết quả nhỏ hơn số chuẩn hóa nhỏ nhất sẽ *tràn dưới*, giảm dần qua các *số dưới chuẩn* dùng để lấp khoảng trống còn lại về không. Những phép toán không xác định, chẳng hạn $0/0$ hoặc $\infty/\infty$, sinh ra `NaN`. Cả ba đều là hiệu ứng ở thang tuyệt đối chứ không phải thang tương đối, và ta sẽ quay lại chúng ngay sau khi điểm qua bảng thông số của các định dạng tiêu chuẩn.

<!--en:85b851a3-->
### Định dạng biểu diễn

<!--en:b71f496e-->
Học sâu dựa trên năm định dạng hẹp hơn độ chính xác kép (fp64). Hãy tra cứu trực tiếp từ thư viện giá trị epsilon máy $\varepsilon_{\mathrm{mach}}$, số chuẩn hóa nhỏ nhất và giá trị hữu hạn lớn nhất của từng định dạng:

<!--en:012e7947-->
**fp32** giữ $p=23$ bit định trị (tương đương khoảng bảy chữ số thập phân) và vươn tới $3.4\times10^{38}$. **fp16** giữ $p=10$ bit (khoảng ba chữ số thập phân) nhưng có dải số mũ hẹp: nó tràn trên khi vượt quá $65504$, và phía dưới $2^{-14}\approx6.1\times10^{-5}$ các giá trị trở thành số dưới chuẩn. **bf16** (`bfloat16` trong các thư viện) chọn sự đánh đổi ngược lại. Nó giữ nguyên cả tám bit số mũ của fp32 để bảo toàn dải động rộng lớn, đổi lại chỉ giữ $p=7$ bit định trị ($\varepsilon_{\mathrm{mach}}=2^{-7}\approx
0.0078$, xấp xỉ hai đến ba chữ số thập phân). Lưu ý rằng con số $2^{-8}$ thường được trích dẫn cho bf16 chính là đơn vị làm tròn $u=\varepsilon_{\mathrm{mach}}/2$ của nó. Hai định dạng fp8 còn đẩy sự đánh đổi này đi xa hơn nữa: E4M3 giữ ba bit định trị (khoảng một chữ số thập phân) và đạt trần ở $448$, trong khi E5M2 giữ hai bit định trị kèm dải số mũ của fp16. Với dải động hẹp như vậy, fp8 chỉ khả dụng trong thực tế khi đi kèm một hệ số tỷ lệ riêng cho từng tensor hoặc từng khối giá trị.

<!--en:61a367c8-->
Vì bf16 đơn giản là 16 bit cao của một số fp32 – cùng bit dấu, cùng tám bit số mũ và bảy bit định trị đầu tiên – nên việc chuyển đổi từ fp32 sang bf16 thực chất là làm tròn bỏ đi 16 bit thấp. Ta có thể lập trình phép làm tròn ấy trực tiếp bằng số học nguyên trên mẫu bit thô. Trung điểm của 16 bit bị lược bỏ là `0x8000`, vì vậy ta cộng thêm `0x7FFF` (nhỏ hơn trung điểm một đơn vị), cộng thêm một đơn vị nữa nếu bit thấp nhất được giữ lại bằng $1$, rồi xóa 16 bit thấp về không. Tổng này sinh nhớ sang phần bit được giữ lại khi và chỉ khi phần bị bỏ đi nằm nghiêm ngặt phía trên trung điểm, hoặc nằm đúng tại trung điểm nhưng đi kèm bit giữ lại lẻ. Đó chính là quy tắc làm tròn tới số gần nhất ưu tiên chẵn chỉ bằng một dòng thao tác bit; Bài tập :exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding` sẽ xây dựng phép làm tròn ngẫu nhiên dựa trên nền tảng này. Hãy kiểm chứng quy tắc trên một đầu vào nằm trên trung điểm và hai trường hợp nằm đúng trung điểm:

<!--en:9abf08b0-->
Đúng như kỳ vọng, đầu vào thứ nhất nằm phía trên trung điểm giữa $1$ và $1+2^{-7}$ nên được làm tròn lên. Đầu vào thứ hai nằm ngay tại trung điểm đó và làm tròn xuống về số lân cận chẵn là $1$, trong khi đầu vào thứ ba nằm tại trung điểm giữa $1+2^{-7}$ và $1+2^{-6}$ nên làm tròn lên về số lân cận chẵn là $1+2^{-6}$. Tiếp theo, hãy kiểm tra cùng quy tắc phân xử hòa đó trong fp32, quan sát cách bước lưới giãn ra theo độ lớn và tìm giá trị logit lớn nhất mà mỗi định dạng có thể lấy hàm mũ mà chưa bị tràn trên:

<!--en:51acfb70-->
Ở đây $1+\varepsilon_{\mathrm{mach}}/2$ là trung điểm giữa $1$ và điểm lân cận phía trên nên quy tắc ưu tiên chẵn đưa nó quay về $1$. Sai số làm tròn xấu nhất bằng nửa bước lưới thực sự xảy ra, tạo ra sai số tương đối $u/(1+u)$, nằm sát bên trong cận $|\delta|\le u$. Trong khi đó, bước lưới tại $2^{20}$ gấp $2^{20}$ lần (khoảng một triệu lần) bước lưới tại $1$. Cuối cùng, ba dòng cuối chỉ rõ ngưỡng mà $e^x$ bắt đầu tràn trên: vượt quá $11.09$ trong fp16, $88.72$ trong fp32 và $709.78$ trong fp64.

<!--en:1ee0eae1-->
### Tràn trên, tràn dưới và cập nhật nhỏ

<!--en:eb8be9e2-->
Bởi hàm mũ biến thang cộng tính thành thang nhân tính nên ngay cả những giá trị logit vừa phải cũng có thể gây tràn trên. Trong fp16, ngưỡng trần $\log 65504\approx11.09$ nằm lọt ngay trong miền giá trị thông thường của các điểm số phân loại chưa chuẩn hóa.

<!--en:5ea23b76-->
Ở đầu ngược lại, $e^{-x}$ dễ bị tràn dưới. Phía dưới số chuẩn hóa nhỏ nhất, định dạng bước dần qua các số dưới chuẩn giữ nguyên khoảng cách lưới tuyệt đối nhưng đánh mất dần từng bit có nghĩa, cho tới khi giá trị bị làm tròn hẳn về $0$. Việc lấy $\log 0$ sau đó sinh ra $-\infty$, kéo theo lượt lan truyền ngược tràn ngập `inf` hoặc `NaN`. Trong fp16, vùng dưới chuẩn bắt đầu dưới ngưỡng $2^{-14}\approx6.1\times10^{-5}$, số dưới chuẩn nhỏ nhất là $2^{-24}\approx6\times10^{-8}$, và mọi giá trị nhỏ hơn $2^{-25}\approx3\times10^{-8}$ đều bị làm tròn thẳng về không.

<!--en:0f82036a-->
Phép cộng còn tạo ra một ngưỡng tuyệt đối thứ hai tác động trực tiếp đến quá trình huấn luyện. Một bước cập nhật gradient thay thế trọng số $w$ bằng $w-\eta g$. Nếu lượng cập nhật $\eta g$ quá nhỏ so với khoảng cách lưới quanh $w$, tổng tính được đơn giản bị làm tròn ngược về lại $w$, khiến bước cập nhật biến mất không để lại dấu vết.

<!--en:3fb63396-->
**Mệnh đề (các cập nhật nhỏ bị triệt tiêu).** *Giả sử $w>0$ là một số dấu phẩy động thỏa mãn $2^e\le w<2^{e+1}$ trong định dạng có $p$ bit định trị, và $\Delta$ là một số thực. Nếu $|\Delta|<2^{e-p-1}$ thì $\mathrm{fl}(w+\Delta)=w$, ngoại trừ trường hợp $w=2^e$ và $\Delta<0$; trong trường hợp ngoại lệ đó, kết luận tương tự đúng khi $|\Delta|<2^{e-p-2}$.*

<!--en:6aae5b88-->
**Chứng minh.** Trên đoạn $[2^e, 2^{e+1}]$, các số biểu diễn được cách nhau một khoảng $2^{e-p}$, nên hai điểm lân cận của $w$ là $w\pm2^{e-p}$, ngoại trừ phía dưới điểm $w=2^e$ là nơi quãng tám thấp hơn $[2^{e-1},2^e)$ bắt đầu với bước lưới giảm đi một nửa còn $2^{e-p-1}$. Phép làm tròn tới số gần nhất sẽ trả về $w$ bất cứ khi nào $w+\Delta$ nằm gần $w$ hơn so với nút lưới kế bên ở cùng phía – tức bất cứ khi nào $|\Delta|$ nhỏ hơn nghiêm ngặt một nửa khoảng cách lưới đó. $\blacksquare$

<!--en:3c50f933-->
Đối với phép cập nhật trọng số $\Delta=-\eta g$ khi $2^e<w<2^{e+1}$, mệnh đề trên viết thành

<!--en:6d4aca2a-->
Nói ngắn gọn, mọi lượng cập nhật nhỏ hơn xấp xỉ $u|w|$ đều bị đánh mất. Mô hình sai số tương đối ở :eqref:`eq_mdl-opt-rounding-model` mô tả rất tốt phép nhân và phép chia, nhưng khi cộng hai số có độ lớn chênh lệch xa nhau, nó đã che khuất ngưỡng cắt tuyệt đối sắc lẹm này.

<!--en:4cb6d3c5-->
Một trọng số nằm ngay tại lũy thừa của hai, chẳng hạn $w=1$, rơi đúng vào trường hợp ngoại lệ của mệnh đề: vì bước lưới phía dưới $1$ giảm đi một nửa, một lượng tăng sẽ biến mất khi nhỏ hơn $u$ (như :numref:`sec_numerics` kiểm nghiệm), trong khi một lượng giảm chỉ nhỏ hơn $u/2$ mới biến mất. Do đó trong bf16, một trọng số bằng $1$ sẽ bỏ qua mọi mức giảm nhỏ hơn $2^{-9}\approx0.002$, khiến tốc độ học $10^{-3}$ đi cùng gradient cỡ $1$ để lại trọng số đóng băng hoàn toàn. Ngưỡng tương ứng là $2^{-12}\approx2.4\times10^{-4}$ trong fp16 và $2^{-25}\approx3\times10^{-8}$ trong fp32 – đó là lý do huấn luyện độ chính xác hỗn hợp luôn duy trì một bản sao gốc của trọng số ở định dạng fp32. Hãy thử nghiệm các bước nhảy nằm hai bên những ngưỡng này (tính cập nhật bf16 trong fp32 rồi làm tròn bằng `to_bf16`):

<!--en:5cdce19b-->
Quả nhiên, bước cập nhật $10^{-3}$ khiến trọng số bf16 kẹt cứng tại $1$, trong khi bước $2\times10^{-3}$ vượt qua ngưỡng $0.00195$ và nhảy sang điểm lân cận $1-2^{-8}=0.99609375$. Tương tự, fp16 nuốt mất bước $10^{-4}$ nhưng phản hồi với bước $3\times10^{-4}$ bằng cách dịch tới $1-2^{-11}\approx0.9995$, còn fp32 giữ trọn lượng cập nhật.

<!--en:04cbc3df-->
Ngược lại, các gradient thường va phải ngưỡng tràn dưới. Trong fp16, những gradient nhỏ hơn $6.1\times10^{-5}$ bị giảm độ chính xác và những giá trị dưới $3\times10^{-8}$ bị triệt tiêu hoàn toàn về không. Việc nhân hàm mất mát với một hệ số hằng $S$ trước lượt lan truyền ngược sẽ phóng đại mọi gradient lên $S$ lần để đưa chúng trở lại miền chuẩn hóa; phép chia lại cho $S$ sau đó ở định dạng fp32 sẽ khôi phục đúng thang đo thực (:numref:`subsec_loss_scaling` trình bày quy trình thực hành, và Bài tập :exref:`ex_mdl-numerical-stability-conditioning-loss-scale-window` xác định cửa sổ giá trị hợp lệ cho $S$).

<!--en:71c6493a-->
*Làm tròn ngẫu nhiên* :cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015` xóa bỏ ngưỡng cắt làm mất cập nhật theo một hướng khác. Thay vì luôn làm tròn về điểm lưới gần nhất, phương pháp này làm tròn lên hoặc xuống một cách ngẫu nhiên với xác suất được chọn sao cho kỳ vọng của giá trị lưu trữ bằng đúng kết quả chính xác. Nhờ vậy, những cập nhật quá nhỏ đối với quy tắc làm tròn gần nhất vẫn có thể tích lũy dần qua nhiều bước theo nghĩa kỳ vọng (Bài tập :exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding`).

<!--en:3e18a123-->
## Hàm softmax và entropy chéo ổn định

<!--en:bfc0b8aa-->
Hàm softmax, hàm log-sum-exp và hàm entropy chéo đều lấy hàm mũ trên các logit, nên cả ba đều va chạm trực diện với các ngưỡng tràn trên và tràn dưới mà ta vừa tính. Để mọi thứ thật cụ thể, chúng ta sẽ xuyên suốt tiểu mục này bằng một ví dụ duy nhất: bộ phân loại hai lớp có vector logit $\mathbf z=(0,t)$ mà nhãn thực thuộc về lớp ít khả năng $0$. Xác suất hai lớp là $\mathrm{softmax}(\mathbf z)=\bigl(1/(1+e^t),\, e^t/(1+e^t)\bigr)$, giá trị log-sum-exp là $\log(1+e^t)$ và mất mát entropy chéo cho lớp $0$ bằng $\log(1+e^t)\approx t$ khi $t$ lớn. Không một đầu ra nào trong số này có giá trị cực đoan: ngay cả tại $t=100$, hai xác suất chỉ là $3.7\times10^{-44}$ và $1$, còn giá trị mất mát đơn giản bằng $100$.

<!--en:63c7097f-->
### Phép dịch theo giá trị cực đại

<!--en:04c1aa93-->
Cho vector logit $\mathbf z\in\mathbb R^n$, vector softmax được định nghĩa bởi

<!--en:693f8d27-->
Tại $t=100$, tính trực tiếp công thức này sẽ sinh ra $e^{100}$, vượt quá trần tràn trên $88.72$ của fp32. Phần tử thứ hai biến thành `inf/inf` (`NaN`), còn phần tử thứ nhất sụp về $1/\infty=0$. Hãy lưu ý rằng bản thân các xác suất thực hoàn toàn nằm gọn trong fp32; chỉ có giá trị hàm mũ trung gian là vượt quá giới hạn.

<!--en:a67ec9f0-->
May mắn thay, việc nhân cả tử số lẫn mẫu số với cùng hằng số dương $e^{-c}$ giữ nguyên tỷ số, nên hàm softmax có tính *bất biến dịch*:

<!--en:9386abc8-->
Đặt nhân tử chung $e^c$ ra ngoài tổng bên trong logarit cho ta đồng nhất thức song hành cho hàm **log-sum-exp**, $\mathrm{lse}(\mathbf{z}) = \log \sum_j e^{z_j}$, vốn là logarit của mẫu số softmax:

<!--en:4722c154-->
Cả hai đồng nhất thức đều đúng với mọi $c\in\mathbb{R}$, và cách chọn $c=\max_j z_j$ giúp cả hai phép tính trở nên an toàn. Khi đó mọi số mũ đã dịch $z_j-c$ đều không vượt quá $0$, nên không một hàm mũ nào có thể tràn trên. Đồng thời, số hạng lớn nhất bằng $e^0=1$, bảo đảm tổng nằm trong đoạn $[1,n]$ và logarit của nó không bao giờ tràn dưới về $-\infty$. Hãy kiểm nghiệm cách viết này trên $(0, 100)$ trong fp32, trên bộ $(1000, 1001, 1002)$ ở đầu mục trong fp64 và trên $(0, 10)$ nơi cả hai phiên bản đều hữu hạn – liệu chúng có trả về chính xác từng bit giống hệt nhau tại đó không?

<!--en:c69f462c-->
Tại $t=100$, hàm softmax đã dịch trả về $(3.8\times10^{-44}, 1)$ – tức giá trị thực $3.7\times10^{-44}$ được làm tròn lên lưới dưới chuẩn với năm bit có nghĩa còn lại – trong khi công thức trực tiếp trả về $0$ và `NaN`. Chuyển sang độ chính xác cao hơn cũng không giải quyết được gốc rễ: các logit $(1000, 1001, 1002)$ ở phần mở đầu vẫn gây tràn trên tại $e^{1000}$ ngay cả trong fp64, biến công thức trực tiếp thành ba giá trị `NaN` ở nơi mà phiên bản đã dịch trả về gọn gàng $(0.09, 0.24, 0.67)$. Tại $t=10$, hai công thức hoặc khớp nhau tới tận bit cuối cùng hoặc chỉ chênh nhau một đến hai đơn vị ở chữ số cuối (*ulp*), bởi các đồng nhất thức trên số thực không đảm bảo thứ tự làm tròn giống hệt nhau. Vẫn còn lại một trường hợp biên: phép dịch cực đại không thể cứu vãn các logit không hữu hạn – nếu toàn bộ một hàng đều bằng $-\infty$ thì $c=-\infty$ và hiệu $z_j-c$ không xác định.

<!--en:a4fdf6c5-->
### Cận cho hàm log-sum-exp

<!--en:dc518a84-->
Hàm log-sum-exp là hằng số chuẩn hóa log của mọi mô hình thuộc họ mũ (:numref:`sec_mdl-exponential-family`), và chỉ sai khác một phép trừ duy nhất so với hàm mất mát entropy chéo. Phép dịch ở :eqref:`eq_mdl-opt-stable-lse` cho biết ngay lập tức hàm này nằm sát logit lớn nhất đến mức nào:

<!--en:54859883-->
**Mệnh đề (cận kẹp log-sum-exp).** *Với mọi $\mathbf{z} \in \mathbb{R}^n$,*

<!--en:02a523bb-->
**Chứng minh.** Đặt $c = \max_j z_j$ trong :eqref:`eq_mdl-opt-stable-lse`. Mọi lũy thừa $e^{z_j - c}$ đều nằm trong nửa khoảng $(0, 1]$ và số hạng đạt cực đại bằng $1$, nên tổng nằm trong $[1, n]$ và logarit của tổng nằm trong $[0, \log n]$. Cộng thêm $c$ cho ta cả hai cận. $\blacksquare$

<!--en:28d87fc7-->
Do đó, hàm log-sum-exp là một *cực đại mềm*. Trong ví dụ hai lớp của ta, $\mathrm{lse}(0,t)=\log(1+e^t)$ luôn nằm trong phạm vi $\log 2\approx0.69$ quanh $\max(0,t)$, đạt độ lệch tối đa tại $t=0$ nơi hai logit bằng nhau và bám sát hàm cực đại khi $|t|$ tăng lớn (:numref:`fig_mdl-opt-softplus-max`).

<!--en:5d4fa22b-->
![Hàm log-sum-exp như một cực đại mềm: $\mathrm{lse}(0,t)=\log(1+e^t)$ luôn cách $\max(0,t)$ không quá $\log 2$, khớp với cận kẹp khi $n=2$. Độ chênh lệch đạt đỉnh tại $t=0$ khi hai logit bằng nhau và triệt tiêu dần khi $|t|$ tăng.](../img/mdl-opt-softplus-max.svg)

<!--en:3a908ff0-->
Hơn nữa, gradient của nó chính là hàm softmax: $\partial\,\mathrm{lse}(\mathbf z)/\partial z_i=e^{z_i}/\sum_j e^{z_j}=\mathrm{softmax}(\mathbf z)_i$. Đó là lý do gradient của entropy chéo theo các logit ứng với nhãn $y$ rút gọn đẹp mắt về $\mathrm{softmax}(\mathbf z)-\mathbf e_y$; ngoài ra :numref:`sec_mdl-convexity` cũng chứng minh rằng hàm log-sum-exp là hàm lồi.

<!--en:8a0f0472-->
Lấy logit đã dịch trừ đi giá trị log-sum-exp đã dịch cho ta hàm **log-softmax**, giúp tính trực tiếp log xác suất mà không bao giờ phải tạo ra bản thân các xác suất trung gian:

<!--en:6ec1c224-->
Vì ta không bao giờ lấy hàm mũ ở bước cuối cùng, một xác suất cực nhỏ không thể bị tràn dưới về không trước khi kịp lấy logarit. Hãy chú ý một chi tiết tinh tế trong :eqref:`eq_mdl-opt-log-softmax`: dạng viết tương đương về mặt đại số $z_i-\mathrm{lse}(\mathbf z)$ kém chính xác hơn thấy rõ trong số học dấu phẩy động, bởi nó tạo ra số lớn $\mathrm{lse}=c+\log\sum_j e^{z_j-c}$ trước rồi mới lấy số lớn $z_i$ trừ đi. Cách đặt dấu ngoặc đó tạo ra khác biệt lớn đến đâu? Hãy so sánh cả hai dạng trong fp32 trên bộ logit $(1000, 1001, 1002)$:

<!--en:092b2f36-->
Phép tính trực tiếp bị tràn trên thành `inf` – điều vẫn xảy ra ngay cả trong fp64 vì $1000>709.78$, và chính là nguyên nhân biến `inf/inf` thành ba giá trị `NaN` ở đầu mục. Giá trị đã dịch $\mathrm{lse}=1002.4076$ nằm gọn trong cận kẹp $[1002, 1002+\log 3]$. Đáng chú ý hơn, hai dạng công thức log-softmax cho kết quả lệch nhau: lấy hàm mũ của $z_i-\mathrm{lse}$ thu được các xác suất có tổng bằng $1.0000132$, trong khi công thức ở :eqref:`eq_mdl-opt-log-softmax` cho tổng đúng bằng $1.0000000$.

<!--en:4f332160-->
Tại sao $z_i-\mathrm{lse}$ lại đánh mất độ chính xác? Đáng ngạc nhiên là bản thân phép trừ không hề gây ra bất kỳ sai số làm tròn mới nào. Bất cứ khi nào hai số dấu phẩy động không lệch nhau quá hai lần, hiệu của chúng đều biểu diễn được chính xác tuyệt đối, bởi cả hai đều là bội nguyên của bước lưới thuộc về số nhỏ hơn nên hiệu của chúng không cần thêm bit nào (bổ đề Sterbenz, Bài tập :exref:`ex_mdl-numerical-stability-conditioning-exact-subtraction`).

<!--en:08da1cd3-->
Sai số thực ra đã xâm nhập từ trước đó, ngay lúc lưu trữ $\mathrm{lse}$. Quanh mốc $1002$, các số fp32 cách nhau $2^{-14}\approx6.1\times10^{-5}$, nên giá trị thực $1002.4076060$ bị làm tròn xuống mất $1.32\times10^{-5}$. Mọi giá trị log xác suất tính theo $z_i-\mathrm{lse}$ vì thế đều bị cao hơn thực tế $1.32\times10^{-5}$, kéo theo mọi xác suất sau khi lấy hàm mũ bị phóng đại thêm thừa số $e^{1.32\times10^{-5}}$ khiến tổng của chúng vượt quá $1$ một lượng $1.32\times10^{-5}$. Một sai số tuyệt đối ở số mũ đã chuyển hóa thành sai số tương đối có cùng độ lớn sau phép lấy hàm mũ, còn phép trừ chỉ đơn thuần phơi bày sai số vốn đã nằm sẵn trong đầu vào – chủ đề trung tâm của :numref:`subsec_mdl-catastrophic-cancellation`.

<!--en:e14528f0-->
### Tính entropy chéo trực tiếp từ logit

<!--en:e26906d7-->
Hàm mất mát entropy chéo ứng với nhãn $y$ đơn giản là âm log-softmax, nên :eqref:`eq_mdl-opt-log-softmax` cho phép tính nó trực tiếp từ các logit:

<!--en:8478d5c1-->
Tính mất mát theo cách này chỉ cần một phép log-sum-exp ổn định và một phép trừ, hoàn toàn không phải tính xác suất trung gian. Trên ví dụ xuyên suốt của ta, mất mát cho lớp $0$ là $\mathrm{lse}(0,t)-0=\log(1+e^t)$. Ngược lại, nếu tính xác suất trước thì xác suất của lớp đúng $e^{-t}/(1+e^{-t})\approx e^{-t}$ sẽ rơi xuống dưới miền chuẩn hóa của fp32 ngay khi $t>87.3$ và tràn dưới hoàn toàn về không gần mốc $t=104$, đẩy âm logarit của nó vọt lên $\infty$. Hãy so sánh hai con đường này bằng chính các hàm dựng sẵn của thư viện với $t=103$ và $104$ nằm hai bên vách đá đó:

<!--en:9cc2a2e6-->
Khi tính trực tiếp từ logit, giá trị mất mát bằng đúng $t$ ở mọi hàng, và con đường đi qua xác suất cũng khớp tại $t=20$ và $60$. Tuy nhiên, tại $t=103$, xác suất $e^{-103}$ rơi vào miền dưới chuẩn, và diễn biến tiếp theo phụ thuộc vào cách từng thư viện xử lý các số dưới chuẩn.

<!--en:c4ef2297-->
Hàm mũ của MXNet xóa thẳng các kết quả dưới chuẩn về $0$, nên xác suất trở thành $0$ và giá trị mất mát vọt lên `inf` ngay từ $t=103$ cũng như tại $104$.

<!--en:9e2a6759-->
PyTorch bảo toàn các số dưới chuẩn: $e^{-103}\approx1.32\times2^{-149}$ được làm tròn về số dưới chuẩn nhỏ nhất của fp32 là $2^{-149}$. Chỉ còn duy nhất một bit có nghĩa sống sót, khiến giá trị mất mát đọc được là $149\log 2=103.2789$ – sai ngay từ chữ số thập phân đầu tiên mà không có bất kỳ cảnh báo nào. Tới $t=104$, giá trị $e^{-104}<2^{-150}$ làm tròn về $0$ và mất mát biến thành `inf`.

<!--en:4767a835-->
Hàm softmax của TensorFlow xóa các số dưới chuẩn về không, sinh ra `inf` tại cả $t=103$ lẫn $104$. Cột ngoài cùng bên phải cho thấy Keras che giấu sự cố ấy thay vì phát tín hiệu cảnh báo: với `from_logits=False`, thư viện này gọt xác suất vào đoạn $[10^{-7}, 1-10^{-7}]$ trước khi lấy logarit và trả về hằng số $16.1181=-\log 10^{-7}$ cho mọi $t$ lớn hơn khoảng $16$ – tạo ra một mặt mất mát phẳng với gradient bằng không, làm ngơ hoàn toàn trước các logit của mô hình.

<!--en:dccb67c2-->
XLA thực thi các phép toán đã biên dịch theo chế độ xóa số dưới chuẩn về không, nên xác suất bằng $0$ và giá trị mất mát vọt lên `inf` ở cả $t=103$ lẫn $104$.

<!--en:11607b72-->
Bài học thực hành rất rõ ràng: hãy giữ hàm mất mát, hàm hợp lý và phân phối hậu nghiệm trong không gian log cho đến khi bạn thực sự cần tới giá trị xác suất. Hàm mất mát gộp trong :numref:`subsec_softmax-implementation-revisited` lập trình :eqref:`eq_mdl-opt-ce-from-logits` chính vì lý do này, :numref:`sec_mdl-information_theory` lý giải ý nghĩa thông tin mà entropy chéo đo lường, còn :numref:`sec_mdl-naive_bayes` cộng hàng trăm log xác suất trên từng điểm ảnh để tránh đúng hiện tượng tràn dưới ấy.

<!--en:6ec8ec1c-->
## Triệt tiêu thảm khốc

<!--en:40cd247f-->
### Số điều kiện của một hàm số

<!--en:773db722-->
Trong fp32, việc tính $\log(1+x)$ tại $x=10^{-8}$ trả về $0$ – ứng với sai số tương đối 100% – trong khi hàm thư viện `log1p` trả về đúng $10^{-8}$. Bản thân việc tính $\log(1+x)$ quanh $x=0$ vốn dĩ khó từ bản chất toán học, hay lỗi nằm ở công thức tính? Để trả lời những câu hỏi dạng này một cách hệ thống, ta cần một đại lượng đo mức độ mà bản thân hàm số khuếch đại sai số ở đầu vào, độc lập với bất kỳ thuật toán cụ thể nào.

<!--en:64352b8f-->
**Số điều kiện tương đối** của một hàm khả vi $f$ tại điểm $x$ có $f(x)\ne0$ là hệ số mà qua đó một nhiễu tương đối nhỏ ở $x$ chuyển thành nhiễu tương đối ở $f(x)$. Khi làm nhiễu $x$ thành $x(1+\delta)$, giá trị đầu ra thay đổi tới xấp xỉ bậc nhất thành $f(x(1+\delta))\approx f(x)+xf'(x)\,\delta$. Chia lượng biến thiên này cho $f(x)$ cho ta hệ số khuếch đại

<!--en:51306372-->
Chẳng hạn, hàm mũ có $\kappa_f(x)=|x|$: tại $x=88$, sai số đầu vào cỡ một đơn vị làm tròn sẽ phình thành $88$ đơn vị ở đầu ra. Đó chính xác là cơ chế ta vừa chứng kiến trong ô mã log-softmax, nơi một sai số tuyệt đối ở số mũ biến thành sai số tương đối có cùng độ lớn ở xác suất. Lưu ý rằng $\kappa_f$ là tính chất bậc nhất của hàm toán học chính xác. Nó không nói gì về cách tính hàm $f$, và không còn áp dụng được tại những điểm có $f(x)=0$ vì sai số tương đối không xác định tại đó.

<!--en:eb7dcffa-->
Phép trừ nhận hai đầu vào, và cùng lập luận bậc nhất đó áp dụng cho cả hai. Giả sử $\hat a=a(1+\delta_a)$ và $\hat b=b(1+\delta_b)$ mang các sai số tương đối $|\delta_a|,|\delta_b|\le u$, đồng thời giả sử bản thân phép trừ là hoàn toàn chính xác. Khi đó $\hat a-\hat b=(a-b)+(a\delta_a-b\delta_b)$, nên bất đẳng thức tam giác chặn trên sai số tương đối của hiệu bởi

<!--en:5a88b0b9-->
Thừa số $(|a|+|b|)/|a-b|$ chính là số điều kiện của phép trừ, và nó bùng nổ bất cứ khi nào $a\approx b$. Phép trừ hai số xấp xỉ bằng nhau vốn đã mang sẵn sai số làm tròn được gọi là **triệt tiêu thảm khốc**: những chữ số có nghĩa chính xác ở phần đầu triệt tiêu lẫn nhau, đẩy phần nhiễu ở những chữ số đuôi lên chiếm vị trí các chữ số đầu tiên của kết quả. Để tiện tra cứu, bảng dưới đây tổng hợp số điều kiện của một số bài toán quen thuộc:

<!--en:5f99fd35-->
| Bài toán | $\kappa_f$ | Vùng giá trị |

<!--en:1b0faddd-->
| $a-b$ | $(\lvert a\rvert+\lvert b\rvert)/\lvert a-b\rvert$ | Lớn khi $a\approx b$ |

<!--en:59aef46c-->
| $\log(1+x)$ | $x/((1+x)\log(1+x))$ | $1.000$ tại $x=10^{-8}$, $0.82$ tại $x=0.5$ |

<!--en:450096ac-->
| $e^x$ | $\lvert x\rvert$ | Lớn khi $\lvert x\rvert$ lớn |

<!--en:5e63c704-->
| $1-\cos x$ | $x\sin x/(1-\cos x)$ | Tiến tới $2$ khi $x\to0$ |

<!--en:649d0cbe-->
| $\sqrt x$ | $1/2$ | Mọi nơi |

<!--en:3615bfdb-->
| Phương sai dữ liệu có trung bình $m$, độ phân tán $s$ | Tối đa $2(1+\lvert m\rvert/s)$ | Thiết lập bên dưới |

<!--en:fca99b2d-->
Hàng thứ hai trong bảng giải đáp trọn vẹn câu hỏi mở đầu của ta: hàm $\log(1+x)$ quanh $x=0$ có điều kiện hoàn toàn tốt ($\kappa_f\approx 1$). Thuật toán ngây thơ `log(1 + x)` thất bại vì nó đi vòng qua một bước trung gian có điều kiện xấu. Nó tính $y=1+x$ trước rồi mới tính $\log y$ tại $y\approx 1$, nơi hàm logarit có $\kappa_{\log}(y)=1/|\log y|\approx 1/x=10^8$. Phép làm tròn $1+x$ đưa một sai số tương đối cỡ $u$ vào $y$, rồi hàm $\log$ phóng đại sai số đó lên $10^8$ lần – vượt quá 100% trong fp32. Trái lại, hàm `log1p` được viết sao cho sai số làm tròn của $1+x$ không bao giờ đi vào kết quả; với $x$ cực nhỏ, nó trả về thẳng chính $x$.

<!--en:acca7b6a-->
Nhận xét trên mang lại nguyên lý chủ đạo cho toàn bộ mục này: *một thuật toán bất ổn định dẫn dắt bài toán có điều kiện tốt đi vòng qua một bước trung gian có điều kiện xấu.* Bất cứ khi nào $\kappa_f$ nhỏ mà kết quả tính ra lại tồi, lỗi thuộc về thuật toán và ta cần viết lại công thức tính. Ngược lại, bất cứ khi nào bản thân $\kappa_f$ đã lớn thì không thuật toán nào cứu vãn nổi đáp số – thay vào đó ta buộc phải thay đổi chính bài toán, chủ đề sẽ bàn tại :numref:`subsec_mdl-conditioning-revisited`.

<!--en:ab05494f-->
### Phép trừ hai số xấp xỉ bằng nhau

<!--en:e7a6f330-->
Hãy kiểm tra hiện tượng này bằng mã lệnh. Ô mã dưới đây lặp lại thí nghiệm với $\log(1+x)$, sau đó lấy hiệu của hai số fp32 trùng nhau ở cả bảy chữ số thập phân đầu tiên là $1.0002344$ và $1.0002341$, có hiệu thực sự bằng $3.0\times10^{-7}$:

<!--en:726a9abc-->
Giữa $1$ và $2$, mọi hiệu số trong fp32 đều là bội nguyên của $\varepsilon_{\mathrm{mach}}=1.19\times10^{-7}$, và hiệu thực $3.0\times10^{-7}$ không nằm trên lưới điểm đó. Phép trừ trả về hai đơn vị chữ số cuối là $2.38\times10^{-7}$ (hụt mất 20%), nhưng một lần nữa bản thân phép trừ không hề tự gây ra sai số nào. Hai đầu vào vốn đã được lưu thành $1.0002343655$ và $1.0002341270$, và kết quả in ra chính là hiệu chính xác của hai giá trị lưu trữ ấy; sai số đã ăn sâu vào dữ liệu đầu vào ngay từ khâu lưu trữ. Ở đây hệ số triệt tiêu tại :eqref:`eq_mdl-opt-cancellation-factor` bằng $2.0005/(3\times10^{-7})\approx7\times10^6$. Nhân với $u\approx6\times10^{-8}$, cận lý thuyết cho phép sai số tương đối lên tới $0.4$, và mức sai số quan sát được là $0.2$ nằm gọn bên trong cận đó.

<!--en:d3db0741-->
Hiện tượng triệt tiêu tương tự cũng xuất hiện trong $\log(1+x)$ và $e^x-1$ quanh $0$ (nơi `log1p` và `expm1` giúp tránh được), trong $1-\cos x$ quanh $0$ (viết lại thành $2\sin^2(x/2)$) và trong công thức nghiệm phương trình bậc hai khi $b^2\gg 4|ac|$ (Bài tập :exref:`ex_mdl-numerical-stability-conditioning-blame`). Trong tất cả những trường hợp này, một phép biến đổi đại số đều loại bỏ được phép trừ gây hại.

<!--en:6f93aff2-->
Sai phân hữu hạn là tình huống hiếm hoi mà ta không thể khử bỏ phép trừ và đành chấp nhận thỏa hiệp. Phép kiểm tra gradient số đối chiếu vi phân tự động với thương sai phân tiến $(f(x+h)-f(x))/h$. Ta nên chọn bước nhảy $h$ nhỏ tới mức nào? Theo định lý Taylor, sai số cắt cụt toán học xấp xỉ $\tfrac h2|f''(x)|$, co nhỏ dần khi $h\to 0$. Trong khi đó, mỗi lần tính giá trị hàm mang theo sai số làm tròn cỡ $u|f(x)|$, và việc chia hiệu của chúng cho $h$ khuếch đại sai số ấy lên khoảng $2u|f(x)|/h$, bùng nổ khi $h\to 0$. Tổng sai số đạt cực tiểu tại nơi hai thành phần này cân bằng nhau:

<!--en:27c8e225-->
Vì sai số tối ưu tỷ lệ với $\sqrt{u}$, thương sai phân tiến tốt nhất có thể cũng chỉ giữ lại được khoảng một nửa số chữ số chính xác của định dạng. Đối với $f=\sin$ tại $x=1$, công thức trên dự đoán $h^\star\approx2\times10^{-8}$ (sai số $1.8\times10^{-8}$) trong fp64 và $h^\star\approx5\times10^{-4}$ trong fp32. Hãy quét $h$ từ $10^{-2}$ xuống tới $10^{-12}$ ở cả hai định dạng để quan sát trực tiếp sự đánh đổi này:

<!--en:9c48668a-->
Trong fp64, sai số giảm tuyến tính theo $h$ từ mức $4\times10^{-3}$ tại $h=10^{-2}$ (nơi sai số cắt cụt chiếm ưu thế) xuống xấp xỉ $10^{-8}$ quanh $h=10^{-8}$ (giá trị cụ thể tại từng mốc $h$ dao động nhẹ theo nhiễu làm tròn), rồi leo ngược lên $4\times10^{-5}$ tại $h=10^{-12}$ khi hiện tượng triệt tiêu lấn át. Trong fp32, điểm tối ưu quanh $h=10^{-3}$ đến $10^{-4}$ chỉ giữ được khoảng ba chữ số đúng; từ mốc $h=10^{-8}$ trở xuống, tổng $1+h$ làm tròn thẳng về $1$, khiến thương sai phân bằng $0$ và sai số lớn bằng toàn bộ giá trị đạo hàm $\cos 1=0.54$. Đó là lý do các phép kiểm tra gradient số luôn phải chạy ở định dạng fp64.

<!--en:9ba266c6-->
Cũng cần lưu ý rằng việc chuyển sang độ chính xác cao hơn không bao giờ chữa dứt điểm hiện tượng triệt tiêu – nó chỉ đẩy ngưỡng thất bại lùi xuống các đầu vào nhỏ hơn. Dòng cuối cùng trong ô mã `log1p` trước đó cho thấy `log(1 + 1e-20)` vẫn trả về $0$ trong fp64 giống hệt như fp32 đã gặp tại $10^{-8}$, trong khi `log1p` vẫn chính xác ở cả hai định dạng. Chỉ có viết lại biểu thức mới loại bỏ tận gốc bước tính có điều kiện xấu :cite:`Higham.2002`.

<!--en:470e738f-->
### Phương sai một lượt duyệt

<!--en:c4da07cc-->
Hiện tượng triệt tiêu thảm khốc còn ẩn mình bên trong những công thức trông vô cùng vô hại. Tính phương sai mẫu là ví dụ kinh điển nhất – và tác động trực tiếp tới học sâu, nơi các tầng chuẩn hóa cùng các luồng tiền xử lý dữ liệu phải tính phương sai liên tục.

<!--en:a2ca96f6-->
Cho tập dữ liệu $x_1,\ldots,x_N$ có trung bình $m$ và độ lệch chuẩn $s$, đồng nhất thức sách giáo khoa

<!--en:fa423436-->
rất dễ cám dỗ ta tính phương sai chỉ trong một lượt duyệt bằng cách tích lũy tổng của $x_i$ và tổng của $x_i^2$. Trong số học chính xác, đồng nhất thức này hoàn toàn đúng; nhưng trong số học dấu phẩy động, nó là một cái bẫy. Bất cứ khi nào $s\ll|m|$, cả hai số hạng ở vế phải đều nằm sát $m^2$ trong khi hiệu của chúng chỉ là $s^2$, khiến hệ số triệt tiêu ở :eqref:`eq_mdl-opt-cancellation-factor` lên tới khoảng $2m^2/s^2$. Với $m=10^9$ và $s=1$, hệ số ấy chạm ngưỡng $2\times10^{18}$ – lớn hơn hai bậc độ lớn so với mức $10^{16}$ mà fp64 có thể chịu đựng.

<!--en:3813abd9-->
Bao nhiêu phần trong sự suy giảm độ chính xác này là bất khả kháng do bản thân bài toán áp đặt? Hãy kiểm tra số điều kiện của hàm phương sai. Làm nhiễu từng đầu vào $x_i$ bởi sai số tương đối $\delta_i$ với $|\delta_i|\le u$, tức thay $x_i$ bằng $x_i+x_i\delta_i$. Đạo hàm của phương sai theo $x_i$ bằng $\tfrac2N(x_i-m)$, bởi độ biến thiên kéo theo của $m$ nhân với tổng $\sum_i(x_i-m)=0$. Tách $x_i=(x_i-m)+m$, độ biến thiên bậc nhất của phương sai có dạng

<!--en:1bdba575-->
Tổng thứ nhất có độ lớn tối đa bằng $2s^2 u$. Theo bất đẳng thức Cauchy–Schwarz, tổng thứ hai có độ lớn tối đa là $2|m|u\cdot\frac1N\sum_i|x_i-m|\le 2|m|s\,u$. Chia cho $s^2$ cho thấy số điều kiện tương đối của phương sai không vượt quá $2(1+|m|/s)\approx 2|m|/s$, tức khoảng $2\times10^9$ trong ví dụ đang xét (chọn $\delta_i=u\,\mathrm{sign}(x_i-m)$ cho hệ số xấp xỉ $1.6\,|m|/s$ trên dữ liệu phân phối Gauss). Do đó bản thân bài toán chỉ gây ra mức sai số cỡ $2\times10^9 u\approx 2\times10^{-7}$ – giữ lại khoảng bảy chữ số chính xác. Trái lại, công thức một lượt duyệt ngây thơ gánh chịu sai số cỡ $(m/s)^2 u$: nó *bình phương* số điều kiện lên, giống hệt cách phương trình chuẩn làm bình phương số điều kiện của ma trận trong :numref:`subsec_mdl-conditioning-revisited`.

<!--en:4b4b5842-->
Một thuật toán một lượt duyệt ổn định sẽ giữ mọi độ lệch ở thang độ lớn $s$ thay vì $m^2$. :citet:`Welford.1962` duy trì trung bình tích lũy $m_k$ cùng tổng bình phương *đã quy tâm* tích lũy $M_k = \sum_{i \le k} (x_i - m_k)^2$, cập nhật đồng thời cả hai đại lượng từ độ lệch $d_k=x_k-m_{k-1}$ giữa mẫu mới và trung bình trước đó:

<!--en:5d9cb0a3-->
Hãy chú ý tính bất đối xứng trong công thức cập nhật $M_k$: nó nhân độ lệch so với trung bình *cũ* với độ lệch so với trung bình *mới*. Chính sự bất đối xứng này làm cho hệ thức truy hồi chính xác tuyệt đối:

<!--en:61e61a8c-->
**Mệnh đề (truy hồi Welford).** *Với $m_0 = M_0 = 0$, hệ thức truy hồi ở :eqref:`eq_mdl-opt-welford` thỏa mãn với mọi $k \ge 1$ trong số học chính xác:*

<!--en:1bb85142-->
**Chứng minh.** Đồng nhất thức trung bình $k\, m_k = (k-1)\, m_{k-1} + x_k$ suy ra ngay từ phương trình truy hồi thứ nhất. Đối với $M_k$, ta chứng minh quy nạp theo $k$. Sử dụng $m_k - m_{k-1} = d_k/k$ và $x_k - m_k = d_k\,(k-1)/k$, ta tách riêng số hạng thứ $k$ và quy tâm lại $k-1$ số hạng đầu tiên quanh $m_{k-1}$:

<!--en:8b2bcf95-->
Số hạng chéo triệt tiêu vì $\sum_{i \le k-1} (x_i - m_{k-1}) = 0$, và giả thiết quy nạp cho phép nhận diện tổng đầu tiên chính là $M_{k-1}$. Gộp hai số hạng còn lại cho ta $\frac{k-1}{k}\,d_k^2 = d_k \cdot d_k\frac{k-1}{k} = d_k(x_k - m_k)$, trùng khớp với lượng mà công thức truy hồi cộng thêm. $\blacksquare$

<!--en:d784671e-->
Chứng minh rằng truy hồi Welford vẫn duy trì độ chính xác cao trong số học dấu phẩy động là bước khó hơn, và ở đây ta chỉ phác thảo trực giác cốt lõi (xem :citet:`Higham.2002` để biết phân tích đầy đủ). Thoạt nhìn, bước cập nhật của Welford vẫn trừ hai số lớn, vì cả $x_k$ lẫn $m_{k-1}$ đều nằm gần $10^9$. Tuy nhiên, theo bổ đề Sterbenz, phép trừ đó hoàn toàn không sinh sai số mới, đồng thời $x_k$ là dữ liệu đầu vào chính xác nên sai số duy nhất trong $d_k$ đến từ trung bình tích lũy – tối đa chỉ vài chục đơn vị chữ số cuối quanh $|m|$ sau $10^5$ bước. Do đó, mọi đại lượng cộng vào $M_k$ đều là độ lệch ở thang $s$, nên sai số làm tròn trong các phép cập nhật đi vào theo tỷ lệ với $s^2$ chứ không phải $m^2$. Ngay cả một độ chệch hằng $\varepsilon$ trong giá trị trung bình cũng chỉ làm dịch tổng bình phương đã quy tâm một lượng $N\varepsilon^2$, bởi số hạng bậc nhất nhân với $\sum_i(x_i-m)=0$. Trong thực tế, sai số của Welford đạt đúng ngưỡng độ nhạy tự thân của bài toán là $u|m|/s\approx 1.1\times10^{-7}$, trong khi công thức một lượt duyệt ngây thơ gánh sai số $(m/s)^2 u\approx 100$.

<!--en:9e758a61-->
Hãy so sánh cả ba phương pháp – công thức một lượt ngây thơ, thuật toán Welford và công thức hai lượt tham chiếu – trên $10^5$ mẫu fp64 có trung bình $10^9$ và phương sai $1$:

<!--en:fbc5c2b1-->
Ước lượng một lượt ngây thơ trả về bội số nguyên của $128$ (thường là $0$, $\pm128$ hoặc $\pm256$), lệch xa phương sai thực bằng $1$ và rất hay nhận giá trị âm. Tại sao lại là $128$? Cả $\frac1N\sum x_i^2$ lẫn $m^2$ đều nằm trong quãng tám $[2^{59}, 2^{60})$, nơi hai số fp64 liền kề cách nhau $2^{59-52}=128$, nên hiệu của chúng chỉ có thể là một bội nguyên của $128$: đúng bằng mức sai số dự đoán cỡ $100$ bị lượng tử hóa lên lưới số. Ngược lại, truy hồi Welford khớp với kết quả tham chiếu hai lượt tới ít nhất bảy chữ số – và thường đạt tám hoặc chín chữ số nhờ các sai số làm tròn trái dấu tự bù trừ một phần trên tổng.

<!--en:f6f531f6-->
Lời cảnh báo tương tự luôn áp dụng mỗi khi phương sai được tích lũy chỉ qua một lượt duyệt, chẳng hạn khi tính thống kê luồng trên một tập dữ liệu lớn. (Các mômen tích lũy mà tầng chuẩn hóa theo batch duy trì cho giai đoạn suy luận là trung bình trượt hàm mũ trong :numref:`sec_batch_norm`, vốn không trừ hai tổng tích lũy lớn.)

<!--en:3442b58e-->
### Thứ tự lấy tổng

<!--en:235baa6a-->
Cả công thức phương sai ngây thơ lẫn phương pháp hai lượt tham chiếu đều cộng dồn $10^5$ con số, và trong số học dấu phẩy động, thứ tự thực hiện phép cộng tạo ra khác biệt đáng kể. Mỗi phép cộng nhân thêm một thừa số $(1+\delta_k)$, nên trong phép cộng tuần tự từ trái sang phải, số hạng đầu tiên phải đi qua toàn bộ $n-1$ lần làm tròn. Tới xấp xỉ bậc nhất theo $u$, tổng từ trái sang phải thỏa mãn

<!--en:0f7b4446-->
Vì các số hạng đầu tiên tích lũy sai số làm tròn của mọi phép cộng kế tiếp, sai số trường hợp xấu nhất tăng tuyến tính theo $n$. Phép lấy tổng *từng cặp* tránh điều này bằng cách cộng đệ quy hai nửa mảng, nhờ đó mỗi số hạng chỉ đi qua $\log_2 n$ phép cộng và cận sai số thu hẹp còn $u\log_2 n\sum_i|x_i|$; hàm `sum` của NumPy cài đặt một biến thể chia khối dựa trên ý tưởng này. Thuật toán cộng có bù của Kahan còn tiến thêm một bước nữa khi lưu giữ sai số làm tròn của mỗi phép cộng vào một biến hiệu chỉnh tích lũy để đạt được cận sai số không phụ thuộc vào $n$ (Bài tập :exref:`ex_mdl-numerical-stability-conditioning-summation-error-growth`). Hãy thử cộng $10^7$ bản sao của số $0.1$ trong fp32 (có giá trị lưu trữ thực là $0.100000001490\ldots$) theo cả hai cách từ trái sang phải và từng cặp, trong đó mảng cộng từng cặp được đệm thêm các số không cho đủ $2^{24}$ phần tử rồi cộng gộp liên tiếp các cặp liền kề:

<!--en:fb42a8b3-->
Tổng từ trái sang phải dừng ở $1{,}087{,}937$ – cao hơn thực tế gần 9%, dù vẫn nằm trong cận lý thuyết $(n-1)u\sum_i|x_i|\approx6\times10^5$. Phép cộng từng cặp đạt $1{,}000{,}000$, chỉ lệch không quá $0.015$ so với tổng chính xác và nằm gọn trong cận $u\log_2 n\sum_i|x_i|\approx1.4$.

<!--en:5daecbfb-->
Thủ phạm đứng sau hiện tượng trôi giá trị khi cộng từ trái sang phải chính là hiệu ứng lưới từng xóa sổ các bước cập nhật trọng số nhỏ: mỗi số hạng cộng thêm bị làm tròn theo bước lưới của tổng tích lũy hiện hành. Một khi tổng vượt qua mốc $2^{19}=524{,}288$, các số fp32 cách nhau $1/16$, nên $0.1$ bằng $1.6$ bước lưới và mọi phép cộng đều bị làm tròn lên thành hai bước lưới là $0.125$ – lớn hơn thực tế tới 25%. Vượt lên trên $2^{20}$, bước lưới tăng gấp đôi thành $1/8$ và mỗi số hạng cộng thêm lại làm tròn về $0.125$; còn trước đó, trong khoảng giữa $2^{17}$ và $2^{19}$, nó bị làm tròn xuống còn $0.09375$. Vì phép cộng dấu phẩy động không có tính kết hợp, một phép gộp song song trên các luồng GPU không nhất thiết tạo ra từng bit giống hệt nhau giữa các thiết bị hay giữa các lần chạy. May mắn thay, truy hồi Welford cũng hỗ trợ phép gộp từng cặp: quy tắc hợp nhất trong Bài tập :exref:`ex_mdl-numerical-stability-conditioning-pairwise-merge` kết hợp các đại lượng thống kê từ hai tổng riêng, và đó chính là cơ chế hợp nhất các mômen tích lũy giữa nhiều thiết bị trong huấn luyện phân tán.

<!--en:38d6e966-->
## Tính điều kiện

<!--en:032fc82d-->
Số điều kiện của ma trận và các thừa số lọc của hồi quy ridge đã được xây dựng trong :numref:`sec_mdl-svd-low-rank`. Phần mới ở đây gồm sai số xuôi và sai số ngược, công thức đo sai số ngược cùng cái giá tính bằng số chữ số mất đi của phương trình chuẩn.

<!--en:a4111e72-->
### Hai đường thẳng gần song song

<!--en:cd772604-->
Từ đầu chương đến giờ, kết quả của một phép tính luôn là một con số. Với hệ phương trình tuyến tính, kết quả là một vector, và :numref:`subsec_mdl-condition-number` đã minh họa trên hệ

<!--en:b664cc5e-->
mức độ mong manh của một nghiệm như vậy. Nghiệm đúng là $(1,1)$, và chỉ cần tăng vế phải thứ hai thêm $10^{-4}$, ứng với biến thiên tương đối $3.5\times10^{-5}$ trong dữ liệu, nghiệm đã dịch chuyển tới $(0,2)$. Mỗi phương trình biểu diễn một đường thẳng trong mặt phẳng, và nghiệm là giao điểm của hai đường thẳng đó. Hai đường thẳng này có hệ số góc $-1$ và $-0.9999$, cắt nhau dưới một góc $0.003^\circ$, nên chỉ dịch nhẹ một đường cũng làm giao điểm trượt đi rất xa dọc theo đường kia (:numref:`fig_mdl-opt-two-lines`).

<!--en:f1cc3981-->
![Hệ phương trình tuyến tính trở nên nhạy cảm khi các đường thẳng của nó gần như song song. (a) Hai đường thẳng vuông góc cắt nhau tại $(1,1)$; dịch đường thứ hai đi $0.1$ làm giao điểm dịch chuyển 5%: hệ số khuếch đại là $1$, $\kappa=1$. (b) Hai đường thẳng $x_1+x_2=2$ và $x_1+1.1x_2=2.1$ cũng cắt nhau tại $(1,1)$, nhưng cùng độ dịch đó lại đẩy giao điểm tới $(0,2)$, tức thay đổi 100% chỉ từ mức thay đổi 3.4% trong $\mathbf{b}$: hệ số khuếch đại là $29$, bị chặn bởi $\kappa\approx42$. Hệ phương trình trong bài, với $1.0001$ thay cho $1.1$, có cùng hình học nhưng ở góc cắt $0.003^\circ$ và $\kappa\approx4\times10^4$.](../img/mdl-opt-two-lines.svg)

<!--en:f1eb4ff3-->
Hãy đọc lại các con số này theo chiều ngược lại. Giả sử một bộ giải trả về $\hat{\mathbf x}=(0,2)$ cho hệ ban đầu. **Sai số xuôi** (forward error), tức khoảng cách tới nghiệm đúng, lên tới 100%. Tuy nhiên, $(0,2)$ lại là nghiệm chính xác của một bài toán lân cận, trong đó $b_2$ thay đổi một lượng $10^{-4}$. Thay đổi nhỏ nhất như vậy trên dữ liệu được gọi là **sai số ngược** (backward error). Một bộ giải có sai số ngược rất nhỏ đã giải chính xác một bài toán lân cận, nhưng kết quả vẫn có thể cách rất xa đáp số thật.

<!--en:80af0f46-->
Cách xa đến đâu là thuộc tính của bài toán chứ không phải của bộ giải. Đó chính là số điều kiện trong :numref:`subsec_mdl-relative-condition-number` xuất hiện trở lại, nay áp dụng cho ánh xạ $\mathbf b\mapsto\mathbf A^{-1}\mathbf b$: hệ số lớn nhất mà theo đó biến thiên tương đối ở đầu vào có thể khuếch đại thành biến thiên tương đối ở đầu ra, lấy trên mọi vế phải và mọi hướng biến thiên. Với ma trận có các giá trị suy biến $\sigma_1\ge\cdots\ge\sigma_d>0$, hệ số đó bằng $\kappa(\mathbf A)=\sigma_1/\sigma_d$ (:numref:`subsec_mdl-condition-number`), và với hệ hai đường thẳng trên nó xấp xỉ $4\times10^4$. Độ dịch $(0,10^{-4})$ đạt tới $2.8\times10^4$ trong mức đó, bởi nó chưa nằm đúng theo hướng bị khuếch đại mạnh nhất.

<!--en:87a0dc96-->
### Sai số ngược và sai số xuôi

<!--en:eccc0dbf-->
Với hệ phương trình tuyến tính $\mathbf A\mathbf x=\mathbf b$ và nghiệm tính được $\hat{\mathbf x}$, sai số xuôi là $\|\hat{\mathbf x}-\mathbf x\|/\|\mathbf x\|$, còn sai số ngược là độ lớn của thay đổi nhỏ nhất trên dữ liệu sao cho $\hat{\mathbf x}$ trở thành nghiệm chính xác. Một thuật toán được gọi là **ổn định ngược** (backward stable) nếu sai số ngược của nó có cỡ $u$, nghĩa là nó trả về nghiệm chính xác của một bài toán chỉ sai khác bài toán đã cho khoảng một lần làm tròn dữ liệu. Phân tích SVD và phân tích QR đều ổn định ngược, và trong thực tế phân tích LU có chọn phần tử trụ mà `np.linalg.solve` sử dụng cũng vậy. Công thức phương sai một lượt duyệt thì không: phương sai của bất kỳ tập dữ liệu nào cũng không âm, nên một đầu ra âm không thể là phương sai chính xác của bất kỳ dữ liệu nào.

<!--en:cc361c56-->
Định nghĩa này đòi hỏi cực tiểu hóa trên mọi thay đổi của dữ liệu. May mắn thay, khi xét thay đổi trên ma trận, bài toán có nghiệm dạng đóng tính trực tiếp được từ phần dư.

<!--en:ff31aac7-->
**Mệnh đề (sai số ngược tính từ phần dư).** *Giả sử $\hat{\mathbf x}\ne\mathbf 0$ và $\mathbf r=\mathbf b-\mathbf A\hat{\mathbf x}$. Giá trị $\|\Delta\mathbf A\|_2$ nhỏ nhất thỏa mãn $(\mathbf A+\Delta\mathbf A)\hat{\mathbf x}=\mathbf b$ là $\|\mathbf r\|/\|\hat{\mathbf x}\|$, đạt được tại $\Delta\mathbf A=\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$.*

<!--en:74d7a271-->
**Chứng minh.** Mọi ma trận $\Delta\mathbf A$ như vậy đều thỏa mãn $\Delta\mathbf A\hat{\mathbf x}=\mathbf b-\mathbf A\hat{\mathbf x}=\mathbf r$, suy ra $\|\mathbf r\|\le\|\Delta\mathbf A\|\,\|\hat{\mathbf x}\|$. Ma trận hạng một $\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$ ánh xạ $\hat{\mathbf x}$ thành $\mathbf r$, và chuẩn của nó bằng $\|\mathbf r\|\,\|\hat{\mathbf x}\|/\|\hat{\mathbf x}\|^2=\|\mathbf r\|/\|\hat{\mathbf x}\|$. $\blacksquare$

<!--en:84c565ec-->
Tính tương đối theo độ lớn của $\mathbf A$, sai số ngược là

<!--en:90c920f0-->
Phần dư nhỏ chứng nhận sai số ngược nhỏ, bất kể điều kiện của bài toán ra sao. Với $\hat{\mathbf x}=(0,2)$ trong hệ hai đường thẳng, ta có $\mathbf r=(0,-10^{-4})$ và $\omega=10^{-4}/(2.00005\cdot2)=2.5\times10^{-5}$. Phiên bản cho phép nhiễu cả $\mathbf b$ là của Rigal và Gaches (xem :citet:`Higham.2002`). Trong số học dấu phẩy động, bản thân phần dư cũng được tính kèm sai số làm tròn, nên các giá trị $\omega$ in ra nhỏ hơn khoảng $u$ thực chất chỉ là nhiễu.

<!--en:3101d10e-->
Số điều kiện chuyển đổi sai số ngược thành sai số xuôi. Đây là kết quả cốt lõi cần ghi nhớ, và phép chứng minh chỉ cần hai chuẩn $\|\mathbf A\|=\sigma_1$ và $\|\mathbf A^{-1}\|=1/\sigma_d$ (:numref:`sec_mdl-svd-low-rank`).

<!--en:a36ca097-->
**Mệnh đề (sai số xuôi $\le$ số điều kiện $\times$ sai số ngược).** *Giả sử $\mathbf{A}$ khả nghịch, $\mathbf{A}\mathbf{x} = \mathbf{b}$, và nghiệm tính được $\hat{\mathbf{x}}$ giải chính xác một hệ lân cận $(\mathbf{A} + \Delta\mathbf{A})\,\hat{\mathbf{x}} = \mathbf{b}$ với $\|\Delta\mathbf{A}\| \le \omega \|\mathbf{A}\|$. Khi đó*

<!--en:a024330e-->
**Chứng minh.** Lấy $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ trừ đi $\mathbf{A}\mathbf{x} = \mathbf{b}$ ta được $\mathbf{A}(\hat{\mathbf{x}} - \mathbf{x}) = -\Delta\mathbf{A}\,\hat{\mathbf{x}}$, suy ra $\hat{\mathbf{x}} - \mathbf{x} = -\mathbf{A}^{-1}\Delta\mathbf{A}\,\hat{\mathbf{x}}$ và

<!--en:c58a8be2-->
Sai số ở đây được đo tương đối theo $\hat{\mathbf x}$, tức vector mà ta đang có trong tay. Nếu đo tương đối theo nghiệm đúng $\mathbf x$, thay $\|\hat{\mathbf x}\|\le\|\mathbf x\|+\|\hat{\mathbf x}-\mathbf x\|$ rồi giải theo $\|\hat{\mathbf x}-\mathbf x\|$ sẽ cho cận $\kappa\omega/(1-\kappa\omega)$ khi $\kappa\omega<1$, trùng với cận trên ở bậc nhất. Trên hệ hai đường thẳng, $\kappa\omega=4\times10^4\cdot
2.5\times10^{-5}=1.0$, và sai số tương đối theo $\hat{\mathbf x}$ là $\|(-1,1)\|/\|(0,2)\|=0.71$, nằm bên trong cận. Trường hợp sai số nằm ở vế phải thay vì ở ma trận có cận tương ứng trong :numref:`subsec_mdl-condition-number`.

<!--en:7df9ad92-->
Một bộ giải ổn định ngược có $\omega\approx u$, nên lấy $\log_{10}$ của cận trên cho ta quy tắc kinh nghiệm

<!--en:e62bc217-->
Quy tắc này phản ánh trường hợp xấu nhất. Một ma trận có $\kappa=10^3$ có thể làm mất ba trong bảy chữ số có nghĩa của fp32. Tuy nhiên, ví dụ xuyên suốt chương $\tfrac12(x_1^2+1000x_2^2)$ cũng có cùng $\kappa$ đó nhưng không mất chữ số nào: ma trận của nó là ma trận đường chéo, và mỗi ẩn chỉ cần đúng một phép chia được làm tròn chính xác.

<!--en:110825a9-->
### Ví dụ: ma trận Hilbert

<!--en:d25a6d9b-->
**Ma trận Hilbert** $\mathbf H_{ij}=1/(i+j-1)$, với $i,j=1,\ldots,n$, có số điều kiện tăng theo hàm mũ theo $n$: các hàng của nó trở nên gần song song theo đúng cách như hai đường thẳng ở trên. Ta giải $\mathbf H\mathbf x=\mathbf b$ với $\mathbf b=\mathbf H\mathbf 1$, có nghiệm chính xác là $\mathbf 1$, rồi so sánh sai số xuôi với quy tắc kinh nghiệm và với sai số ngược :eqref:`eq_mdl-opt-residual-backward-error`. Cần lưu ý một điểm trước khi phán xét bộ giải. Việc tính $\mathbf b=\mathbf H\mathbf 1$ trong fp64 đã làm tròn mọi phần tử của $\mathbf b$, tạo ra một thay đổi dữ liệu có cỡ tương đối $u$ ngay trước khi bộ giải bắt đầu chạy. (Việc làm tròn các phần tử $1/3$, $1/7$, … không gây hại ở đây vì $\mathbf b$ được tạo từ chính ma trận đã lưu trong bộ nhớ.) Riêng bước làm tròn đó đã gây thiệt hại bao nhiêu? Mọi số fp64 đều là số hữu tỷ, nên hệ phương trình đã lưu cũng có thể giải chính xác không làm tròn bằng phép khử Gauss–Jordan trên các phần tử kiểu `Fraction`. Bảng kết quả đặt sai số của phép giải chính xác đó cạnh sai số của `np.linalg.solve`.

<!--en:4f47b596-->
Với các số chiều $n \in \{4, 6, 8, 10, 12\}$, bây giờ ta dựng ma trận Hilbert `H` kích thước $n \times n$ cùng vế phải `b = H @ x_true`, rồi so sánh bộ giải dấu phẩy động `np.linalg.solve(H, b)` với `solve_exact(H, b)` theo số điều kiện, sai số xuôi, số chữ số giữ được và sai số ngược:

<!--en:256bf733-->
Số chữ số giữ được giảm từ khoảng $13$ tại $n=4$ xuống thấp hơn một chữ số rất nhiều tại $n=12$, trong khi sai số ngược vẫn giữ ở mức khoảng $10^{-16}$ hoặc thấp hơn: mỗi vector tính được đều giải chính xác một hệ chỉ khác hệ đã lưu ở chữ số thứ mười sáu hoặc mười bảy. Vậy bộ giải có đáng bị quy trách nhiệm cho các chữ số bị mất không? Cột cuối cùng minh oan cho nó. Phép giải chính xác trên hệ đã lưu vốn không phạm bất kỳ sai số làm tròn nào, nhưng vẫn lệch khỏi $\mathbf 1$ một lượng cùng bậc ở mọi hàng, xấp xỉ $10^{-7}$, $10^{-4}$ và $10^{-1}$ tương ứng với $n=8$, $10$ và $12$. Các chữ số đã mất ngay từ lúc lưu $\mathbf b$, trước khi bất kỳ bộ giải nào chạy. Quy tắc kinh nghiệm tỏ ra bi quan khoảng một chữ số (dao động từ nửa chữ số đến một chữ số rưỡi tùy từng hàng), vì sai số không nằm thẳng hàng với hướng bị khuếch đại mạnh nhất. Tại $n=12$, $\kappa u\approx2$ nên cận trên không còn ràng buộc được gì nữa. Các chữ số thập phân cuối cùng có thể thay đổi theo bản dựng LAPACK, nhưng xu hướng chung thì không đổi.

<!--en:15aeb25f-->
### Tính điều kiện của phương trình chuẩn

<!--en:1975569c-->
Bài toán bình phương tối thiểu $\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2$ với $\mathbf A\in\mathbb R^{n\times d}$ có đủ hạng cột được giải bằng phương trình chuẩn $\mathbf{A}^\top\mathbf{A}\mathbf{w}=\mathbf{A}^\top\mathbf{b}$. Đây là một con đường tương đương về mặt đại số nhưng đi qua một ma trận có điều kiện xấu hơn (:numref:`subsec_mdl-condition-number`):

<!--en:01dee8d8-->
Ta từng gặp hiện tượng này ở công thức phương sai một lượt duyệt: công thức tiện lợi làm bình phương số điều kiện của bài toán. Theo quy tắc kinh nghiệm, phương trình chuẩn có thể đánh mất khoảng $2\log_{10}\kappa$ chữ số. Ngược lại, phép giải qua phân tích QR ($\mathbf A=\mathbf Q\mathbf R$ với $\mathbf Q$ trực chuẩn và $\mathbf R$ tam giác) hoặc qua SVD làm việc trực tiếp trên $\mathbf A$ và chỉ mất khoảng $\log_{10}\kappa$ chữ số, *khi phần dư $\mathbf b-\mathbf A\mathbf w$ nhỏ*. Khi phần dư lớn, bản thân bài toán bình phương tối thiểu vốn đã nhạy cảm hơn: số điều kiện của nó cỡ $\kappa+\kappa^2\tan\theta$, trong đó $\theta$ là góc giữa $\mathbf b$ và không gian cột của $\mathbf A$. Khi đó QR và SVD cũng mất xấp xỉ $2\log_{10}\kappa$ chữ số, nhưng không bao giờ mất nhiều hơn mức mà bản chất bài toán buộc phải chịu; còn phương trình chuẩn luôn mất chừng ấy chữ số bất kể phần dư lớn hay nhỏ.

<!--en:88ed4838-->
Ví dụ xuyên suốt chương có điều kiện quá tốt nên chưa bộc lộ rõ sự khác biệt: ma trận thiết kế của nó có $\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$, nên $\kappa(\mathbf A)=\sqrt{1000}\approx32$. Do đó ô mã dưới đây tạo ra các ma trận thiết kế khó hơn, với $\kappa(\mathbf A)=10^3$ và $10^6$, từ các nhân tử trực chuẩn ngẫu nhiên cùng vế phải nằm trong không gian cột (phần dư bằng không). Ta kỳ vọng độ chênh lệch tương ứng là ba và sáu chữ số:

<!--en:9764538f-->
Tại $\kappa(\mathbf A)=10^3$, phương trình chuẩn giữ được khoảng $10$ đến $12$ chữ số so với khoảng $14$ chữ số của `lstsq`; còn tại $10^6$, nó chỉ giữ được khoảng $4$ đến $6$ chữ số so với khoảng $11$ đến $13$ chữ số. Số chữ số cụ thể dao động một hai đơn vị giữa các lần chạy; khoảng cách giữa hai phương pháp phân tán quanh $\log_{10}\kappa$, phần lớn lệch không quá một chữ số. Đây là lý do `lstsq` và ma trận nghịch đảo giả trong :numref:`subsec_mdl-pseudoinverse` được tính từ SVD chứ không tính từ $(\mathbf A^\top\mathbf A)^{-1}\mathbf A^\top$.

<!--en:be001942-->
### Điều chuẩn ridge và tính điều kiện

<!--en:0264bb49-->
Khi bản thân $\kappa(\mathbf A)$ đã lớn do các đặc trưng gần cộng tuyến hoặc ma trận thiết kế thiếu hạng, không cách chọn thuật toán nào cứu vãn được: chính bài toán phải thay đổi. Có một cách thay đổi vẫn giữ nguyên đáp số. **Bộ tiền điều kiện** (preconditioner) thực hiện đổi biến để bài toán mới có điều kiện tốt hơn và nghiệm của nó ánh xạ ngược về nghiệm ban đầu. Chia mỗi cột của $\mathbf A$ cho chuẩn của cột đó là một ví dụ (Bài tập :exref:`ex_mdl-numerical-stability-conditioning-feature-scaling`), và các cỡ bước theo từng tọa độ trong :numref:`sec_mdl-adaptive-stochastic-methods` cũng thực hiện đúng vai trò này bên trong bộ tối ưu.

<!--en:67ffd154-->
Điều chuẩn ridge còn làm thay đổi cả đáp số. Phương pháp này cực tiểu hóa $\tfrac12\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2+\tfrac\lambda2\|\mathbf{w}\|^2$, có điểm cực tiểu là

<!--en:4da7b455-->
tức nghiệm ridge trong :numref:`subsec_mdl-pseudoinverse`. Gọi $\sigma_1\ge\cdots\ge\sigma_d\ge0$ là các giá trị suy biến của $\mathbf A\in\mathbb R^{n\times d}$, với $\sigma_i=0$ vượt quá hạng của ma trận. Ma trận $\mathbf A^\top\mathbf A+\lambda\mathbf I$ có cùng các vector riêng với $\mathbf A^\top\mathbf A$ và có các trị riêng $\sigma_i^2+\lambda\ge\lambda>0$. Vì thế nó xác định dương, do đó khả nghịch ngay cả khi $\mathbf A$ thiếu hạng, đồng thời

<!--en:93033a34-->
Bất cứ khi nào $\sigma_1>\sigma_d$, tỷ số này giảm ngặt theo $\lambda$ (đạo hàm của nó là $(\sigma_d^2-\sigma_1^2)/(\sigma_d^2+\lambda)^2<0$) và tiến dần về $1$ khi $\lambda\to\infty$. Việc cộng thêm $\lambda$ nâng sàn của phổ lên. Chừng nào $\lambda\ll\sigma_1^2$, trần phổ hầu như không xê dịch, nên $\kappa$ giảm gần như tỷ lệ thuận với $1/\lambda$ một khi $\lambda\gg\sigma_d^2$. Số hạng giảm chấn trong các bộ tối ưu bậc hai và lượng nhiễu nhỏ cộng vào ma trận hạt nhân trong hồi quy quá trình Gauss (:numref:`chap_gp`) thực chất chính là $\lambda\mathbf I$ này dưới những tên gọi khác.

<!--en:85d189e6-->
Cái giá phải trả là điểm cực tiểu bị dịch đi. Theo ký hiệu hiện tại, với $\mathbf v_i$ là các vector suy biến phải của $\mathbf A$ và $\mathbf w_0=\mathbf A^+\mathbf b$ là nghiệm bình phương tối thiểu có chuẩn nhỏ nhất, các thừa số lọc trong :numref:`subsec_mdl-pseudoinverse` có dạng

<!--en:77623d71-->
Điều chuẩn ridge triệt giảm mạnh nhất những hướng có $\sigma_i$ nhỏ, mà đó lại chính là những hướng nơi phép giải không điều chuẩn khuếch đại sai số dữ liệu lên theo hệ số $1/\sigma_i$. :numref:`fig_mdl-opt-conditioning-ellipse` minh họa tác động này lên các đường mức; mỗi khung hình đều lấy tâm tại chính điểm cực tiểu của nó, nên độ dịch của điểm cực tiểu về phía gốc tọa độ không được vẽ ra.

<!--en:7782d3d5-->
![Các đường mức của hàm mục tiêu bình phương tối thiểu trước và sau khi cộng số hạng ridge $\tfrac\lambda2\|\mathbf{w}\|^2$, vẽ cho $\kappa=16$ để cả hai khung hình đều dễ quan sát (nếu dùng $\kappa=1000$ của ví dụ xuyên suốt thì đường mức sẽ dẹt như một đoạn thẳng). Số hạng phạt nâng mọi trị riêng của $\mathbf{A}^\top\mathbf{A}$ thêm $\lambda$; các bán trục tỷ lệ với $1/\sqrt{\sigma_i^2+\lambda}$, trải dài ở hướng có độ cong nhỏ, và thung lũng hẹp được bo tròn thành dạng lòng chảo. Màu cam: các điểm lặp của hạ gradient xuất phát từ cùng điểm đầu với cỡ bước cố định tốt nhất của từng khung hình; mũi tên xanh lá: các trục chính kèm nhãn độ cong tương ứng.](../img/mdl-opt-conditioning-ellipse.svg)

<!--en:d195e7b3-->
Cùng hệ số $\kappa$ đó cũng quyết định số bước lặp của hạ gradient trên hàm mục tiêu ridge. Với cỡ bước cố định tốt nhất, hạ gradient trên hàm bậc hai có số điều kiện $\kappa>1$ co sai số theo hệ số $\rho=(\kappa-1)/(\kappa+1)$ sau mỗi bước (:numref:`sec_mdl-gradient-based-optimization`). Khởi phát từ gốc tọa độ, nơi sai số bằng $-\mathbf w^\star$, sai số tương đối sau $k$ bước thỏa mãn $\|\mathbf w_k-\mathbf w^\star\|/\|\mathbf w^\star\|\le\rho^k$, nên ngưỡng dung sai $0<\mathrm{tol}<1$ đạt được trong vòng

<!--en:29cd6653-->
Bất đẳng thức thứ hai đúng vì $\log\frac{\kappa+1}{\kappa-1}=2\,\mathrm{artanh}(1/\kappa)\ge2/\kappa$. Để đạt độ chính xác sáu chữ số, cận này cần tối đa $\tfrac12\log10^6=6.9$ bước cho mỗi đơn vị của $\kappa$; khi chạy trong không gian nhiều hơn hai chiều, thuật toán có thể kết thúc sớm hơn (Bài tập :exref:`ex_mdl-numerical-stability-conditioning-feature-scaling`).

<!--en:6070516e-->
Một giá trị $\lambda$ cho trước tiết kiệm được bao nhiêu bước lặp, và phải đánh đổi điều gì? Ta đo cả hai đại lượng trên ví dụ xuyên suốt chương. Hàm mục tiêu $\tfrac12(w_1^2+1000w_2^2)-w_1-1000w_2$ là bài toán bình phương tối thiểu với $\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$ và $\mathbf A^\top\mathbf b=(1,1000)$. Điểm cực tiểu gốc là $(1,1)$, nên điểm cực tiểu ridge thể hiện trực tiếp hai thừa số lọc. Hàm `gd_iterations` chạy hạ gradient với cỡ bước cố định tốt nhất rồi trả về số bước lặp cùng điểm cực tiểu ridge:

<!--en:b01eb3fd-->
Số điều kiện giảm từ $1000$ xuống $2$ khi $\lambda$ tăng từ $0$ lên $1000$, và số bước lặp cũng giảm theo từ $6{,}908$ xuống còn $13$. Tỷ số giữa số bước và $\kappa$ giữ ở gần mức $6.9$ (khi $\kappa$ nhỏ, xấp xỉ $2/\kappa$ trở nên lỏng và việc làm tròn lên số bước nguyên bắt đầu đáng kể). Cột cuối cùng cho thấy cái giá của số bước tiết kiệm được. Tại $\lambda=1$, hướng chậm với $\sigma^2=1$ bị co một nửa xuống $0.5$, trong khi hướng cứng với $\sigma^2=1000$ chỉ dịch đi $0.1\%$. Tại $\lambda=1000$, hướng cứng cũng bị co đi một nửa. Quét qua dải giá trị của $\lambda$ cho phép quan sát đồng thời $\kappa$ và số bước lặp:

<!--en:b0662800-->
Trên hệ trục log–log, hai đường cong chạy song song, cách nhau một hệ số $6.9$, với độ dốc xấp xỉ $-1$ chừng nào $\lambda$ còn nằm hẳn giữa hai trị riêng $1$ và $1000$. Như vậy, điều chuẩn ridge cải thiện tính điều kiện cho cả phép giải hệ tuyến tính lẫn hạ gradient, và trả giá cho cả hai bằng cách co nghiệm lại. :numref:`subsec_mdl-weight-decay-duality` cho thấy số hạng phạt $\tfrac\lambda2\|\mathbf w\|^2$ tương ứng với một ràng buộc trên $\|\mathbf w\|$, nên giá trị $\lambda$ được chọn vì lý do thống kê cũng đồng thời ấn định tính điều kiện của phép tính.

<!--en:3ce0d1d9-->
Không công cụ nào ở trên bao quát được loại sai số tích lũy và phình to qua hàng loạt bước lặp liên tiếp, chẳng hạn gradient lan truyền qua hàng trăm tầng mạng; :numref:`sec_numerical_stability` sẽ bàn tới vấn đề đó.

<!--en:30ac03ff-->
## Tóm tắt

<!--en:0a12b873-->
Một định dạng dấu phẩy động lưu trữ các con số với khoảng $p$ bit độ chính xác tương đối cùng một miền số mũ hữu hạn. Mỗi phép làm tròn gây ra sai số tương đối tối đa $u=2^{-p-1}$, trong khi tràn trên, tràn dưới và việc đánh mất một lượng cập nhật nhỏ lại là các hiệu ứng tuyệt đối mà mô hình sai số tương đối không phản ánh hết. Hàm softmax và entropy chéo gặp sự cố vì đi vòng qua các giá trị trung gian vượt quá khả năng biểu diễn của định dạng, còn công thức phương sai một lượt duyệt thất bại vì trừ hai số lớn gần bằng nhau; bản thân đáp số cuối cùng của chúng đều không hề cực đoan. Kỹ thuật dịch theo cực đại, tính entropy chéo trực tiếp từ logit và công thức truy hồi của Welford giúp tránh được đường vòng đó. Số điều kiện tương đối $\kappa_f=|xf'/f|$ tách biệt một thuật toán tồi khỏi một bài toán khó: khi nó nhỏ mà kết quả tính ra vẫn tệ thì lỗi thuộc về thuật toán. Với hệ phương trình tuyến tính, $\kappa(\mathbf A)$ chặn sai số xuôi bằng $\kappa$ nhân với sai số ngược (được chứng nhận qua phần dư), nên ta mất khoảng $\log_{10}\kappa$ chữ số, và mất gấp đôi số đó nếu đi qua phương trình chuẩn. Điều chuẩn ridge cộng thêm $\lambda$ vào mọi bình phương giá trị suy biến, qua đó hạ thấp $\kappa$ cho cả phép giải hệ lẫn hạ gradient, với cái giá là làm co nghiệm theo các thừa số lọc $\sigma_i^2/(\sigma_i^2+\lambda)$.

<!--en:2294243a-->
## Bài tập

<!--en:54106c70-->
1. **Cửa sổ co giãn mất mát.** Kỹ thuật co giãn mất mát nhân hàm mất mát với hệ số $S$, kéo theo mọi gradient đều được nhân với $S$, sau đó chia lại gradient cho $S$ khi đã chuyển sang fp32. Trong fp16, số chuẩn hóa nhỏ nhất là $2^{-14} \approx 6.1 \times 10^{-5}$, số dưới chuẩn nhỏ nhất là $2^{-24} \approx 6.0 \times 10^{-8}$ (các giá trị nhỏ hơn $2^{-25}$ bị làm tròn về bằng 0), và số hữu hạn lớn nhất là $65504$. Giả sử các phần tử gradient chính xác khác không của một mạng có độ lớn nằm giữa $10^{-9}$ và $10^{-1}$, đồng thời lượt lan truyền ngược tính các gradient đã co giãn trong fp16.
    1. Hãy tìm tất cả các lũy thừa của hai cho hệ số $S$ sao cho mọi gradient đã co giãn đều là số fp16 chuẩn hóa.
    1. Các gradient của một mạng sâu hơn có độ lớn trải từ $10^{-12}$ đến $10^{-1}$. Hãy chứng minh rằng không có hệ số tỷ lệ nào giữ được tất cả chúng ở miền chuẩn hóa. Hãy chọn lũy thừa của hai lớn nhất cho $S$ mà không gây tràn trên. Khi đó một gradient đã co giãn ứng với độ lớn gốc $10^{-12}$ giữ được bao nhiêu bit có nghĩa, và sai số làm tròn tương đối của nó bằng bao nhiêu?
    1. Co giãn mất mát động (:numref:`subsec_loss_scaling`) chọn hệ số lớn nhất chưa gây tràn trên và do đó chấp nhận hy sinh các gradient nhỏ nhất. Vì sao hy sinh đầu nhỏ lại là lựa chọn hợp lý hơn?
    1. Câu trả lời cho hai ý đầu thay đổi thế nào khi các gradient được tính trong bf16?
   :exlabel:`ex_mdl-numerical-stability-conditioning-loss-scale-window`

<!--en:622686bd-->
1. [code] **Quy lỗi cho bài toán hay cho thuật toán.** Mỗi biểu thức dưới đây được tính trong fp32. Với từng biểu thức, hãy tính số điều kiện tương đối :eqref:`eq_mdl-opt-kappa-f` của *hàm số* trong miền đã nêu và hệ số triệt tiêu :eqref:`eq_mdl-opt-cancellation-factor` của *công thức như cách viết*. Hãy kết luận lỗi thuộc về bài toán hay thuật toán, rồi viết lại công thức để sai số đạt đúng mức của bài toán. Kiểm tra cả hai dạng công thức bằng cách đối chiếu với fp64.
    1. Nghiệm có độ lớn nhỏ hơn của phương trình $ax^2 + bx + c = 0$ với $b > 0$ và $b^2 \gg 4|ac|$, xét như hàm theo $c$, chẳng hạn tại $a = c = 1$ và $b = 10^4$. (Gợi ý: nhân với biểu thức liên hợp.)
    1. Hàm $\log(1 - e^{-x})$ với $x > 0$, dùng để tính $\log(1 - q)$ từ $\log q = -x$, tại $x \in \{10^{-6}, 10^{-3}, 1, 20\}$. Hãy tìm một dạng biểu diễn chính xác khi $x$ nhỏ và một dạng chính xác khi $x$ lớn, đồng thời chọn điểm chuyển đổi giữa hai dạng.
    1. Mất mát entropy chéo nhị phân của logit $t$ ứng với nhãn $1$, tức $\log(1+e^{-t})$, tại $t\in\{-800,-50,0,50\}$. Tại những giá trị nào công thức viết nguyên bản bị tràn trên, và tại giá trị nào nó trả về $0$? Hãy chứng minh rằng $\max(-t,0)+\mathrm{log1p}(e^{-|t|})$ bằng đúng biểu thức đó, không bao giờ tràn trên và không làm mất chữ số nào. Biểu thức này tương ứng với phần nào trong bất đẳng thức kẹp của log-sum-exp?
    1. $\sqrt{x+1}-\sqrt x$ tại $x=10^8$.
   :exlabel:`ex_mdl-numerical-stability-conditioning-blame`

    *Ý 2 được phỏng theo Martin Mächler, [Accurately Computing log(1 − exp(−|a|))](https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf), Mục 2.*

<!--en:47f4de5d-->
1. [code] **Phương trình chuẩn trong dấu phẩy động.** Phương trình chuẩn bình phương số điều kiện :eqref:`eq_mdl-opt-kappa-squared`.
    1. Với $\tau > 0$, ma trận $\mathbf{A}$ kích thước $(m + 1) \times m$ của :citet:`Lauchli.1961` có hàng đầu tiên gồm toàn số một và khối $\tau\mathbf{I}$ nằm bên dưới. Hãy tính $\mathbf{A}^\top\mathbf{A}$, các giá trị suy biến của $\mathbf{A}$ và $\kappa(\mathbf{A})$. Chứng minh rằng với $\tau = 10^{-8}$, ma trận $\mathbf{A}^\top\mathbf{A}$ bị làm tròn thành ma trận suy biến trong fp64. Quy tắc kinh nghiệm trong :numref:`subsec_mdl-conditioning-revisited` dự đoán phép giải bình phương tối thiểu dựa trên QR với ma trận $\mathbf{A}$ này giữ được bao nhiêu chữ số đúng khi $\mathbf b$ nằm trong miền giá trị của $\mathbf A$? Dự đoán đó thay đổi thế nào khi phần dư lớn?
    1. Hãy sửa ô mã `#numerical-stability-conditioning-normal-equations` để quét $\kappa(\mathbf{A}) = 10^k$ với $k = 2, \ldots, 10$. Vẽ đồ thị số chữ số đúng của phương trình chuẩn và của `lstsq` theo $k$, kèm hai đường quy tắc kinh nghiệm $16-2k$ và $16-k$. Tại giá trị $k$ nào quy tắc dự đoán phương trình chuẩn không còn giữ được chữ số đúng nào, và bạn quan sát thấy gì tại đó?

<!--en:8cfb82fe-->
1. [code] **Co giãn đặc trưng như một phép tiền điều kiện hóa.** Các đặc trưng đo bằng những đơn vị khác nhau khiến các cột của ma trận thiết kế có chuẩn chênh lệch rất lớn. Cho $\mathbf{X}$ là ma trận $200 \times 5$ gồm các phần tử tuân theo phân phối chuẩn tắc, đặt $\mathbf{A} = \mathbf{X}\,\mathrm{diag}(1, 3, 10, 30, 100)$ và $\mathbf{b} = \mathbf{A}\mathbf{w}^\star$ với $\mathbf{w}^\star$ ngẫu nhiên.
    1. Hãy áp dụng hàm `gd_iterations` trong ô mã `#numerical-stability-conditioning-ridge` (nhận đầu vào là $\mathbf A^\top\mathbf A$ và $\mathbf A^\top\mathbf b$) cho ma trận thiết kế này tại $\lambda = 0$. Tính $\kappa(\mathbf{A}^\top\mathbf{A})$ và so sánh số bước lặp thực tế với cận :eqref:`eq_mdl-opt-gd-iteration-bound`. Giải thích vì sao số bước thực tế thấp hơn cận thông qua các thành phần sai số ban đầu dọc theo hai vector riêng cực trị của $\mathbf A^\top\mathbf A$.
    1. Hãy chia mỗi cột của $\mathbf{A}$ cho chuẩn của chính cột đó rồi lặp lại phép đo. Điểm cực tiểu của bài toán đã co giãn ánh xạ ngược về $\mathbf{w}^\star$ như thế nào?
    1. Ý 2 của Bài tập :exref:`ex_mdl-gradient-based-optimization-newton-show-that-any` trong :numref:`sec_mdl-curvature-methods` biểu diễn hạ gradient trong hệ tọa độ mới $\mathbf{u}$ với $\mathbf{w} = \mathbf T\mathbf{u}$ thành hạ gradient trên bài toán gốc được tiền điều kiện hóa bởi ma trận xác định dương $\mathbf P$, với công thức cập nhật $\mathbf{w} \leftarrow \mathbf{w} - \eta\,\mathbf{P}^{-1}\nabla f(\mathbf{w})$. Ma trận $\mathbf T$ và $\mathbf P$ nào tương ứng với phép co giãn cột? Ma trận $\mathbf P$ liên hệ thế nào với đường chéo của $\mathbf{A}^\top\mathbf{A}$?
   :exlabel:`ex_mdl-numerical-stability-conditioning-feature-scaling`

<!--en:4f1001d2-->
1. [code] **Làm tròn ngẫu nhiên.** ● Phép làm tròn ngẫu nhiên :cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015` làm tròn một số thực $x$ nằm giữa hai giá trị biểu diễn được liền kề $x_- < x_+$ lên $x_+$ với xác suất $q = (x - x_-)/(x_+ - x_-)$ và xuống $x_-$ trong trường hợp ngược lại.
    1. Hãy chứng minh rằng giá trị sau làm tròn có kỳ vọng bằng $x$ và phương sai $q(1 - q)\Delta^2 \le \Delta^2/4$, trong đó $\Delta = x_+ - x_-$.
    1. Một trọng số bf16 khởi đầu tại $w = 1$ và nhận $K = 1000$ lần cập nhật có độ lớn $-10^{-4}$, mỗi lần đều theo sau bởi phép làm tròn ngẫu nhiên. Trọng số luôn nằm trong đoạn $[0.5, 1]$, nơi khoảng cách lưới bf16 là $\Delta = 2^{-8}$. Hãy chứng minh rằng sai số làm tròn ở các bước khác nhau không tương quan với nhau, từ đó dự đoán kỳ vọng và độ lệch chuẩn của trọng số cuối cùng. Phép làm tròn về số gần nhất cho ra trọng số cuối cùng bằng bao nhiêu?
    1. Với một số fp32 dương, việc cộng một số nguyên ngẫu nhiên phân phối đều trên $\{0, \ldots, 2^{16} - 1\}$ vào dãy bit của nó rồi xóa 16 bit thấp về không sẽ làm tròn ngẫu nhiên số đó sang bf16. Hãy giải thích vì sao. Hãy lập trình phép làm tròn này bên cạnh hàm `to_bf16` của :numref:`subsec_mdl-floating-point` và kiểm chứng các dự đoán ở ý trước qua 1000 lần chạy độc lập. So sánh kết quả với một bản sao trọng số chính kiểu fp32 nhận cùng chuỗi cập nhật đó.
   :exlabel:`ex_mdl-numerical-stability-conditioning-stochastic-rounding`

<!--en:a75cd6c3-->
1. **Phép trừ chính xác.** ● Một phép trừ có thể hoàn toàn chính xác nhưng vẫn trả về hiệu số thiếu chính xác.
    1. Hãy chứng minh rằng cận :eqref:`eq_mdl-opt-cancellation-factor` đạt dấu bằng với các giá trị $\delta_a$ và $\delta_b$ thích hợp thỏa mãn $|\delta_a|,|\delta_b|\le u$.
    1. Hãy chứng minh bổ đề Sterbenz :cite:`Sterbenz.1974`: nếu $a$ và $b$ là hai số dấu phẩy động trong định dạng :eqref:`eq_mdl-opt-float-format` thỏa mãn $b/2 \le a \le 2b$, thì $a - b$ cũng là một số dấu phẩy động biểu diễn được chính xác, nên hiệu tính ra hoàn toàn không có sai số làm tròn. Giả thiết định dạng có bao gồm các số dưới chuẩn.
    1. Trong ô mã `#numerical-stability-conditioning-log1p`, hiệu số fp32 $a - b$ lệch khỏi giá trị thật $3.0 \times 10^{-7}$ khoảng 20 phần trăm. Hãy dùng bổ đề Sterbenz cùng số đơn vị ulp đã in ra để xác nhận rằng bản thân phép trừ là chính xác, tính sai số tương đối của $a$ và $b$ đã lưu, rồi kiểm tra rằng cận ở ý đầu tiên bao phủ được mức sai số này.
   :exlabel:`ex_mdl-numerical-stability-conditioning-exact-subtraction`

<!--en:7565325a-->
1. [code] **Gộp các mômen tích lũy.** ● Huấn luyện song song dữ liệu tính các đại lượng thống kê trên từng phân mảnh rồi gộp chúng lại. Giả sử phân mảnh $A$ chứa $k_A$ giá trị có trung bình $m_A$ và tổng bình phương độ lệch quy tâm $M_A$, còn phân mảnh $B$ chứa $k_B$ giá trị với $m_B$ và $M_B$.
    1. Hãy suy ra công thức chính xác cho trung bình $m$ và tổng bình phương độ lệch quy tâm $M$ trên hợp của hai phân mảnh theo $k_A$, $m_A$, $M_A$, $k_B$, $m_B$ và $M_B$.
    1. Hãy chỉ ra rằng trường hợp $k_B = 1$ chính là công thức truy hồi của Welford :eqref:`eq_mdl-opt-welford`.
    1. Hãy chia $10^5$ mẫu của ô mã `#numerical-stability-conditioning-welford` thành $2^j$ phân mảnh có kích thước gần bằng nhau (`np.array_split`) với $j \in \{1, 4, 8\}$. Hãy tính thống kê trên từng phân mảnh bằng truy hồi của Welford, gộp từng cặp theo cây nhị phân và so sánh phương sai thu được với giá trị tham chiếu hai lượt duyệt. Sau đó gộp lại lần thứ hai bằng cách cộng các tổng $\sum_i x_i$ và $\sum_i x_i^2$ của từng phân mảnh rồi áp dụng công thức một lượt duyệt. Hãy giải thích sự khác biệt.
   :exlabel:`ex_mdl-numerical-stability-conditioning-pairwise-merge`

<!--en:a1bf28f2-->
1. [code] **Tốc độ tăng sai số khi tính tổng.** ● Đặt $S_n = \sum_{i=1}^n x_i$ và gọi $\hat S_n$ là giá trị tính được trên máy. Phép cộng tuần tự theo thứ tự có cận trường hợp xấu nhất là $|\hat S_n - S_n| \le (n - 1)\,u \sum_i |x_i| + O(u^2)$.
    1. Với $n = 2^k$, phép cộng đệ quy từng cặp chia dãy số hạng thành hai nửa, tính tổng đệ quy trên từng nửa rồi cộng hai kết quả lại. Hãy chứng minh rằng thuật toán này thỏa mãn $|\hat S_n - S_n| \le u \log_2(n) \sum_i |x_i| + O(u^2)$.
    1. Với $n \in \{2^4, 2^8, 2^{12}, 2^{16}, 2^{20}\}$ số ngẫu nhiên phân phối đều trên $[0, 1)$ lưu ở dạng fp32, hãy đo sai số tương đối của phép cộng tuần tự (`np.cumsum(x)[-1]`), của `np.sum` (phép cộng từng cặp theo khối) và của phép cộng có bù của Kahan :cite:`Kahan.1965` so với giá trị tham chiếu kiểu float64. Phương pháp của Kahan duy trì một lượng hiệu chỉnh $c$: sau mỗi phép cộng $t = s + y$, thuật toán đặt $c = (t - s) - y$ rồi trừ $c$ khỏi số hạng kế tiếp. Hãy vẽ đồ thị ba đường sai số theo $n$ cùng với hai đường cận lý thuyết.
    1. Sai số đo được của phép cộng tuần tự tăng theo $n$ như thế nào so với cận trường hợp xấu nhất, và vì sao? Vì sao tổng của $10^7$ bản sao của $0.1$ trong bài học lại nằm sát cận trường hợp xấu nhất hơn nhiều như vậy?
    1. Yếu tố nào giới hạn độ chính xác của hai phương pháp tính tổng chính xác khi $n$ lớn?
   :exlabel:`ex_mdl-numerical-stability-conditioning-summation-error-growth`

    *Phỏng theo Steven G. Johnson, [MIT 18.335 Introduction to Numerical Methods, Problem Set 1](https://ocw.mit.edu/courses/18-335j-introduction-to-numerical-methods-spring-2019/6e6730885b20bd046cbde805d15a4835_MIT18_335JS19_pset1.pdf), Bài 4.*

<!--en:67278b54-->
1. [code] **Tinh chỉnh lặp độ chính xác hỗn hợp.** ●● Huấn luyện độ chính xác hỗn hợp thực hiện phần lớn phép tính số học ở độ chính xác thấp và giữ các đại lượng tích lũy những lượng hiệu chỉnh nhỏ ở độ chính xác cao. Phương pháp tinh chỉnh lặp :cite:`Moler.1967,Carson.Higham.2018` áp dụng cùng cách phân chia đó cho hệ $\mathbf{A}\mathbf{x} = \mathbf{b}$: bước phân tích nhân tử tốn $O(n^3)$ phép tính chạy ở độ chính xác thấp, và chỉ phần tính toán phần dư tốn $O(n^2)$ chạy ở độ chính xác cao. Xuất phát từ nghiệm fp32 ban đầu $\mathbf{x}_0$, thuật toán lặp lại
   $$
   \mathbf{r}_k = \mathbf{b} - \mathbf{A}\mathbf{x}_k, \qquad
   (\mathbf{A} + \Delta\mathbf{A}_k)\,\mathbf{d}_k = \mathbf{r}_k, \qquad
   \mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{d}_k,
   $$
   trong đó phần dư và bước cập nhật được tính trong fp64, còn vector hiệu chỉnh $\mathbf{d}_k$ thu được từ một phép giải fp32.
    1. Hãy mô hình hóa phép giải fp32 là ổn định ngược, $\|\Delta\mathbf{A}_k\| \le c\,u_{32}\,\|\mathbf{A}\|$ với $u_{32} = 2^{-24}$ và hằng số vừa phải $c$, đồng thời bỏ qua sai số làm tròn của fp64. Hãy chứng minh rằng sai số $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}$ thỏa mãn $\mathbf{e}_{k+1} = (\mathbf{A} + \Delta\mathbf{A}_k)^{-1}
       \Delta\mathbf{A}_k\,\mathbf{e}_k$. Hãy suy ra hệ số co theo $c\,\kappa(\mathbf{A})\,u_{32}$ và nêu điều kiện để hệ số co này nhỏ hơn $1$.
    1. Hãy lập trình vòng lặp trên cho các ma trận Hilbert trong ô mã `#numerical-stability-conditioning-hilbert` với $n = 3, \ldots, 10$, dùng `np.linalg.solve` trên các bản sao fp32 của $\mathbf{H}$ và $\mathbf{r}_k$ để tìm vector hiệu chỉnh. Hãy ghi lại sai số xuôi qua mười bước lặp và so sánh giá trị cuối cùng với sai số của phép giải trực tiếp trong fp64. Với những giá trị $n$ nào tinh chỉnh lặp đạt tới độ chính xác của phép giải fp64? Với những $n$ nào thuật toán vẫn hội tụ nhưng quá chậm để chạm tới độ chính xác đó trong mười bước lặp? Với những $n$ nào sai số lại tăng lên?
    1. Hãy ước lượng hệ số co thực nghiệm sau mỗi bước lặp ứng với từng $n$, rồi so sánh nó với $\kappa(\mathbf{H})\,u_{32}$ và với bán kính phổ của $\mathbf{I} - \hat{\mathbf{H}}^{-1}\mathbf{H}$, trong đó $\hat{\mathbf{H}}$ là bản sao fp32 của $\mathbf{H}$ và phép nghịch đảo được thực hiện trong fp64. Thành phần nhiễu nào chi phối $\Delta\mathbf{A}_k$ trong thí nghiệm này, và cận ở ý đầu tiên bi quan đến mức nào?

<!--en:351e4bc4-->
[Thảo luận](https://d2l.discourse.group/t/36832)

<!--en:c2095750-->
Tính ổn định số và tính điều kiện<br>**dấu phẩy động IEEE · softmax dịch theo cực đại · triệt tiêu thảm khốc · phương sai Welford · điều kiện ma trận và ridge**

<!--en:0b96827f-->
::: {.slide title="Hai bộ mặt của lỗi số học: NaN so với trôi nghiệm âm thầm"}

<!--en:e02fdbdc-->
[Động lực]{.kicker}

<!--en:18fe607c-->
- **Thuật toán bất ổn định trên bài toán dễ:** Công thức softmax ngây thơ trên $\mathbf{z} = (1000, 1001, 1002)$ gây tràn trên $e^{1000} = \infty \implies \text{NaN}$, khắc phục được hoàn toàn nhờ phép dịch cực đại $\mathbf{z} - \max(\mathbf{z})$.

<!--en:128cf7f9-->
- **Bộ giải ổn định trên bài toán có điều kiện xấu:** Trên hệ Hilbert cỡ $12 \times 12$ ($\kappa \approx 1.7 \times 10^{16}$), hàm `np.linalg.solve` có sai số ngược $\omega \approx 10^{-16}$ nhưng vẫn trả về nghiệm lệch tới $30\%$ – đòi hỏi phải điều chuẩn chính bài toán.

<!--en:d9df6427-->
::: {.slide title="Lưới dấu phẩy động nhị phân và khoảng cách tương đối"}

<!--en:591b2f21-->
[Số học dấu phẩy động]{.kicker}

<!--en:8d1abec1-->
Một số dấu phẩy động chuẩn hóa là ký hiệu khoa học cơ số 2 gồm $p$ bit định trị sau dấu chấm nhị phân và một số mũ nguyên $e$:

<!--en:9a59973f-->
- **Khoảng cách tương đối không đổi:** Mỗi quãng tám $[2^e, 2^{e+1})$ chứa $2^p$ điểm lưới cách đều nhau một khoảng $2^{e-p}$.

<!--en:3b6616cf-->
- **Epsilon máy và đơn vị làm tròn:** Bước nhảy ngay phía trên $1$ là $\varepsilon_{\mathrm{mach}} = 2^{-p}$. Làm tròn số thực $x$ bất kỳ về điểm lưới gần nhất chỉ dịch chuyển nó tối đa nửa bước lưới, nên $\mathrm{fl}(x) = x(1 + \delta)$ với sai số tương đối bị chặn bởi đơn vị làm tròn $u$:
  $$|\delta| \le u = \tfrac12\varepsilon_{\mathrm{mach}} = 2^{-p-1}$$

<!--en:366c8863-->
::: {.slide title="Định dạng trong học sâu: dải động so với độ chính xác"}

<!--en:591b2f21-2-->
[Số học dấu phẩy động]{.kicker}

<!--en:9b14c73c-->
Học sâu hiện đại đánh đổi độ chính xác định trị ($p$) lấy dải động số mũ qua năm định dạng hẹp hơn `fp64` ($p = 52$, $u \approx 1.1 \times 10^{-16}$):

<!--en:6ff83557-->
- **`fp16` so với `bfloat16`:** Định dạng `fp16` giữ $p = 10$ bit định trị ($\sim 3$ chữ số thập phân) nhưng chỉ có $5$ bit số mũ nên tràn trên tại $65{,}504$. Định dạng `bfloat16` giữ trọn $8$ bit số mũ của `fp32` (vươn tới $3.4 \times 10^{38}$) trong khi cắt ngắn phần định trị còn $p = 7$ bit ($\varepsilon_{\mathrm{mach}} = 2^{-7} \approx 7.8 \times 10^{-3}$, $u = 2^{-8} \approx 3.9 \times 10^{-3}$).

<!--en:2033f2d9-->
::: {.slide title="Làm tròn tới số gần nhất ưu tiên chẵn và ngưỡng trần tràn trên"}

<!--en:591b2f21-3-->
[Số học dấu phẩy động]{.kicker}

<!--en:d335d38b-->
Vì `bfloat16` đơn giản là 16 bit cao của một từ `fp32`, phép chuyển đổi `fp32` sang `bfloat16` làm tròn bỏ đi 16 bit thấp, phân xử các trường hợp nằm đúng trung điểm (`0x8000`) về phía số lân cận có bit thấp nhất được giữ lại là số chẵn ($0$):

<!--en:35443918-->
::: {.slide title="Khi các cập nhật gradient nhỏ biến mất hoàn toàn"}

<!--en:591b2f21-4-->
[Số học dấu phẩy động]{.kicker}

<!--en:695c6b71-->
Trong khi phép nhân và phép chia tuân theo mô hình tương đối $\mathrm{fl}(x \odot y) = (x \odot y)(1 + \delta)$, phép cộng một cập nhật nhỏ $\Delta = -\eta g$ vào trọng số $w \in (2^e, 2^{e+1})$ vấp phải ngưỡng cắt tuyệt đối sắc lẹm bất cứ khi nào $|\eta g|$ nhỏ hơn một nửa bước lưới $2^{e-p}$ quanh $w$:

<!--en:c6d24978-->
Trong `bfloat16` ($p = 7$), trọng số tại $w = 1$ bỏ qua mọi mức giảm nhỏ hơn $2^{-9} \approx 0.00195$, đóng băng hoàn toàn trước $\eta g = 10^{-3}$. Do đó huấn luyện độ chính xác hỗn hợp tích lũy các cập nhật vào **bản sao trọng số gốc `fp32`** (hoặc dùng **làm tròn ngẫu nhiên** không chệch).

<!--en:b90f940c-->
::: {.slide title="Tính bất biến dịch và hàm softmax dịch theo cực đại"}

<!--en:72b516e2-->
[Softmax ổn định]{.kicker}

<!--en:76d9a7e6-->
Tính trực tiếp $\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}}$ sẽ tràn trên bất cứ khi nào có một logit vượt quá $\log(\text{max float})$ ($11.09$ trong `fp16`, $88.72$ trong `fp32`, $709.78$ trong `fp64`). Nhân cả tử và mẫu với $e^{-c}$ giữ nguyên giá trị softmax với mọi $c \in \mathbb{R}$:

<!--en:1604dad1-->
- **Vì sao $c = \max_j z_j$ tối ưu:** Mọi số mũ sau khi dịch đều thỏa mãn $z_j - c \le 0$ (không thể tràn trên), đồng thời số hạng lớn nhất bằng $e^0 = 1$ giữ tổng ở mẫu số nằm trong $[1, n]$ (không thể tràn dưới mẫu số về $0$).

<!--en:3eac45ac-->
::: {.slide title="Hàm log-sum-exp như cận kẹp cực đại mềm"}

<!--en:72b516e2-2-->
[Softmax ổn định]{.kicker}

<!--en:61daf60d-->
Đặt $c = \max_j z_j$ trong $\mathrm{lse}(\mathbf{z}) = c + \log\sum_{j=1}^n e^{z_j - c}$ chứng minh rằng $\mathrm{lse}(\mathbf{z})$ là một hình bao trên trơn của hàm cực đại cứng:

<!--en:8266eafe-->
- **Chứng minh:** Vì mỗi $e^{z_j - c} \in (0, 1]$ và số hạng đạt cực đại bằng $1$, tổng nằm trong $[1, n]$ nên logarit của nó nằm trong $[0, \log n]$.

<!--en:6b5b663a-->
- **Gradient và entropy chéo:** Ta có $\nabla\mathrm{lse}(\mathbf{z}) = \mathrm{softmax}(\mathbf{z})$, và với $n = 2$ cùng $\mathbf{z} = (0, t)$, hàm $\mathrm{lse}(0, t) = \log(1 + e^t)$ chính là hàm kích hoạt **softplus** (cách $\mathrm{ReLU}(t) = \max(0, t)$ không quá $\log 2 \approx 0.693$).

<!--en:c942f1e2-->
::: {.slide title="Đặt ngoặc trong log-softmax để tránh mất độ chính xác"}

<!--en:72b516e2-3-->
[Softmax ổn định]{.kicker}

<!--en:53a24fa2-->
Để tính log xác suất $\log\mathrm{softmax}(\mathbf{z})_i$ mà không làm tràn dưới các xác suất nhỏ, hãy so sánh hai công thức đồng nhất về mặt đại số với $c = \max_j z_j$ và $s = \log\sum_{j=1}^n e^{z_j - c} \in [0, \log n]$:

<!--en:76a28ee6-->
- **Hiệu $z_i - \mathrm{lse}(\mathbf{z})$ mất độ chính xác ở đâu?** Quanh $c = 1002$, các nút lưới `fp32` cách nhau $2^{-14} \approx 6.1 \times 10^{-5}$. Tính tổng $c + s = 1002.4076$ trước đã làm tròn $s$ theo lưới thô quanh $1002$, đánh mất $1.32 \times 10^{-5}$ trước khi đem trừ khỏi $z_i$.

<!--en:a5a110bf-->
::: {.slide title="Entropy chéo từ logit so với tràn dưới xác suất" only="pytorch"}

<!--en:72b516e2-4-->
[Softmax ổn định]{.kicker}

<!--en:9e4dbcaf-->
Mất mát entropy chéo cho lớp đúng $y$ là $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Trên $\mathbf{z} = (0, t)$ với nhãn đúng $y = 0$, mất mát chính xác là $\log(1 + e^t) \approx t$. Nếu tính xác suất `softmax` trước, $p_0 \approx e^{-t}$ tràn dưới sang vùng dưới chuẩn trên mốc $t = 87.3$ và sụp về $0$ tại $t = 104$:

<!--en:a3b4d8de-->
Tại $t = 103$, PyTorch làm tròn $e^{-103} \approx 1.32 \times 2^{-149}$ về số dưới chuẩn `fp32` nhỏ nhất là $2^{-149}$ (chỉ giữ được 1 bit), trả về $149\log 2 = 103.2789$. Tại $t = 104$, ta có $p_0 = 0$ và $-\log p_0 = \infty$, trong khi `F.cross_entropy` tính trên logit hoàn toàn chính xác.

<!--en:559bdcd6-->
::: {.slide title="Entropy chéo từ logit so với tràn dưới xác suất" only="mxnet"}

<!--en:72b516e2-5-->
[Softmax ổn định]{.kicker}

<!--en:26d1b3ac-->
Mất mát entropy chéo cho lớp đúng $y$ là $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Trên $\mathbf{z} = (0, t)$ với nhãn đúng $y = 0$, mất mát chính xác là $\log(1 + e^t) \approx t$. Nếu tính xác suất `softmax` trước, $p_0 \approx e^{-t}$ tràn dưới khỏi giới hạn chuẩn hóa `fp32` khi $t > 87.3$:

<!--en:771d0a75-->
Vì MXNet xóa thẳng các giá trị hàm mũ dưới chuẩn về $0$, xác suất trung gian $p_0$ triệt tiêu và $-\log p_0$ vọt lên `inf` ngay từ $t = 103$, trong khi `-npx.log_softmax(logits)` vẫn hoàn toàn chính xác.

<!--en:dae12fc6-->
::: {.slide title="Entropy chéo từ logit so với tràn dưới xác suất" only="tensorflow"}

<!--en:72b516e2-6-->
[Softmax ổn định]{.kicker}

<!--en:0c523279-->
Mất mát entropy chéo cho lớp đúng $y$ là $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Trên $\mathbf{z} = (0, t)$ với nhãn đúng $y = 0$, mất mát chính xác là $\log(1 + e^t) \approx t$. Hãy so sánh entropy chéo tính trực tiếp từ logit với entropy chéo tính qua xác suất:

<!--en:3a58adf3-->
TensorFlow xóa các xác suất dưới chuẩn về $0$ (sinh `inf` tại $t = 103$). Tệ hơn, Keras với `from_logits=False` gọt xác suất ở ngưỡng $10^{-7}$, đóng băng mất mát tại $-\log 10^{-7} = 16.1181$ với **gradient bằng không** cho mọi $t > 16$.

<!--en:31cbe8e9-->
::: {.slide title="Entropy chéo từ logit so với tràn dưới xác suất" only="jax"}

<!--en:72b516e2-7-->
[Softmax ổn định]{.kicker}

<!--en:04b69c67-->
Mất mát entropy chéo cho lớp đúng $y$ là $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Trên $\mathbf{z} = (0, t)$ với nhãn đúng $y = 0$, mất mát chính xác là $\log(1 + e^t) \approx t$. Nếu tính xác suất `softmax` trước, $p_0 \approx e^{-t}$ tràn dưới khỏi miền chuẩn hóa `fp32` khi $t > 87.3$:

<!--en:02fedcd4-->
Vì XLA xóa các giá trị dấu phẩy động dưới chuẩn về không, `jax.nn.softmax` trả về $p_0 = 0$ và $-\log p_0 = \infty$ ngay tại $t = 103$, trong khi `optax.softmax_cross_entropy_with_integer_labels` trên logit thô vẫn chính xác.

<!--en:6a8cbd16-->
::: {.slide title="Số điều kiện tương đối của một hàm toán học"}

<!--en:551086e2-->
[Triệt tiêu thảm khốc]{.kicker}

<!--en:75debe66-->
Để phân biệt thuật toán tồi với bài toán toán học nhạy cảm tự thân, **số điều kiện tương đối** $\kappa_f(x)$ đo hệ số khuếch đại từ nhiễu đầu vào tương đối nhỏ $\delta$ sang sai lệch đầu ra tương đối $\frac{f(x(1+\delta)) - f(x)}{f(x)} \approx \frac{x f'(x)}{f(x)}\delta$:

<!--en:034a9f70-->
| Bài toán toán học $f$ | Số điều kiện tương đối $\kappa_f$ | Vùng nhạy cảm |

<!--en:e87ef20d-->
| **Phép trừ** $a - b$ | $(|a| + |b|) / |a - b|$ | Điều kiện xấu khi $a \approx b$ (**triệt tiêu thảm khốc**) |

<!--en:df57ba83-->
| **Logarit dịch** $\log(1 + x)$ | $\left|\frac{x}{(1+x)\log(1+x)}\right|$ | Điều kiện tốt quanh $x = 0$ ($\kappa_f \to 1$ khi $x \to 0$) |

<!--en:03deb5c8-->
| **Hàm mũ** $e^x$ | $|x|$ | Điều kiện xấu khi $|x|$ lớn (sai số tuyệt đối ở $x$ $\to$ sai số tương đối) |

<!--en:a593e7e3-->
| **Phương sai mẫu** (trung bình $m$, độ lệch chuẩn $s$) | $\le 2(1 + |m|/s)$ | Mất $\approx \log_{10}(|m|/s)$ chữ số khi $s \ll |m|$ |

<!--en:c95c1374-->
::: {.slide title="Phân biệt thuật toán bất ổn định với bài toán khó"}

<!--en:551086e2-2-->
[Triệt tiêu thảm khốc]{.kicker}

<!--en:0dca5efc-->
- **Bài toán có điều kiện tốt:** Hàm $f(x) = \log(1 + x)$ quanh $x = 0$ có $\kappa_f(x) = \left|\frac{x}{(1+x)\log(1+x)}\right| \to 1$.

<!--en:858d0631-->
- **Đường vòng trung gian bất ổn định:** Tính `log(1.0 + x)` tại $x = 10^{-8}$ trong `fp32` làm tròn $y = \mathrm{fl}(1 + 10^{-8}) = 1.0$, và hàm $\log(y)$ quanh $y = 1$ có $\kappa_{\log}(y) = 1/|\log y| = 10^8$, phóng đại sai số làm tròn $10^{-8}$ thành sai số $100\%$.

<!--en:6505bb90-->
- **Chuỗi trực tiếp (`log1p`):** Tính trực tiếp $x - x^2/2 + \cdots$ đạt trọn độ chính xác máy.

<!--en:0baf3579-->
::: {.slide title="Bổ đề Sterbenz và triệt tiêu trong dữ liệu đầu vào đã lưu"}

<!--en:551086e2-3-->
[Triệt tiêu thảm khốc]{.kicker}

<!--en:b0609ddc-->
Lấy hiệu hai số `fp32` xấp xỉ bằng nhau là $a = 1.0002344$ và $b = 1.0002341$ (hiệu thực $3.0 \times 10^{-7}$) trả về $2.384 \times 10^{-7}$ – sai số tới $20\%$:

<!--en:bec4deb2-->
- **Bổ đề Sterbenz (1974):** Bất cứ khi nào hai số dấu phẩy động thỏa mãn $b/2 \le a \le 2b$, hiệu $a - b$ đều *biểu diễn được chính xác* với sai số làm tròn bằng không.

<!--en:a7388e42-->
- **Vì sao kết quả vẫn lệch $20\%$:** Bản thân phép trừ không gây ra sai số nào; nó chỉ triệt tiêu các bit đầu giống nhau và phơi bày những sai số làm tròn đã phát sinh từ trước khi $a$ và $b$ được lưu lần đầu lên lưới có bước $2^{-23} \approx 1.19 \times 10^{-7}$.

<!--en:90492529-->
::: {.slide title="Sai số cắt cụt so với triệt tiêu trong sai phân hữu hạn" layout="tall-output"}

<!--en:551086e2-4-->
[Triệt tiêu thảm khốc]{.kicker}

<!--en:059b19c9-->
Trong kiểm tra gradient số qua thương sai phân tiến $\frac{f(x + h) - f(x)}{h}$, ta không thể khử bỏ phép trừ hai số xấp xỉ bằng nhau bằng biến đổi đại số:

<!--en:5c938723-->
- **Bước tối ưu $h^\star = 2\sqrt{\frac{u|f(x)|}{|f''(x)|}}$:** Cực tiểu hóa tổng hai thành phần cho sai số nhỏ nhất $\approx 2\sqrt{u|f(x)f''(x)|} \propto \sqrt{u}$, chỉ giữ lại **một nửa số chữ số** của định dạng ($\sim 8$ chữ số tại $h^\star \approx 10^{-8}$ trong `fp64`, so với $\sim 3.5$ chữ số tại $h^\star \approx 5 \times 10^{-4}$ trong `fp32`).

<!--en:d8b0ba63-->
::: {.slide title="Vì sao công thức phương sai một lượt ngây thơ làm bình phương số điều kiện"}

<!--en:551086e2-5-->
[Triệt tiêu thảm khốc]{.kicker}

<!--en:5d8a02c6-->
Các tầng chuẩn hóa và luồng dữ liệu liên tục tính phương sai mẫu $s^2 = \frac{1}{N}\sum_{i=1}^N (x_i - m)^2$. Khi độ phân tán $s$ rất nhỏ so với giá trị trung bình $|m|$, hãy đối chiếu độ nhạy tự thân của bài toán với công thức một lượt trong sách giáo khoa:

<!--en:7e1f2f73-->
- **Số điều kiện của bài toán phương sai:** Làm nhiễu từng đầu vào $x_i \mapsto x_i(1 + \delta_i)$ với $|\delta_i| \le u$ làm thay đổi phương sai một lượng $\frac{2}{N}\sum_i (x_i - m)x_i\delta_i$, cho số điều kiện tương đối $\kappa_{\mathrm{var}} \le 2(1 + |m|/s) \approx 2|m|/s$. Với $m = 10^9, s = 1$ trong `fp64` ($u \approx 1.1 \times 10^{-16}$), bài toán cho phép giữ $\approx 7$ chữ số chính xác ($\kappa_{\mathrm{var}} u \approx 2 \times 10^{-7}$).

<!--en:ec042b93-->
- **Triệt tiêu thảm khốc trong $\frac{1}{N}\sum x_i^2 - m^2$:** Cả hai số hạng đều có độ lớn $\approx m^2 = 10^{18}$ trong khi hiệu chỉ là $s^2 = 1$, nên số điều kiện của phép trừ lên tới $\frac{2m^2}{s^2} = 2 \times 10^{18} > 1/u$, **làm bình phương số điều kiện** và xóa sạch mọi chữ số có nghĩa.

<!--en:91d77491-->
::: {.slide title="Hệ thức truy hồi phương sai một lượt ổn định của Welford"}

<!--en:551086e2-6-->
[Triệt tiêu thảm khốc]{.kicker}

<!--en:125ddb9f-->
**Thuật toán Welford (1962)** cập nhật trung bình tích lũy $m_k$ và tổng bình phương đã quy tâm $M_k = \sum_{i=1}^k(x_i - m_k)^2$ chỉ trong một lượt duyệt luồng dữ liệu:

<!--en:a2c70e62-->
- **Không triệt tiêu thảm khốc:** Mọi số hạng cộng thêm $d_k(x_k - m_k)$ đều là độ lệch đã quy tâm ở thang $s^2 = O(1)$ thay vì $m^2 = 10^{18}$, đạt sai số tối ưu $O(u|m|/s)$.

<!--en:7488d29d-->
::: {.slide title="Phương sai ngây thơ so với Welford tại trung bình 10⁹"}

<!--en:551086e2-7-->
[Triệt tiêu thảm khốc]{.kicker}

<!--en:e8c2d166-->
Trên $N = 10^5$ mẫu `fp64` lấy từ $\mathcal{N}(10^9, 1)$, hãy so sánh công thức một lượt ngây thơ $\mathbb{E}[x^2] - (\mathbb{E}[x])^2$, truy hồi một lượt Welford và phương pháp hai lượt tham chiếu:

<!--en:89ba5b2a-->
- Vì $10^{18} \in [2^{59}, 2^{60})$, các số `fp64` liền kề cách nhau $2^{59-52} = 128$ – nên công thức ngây thơ chỉ có thể trả về bội nguyên của $128$ (thường bằng $0$ hoặc âm), trong khi Welford khớp với tham chiếu hai lượt tới $7+$ chữ số.

<!--en:0fc65029-->
::: {.slide title="Thứ tự lấy tổng: từ trái sang phải so với cây từng cặp"}

<!--en:c9e670ba-->
[Tính ổn định khi lấy tổng]{.kicker}

<!--en:78f4d6b4-->
Trong số học dấu phẩy động, phép cộng không có tính kết hợp: khi cộng $n$ số, cây tích lũy quyết định số lần làm tròn mà mỗi số hạng phải đi qua:

<!--en:14671154-->
- **Vì sao cộng từ trái sang phải bị trôi $+8.8\%$ trên $10^7$ bản sao của $0.1$:** Một khi tổng tích lũy `fp32` vượt qua mốc $2^{19} = 524{,}288$, bước lưới bằng $1/16 = 0.0625$, nên mỗi phép cộng $+0.1$ đều bị làm tròn lên thành hai bước lưới ($+0.125$). Cộng từng cặp giữ các tổng riêng ở cùng thang độ lớn, cắt giảm cận sai số đi một thừa số $O(n / \log_2 n)$.

<!--en:1edcf4ae-->
::: {.slide title="Tính điều kiện hình học của hệ phương trình tuyến tính"}

<!--en:3243a144-->
[Tính điều kiện của ma trận]{.kicker}

<!--en:c2e6d914-->
Xét việc giải hệ phương trình tuyến tính $\mathbf{A}\mathbf{x} = \mathbf{b}$ gồm hai phương trình $x_1 + x_2 = 2$ và $x_1 + 1.0001\,x_2 = 2.0001$, biểu diễn hai đường thẳng gần như song song cắt nhau tại $\mathbf{x} = (1, 1)$:

<!--en:46f1c087-->
- **Độ nhạy cực đoan:** Làm nhiễu $b_2$ thêm $+10^{-4}$ (biến thiên dữ liệu tương đối chỉ $3.5 \times 10^{-5}$) đã dịch giao điểm sang $\hat{\mathbf{x}} = (0, 2)$, tức **sai số xuôi $100\%$**.

<!--en:1e8ee805-->
- **Sai số xuôi so với sai số ngược:** Đối với hệ gốc, $\hat{\mathbf{x}} = (0, 2)$ mang **sai số xuôi** $100\%$, nhưng **sai số ngược** của nó (nhiễu dữ liệu tương đối nhỏ nhất mà với đó $\hat{\mathbf{x}}$ là nghiệm chính xác) chỉ bằng $3.5 \times 10^{-5}$.

<!--en:8c973a5d-->
::: {.slide title="Sai số ngược, phần dư và tính ổn định ngược"}

<!--en:3243a144-2-->
[Tính điều kiện của ma trận]{.kicker}

<!--en:0cf9bcf7-->
Một thuật toán giải $\mathbf{A}\mathbf{x} = \mathbf{b}$ được gọi là **ổn định ngược** nếu nghiệm tính được $\hat{\mathbf{x}}$ là nghiệm chính xác của một hệ lân cận $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ với sai số ngược tương đối $\omega = \|\Delta\mathbf{A}\|_2 / \|\mathbf{A}\|_2 = O(u)$:

<!--en:b0e85cb9-->
- **Công thức chính xác cho sai số ngược từ phần dư $\mathbf{r} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}}$:**
  - Mọi nhiễu thỏa mãn $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ đều phải ánh xạ $\Delta\mathbf{A}\hat{\mathbf{x}} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}} = \mathbf{r}$, nên $\|\mathbf{r}\|_2 \le \|\Delta\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2$.
  - Nhiễu hạng một $\Delta\mathbf{A}^\star = \frac{\mathbf{r}\hat{\mathbf{x}}^\top}{\|\hat{\mathbf{x}}\|_2^2}$ đạt dấu bằng với chuẩn phổ $\|\Delta\mathbf{A}^\star\|_2 = \frac{\|\mathbf{r}\|_2}{\|\hat{\mathbf{x}}\|_2}$, cho ta sai số ngược tương đối chính xác:
    $$\omega = \min_{(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}} \frac{\|\Delta\mathbf{A}\|_2}{\|\mathbf{A}\|_2} = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2}$$

<!--en:95e29308-->
- **Chứng chỉ chất lượng bộ giải:** Phần dư tương đối nhỏ $\omega \approx u$ chứng minh bộ giải đã hoàn thành nhiệm vụ tới độ chính xác máy, bất kể sai số xuôi thực tế lớn đến đâu.

<!--en:5f2e81ea-->
::: {.slide title="Cận sai số xuôi và quy tắc số chữ số bị mất"}

<!--en:3243a144-3-->
[Tính điều kiện của ma trận]{.kicker}

<!--en:05b09151-->
Với sai số ngược tương đối $\omega = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\|\hat{\mathbf{x}}\|_2}$ và $\kappa(\mathbf{A}) = \sigma_1/\sigma_d$:

<!--en:91de36b3-->
- **Quy tắc nhẩm số chữ số bị mất:** Với mọi bộ giải ổn định ngược ($\omega \approx u$), nghiệm $\hat{\mathbf{x}}$ giữ lại xấp xỉ $\log_{10}(1/u) - \log_{10}\kappa(\mathbf{A})$ chữ số thập phân chính xác.

<!--en:2f446046-->
::: {.slide title="Minh oan cho bộ giải trên ma trận Hilbert"}

<!--en:3243a144-4-->
[Tính điều kiện của ma trận]{.kicker}

<!--en:0c43be50-->
Ma trận Hilbert $H_{ij} = \frac{1}{i + j - 1}$ có $\kappa(\mathbf{H})$ tăng theo $O\big((1 + \sqrt{2})^{4n}/\sqrt{n}\big)$. Giải $\mathbf{H}\mathbf{x} = \mathbf{b}$ ($\mathbf{b} = \mathbf{H}\mathbf{1}$, nghiệm đúng $\mathbf{1}$) trong `fp64` so với số học hữu tỷ chính xác (`Fraction`) cho thấy các chữ số thực sự bị mất ở đâu:

<!--en:2f88cc97-->
- Tại $n = 12$ ($\kappa \approx 1.7 \times 10^{16}$), `np.linalg.solve` có sai số ngược $\omega \approx 10^{-16}$, và phép giải hữu tỷ *chính xác* trên hệ `fp64` đã lưu vẫn lệch khỏi $\mathbf{1}$ tới $14\%$, cùng bậc với sai số xuôi $30\%$: các chữ số đã mất ngay khi $\mathbf{b} = \mathbf{H}\mathbf{1}$ bị làm tròn sang `fp64`.

<!--en:a3b5fe35-->
::: {.slide title="Vì sao phương trình chuẩn bình phương κ(A)"}

<!--en:db5e899a-->
[Tính điều kiện của bình phương tối thiểu]{.kicker}

<!--en:8f0b087a-->
Để giải bài toán bình phương tối thiểu tuyến tính $\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$ ($\mathbf{A} \in \mathbb{R}^{n \times d}$ đủ hạng cột), việc lập phương trình chuẩn $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ làm bình phương các giá trị suy biến $\sigma_i(\mathbf{A}^\top\mathbf{A}) = \sigma_i(\mathbf{A})^2$ và **bình phương luôn số điều kiện**:

<!--en:294e5b76-->
- Tại $\kappa(\mathbf{A}) = 10^6$ trong `fp64`, giải $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ gặp $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$ và chỉ giữ được $\sim 5$ chữ số, trong khi SVD/QR (`np.linalg.lstsq`) làm việc trực tiếp trên $\mathbf{A}$ nên giữ được $\sim 11$–$12$ chữ số.

<!--en:11551a76-->
::: {.slide title="Điều chuẩn ridge nâng sàn phổ"}

<!--en:55a5d972-->
[Điều chuẩn và tính điều kiện]{.kicker}

<!--en:a4d05eeb-->
Khi bản thân $\kappa(\mathbf{A})$ rất lớn, không thuật toán giải nào ngăn được sự khuếch đại nhiễu dữ liệu; bài toán buộc phải được điều chuẩn. Cộng thêm $\tfrac{\lambda}{2}\|\mathbf{w}\|_2^2$ dịch mọi trị riêng của $\mathbf{A}^\top\mathbf{A}$ tăng lên một lượng $\lambda > 0$:

<!--en:254ef1e2-->
- **Thừa số lọc SVD:** Với $\mathbf{w}_0 = \mathbf{A}^+\mathbf{b}$,
  $$\mathbf{w}_\lambda = \sum_{i=1}^d \frac{\sigma_i^2}{\sigma_i^2 + \lambda}\,(\mathbf{v}_i^\top\mathbf{w}_0)\,\mathbf{v}_i$$
  Điều chuẩn ridge làm suy giảm các hướng nhiễu ($\sigma_i^2 \ll \lambda$) trong khi bảo toàn các hướng mạnh ($\sigma_i^2 \gg \lambda$).

<!--en:8880a73f-->
::: {.slide title="Điều chuẩn ridge đồng thời tăng tốc hạ gradient"}

<!--en:55a5d972-2-->
[Điều chuẩn và tính điều kiện]{.kicker}

<!--en:52db86eb-->
Số điều kiện $\kappa(\lambda) = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ chi phối *cả* độ nhạy số của phép giải hệ tuyến tính lẫn số bước lặp $k \le \big\lceil\frac{\kappa(\lambda)}{2}\log\frac{1}{\mathrm{tol}}\big\rceil$ của hạ gradient tại $\eta^\star = \frac{2}{L + \mu}$:

<!--en:74d63f4c-->
- Trên bài toán chuẩn của chương $\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$ với điểm cực tiểu không điều chuẩn $\mathbf{w}_0 = (1, 1)$, đặt $\lambda = 100$ hạ $\kappa$ từ $1000$ xuống $10.9$ và cắt giảm số bước GD từ $6{,}908$ xuống $76$ – đổi lại chịu độ chệch làm co tọa độ phẳng theo thừa số lọc $\frac{1}{1 + 100} \approx 0.0099$.

<!--en:3b09d6e8-->
::: {.slide title="Quy luật tỷ lệ log–log của số điều kiện và số bước GD"}

<!--en:55a5d972-3-->
[Điều chuẩn và tính điều kiện]{.kicker}

<!--en:3f15247e-->
Quét $\lambda$ từ $10^{-2}$ đến $10^3$ trên $\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$ cho thấy số bước lặp GD để đạt sai số tương đối $10^{-6}$ bám sát $\kappa(\lambda) = \frac{1000 + \lambda}{1 + \lambda}$ trên ba bậc độ lớn:

<!--en:2144e451-->
- Hai đường cong giữ song song trên hệ trục log–log, cách nhau hằng số $\tfrac12\ln(10^6) \approx 6.9$ bước trên mỗi đơn vị $\kappa$.

<!--en:c7bfaa81-->
::: {.slide title="Kiểm tra khái niệm: độ chính xác, triệt tiêu và κ"}

<!--en:26a317d8-->
[Kiểm tra khái niệm]{.kicker}

<!--en:0a026afb-->
Kiểm tra mức độ nắm vững về số học dấu phẩy động, hiện tượng triệt tiêu và tính điều kiện:

<!--en:a6d48ecb-->
1. Một tham số có giá trị $w = 1.0$, và hạ gradient áp dụng lượng cập nhật $\eta g = 10^{-3}$. Tham số lưu trong bộ nhớ có thay đổi trong `bfloat16` ($p = 7$) không? Còn trong `fp16` ($p = 10$) thì sao?

<!--en:7ecff7c9-->
2. Trong `fp64` ($u \approx 1.1 \times 10^{-16}$), vì sao công thức phương sai một lượt duyệt $\frac{1}{N}\sum x_i^2 - m^2$ thất bại hoàn toàn trên dữ liệu có trung bình $m = 10^9$ và độ lệch chuẩn $s = 1$, trong khi thuật toán một lượt của Welford vẫn giữ được $\sim 7$ chữ số?

<!--en:4fc68537-->
3. Nếu ma trận thiết kế $\mathbf{A}$ có số điều kiện $\kappa(\mathbf{A}) = 10^6$ và phần dư bằng không, phương trình chuẩn $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ giữ được khoảng bao nhiêu chữ số thập phân chính xác so với QR/SVD trong `fp64` ($\sim 16$ chữ số)?

<!--en:334b7de8-->
**Đáp án:** **(1) `bfloat16`: Không.** Giảm từ $w = 1$ đòi hỏi $|\eta g| > 2^{-p-2} = 2^{-9} \approx 0.00195 > 10^{-3}$, nên $\mathrm{fl}(1 - 10^{-3}) = 1$. **`fp16`: Có.** Ngưỡng ngay dưới $1$ của nó là $2^{-12} \approx 2.44 \times 10^{-4} < 10^{-3}$, nên tham số bước xuống $0.99902$. **(2)** Bài toán phương sai có $\kappa_{\mathrm{var}} \approx 2|m|/s = 2 \times 10^9$, làm mất $9$ trong số $16$ chữ số của `fp64` (thuật toán Welford giữ được $\sim 7$ chữ số). Công thức ngây thơ lấy hiệu hai số cỡ $m^2 = 10^{18}$, bình phương số điều kiện lên $2m^2/s^2 = 2 \times 10^{18} > 1/u$ (khoảng cách lưới bằng $128$). **(3) Phương trình chuẩn** bình phương $\kappa$ thành $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$, chỉ giữ khoảng $16 - 12 = \mathbf{4\text{ digits}}$. **QR/SVD** làm việc trực tiếp trên $\mathbf{A}$ ($\kappa = 10^6$), giữ được khoảng $16 - 6 = \mathbf{10\text{ digits}}$.

<!--en:8090bf9d-->
::: {.slide title="Tóm tắt: tính ổn định số và tính điều kiện"}

<!--en:c5a222f8-->
[Các ý chính]{.kicker}

<!--en:556b738b-->
| Hiện tượng / tác vụ | Cách tính ngây thơ / bất ổn định | Chế độ hỏng hóc số học | Thuật toán ổn định / cách khắc phục |

<!--en:8a100c9b-->
| **Cập nhật độ chính xác thấp** | Cập nhật trọng số trực tiếp trong `bf16`/`fp16` | $\mathrm{fl}(w - \eta g) = w$ khi $|\eta g| < u\,2^e$ | Trọng số chính trong `fp32` + co giãn mất mát / làm tròn ngẫu nhiên |

<!--en:099e2547-->
| **Softmax và log-sum-exp** | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ và $\log\sum_j e^{z_j}$ | $e^{z_i} \to \infty$ (`NaN`) khi $z_i > 88.7$ (`fp32`) | Dịch theo cực đại $c = \max_j z_j$: $\mathrm{lse}(\mathbf{z}) = c + \log\sum_j e^{z_j - c}$ |

<!--en:b76a3998-->
| **Mất mát entropy chéo** | $-\log(\mathrm{softmax}(\mathbf{z})_y)$ | $p_y \to 0 \implies -\log p_y = \infty$ | Mất mát gộp trực tiếp từ logit $(c - z_y) + \log\sum_j e^{z_j - c}$ |

<!--en:ef615e2b-->
| **Lân cận điểm không và phương sai** | $\log(1 + x)$ và $\frac{1}{N}\sum x_i^2 - m^2$ | Triệt tiêu thảm khốc ($\kappa \to \kappa^2$) | `log1p(x)` và truy hồi quy tâm của Welford $M_k = M_{k-1} + d_k(x_k - m_k)$ |

<!--en:9b6958c0-->
| **Tổng mảng lớn** | Vòng lặp trái sang phải $\sum_{i=1}^n x_i$ | Sai số tăng tuyến tính: $(n-1)u\sum |x_i|$ | Cộng theo cây từng cặp ($u\log_2 n\sum|x_i|$) hoặc bù Kahan |

<!--en:8e5ede0c-->
| **Bình phương tối thiểu và ridge** | Phương trình chuẩn $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ | Bình phương số điều kiện $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ | QR/SVD (`lstsq`) + giảm chấn ridge $\kappa = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ |
