<!--en:8fb4d2dc-->
# Công cụ cho học sâu

<!--en:8b1ec08f-->
Một notebook chạy trơn tru trên máy tính xách tay có thể thất bại ngay khi kích thước mô hình, kích thước batch hoặc độ dài ngữ cảnh tăng lên. Quyết định tiếp theo không hẳn là lập tức mua bộ tăng tốc có thông lượng quảng cáo cao nhất. Trước hết, hãy xác định xem tải công việc có nằm vừa trong bộ nhớ hay không, yếu tố đang kìm hãm nó là tính toán hay di chuyển dữ liệu, và tổng chi phí cho một thí nghiệm hoàn chỉnh là bao nhiêu. Sau đó, huấn luyện và phục vụ suy luận lại áp đặt những ràng buộc khác nhau: huấn luyện phân tán phát sinh chi phí truyền thông giữa các bộ tăng tốc, trong khi phục vụ suy luận còn phải đáp ứng mục tiêu độ trễ và thông lượng song song với việc lưu giữ bền vững trạng thái mô hình cùng bộ nhớ đệm.

<!--en:4bf478ec-->
Phần này triển khai các quyết định kỹ thuật đó xuyên suốt hành trình từ một notebook đơn lẻ đến một hệ thống triển khai hoàn chỉnh. Hãy dùng bảng dưới đây để tìm mục phù hợp với vấn đề bạn đang gặp phải.

<!--en:4b99a004-->
| Tác vụ | Mục tham khảo | Câu hỏi trọng tâm |

<!--en:73f42508-->
| Chạy và kiểm tra cuốn sách trên máy cục bộ | :numref:`sec_interactive_development` | Nên tổ chức mã nguồn, trạng thái và kết quả đầu ra như thế nào để thử nghiệm có thể tái lập? |

<!--en:2303e278-->
| Bắt đầu mà không cần cài đặt cục bộ | :numref:`sec_hosted_notebooks` | Môi trường lưu trữ trực tuyến nào cung cấp sẵn framework và bộ tăng tốc cần thiết? |

<!--en:2f8f4438-->
| Thuê hạ tầng tính toán | :numref:`sec_cloud_instances` | Tổng chi phí cho mỗi lần chạy hoàn tất là bao nhiêu khi tính cả khâu thiết lập và truyền dữ liệu? |

<!--en:39e3be02-->
| Lựa chọn phần cứng | :numref:`sec_hardware_buyers` | Tải công việc có vừa bộ nhớ không, và yếu tố giới hạn sẽ là tính toán, băng thông bộ nhớ hay liên kết mạng? |

<!--en:0f6cb96f-->
| Tìm kiếm mô hình, tập dữ liệu và bằng chứng thực nghiệm | :numref:`sec_software_ecosystem` | Tài nguyên, bản lập trình hay bài đo chuẩn nào có thể tái lập và đáng tin cậy? |

<!--en:25872e60-->
| Mở rộng quy mô huấn luyện | :numref:`sec_training_systems` | Nên phân hoạch tham số, kích hoạt, dữ liệu và truyền thông như thế nào? |

<!--en:3b9484b4-->
| Phục vụ suy luận mô hình | :numref:`sec_model_serving` | Gom batch, độ trễ, thông lượng và bộ nhớ đệm tương tác với nhau ra sao? |

<!--en:68228702-->
| Đóng góp cho cuốn sách | :numref:`sec_developers_guide` | Các thay đổi được kiểm thử và giữ nhất quán qua bốn framework bằng cách nào? |

<!--en:c6cbd04f-->
| Tra cứu tiện ích của cuốn sách | :numref:`sec_utils` và :numref:`sec_d2l` | Một lớp hoặc hàm cụ thể được định nghĩa và viết tài liệu ở đâu? |

<!--en:d3bb345c-->
Độc giả đang xây dựng hệ thống từ đầu có thể theo dõi bảng này lần lượt từ trên xuống dưới. Độc giả có câu hỏi vận hành cụ thể có thể tra cứu trực tiếp mục tương ứng. Tên gọi phần cứng, giá cả, giao diện đám mây và phiên bản thư viện đều thay đổi rất nhanh, vì vậy các mục được dẫn chiếu đều ghi rõ mốc thời gian của số liệu và nhấn mạnh vào những phép đo vẫn giữ nguyên giá trị ngay cả khi sản phẩm thương mại thay đổi. Hai trang tiện ích và tài liệu API `d2l` đóng vai trò là cẩm nang tra cứu nhanh chứ không nằm trong mạch giảng dạy tuần tự.
