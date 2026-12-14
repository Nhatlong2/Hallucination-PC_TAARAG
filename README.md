# PC-TAARAG v2.0 • L40S Hybrid

**Đội Hallucination** · AI4Industry Challenge 2026 · Image web `2.0.2-l40s-hybrid-ocr`

Hệ thống chạy trên Linux AMD64 với một NVIDIA L40S 48 GB, Docker Compose v2 và NVIDIA Container Toolkit. Ba image cung cấp ứng dụng web, mô hình kèm chỉ mục và máy chủ vLLM BF16.

| Hạng mục | Kết quả theo [bản phát hành](versions.json) |
| --- | --- |
| Tổng tham số suy luận và OCR | **5.158B / 7.0B** tham số (5.158.396.939) |
| Giấy phép mô hình | 100% Apache-2.0 |
| Chế độ vận hành | Air-Gap Offline |
| Công cụ và học liệu | 16 P0 Tools · 125 hình SGK PNG |
| Kiểm thử OCR | 10 pytest, 8 kiểm thử JavaScript |
| Golden Core | 96.80% (212/219) |
| QA-D | 80.00% (16/20) |
| V4 | 83.00% (83/100) · Macro F1 0.8909 |
| Profile mặc định | `adaptive_fast_path_additive` |

Các kết quả GPU trong bảng được đo trên NVIDIA L4 với bản `v2.0.0-l40s-hybrid`. Golden Core và QA-D dùng `adaptive_fast_path_off`. V4 dùng `adaptive_fast_path_additive`.

## Triển khai trên L40S

**1. Khi còn mạng**, tải mã và ba image đã ghim digest.

```bash
git clone https://github.com/Nhatlong2/Hallucination-PC_TAARAG.git
cd Hallucination-PC_TAARAG
docker compose pull
```

**2. Sau khi ngắt mạng**, chạy lệnh sau trên cùng máy và cùng Docker Engine.

```bash
docker compose up -d
```

Khi dịch vụ `web` báo `healthy`, mở [giao diện](http://127.0.0.1:9015/) hoặc [trang kiểm toán](http://127.0.0.1:9015/api/demo/audit) trên máy chủ. Với `pull_policy: missing`, Compose sử dụng ba image đã tải và có thể thử tải lại nếu thiếu image.

## Cập nhật máy đang chạy bản L40S v2

Thay file Compose trong thư mục đang chạy dự án `ai4i-l40s-hybrid-9015` bằng [docker-compose.yml](docker-compose.yml). Khi còn mạng, chạy hai lệnh sau để cập nhật riêng dịch vụ web và tiếp tục dùng các image cùng volume FT-V2 hiện có.

```bash
docker compose pull web
docker compose up -d --no-deps web
```

## Quét câu hỏi trên Chrome hoặc Edge

1. Mở giao diện qua `http://localhost:9015/` trên máy đang mở thẻ đề. Bấm **Bật OCR** và chọn thẻ nguồn.
2. Khoanh câu hỏi cùng các phương án trên ảnh xem trước. Kiểm tra văn bản đã điền, nhất là số và ký hiệu đơn vị.
3. Khi thẻ nguồn chuyển câu, bấm **Quét đề tiếp**. Trình duyệt lấy ảnh mới từ thẻ đã chọn trong suốt phiên chia sẻ.

## Đối chiếu bản phát hành

[Dockerfile.ocr](Dockerfile.ocr) thêm giao diện OCR lên image web L40S gốc. Các script đếm tham số, kiểm tra sức khỏe, kết nối ra ngoài và chạy thử offline nằm trong [app/scripts/](app/scripts/). [RUNBOOK_L40S.md](RUNBOOK_L40S.md) và [versions.json](versions.json) lưu thông tin bộ TAR gốc.
