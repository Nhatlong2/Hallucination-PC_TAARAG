# PC-TAARAG 2.1 • L40S All-in-One

**Đội Hallucination** · AI4Industry Challenge 2026 · [Docker Hub · 2.1.1-l40s](https://hub.docker.com/r/nhatlong12cc/pc-taarag-allinone/tags)

Docker Compose chạy một dịch vụ `pc-taarag` bằng một image Linux AMD64. Image chứa FT-V2 BF16, hai mô hình truy xuất tiếng Việt, chỉ mục v4, 125 hình giáo trình, 16 công cụ P0 và OCR trình duyệt. vLLM chỉ lắng nghe trên `127.0.0.1:8000` trong container. Cổng công bố duy nhất là `9015` cho giao diện và API.

**Máy đích** cần một NVIDIA L40S 48 GB hoặc GPU tương đương hỗ trợ BF16, driver tương thích CUDA 13, Docker Compose hỗ trợ `gw_priority` và NVIDIA Container Toolkit.

## Chạy lần đầu trên máy có GPU

Nếu bản ba dịch vụ đang chạy, dùng `docker compose stop` **trong thư mục cũ** để giải phóng GPU và cổng 9015. Giữ nguyên thư mục và volume cũ để có thể quay lại.

Tải [docker-compose.yml](https://raw.githubusercontent.com/Nhatlong2/Hallucination-PC_TAARAG/main/docker-compose.yml) vào một thư mục riêng. Khi còn kết nối mạng, Compose sẽ tải image công khai `2.1.1-l40s` theo digest đã ghim. Khi cần dựng lại từ mã nguồn, dùng [Dockerfile.ocr-allinone](Dockerfile.ocr-allinone).

Mạng ngoài `tunnel-net` cần có sẵn trên máy BTC. Tunnel kết nối vào `<alias>:8080` trên mạng này. Đặt `BTC_TUNNEL_ALIAS` theo alias BTC cấp. Giá trị mặc định để thử là `hallucination-pc-taarag-ai4i-9015`. `GPU_ID` mặc định bằng `0`. Khi thử trên một máy riêng thiếu mạng này, có thể tạo mạng cục bộ bằng `docker network create --internal tunnel-net`.

```bash
docker compose up -d
```

Trọng số và chỉ mục đã nằm trong image. Khi khởi động, hệ thống kiểm tra SHA-256, kiểm đếm tham số, kiểm tra 16 công cụ và chờ vLLM phục vụ `main-agent` trước khi mở web.

## Kiểm tra và khởi động lại

```bash
docker compose ps
docker compose logs -f pc-taarag
```

Chờ trạng thái `healthy` rồi mở [giao diện](http://localhost:9015/), [trạng thái](http://localhost:9015/api/demo/status) hoặc [kiểm toán](http://localhost:9015/api/demo/audit). Giao diện cố định `adaptive_fast_path_additive`, ngưỡng 0,45 và MC `additive_only`. Dữ liệu kiểm toán lưu ở volume `audit-l40s`.

Khi máy đã có image, có thể ngắt mạng. Các lần sau chạy `docker compose up -d` trong cùng thư mục. Để buộc Compose chỉ dùng image đã tải, chạy `docker compose up -d --pull never`.

## Quét câu hỏi trên Chrome hoặc Edge

1. Mở giao diện qua `http://localhost:9015/` trên máy đang mở thẻ đề. Bấm **Bật OCR** và chọn thẻ nguồn.
2. Khoanh câu hỏi cùng các phương án trên ảnh xem trước. Kiểm tra văn bản đã điền, nhất là số và ký hiệu đơn vị.
3. Khi thẻ nguồn chuyển câu, bấm **Quét đề tiếp**. Trình duyệt lấy ảnh mới từ thẻ đã chọn trong suốt phiên chia sẻ.

## Đối chiếu bản phát hành trước

[RUNBOOK_L40S.md](RUNBOOK_L40S.md) và [versions.json](versions.json) mô tả bộ TAR và phép đo của phiên bản trước. Bản một container cần được xác nhận suy luận BF16 trên GPU đích.
