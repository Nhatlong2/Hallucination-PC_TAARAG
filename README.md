# PC-TAARAG v2.0 • L40S Hybrid

**Đội Hallucination** · AI4Industry Challenge 2026 · `v2.0.0-l40s-hybrid`

Hệ thống chạy trên Linux AMD64 với một NVIDIA L40S 48 GB, Docker Compose v2 và NVIDIA Container Toolkit. Ba image cung cấp ứng dụng web, mô hình kèm chỉ mục và máy chủ vLLM BF16.

| Hạng mục | Kết quả theo [bản phát hành](versions.json) |
| --- | --- |
| Tham số suy luận | **5.158B / 7.0B** tham số (5,157,978,625) |
| Giấy phép mô hình | 100% Apache-2.0 |
| Chế độ vận hành | Air-Gap Offline |
| Công cụ và học liệu | 16 P0 Tools · 125 hình SGK PNG |
| Kiểm thử | 570/570 pytest |
| Golden Core | 96.80% (212/219) |
| QA-D | 80.00% (16/20) |
| V4 | 83.00% (83/100) · Macro F1 0.8909 |
| Profile mặc định | `adaptive_fast_path_additive` |

Kết quả GPU được đo trên NVIDIA L4. Golden Core và QA-D dùng `adaptive_fast_path_off`. V4 dùng `adaptive_fast_path_additive`.

## Triển khai trên L40S

**1. Khi còn mạng**, thay cả hai cụm trong dấu `< >` bằng URL và tên thư mục của kho mã đã công bố. Chờ tải thành công cả ba image trước khi ngắt mạng.

```bash
git clone <REPO_URL> && cd <REPO_NAME> && docker compose pull
```

**2. Sau khi ngắt mạng**, chạy lệnh sau trên cùng máy và cùng Docker Engine.

```bash
docker compose up -d
```

Khi dịch vụ `web` báo `healthy`, mở [giao diện](http://127.0.0.1:9015/) hoặc [trang kiểm toán](http://127.0.0.1:9015/api/demo/audit) trên máy chủ. Với `pull_policy: missing`, Compose sử dụng ba image đã tải và có thể thử tải lại nếu thiếu image.

## Đối chiếu bản phát hành

[Mã nguồn](app/) và [Dockerfile.app](Dockerfile.app) phục vụ kiểm toán. Các script đếm tham số, kiểm tra sức khỏe, kết nối ra ngoài và chạy thử offline nằm trong [app/scripts/](app/scripts/). [RUNBOOK_L40S.md](RUNBOOK_L40S.md) và [versions.json](versions.json) giữ tên image của bộ TAR gốc. Quy trình dùng registry ở trên chỉ cần [docker-compose.yml](docker-compose.yml) và ba image.

## TODO cho đội trước khi công bố

Sau khi phát hành image, thay đúng ba dòng `image:` dưới đây trong [docker-compose.yml](docker-compose.yml) bằng địa chỉ registry thật kèm `@sha256:...`. Dùng digest manifest do registry trả về cho từng image. SHA-256 của tệp TAR chỉ dùng để kiểm tra tệp.

| Dòng | Dịch vụ | Tham chiếu tạm |
| ---: | --- | --- |
| 26 | `assets` | `ghcr.io/your-username/pc-taarag-models:vn-v4` |
| 41 | `local-llm-server` | `ghcr.io/your-username/vllm-openai:l40s-hybrid` |
| 89 | `web` | `ghcr.io/your-username/pc-taarag-app:2.0.0-l40s-hybrid` |
