# RUNBOOK L40S — AI4Industry Challenge 2026 (`PC-TAARAG v2.0.0-l40s-hybrid`)

Hướng dẫn triển khai, kiểm tra tuân thủ và vận hành thi đấu đối kháng **100% Offline** trên máy chủ **NVIDIA L40S (48 GB VRAM)** hoặc tương đương.

---

## 1. Thông số kỹ thuật & Cam kết tuân thủ (Audit Summary)

| Thành phần | Model / Phiên bản | Tham số (Raw) | Giấy phép |
| :--- | :--- | :---: | :---: |
| **Main LLM (BF16 vLLM)** | `Qwen/Qwen3-4B-Instruct-2507-ft-v2` (merged FT v2) | `4,022,468,096` (`4.022B`) | `Apache-2.0` |
| **Dense Embedding** | `AITeamVN/Vietnamese_Embedding` (CLS 1024-d, `max_len=512`) | `567,754,752` (`0.568B`) | `Apache-2.0` |
| **Cross-Encoder Reranker** | `AITeamVN/Vietnamese_Reranker` (`max_len=768`, Rust tokenizer) | `567,755,777` (`0.568B`) | `Apache-2.0` |
| **Deterministic Tools** | 16 P0 Tools (14 gốc + `TL-022` ErrorControl + `TL-023` BusPhy) | `0` (`0B`) | Pure Python stdlib |
| **Tổng cộng** | **An toàn `<= 6.0B` (Trần loại BTC: `7.0B`)** | **`5,157,978,625` (`5.158B`)** | **100% Apache-2.0** |

- **Kho tri thức (`index-v4-hybrid-vn`):** Làm sạch header/footer/mục lục, sửa 7 lỗi phân cấp section (DeviceNet/Modbus không còn bị lồng dưới CAN), bổ sung 125 thẻ mô tả hình vẽ gắn với 125 ảnh PNG (`assets/figures/hinh_*.png`) và số trang sách in (`Tr. X (PDF Y)`).
- **Mạng air-gap:** `assets` chạy `network_mode: none`, `local-llm-server` chỉ nằm trong mạng `inference` (`internal: true`), `frontend` tắt `enable_ip_masquerade`, đặt đầy đủ `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1`, `VLLM_DO_NOT_TRACK=1`.

---

## 2. Triển khai trên máy thi đấu L40S (Linux AMD64)

### Bước 1: Kiểm tra tính toàn vẹn bộ gói `release/`
```bash
cd release/
sha256sum -c SHA256SUMS.txt
```

### Bước 2: Nạp 3 Docker image offline (không cần Internet)
```bash
docker load -i images/vllm-openai.tar
docker load -i images/pc-taarag-models-vn-v4.tar
docker load -i images/pc-taarag-app-l40s.tar
```

### Bước 3: Khởi động stack L40S
> **Lưu ý:** Nếu máy đã từng chạy bản cũ (`models-ft-v2`, `index-v3`), bản mới dùng volume riêng `models-l40s-vn` và `index-v4` nên **không xung đột**.

- **Mặc định của Docker Compose** dùng `adaptive_fast_path_additive` để kiểm tra bổ sung các phương án có bằng chứng trong câu hỏi nhiều lựa chọn. Để dùng mặc định, hãy bỏ thiết lập `PC_TAARAG_DEMO_PROFILE` trong shell và tệp `.env` nếu có.
  ```bash
  docker compose up -d
  ```
- **Đối chiếu với Profile A** khi cần tắt bước kiểm tra bổ sung cho câu hỏi nhiều lựa chọn
  ```bash
  PC_TAARAG_DEMO_PROFILE=adaptive_fast_path_off docker compose up -d
  ```

### Bước 4: Theo dõi khởi động & Pre-warm (khoảng 60–90 giây lần đầu)
```bash
docker compose logs -f assets local-llm-server web
```
Chờ tới khi cả `local-llm-server` và `web` báo `healthy`:
```bash
docker compose ps
curl -s http://127.0.0.1:9015/health
curl -fsS http://127.0.0.1:9015/api/demo/status | python3 -c 'import json, sys; print(json.load(sys.stdin)["active_profile_id"])'
curl -s http://127.0.0.1:9015/api/demo/audit | python3 -m json.tool
```
Với cấu hình Compose mặc định, `active_profile_id` phải là `adaptive_fast_path_additive`. Đây cũng là trường mà healthcheck kiểm tra. Cờ `active_profile.is_default` vẫn là `false` vì nó so sánh với mặc định nội bộ của ứng dụng khi thiếu biến môi trường (`adaptive_fast_path_off`).

---

## 3. Vận hành Giao diện Tác chiến (1 Tab duy nhất: `http://127.0.0.1:9015`)

### Phím tắt thao tác nhanh (90 giây / câu)
- **`Ctrl+V` vào ô dán nhanh (Quick-Paste):** Tự động tách đề + các phương án `A/B/C/D` (có kiểm tra thứ tự tăng dần tránh tách nhầm `A.` / `D.` trong đoạn văn).
- **`Alt+1` / `Alt+2` / `Alt+3`:** Chuyển nhanh chế độ `Chọn đáp án` / `Đúng/Sai` / `Tính toán`.
- **`Ctrl+Enter`:** Gửi câu hỏi (tự động bắt đầu đồng hồ đếm ngược 90 giây).
- **`Esc`:** Đóng hộp thoại (Audit Modal hoặc Phóng to Hình vẽ).
- **Nút `Dừng suy luận`:** Hủy request đang chạy ngay lập tức nếu cần sửa đề.

### Chứng minh tuân thủ trước Ban Giám Khảo (1 Click)
- Nhấn vào huy hiệu **`Params: 5.158B / 7.0B`** trên thanh trên cùng để mở **Hộp thoại Audit trực tiếp** (`/api/demo/audit`), hiển thị:
  - Tổng tham số Raw từng model (`4.022B + 0.568B + 0.568B = 5.158B`),
  - Giấy phép `Apache-2.0` của từng model,
  - Trạng thái `100% Offline Locked`, `16 P0 Tools (0B)`, `125 hình vẽ cục bộ`.

### Xem hình vẽ giáo trình (125 hình `H.1.1` → `H.5.x`)
- Mọi trích dẫn có liên kết hình vẽ hiển thị thẻ xem trước trực tiếp trong bảng **Trích dẫn & Hình vẽ**.
- Nhấn vào ảnh để phóng to (`75%`–`300%`) ngay trong cùng tab trình duyệt — không mở tab mới, không tải tài nguyên ngoài.

### Mascot 0B Chibi HaUI (`Mascot: Bật/Ẩn`)
- Tích hợp 5 sprite WebP tĩnh (`idle`, `thinking`, `formula`, `confident`, `cautious`; tổng `~148 KB`, `0B` tham số) phục vụ cục bộ tại `/assets/mascot/*.webp` dưới CSP nghiêm ngặt (`default-src 'self'`, 0 CDN, 0 `innerHTML`).
- Tự đổi trạng thái theo vòng đời truy vấn `/predict` + `/api/demo/trace` (`formula` khi dùng công cụ tính toán, `confident` khi `confidence >= 0.85`, `cautious` khi `< 0.85` / dừng / lỗi) và hỗ trợ nút bật/tắt **`Mascot: Bật/Ẩn`** trên thanh trên cùng (`localStorage["pc_taarag_mascot_visible"]`).

### Đánh giá A/B & Colab L4/A100 (`scripts/colab_l40s_hybrid_eval.ipynb`)
- So sánh Profile A (`adaptive_fast_path_off`) và Profile B (`adaptive_fast_path_additive`, `mc_binary_decomposition: additive_only`) trên `golden_test.jsonl` (báo cáo tách bạch `Overall 230` và `Core Technical 219`, kèm chẩn đoán `TL-022`/`TL-023` và McNemar test) qua `scripts/run_ab_benchmark_gpu.py` hoặc notebook `scripts/colab_l40s_hybrid_eval.ipynb`.

---

## 4. Xử lý sự cố nhanh

| Triệu chứng | Nguyên nhân & Cách xử lý |
| :--- | :--- |
| `assets` thoát mã lỗi khác `0` | Hỏng volume cũ hoặc thiếu file trong image. Xóa volume và khởi động lại: `docker compose down -v && docker compose up -d`. |
| `web` báo `unhealthy` khi đổi `PC_TAARAG_DEMO_PROFILE` | Đảm bảo export đúng biến môi trường trước khi chạy `docker compose up -d`; kiểm tra `curl http://127.0.0.1:9015/api/demo/status`. |
| `local-llm-server` báo OOM trên GPU < 48 GB (ví dụ 24 GB) | Giảm `--gpu-memory-utilization` từ `0.70` xuống `0.55` trong `docker-compose.yml` để chừa ~4 GB cho `Vietnamese_Embedding` + `Vietnamese_Reranker` FP16. |
| Câu tính toán không gọi công cụ | Kiểm tra xem đề bài có chứa số liệu rõ ràng chưa, hoặc chọn tab **`Tính toán` (`Alt+3`)** để ưu tiên suy luận công cụ. |
