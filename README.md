# Hallucination · PC-TAARAG

**AI4Industry Challenge 2026 · FT-V2 BF16 · Cổng 9015**

Ban tổ chức chỉ cần [tải tệp docker-compose.yml](https://raw.githubusercontent.com/Nhatlong2/Hallucination-PC_TAARAG/main/docker-compose.yml) vào một thư mục trống trên máy GPU. Tệp này chạy độc lập. Mã ứng dụng, giao diện, trọng số đã ghép và chỉ mục đều nằm trong các image trên Docker Hub.

<a id="first-install"></a>
## Cài đặt lần đầu khi phòng lab còn Internet

Máy chủ cần Linux x86-64, Docker Engine, Docker Compose v2 trở lên có lệnh `docker-compose`, NVIDIA Container Toolkit và driver tương thích CUDA 13.x. Cấu hình dự kiến là một GPU L40S hoặc tương đương hỗ trợ BF16 với ít nhất 40 GB VRAM, 32 GB RAM và khoảng 120 GB dung lượng trống trên ổ lưu dữ liệu Docker. Dành cổng TCP `9015` cho đội Hallucination.

Trong thư mục chứa `docker-compose.yml`, chạy duy nhất lệnh sau.

```bash
docker-compose up -d
```

Docker tải ba image cho lần cài đầu. Dịch vụ `assets` khởi tạo các volume chứa FT-V2 BF16, BGE-M3, BGE-Reranker-v2-M3 và chỉ mục v3, rồi kiểm tra SHA-256. Khi kiểm tra đạt, vLLM nạp mô hình lên GPU và dịch vụ `web` khởi động sau khi vLLM sẵn sàng.

**BTC không cần clone repo, build image, tạo tệp `.env`, tải 11 phần trọng số hay ghép tệp thủ công.** Lần đầu có thể mất nhiều phút để tải image và nạp mô hình. Trạng thái `Exited (0)` của `assets` là bình thường.

## Truy cập ứng dụng và cấp domain

| Đích | Địa chỉ |
| --- | --- |
| Giao diện trên máy chủ | [http://127.0.0.1:9015/](http://127.0.0.1:9015/) |
| Đích chuyển tiếp cho domain của BTC | `http://<IP-máy-GPU>:9015/` |
| Kiểm tra sẵn sàng suy luận | [http://127.0.0.1:9015/api/demo/status](http://127.0.0.1:9015/api/demo/status) |
| API dự đoán | `POST /predict` trên cùng domain |

Chuyển tiếp toàn bộ đường dẫn từ `/` và giữ các header `X-PC-TAARAG-*`. Nên đặt thời gian chờ của proxy từ 90 giây để đủ cho một lượt suy luận tối đa 60 giây. Chỉ công bố cổng `9015` qua proxy của BTC. Giới hạn quyền truy cập tại proxy hoặc mạng phòng lab. Cổng `8000` của vLLM chỉ dùng trên mạng Docker nội bộ.

**Trước khi ngắt Internet**, đợi `real_inference_ready` và `offline_locked` cùng bằng `true` trong trang trạng thái, rồi gửi thử một câu trên giao diện. Ví dụ, nhập “Một byte tương ứng với bao nhiêu bit?” với hai phương án A là “4 bit” và B là “8 bit”. Kiểm tra câu trả lời và phần bằng chứng.

<a id="offline"></a>
## Sau khi phòng lab ngắt Internet

Tiếp tục sử dụng dịch vụ đang chạy trên cùng máy. Giao diện dùng tài nguyên cục bộ. Mô hình, bộ truy xuất và công cụ hoạt động ngoại tuyến. Nếu mạng phòng lab không còn truy cập được domain, mở giao diện trực tiếp tại [127.0.0.1:9015](http://127.0.0.1:9015/).

## Cập nhật máy đang chạy bản cũ

Bản web `1.0.3-btc-9015` bổ sung CALC-FIX-19 đến CALC-FIX-24. Các bản vá mở rộng xử lý bài tính thời gian và truyền dẫn, mã bit và khung, lập lịch, hàng đợi, xác suất và BER. Hệ thống kiểm tra kết quả công cụ với từng phương án trước khi chốt tập đáp án.

**Máy đã chạy bản 1.0.2 chỉ cần cập nhật dịch vụ `web`.** Docker dùng lại các lớp image đã tải, các volume FT-V2 BF16 và chỉ mục v3. Lần cập nhật này chỉ bổ sung một lớp mã ứng dụng vào image web.

Khi máy còn Internet, tải [docker-compose.yml mới](https://raw.githubusercontent.com/Nhatlong2/Hallucination-PC_TAARAG/main/docker-compose.yml) thay cho tệp cũ trong cùng thư mục. Nếu dùng bản clone GitHub, chạy `git pull --ff-only`. Compose cũ ghim mã SHA-256 của image cũ nên chỉ khởi động lại sẽ không nhận bản vá.

Nếu máy chủ mô hình đang hoạt động, đợi lượt suy luận hiện tại kết thúc rồi chạy các lệnh sau để chỉ cập nhật dịch vụ web.

```bash
docker compose pull web
docker compose up -d --no-deps web
docker compose ps web
```

Đợi `docker compose ps web` hiển thị phiên bản `1.0.3-btc-9015` và trạng thái `healthy` rồi mở lại [giao diện cổng 9015](http://127.0.0.1:9015/). Nếu toàn bộ dịch vụ đang dừng, dùng `docker compose up -d` để khởi động cả hệ thống. Giữ nguyên các volume dữ liệu.

<a id="restart"></a>
## Khởi động những lần tiếp theo

Nếu dịch vụ đã dừng, vào **cùng thư mục** và chạy lại `docker-compose up -d`. Docker dùng lại image và volume đã có. Giữ nguyên tệp Compose, các image và volume trên máy. Không chạy `docker-compose down -v` hoặc dọn image khi phòng lab đã ngoại tuyến.

Các lệnh dưới đây chỉ dùng khi cần kiểm tra hoặc dừng dịch vụ.

| Việc cần làm | Lệnh |
| --- | --- |
| Xem trạng thái, kể cả bước kiểm tra trọng số | `docker-compose ps -a` |
| Xem kết quả kiểm tra SHA-256 | `docker-compose logs assets` |
| Xem tiến trình nạp mô hình và khởi động giao diện | `docker-compose logs --tail 100 local-llm-server web` |
| Dừng dịch vụ, giữ dữ liệu | `docker-compose down` |

## Thành phần triển khai

| Dịch vụ | Image | Chức năng |
| --- | --- | --- |
| `assets` | [nhatlong12cc/pc-taarag-models](https://hub.docker.com/r/nhatlong12cc/pc-taarag-models) | Trọng số BF16 đã ghép, hai mô hình BGE, chỉ mục 159 đoạn cha và 695 đoạn con |
| `local-llm-server` | [vllm/vllm-openai](https://hub.docker.com/r/vllm/vllm-openai) | Phục vụ FT-V2 BF16, ngữ cảnh 16.384 token |
| `web` | [nhatlong12cc/pc-taarag-app](https://hub.docker.com/r/nhatlong12cc/pc-taarag-app) | Giao diện, API, RAG trên GPU và 14 công cụ P0 |

[Cấu hình thi đấu](configs/competition_ft_v2.yaml) dùng `adaptive_fast_path_off`, ngưỡng `0.45`, `fast_path=auto`, `mc_binary_decomposition=off` và `verifier=false`. Mọi câu đều chạy truy xuất Step 0. Ứng dụng kiểm tra [manifest tham số](frozen_models/parameter_manifest.json) khi khởi động.

<details>
<summary>Dành cho đội phát triển nếu cần dựng lại image</summary>

Các bước này chỉ dùng để tái tạo gói Docker. Tải 11 phần và `SHA256SUMS` của [Release v1.0.0-btc](https://github.com/Nhatlong2/Hallucination-PC_TAARAG/releases/tag/v1.0.0-btc) vào `../release-assets/`. Dùng Python 3.11 ở thư mục gốc của bản mã nguồn có thư mục `deploy/`.

```bash
(cd ../release-assets && sha256sum -c SHA256SUMS)
python3.11 scripts/restore_submission_weights.py --parts-dir ../release-assets
docker build --platform linux/amd64 -f deploy/models.Dockerfile -t nhatlong12cc/pc-taarag-models:ft-v2-74add1b4-v3 .
docker build --platform linux/amd64 -f deploy/web.Dockerfile -t nhatlong12cc/pc-taarag-app:1.0.3-btc-9015 .
```

[Image dữ liệu](deploy/models.Dockerfile) chỉ lấy bộ BF16, hai mô hình BGE và chỉ mục. Tệp GGUF được giữ riêng cho bản demo cũ. [Image web](deploy/web.Dockerfile) dùng đúng `requirements.lock.txt`. Khi phát hành bản mới, dùng tag mới và cập nhật digest trong Compose sau khi kiểm tra.

<a id="batch"></a>
Để chạy quy trình chấm tệp JSONL thủ công của Release cũ, xem [hướng dẫn riêng cho chế độ batch](https://github.com/Nhatlong2/Hallucination-PC_TAARAG/blob/61570f1977c296dd0413e52d74e7aa516bbabbde/README.md#batch). Dừng các dịch vụ đang sử dụng GPU trước khi chuyển chế độ.

</details>
