# Hallucination · PC-TAARAG

**Hướng dẫn cài đặt và chấm bài cho Ban tổ chức AI4Industry Challenge 2026**

Bản [v1.0.0-btc](https://github.com/Nhatlong2/Hallucination-PC_TAARAG/releases/tag/v1.0.0-btc) chạy FT-V2 BF16 trên một GPU NVIDIA L40S hoặc tương đương. BTC đặt đề tại `competition_io/questions.jsonl` và nhận kết quả tại `competition_io/answers.jsonl`.

Cài đặt và chấm bài **trên cùng một máy BTC**. Khi phòng lab còn Internet, hoàn tất các bước 1–4 và chạy thử một câu. Sau khi phòng lab ngắt mạng, dùng ngay các dịch vụ đang chạy để chấm bài.

> **Chỉ cần ghép trọng số một lần cho mỗi bản cài đặt.** Sau khi [bước 3](#restore) báo đủ 4 dòng `PASS`, các tệp đã ghép nằm trong `frozen_models/` trên máy BTC. Khởi động lại máy, khởi động lại Docker hoặc chạy `docker compose down` đều giữ các tệp này.

| Tình trạng máy BTC | Thao tác cần làm |
| --- | --- |
| Máy mới, phòng lab còn Internet | [Cài đặt lần đầu](#first-install) theo các bước 1–4 |
| Đã chạy thử thành công, phòng lab vừa ngắt mạng | [Kiểm tra dịch vụ và bắt đầu chấm](#offline) |
| Đã cài, vừa bật lại máy hoặc dừng dịch vụ | [Khởi động những lần tiếp theo](#restart) |
| Cả hai dịch vụ đã `healthy`, có đề mới | [Chấm theo lô](#batch) ngay |

<a id="first-install"></a>
## Cài đặt lần đầu khi máy BTC còn Internet

[1. Tải mã nguồn và trọng số](#prepare) → [2. Chuẩn bị Docker](#images) → [3. Kiểm tra GPU và ghép trọng số](#restore) → [4. Cấu hình và chạy thử](#start).

### Yêu cầu máy chấm

- Linux x86-64, Bash, Docker Engine và Docker Compose hỗ trợ `up --wait`. Tài khoản vận hành cần chạy được Docker. [Cài Docker Engine trên Ubuntu](https://docs.docker.com/engine/install/ubuntu/)
- Một GPU NVIDIA hỗ trợ BF16, VRAM từ 40 GB và RAM hệ thống từ 32 GB theo [cấu hình TIER_HIGH](configs/hw_profiles/tier_high.yaml). L40S có 48 GB VRAM. [Thông số L40S](https://www.nvidia.com/en-us/data-center/l40s/)
- NVIDIA Container Toolkit và driver hỗ trợ CUDA 13.x. NVIDIA quy định nhánh driver từ 580 cho tương thích phiên bản phụ CUDA 13.x. Bước 3 kiểm tra trực tiếp cả hai image trên GPU. [Tương thích CUDA](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) · [Cài NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- Dự trù 120 GB SSD trống cho trọng số, image Docker và bộ nhớ đệm khi build. Riêng 11 phần tải về và 4 tệp ghép cần tổng cộng 30,17 GB. Dùng thư mục cục bộ hỗ trợ hard link, ví dụ trên ext4 hoặc XFS.
- Cài Git, `curl`, `sha256sum` và `realpath`. Cài thêm gói `acl` nếu tài khoản vận hành có UID khác UID 1000 của ứng dụng. Python 3.11 và các thư viện suy luận nằm trong image ứng dụng.

Nếu vừa cài Docker và NVIDIA Container Toolkit, chạy `sudo nvidia-ctk runtime configure --runtime=docker` rồi `sudo systemctl restart docker` khi có thể khởi động lại dịch vụ Docker. [Cấu hình Docker với NVIDIA](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#configuring-docker)

<a id="prepare"></a>
### 1. Tải mã nguồn và trọng số

Mở Bash trên máy BTC trong một thư mục trống. Lệnh clone lấy mã nguồn tại tag của Release. Tag này chưa có README nên lệnh `curl` lưu hướng dẫn từ nhánh `main` để tra cứu ngoại tuyến. Thư mục `release-assets/` nằm **cạnh** thư mục repo để tránh đưa 15 GB vào quá trình build.

```bash
git clone --depth 1 --branch v1.0.0-btc \
  https://github.com/Nhatlong2/Hallucination-PC_TAARAG.git
cd Hallucination-PC_TAARAG
curl -fSL --retry 4 -o README.md https://raw.githubusercontent.com/Nhatlong2/Hallucination-PC_TAARAG/main/README.md
mkdir -p ../release-assets
```

Khối lệnh sau tải công khai 12 tệp, kiểm tra SHA-256 của danh sách trước khi sử dụng, rồi kiểm tra từng phần. Có thể chạy lại khối này để tiếp tục khi mất kết nối.

```bash
(
  set -euo pipefail
  cd ../release-assets
  url=https://github.com/Nhatlong2/Hallucination-PC_TAARAG/releases/download/v1.0.0-btc
  curl -fSL --retry 4 -o SHA256SUMS "$url/SHA256SUMS"
  echo '0276f00e0fff5bf53eb627215aa48d819e5627095f12267607d79d0834928b21  SHA256SUMS' | sha256sum -c -
  while read -r digest part; do
    if ! echo "$digest  $part" | sha256sum --check --status - 2>/dev/null; then
      curl -fSL --retry 4 -C - -o "$part" "$url/$part"
    fi
  done < SHA256SUMS
  sha256sum -c SHA256SUMS
)
```

Chỉ tiếp tục khi `SHA256SUMS` và cả **11 phần** đều báo `OK`. Nếu tải thủ công, đặt 12 tệp trong cùng thư mục `../release-assets/` và giữ nguyên tên.

<a id="images"></a>
### 2. Chuẩn bị Docker trên máy BTC

Compose dùng hai image cục bộ. Build ứng dụng từ [Dockerfile](Dockerfile) và gắn tên mà Compose sử dụng cho image vLLM. [Hướng dẫn Docker của vLLM](https://docs.vllm.ai/en/stable/deployment/docker/)

```bash
docker build --platform linux/amd64 -t pc-taarag/app-offline:1.0.0 .
docker pull --platform linux/amd64 vllm/vllm-openai:v0.34.0
docker tag vllm/vllm-openai:v0.34.0 pc-taarag/vllm-offline:1.0.0
```

**Chỉ khi cần [demo trình duyệt](#demo)**, tải thêm image llama-server ngay tại bước này, trước khi phòng lab ngắt mạng. Nếu chỉ chấm theo lô hoặc qua API, chuyển đến [bước 3](#restore).

```bash
llama=ghcr.io/ggml-org/llama.cpp@sha256:ee14771752d4bbddfef9acd9511660c974cd4e8f53fe2930d751dd541bbc2c99
docker pull --platform linux/amd64 "$llama"
docker tag "$llama" pc-taarag/llama-offline:1.0.0-rc3
```

<a id="restore"></a>
### 3. Kiểm tra GPU và ghép trọng số một lần

Từ đây, chạy các lệnh tại thư mục `Hallucination-PC_TAARAG/`. Kiểm tra GPU trên máy chủ và bên trong cả hai image trước khi nạp mô hình.

```bash
nvidia-smi
docker compose version
for image in pc-taarag/app-offline:1.0.0 pc-taarag/vllm-offline:1.0.0; do
  docker run --rm --pull never --network none --gpus all \
    --entrypoint python3 "$image" -c '
import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(torch.cuda.get_device_name(0), "CUDA", torch.version.cuda)
print("BF16", torch.ones(1, dtype=torch.bfloat16, device="cuda").item())
' || break
done
```

Cả hai lần kiểm tra phải in đúng tên GPU và `BF16 1.0`.

#### Ghép 11 phần thành 4 tệp trong một lần chạy

**Chạy lệnh dưới đây một lần cho cả bộ trọng số.** [Script khôi phục](scripts/restore_submission_weights.py) đọc đủ 11 phần từ `../release-assets/`, ghép đúng thứ tự và kiểm tra kích thước, SHA-256 từng phần và từng tệp hoàn chỉnh theo [manifest](frozen_models/weights-parts.json).

```bash
docker run --rm --pull never --network none --user "$(id -u):$(id -g)" \
  -v "$PWD:/work" -v "$(realpath ../release-assets):/parts:ro" \
  --entrypoint python pc-taarag/app-offline:1.0.0 \
  /work/scripts/restore_submission_weights.py --parts-dir /parts
```

Đợi **4 dòng `PASS`** cho FT-V2 BF16, FT-V2 GGUF dùng cho demo, BGE-M3 và BGE-Reranker-v2-M3. Cho phép các container đọc tệp đã ghép rồi kiểm tra mô hình và chỉ mục.

```bash
chmod -R a+rX frozen_models data/frozen_index
(cd frozen_models/Qwen3-4B-Instruct-2507-ft-v2 && sha256sum -c SHA256SUMS)
(cd data/frozen_index && sha256sum -c SHA256SUMS)
mkdir -p competition_io logs
app_uid=$(docker run --rm --pull never --network none \
  --entrypoint id pc-taarag/app-offline:1.0.0 -u)
if [ "$app_uid" != "$(id -u)" ]; then
  setfacl -m "u:$app_uid:rwx" -m "d:u:$app_uid:rwx,d:u:$(id -u):rwx" competition_io logs
fi
```

Kiểm tra đủ 6 tệp FT-V2 và 5 tệp chỉ mục đều báo `OK`. Repo đã có [PDF gốc](data/raw/Data-AI4I-Hackathon.pdf), [giáo trình đã hiệu đính](data/corpus_clean/DOC-HMS-2006-v1.0.md) và [chỉ mục dựng sẵn](data/frozen_index/index_meta.json) gồm 159 đoạn cha và 695 đoạn con.

<a id="start"></a>
### 4. Cấu hình GPU, khởi động lần đầu và thử một câu

Tạo `.env.hw` từ GPU thực tế và lưu tệp này cho các phiên sau. Trên L40S, kiểm tra đầu ra có `PC_TAARAG_HW_PROFILE=TIER_HIGH`, `PC_TAARAG_LLM_ENGINE=vllm`, độ dài ngữ cảnh `16384` và tỷ lệ bộ nhớ GPU `0.70`.

```bash
docker run --rm --pull never --network none --gpus all \
  --entrypoint python pc-taarag/app-offline:1.0.0 \
  /app/scripts/select_hw_profile.py --auto-detect --format env > .env.hw
cat .env.hw
```

Dùng hàm `btc` bên dưới trong cùng phiên Bash. Compose gắn trọng số và chỉ mục ở chế độ chỉ đọc. Thư mục `competition_io/` trên máy chủ tương ứng với `/io` trong container, còn `logs/` tương ứng với `/logs`.

```bash
btc() {
  docker compose --env-file .env.hw -f docker-compose.offline.yml "$@"
}
btc config --quiet
btc up -d --pull never --wait --wait-timeout 600
btc ps
btc exec -T pc-taarag-app python /app/scripts/healthcheck.py \
  --check-llm-url http://local-llm-server:8000/health
```

Cả `local-llm-server` và `pc-taarag-app` cần đạt `healthy`. [Quy trình khởi động](scripts/entrypoint.sh) kiểm tra SHA-256, đếm tham số và mở chỉ mục. Trong `btc logs pc-taarag-app`, kiểm tra `total_raw_stored_parameters` bằng **5.157.978.625**, `compliant_raw` là `true` và có dòng `[ENTRYPOINT 5/5]`.

[Cấu hình thi đấu](configs/competition_ft_v2.yaml) dùng `adaptive_fast_path_off` với `fast_path=auto`, ngưỡng `0.45`, `mc_binary_decomposition=off` và `verifier=false`. Mọi câu chạy truy xuất Step 0. Giới hạn mỗi câu là 60 giây với tối đa 4 bước và 3 lượt gọi công cụ.

#### Chạy thử trước khi phòng lab ngắt mạng

```bash
cat > competition_io/smoke.json <<'JSON'
{"question_id":"smoke-01","question_type":"single_choice","question_text":"Một byte tương ứng với bao nhiêu bit?","options":{"A":"4 bit","B":"8 bit","C":"16 bit","D":"32 bit"}}
JSON

btc exec -T pc-taarag-app python /app/scripts/run_batch.py \
  --mode single --question-json @/io/smoke.json \
  --output /io/smoke-result.json --run-id smoke
```

Mở `competition_io/smoke-result.json`. Câu mẫu có đáp án `B`. Kiểm tra `final_answer.mandatory_retrieval_executed` là `true`, `final_answer.fallback_used` là `false` và `final_answer.metrics.completion_tokens` lớn hơn 0. Nếu một điều kiện sai, xem `logs/audit_smoke.jsonl` và log hai dịch vụ trước khi tiếp tục.

**Trước khi ngắt mạng**, xác nhận câu mẫu đạt các điều kiện trên và hai dịch vụ đều báo `healthy`. Giữ nguyên thư mục repo, `.env.hw` và các image Docker trên máy BTC. Nên giữ `../release-assets/` để có thể khôi phục trọng số nếu tệp trên đĩa bị hỏng.

<a id="offline"></a>
## Sau khi phòng lab ngắt mạng

Hai dịch vụ liên lạc qua mạng nội bộ của Docker. **Không cần khởi động lại Docker hay ghép lại trọng số khi ngắt Internet.**

Chạy `btc ps` trong phiên Bash đã dùng ở bước 4. Nếu vừa mở terminal mới, vào thư mục repo và khai báo lại hàm `btc` ở [phần khởi động](#restart) trước khi kiểm tra.

- Nếu `local-llm-server` và `pc-taarag-app` đều báo `healthy`, chuyển thẳng đến [chấm theo lô](#batch).
- Nếu đã tắt máy hoặc dừng dịch vụ, dùng [khối lệnh khởi động ngoại tuyến](#restart).

<a id="restart"></a>
## Khởi động những lần tiếp theo

Mở Bash tại thư mục `Hallucination-PC_TAARAG/` đã cài. Khi hai image Docker, `.env.hw`, `frozen_models/` và `data/frozen_index/` còn đầy đủ, **chỉ chạy khối lệnh này** để mở lại phiên chấm ngoại tuyến.

```bash
btc() {
  docker compose --env-file .env.hw -f docker-compose.offline.yml "$@"
}
btc up -d --pull never --wait --wait-timeout 600
btc ps
```

Khi `local-llm-server` và `pc-taarag-app` cùng báo `healthy`, chuyển đến [chấm theo lô](#batch).

**Vì sao khởi động vẫn mất thời gian?** Ứng dụng kiểm tra SHA-256, đếm tham số và mở chỉ mục. vLLM nạp trọng số đã ghép từ ổ đĩa vào GPU. Các lần khởi động này không cần tải lại 11 phần hoặc chạy `restore_submission_weights.py`.

Nếu thiếu tệp cấu hình, image Docker hoặc trọng số, xem [cách khôi phục từng thành phần](#troubleshoot).

<a id="batch"></a>
## Chấm theo lô

Nếu hai dịch vụ đang chạy và bạn vừa mở terminal mới, vào thư mục repo và khai báo lại hàm `btc` ở [phần khởi động](#restart). Có thể chấm nhiều bộ đề liên tiếp trong cùng một phiên.

Đặt đề vào `competition_io/questions.jsonl`. Mỗi dòng UTF-8 chứa một câu có mã riêng, loại câu, nội dung và 2–4 phương án. Ba dòng dưới đây minh họa câu một đáp án, câu đúng/sai và câu nhiều đáp án.

```jsonl
{"question_id":"test-01","question_type":"single_choice","question_text":"Đơn vị nào đo tốc độ bit?","options":{"A":"V","B":"bit/s","C":"m","D":"A"}}
{"question_id":"test-02","question_type":"true_false","question_text":"Một byte gồm 8 bit.","options":{"A":"Đúng","B":"Sai"}}
{"question_id":"test-03","question_type":"multi_choice","question_text":"Chọn tất cả giá trị bằng 1 giây.","options":{"A":"1000 ms","B":"100 ms","C":"1000000 µs","D":"1 ms"}}
```

```bash
btc exec -T pc-taarag-app python /app/scripts/run_batch.py \
  --mode batch --input /io/questions.jsonl --output /io/answers.jsonl \
  --pipeline-mode adaptive_fast_path_off --concurrency 1 --run-id btc
wc -l competition_io/answers.jsonl
```

**Tệp kết quả là `competition_io/answers.jsonl`.** Đối chiếu số dòng với `processed` và số câu đầu vào. Mỗi dòng giữ thứ tự và `question_id` của đề. Ví dụ dưới đây minh họa định dạng đầu ra.

```jsonl
{"question_id":"test-01","answer":"B"}
{"question_id":"test-02","answer":"A"}
{"question_id":"test-03","answer":"A,C"}
```

- Dùng `--multi-answer-format list` nếu BTC yêu cầu mảng JSON như `["A","C"]`. Với CSV, dùng các cột `question_id,question_type,question_text,option_a,option_b,option_c,option_d` và đổi đuôi đường dẫn đầu vào hoặc đầu ra thành `.csv`.
- Trong `logs/audit_btc.jsonl`, kiểm tra trường `fallback_used` của từng sự kiện `question_completed` và tìm các lỗi `batch_question_isolated_error`. Dùng `--run-id` khác và tên tệp đầu ra khác cho mỗi lần chấm lại.
- Khi hoàn tất, chạy `btc --profile http down` để dừng các dịch vụ và giải phóng GPU. Tệp kết quả và nhật ký nằm trên máy chủ.

## Giao diện bổ sung

<details>
<summary>API nội bộ dùng FT-V2 BF16</summary>

Nếu BTC chấm qua HTTP, sau khi hai dịch vụ báo `healthy`, chạy khối lệnh dưới đây để bật API nội bộ và gửi lại câu mẫu `competition_io/smoke.json` đã tạo ở [bước 4](#start).

```bash
btc --profile http up -d --pull never --wait --wait-timeout 600
btc exec -T pc-taarag-app python - <<'PY'
import json
import time
from pathlib import Path
import httpx

with httpx.Client(base_url="http://pc-taarag-http:8080", timeout=75, trust_env=False) as api:
    for attempt in range(60):
        try:
            print(api.get("/health", timeout=3).raise_for_status().json())
            break
        except httpx.HTTPError:
            if attempt == 59:
                raise
            time.sleep(2)
    question = json.loads(Path("/io/smoke.json").read_text(encoding="utf-8"))
    print(api.post("/predict", json=question).raise_for_status().json())
PY
```

</details>

<a id="demo"></a>
<details>
<summary>Demo trình duyệt tùy chọn dùng FT-V2 GGUF Q4_K_M</summary>

[Demo localhost](demo/docker-compose.demo.yml) dùng image llama-server đã tải ở [bước 2](#images) và tệp GGUF đã ghép ở [bước 3](#restore). Demo chạy truy xuất trên CPU.

**Mỗi lần mở demo**, dừng phiên chấm nếu đang chạy rồi khởi động giao diện tại [127.0.0.1:8080](http://127.0.0.1:8080).

```bash
docker compose --env-file .env.hw -f docker-compose.offline.yml --profile http down
PC_TAARAG_APP_IMAGE=pc-taarag/app-offline:1.0.0 \
  docker compose -f demo/docker-compose.demo.yml up -d --pull never --wait --wait-timeout 600
```

Dừng demo bằng `docker compose -f demo/docker-compose.demo.yml down` trước khi [mở lại phiên chấm](#restart).

</details>

<a id="troubleshoot"></a>
## Xử lý sự cố

| Dấu hiệu | Cách kiểm tra |
| --- | --- |
| Mất `.env.hw` hoặc đổi GPU | Tạo lại `.env.hw` bằng khối lệnh đầu [bước 4](#start), rồi [khởi động lại](#restart). |
| Compose không tìm thấy image | Kiểm tra `docker image ls` và tên image ở [bước 2](#images). Nếu đã có image đúng phiên bản, dùng `docker tag` để gắn lại tên. Nếu thiếu image, hoàn tất bước 2 khi còn Internet. |
| Tải bị ngắt hoặc sai SHA-256 của một phần | Tải lại riêng phần lỗi vào `../release-assets/`, kiểm tra SHA-256 theo [bước 1](#prepare) rồi tiếp tục cài đặt. |
| Tệp trọng số đã ghép bị thiếu hoặc sai SHA-256 | Dừng dịch vụ, chuyển riêng tệp hỏng ra khỏi `frozen_models/` nếu có. Chuẩn bị đủ 11 phần trong `../release-assets/` rồi chạy lại [bước 3](#restore). Script kiểm tra các tệp hợp lệ và chỉ ghi tệp còn thiếu. |
| Docker không thấy GPU | Kiểm tra `nvidia-smi` và cả hai lệnh kiểm tra BF16. Xác minh driver, NVIDIA Container Toolkit và GPU được cấp cho Docker. |
| `Permission denied` | Kiểm tra quyền đọc `frozen_models/`, `data/frozen_index/` và quyền ghi `competition_io/`, `logs/` của UID trong image ứng dụng. |
| Ứng dụng tạm báo `unhealthy` khi đọc trọng số | Dùng `btc logs -f pc-taarag-app` để theo dõi việc kiểm tra SHA-256 và đếm tham số. Khi tới `[ENTRYPOINT 5/5]`, nhấn Ctrl+C để thoát phần xem log, rồi kiểm tra lại `btc ps` và `healthcheck.py` ở bước 4. |
| Hết VRAM hoặc có fallback | Xem `btc logs --tail 100 local-llm-server pc-taarag-app`, `nvidia-smi` và `cat .env.hw`. Dừng phiên demo nếu đang chạy và thử lại bước 4. |
