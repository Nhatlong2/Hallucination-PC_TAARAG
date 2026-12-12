# Model-only image. Docker copies these two directories into empty named
# volumes on first creation. The trusted checksum list stays outside both.
FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
WORKDIR /
COPY frozen_models/Qwen3-4B-Instruct-2507-ft-v2/ /models/Qwen3-4B-Instruct-2507-ft-v2/
COPY frozen_models/bge-m3/ /models/bge-m3/
COPY frozen_models/bge-reranker-v2-m3/ /models/bge-reranker-v2-m3/
COPY frozen_models/parameter_manifest.json /models/
COPY data/frozen_index/ /data/index/
RUN --network=none set -eu; \
    (cd /models/Qwen3-4B-Instruct-2507-ft-v2 && sha256sum -c SHA256SUMS); \
    (cd /data/index && sha256sum -c SHA256SUMS); \
    python -c 'import json; m=json.load(open("/models/parameter_manifest.json")); print("\n".join(d+"  "+c["local_path"]+"/"+f for c in m["components"] if c["is_neural"] for f,d in c["expected_sha256"].items()))' > /expected.sha256; \
    sha256sum -c /expected.sha256; \
    find /models /data/index -type f -print0 | sort -z | xargs -0 sha256sum > /assets.sha256
USER 65534:65534
ENTRYPOINT ["sha256sum", "--strict", "--check", "/assets.sha256"]
