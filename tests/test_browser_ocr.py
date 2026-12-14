"""Loopback checks for the offline browser OCR assets and parameter audit."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from unittest.mock import Mock

import pytest
from app.demo import server


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[HTTPConnection]:
    monkeypatch.setenv("PC_TAARAG_BTC_WEB", "1")
    status = Mock()
    status.get_status.return_value = {"offline_locked": True}
    with server.make_demo_server(
        service=Mock(),
        status_provider=status,
        host="127.0.0.1",
        port=0,
        manifest_path=tmp_path / "manifest.json",
    ) as web:
        thread = Thread(target=web.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        conn = HTTPConnection("127.0.0.1", web.server_port, timeout=5)
        try:
            yield conn
        finally:
            conn.close()
            web.shutdown()
            thread.join(timeout=2)


def test_browser_ocr_policy(client: HTTPConnection) -> None:
    client.request("GET", "/")
    response = client.getresponse()
    html = response.read().decode()
    csp = response.headers["Content-Security-Policy"]
    assert "worker-src 'self'" in csp and "unsafe-eval" not in csp
    assert "display-capture=(self)" in response.headers["Permissions-Policy"]
    assert "/assets/ocr/ocr.js" in html and "Setup.ps1" not in html
    client.request("GET", "/assets/app.js")
    assert b"pc-taarag-ocr://" not in client.getresponse().read()
    client.request("GET", "/assets/ocr/recognizer.worker.js")
    response = client.getresponse()
    policy = response.headers["Content-Security-Policy"]
    assert "'wasm-unsafe-eval'" in policy and "connect-src 'self'" in policy
    assert b"vie.traineddata" in response.read()


@pytest.mark.parametrize(
    ("name", "mime"),
    [
        ("ocr.js", "text/javascript"),
        ("recognition.js", "text/javascript"),
        ("tesseract-core-simd-lstm.js", "text/javascript"),
        ("tesseract-core-simd-lstm.wasm", "application/wasm"),
        ("vie.traineddata", "application/octet-stream"),
    ],
)
def test_browser_assets(client: HTTPConnection, name: str, mime: str) -> None:
    client.request("GET", f"/assets/ocr/{name}")
    response = client.getresponse()
    assert response.status == 200 and response.headers.get_content_type() == mime
    content = response.read()
    assert content == (server.WEB_DIR / "ocr" / name).read_bytes()
    if name.startswith("tesseract-") or name == "vie.traineddata":
        assert hashlib.sha256(content).hexdigest() == server.OCR_SHA256[f"ocr/{name}"]


def test_ocr_rejects_unlisted_or_corrupt_assets(
    client: HTTPConnection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("../app.js", "not-listed.js", ".gitattributes"):
        client.request("GET", f"/assets/ocr/{name}")
        response = client.getresponse()
        assert response.status == 404
        response.read()
    monkeypatch.setitem(server.OCR_SHA256, "ocr/vie.traineddata", "0" * 64)
    client.request("GET", "/assets/ocr/vie.traineddata")
    response = client.getresponse()
    assert response.status == 500 and b"integrity" in response.read()


@pytest.mark.parametrize("include_desktop", [False, True])
def test_audit_includes_vietnamese_ocr_once(
    client: HTTPConnection,
    tmp_path: Path,
    include_desktop: bool,
) -> None:
    entries = [
        {
            "component": "stack",
            "estimated_raw_stored_parameters": 5_157_978_625,
            "is_neural": True,
            "license": "Apache-2.0",
            "verification_status": "VERIFIED_LOCAL",
        }
    ]
    if include_desktop:
        entries.append(
            {
                "component": "desktop_ocr",
                "revision": server.OCR_SHA256["ocr/vie.traineddata"],
                "is_neural": True,
                "estimated_raw_stored_parameters": 418_314,
            }
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"components": entries}), encoding="utf-8")
    client.request("GET", "/api/demo/audit")
    audit = json.loads(client.getresponse().read())
    assert audit["passed"] and audit["total_params_exact"] == 5_158_396_939
    assert [m["params_exact"] for m in audit["models"]] == [5_157_978_625, 418_314]
    assert server._read_manifest_param_summary(manifest)["verified_raw_parameters"] == 5_158_396_939


def test_competition_web_allows_active_profile_and_blocks_others(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PC_TAARAG_BTC_WEB", "1")
    status = Mock()
    status.get_status.return_value = {"offline_locked": True}
    service = Mock()
    service.run_id = "test-run"
    service.predict_with_trace_id.return_value = (
        200,
        {"question_id": "q-1", "answer": "A"},
        "trace-1",
    )
    router = Mock()
    router.active_profile_id = "adaptive_fast_path_additive"
    router.prepare_request.return_value = "adaptive_fast_path_additive"
    router.bind_trace_id.return_value = "adaptive_fast_path_additive"

    with server.make_demo_server(
        service=service,
        status_provider=status,
        host="127.0.0.1",
        port=0,
        manifest_path=tmp_path / "manifest.json",
        pipeline_router=router,
    ) as web:
        thread = Thread(target=web.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            body = json.dumps(
                {
                    "question_id": "q-1",
                    "question_text": "RS-485 dùng tín hiệu gì?",
                    "question_type": "single_choice",
                    "options": {"A": "Vi sai", "B": "Đơn cực"},
                }
            )
            for headers, expected_status in (
                ({"Content-Type": "application/json", "X-PC-TAARAG-Profile-Id": "adaptive_fast_path_additive"}, 200),
                ({"Content-Type": "application/json", "X-PC-TAARAG-Profile-Id": "ADAPTIVE_FAST_PATH_ADDITIVE"}, 200),
                ({"Content-Type": "application/json"}, 200),
                ({"Content-Type": "application/json", "X-PC-TAARAG-Profile-Id": "adaptive_fast_path_off"}, 403),
            ):
                conn = HTTPConnection("127.0.0.1", web.server_port, timeout=5)
                try:
                    conn.request("POST", "/predict", body=body, headers=headers)
                    resp = conn.getresponse()
                    resp.read()
                    assert resp.status == expected_status
                finally:
                    conn.close()

            conn = HTTPConnection("127.0.0.1", web.server_port, timeout=5)
            try:
                conn.request(
                    "POST",
                    "/api/demo/config",
                    body=json.dumps({"profile_id": "adaptive_fast_path_off"}),
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                resp.read()
                assert resp.status == 403
            finally:
                conn.close()
        finally:
            web.shutdown()
            thread.join(timeout=2)
