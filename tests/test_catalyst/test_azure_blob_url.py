import asyncio
from unittest.mock import MagicMock, patch

import pytest
from ragaai_catalyst.tracers.agentic_tracing.upload.upload_agentic_traces import (
    UploadAgenticTraces,
)
from ragaai_catalyst.tracers.agentic_tracing.upload.upload_code import (
    _put_zip_presigned_url,
)
from ragaai_catalyst.tracers.exporters.raga_exporter import RagaExporter
from ragaai_catalyst.tracers.llamaindex_callback import LlamaIndexTracer
from ragaai_catalyst.tracers.upload_traces import UploadTraces
from ragaai_catalyst.tracers.utils.utils import is_azure_blob_url

SPOOFED_URLS = [
    "https://evil.example.com/blob.core.windows.net/container/file.json",
    "https://evil.example.com/upload?target=blob.core.windows.net",
    "https://account.blob.core.windows.net.evil.example.com/container/file.json",
    "https://notblob.core.windows.net/container/file.json",
]

VALID_AZURE_URLS = [
    "https://myaccount.blob.core.windows.net/container/file.json?sig=abc",
    "https://MYACCOUNT.BLOB.CORE.WINDOWS.NET:443/container/file.json",
    "https://blob.core.windows.net/container/file.json",
]


def _make_mock_response(status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    return resp


@pytest.mark.parametrize("url", SPOOFED_URLS)
def test_upload_traces_ignores_spoofed_azure_url(tmp_path, url):
    trace_file = tmp_path / "trace.json"
    trace_file.write_text('{"trace": 1}')
    uploader = UploadTraces(
        json_file_path=str(trace_file),
        project_name="proj",
        project_id="1",
        dataset_name="ds",
        user_detail={},
        base_url="https://catalyst.example.com/api",
    )
    with patch(
        "ragaai_catalyst.tracers.upload_traces.requests.request",
        return_value=_make_mock_response(),
    ) as mock_req:
        uploader._put_presigned_url(url, str(trace_file))
        headers = mock_req.call_args.kwargs["headers"]
        assert "x-ms-blob-type" not in headers


@pytest.mark.parametrize("url", VALID_AZURE_URLS)
def test_upload_traces_sets_azure_header_for_valid_host(tmp_path, url):
    trace_file = tmp_path / "trace.json"
    trace_file.write_text('{"trace": 1}')
    uploader = UploadTraces(
        json_file_path=str(trace_file),
        project_name="proj",
        project_id="1",
        dataset_name="ds",
        user_detail={},
        base_url="https://catalyst.example.com/api",
    )
    with patch(
        "ragaai_catalyst.tracers.upload_traces.requests.request",
        return_value=_make_mock_response(),
    ) as mock_req:
        uploader._put_presigned_url(url, str(trace_file))
        headers = mock_req.call_args.kwargs["headers"]
        assert headers.get("x-ms-blob-type") == "BlockBlob"


@pytest.mark.parametrize("url", SPOOFED_URLS)
def test_upload_agentic_traces_ignores_spoofed_azure_url(tmp_path, url):
    trace_file = tmp_path / "trace.json"
    trace_file.write_text('{"trace": 1}')
    uploader = UploadAgenticTraces(
        json_file_path=str(trace_file),
        project_name="proj",
        project_id="1",
        dataset_name="ds",
        user_detail={},
        base_url="https://catalyst.example.com/api",
    )
    with patch(
        "ragaai_catalyst.tracers.agentic_tracing.upload.upload_agentic_traces.requests.request",
        return_value=_make_mock_response(),
    ) as mock_req:
        uploader._put_presigned_url(url, str(trace_file))
        headers = mock_req.call_args.kwargs["headers"]
        assert "x-ms-blob-type" not in headers


@pytest.mark.parametrize("url", SPOOFED_URLS)
def test_upload_code_ignores_spoofed_azure_url(tmp_path, url):
    zip_file = tmp_path / "code.zip"
    zip_file.write_bytes(b"PK\x03\x04")
    with patch(
        "ragaai_catalyst.tracers.agentic_tracing.upload.upload_code.requests.request",
        return_value=_make_mock_response(),
    ) as mock_req:
        _put_zip_presigned_url("proj", url, str(zip_file))
        headers = mock_req.call_args.kwargs["headers"]
        assert "x-ms-blob-type" not in headers


@pytest.mark.parametrize("url", SPOOFED_URLS)
def test_llamaindex_tracer_ignores_spoofed_azure_url(tmp_path, url):
    trace_file = tmp_path / "trace.json"
    trace_file.write_text('{"trace": 1}')
    tracer = LlamaIndexTracer.__new__(LlamaIndexTracer)
    tracer.timeout = 10
    with patch(
        "ragaai_catalyst.tracers.llamaindex_callback.requests.request",
        return_value=_make_mock_response(),
    ) as mock_req:
        tracer._put_presigned_url(url, str(trace_file))
        headers = mock_req.call_args.kwargs["headers"]
        assert "x-ms-blob-type" not in headers


@pytest.mark.parametrize("url", SPOOFED_URLS)
def test_raga_exporter_ignores_spoofed_azure_url(tmp_path, url):
    trace_file = tmp_path / "trace.json"
    trace_file.write_text('{"trace": 1}')

    exporter = RagaExporter.__new__(RagaExporter)

    async def noop_checker(response, ctx):
        return None

    exporter.response_checker_async = noop_checker

    captured_headers = {}

    class DummyResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class DummySession:
        def put(self, req_url, headers=None, data=None, timeout=None):
            captured_headers.update(headers or {})
            return DummyResponse()

    asyncio.run(exporter.upload_file(DummySession(), url, str(trace_file)))
    assert "x-ms-blob-type" not in captured_headers


@pytest.mark.parametrize("url", VALID_AZURE_URLS)
def test_is_azure_blob_url_accepts_valid_hosts(url):
    assert is_azure_blob_url(url) is True


@pytest.mark.parametrize(
    "url",
    SPOOFED_URLS + ["", "not-a-url", "https://s3.amazonaws.com/bucket/key", None],
)
def test_is_azure_blob_url_rejects_non_azure_hosts(url):
    assert is_azure_blob_url(url) is False
