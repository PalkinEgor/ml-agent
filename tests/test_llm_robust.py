"""The LLM client against servers that reject things (organizers' checklist: API errors, empty replies)."""

import json

import httpx
import pandas as pd
import pytest

from mlz_data import verify_submission
from mlz_llm import LLM, LLMError
from mlz_research import _same_code


def _reply(content="OK"):
    return {
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _llm(tmp_path, handler, base="http://srv/v1", model="qwen-test", max_tokens=16000):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return LLM(api_key="k", model=model, base_url=base, timeout_sec=10, max_tokens=max_tokens, max_calls=50,
               temperature=0.2, log_dir=tmp_path / "llm", reasoning_effort="low", http_client=client)


def test_reasoning_param_rejected_with_422_is_dropped_for_good(tmp_path):
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append("reasoning_effort" in body)
        if "reasoning_effort" in body:
            return httpx.Response(422, json={"error": {"message": "unknown field reasoning_effort"}})
        return httpx.Response(200, json=_reply())

    llm = _llm(tmp_path, handler)
    assert llm.chat("hi", agent="a") == "OK"
    assert llm.chat("hi", agent="b") == "OK"
    assert seen == [True, False, False]


def test_too_large_max_tokens_is_reduced(tmp_path):
    def handler(request):
        if json.loads(request.content)["max_tokens"] > 8192:
            return httpx.Response(400, json={"error": {"message": "max_tokens must be <= 8192"}})
        return httpx.Response(200, json=_reply())

    llm = _llm(tmp_path, handler)
    assert llm.chat("hi", agent="a") == "OK"
    assert llm.max_tokens == 8000


def test_probe_adds_v1_and_picks_a_model(tmp_path):
    def handler(request):
        path = request.url.path
        if path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": "Qwen3.8-27B", "object": "model", "created": 0, "owned_by": "x"}]})
        if path != "/v1/chat/completions":
            return httpx.Response(404, json={"error": {"message": "not found"}})
        if json.loads(request.content)["model"] != "Qwen3.8-27B":
            return httpx.Response(404, json={"error": {"message": "model not found"}})
        return httpx.Response(200, json=_reply())

    llm = _llm(tmp_path, handler, base="http://srv", model="")
    assert llm.probe() is None
    assert str(llm.client.base_url).rstrip("/").endswith("/v1") and llm.model == "Qwen3.8-27B"


def test_dead_endpoint_is_switched_off_without_more_requests(tmp_path):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    llm = _llm(tmp_path, handler)
    assert llm.probe() is not None
    before = len(calls)
    with pytest.raises(LLMError, match="switched off"):
        llm.chat("hi", agent="later")
    assert len(calls) == before


def test_reply_without_choices_is_an_error_not_a_crash(tmp_path):
    def handler(request):
        return httpx.Response(200, json=_reply() | {"choices": []})

    with pytest.raises(LLMError, match="without choices"):
        _llm(tmp_path, handler).chat("hi", agent="a")


def test_verify_submission(tmp_path):
    test = pd.DataFrame({"id": [1, 2, 3], "x": [0, 1, 2]})
    test.to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"id": [1], "x": [0], "y": [1]}).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"id": [1, 2, 3], "y": [0, 0, 0]}).to_csv(tmp_path / "sample_submission.csv", index=False)
    (tmp_path / "task.md").write_text("task", encoding="utf-8")
    md = tmp_path / "task.md"
    assert "missing" in verify_submission(md)
    pd.DataFrame({"id": [1, 2, 3], "y": [5, 6, 7]}).to_csv(tmp_path / "submission.csv", index=False)
    assert verify_submission(md) is None
    pd.DataFrame({"id": [3, 2, 1], "y": [5, 6, 7]}).to_csv(tmp_path / "submission.csv", index=False)
    assert "order" in verify_submission(md)
    pd.DataFrame({"id": [1, 2], "y": [5, 6]}).to_csv(tmp_path / "submission.csv", index=False)
    assert "rows" in verify_submission(md)


def test_same_code_ignores_comments_and_blank_lines():
    assert _same_code("import os\n\n# note\nx = 1\n", "import os\nx = 1   \n")
    assert not _same_code("x = 1\n", "x = 2\n")
