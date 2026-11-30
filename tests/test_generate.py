"""Offline tests for the generate command, against a local fake chat-completions server."""

import json
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from household_bench_eval.cli import main
from household_bench_eval.generate import (
    FatalRequestError,
    GenerationSettings,
    build_request_body,
    generate,
)
from household_bench_eval.scorer import score_task_files

TASK = "cons_cex_total"


class FakeChatServer:
    """Answers by the user message: "ok:<text>", "truncate", "flaky", "bad", "flagged", "denied"."""

    def __init__(self):
        self.bodies = []
        self.headers = []
        self.calls = Counter()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.bodies.append(body)
                server.headers.append(dict(self.headers))
                user = body["messages"][-1]["content"]
                server.calls[user] += 1
                if user == "denied":
                    return self._send(401, {"error": {"message": "invalid key"}})
                if user == "flagged":
                    return self._send(403, {"error": {"message": "flagged by moderation"}})
                if user == "bad":
                    return self._send(400, {"error": {"message": "bad request"}})
                if user == "flaky" and server.calls[user] == 1:
                    return self._send(429, {"error": {"message": "slow down"}}, retry_after="0")
                if user == "truncate":
                    choice = {"message": {"content": None}, "finish_reason": "length"}
                else:
                    answer = user.removeprefix("ok:") if user.startswith("ok:") else "[1, 2, 3]"
                    choice = {"message": {"content": answer}, "finish_reason": "stop"}
                usage = {"prompt_tokens": 10, "completion_tokens": 4, "cost": 0.0001}
                self._send(
                    200,
                    {
                        "model": body["model"],
                        "provider": "Fake",
                        "choices": [choice],
                        "usage": usage,
                    },
                )

            def _send(self, code, payload, retry_after=None):
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if retry_after is not None:
                    self.send_header("Retry-After", retry_after)
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    fake = FakeChatServer()
    yield fake
    fake.close()


def _settings(server, **overrides):
    values = dict(
        model="test/model", api_base=server.url, api_key="sk-test", retry_sleep=0.0, concurrency=2
    )
    values.update(overrides)
    return GenerationSettings(**values)


def _prompts(tmp_path, users):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    rows = [
        {
            "id": f"h{i}",
            "time": "2020-01-01",
            "system": "You predict household spending.",
            "user": user,
            "assistant": "[1, 2, 3]",
            "naive_baseline": "[0, 1, 2]",
        }
        for i, user in enumerate(users)
    ]
    (prompts / f"{TASK}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return prompts


def _written(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_request_body_carries_messages_and_settings():
    settings = GenerationSettings(
        model="m",
        max_tokens=100,
        temperature=1.0,
        reasoning_effort="medium",
        provider=("google-vertex",),
    )
    body = build_request_body(settings, {"system": "S", "user": "U"})
    assert body == {
        "model": "m",
        "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
        "max_tokens": 100,
        "temperature": 1.0,
        "reasoning": {"effort": "medium"},
        "provider": {"only": ["google-vertex"], "allow_fallbacks": False},
    }


def test_request_body_leaves_unset_settings_to_the_provider():
    body = build_request_body(GenerationSettings(model="m"), {"system": "", "user": "U"})
    assert body == {
        "model": "m",
        "messages": [{"role": "user", "content": "U"}],
        "max_tokens": 8192,
    }


def test_writes_prediction_rows_that_the_scorer_reads(server, tmp_path):
    prompts = _prompts(tmp_path, ["ok:[2, 2, 4]", "ok:[1, 2, 3]"])
    out = tmp_path / "pred"

    reports = generate(_settings(server), prompts, out, log=lambda _: None)

    assert [(r.written, r.failed) for r in reports] == [(2, 0)]
    rows = _written(out / f"{TASK}.jsonl")
    assert {row["id"] for row in rows} == {"h0", "h1"}
    assert rows[0]["usage"]["cost"] == 0.0001 and rows[0]["provider"] == "Fake"
    assert server.headers[0]["Authorization"] == "Bearer sk-test"
    result = score_task_files(TASK, prompts / f"{TASK}.jsonl", out / f"{TASK}.jsonl")
    assert result["num_valid"] == 2 and result["coverage_rate"] == 1.0


def test_rerun_sends_only_missing_rows(server, tmp_path):
    prompts = _prompts(tmp_path, ["ok:[2, 2, 4]", "ok:[1, 2, 3]", "ok:[3, 3, 3]"])
    out = tmp_path / "pred"
    generate(_settings(server), prompts, out, max_rows_per_task=2, log=lambda _: None)
    assert len(server.bodies) == 2

    reports = generate(_settings(server), prompts, out, log=lambda _: None)

    assert (reports[0].skipped, reports[0].written) == (2, 1)
    assert len(server.bodies) == 3
    assert len(_written(out / f"{TASK}.jsonl")) == 3


def test_rerun_drops_a_line_cut_short_by_an_interrupted_run(server, tmp_path):
    prompts = _prompts(tmp_path, ["ok:[2, 2, 4]", "ok:[1, 2, 3]"])
    out = tmp_path / "pred"
    generate(_settings(server), prompts, out, max_rows_per_task=1, log=lambda _: None)
    path = out / f"{TASK}.jsonl"
    path.write_text(path.read_text() + '{"id": "h1", "time": "2020-')

    generate(_settings(server), prompts, out, log=lambda _: None)

    assert sorted(row["id"] for row in _written(path)) == ["h0", "h1"]


def test_answer_cut_off_at_the_token_limit_is_written_once_not_retried(server, tmp_path):
    prompts = _prompts(tmp_path, ["truncate"])
    out = tmp_path / "pred"

    report = generate(_settings(server), prompts, out, log=lambda _: None)[0]
    generate(_settings(server), prompts, out, log=lambda _: None)

    assert server.calls["truncate"] == 1
    assert report.recorded_errors == 1
    (row,) = _written(out / f"{TASK}.jsonl")
    assert row["prediction"] == "" and row["error"].startswith("truncated")
    result = score_task_files(TASK, prompts / f"{TASK}.jsonl", out / f"{TASK}.jsonl")
    assert result["num_valid"] == 0 and result["num_invalid"] == 1


def test_rate_limit_is_retried(server, tmp_path):
    prompts = _prompts(tmp_path, ["flaky"])
    report = generate(_settings(server), prompts, tmp_path / "pred", log=lambda _: None)[0]
    assert server.calls["flaky"] == 2
    assert (report.written, report.failed) == (1, 0)


def test_bad_request_fails_the_row_without_retry_and_leaves_it_for_the_next_run(server, tmp_path):
    prompts = _prompts(tmp_path, ["bad", "ok:[1, 2, 3]"])
    out = tmp_path / "pred"

    report = generate(_settings(server), prompts, out, log=lambda _: None)[0]

    assert server.calls["bad"] == 1
    assert (report.written, report.failed) == (1, 1)
    assert [row["id"] for row in _written(out / f"{TASK}.jsonl")] == ["h1"]


def test_invalid_key_stops_the_run(server, tmp_path):
    prompts = _prompts(tmp_path, ["denied"] * 3)
    with pytest.raises(FatalRequestError, match="HTTP 401"):
        generate(_settings(server, concurrency=1), prompts, tmp_path / "pred", log=lambda _: None)
    assert server.calls["denied"] == 1


def test_cli_generate_then_score(server, tmp_path, monkeypatch, capsys):
    prompts = _prompts(tmp_path, ["ok:[2, 2, 4]"])
    out = tmp_path / "pred"
    monkeypatch.setenv("TEST_KEY", "sk-cli")

    code = main(
        [
            "generate",
            "--model",
            "test/model",
            "--prompts-dir",
            str(prompts),
            "--output-dir",
            str(out),
            "--api-base",
            server.url,
            "--api-key-env",
            "TEST_KEY",
            "--reasoning-effort",
            "low",
            "--temperature",
            "1.0",
        ]
    )

    assert code == 0
    assert server.bodies[0]["reasoning"] == {"effort": "low"}
    assert server.bodies[0]["temperature"] == 1.0
    assert server.headers[0]["Authorization"] == "Bearer sk-cli"
    assert f"{TASK}: 1 prompts" in capsys.readouterr().out


def test_cli_requires_a_key_for_openrouter(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    prompts = _prompts(tmp_path, ["ok:[1, 2, 3]"])
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        main(["generate", "--model", "m", "--prompts-dir", str(prompts), "--output-dir", "x"])


def test_rerun_reads_answers_with_unicode_line_separators(server, tmp_path):
    prompts = _prompts(tmp_path, ["ok:[1, 2, 3]\u2028note", "ok:[2, 2, 4]"])
    out = tmp_path / "pred"
    generate(_settings(server), prompts, out, max_rows_per_task=1, log=lambda _: None)

    report = generate(_settings(server), prompts, out, log=lambda _: None)[0]

    assert (report.skipped, report.written) == (1, 1)
    assert _written(out / f"{TASK}.jsonl")[0]["prediction"] == "[1, 2, 3]\u2028note"


def test_a_prompt_flagged_by_moderation_fails_only_its_row(server, tmp_path):
    prompts = _prompts(tmp_path, ["flagged", "ok:[1, 2, 3]"])
    report = generate(_settings(server), prompts, tmp_path / "pred", log=lambda _: None)[0]
    assert server.calls["flagged"] == 1
    assert (report.written, report.failed) == (1, 1)


def test_openrouter_key_is_not_sent_to_another_server(server, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-openrouter")
    prompts = _prompts(tmp_path, ["ok:[1, 2, 3]"])
    args = ["generate", "--model", "m", "--prompts-dir", str(prompts)]
    assert main(args + ["--output-dir", str(tmp_path / "pred"), "--api-base", server.url]) == 0
    assert "Authorization" not in server.headers[0]
