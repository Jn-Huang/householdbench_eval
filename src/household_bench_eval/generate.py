"""Query a chat model on HouseholdBench prompts and write prediction files.

Sends each prompt record's `system` and `user` messages to an OpenAI-compatible
chat-completions endpoint and writes one prediction row per record, in the format
the scorer reads. The default endpoint is OpenRouter; `api_base` points the same
code at any OpenAI-compatible server, such as a local vLLM.

Three rules keep a long run from paying twice:

- Rows already in the output file are skipped, so a rerun sends only what is missing.
- Rate limits, server errors and dropped connections are retried with backoff.
- A billed answer that a retry would not fix (cut off at the token limit before any
  answer text, or withheld by a content filter) is written once with an `error`
  field. The scorer counts it as an invalid response.

A request that still fails after its retries is not written, so the next run retries it.
Only the Python standard library is used.
"""

from __future__ import annotations

import dataclasses
import http.client
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from household_bench_eval.io import load_jsonl
from household_bench_eval.tasks import ALL_TASKS

OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"

# Retried with backoff. Any other 4xx fails the row without a retry (OpenRouter
# answers 403 for a single prompt its moderation flags), except the codes below,
# which mean every request will fail the same way: bad key, no credit, unknown model.
RETRYABLE_HTTP = {408, 409, 425, 429, 500, 502, 503, 504}
FATAL_HTTP = {401, 402, 404}
TRUNCATED_FINISH = {"length", "max_tokens", "MAX_TOKENS"}
FILTERED_FINISH = {"content_filter", "SAFETY", "PROHIBITED_CONTENT"}


@dataclasses.dataclass(frozen=True)
class GenerationSettings:
    model: str
    api_base: str = OPENROUTER_API_BASE
    api_key: str | None = None
    max_tokens: int = 8192
    temperature: float | None = None
    reasoning_effort: str | None = None
    provider: tuple[str, ...] = ()
    timeout: float = 600.0
    retries: int = 5
    retry_sleep: float = 2.0
    concurrency: int = 8


class RecordedResponse(Exception):
    """A billed response with no usable answer that a retry would not change."""

    def __init__(self, message: str, payload: dict[str, Any]):
        super().__init__(message)
        self.payload = payload


class FatalRequestError(RuntimeError):
    """An error every request would hit (bad key, no credit, unknown model)."""


def build_request_body(settings: GenerationSettings, record: dict[str, Any]) -> dict[str, Any]:
    """The chat-completions body for one prompt record.

    OpenRouter takes `max_tokens` for every model and maps it to each provider's own
    field. Reasoning effort goes in its unified `reasoning` object. A provider pin
    is sent with fallbacks off, so every row of a run is served by the same provider.
    """
    messages = []
    if record.get("system"):
        messages.append({"role": "system", "content": record["system"]})
    messages.append({"role": "user", "content": record.get("user", "")})
    body: dict[str, Any] = {
        "model": settings.model,
        "messages": messages,
        "max_tokens": settings.max_tokens,
    }
    if settings.temperature is not None:
        body["temperature"] = settings.temperature
    if settings.reasoning_effort is not None:
        body["reasoning"] = {"effort": settings.reasoning_effort}
    if settings.provider:
        body["provider"] = {"only": list(settings.provider), "allow_fallbacks": False}
    return body


def extract_answer(payload: dict[str, Any]) -> tuple[str, str | None]:
    """Answer text and finish reason from a chat-completions response.

    Raises RecordedResponse for an empty answer that a retry would not fix, and
    ValueError (retried) for an error object or an empty answer of unknown cause.
    """
    if "choices" not in payload:
        raise ValueError(f"no choices in response: {payload.get('error', payload)}")
    choice = payload["choices"][0]
    content = (choice.get("message") or {}).get("content")
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    content = content or ""
    finish = choice.get("finish_reason") or choice.get("native_finish_reason")
    if not content.strip():
        if finish in TRUNCATED_FINISH:
            raise RecordedResponse(f"truncated: no answer text, finish_reason={finish!r}", payload)
        if finish in FILTERED_FINISH:
            raise RecordedResponse(
                f"content_filter: no answer text, finish_reason={finish!r}", payload
            )
        raise ValueError(f"empty answer, finish_reason={finish!r}")
    return content, finish


def _retry_delay(settings: GenerationSettings, exc: BaseException, attempt: int) -> float:
    if isinstance(exc, urllib.error.HTTPError) and exc.headers:
        retry_after = exc.headers.get("Retry-After")
        if retry_after:
            try:
                return min(float(retry_after), 120.0)
            except ValueError:
                pass
    return min(settings.retry_sleep * 2 ** (attempt - 1), 120.0) * (0.5 + random.random())


def _prediction_row(
    record: dict[str, Any], content: str, payload: dict[str, Any], error: str | None
) -> dict[str, Any]:
    row = {key: record[key] for key in ("example_id", "id", "time") if key in record}
    row["prediction"] = content
    if error:
        row["error"] = error
    choices = payload.get("choices") or [{}]
    finish = choices[0].get("finish_reason") or choices[0].get("native_finish_reason")
    if finish:
        row["finish_reason"] = finish
    for key in ("model", "provider", "usage"):
        if payload.get(key):
            row[key] = payload[key]
    return row


def query_record(settings: GenerationSettings, record: dict[str, Any]) -> dict[str, Any]:
    """One prediction row for one prompt record, retrying transient failures."""
    headers = {"Content-Type": "application/json"}
    if settings.api_key:
        headers["Authorization"] = f"Bearer {settings.api_key}"
    request = urllib.request.Request(
        settings.api_base.rstrip("/") + "/chat/completions",
        data=json.dumps(build_request_body(settings, record)).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    last_error = "no attempt made"
    for attempt in range(1, settings.retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=settings.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            content, _ = extract_answer(payload)
            return _prediction_row(record, content, payload, None)
        except RecordedResponse as exc:
            return _prediction_row(record, "", exc.payload, str(exc))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300] if exc.fp else ""
            last_error = f"HTTP {exc.code}: {detail}"
            if exc.code in FATAL_HTTP:
                raise FatalRequestError(last_error) from exc
            if exc.code not in RETRYABLE_HTTP:
                break
            delay = _retry_delay(settings, exc, attempt)
        # OSError covers URLError, timeouts, dropped connections and TLS errors.
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            delay = _retry_delay(settings, exc, attempt)
        if attempt < settings.retries:
            time.sleep(delay)
    raise RuntimeError(last_error)


def record_key(record: dict[str, Any]) -> str:
    """How a prompt record and its prediction row are matched (the scorer's key)."""
    if record.get("example_id") is not None:
        return str(record["example_id"])
    return f"{record.get('id')}@{record.get('time')}"


def _done_keys(path: Path) -> set[str]:
    """Keys already written. A last line cut short by an interrupted run is dropped."""
    if not path.exists():
        return set()
    # Split on newlines only, as the scorer does; rows are written ASCII-escaped, so no
    # other line-break character can occur inside a row.
    lines = path.read_text(encoding="utf-8").split("\n")
    keys, kept = set(), []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines):
                break
            raise ValueError(f"{path}:{number}: invalid JSONL row") from None
        keys.add(record_key(row))
        kept.append(line)
    if len(kept) != sum(1 for line in lines if line.strip()):
        partial = path.with_name(path.name + ".partial")
        partial.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
        os.replace(partial, path)
    return keys


@dataclasses.dataclass
class TaskReport:
    task: str
    records: int
    skipped: int = 0
    written: int = 0
    recorded_errors: int = 0
    failed: int = 0


def generate_task(
    settings: GenerationSettings,
    prompt_path: Path,
    output_path: Path,
    max_rows: int | None = None,
    query: Callable[[GenerationSettings, dict[str, Any]], dict[str, Any]] = query_record,
) -> TaskReport:
    """Query every record of one prompt file not yet in the output file."""
    records = load_jsonl(prompt_path)
    if max_rows is not None:
        records = records[:max_rows]
    report = TaskReport(task=prompt_path.stem, records=len(records))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done_keys(output_path)
    todo = [record for record in records if record_key(record) not in done]
    report.skipped = len(records) - len(todo)
    if not todo:
        return report

    lock = threading.Lock()
    stop = threading.Event()

    def work(record: dict[str, Any]) -> None:
        if stop.is_set():
            return
        try:
            row = query(settings, record)
        except FatalRequestError:
            stop.set()
            raise
        except RuntimeError:
            with lock:
                report.failed += 1
            return
        with lock, output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
            report.written += 1
            report.recorded_errors += bool(row.get("error"))

    pool = ThreadPoolExecutor(max_workers=max(1, settings.concurrency))
    try:
        futures = [pool.submit(work, record) for record in todo]
        finished, _ = wait(futures, return_when=FIRST_EXCEPTION)
        for future in finished:
            if future.exception() is not None:
                raise future.exception()
    except BaseException:
        # A fatal API error or Ctrl-C: send nothing more. Requests already in flight
        # still write their rows.
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    return report


def generate(
    settings: GenerationSettings,
    prompts_dir: str | Path,
    output_dir: str | Path,
    tasks: list[str] | None = None,
    max_rows_per_task: int | None = None,
    log: Callable[[str], None] = print,
) -> list[TaskReport]:
    """Query every task's prompt file in `prompts_dir` into `output_dir/<task>.jsonl`."""
    prompts_dir, output_dir = Path(prompts_dir), Path(output_dir)
    if tasks is None:
        tasks = [task for task in ALL_TASKS if (prompts_dir / f"{task}.jsonl").exists()]
        if not tasks:
            raise FileNotFoundError(f"No task prompt files (<task>.jsonl) in {prompts_dir}")
    reports = []
    for task in tasks:
        if task not in ALL_TASKS:
            raise ValueError(f"Unknown task {task!r}")
        report = generate_task(
            settings,
            prompts_dir / f"{task}.jsonl",
            output_dir / f"{task}.jsonl",
            max_rows=max_rows_per_task,
        )
        log(
            f"{task}: {report.records} prompts, {report.skipped} already done, "
            f"{report.written} written ({report.recorded_errors} without an answer), "
            f"{report.failed} failed"
        )
        reports.append(report)
    return reports


def resolve_api_key(api_base: str, key_env: str | None) -> str | None:
    """The API key to send, read from the environment.

    OpenRouter's key is read only for OpenRouter, so it is never sent to another
    server. For another server, name the variable with `key_env`, or send no key.
    """
    if key_env is None:
        if api_base.rstrip("/") != OPENROUTER_API_BASE:
            return None
        key_env = "OPENROUTER_API_KEY"
    key = os.environ.get(key_env)
    if not key:
        raise SystemExit(f"Set {key_env} to your API key.")
    return key
