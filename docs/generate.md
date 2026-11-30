# Querying a model

`household-bench-eval generate` sends each prompt's `system` and `user` messages to a chat
model and writes the prediction files that `score` and `run-experiment` read. It uses
[OpenRouter](https://openrouter.ai) by default. Set `OPENROUTER_API_KEY` and run it once per split:

```bash
uv run household-bench-eval generate \
  --model google/gemini-4-carbon \
  --prompts-dir data/householdbench_evalsample/pre_cutoff \
  --output-dir predictions/my_model/pre_cutoff
```

Options:
- `--reasoning-effort`, `--temperature` and `--max-tokens` (default 8,192) set the request.
  Values you leave unset are left to the provider.
- `--provider` serves every row from the named providers.
- `--api-base` points the command at another OpenAI-compatible server, such as a local vLLM.
  Name that server's key variable with `--api-key-env`.
- `--max-rows-per-task 5` runs a cheap trial, so you can check the cost first.

How it behaves:
- A rerun sends only the rows not yet written.
- An empty answer is written once with an `error` field instead of being retried. This happens
  when the model reaches the token limit before writing any answer, or when a content filter
  blocks the answer.
- Each row records the token counts and cost that the API reports.
