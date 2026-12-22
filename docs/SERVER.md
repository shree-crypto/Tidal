# `tidal serve`

A local HTTP server on the engine. It binds to loopback only, because it has no authentication or
TLS; put a reverse proxy in front of it to serve other machines.

```sh
tidal serve --pack olmoe.tidal --port 8080 --slots 4 --ctx 4096 [run options]
curl -N localhost:8080/completion -d '{"prompt": "The capital of France is", "n_predict": 32, "stream": true}'
```

## How it works

One engine thread owns the model and `--slots` session slots (the same `sched::Engine` that
`tidal bench` uses). Connection threads parse and tokenize requests and put them on a queue of at
most `--queue` jobs; when the queue is full a request gets `503` with `Retry-After: 1`. The engine
admits a queued job into a free slot, prefills it on its own, then decodes all running jobs in
one batched pass per token (`Model::forward_batch`, continuous batching as in llama.cpp's server
and vLLM). Each job streams its tokens back over its own channel.

A job ends at an end-of-sequence token, a stop string, its token limit, the context limit, its
deadline, or when its client disconnects. Its slot's KV cache is then dropped, so nothing carries
over to the next request in that slot.

| Option | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | must be a loopback address |
| `--port` | `8080` | `0` picks a free port; the address is printed as `listening on http://...` |
| `--slots` | `4` | jobs decoded together |
| `--queue` | `16` | jobs waiting for a slot |
| `--ctx` | `4096` | context per slot, prompt plus output |
| `--max-tokens` | `512` | token limit when a request gives none |
| `--deadline-s` | `600` | longest a request may take, queue time included |
| `--mem-gb`, `--reserve-mb`, `--cache-mb` | | RAM budget, as for `tidal bench` |

All run options (`--mode`, `--budget-mb`, `--kv`, ...) apply to every request.

## `GET /health`

```json
{"status": "ok", "model": "olmoe", "slots": 4, "slots_busy": 1, "queued": 0, "connections": 2,
 "completed": 10, "cancelled": 1, "expired": 0, "rejected": 0,
 "prompt_tokens": 412, "generated_tokens": 2048}
```

## `POST /completion`

The request and reply follow llama.cpp's server, so its clients work unchanged.

| Field | Default | |
|---|---|---|
| `prompt` | required | a string, or an array of token ids |
| `n_predict` (or `max_tokens`) | `--max-tokens` | capped by the room left in the context |
| `stream` | `false` | server-sent events, one per new piece of text |
| `temperature` | `0` | `0` is greedy |
| `top_p` | `1` | nucleus sampling |
| `seed` | from the clock | |
| `stop` | none | a string or an array; the text before the first match is returned |
| `ignore_eos` | `false` | keep going past end-of-sequence tokens |
| `deadline_ms` | `--deadline-s` | the job ends with what it has when this passes |

The text is not tokenized with special tokens; put a BOS token in the prompt yourself if the
model needs one.

Plain reply:

```json
{"content": " Paris.", "stop": true, "stop_type": "stop", "tokens_predicted": 3,
 "tokens_evaluated": 6, "timings": {"queue_ms": 0.1, "prompt_n": 6, "prompt_ms": 80.2,
 "predicted_n": 3, "predicted_ms": 95.0, "predicted_per_second": 31.6}}
```

`stop_type` is `stop` (end-of-sequence token or stop string), `length`, `deadline`, `cancelled`
or `disconnected`. Streamed, each event is `data: {"content": "...", "tokens": [ids], "stop":
false}`, and the last event carries `"stop": true` with the same fields as the plain reply.
Text can lag tokens by a partial character or by a held-back piece that might begin a stop string.

Errors use OpenAI's shape: `{"error": {"code": 400, "message": "...", "type": "..."}}`. A job
whose deadline passes while it is still queued gets `504`.

## Limits

- One request per connection (every reply closes it); request bodies need `Content-Length`.
- Prefill is not split into chunks, so a long prompt holds up decoding for the other slots
  while it runs, and its job can only be cancelled after the prefill.
- A client that disconnects is noticed at its next token, or within 100 ms while it waits.
