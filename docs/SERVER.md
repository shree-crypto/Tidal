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
| `--draft` | `0` | most tokens guessed ahead per pass and job, from the text so far; it stops by itself when it does not pay ([DESIGN.md](DESIGN.md#guessing-ahead---draft-n)) |
| `--ctx` | `4096` | context per slot, prompt plus output |
| `--max-tokens` | `512` | token limit when a request gives none |
| `--deadline-s` | `600` | longest a request may take, queue time included |
| `--mem-gb`, `--reserve-mb`, `--cache-mb` | | RAM budget, as for `tidal bench` |
| `--park-ttl-s` | `600` | a parked session unused this long is dropped |
| `--lending`, `--guard` | `on`, `0.25` | lend a parked session's KV RAM to the expert cache, as in `tidal bench` |
| `--restore`, `--restore-slots` | `off`, `256` | on resume, read the session's heaviest refinements back first (technique 7) |
| `--trim-to` | `0` (off) | when a chat outgrows the context, drop its oldest turns until this share of it is used (0.6 suggested) |
| `--ahead` | `on` | run what is known of a session's next prompt while its client is away |
| `--chat-template` | the pack's | a Jinja chat template file for `/v1/chat/completions` |
| `--alias` | pack folder name | the model id the OpenAI endpoints report |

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
| `session_id` | none | keep the KV cache for the next request with this id, see below |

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

## `POST /v1/chat/completions`

OpenAI's chat completions API, so OpenAI client libraries work with `base_url` set to
`http://127.0.0.1:8080/v1`.

```sh
curl -N localhost:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hi"}], "stream": true}'
```

The messages become a prompt through the model's own chat template: `chat_template.jinja` in the
pack, else `chat_template` in its `tokenizer_config.json` (`tidal pack` copies both from the
checkpoint), else `--chat-template FILE`. Templates render as in Hugging Face transformers'
`apply_chat_template`: the same Jinja settings, `raise_exception`, `strftime_now`, a `tojson` that
writes what Python's `json.dumps` writes, and `{% generation %}` blocks. The test
`real_templates_match_transformers` checks the Qwen3-MoE, Mixtral-Instruct and OLMoE-Instruct
templates against transformers' output, character for character.

| Field | Default | |
|---|---|---|
| `messages` | required | `content` may be a string or text parts |
| `max_completion_tokens` (or `max_tokens`) | `--max-tokens` | |
| `stream`, `stream_options.include_usage` | `false` | |
| `temperature` | `1` | as OpenAI |
| `top_p`, `seed`, `stop` | | as for `/completion` |
| `tools`, `tool_choice` | | tools are passed to the template; `tool_choice: "none"` leaves them out |
| `chat_template_kwargs` | | extra template variables, as in vLLM, for example `{"enable_thinking": false}` for Qwen3 |
| `deadline_ms`, `ignore_eos`, `session_id` | | as for `/completion` |

`n` must be 1; `model` is accepted and ignored. The reply has `choices[0].message`, `usage`
(with `prompt_tokens_details.cached_tokens`), and
`tidal_finish` with the engine's own reason (`deadline` shows as `length` in `finish_reason`).

Tool calls are read from the two common output formats: Hermes/Qwen
(`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`) and Mistral
(`[TOOL_CALLS] [{"name": ..., "arguments": {...}}]`). Found calls are returned as
`message.tool_calls` with ids `call_...` and `finish_reason: "tool_calls"`. When streaming with
tools, text that may start a tool call is held back; the calls come in one delta at the end.
Assistant `tool_calls` in the request may carry `arguments` as a JSON string, as OpenAI sends them;
it is parsed into an object for the template.

`GET /v1/models` lists the one model.

### Conversations longer than the context (`--trim-to 0.6`)

By default a conversation that does not fit is refused with `400`. With `--trim-to 0.6` the server
drops its oldest turns instead, and says how many messages it left out in
`usage.tidal_dropped_messages`. The client keeps sending the whole conversation.

- The system message and the first user message always stay. A cut falls before an assistant
  message, so a tool result never loses its call.
- A cut goes down to 60% of the room for the prompt (`--ctx` less `--max-tokens`, at most a
  quarter of `--ctx`), and then stays where it is until that room is full again. Dropping just
  enough on every turn, which many clients do, changes the start of the prompt each time, so the
  server has to read all of it again on every turn.
- What was dropped is gone for the model. Nothing is summarised.

## Sessions: pausing for tools, cancelling, retrying

An agent that calls a tool waits, then sends the next turn with the tool's result. Give its
requests a `session_id` and the server keeps the conversation's KV cache between turns:

1. When a request with a `session_id` ends, its slot is parked rather than reset. The engine
   pauses it (`sched::Engine::pause`): its KV cache is written to SSD once and, with
   `--lending on`, the RAM it held is lent to the expert cache while the agent waits. `GET
   /health` shows `sessions_parked`, `kv_spill_bytes` and `expert_cache_bytes`.
2. The next request with the same id resumes the slot: the KV comes back from SSD (with
   `--restore on`, the session's heaviest expert refinements are read back first), the part
   that matches the new prompt's longest common prefix is kept, and only the rest is
   prefilled. `cached_tokens` (`tokens_cached` on `/completion`) says how many prompt tokens
   were reused. The result is the same as a cold prefill; the tests check this.
3. With `--ahead on`, a chat session's next prompt is started before it is asked for: when a
   reply ends, the server works out how the next prompt will begin (the conversation with the
   reply in it, trimmed if `--trim-to` cuts it) and, while no request runs, reads the part it does
   not hold yet. So a cut costs the client nothing if its tool takes long enough. The slot parks
   once that is done.
4. A new request that finds no free slot takes the slot of the session parked longest; that
   session starts over on its next request. Parked sessions unused for `--park-ttl-s` are
   dropped. A cancelled or disconnected request's session is not kept.

| Endpoint | |
|---|---|
| `POST /v1/sessions/{id}/cancel` | stop the session's running request; it ends with `cancelled` |
| `DELETE /v1/sessions/{id}` | forget a parked session and delete its KV snapshot |

A second request for a session that is still running gets `409`.

**Safe retry.** Send an `Idempotency-Key` header (as in Stripe's and OpenAI's APIs) on requests
that may be retried. The first request with a key runs and its reply is recorded; a client that
drops it does not cancel it. A retry with the same key gets the recorded reply, with an
`Idempotent-Replay: true` header, and waits for it if the first try is still running. So an
agent that loses its connection and retries gets the same reply, with the same tool call ids,
and runs each tool once. The same key on a different request gets `422`. Error replies are not
recorded, so a retry after one runs again. Replies are kept for 10 minutes, at most 1,024.

## Measured

On a small trained Mixtral (TinyMixtral-4x248M) on a 4-vCPU VM: one request 37–39 tok/s, four at
once 76–82 tok/s in all, and an agent's second turn of 564 tokens in 1.4–1.5 s with its session
against 6.3 s without. See [RESULTS.md](RESULTS.md#server-december-22);
`tools/bench/serve_bench.py` measures your own machine.

## Limits

- One request per connection (every reply closes it); request bodies need `Content-Length`.
- A request's prefill is not split into chunks, so a long prompt holds up decoding for the other slots
  while it runs, and its job can only be cancelled after the prefill.
- A client that disconnects is noticed at its next token, or within 100 ms while it waits.
- Chat content is text only. Tool-call markers that the tokenizer treats as special tokens are
  dropped when decoding, so such calls are not found.
- `<think>` blocks from reasoning models stay in `content`.
