# LLM providers

The agent talks to one interface (`atlasfw.providers.Provider`). Which model
flies the vehicle is a configuration choice, not a code change.

```python
from atlasfw.providers import Budget, build_provider

provider = build_provider("anthropic", budget=Budget(max_usd=2.00))
provider = build_provider("openai", model="<model id>", budget=Budget(max_calls=40))
provider = build_provider("ollama", model="qwen3:8b")          # local: no key, no budget
```

From the CLI: `atlasfw providers` shows every provider and whether its key is
set (never the key itself); `atlasfw models --provider X` lists the models an
endpoint offers.

## Supported providers

| `--provider` | Wire format | API key variable | Default endpoint | Metered |
|---|---|---|---|---|
| `anthropic` | Anthropic Messages API (native) | `ANTHROPIC_API_KEY` | `https://api.anthropic.com` | yes |
| `openai` | OpenAI chat-completions | `OPENAI_API_KEY` | `https://api.openai.com/v1` | yes |
| `gemini` | OpenAI-compatible | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `https://generativelanguage.googleapis.com/v1beta/openai` | yes |
| `xai` | OpenAI-compatible | `XAI_API_KEY` | `https://api.x.ai/v1` | yes |
| `mistral` | OpenAI-compatible | `MISTRAL_API_KEY` | `https://api.mistral.ai/v1` | yes |
| `deepseek` | OpenAI-compatible | `DEEPSEEK_API_KEY` | `https://api.deepseek.com/v1` | yes |
| `groq` | OpenAI-compatible | `GROQ_API_KEY` | `https://api.groq.com/openai/v1` | yes |
| `together` | OpenAI-compatible | `TOGETHER_API_KEY` | `https://api.together.xyz/v1` | yes |
| `openrouter` | OpenAI-compatible | `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1` | yes |
| `fireworks` | OpenAI-compatible | `FIREWORKS_API_KEY` | `https://api.fireworks.ai/inference/v1` | yes |
| `cerebras` | OpenAI-compatible | `CEREBRAS_API_KEY` | `https://api.cerebras.ai/v1` | yes |
| `ollama` | OpenAI-compatible | none | `http://localhost:11434/v1` | no |
| `lmstudio` | OpenAI-compatible | none | `http://localhost:1234/v1` | no |
| `vllm` | OpenAI-compatible | `VLLM_API_KEY` (optional) | `http://localhost:8000/v1` | no |
| `custom` | set `ATLASFW_LLM_KIND=openai\|anthropic` | `ATLASFW_LLM_API_KEY` | `ATLASFW_LLM_BASE_URL` (required) | unless local |

`ATLASFW_LLM_BASE_URL` overrides the endpoint of any provider (a corporate
gateway, a proxy, a vLLM box on the LAN). An endpoint on this machine
(`localhost`, `127.0.0.1`, `0.0.0.0`, `::1`, `host.docker.internal`) is never
metered, whatever the provider name.

The model must support tool (function) calling. The firmware works only
through tools; a model that cannot call them cannot fly anything.

## Choosing a model

The model is resolved in this order: `--model` / the `model` argument, then
`ATLASFW_LLM_MODEL`, then the provider's default. **Only `anthropic` has a
default** (`claude-opus-5-5`). Every other provider needs an explicit model:
model catalogues change faster than this file, and picking one silently would
also pick its price. If you leave it out, the error tells you to run
`atlasfw models --provider <name>`.

## The budget rule

A metered provider will not send a single request until a spend ceiling has
been set explicitly: `--max-usd`, `--max-calls`, or `budget:` in the config
(`Budget(max_usd=..., max_calls=...)` in code). There is no default ceiling,
on purpose: an unconfigured budget means "nothing authorised", not
"unlimited". The check runs *before* each request, so the ceiling is never
overshot by a whole call. Local providers never consult the budget.

The dollar figure is an estimate from list prices. Anthropic prices are built
in. Any model the table does not know is priced at a deliberately high
fallback ($15 / $75 per million tokens), because guessing low on an unknown
model is the mistake that costs money. Supply your own prices with
`Budget(prices={"model-id": (input_usd_per_mtok, output_usd_per_mtok)})` or
`budget.prices` in the config. Cache reads and writes are priced as plain
input, so the estimate errs high.

## Provider-specific behaviour

**Anthropic.**
- `temperature` is never sent: current Claude models reject sampling
  parameters.
- Known models get adaptive thinking with summarised display, so the
  reasoning can be written to the mission log.
- Thinking blocks are replayed verbatim on later turns. When the toolset
  changes mid-conversation because a module attached or detached, the
  adapter removes the thinking blocks produced under the old toolset. This
  keeps the request valid where the API binds thinking to the conversation.
  The history must stay append-only.
- On the newest models the adapter requests the server-side refusal fallback
  (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`). Pass
  `refusal_fallback=False` to opt out. A refusal is returned with
  `finish_reason == "refusal"`, never raised.

**OpenAI-compatible.**
- A missing tool-call id is generated.
- Arguments given as an object rather than a string are accepted.
- Invalid JSON arguments become `{}`, with the raw text kept, so the tool
  layer reports an error instead of crashing the run.
- If a model rejects `temperature`, it is dropped once and never sent again.
- Per-call provider fields, such as Gemini thought signatures, are handed back
  verbatim on the next turn.

**Errors.**
- 408, 409, 429, 5xx and 529 responses are retried with jittered backoff,
  honouring `retry-after`.
- A 400 meaning "the model's tool call was malformed" raises
  `ToolCallRejected`. That is a turn-level problem the agent can correct.
- An authentication failure names the environment variable to check and never
  echoes the key.

## Testing without a key

`ScriptedProvider` replays a fixed script, or calls a function per turn. It
makes no network calls, has no key and costs nothing. The agent tests and the
offline demo use it.

```python
from atlasfw.providers import ScriptedProvider, respond_with_tool, respond_with_text

ScriptedProvider([respond_with_tool("px4_multicopter__arm", {}), respond_with_text("done")])
```

## Not supported natively: Bedrock, Vertex AI, Azure

Amazon Bedrock and Google Vertex AI need cloud-native request signing (AWS
SigV4, Google ADC). Azure OpenAI uses deployment-scoped URLs and
`api-version` parameters. None of them is implemented here. To use a model
hosted there, either:

- route through **OpenRouter** (`--provider openrouter`), which serves many of
  the same models behind one OpenAI-compatible key; or
- run a **LiteLLM proxy** (or any OpenAI-compatible gateway) that holds the
  cloud credentials, and point at it:
  `--provider custom` with `ATLASFW_LLM_BASE_URL=http://localhost:4000/v1`.
  The proxy is on this machine, so the firmware treats it as unmetered. The
  cloud bill is the proxy's to cap.

## Local models: give them enough context

Ollama loads models with a 4,096-token context by default. The firmware's
system prompt and tool schemas alone are about that size, so a default model
sees a truncated conversation and behaves erratically (in our tests it
generated for minutes without answering). Create a variant with a larger
context once, then use it:

```bash
curl http://localhost:11434/api/create -d '{"model":"qwen3-4b-8k","from":"qwen3:4b","parameters":{"num_ctx":8192}}'
atlasfw chat --provider ollama --model qwen3-4b-8k
```

Keep the whole model on the GPU: on a 6 GB card a 12,288-token context pushed
part of `qwen3:4b` onto the CPU and a single reply took minutes; 8,192 fit.
`ollama ps` shows the split. LM Studio and vLLM have the same setting
(context length / `--max-model-len`).

## Thinking models: the output cap includes the thinking

Models that reason before answering (Qwen3, DeepSeek-R1, and others) count that
reasoning against `--max-tokens`. With a low cap a reply can end mid-thought,
before any tool call. The agent loop recognises such a reply (finish reason
`length` / `max_tokens` with no tool call), tells the model it was cut off and
asks again, at most twice; after that the run stops with
`stop_reason: output_truncated`, not as if the model had finished. If you see
`reply_truncated` notes in the run log, raise `--max-tokens` or use the model's
non-thinking mode.
