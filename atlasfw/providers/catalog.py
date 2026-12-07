"""Provider presets and the one factory the rest of the firmware calls.

    provider = build_provider("anthropic")                         # default model
    provider = build_provider("openai", model="<model id>", budget=Budget(max_calls=50))
    provider = build_provider("ollama", model="qwen3:8b")          # local, no key, no budget

Model selection: the `model` argument, else ATLASFW_LLM_MODEL, else the
preset's default. Only Anthropic ships a default; every other provider needs
an explicit model, because model catalogues change faster than this file and
picking one silently would pick its price too. `atlasfw models --provider X`
lists what an endpoint offers.

ATLASFW_LLM_BASE_URL overrides any preset's base URL (a proxy, a self-hosted
gateway). An endpoint on this machine is never metered, whatever the preset.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping

import httpx

from .anthropic import AnthropicProvider
from .base import Provider, ProviderError, is_local_url
from .budget import Budget
from .openai_compat import OpenAICompatProvider


@dataclass(frozen=True)
class ProviderPreset:
    name: str
    kind: str                          # "openai" (chat-completions) | "anthropic"
    base_url: str
    key_envs: tuple[str, ...]          # first one present wins
    metered: bool
    default_model: str | None = None
    label: str = ""

    def key_env_in(self, env: Mapping[str, str]) -> str | None:
        for var in self.key_envs:
            if env.get(var):
                return var
        return None


PRESETS: dict[str, ProviderPreset] = {p.name: p for p in (
    ProviderPreset("anthropic", "anthropic", "https://api.anthropic.com", ("ANTHROPIC_API_KEY",), True,
                   default_model="claude-opus-5-5", label="Anthropic Claude"),
    ProviderPreset("openai", "openai", "https://api.openai.com/v1", ("OPENAI_API_KEY",), True,
                   label="OpenAI"),
    ProviderPreset("gemini", "openai", "https://generativelanguage.googleapis.com/v1beta/openai",
                   ("GEMINI_API_KEY", "GOOGLE_API_KEY"), True, label="Google Gemini (OpenAI-compatible endpoint)"),
    ProviderPreset("xai", "openai", "https://api.x.ai/v1", ("XAI_API_KEY",), True, label="xAI Grok"),
    ProviderPreset("mistral", "openai", "https://api.mistral.ai/v1", ("MISTRAL_API_KEY",), True,
                   label="Mistral"),
    ProviderPreset("deepseek", "openai", "https://api.deepseek.com/v1", ("DEEPSEEK_API_KEY",), True,
                   label="DeepSeek"),
    ProviderPreset("groq", "openai", "https://api.groq.com/openai/v1", ("GROQ_API_KEY",), True,
                   label="Groq"),
    ProviderPreset("together", "openai", "https://api.together.xyz/v1", ("TOGETHER_API_KEY",), True,
                   label="Together AI"),
    ProviderPreset("openrouter", "openai", "https://openrouter.ai/api/v1", ("OPENROUTER_API_KEY",), True,
                   label="OpenRouter (routes to many vendors)"),
    ProviderPreset("fireworks", "openai", "https://api.fireworks.ai/inference/v1", ("FIREWORKS_API_KEY",), True,
                   label="Fireworks AI"),
    ProviderPreset("cerebras", "openai", "https://api.cerebras.ai/v1", ("CEREBRAS_API_KEY",), True,
                   label="Cerebras"),
    ProviderPreset("ollama", "openai", "http://localhost:11434/v1", (), False, label="Ollama (local)"),
    ProviderPreset("lmstudio", "openai", "http://localhost:1234/v1", (), False, label="LM Studio (local)"),
    ProviderPreset("vllm", "openai", "http://localhost:8000/v1", ("VLLM_API_KEY",), False,
                   label="vLLM server (local by default)"),
    ProviderPreset("custom", "openai", "", ("ATLASFW_LLM_API_KEY",), True,
                   label="Any endpoint: ATLASFW_LLM_BASE_URL + ATLASFW_LLM_KIND"),
)}


def _resolve(name: str, env: Mapping[str, str], base_url: str | None) -> tuple[ProviderPreset, str, str, bool]:
    """(preset, kind, base_url, metered) after env overrides."""
    key = (name or "").strip().lower()
    if key not in PRESETS:
        raise ProviderError(f"unknown provider {name!r}; known: {', '.join(sorted(PRESETS))}")
    preset = PRESETS[key]
    url = base_url or env.get("ATLASFW_LLM_BASE_URL") or preset.base_url
    kind = preset.kind
    if key == "custom":
        kind = (env.get("ATLASFW_LLM_KIND") or "openai").strip().lower()
        if kind not in ("openai", "anthropic"):
            raise ProviderError(f"ATLASFW_LLM_KIND must be 'openai' or 'anthropic', got {kind!r}")
        if not url:
            raise ProviderError("provider 'custom' needs a base URL: set ATLASFW_LLM_BASE_URL or pass base_url")
    metered = preset.metered and not is_local_url(url)
    if key == "custom":
        metered = not is_local_url(url)
    return preset, kind, url, metered


def build_provider(
    name: str,
    model: str | None = None,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    budget: Budget | None = None,
    temperature: float | None = 0.0,
    timeout_s: float = 90.0,
    max_tokens: int | None = None,
    env: Mapping[str, str] | None = None,
    thinking: str | None = "auto",
    effort: str | None = None,
    refusal_fallback: bool = True,
    max_retries: int = 4,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Provider:
    """Construct a ready provider. Raises ProviderError with an actionable message.

    `temperature` applies to OpenAI-compatible endpoints only; Anthropic's
    current models reject sampling parameters, so it is not sent there.
    `thinking`, `effort` and `refusal_fallback` apply to Anthropic only.
    """
    env = os.environ if env is None else env
    preset, kind, url, metered = _resolve(name, env, base_url)

    chosen = model or env.get("ATLASFW_LLM_MODEL") or preset.default_model
    if not chosen:
        raise ProviderError(
            f"provider {preset.name!r} needs an explicit model: pass --model, or set "
            f"ATLASFW_LLM_MODEL. See what it offers with `atlasfw models --provider {preset.name}`."
        )

    key_var = preset.key_env_in(env)
    key = api_key or (env.get(key_var) if key_var else "") or ""
    if not key and metered:
        wanted = " or ".join(preset.key_envs) or "an API key"
        raise ProviderError(f"provider {preset.name!r} needs an API key: set {wanted}")
    # A metered provider without a budget is still constructed (listing models
    # costs nothing); its chat() refuses to send until a ceiling is supplied.
    key_hint = key_var or (preset.key_envs[0] if preset.key_envs else "")
    if kind == "anthropic":
        return AnthropicProvider(
            model=chosen, api_key=key, base_url=url or "https://api.anthropic.com",
            name=preset.name, metered=metered, budget=budget, max_tokens=max_tokens or 16000,
            timeout_s=timeout_s, max_retries=max_retries, thinking=thinking, effort=effort,
            refusal_fallback=refusal_fallback, key_env=key_hint, transport=transport,
        )
    return OpenAICompatProvider(
        name=preset.name, model=chosen, base_url=url, api_key=key, metered=metered, budget=budget,
        temperature=temperature, timeout_s=timeout_s, max_retries=max_retries, max_tokens=max_tokens,
        key_env=key_hint, transport=transport,
    )


def available_providers(env: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Every preset and whether its key is present. Never includes a key value."""
    env = os.environ if env is None else env
    out: list[dict[str, Any]] = []
    for preset in PRESETS.values():
        try:
            _, kind, url, metered = _resolve(preset.name, env, None)
        except ProviderError:
            kind, url, metered = preset.kind, preset.base_url, preset.metered
        present = preset.key_env_in(env)
        out.append({
            "name": preset.name,
            "label": preset.label,
            "kind": kind,
            "base_url": url,
            "key_env": present or (preset.key_envs[0] if preset.key_envs else None),
            "key_present": bool(present),
            "key_required": metered,
            "metered": metered,
            "default_model": preset.default_model,
        })
    return out
