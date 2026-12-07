"""LLM providers behind one interface. See docs/PROVIDERS.md."""
from .anthropic import AnthropicProvider
from .base import (
    ChatResponse,
    HTTPFailure,
    Provider,
    ProviderError,
    ToolCall,
    ToolCallRejected,
    ToolDef,
    assistant_message,
)
from .budget import Budget, BudgetExceeded
from .catalog import PRESETS, ProviderPreset, available_providers, build_provider
from .openai_compat import OpenAICompatProvider
from .scripted import ScriptedProvider, respond_with_text, respond_with_tool, respond_with_tools

__all__ = [
    "AnthropicProvider",
    "Budget",
    "BudgetExceeded",
    "ChatResponse",
    "HTTPFailure",
    "OpenAICompatProvider",
    "PRESETS",
    "Provider",
    "ProviderError",
    "ProviderPreset",
    "ScriptedProvider",
    "ToolCall",
    "ToolCallRejected",
    "ToolDef",
    "assistant_message",
    "available_providers",
    "build_provider",
    "respond_with_text",
    "respond_with_tool",
    "respond_with_tools",
]
