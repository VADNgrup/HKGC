"""Lazy exports for the supported LLM providers.

Importing one provider should not initialize or install the optional runtimes
for every other provider (for example, PyTorch when only Ollama is in use).
"""

from importlib import import_module


_EXPORTS = {
    "gpt_4o_mini_complete": ("minirag.llm.openai", "gpt_4o_mini_complete"),
    "hf_embed": ("minirag.llm.hf", "hf_embed"),
    "hf_model_complete": ("minirag.llm.hf", "hf_model_complete"),
    "ollama_model_if_cache": ("minirag.llm.ollama", "ollama_model_if_cache"),
    "ollama_embed": ("minirag.llm.ollama", "ollama_embed"),
    "ollama_model_complete": ("minirag.llm.ollama", "ollama_model_complete"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = _EXPORTS[name]
    return getattr(import_module(module_name), attribute_name)
