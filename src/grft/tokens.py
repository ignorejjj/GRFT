"""Training-tokenizer admission checks."""

from __future__ import annotations

from typing import Any

from .llm import semantic_messages


class ChatTokenCounter:
    """Count the actual chat template used by the downstream trainer.

    Pass the same tokenizer and template options as training. This class never
    truncates a trajectory to make it fit. Model-specific reasoning templates
    may require additional keyword arguments through ``template_options``.
    """

    def __init__(
        self, tokenizer: Any, *, tools: list[dict[str, Any]] | None = None, **template_options: Any
    ) -> None:
        if {
            "tokenize",
            "truncation",
            "add_generation_prompt",
            "return_tensors",
            "return_dict",
        }.intersection(template_options):
            raise ValueError("Token counting controls template length and truncation options")
        self.tokenizer, self.tools, self.template_options = tokenizer, tools, template_options

    def __call__(self, messages: list[dict[str, Any]]) -> int:
        options = {
            **self.template_options,
            "tokenize": True,
            "add_generation_prompt": False,
            "truncation": False,
        }
        if self.tools is not None:
            options["tools"] = self.tools
        ids = self.tokenizer.apply_chat_template(semantic_messages(messages), **options)
        if not isinstance(ids, list) or any(type(token) is not int for token in ids):
            raise ValueError("Training template must return a flat list of token IDs")
        return len(ids)
