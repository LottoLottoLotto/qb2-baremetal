"""Chat template renderer, tokenizer wrapper, and response splitter for Muse-Glimmer-1.5-30B.

Uses pure jinja2 + tokenizers (no transformers dependency) so it runs identically on host CPU
and inside the pinned tt-metal container.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jinja2
from jinja2.ext import Extension
from tokenizers import Tokenizer

BOS_ID = 200000
EOT_ID = 200008
END_OF_TEXT_ID = 200001
EOM_ID = 200007
EOS_IDS = {END_OF_TEXT_ID, EOT_ID}


class _GenerationBlockExt(Extension):
    """No-op Jinja2 extension for HuggingFace's {% generation %} ... {% endgeneration %} block."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return body


class GlimmerChat:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.tokenizer = tok.compile() if hasattr(tok, "compile") else tok
        tpl_src = (self.model_dir / "chat_template.jinja").read_text(encoding="utf-8")
        env = jinja2.Environment(
            extensions=[_GenerationBlockExt],
            trim_blocks=False,
            lstrip_blocks=False,
        )
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
        env.globals["raise_exception"] = self._raise_exception
        self.template = env.from_string(tpl_src)

    @staticmethod
    def _raise_exception(msg: str):
        raise ValueError(msg)

    def render(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        reasoning_effort: str = "xhigh",
        current_date: Optional[str] = "2026-06-15",
        add_generation_prompt: bool = True,
    ) -> str:
        return self.template.render(
            messages=messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            current_date=current_date,
            add_generation_prompt=add_generation_prompt,
        )

    def encode(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        reasoning_effort: str = "xhigh",
        current_date: Optional[str] = "2026-06-15",
        add_generation_prompt: bool = True,
    ) -> Tuple[str, List[int]]:
        rendered = self.render(
            messages=messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            current_date=current_date,
            add_generation_prompt=add_generation_prompt,
        )
        ids = self.tokenizer.encode(rendered, add_special_tokens=True).ids
        if not ids or ids[0] != BOS_ID:
            ids = [BOS_ID] + ids
        return rendered, ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def split_thinking_and_final(self, token_ids: List[int]) -> Dict[str, Any]:
        """Split a generated assistant turn into thinking (to=self) and final (to=user/tool) segments.

        In Glimmer's chat format, after '<|start|>assistant', the model emits:
          ' to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>'
        or goes directly to ' to=user<|message|>...<|eot|>' when reasoning is skipped.
        """
        raw_text = self.decode(token_ids, skip_special_tokens=False)
        # Count tokens before and after first <|eom|> (200007)
        if EOM_ID in token_ids:
            eom_idx = token_ids.index(EOM_ID)
            thinking_ids = token_ids[: eom_idx + 1]
            final_ids = token_ids[eom_idx + 1 :]
        else:
            # Either still in thinking (hit max_tokens before <|eom|>) or no thinking block
            if "to=self" in raw_text[:40] and "to=user" not in raw_text:
                thinking_ids = token_ids
                final_ids = []
            else:
                thinking_ids = []
                final_ids = token_ids

        # Clean parsed text segments for OpenAI API / display
        thinking_text = ""
        final_text = raw_text
        m_self = re.search(r"to=self<\|message\|>(.*?)(?:<\|eom\|>|$)", raw_text, flags=re.S)
        if m_self:
            thinking_text = m_self.group(1)
        m_user = re.search(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)", raw_text, flags=re.S)
        if m_user:
            final_text = m_user.group(1)
        elif m_self and "to=user" not in raw_text:
            final_text = ""
        return {
            "thinking_tokens": len(thinking_ids),
            "final_tokens": len(final_ids),
            "thinking_text": thinking_text,
            "final_text": final_text,
            "raw_text": raw_text,
        }
