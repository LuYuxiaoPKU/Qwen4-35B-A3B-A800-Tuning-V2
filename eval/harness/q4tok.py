"""Tiny local tokenizer interface for Qwen4.

The Qwen4 tokenizer is HF `tokenizers` (tokenizer.json) + optional tiktoken.model for the
Qwen4 tokenizer_mode. Locally we only have `tokenizers` (installed via pip) so we load the
compat tokenizer.json. Lengths are exact for the compat fast tokenizer; the server-side
slow tokenizer (tokenization_qwen4.py) may differ by a few tokens on odd text.
"""
from __future__ import annotations

import os
from functools import lru_cache

_HERE = os.path.dirname(os.path.abspath(__file__))
_TOK_DIR = os.path.join(_HERE, "..", "_raw", "tokenizer", "Qwen4-35B-A3B-FP8")


@lru_cache(maxsize=1)
def _tok():
    from tokenizers import Tokenizer
    p = os.path.join(_TOK_DIR, "tokenizer.json")
    t = Tokenizer.from_file(p)
    return t


def encode(text: str, add_special_tokens: bool = False) -> list[int]:
    t = _tok()
    enc = t.encode(text, add_special_tokens=add_special_tokens)
    return enc.ids


def count(text: str) -> int:
    return len(encode(text))


def decode(ids: list[int]) -> str:
    return _tok().decode(ids)
