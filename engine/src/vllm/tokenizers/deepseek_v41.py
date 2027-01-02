# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 text tokenizer using the checkpoint's independent prompt encoding."""

import copy
from functools import lru_cache

from transformers import PreTrainedTokenizerFast

from vllm import envs
from vllm.third_party.deepseek_v41 import (
    encoding_1214,
    encoding_1214_kept,
    encoding_1214_lean,
)
from vllm.third_party.deepseek_v41.encoding import encode_messages

from .encode_pieces import PieceEncoder
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike

# VLLM_V41_ENCODING_1214 (default off): DeepSeek-V4.1-Flash-1214's prompt tokenization. The rendered text is the
# same as 1017's; the 1214 reference encoder (third_party/deepseek_v41/encoding_1214.py) returns it as a str
# subclass, Prompt1214, that carries the character spans of the control tokens the TEMPLATE wrote. Only those
# spans become control ids; the same spellings inside user text, system text or tool results are encoded as plain
# text, and the eight grounding markers stay control tokens only inside assistant content. A Prompt1214 that is
# sliced, joined or lower-cased by other code becomes a plain str and loses its spans: every path from a chat to
# ids therefore keeps the object whole until it is encoded here, and a path that cannot carry the spans raises
# (the batched __call__ below) rather than encoding the text the 1017 way. Read once at import.
ENCODING_1214 = envs.VLLM_V41_ENCODING_1214
Prompt1214 = encoding_1214._Prompt
# VLLM_V41_FRONT_LEAN (default off): the same prompt and ids, the chat's text copied once (encoding_1214_lean.py).
# Read once at import.
FRONT_LEAN = envs.VLLM_V41_FRONT_LEAN
# VLLM_V41_KEPT_CHAT (default off): a chat that goes on renders its new messages only (encoding_1214_kept.py).
# Read once at import.
KEPT_CHAT = envs.VLLM_V41_KEPT_CHAT
if KEPT_CHAT and not (FRONT_LEAN and ENCODING_1214):
    raise ValueError("VLLM_V41_KEPT_CHAT needs VLLM_V41_FRONT_LEAN and VLLM_V41_ENCODING_1214")
# VLLM_V41_ENCODE_THREADS (default 0, off): long plain text is encoded in pieces by that many threads (encode_pieces.py).
# Read once at import.
ENCODE_THREADS = envs.VLLM_V41_ENCODE_THREADS

_ENCODE_DEFAULTS = {"text_pair": None, "padding": False, "stride": 0, "return_tensors": None}


_LITERAL: dict[int, tuple] = {}  # VLLM_V41_FRONT_LEAN: id(backend) -> (backend, plain tokenizer, control ids)


def _literal_tokenizer(backend):
    """encoding_1214._literal_tokenizer of a server's tokenizer. Its key asks the backend for its whole added-token
    table on every call (about 1 ms); a server never adds a token after its start, so VLLM_V41_FRONT_LEAN asks once."""
    if FRONT_LEAN and (known := _LITERAL.get(id(backend))) is not None:
        return known[1:]
    plain, special_ids = encoding_1214._literal_tokenizer(
        backend,
        backend.get_vocab_size(with_added_tokens=False),
        len(backend.get_added_tokens_decoder()),
    )
    if FRONT_LEAN:
        _LITERAL[id(backend)] = (backend, plain, special_ids)  # holding the backend keeps its id its own
    return plain, special_ids


@lru_cache(maxsize=2)
def _piece_encoder(plain) -> PieceEncoder:
    return PieceEncoder(plain, ENCODE_THREADS)


def _plain_ids(plain, text: str) -> list[int]:
    if ENCODE_THREADS:
        return _piece_encoder(plain).ids(text)
    return plain.encode(text, add_special_tokens=False).ids


def encode_1214_with_marks(prompt, tokenizer):
    """(ids, marks) of an intact 1214 prompt: the ids of encoding_1214.tokenize_prompt (same loop, same literal
    tokenizer) and, for each special span in order, the index of its control id in ids. The prefix token cache
    cuts at these marks. Raises on spans out of order (the reference would not encode them meaningfully)."""
    if not isinstance(prompt, Prompt1214):
        raise TypeError("encode_1214_with_marks needs the intact prompt from the 1214 encoder")
    backend = tokenizer.backend_tokenizer
    plain, special_ids = _literal_tokenizer(backend)
    ids: list[int] = []
    marks: list[int] = []
    cursor = 0
    for start, end in prompt.special_spans:
        if start < cursor or end <= start:
            raise ValueError(f"VLLM_V41_ENCODING_1214: special span ({start}, {end}) out of order at {cursor}")
        if start > cursor:
            ids.extend(_plain_ids(plain, prompt[cursor:start]))
        token = prompt[start:end]
        if token not in special_ids:
            raise ValueError(f"Tokenizer does not define control token {token!r}")
        marks.append(len(ids))
        ids.append(special_ids[token])
        cursor = end
    if cursor < len(prompt):
        ids.extend(_plain_ids(plain, prompt[cursor:]))
    return ids, marks


_IMAGE_BLOCK_TYPES = frozenset(("image", "image_url", "input_image", "image_pil"))


def _has_image_blocks(value) -> bool:
    if isinstance(value, list):
        for block in value:
            if isinstance(block, dict):
                if block.get("type") in _IMAGE_BLOCK_TYPES:
                    return True
                if _has_image_blocks(block.get("content")):
                    return True
    return False


def _validate_content(value, *, allow_images: bool = False):
    allowed = (
        ("text", "tool_result", "image", "image_url", "input_image", "image_pil")
        if allow_images
        else ("text", "tool_result")
    )
    if isinstance(value, list):
        for block in value:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype not in allowed:
                raise ValueError(
                    "V4.1 vision profile admits text, image, and tool results only"
                    if allow_images
                    else "V4.1 first profile admits text and tool results only"
                )
            if btype in ("text", "tool_result"):
                _validate_content(
                    block.get("content", block.get("text")),
                    allow_images=allow_images,
                )
    elif isinstance(value, str) and (
        "<｜deepseek_image｜>" in value or (not allow_images and "<image>" in value)
    ):
        raise ValueError(
            "User text must not contain image special token '<｜deepseek_image｜>'; "
            "pass images as image content blocks"
            if allow_images
            else "V4.1 first profile does not admit image inputs"
        )


def _text_only(value):
    _validate_content(value, allow_images=False)


def _text_only_message(message):
    allow_images = bool(envs.VLLM_V41_VISION)
    _validate_content(message.get("content"), allow_images=allow_images)
    _validate_content(message.get("content_blocks"), allow_images=allow_images)


def _normalize_vllm_image_blocks(value):
    """Add synthetic url to bare vLLM {'type': 'image'} placeholders for encoding_1214."""
    if not isinstance(value, list):
        return value
    changed = False
    out = []
    for block in value:
        if isinstance(block, dict):
            btype = block.get("type")
            if btype in ("image", "input_image", "image_pil") and not any(
                block.get(k) for k in ("source", "url", "data")
            ):
                out.append({"type": "image", "url": "vllm://mm"})
                changed = True
                continue
            if btype == "tool_result" and isinstance(block.get("content"), list):
                inner = _normalize_vllm_image_blocks(block["content"])
                if inner is not block["content"]:
                    nb = dict(block)
                    nb["content"] = inner
                    out.append(nb)
                    changed = True
                    continue
        out.append(block)
    return out if changed else value


def _normalize_vllm_images_in_messages(messages):
    out = []
    for msg in messages:
        c = msg.get("content")
        cb = msg.get("content_blocks")
        nc = _normalize_vllm_image_blocks(c) if isinstance(c, list) else c
        ncb = _normalize_vllm_image_blocks(cb) if isinstance(cb, list) else cb
        if nc is not c or ncb is not cb:
            nm = dict(msg)
            if nc is not c:
                nm["content"] = nc
            if ncb is not cb:
                nm["content_blocks"] = ncb
            out.append(nm)
        else:
            out.append(msg)
    return out


def _without_header(prompt):
    """The prompt without the assistant header at its end, which is two control tokens."""
    text = prompt[: prompt.rindex("<｜Assistant｜>")]
    return Prompt1214(text, prompt.special_spans[:-2]) if isinstance(prompt, Prompt1214) else text


def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    wrapped = copy.copy(tokenizer)
    added_vocab, size = tokenizer.get_added_vocab(), len(tokenizer)

    class _DeepseekV41Tokenizer(tokenizer.__class__):  # type: ignore
        def apply_chat_template(self, messages, tools=None, **kwargs):
            conversation = kwargs.get("conversation", messages)
            allow_images = bool(envs.VLLM_V41_VISION)
            has_images = allow_images and any(
                _has_image_blocks(m.get("content")) or _has_image_blocks(m.get("content_blocks"))
                for m in conversation
            )
            # the lean encoder never changes the messages; only the list itself gets a system message below
            lean = FRONT_LEAN and ENCODING_1214
            conversation = list(conversation) if lean else copy.deepcopy(conversation)
            if has_images:
                conversation = _normalize_vllm_images_in_messages(conversation)
            kept = KEPT_CHAT and tools and kwargs.get("drop_thinking", True) and not has_images
            if not kept:
                for message in conversation:
                    _text_only_message(message)
                if tools:
                    conversation.insert(0, {"role": "system", "tools": tools})
            thinking = kwargs.get("thinking", False) or kwargs.get(
                "enable_thinking", False
            )
            effort = kwargs.get("reasoning_effort")
            if effort == "none":
                thinking, effort = False, None
            elif effort == "medium":
                effort = 75
            elif effort == "xhigh":
                effort = 100
            encode = encoding_1214.encode_messages if ENCODING_1214 else encode_messages
            if kept:
                prompt = encoding_1214_kept.KEPT.encode(
                    conversation, tools, "thinking" if thinking else "chat", effort, _text_only_message
                )
            else:
                prompt = (encoding_1214_lean.encode_messages if lean else encode)(
                    conversation,
                    thinking_mode="thinking" if thinking else "chat",
                    drop_thinking=kwargs.get("drop_thinking", True),
                    reasoning_effort=effort,
                )
            if (
                not kwargs.get("add_generation_prompt", True)
                and not tools
                and [message.get("role") for message in conversation] == ["system"]
            ):
                # Whoever looks for the end of a shared system prompt asks for it alone (_PrefixCacheBoundaries).
                prompt = _without_header(prompt)
            if not kwargs.get("tokenize", True):
                return prompt
            options = {
                k: kwargs[k] for k in ("truncation", "max_length") if k in kwargs
            }
            return self.encode(prompt, add_special_tokens=False, **options)

        def num_special_tokens_to_add(self):
            return len(self.encode(""))

        def __len__(self):
            return size

        def get_added_vocab(self):
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v41_tokenizer, (tokenizer,)

    _DeepseekV41Tokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"
    if not ENCODING_1214:
        wrapped.__class__ = _DeepseekV41Tokenizer
        return wrapped

    class _DeepseekV41Tokenizer1214(_DeepseekV41Tokenizer):
        def encode(self, text, *args, **kwargs):
            if not isinstance(text, Prompt1214):
                return super().encode(text, *args, **kwargs)
            return self._encode_1214(text, *args, **kwargs)

        def _encode_1214(self, text, add_special_tokens=True, truncation=None, max_length=None, **kwargs):
            # Only the arguments the server passes can be honoured exactly; anything else cannot carry the spans.
            extra = {k: v for k, v in kwargs.items() if _ENCODE_DEFAULTS.get(k, object()) != v}
            if extra:
                raise TypeError(f"VLLM_V41_ENCODING_1214: encode of a 1214 prompt cannot honour {sorted(extra)}")
            if add_special_tokens and super().encode("", add_special_tokens=True):
                raise TypeError("VLLM_V41_ENCODING_1214: this tokenizer adds special tokens; a 1214 prompt is "
                                "encoded with add_special_tokens=False")
            ids = encoding_1214.tokenize_prompt(text, self)
            if truncation not in (None, False, "do_not_truncate"):
                limit = max_length if max_length is not None else self.model_max_length
                if len(ids) > limit:
                    ids = ids[:limit] if self.truncation_side == "right" else ids[len(ids) - limit:]
            return ids

        def __call__(self, text=None, *args, **kwargs):
            items = text if isinstance(text, (list, tuple)) else [text]
            if any(isinstance(t, Prompt1214) for t in items):
                raise TypeError("VLLM_V41_ENCODING_1214: a 1214 prompt cannot go through the batched tokenizer "
                                "call (it would lose its control-token spans); encode it with encode()")
            return super().__call__(text, *args, **kwargs)

    _DeepseekV41Tokenizer1214.__name__ = f"DSV41E1214{tokenizer.__class__.__name__}"
    wrapped.__class__ = _DeepseekV41Tokenizer1214
    return wrapped


class DeepseekV41Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v41_tokenizer(tokenizer))
