# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse chat transport while dispatching to the independent V4.1 encoding."""

from functools import cached_property

from vllm import envs
from vllm.entrypoints.chat_utils import (
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.entrypoints import kept_chat
from vllm.tokenizers import deepseek_v41 as _tok
from vllm.tokenizers.deepseek_v41 import _has_image_blocks, _validate_content

from .deepseek_v4 import DeepseekV4Renderer
from .inputs.preprocess import parse_dec_only_prompt
from .params import TokenizeParams


def _check_1214(prompt):
    """VLLM_V41_ENCODING_1214: a rendered chat text must reach tokenization as the intact 1214 prompt."""
    if _tok.ENCODING_1214 and "prompt" in prompt and not isinstance(prompt["prompt"], _tok.Prompt1214):
        raise TypeError("VLLM_V41_ENCODING_1214: the chat render returned text without its control-token spans")
    return prompt


class DeepseekV41Renderer(DeepseekV4Renderer):
    _kept = kept_chat.KEPT if kept_chat.ON else None

    @cached_property
    def default_chat_tok_params(self) -> TokenizeParams:
        # encoding_1214 already emits <｜begin▁of▁sentence｜> inside Prompt1214;
        # BaseRenderer would otherwise inherit add_special_tokens=True from
        # mm_processor.info.default_tok_params once VLLM_V41_VISION is enabled.
        model_config = self.model_config
        encoder_config = model_config.encoder_config or {}
        return TokenizeParams(
            max_total_tokens=model_config.max_model_len,
            do_lower_case=encoder_config.get("do_lower_case", False),
            add_special_tokens=False,
        )

    @classmethod
    def _validate_messages(cls, messages):
        allow_images = bool(envs.VLLM_V41_VISION)
        for message in messages:
            if cls._kept is not None and cls._kept.made(message) is not None:
                continue  # it has passed here and was parsed
            _validate_content(message.get("content"), allow_images=allow_images)
            _validate_content(message.get("content_blocks"), allow_images=allow_images)

    def _render_with_format(self, messages, params, *, is_async: bool):
        has_images = bool(envs.VLLM_V41_VISION) and any(
            _has_image_blocks(m.get("content")) or _has_image_blocks(m.get("content_blocks"))
            for m in messages
        )
        content_format = "openai" if has_images else "string"
        kept = None if has_images else self._kept
        return content_format, kept

    def render_messages(self, messages, params):
        self._validate_messages(messages)
        content_format, _ = self._render_with_format(messages, params, is_async=False)
        if content_format == "string":
            conversation, prompt = super().render_messages(messages, params)
            return conversation, _check_1214(prompt)
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        prompt_raw = self._apply_chat_template(
            conversation=conversation,
            messages=messages,
            **params.get_apply_chat_template_kwargs(),
        )
        prompt = parse_dec_only_prompt(prompt_raw)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return conversation, _check_1214(prompt)

    async def render_messages_async(self, messages, params):
        self._validate_messages(messages)
        content_format, kept = self._render_with_format(messages, params, is_async=True)
        if content_format == "string":
            conversation, prompt = await super().render_messages_async(messages, params)
            return conversation, _check_1214(prompt)
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
            kept=kept,
        )
        prompt_raw = await self._apply_chat_template_async(
            conversation=conversation,
            messages=messages,
            **params.get_apply_chat_template_kwargs(),
        )
        prompt = parse_dec_only_prompt(prompt_raw)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return conversation, _check_1214(prompt)

    @staticmethod
    def _check_pre_tokenization(prompt, params):
        # apply_pre_tokenization may lower-case the text (an encoder-config option), which makes a plain str and
        # drops the spans: refuse rather than encode a 1214 chat the 1017 way.
        if _tok.ENCODING_1214 and isinstance(prompt.get("prompt"), _tok.Prompt1214) and params.do_lower_case:
            raise TypeError("VLLM_V41_ENCODING_1214: do_lower_case would drop the control-token spans")

    def _tokenize_singleton_prompt(self, prompt, params):
        self._check_pre_tokenization(prompt, params)
        return super()._tokenize_singleton_prompt(prompt, params)

    async def _tokenize_singleton_prompt_async(self, prompt, params):
        self._check_pre_tokenization(prompt, params)
        return await super()._tokenize_singleton_prompt_async(prompt, params)
