"""TranslateGemma translation backend implementation."""

import contextlib
import logging
import os
import re
from typing import Any

from modules.configuration import config
from modules.runtime.optional_imports import load_optional_torch
from modules.translators.common import (
    add_device_load_kwargs,
    import_transformers_module,
    load_with_cache_recovery,
    resolve_device_map,
)

torch: Any | None = load_optional_torch()
LOGGER = logging.getLogger(__name__)
# What the model says about a line it cannot read, instead of translating it.
_COMMENTARY_PATTERN = re.compile(
    r"like me to translate|ready to translate|impossible to provide an accurate translation"
    r"|not sure what you(?:'|’)re trying to say|not sure what you mean",
    re.IGNORECASE,
)
_LEAD_IN_WORDS = frozenset({"sure", "okay", "certainly", "here", "here's", "here’s", "the"})
_TRANSLATION_WORDS = frozenset({"translation", "translations", "translated"})


class TranslateGemmaTranslator:
    """TranslateGemma translation wrapper using causal generation."""

    def __init__(self, runtime_settings=None):
        transformers = _import_transformers_module()
        auto_model_for_causal_lm = transformers.AutoModelForCausalLM
        auto_tokenizer = transformers.AutoTokenizer
        self._tokenizer = _load_translategemma_tokenizer(auto_tokenizer)
        # Generation continues from the last column, so padding has to go in front.
        self._tokenizer.padding_side = "left"
        self._model = _load_translategemma_model(auto_model_for_causal_lm)
        self._device = _resolve_generation_device(self._model)
        self._runtime_settings = _resolve_runtime_settings(runtime_settings)
        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id
        if hasattr(self._model, "eval"):
            self._model.eval()

    def translate(self, texts, src_code, tgt_code):
        """Translate a list of texts from source code to target code."""
        if not texts:
            return []

        src_iso = config.nllb_to_iso(src_code)
        tgt_iso = config.nllb_to_iso(tgt_code)
        request = {
            "device": self._device,
            "texts": texts,
            "src_iso": src_iso,
            "tgt_iso": tgt_iso,
            "runtime_settings": self._runtime_settings,
        }
        return _translate_batch_translategemma_texts(
            self._model,
            self._tokenizer,
            request,
        )

    def release(self):
        """Release wrapped model/tokenizer references."""
        self._model = None
        self._tokenizer = None
        self._device = None


def _import_transformers_module():
    """Import transformers lazily to preserve optional dependency behavior."""
    return import_transformers_module()


def _resolve_hf_token():
    """Return the ``HF_TOKEN`` override, or None to let transformers use the stored ``hf auth login``."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    return None


def _resolve_device_map():
    """Resolve explicit device mapping for transformer loading."""
    return resolve_device_map()


def _load_translategemma_tokenizer(auto_tokenizer):
    """Load TranslateGemma tokenizer with local-files fallback and corrupt cache auto-purge."""
    token = _resolve_hf_token()
    load_args = {"token": token} if token else {}
    return load_with_cache_recovery(
        auto_tokenizer.from_pretrained,
        config.TRANSLATEGEMMA_MODEL_ID,
        load_args,
        logger=LOGGER,
        model_label="TranslateGemma tokenizer",
    )


def _build_translategemma_model_kwargs():
    """Build model load kwargs for TranslateGemma without auto device offload."""
    kwargs = {}
    token = _resolve_hf_token()
    if token:
        kwargs["token"] = token

    add_device_load_kwargs(kwargs, _resolve_device_map(), torch)
    if "dtype" in kwargs:
        # Gemma 3 activations overflow fp16; the published weights are bf16.
        kwargs["dtype"] = torch.bfloat16
    return kwargs


def _load_translategemma_model(auto_model_for_causal_lm):
    """Load TranslateGemma model with explicit device mapping, local fallback, and corrupt cache auto-purge."""
    model_kwargs = _build_translategemma_model_kwargs()
    return load_with_cache_recovery(
        auto_model_for_causal_lm.from_pretrained,
        config.TRANSLATEGEMMA_MODEL_ID,
        model_kwargs,
        logger=LOGGER,
        model_label="TranslateGemma model",
    )


def _resolve_generation_device(model):
    """Resolve the execution device for generation inputs."""
    if model is None:
        return None
    model_device = getattr(model, "device", None)
    if model_device is not None:
        return model_device
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration, TypeError):
        return None


def _build_translategemma_message(text, src_iso, tgt_iso):
    """Build the one-entry user turn the TranslateGemma chat template requires."""
    entry = {"type": "text", "source_lang_code": src_iso, "target_lang_code": tgt_iso, "text": text}
    return [{"role": "user", "content": [entry]}]


def _encode_translation_batch(tokenizer, request):
    """Render the model's own chat template for every line and tokenize them as one batch."""
    conversations = [_build_translategemma_message(text, request["src_iso"], request["tgt_iso"]) for text in request["texts"]]
    return tokenizer.apply_chat_template(
        conversations,
        tokenize=True,
        add_generation_prompt=True,
        padding=True,
        return_dict=True,
        return_tensors="pt",
    )


def _move_encoded_to_device(encoded, device):
    """Move encoded batch tensors to target generation device when available."""
    if device is None:
        return encoded
    return {key: value.to(device) for key, value in encoded.items()}


def _is_model_commentary(text, source_text):
    """Return True when the model talks about the line instead of translating it."""
    return len(text) > 2 * len(source_text) + 20 and _COMMENTARY_PATTERN.search(text) is not None


def _is_lead_in(line):
    """Return True for a first line such as "Here's the translation:"."""
    words = line.lower().split()
    if not words or not words[-1].endswith(":"):
        return False
    return words[0].strip(",.!") in _LEAD_IN_WORDS and any(word.strip(",.:") in _TRANSLATION_WORDS for word in words)


def _subtitle_text_from_reply(reply, source_text):
    """Reduce a model reply to one single-line cue, without a "Here's the translation:" lead-in.

    A blank line inside a cue would end it early and make the whole SRT invalid.
    """
    first, _, rest = reply.strip().partition("\n")
    if rest.strip() and _is_lead_in(first):
        reply = rest
    return " ".join(reply.split()) or source_text


def _decode_generated_batch(tokenizer, generated, texts, prompt_width):
    """Decode what follows the padded prompt in every row back into subtitle lines."""
    translated_texts = []
    for idx, source_text in enumerate(texts):
        generated_ids = generated[idx]
        translated_ids = generated_ids[prompt_width:]
        reply = tokenizer.decode(translated_ids, skip_special_tokens=True)
        translated_text = _subtitle_text_from_reply(reply, source_text)
        if _is_model_commentary(translated_text, source_text):
            LOGGER.warning("TranslateGemma commented on an unreadable line instead of translating it; keeping the source text.")
            translated_text = source_text
        translated_texts.append(translated_text)
    return translated_texts


def _translate_batch_translategemma_texts(model, tokenizer, request):
    """Translate a batch of subtitle segments using one generation call."""
    encoded = _encode_translation_batch(tokenizer, request)
    encoded = _move_encoded_to_device(encoded, request["device"])

    generation_kwargs = _build_generation_kwargs(encoded, tokenizer, request["runtime_settings"])
    with _inference_context():
        generated = model.generate(**generation_kwargs)
    # Rows are left-padded to one width, so every reply starts at the same column.
    prompt_width = len(encoded["input_ids"][0])
    return _decode_generated_batch(tokenizer, generated, request["texts"], prompt_width)


def _resolve_runtime_settings(runtime_settings):
    """Normalize runtime settings with safe defaults."""
    raw = runtime_settings if isinstance(runtime_settings, dict) else {}
    max_new_tokens = _safe_positive_int(raw.get("max_new_tokens"), 160)
    return {
        "max_new_tokens": max_new_tokens,
    }


def _safe_positive_int(value, default):
    """Parse positive integer with fallback to default."""
    try:
        parsed = int(value)
        if parsed > 0:
            return parsed
    except (TypeError, ValueError):
        pass
    return default


def _build_generation_kwargs(encoded, tokenizer, runtime_settings):
    """Build stable generation kwargs for high-throughput deterministic translation."""
    return {
        **encoded,
        "max_new_tokens": runtime_settings["max_new_tokens"],
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
        # The checkpoint asks for a static "hybrid" cache, which makes generate() run torch.compile
        # for every new batch shape; that stalls for minutes on short subtitle batches.
        "cache_implementation": "dynamic",
        "disable_compile": True,
        "pad_token_id": tokenizer.pad_token_id,
    }


def _inference_context():
    """Return inference context manager when torch provides one."""
    if torch is not None and hasattr(torch, "inference_mode"):
        return torch.inference_mode()
    return contextlib.nullcontext()
