"""Schema detection, pair extraction, prompt formatting, and tokenization for distillation."""
from __future__ import annotations


def _detect_schema(example):
    """Detect dataset field schema from a single example.

    Supported schemas: sharegpt, messages, dpo, guanaco, alpaca.
    """
    if "conversations" in example:
        return "sharegpt"
    if "messages" in example and isinstance(example.get("messages"), list):
        return "messages"
    if "chosen" in example and isinstance(example.get("chosen"), list):
        return "dpo"
    if "text" in example and "### Human:" in str(example.get("text", "")):
        return "guanaco"
    return "alpaca"


def _extract_pair(example):
    """Return (prompt, response) strings for any supported schema."""
    schema = _detect_schema(example)

    if schema == "sharegpt":
        prompt = response = ""
        for turn in example["conversations"]:
            role = turn.get("from", turn.get("role", ""))
            value = turn.get("value", turn.get("content", "")).strip()
            if role in ("human", "user") and not prompt:
                prompt = value
            elif role in ("gpt", "assistant") and not response:
                response = value
        return prompt, response

    if schema == "messages":
        prompt = response = ""
        for msg in example["messages"]:
            role = msg.get("role", "")
            content = msg.get("content", "").strip()
            if role == "user" and not prompt:
                prompt = content
            elif role == "assistant" and not response:
                response = content
        if not prompt:
            prompt = example.get("prompt", "").strip()
        return prompt, response

    if schema == "dpo":
        prompt = example.get("instruction", "").strip()
        response = ""
        for msg in example.get("chosen", []):
            if msg.get("role") == "assistant":
                response = msg.get("content", "").strip()
                break
        return prompt, response

    if schema == "guanaco":
        text = example.get("text", "")
        parts = text.split("### Assistant:", 1)
        response = parts[1].strip() if len(parts) > 1 else ""
        human_parts = parts[0].split("### Human:", 1)
        prompt = human_parts[1].strip() if len(human_parts) > 1 else ""
        return prompt, response

    # alpaca (default)
    prompt = example.get("instruction", example.get("prompt", "")).strip()
    inp = example.get("input", "").strip()
    if inp:
        prompt += "\n\nInput: " + inp
    response = example.get("output", example.get("response", "")).strip()
    return prompt, response


def format_prompt_only(example):
    """Format as prompt string (no response). Supports alpaca/sharegpt/messages/dpo/guanaco."""
    prompt, _ = _extract_pair(example)
    return prompt + "\n\n### Response:"


def format_prompt_full(example):
    """Format as prompt + response (full sequence). Used by distill_mlx.py for forward KD."""
    prompt, response = _extract_pair(example)
    return prompt + "\n\n### Response:\n" + response


def format_multiturn_full(example, max_turns=4):
    """Format a multi-turn conversation as a full ChatML string.

    Falls back to format_prompt_full for single-turn schemas.
    """
    schema = _detect_schema(example)

    if schema == "sharegpt":
        parts = []
        pair_count = 0
        for turn in example.get("conversations", []):
            if pair_count >= max_turns:
                break
            role = turn.get("from", turn.get("role", ""))
            value = turn.get("value", turn.get("content", "")).strip()
            if not value:
                continue
            if role == "system":
                parts.append(f"<|im_start|>system\n{value}<|im_end|>")
            elif role in ("human", "user"):
                parts.append(f"<|im_start|>user\n{value}<|im_end|>")
            elif role in ("gpt", "assistant"):
                parts.append(f"<|im_start|>assistant\n{value}<|im_end|>")
                pair_count += 1
        return "\n".join(parts)

    if schema == "messages":
        parts = []
        pair_count = 0
        for msg in example.get("messages", []):
            if pair_count >= max_turns:
                break
            role = msg.get("role", "")
            content = msg.get("content", "").strip()
            if not content:
                continue
            if role == "system":
                parts.append(f"<|im_start|>system\n{content}<|im_end|>")
            elif role == "user":
                parts.append(f"<|im_start|>user\n{content}<|im_end|>")
            elif role == "assistant":
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")
                pair_count += 1
        return "\n".join(parts)

    return format_prompt_full(example)


def pretokenize(tokenizer, texts, max_length=512):
    """Tokenize a list of texts into padded numpy arrays for fast batch indexing.

    Accepts mlx_lm TokenizerWrapper or plain HF tokenizer.

    Returns:
        input_ids:      np.ndarray (N, max_length), dtype int32
        attention_mask: np.ndarray (N, max_length), dtype int32
    """
    hf_tok = getattr(tokenizer, "_tokenizer", tokenizer)
    enc = hf_tok(
        texts, return_tensors="np", padding="max_length",
        truncation=True, max_length=max_length,
    )
    return enc["input_ids"], enc["attention_mask"]
