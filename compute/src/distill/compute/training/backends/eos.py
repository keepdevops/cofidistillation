"""End-of-sequence token ids, shared by SFT label generation and the MiniLLM reward."""
from __future__ import annotations


def eos_ids(model, tokenizer) -> set[int]:
    """All ids that end a generation: the model's generation_config ids (int or
    list, e.g. Llama-3's <|eot_id|> + <|end_of_text|>) plus the tokenizer's EOS."""
    ids: set[int] = set()
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        ids.add(gen_eos)
    elif gen_eos:
        ids.update(gen_eos)
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids
