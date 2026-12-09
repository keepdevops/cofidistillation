"""MinHash dedup and teacher-scoring for dataset filtering."""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def minhash_dedup(items: list, threshold: float, num_perm: int = 128) -> tuple[list, int] | None:
    """Global near-dedup via MinHash LSH. Returns None if datasketch not installed."""
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError as exc:
        logger.info("minhash_dedup: optional import unavailable: %s", exc)
        return None
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    kept = []
    removed = 0
    for i, item in enumerate(items):
        m = MinHash(num_perm=num_perm)
        for tok in item["instruction"].lower().split():
            m.update(tok.encode())
        key = f"i{i}"
        if lsh.query(m):
            removed += 1
        else:
            lsh.insert(key, m)
            kept.append(item)
    return kept, removed


def score_with_teacher(items: list, teacher_id: str, batch_size: int = 8) -> list[float]:
    """
    Score each item by teacher NLL over the response given the prompt.
    Lower NLL = teacher assigns higher probability = better quality.
    Uses batched forward passes — significantly faster than one-at-a-time.
    Loads teacher on MPS (M3 Max), unloads and clears cache when done.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    logger.info("Loading teacher '%s' for scoring on %s (batch_size=%d)...",
                teacher_id, device, batch_size)

    tok = AutoTokenizer.from_pretrained(teacher_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        teacher_id, torch_dtype=torch.float16
    ).to(device)
    model.eval()

    nlls = []
    for batch_start in range(0, len(items), batch_size):
        batch = items[batch_start: batch_start + batch_size]

        prompt_texts = [item["instruction"] + "\n\n### Response:\n" for item in batch]
        full_texts = [pt + item["output"] for pt, item in zip(prompt_texts, batch)]

        p_enc = tok(prompt_texts, return_tensors="pt", padding=True,
                    truncation=True, max_length=384)
        f_enc = tok(full_texts, return_tensors="pt", padding=True,
                    truncation=True, max_length=512)

        f_ids = f_enc["input_ids"].to(device)
        f_mask = f_enc["attention_mask"].to(device)

        with torch.no_grad():
            logits = model(f_ids, attention_mask=f_mask).logits

        for i in range(len(batch)):
            p_len = int(p_enc["attention_mask"][i].sum())
            f_len = int(f_enc["attention_mask"][i].sum())
            if f_len <= p_len + 2:
                nlls.append(float("inf"))
                continue
            resp_logits = logits[i, p_len - 1: f_len - 1].float()
            targets = f_ids[i, p_len: f_len]
            nlls.append(torch.nn.functional.cross_entropy(resp_logits, targets).item())

        if (batch_start // batch_size + 1) % 20 == 0:
            logger.info("Teacher scoring: %d / %d", batch_start + len(batch), len(items))

    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return nlls
