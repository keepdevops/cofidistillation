"""SFT dataset class and teacher label generation."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


@torch.no_grad()
def generate_labels(teacher_model, tokenizer, prompts: list[str],
                    max_new_tokens: int, device, batch_size: int = 8) -> tuple[list[str], list[bool]]:
    """Generate teacher responses in batches. Much faster than one-at-a-time.

    Returns (responses, finished). finished[i] is False when the teacher hit
    max_new_tokens without emitting an end token, i.e. the response is truncated.
    """
    eos_ids = _eos_ids(teacher_model, tokenizer)
    responses, finished = [], []
    logger.info("Generating teacher labels for %d prompts (batch_size=%d)...", len(prompts), batch_size)
    for batch_start in range(0, len(prompts), batch_size):
        batch = prompts[batch_start: batch_start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]
        out = teacher_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        for seq in out:
            gen = seq[prompt_len:]
            finished.append(any(t in eos_ids for t in gen.tolist()))
            responses.append(tokenizer.decode(gen, skip_special_tokens=True).strip())
        done = min(batch_start + batch_size, len(prompts))
        if done % 100 == 0 or done == len(prompts):
            logger.info("  Generated %d/%d labels", done, len(prompts))
    n_trunc = finished.count(False)
    if n_trunc:
        logger.warning("%d/%d teacher labels hit max_new_tokens=%d and are truncated "
                       "(they are trained without an end token)", n_trunc, len(finished), max_new_tokens)
    return responses, finished


def _eos_ids(model, tokenizer) -> set[int]:
    ids = set()
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        ids.add(gen_eos)
    elif gen_eos:
        ids.update(gen_eos)
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


def prompts_digest(prompts) -> str:
    """Stable hash of the prompt list, so a cache can't be reused for other prompts."""
    h = hashlib.sha256()
    for p in prompts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def load_label_cache(path: Path, meta: dict, prompts):
    """Return (responses, finished) from the cache, or None if absent/stale/corrupt.

    The cache is only valid for the settings and prompts it was made with: labels
    for a different teacher, token budget or prompt set must never be reused.
    """
    meta_path = path.with_suffix(".meta.json")
    if not path.exists():
        return None
    meta = {**meta, "prompts_sha256": prompts_digest(prompts)}
    try:
        stored = json.loads(meta_path.read_text()) if meta_path.exists() else None
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as e:
        logger.error("Teacher label cache %s is unreadable (%s); regenerating", path, e)
        return None
    if stored != meta:
        logger.warning("Teacher label cache %s has no matching settings/prompts; regenerating", path)
        return None
    n = len(prompts)
    if len(rows) != n or any("finished" not in r or "response" not in r for r in rows):
        logger.info("Cache incomplete (%d != %d) or unflagged, regenerating", len(rows), n)
        return None
    if any(r.get("prompt") != p for r, p in zip(rows, prompts)):
        logger.warning("Cached prompts differ from current prompts; regenerating")
        return None
    return [r["response"] for r in rows], [bool(r["finished"]) for r in rows]


def save_label_cache(path: Path, meta: dict, prompts, responses, finished) -> None:
    with open(path, "w") as f:
        for p, r, fin in zip(prompts, responses, finished):
            f.write(json.dumps({"prompt": p, "response": r, "finished": fin}) + "\n")
    path.with_suffix(".meta.json").write_text(
        json.dumps({**meta, "prompts_sha256": prompts_digest(prompts)}))
    logger.info("Teacher labels cached to %s", path)


class SFTDataset(torch.utils.data.Dataset):
    """
    Tokenizes prompt+response with prompt tokens masked to -100 in labels.
    The model only learns to predict response tokens; prompt and padding
    positions are excluded from the cross-entropy loss.
    """
    IGNORE = -100

    def __init__(self, prompts: list[str], responses: list[str], tokenizer, max_length: int,
                 finished: list[bool] | None = None):
        if finished is None:
            finished = [True] * len(responses)
        if not (len(prompts) == len(responses) == len(finished)):
            raise ValueError("prompts, responses and finished must have the same length")
        eos = tokenizer.eos_token or ""
        input_ids_list, attn_list, label_list = [], [], []
        for prompt, response, done in zip(prompts, responses, finished):
            prompt_len = len(tokenizer.encode(prompt, add_special_tokens=True))

            # End token only on complete answers: a truncated answer must not
            # teach the model to stop mid-sentence.
            full = tokenizer(
                prompt + " " + response + (eos if done else ""),
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            ids = full["input_ids"][0]
            mask = full["attention_mask"][0]

            labels = ids.clone()
            # First real token: padding may be on the left (sft.py sets
            # padding_side="left"), so the prompt starts after the pad run.
            start = int(mask.nonzero()[0])
            labels[: start + prompt_len] = self.IGNORE
            labels[mask == 0] = self.IGNORE

            input_ids_list.append(ids)
            attn_list.append(mask)
            label_list.append(labels)

        self.input_ids = torch.stack(input_ids_list)
        self.attention_mask = torch.stack(attn_list)
        self.labels = torch.stack(label_list)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }
