"""MLX backend helpers: dataset preparation (with teacher precompute) and student setup."""
import logging

from distill.data.pipeline import (
    load_dataset_split,
    format_prompt_full,
    format_multiturn_full,
    pretokenize,
    validate_dataset_schema,
)
from .mlx_memory import memory_safe_precomp_bs
from .mlx_precompute import precompute_teacher_logits
from distill.infra.cli_common import datasets_cache_dir

LOG = logging.getLogger(__name__)


def prepare_dataset(args, teacher_model, teacher_tokenizer):
    """Load dataset, format texts, pre-tokenize, and run teacher precompute.

    Returns (all_input_ids, all_attention_mask, all_teacher_topk_values,
              all_teacher_topk_indices, n_samples, seq_len, K).
    """
    import random as _random
    ds_cache = datasets_cache_dir(args)
    LOG.info("Loading dataset: %s", args.dataset)
    train_split = load_dataset_split(args.dataset, args.max_samples, ds_cache, args.offline)
    LOG.info("Train samples: %d", len(train_split))
    validate_dataset_schema(train_split, args.dataset, logger=LOG)

    if args.multi_turn_ratio > 0.0:
        texts = []
        for ex in train_split:
            if _random.random() < args.multi_turn_ratio:
                texts.append(format_multiturn_full(ex, max_turns=4))
            else:
                texts.append(format_prompt_full(ex))
        n_mt = sum(1 for t in texts if "<|im_start|>" in t)
        LOG.info("Multi-turn formatting: %d/%d samples (ratio=%.2f)",
                 n_mt, len(texts), args.multi_turn_ratio)
    else:
        texts = [format_prompt_full(ex) for ex in train_split]

    LOG.info("Pre-tokenizing %d samples...", len(texts))
    all_input_ids, all_attention_mask = pretokenize(teacher_tokenizer, texts)
    n_samples, seq_len = len(texts), all_input_ids.shape[1]
    LOG.info("Pre-tokenization complete.")

    K = args.topk_logits
    _initial_bs = args.precomp_bs if args.precomp_bs > 0 else min(max(args.batch_size * 4, 8), 32)
    vocab_size = (
        teacher_model.model.embed_tokens.weight.shape[0]
        if hasattr(getattr(teacher_model, "model", None), "embed_tokens")
        else len(teacher_tokenizer)
    )
    precomp_bs = memory_safe_precomp_bs(_initial_bs, seq_len, vocab_size)
    LOG.info("Pre-computing teacher top-%d logits for %d samples (precomp_bs=%d, vocab=%d)...",
             K, n_samples, precomp_bs, vocab_size)
    topk_values, topk_indices = precompute_teacher_logits(
        teacher_model, all_input_ids, n_samples, seq_len, K, precomp_bs, logger=LOG,
    )
    return all_input_ids, all_attention_mask, topk_values, topk_indices, n_samples, seq_len, K


def setup_student(args, student_path, mlx_load, linear_to_lora_layers):
    """Load student model and apply LoRA. Returns (student_model, student_tokenizer)."""
    LOG.info("Loading student: %s", student_path)
    student_model, student_tokenizer = mlx_load(student_path)
    LOG.info("Applying LoRA (r=%d) to student...", args.lora_r)
    lora_config = {"rank": args.lora_r, "scale": 20.0, "dropout": 0.0}
    student_model.freeze()  # LoRA trains only the adapters; without this every base weight trains too
    num_blocks = len(list(student_model.model.layers)) if hasattr(student_model, "model") else 24
    linear_to_lora_layers(student_model, num_blocks, lora_config)
    student_model.train()
    from mlx.utils import tree_flatten  # mlx stays a lazy import in this module
    trainable = tree_flatten(student_model.trainable_parameters())
    LOG.info("LoRA applied: %d trainable tensors, %.2fM trainable parameters.",
             len(trainable), sum(v.size for _, v in trainable) / 1e6)
    return student_model, student_tokenizer
