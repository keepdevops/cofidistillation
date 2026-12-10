"""The save-time tokenizer reload check raises on an unloadable tokenizer and passes a good one."""
from __future__ import annotations

import inspect
import json
import logging

import pytest

pytest.importorskip("tokenizers")
from tokenizers import Tokenizer, models  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from distill.compute.training.backends import alignment_common, forward, minillm, sft, unsloth_trainer  # noqa: E402
from distill.compute.training.backends.tokenizer_check import TOKENIZER_CONFIG, assert_tokenizer_loads  # noqa: E402


def saved_tokenizer(path):
    vocab = {"<unk>": 0, "<eos>": 1, "a": 2}
    fast = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
                                   unk_token="<unk>", eos_token="<eos>")
    fast.save_pretrained(path)
    return path


def test_good_tokenizer_passes(tmp_path):
    assert_tokenizer_loads(saved_tokenizer(tmp_path))


def test_list_format_extra_special_tokens_raises_and_logs(tmp_path, caplog):
    saved_tokenizer(tmp_path)
    cfg_path = tmp_path / TOKENIZER_CONFIG
    cfg = json.loads(cfg_path.read_text())
    cfg["extra_special_tokens"] = ["<|im_start|>", "<|im_end|>"]  # what transformers saved in March
    cfg_path.write_text(json.dumps(cfg))
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="cannot be loaded back"):
        assert_tokenizer_loads(tmp_path)
    assert any("does not reload" in r.message for r in caplog.records)


def test_folder_without_a_tokenizer_is_a_warning_not_a_crash(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        assert_tokenizer_loads(tmp_path)
    assert any("nothing to reload-check" in r.message for r in caplog.records)


@pytest.mark.parametrize("module", [sft, forward, minillm, alignment_common, unsloth_trainer])
def test_every_tokenizer_save_site_is_checked(module):
    assert "assert_tokenizer_loads(" in inspect.getsource(module)
