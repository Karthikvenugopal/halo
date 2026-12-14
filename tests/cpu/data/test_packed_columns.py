"""Differential tests of the opt-in SFT data loader on packed Arrow records."""

import itertools
import random

import numpy as np
import pytest
import torch
from datasets import Dataset, load_from_disk
from tokenizers import Tokenizer, models
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast

from halo.data.collators.packed_columns import packed_training_view
from halo.data.collators.packing import DataCollatorWithPacking


def _tokenizer(same=False):
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<eos>" if same else "<pad>", eos_token="<eos>", unk_token="<unk>"
    )


def _check(actual, expected):
    assert list(actual) == list(expected)
    for key, reference in expected.items():
        value = actual[key]
        if isinstance(reference, torch.Tensor):
            assert isinstance(value, torch.Tensor)
            torch.testing.assert_close(value, reference, rtol=0, atol=0, check_stride=True)
        else:
            assert type(value) is type(reference) and value == reference
    if "cu_seq_lens_q" in actual:
        assert actual["cu_seq_lens_q"] is actual["cu_seq_lens_k"]
    assert actual["input_ids"].data_ptr() != actual["labels"].data_ptr()


@pytest.mark.parametrize(("same", "baked"), itertools.product([True, False], repeat=2))
@pytest.mark.parametrize(("seq", "always", "flash", "one"), itertools.product([True, False], repeat=4))
def test_packed_columns(monkeypatch, same, baked, seq, always, flash, one):
    monkeypatch.setenv("HALO_RANKED_TEXT", "1")
    original = DataCollatorWithPacking(_tokenizer(same), seq, always, flash, one)
    original.allow_cross_document_linear_attention = True
    data = {"input_ids": [[7, 1, 0, 3, 1], [42, 1], [1], [33, 57, 1, 0, 1]], "seq_lengths": [[2, 1, 2], [2], [1], [5]]}
    if baked:
        data["labels"] = [[20, -100, 1, 1, 9], [40, -100], [20], [-100, 57, 1, 0, 1]]
    source = Dataset.from_dict(data)
    train, evaluation, candidate = packed_training_view(source, source.select([2, 1]), original)
    assert candidate is not original and candidate.allow_cross_document_linear_attention
    assert isinstance(train[0]["input_ids"], np.ndarray) and isinstance(source[0]["input_ids"], list)
    for indices in ([1], [2], [0], [0, 3], [1, 1], [3, 1, 2, 0, 2]):
        records = train.__getitems__(indices)
        _check(candidate(records), original(source.__getitems__(indices)))
        _check(candidate(records), original(source.__getitems__(indices)))
    _check(candidate(evaluation.__getitems__([1, 0])), original(source.__getitems__([1, 2])))


@pytest.mark.parametrize("workers", [0, 2])
def test_disk_split_sampler_order(tmp_path, monkeypatch, workers):
    monkeypatch.setenv("HALO_RANKED_TEXT", "1")
    rng = random.Random(113)
    examples = []
    for _ in range(44):
        lengths = [rng.randint(1, 95) for _ in range(rng.randint(1, 50))]
        examples.append({"input_ids": rng.choices(range(47), k=sum(lengths)), "seq_lengths": lengths})
    Dataset.from_list(examples).save_to_disk(str(tmp_path))
    source = load_from_disk(str(tmp_path)).select(rng.choices(range(44), k=33))
    original = DataCollatorWithPacking(_tokenizer(), return_seq_idx=True, emit_varlen_always=True)
    train, evaluation, candidate = packed_training_view(source, None, original)
    assert evaluation is None and candidate is not original
    reference = DataLoader(source, batch_size=4, collate_fn=original)
    loader = DataLoader(train, batch_size=4, collate_fn=candidate, num_workers=workers)
    for actual, expected in zip(loader, reference, strict=True):
        _check(actual, expected)


def test_unsupported_splits_preserve_the_original_objects(monkeypatch):
    source = Dataset.from_dict({"input_ids": [[7, 1]], "seq_lengths": [[2]]})
    original = DataCollatorWithPacking(_tokenizer())
    monkeypatch.delenv("HALO_RANKED_TEXT", raising=False)
    assert packed_training_view(source, None, original)[2] is original
    monkeypatch.setenv("HALO_RANKED_TEXT", "1")
    for split in (
        source.add_column("extra", [[7, 9]]),
        source.remove_columns("seq_lengths"),
        source.with_format("torch"),
        Dataset.from_dict({"input_ids": [[2, None]], "seq_lengths": [[2]]}),
        Dataset.from_dict({"input_ids": [[1.5, 2.5]], "seq_lengths": [[2]]}),
    ):
        train, evaluation, collator = packed_training_view(source, split, original)
        assert train is source and evaluation is split and collator is original
    original.flatten_to_single_row = False
    assert packed_training_view(source, None, original)[2] is original


def test_incomplete_partition_uses_the_ordinary_path(monkeypatch):
    monkeypatch.setenv("HALO_RANKED_TEXT", "1")
    original = DataCollatorWithPacking(_tokenizer(), return_seq_idx=True, emit_varlen_always=True)
    source = Dataset.from_dict({"input_ids": [[2, 1, 5], [3, 7]], "seq_lengths": [[1, 1], [1, 0, 1]]})
    train, _, candidate = packed_training_view(source, None, original)
    _check(candidate(train.__getitems__([0, 1])), original(source.__getitems__([0, 1])))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
