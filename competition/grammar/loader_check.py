"""Measure the packed Arrow-to-batch stage separately. No model operations are timed here."""

import argparse
import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from statistics import median

import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoTokenizer

from halo.data.collators.packed_columns import packed_training_view
from halo.data.collators.packing import DataCollatorWithPacking
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.ranked_text.loader import load_ranked_tokenizer
from halo.data.preprocessed.ranked_text.packing import pack_batches
from halo.data.preprocessed.ranked_text.pages import token_batches
from halo.data.preprocessed.ranked_text.storage import write_train
from halo.models.segment_markers import segment_markers_for


def prepare(path, text, width, folder):
    options = PreprocessingConfig(
        model_name_or_path=path, mode="text", pack_sequences=True, max_length=width, packing_strategy="bfd"
    )
    tokenizer = load_ranked_tokenizer(options)
    assert tokenizer is not None
    encoder = tokenizer.encoder_for(options)
    pages = token_batches(text, "text", encoder, encoder.eos, 8)
    return write_train(pack_batches(encoder.lib, pages, width, 1000, 0), folder)


def batch_digest(loader):
    digest = hashlib.sha256()
    total = 0
    supervised = 0
    for batch in loader:
        for key, value in batch.items():
            digest.update(key.encode())
            if isinstance(value, torch.Tensor):
                digest.update(str((value.dtype, tuple(value.shape))).encode())
                digest.update(value.contiguous().numpy().tobytes())
            else:
                digest.update(str((type(value), value)).encode())
        total += batch["input_ids"].numel()
        supervised += int((batch["labels"] != -100).sum())
    return digest.hexdigest(), total, supervised


def epoch(loader):
    total = 0
    start = time.perf_counter()
    for batch in loader:
        total += batch["input_ids"].numel()
    return time.perf_counter() - start, total


def profile(paths, source, baseline, args, workers):
    candidate, _, packed = packed_training_view(source, None, baseline)
    assert packed is not baseline
    # The identical sampler includes the last, possibly partial batch. Include worker start and teardown.
    order = torch.randperm(len(source), generator=torch.Generator().manual_seed(842)).tolist()
    kwargs = {"num_workers": workers, "sampler": order, "batch_size": args.batch}
    loaders = {
        "base": DataLoader(source, collate_fn=baseline, **kwargs),
        "head": DataLoader(candidate, collate_fn=packed, **kwargs),
    }
    digests = [batch_digest(loader) for loader in loaders.values()]
    assert digests[0] == digests[1]
    sha, count, supervised = digests[0]
    elapsed = {key: [] for key in loaders}
    for i in range(args.pairs):
        for side in ("head", "base") if i % 2 else ("base", "head"):
            duration, n = epoch(loaders[side])
            assert count == n
            elapsed[side].append(duration)
    return {
        "model": paths,
        "width": args.width,
        "batch": args.batch,
        "workers": workers,
        "seq_idx": baseline.return_seq_idx,
        "packed_rows": len(source),
        "tokens": count,
        "unmasked_labels": supervised,
        "batch_sha256": sha,
        "epoch_s": elapsed,
        "speedup": median(elapsed["base"]) / median(elapsed["head"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", required=True, type=Path, help="JSON object mapping names to tokenizer directories"
    )
    parser.add_argument("--text", required=True, type=Path, help="A local Parquet file with a string text column")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 2])
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    args.out.mkdir(exist_ok=True, parents=True)
    os.environ["HALO_RANKED_TEXT"] = "1"
    results = []
    for model, path in json.loads(args.models.read_text()).items():
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        tokenizer.padding_side = "right"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        markers = segment_markers_for(AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False))
        original = DataCollatorWithPacking(
            tokenizer,
            return_seq_idx=markers.seq_idx,
            emit_varlen_always=markers.cu_seq_lens,
            emit_varlen_on_flash_restart=True,
            emit_varlen_one_document=True,
        )
        with tempfile.TemporaryDirectory() as folder:
            source = prepare(path, args.text, args.width, folder)
            for workers in args.workers:
                result = profile(model, source, original, args, workers)
                logging.info("%s", json.dumps(result))
                results.append(result)
                (args.out / "loader.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
