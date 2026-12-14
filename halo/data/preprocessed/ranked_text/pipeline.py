"""Ordered bounded raw-text map. Encoding and packing can overlap without changing map windows."""

import logging
import uuid
from collections.abc import Iterator
from contextlib import closing
from itertools import chain
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset

from halo.data.pipeline.coordinated_map import dataset_map_scratch, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.ranked_text.loader import RankedTokenizer, enabled
from halo.data.preprocessed.ranked_text.packing import pack_batches
from halo.data.preprocessed.ranked_text.pages import UnsupportedLayout, token_batches
from halo.data.preprocessed.ranked_text.source import ParquetSource
from halo.data.preprocessed.ranked_text.storage import write_train

logger = logging.getLogger(__name__)
_BUFFER_LIMIT = 768 << 20


def _documents(batches: Iterator[pa.ListArray]) -> Iterator[pa.RecordBatch]:
    """The ordinary tokenize_dataset contract includes an all-ones int8 mask.

    Every page can share a prefix of the same immutable buffer for that column.
    """
    ones = pa.py_buffer(b"")
    for ids in batches:
        length = len(ids.values)
        if length > ones.size:
            ones = pa.py_buffer(b"\x01" * max(length, 2 * ones.size))
        values = pa.Array.from_buffers(pa.int8(), length, [None, ones])
        mask = pa.ListArray.from_arrays(ids.offsets, values)
        yield pa.RecordBatch.from_arrays([ids, mask], names=["input_ids", "attention_mask"])


def _collect(batches: Iterator[pa.RecordBatch], split: str, scratch: str) -> Dataset | None:
    """Keep small outputs in memory and spill a larger result into the caller's scratch lifetime."""
    buffered = []
    size = 0
    name = uuid.uuid4().hex
    for batch in batches:
        if not len(batch):
            continue
        buffered.append(batch)
        size += batch.nbytes
        if size > _BUFFER_LIMIT:
            path = str(Path(scratch) / f"{name}.arrow")
            with pa.OSFile(path, "wb") as sink, pa.ipc.new_stream(sink, batch.schema) as writer:
                for part in chain(buffered, batches):
                    writer.write_batch(part)
            return Dataset.from_file(path, split=split)
    if not buffered:
        return None
    return Dataset(pa.Table.from_batches(buffered), split=split, fingerprint=name)


def ranked_split(
    dataset,
    tokenizer,
    config: PreprocessingConfig,
    split: str,
    *,
    pack_window: int = 0,
    staging_dir: str | None = None,
) -> Dataset | None:
    if not isinstance(tokenizer, RankedTokenizer) or not isinstance(dataset, ParquetSource):
        return None
    scratch = dataset_map_scratch()
    encoder = tokenizer.encoder_for(config)
    if scratch is None or encoder is None or not enabled() or not dataset.supports(config.text_field):
        return None
    if pack_window and (config.packing_strategy != "bfd" or not 0 < config.max_length <= 65536):
        return None
    workers = resolve_map_num_proc(config.num_proc)
    # The writer already consumes ordered windows. Let it pack them too, while
    # the other workers decode pages. One worker handles both stages serially.
    packers = int(bool(pack_window) and workers > 1)
    readers = max(1, workers - packers)
    eos = encoder.eos if config.append_eos else None
    accepted = 0
    dataset.check()

    def documents(plain):
        if plain:
            yield from token_batches(dataset.path, config.text_field, encoder, eos, readers)
        else:
            with pq.ParquetFile(dataset.path, memory_map=True) as file:
                for batch in file.iter_batches(batch_size=1024, columns=[config.text_field], use_threads=False):
                    yield encoder.encode(batch.column(0), eos)

    def counted(plain):
        nonlocal accepted
        for ids in documents(plain):
            accepted += len(ids)
            yield ids

    def run(plain):
        with closing(counted(plain)) as pages:
            out = (
                pack_batches(encoder.lib, pages, config.max_length, pack_window, packers)
                if pack_window
                else _documents(pages)
            )
            with closing(out):
                if staging_dir is not None:
                    return write_train(out, staging_dir)
                return _collect(out, split, scratch)

    logger.info(f"Tokenizing {split} with ranked text ({readers} readers and {packers} packers)")
    try:
        output = run(True)
    except UnsupportedLayout:
        # Never expose a partial prefix or count rows twice if a late page needs Arrow.
        logger.info("Restarting the entire split with the Arrow Parquet reader")
        dataset.check()
        accepted = 0
        output = run(False)
    dataset.check()
    if output is None:
        raise ValueError(f"Every example in the '{split}' split was dropped during tokenization ({len(dataset)} → 0)")
    report_rejected_rows(len(dataset), accepted, f"tokenization of '{split}'")
    return output
