"""Keep packed SFT input columnar from disk through the training data loader."""

import logging
from typing import Any

import numpy as np
import pyarrow as pa
import torch
from datasets import Dataset
from transformers import PreTrainedTokenizerBase

from halo.data.collators.packing import DataCollatorWithPacking
from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

logger = logging.getLogger(__name__)


def _supported(dataset: Dataset) -> bool:
    if type(dataset) is not Dataset or dataset.format["type"] is not None:
        return False
    names = set(dataset.column_names)
    if names - {"labels"} != {"input_ids", "seq_lengths"} or set(dataset.format["columns"]) != names:
        return False
    for column in dataset.data.schema:
        if not pa.types.is_list(column.type) or column.type.value_type not in (pa.int32(), pa.int64()):
            return False
        values = dataset.data.column(column.name)
        if values.null_count or any(chunk.values.null_count for chunk in values.chunks):
            return False
    return True


def _ordinary_padding(tokenizer) -> bool:
    return (
        isinstance(tokenizer, PreTrainedTokenizerBase)
        and getattr(tokenizer.pad, "__func__", None) is PreTrainedTokenizerBase.pad
        and getattr(tokenizer._pad, "__func__", None) is PreTrainedTokenizerBase._pad
        and tokenizer.padding_side == "right"
        and tokenizer.model_input_names[0] == "input_ids"
        and "attention_mask" in tokenizer.model_input_names
        and tokenizer.pad_token_id is not None
        and tokenizer.pad_token_id >= 0
    )


def packed_training_view(train, evaluation, collator):
    """Opt in after metadata checks and example logging. Dataset indexing and sampler ownership stay with HF."""
    if (
        not env_flag("HALO_RANKED_TEXT")
        or type(collator) is not DataCollatorWithPacking
        or not collator.flatten_to_single_row
        or not _supported(train)
        or (evaluation is not None and not _supported(evaluation))
        or not _ordinary_padding(collator.tokenizer)
    ):
        return train, evaluation, collator
    packed = _ColumnarPack(
        tokenizer=collator.tokenizer,
        return_seq_idx=collator.return_seq_idx,
        emit_varlen_always=collator.emit_varlen_always,
        emit_varlen_on_flash_restart=collator.emit_varlen_on_flash_restart,
        emit_varlen_one_document=collator.emit_varlen_one_document,
    )
    packed.allow_cross_document_linear_attention = collator.allow_cross_document_linear_attention
    logger.info("Using columnar packed batches for SFT")
    return train.with_format("numpy"), None if evaluation is None else evaluation.with_format("numpy"), packed


def _dense(rows: list[dict]) -> bool:
    """Require complete, positive-length partitions per row. Hand anything else to the normal checks."""
    if not rows:
        return False
    names = rows[0].keys()
    if names - {"labels"} != {"input_ids", "seq_lengths"}:
        return False
    for row in rows:
        if row.keys() != names or not all(
            isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype.kind == "i" for v in row.values()
        ):
            return False
        size = len(row["input_ids"])
        lengths = row["seq_lengths"]
        if not size or ("labels" in row and len(row["labels"]) != size) or not len(lengths):
            return False
        if lengths.min() <= 0 or lengths.max() > size or lengths.sum() != size:
            return False
    return True


def _join(rows: list[dict], name: str) -> np.ndarray:
    # Own the output even for a single row. Neither masking nor the model can write to the input mapping.
    return np.concatenate([row[name] for row in rows], dtype=np.int64)


class _ColumnarPack(DataCollatorWithPacking):
    """Flatten the packed rows in sampler order. Every document boundary is already known from the bake."""

    def torch_call(self, examples: list[dict]) -> dict[str, Any]:
        if not self.flatten_to_single_row or not _dense(examples):
            return super().torch_call(
                [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in row.items()} for row in examples]
            )
        ids = _join(examples, "input_ids")
        lengths = _join(examples, "seq_lengths")
        cuts = np.empty(len(lengths) + 1, dtype=np.int64)
        cuts[0] = 0
        np.cumsum(lengths, out=cuts[1:])
        starts = cuts[:-1]
        if "labels" in examples[0]:
            labels = _join(examples, "labels")
        else:
            labels = ids.copy()
            pad = self.tokenizer.pad_token_id
            if pad != self.tokenizer.eos_token_id:
                labels[labels == pad] = LABEL_IGNORE_INDEX
        labels[starts] = LABEL_IGNORE_INDEX

        # Discrete derivative of the concatenated ramps. After a document of length L the increment is 1-L.
        positions = np.ones(len(ids), dtype=np.int64)
        positions[0] = 0
        positions[starts[1:]] -= lengths[:-1]
        positions.cumsum(out=positions)
        batch = {
            "input_ids": torch.from_numpy(ids.reshape(1, -1)),
            "labels": torch.from_numpy(labels.reshape(1, -1)),
            "position_ids": torch.from_numpy(positions.reshape(1, -1)),
        }
        if self.return_seq_idx:
            seq = np.zeros(len(ids), dtype=np.int32)
            seq[starts[1:]] = 1
            seq.cumsum(out=seq)
            batch["seq_idx"] = torch.from_numpy(seq.reshape(1, -1))
        if self.emit_varlen_always or (
            self.emit_varlen_on_flash_restart if len(lengths) > 1 else self.emit_varlen_one_document
        ):
            batch["cu_seq_lens_q"] = batch["cu_seq_lens_k"] = torch.from_numpy(cuts.astype(np.int32))
            batch["max_length_q"] = batch["max_length_k"] = int(lengths.max())
        return batch
