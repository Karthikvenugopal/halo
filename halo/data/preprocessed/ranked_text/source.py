"""Footer-only view of a literal local Parquet split. Paths needing conversion stay with Datasets."""

import logging
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, Features, Value

from halo.data.preprocessed.ranked_text.loader import RankedTokenizer, enabled
from halo.data.sources.loading import load_dataset_from_source
from halo.data.sources.paths import data_file_builder, parse_dataset_source

logger = logging.getLogger(__name__)


def _identity(path: Path) -> tuple[int, ...]:
    state = path.stat()
    return state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns


@dataclass(frozen=True)
class ParquetSource:
    path: Path
    identity: tuple[int, ...]
    features: Features
    rows: int

    def __len__(self) -> int:
        return self.rows

    @property
    def column_names(self) -> list[str]:
        return list(self.features)

    def supports(self, column: str) -> bool:
        field = self.features.get(column)
        return isinstance(field, Value) and field.dtype in ("string", "large_string")

    def check(self) -> None:
        if _identity(self.path) != self.identity:
            raise RuntimeError(f"Parquet input {self.path} changed while reading it")

    def materialize(self) -> Dataset:
        self.check()
        logger.info(f"Using Datasets for the full split of {self.path}")
        loaded = load_dataset_from_source(str(self.path))
        self.check()
        return loaded if isinstance(loaded, Dataset) else loaded["train"]


def open_parquet(path: str) -> ParquetSource | None:
    if not enabled():
        return None
    kind, _, local = parse_dataset_source(path)
    if (
        kind != "local"
        or data_file_builder(local) != "parquet"
        or any(c in local for c in "*?[]")
        or not Path(local).is_file()
    ):
        return None
    source = Path(local).resolve()
    identity = _identity(source)
    try:
        with pq.ParquetFile(source, memory_map=True) as parquet:
            incoming = parquet.schema_arrow
            features = Features.from_arrow_schema(incoming)
            if not parquet.metadata.num_rows or not incoming.equals(features.arrow_schema):
                return None
            view = ParquetSource(source, identity, features, parquet.metadata.num_rows)
    except (OSError, ValueError, TypeError, pa.ArrowNotImplementedError) as exc:
        logger.info(f"Using Datasets for {source} after Parquet inspection: {exc}")
        return None
    view.check()
    return view


def materialize(dataset, tokenizer):
    if isinstance(dataset, ParquetSource):
        dataset = dataset.materialize()
    if isinstance(tokenizer, RankedTokenizer):
        tokenizer = tokenizer.full_tokenizer()
    return dataset, tokenizer
