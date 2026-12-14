"""Recreate a disjoint 10k-row SFT input or verify one already on disk."""

import argparse
import hashlib
import struct
from pathlib import Path

import pyarrow.parquet as pq
from check_results import require
from huggingface_hub import HfFileSystem

REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SOURCE = f"datasets/HuggingFaceFW/fineweb-edu@{REV}/sample/10BT/000_00000.parquet"
DIGEST = "dae094359c5b92090d565b652f36f49850b8617b9e2a45112099d132e1bd35c9"


def verify(table):
    require(table.column_names == ["id", "text"] and len(table) == 10_000, "Expected a 10k document sample")
    digest = hashlib.sha256()
    for key in ("id", "text"):
        for value in table[key].to_pylist():
            data = value.encode()
            digest.update(struct.pack("<I", len(data)))
            digest.update(data)
    require(digest.hexdigest() == DIGEST, "The SFT input differs from the pinned rows")


def sample(path):
    if path.is_file():
        verify(pq.read_table(path))
        return
    start, stop = 301_000, 311_000
    with HfFileSystem(token=False).open(SOURCE, "rb") as source:
        reader = pq.ParquetFile(source)
        indices = []
        offset = first = 0
        for i in range(reader.num_row_groups):
            n = reader.metadata.row_group(i).num_rows
            if offset + n > start:
                if not indices:
                    first = offset
                indices.append(i)
            offset += n
            if offset >= stop:
                break
        table = reader.read_row_groups(indices, columns=["id", "text"]).slice(start - first, stop - start)
    verify(table)
    pq.write_table(table, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    sample(parser.parse_args().path)
