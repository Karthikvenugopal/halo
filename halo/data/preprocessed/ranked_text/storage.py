"""Single-pass writer for a local, unsharded, train-only DatasetDict.

The surrounding bake holds the publisher lock and supplies the staging path. Write the
real Arrow record batches as they arrive. Close the stream before exposing the manifest.
"""

import json
import uuid
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
from datasets import Dataset, DatasetInfo, Features, config


def write_train(batches: Iterator[pa.RecordBatch], directory: str) -> Dataset | None:
    root = Path(directory)
    train = root / "train"
    train.mkdir(parents=True, exist_ok=True)
    files = []
    features = None
    while (batch := next(batches, None)) is not None:
        if not len(batch):
            continue
        if features is None:
            features = Features.from_arrow_schema(batch.schema)
        name = f"data-{len(files):05d}.arrow"
        path = train / name
        with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, features.arrow_schema) as writer:
            writer.write_batch(batch)
            while sink.tell() < 500_000_000 and (more := next(batches, None)) is not None:
                writer.write_batch(more)
        files.append({"filename": name})
    if features is None:
        return None

    # The default, unformatted Dataset state in the image's datasets 5.0.1.
    state = {
        "_data_files": files,
        "_fingerprint": uuid.uuid4().hex,
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": "train",
    }
    DatasetInfo(features=features).write_to_directory(str(train))
    (train / config.DATASET_STATE_JSON_FILENAME).write_text(json.dumps(state, indent=2))
    (root / config.DATASETDICT_JSON_FILENAME).write_text(json.dumps({"splits": ["train"]}))
    return Dataset.load_from_disk(str(train))
