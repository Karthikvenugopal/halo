"""CPU regression tests for the optional packed-text backend. No model download is needed."""

import hashlib
import json
import random
import struct

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import load_from_disk
from trl.data_utils import _pack_bfd

from halo.data.pipeline.coordinated_map import scratch_dataset_maps
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.prepare_dataset_tool import (
    PrepareDatasetArguments,
    load_input_dataset,
    require_declared_columns,
)
from halo.data.preprocessed.ranked_text import loader, pipeline
from halo.data.preprocessed.ranked_text.codec import Encoder
from halo.data.preprocessed.ranked_text.packing import pack_batches
from halo.data.preprocessed.ranked_text.pages import UnsupportedLayout, token_batches
from halo.data.preprocessed.ranked_text.source import ParquetSource
from halo.data.preprocessed.tokenization import tokenize_dataset


@pytest.fixture(scope="module")
def gemma():
    assert hashlib.sha256(loader._LIBRARY.read_bytes()).hexdigest() == loader._LIBRARY_SHA256
    return Encoder(loader._LIBRARY, loader._DIRECTORY / "gemma")


@pytest.mark.parametrize("dtype", [pa.string(), pa.large_string()])
@pytest.mark.parametrize(
    ("family", "expected"),
    [
        ("gemma", [[109], [107068], [236744, 238288], [252494], [139], [236746, 238, 236763]]),
        ("qwen", [[1406], [29, 690], [963], [146909], [262], [64, 188, 65]]),
        ("mistral", [[4688], [1062, 2259], [1101, 1204, 1129], [1240, 1159, 1151, 1187], [1293], [1097, 1000, 1098]]),
        ("nemotron", [[4688], [1062, 2259], [1101, 1204, 1129], [1240, 1159, 1151, 1187], [1293], [1097, 1000, 1098]]),
    ],
)
def test_vocabulary_seams_and_sliced_buffers(family, dtype, expected):
    enc = Encoder(loader._LIBRARY, loader._DIRECTORY / family)
    batch = pa.array(["skip", None, "\n\n\n", "> </", "e\u0301", "", "🗻", "   ", "a\x00b", "skip"], type=dtype).slice(
        1, 8
    )
    assert enc.encode(batch).to_pylist() == expected
    assert enc.encode(batch, enc.eos).to_pylist() == [x + [enc.eos] for x in expected]


def test_no_block_boundary_changes_a_parse(gemma):
    for i in range(1, 65):
        value = "3" * i + "> </" + "0" * 36
        result = gemma.encode(pa.array([value]))
        assert result.to_pylist() == [[236800] * i + [107068] + [236771] * 36]


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"\xff",
        struct.pack("<I", 20) + b"hello",
        struct.pack("<I", 2) + b"\xc0\x80",
        struct.pack("<I", 3) + b"\xed\xa0\x80",
        struct.pack("<I", 0) + b"extra",
    ],
)
def test_page_rejects_bad_size_and_utf8(gemma, payload):
    with pytest.raises(ValueError):
        gemma.encode_buffer(pa.py_buffer(payload), 1, None)


def test_invalid_arrow_offset_is_rejected(gemma):
    with pytest.raises(ValueError):
        gemma.encode_buffer(pa.py_buffer(b"ok"), 2, None, np.asarray([0, 2, 1], dtype=np.int32))


@pytest.mark.parametrize(
    ("version", "compression", "dictionary", "nullable"),
    [
        ("1.0", "snappy", False, False),
        ("1.0", "NONE", False, False),
        ("1.0", "snappy", True, True),
        ("2.0", "zstd", True, False),
    ],
)
def test_page_order_and_fallback(tmp_path, gemma, version, compression, dictionary, nullable):
    values = ["hello", None if nullable else "", "\n\n\n", " ", "> </"] * 250
    path = tmp_path / "notes.parquet"
    table = pa.table({"body": values})
    pq.write_table(
        table,
        path,
        row_group_size=201,
        compression=compression,
        use_dictionary=dictionary,
        data_page_version=version,
        data_page_size=100,
    )
    out = pa.concat_arrays(list(token_batches(path, "body", gemma, 1, 3)))
    assert out.equals(gemma.encode(table.column(0).combine_chunks(), 1))


def _case(tmp_path, monkeypatch, gemma, values):
    monkeypatch.setenv("HALO_RANKED_TEXT", "1")
    path = tmp_path / "notes.parquet"
    pq.write_table(pa.table({"text": pa.array(values, type=pa.string())}), path, use_dictionary=False)
    args = PrepareDatasetArguments(input=str(path), output=str(tmp_path / "out"))
    config = PreprocessingConfig(
        model_name_or_path="local", mode="text", max_length=32, pack_sequences=True, num_proc=2
    )
    dataset = load_input_dataset(args)
    require_declared_columns(dataset, config, str(path))
    assert isinstance(dataset["train"], ParquetSource)
    return dataset["train"], loader.RankedTokenizer("local", gemma, 0), config


def test_late_fallback_and_spill_do_not_duplicate_rows(tmp_path, monkeypatch, gemma):
    def partial(*args):
        yield gemma.encode(pa.array(["hello"]), 1)
        raise UnsupportedLayout

    data, tok, config = _case(tmp_path, monkeypatch, gemma, ["hello", "", None, "> </", "   "])
    monkeypatch.setattr(pipeline, "token_batches", partial)
    monkeypatch.setattr(pipeline, "_BUFFER_LIMIT", 1)
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        out = tokenize_dataset(data, tok, config)
        assert out[:] == {"input_ids": [[23391, 1], [107068, 1], [139, 1]], "attention_mask": [[1, 1]] * 3}
        assert out.cache_files


def test_reject_every_row_and_detect_replacement(tmp_path, monkeypatch, gemma):
    data, tok, config = _case(tmp_path, monkeypatch, gemma, [None, ""])
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        with pytest.raises(ValueError, match="Every example"):
            tokenize_dataset(data, tok, config)
        data.path.write_bytes(b"changed")
        with pytest.raises(RuntimeError, match="changed"):
            tokenize_dataset(data, tok, config)


def test_streamed_artifact_reopens_with_exact_windows(tmp_path, monkeypatch, gemma):
    values = ["hello", "", None, "> </", "   ", "\n\n\n", "3" * 110] * 275
    data, tok, config = _case(tmp_path, monkeypatch, gemma, values)
    dest = str(tmp_path / "staged")
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        result = preprocess_dataset({"train": data}, tok, config, output_dir=dest)
    reloaded = load_from_disk(dest)
    ids = gemma.encode(pa.array(values), 1)
    expected = pa.concat_tables(
        [
            _pack_bfd(pa.table({"input_ids": ids.slice(i, 1000)}), 32, on_seq_length_overflow="truncate")
            for i in range(0, len(ids), 1000)
        ]
    )
    assert list(reloaded) == ["train"]
    assert result["metadata"].total_train_examples == len(expected)
    assert reloaded["train"][:] == expected.to_pydict()
    assert result["train"][:] == reloaded["train"][:]


def test_modified_tokenizer_does_not_use_graph(tmp_path, monkeypatch):
    spec = json.loads((loader._DIRECTORY / "gemma" / "grammar.json").read_text())
    monkeypatch.setenv("HALO_RANKED_TEXT", "1")
    for f in spec["files"]:
        (tmp_path / f).write_text("{}")
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", pack_sequences=True)
    assert loader.load_ranked_tokenizer(config) is None
    config.eos_token = "other"
    assert not loader.compatible(config)


@pytest.mark.parametrize("width", [1, 7, 65, 129, 4096, 8192])
def test_stable_bfd_matches_trl_across_pages(gemma, width):
    rng = random.Random(width)
    lengths = [rng.choice([1, 3, 3, 7, 9, 35, 64, 128, rng.randint(1, min(2 * width, 4099))]) for _ in range(257)]
    values = pa.array([[i] * n for i, n in enumerate(lengths)], type=pa.list_(pa.int32()))
    pages = [values.slice(i, 31) for i in range(0, len(values), 31)]
    packed = list(pack_batches(gemma.lib, iter(pages), width, 67, 2))
    for j, batch in enumerate(packed):
        rows = pa.table({"input_ids": values.slice(j * 67, 67)})
        want = _pack_bfd(rows, width, on_seq_length_overflow="truncate")
        assert batch.to_pydict() == want.to_pydict()
    assert len(packed) == 4


def test_qwen_normalization_is_stable_at_ascii_starters():
    enc = Encoder(loader._LIBRARY, loader._DIRECTORY / "qwen")
    pad = "a word and more text " * 37
    for prefix in ("", pad, "α" + pad, "<|endoftext|>"):
        for suffix in ("", pad, "漢" + pad, "<|endoftext|>"):
            a = prefix + "e\u0301 hello A\u030a" + suffix
            b = prefix + "é hello Å" + suffix
            left, right = enc.encode(pa.array([a, b])).to_pylist()
            assert left == right


@pytest.mark.parametrize(
    ("directory", "expected"),
    [
        ("gptoss", [[854, 6090], [7633, 19354, 4388], [68, 13430], [75486, 4622]]),
        ("inkling", [[363, 6, 359], [70904, 81554, 68706], [108114], [39618, 2687]]),
        ("glimmer", [[900, 8961], [7235, 19596, 4293], [81, 7908], [78162, 5460]]),
    ],
)
def test_o200k_contractions_numbers_and_case(directory, expected):
    enc = Encoder(loader._LIBRARY, loader._DIRECTORY / directory)
    values = pa.array(["we'll", "12345678", "e\u0301", "FooBar"])
    assert enc.encode(values).to_pylist() == expected


def test_inkling_priority_can_drop_after_a_join():
    # The pair that makes "->" outranks the pair that makes "--". Reducing
    # "--" early would expose the higher-priority "---" and consume the arrow.
    enc = Encoder(loader._LIBRARY, loader._DIRECTORY / "inkling")
    assert enc.encode(pa.array(["--->", "---", "--", "->"])).to_pylist() == [
        [145041, 145026],
        [68070],
        [145041],
        [145026],
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
