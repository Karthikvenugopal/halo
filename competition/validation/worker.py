"""One CPU sandbox, one immutable public vocabulary and one candidate binary."""

import argparse
import hashlib
import itertools
import json
import logging
import os
import random
import struct
import sys
import time
from array import array
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
from counterexample import challenge
from differential import cases
from firecrawl_cases import replay
from huggingface_hub import snapshot_download
from ranked_text.codec import Encoder
from transformers import AutoTokenizer


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def scalar_contexts():
    for start, end in ((0, 0xD800), (0xE000, 0x110000)):
        for code in range(start, end):
            yield f"AB{chr(code)}aZ {chr(code)}x"


def boundary_contexts():
    """Move the delicate seam across all the lanes of a 32-byte cut mask."""
    hinges = ["\x00", "é", "ᾈ", "ᵃ", "ſ", "‘", "İ", "汉", "א", "₈", "\u0301", "३", "字", "\r\n", "ß", "🧭"]
    left = ["ABC", "abc", "   ", ".A", "1", "12", "123", "12345", "o'clock", "a'LL", "--", " > ", "\t"]
    right = ["Xyz", "LL", "123", "s", " \t/", "s're", "\n\n\n", "42'", "!!!/"]
    for index, (before, mid, after) in enumerate(itertools.product(left, hinges, right)):
        for offset in range(32):
            # Vary the pretokenizer state as well as the byte alignment.
            filler = ("t" if index % 2 else " ") * offset
            yield filler + before + mid + after + (" example." * 5)


def vocabulary_cases(backend):
    for i in range(0, backend.get_vocab_size(), 512):
        ids = [[j] for j in range(i, min(i + 512, backend.get_vocab_size()))]
        for word in backend.decode_batch(ids, skip_special_tokens=False):
            if word:
                yield word


def check_stream(test, backend, encoder):
    """Compare every ID before summarizing. A digest alone never decides equality."""
    inputs = hashlib.sha256()
    ids = hashlib.sha256()
    n = count = 0
    test = iter(test)
    while texts := list(itertools.islice(test, 512)):
        reference = backend.encode_batch_fast(texts, add_special_tokens=False)
        expected = [item.ids for item in reference]
        for dtype in (pa.string(), pa.large_string()):
            column = pa.array([None, "", "skip", *texts, None], type=dtype).slice(3, len(texts))
            actual = encoder.encode(column).to_pylist()
            if expected != actual:
                index = next(i for i, (x, y) in enumerate(itertools.zip_longest(expected, actual)) if x != y)
                raise ValueError(f"First mismatch at {n + index} in {dtype}, input {texts[index][:120]!r}")
        values = array("I")
        for text, row in zip(texts, expected, strict=True):
            raw = text.encode()
            inputs.update(struct.pack("<I", len(raw)))
            inputs.update(raw)
            values.append(len(row))
            values.extend(row)
            count += len(row)
        ids.update(values.tobytes())
        n += len(texts)
    return {
        "cases": n,
        "token_ids": count,
        "layouts": 2,
        "input_sha256": inputs.hexdigest(),
        "ids_sha256": ids.hexdigest(),
    }


def run(root, spec, out, corpus):
    if sys.byteorder != "little" or array("I").itemsize != 4 or not __debug__:
        raise RuntimeError("Requires little-endian 32-bit IDs and enabled assertions")
    started = time.perf_counter()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    model = spec["model"]
    directory = root / "halo/data/preprocessed/ranked_text"
    grammar = directory / spec["directory"]
    details = json.loads((grammar / "grammar.json").read_text())
    if (
        sha(grammar / "grammar.bin") != spec["grammar_sha256"]
        or details["grammar"] != spec["grammar_sha256"]
        or sha(directory / "linux-x86_64.so") != spec["binary_sha256"]
    ):
        raise ValueError("The uploaded grammar or shared object changed")
    if spec.get("local"):
        source = Path(spec["local"])
    else:
        source = Path(
            snapshot_download(
                repo_id=model,
                revision=spec["revision"],
                allow_patterns=[
                    *details["files"],
                    "chat_template.jinja",
                    "merges.txt",
                    "vocab.json",
                    "generation_config.json",
                ],
                token=False,
                max_workers=3,
            )
        )
    for name, digest in details["files"].items():
        if sha(source / name) != digest:
            raise ValueError(f"Unexpected public tokenizer file {name}")
    hf = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    tokenizer = hf.backend_tokenizer
    encoder = Encoder(Path(spec["library"]) if spec.get("local") else directory / "linux-x86_64.so", grammar)
    proof = challenge((grammar / "grammar.bin").read_bytes(), tokenizer, encoder)
    if proof["rejected"]:
        logging.info("Rejected the earlier rule for %s generated inputs", proof["rejected"])
    entries = [t.content for _, t in sorted(tokenizer.get_added_tokens_decoder().items())]
    suites = {
        "mixed": cases(random.Random(82), entries, 40000),
        "scalars": scalar_contexts(),
        "boundary": boundary_contexts(),
        "vocabulary": vocabulary_cases(tokenizer),
    }
    results = {}
    for key, tests in suites.items():
        result = check_stream(tests, tokenizer, encoder)
        logging.info("%s %s %d cases passed", model, key, result["cases"])
        results[key] = result
    web = replay(corpus, hf, encoder) if corpus else None
    if web:
        (out / "web.json").write_text(json.dumps(web, indent=2, sort_keys=True) + "\n")
    return {
        "model": model,
        "revision": spec["revision"],
        "grammar_sha256": details["grammar"],
        "binary_sha256": sha(Path(spec["library"])) if spec.get("local") else spec["binary_sha256"],
        "versions": {key: version(key) for key in ("tokenizers", "transformers", "pyarrow")},
        "control": proof,
        "suites": results,
        "web": None
        if not web
        else {
            **{
                k: web[k]
                for k in ("snapshots", "documents", "representations", "checks", "rows", "token_ids", "sliced")
            },
            "evidence_sha256": sha(out / "web.json"),
        },
        "elapsed_s": round(time.perf_counter() - started, 6),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--corpus", type=Path, nargs="*", default=[])
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    options.out.mkdir(parents=True, exist_ok=True)
    receipt = run(Path.cwd(), json.loads(options.spec.read_text()), options.out, options.corpus)
    (options.out / "cpu.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
