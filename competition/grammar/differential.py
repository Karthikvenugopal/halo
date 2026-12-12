"""Compare all decoded rows, including adversarial Unicode and cuts of Arrow slices."""

import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path

import pyarrow as pa
from ranked_text.codec import Encoder
from transformers import AutoTokenizer


def cases(rng, special, count):
    yield from ("aaaabbcd", "> </", "\n\n\n", "   ", "\t" * 400, "\u0897\u0317", "İ'ſ ÉCLAIR", "\x00a\x00", " 🐟")
    for s in special:
        yield s
        yield "x " + s + "xyz"
        yield s + s + s
        yield "C\u0327" + s + "e\u0301"
    for c in ("a", "🗣", "▁", "0", "A", " ", "🙂", "\r", "\t", "/", "ར", "\u0301", "\u2603", "\x00"):
        for n in (2, 3, 4, 7, 8, 9, 13, 15, 16, 17, 31, 32, 33, 63, 64, 65, 113, 919, 4097):
            yield c * n
    for p in itertools.product(
        (" ", "a", "B", "5", "\n", "!", "\r", "ǅ", "ก", "ᵃ", "\u0308", "'", "\u00a0", "/"), repeat=4
    ):
        yield "".join(p)
    vals = [
        "\u0308",
        "a",
        "L",
        "Ú",
        "⚡️",
        "🙂",
        "/",
        " ",
        "\n",
        "\t",
        "\r",
        "\u0307",
        "\u0340",
        "Ｌ",
        "Ə",
        "漢字",
        "פ",
        "č",
        "ǅ",
        "ឥ",
        "[",
        "<",
        "'ll",
        "RE",
        "1",
        "²",
        "°",
        "_",
        "!",
        "©",
        "\x00",
        "\u2028",
        "\u2029",
        "\u2581",
        "ⓠ",
        "\u03c2",
        "ß",
    ]
    for _ in range(count):
        v = "".join(rng.choices(vals, k=rng.randint(1, 60)))
        c = rng.randrange(0x110000)
        if c not in range(0xD800, 0xE000):
            v += chr(c)
        yield v


def check(texts, encoder, baseline):
    for dtype in [pa.string(), pa.large_string()]:
        batch = pa.array([None, "", None] + texts + [None], type=dtype).slice(3, len(texts))
        actual = encoder.encode(batch).to_pylist()
        for i, (want, got) in enumerate(zip(baseline, actual, strict=True)):
            if want.ids != got:
                raise AssertionError((repr(texts[i])[:200], want.ids[:64], got[:64]))


def test_model(inputs, compiled, library, track, count, scalars):
    tok = AutoTokenizer.from_pretrained(
        inputs / track, trust_remote_code=False, local_files_only=True
    ).backend_tokenizer
    enc = Encoder(library, compiled / track)
    entries = [t.content for t in tok.get_added_tokens_decoder().values()]
    tests = cases(random.Random(82), entries, count)
    if scalars:
        tests = itertools.chain(
            tests, (f"AB{chr(i)}aZ {chr(i)}x" for i in range(0x110000) if not 0xD800 <= i < 0xE000)
        )
    seen = tokens = 0
    while batch := list(itertools.islice(tests, 512)):
        baseline = tok.encode_batch_fast(batch, add_special_tokens=False)
        check(batch, enc, baseline)
        seen += len(batch)
        tokens += sum(len(x.ids) for x in baseline)
    print(  # noqa: T201 - machine-readable CLI result
        json.dumps(
            {
                "model": track,
                "cases": seen,
                "ids": tokens,
                "layouts": 2,
                "source": hashlib.sha256(library.read_bytes()).hexdigest(),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--library", type=Path, default=None)
    parser.add_argument("--scalars", action="store_true")
    parser.add_argument("--count", type=int, default=40000)
    parser.add_argument("--tracks", nargs="+", default=["opt-mistral", "opt-gemma", "opt-hf", "opt-nemotron"])
    args = parser.parse_args()
    for track in args.tracks:
        test_model(
            args.root / "inputs",
            args.root / "grammars",
            args.library or args.root / "libtext.dylib",
            track,
            args.count,
            args.scalars,
        )
