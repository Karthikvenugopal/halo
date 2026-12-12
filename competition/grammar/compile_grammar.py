"""Compile a local BPE model into reachable joins, without reading a single training example."""

import argparse
import hashlib
import json
import struct
from array import array
from importlib.metadata import version
from pathlib import Path

import numpy as np
from tokenizers import Regex
from tokenizers.pre_tokenizers import Split
from transformers import AutoTokenizer

GEMMA = 0
QWEN = 1
TEKKEN = 2
O200K = 3
QWEN_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
TEKKEN_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_CONTRACTION = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
O200K_PATTERN = TEKKEN_PATTERN.replace("]+|", "]+" + _CONTRACTION + "|", 1).replace(
    r"]*|\p{N}|", "]*" + _CONTRACTION + r"|\p{N}{1,3}|", 1
)
UCD_SHA = {
    "DerivedNormalizationProps.txt": "02d8e12cea7c61a9f3cc5fbf8eaceadf8da23fe83d60c64cf647088830b810cc",
    "UnicodeData.txt": "68dfc414d28257b9b5d6ddbb8b466c768c00ebdf6cbf7784364a9b6cad55ee8f",
}
FILES = ("tokenizer.json", "tokenizer_config.json", "config.json", "special_tokens_map.json", "added_tokens.json")


def require(test, message):
    if not test:
        raise ValueError(message)


def identify(spec):
    pre, norm = spec["pre_tokenizer"], spec["normalizer"]
    model = spec["model"]
    require(
        model["type"] == "BPE"
        and all(not model.get(k) for k in ("dropout", "continuing_subword_prefix", "end_of_word_suffix")),
        "Unsupported BPE settings",
    )
    if model["byte_fallback"]:
        require(norm == {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}, "Gemma normalization")
        require(
            pre == {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False},
            "Gemma splitting",
        )
        return GEMMA
    require(pre["type"] == "Sequence" and len(pre["pretokenizers"]) == 2, "Unexpected byte-level tokenizer")
    split, bytelevel = pre["pretokenizers"]
    require(
        bytelevel["type"] == "ByteLevel" and not bytelevel["add_prefix_space"] and not bytelevel["use_regex"],
        "Unexpected byte transformation",
    )
    require(split["behavior"] == "Isolated" and not split["invert"] and split["type"] == "Split", "Unknown split")
    if split["pattern"] == {"Regex": QWEN_PATTERN} and norm == {"type": "NFC"}:
        return QWEN
    if split["pattern"] == {"Regex": O200K_PATTERN} and norm is None:
        return O200K
    require(split["pattern"] == {"Regex": TEKKEN_PATTERN} and norm is None, "Unknown byte-level expression")
    return TEKKEN


def byte_symbols():
    # The GPT-2 byte alphabet maps nonprintable bytes to consecutive scalars above Latin-1.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    rest = iter(range(256, 512))
    return [chr(b if b in visible else next(rest)) for b in range(256)]


def reachable_rules(vocab, merges):
    """Replay only the isolated product. A winning join can never have lost an endpoint earlier."""
    by_pair = {}
    names = {}
    for rank, (a, b) in enumerate(merges):
        pair = vocab[a], vocab[b]
        require(pair not in by_pair, "Duplicate pair")
        product = a + b
        names[vocab[product]] = product
        by_pair[pair] = rank, vocab[product]
    live = set()
    for target, word in names.items():
        # A missing scalar falls back to bytes. Gemma has no byte-fallback token in any join.
        if any(ch not in vocab for ch in word):
            continue
        seq = [vocab[ch] for ch in word]
        while len(seq) > 1:
            best = len(merges)
            for pos in range(len(seq) - 1):
                match = by_pair.get((seq[pos], seq[pos + 1]))
                if match is not None and match[0] < best:
                    best, result = match
                    at = pos
            if best == len(merges):
                break
            if len(seq) == 2:
                require(result == target, "Non-unique spelling")
                live.add(best)
            seq[at : at + 2] = [result]
    return [(vocab[a], vocab[b], vocab[a + b]) for rank, (a, b) in enumerate(merges) if rank in live]


def unicode_flags(ucd):
    """Measure the pinned Oniguruma classes. Mark any scalar that can disturb NFC."""
    flags = np.zeros(0x110000, dtype=np.uint32)
    for bit, expr in enumerate(
        (r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]", r"\p{L}", r"\p{N}", r"\s", r"(?i:s)")
    ):
        remove = Split(Regex(expr + "+"), behavior="removed")
        for lo, hi in ((0, 0xD800), (0xE000, 0x110000)):
            for start in range(lo, hi, 32768):
                end = min(start + 32768, hi)
                batch = "".join(map(chr, range(start, end)))
                mask = np.ones(end - start, dtype=np.uint32)
                for _, (first, last) in remove.pre_tokenize_str(batch):
                    mask[first:last] = 0
                flags[start:end] |= mask << bit
    if ucd is not None:
        for filename, expected in UCD_SHA.items():
            data = (ucd / filename).read_bytes()
            require(hashlib.sha256(data).hexdigest() == expected, "Expected Unicode 9.0.0 " + filename)
            for raw in data.decode().splitlines():
                fields = [x.strip() for x in raw.split("#", 1)[0].split(";")]
                if not fields[0]:
                    continue
                if filename == "UnicodeData.txt":
                    if int(fields[3]):
                        flags[int(fields[0], 16)] |= 64
                elif fields[1] == "NFC_QC" and fields[2] in ("N", "M"):
                    pair = [int(t, 16) for t in fields[0].split("..")]
                    flags[pair[0] : pair[-1] + 1] |= 64
    starts = np.r_[0, 1 + np.nonzero(flags[1:] != flags[:-1])[0]]
    return list(zip(starts.tolist(), flags[starts].tolist(), strict=True))


def compile_model(directory, out, ucd):
    require(
        version("tokenizers") == "0.23.1" and version("transformers") == "5.24.1", "Use the pinned tokenizer versions"
    )
    tok = AutoTokenizer.from_pretrained(directory, trust_remote_code=False, local_files_only=True)
    spec = json.loads(tok.backend_tokenizer.to_str())
    kind = identify(spec)
    model = spec["model"]
    require(model.get("ignore_merges", False) == (kind in (TEKKEN, O200K)), "Unexpected whole-piece rule")
    vocab = model["vocab"]
    require(len(set(vocab.values())) == len(vocab) and set(vocab.values()) == set(range(len(vocab))), "Sparse IDs")
    require(
        not tok.split_special_tokens
        and all(
            not any(t[k] for k in ("normalized", "lstrip", "rstrip", "single_word"))
            and t["content"].isascii()
            and t["content"]
            and t["content"][0] in "<["
            for t in spec["added_tokens"]
        ),
        "Unsupported added-token semantics",
    )
    require(kind != QWEN or ucd is not None, "Qwen requires the Unicode 9 tables")
    if kind == GEMMA:
        byte_ids = [vocab[f"<0x{b:02X}>"] for b in range(256)]
        fallback = set(byte_ids)
        require(not any(vocab[x] in fallback for a, b in model["merges"] for x in (a, b, a + b)), "Mergeable fallback")
        singles = [(ord(t), i) for t, i in vocab.items() if len(t) == 1]
        require(" " not in vocab and "▁" in vocab, "Incompatible whitespace")
        classes = []
    else:
        byte_ids = [vocab[t] for t in byte_symbols()]
        singles = []
        require(all(len(k) != 1 or v in byte_ids for k, v in vocab.items()), "Unexpected byte alphabet")
        classes = unicode_flags(ucd if kind == QWEN else None)
    joins = reachable_rules(vocab, model["merges"])
    direct = []
    if kind in (TEKKEN, O200K):
        # Direct matches precede BPE even if no sequence of merges could produce the piece.
        derived = set(byte_ids) | {x[2] for x in joins}
        reverse = {s: b for b, s in enumerate(byte_symbols())}
        direct = [
            (idx, bytes(reverse[s] for s in spelling))
            for spelling, idx in vocab.items()
            if idx not in derived and all(s in reverse for s in spelling)
        ]
    specials = spec["added_tokens"]
    data = bytearray(
        struct.pack(
            "<8I", 0x31475042, kind, len(tok), tok.eos_token_id, len(singles), len(classes), len(joins), len(specials)
        )
    )
    for part in (
        byte_ids,
        (n for row in singles for n in row),
        (n for row in classes for n in row),
        (n for row in joins for n in row),
    ):
        values = array("I", part)
        require(values.itemsize == 4 and struct.pack("=I", 1) == struct.pack("<I", 1), "Little-endian host required")
        data.extend(values.tobytes())
    for token in specials:
        s = token["content"].encode()
        data.extend(struct.pack("<II", token["id"], len(s)))
        data.extend(s)
    data.extend(struct.pack("<I", len(direct)))
    for idx, text in direct:
        data.extend(struct.pack("<II", idx, len(text)))
        data.extend(text)
    out.mkdir(parents=True, exist_ok=True)
    info = {
        "files": {
            f: hashlib.sha256((directory / f).read_bytes()).hexdigest() for f in FILES if (directory / f).is_file()
        },
        "grammar": hashlib.sha256(data).hexdigest(),
        "vocab_size": len(tok),
        "eos": tok.eos_token_id,
        "family": kind,
        "pad": tok.pad_token_id,
        "source_merges": len(model["merges"]),
        "reachable": len(joins),
    }
    (out / "grammar.bin").write_bytes(data)
    (out / "grammar.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    print(directory, "joins", len(model["merges"]), "->", len(joins), "bytes", len(data), flush=True)  # noqa: T201 - CLI build report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--ucd", type=Path)
    args = cli.parse_args()
    compile_model(args.directory, args.out, args.ucd)
