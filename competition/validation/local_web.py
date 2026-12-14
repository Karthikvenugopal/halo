"""Check the Firecrawl snapshots locally. Only load tokenizers already on disk."""

import argparse
import json
import logging
from pathlib import Path

from check_results import HERE, MODELS, read, require, sha
from firecrawl_cases import replay
from ranked_text.codec import Encoder
from transformers import AutoTokenizer


def run(options):
    directory = options.tree / "halo/data/preprocessed/ranked_text"
    library = options.library or directory / "linux-x86_64.so"
    options.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for track, spec in MODELS.items():
        grammar = directory / spec["directory"]
        require(spec["grammar_sha256"] == sha(grammar / "grammar.bin"), "Changed grammar")
        if not options.library:
            require(spec["binary_sha256"] == sha(library), "Changed binary")
        source = options.models / track
        for name, digest in read(grammar / "grammar.json")["files"].items():
            require(sha(source / name) == digest, f"{track} tokenizer mismatch for {name}")
        model = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
        result = replay(options.corpus, model, Encoder(library, grammar))
        output = options.out / (track + ".json")
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        results[track] = {
            k: result[k] for k in ("checks", "rows", "sliced", "representations", "documents", "token_ids")
        }
        results[track]["sha256"] = sha(output)
        logging.info("%s %d token IDs matched", track, result["token_ids"])
    report = {"models": results, "library_sha256": sha(library)}
    (options.out / "index.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", type=Path, default=HERE.parents[1])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="One local tokenizer directory per track")
    parser.add_argument("--library", type=Path, help="Optional independent build for another architecture")
    parser.add_argument("--corpus", type=Path, nargs="+", required=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(parser.parse_args())
