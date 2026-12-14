# What a four-byte counterexample costs

An optimization can preserve every recorded document and still fail on a different word. In the Inkling dictionary the merge that makes three dashes has a better priority than the one that makes two. The wrong algorithm takes an apparently safe pair early and exposes the longer match. On `--->` it destroys the arrow. The [derivation and safety conditions](../grammar/README.md) explain why checking the two outer edges alone is insufficient.

## Audit the published run offline

From the repository root, with Python 3.12, run

```bash
python competition/validation/check_results.py competition/evidence/study
```

This checks the recorded outputs and their consistency. Recomputing them requires a separate run. The first comparison used an independent ARM build and the pinned Hugging Face tokenizers. The ordered input and ID digests from that run are in `expected.json`. Each input is length-prefixed. Each ID vector starts with its length. Integers are little-endian uint32. `worker.py` compares the lists themselves before hashing them.

## Recompute with Modal

The following command uses real compute. The client used Modal 1.7.0, huggingface_hub and PyArrow 24.0.0. Use a full Git checkout containing the base revision and an authenticated profile with an existing Modal app. The workers run in the public Halo Blackwell 1.3.0 image. They receive no credentials, checkpoints or persistent volumes. Tokenizer and model downloads are public and revision-pinned.

```bash
python competition/validation/modal_check.py --app "$MODAL_APP" --jobs 3 --out /tmp/halo-check --training
```

Without `--training` this runs seven CPU checks only. Add `--loader` for a CPU-only check of packed batches. Use a new output directory each time. The complete run follows these steps.

1. Run up to three isolated CPU sandboxes concurrently. Each rebuilds the native library and compares its bytes, validates one grammar and its source files, then checks mixed text, all Unicode scalars in context, 32 alignments of difficult boundaries and the vocabulary. Two Arrow string widths exercise nonzero slice offsets.
2. Derive conflicting priorities directly from the dictionary. Match the reference on an ordered trace and the guarded implementation. The earlier two-bound rule is a negative control. Its output disagrees on four generated strings. A missing counterexample, incomplete suite, or mismatched digest prevents training.
3. A CPU VM checks the collator on all seven models, with zero and two loader workers and three paired epochs each. It uses 10,000 separate FineWeb-Edu documents. [sample.py](sample.py) reads rows 301000 through 310999 in the first sample-10BT shard and checks an ordered content digest. The measured loader stage includes worker setup and teardown.
4. Only then request a B200 for the optional training step. Run Qwen3 4B with rank-16 LoRA on independent stock and candidate bakes. Compare the Arrow tables, all logged losses, gradient norms, and hashes over the adapter and optimizer states. Four pairs per worker count reverse order on alternating pairs. Each run takes 40 steps with batch size four and sequence length 2048. Steady throughput excludes the first ten steps. The comparison is a small transfer test. It cannot establish a training speedup across model families.

The wall clock in [run.json](../evidence/study/run.json) starts after app lookup. Each job records seconds relative to that origin, including the return from sandbox creation and termination. Those are client observations, not billing records. The reference measurements in [the primary report](../evidence/report.txt) use Halo's unchanged kit and separate hosts.

## Replay the web cases locally

The two Firecrawl collectors use public, allowlisted documentation. Live documents, IP limits and API availability can change. The repository contains hashes, attribution and outcomes. It excludes page bodies. Use the following only if fresh network requests are wanted.

```bash
python competition/validation/firecrawl_corpus.py --keyless --output /tmp/web.json
python competition/validation/firecrawl_discovery.py --output /tmp/gemma.json
PYTHONPATH=halo/data/preprocessed python competition/validation/local_web.py --models "$TOKENIZER_ROOT" --out /tmp/replay --corpus /tmp/web.json /tmp/gemma.json
```

Place the public tokenizer files in one subdirectory per track under `TOKENIZER_ROOT` as in [models.json](models.json). The default library is the Linux x86-64 build. The published web replay ran locally with the same C++ sources compiled for macOS ARM using `clang++ -std=c++17 -O3 -dynamiclib encode.cc pack.cc -o /tmp/encoder.dylib` from the ranked_text directory and `--library /tmp/encoder.dylib`. The repeated cases include real special-token strings and two representations of Gemma documentation. Each pair of rows is read normally and as a slice after a null parent row. A historical implementation dropped the first retained row on sliced batches. [The earlier comparison](../evidence/web/history.json) and [current results](../evidence/web/index.json) keep those outcomes separate.

## Attribution

The [build notes](../grammar/README.md) give model revisions, license notices, Unicode data, related work and the rebuild command. The grammar compiler uses the [Hugging Face Tokenizers 0.23.1 priority semantics](https://github.com/huggingface/tokenizers/blob/v0.23.1/tokenizers/src/models/bpe/word.rs). Earlier experiments used [Gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/) for comparison and explored pipeline fusion and boundary checks informed by [Data-Juicer 2.0](https://arxiv.org/abs/2501.14755), [LoPT](https://aclanthology.org/2026.acl-long.1529/) and [Zerrow](https://arxiv.org/abs/2504.06151). The current implementation uses its own encoder and the author's earlier Parquet identity checks and capture utilities. [Autobranch](https://github.com/sayam-goyal/autobranch) inspired separating candidate generation from evaluation on Modal. No other team's implementation is included.
