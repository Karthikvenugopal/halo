# Ranked text

## Why the boundaries are safe

A BPE run maintains a list of disjoint intervals. Consider the instant a join makes an interval I. Neither endpoint of I has ever been crossed. A join only removes boundaries. Until this instant, steps outside I cannot change any pair strictly inside I. Deleting all the outside steps therefore leaves exactly the same sequence of internal minima ordered by rank and then by leftmost position. The last join in this projection is the one the tokenizer chooses on I in isolation. This argument also covers a priority that decreases after a join.

The compiler replays each vocabulary spelling in isolation and keeps the last production when the spelling reduces to its own ID. Every join in any actual run survives by the projection argument. Removing all other productions preserves the first winner and then, by induction, every later winner. It also gives a unique derivation of every reachable multi-symbol token. No document or frequency table enters this pass.

For a retained production A B → C, put the pair (last terminal of A, first terminal of B) into a relation R. The **first** join crossing any seam must have that seam's terminal pair in R, regardless of the pieces surrounding it. An absent pair proves a permanent boundary. For Gemma the loader checks that a small union of character-class rectangles contains the ASCII part of R. A bit mask computes the complement for 31 seams at once. Non-ASCII seams stay together. A conservative rectangle can suppress a cut, which only increases work. For example, a space after a closing angle bracket must stay eligible to join. Three newlines are a useful regression case for rank order.

For byte-level tokenizers the first boundaries instead come from the pretokenizer. On its plain ASCII sublanguage a letter can continue a word, a prefix space or a lone prefix punctuation mark. For Tekken a lowercase-to-uppercase transition starts another word. Punctuation continues punctuation or a prefix space. The scanner emits only complete pieces before a control byte, non-ASCII scalar, doubled space or Qwen apostrophe. The unfinished piece starts again in the exact recognizer. NFC runs after literal-token recognition. A combining mark or a non-Yes normalization quick check sends the affected region through the pinned normalizer. Include the preceding ASCII starter, if any, and continue to the next ASCII starter after the last potential change. No ASCII scalar has a nonzero combining class or composes backwards. The two outside portions are already normalized and the joins at those starters cannot change them.

The three o200k-style dictionaries share a recognizer, while each keeps its own IDs, specials and productions. An optional contraction belongs to the preceding word. Numbers are grouped into runs of up to three Unicode number scalars. The ASCII scan handles groups up to three digits. An apostrophe or fourth consecutive digit sends the open piece back to the exact recognizer. The three tokenizers preserve decomposed input.

A lookup compares both the length and the exact bytes of a derived spelling. A hit consumes an entire independent piece. On a miss the original priority order is replayed. Large pieces use a heap with stale edge checks. This avoids relying on greedy longest-prefix selection or the assumption that merge priorities increase along the derivation.

## Which joins can move earlier

Let a singleton pair A B have rank k and product C. Lower ranks run first. Two neighbouring raw symbols need not stay singletons. The grammar computes three bounds for each candidate.

1. On the left, minimize the rank of X A over every possible X ending in the preceding byte.
2. On the right, minimize the rank of B Y over every possible Y starting in the following byte.
3. For C, minimize the rank of every production that takes C as either input.

Use infinity for a missing neighbour or an empty set. A pair can move early if k is strictly smaller than the first bound, no larger than the second, and strictly smaller than the third. On a tie the leftmost pair runs first. For Gemma the test applies only to ASCII symbols and leaves any neighbour with a non-ASCII seam to the ordinary reducer.

The first two inequalities prevent either endpoint from being consumed before the pair. Until the pair wins, all earlier operations are disjoint from it. The third inequality means an early C cannot introduce a new winner ahead of those operations. The steps therefore commute, including when two certified pairs are adjacent. After contracting them, the reducer still uses rank and then position. If the short spelling table fits every reachable byte-level spelling of the relevant size, a miss also proves at least two tokens must survive. This saves the final futile lookup.

The third test came from a failure. In Inkling, `--->` reduces to `--` and `->`. Moving the first `--` early exposes `---` before the arrow has formed. That newly available production outranks the arrow. Rejecting the premature step handles dictionaries with priorities that decrease up a derivation. The regression lives in `test_inkling_priority_can_drop_after_a_join`.

## Following the data into training

The same document lengths are enough to construct an unpadded training batch. For lengths L, let S be their exclusive prefix sum. Concatenate the token arrays and mask the first label at each S. A position vector is the cumulative sum of ones, starting from zero, with L[i] subtracted at S[i+1]. Thus a document of length three followed by one of length two gives increments [0, 1, 1, -2, 1] and positions [0, 1, 2, 0, 1]. The cumulative lengths and sequence index for attention come from the same starts.

The SFT path in `halo/data/collators/packed_columns.py` preserves the sampler, precomputed labels, real EOS tokens, and model-specific marker flags. It accepts ordinary packed artifacts from either implementation. The data loader benchmark and the paired training check are independent diagnostics. The only competition result comes from the unmodified reference driver.

## How to reproduce the build

Use the competition's Blackwell 1.3.0 image and the checked-in source. The measurement command installs and builds nothing. Run `bash competition/grammar/rebuild.sh /tmp/ranked-build` to rebuild the shared object and compare it byte for byte. The public model files below are inputs to the grammar compiler. Download just the tokenizer and config files at each revision. No tensor weights are required.

| Directory | Public tokenizer | Revision | Terms |
| --- | --- | --- | --- |
| gemma | [Google Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it) | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` | [Apache 2.0](Apache-2.0.txt) |
| qwen | [Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | `cdbee75f17c01a7cc42f958dc650907174af0554` | [Apache 2.0](Apache-2.0.txt) |
| mistral | [Mistral Small 4](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) | `a11f36bebf709121056b1dbcc943d1c6afbe494d` | [Apache 2.0](Apache-2.0.txt) |
| nemotron | [NVIDIA Nemotron 3.5 Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) | `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` | [OpenMDW 1.1](OpenMDW-1.1.txt) |
| gptoss | [OpenAI gpt-oss 20B](https://huggingface.co/openai/gpt-oss-20b) | `6cee5e81ee83917806bbde320786a8fb61efebee` | [Apache 2.0](Apache-2.0.txt) |
| inkling | [Thinking Machines Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) | `885d78bfca61a7e9a498e33cfa7ad35850533b8c` | [Apache 2.0](Apache-2.0.txt) |
| glimmer | [Meta Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) | `1297fd7dfeac4598948a5d15886968435c81c2b7` | [Apache 2.0](Apache-2.0.txt) |

These binary graphs are modified representations of the respective tokenizer dictionaries. Each contains the family, scalar or byte alphabet, class runs, reachable productions, literal tokens and any direct matches. Only a matching tokenizer/config digest can select it. The source spellings, labels, repeats, and token IDs of training rows are never stored. The Python and C++ implementations here are new. The Parquet view reuses the author's earlier footer and file identity checks.

For Qwen, put `UnicodeData.txt` and `DerivedNormalizationProps.txt` from [Unicode 9](https://github.com/unicode-org/unicodetools/tree/main/unicodetools/data/ucd/9.0.0-Update) in an external directory. The compiler verifies both checksums. See the [Unicode notice](Unicode.txt). For each row set `MODEL_DIR` to the snapshot, `NAME` to the directory in the table and `UCD` to the external Unicode directory.

```bash
python competition/grammar/compile_grammar.py "$MODEL_DIR" "/tmp/ranked-build/$NAME" --ucd "$UCD"
cmp "/tmp/ranked-build/$NAME/grammar.bin" "halo/data/preprocessed/ranked_text/$NAME/grammar.bin"
cmp "/tmp/ranked-build/$NAME/grammar.json" "halo/data/preprocessed/ranked_text/$NAME/grammar.json"
python -m pytest -m cpu tests/cpu/data/test_ranked_text.py
```

## Related work

[Formalizing BPE Tokenization](https://arxiv.org/abs/2309.08715) and [The Left Ripple of Byte-Pair Encoding](https://arxiv.org/abs/2611.13061) motivated reasoning about persistent endpoints. [Incremental BPE Tokenization](https://arxiv.org/abs/2605.30813) provides a useful contrast for merge-order assumptions. The bit-mask scan draws on [Parsing Gigabytes of JSON per Second](https://arxiv.org/abs/1902.08318). The ordered page and BFD window boundaries follow the prefix-sum perspective of [Blelloch](https://www.cs.cmu.edu/afs/cs.cmu.edu/project/scandal/public/papers/CMU-CS-90-190.html). The storage and normalization contracts are [Parquet](https://parquet.apache.org/docs/file-format/data-pages/encodings/) and [UAX 15](https://www.unicode.org/reports/tr15/).
