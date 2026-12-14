# Ranked text for Gemma 4

**opt-gemma** · tokenization · Modal and Firecrawl · Team lead: @Karthikvenugopal

`google/gemma-4-26B-A4B-it` · `gemma4-26b-a4b-tokenization-cpu16` · [Public branch work](https://github.com/Karthikvenugopal/halo/tree/work) · [Writeup](https://huggingface.co/spaces/karthikvenugopal/halo-ranked-text-gemma)

## What changed

A compiler removes unreachable byte-pair merges using the fact that a joined interval has never lost either endpoint. The encoder uses exact spelling lookups and moves a pair early only when both edges and the new product are safe. For Gemma, a terminal adjacency mask finds safe cuts without splitting Unicode scalars. Independent readers return token IDs in input order.

## Result

The whole sample went from **3,812,518.0 to 356,451,106.9 text-tokens/s** (93.49×) on 16 pinned CPUs. The clock covers tokenization. Halo used 100,000 FineWeb-Edu sample-10BT documents, one discarded warm-up and three interleaved cold runs per side. The row has no training seed or GPU batch. All four reference checks passed. [Measurements](evidence/report.txt)

## Reproduce

Inside the Halo 1.3.0 Blackwell image, run from this checkout or the stock base. The reference uses CPUs only and the template records one GPU. Allow 1.60 minutes for the measured candidate with an empty cache.

```bash
HALO_RANKED_TEXT=1 python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

## Sources and limits

The [build notes](grammar/README.md) and [validation notes](validation/README.md) credit the tokenizer dictionaries, Halo, FineWeb-Edu, Unicode, Arrow, earlier prototypes and research. All sources are listed in [the manifest](submission.yaml).

Opt-in packed raw text on Linux x86-64-v3 with an exact tokenizer match. Chat, multimodal and incompatible configurations keep the ordinary path. Boot time and output checks reduce the whole-launch gain. Training on this model was not the reference workload.

## Acknowledgment

- Rules read and accepted by: @Karthikvenugopal, 2026-12-03
