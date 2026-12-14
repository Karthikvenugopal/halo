# Ranked text for Qwen3

**opt-hf** · data-processing · Modal and Firecrawl · Team lead: @Karthikvenugopal

`Qwen/Qwen3-4B-Instruct-2507` · `qwen3-4b-data-processing-cpu16` · [Public branch opt-hf](https://github.com/Karthikvenugopal/halo/tree/opt-hf) · [Writeup](https://huggingface.co/spaces/karthikvenugopal/halo-ranked-text-qwen)

## What changed

A compiler removes unreachable byte-pair merges using the fact that a joined interval has never lost either endpoint. The encoder uses exact spelling lookups and moves a pair early only when both edges and the new product are safe. Independent Parquet readers feed an ordered best-fit packer. A single Arrow writer stages the training split while later pages are being encoded.

## Result

The whole sample went from **3,789.6 to 299,401.2 rows/s** (79.01×) on 16 pinned CPUs. The clock includes tokenization, packing and writing the training artifact. Halo used 100,000 FineWeb-Edu sample-10BT documents, one discarded warm-up and three interleaved cold runs per side. The row has no training seed or GPU batch. All four reference checks passed. [Measurements](evidence/report.txt)

## Reproduce

Inside the Halo 1.3.0 Blackwell image, run from this checkout or the stock base. The reference uses CPUs only and the template records one GPU. Allow 1.89 minutes for the measured candidate with an empty cache.

```bash
HALO_RANKED_TEXT=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

## Sources and limits

The [build notes](grammar/README.md) and [validation notes](validation/README.md) credit the tokenizer dictionaries, Halo, FineWeb-Edu, Unicode, Arrow, earlier prototypes and research. All sources are listed in [the manifest](submission.yaml).

Opt-in packed raw text on Linux x86-64-v3 with an exact tokenizer match. Chat, multimodal and incompatible configurations keep the ordinary path. Boot time and output checks reduce the whole-launch gain. Training on this model was not the reference workload.

## Acknowledgment

- Rules read and accepted by: @Karthikvenugopal, 2026-12-03
