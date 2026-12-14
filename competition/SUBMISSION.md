# Ranked text for Nemotron 3.5 Lightning

**opt-nemotron** · data-processing · Modal and Firecrawl · Team lead: @Karthikvenugopal

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` · `nemotron-3.5-lightning-data-processing-cpu16` · [Public branch opt-nemotron](https://github.com/Karthikvenugopal/halo/tree/opt-nemotron) · [Writeup](https://huggingface.co/spaces/karthikvenugopal/halo-ranked-text-nemotron)

## What changed

A compiler removes unreachable byte-pair merges using the fact that a joined interval has never lost either endpoint. The encoder uses exact spelling lookups and moves a pair early only when both edges and the new product are safe. Independent Parquet readers feed an ordered best-fit packer. A single Arrow writer stages the training split while later pages are being encoded.

## Result

The whole sample went from **3,593.6 to 284,090.9 rows/s** (79.05×) on 16 pinned CPUs. The clock includes tokenization, packing and writing the training artifact. Halo used 100,000 FineWeb-Edu sample-10BT documents, one discarded warm-up and three interleaved cold runs per side. The row has no training seed or GPU batch. All four reference checks passed. [Measurements](evidence/report.txt)

## Reproduce

Inside the Halo 1.3.0 Blackwell image, run from this checkout or the stock base. The reference uses CPUs only and the template records one GPU. Allow 2.26 minutes for the measured candidate with an empty cache.

```bash
HALO_RANKED_TEXT=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

## Sources and limits

The [build notes](grammar/README.md) and [validation notes](validation/README.md) credit the tokenizer dictionaries, Halo, FineWeb-Edu, Unicode, Arrow, earlier prototypes and research. All sources are listed in [the manifest](submission.yaml).

Opt-in packed raw text on Linux x86-64-v3 with an exact tokenizer match. Chat, multimodal and incompatible configurations keep the ordinary path. Boot time and output checks reduce the whole-launch gain. Training on this model was not the reference workload.

## Acknowledgment

- Rules read and accepted by: @Karthikvenugopal, 2026-12-03
