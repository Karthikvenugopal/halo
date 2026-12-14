"""Run the supplemental loader or SFT comparison inside one isolated Halo container."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from check_results import MODELS, require
from huggingface_hub import snapshot_download

ROOT = Path.cwd()
HEAD = ROOT / "head"
STOCK = ROOT / "stock"
OUT = ROOT / "out"


def snapshot(track, weights=False):
    spec = MODELS[track]
    files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "generation_config.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        "*.tiktoken",
        "*.model",
        "processor_config.json",
        "preprocessor_config.json",
    ]
    if weights:
        files += ["model*.safetensors", "model.safetensors.index.json"]
    return snapshot_download(
        repo_id=spec["model"],
        revision=spec["revision"],
        token=False,
        cache_dir=str(ROOT / "hf" / "hub"),
        allow_patterns=files,
        max_workers=4,
    )


def run(kind):
    require(__debug__, "Checks require assertions")
    require(shutil.disk_usage(ROOT).free > 26 * 2**30, "Scratch space")
    mem = next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
    require(int(mem.split()[1]) > 18 * 2**20 and len(os.sched_getaffinity(0)) >= 8, "RAM or cores")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "HUGGING", "TRANSFORMERS_", "PYTHONPATH"))}
    env.update(
        HF_HOME=str(ROOT / "hf"),
        HALO_DATA_ROOT=str(ROOT / "data"),
        PYTHONPATH=str(HEAD),
        PYTHONDONTWRITEBYTECODE="1",
        WANDB_MODE="disabled",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    os.environ.clear()
    os.environ.update(env)
    if kind == "training":
        device = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"], text=True
        ).strip()
        require("B200" in device and int(device.split(",")[1].split()[0]) > 70000, "B200 preflight")
        command = [
            "competition.grammar.training_check",
            "--stock",
            str(STOCK),
            "--model",
            snapshot("opt-hf", True),
            "--steps",
            "40",
            "--pairs",
            "4",
            "--width",
            "2048",
        ]
    else:
        paths = ROOT / "paths.json"
        paths.write_text(json.dumps({t: snapshot(t) for t in sorted(MODELS)}))
        command = ["competition.grammar.loader_check", "--models", str(paths), "--pairs", "3", "--width", "4096"]
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run(
        [
            "python",
            "-Bu",
            "-m",
            *command,
            "--workers",
            "0",
            "2",
            "--batch",
            "4",
            "--text",
            str(ROOT / "text.parquet"),
            "--out",
            str(OUT),
        ],
        env=env,
        cwd=HEAD,
        check=True,
    )
    if kind == "training":
        logs = list(OUT.glob("head-*.log"))
        require(len(logs) == 8, "Expected eight optimized launches")
        for path in logs:
            require("Using columnar packed batches for SFT" in path.read_text(errors="replace"), "Collator inactive")
        require(
            "Loaded ranked text grammar" in (OUT / "bake-head.log").read_text(errors="replace"), "Grammar inactive"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["loader", "training"])
    run(parser.parse_args().kind)
