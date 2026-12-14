"""Paired continued-pretraining check on raw Parquet, independent of the reference kit.

Run as a module from the candidate checkout with a path to the unmodified stock checkout.
Both launches see the same unmodified public weights and independently baked documents.
"""

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from safetensors.torch import load_file


def log_message(*values):
    logging.info(" ".join(map(str, values)))


def run(tree, command, log, enabled):
    env = {**os.environ, "PYTHONPATH": str(tree), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    env.pop("HALO_RANKED_TEXT", None)
    if enabled:
        env["HALO_RANKED_TEXT"] = "1"
    start = time.perf_counter()
    with log.open("w") as stream:
        result = subprocess.run(
            [sys.executable, "-u", *command], cwd=tree, env=env, stdout=stream, stderr=subprocess.STDOUT
        )
    elapsed = time.perf_counter() - start
    log_message(log.name, result.returncode, round(elapsed, 2))
    if result.returncode:
        log_message(log.read_text(errors="replace")[-2400:])
        result.check_returncode()
    return elapsed


def bake(tree, args, name):
    destination = args.out / name
    run(
        tree,
        [
            "scripts/before_training/prepare_dataset.py",
            "--input",
            str(args.text),
            "--output",
            str(destination),
            "--model_name_or_path",
            str(args.model),
            "--mode",
            "text",
            "--text_field",
            "text",
            "--max_length",
            str(args.width),
            "--pack_sequences",
            "--packing_strategy",
            "bfd",
            "--num_proc",
            "8",
        ],
        args.out / f"bake-{name}.log",
        name == "head",
    )
    return destination


def settings(args, dataset, output, workers):
    return {
        "model_name_or_path": str(args.model),
        "dataset": str(dataset),
        "max_length": args.width,
        "packing": True,
        "train_on_completions_only": False,
        "use_peft": True,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "lora_r": 16,
        "lora_alpha": 32,
        "learning_rate": 1.0e-4,
        "lr_scheduler_type": "constant",
        "warmup_steps": 0,
        "gradient_checkpointing": False,
        "per_device_train_batch_size": args.batch,
        "gradient_accumulation_steps": 1,
        "max_steps": args.steps,
        "logging_steps": 1,
        "logging_first_step": True,
        "save_strategy": "steps",
        "save_steps": args.steps,
        "save_only_model": False,
        "save_total_limit": 1,
        "eval_strategy": "no",
        "seed": 42,
        "data_seed": 42,
        "full_determinism": True,
        "dataloader_num_workers": workers,
        "output_dir": str(output),
        "report_to": "none",
        "enable_efficiency_metrics": True,
    }


def state_hash(value):
    digest = hashlib.sha256()

    def add(x):
        if isinstance(x, torch.Tensor):
            digest.update(str((str(x.dtype), tuple(x.shape))).encode())
            digest.update(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, dict):
            digest.update(b"{")
            for k in sorted(x, key=str):
                add(k)
                add(x[k])
            digest.update(b"}")
        elif isinstance(x, list | tuple):
            digest.update(b"[")
            for item in x:
                add(item)
            digest.update(b"]")
        else:
            digest.update(json.dumps(x, allow_nan=False).encode() + b"\0")

    add(value)
    return digest.hexdigest()


def check_step(where, expected):
    states = list(where.rglob("trainer_state.json"))
    log_message("State files", [str(p.relative_to(where)) for p in states])
    checkpoint = next(f.parent for f in states if f.parent.name.endswith(f"-{expected}"))
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    assert state["global_step"] == expected
    history = [entry for entry in state["log_history"] if "loss" in entry]
    assert len(history) == expected
    adapters = list(checkpoint.rglob("adapter_model.safetensors"))
    optimizer = list(checkpoint.rglob("optimizer.pt"))
    log_message("Checkpoint", len(adapters), len(optimizer), [x.name for x in checkpoint.iterdir()])
    assert len(adapters) == len(optimizer) == 1
    adapter = load_file(adapters[0])
    opt = torch.load(optimizer[0], map_location="cpu", weights_only=True)
    assert adapter and opt["state"] and all(torch.isfinite(x).all() for x in adapter.values())
    outcome = {
        "adapter": state_hash(adapter),
        "optimizer": state_hash(opt),
        "loss": [entry["loss"] for entry in history],
        "grad_norm": [entry["grad_norm"] for entry in history],
        "params": sum(t.numel() for t in adapter.values()),
    }
    return outcome, history


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    for opt in ("stock", "text", "model", "out"):
        parser.add_argument("--" + opt, required=True, type=lambda x: Path(x).resolve())
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--workers", nargs="+", type=int, default=[0])
    parser.add_argument("--pairs", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    trees = {"base": args.stock, "head": Path.cwd()}
    artifacts = {name: bake(tree, args, name) for name, tree in trees.items()}

    base, head = (load_from_disk(str(artifacts[k]))["train"] for k in trees)
    assert base.data.table.equals(head.data.table)
    assert "Loaded ranked text grammar" in (args.out / "bake-head.log").read_text()
    log_message("Equal Arrow tables", len(base), base.column_names)
    report = {"rows": len(base), "columns": base.column_names, "runs": []}
    for workers in args.workers:
        reference = None
        for pair in range(args.pairs):
            for name in list(trees)[:: (-1 if pair % 2 else 1)]:
                prefix = f"{name}-{workers}-{pair}"
                where = args.out / prefix
                recipe = args.out / f"{prefix}.yaml"
                recipe.write_text(yaml.safe_dump(settings(args, artifacts[name], where, workers)))
                elapsed = run(
                    trees[name], ["scripts/training/sft.py", str(recipe)], args.out / f"{prefix}.log", name == "head"
                )
                outcome, history = check_step(where, args.steps)
                warmup = args.steps // 4
                t0 = history[warmup - 1]["train_runtime"] if warmup else 0.0
                n0 = history[warmup - 1]["num_input_tokens_seen"] if warmup else 0
                speed = (history[-1]["num_input_tokens_seen"] - n0) / (history[-1]["train_runtime"] - t0)
                log_message(prefix, round(speed, 1), "tokens/s after", warmup, "steps", outcome["adapter"])
                if name == "head":
                    assert "Using columnar packed batches for SFT" in (args.out / f"{prefix}.log").read_text()
                report["runs"].append(
                    {
                        "side": name,
                        "workers": workers,
                        "pair": pair,
                        "launch_s": elapsed,
                        "warmup_steps": warmup,
                        "steady_tokens_per_second": speed,
                        "state": outcome,
                        "history": history,
                    }
                )
                (args.out / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                counters = [
                    {k: v for k, v in step.items() if k not in {"train_runtime", "train_tokens_per_second"}}
                    for step in history
                ]
                if reference is None:
                    reference = outcome, counters
                assert outcome == reference[0], [k for k in outcome if outcome[k] != reference[0][k]]
                assert counters == reference[1]
    log_message("All checkpoint tensors and scalar logs agree")


if __name__ == "__main__":
    main()
