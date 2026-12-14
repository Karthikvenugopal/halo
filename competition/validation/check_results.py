"""Audit a local set of receipts, independently of Modal and without a GPU."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "models.json").read_text())
SUITES = {"mixed", "scalars", "boundary", "vocabulary"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, what):
    if not condition:
        raise ValueError(what)


def check_web(root, item):
    require(sha(root / "web.json") == item["evidence_sha256"], "Changed web results")
    report = read(root / "web.json")
    require(all(report[k] == v for k, v in item.items() if k != "evidence_sha256"), "Web inventory changed")
    cases = report["cases"]
    require(len(cases) == item["checks"] == 4 * item["representations"] > 0, "Incomplete layout matrix")
    require(sum(c["arrow_offset"] != 0 for c in cases) == item["sliced"] == len(cases) // 2, "Offset coverage")
    for case in cases:
        require(case["matches"] and case["native"] == case["stock"] and not case["dropped_first_row"], "Row loss")
    require(sum(c["native"]["tokens"] for c in cases) == item["token_ids"], "Token count")


def check_cpu(folder):
    reference = read(HERE / "expected.json")
    require(set(reference) == set(MODELS) and len(reference) == 7, "Expected exactly seven pinned vocabularies")
    counts = {"cases": 0, "token_ids": 0, "proposals": 0, "rejections": 0, "web_checks": 0}
    web_files = None
    for track, spec in MODELS.items():
        root = folder / track
        row = read(root / "cpu.json")
        for field in ("model", "revision", "grammar_sha256", "binary_sha256"):
            require(row[field] == spec[field], f"{track} {field}")
        require(set(row["suites"]) == SUITES, f"{track} incomplete suites")
        for key, suite in row["suites"].items():
            require(suite == reference[track][key], f"{track} {key} differs from the independent reference")
            require(suite["cases"] > 0 and suite["token_ids"] > 0 and suite["layouts"] == 2, f"{track} coverage")
            counts["cases"] += suite["cases"]
            counts["token_ids"] += suite["token_ids"]
        challenge = row["control"]
        counts["proposals"] += challenge["proposals"]
        witnesses = challenge.get("witnesses", [])
        require(challenge["rejected"] == len(witnesses) <= challenge["eligible"] <= challenge["proposals"], track)
        for item in witnesses:
            require(item["candidate"] == item["reference"] != item["control"], "Negative control is ineffective")
        counts["rejections"] += len(witnesses)
        if track == "opt-inkling":
            require(any(x["text"] == "--->" for x in witnesses), "Missing overlapping-join counterexample")
        if row["web"]:
            check_web(root, row["web"])
            counts["web_checks"] += row["web"]["checks"]
        inventory = row["web"]["snapshots"] if row["web"] else []
        if web_files is None:
            web_files = inventory
        require(web_files == inventory, "All models must see the same optional captures")
    return counts


def check_loader(folder):
    rows = read(folder / "loader/loader.json")
    require(len(rows) == 2 * len(MODELS), "Incomplete loader comparison")
    tokens = 0
    for track in MODELS:
        results = sorted((r for r in rows if r["model"] == track), key=lambda r: r["workers"])
        require([r["workers"] for r in results] == [0, 2], track)
        for k in ("tokens", "packed_rows", "unmasked_labels", "batch_sha256"):
            require(results[0][k] == results[1][k], f"{track} {k}")
        for r in results:
            require(r["batch"] == 4 and r["width"] == 4096 and r["tokens"] > 0, "Loader recipe")
            require(all(len(r["epoch_s"][side]) == 3 for side in ("head", "base")), "Loader repeats")
        tokens += results[0]["tokens"]
    return tokens


def check_training(folder):
    report = read(folder / "training/training.json")
    runs = report["runs"]
    expected = [(w, p, s) for w in (0, 2) for p in range(4) for s in ("base", "head")[:: (-1 if p % 2 else 1)]]
    require([(r["workers"], r["pair"], r["side"]) for r in runs] == expected, "Incomplete training matrix")
    for r in runs:
        require(r["state"] == runs[0]["state"], "Divergent weights, optimizer state or scalar history")
        require(len(r["history"]) == 40 and r["warmup_steps"] == 10, "Incomplete steps")
        require([s["loss"] for s in r["history"]] == r["state"]["loss"], "Logged loss")
        require([s["grad_norm"] for s in r["history"]] == r["state"]["grad_norm"], "Logged gradient norm")
        require(len(r["state"]["adapter"]) == len(r["state"]["optimizer"]) == 64, "Checkpoint hashes")
        a, b = r["history"][9], r["history"][-1]
        tps = (b["num_input_tokens_seen"] - a["num_input_tokens_seen"]) / (b["train_runtime"] - a["train_runtime"])
        require(tps == r["steady_tokens_per_second"], "Training speed")
    return len(runs)


def audit(folder):
    receipt = read(folder / "run.json")
    for name, digest in receipt["files"].items():
        path = (folder / name).resolve()
        require(path.is_relative_to(folder.resolve()) and sha(path) == digest, f"Modified {name}")
    results = check_cpu(folder)
    if "loader" in receipt["jobs"]:
        results["loader_tokens"] = check_loader(folder)
    if "training" in receipt["jobs"]:
        require("loader" in receipt["jobs"], "Missing loader job")
        results["training_runs"] = check_training(folder)
    require(results == receipt["counts"], "Inventory changed")
    require(receipt["decision"] == {"control": "reject", "candidate": "pass"}, "Decision changed")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info(json.dumps(audit(parser.parse_args().folder), indent=2))
