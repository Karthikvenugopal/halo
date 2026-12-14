"""Distribute semantic checks over disposable CPUs. Training is opt-in and gated."""

import argparse
import json
import logging
import subprocess
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import modal
from check_results import HERE, MODELS, audit, check_cpu, check_loader, check_training, require, sha
from sample import DIGEST, sample

IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
BASE = "f08583f65e4bb927f0f3d61d6d16daaa01ef7824"
NATIVE = Path("halo/data/preprocessed/ranked_text")
GRAMMAR = Path("competition/grammar")
ROOT = "/tmp/check"
TOOLS = ["worker.py", "counterexample.py", "firecrawl_cases.py"]
TRAIN = ["training_job.py", "models.json", "check_results.py"]
LIMITS = {"cpu": 480, "loader": 1200, "training": 1690}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sources(tree):
    # The same tree supplies the CPU, loader and training stages.
    paths = [
        "halo/data/collators/packed_columns.py",
        "halo/data/pipeline/coordinated_map.py",
        "halo/data/preprocessed/preparation.py",
        "halo/data/preprocessed/prepare_dataset_tool.py",
        "halo/data/preprocessed/tokenization.py",
        "scripts/training/sft.py",
    ]
    files = {Path(p): tree / p for p in paths}
    for name in ["training_check.py", "loader_check.py", "rebuild.sh", "differential.py"]:
        files[GRAMMAR / name] = tree / GRAMMAR / name
    directory = tree / NATIVE
    for file in sorted(directory.iterdir()):
        if file.suffix in {".py", ".cc", ".hpp"} or file.name == "linux-x86_64.so":
            files[NATIVE / file.name] = file
    for model in MODELS.values():
        sub = NATIVE / model["directory"]
        for name in ("grammar.bin", "grammar.json"):
            files[sub / name] = tree / sub / name
        require(sha(files[sub / "grammar.bin"]) == model["grammar_sha256"], str(sub))
        require(sha(files[NATIVE / "linux-x86_64.so"]) == model["binary_sha256"], "Binary changed")
    require(all(p.is_file() and not p.is_symlink() for p in files.values()), "Missing or linked source")
    return files


def inventory(files):
    return {k.as_posix(): sha(p) for k, p in files.items()}


def execute(box, command, seconds, label):
    process = box.exec("bash", "-euc", command, timeout=seconds, pty=True)
    for line in process.stdout:
        logging.info("%s  %s", label, line.strip()[-400:])
    require(process.wait() == 0, f"{label} failed")


def transfer(box, package):
    for name, path in package.items():
        box.filesystem.copy_from_local(str(path), f"/tmp/{name}")


def timed(app, kind, label, task, origin):
    limit = LIMITS[kind]
    resources = {"cpu": 4, "memory": 16384, "runtime": "vm"}
    if kind == "loader":
        resources.update(cpu=16, memory=32768)
    elif kind == "training":
        resources = {"cpu": (16, 16), "memory": (65536, 65536), "gpu": "B200"}
    start = perf_counter()
    box = modal.Sandbox.create(
        "sleep", str(limit), image=modal.Image.from_registry(IMAGE), app=app, timeout=limit, **resources
    )
    ready = perf_counter()
    try:
        logging.info("%s allocated", label)
        task(box, limit)
    finally:
        box.terminate()
    end = perf_counter()
    return {
        "kind": kind,
        "start_s": round(start - origin, 6),
        "created_s": round(ready - origin, 6),
        "finished_s": round(end - origin, 6),
        "resources": resources,
        "timeout_s": limit,
    }


def cpu(app, track, out, files, corpus, origin):
    model = MODELS[track]
    dest = out / track
    dest.mkdir()
    require(not set(model).intersection({"local", "library"}), "Local paths are disabled on Modal")
    with tempfile.TemporaryDirectory() as d:
        spec = Path(d) / "spec.json"
        save(spec, model)
        package = Path(d) / "check.tgz"
        with tarfile.open(package, "w:gz") as tar:
            for rel, path in files.items():
                native = rel.parent == NATIVE and (
                    rel.suffix in {".hpp", ".cc", ".so"} or rel.name in {"__init__.py", "codec.py"}
                )
                if (
                    native
                    or rel.parent == NATIVE / model["directory"]
                    or rel.name in {"rebuild.sh", "differential.py"}
                ):
                    tar.add(path, arcname=rel)
            for name in TOOLS:
                tar.add(HERE / name, arcname=name)
            tar.add(spec, arcname=spec.name)
            for i, path in enumerate(corpus):
                tar.add(path, arcname=f"capture-{i}.json")

        def attempt(box, limit):
            transfer(box, {"check.tgz": package})
            cmd = (
                f"mkdir {ROOT} && cd {ROOT} && tar xzf /tmp/check.tgz && "
                "test $(df -Pk . | tail -1 | awk '{print $4}') -gt 2000000 && "
                "test $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) -gt 5000000 && "
                "bash competition/grammar/rebuild.sh /tmp/build && "
                "HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=/tmp/cache "
                "PYTHONPATH=competition/grammar:halo/data/preprocessed OMP_NUM_THREADS=1 "
                "python -Bu worker.py spec.json out"
            )
            execute(box, cmd + (" --corpus capture-*.json" if corpus else ""), limit - 40, track)
            for name in ["cpu.json", "web.json"] if corpus else ["cpu.json"]:
                box.filesystem.copy_to_local(f"{ROOT}/out/{name}", str(dest / name))

        return timed(app, "cpu", track, attempt, origin)


def followup(app, kind, out, start, bundle):
    dest = out / kind
    dest.mkdir()

    def run(box, limit):
        transfer(box, bundle)
        cmd = (
            f"mkdir -p {ROOT}/stock {ROOT}/head && cd {ROOT} && "
            "tar xzf /tmp/stock.tgz -C stock && tar xzf /tmp/stock.tgz -C head && "
            "tar xzf /tmp/overlay.tgz -C head && mv /tmp/text.parquet . && "
            f"python -Bu /tmp/training_job.py {kind}"
        )
        execute(box, cmd, limit - 75, kind)
        box.filesystem.copy_to_local(f"{ROOT}/out/{kind}.json", str(dest / (kind + ".json")))

    return timed(app, kind, kind, run, start)


def training_bundle(directory, tree, files, text):
    sample(text)
    stock, overlay = directory / "stock.tgz", directory / "overlay.tgz"
    subprocess.run(["git", "-C", tree, "archive", "--format=tar.gz", "-o", stock, BASE], check=True)
    with tarfile.open(overlay, "w:gz") as tar:
        for rel, path in files.items():
            tar.add(path, arcname=rel)
    return {"stock.tgz": stock, "overlay.tgz": overlay, "text.parquet": text, **{k: HERE / k for k in TRAIN}}


def run(args):
    tree = args.tree.resolve()
    files = sources(tree)
    initial = inventory(files)
    require(
        len(args.corpus) <= 8
        and all(not p.is_symlink() and p.is_file() and p.stat().st_size <= 16 << 20 for p in args.corpus),
        "Expected up to eight public Firecrawl corpus snapshots",
    )
    app = modal.App.lookup(args.app, create_if_missing=False)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()

    def verify(track):
        return track, cpu(app, track, out, files, args.corpus, start)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = dict(pool.map(verify, MODELS))
    counts = check_cpu(out)
    require(counts["rejections"] > 0, "A known-bad control passed")
    logging.info(
        "Rejected the unsafe rule on %d examples. Candidate passed %d cases.", counts["rejections"], counts["cases"]
    )
    receipt = {
        "base": BASE,
        "image": IMAGE,
        "sources": initial,
        "jobs": jobs,
        "counts": counts,
        "decision": {"control": "reject", "candidate": "pass"},
    }
    if args.loader or args.training:
        with tempfile.TemporaryDirectory() as tmp:
            text = args.sample if args.sample else Path(tmp) / "sample.parquet"
            bundle = training_bundle(Path(tmp), tree, files, text)
            require(initial == inventory(files), "Candidate changed before loader check")
            receipt.update(sample_content_sha256=DIGEST, sample_parquet_sha256=sha(text))
            jobs["loader"] = followup(app, "loader", out, start, bundle)
            counts["loader_tokens"] = check_loader(out)
            if args.training:
                require(initial == inventory(files) and sha(text) == receipt["sample_parquet_sha256"], "Input drift")
                require(check_cpu(out)["cases"] == counts["cases"], "Missing CPU results")
                logging.info("All CPU checks completed. Requesting one B200.")
                jobs["training"] = followup(app, "training", out, start, bundle)
                counts["training_runs"] = check_training(out)
    receipt["wall_s"] = round(perf_counter() - start, 6)
    receipt["files"] = {str(p.relative_to(out)): sha(p) for p in sorted(out.glob("*/*.json"))}
    save(out / "run.json", receipt)
    logging.info("%s", audit(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", type=Path, default=HERE.parents[1])
    parser.add_argument("--out", required=True, type=Path, help="New directory for measurements")
    parser.add_argument("--app", required=True, help="Existing Modal app in the selected profile")
    parser.add_argument("--jobs", choices=range(1, 5), type=int, default=3)
    parser.add_argument("--corpus", type=Path, nargs="+", default=[], help="Optional public Firecrawl captures")
    parser.add_argument("--loader", action="store_true", help="Also run loader measurements in a CPU sandbox")
    parser.add_argument(
        "--training", action="store_true", help="After CPU and loader checks, run 16 launches on one B200"
    )
    parser.add_argument("--sample", type=Path, help="Optional verified local sample from sample.py")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(parser.parse_args())
