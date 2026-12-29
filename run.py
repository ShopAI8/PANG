#!/usr/bin/env python3
"""Build PANG and run a JSON experiment. Paths are relative to the JSON file."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BUILD = dict(tau=500, M=32, delta=4, kappa=4, Lbuild=100, alpha=1.2,
             inter_ef=32, build_threads=8, streams=4, warps=4,
             batch_points=32768, iterations=4)
SEARCH = dict(K=10, num_threads=8, sigma=8, seed=42, block_seeds=0,
              frontier_keep=0, child_keep=0, preexpand=0, intra_cap=0)


def checked_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name):
        raise ValueError(f"invalid dataset or task name {name!r}")
    return name


def parameters(values, defaults):
    unknown = values.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}")
    options = {**defaults, **values}
    for key, value in options.items():
        if key == "alpha":
            if type(value) in (float, int) and math.isfinite(value) and 1 <= value <= 100:
                continue
        elif type(value) is int and (0 if not defaults[key] or key in ("seed", "tau") else 1) <= value < 2**31:
            continue
        raise ValueError(f"invalid {key}={value!r}")
    return options


def import_experiment(cfg):
    """Map the single-level search_comparison schema without using its build path."""
    method, = [m for m in cfg["methods"] if m.get("entry_group_provider") == "special_block_trie"]
    env = method["env"]
    match = re.fullmatch(r"Trie_block_(\d+)_M_(\d+)_cross_block_(\d+)", method["index_name"])
    if not match:
        raise ValueError("expected a single-level Trie_block index name")
    tau, degree, cross = map(int, match.groups())
    s = cfg["search"]
    if s.get("num_repeats", 1) != 1:
        raise ValueError("one repeat is supported")
    widths = []
    for prefix in ("lsearch_prefix_", "lsearch_"):
        if prefix + "start" in s:
            widths.extend(range(s[prefix+"start"], s[prefix+"end"]+1, s[prefix+"step"]))
    names = dict(block_seeds="TRIE_BLOCK_SEEDS_PER_BLOCK",
                 frontier_keep="TRIE_FRONTIER_BLOCK_SEEDS_RETAIN_PER_BLOCK",
                 child_keep="TRIE_BLOCK_SEEDS_RETAIN_PER_BLOCK",
                 preexpand="TRIE_BLOCK_SEEDS_PREEXPAND_PER_BLOCK",
                 intra_cap="FREE_INTRA_EDGE_SCAN_CAP")
    limits = {key: int(env.get("UNG_SPECIAL_" + field) or 0) for key, field in names.items()}
    return dict(data_root=cfg["data_root"], result_root=cfg["result_root"],
                datasets=cfg["datasets"], build=dict(tau=tau, M=degree, kappa=cross,
                build_threads=60, backend="cuda"), search=dict(K=s["K"],
                sigma=s["num_entry_points"], num_threads=s["num_threads"],
                Lsearch=sorted(set(widths)), **limits))


def compile_project(gpu, arch, build_dir):
    args = ["cmake", "-S", str(ROOT), "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF",
            "-DPANG_CUDA=" + ("ON" if gpu else "OFF")]
    if gpu:
        cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
        nvcc = os.environ.get("CUDACXX") or shutil.which("nvcc") or str(cuda/"bin/nvcc")
        if not Path(nvcc).is_file():
            raise ValueError("CUDA requested but nvcc was not found. Set CUDACXX or use backend cpu.")
        args += [f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCMAKE_CUDA_ARCHITECTURES={arch}"]
    subprocess.run(args, check=True)
    subprocess.run(["cmake", "--build", str(build_dir), "--target", "pang_bench", "-j", "6"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, help="override output directory")
    parser.add_argument("--check", action="store_true", help="check configuration and input paths without compiling or running")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if "methods" in cfg:
        cfg = import_experiment(cfg)
    if not isinstance(cfg, dict) or set(cfg) - {"data_root", "result_root", "output_root", "datasets", "build", "search"}:
        raise ValueError("invalid experiment keys")
    base_dir = args.config.resolve().parent
    data = (base_dir / cfg["data_root"]).resolve()
    truth = (base_dir / cfg["result_root"]).resolve()
    output = (args.output or (base_dir / cfg["output_root"] if "output_root" in cfg else ROOT/"results")).resolve()
    build = dict(cfg.get("build", {}))
    backend = build.pop("backend", "cpu")
    arch = str(build.pop("cuda_arch", "native"))
    if backend not in ("cuda", "cpu") or not re.fullmatch(r"native|[0-9]+", arch):
        raise ValueError("expected backend cpu/cuda and CUDA arch native or numeric")
    build = parameters(build, BUILD)
    search = dict(cfg["search"])
    widths = search.pop("Lsearch")
    search = parameters(search, SEARCH)
    if (not isinstance(widths, list) or not widths or
            any(type(l) is not int or not search["K"] <= l < 2**31 for l in widths)
            or widths != sorted(set(widths))):
        raise ValueError("Lsearch must be an increasing array of integers >= K")
    if build["inter_ef"] < build["kappa"]:
        raise ValueError("inter_ef must be >= kappa")
    if backend == "cuda" and (build["M"] > 64 or build["streams"] > 16 or
                              build["warps"] not in (1, 2, 4, 8) or build["iterations"] % 2):
        raise ValueError("invalid CUDA degree, streams, warps or iterations")
    tasks = {}
    for item in cfg["datasets"]:
        ds = checked_name(item["dataset"])
        name = checked_name(item["query_task"])
        names = tasks.setdefault(ds, [])
        if name in names:
            raise ValueError(f"duplicate task {ds}/{name}")
        names.append(name)
    if not tasks:
        raise ValueError("at least one dataset/query_task pair is required")

    effective = dict(data_root=str(data), result_root=str(truth), output_root=str(output),
                     datasets=cfg["datasets"], build=dict(backend=backend, cuda_arch=arch, **build),
                     search=dict(Lsearch=widths, **search))
    options = dict(**build, **search, gpu=int(backend == "cuda"))
    options["threads"] = options.pop("num_threads")
    runs = []
    for ds, names in tasks.items():
        folder = output/ds/f"Trie_block_{build['tau']}_M_{build['M']}_cross_block_{build['kappa']}"
        paths = [data/ds/f"{ds}_base.bin", data/ds/f"{ds}_base_labels.txt"]
        command = list(map(str, paths))
        for field, value in options.items():
            command.extend(["--" + field, str(value)])
        for value in widths:
            command.extend(["--Lsearch", str(value)])
        for name in names:
            query = [data/ds/name/f"{ds}_query.bin", data/ds/name/f"{ds}_query_labels.txt",
                     truth/ds/"GroundTruth"/name/f"{ds}_gt_labels_containment.bin"]
            paths.extend(query)
            dest = folder/f"{name}_{options['threads']}_{widths[0]}_{widths[-1]}"/"results"
            command.extend(["--task", *map(str, query), str(dest)])
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Missing input file {path}. Check the dataset layout in README.md and the data_root and result_root settings.")
        runs.append((folder, command))
        print(f"{ds}: {len(names)} tasks, {len(widths)} Lsearch values, {backend} -> {folder}", flush=True)
    if args.check:
        return
    build_dir = ROOT / "build" / backend
    compile_project(backend == "cuda", arch, build_dir)
    for folder, command in runs:
        folder.mkdir(parents=True, exist_ok=True)
        (folder/"config.json").write_text(json.dumps(effective, indent=2) + "\n")
        with (folder/"run.log").open("w") as log:
            with subprocess.Popen([str(build_dir/"pang_bench"), *command], text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
                for line in proc.stdout:
                    log.write(line)
                    print(line, end="", flush=True)
            if proc.returncode:
                raise RuntimeError(f"benchmark failed ({proc.returncode}), see {folder/'run.log'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"PANG: {exc}")
