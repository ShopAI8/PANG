# Shared-Prefix Block Connectivity for Efficient Label-Filtered Approximate Nearest Neighbor Search

**PANG** (Prefix-Aggregated Neighborhood Graph) finds the nearest vectors that
contain every label in a query. For example, a query with labels `{2, 7}`
can return a vector labeled `{2, 5, 7}`. If every vector in a block shares
the required labels, PANG can search the whole block without checking each
vector's labels individually.

[Genome on Hugging Face](https://huggingface.co/datasets/Paper4Review/PANG) ·
[Supplementary material](supplement.pdf) ·
[Repository guide](#repository-guide) ·
[Configuration](#configuration) ·
[Tests](#tests)

## Run the Genome example

The example builds one index and uses it for two query workloads, covering
the 0–10% and 10–40% selectivity ranges. Selectivity is the fraction of
base vectors that satisfy the filter. The GPU builds graphs within blocks.
The CPU builds the other parts of the index and runs all queries.

### 1. Get the code and data

Use Git, `curl`, and `unzip` on a Linux host. If you already have the
repository, start at `mkdir -p data` from its root.

```bash
git clone https://github.com/ShopAI8/PANG.git
cd PANG
mkdir -p data
curl -fL --retry 3 -C - -o data/Genome.zip \
  https://huggingface.co/datasets/Paper4Review/PANG/resolve/main/Genome.zip
unzip -q data/Genome.zip -d data
```

If the download stops, rerun the `curl` command to resume it, then run
`unzip` after the download finishes. The [205 MiB archive](https://huggingface.co/datasets/Paper4Review/PANG/resolve/main/Genome.zip)
includes the base vectors, labels, both query sets,
and their ground truth. After extraction, you should have
`data/Genome/Genome_base.bin`. The supplied [configuration](configs/genome.json)
uses this layout directly.

### 2. Choose a runtime

| Runtime | What you need on the host |
| --- | --- |
| Docker with GPU | An NVIDIA GPU, a driver compatible with CUDA 12.4, [Docker Engine](https://docs.docker.com/engine/install/), and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) |
| Local GPU build | Python 3.9+, CMake 3.24+, Make, a C++17 compiler with OpenMP, an NVIDIA GPU with Tensor Cores for half-precision matrix operations, and the CUDA toolkit including `nvcc` |
| Local CPU build | Python 3.9+, CMake 3.24+, Make, and a C++17 compiler with OpenMP |

The local GPU example was tested on Ubuntu 22.04 with GCC 11.4, Python 3.10,
CUDA 12.4, and an NVIDIA L20. The Python runner uses only the standard library.

#### Docker with GPU

First check that Docker can see your GPU.

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-devel-ubuntu22.04 nvidia-smi
```

If the command lists your GPU, run both workloads with one command.

```bash
bash docker-run.sh configs/genome.json
```

The first run downloads the CUDA development image and installs the build
tools, including CMake 3.28.4. The script mounts `data/` read-only and
`results/` read-write. PANG compiles inside the running container so CMake
can detect the GPU. Your output remains on the host after the container exits.

#### Local GPU build

Check the configuration and input paths first. This step skips compilation
and search. The second command builds PANG and runs both workloads.

```bash
python3 run.py configs/genome.json --check
python3 run.py configs/genome.json
```

If the runner cannot find `nvcc`, set `CUDACXX` to the full path of the
compiler, for example `export CUDACXX=/usr/local/cuda/bin/nvcc`. The runner
checks `CUDACXX` first, then `PATH`, then `$CUDA_HOME/bin/nvcc`.
`CUDA_HOME` defaults to `/usr/local/cuda`.

#### Local CPU build

Set `build.backend` to `"cpu"` in [configs/genome.json](configs/genome.json)
and run the same Python commands. This builds the block graphs on the CPU
and needs no CUDA installation. To try a shorter run without editing the
supplied file, see [A small CPU example](#a-small-cpu-example).

### 3. Find the output

Both launch methods write to `results/Genome/`. The index directory contains
the effective settings in `config.json`, a `run.log`, and a directory for
each query workload. Each workload has a `results/` subdirectory with
`search_time_summary.csv` and `query_details_repeat1.csv`.

The index lives in memory. Each invocation rebuilds it once per dataset
and reuses it for all tasks and search widths in that invocation.
To keep a previous run, choose a new output directory with
`--output results/run2`. With Docker, keep the path under `results/`
so that the files stay on the host.

## Repository guide

To follow a run through the code, start at [run.py](run.py), then open
[main.cpp](src/main.cpp). The runner translates JSON settings into command-line
arguments. The C++ program loads the vectors and labels, constructs a
`pang::TrieBlock`, and calls `search()` for each query.

### Build and launch

| File | What it does |
| --- | --- |
| [configs/genome.json](configs/genome.json) | Lists the two workloads and sets the input paths, graph parameters, and search budgets. |
| [run.py](run.py) | Validates the configuration, groups tasks by dataset, invokes CMake, and saves the run configuration and log. |
| [CMakeLists.txt](CMakeLists.txt) | Defines the `pang` library, the `pang_bench` executable, and the optional `test_pang` test program. |
| [Dockerfile](Dockerfile) and [docker-run.sh](docker-run.sh) | Install the toolchain, copy the source and configs into the image, and launch the GPU container with host data and output mounts. |
| [src/main.cpp](src/main.cpp) | Reads inputs, runs queries in parallel with OpenMP, evaluates the returned IDs against ground truth, and writes CSV files. |

### Index construction and search

PANG uses two graph levels. **Level 0** groups vectors with identical label
sets and connects groups along the label-set prefix tree. **Level 1** connects
vectors in larger blocks that share a label prefix. A block is eligible when
its prefix contains all the query labels.

| File | What it does |
| --- | --- |
| [include/pang/index.h](include/pang/index.h) | Defines the public C++ types, including `Data`, `BuildOptions`, `SearchOptions`, `TrieBlock`, and query statistics. Keep the base data alive and unchanged while using the index. |
| [src/internal.h](src/internal.h) | Declares the shared graph-building routines and timing helpers. |
| [src/trie.cpp](src/trie.cpp) | Builds the prefix tree, partitions it into blocks, and finds the first qualifying label group on each matching branch. These groups are the path-minimal supersets (PMSs). |
| [src/build.cpp](src/build.cpp) | Builds both levels, repairs missing links between parent and child groups, and connects each block to its children. |
| [src/vamana.cpp](src/vamana.cpp) | Computes squared L2 distances, builds local graphs on the CPU, prunes neighbors, and checks connectivity. |
| [src/search_queue.h](src/search_queue.h) and [search_queue.cpp](src/search_queue.cpp) | Maintain a bounded list of nearby candidates during graph construction and cross-block linking. |
| [src/search.cpp](src/search.cpp) | Selects Level 1 entries from eligible blocks. Only PMSs outside those blocks supply Level 0 entries. Search reuses distances and switches to Level 1 when a base edge reaches an eligible block. |
| [src/ung_special_candidate_queue.h](src/ung_special_candidate_queue.h) and [implementation](src/ung_special_candidate_queue.cpp) | Prioritize Level 1 expansions while retaining the closest distinct vector IDs across both levels. |

### GPU graph construction

The CUDA backend builds graphs for blocks with more than 128 vectors.
Smaller blocks use the CPU. The GPU builder supports up to 1,024 dimensions
and pads features with zeros to a multiple of 128.

| File | What it does |
| --- | --- |
| [src/cuda/intra.cu](src/cuda/intra.cu) | Packs a block's vectors, launches the CUDA kernels, and maps local neighbor IDs back to base vector IDs. |
| [src/cuda/continuous_supply.cuh](src/cuda/continuous_supply.cuh) | Schedules larger blocks first on the least-loaded stream (BLS). Alternates between two buffers so the CPU can prepare the next batch while the GPU processes the current one (BLP). |
| [src/cuda/nn_descent.cuh](src/cuda/nn_descent.cuh) | Generates candidate neighbors by sampling, computing distances, and merging neighbor lists over several iterations. |
| [src/cuda/prune_wavefront.cuh](src/cuda/prune_wavefront.cuh) | Redistributes the candidates that survive each pruning round across GPU warps (RUC). |

## Configuration

The values below come from [configs/genome.json](configs/genome.json).
For a first run on a smaller machine, adjust `build_threads` and
`num_threads` to fit the CPU cores available to your job. To shorten the
search sweep, use fewer values in `Lsearch`.

### Paths and workloads

Relative paths in JSON start at the directory containing the JSON file.
For example, `../data` in `configs/genome.json` points to `data/` in the
repository root. The command-line `--output` option takes precedence over
`output_root` and resolves from your working directory.

| Key | Genome setting | How to use it |
| --- | --- | --- |
| `data_root` | `../data` | Parent directory of the dataset folder containing base and query files. |
| `result_root` | `../data` | Root for reading ground truth. PANG looks under `<result_root>/<dataset>/GroundTruth/`. |
| `output_root` | `../results` | Directory where PANG writes logs, effective parameters, and CSV files. |
| `datasets` | Two Genome tasks | Each item supplies a `dataset` and a `query_task`. Keep just one item to run a single workload. |

For Docker, keep your configuration under `configs/` and data under `data/`.
The launcher rebuilds the image when the configuration changes. Absolute
paths in the JSON must be accessible inside the container.

### Index parameters in `build`

| Key | Value | Meaning |
| --- | ---: | --- |
| `backend` | `"cuda"` | Selects the block graph builder. Use `"cpu"` for a local CPU-only run. |
| `build_threads` | 60 | OpenMP threads for CPU graph construction and linking. |
| `tau` | 500 | A non-root prefix forms a block when its remaining vector count **exceeds** this threshold. Already assigned child blocks are excluded from the count. |
| `M` | 32 | Maximum number of neighbors within a group or block per vector. The CUDA builder supports up to 64. |
| `delta` | 4 | Level 0 neighbor budget **across all child groups** per source vector. Repairing a missing group link can add edges. |
| `kappa` | 4 | Level 1 neighbor budget **per child block** per source vector. |
| `Lbuild` | 100 | Candidate list capacity during CPU Vamana construction. A larger list lets the builder consider more neighbors. |
| `alpha` | 1.2 | Controls how aggressively the builder prunes redundant neighbors. The runner accepts values from 1 to 100. |
| `inter_ef` | 32 | Search width when using a child graph to find cross-block neighbors. Must be at least `kappa`. |

For example, with three children and budgets of four, a Level 0 vector
initially gets up to four cross-group edges in total. A Level 1 vector
can get up to twelve cross-block edges, four to each child.

### CUDA parameters in `build`

| Key | Value | Meaning |
| --- | ---: | --- |
| `cuda_arch` | `"native"` | [CMake detects the visible GPU](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html). You can specify a numeric architecture such as `89` for an L20. |
| `streams` | 4 | Maximum number of CUDA worker streams, from 1 to 16. |
| `batch_points` | 32768 | Target number of vectors per buffer. Reduce this first if GPU memory is tight. A block larger than the target occupies a buffer by itself. |
| `warps` | 4 | Warps that share pruning work for a source vector. Choose 1, 2, 4, or 8. |
| `iterations` | 4 | Number of neighbor refinement iterations. Use a positive even integer. |

### Query parameters in `search`

| Key | Value | Meaning |
| --- | ---: | --- |
| `K` | 10 | Requested neighbors per query. Genome provides ten ground-truth neighbors per query, so use a value from 1 to 10. |
| `num_threads` | 100 | CPU threads that process independent queries in parallel. |
| `sigma` | 8 | Maximum entries sampled per eligible block and per uncovered PMS. Within a block, sampling takes one unseen vector per group per round. |
| `seed` | 42 | Starting seed for entry sampling. The runner adds the query ID to it. |
| `Lsearch` | 29 widths | Capacities of the search queue. Use a strictly increasing list of integers, each at least `K`. Larger values let the search retain more candidates. |

### A small CPU example

This example uses eight threads and three search widths. It runs both
workloads and keeps the original Genome configuration intact.

```bash
python3 - <<'PY'
import json
from pathlib import Path

cfg = json.loads(Path("configs/genome.json").read_text())
cfg["build"].update(backend="cpu", build_threads=8)
cfg["search"].update(num_threads=8, Lsearch=[100, 500, 1000])
Path("configs/quick.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY
python3 run.py configs/quick.json --output results/quick
```

## Tests

[tests/index.cpp](tests/index.cpp) generates small inputs in memory, so
you can test the implementation before downloading Genome. The CPU tests
cover block partitioning, missing group links, entry selection, promotion
between levels, and full-width search against exhaustive answers.

```bash
cmake -S . -B build/test -DCMAKE_BUILD_TYPE=Release
cmake --build build/test -j 6
ctest --test-dir build/test --output-on-failure
```

On a GPU machine, run the following commands to include the CUDA test.
It sends five blocks through three batches to check that reusing the two
buffers preserves the mapping between local and global vector IDs.

```bash
cmake -S . -B build/test-cuda -DCMAKE_BUILD_TYPE=Release \
  -DPANG_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/test-cuda -j 6
ctest --test-dir build/test-cuda --output-on-failure
```
