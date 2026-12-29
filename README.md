# Shared-Prefix Block Connectivity for Efficient Label-Filtered Approximate Nearest Neighbor Search

**PANG** (Prefix-Aggregated Neighborhood Graph) searches for the nearest
vectors that carry every label in a query. When a whole block of vectors
shares the required labels, PANG can search that block without checking
each vector's labels individually.

This guide walks you through the Genome example. You'll build the index
once and use it for two query workloads, covering the 0–10% and 10–40%
selectivity ranges. Run the commands below from the repository root.

## 1. Prepare the Genome data

The dataset is distributed separately. Once you have the Genome files,
create a `data/` directory in the repository root and put the entire
`Genome/` folder inside it. The directory tree should look like this.

```text
data/Genome/
├── Genome_base.bin
├── Genome_base_labels.txt
├── query_minlen1_sel0to10pct/
│   ├── Genome_query.bin
│   └── Genome_query_labels.txt
├── query_minlen1_sel10to40pct/
│   ├── Genome_query.bin
│   └── Genome_query_labels.txt
└── GroundTruth/
    ├── query_minlen1_sel0to10pct/
    │   └── Genome_gt_labels_containment.bin
    └── query_minlen1_sel10to40pct/
        └── Genome_gt_labels_containment.bin
```

Both workloads use the same base vectors and labels. Keep each query set
paired with the ground-truth file in the matching subdirectory.

## 2. Code and configuration

[configs/genome.json](configs/genome.json) contains the paper settings for
this example. If your files follow the layout above, you can run it as is.

[run.py](run.py) checks the input paths, compiles PANG, and runs both
workloads. The [CUDA code](src/cuda/) builds the graphs within blocks.
The CPU handles [prefix tree lookup](src/trie.cpp) and [graph search](src/search.cpp).
For the C++ interface, see [index.h](include/pang/index.h).

Choose one of the two ways to run the example below. Both write to
`results/Genome/`.

## 3. Run with Docker

You'll need a Linux host with an NVIDIA GPU, a driver compatible with
CUDA 12.4, [Docker Engine](https://docs.docker.com/engine/install/), and
the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

**Check that Docker can see your GPU.**

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-devel-ubuntu22.04 nvidia-smi
```

**Run both workloads** once you see your GPU in the list.

```bash
bash docker-run.sh configs/genome.json
```

The first run takes longer because Docker downloads the CUDA image and
installs the build tools. The [launch script](docker-run.sh) mounts
`data/` read-only and keeps the output on your host after the container exits.

## 4. Run locally

For a local GPU build, install Python 3.9+, CMake 3.24+, a C++17 compiler
with OpenMP, and CUDA 12.4. Make sure `nvcc` is on your `PATH` or set
`CUDACXX` to its full path.

```bash
python3 run.py configs/genome.json
```

If you keep the data elsewhere, set `data_root` to the directory containing
`Genome/` and `result_root` to the directory containing `Genome/GroundTruth/`.
Relative paths start at the directory containing the JSON file. To check
the paths before compiling, run `python3 run.py configs/genome.json --check`.

For a CPU-only run, set `build.backend` to `"cpu"` in the same configuration
and run the Python command again. This option requires no CUDA toolkit.
