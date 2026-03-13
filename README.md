# Technical Warm-Up Exercise Report

## PyTorch DataLoader Microbenchmark and Darshan I/O Analysis

**“Characterizing I/O Performance for ML Data Loaders at Scale Using Darshan.”**

The goal of this exercise is to construct a reproducible microbenchmark that evaluates the performance of the PyTorch DataLoader when reading data from large binary datasets, and to investigate how the number of data loading workers affects throughput and overall data pipeline performance.

---

## Repository Structure

```
.
├── DataPreparation.py
├── DataPreparation.log
├── ImplementationBenchmarking.py
├── ImplementationBenchmarking.log
├── BenchmarkingPhaseResults/
│   ├── BenchmarkingPhaseResults.csv
│   └── BenchmarkingPhaseResults.png
├── darshan_reports/
│   ├── run_1_ranks.html
│   ├── run_2_ranks.html
│   ├── run_4_ranks.html
│   ├── run_8_ranks.html
│   └── run_32_ranks.html
└── README.md
```

**Files**

* `DataPreparation.py` **(Phase 1 of the evaluation task)**
  Generates a reproducible on-disk synthetic dataset (5–10 GB) composed of multiple `.bin` files (100 MB–1 GB) containing random float32 values. `DataPreparation.log` is the log output of this script.

* `ImplementationBenchmarking.py` **(Phase 2 + Phase 3 of the evaluation task)**
  Implements a PyTorch `Dataset` and `DataLoader` to load the dataset from disk using different numbers of workers and a fixed batch size. Each benchmark run iterates over the dataset once, excluding worker initialization overhead **(Phase 2)**, and measures data loading performance **(Phase 3)**. `ImplementationBenchmarking.log` is the log output of this script.

* `BenchmarkingPhaseResults/`
  Contains benchmark outputs:

  * `BenchmarkingPhaseResultsg.csv`: CSV file with raw data loading performance metrics (total iteration time, throughput, and scaling efficiency) for each worker configuration.
  * `BenchmarkingPhaseResults.png`: Performance plots generated from the benchmark results.

* `darshan_reports/`
  Contains several Darshan summary reports collected from a distributed PyTorch traning run:

  * `run_1_ranks.html`: Darshan report for a run with a single MPI rank.
  * `run_2_ranks.html`: Darshan report	for a run with 2 MPI ranks.
  * `run_4_ranks.html`: Darshan report	for a run with 4 MPI ranks.
  * `run_8_ranks.html`: Darshan report	for a run with 8 MPI ranks.
  * `run_32_ranks.html`: Darshan report for a run with 32 MPI ranks.

---

## Setup

Experiments were conducted on **Rocky Linux 8.10 (Green Obsidian)**. Create a dedicated Conda environment and install the required dependencies:

```bash
conda create -n gsoc_darshan python=3.10 -c conda-forge -y
conda activate gsoc_darshan
conda install pytorch numpy matplotlib -c conda-forge -y
```

Run the scripts in the following order:

```bash
nohup python DataPreparation.py > DataPreparation.log 2>&1 &
```

This creates `SyntheticDataset/`, containing the `data_*.bin` files on disk.

```bash
nohup python ImplementationBenchmarking.py > ImplementationBenchmarking.log 2>&1 &
```

This uses the `SyntheticDataset/data_*.bin` files to run the benchmark.

> Background execution generates the logs `DataPreparation.log` and `ImplementationBenchmarking.log`, included in this repository for reference.

---

## Phase 1: Data Preparation

Overall worklow of `DataPreparation.py`:

![Workflow1](images/phase1.png)


Output log:

```bash
Total dataset size: 8 GB
Created SyntheticDataset/data_000.bin (960.0 MB)
Created SyntheticDataset/data_001.bin (207.0 MB)
Created SyntheticDataset/data_002.bin (300.0 MB)
Created SyntheticDataset/data_003.bin (317.0 MB)
Created SyntheticDataset/data_004.bin (689.0 MB)
Created SyntheticDataset/data_005.bin (227.0 MB)
Created SyntheticDataset/data_006.bin (155.0 MB)
Created SyntheticDataset/data_007.bin (685.0 MB)
Created SyntheticDataset/data_008.bin (703.0 MB)
Created SyntheticDataset/data_009.bin (435.0 MB)
Created SyntheticDataset/data_010.bin (582.0 MB)
Created SyntheticDataset/data_011.bin (109.0 MB)
Created SyntheticDataset/data_012.bin (987.0 MB)
Created SyntheticDataset/data_013.bin (592.0 MB)
Created SyntheticDataset/data_014.bin (519.0 MB)
Created SyntheticDataset/data_015.bin (622.0 MB)
Created SyntheticDataset/data_016.bin (103.0 MB)
Dataset created in SyntheticDataset, total size: 8.00 GB

Verifying file sizes with du -h:
960M	SyntheticDataset/data_000.bin
207M	SyntheticDataset/data_001.bin
300M	SyntheticDataset/data_002.bin
317M	SyntheticDataset/data_003.bin
689M	SyntheticDataset/data_004.bin
227M	SyntheticDataset/data_005.bin
155M	SyntheticDataset/data_006.bin
685M	SyntheticDataset/data_007.bin
703M	SyntheticDataset/data_008.bin
435M	SyntheticDataset/data_009.bin
582M	SyntheticDataset/data_010.bin
109M	SyntheticDataset/data_011.bin
987M	SyntheticDataset/data_012.bin
592M	SyntheticDataset/data_013.bin
519M	SyntheticDataset/data_014.bin
622M	SyntheticDataset/data_015.bin
103M	SyntheticDataset/data_016.bin

Total size on disk:
8.0G	SyntheticDataset
```

> **Brief Summary of Phase-1 results:** The data preparation stage generated a synthetic dataset of 8 GB composed of 17 binary files ranging from 103 MB to 987 MB. Each file stores random `float32` values and is written incrementally in 4 MB blocks to avoid large memory allocations during generation. Disk usage verification with `du -h` confirms that the generated files occupy exactly 8.0 GB on disk.

---

## Phase 2 + 3: Implementation + Benchmarking

Overall worklow of `ImplementationBenchmarking.py`:

![Workflow2](images/phase2-3.png)

Output log:

```bash
Dataset structure

data_000.bin
  size: 960.0 MB
  samples: 960

data_001.bin
  size: 207.0 MB
  samples: 207

...

data_016.bin
  size: 103.0 MB
  samples: 103

Total samples in dataset: 8192

Running warm-up...

 Workers |  Batches |    Samples |   Elapsed(s) |   Throughput(samp/s) |  Scaling E (%)
-----------------------------------------------------------------------------------------------
       1 |      128 |       8192 |        99.23 |                82.56 |         100.00
       2 |      128 |       8192 |        53.66 |               152.68 |          92.47
       4 |      128 |       8192 |        28.49 |               287.49 |          87.06
       8 |      128 |       8192 |        18.94 |               432.59 |          65.50

Benchmark results saved to 'BenchmarkingPhaseResults/BenchmarkingPhaseResults.csv'

Plots saved as 'BenchmarkingPhaseResults/BenchmarkingPhaseResults.png'
```

The log also shows the table stored in `BenchmarkingPhaseResults/BenchmarkingPhaseResults.csv`.  
The plot generated from this data is saved in `BenchmarkingPhaseResults/BenchmarkingPhaseResults.png`:

![Benchmarking](BenchmarkingPhaseResults/BenchmarkingPhaseResults.png)


> **Brief Summary of Phase-2 + Phase-3 results:** The benchmark iterates over an 8 GB synthetic dataset (8,192 samples of 1 MB each) using PyTorch DataLoader with different numbers of workers (1, 2, 4, 8). Throughput increases from 82.6 to 432.6 samples/s as workers increase, reducing total iteration time from 99.2 s to 18.9 s. While parallel loading significantly improves performance, scaling efficiency decreases from 92% (2 workers) to 65% (8 workers), suggesting growing overhead and I/O contention at higher concurrency levels.

---

## Darshan I/O Analysis

After anylizing the provided reports:

> **Does I/O scale proportionally with the number of ranks?**

No. The total I/O volume remains constant across all runs (~52.6 MiB read and ~212 KiB written) because each experiment processes the same dataset.

However, the aggregate I/O throughput increases initially with the number of ranks:

| Ranks | I/O Throughput |
| ----- | -------------- |
| 1     | 126.6 MiB/s    |
| 2     | 242.8 MiB/s    |
| 4     | 507.6 MiB/s    |
| 8     | 474.5 MiB/s    |
| 32    | 473.5 MiB/s    |

Throughput scales well from 1 to 4 ranks, but saturates beyond 4 ranks, indicating that the storage system or I/O access pattern becomes the limiting factor.

> **What filesystem-level issues might occur at larger scale?**

At higher rank counts, several issues may limit scalability:

* Filesystem contention as many processes concurrently access the same small set of files (only 8 files).
* Metadata server pressure, since multiple ranks repeatedly open the same files.
* Locking and synchronization overhead at the POSIX filesystem layer.
* I/O bandwidth saturation, where the storage backend reaches its maximum throughput.

These factors likely explain the plateau observed between 8 and 32 ranks.


> **What changes to the data loading strategy could improve scalability?**

Several improvements could reduce filesystem contention and improve parallel I/O efficiency and scaling:

* Shard the dataset across more files so different ranks read independent file subsets.
* Use rank-aware data partitioning to avoid multiple ranks reading the same files.
* Use larger sequential reads to reduce small POSIX operations.
* Introduce local caching or prefetching on each node.

---

