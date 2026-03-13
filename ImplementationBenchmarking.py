import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import glob
import os
import time
import matplotlib.pyplot as plt
import csv

# --------------------------------------------------
# Custom Dataset
# --------------------------------------------------

class BinDataset(Dataset):

    def __init__(self, file_list, sample_bytes=1*1024*1024):

        self.sample_bytes = sample_bytes
        self.sample_floats = sample_bytes // 4  # float32 = 4 bytes
        self.samples = []

        print("\nDataset structure\n")

        for path in file_list:

            file_size = os.path.getsize(path)
            num_samples = file_size // sample_bytes

            print(f"{os.path.basename(path)}")
            print(f"  size: {file_size/1024**2:.1f} MB")
            print(f"  samples: {num_samples}\n")

            for i in range(num_samples):
                offset = i * self.sample_floats
                self.samples.append((path, offset))

        print(f"Total samples in dataset: {len(self.samples)}\n")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        file_path, offset = self.samples[idx]

        data = np.memmap(
            file_path,
            dtype=np.float32,
            mode="r",
            offset=offset * 4,
            shape=(self.sample_floats,)
        )

        return torch.from_numpy(np.array(data))


# --------------------------------------------------
# Warm-up
# --------------------------------------------------

def warmup(dataset, worker_configs, batch_size):

    print("Running warm-up...\n")

    for nw in worker_configs:

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=nw
        )

        # Load one batch to initialize workers
        for _ in loader:
            break


# --------------------------------------------------
# Benchmark
# --------------------------------------------------

def run_benchmark(dataset, worker_configs, batch_size, results_dir):

    results = {}
    throughput_results = {}
    benchmark_rows = []

    print(f"{'Workers':>8} | {'Batches':>8} | {'Samples':>10} | {'Elapsed(s)':>12} | {'Throughput(samp/s)':>20} | {'Scaling E (%)':>14}")
    print("-"*95)

    T1 = None

    for num_workers in worker_configs:

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers
        )

        start_time = time.time()

        total_samples = 0
        total_batches = 0

        for batch in loader:

            total_batches += 1
            total_samples += batch.size(0)

        elapsed = time.time() - start_time
        throughput = total_samples / elapsed

        results[num_workers] = elapsed
        throughput_results[num_workers] = throughput

        if T1 is None:
            T1 = elapsed
            scaling = 100.0
        else:
            scaling = T1 * 100 / (num_workers * elapsed)

        print(f"{num_workers:>8} | {total_batches:>8} | {total_samples:>10} | {elapsed:>12.2f} | {throughput:>20.2f} | {scaling:>14.2f}")

        benchmark_rows.append({
            "workers": num_workers,
            "batches": total_batches,
            "samples": total_samples,
            "iteration time": elapsed,
            "throughput": throughput,
            "scaling E": scaling
        })

    # Save CSV
    csv_filename = os.path.join(results_dir, "BenchmarkingPhaseResults.csv")

    with open(csv_filename, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "workers",
                "batches",
                "samples",
                "iteration time",
                "throughput",
                "scaling E"
            ]
        )

        writer.writeheader()
        writer.writerows(benchmark_rows)

    print(f"\nBenchmark results saved to '{csv_filename}'")

    return results, throughput_results


# --------------------------------------------------
# Plot results
# --------------------------------------------------

def plot_results(results, throughput_results, results_dir):

    num_workers_list = list(results.keys())
    elapsed_times = [results[n] for n in num_workers_list]
    throughputs = [throughput_results[n] for n in num_workers_list]
    scaling_eff = [100.0 if n == 1 else results[1]*100/(n*results[n]) for n in num_workers_list]

    plt.figure(figsize=(14,4))

    # Elapsed time
    plt.subplot(1,3,1)
    plt.plot(num_workers_list, elapsed_times, marker='o')
    plt.xlabel('Num workers')
    plt.ylabel('Elapsed time (s)')
    plt.title('Elapsed time vs Num workers')

    # Throughput
    plt.subplot(1,3,2)
    plt.plot(num_workers_list, throughputs, marker='o')
    plt.xlabel('Num workers')
    plt.ylabel('Samples per second')
    plt.title('Throughput vs Num workers')

    # Scaling efficiency
    plt.subplot(1,3,3)
    plt.plot(num_workers_list, scaling_eff, marker='o')
    plt.xlabel('Num workers')
    plt.ylabel('Efficiency (%)')
    plt.title('Scaling efficiency')

    plt.tight_layout()

    plot_filename = os.path.join(results_dir, "BenchmarkingPhaseResults.png")
    plt.savefig(plot_filename)

    print(f"\nPlots saved as '{plot_filename}'")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    data_dir = "SyntheticDataset"
    file_list = sorted(glob.glob(os.path.join(data_dir, "*.bin")))

    dataset = BinDataset(file_list, sample_bytes=1*1024*1024)

    batch_size = 64
    worker_configs = [1, 2, 4, 8]

    results_dir = "BenchmarkingPhaseResults"
    os.makedirs(results_dir, exist_ok=True)

    warmup(dataset, worker_configs, batch_size)

    results, throughput_results = run_benchmark(
        dataset,
        worker_configs,
        batch_size,
        results_dir
    )

    plot_results(results, throughput_results, results_dir)


if __name__ == "__main__":
    main()
