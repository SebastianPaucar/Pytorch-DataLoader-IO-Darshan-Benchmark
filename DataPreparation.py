import numpy as np
import os
import subprocess

# Configuration
output_dir = "SyntheticDataset"
total_size_gb_range = (5, 10)
file_size_mb_range = (100, 1000)
block_mb = 4
seed = 42

# Initialization
np.random.seed(seed)
os.makedirs(output_dir, exist_ok=True)

KB, MB, GB = 1024, 1024**2, 1024**3
total_size_gb = np.random.randint(*total_size_gb_range)
total_bytes = total_size_gb * GB
print(f"Total dataset size: {total_size_gb} GB")

block_bytes = block_mb * MB
current_bytes = 0
file_index = 0

file_paths = []

# Generate files until the target dataset size is reached
while current_bytes < total_bytes:
    file_bytes = np.random.randint(*file_size_mb_range) * MB
    file_bytes = min(file_bytes, total_bytes - current_bytes)

    file_path = os.path.join(output_dir, f"data_{file_index:03d}.bin")
    file_paths.append(file_path)

    # Write the file in blocks to avoid allocating large arrays
    with open(file_path, "wb") as f:
        for start in range(0, file_bytes, block_bytes):
            this_block = min(block_bytes, file_bytes - start)
            num_elements = this_block // 4
            block_data = np.random.rand(num_elements).astype(np.float32)
            f.write(block_data.tobytes())

    print(f"Created {file_path} ({file_bytes / MB:.1f} MB)")
    current_bytes += file_bytes
    file_index += 1

print(f"Dataset created in {output_dir}, total size: {current_bytes / GB:.2f} GB\n")

# Verify the size of each generated file using du -h
print("Verifying file sizes with du -h:")
for path in file_paths:
    print(subprocess.run(["du", "-h", path], capture_output=True, text=True).stdout.strip())

# Verify total dataset size on disk
print("\nTotal size on disk:")
print(subprocess.run(["du", "-h", output_dir], capture_output=True, text=True).stdout.strip())

