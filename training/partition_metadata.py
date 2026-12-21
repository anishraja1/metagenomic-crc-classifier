import pandas as pd

# Divide the Yachida samples into batches to be processed across 4 VMs

df = pd.read_csv("files/metadata/yachida/validated_run_metadata.csv")

df = df.sort_values("seq_reads", ascending=False) # Balance the workload across VMs

NUM_VMS = 4

for i in range(NUM_VMS):
    batch = df.iloc[i::NUM_VMS].copy()

    batch.to_csv(
        f"files/metadata/yachida/batch_{i+1}.csv",
        index=False
    )

    print(f"Batch {i+1}: {len(batch)} samples")
    print(f"Total sequencing reads: {batch['seq_reads'].sum():,}")