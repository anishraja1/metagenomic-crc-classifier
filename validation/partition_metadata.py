import pandas as pd

# Divide the Zeller samples into batches to be processed across 4 VMs

df = pd.read_csv(
    "files/metadata/zeller/validated_run_metadata.csv"
)

NUM_VMS = 4

# Partition by sample rather than sequencing runs
df_samples = df[
    ["biosample_accession", "seq_reads"]
].drop_duplicates(subset="biosample_accession")

# Balance the workload across VMs
df_samples = df_samples.sort_values(
    "seq_reads", ascending=False
)

for i in range(NUM_VMS):
    samples = df_samples.iloc[i::NUM_VMS]

    batch = df[
        df["biosample_accession"].isin(
            samples["biosample_accession"]
        )
    ].copy()

    batch.to_csv(
        f"files/metadata/zeller/batch_{i+1}.csv",
        index=False
    )

    print(f"Batch {i+1}: {len(samples)} samples")
    print(f"Sequencing runs: {len(batch)}")
    print(f"Total sequencing reads: {samples['seq_reads'].sum():,}")