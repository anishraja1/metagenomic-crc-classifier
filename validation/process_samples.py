
import pandas as pd
import subprocess
from pathlib import Path
import time
import shlex
import json
import argparse
import shutil

# Process Zeller sequencing data from SRA download through taxonomic profiling

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
TARGET_READS = 13_000_000

# MetaPhlAn database location and version
db_dir = Path.home() / "databases/metaphlan"
db_index = "mpa_vJan26_CHOCOPhlAnSGB_202611"

# NCBI public SRA repository hosted on Amazon S3
SRA_URL = "https://sra-pub-run-odp.s3.amazonaws.com/sra"

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Execute commands and record their runtimes
def run_command(command, output_file=None):
    command_text = shlex.join(command)

    if output_file is not None:
        command_text += f" > {shlex.quote(str(output_file))}"

    print(f"Executing: {command_text}", flush=True)

    start = time.perf_counter()

    if output_file is None:
        subprocess.run(command, check=True)
    else:
        with open(output_file, "w") as f:
            subprocess.run(command, stdout=f, check=True)

    elapsed = time.perf_counter() - start
    print(f"Runtime: {elapsed / 60:.2f} minutes", flush=True)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Retrieve the number of reads remaining after quality control
def get_filtered_read_count(file_path):
    with open(file_path, "r") as f:
        report = json.load(f)

    return report["summary"]["after_filtering"]["total_reads"]

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Check whether a file exists and is nonempty
def has_reads(path):
    return path.is_file() and path.stat().st_size > 0

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Combine FASTQ files from multiple sequencing runs
def append_fastq(source, destination):
    with open(source, "rb") as src:
        with open(destination, "ab") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Parse metadata path and sample limit
parser = argparse.ArgumentParser()
parser.add_argument("metadata")
parser.add_argument("--limit", type=int, default=None)
args = parser.parse_args()

df = pd.read_csv(args.metadata)

if df["run_accession"].duplicated().any():
    raise ValueError("Duplicate run accessions detected")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Process all sequencing runs belonging to each sample
for i, (sample_id, runs) in enumerate(
    df.groupby("biosample_accession", sort=False)
):
    if args.limit is not None and i >= args.limit:
        break

    sample_dir = (
        Path("files/sequencing_zeller_13m")
        / sample_id
        / "combined"
    ).resolve()

    sample_dir.mkdir(parents=True, exist_ok=True)

    completion_marker = sample_dir / "completed.txt"
    exclusion_marker = sample_dir / "excluded_low_depth.txt"
    profile = sample_dir / "profile_13m.txt"
    work_dir = sample_dir / "work"

    print(f"\nProcessing {sample_id}", flush=True)
    print(f"Number of sequencing runs: {len(runs)}")

    # - - - - - - - - - - - - - - - - - - - - - -
    # Skip previously completed or excluded samples
    if completion_marker.exists() and has_reads(profile):
        print(f"Skipping {sample_id}: already completed")
        continue

    if exclusion_marker.exists():
        print(f"Skipping {sample_id}: previously excluded")
        continue

    # - - - - - - - - - - - - - - - - - - - - - -
    try:
        # Remove unfinished intermediate files from previous attempts
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir()

        completion_marker.unlink(missing_ok=True)
        profile.unlink(missing_ok=True)

        raw_1 = work_dir / "raw_1.fastq"
        raw_2 = work_dir / "raw_2.fastq"
        raw_unpaired = work_dir / "raw_unpaired.fastq"

        # - - - - - - - - - - - - - - - - - - - - - -
        # Download, convert, and combine all runs
        for _, row in runs.iterrows():

            run_id = row["run_accession"]
            layout = row["library_layout"]

            print(f"\nProcessing run {run_id} ({layout})")

            run_dir = work_dir / run_id
            run_dir.mkdir()

            sra_file = run_dir / run_id

            run_command([
                "wget",
                "--tries=3",
                "--timeout=60",
                "-O", str(sra_file),
                f"{SRA_URL}/{run_id}/{run_id}"
            ])

            run_command([
                "vdb-validate", str(sra_file)
            ])

            run_command([
                "fasterq-dump",
                str(sra_file),
                "--split-3",
                "-e", "8",
                "-O", str(run_dir),
                "-t", str(run_dir / "tmp")
            ])

            run_1 = run_dir / f"{run_id}_1.fastq"
            run_2 = run_dir / f"{run_id}_2.fastq"
            run_unpaired = run_dir / f"{run_id}.fastq"

            if layout == "PAIRED":

                if not has_reads(run_1) or not has_reads(run_2):
                    raise ValueError(
                        f"Missing paired reads for {run_id}"
                    )

                append_fastq(run_1, raw_1)
                append_fastq(run_2, raw_2)

                if has_reads(run_unpaired):
                    append_fastq(run_unpaired, raw_unpaired)

            elif layout == "SINGLE":

                if not has_reads(run_unpaired):
                    raise ValueError(
                        f"Missing single-end reads for {run_id}"
                    )

                append_fastq(run_unpaired, raw_unpaired)

            else:
                raise ValueError(f"Unknown library layout: {layout}")

            # Remove each run after combining its reads
            shutil.rmtree(run_dir)

        # - - - - - - - - - - - - - - - - - - - - - -
        has_paired = has_reads(raw_1) and has_reads(raw_2)
        has_unpaired = has_reads(raw_unpaired)

        clean_1 = work_dir / "clean_1.fastq"
        clean_2 = work_dir / "clean_2.fastq"
        clean_unpaired = work_dir / "clean_unpaired.fastq"

        paired_reads = 0
        unpaired_reads = 0

        # Quality control
        if has_paired:

            run_command([
                "fastp",
                "-i", str(raw_1),
                "-I", str(raw_2),
                "-o", str(clean_1),
                "-O", str(clean_2),
                "--detect_adapter_for_pe",
                "-w", "8",
                "-h", str(sample_dir / "fastp_paired.html"),
                "-j", str(sample_dir / "fastp_paired.json")
            ])

            paired_reads = get_filtered_read_count(
                sample_dir / "fastp_paired.json"
            )

            raw_1.unlink()
            raw_2.unlink()

        if has_unpaired:

            run_command([
                "fastp",
                "-i", str(raw_unpaired),
                "-o", str(clean_unpaired),
                "-w", "8",
                "-h", str(sample_dir / "fastp_unpaired.html"),
                "-j", str(sample_dir / "fastp_unpaired.json")
            ])

            unpaired_reads = get_filtered_read_count(
                sample_dir / "fastp_unpaired.json"
            )

            raw_unpaired.unlink()

        total_reads = paired_reads + unpaired_reads

        print(f"Paired reads: {paired_reads:,}")
        print(f"Unpaired reads: {unpaired_reads:,}")
        print(f"Total reads after QC: {total_reads:,}")

        # Exclude samples with insufficient reads after QC (quality control)
        if total_reads < TARGET_READS:

            print(f"Skipping {sample_id}: insufficient reads after QC")

            exclusion_marker.write_text(
                f"Reads after QC: {total_reads}\n"
            )

            continue

        # - - - - - - - - - - - - - - - - - - - - - -
        # Calculate subsampling targets
        total_pairs = paired_reads // 2
        fraction = TARGET_READS / total_reads

        target_pairs = round(total_pairs * fraction)

        min_pairs = max(
            0, (TARGET_READS - unpaired_reads + 1) // 2
        )

        max_pairs = min(total_pairs, TARGET_READS // 2)

        target_pairs = max(
            min_pairs, min(target_pairs, max_pairs)
        )

        target_unpaired = TARGET_READS - 2 * target_pairs

        print(f"Subsampling fraction: {fraction:.4f}")
        print(f"Target read pairs: {target_pairs:,}")
        print(f"Target unpaired reads: {target_unpaired:,}")

        # - - - - - - - - - - - - - - - - - - - - - -
        # Subsampling
        sub_1 = work_dir / "sub_1.fastq"
        sub_2 = work_dir / "sub_2.fastq"
        sub_unpaired = work_dir / "sub_unpaired.fastq"

        subsampling_tasks = [
            (clean_1, sub_1, target_pairs),
            (clean_2, sub_2, target_pairs),
            (clean_unpaired, sub_unpaired, target_unpaired)
        ]

        sub_inputs = []

        for input_file, output_file, count in subsampling_tasks:

            if count == 0:
                continue

            run_command([
                "seqtk", "sample", "-2", "-s42",
                str(input_file), str(count)
            ], output_file=output_file)

            sub_inputs.append(output_file)
            input_file.unlink()

        # - - - - - - - - - - - - - - - - - - - - - -
        # Taxonomic profiling
        mapping_file = work_dir / "mapping_13m.bz2"
        temporary_profile = work_dir / "profile_13m.txt"

        run_command([
            "metaphlan",
            ",".join(str(file) for file in sub_inputs),
            "--input_type", "fastq",
            "--db_dir", str(db_dir),
            "--index", db_index,
            "--nproc", "8",
            "--mapout", str(mapping_file),
            "-o", str(temporary_profile)
        ])

        # - - - - - - - - - - - - - - - - - - - - - -
        if not has_reads(temporary_profile):
            raise OSError("Missing or empty taxonomic profile")

        temporary_profile.replace(profile)

        completion_marker.write_text("Completed\n")

        print(f"SUCCESS: {sample_id}", flush=True)

    # - - - - - - - - - - - - - - - - - - - - - -
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as e:
        print(f"FAILED: {sample_id}: {e}", flush=True)

    # Remove intermediate files regardless of processing outcome
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)