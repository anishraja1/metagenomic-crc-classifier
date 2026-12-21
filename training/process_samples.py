import pandas as pd
import subprocess
from pathlib import Path
import time
import shlex
import json
import sys

# Process Yachida sequencing data from FASTQ downloading through taxonomic profiling

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Pipeline settings
DRY_RUN = True
TARGET_READS = 13_000_000

# MetaPhlAn database location and version
db_dir = Path.home() / "databases/metaphlan"
db_index = "mpa_vJan26_CHOCOPhlAnSGB_202611"

# Aspera executable and key locations
aspera_dir = Path.home() / "miniforge3/envs/aspera"
ascp = aspera_dir / "bin/ascp"
aspera_key = aspera_dir / "etc/asperaweb_id_dsa.openssh"

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Execute commands and record their runtimes
def run_command(command, output_file=None):
    command_text = shlex.join(command)

    if output_file is not None:
        command_text += f" > {shlex.quote(str(output_file))}"

    print(f"Executing: {command_text}", flush=True)

    if DRY_RUN:
        return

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
def get_filtered_read_count(file_path: Path) -> int:
    with open(file_path, "r") as f:
        report = json.load(f)

    return report["summary"]["after_filtering"]["total_reads"]

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Load metadata for the samples to be processed
metadata_path = (
    sys.argv[1] if len(sys.argv) > 1
    else "files/metadata/yachida/validated_run_metadata.csv"
)

df = pd.read_csv(metadata_path)

for column in ["fastq_url", "fastq_1_url", "fastq_2_url"]:
    df[column + "_status"] = pd.to_numeric(
        df[column + "_status"], errors="coerce"
    )

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

for _, row in df.iterrows():
    sample_id = row["sample_accession"]
    run_id = row["run_accession"]

    sample_dir = Path("files/sequencing_13m") / sample_id / run_id

    try:
        print()

        print(f"Processing {sample_id} ({run_id})")

        # - - - - - - - - - - - - - - - - - - -
        # Check FASTQ file availability
        if (
            row["fastq_1_url_status"] != 200
            or row["fastq_2_url_status"] != 200
        ):
            print(f"Skipping {run_id}: paired FASTQ files unavailable")
            continue

        if row["fastq_url_status"] not in [200, 404]:
            print(f"Skipping {run_id}: unresolved unpaired FASTQ status")
            continue

        has_unpaired = row["fastq_url_status"] == 200

        sample_dir.mkdir(parents=True, exist_ok=True)

        # Skip previously completed or excluded samples
        completion_marker = sample_dir / "completed.txt"

        if completion_marker.exists():
            print(f"Skipping {run_id}: already completed")
            continue

        if (sample_dir / "excluded_low_depth.txt").exists():
            print(f"Skipping {run_id}: previously excluded")
            continue

        if not DRY_RUN:
            intermediate_files = [
                *sample_dir.glob("*.fastq"),
                *sample_dir.glob("mapping_*.bz2"),
                *sample_dir.glob("profile_*.txt")
            ]

            for file in intermediate_files:
                print(f"Removing leftover file: {file}")
                file.unlink(missing_ok=True)

        print(f"Directory: {sample_dir}")
        print(f"Unpaired reads available: {has_unpaired}")

        # - - - - - - - - - - - - - - - - - - -
        # Download FASTQ files from DDBJ using Aspera
        urls = [
            row["fastq_1_url"],
            row["fastq_2_url"]
        ]

        if has_unpaired:
            urls.append(row["fastq_url"])

        for url in urls:
            remote_path = url.replace(
                "https://ddbj.nig.ac.jp/public",
                "anonftp@ascp.ddbj.nig.ac.jp:",
                1
            )

            run_command([
                str(ascp),
                "-P", "33001",
                "-l", "1000m",
                "-k", "2",
                "-i", str(aspera_key),
                remote_path,
                str(sample_dir) + "/"
            ])

        # - - - - - - - - - - - - - - - - - - -
        # Decompress FASTQ files
        compressed_files = [sample_dir / url.split("/")[-1] for url in urls]

        run_command([
            "lbzip2",
            "-d",
            "-k",
            "-n", "8",
            *[str(file) for file in compressed_files]
        ])

        # - - - - - - - - - - - - - - - - - - -
        # Perform quality control on paired and unpaired reads
        raw_1 = sample_dir / f"{run_id}_1.fastq"
        raw_2 = sample_dir / f"{run_id}_2.fastq"
        raw_unpaired = sample_dir / f"{run_id}.fastq"

        clean_1 = sample_dir / "clean_1.fastq"
        clean_2 = sample_dir / "clean_2.fastq"
        clean_unpaired = sample_dir / "clean_unpaired.fastq"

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

        if has_unpaired:
            run_command([
                "fastp",
                "-i", str(raw_unpaired),
                "-o", str(clean_unpaired),
                "-w", "8",
                "-h", str(sample_dir / "fastp_unpaired.html"),
                "-j", str(sample_dir / "fastp_unpaired.json")
            ])

        # - - - - - - - - - - - - - - - - - - -

        if DRY_RUN:
            # Simulated read counts for local testing
            paired_reads = 50_000_000
            unpaired_reads = 1_000_000 if has_unpaired else 0
        else:
            paired_reads = get_filtered_read_count(
                sample_dir / "fastp_paired.json"
            )

            unpaired_reads = 0

            if has_unpaired:
                unpaired_reads = get_filtered_read_count(
                    sample_dir / "fastp_unpaired.json"
                )

        total_reads = paired_reads + unpaired_reads

        print(f"Paired reads: {paired_reads:,}")
        print(f"Unpaired reads: {unpaired_reads:,}")
        print(f"Total reads after QC: {total_reads:,}")

        # - - - - - - - - - - - - - - - - - - -
        # Exclude samples with insufficient reads after QC (quality control)
        if total_reads < TARGET_READS:
            print(f"Skipping {run_id}: insufficient reads after QC")

            files_to_remove = (
                compressed_files
                + [file.with_suffix("") for file in compressed_files]
                + [clean_1, clean_2]
            )

            if has_unpaired:
                files_to_remove.append(clean_unpaired)

            if not DRY_RUN:
                for file in files_to_remove:
                    file.unlink(missing_ok=True)

                (sample_dir / "excluded_low_depth.txt").write_text(
                    f"Reads after QC: {total_reads}\n"
                )

            continue

        # - - - - - - - - - - - - - - - - - - -
        # Calculate the subsampling targets for paired and unpaired reads
        total_pairs = paired_reads // 2
        fraction = TARGET_READS / total_reads

        target_pairs = round(total_pairs * fraction)

        min_pairs = max(0, (TARGET_READS - unpaired_reads + 1) // 2)
        max_pairs = min(total_pairs, TARGET_READS // 2)

        target_pairs = max(min_pairs, min(target_pairs, max_pairs))

        target_unpaired = TARGET_READS - 2 * target_pairs

        print(f"Subsampling fraction: {fraction:.4f}")
        print(f"Target read pairs: {target_pairs:,}")
        print(f"Target unpaired reads: {target_unpaired:,}")

        # - - - - - - - - - - - - - - - - - - -
        # Subsample reads while preserving read pairing
        sub_1 = sample_dir / "sub_1.fastq"
        sub_2 = sample_dir / "sub_2.fastq"
        sub_unpaired = sample_dir / "sub_unpaired.fastq"

        subsampling_tasks = [
            (clean_1, sub_1, target_pairs),
            (clean_2, sub_2, target_pairs)
        ]

        if target_unpaired > 0:
            subsampling_tasks.append(
                (clean_unpaired, sub_unpaired, target_unpaired)
            )

        sub_inputs = []

        for input_file, output_file, count in subsampling_tasks:
            if count == 0:
                continue

            run_command([
                "seqtk", "sample", "-2", "-s42",
                str(input_file), str(count)
            ], output_file=output_file)

            sub_inputs.append(output_file)

        # - - - - - - - - - - - - - - - - - - -
        # Perform taxonomic profiling using MetaPhlAn
        mapping_file = sample_dir / "mapping_13m.bz2"
        profile = sample_dir / "profile_13m.txt"

        run_command([
            "metaphlan",
            ",".join(str(file) for file in sub_inputs),
            "--input_type", "fastq",
            "--db_dir", str(db_dir),
            "--index", db_index,
            "--nproc", "8",
            "--mapout", str(mapping_file),
            "-o", str(profile)
        ])

        # - - - - - - - - - - - - - - - - - - -

        if not DRY_RUN:
            if not profile.exists() or profile.stat().st_size == 0:
                raise OSError(f"Missing or empty profile: {profile}")

        # Remove intermediate files to reduce disk usage
        clean_inputs = [clean_1, clean_2]

        if has_unpaired:
            clean_inputs.append(clean_unpaired)

        files_to_remove = (
            compressed_files
            + [file.with_suffix("") for file in compressed_files]
            + clean_inputs
            + sub_inputs
            + [mapping_file]
        )

        for file in files_to_remove:
            print(f"Removing: {file}")

            if not DRY_RUN:
                file.unlink(missing_ok=True)

        if not DRY_RUN:
            completion_marker.write_text("Completed\n")
            print(f"SUCCESS: {sample_id} ({run_id})", flush=True)

    # Handle processing failures and continue to the next sample
    except (subprocess.CalledProcessError, OSError) as e:
        print(f"FAILED: {sample_id} ({run_id}): {e}", flush=True)

        if not DRY_RUN:
            intermediate_files = [
                *sample_dir.glob("*.fastq"),
                *sample_dir.glob("*.fastq.bz2"),
                *sample_dir.glob("mapping_*.bz2"),
                *sample_dir.glob("profile_*.txt")
            ]

            for file in intermediate_files:
                file.unlink(missing_ok=True)

        continue