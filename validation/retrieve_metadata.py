import pandas as pd
import requests
from io import StringIO

# Retrieve sequencing run metadata for the selected Zeller samples

url = "https://www.ebi.ac.uk/ena/portal/api/filereport"

params = {
    "accession": "PRJEB6070",
    "result": "read_run",
    "fields": (
        "sample_accession,experiment_accession,"
        "run_accession,library_layout,library_strategy,"
        "read_count,fastq_ftp,fastq_aspera,fastq_md5"
    ),
    "format": "tsv"
}

response = requests.get(url, params=params, timeout=60)
response.raise_for_status()

df_runs = pd.read_csv(StringIO(response.text), sep="\t")

df_runs.to_csv(
    "files/metadata/zeller/run_metadata.csv",
    index=False
)

df_verified = pd.read_csv(
    "files/metadata/zeller/verified_sample_metadata.csv"
)

# Match sequencing runs with verified sample metadata
df_selected = df_verified.merge(
    df_runs,
    left_on="biosample_accession",
    right_on="sample_accession",
    how="left",
    validate="one_to_many"
)

if df_selected["run_accession"].isna().any():
    raise ValueError("Missing sequencing run metadata")

if df_selected["run_accession"].duplicated().any():
    raise ValueError("Duplicate run accessions detected")

df_selected.to_csv(
    "files/metadata/zeller/selected_run_metadata.csv",
    index=False
)

print("Samples:", df_selected["biosample_accession"].nunique())
print("Sequencing runs:", len(df_selected))

print(df_selected["library_layout"].value_counts())
print(df_selected["library_strategy"].value_counts())