import pandas as pd
import requests
from io import StringIO

# Retrieve sequencing run metadata and generate FASTQ download URLs for the Yachida samples
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

url = "https://www.ebi.ac.uk/ena/portal/api/filereport"

params = {
    "accession": "PRJDB4176",
    "result": "read_run",
    "fields": "sample_accession,submission_accession,experiment_accession,run_accession,library_layout,fastq_ftp",
    "format": "tsv"
}

response = requests.get(url, params=params, timeout=60)
response.raise_for_status()

df_runs = pd.read_csv(StringIO(response.text), sep="\t")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

base_url = "https://ddbj.nig.ac.jp/public/ddbj_database/dra/fastq"

df_runs["ddbj_directory"] = (
    base_url + "/"
    + df_runs["submission_accession"].str[:6] + "/"
    + df_runs["submission_accession"] + "/"
    + df_runs["experiment_accession"] + "/"
)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

for suffix in ["", "_1", "_2"]:
    df_runs[f"fastq{suffix}_url"] = (
        df_runs["ddbj_directory"]
        + df_runs["run_accession"]
        + suffix
        + ".fastq.bz2"
    )

df_runs.to_csv("files/metadata/yachida/run_metadata.csv", index=False)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

df_verified = pd.read_csv(
    "files/metadata/yachida/verified_sample_metadata.csv"
)

df_selected = df_verified.merge(
    df_runs,
    left_on="biosample_accession",
    right_on="sample_accession",
    how="left",
    validate="one_to_many"
)

if df_selected["run_accession"].isna().any():
    raise ValueError("Missing sequencing run metadata")

if df_selected["sample_accession"].duplicated().any():
    raise ValueError("Multiple sequencing runs detected")

df_selected.to_csv(
    "files/metadata/yachida/selected_run_metadata.csv",
    index=False
)

print(f"Successfully retrieved metadata for {len(df_selected)} samples.")