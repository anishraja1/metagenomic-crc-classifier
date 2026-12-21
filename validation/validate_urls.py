import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor

# Check FASTQ file availability for the Zeller sequencing runs

df = pd.read_csv("files/metadata/zeller/selected_run_metadata.csv")


def check_url(url):
    try:
        response = requests.head(
            url, allow_redirects=True, timeout=30
        )
        return response.status_code

    except requests.RequestException:
        return "ERROR"


def validate_run(row):
    if pd.isna(row["fastq_ftp"]):
        return False, "MISSING"

    paths = row["fastq_ftp"].split(";")
    urls = ["https://" + path for path in paths]

    statuses = [check_url(url) for url in urls]

    # Check that the number of files matches the library layout
    if row["library_layout"] == "PAIRED":
        valid_layout = len(urls) in [2, 3]
    elif row["library_layout"] == "SINGLE":
        valid_layout = len(urls) == 1
    else:
        valid_layout = False

    valid = valid_layout and all(s == 200 for s in statuses)

    return valid, ";".join(map(str, statuses))

# Validate multiple sequencing runs simultaneously
with ThreadPoolExecutor(max_workers=6) as executor:
    results = executor.map(
        validate_run, (row for _, row in df.iterrows())
    )

    for i, (valid, statuses) in enumerate(results):
        df.at[i, "valid"] = valid
        df.at[i, "fastq_status"] = statuses

        print(f"Validated {i + 1}/{len(df)} runs", flush=True)


print(df["valid"].value_counts())

df.to_csv(
    "files/metadata/zeller/validated_run_metadata.csv",
    index=False
)