import pandas as pd
import requests

# Check FASTQ file availability for the selected Yachida samples

df = pd.read_csv("files/metadata/yachida/selected_run_metadata.csv")

def check_url(url):
    try:
        response = requests.head(
            url, allow_redirects=True, timeout=30
        )
        return response.status_code

    except requests.RequestException:
        return "ERROR"


url_columns = ["fastq_url", "fastq_1_url", "fastq_2_url"]

for i, (index, row) in enumerate(df.iterrows(), start=1):
    for column in url_columns:
        df.at[index, column + "_status"] = check_url(row[column])

    print(f"Validated {i}/{len(df)} samples", flush=True)

# Summarize the URL validation results

for column in url_columns:
    print(f"\n{column}:")
    print(df[column + "_status"].value_counts())


df.to_csv(
    "files/metadata/yachida/validated_run_metadata.csv",
    index=False
)