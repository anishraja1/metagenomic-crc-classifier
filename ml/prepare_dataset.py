from pathlib import Path
import pandas as pd

# Prepare species abundance matrices for model training, evaluation, and prediction

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Convert the metadata or taxonomic profiles into a DataFrame
def convert_to_dataframe(path: str, is_metadata: bool, sample_id: str = None) -> pd.DataFrame:
    if is_metadata:
        df: pd.DataFrame = pd.read_csv(path, sep=",")
        df = df[["biosample_accession", "health_condition"]]
        df = df.set_index("biosample_accession")
        return df
    # Read MetaPhlAn profiles and retain the species-level abundances
    df: pd.DataFrame = pd.read_csv(path, sep="\t", skiprows=4)
    df = df.rename(columns={"#clade_name": "clade_name"})
    df = df[["clade_name", "relative_abundance"]]
    df = df[df["clade_name"].str.split("|").str[-1].str.startswith("s__")]
    df["relative_abundance"] = df["relative_abundance"] / 100
    df = df.set_index("clade_name").T
    df.index = [sample_id]
    return df
    
# Locate the taxonomic profiles from a file or a directory
def read_inputs(profiles: str, metadata_path: str = None):
    path = Path(profiles)
    if path.is_file():
        profiles = [path]
    elif path.is_dir():
        if metadata_path is not None:
            profiles = sorted(path.rglob("profile_13m.txt"))
        else:
            profiles = sorted(path.rglob("*.txt"))
    else:
        raise FileNotFoundError(path)

    if not profiles:
        raise ValueError("No taxonomic profiles found.")
    
    return profiles, metadata_path


def prepare_dataset(profiles: str, metadata_path=None):
    profiles, metadata_path = read_inputs(profiles, metadata_path)
    # Build the species abundance matrix
    dataframes = []
    for profile in profiles:
        if metadata_path is not None:
            sample_id: str = profile.parent.parent.name
        else:
            sample_id: str = profile.stem
        dataframes.append(convert_to_dataframe(str(profile), False, sample_id))
    # Combine sample profiles and assign zero abundance to undetected species
    df_abundances = pd.concat(dataframes, axis=0).fillna(0)

    # Match profiles with disease labels when metadata is given
    if metadata_path is not None:
        df_labels = convert_to_dataframe(metadata_path, True)

        if not df_abundances.index.isin(df_labels.index).all():
            raise ValueError("Some profiles are missing disease labels.")
        
        df_abundances = pd.merge(
            df_abundances, df_labels, how="inner",
            left_index=True, right_index=True,
            validate="one_to_one"
        )

    # Separate features and disease labels
    if metadata_path is not None:
        X = df_abundances.drop(columns=["health_condition"])
        y = df_abundances["health_condition"]
        y = y.map({"healthy_control": 0.0, "colorectal_cancer": 1.0})
    else:
        X = df_abundances
        y = None
    
    return X, y