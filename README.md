# Machine Learning Classification of Colorectal Cancer Using Gut Metagenomic Profiles


## Project Overview
This project investigates whether the relative abundances of microbial species in the human gut microbiome can be used to differentiate colorectal cancer (CRC) patients from healthy ones. A Random Forest classifier was built from scratch in Python, trained on the Yachida dataset, and evaluated on the Zeller dataset to assess how well the model could generalize across different study populations.

The entire workflow from processing raw shotgun metagenomic sequencing data to developing and evaluating the machine learning model is covered. A Streamlit application was also created to allow users to classify their own samples, view the model's performance, and see which microbial species were the most important for classification. The processed taxonomic profiles and trained model are included in this repository, so users can reproduce the machine learning analyses performed in this project or run the application without having to process the raw sequencing data again.

## Model Performance
| Evaluation | ROC-AUC | 95% CI |
| --- | --- | --- |
| Cross-Validation | 0.6974 | 0.6526-0.7422 |
| Independent Validation | 0.7481 | 0.6507-0.8370 |

The model performed similarly across both cohorts. Although the ROC-AUC was higher on the independent validation dataset, the overlapping confidence intervals suggest that the difference may be due to chance.

## Project Structure
```
final_project/
├── README.md
├── training/                               # Yachida Dataset Processing
│   ├── metadata_analysis.ipynb
│   ├── retrieve_metadata.py
│   ├── validate_urls.py
│   ├── partition_metadata.py
│   └── process_samples.py
├── validation/                             # Zeller Dataset Processing
│   ├── metadata_analysis.ipynb
│   ├── retrieve_metadata.py
│   ├── validate_urls.py
│   ├── partition_metadata.py
│   └── process_samples.py
├── taxonomic_profile_comparison.ipynb      # Read Subsampling Analysis
├── ml/
│   ├── prepare_dataset.py
│   ├── decision_tree.py
│   ├── random_forest.py
│   ├── train_model.py
│   ├── model_evaluation.ipynb
│   ├── model.pkl
│   ├── features.pkl
│   ├── feature_importance.csv
│   ├── app.py
│   ├── Dockerfile
│   ├── requirements.txt
|   ├── plots/
│   └── .dockerignore

└── files/
    ├── environments/                       # Conda Environment Configurations For Cloud VMs
    ├── metadata/
    │   ├── yachida/
    │   └── zeller/
    ├── profiles/                           # Processed MetaPhlAn Profiles
    │   ├── yachida/
    │   └── zeller/
    ├── subsampling_experiment_files/       # Profiles Used For Subsampling Analysis
    ├── yachida_results/                    # Yachida Batch Processing Logs
    └── zeller_results/                     # Zeller Batch Processing Logs
```


## How to Run the Application

### Method 1: Using Docker (Recommended)
Run Docker then navigate to the `ml/` directory and build the Docker image:

```
cd final_project/ml
docker build -t crc-classifier .
```

Run the container:
```
docker run --rm -p 8501:8501 crc-classifier
```

Open http://localhost:8501 in a web browser to try out the application.

### Method 2: Running Locally
The application can also be run locally using Python 3.12.16. With Python installed, navigate to the `ml/` directory and install the required dependencies:

```
cd final_project/ml
pip install -r requirements.txt
```

Then run the application:
```
streamlit run app.py
```

### Using the Application
The Streamlit application accepts MetaPhlAn taxonomic profiles (.txt files) as input. Users can upload an individual file, multiple files, or a directory containing sample profiles. If uploading multiple files, make sure that the file names are unique or an error will be shown.

To maintain consistency with the training data, profiles should be generated using MetaPhlAn 4.3 and the mpa_vJan26_CHOCOPhlAnSGB_202611 marker database. Subsampling to 13 million reads after quality control is recommended.

Users can also test the application using the taxonomic profiles provided in `files/profiles/`.

**The application is intended for research and educational purposes only and should not be used for medical diagnosis.**


## Datasets
In this project, two publicly available shotgun metagenomic sequencing datasets were used. The Yachida dataset was used for model training and cross-validation, while the Zeller dataset was used for independent validation.

| Dataset | BioProject | Cohort | CRC | Healthy | Total |
| --- | --- | --- | --- | --- | --- |
| Yachida et al. (2019) | [PRJDB4176](https://www.ncbi.nlm.nih.gov/bioproject/PRJDB4176) | Japan | 254 | 242 | 496 |
| Zeller et al. (2014) | [PRJEB6070](https://www.ncbi.nlm.nih.gov/bioproject/PRJEB6070) | France | 50 | 59 | 109 |

The table shows the number of CRC and healthy control samples remaining in each dataset after metadata filtering and sequencing data processing. Sample metadata was obtained from [Microbiome Repo](https://microbiome-repo.colorado.edu/). Additional metadata from [curatedMetagenomicDataCuration](https://github.com/waldronlab/curatedMetagenomicDataCuration) was used to verify the disease labels for the Yachida dataset.

Both the original and processed metadata are included in `files/metadata/`, and the MetaPhlAn taxonomic profiles are provided in `files/profiles/`. The raw sequencing files are not included due to their large size, but they can be retrieved using the processing scripts provided (`training/process_samples.py` and `validation/process_samples.py`).

## Environment Setup
Two separate Conda environments were used in this project: one on a local machine for data analysis and machine learning, and another on Google Cloud VMs for sequencing data processing. The cloud environment is not required if using the provided taxonomic profiles.

### Local Environment
With Conda installed, create and activate the crc-ml environment.

```
conda create -n crc-ml python=3.12.16 pip -y
conda activate crc-ml
```

From the `final_project/` directory, install the required Python packages:

```
python -m pip install -r ml/requirements.txt
```

Install the additional packages used for metadata analysis, statistical analysis, and visualization:

```
python -m pip install scipy==1.18.1 matplotlib==3.11.2 seaborn==0.13.2 requests==2.34.2 ipykernel==7.4.0
```

The Jupyter notebooks can be opened in Visual Studio Code using the Python and Jupyter extensions. Select crc-ml as the notebook kernel.

### Cloud Environment
Sequencing data processing was performed using four Google Cloud Compute Engine VMs with the following configurations.

| Configuration | Value |
| --- | --- |
| Machine Type | e2-highmem-8 |
| vCPUs | 8 |
| RAM | 64 GB |
| Operating System | Ubuntu 24.04 LTS |
| Architecture | x86-64 |
| Disk | 200 GB Balanced Persistent Disk |

The use of 4 VMs allows for samples to be processed simultaneously across multiple instances. The number of VMs can be increased or decreased by changing the NUM_VMS variable in `training/partition_metadata.py` and `validation/partition_metadata.py`. After generating the new batches, assign one batch to each VM.

### Step 1: Install Miniforge:

```
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh
source ~/.bashrc
```

### Step 2: Create the sequencing data processing environment. 
The exported Conda environment files from the first VM are provided in `files/environments/`. The recorded package versions and builds can be used to recreate the environment on Linux x86-64. From the `final_project/` directory run:

```
conda create -n crc-metagenomics --file files/environments/crc-metagenomics-linux-64.txt
conda activate crc-metagenomics
```

The main software packages used for sequencing data processing were:
| Software | Version |
| --- | --- |
| fastp | 1.4.0 |
| MetaPhlAn | 4.3 |
| Bowtie 2 | 2.5.5 |
| seqtk | 1.5 |
| lbzip2 | 2.5 |
| SRA Toolkit | 3.4.1 |

### Step 3: Install the MetaPhlAn marker database.

```
mkdir -p ~/databases/metaphlan

metaphlan --install \
  --db_dir ~/databases/metaphlan \
  --index mpa_vJan26_CHOCOPhlAnSGB_202611 \
  --nproc 8
```

The same marker database must be used when processing both datasets.


### Step 4: Install IBM Aspera to improve download speeds when processing the Yachida dataset.

```
conda create -n aspera -c hcc aspera-cli=3.9.6 -y
```

Reactivate the sequencing data processing environment:

```
conda activate crc-metagenomics
```

## Reproducing the Analysis
The processed metadata, taxonomic profiles, and trained model are provided in this repository. If you are only interested in reproducing the machine learning analysis, you can skip the metadata preparation and sequencing data processing steps.

### Step 1: Metadata Preparation
Activate the local Conda environment:

```
conda activate crc-ml
```

Open the following Jupyter notebooks to reproduce the sample selection and metadata filtering steps:
* ```training/metadata_analysis.ipynb```
* ```validation/metadata_analysis.ipynb```
Run each notebook through the verified metadata export section. 

From the `final_project/` directory, retrieve the sequencing run metadata, validate the FASTQ download URLs, and partition the samples into batches. 

For the Yachida dataset:

```
python training/retrieve_metadata.py
python training/validate_urls.py
python training/partition_metadata.py
```

For the Zeller dataset:

```
python validation/retrieve_metadata.py
python validation/validate_urls.py
python validation/partition_metadata.py
```

The generated metadata files will be saved in their respective directories within `files/metadata/`. The remaining notebook cells can then be used to examine the retrieved metadata and URL validation results.

### Step 2: Read Subsampling Analysis
The taxonomic profiles generated during the benchmarking and subsampling experiments are included in `files/subsampling_experiments_files`.

Open and run:

```
taxonomic_profile_comparison.ipynb
```

This notebook compares taxonomic profiles obtained at different sequencing depths using species richness, Jaccard similarity, Spearman correlation, Bray-Curtis dissimilarity, and the retention of previously reported CRC-associated species.

### Step 3: Sequencing Data Processing
Transfer the processing scripts and corresponding batch metadata files to the VMs, placing them in the same directories as on the local machine.

Activate the cloud Conda environment:

```
cd ~/final_project
conda activate crc-metagenomics
```

**Yachida Dataset**

In `training/process_samples.py` set DRY_RUN = False to enable actual processing.

On the first VM, run:

```
python -u training/process_samples.py files/metadata/yachida/batch_1.csv 2>&1 | tee -a yachida_batch_1.log
```

Repeat on the remaining VMs using their corresponding batch numbers.

**Zeller Dataset**

On the first VM, run:

```
python -u validation/process_samples.py files/metadata/zeller/batch_1.csv 2>&1 | tee -a zeller_batch_1.log
```

Repeat on the remaining VMs using their corresponding batch numbers.

Both pipelines perform sequencing data retrieval, quality control using fastp, subsampling to 13 million reads using seqtk, and taxonomic profiling using MetaPhlAn. Samples with fewer than 13 million reads after quality control are excluded.

### Running the Pipelines as Systemd Services
Since sequencing data processing can take multiple days, the pipeline can also be run as systemd services. This lets processing continue after disconnecting from SSH and automatically restarts the service if the process fails.

Run the following instead of launching the script directly.

For the Yachida Dataset:

```
BATCH=1

sudo systemd-run \
    --unit="yachida-batch-$BATCH" \
    --uid="$(id -un)" \
    --working-directory="$HOME/final_project" \
    --setenv=HOME="$HOME" \
    --property=Restart=on-failure \
    --property=RestartSec=30s \
    /bin/bash -c "exec \"$HOME/miniforge3/bin/conda\" run --no-capture-output -n crc-metagenomics python -u training/process_samples.py files/metadata/yachida/batch_$BATCH.csv >> yachida_batch_$BATCH.log 2>&1"
```

For the Zeller Dataset:

```
BATCH=1

sudo systemd-run \
    --unit="zeller-batch-$BATCH" \
    --uid="$(id -un)" \
    --working-directory="$HOME/final_project" \
    --setenv=HOME="$HOME" \
    --property=Restart=on-failure \
    --property=RestartSec=30s \
    /bin/bash -c "exec \"$HOME/miniforge3/bin/conda\" run --no-capture-output -n crc-metagenomics python -u validation/process_samples.py files/metadata/zeller/batch_$BATCH.csv >> zeller_batch_$BATCH.log 2>&1"
```

Change the BATCH variable to the corresponding batch number on each VM.

### Monitoring Processing Progress
The progress of each batch can be monitored through its log file. For example, for the first Yachida batch:

```
tail -f yachida_batch_1.log
```

To check the status of the systemd service:

```
sudo systemctl status yachida-batch-1 --no-pager
```

To check for successfully processed, failed, and skipped samples:

```
grep "^SUCCESS:" yachida_batch_1.log
grep "^FAILED:" yachida_batch_1.log
grep "^Skipping" yachida_batch_1.log
```

Replace the dataset name and batch number as needed. Both processing scripts skip previously completed samples and samples that were marked as having insufficient reads. Failed samples can be retried by running the pipeline again. 

It is important to note that systemd restarts the service if the entire process fails. Individual sample failures are handled by the processing scripts.

### Step 4: Transferring and Consolidating Results
Once processing is complete, compress the results and log file from each VM.

For the Yachida Dataset:

```
BATCH=1

tar -czf ~/yachida_batch_$BATCH.tar.gz \
    files/sequencing_13m/ \
    yachida_batch_$BATCH.log
```

For the Zeller Dataset:

```
BATCH=1

tar -czf ~/zeller_batch_$BATCH.tar.gz \
    files/sequencing_zeller_13m/ \
    zeller_batch_$BATCH.log
```

Download the archives to your local machine using the download option in the Google Cloud SSH window.

From the local `final_project/` directory, create directories for the results:

```
mkdir -p files/yachida_results
mkdir -p files/zeller_results
mkdir -p files/profiles/yachida
mkdir -p files/profiles/zeller
```

Extract each archive into its corresponding results directory. For example:

```
tar -xzf ~/Downloads/yachida_batch_1.tar.gz -C files/yachida_results/
tar -xzf ~/Downloads/zeller_batch_1.tar.gz -C files/zeller_results/
```

Repeat for all batches.

Copy the taxonomic profiles into their respective directories, keeping the original folder structure:

```
rsync -av \
    --include='*/' \
    --include='profile_13m.txt' \
    --exclude='*' \
    files/yachida_results/files/sequencing_13m/ \
    files/profiles/yachida/

rsync -av \
    --include='*/' \
    --include='profile_13m.txt' \
    --exclude='*' \
    files/zeller_results/files/sequencing_zeller_13m/ \
    files/profiles/zeller/
```

Verify the number of taxonomic profiles generated:

```
find files/profiles/yachida/ -name profile_13m.txt | wc -l
find files/profiles/zeller/ -name profile_13m.txt | wc -l
```

### Step 5: Model Training and Evaluation
Activate the local Conda environment and open `ml/model_evaluation.ipynb`. This notebook covers feature matrix construction, hyperparameter tuning, comparison with scikit-learn, cross-validation, independent-validation, ROC-AUC confidence interval estimation, and permutation feature importance. It also contains the code used to export the trained model and feature list.

The permutation importance analysis takes approximately 27 seconds on the independent validation dataset. The trained model and feature importance results are already provided in `ml/`.

## References

### Datasets and Previous Research
* [Yachida et al. (2019) — Metagenomic and metabolomic analyses of the gut microbiota in CRC](https://doi.org/10.1038/s41591-019-0458-7)
* [Zeller et al. (2014) — Potential of fecal microbiota for early-stage detection of CRC](https://doi.org/10.15252/msb.20145645)
* [Wirbel et al. (2019) — Meta-analysis of fecal metagenomes in CRC](https://doi.org/10.1038/s41591-019-0406-6)
* [Thomas et al. (2019) — Cross-cohort microbial diagnostic signatures](https://doi.org/10.1038/s41591-019-0405-7)


### Data Sources 
* [Microbiome Repo](https://microbiome-repo.colorado.edu/)
* [curatedMetagenomicDataCuration](https://github.com/waldronlab/curatedMetagenomicDataCuration)

### Software and Algorithms
* [fastp — Chen et al. (2018)](https://doi.org/10.1093/bioinformatics/bty560)
* [MetaPhlAn 4 — Blanco-Míguez et al. (2023)](https://doi.org/10.1038/s41587-023-01688-w)
* [Bowtie 2 — Langmead and Salzberg (2012)](https://doi.org/10.1038/nmeth.1923)
* [seqtk — Li (2025)](https://github.com/lh3/seqtk)
* [SRA Toolkit — NCBI (2026)](https://github.com/ncbi/sra-tools)
* [Decision Trees — Quinlan (1986)](https://doi.org/10.1007/bf00116251)
* [Random Forests — Breiman (2001)](https://doi.org/10.1023/A:1010933404324)
* [scikit-learn — Pedregosa et al. (2011)](https://jmlr.org/papers/v12/pedregosa11a.html)

A complete list of references can be found in the final project report.