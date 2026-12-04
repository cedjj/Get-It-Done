# Get-It-Done

> Everything needed to run the notebooks is in this file. If you know nothing about the project, start at **Quick start**.

---

## Contents

1. [Quick start](#quick-start)
2. [Repository structure](#repository-structure)
3. [Setup](#setup)
4. [Data: where to get it and where to put it](#data-where-to-get-it-and-where-to-put-it)
5. [Notebooks](#notebooks)
6. [Setting file paths](#setting-file-paths)
7. [Example run](#example-run)
8. [Notes and limitations](#notes-and-limitations)
9. [AI Statement](#ai-statement)
10. [Team and contributions](#team-and-contributions)

---

## Routing benchmark

The [benchmarking project](benchmarking/README.md) adds original/current-category preprocessing, the six-model routing evaluation pipeline, and the completed [evaluation report](benchmarking/outputs/prompt_benchmark/final_evaluation/notebook/Final_Evaluation.html). Start with its [labeling methodology](benchmarking/LABELING.md) and [reproduction guide](benchmarking/PIPELINE.md). Dataset-screening implementations, raw historical exports, model weights, and the large raw-evidence checkpoint are excluded. The benchmark uses provisional proxy labels; its findings do not establish independently verified routing accuracy.

## Quick start

```bash
git clone https://github.com/cedjj/Get-It-Done.git
cd Get-It-Done
python -m venv .venv
.venv\\Scripts\\activate          # Windows
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python script/combine_data.py
jupyter notebook
```

The `combine_data.py` step joins the two compressed case-data parts in `data/` and creates
`data/gid_cases_filtered.csv.gz`. Run it from the repository root after cloning and before
opening notebooks that use the filtered case dataset. Keep both part files in `data/`.

Then:

1. Download or confirm any additional data files listed under [Data](#data-where-to-get-it-and-where-to-put-it).
2. Open a notebook from the [Notebooks](#notebooks) table.
3. Choose **Kernel > Restart & Run All**.

Requires Python [3.10 or newer] and an internet connection. Some notebooks download City data directly by URL.

---

## Repository structure

```
Get-It-Done/
├── README.md                 # this file
├── requirements.txt          # Python packages
├── benchmarking/             # files for our benchmarking; see README in folder or click link below
├── data/                     # data files, including the two compressed case-data parts
├── notebooks/                # EDA notebooks
│   ├── conetext.ipynb
│   ├── data-sanity-check.ipynb
│   ├── gid_intake_rework_analysis.ipynb
│   ├── img-link-eda.ipynb
│   ├── internal-referrals-eda.ipynb
│   ├── join_claims.ipynb
│   ├── public-data-eda.ipynb
│   ├── referrals-data-eda.ipynb
│   ├── resolved-cases.ipynb
│   └── statement-data.ipynb
├── script/
│   └── combine_data.py        # reconstructs gid_cases_filtered.csv.gz from the two parts
└── .gitignore
```

> [Link to Benchmarking README](benchmarking\README.md)

---

## Setup

1. Install Python [3.10+] and Git.
2. Clone the repository and create a virtual environment (see [Quick start](#quick-start)).
3. Install packages with `pip install -r requirements.txt`.
4. From the repository root, run `python script/combine_data.py` to reconstruct `data/gid_cases_filtered.csv.gz` from the two compressed case-data parts.

Main packages: pandas, numpy, scipy, scikit-learn, plotly (5.24 or newer, needed for density maps), matplotlib, pillow, requests, and Jupyter.

Memory and time: the photo-attachments file has about 2.6 million rows (about 197 MB as a CSV), so notebooks that merge it with the case data need several GB of RAM and may take a few minutes.

---

## Data: Where to Get It and Where to Put It

All paths are relative to the repository root. Store datasets in the `data/` directory unless otherwise specified.

### 1. Publicly Available City Data

These datasets are available through the [City of San Diego Open Data Portal](https://data.sandiego.gov/datasets/get-it-done-reports/).

| # | File | Description | Source | Stored in Repository? |
|---|---|---|---|---|
| 1 | `get_it_done_requests_closed_<YEAR>_datasd.csv` | Closed Get It Done cases, with one file per year (2016–2026). | City of San Diego Open Data Portal. Direct URL pattern: `https://seshat.datasd.org/get_it_done_reports/get_it_done_requests_closed_<YEAR>_datasd.csv` | No. Notebooks download these directly from the URL. |
| 2 | `get_it_done_requests_open_datasd.csv` | Currently open Get It Done cases. | City of San Diego Open Data Portal. | No. Notebooks download this directly from the URL. |

### 2. City-Provided Data

These datasets were provided directly to our team by the City. Some  contain non-public information and are not available to be redistributed.

| # | File | Description | Source | Stored in Repository? |
|---|---|---|---|---|
| 3 | `public-attachments-cases.csv.gz` | Approximately 2.6 million rows, with one row per photo attached to a case. | City-provided export. **Not publicly available.** | No |
| 4 | `referral_data_reduced.csv.gz` | Reduced referral dataset containing referral fields from a City-provided export. | City-provided export. | Yes: `data/referral_data_reduced.csv.gz` |
| 5 | `gid_cases_part1.csv.gz`, `gid_cases_part2.csv.gz` | The filtered case dataset split into two compressed parts to meet GitHub's per-file upload limit. Run `python script/combine_data.py` to reconstruct `gid_cases_filtered.csv.gz`. | Derived from the City-provided case export; check the source data's redistribution permissions before publishing. | Yes: both parts are stored in `data/`; the combined `data/gid_cases.csv.gz` is generated locally. |
| 6 | `referral_data.csv.gz` | Full referral dataset, containing the original referral export before reduction. | City-provided export. | Yes: `data/referral_data.csv.gz` |


### 3. Claims Data

These files support the claims, and liability analyses. Most contain non-public information are not available.

| # | File | Description | Source | Stored in Repository? |
|---|---|---|---|---|
| 7 | `associated_claims_15.0_m.csv` | Claims associated with Get It Done cases; 15 meter proximty threshold. | Analysis-derived dataset. **Not publicly available.** | No |
| 8 | `claims_claims.csv` | Claims records used in the claims analysis. | City-provided export. **Not publicly available.** | No |
| 9 | `eligible_claims.csv` | Claims meeting the eligibility criteria for the analysis. | Analysis-derived dataset. **Not publicly available.** | No |
| 10 | `gid_case_closure_survey.csv` | Survey data associated with Get It Done case closures. | City-provided export. | Yes: `data/gid_case_closure_survey.csv` |


### 4. Routing and Mismanaged Case Analysis

These datasets support the identification, labeling, and analysis of potentially mishandled or incorrectly routed cases.

| # | File | Description | Source | Stored in Repository? |
|---|---|---|---|---|
| 11 | `cases_type.csv.gz` | City-provided export reduced with only necessary columns. | Analysis-derived dataset. | Yes: `data/cases_type.csv.gz` |
| 12 | `exact_agreement_cases.csv` | Labeled test data where descrption doesn't match original type and eventutally was resolved in a different deparment. | Analysis-derived dataset. | Yes: `data/exact_agreement_cases.csv` |
| 13 | `category_matched_common_support.csv` | Labeled training data of reports matched by category | Analysis-derived dataset. | Yes: `data/category_matched_common_support.csv` |
| 14 | `labeled_routing_dataset.csv` | Labeled dataset with a mix of correctly routed and misrouted cases. | Analysis-derived dataset. | Yes: `data/labeled_routing_dataset.csv` |
| 15 | `labeled_routing_dataset_all.csv` | Expanded routing dataset,  containing all eligible labeled cases rather than a filtered subset. | Analysis-derived dataset. | Yes: `data/labeled_routing_dataset_all.csv` |
| 16 | `mishandled_cases_data.csv` | Case-level data for identified mishandled cases. | Analysis-derived dataset. | Yes: `data/mishandled_cases_data.csv` |
| 17 | `mishandled_cases_targets.csv` | Target labels associated with the mishandled cases dataset. | Analysis-derived dataset. | Yes: `data/mishandled_cases_targets.csv` |
| 18 | `resolved_cases_data-2.csv` | Case-level data for resolved cases, used as a comparison group. | Analysis-derived dataset. | Yes: `data/resolved_cases_data-2.csv` |
| 19 | `resolved_cases_targets-2.csv` | Target labels associated with the resolved cases dataset. | Analysis-derived dataset. | Yes: `data/resolved_cases_targets-2.csv` |

---

### 5. Notes on Data Management

- **Public datasets:** Downloaded directly from the City of San Diego Open Data Portal when needed.
- **City-provided datasets:** Mix of confidential datasets and datasets City staff granted permission to be put in this repositiory publically.
- **Analysis-derived datasets:** These are intermediate or processed files generated during project analysis. Their generation procedures should be documented in the corresponding notebooks.

**If a file is missing,** the notebook that needs it says so in its first cell. Some files are restricted. Without it, running some notebooks may not be possible. (see [Notebooks](#notebooks) column "Available Data Only?" for which can run without non-public data)

---

## Notebooks

All notebooks are located in `notebooks/`. Run each notebook from top to bottom. Each should begin with a setup cell that imports the required packages and configures file paths.

| # | Notebook | Purpose | Inputs (from the Data table) | Available Data Only? | Author |
|---|----------|---------|------------------------------|-------------------|--------|
| 1 | `data-sanity-check.ipynb` | Performs initial data validation and sanity checks to examine dataset structure, missing values, duplicates, and data consistency. | 1, 2, 3, 5, 6 | No | Kai Arizabal |
| 2 | `gid_intake_rework_analysis.ipynb` | Explores the `Case Reason` field and compares administrative closure times for cases with and without the `Send back to intake` label. | 5 | Yes | Christian Kumagai |
| 3 | `img-link-eda.ipynb` | Merges photo attachments with Get It Done cases and explores the resulting `img_link` column. | 1, 2, 3 | No | Cedric Jeng |
| 4 | `internal-referrals-eda.ipynb` | Explores internal referrals, referral frequency, and their relationship with case resolution times. | 1, 2, 5, 6 | Yes | Kai Arizabal |
| 5 | `join_claims.ipynb` | Joins publicly available Get It Done cases with City liability claims to identify potentially associated claims. | 1, 2, 8 | No | Kai Arizabal |
| 6 | `public-data-eda.ipynb` | Cleans and performs exploratory data analysis (EDA) on publicly available Get It Done case records. | 1, 2 | Yes | Kai Arizabal |
| 7 | `referrals-data-eda.ipynb` | Merges public and private Get It Done case records with referral data and explores the resulting referral dataset. | 1, 2, 5, 6 | Yes | Kai Arizabal |
| 8 | `resolved-cases.ipynb` | Analyzes resolved Get It Done cases alongside closure survey and referral information; also loads the category-matched comparison dataset. | 1, 6, 10, 13 | Yes | Kai Arizabal |
| 9 | `statement-data-analysis.ipynb` | Combines claim associations, case-type information, and labeled routing datasets to examine potentially misrouted cases and associated liability claims. | 1, 2, 7, 9, 11, 12, 14 | No | Kai Arizabal, Cedric Jeng |

*Input numbers refer to the numbered datasets in the Data section. The table lists files actually read by each notebook; files merely assigned to a path variable but not loaded are not counted. 

### Notebook Execution

- Run notebooks from top to bottom to ensure all variables and intermediate datasets are initialized.
- Each notebook should contain a setup cell for importing packages and configuring paths.
- Check the Data section for original dataset sources and storage locations.
- Some notebooks require City-provided datasets that are not publicly accessible. Confirm that the necessary files are available before running them.
- Analysis-derived datasets should be generated by running their corresponding notebooks in the appropriate order.

---

## Example Run

Example: reproduce the exploratory analysis of publicly available Get It Done cases.

1. Complete [Setup](#setup).
2. Open `public-data-eda.ipynb`.
3. Choose **Kernel > Restart & Run All**.

The notebook downloads closed and open Get It Done case records from the [City of San Diego Open Data Portal](https://data.sandiego.gov/datasets/get-it-done-reports/) and performs data cleaning and exploratory analysis.

**Expected output:**
- Summary statistics describing the available case records.
- Analysis of missing values, duplicates, and data consistency.
- Visualizations exploring Get It Done cases and their characteristics.

An internet connection is required to download the public datasets. No City-provided private data is needed.

---

## Notes and limitations

- **Misroutes are not directly observable.** Referral, reclassification, "send back to intake", and resident provided service type differing from dispatcher recorded service type show that a routing change happened, not that it was an error. "Send back to intake" applies only to cases that passed through Parks and Recreation. The `Case Reason` field is overwritten when a case closes.
- **Counts depend on cleaning choices,** such as dropping child records and keeping the earliest closure for duplicated case IDs. The notebooks state each choice where it is made.
- **Exploratory model results.** The six-model routing evaluation is in [benchmarking/](benchmarking/README.md). Its dataset uses proxy labels and does not establish independently verified routing accuracy.
- **Restricted data.** Some files are not available because they contain private or sensitive information.

---

## AI Statement

| Component | Usage |
|-------------|--------------|
| `public-data-eda.ipynb` | had AI figure out what to chart or not to best show an idea in presentation |
| `gid_intake_rework_analysis.ipynb` | had AI (ChatGPT) help write and debug the intake-return analysis (data cleaning, matched comparisons, plots); we chose what to analyze, questioned its assumptions, and checked it with case counts and assertions |
| `img-link-eda.ipynb` | had AI help with regex, coding and improving plots, and how to show images in the notebook |
| `referrals-data-eda.ipynb` | had AI help code the plots and load the data and interpret OLS models summary |
| `benchmarking/` | ChatGPT/Codex assisted with implementation, packaging, documentation and validation; includes 44 offline tests. The method, saved results and limitations are documented in the project. |
| Repository | Helped with git issues and figuring out what to do with large datasets |
| `README.md` | Helped order the sections and come up with the first 3 sections (Quick Start, Repository Structure, and Setup) |

---

## Team and contributions

| Team member | Contribution |
|-------------|--------------|
| Kai Arizabal | Public data EDA, data sanity checks, Referral Data EDA, Claims EDA, Survey EDA |
| Cedric Jeng | `img_link` EDA, Private data EDA, Claims EDA, Survey EDA |
| Christian Kumagai | `Case Reason` EDA, benchmarking and model |

---

