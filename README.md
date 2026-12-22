# Automatic Assessment of Headline Quality

Code for the master's thesis *Automatic Assessment of Headline Quality – The Contribution of Linguistic Features to the Quality of German News Headlines Within the taz2024full Corpus* (Annika Ott, University of Tübingen, 2026).

> **Note:** This is research code written for a master's thesis. It has not been optimized for performance or maintainability yet. Constructive feedback is very welcome—feel free to open an issue or [get in touch](#contact).

The pipeline computes explainable linguistic features for about 1.77 million German news headlines from the taz2024full corpus, collects human quality judgments for a sample of headlines, and uses Ridge regression to estimate how each feature contributes to perceived headline quality.

---

## Abstract

In our increasingly accelerated and digitalized daily lives, where news is produced and consumed at an ever-faster pace, the role of news headlines has become more pronounced. For instance, when browsing a news app, headlines are often the only part read. Due to competition within the journalism industry, headlines are susceptible to clickbait, causing them to lose objectivity – a problem that is further exacerbated by political polarization. In order for readers to be able to rely on the information conveyed by a headline and select articles that are relevant to them, headlines must adhere to certain quality standards. On the other hand, knowing the linguistic criteria that correlate with good headlines is helpful for those creating them.

This work investigates the contribution of explainable linguistic features to the automatic assessment of headline quality. It implements a broad set of features and evaluates scores using the taz2024full dataset, which is a large collection of German news items. Linear regression analysis on a sample of human-labeled data identifies linguistic features that positively and negatively contribute to headline quality. These findings allow for the deduction of principles for good headline writing. The study shows that the established model is able to form distinct groups of quality levels. Concrete examples of these groups tend to correspond with their assigned quality level in terms of grammatical well-formedness.

---

## Contents

- [Pipeline overview](#pipeline-overview)
- [Requirements](#requirements)
- [Data](#data)
- [Folder structure](#folder-structure)
- [Quick start](#quick-start)
- [Step-by-step guide](#step-by-step-guide)
- [Runtime](#runtime)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

---

## Pipeline overview

![Code architecture](CodeArchitecture.png)

The pipeline has two tracks:

- **Feature track (Steps 1–5):** preprocess the corpus and compute feature scores for every headline.
- **Annotation track (Step 6):** collect and aggregate human judgments for a sample of headlines.

Step 7 brings both tracks together.

| Step | Script | Input | Output | Hardware |
|---|---|---|---|---|
| 1 | – (download) | – | taz2024full corpus (JSON) | – |
| 2 | `preprocess.py` | raw corpus (JSON) | `taz2024full_preprocessed.csv` / `.parquet` | CPU |
| 3A | `embeddings.py` | `taz2024full_preprocessed.parquet` | `embeddings_taz_full.parquet` | **GPU** |
| 3B | `feature_scores.py` | `taz2024full_preprocessed.parquet`, `MergedConcreteness.csv` | `measures_taz_full.parquet` | CPU (multi-core) |
| 3C | `concreteness.py` | `taz2024full_preprocessed.parquet`, `MergedConcreteness.csv` | `concreteness.csv` | CPU |
| 4 | `handle_output.py` | outputs of Steps 2 and 3A–3C | `headline_model.parquet` | CPU |
| 5 | `exploratory_stats.py` | `headline_model.parquet` | descriptive statistics, plots | CPU |
| 6A | `Annotation/create_eval_files.py` | raw corpus (JSON) | annotation files (`.txt`) | CPU |
| 6B | – (manual) | annotation files | labeled annotation files | – |
| 6C | `Annotation/analyze_labeled_data.py` | labeled annotation files, `taz2024full_preprocessed.csv` | `aggregated_results.csv`, `aggregated_per_construct.csv` | CPU |
| 7 | `linear_regression.py` | `aggregated_results.csv`, `headline_model.parquet` | `predicted_quality.csv` | CPU |

---

## Requirements

- Python 3.14
- Install the dependencies:

  ```bash
  pip install -r requirements.txt
  ```

- The spaCy model `de_core_news_lg` is pinned in `requirements.txt` and installed with the command above (download of about 550 MB).
- stanza model for German. `feature_scores.py` does not download it automatically, so download it once beforehand:

  ```bash
  python -c "import stanza; stanza.download('de', processors='tokenize,pos,constituency')"
  ```

- A CUDA-capable GPU for Step 3A. The thesis used a Tesla P100 (16 GB). Without a GPU, the script falls back to the CPU, which is much slower.

The scripts also load these pretrained models from Hugging Face on first use:
- `dbmdz/bert-base-german-cased` (embeddings, Step 3A)
- `oliverguhr/german-sentiment-bert` via the `germansentiment` package (sentiment, Step 3B)

The scripts do not create output folders. Create them once before the first run (from the repository root):

```bash
mkdir -p Data/taz Data/output/latex Data/output/plots Data/Subjective_Ratings/Annotations_taz/Data_Labeled
```

---

## Data

### taz2024full corpus

- Download: <https://zenodo.org/records/15480855> (JSON format)
- Paper: Urchs et al. (2025), *taz2024full: Analysing German Newspapers for Gender Bias and Discrimination across Decades*, <https://aclanthology.org/2025.findings-acl.555/>
- The corpus may be used for non-commercial academic research only. It is **not** included in this repository.

### MergedConcreteness

- Concreteness ratings for German words by Charbonnier & Wartena (2020), <https://ceur-ws.org/Vol-2624/paper8.pdf>
- Download: <https://textmining.wp.hs-hannover.de/datasets.html>
- Save it as `Data/MergedConcreteness.csv` (semicolon-separated, no header: lexeme; score).

---

## Folder structure

All paths in the scripts are relative to the `Code` folder (`../Data/...`). Run all scripts from within `Code`, including the two scripts in `Code/Annotation/` (e.g. `python Annotation/create_eval_files.py`).

```
Data/
├── taz/
│   └── taz2024full_corpus/                   # raw JSON files, Step 1
├── MergedConcreteness.csv
├── taz2024full_preprocessed.csv              # Step 2 (needed in Step 6C)
├── taz2024full_preprocessed.parquet          # Step 2 (needed in Steps 3, 4, 5, 7)
├── taz_random_sample10000.csv / .parquet     # Step 2
├── annotation_taz_{n}.txt                    # Step 6A
├── output/
│   ├── embeddings_taz_full.parquet           # Step 3A
│   ├── measures_taz_full.parquet             # Step 3B
│   ├── concreteness.csv                      # Step 3C
│   ├── headline_model.parquet / .csv         # Step 4
│   ├── num_feats_as_zscores.csv              # Step 4
│   ├── taz_subcorpus_based_on_annotations.csv  # Step 6C
│   ├── labeled_overview.csv                  # Step 6C
│   ├── predicted_quality.csv                 # Step 7
│   ├── heatmap_feats.png                     # Step 7
│   ├── latex/                                # LaTeX tables, Steps 5, 6C, 7
│   └── plots/                                # plots, Steps 5 and 7
└── Subjective_Ratings/
    └── Annotations_taz/
        ├── Data_Labeled/                     # labeled annotation files, Step 6B
        ├── aggregated_results.csv            # Step 6C
        └── aggregated_per_construct.csv      # Step 6C
```

---

## Quick start

1. Install the requirements and create the folders (see [Requirements](#requirements)).
2. Download the taz2024full corpus into `Data/taz/taz2024full_corpus/` and `MergedConcreteness.csv` into `Data/` (see [Data](#data)).
3. Run the scripts from within the `Code` folder in this order:

   ```bash
   # Feature track
   python preprocess.py           # once with FILE_CSV = True, once with FILE_CSV = False
   python embeddings.py           # GPU
   python feature_scores.py       # CPU, long runtime
   python concreteness.py
   python handle_output.py
   python exploratory_stats.py

   # Annotation track
   python Annotation/create_eval_files.py
   # → distribute the annotation files and store the labeled files in
   #   Data/Subjective_Ratings/Annotations_taz/Data_Labeled/
   python Annotation/analyze_labeled_data.py

   # Both tracks
   python linear_regression.py
   ```

Details on the input and output of each script follow below.

---

## Step-by-step guide

### Step 1 – Download the corpus

Download taz2024full from Zenodo (see [Data](#data)) and store the JSON files in `Data/taz/taz2024full_corpus/`.

### Step 2 – Preprocess the corpus

**Script:** `preprocess.py`\
**Input:** JSON files in `../Data/taz/taz2024full_corpus/`\
**Output:**
- `../Data/taz2024full_preprocessed.csv` or `.parquet`: the full preprocessed corpus (columns `id`, `date`, `hl`, `body`)
- `../Data/taz_random_sample10000.csv` or `.parquet`: a random subcorpus of 10,000 items (`random_state=1`)

The variable `FILE_CSV` sets the output format (`True`: CSV, `False`: parquet). **Both formats are needed:** parquet for Steps 3, 4, 5 and 7, CSV for Step 6C. Run the script once with each setting. If the preprocessed file already exists, the script only draws a new random subcorpus.

What the script does:
- Merges the JSON files into one pandas DataFrame with ID, date, headline and body text.
- Ensures UTF-8 encoding and cleans special Unicode characters in the headlines:
  - removes zero-width spaces (U+200B), soft hyphens (U+00AD), black squares (U+25A0) and thin spaces (U+2009)
  - replaces the quotation marks „ (U+201E) and “ (U+201C) with the ASCII quotation mark " (U+0022)
- Removes 563 items with empty headlines.
- Draws a random subcorpus. Set its size with the variable `sample_size` (default: 10,000).

### Step 3 – Compute features

The feature computation is split into three scripts so that the workload can be divided between GPU and CPU. The three scripts are independent of each other.

**Input for all three scripts:** `../Data/taz2024full_preprocessed.parquet` from Step 2

#### 3A – Headline-body similarity (GPU)

**Script:** `embeddings.py`\
**Output:** `../Data/output/embeddings_taz_full.parquet` (columns `id`, `sim_score`)

- Creates BERT embeddings (`dbmdz/bert-base-german-cased`) for headline and body text of each news item: mean pooling over all non-padding tokens, texts truncated to 512 tokens.
- Computes the cosine similarity between headline and body embedding.
- Processes the corpus in two halves to limit GPU memory use. Adjust `BATCH_SIZE` to the available GPU memory (default: 32).

#### 3B – Feature scores (CPU)

**Script:** `feature_scores.py`\
**Additional input:** `../Data/MergedConcreteness.csv`\
**Output:** `../Data/output/measures_taz_full.parquet`

- Runs on the CPU only and processes the corpus in chunks of 200 rows (`TARGET_CHUNK_ROWS`) in parallel on up to 40 processes.
- The input format is set by `GET_FROM_CSV` (`False` for the parquet input).

> **Note:** This script still computes a preliminary concreteness score. It is replaced in Step 4 by the score from `concreteness.py` (Step 3C), but the file `MergedConcreteness.csv` is still required to run the script.

Computes per headline:
- **Length:** word count, character count, average word length
- **Parts of speech:** presence of full verbs, nouns, adjectives, adverbs, definite and indefinite articles, numbers and named entities; personal pronouns by person and number
- **Word ratios:** content word ratio and stop word ratio
- **Named entities:** share of headline named entities that also occur in the body text
- **Headline type** (based on punctuation): quote, question, exclamation, complex (colon); statement if none of these applies
- **Syntax:** highest constituent label below ROOT and height of the constituency tree (stanza), longest dependency arc in token positions (spaCy)
- **Clickbait indicators:** signal words (list in the function `clickbait()`), superlatives, comparatives, repeated punctuation (e.g. `?!`), uppercase words with at least four letters
- **Sentiment** of headline and body text (`germansentiment`), and whether the two match
- **Readability:** Flesch Reading Ease and Wiener Sachtextformel (variant 1)

#### 3C – Concreteness (CPU)

**Script:** `concreteness.py`\
**Additional input:** `../Data/MergedConcreteness.csv`\
**Output:** `../Data/output/concreteness.csv` (columns `id`, `concreteness_score`)

- Computes the mean concreteness score per headline, following Aubin Le Quéré & Matias (2025), <https://www.nature.com/articles/s41598-024-81575-9>.
- Named entities get the highest score (7). Stop words, punctuation and numbers are ignored.
- This script is a revised version of the concreteness computation in `feature_scores.py`. Step 4 uses the scores from this script.

### Step 4 – Merge the feature outputs

**Script:** `handle_output.py`\
**Input:**
- `../Data/taz2024full_preprocessed.parquet` (Step 2)
- `../Data/output/embeddings_taz_full.parquet` (Step 3A)
- `../Data/output/measures_taz_full.parquet` (Step 3B)
- `../Data/output/concreteness.csv` (Step 3C)

**Output:**
- `../Data/output/headline_model.parquet` (also saved as `.csv`)
- `../Data/output/num_feats_as_zscores.csv`: numerical features as z-scores

What the script does:
- Merges the outputs of Step 3 with ID and date into one DataFrame per headline.
- Converts list-valued features (pronouns, headline types, constituent labels) into binary features. Ten constituent labels (`VROOT`, `NP`, `S`, `NOUN`, `PP`, `VP`, `CNP`, `VERB`, `PN`, `ADJ`) become separate features; all others are grouped as `other`.
- Recodes sentiment as −1 (negative), 0 (neutral), 1 (positive).
- Replaces the preliminary concreteness score from Step 3B with the score from Step 3C.

### Step 5 – Exploratory statistics

**Script:** `exploratory_stats.py`\
**Input:**
- `../Data/output/headline_model.parquet` (Step 4)
- `../Data/output/measures_taz_full.parquet` and `../Data/taz2024full_preprocessed.parquet` (for the data loss analysis)

**Output:**
- LaTeX tables in `../Data/output/latex/`: `desc_stats_num.tex`, `desc_stats_bin.tex`, `desc_stats_hl_sents.tex`, `hl_sents_percentages.tex`, `amount_hls.tex`
- Plots in `../Data/output/plots/`: `histograms_length.png`, `lineplots_num.pdf`, `lineplots_length.png`, `lineplots_sentiments.png`, `piecharts_pos.pdf`, `barplot_amount_hls.png`

What the script does:
- Computes descriptive statistics of the numerical, binary and sentiment features.
- Plots the development of the features over time (by year).
- Compares the number of headlines per year before and after the feature computation (items lost during the server run).

### Step 6 – Collect human judgments

#### 6A – Create annotation files

**Script:** `Annotation/create_eval_files.py`\
**Input:** JSON files in `../Data/taz/taz2024full_corpus/`\
**Output:** annotation files `../Data/annotation_taz_{n}.txt`

- Draws a random sample of 200 news items (`random_state=1`) and writes them into 10 annotation files with 20 items each. Change the number of items per file with `batch_size`.
- Each item shows ID and date, the headline, five questions on the headline, the article, and one question on the fit between headline and article (in German).

#### 6B – Collect labels

- Distribute the annotation files to the annotators together with the guidelines in [`AnnotationGuide.pdf`](Code/Annotation/AnnotationGuide.pdf) (in German).
- Annotators write their answers directly behind the question mark. If an item cannot be rated, the first question is answered with "X".
- Store the returned files in `../Data/Subjective_Ratings/Annotations_taz/Data_Labeled/`. Each file name must contain the set number and the annotator's initials in capital letters (two letters), because `analyze_labeled_data.py` reads both from the file name.
- In the thesis, sets 1–7 were distributed and sets 1, 2, 3, 4 and 6 were returned (5 × 20 = 100 headlines). 11 annotators took part, and each headline was rated three times.

#### 6C – Analyze the labeled data

**Script:** `Annotation/analyze_labeled_data.py`\
**Input:**
- labeled annotation files in `../Data/Subjective_Ratings/Annotations_taz/Data_Labeled/`
- `../Data/taz2024full_preprocessed.csv` (Step 2)

**Output:**
- `../Data/Subjective_Ratings/Annotations_taz/aggregated_results.csv`: aggregated labels for all items with labels for every construct (83 items in the thesis)
- `../Data/Subjective_Ratings/Annotations_taz/aggregated_per_construct.csv`: aggregated labels per construct, with missing labels as NaN (100 items in the thesis)
- `../Data/output/taz_subcorpus_based_on_annotations.csv`: the labeled items from the corpus
- `../Data/output/labeled_overview.csv`: headlines with their aggregated labels
- LaTeX tables in `../Data/output/latex/`: `aggregated_labels.tex`, `aggregated_summary.tex` (incl. Fleiss' kappa), `labeled_data_overview.tex`

The six questions correspond to six constructs. The construct *Function* is split into three binary subcategories. The answers are recoded as follows:

| Construct | Question scale | Coding in the analysis |
|---|---|---|
| Quality | 1 (very bad) – 5 (very good) | 1–2 → −1, 3 → 0, 4–5 → 1 |
| Understandability | 1 (very hard) – 5 (very easy to understand) | 1–2 → −1, 3 → 0, 4–5 → 1 |
| Sentiment | positive / negative / neutral | 1 / −1 / 0 |
| Creativity | 1 (hardly creative) – 3 (very creative) | −1 / 0 / 1 |
| Function | informative / engaging / both | three binary subcategories: `func_info`, `func_engage`, `func_both` |
| HL Body Match | 1 (does not match) – 3 (matches well) | −1 / 0 / 1 |

What the script does:
- Computes Fleiss' kappa for inter-annotator agreement per construct.
- Aggregates the labels per item: by mean for all constructs except *Function*, by majority vote for *Function* (discrete categories).
- Computes summary statistics of the aggregated labels.

### Step 7 – Linear regression

**Script:** `linear_regression.py`\
**Input:**
- `../Data/Subjective_Ratings/Annotations_taz/aggregated_results.csv` (Step 6C)
- `../Data/output/headline_model.parquet` (Step 4)
- `../Data/taz2024full_preprocessed.parquet` (Step 2, for example headlines)

**Output:**
- `../Data/output/predicted_quality.csv`: predicted quality for all headlines, plus the human label for the labeled ones
- `../Data/output/heatmap_feats.png`: correlation heatmap of the features
- `../Data/output/plots/coeffs.png`: feature coefficients
- LaTeX tables in `../Data/output/latex/`: `feat_coeffs.tex`, `stats_labels.tex`, `label_cats.tex`, `examples_{category}.tex` (40 example headlines per predicted quality category)

What the script does:
- Converts numerical features to z-scores and creates a correlation heatmap of the features.
- Computes the "quality composition": a linear regression of the quality label on the other human labels (formula and R² printed to the console).
- Fits a Ridge regression on the features with grid search over α and repeated 5-fold cross-validation (10 repetitions). The features `body_sents`, `wiener`, `hl_char_count`, `dep_height`, `VROOT`, `other_pron` and `other` are excluded as redundant.
- Computes and visualizes the feature coefficients.
- Predicts quality scores for all headlines and checks the correlation between predictions and human labels (Pearson's r).
- Groups the predictions into quality categories and exports example headlines per category.

---

## Runtime

Two scripts have long runtimes on the full corpus (about 1.77 million headlines):

| Script | Hardware | Runtime |
|---|---|---|
| `feature_scores.py` (Step 3B) | CPU, multi-core | approx. 106 hours |
| `embeddings.py` (Step 3A) | GPU (Tesla P100) | approx. 8 hours |

All other scripts finish considerably faster.

---

## Citation

If you use this code, please cite the thesis:

> Ott, A. (2026). *Automatic Assessment of Headline Quality – The Contribution of Linguistic Features to the Quality of German News Headlines Within the taz2024full Corpus* [Master's thesis]. Eberhard Karls Universität Tübingen.

```bibtex
@mastersthesis{ott2026headlinequality,
  author = {Ott, Annika},
  title  = {Automatic Assessment of Headline Quality -- The Contribution of Linguistic Features to the Quality of German News Headlines Within the taz2024full Corpus},
  school = {Eberhard Karls Universit{\"a}t T{\"u}bingen, Seminar f{\"u}r Sprachwissenschaft},
  type   = {Master's thesis},
  year   = {2026}
}
```

GitHub also shows this citation via *Cite this repository* (see `CITATION.cff`).

---

## License

The code is licensed under the terms in [LICENSE](LICENSE.txt).

The taz2024full corpus and the MergedConcreteness dataset are subject to their own terms and are not part of this repository.

---

## Contact

Annika Ott – [LinkedIn](https://www.linkedin.com/in/annika-ott-linguist)
