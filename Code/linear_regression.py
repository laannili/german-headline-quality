import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, RepeatedKFold

### CONFIGURATION ###
# only ids with labels present for all constructs at the same time, i.e. 83
SUBSAMPLE_FILE = '../Data/Subjective_Ratings/Annotations_taz/aggregated_results.csv'
# all labeled sample ids (aggregated when 3 evaluations where present), i.e. 96 for quality
SAMPLE_FILE = '../Data/Subjective_Ratings/Annotations_taz/aggregated_per_construct.csv'
HL_MODEL_FILE = '../Data/output/headline_model.parquet'
OUT_FILE = '../Data/output/predicted_quality.csv'
CORPUS = '../Data/taz2024full_preprocessed.parquet'

N_FOLDS = 5
N_REPEATS = 10
RANDOM_STATE = 42

ALPHA_GRID = {"regressor__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 70.0, 80.0, 100.0, 110.0, 120.0, 125.0, 130.0, 1000.0, 10000.0]} # used to find the optimal regularization strength

TARGET_COL = 'Quality'
LABEL_COLS = ['Quality', 'Understandability', 'Sentiment', 'Creativity', 'HL Body Match',
              'func_info', 'func_engage', 'func_both']

ID_COL = 'id'
DATE_COL = 'date'
NUM_COLS = ['hl_word_count', 'hl_avg_word_len',
            'stopword_ratio', 'content_word_ratio', 'concreteness_score',
            'const_height',
            'flesch',
            'ne_overlap', 'sim_score']
BINARY_COLS = ['verbs_vv', 'nouns', 'adjectives', 'adverbs', 'named_entities',
               'no_pron', '1sing_pron', '2sing_pron', '3sing_pron', '1plur_pron', '2plur_pron', '3plur_pron',
               'def_art', 'indef_art',
               'statement_type', 'complex_type', 'quote_type', 'question_type', 'exclamation_type',
               'NP', 'S', 'NOUN', 'PP', 'VP', 'CNP', 'VERB', 'PN', 'ADJ',
               'hl_sents',
               'sentiment_match',
               'number', 'signal_word', 'uppercase', 'superlative', 'comparative', 'clickbait_punct']
REDUNDANT_COLS = ['body_sents', 'wiener', 'hl_char_count', 'dep_height', 'VROOT', 'other_pron', 'other']
ALL_FEAT_COLS = NUM_COLS + BINARY_COLS + REDUNDANT_COLS
TRAIN_COLS = NUM_COLS + BINARY_COLS

def load_data(label_file: str, hl_model_file: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    labeled = pd.read_csv(label_file)
    features = pd.read_parquet(hl_model_file)

    # transform bool feat cols to numeric
    for col in ALL_FEAT_COLS:
        if col in features.columns:
            features[col] = pd.to_numeric(features[col], errors='coerce')

    # handle nan values
    features['ne_overlap'] = features['ne_overlap'].fillna(0)
    features['concreteness_score'] = features['concreteness_score'].fillna(0)

    # create df for training the model
    train_df = labeled.merge(features, on=ID_COL, how="inner")

    n_matched = len(train_df)
    n_labeled = len(labeled)
    if n_matched < n_labeled:
        print(f"{n_labeled - n_matched} labeled IDs not found in features file.")

    labeled_ids = set(labeled[ID_COL].to_list())
    train_ids = set(train_df[ID_COL].to_list())
    ids_removed_from_train = labeled_ids - train_ids
    print(f"The following IDs were removed from the training set: {ids_removed_from_train}")
    print(f"The training set contains {len(train_ids)} IDs.")
    return train_df, features

def update_feats_with_zscores(features: pd.DataFrame):
    num_cols = features.select_dtypes(exclude=[bool, object])
    num_cols.drop(['hl_sents', 'body_sents'], axis=1, inplace=True)
    num_col_labels = NUM_COLS
    for col in num_cols.columns:
        if not col == 'id':
            num_cols[col] = (num_cols[col] - num_cols[col].mean()) / num_cols[col].std(ddof=0)

    for col in num_col_labels:
        features[col] = num_cols[col]
    return features

def correlation_heatmap(features:pd.DataFrame):
    # correlation heatmap for labels gets generated in script analyze_labeled_data.py
    corr_matrix = features.corr()

    f= plt.figure(figsize=(30, 20))
    sns.heatmap(corr_matrix, annot=True, cmap=sns.color_palette("colorblind"), fmt=".2f", linewidths=0.5)
    plt.show()
    f.savefig('../Data/output/heatmap_feats.png')

    return corr_matrix

def quality_composition():
    human_labels = pd.read_csv(SUBSAMPLE_FILE)

    # transform num cols to zscores
    num_cols = ['Quality', 'Understandability', 'Creativity', 'HL Body Match']
    for col in num_cols:
        human_labels[col] = (human_labels[col] - human_labels[col].mean()) / human_labels[col].std(ddof=0)

    model = LinearRegression()
    y = human_labels['Quality']
    X = human_labels[['Understandability', 'Sentiment', 'Creativity', 'HL Body Match', 'func_info', 'func_engage', 'func_both']] # excluding function atm

    model.fit(X, y)
    intercept = model.intercept_
    coefs = model.coef_
    r_squared = model.score(X, y)

    print(f"The r-squared is {r_squared:.2f}") # explained percentage of variance = strength of association

    for name, c in zip(X.columns, coefs):
        print(f"Koeffizient für {name}: {c:.4f}")

    terms = " + ".join([f"({c:.2f} * {name})" for name, c in zip(X.columns, coefs)])
    print(f"\nFormel: hl_quality = {intercept:.2f} + {terms}")

    return None

def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("bin", "passthrough", BINARY_COLS)
        ],
        remainder="drop"
    )
    return Pipeline([("preprocessor", preprocessor), ("regressor", Ridge())])


def cross_validation(train_df: pd.DataFrame, k: int = N_FOLDS) -> dict:
    #train_df = train_df.drop(train_df[train_df[TARGET_COL].isna()].index) # dropping rows from TARGET column with nan values
    available_cols = [col for col in TRAIN_COLS if col in train_df.columns]
    X = train_df[available_cols]
    y = train_df[TARGET_COL]

    pipeline = build_pipeline()

    cv = RepeatedKFold(n_splits=k, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=ALPHA_GRID,
        cv=cv,
        scoring="r2",
        refit=True,
        n_jobs=-1,
        return_train_score=True
    )
    grid_search.fit(X, y)

    best_idx = grid_search.best_index_
    best_alpha = grid_search.best_params_["regressor__alpha"]
    cv_r2 = grid_search.best_score_
    train_r2 = grid_search.cv_results_["mean_train_score"][best_idx]
    cv_r2_std = grid_search.cv_results_["std_test_score"][best_idx]

    # inspect performance
    cols = ['param_regressor__alpha', 'mean_test_score', 'std_test_score', 'rank_test_score', 'mean_train_score']
    alpha_analysis = pd.DataFrame()
    for key, value in grid_search.cv_results_.items():
        if key in cols:
            alpha_analysis[key] = value
    alpha_analysis['mean_test_score'] = round(alpha_analysis['mean_test_score'], 5)
    alpha_analysis['std_test_score'] = round(alpha_analysis['std_test_score'], 5)
    alpha_analysis['mean_train_score'] = round(alpha_analysis['mean_train_score'], 5)

    print("\n── Flat CV Results ───────────────────────────────────")
    print(f"  Folds × repeats: {k} × {N_REPEATS} = {k * N_REPEATS} fits per alpha")
    print(f"  Alpha grid:      {ALPHA_GRID['regressor__alpha']}")
    print(f"  Best alpha:      {best_alpha}")
    # optimistically inflated; upper bound only:
    print(f"  CV R² (biased):  {cv_r2:.3f} ± {cv_r2_std:.3f}  ")
    print(f"  Train R²:        {train_r2:.3f}  "
          f"(gap: {train_r2 - cv_r2:.3f})")

    gap = train_r2 - cv_r2
    if gap > 0.2:
        print(f"\n Large train/CV gap ({gap:.2f}) — model may be overfitting. ")

    return {
        "model": grid_search,
        "best_alpha": best_alpha,
        "cv_r2": cv_r2,
        "cv_r2_std": cv_r2_std,
        "train_r2": train_r2,
    }

def show_coefficients(cv_result: dict, train_df: pd.DataFrame) -> pd.DataFrame:
    best_estimator = cv_result["model"].best_estimator_

    # reconstruct column order as ColumnTransformer outputs them
    available = [c for c in ALL_FEAT_COLS if c in train_df.columns]
    reordered_cols = (
            [c for c in NUM_COLS if c in available] +
            [c for c in BINARY_COLS if c in available]
    )

    datatype = [train_df[c].dtype for c in reordered_cols]

    coefficients = best_estimator.named_steps["regressor"].coef_

    coef_df = (
        pd.DataFrame({
            "feature": reordered_cols,
            "datatype": datatype,
            "coefficient": coefficients,
        })
        .assign(abs_coefficient=lambda df: df["coefficient"].abs())
        .sort_values("abs_coefficient", ascending=False)
        .drop(columns="abs_coefficient")
        .reset_index(drop=True)
    )
    coef_df_latex = coef_df.set_index("feature")
    coef_df_latex.index = coef_df_latex.index.str.replace('_', r'\_')

    latex_table = coef_df_latex.style.format(precision=4).to_latex(
        hrules=True,
        caption='Feature coefficients for linear regression targeting headline quality',
        label='tab:feat_coeffs',
        position='htbp',
        position_float='centering',
        column_format='l' + 'r' * len(coef_df.columns)
    )

    with open('../Data/output/latex/feat_coeffs.tex', 'w') as f:
        f.write(latex_table)

    print("\n── Ridge Coefficients (sorted by absolute size) ──────")
    print(f"  Intercept: {best_estimator.named_steps['regressor'].intercept_:.4f}")
    print(coef_df.to_string(index=False))

    bin_coeffs = coef_df[coef_df['datatype']==bool]
    bin_coeffs = pd.concat([bin_coeffs, coef_df[coef_df['feature']=='hl_sents']])
    num_coeffs = coef_df.loc[(coef_df['datatype']==float) | (coef_df['datatype']==int)]
    num_coeffs = num_coeffs.drop(num_coeffs.loc[num_coeffs['feature']=='hl_sents'].index)

    return coef_df, num_coeffs, bin_coeffs

def visualise_coeffs(num_coeffs: pd.DataFrame, bin_coeffs: pd.DataFrame):
    num_features = num_coeffs['feature']
    num_coeffs = num_coeffs['coefficient']

    bin_features = bin_coeffs['feature']
    bin_coeffs = bin_coeffs['coefficient']

    sns.set_context("poster") #make bars wide on plot

    fig, ax = plt.subplots(2,1, height_ratios=[1,2], figsize=(20, 30))

    # Coefficients for numerical feats
    ax[0].scatter(x=num_coeffs,
               marker='o', s=80,
               y=num_features, color='steelblue')
    ax[0].axvline(x=0, linestyle='--', color='red', linewidth=1)
    ax[0].set(xlabel='Coefficients', ylabel='Numerical Features')
    ax[0].grid()

    # Coefficients for binary feats
    ax[1].scatter(x=bin_coeffs,
                  marker='o', s=80,
                  y=bin_features, color='steelblue')
    ax[1].axvline(x=0, linestyle='--', color='red', linewidth=1)
    ax[1].set(xlabel='Coefficients', ylabel='Binary Features')
    ax[1].grid()

    plt.tight_layout()
    fig.savefig('../Data/output/plots/coeffs.png')

    return plt.show()

def predict(train_df: pd.DataFrame, features: pd.DataFrame, cv_result: dict) -> pd.DataFrame:
    available_cols = [col for col in ALL_FEAT_COLS if col in train_df.columns]
    model = cv_result["model"]

    # split full corpus into labeled and unlabeled ids
    labeled_ids = set(train_df[ID_COL])
    labeled_df = features[features[ID_COL].isin(labeled_ids)].copy()
    unlabeled_df = features[~features[ID_COL].isin(labeled_ids)].copy()

    # predict on unlabeled items
    preds_unlabeled = model.predict(unlabeled_df[available_cols])
    unlabeled_df["predicted_quality"] = preds_unlabeled
    unlabeled_df["source"] = "predicted"

    # predict on labeled items and keep human scores
    preds_labeled = model.predict(labeled_df[available_cols])
    labeled_df["predicted_quality"] = preds_labeled
    labeled_df["source"] = "human_labeled"
    labeled_df = labeled_df.merge(train_df[[ID_COL, TARGET_COL]], on=ID_COL, how="left")

    # sanity check
    r, p = pearsonr(labeled_df[TARGET_COL], labeled_df["predicted_quality"])
    print(f"\n── Sanity Check (labeled items) ──────────────────────")
    print(f"  Pearson r between human labels and model predictions:")
    print(f"  r = {r:.3f}, p = {p:.5f}  "
          f"{'significant positive correlation' if r > 0 and p < 0.05 else 'weak or non-significant'}")

    # prepare output cols
    output_cols = [ID_COL, "predicted_quality", "source"]
    labeled_out = labeled_df[output_cols + [TARGET_COL]].copy()
    unlabeled_out = unlabeled_df[output_cols].copy()
    unlabeled_out[TARGET_COL] = np.nan # there is no TARGET_COL for unlabeled, therefore a NaN col is added for uniform schema

    result_df = pd.concat([labeled_out, unlabeled_out[output_cols + [TARGET_COL]]], ignore_index=True)
    result_df.sort_values(by=[ID_COL], inplace=True)

    return result_df

def summary_stats_on_predicted(result_df: pd.DataFrame) -> pd.DataFrame:
    pred_stats = round(result_df.describe(), 3)
    latex_table = pred_stats.style.format(precision=3).to_latex(
        hrules=True,
        caption='Summary statistics comparing predicted labels and human labels',
        label='tab:stats_labels',
        position='htbp',
        position_float='centering',
        column_format='l' + 'r' * len(pred_stats.columns)
    )

    with open('../Data/output/latex/stats_labels.tex', 'w') as f:
        f.write(latex_table)
    return None

def inspect_predictions(pred_df: pd.DataFrame, corpus) -> pd.DataFrame:
    corpus = pd.read_parquet(corpus)
    corpus['id'] = corpus['id'].astype(int)
    preds_enriched = pd.merge(pred_df, corpus, how='inner', on='id')

    # categorize predictions
    preds_enriched['pred_cat'] = pd.cut(x=preds_enriched['predicted_quality'], bins=[-1, -0.6, -0.2, 0.2, 0.6, 1, 1.7],
                                        labels=['very bad', 'rather bad', 'neutral','rather good', 'very good',
                                                'out of bounds'], include_lowest=True)
    counts_pred_cats = preds_enriched['pred_cat'].value_counts().to_frame()

    # categorize human labels
    preds_enriched['human_cat'] = pd.cut(x=preds_enriched['Quality'], bins=[-1, -0.6, -0.2, 0.2, 0.6, 1, 1.7],
                                        labels=['very bad', 'rather bad', 'neutral', 'rather good', 'very good', 'out of bounds'],
                                         include_lowest=True)
    counts_human_cats = preds_enriched['human_cat'].value_counts().to_frame()

    # merge both
    cats_merge = pd.concat([counts_pred_cats, counts_human_cats], axis=1)
    latex_table = cats_merge.style.format(precision=3).to_latex(
        hrules=True,
        caption='Counts for categories of human and predicted labels',
        label='tab:label_cats',
        position='htbp',
        position_float='centering',
        column_format='l' + 'r' * len(cats_merge.columns)
    )

    with open('../Data/output/latex/label_cats.tex', 'w') as f:
        f.write(latex_table)

    pred_groups = preds_enriched.groupby('pred_cat', observed=True)
    dfs_by_cat = [pred_groups.get_group(x)[['id', 'predicted_quality', 'pred_cat', 'hl']].sample(40, random_state=15).reset_index(drop=True) for x in pred_groups.groups]

    for df in dfs_by_cat:
        name = df.loc[0,'pred_cat'].replace(' ', '_')
        df.set_index('id', inplace=True)
        latex_table = df.style.format(precision=3).to_latex(
            hrules=True,
            caption=f'Examples for category "{name}"',
            label=f'tab:examples_{name}',
            position='htbp',
            position_float='centering',
            column_format='l' + 'r' * len(df.columns)
        )

        with open(f'../Data/output/examples_{name}.tex', 'w') as f:
            f.write(latex_table)

    return None

if __name__ == '__main__':
    train_df, features = load_data(SUBSAMPLE_FILE, HL_MODEL_FILE)

    features_updated = update_feats_with_zscores(features)

    correlation_heatmap(features_updated[ALL_FEAT_COLS])

    quality_composition()

    cv_result = cross_validation(train_df,k=N_FOLDS)

    coef_df, num_coeffs, bin_coeffs = show_coefficients(cv_result, train_df)
    visualise_coeffs(num_coeffs, bin_coeffs)

    predictions = predict(train_df, features, cv_result)
    predictions.to_csv(OUT_FILE, index=False)

    summary_stats_on_predicted(predictions)

    inspect_predictions(predictions, CORPUS)