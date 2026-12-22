import os
import pandas as pd
import regex as re
import statsmodels.api as sm
from statsmodels.stats.inter_rater import aggregate_raters
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def prepare_annotations(directory):
    annotations_as_dict = {}
    idx = 0
    unlabeled_dict = {}
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".txt"):
                filepath = root + os.sep + file
                file_id = re.search('[0-9]', file)
                with open(filepath, "r", encoding="utf-8") as infile:
                    for item in infile.read().split('\n\n\n'):
                        lines = item.split('\n')
                        for line in lines:
                            if len(line) > 0:
                                annotator_finder = re.search('[A-Z]{2}[a-z]{0,1}', file)
                                annotator = annotator_finder.group()
                                file_id_finder = re.search('[0-9]', file)
                                file_id = file_id_finder.group()
                                if line[0].isdigit():
                                    meta = line.split(',')
                                    item_id = int(meta[0])
                                    if item_id not in annotations_as_dict.keys():
                                        annotations_as_dict[item_id] = {'quality': [], 'understandability': [], 'sentiment': [], 'creativity': [],
                                                                    'function': [], 'hl_body_match': []}
                                        unlabeled_dict[item_id] = {'quality': [], 'understandability': [], 'sentiment': [], 'creativity': [],
                                                                    'function': [], 'hl_body_match': []}
                                if line.startswith('ÜBERSCHRIFT:'):
                                    hl = line[13:]
                                if line.startswith('* Wie gut findest du diese Überschrift'):
                                    quality = line.split('?')[1].strip()
                                    if quality.isdigit() and len(quality) == 1:
                                        if quality == '1':
                                            quality = -1
                                        if quality == '2':
                                            quality = -1
                                        if quality == '3':
                                            quality = 0
                                        if quality == '4':
                                            quality = 1
                                        if quality == '5':
                                            quality = 1
                                    else:
                                        #print(f'quality: {item_id}, {quality}')
                                        unlabeled_dict[item_id]['quality'].append(quality)
                                        quality = np.nan
                                    annotations_as_dict[item_id]['quality'].append(quality)
                                if line.startswith('* Wie leicht'):
                                    understandability = line.split('?')[1].strip()
                                    if understandability.isdigit() and len(understandability) == 1:
                                        if understandability == '1':
                                            understandability = -1
                                        if understandability == '2':
                                            understandability = -1
                                        if understandability == '3':
                                            understandability = 0
                                        if understandability == '4':
                                            understandability = 1
                                        if understandability == '5':
                                            understandability = 1
                                    else:
                                        #print(f'understandability: {item_id}, {understandability}')
                                        unlabeled_dict[item_id]['understandability'].append(understandability)
                                        understandability = np.nan
                                    annotations_as_dict[item_id]['understandability'].append(understandability)
                                if line.startswith('* Welche Art von Gefühl'):
                                    sentiment = line.split('?')[1].strip().lower()
                                    if sentiment.startswith('neu'):
                                        sentiment = 0
                                    elif sentiment.startswith('neg'):
                                        sentiment = -1
                                    elif sentiment.startswith('pos'):
                                        sentiment = 1
                                    else:
                                        #print(f'sentiment: {item_id}, {sentiment}')
                                        unlabeled_dict[item_id]['sentiment'].append(sentiment)
                                        sentiment = np.nan
                                    annotations_as_dict[item_id]['sentiment'].append(sentiment)
                                if line.startswith('* Wie kreativ'):
                                    creativity = line.split('?')[1].strip()
                                    if creativity.isdigit() and len(creativity) == 1:
                                        if creativity == '1':
                                            creativity = -1
                                        if creativity == '2':
                                            creativity = 0
                                        if creativity == '3':
                                            creativity = 1
                                    else:
                                        #print(f'creativity: {item_id}, {creativity}')
                                        unlabeled_dict[item_id]['creativity'].append(creativity)
                                        creativity = np.nan
                                    annotations_as_dict[item_id]['creativity'].append(creativity)
                                if line.startswith('* Welche Funktion'):
                                    function = line.split('?')[1].strip().lower()
                                    if function.startswith('bei'):
                                        function = 1
                                    elif function.startswith('int'):
                                        function = 2
                                    elif function.startswith('inf'):
                                        function = 3
                                    else:
                                        #print(f'function: {item_id}, {function}')
                                        unlabeled_dict[item_id]['function'].append(function)
                                        function = np.nan
                                    annotations_as_dict[item_id]['function'].append(function)
                                if line.startswith('* Wie gut passt'):
                                    match = line.split('?')[1].strip()
                                    if match.isdigit() and len(match) == 1:
                                        if match == '1':
                                            match = -1
                                        if match == '2':
                                            match = 0
                                        if match == '3':
                                            match = 1
                                    else:
                                        #print(f'match: {item_id}, {match}')
                                        unlabeled_dict[item_id]['hl_body_match'].append(match)
                                        match = np.nan
                                    annotations_as_dict[item_id]['hl_body_match'].append(match)
                        idx += 1

    #----------------------------------------------------------
    # setting up individual dataframes per category
    #----------------------------------------------------------
    quality_df = pd.DataFrame()
    underst_df = pd.DataFrame()
    sent_df = pd.DataFrame()
    crea_df = pd.DataFrame()
    func_df = pd.DataFrame()
    match_df = pd.DataFrame()
    for key, value in annotations_as_dict.items():
        quality_df[key] = [value['quality']]
        underst_df[key] = [value['understandability']]
        sent_df[key] = [value['sentiment']]
        crea_df[key] = [value['creativity']]
        func_df[key] = [value['function']]
        match_df[key] = [value['hl_body_match']]

    # ----------------------------------------------------------
    # preprocessing overall quality
    # ----------------------------------------------------------
    quality_df = quality_df.transpose()
    quality_df = pd.DataFrame(quality_df[0].tolist())
    quality_df = quality_df.dropna()
    quality_arr = quality_df.to_numpy()

    # ----------------------------------------------------------
    # preprocessing understandability
    # ----------------------------------------------------------
    underst_df = underst_df.transpose()
    underst_df = pd.DataFrame(underst_df[0].tolist())
    underst_df = underst_df.dropna()
    underst_arr = underst_df.to_numpy()

    # ----------------------------------------------------------
    # preprocessing sentiment
    # ----------------------------------------------------------
    sent_df = sent_df.transpose()
    sent_df = pd.DataFrame(sent_df[0].tolist())
    sent_df = sent_df.dropna()
    sent_arr = sent_df.to_numpy()

    # ----------------------------------------------------------
    # preprocessing creativity
    # ----------------------------------------------------------
    crea_df = crea_df .transpose()
    crea_df = pd.DataFrame(crea_df[0].tolist())
    crea_df = crea_df.dropna()
    crea_arr = crea_df.to_numpy()

    # ----------------------------------------------------------
    # preprocessing function
    # ----------------------------------------------------------
    func_df = func_df.transpose()
    func_df = pd.DataFrame(func_df[0].tolist())
    func_df = func_df.dropna()
    func_arr = func_df.to_numpy()

    # ----------------------------------------------------------
    # preprocessing headline body match
    # ----------------------------------------------------------
    match_df = match_df.transpose()
    match_df = pd.DataFrame(match_df[0].tolist())
    match_df = match_df.dropna()
    match_arr = match_df.to_numpy()

    return annotations_as_dict, quality_arr, underst_arr, sent_arr, crea_arr, func_arr, match_arr, unlabeled_dict

def fleiss_kappa(data):
    arr, cats = aggregate_raters(data)
    fk = sm.stats.fleiss_kappa(arr, method='fleiss')
    return fk

def fleiss_kappa_table() -> pd.DataFrame:
    _, quality_arr, underst_arr, sent_arr, crea_arr, func_arr, match_arr, _ = prepare_annotations(dir_annotations)
    fk = pd.DataFrame(columns= ['number of labeled items', 'Fleiss kappa'])
    fk.loc['Quality', 'number of labeled items'] = len(quality_arr)
    fk.loc['Quality', 'Fleiss kappa'] = round(fleiss_kappa(quality_arr),2)
    fk.loc['Understandability', 'number of labeled items'] = len(underst_arr)
    fk.loc['Understandability', 'Fleiss kappa'] = round(fleiss_kappa(underst_arr),2)
    fk.loc['Sentiment', 'number of labeled items'] = len(sent_arr)
    fk.loc['Sentiment', 'Fleiss kappa'] = round(fleiss_kappa(sent_arr),2)
    fk.loc['Creativity', 'number of labeled items'] = len(crea_arr)
    fk.loc['Creativity', 'Fleiss kappa'] = round(fleiss_kappa(crea_arr),2)
    fk.loc['Function', 'number of labeled items'] = len(func_arr)
    fk.loc['Function', 'Fleiss kappa'] = round(fleiss_kappa(func_arr),2)
    fk.loc['HL Body Match', 'number of labeled items'] = len(match_arr)
    fk.loc['HL Body Match', 'Fleiss kappa'] = round(fleiss_kappa(match_arr),2)

    return fk

def aggregate_results(annotations_as_dict):
    aggregated_labels = pd.DataFrame(columns=['Quality', 'Understandability', 'Sentiment', 'Creativity', 'Function', 'HL Body Match']) #'Function',
    func_list = []
    for key, values in annotations_as_dict.items():
        aggregated_labels.at[key, 'Quality'] = round(np.mean(values['quality']), 2)
        aggregated_labels.at[key, 'Understandability'] = round(np.mean(values['understandability']), 2)
        aggregated_labels.at[key, 'Sentiment'] = round(np.mean(values['sentiment']), 2)
        aggregated_labels.at[key, 'Creativity'] = round(np.mean(values['creativity']), 2)
        if not np.nan in list(values['function']):
            aggregated_labels.at[key, 'Function'] = max(set(values['function']), key=list(values['function']).count)
        else:
            func_list.append(key)
        aggregated_labels.at[key, 'HL Body Match'] = round(np.mean(values['hl_body_match']), 2)
    #print(aggregated_labels.isna().sum())
    aggregated_labels['func_info'] = False
    aggregated_labels['func_engage'] = False
    aggregated_labels['func_both'] = False
    for row, col in aggregated_labels.iterrows():
        if aggregated_labels.at[row, 'Function'] == 1:
            aggregated_labels.at[row, 'func_both'] = True
        elif aggregated_labels.at[row, 'Function'] == 2:
            aggregated_labels.at[row, 'func_engage'] = True
        elif aggregated_labels.at[row, 'Function'] == 3:
            aggregated_labels.at[row, 'func_info'] = True
        else:
            pass
    aggregated_labels.reset_index(names=['id'], inplace=True)
    #aggregated_labels.drop('Function', axis=1, inplace=True)
    aggregated_nan = aggregated_labels
    aggregated_labels = aggregated_labels.dropna()
    aggregated_labels = aggregated_labels.drop('Function', axis=1)

    latex_table = aggregated_labels.style.format(precision=2).to_latex(
        hrules=True,
        caption='Aggregated labels from human evaluation',
        label='tab:aggregated_labels',
        position='htbp',
        position_float='centering',
        column_format='l' + 'r' * len(aggregated_labels.columns)
    )

    with open('../Data/output/aggregated_labels.tex', 'w') as f:
        f.write(latex_table)
    return aggregated_labels, aggregated_nan

def describe_aggregate_results(aggregated_nan, fk):
    constructs = aggregated_nan.drop('id', axis=1)
    constructs['Quality'] = constructs['Quality'].astype(float)
    constructs['Understandability'] = constructs['Understandability'].astype(float)
    constructs['Sentiment'] = constructs['Sentiment'].astype(float)
    constructs['Creativity'] = constructs['Creativity'].astype(float)
    constructs['HL Body Match'] = constructs['HL Body Match'].astype(float)
    desc_labels = constructs.describe().round(2).T
    desc_labels.drop(columns='count', inplace=True)

    bin_constructs = constructs.describe(include='bool')
    bin_counts = constructs[['func_info', 'func_engage', 'func_both']].sum()
    print(bin_counts)
    print(bin_constructs)

    concat = pd.concat([fk, desc_labels], axis=1)

    latex_table = concat.style.format(precision=2).to_latex(
        hrules=True,
        caption='Summary statistics of aggregated results',
        label='tab:aggregated_summary',
        position='htbp',
        position_float='centering',
        column_format='l' + 'r' * len(concat.columns)
    )

    with open('../Data/output/aggregated_summary.tex', 'w') as f:
        f.write(latex_table)
    return desc_labels

def heatmap_annotations(aggregated_results):
    aggregated_results = aggregated_results.drop(columns=['id'])
    corr_matrix = aggregated_results.corr()

    f= plt.figure(figsize=(20, 15))
    ax = sns.heatmap(corr_matrix, annot=True, cmap=sns.color_palette("colorblind"), fmt=".2f", linewidths=0.5, annot_kws={"size": 20})
    # Beschriftung
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=18, rotation=45)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=18, rotation=45)
    # Color bar
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=18)
    #plt.title("Correlation Heatmap")
    plt.show()
    f.savefig('./heatmap_humanlabels.png')
    return None

def get_taz_subcorpus_based_on_annotations(corpus, ids):
    return corpus[corpus['id'].isin(ids)].copy().reset_index(drop=True)

def labeled_hls_overview(sample_corpus, aggregated_nan):
    print(aggregated_nan.columns)
    datetimes = pd.to_datetime(sample_corpus['date'], format='ISO8601', utc=True)
    # datetimes = pd.to_datetime(datetimes, format='%d-%m-%Y', utc=True)
    date_df = pd.DataFrame(columns=['day', 'month', 'year'])
    date_df['day'] = datetimes.dt.day
    date_df['month'] = datetimes.dt.month
    date_df['year'] = datetimes.dt.year
    sample_corpus = pd.concat([date_df, sample_corpus], axis=1)

    sample_corpus_reduced = sample_corpus.drop(columns=['date', 'body'])
    sample_corpus_reduced = pd.merge(sample_corpus_reduced, aggregated_nan, on='id', how='outer')
    # reoder columns
    df_reordered = sample_corpus_reduced.loc[:, ['id', 'day', 'month', 'year', 'hl', 'Quality', 'Understandability',
    'Sentiment', 'Creativity', 'HL Body Match', 'func_info', 'func_engage',
    'func_both']]
    #df_reordered.set_index('id', inplace=True)

    latex_table = df_reordered.style.format(precision=2).to_latex(
        hrules=True,
        caption='Overview of labeled data',
        label='tab:labeled_data',
        position='htbp',
        position_float='centering',
        column_format='l' + 'r' * len(df_reordered.columns)
    )

    with open('../Data/output/labeled_data_overview.tex', 'w') as f:
        f.write(latex_table)

    return df_reordered

if __name__ == "__main__":
    dir_annotations = '../Data/Subjective_Ratings/Annotations_taz/Data_Labeled'

    annotations_as_dict, quality_arr, underst_arr, sent_arr, crea_arr, func_arr, match_arr, unlabeled_dict = prepare_annotations(dir_annotations)
    ids_all = list(annotations_as_dict.keys())

    fk = fleiss_kappa_table()

    aggregated_labels, aggregated_nan = aggregate_results(annotations_as_dict)
    #print(aggregated_nan.head(50))
    aggregated_labels.to_csv('../Data/Subjective_Ratings/Annotations_taz/aggregated_results.csv', index=False) # 83
    aggregated_nan.to_csv('../Data/Subjective_Ratings/Annotations_taz/aggregated_per_construct.csv', index=False) # 100, with 96 for quality as target

    aggregated_stats = describe_aggregate_results(aggregated_labels, fk) # DONE, inserted in latex: 9.6.2026

    # only run once - check if 'taz_subcorpus_based_on_annotations.csv' is available
    taz_filepath = '../Data/taz2024full_preprocessed.csv'
    corpus = pd.read_csv(taz_filepath)
    get_taz_subcorpus_based_on_annotations(corpus, ids_all).to_csv('../Data/output/taz_subcorpus_based_on_annotations.csv', index=False)

    sample_corpus = pd.read_csv('../Data/output/taz_subcorpus_based_on_annotations.csv')
    overview = labeled_hls_overview(sample_corpus, aggregated_nan)
    overview.to_csv('../Data/output/labeled_overview.csv', index=False)
