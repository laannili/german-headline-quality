import numpy as np
import pandas as pd

# INPUT
CORPUS_FILE = '../Data/taz2024full_preprocessed.parquet'
FEATURES_FILE = '../Data/output/measures_taz_full.parquet'
EMBEDDINGS_FILE = '../Data/output/embeddings_taz_full.parquet'
CONCRETENESS_FILE = '../Data/output/concreteness.csv'

# OUTPUT
OUTPUT_PATH_CSV = '../Data/output/headline_model.csv'
OUTPUT_PATH_PARQUET = '../Data/output/headline_model.parquet'
OUTPUT_ZSCORES_CSV = '../Data/output/num_feats_as_zscores.csv'

def load_data(corpus_file: str, features_file: str, embeddings_file: str, concreteness_file: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    corpus = pd.read_parquet(corpus_file)
    corpus = corpus[['id', 'date']]
    features = pd.read_parquet(features_file)
    embeddings = pd.read_parquet(embeddings_file)
    concreteness_scores = pd.read_csv(CONCRETENESS_FILE)

    print(f'Shape corpus: {corpus.shape[0]} rows, {corpus.shape[1]} columns')
    print(f'Shape features: {features.shape[0]} rows, {features.shape[1]} columns')
    print(f'Shape embeddings: {embeddings.shape[0]} rows, {embeddings.shape[1]} columns')
    print(f'Shape concreteness: {concreteness_scores.shape[0]} rows, {concreteness_scores.shape[1]} columns')
    return corpus, features, embeddings, concreteness_scores

def pronoun_column_as_list(col):
    new_pron_col = []
    for prons in col:
        new_pron_col.append(prons.tolist())
    return pd.Series(new_pron_col)

def hltype_colum_as_list(col_hltype):
    col_hltype = col_hltype.fillna(0)
    formatted_hltyp = []
    for row in col_hltype:
        if isinstance(row, int):
            formatted_hltyp.append([row])
        elif isinstance(row, np.ndarray):
            formatted_hltyp.append(row.tolist())
    return pd.Series(formatted_hltyp)

def list_features_as_boolean(col_lists, unique_feat_vals):
    # source: https://medium.com/data-science/dealing-with-list-values-in-pandas-dataframes-a177e534f173
    bool_dict = {}

    for i, item in enumerate(unique_feat_vals):
        bool_dict[item] = col_lists.apply(lambda x: item in x)

    return pd.DataFrame(bool_dict)

def rename_prons_df(prons_bool_df):
    renamed_prons_df = prons_bool_df.rename(
        columns={0: 'no_pron', 1: '1sing_pron', 2: '2sing_pron', 3: '3sing_pron',
                 4: '1plur_pron', 5: '2plur_pron', 6: '3plur_pron',7: 'other_pron'})
    return renamed_prons_df

def rename_hltype_df(hltyp_bool_df):
    renamed_types_df = hltyp_bool_df.rename(
        columns={0: 'statement_type', 1: 'quote_type', 2: 'question_type', 3: 'exclamation_type',
                 4: 'complex_type'})
    return renamed_types_df

def inspect_constituency_labels(col_const_labels):
    sentence_categories1 = col_const_labels.value_counts()[:10]
    sentence_categories = []
    for label in sentence_categories1.index:
        sentence_categories.append(label)
    sentence_categories2 = col_const_labels.value_counts()[10:]
    sentence_cat_other = []
    for label in sentence_categories2.index:
        sentence_cat_other.append(label)
    return sentence_categories, sentence_cat_other

def rework_sentence_types(col_const_labels):

    integer_mapping = {'VROOT': 1, 'NP': 2, 'S': 3, 'NOUN': 4, 'PP': 5, 'VP': 6, 'CNP': 7, 'VERB': 8, 'PN': 9, 'ADJ': 10}
    sentence_types_ints = []
    for label in col_const_labels:
        if label in integer_mapping:
            sentence_types_ints.append([integer_mapping[label]])
        else:
            sentence_types_ints.append([11])
    return pd.Series(sentence_types_ints, name='sentence_types')

def rename_senttype_df(senttyp_bool_df):
    renamed_types_df = senttyp_bool_df.rename(
        columns={1: 'VROOT', 2: 'NP', 3: 'S', 4: 'NOUN', 5: 'PP', 6: 'VP',
                 7: 'CNP', 8: 'VERB', 9: 'PN', 10: 'ADJ', 11: 'other'})
    return renamed_types_df

def rework_sentiment_values(feature):
   senti_dict = {2: -1, 1: 0, 3: 1}
   feature['hl_sents'] = feature['hl_sents'].map(senti_dict)
   feature['body_sents'] = feature['body_sents'].map(senti_dict)
   return feature

def merge_dataframes(corpus, features, embeddings, concreteness_scores, prons, types, senttypes):
    df_allfeats = features.merge(corpus, how='inner', on='id')
    df_allfeats = df_allfeats.merge(embeddings, how='inner', on='id')
    df_allfeats.drop(['hl_type', 'highest_constituent', 'pronouns', 'concreteness_score'], axis=1, inplace=True)
    df_allfeats = pd.concat([df_allfeats, senttypes], axis=1)
    df_allfeats = pd.concat([df_allfeats, prons], axis=1)
    df_allfeats = pd.concat([df_allfeats, types], axis=1)
    df_allfeats['id'] = df_allfeats['id'].astype(int)
    df_allfeats = df_allfeats.merge(concreteness_scores, how='inner', on='id')
    # order columns
    df_reordered = df_allfeats.loc[:, ['id', 'date', 'hl_word_count', 'hl_char_count', 'hl_avg_word_len',
                                       'verbs_vv', 'nouns', 'adjectives', 'adverbs', 'named_entities',
                                       'no_pron', '1sing_pron', '2sing_pron', '3sing_pron',
                                       '1plur_pron', '2plur_pron', '3plur_pron', 'other_pron',
                                       'def_art', 'indef_art',
                                       'stopword_ratio', 'content_word_ratio', 'concreteness_score',
                                       'statement_type', 'complex_type', 'quote_type', 'question_type', 'exclamation_type',
                                       'VROOT', 'NP', 'S', 'NOUN', 'PP', 'VP', 'CNP', 'VERB', 'PN', 'ADJ', 'other',
                                       'const_height', 'dep_height',
                                       'hl_sents', 'body_sents',
                                       'flesch', 'wiener',
                                       'sentiment_match', 'ne_overlap', 'sim_score',
                                       'number', 'signal_word', 'uppercase', 'superlative', 'comparative', 'clickbait_punct']]
    print(f'Shape merged df: {df_reordered.shape[0]} rows, {df_reordered.shape[1]} columns')
    print(f'Column data types of merged df: \n{df_reordered.dtypes}')

    return df_reordered

def normalize_num_data(merge_df:pd.DataFrame) -> pd.DataFrame:
    num_cols = merge_df.select_dtypes(exclude=[bool ,object])
    num_cols.drop(['hl_sents', 'body_sents'], axis=1, inplace=True)
    for col in num_cols.columns:
        if not col == 'id':
            num_cols[col] = round((num_cols[col] - num_cols[col].mean())/num_cols[col].std(ddof=0), 6)
    return num_cols

if __name__ == '__main__':
    # read in parquet files:
    corpus, features, embeddings, concreteness_scores = load_data(CORPUS_FILE, FEATURES_FILE, EMBEDDINGS_FILE, CONCRETENESS_FILE)

    # handle pronouns:
    unique_pron_values = features['pronouns'].explode().value_counts().index.tolist()
    pron_lists = pronoun_column_as_list(features['pronouns'])
    prons_bool_df = list_features_as_boolean(pron_lists, unique_pron_values)
    renamed_prons_df = rename_prons_df(prons_bool_df)

    # handle hl_types:
    hltyp_lists = hltype_colum_as_list(features['hl_type'])
    unique_hltyp_values = hltyp_lists.explode().value_counts().index.tolist()
    hltyp_bool_df = list_features_as_boolean(hltyp_lists, unique_hltyp_values)
    renamed_types_df = rename_hltype_df(hltyp_bool_df)

    # rework sentence types (aka constituency labels):
    sentence_types_as_int = rework_sentence_types(features['highest_constituent'])
    unique_sent_types = sentence_types_as_int.explode().value_counts().index.tolist()
    senttyp_bool_df = list_features_as_boolean(sentence_types_as_int, unique_sent_types)
    renamed_senttypes_df = rename_senttype_df(senttyp_bool_df)

    # rework sentiment values:
    rework_sentiment_values(features)

    combined_dfs = merge_dataframes(corpus, features, embeddings, concreteness_scores, renamed_prons_df, renamed_types_df, renamed_senttypes_df)

    normalized_num_data = normalize_num_data(combined_dfs)
    normalized_num_data.to_csv(OUTPUT_ZSCORES_CSV, index=False)

    combined_dfs.to_csv(OUTPUT_PATH_CSV, index=False)
    combined_dfs.to_parquet(OUTPUT_PATH_PARQUET, index=False)