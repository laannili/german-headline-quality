import pandas as pd
import spacy
from tqdm import tqdm

CORPUS_FILE = '../Data/taz2024full_preprocessed.parquet'
HEADLINE_COL = 'hl'
ID_COL = 'id'
OUTPUT_PATH_CSV = '../Data/output/concreteness.csv'

def read_data(corpus_file: str) -> pd.DataFrame:
    corpus = pd.read_parquet(corpus_file)
    return corpus

def named_entity(hl_col: pd.DataFrame) -> pd.DataFrame:
    spacy_model = spacy.load("de_core_news_lg")
    ne_helper = pd.DataFrame()
    concreteness_score = []
    hls_without_nes = []
    num_nes = []
    status = tqdm(range(len(hl_col)))
    status.set_description('named entities: ')
    for doc in spacy_model.pipe(hl_col, batch_size=256, n_process=1):
        nes = [7 for tok in doc.ents]
        if nes:
            concreteness_score.append(sum(nes))
        else:
            concreteness_score.append(0)

        doc_nes = [tok.text for tok in doc.ents]
        num_nes.append(len(doc_nes))
        hl_as_string = str(doc)
        for ne in doc_nes:
            hl_as_string = hl_as_string.replace(ne, '')
        hls_without_nes.append(hl_as_string)
        status.update(1)
    ne_helper['ne_concreteness'] = concreteness_score
    ne_helper['hls_without_nes'] = hls_without_nes
    ne_helper['num_nes'] = num_nes

    return ne_helper

def redo_concreteness(ne_helper: pd.DataFrame, id_col: pd.DataFrame) -> pd.DataFrame:
    spacy_model = spacy.load("de_core_news_lg")
    df = pd.read_csv('../Data/MergedConcreteness.csv', delimiter=';', names=['lexeme', 'score'])
    lookup = dict(zip(df['lexeme'], df['score']))
    rest_hls = ne_helper['hls_without_nes']
    concreteness_score = []
    rest_len = []

    status = tqdm(range(len(rest_hls)))
    status.set_description('redo concreteness: ')
    for doc in spacy_model.pipe(rest_hls, batch_size=256, n_process=1):
        filtered_hl = list(filter(lambda tok: tok.text.strip(), doc)) # keep only non-empty tokens
        filtered_hl = [tok for tok in filtered_hl if not tok.is_stop and not tok.is_punct and not tok.is_digit]
        rest_len.append(len(filtered_hl))
        scores = [lookup[tok.lemma_] for tok in filtered_hl if tok.lemma_ in lookup]
        concreteness_score.append(sum(scores) if scores else 0)
        status.update(1)

    concreteness_score = pd.Series(concreteness_score)
    ne_concreteness = pd.Series(ne_helper['ne_concreteness'])
    concreteness_sum = concreteness_score.add(ne_concreteness)
    len_nes = pd.Series(ne_helper['num_nes'])
    len_rest = pd.Series(rest_len)
    len_sum = len_nes.add(len_rest)
    mean_concreteness = concreteness_sum / len_sum

    concreteness_df = pd.concat([id_col, mean_concreteness], axis=1)
    concreteness_df.columns = ['id', 'concreteness_score']

    return concreteness_df


if __name__ == "__main__":
    corpus = read_data(CORPUS_FILE)
    id_col = corpus[ID_COL]
    hl_col = corpus[HEADLINE_COL]
    ne_helper = named_entity(hl_col)
    concreteness_scores = redo_concreteness(ne_helper, id_col)
    concreteness_scores.to_csv(OUTPUT_PATH_CSV, index=False)
