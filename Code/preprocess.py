import pandas as pd
from tqdm import tqdm
import os
import io
import json
import random

def preprocess(corpus):

    df = pd.DataFrame(index=range(1834026), columns=['id', 'date', 'hl', 'body'])

    no_hl_counter = 0
    idx = 0
    num_arts = 0
    status = tqdm(range(464))
    for root, dirs, files in os.walk(corpus):
        for file in files:
            if file.endswith('.json'):      # excluding DS_Store files
                filepath = root + os.sep + file
                #print(filepath)
                with io.open(filepath, 'r', encoding='utf-8') as json_file:
                    status.update(1)
                    data = json.load(json_file)
                    for article_id, article_data in data.items():
                        num_arts += 1
                        df.at[idx, 'id'] = article_id # str
                        df.at[idx, 'date'] = article_data.get('meta_data').get('published_on')
                        hl = article_data.get('text').get('title')
                        hl = hl.replace('\u200b','')  # \u200b = ZWSP (zero width space) indicating potential line-break points without adding visible space
                        hl = hl.replace('\xad', '')
                        hl = hl.replace('\u25A0', '')  # remove black box
                        hl = hl.replace('\u2009', '')  # remove thin space
                        hl = hl.replace('\u201E', '\u0022')  # replace right curly quote by ASCII quotation mark
                        hl = hl.replace('\u201C', '\u0022') # replace left curly quote by ASCII quotation mark
                        if len(hl) > 0:
                            df.at[idx, 'hl'] = hl
                            df.at[idx, 'body'] = article_data.get('text').get('text')
                            idx += 1
                        else:
                            #print("this is an empty hl: " + str(hl))
                            no_hl_counter += 1
    print(str(no_hl_counter) + " empty headlines were encountered in the corpus after preprocessing")
    df = df.dropna()
    return df, num_arts, no_hl_counter

def get_random_sample(data, sample_size):
    sampled_ids = data['id'].sample(n=sample_size, random_state=1)
    random_subcorpus = data[data['id'].isin(sampled_ids)].copy().sample(frac=1).reset_index(drop=True)
    return random_subcorpus

if __name__ == "__main__":

    ''''True' for working with a csv and 'False' for working with parquet'''
    FILE_CSV = True

    if FILE_CSV:
        csv = '../Data/taz2024full_preprocessed.csv'
        # check if there is already a csv file
        if os.path.isfile(csv):
            df = pd.read_csv(csv)
            print(len(df)) # 1833463
            sample_size = 10000
            random_subcorpus = get_random_sample(df, sample_size)
            print(len(random_subcorpus)) # 10000
            random_subcorpus.to_csv(f'../Data/taz_random_sample{sample_size}.csv', index=False)
        else:
            corpus = '../Data/taz/taz2024full_corpus' # 1834026 articles in 464 files
            df, num_arts, _ = preprocess(corpus)
            df.to_csv(csv, index=False)
            sample_size = 10000
            random_subcorpus = get_random_sample(df, sample_size)
            random_subcorpus.to_csv(f'../Data/taz_random_sample{sample_size}.csv', index=False)

    else:
        parquet = '../Data/taz2024full_preprocessed.parquet'
        # check if there is already a parquet file
        if os.path.isfile(parquet):
            df = pd.read_parquet(parquet)
            # print(len(df)) # 1833463
            sample_size = 10000
            random_subcorpus = get_random_sample(df, sample_size)
            # print(len(random_subcorpus)) # 10000
            random_subcorpus.to_parquet(f'../Data/taz_random_sample{sample_size}.parquet', index=False)
        else:
            corpus = '../Data/taz/taz2024full_corpus'  # 1834026 articles in 464 files
            df, num_arts, _ = preprocess(corpus)
            df.to_parquet(parquet, index=False)
            sample_size = 10000
            random_subcorpus = get_random_sample(df, sample_size)
            random_subcorpus.to_parquet(f'../Data/taz_random_sample{sample_size}.parquet', index=False)