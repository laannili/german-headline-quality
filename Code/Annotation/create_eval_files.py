import os
import io
import json
import pandas as pd
from spacy.lang.kmr.lex_attrs import is_digit
from tqdm import tqdm

def preprocess(corpus):

    df = pd.DataFrame(index=range(1834026), columns=['id', 'date', 'hl', 'art'])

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
                        df.at[idx, 'hl'] = hl
                        df.at[idx, 'art'] = article_data.get('text').get('text')
                        idx += 1
    return df, num_arts

def make_annotation_files(df, sampled_ids):

    annotations = df[df['id'].isin(sampled_ids)].copy().sample(frac=1).reset_index(drop=True)

    batch_size = 20

    # split data in batches of len 20
    for i in range(0, len(annotations), batch_size):
        batch = annotations[i:i + batch_size]
        #print(batch)
        file_number = i // batch_size + 1
        filename = f"annotation_taz_{file_number}.txt"

        # write data to individual files
        with open(filename, "w", encoding="utf-8") as outfile:
            for index, row in batch.iterrows():
                outfile.write(row['id'])
                outfile.write(', ')
                outfile.write(row['date'])
                outfile.write('\n')
                outfile.write("ÜBERSCHRIFT: " + row['hl'])
                outfile.write("\n")
                outfile.write(
                    "* Wie gut findest du diese Überschrift insgesamt formuliert (1=sehr schlecht, 2=schlecht, 3=neutral, 4=gut, 5=sehr gut)?")
                outfile.write("\n")
                outfile.write(
                    "* Wie leicht ist die Überschrift deiner Meinung nach zu verstehen (1=sehr schlecht verständlich, 2=eher schwer verständlich, 3=mittel, 4=gut verständlich, 5=sehr gut verständlich)?")
                outfile.write("\n")
                outfile.write("* Welche Art von Gefühl löst die Überschrift überwiegend bei dir aus (positiv, negativ, neutral)?")
                outfile.write("\n")
                outfile.write("* Wie kreativ oder originell wirkt die Überschrift auf dich (1=kaum kreativ, 2=mittel, 3=sehr kreativ)?")
                outfile.write("\n")
                outfile.write("* Welche Funktion hat die Überschrift für dich vor allem (informierend, Interesse weckend, beides)?")
                outfile.write("\n")
                outfile.write("ARTIKEL: " + row['art'])
                outfile.write("\n")
                outfile.write("* Wie gut passt die Überschrift deiner Meinung nach zum Inhalt des zugehörigen Artikels (1=passt nicht, 2=passt teilweise, 3=passt gut)?")
                outfile.write("\n")
                outfile.write("\n")
                outfile.write("\n")

        print(f"{filename} mit {len(batch)} Datensätzen erstellt.")

    return None


if __name__ == "__main__":
    corpus = '../Data/taz/taz2024full_corpus'  # 1834026 articles in 464 files
    df = preprocess(corpus)
    sampled_ids = df['id'].sample(n=200, random_state=1)
    make_annotation_files(df, sampled_ids)