import sys
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from tqdm import tqdm
import regex as re
import numpy as np
from textstat.textstat import textstat
textstat.set_lang("de")
import multiprocessing as mp
import time
import os
import stanza
os.environ["CUDA_VISIBLE_DEVICES"] = ""

GET_FROM_CSV = True
INPUT_PATH = '../Data/taz2024full_preprocessed.parquet'
OUTPUT_PATH = '../Data/output/measures_taz_full.parquet'
TARGET_CHUNK_ROWS = 200
RUN_ALL_CORES = True

##### runtime optimization #####

_NLP_SPACY = None
_NLP_STANZA = None
_SA_MODEL = None
_CONCRETENESS_LOOKUP = None

def _get_models():
    """Load models once per worker process and cache on module globals."""
    global _NLP_SPACY, _NLP_STANZA, _SA_MODEL, _CONCRETENESS_LOOKUP

    if _NLP_SPACY is None:
        import spacy
        _NLP_SPACY = spacy.load(
            "de_core_news_lg",
            #disable=["parser"]  # TODO: do I use this? where? dependencies?
        )

    if _NLP_STANZA is None:
        _NLP_STANZA = stanza.Pipeline(
            lang='de',
            processors='tokenize,pos,constituency', # no mwt to not introduce unnecessary structure BUT: it downloads it anyways?!?!
            use_gpu=False,
            tokenize_no_ssplit=True,  # feeding one hl at a time, thus: 1 headline = 1 sentence
            download_method=None
        )

    if _SA_MODEL is None:
        from germansentiment import SentimentModel
        _SA_MODEL = SentimentModel()

    if _CONCRETENESS_LOOKUP is None:
        df = pd.read_csv('../Data/MergedConcreteness.csv', delimiter=';', names=['lexeme', 'score'])
        _CONCRETENESS_LOOKUP = dict(zip(df['lexeme'], df['score']))

    return _NLP_SPACY, _NLP_STANZA, _SA_MODEL, _CONCRETENESS_LOOKUP

##### start: measures #####

def lengths_and_stopwords(headlines):

    nlp_spacy, _, _, _ = _get_models()

    word_count = []
    char_count = []  # including whitespace and punct
    avg_word_len = []
    stp_ratio = []

    for hl in headlines:
        num_chars = len(hl)
        char_count.append(num_chars)
        doc = nlp_spacy(hl)
        stp = [token.text for token in doc if token.is_stop]
        words = [token for token in doc]
        word_count.append(len(words))
        avg_word_len.append(num_chars/len(words))
        stp_ratio.append(len(stp)/len(words))

    return word_count, char_count, avg_word_len, stp_ratio

def hl_type(headlines):

    hl_tp = []
    for hl in headlines:
        hl_helper = []
        if re.search(r'".*"', hl):
            hl_helper.append(1) # for quote
        if '?' in hl:
            hl_helper.append(2) # for question
        if '!' in hl:
            hl_helper.append(3) # for exclamation
        if ":" in hl:
            hl_helper.append(4) # for complex: shoulder + headline!?
        if hl_helper:
            hl_tp.append(hl_helper)
        else:
            hl_tp.append(None)
    return hl_tp

def concreteness(headlines):
    nlp_spacy, _, _, lookup = _get_models()
    concreteness_score = []
    for doc in nlp_spacy.pipe(headlines, batch_size=256, n_process=1):
        scores = [lookup[tok.lemma_] for tok in doc if tok.lemma_ in lookup]
        concreteness_score.append(sum(scores) if scores else 0)
    return concreteness_score

def pos(headlines):

    nlp_spacy, _, _, _ = _get_models()

    verbs_vv = [] # only full verbs, thus, excluding modals and auxiliaries; tags for finite verbs: ['VAFIN', 'VMFIN', 'VVFIN']
    nouns = []
    pronouns = []
    def_art = []
    def_label = 'Definite=Def'
    indef_art = []
    indef_label = 'Definite=Ind'
    adjectives = []
    adverbs = []
    numbers = []
    content_words = []
    for hl in headlines:
        doc = nlp_spacy(hl)
        vrbs_vv = False
        nns = False
        adjs = False
        prns = []
        dfart = False
        idfart = False
        nums = False
        advs = False
        sum_cw = 0
        for token in doc:
            morphology = token.morph.to_dict()
            if token.pos_ == 'VERB' or token.pos_ == 'AUX':
                if token.tag_.startswith('VV'):
                    vrbs_vv = True
                    sum_cw += 1
            if token.pos_ == 'NOUN' or token.pos_ == 'PROPN':
                nns = True
                sum_cw += 1
            if token.pos_ == 'ADJ':
                adjs = True
                sum_cw += 1
            if token.pos_ == 'ADV':
                advs = True
                sum_cw += 1
            if token.pos_ == 'PRON':
                if morphology['PronType'] == 'Prs' and 'Reflex' not in morphology.keys():
                    if 'Number' in morphology.keys() and 'Person' in morphology.keys():
                        if morphology['Number'] == 'Sing' and morphology['Person'] == '1':
                            prns.append(1)
                        elif morphology['Number'] == 'Sing' and morphology['Person'] == '2':
                            prns.append(2)
                        elif morphology['Number'] == 'Sing' and morphology['Person'] == '3':
                            prns.append(3)
                        elif morphology['Number'] == 'Plur' and morphology['Person'] == '1':
                            prns.append(4)
                        elif morphology['Number'] == 'Plur' and morphology['Person'] == '2':
                            prns.append(5)
                        elif morphology['Number'] == 'Plur' and morphology['Person'] == '3':
                            prns.append(6)
                        else:
                            prns.append(7) # to be safe :)
                    else:
                        prns.append(7) # other pronoun information as defined above
            if token.pos_ == 'DET':
                if def_label in token.morph:
                    dfart = True
                if indef_label in token.morph:
                    idfart = True

            if token.like_num: # same as: any(char.isdigit() for char in token.text)
                nums = True

        verbs_vv.append(vrbs_vv)
        nouns.append(nns)
        adjectives.append(adjs)
        adverbs.append(advs)
        def_art.append(dfart)
        indef_art.append(idfart)
        numbers.append(nums)
        if len(prns) == 0:
            pronouns.append([0])
        else:
            pronouns.append(prns)

        content_words.append(sum_cw)

    return nouns, adjectives, pronouns, def_art, indef_art, numbers, verbs_vv, content_words, adverbs

def named_entity(headlines, bodies):

    nlp_spacy, _, _, _ = _get_models()

    named_entities_pos = []
    named_entities = []
    body_ne = []
    ne_overlap = []
    index = 0
    for hl in headlines:
        doc_hl = nlp_spacy(hl)
        doc_body = nlp_spacy(bodies.iloc[index])
        ne_helper = []
        body_helper = []
        body_pos = 0 # what does it do?
        for ne in doc_hl.ents:
            ne_helper.append((ne.lemma_, ne.label_))
            body_lem = []
            for w in doc_body:
                body_lem.append(w.lemma_)
            joined = ' '.join(body_lem)
            if ne.lemma_ in joined:
                body_helper.append(True)
                body_pos += 1
            else:
                body_helper.append(False)
        index += 1

        if not ne_helper:
            named_entities_pos.append(None)
            named_entities.append(False)
            ne_overlap.append(None)
        else:
            named_entities_pos.append(ne_helper)
            named_entities.append(True)
            ne_ratio = body_pos / len(ne_helper) # how many of the named entities of the title also occur in the article
            ne_overlap.append(ne_ratio)
        if not body_helper:
            body_ne.append(None)
        else:
            body_ne.append(body_helper)

    return named_entities, named_entities_pos, body_ne, ne_overlap

def helper_tree_depth(tree_as_string):
    max_depth = 0
    current_depth = 0

    for char in tree_as_string:
        if char == '(':
            current_depth += 1
            max_depth = max(max_depth, current_depth)
        elif char == ')':
            current_depth -= 1

    return max_depth - 1 # excluding the relation from token to pos label

def syntax(headlines):

    nlp_spacy, nlp_stanza, _, _ = _get_models()

    dep_height = []
    for hl in headlines:
        doc_spacy = nlp_spacy(hl)
        dep_helper = []
        dep_depth_helper = []
        for token in doc_spacy:
            dep_helper.append(token.dep_)
            depth = abs(token.i - token.head.i)  # counting edges
            dep_depth_helper.append(depth)
            # print(token.i, token, token.dep_, token.head.i, token.head)
        if dep_depth_helper:
            dep_height.append(max(dep_depth_helper))
            # print("height: ", max(dep_depth_helper))
        else:
            dep_height.append(None)

    constituents = []
    const_height = []
    in_docs = [stanza.Document([], text=hl) for hl in headlines]
    out_docs = nlp_stanza(in_docs)

    for doc in out_docs:
        for sentence in doc.sentences:
            tree_str = str(sentence.constituency)
            pattern = re.findall(r'\(ROOT\s+\(([A-Z]+)', tree_str)
            constituents.append(''.join(pattern))
            height = helper_tree_depth(tree_str)
            const_height.append(height)

    return constituents, const_height, dep_height

def clickbait(headlines):

    nlp_spacy, _, _, _ = _get_models()

    signal_words = ["deshalb", "daher", "darum", "deswegen", "dieser", "wie", "warum", "wann", "wenn", "wer", "so"] # forward referencing words translated from Kuiken et al. 2017, p.1305: hence, this, this, therefore, therefore, how, why, when, which, who, and like that
    has_signal = []
    #labels = ['Degree=Sup', 'Degree=Cmp'] # + "sehr" und "äußerst"
    has_superlative = []
    has_comparative = []
    clickbait_punct = []
    has_uppercase = []
    for hl in headlines:
        punct_helper = []
        if re.search(r'[!?.]{2,}', hl):
            punct_helper.append(True)
        if punct_helper:
            clickbait_punct.append(True)
        else:
            clickbait_punct.append(False)
        sup_helper = []
        cmp_helper = []
        upper_helper = []
        signal_helper = []
        doc = nlp_spacy(hl)
        for token in doc:
            if token.lemma_ in signal_words:
                signal_helper.append(token.lemma_)
            if token.is_upper and len(token) >=4: # this way, ignoring party names like "SPD"
                upper_helper.append(token.text)
            if 'Degree=Sup' in token.morph:
                sup_helper.append(token)
            if 'Degree=Cmp' in token.morph:
                cmp_helper.append(token)
            else:
                pass
        if signal_helper:
            has_signal.append(True)
        else:
            has_signal.append(False)
        if upper_helper:
            has_uppercase.append(True)
        else:
            has_uppercase.append(False)
        if sup_helper:
            has_superlative.append(True)
        else:
            has_superlative.append(False)
        if cmp_helper:
            has_comparative.append(True)
        else:
            has_comparative.append(False)

    return has_signal, has_uppercase, has_superlative, clickbait_punct, has_comparative

def sentiment_bert(texts):   # input can be a list, np.array or pd.Series (?)

    _, _, sa_model, _ = _get_models()

    if len(texts) > 50:
        num_splits = round(len(texts) / 50) # makes sure one split is max 50 elements long, matches discussion here: https://huggingface.co/oliverguhr/german-sentiment-bert/discussions/4
    else:
        num_splits = 1

    splits = np.array_split(texts, num_splits)

    sentiments = []
    for split in splits:
        sa_classes = sa_model.predict_sentiment(split.tolist())
        # classes, probabilities = sa_model.predict_sentiment([hl], output_probabilities=True) # probabilities sum to around 1
        sentiments.extend(sa_classes)

    integer_mapping = {'neutral' : 1, 'negative' : 2, 'positive' : 3}
    sentiments_ints = []
    for sentiment in sentiments:
        if sentiment in integer_mapping:
            sentiments_ints.append(integer_mapping[sentiment])
        else:
            sentiments_ints.append(0)
            #print(sentiment)

    return sentiments_ints

def readability(texts): # list of texts

    # check correlation between the two measures

    flesch_reading_ease_list = []
    wiener_sachtextformel1_list = []
    for text in texts:
        flesch_reading_ease_list.append(textstat.flesch_reading_ease(text))
        wiener_sachtextformel1_list.append(textstat.wiener_sachtextformel(text, 1))

    return flesch_reading_ease_list, wiener_sachtextformel1_list

##### end: measures #####

##### putting things together #####

def df_measure_results(corpus) -> pd.DataFrame:

    headlines = corpus['hl']
    bodies = corpus['body']

    word_count, char_count, avg_word_len, stp_ratio = lengths_and_stopwords(headlines)
    nouns, adjectives, pronouns, def_art, indef_art, numbers, verbs_vv, content_words, adverbs = pos(headlines)
    hl_tp = hl_type(headlines)
    flesch_reading_ease_list, wiener_sachtextformel1_list = readability(headlines)
    constituents, const_height, dep_height = syntax(headlines)
    has_signal, has_uppercase, has_superlative, clickbait_punct, has_comparative = clickbait(headlines)
    named_entities, named_entities_pos, body_ne, ne_overlap = named_entity(headlines, bodies)
    concreteness_score = concreteness(headlines)
    hl_sents = sentiment_bert(headlines)
    body_sents = sentiment_bert(bodies)

    list_length = len(headlines)
    if (len(word_count) != list_length or
        len(char_count) != list_length or
        len(avg_word_len) != list_length or
        len(verbs_vv) != list_length or
        len(nouns) != list_length or
        len(named_entities) != list_length or
        len(adjectives) != list_length or
        len(pronouns) != list_length or
        len(def_art) != list_length or
        len(indef_art) != list_length or
        len(stp_ratio) != list_length or
        len(concreteness_score) != list_length or
        len(hl_tp) != list_length or
        len(constituents) != list_length or
        len(const_height) != list_length or
        len(dep_height) != list_length or
        len(hl_sents) != list_length or
        len(body_sents) != list_length or
        len(flesch_reading_ease_list) != list_length or
        len(wiener_sachtextformel1_list) != list_length or
        len(ne_overlap) != list_length or
        len(numbers) != list_length or
        len(has_signal) != list_length or
        len(has_uppercase) != list_length or
        len(has_superlative) != list_length or
        len(has_comparative) != list_length or
        len(clickbait_punct) != list_length or
        len(adverbs) != list_length):
        return None

    measures = pd.DataFrame(
        {'hl_word_count': word_count,
         'hl_char_count': char_count,
         'hl_avg_word_len': avg_word_len,
         'verbs_vv': verbs_vv,
         'nouns': nouns,
         'named_entities': named_entities,
         'adjectives': adjectives,
         'adverbs': adverbs,
         'pronouns': pronouns,
         'def_art': def_art,
         'indef_art': indef_art,
         'stopword_ratio': stp_ratio, # informativeness
         'concreteness_score': concreteness_score,  # informativeness
         'hl_type': hl_tp,
         'highest_constituent': constituents,
         'const_height': const_height,
         'dep_height': dep_height,
         'hl_sents': hl_sents,
         'body_sents': body_sents,
         'flesch': flesch_reading_ease_list,   # readability (as a prerequisite of understandability)
         'wiener': wiener_sachtextformel1_list,   # readability (as a prerequisite of understandability)
         'ne_overlap': ne_overlap, # informativeness
         'number': numbers,
         'signal_word': has_signal,
         'uppercase': has_uppercase,
         'superlative': has_superlative,
         'comparative': has_comparative,
         'clickbait_punct': clickbait_punct})

    content_word_ratio = [int(i) / int(j) for i,j in zip(content_words, word_count)]
    measures.insert(12, column='content_word_ratio', value=content_word_ratio)
    sentiment_match =  measures['hl_sents'] == measures['body_sents']
    measures.insert(20,column='sentiment_match', value=sentiment_match)

    corpus = corpus.reset_index(drop=True)
    measures = measures.reset_index(drop=True)
    big_df = pd.concat([corpus['id'], measures], axis=1)

    return big_df

def chunk_iterator():
    """Yield dataframe chunks - prevents holding the full file in memory."""
    if GET_FROM_CSV:
        corpus = pd.read_csv(INPUT_PATH)
        #corpus = corpus[:100]
        #yield [corpus.iloc[i:i + TARGET_CHUNK_ROWS] for i in range(0, len(corpus), TARGET_CHUNK_ROWS)]
        for i in range(0, len(corpus), TARGET_CHUNK_ROWS):
            yield corpus[i:i + TARGET_CHUNK_ROWS]
    else:
        pf = pq.ParquetFile(INPUT_PATH)
        for batch in pf.iter_batches(batch_size=TARGET_CHUNK_ROWS, columns=['id', 'hl', 'body']):
            yield batch.to_pandas()

if __name__ == "__main__":

    fail_counter = 0
    timer_start = time.time()
    writer = None

    if RUN_ALL_CORES:
        #set_start_method('spawn', force=True)
        num_workers = min(mp.cpu_count(), 40) # TODO: try out 50...

        status = tqdm(range(9000))
        status.set_description('Completed chunks: ')

        results = []

        with mp.Pool(processes=num_workers) as pool:
            for result in pool.imap_unordered(df_measure_results, chunk_iterator(), chunksize=1):
                if result is None:
                    fail_counter += 1
                    print('Chunk failed.')
                    status.update(1)
                else:
                    if GET_FROM_CSV:
                        results.append(result)
                    else:
                        table = pa.Table.from_pandas(result, preserve_index=False).replace_schema_metadata()
                        if writer is None:
                            writer = pq.ParquetWriter(OUTPUT_PATH, table.schema, compression='snappy')
                        writer.write_table(table)
                    status.update(1)

        if len(results) > 0:
            result_df = pd.concat(results, ignore_index=True)
            result_df.sort_values('id', inplace=True)
            all_measures_csv = result_df.to_csv(OUTPUT_PATH, index=False)
    else:
        corpus = pd.DataFrame()
        for i in chunk_iterator():
            corpus.append(i)

        measure_df = df_measure_results(corpus)

        if GET_FROM_CSV:
            measure_results_csv = measure_df.to_csv(OUTPUT_PATH, index=False)
        else:
            table = pa.Table.from_pandas(df=measure_df, preserve_index=False).replace_schema_metadata()
            if writer is None:
                writer = pq.ParquetWriter(OUTPUT_PATH, table.schema, compression='snappy')
            writer.write_table(table)

    if writer is not None:
        writer.close()

    timer_end = time.time()
    print(timer_end - timer_start)
    print('Chunks failed total: ' + str(fail_counter))