import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from nltk import precision
from sklearn.preprocessing import StandardScaler

# data
INPUT = '../Data/output/headline_model.parquet'
DATE_COL = 'date'


NUM_COLS = ['hl_word_count', 'hl_char_count', 'hl_avg_word_len',
            'stopword_ratio', 'content_word_ratio', 'concreteness_score',
            'const_height', 'dep_height',
            'flesch', 'wiener',
            'ne_overlap', 'sim_score']
BINARY_COLS = ['verbs_vv', 'nouns', 'adjectives', 'adverbs', 'named_entities',
               'no_pron', '1sing_pron', '2sing_pron', '3sing_pron', '1plur_pron', '2plur_pron', '3plur_pron', 'other_pron',
               'def_art', 'indef_art',
               'statement_type', 'complex_type', 'quote_type', 'question_type', 'exclamation_type',
               'VROOT', 'NP', 'S', 'NOUN', 'PP', 'VP', 'CNP', 'VERB', 'PN', 'ADJ', 'other',
               'hl_sents',
               'sentiment_match',
               'number', 'signal_word', 'uppercase', 'superlative', 'comparative', 'clickbait_punct']
REDUNDANT_COLS = ['body_sents']

# load data
def load_data(input_file: str) -> pd.DataFrame:
    df = pd.read_parquet(input_file)
    print(df.info())
    df['ne_overlap'] = df['ne_overlap'].fillna(0)
    df['concreteness_score'] = df['concreteness_score'].fillna(0)
    return df

def refactor_date(date_col):
    # reference: https://saturncloud.io/blog/how-to-split-a-date-column-into-separate-day-month-year-columns-in-pandas/#:~:text=To%20split%20the%20date%20column,components%20from%20the%20datetime%20object.
    datetimes = pd.to_datetime(date_col, format='ISO8601', utc=True)
    date_df = pd.DataFrame(columns=['day', 'month', 'year'])
    date_df['day'] = datetimes.dt.day
    date_df['month'] = datetimes.dt.month
    date_df['year'] = datetimes.dt.year
    return date_df

def describe_feats(df: pd.DataFrame) -> pd.DataFrame:
    sum_stats_num = round(df[NUM_COLS].describe(), 3)
    sum_stats_cat = round(df[BINARY_COLS].describe(), 3)
    label_map = {-1: 'negative', 0: 'neutral', 1: 'positive'}
    df['hl_sents'].value_counts().rename(index=label_map).plot(kind='pie', autopct='%1.1f%%', startangle=90)
    plt.ylabel('')
    plt.title('Headline Sentiments')
    plt.show()
    return sum_stats_num, sum_stats_cat

def descriptive_stats_num(df: pd.DataFrame):
    # get descriptive stats — transpose so variables are rows, statistics are columns
    desc = round(df[NUM_COLS].describe().T,3)
    desc.drop(columns='count', inplace=True)
    desc.index = desc.index.str.replace('_', r'\_')

    # export to .tex file
    latex_table = desc.style.format(precision=2).to_latex(
        hrules=True,  # booktabs-style rules (\toprule, \midrule, \bottomrule)
        caption='Descriptive statistics',
        label='tab:descriptive_stats',
        position='htbp',
        position_float='centering',
        column_format='l' + 'r' * len(desc.columns)  # left-align variable names, right-align numbers
    )

    with open('../Data/output/latex/desc_stats_num.tex', 'w') as f:
        f.write(latex_table)
    return None

def descriptive_stats_bin(df: pd.DataFrame):
    # get descriptive stats — transpose so variables are rows, statistics are columns
    binary_cols = ['verbs_vv', 'nouns', 'adjectives', 'adverbs', 'named_entities',
               'no_pron', '1sing_pron', '2sing_pron', '3sing_pron', '1plur_pron', '2plur_pron', '3plur_pron', 'other_pron',
               'def_art', 'indef_art',
               'statement_type', 'complex_type', 'quote_type', 'question_type', 'exclamation_type',
               'VROOT', 'NP', 'S', 'NOUN', 'PP', 'VP', 'CNP', 'VERB', 'PN', 'ADJ', 'other',
               'sentiment_match',
               'number', 'signal_word', 'uppercase', 'superlative', 'comparative', 'clickbait_punct'] # without hl_sents

    binary_desc = pd.DataFrame({col: df[col].value_counts() for col in binary_cols}).T.reindex(columns=[True, False]).rename(columns={True: 'Present', False: 'Absent'})
    binary_desc['% Present'] = (binary_desc['Present'] / binary_desc.sum(axis=1) * 100).round(1)
    binary_desc['% Absent'] = (binary_desc['Absent'] / binary_desc.sum(axis=1) * 100).round(1)
    binary_desc.index = binary_desc.index.str.replace('_', r'\_')

    latex_table = binary_desc.style.format(precision=1).to_latex(
        hrules=True,
        caption='Distribution of binary features',
        label='tab:binary_desc',
        position='htbp',
        position_float='centering',
        column_format='l' + 'r' * len(binary_desc.columns)
    )

    with open('../Data/output/latex/desc_stats_bin.tex', 'w') as f:
        f.write(latex_table)

    return None

def descriptive_stats_cat(df: pd.DataFrame):
    sent_counts = pd.DataFrame(df['hl_sents'].value_counts()).T.reindex(columns=[-1, 0, 1]).rename(columns={-1: 'Negative', 0: 'Neutral', 1: 'Positive'})
    sent_counts['% Negative'] = (sent_counts['Negative'] / sent_counts.sum(axis=1) * 100).round(1)
    sent_counts['% Neutral'] = (sent_counts['Neutral'] / sent_counts.sum(axis=1) * 100).round(1)
    sent_counts['% Positive'] = (sent_counts['Positive'] / sent_counts.sum(axis=1) * 100).round(1)
    latex_table = sent_counts.style.format(precision=1).to_latex(
        hrules=True,
        caption='Distribution of headline sentiments',
        label='tab:desc_hl_sents',
        position='htbp',
        position_float='centering',
        column_format='l' + 'r' * len(sent_counts.columns)
    )

    with open('../Data/output/latex/desc_stats_hl_sents.tex', 'w') as f:
        f.write(latex_table)

    return None

def histograms(df: pd.DataFrame):
    # histograms (displaying value counts)
    f, axs = plt.subplots(2,1,figsize=(10, 10))
    sns.histplot(data=df, x="hl_word_count", bins=100, log_scale=True, ax=axs[0])
    sns.histplot(data=df, x="hl_char_count", bins=100, log_scale=True, ax=axs[1])
    f.tight_layout()
    f.show()
    f.savefig('../Data/output/plots/histograms_length.png')

    return None

def lineplots_num(df: pd.DataFrame):
    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(11.69, 8.27))  # A4 in inches
    axes = axes.flatten()  # flatten 2D array of axes to 1D for easy iteration

    cols = NUM_COLS

    for i, col in enumerate(cols):
        sns.lineplot(data=df, x="year", y=col, errorbar=('sd'), ax=axes[i])
        axes[i].axhline(df[col].mean(), color='g', linestyle='dashed')
        axes[i].set(xlabel='Year')

    plt.tight_layout()
    plt.savefig('../Data/output/plots/lineplots_num.pdf', format='pdf')
    plt.show()
    return None

def lineplots_lenghts(df: pd.DataFrame):
    # lineplots with development over time
    f, axs = plt.subplots(3, 1, figsize=(10, 10))
    sns.lineplot(data=df, x="year", y="hl_word_count", errorbar=('sd'), ax=axs[0])
    axs[0].set(ylabel='hl_tok_count')
    axs[0].axhline(df['hl_word_count'].mean(), color='r', linestyle='dashed')
    sns.lineplot(data=df, x="year", y="hl_char_count", errorbar=('sd'), ax=axs[1])
    axs[1].axhline(df['hl_char_count'].mean(), color='r', linestyle='dashed')
    sns.lineplot(data=df, x="year", y="hl_avg_word_len", errorbar=('sd'), ax=axs[2])
    axs[2].axhline(df['hl_avg_word_len'].mean(), color='r', linestyle='dashed')
    f.tight_layout()
    f.show()
    f.savefig('../Data/output/plots/lineplots_length.png')
    return None


def lineplot_sents(df: pd.DataFrame):
    grouped_sents = df.groupby(['year', 'hl_sents'])['id'].count().reset_index()
    sents_wide = grouped_sents.pivot(index='year', columns='hl_sents', values='id')
    percentages = round((sents_wide.div(sents_wide.sum(axis=1), axis=0) * 100), 1)
    percentages.rename(columns={-1: 'Negative', 0: 'Neutral', 1: 'Positive'}, inplace=True)

    latex_table = percentages.style.format(precision=1).to_latex(
        hrules=True,
        caption='Development of headline sentiments (%)',
        label='tab:hl_sents_percentages',
        position='htbp',
        position_float='centering',
        column_format='l' + 'r' * len(percentages.columns)
    )

    with open('../Data/output/latex/hl_sents_percentages.tex', 'w') as f:
        f.write(latex_table)

    fig, ax = plt.subplots()
    sns.lineplot(data=percentages)
    ax.set(xlabel='year', ylabel='percentage')
    fig.show()
    fig.savefig('../Data/output/plots/lineplots_sentiments.png')

    return None

def piecharts_pos(df: pd.DataFrame):

    pos_cols = ['verbs_vv', 'nouns', 'adjectives', 'adverbs', 'named_entities', 'def_art', 'indef_art']

    fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(8.27, 11.69))
    axes = axes.flatten()

    for i, col in enumerate(pos_cols):
        counts = df[col].value_counts().rename(index={True: 'present', False: 'absent'}).reindex(['present', 'absent'])
        axes[i].pie(
            counts,
            labels=counts.index,
            autopct='%1.1f%%',
            startangle=90,
            counterclock=False,
            colors=['#DD8452', '#4C72B0']# consistent colors across all charts
        )
        axes[i].set_title(col)

    axes[-1].set_visible(False)  # hide the 6th empty subplot

    plt.suptitle('POS Tag Distribution in Headlines', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('../Data/output/plots/piecharts_pos.pdf', format='pdf', bbox_inches='tight')
    plt.close()

    return None

def plot_prons(df: pd.DataFrame):

    pron_df = df[['1sing_pron', '2sing_pron', '3sing_pron', '1plur_pron', '2plur_pron', '3plur_pron', 'other_pron']].copy() # excluded no_pron
    percentages = pron_df.div(pron_df.sum(axis=1), axis=0) * 100
    percentages['year'] = df['year']
    percentages.set_index('year', inplace=True)

    fig, ax = plt.subplots()
    sns.lineplot(data=percentages)
    ax.set(xlabel='year', ylabel='percentage')
    plt.legend(loc='upper right')

    fig.show()
    #fig.savefig('../Data/output/plots/lineplots_pos.png')
    return None

def plot_art(df: pd.DataFrame):

    art_df = df[['def_art', 'indef_art']].copy()
    percentages = art_df.div(art_df.sum(axis=1), axis=0) * 100
    percentages['year'] = df['year']
    percentages.set_index('year', inplace=True)

    fig, ax = plt.subplots()
    sns.lineplot(data=percentages)
    ax.set(xlabel='year', ylabel='percentage')
    plt.legend(loc='upper right')

    fig.show()
    #fig.savefig('../Data/output/plots/lineplots_pos.png')
    return None

def plot_type(df: pd.DataFrame):

    type_df = df[['statement_type', 'complex_type', 'quote_type', 'question_type', 'exclamation_type']].copy()
    percentages = type_df.div(type_df.sum(axis=1), axis=0) * 100
    percentages['year'] = df['year']
    percentages.set_index('year', inplace=True)

    fig, ax = plt.subplots()
    sns.lineplot(data=percentages)
    ax.set(xlabel='year', ylabel='percentage')
    plt.legend(loc='upper right')

    fig.show()
    #fig.savefig('../Data/output/plots/lineplots_pos.png')
    return None

def plot_syntax(df: pd.DataFrame):

    syntax_df = df[['NP', 'S', 'NOUN', 'PP', 'VP', 'CNP', 'VERB', 'PN', 'ADJ', 'other']].copy() # excluded: 'VROOT'
    percentages = syntax_df.div(syntax_df.sum(axis=1), axis=0) * 100
    percentages['year'] = df['year']
    percentages.set_index('year', inplace=True)

    fig, ax = plt.subplots()
    sns.lineplot(data=percentages)
    ax.set(xlabel='year', ylabel='percentage')
    plt.legend(loc='upper right')

    fig.show()
    #fig.savefig('../Data/output/plots/lineplots_pos.png')
    return None

def plot_sent_match(df: pd.DataFrame):

    sent_match_df = df[['year', 'sentiment_match']].copy()
    matches_true = sent_match_df.groupby('year')['sentiment_match'].sum().reset_index()
    matches_all = sent_match_df.groupby('year')['sentiment_match'].count().reset_index()
    matches_true['sentiment_match'] = matches_true['sentiment_match'].div(matches_all['sentiment_match'])
    matches_true.set_index('year', inplace=True)

    fig, ax = plt.subplots()
    sns.lineplot(data=matches_true)
    ax.set(xlabel='year', ylabel='percentage')

    fig.show()
    #fig.savefig('../Data/output/plots/lineplots_pos.png')
    return None


def plot_clickbait(df: pd.DataFrame):

    clickbait_df = df[['number', 'signal_word', 'uppercase', 'superlative', 'comparative', 'clickbait_punct']].copy()
    percentages = clickbait_df.div(clickbait_df.sum(axis=1), axis=0) * 100
    percentages['year'] = df['year']
    percentages.set_index('year', inplace=True)

    fig, ax = plt.subplots()
    sns.lineplot(data=percentages)
    ax.set(xlabel='year', ylabel='percentage')
    plt.legend(loc='upper right')

    fig.show()
    #fig.savefig('../Data/output/plots/lineplots_pos.png')
    return None

def inspect_data_loss_during_server_run(feature_scores: pd.DataFrame, tazfull: pd.DataFrame):
    # refactor date col as in script exploratory_stats
    datetimes = pd.to_datetime(tazfull['date'], format='ISO8601', utc=True)
    date_df = pd.DataFrame(columns=['day', 'month', 'year'])
    date_df['day'] = datetimes.dt.day
    date_df['month'] = datetimes.dt.month
    date_df['year'] = datetimes.dt.year
    tazfull = pd.concat([date_df, tazfull], axis=1)

    lost_data = tazfull[~tazfull['id'].isin(feature_scores['id'])]
    original_dist = tazfull.groupby('year')['id'].count().reset_index()
    lost = lost_data.groupby('year')['id'].count().reset_index()
    comparison = original_dist.merge(lost, how='left', on='year').rename(columns={'year': 'year', 'id_x': 'original', 'id_y': 'lost'})
    comparison['lost'] = comparison['lost'].fillna(0).astype(int)
    comparison['% lost'] = round((comparison['lost'] / comparison['original'] * 100), 1)
    comparison['after'] = comparison['original'] - comparison['lost']

    latex_table = comparison.style.format(precision=1).to_latex(
        hrules=True,
        caption='Amount of headlines over time',
        label='tab:amount_hls',
        position='htbp',
        position_float='centering',
        column_format='l' + 'r' * len(comparison.columns)
    )

    with open('../Data/output/latex/amount_hls.tex', 'w') as f:
        f.write(latex_table)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(comparison['year'], comparison['after'], label='after', color='#4C72B0')
    ax.bar(comparison['year'], comparison['lost'], bottom=comparison['after'], label='lost', color='#DD8452')

    ax.set_xlabel('Year')
    ax.set_ylabel('Count')
    ax.legend()

    plt.tight_layout()
    plt.savefig('./output/plots/barplot_amount_hls.png')
    plt.show()
    plt.close()

    return None

if __name__ == '__main__':
    df = load_data(INPUT)
    date_df = refactor_date(df[DATE_COL])
    df = pd.concat([df, date_df], axis=1)

    sum_stats_num, sum_stats_cat = describe_feats(df)
    #sum_stats_num.to_csv('./output/summary_stats_num.csv')
    #sum_stats_cat.to_csv('./output/summary_stats_cat.csv')

    # summary statistics
    descriptive_stats_num(df)
    descriptive_stats_bin(df)
    descriptive_stats_cat(df)

    # plot numerical data:
    histograms(df)
    lineplots_num(df)
    lineplots_lenghts(df)

    # plot categorical data:
    piecharts_pos(df)
    lineplot_sents(df)

    # developments over time
    plot_prons(df)
    plot_art(df)
    plot_type(df)
    plot_syntax(df)
    plot_sent_match(df)
    plot_clickbait(df)

    # amount of hls per year and data loss during server run
    feature_scores = pd.read_parquet(
        '../Data/output/measures_taz_full.parquet')
    taz_full = pd.read_parquet(
        '../Data/taz2024full_preprocessed.parquet')
    inspect_data_loss_during_server_run(feature_scores, taz_full)




