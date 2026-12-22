import pandas as pd
from tqdm import tqdm
import random
import os
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertModel
import time

RANDOM_SEED  = 1
BATCH_SIZE   = 32          # adjust to VRAM (between 16 for small and 64 for big GPU)
MODEL_NAME   = 'dbmdz/bert-base-german-cased'
#os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Reproducibility
random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

def get_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device('cpu')
        print("No GPU found – running on CPU")
    return dev

# helper for batching input
def encode_texts(
        texts: list[str],
        tokenizer: BertTokenizer,
        model: BertModel,
        device: torch.device,
        batch_size: int = BATCH_SIZE,
        desc: str = 'Encoding'
) -> torch.Tensor:
    """
    Tokenizing and encoding a list of texts in batches.
    Returns a (N, hidden_size) tensor with mean-pooled embeddings.
    """
    all_embeddings = []

    for start in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch_texts = texts[start: start + batch_size]

        encodings = tokenizer.batch_encode_plus(
            batch_texts,
            max_length=512,
            padding=True,
            truncation=True,
            return_tensors='pt',
            add_special_tokens=True,
        )

        # move tensors to GPU
        input_ids = encodings['input_ids'].to(device)
        attention_mask = encodings['attention_mask'].to(device)

        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask)
            # mean pooling only on non-padding tokens
            token_embeddings = outputs.last_hidden_state  # (B, T, H)
            mask_expanded = attention_mask.unsqueeze(-1).float()
            sum_embeddings = (token_embeddings * mask_expanded).sum(dim=1)
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
            batch_embeddings = sum_embeddings / sum_mask  # (B, H)

        all_embeddings.append(batch_embeddings)

    return torch.cat(all_embeddings, dim=0)  # (N, H)


def compute_cosine_similarity(corpus: pd.DataFrame) -> pd.DataFrame:

    headlines = corpus['hl'].tolist()
    bodies = corpus['body'].tolist()
    ids = corpus['id'].tolist()

    device = get_device()

    # load model and move to GPU
    print("model is loading …")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    # compute embeddings
    hl_embeddings = encode_texts(headlines, tokenizer, model, device, desc='Headlines')
    body_embeddings = encode_texts(bodies, tokenizer, model, device, desc='Bodies')

    # cosine similarity as vector; just one call to the GPU
    sim_scores = F.cosine_similarity(hl_embeddings, body_embeddings, dim=1)  # (N,)
    sim_scores = sim_scores.cpu().tolist()

    return pd.DataFrame({'id': ids, 'sim_score': sim_scores})

def chunk_df(df: pd.DataFrame, chunk_num: int) -> list[pd.DataFrame]:
    chunk_size = len(df) // chunk_num
    return [df.iloc[i : i + chunk_size] for i in range(0, len(df), chunk_size)]

if __name__ == "__main__":
    timer_start = time.time()

    taz = pd.read_parquet('../Data/taz2024full_preprocessed.parquet')
    corpus = taz[['id', 'hl', 'body']]
    middle = int(corpus.shape[0] / 2)
    corpus_splits = [corpus.iloc[:middle], corpus.iloc[middle:]]

    sim_scores = pd.DataFrame()
    for split in corpus_splits:
        sim_scores = pd.concat([sim_scores, compute_cosine_similarity(split)])
    sim_scores.sort_values('id', inplace=True)

    out_path = f"../Data/output/embeddings_taz_full.parquet"
    sim_scores.to_parquet(out_path, index=False)
    print(f"Results saved to: {out_path}")

    timer_end = time.time()
    print(f"Runtime: {timer_end - timer_start:.2f} seconds")


