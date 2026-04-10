import os
import re
import urllib.request
from collections import Counter
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)
LOCAL_DATA_PATH = "shakespeare.txt"
MAX_VOCAB_SIZE  = 5000
SEQ_LENGTH      = 32
BATCH_SIZE      = 32
TRAIN_RATIO     = 0.70
VAL_RATIO       = 0.15

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]


def download_shakespeare(path: str = LOCAL_DATA_PATH) -> str:
    if not os.path.exists(path):
        print(f"[data] Downloading Shakespeare dataset → {path}")
        urllib.request.urlretrieve(SHAKESPEARE_URL, path)
        print("[data] Download complete.")
    else:
        print(f"[data] Found local file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def tokenise(text: str) -> List[str]:
    text = text.replace("\n", " ").replace("\t", " ")
    tokens = re.findall(r"[a-zA-Z]+(?:['\-][a-zA-Z]+)*|[.,!?;:\"()\[\]]", text)
    return [t.lower() for t in tokens]


class Vocabulary:

    def __init__(self) -> None:
        self.token2id: Dict[str, int] = {}
        self.id2token: Dict[int, str] = {}

    def build(self, tokens: List[str], max_size: int = MAX_VOCAB_SIZE) -> None:
        counter = Counter(tokens)
        vocab_slots = max_size - len(SPECIAL_TOKENS)
        most_common = [tok for tok, _ in counter.most_common(vocab_slots)]

        all_tokens = SPECIAL_TOKENS + most_common
        self.token2id = {tok: idx for idx, tok in enumerate(all_tokens)}
        self.id2token = {idx: tok for tok, idx in self.token2id.items()}

        print(f"[vocab] Size = {len(self.token2id):,}  "
              f"(special={len(SPECIAL_TOKENS)}, words={len(most_common)})")

    def encode(self, tokens: List[str]) -> List[int]:
        unk_id = self.token2id[UNK_TOKEN]
        return [self.token2id.get(t, unk_id) for t in tokens]

    def decode(self, ids: List[int]) -> List[str]:
        return [self.id2token.get(i, UNK_TOKEN) for i in ids]

    def __len__(self) -> int:
        return len(self.token2id)


def split_ids(
    ids: List[int],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float   = VAL_RATIO,
) -> Tuple[List[int], List[int], List[int]]:
    n      = len(ids)
    t_end  = int(n * train_ratio)
    v_end  = t_end + int(n * val_ratio)

    train_ids = ids[:t_end]
    val_ids   = ids[t_end:v_end]
    test_ids  = ids[v_end:]

    print(f"[split] train={len(train_ids):,} | val={len(val_ids):,} | test={len(test_ids):,} tokens")
    return train_ids, val_ids, test_ids


class ShakespeareDataset(Dataset):

    def __init__(self, ids: List[int], seq_length: int = SEQ_LENGTH) -> None:
        self.ids        = torch.tensor(ids, dtype=torch.long)
        self.seq_length = seq_length
        self.n_samples  = len(ids) - seq_length

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.ids[idx     : idx + self.seq_length]
        y = self.ids[idx + 1 : idx + self.seq_length + 1]
        return x, y


def build_dataloaders(
    train_ids : List[int],
    val_ids   : List[int],
    test_ids  : List[int],
    seq_length: int = SEQ_LENGTH,
    batch_size: int = BATCH_SIZE,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = ShakespeareDataset(train_ids, seq_length)
    val_ds   = ShakespeareDataset(val_ids,   seq_length)
    test_ds  = ShakespeareDataset(test_ids,  seq_length)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True, drop_last=False)
    test_dl  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True, drop_last=False)

    print(f"[loader] train batches={len(train_dl)} | "
          f"val batches={len(val_dl)} | test batches={len(test_dl)}")
    return train_dl, val_dl, test_dl


def build_pipeline(
    data_path : str = LOCAL_DATA_PATH,
    max_vocab : int = MAX_VOCAB_SIZE,
    seq_length: int = SEQ_LENGTH,
    batch_size: int = BATCH_SIZE,
) -> Tuple[DataLoader, DataLoader, DataLoader, Vocabulary]:
    text   = download_shakespeare(data_path)
    print(f"[data] Corpus length = {len(text):,} characters")

    tokens = tokenise(text)
    print(f"[data] Token count   = {len(tokens):,}")

    vocab  = Vocabulary()
    vocab.build(tokens, max_size=max_vocab)

    ids    = vocab.encode(tokens)

    train_ids, val_ids, test_ids = split_ids(ids)

    train_dl, val_dl, test_dl = build_dataloaders(
        train_ids, val_ids, test_ids, seq_length, batch_size
    )

    return train_dl, val_dl, test_dl, vocab


if __name__ == "__main__":
    train_dl, val_dl, test_dl, vocab = build_pipeline()

    print(f"\n[test] Vocab size : {len(vocab)}")

    x_batch, y_batch = next(iter(train_dl))
    print(f"[test] Input  batch shape : {x_batch.shape}")
    print(f"[test] Target batch shape : {y_batch.shape}")

    print("\n[test] First input sequence (decoded):")
    print(" ".join(vocab.decode(x_batch[0].tolist())))
    print("\n[test] First target sequence (decoded):")
    print(" ".join(vocab.decode(y_batch[0].tolist())))
