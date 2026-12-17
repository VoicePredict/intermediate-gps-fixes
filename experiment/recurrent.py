"""Separately fitted recurrent input controls."""

import hashlib
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset, DataLoader
from features import features


class DestinationGRU(nn.Module):
    def __init__(
        self,
        users: int,
        classes: int,
        hidden: int,
        user_embedding: int,
        bidirectional: bool,
        dropout: float,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=5,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.user_embedding = nn.Embedding(users, user_embedding)
        output = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(output + user_embedding, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, classes),
        )

    def forward(self, features, lengths, user_index, class_user_index):
        packed = pack_padded_sequence(
            features, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, state = self.gru(packed)
        if self.gru.bidirectional:
            encoded = torch.cat([state[-2], state[-1]], dim=1)
        else:
            encoded = state[-1]
        logits = self.head(torch.cat([encoded, self.user_embedding(user_index)], dim=1))
        mask = class_user_index[None, :] != user_index[:, None]
        return logits.masked_fill(mask, -1e9)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def state_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class Cases(Dataset):
    def __init__(self, cases, arm):
        self.cases = cases
        self.arm = arm

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, i):
        c = self.cases[i]
        x = c["features"]
        # Original full input is reused byte-for-byte; reduced inputs recompute all history channels.
        if self.arm != "full":
            x = features(x[:, :2], np.ones(2), self.arm)
        return torch.from_numpy(x), c["user_index"], c.get("target", -1), i


def collate(batch):
    lengths = torch.tensor([len(b[0]) for b in batch], dtype=torch.long)
    x = torch.zeros(len(batch), int(lengths.max()), 5)
    for i, b in enumerate(batch):
        x[i, : len(b[0])] = b[0]
    return (
        x,
        lengths,
        torch.tensor([b[1] for b in batch]),
        torch.tensor([b[2] for b in batch]),
        [b[3] for b in batch],
    )


def make_model(cfg, cat, direction):
    return DestinationGRU(
        int(cat.class_user_index.max()) + 1,
        len(cat),
        cfg["hidden_dim"],
        cfg["user_embedding_dim"],
        direction == "bi",
        cfg["dropout"],
    )


def epoch(model, loader, opt, class_users, device):
    model.train()
    losses = []
    order = hashlib.sha256()
    for x, lengths, u, y, ids in loader:
        order.update(np.asarray(ids, dtype=np.int64).tobytes())
        opt.zero_grad(set_to_none=True)
        logits = model(x.to(device), lengths, u.to(device), class_users)
        loss = torch.nn.functional.cross_entropy(logits, y.to(device))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)), order.hexdigest()


@torch.no_grad()
def predict(model, cases, arm, cat, device, batch_size):
    model.eval()
    rows = []
    class_users = torch.tensor(cat.class_user_index.to_numpy(), device=device)
    for x, lengths, u, _, ids in DataLoader(
        Cases(cases, arm), batch_size=batch_size, shuffle=False, collate_fn=collate
    ):
        pred = (
            model(x.to(device), lengths, u.to(device), class_users)
            .argmax(1)
            .cpu()
            .numpy()
        )
        for i, k in zip(ids, pred):
            c = cases[i]
            r = cat.iloc[int(k)]
            assert int(r.user_id) == c["user_id"]
            rows.append(
                dict(
                    user_id=c["user_id"],
                    trip_id=c["trip_id"],
                    stage=c["stage"],
                    class_id=int(k),
                    emitted_region=int(r.center_id),
                    native_pred_lon=float(r.medoid_lon),
                    native_pred_lat=float(r.medoid_lat),
                )
            )
    return pd.DataFrame(rows)
