import math
import random
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from src.logger import logger
from src.strategies.base import BaseStrategy, QueryContext


class _GraphConvolution(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        support = torch.mm(x, self.weight)
        output = torch.spmm(adj, support)
        return output + self.bias


class _GCN(nn.Module):
    def __init__(self, nfeat: int, nhid: int, dropout: float):
        super().__init__()
        self.gc1 = _GraphConvolution(nfeat, nhid)
        self.gc2 = _GraphConvolution(nhid, nhid)
        self.gc3 = _GraphConvolution(nhid, 1)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        x = F.relu(self.gc1(x, adj))
        feat = F.dropout(x, self.dropout, training=self.training)
        out = self.gc3(feat, adj)
        scores = torch.sigmoid(out)
        combined = torch.cat((feat, out), dim=1)
        return scores, feat, combined


def _aff_to_adj(features: torch.Tensor, device: torch.device) -> torch.Tensor:
    x = features.detach().cpu().numpy()
    import numpy as np
    adj = np.matmul(x, x.T)
    adj += -1.0 * np.eye(adj.shape[0])
    adj_diag = np.sum(adj, axis=0)
    adj_diag[adj_diag == 0] = 1.0
    adj = np.matmul(adj, np.diag(1.0 / adj_diag))
    adj = adj + np.eye(adj.shape[0])
    return torch.tensor(adj, dtype=torch.float32, device=device)


def _bce_adj_loss(
    scores: torch.Tensor,
    lbl: List[int],
    nlbl: List[int],
    lambda_loss: float,
) -> torch.Tensor:
    lnl = torch.log(scores[lbl] + 1e-8)
    lnu = torch.log(1.0 - scores[nlbl] + 1e-8)
    return -lnl.mean() - lambda_loss * lnu.mean()


def _furthest_first(
    unlabeled_feats: torch.Tensor,
    labeled_feats: torch.Tensor,
    n: int,
) -> List[int]:
    if labeled_feats.shape[0] == 0:
        min_dists = torch.full((unlabeled_feats.shape[0],), float("inf"))
    else:
        min_dists = torch.cdist(unlabeled_feats.float(), labeled_feats.float()).min(dim=1).values

    selected = []
    for _ in range(n):
        idx = int(min_dists.argmax().item())
        selected.append(idx)
        new_dists = torch.cdist(
            unlabeled_feats.float(), unlabeled_feats[idx: idx + 1].float()
        ).squeeze(1)
        min_dists = torch.min(min_dists, new_dists)
    return selected


class GCNALStrategy(BaseStrategy):
    def _get_config(self, ctx: QueryContext) -> dict:
        al_cfg = ctx.cfg.get("active_learning", {})
        return {
            "hidden_units": int(al_cfg.get("gcnal_hidden_units", 128)),
            "dropout": float(al_cfg.get("gcnal_dropout", 0.3)),
            "lr": float(al_cfg.get("gcnal_lr", 1e-3)),
            "weight_decay": float(al_cfg.get("gcnal_weight_decay", 5e-4)),
            "lambda_loss": float(al_cfg.get("gcnal_lambda_loss", 1.2)),
            "train_epochs": int(al_cfg.get("gcnal_train_epochs", 200)),
            "subset_size": int(al_cfg.get("gcnal_subset_size", 10000)),
        }

    def _query(self, ctx: QueryContext) -> List[int]:
        cfg = self._get_config(ctx)
        device = ctx.device
        budget = min(ctx.budget, len(ctx.unlabeled_indices))

        all_unlabeled = list(ctx.unlabeled_indices)
        if len(all_unlabeled) > cfg["subset_size"]:
            subset_unlabeled = random.sample(all_unlabeled, cfg["subset_size"])
        else:
            subset_unlabeled = all_unlabeled

        logger.info(
            f"GCN-AL | unlabeled_subset={len(subset_unlabeled)} "
            f"labeled={len(ctx.labeled_indices)} budget={budget}"
        )

        u_feats = ctx.trainer.extract_features(ctx.train_dataset, subset_unlabeled)
        l_feats = ctx.labeled_features

        features = torch.cat([u_feats, l_feats], dim=0)
        features = F.normalize(features.float(), dim=-1).to(device)

        adj = _aff_to_adj(features, device)

        n_unlabeled = len(subset_unlabeled)
        n_labeled = l_feats.shape[0]
        nlbl = list(range(n_unlabeled))
        lbl = list(range(n_unlabeled, n_unlabeled + n_labeled))

        gcn = _GCN(
            nfeat=features.shape[1],
            nhid=cfg["hidden_units"],
            dropout=cfg["dropout"],
        ).to(device)

        opt = optim.Adam(gcn.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

        logger.info(f"GCN-AL | Training GCN for {cfg['train_epochs']} epochs ...")
        gcn.train()
        for _ in range(cfg["train_epochs"]):
            opt.zero_grad()
            scores, _, _ = gcn(features, adj)
            loss = _bce_adj_loss(scores, lbl, nlbl, cfg["lambda_loss"])
            loss.backward()
            opt.step()

        gcn.eval()
        with torch.no_grad():
            _, _, gcn_feats = gcn(features, adj)

        gcn_feats = gcn_feats.detach().cpu()
        u_gcn_feats = gcn_feats[:n_unlabeled]
        l_gcn_feats = gcn_feats[n_unlabeled:]

        chosen_local = _furthest_first(u_gcn_feats, l_gcn_feats, budget)

        global_to_local = {g: i for i, g in enumerate(subset_unlabeled)}
        return [subset_unlabeled[i] for i in chosen_local]
