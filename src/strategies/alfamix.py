import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

from src.logger import logger
from src.strategies.base import BaseStrategy, QueryContext


def _clamp_alpha(alpha: torch.Tensor, alpha_cap: float) -> torch.Tensor:
    return torch.clamp(alpha, min=1e-8, max=alpha_cap)


def _generate_alpha(size: int, emb_size: int, alpha_cap: float) -> torch.Tensor:
    alpha = torch.normal(mean=alpha_cap / 2.0, std=alpha_cap / 2.0, size=(size, emb_size))
    alpha[torch.isnan(alpha)] = 1.0
    return _clamp_alpha(alpha, alpha_cap)


def _calculate_optimum_alpha(
    eps: float,
    lb_embedding: torch.Tensor,
    ulb_embedding: torch.Tensor,
    ulb_grads: torch.Tensor,
) -> torch.Tensor:
    z = lb_embedding - ulb_embedding
    alpha = (
        (eps * z.norm(dim=1) / ulb_grads.norm(dim=1))
        .unsqueeze(1)
        .repeat(1, z.size(1))
        * ulb_grads
        / (z + 1e-8)
    )
    return alpha


def _kmeans_select(features: torch.Tensor, n: int) -> List[int]:
    feats_np = features.detach().cpu().float().numpy()
    n_actual = min(n, feats_np.shape[0])
    km = KMeans(n_clusters=n_actual, n_init=10, random_state=0)
    km.fit(feats_np)
    cluster_idxs = km.labels_
    centers = km.cluster_centers_
    selected = []
    for c in range(n_actual):
        mask = cluster_idxs == c
        if not mask.any():
            continue
        cluster_feats = feats_np[mask]
        dists = ((cluster_feats - centers[c]) ** 2).sum(axis=1)
        local_best = int(dists.argmin())
        global_idx = int(mask.nonzero()[0][local_best])
        selected.append(global_idx)
    return selected


def _learn_alpha(
    ctx: QueryContext,
    ulb_embedding: torch.Tensor,
    pred_1: torch.Tensor,
    anchor_embed: torch.Tensor,
    alpha: torch.Tensor,
    alpha_cap: float,
    device: torch.device,
    n_iters: int,
    batch_size: int,
    clf_coef: float,
    l2_coef: float,
    lr: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    labels = pred_1.to(device)
    min_alpha = torch.ones_like(alpha)
    pred_changed = torch.zeros(labels.size(0), dtype=torch.bool)
    loss_func = torch.nn.CrossEntropyLoss(reduction="none")

    for i in range(n_iters):
        lr_i = lr if i < n_iters * 2 / 3 else lr / 10.0
        for b in range(math.ceil(alpha.size(0) / batch_size)):
            s = b * batch_size
            e = min((b + 1) * batch_size, alpha.size(0))

            l = alpha[s:e].clone().to(device).requires_grad_(True)
            opt = torch.optim.Adam([l], lr=lr_i)

            emb = ulb_embedding[s:e].to(device)
            anc = anchor_embed[s:e].to(device)
            mixed = (1.0 - l) * emb + l * anc

            out = ctx.forward_features(mixed)

            label_change = out.argmax(dim=1) != labels[s:e]
            pred_changed[s:e] |= label_change.detach().cpu()

            better = label_change & (
                l.norm(dim=1) < min_alpha[s:e].norm(dim=1).to(device)
            )
            if better.any():
                min_alpha[s:e][better.cpu()] = l[better].detach().cpu()

            clf_loss = loss_func(out, labels[s:e]) * -1.0
            l2_nrm = torch.norm(l, dim=1)
            loss = clf_coef * clf_loss + l2_coef * l2_nrm
            loss.sum().backward()
            opt.step()

            alpha[s:e] = _clamp_alpha(l.detach().cpu(), alpha_cap)

    return min_alpha, pred_changed


def _find_candidate_set_closed_form(
    ctx: QueryContext,
    lb_embedding: torch.Tensor,
    ulb_embedding: torch.Tensor,
    pred_1: torch.Tensor,
    ulb_probs: torch.Tensor,
    alpha_cap: float,
    labeled_labels: torch.Tensor,
    num_classes: int,
    device: torch.device,
    n_iters: int,
    batch_size: int,
    clf_coef: float,
    l2_coef: float,
    lr: float,
    use_iterative: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    unlabeled_size = ulb_embedding.size(0)
    embedding_size = ulb_embedding.size(1)

    min_alphas = torch.ones((unlabeled_size, embedding_size), dtype=torch.float)
    pred_change = torch.zeros(unlabeled_size, dtype=torch.bool)

    var_emb = ulb_embedding.to(device).clone().detach().requires_grad_(True)
    out = ctx.forward_features(var_emb)
    loss = F.cross_entropy(out, pred_1.to(device))
    grads = torch.autograd.grad(loss, var_emb)[0].detach().cpu()

    cf_alpha_cap = alpha_cap / math.sqrt(embedding_size)
    grads_dev = grads.to(device)

    for c in range(num_classes):
        class_mask = labeled_labels == c
        emb_c = lb_embedding[class_mask] if class_mask.any() else lb_embedding
        anchor_i = emb_c.mean(dim=0).view(1, -1).expand(unlabeled_size, -1)

        embed_i = anchor_i.to(device)
        ulb_dev = ulb_embedding.to(device)

        if use_iterative:
            alpha = _generate_alpha(unlabeled_size, embedding_size, alpha_cap)
            alpha, pc = _learn_alpha(
                ctx, ulb_embedding, pred_1, anchor_i, alpha,
                alpha_cap, device, n_iters, batch_size, clf_coef, l2_coef, lr,
            )
        else:
            alpha = _calculate_optimum_alpha(cf_alpha_cap, embed_i, ulb_dev, grads_dev)
            embedding_mix = (1.0 - alpha) * ulb_dev + alpha * embed_i
            out = ctx.forward_features(embedding_mix)
            pc = out.argmax(dim=1) != pred_1.to(device)
            alpha = alpha.cpu()

        alpha[~pc.cpu()] = 1.0
        pred_change[pc.cpu()] = True
        is_min = min_alphas.norm(dim=1) > alpha.norm(dim=1)
        min_alphas[is_min] = alpha[is_min]

    return pred_change, min_alphas


class ALFAMixStrategy(BaseStrategy):
    def _get_config(self, ctx: QueryContext) -> dict:
        al_cfg = ctx.cfg.get("active_learning", {})
        return {
            "alpha_cap": float(al_cfg.get("alfamix_alpha_cap", 0.05)),
            "use_iterative": bool(al_cfg.get("alfamix_use_iterative", False)),
            "n_iters": int(al_cfg.get("alfamix_n_iters", 50)),
            "iter_batch_size": int(al_cfg.get("alfamix_iter_batch_size", 1000)),
            "clf_coef": float(al_cfg.get("alfamix_clf_coef", 1.0)),
            "l2_coef": float(al_cfg.get("alfamix_l2_coef", 0.001)),
            "iter_lr": float(al_cfg.get("alfamix_iter_lr", 0.01)),
        }

    def _query(self, ctx: QueryContext) -> List[int]:
        cfg = self._get_config(ctx)
        device = ctx.device
        budget = min(ctx.budget, len(ctx.unlabeled_indices))
        num_classes = ctx.unlabeled_probs.shape[1]

        ulb_probs = ctx.unlabeled_probs.float().cpu()
        ulb_embedding = ctx.unlabeled_features.float().cpu()
        lb_embedding = ctx.labeled_features.float().cpu()
        labeled_labels = ctx.labeled_labels.cpu()

        pred_1 = ulb_probs.argmax(dim=1)
        unlabeled_size = ulb_embedding.size(0)
        embedding_size = ulb_embedding.size(1)

        logger.info(
            f"ALFAMix | unlabeled={unlabeled_size} labeled={lb_embedding.size(0)} "
            f"budget={budget} alpha_cap={cfg['alpha_cap']} "
            f"iterative={cfg['use_iterative']}"
        )

        min_alphas = torch.ones((unlabeled_size, embedding_size), dtype=torch.float)
        candidate = torch.zeros(unlabeled_size, dtype=torch.bool)

        alpha_cap = 0.0
        while alpha_cap < 1.0:
            alpha_cap += cfg["alpha_cap"]
            alpha_cap = min(alpha_cap, 1.0)

            tmp_pred_change, tmp_min_alphas = _find_candidate_set_closed_form(
                ctx=ctx,
                lb_embedding=lb_embedding,
                ulb_embedding=ulb_embedding,
                pred_1=pred_1,
                ulb_probs=ulb_probs,
                alpha_cap=alpha_cap,
                labeled_labels=labeled_labels,
                num_classes=num_classes,
                device=device,
                n_iters=cfg["n_iters"],
                batch_size=cfg["iter_batch_size"],
                clf_coef=cfg["clf_coef"],
                l2_coef=cfg["l2_coef"],
                lr=cfg["iter_lr"],
                use_iterative=cfg["use_iterative"],
            )

            is_changed = min_alphas.norm(dim=1) >= tmp_min_alphas.norm(dim=1)
            min_alphas[is_changed] = tmp_min_alphas[is_changed]
            candidate |= tmp_pred_change

            n_candidates = int(candidate.sum().item())
            logger.info(
                f"ALFAMix | alpha_cap={alpha_cap:.3f} candidates={n_candidates}"
            )

            if n_candidates >= budget:
                break

        n_candidates = int(candidate.sum().item())
        if n_candidates > 0:
            c_alpha = F.normalize(
                ulb_embedding[candidate].view(n_candidates, -1), p=2, dim=1
            )
            n_select = min(budget, n_candidates)
            chosen_in_candidate = _kmeans_select(c_alpha, n_select)
            candidate_global_indices = candidate.nonzero(as_tuple=True)[0].tolist()
            selected_local = [candidate_global_indices[i] for i in chosen_in_candidate]
        else:
            logger.info("ALFAMix | No candidates found — falling back to random sampling")
            import random as _random
            selected_local = _random.sample(range(unlabeled_size), budget)

        if len(selected_local) < budget:
            import random as _random
            labeled_set = set(selected_local)
            remaining = [i for i in range(unlabeled_size) if i not in labeled_set]
            selected_local += _random.sample(remaining, budget - len(selected_local))

        return [ctx.unlabeled_indices[i] for i in selected_local[:budget]]
