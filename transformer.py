"""Cross-asset attention and forward-only allocation of daily portfolio weights."""
from copy import deepcopy
import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from portfolio import backtest_returns, performance


def signal_window(values, target, window):
    """Use closes through t-2 so weights can be in place at the close of t-1."""
    return values[target - window - 1:target - 1].T


class ReturnWindows:
    def __init__(self, assets, rf, targets, window):
        self.values = torch.tensor(assets.to_numpy(), dtype=torch.float32)
        self.rates = torch.tensor(rf.to_numpy(), dtype=torch.float32)
        self.targets = targets
        self.window = window

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        t = self.targets[index]
        return signal_window(self.values, t, self.window), self.values[t], self.rates[t]


class PortfolioTransformer(nn.Module):
    """One token per asset. The same encoder and allocation head serve every asset."""
    def __init__(self, window, width=32):
        super().__init__()
        self.project = nn.Linear(window, width)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, 2, 2 * width, dropout=.2, batch_first=True)
            for _ in range(2)
        ])
        self.allocate = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    @torch.inference_mode()
    def attention_map(self, history):
        """Return last-layer attention averaged over heads for a single decision."""
        self.eval()
        tokens = self.project(history.unsqueeze(0)) * math.sqrt(self.project.out_features)
        for block in self.blocks[:-1]:
            tokens = block(tokens)
        _, attention = self.blocks[-1].self_attn(tokens, tokens, tokens, need_weights=True)
        return attention[0]

    def forward(self, history):
        encoded = self.project(history) * math.sqrt(self.project.out_features)
        for block in self.blocks:
            encoded = block(encoded)
        return self.allocate(encoded).squeeze(-1).softmax(dim=-1)


@torch.inference_mode()
def predict_weights(model, assets, targets, window=252, batch=32):
    model.eval()
    values = torch.tensor(assets.to_numpy(), dtype=torch.float32)
    predictions = []
    for start in range(0, len(targets), batch):
        history = torch.stack([signal_window(values, t, window) for t in targets[start:start+batch]])
        predictions.append(model(history).numpy())
    return pd.DataFrame(np.concatenate(predictions), index=assets.index[targets], columns=assets.columns)


def fit_transformer(assets, rf, train, valid, window=252, epochs=12, batch=32, seed=42, objective="sharpe"):
    """Train on chronological mini-batches and retain the highest validation Sharpe."""
    if epochs < 1 or batch < 2 or objective not in {"sharpe", "cvar"}:
        raise ValueError("Use a positive epoch count, batch >= 2 and a supported objective.")
    torch.manual_seed(seed)
    model = PortfolioTransformer(window)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    samples = ReturnWindows(assets, rf, train, window)
    groups = np.array_split(np.arange(len(train)), min(math.ceil(len(train) / batch), len(train) // 2))
    best_score = -np.inf
    best_state = None
    log = []
    for epoch in range(1, epochs + 1):
        model.train()
        for encoder in (model.project, model.blocks):
            encoder.requires_grad_(epoch > min(2, epochs - 1))
        previous = None
        for group in groups:
            x, y, rate = (torch.stack(items) for items in zip(*(samples[i] for i in group)))
            weights = model(x)
            excess = (weights * y).sum(dim=1) - rate
            if objective == "sharpe":
                score = math.sqrt(252) * excess.mean() / excess.std().clamp_min(1e-6)
            else:
                score = excess.sort().values[:max(1, math.ceil(.05 * len(group)))].mean()
            sequence = torch.cat([previous, weights]) if previous is not None else weights
            change = .5 * sequence.diff(dim=0).abs().sum(dim=1).mean()
            entropy = -(weights * weights.clamp_min(1e-12).log()).sum(dim=1).mean()
            loss = -score + .05 * change - .01 * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            previous = weights[-1:].detach()
        allocation = predict_weights(model, assets, valid, window, batch)
        returns = backtest_returns(assets.iloc[valid], allocation)
        metric = performance(returns, rf.iloc[valid])["Annualized Sharpe"]
        log.append({"epoch": epoch, "validation_sharpe": metric})
        if np.isfinite(metric) and metric > best_score:
            best_score = metric
            best_state = deepcopy(model.state_dict())
    if best_state is None:
        raise ValueError("Validation Sharpe is undefined for all epochs. Check the validation data.")
    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(log).set_index("epoch")
