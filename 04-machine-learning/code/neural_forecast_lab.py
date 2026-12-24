"""Lesson 4.38: small neural forecasters against seasonal naive and boosting.

Tried on a CPU: `check`, and the generated lab. The electricity run has not been tried.

Usage, from the course folder (needs numpy, scikit-learn and torch):
  python code/neural_forecast_lab.py check
  python code/neural_forecast_lab.py                                   generated shops, about a minute or two
  python code/neural_forecast_lab.py --electricity data/LD2011_2014.txt
"""
import sys

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

SEASON, INPUT, HORIZON = 7, 56, 28
TEST_ORIGINS = 6                # non-overlapping, one every 28 days, at the end of the data


# ---------- 1. Data ----------
def make_shops(n_series, n_days=728, seed=0):
    """Invented shops: own size, weekday pattern and slow drift. A planned offer lifts sales, then they dip."""
    rng = np.random.default_rng(seed)
    shared_week = np.array([0.8, 0.8, 0.9, 1.0, 1.2, 1.5, 0.8])
    sales, plan = np.empty((n_series, n_days)), np.zeros((n_series, n_days))
    for i in range(n_series):
        for start in np.flatnonzero(rng.random(n_days) < 0.04):
            plan[i, start:start + 3] = 1                                     # an offer lasts three days
        after = np.maximum(np.append(0, plan[i, :-1]) - plan[i], 0)          # the day after an offer
        week = shared_week * np.exp(rng.normal(0, 0.1, SEASON))
        level = np.exp(rng.normal(4, 1) + np.cumsum(rng.normal(0, 0.01, n_days)))
        noise = np.exp(rng.normal(0, 0.1, n_days))
        sales[i] = level * week[np.arange(n_days) % SEASON] * (1 + 0.6 * plan[i] - 0.3 * after) * noise
    return sales, plan


def make_windows(sales, plan, cuts):
    """One row per series and cut. A cut is the first unknown day. The scale ends at the origin.

    Returns past (rows, INPUT), plan (rows, INPUT + HORIZON), target (rows, HORIZON), base (rows, 1).
    """
    past = np.concatenate([sales[:, c - INPUT:c] for c in cuts])
    offers = np.concatenate([plan[:, c - INPUT:c + HORIZON] for c in cuts])
    target = np.concatenate([sales[:, c:c + HORIZON] for c in cuts])
    base = past[:, -28:].mean(axis=1, keepdims=True)
    return past / base, offers, target / base, base


# ---------- 2. Three networks ----------
class Linear(nn.Module):
    """One weight from every input to every day ahead."""
    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.layer = nn.Linear(n_inputs, n_outputs)

    def forward(self, past, plan):
        return self.layer(torch.cat([past, plan], dim=1))


class Blocks(nn.Module):
    """The N-BEATS idea: each block explains part of the past, and the next one gets what is left."""
    def __init__(self, n_plan, n_outputs, n_blocks=3, width=128):
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(INPUT + n_plan, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                          nn.Linear(width, INPUT + n_outputs))
            for _ in range(n_blocks))

    def forward(self, past, plan):
        rest, forecast = past, 0
        for block in self.blocks:
            out = block(torch.cat([rest, plan], dim=1))
            rest = rest - out[:, :INPUT]
            forecast = forecast + out[:, INPUT:]
        return forecast


class Patches(nn.Module):
    """The PatchTST idea: one token per week, then a small transformer encoder."""
    def __init__(self, n_plan, n_outputs, dim=32):
        super().__init__()
        n_patches = INPUT // SEASON
        self.embed = nn.Linear(SEASON, dim)
        self.position = nn.Parameter(torch.zeros(n_patches, dim))
        layer = nn.TransformerEncoderLayer(dim, nhead=4, dim_feedforward=64, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(n_patches * dim + n_plan, n_outputs)

    def forward(self, past, plan):
        tokens = self.embed(past.unflatten(1, (-1, SEASON))) + self.position
        return self.head(torch.cat([self.encoder(tokens).flatten(1), plan], dim=1))


# ---------- 3. Training ----------
def quantile_loss(target, forecast, levels):
    """target (rows, days), forecast (rows, days, levels). The loss of lesson 4.25, averaged."""
    gap = target.unsqueeze(-1) - forecast
    return torch.maximum(levels * gap, (levels - 1) * gap).mean()


def fit_and_predict(kind, train, test, use_plan=True, levels=(0.5,), seeds=(0, 1, 2), steps=600):
    """Train once per seed, take the median forecast. Returns (rows, days, levels) on the ratio scale."""
    past, plan, target = (torch.tensor(part, dtype=torch.float32) for part in train[:3])
    new_past, new_plan = (torch.tensor(part, dtype=torch.float32) for part in test[:2])
    if not use_plan:
        plan, new_plan = plan[:, :0], new_plan[:, :0]
    levels = torch.tensor(levels, dtype=torch.float32)
    n_outputs, results = HORIZON * len(levels), []
    for seed in seeds:
        torch.manual_seed(seed)
        if kind == "linear":
            model = Linear(INPUT + plan.shape[1], n_outputs)
        else:
            model = {"blocks": Blocks, "patches": Patches}[kind](plan.shape[1], n_outputs)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
        for _ in range(steps):
            rows = torch.randint(len(past), (256,))
            forecast = model(past[rows], plan[rows]).unflatten(1, (HORIZON, -1))
            loss = quantile_loss(target[rows], forecast, levels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            results.append(model(new_past, new_plan).unflatten(1, (HORIZON, -1)).numpy())
    return np.median(results, axis=0)


# ---------- 4. The rival: one shared boosting model ----------
def boosting_table(past, plan, use_plan):
    """One row per window and day ahead: four same weekdays, last week's mean, the step, and the plan."""
    rows = []
    for step in range(HORIZON):
        same_day = [INPUT - SEASON * k + step % SEASON for k in (1, 2, 3, 4)]
        columns = [past[:, same_day], past[:, -7:].mean(axis=1, keepdims=True), np.full((len(past), 1), step)]
        if use_plan:
            day = INPUT + step
            columns += [plan[:, same_day], plan[:, [d - 1 for d in same_day]], plan[:, [day - 1, day]]]
        rows.append(np.hstack(columns))
    return np.stack(rows, axis=1)                                            # (windows, days, columns)


def boosting_forecast(train, test, use_plan=True):
    X, X_new = boosting_table(*train[:2], use_plan), boosting_table(*test[:2], use_plan)
    model = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05, max_iter=200,
                                          max_leaf_nodes=16, early_stopping=False, random_state=0)
    model.fit(X.reshape(-1, X.shape[2]), train[2].ravel())
    return model.predict(X_new.reshape(-1, X.shape[2])).reshape(-1, HORIZON)


# ---------- 5. The comparison ----------
def compare(sales, plan, with_plan=True):
    """Train once before the first test day, forecast from six later origins, report the scaled error."""
    from cross_validation_lab import paired_range

    n_series, n_days = sales.shape
    first_test = n_days - TEST_ORIGINS * HORIZON
    train = make_windows(sales, plan, range(INPUT, first_test - HORIZON + 1, 3))
    cuts = range(first_test, n_days, HORIZON)
    test = make_windows(sales, plan, cuts)
    known = sales[:, :first_test]
    scale = np.tile(np.abs(known[:, SEASON:] - known[:, :-SEASON]).mean(axis=1), len(cuts))[:, None]
    groups = np.repeat(np.arange(len(cuts)), n_series)
    print(f"\n{n_series} series, {len(train[0])} training windows, {len(cuts)} test origins")

    forecasts = {"seasonal naive": np.tile(test[0][:, -SEASON:], HORIZON // SEASON)}
    for use_plan in (False, True) if with_plan else (False,):
        note = " + plan" if use_plan else ""
        forecasts["boosting" + note] = boosting_forecast(train, test, use_plan)
        for kind in ("linear", "blocks", "patches"):
            forecasts[kind + note] = fit_and_predict(kind, train, test, use_plan)[:, :, 0]
    losses = {name: (np.abs(f - test[2]) * test[3] / scale).mean(axis=1) for name, f in forecasts.items()}
    rival = "boosting + plan" if with_plan else "boosting"
    print(f"{'method':<18}{'MASE':>7}   minus naive, 95% range    minus {rival}, 95% range")
    for name, loss in losses.items():
        a, b = (paired_range(losses[old], loss, groups=groups) for old in ("seasonal naive", rival))
        print(f"{name:<18}{loss.mean():7.3f}   {a[1]:7.3f} to {a[2]:6.3f}          {b[1]:7.3f} to {b[2]:6.3f}")


def check():
    past = np.array([12, 9, 14, 11])
    line, pattern = np.array([10, 11, 12, 13]), np.array([2, -2, 2, -2])
    assert (past - line - pattern == 0).all()
    assert list(np.array([14, 15]) + np.array([2, -2])) == [16, 13]
    levels = torch.tensor([0.1, 0.5, 0.9])
    assert abs(quantile_loss(torch.tensor([[50.0]]), torch.tensor([[[40.0, 46.0, 60.0]]]), levels) * 3 - 4) < 1e-5
    sales, plan = make_shops(2, n_days=200)
    changed = sales.copy()
    changed[:, 100:] *= 9                                                   # change every day after the cut
    a, b = make_windows(sales, plan, [100]), make_windows(changed, plan, [100])
    assert (a[0] == b[0]).all() and (a[3] == b[3]).all() and not (a[2] == b[2]).all()
    print("hand sums agree, and nothing after the cut reaches the inputs")


if __name__ == "__main__":
    if "check" in sys.argv:
        check()
    elif "--electricity" in sys.argv:
        from lag_model_lab import load_clients

        kwh = load_clients(sys.argv[-1]).to_numpy().T
        compare(kwh, np.zeros_like(kwh), with_plan=False)
    else:
        for n in (3, 60):
            compare(*make_shops(n))
