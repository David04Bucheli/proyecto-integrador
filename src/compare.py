import re
import unicodedata
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score

from . import config

LABELS = list(range(config.NUM_CLASSES))


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0))


def paired_bootstrap(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                     n_boot: int = 2000, seed: int = config.SEED) -> Dict[str, float]:
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas_f1 = np.empty(n_boot)
    deltas_acc = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas_f1[b] = macro_f1(y_true[idx], pred_a[idx]) - macro_f1(y_true[idx], pred_b[idx])
        deltas_acc[b] = (pred_a[idx] == y_true[idx]).mean() - (pred_b[idx] == y_true[idx]).mean()
    return {
        "delta_macro_f1": macro_f1(y_true, pred_a) - macro_f1(y_true, pred_b),
        "ci95_macro_f1": (float(np.percentile(deltas_f1, 2.5)), float(np.percentile(deltas_f1, 97.5))),
        "p_a_better_macro_f1": float((deltas_f1 > 0).mean()),
        "delta_accuracy": float((pred_a == y_true).mean() - (pred_b == y_true).mean()),
        "ci95_accuracy": (float(np.percentile(deltas_acc, 2.5)), float(np.percentile(deltas_acc, 97.5))),
    }


def bootstrap_table(y_true: np.ndarray, preds: Dict[str, np.ndarray], reference: str,
                    n_boot: int = 2000, seed: int = config.SEED) -> pd.DataFrame:
    rows = {}
    for name, pred in preds.items():
        if name == reference:
            continue
        r = paired_bootstrap(y_true, pred, preds[reference], n_boot=n_boot, seed=seed)
        rows[name] = {
            "Δ macro-F1": round(r["delta_macro_f1"], 4),
            "IC95 inf": round(r["ci95_macro_f1"][0], 4),
            "IC95 sup": round(r["ci95_macro_f1"][1], 4),
            "P(mejor)": round(r["p_a_better_macro_f1"], 3),
            "Δ exactitud": round(r["delta_accuracy"], 4),
        }
    return pd.DataFrame(rows).T


def results_table(entries: Dict[str, Dict]) -> pd.DataFrame:
    rows = {}
    for name, e in entries.items():
        row = {}
        for split in ("validation", "test"):
            if split in e:
                y_true, y_pred = e[split]["y_true"], e[split]["y_pred"]
                row[f"exactitud ({split})"] = accuracy_score(y_true, y_pred)
                row[f"macro-F1 ({split})"] = macro_f1(y_true, y_pred)
        for k in ("parametros_entrenables", "segundos_entrenamiento"):
            if k in e:
                row[k] = e[k]
        rows[name] = row
    return pd.DataFrame(rows).T


def plot_strategy_bars(table: pd.DataFrame, column: str = "macro-F1 (test)", path: Optional[str] = None,
                       title: str = ""):
    import matplotlib.pyplot as plt
    data = table[column].sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(data) + 1.2))
    ax.barh(data.index, data.values, color="#4C72B0")
    for i, v in enumerate(data.values):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=9)
    lo = max(0.0, float(data.min()) - 0.1)
    ax.set_xlim(lo, min(1.0, float(data.max()) + 0.05))
    ax.set_xlabel(column)
    ax.set_title(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def slug(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", ascii_text).strip("_")


# ---------------- pruebas de hipótesis (E4)

#mismo macro-F1 que macro_f1() pero con numpy, porque la permutación lo calcula miles de veces y sklearn es lento.
#una predicción -1 (abstención de la votación) cuenta como error, igual que en sklearn con labels=LABELS
def fast_macro_f1(y_true, y_pred, n_classes: int = config.NUM_CLASSES) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    p = np.where((p >= 0) & (p < n_classes), p, n_classes)
    cm = np.bincount(y * (n_classes + 1) + p, minlength=n_classes * (n_classes + 1)).reshape(n_classes, n_classes + 1)
    tp = np.diag(cm[:, :n_classes]).astype(float)
    fp = cm[:, :n_classes].sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    return float(f1.mean())


#prueba de permutación pareada para la diferencia de macro-F1 (A - B) sobre los mismos objetos.
#H0: los dos métodos son intercambiables. Si eso fuera cierto daría igual cuál predicción le asigno a A y cuál a B,
#así que las intercambio al azar objeto por objeto y cuento cuántas veces sale una diferencia tan grande como la real
def permutation_test(y_true, pred_a, pred_b, n_perm: int = 10000, seed: int = config.SEED) -> Dict[str, float]:
    y, a, b = (np.asarray(v) for v in (y_true, pred_a, pred_b))
    observed = fast_macro_f1(y, a) - fast_macro_f1(y, b)
    rng = np.random.default_rng(seed)
    differ = a != b   # donde predicen lo mismo el intercambio no cambia nada
    count = 0
    for _ in range(n_perm):
        swap = differ & (rng.random(len(y)) < 0.5)
        delta = fast_macro_f1(y, np.where(swap, b, a)) - fast_macro_f1(y, np.where(swap, a, b))
        if abs(delta) >= abs(observed) - 1e-12:
            count += 1
    # el +1 es para no reportar p = 0 con un número finito de permutaciones
    return {"delta_macro_f1": observed, "p_value": (count + 1) / (n_perm + 1), "n_perm": n_perm}


#t de student pareada sobre las diferencias por semilla. H0: la diferencia media es 0
def paired_t(deltas) -> Dict[str, float]:
    d = np.asarray(deltas, dtype=float)
    n = len(d)
    if n < 2:
        return {"n": n, "mean": float(d.mean()) if n else float("nan"), "sd": float("nan"),
                "ci95": (float("nan"), float("nan")), "t": float("nan"), "p_value": float("nan")}
    sd = float(d.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    if sd > 0:
        t = float(d.mean() / (sd / np.sqrt(n)))
        p = float(2 * stats.t.sf(abs(t), n - 1))
    else:
        # todas las semillas dieron exactamente la misma diferencia
        t, p = (float("inf"), 0.0) if d.mean() != 0 else (0.0, 1.0)
    return {"n": n, "mean": float(d.mean()), "sd": sd, "ci95": (float(d.mean()) - half, float(d.mean()) + half),
            "t": t, "p_value": p}


#corrección de holm-bonferroni: al comparar varios pares a la vez alguno puede salir significativo por suerte
def holm(p_values: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out