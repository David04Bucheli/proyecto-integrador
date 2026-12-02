# -*- coding: utf-8 -*-
"""E4: repetir toda la comparación con varias semillas de entrenamiento.

la partición de datos NO cambia (siempre sub50_42, la misma con la que se preentrenó AstroM3-CLIP), así la auditoría
de fuga sigue valiendo y todas las estrategias se evalúan sobre los mismos 1111 objetos de prueba. Lo que cambia entre
semillas es la inicialización de los pesos, el orden de los lotes, el dropout y los recortes aleatorios de AstroM3.

cada semilla se guarda en su propio json, si colab se cae se vuelve a correr y solo calcula las que faltan.
"""
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import compare, concat, config, datasets, embeddings, engine, fusion, models, runs, transfer

SEEDS = (42, 43, 44, 45, 46)
NAMES = ("fotometria", "espectros", "metadatos")
SPLITS = ("train", "validation", "test")
EVAL = ("validation", "test")
FWD = {"fotometria": engine.forward_fn_photometry,
       "espectros": engine.forward_fn_spectra,
       "metadatos": engine.forward_fn_metadata}
CORE_CHANNELS = 3   # tiempo, flujo y error (sin los 6 descriptores precalculados)

# nombres de las estrategias, son los que salen en las tablas
S_PHOT, S_SPEC, S_META = "GRU (fotometría)", "CNN 1D (espectros)", "MLP (metadatos)"
S_CORE = "GRU (fotometría, canales 0-2)"
S_VOTE = "Votación 2 de 3"
S_SOFT = "Voto suave"
S_CONCAT = "Concatenación + MLP"
S_FROZEN = "AstroM3-CLIP congelado + MLP"
S_FT = "AstroM3-CLIP ajuste fino"
UNIMODAL = {"fotometria": S_PHOT, "espectros": S_SPEC, "metadatos": S_META}
ORDER = (S_PHOT, S_SPEC, S_META, S_CORE, S_VOTE, S_SOFT, S_CONCAT, S_FROZEN, S_FT)


def set_seed(seed: int) -> None:
    # CUBLAS_WORKSPACE_CONFIG solo sirve si está antes de que se inicialice cuda, el notebook lo pone en la primera celda
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only porque la GRU empaquetada no tiene versión determinista en gpu, solo avisa
    torch.use_deterministic_algorithms(True, warn_only=True)


def forward_fn_core(model, batch):
    logits, _ = model(batch["photometry"][..., :CORE_CHANNELS], batch["photometry_lengths"])
    return logits, batch["label"]


def train_loader(cache: Dict, seed: int, batch_size: int = config.BATCH_SIZE) -> DataLoader:
    # loader nuevo por modelo para que todos vean los lotes en el mismo orden dentro de una semilla
    return DataLoader(cache["train"], batch_size=batch_size, shuffle=True,
                      collate_fn=datasets.collate_multimodal, generator=torch.Generator().manual_seed(seed))


def eval_loaders(cache: Dict, batch_size: int = 256) -> Dict[str, DataLoader]:
    return {s: DataLoader(cache[s], batch_size=batch_size, shuffle=False, collate_fn=datasets.collate_multimodal)
            for s in SPLITS}


def build_unimodal(name: str, sample: Dict) -> models.UnimodalClassifier:
    if name == "fotometria":
        enc = models.PhotometryGRUEncoder(input_dim=sample["photometry"].shape[1])
    elif name == "espectros":
        enc = models.SpectraCNNEncoder(in_channels=sample["spectra"].shape[0])
    else:
        enc = models.MetadataMLPEncoder(input_dim=sample["metadata"].shape[0])
    return models.UnimodalClassifier(enc)


def _to_json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer, np.floating, np.bool_)):
        return o.item()
    raise TypeError(f"no se puede guardar {type(o)} en json")


def save_seed(path, result: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, default=_to_json)
    tmp.replace(path)   # así nunca queda un json a medias si se corta la sesión


def load_seed(path) -> Dict:
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    r["y_true"] = {s: np.asarray(v) for s, v in r["y_true"].items()}
    r["preds"] = {n: {s: np.asarray(v) for s, v in p.items()} for n, p in r["preds"].items()}
    return r


def run_seed(seed: int, cache: Dict, device: str, out_dir, run_core: bool = True, run_clip: bool = True,
             clip_source: str = config.CLIP_MODEL_NAME, astrom3_root=transfer.ASTROM3_DIR,
             unimodal_epochs: int = config.NUM_EPOCHS, head_grid: Optional[Dict] = None,
             head_kwargs: Optional[Dict] = None, finetune_hp: Optional[Dict] = None, verbose: bool = False) -> Dict:
    """Entrena y evalúa todas las estrategias con una semilla.

    cache = {"train", "validation", "test"} con transfer.CachedSplit (los datos ya como tensores, es mucho más
    rápido que leer el dataset de hugging face en cada época).
    """
    path = Path(out_dir) / f"seed_{seed}.json"
    if path.exists():
        print(f"Semilla {seed}: ya estaba calculada, se carga de {path}")
        return load_seed(path)

    head_kwargs = dict(head_kwargs or {})
    t_start = time.time()
    loaders = eval_loaders(cache)
    sample = cache["train"][0]
    preds, probs, emb, info, histories = {}, {}, {}, {}, {}

    # 1) unimodales, mismo protocolo que en E2/E3 (se usa el modelo de la última época)
    for name in NAMES:
        set_seed(seed)
        model = build_unimodal(name, sample)
        fr = runs.fit_with_checkpoints(model, train_loader(cache, seed), loaders["validation"], FWD[name],
                                       device=device, num_epochs=unimodal_epochs,
                                       class_names=config.CLASS_NAMES, verbose=verbose)
        out = {s: runs.predict_proba(model, loaders[s], device, FWD[name]) for s in EVAL}
        probs[name] = {s: out[s]["probs"] for s in EVAL}
        preds[UNIMODAL[name]] = {s: out[s]["y_pred"] for s in EVAL}
        emb[name] = {s: embeddings.extract_embeddings(model, loaders[s], device, FWD[name]) for s in SPLITS}
        info[UNIMODAL[name]] = {"n_parameters": fr["n_parameters"], "train_seconds": fr["train_seconds"]}
        histories[UNIMODAL[name]] = fr["history"]
        if name == "fotometria":
            y_true = {s: out[s]["y_true"] for s in EVAL}
        else:
            for s in EVAL:
                fusion.check_alignment([y_true[s], out[s]["y_true"]])

    # 2) votación 2 de 3, la regla de desempate se elige en validación igual que antes
    priority = fusion.rank_by_validation(
        {n: compare.macro_f1(y_true["validation"], preds[UNIMODAL[n]]["validation"]) for n in NAMES})

    def vote(split, rule):
        return fusion.hard_vote({n: preds[UNIMODAL[n]][split] for n in NAMES}, tie_break=rule,
                                priority=priority, probs={n: probs[n][split] for n in NAMES})

    val_by_rule = {r: compare.macro_f1(y_true["validation"], vote("validation", r)["y_pred"]) for r in fusion.TIE_BREAKS}
    rule = max(val_by_rule, key=val_by_rule.get)
    votes = {s: vote(s, rule) for s in EVAL}
    preds[S_VOTE] = {s: votes[s]["y_pred"] for s in EVAL}
    info[S_VOTE] = {"n_parameters": 0, "tie_break": rule, "val_macro_f1_by_rule": val_by_rule,
                    "agreement_test": fusion.agreement_analysis(
                        y_true["test"], {n: preds[UNIMODAL[n]]["test"] for n in NAMES}, votes["test"])}
    preds[S_SOFT] = {s: fusion.soft_vote({n: probs[n][s] for n in NAMES}) for s in EVAL}
    info[S_SOFT] = {"n_parameters": 0}

    # 3) concatenación de los tres embeddings (192) + cabeza MLP elegida en validación
    X = {s: embeddings.concatenate_modalities(*(emb[n][s]["embeddings"] for n in NAMES),
                                              emb["fotometria"][s]["labels"]) for s in SPLITS}
    for s in EVAL:
        assert np.array_equal(X[s]["labels"], y_true[s])
    gs = concat.grid_search(X["train"]["embeddings"], X["train"]["labels"], X["validation"]["embeddings"],
                            X["validation"]["labels"], grid=head_grid, device=device, seed=seed,
                            verbose=False, **head_kwargs)
    best = gs["best"]
    preds[S_CONCAT] = {s: concat.predict_proba_head(best, X[s]["embeddings"], device=device)["y_pred"] for s in EVAL}
    info[S_CONCAT] = {"n_parameters": best["n_parameters"], "train_seconds": best["train_seconds"],
                      "params": best["params"], "best_epoch": best["best_epoch"]}

    # 4) ablación: la misma GRU solo con tiempo, flujo y error
    if run_core:
        set_seed(seed)
        core = models.UnimodalClassifier(models.PhotometryGRUEncoder(input_dim=CORE_CHANNELS))
        fr = runs.fit_with_checkpoints(core, train_loader(cache, seed), loaders["validation"], forward_fn_core,
                                       device=device, num_epochs=unimodal_epochs,
                                       class_names=config.CLASS_NAMES, verbose=verbose)
        preds[S_CORE] = {s: runs.predict_proba(core, loaders[s], device, forward_fn_core)["y_pred"] for s in EVAL}
        info[S_CORE] = {"n_parameters": fr["n_parameters"], "train_seconds": fr["train_seconds"]}

    # 5) AstroM3-CLIP: congelado + MLP y ajuste fino completo
    if run_clip:
        set_seed(seed)
        enc, _ = transfer.load_clip_encoder(clip_source, astrom3_root)
        clip_loaders = {s: transfer.make_clip_loader(cache[s], train=False, batch_size=256, seed=seed) for s in SPLITS}
        t0 = time.time()
        ce = {s: transfer.extract_clip_embeddings(enc, clip_loaders[s], device) for s in SPLITS}
        extract_seconds = time.time() - t0
        del enc
        Xf = {}
        for s in SPLITS:
            assert np.array_equal(ce[s]["labels"], X[s]["labels"])
            Xf[s] = np.concatenate([ce[s][n] for n in NAMES], axis=1)
        gsf = concat.grid_search(Xf["train"], X["train"]["labels"], Xf["validation"], X["validation"]["labels"],
                                 grid=head_grid, device=device, seed=seed, verbose=False, **head_kwargs)
        fb = gsf["best"]
        preds[S_FROZEN] = {s: concat.predict_proba_head(fb, Xf[s], device=device)["y_pred"] for s in EVAL}
        info[S_FROZEN] = {"n_parameters": fb["n_parameters"], "train_seconds": fb["train_seconds"] + extract_seconds,
                          "params": fb["params"], "best_epoch": fb["best_epoch"]}

        hp = dict(finetune_hp or transfer.FINETUNE_HP)
        set_seed(seed)
        ft_model, _ = transfer.build_finetune_model(clip_source, astrom3_root, hp=hp)
        ft = transfer.finetune(ft_model, transfer.make_clip_loader(cache["train"], train=True,
                                                                   batch_size=hp["batch_size"], seed=seed),
                               clip_loaders["validation"], device, hp=hp, class_names=config.CLASS_NAMES,
                               verbose=verbose)
        preds[S_FT] = {s: runs.predict_proba(ft_model, clip_loaders[s], device, transfer.forward_fn_clip)["y_pred"]
                       for s in EVAL}
        info[S_FT] = {"n_parameters": ft["n_parameters"], "train_seconds": ft["train_seconds"],
                      "best_epoch": ft["best_epoch"], "stopped_epoch": ft["stopped_epoch"]}
        histories[S_FT] = ft["history"]
        del ft_model
        if device == "cuda":
            torch.cuda.empty_cache()

    result = {"seed": seed, "y_true": y_true, "preds": preds, "info": info, "histories": histories,
              "seconds": time.time() - t_start, "device": device,
              "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None, "torch": torch.__version__}
    save_seed(path, result)
    print(f"Semilla {seed}: lista en {result['seconds']:.0f} s")
    return load_seed(path)


# ---------------- juntar las semillas

def per_seed_metrics(results: Sequence[Dict], split: str = "test") -> pd.DataFrame:
    rows = []
    for r in results:
        y = np.asarray(r["y_true"][split])
        for name, p in r["preds"].items():
            p = np.asarray(p[split])
            rows.append({"semilla": r["seed"], "estrategia": name,
                         "exactitud": float((p == y).mean()), "macro_f1": compare.macro_f1(y, p)})
    return pd.DataFrame(rows)


def _ordered(index) -> List[str]:
    known = [n for n in ORDER if n in index]
    return known + [n for n in index if n not in known]


#media ± desviación estándar entre semillas (ddof=1). Las columnas con _ son los números sueltos para graficar
def mean_std_table(results: Sequence[Dict], splits: Sequence[str] = EVAL, decimals: int = 3) -> pd.DataFrame:
    cols = {}
    for split in splits:
        g = per_seed_metrics(results, split).groupby("estrategia")[["exactitud", "macro_f1"]].agg(["mean", "std"])
        for metric, label in (("exactitud", "exactitud"), ("macro_f1", "F1 macro")):
            cols[f"{label} ({split})"] = {
                n: f"{g.loc[n, (metric, 'mean')]:.{decimals}f} ± {g.loc[n, (metric, 'std')]:.{decimals}f}"
                for n in g.index}
            cols[f"_{metric}_{split}_media"] = g[(metric, "mean")]
            cols[f"_{metric}_{split}_desv"] = g[(metric, "std")]
    table = pd.DataFrame(cols)
    params = {n: next((r["info"][n]["n_parameters"] for r in results if n in r["info"]), np.nan) for n in table.index}
    table.insert(0, "parámetros entrenables", pd.Series(params))
    table.insert(1, "semillas", per_seed_metrics(results, splits[-1]).groupby("estrategia").size())
    return table.loc[_ordered(table.index)]


def seed_deltas(results: Sequence[Dict], a: str, b: str, split: str = "test") -> np.ndarray:
    return np.array([compare.macro_f1(r["y_true"][split], r["preds"][a][split])
                     - compare.macro_f1(r["y_true"][split], r["preds"][b][split]) for r in results])


def difference_table(results: Sequence[Dict], pairs: Sequence[Tuple[str, str]], split: str = "test",
                     n_boot: int = 2000, n_perm: int = 10000, alpha: float = 0.05) -> pd.DataFrame:
    """Diferencia de macro-F1 (a - b) para cada par, vista de dos formas:

    - entre semillas (ruido del entrenamiento): media, desviación, IC 95 % y t pareada, con Holm porque se
      comparan varios pares a la vez.
    - dentro de cada semilla (ruido de qué objetos quedaron en prueba): permutación pareada y bootstrap.

    "diferencia mínima sostenible" = la mayor semiamplitud entre el IC de las semillas y el IC bootstrap. Si la
    diferencia es más chica que eso no se puede decir que un método le gana al otro.
    Solo se marca "diferencia sostenida" si p de Holm < alpha y la permutación sale < alpha en la mayoría de semillas.
    """
    rows, p_t = {}, {}
    for a, b in pairs:
        key = f"{a}  vs  {b}"
        d = seed_deltas(results, a, b, split)
        t = compare.paired_t(d)
        p_t[key] = t["p_value"]
        perm, halves = [], []
        for r in results:
            y, pa, pb = r["y_true"][split], r["preds"][a][split], r["preds"][b][split]
            perm.append(compare.permutation_test(y, pa, pb, n_perm=n_perm, seed=r["seed"])["p_value"])
            lo, hi = compare.paired_bootstrap(y, pa, pb, n_boot=n_boot, seed=r["seed"])["ci95_macro_f1"]
            halves.append((hi - lo) / 2)
        perm = np.array(perm)
        boot_half = float(np.mean(halves))
        seed_half = (t["ci95"][1] - t["ci95"][0]) / 2
        rows[key] = {
            "Δ F1 macro (media)": t["mean"],
            "desv. entre semillas": t["sd"],
            "IC95 semillas inf": t["ci95"][0],
            "IC95 semillas sup": t["ci95"][1],
            "semillas con a > b": f"{int((d > 0).sum())}/{len(d)}",
            "p t pareada": t["p_value"],
            "p permutación (mediana)": float(np.median(perm)),
            "semillas con p perm. < 0.05": f"{int((perm < alpha).sum())}/{len(perm)}",
            "semiamplitud IC bootstrap": boot_half,
            "diferencia mínima sostenible": float(np.nanmax([seed_half, boot_half])),
            "_perm_ok": bool((perm < alpha).sum() > len(perm) / 2),
        }
    valid = {k: v for k, v in p_t.items() if not np.isnan(v)}
    adjusted = compare.holm(valid) if valid else {}
    for key, row in rows.items():
        row["p t (Holm)"] = adjusted.get(key, float("nan"))
        perm_ok = row.pop("_perm_ok")
        row["veredicto"] = "diferencia sostenida" if row["p t (Holm)"] < alpha and perm_ok else "no concluyente"
    table = pd.DataFrame(rows).T
    num = [c for c in table.columns if c not in ("semillas con a > b", "semillas con p perm. < 0.05", "veredicto")]
    table[num] = table[num].astype(float).round(4)
    return table


def plot_mean_std(table: pd.DataFrame, split: str = "test", path: Optional[str] = None, title: str = ""):
    import matplotlib.pyplot as plt
    mean = table[f"_macro_f1_{split}_media"].astype(float)
    std = table[f"_macro_f1_{split}_desv"].astype(float)
    order = mean.sort_values().index
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(order) + 1.2))
    ax.barh(order, mean[order], xerr=std[order], color="#4C72B0", capsize=3)
    for i, n in enumerate(order):
        ax.text(mean[n] + std[n] + 0.004, i, f"{mean[n]:.3f} ± {std[n]:.3f}", va="center", fontsize=8)
    ax.set_xlim(max(0.0, float(mean.min()) - 0.1), min(1.0, float((mean + std).max()) + 0.08))
    ax.set_xlabel(f"F1 macro ({split}), media ± desviación entre semillas")
    ax.set_title(title)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig
