# -*- coding: utf-8 -*-
"""Pruebas de src/combos.py (combinaciones de modalidades, coseno y consultas a CLIP) con datos sintéticos.
Necesita internet para clonar el código de AstroM3, igual que test_entregable3.py.

Ejecutar desde la raíz del repositorio:
    python tests/test_combos.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src import combos, compare, config, multiseed, transfer

rng = np.random.RandomState(config.SEED)
OK = True


def check(name, cond):
    global OK
    print(f"  [{'OK' if cond else 'FALLA'}] {name}")
    OK &= bool(cond)


class FakeHF:
    def __init__(self, n, min_len=40, max_len=260):
        self.rows = []
        for i in range(n):
            T = int(rng.randint(min_len, max_len))
            self.rows.append({"photometry": rng.randn(T, 9).tolist(), "spectra": rng.randn(3, 2575).tolist(),
                              "metadata": rng.randn(34).tolist(), "label": int(i % config.NUM_CLASSES)})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        return self.rows[k] if isinstance(k, int) else [r[k] for r in self.rows]

    def __iter__(self):
        return iter(self.rows)


print("=== 1) Clasificadores por coseno ===")
centers = rng.randn(10, 24) * 3
lab = lambda n: np.arange(n) % 10
Xtr, Xva, Xte = (centers[lab(n)] + rng.randn(n, 24) for n in (300, 100, 100))
cf = combos.fit_cosine(Xtr, lab(300), Xva, lab(100))
check("centroide separa clases sintéticas", compare.macro_f1(lab(100), combos.predict_cosine(cf, Xte)) > 0.9)
check("kNN con k elegido en validación", cf["k"] in combos.KS
      and compare.macro_f1(lab(100), combos.predict_cosine(cf, Xte, "knn")) > 0.9)
cf_raw = combos.fit_cosine(Xtr, lab(300), Xva, lab(100), standardize=False)
check("sin estandarizar no guarda escalador", cf_raw["scaler"] is None)
# el centroide de cada clase tiene que ser el promedio normalizado de sus vectores
z = combos._unit(Xtr)
c0 = z[lab(300) == 0].mean(axis=0)
check("centroide = promedio normalizado de la clase", np.allclose(cf_raw["centroids"][0], c0 / np.linalg.norm(c0), atol=1e-5))

print("=== 2) Consultas entre modalidades y alineación ===")
a = rng.randn(300, 16) + centers[lab(300), :16]
emb_train = {"fotometria": a, "espectros": a + 0.05 * rng.randn(300, 16), "metadatos": rng.randn(300, 16)}
q = rng.randn(100, 16) + centers[lab(100), :16]
emb_q = {"fotometria": q, "espectros": q + 0.05 * rng.randn(100, 16), "metadatos": rng.randn(100, 16)}
alig = compare.macro_f1(lab(100), combos.cross_modal_knn(emb_train, lab(300), emb_q, "fotometria", "espectros", 5))
rand = compare.macro_f1(lab(100), combos.cross_modal_knn(emb_train, lab(300), emb_q, "fotometria", "metadatos", 5))
check("consulta entre modalidades alineadas funciona", alig > 0.9)
check("consulta contra una modalidad sin relación queda cerca del azar", rand < 0.3)
v = rng.randn(200, 16)
st = combos.alignment_stats(v, v + 0.01 * rng.randn(200, 16))
check("modalidades casi iguales: top-1 cerca de 1", st["top-1"] > 0.95 and st["coseno mismo objeto"] > 0.99)
st = combos.alignment_stats(v, rng.randn(200, 16))
check("modalidades independientes: top-1 cerca del azar", st["top-1"] < 0.05 and abs(st["coseno mismo objeto"]) < 0.1)

print("=== 3) Corrida por semilla (datos sintéticos, AstroM3 diminuto) ===")
root = transfer.fetch_astrom3_code()
module = transfer.import_astrom3(root)
tiny_cfg = {"classification": False, "fusion": "avg", "hidden_dim": 32, "num_classes": 10, "seq_len": 200,
            "p_enc_in": 9, "p_d_model": 16, "p_dropout": 0.1, "p_factor": 1, "p_output_attention": False,
            "p_n_heads": 2, "p_d_ff": 32, "p_activation": "gelu", "p_e_layers": 1,
            "s_dropout": 0.1, "s_conv_channels": [3, 8, 8, 8, 32], "s_kernel_size": 3, "s_mp_kernel_size": 4,
            "m_input_dim": 34, "m_hidden_dim": 32, "m_dropout": 0.1}
tmp = Path(tempfile.mkdtemp())
torch.manual_seed(0)
pre = transfer.build_astrom3(module, tiny_cfg, classification=False)
from safetensors.torch import save_file
save_file({k: v.contiguous() for k, v in pre.state_dict().items()}, str(tmp / "model.safetensors"))
(tmp / "config.json").write_text(json.dumps(tiny_cfg))

cache = {"train": transfer.CachedSplit(FakeHF(60)), "validation": transfer.CachedSplit(FakeHF(30)),
         "test": transfer.CachedSplit(FakeHF(30))}
kw = dict(cache=cache, device="cpu", clip_source=str(tmp), astrom3_root=root, unimodal_epochs=1,
          head_kwargs={"max_epochs": 2, "patience": 1},
          head_grid={"hidden_dim": [0, 16], "dropout": [0.1], "weight_decay": [0.0]})
results = [combos.run_seed(s, out_dir=tmp / "a", **kw) for s in (0, 1, 2)]
r0 = results[0]
expected = ({combos.key(src, m, c) for src in combos.SOURCES for m in combos.METHODS for c in combos.COMBOS}
            | {combos.cross_key(a, b) for a in multiseed.NAMES for b in multiseed.NAMES}
            | set(multiseed.UNIMODAL.values()))
check("42 combinaciones + 9 consultas + 3 unimodales", set(r0["preds"]) == expected and len(expected) == 54)
check("todas sobre los mismos 30 objetos de prueba",
      all(len(p["test"]) == 30 for p in r0["preds"].values())
      and np.array_equal(r0["y_true"]["test"], np.array(cache["test"].labels)))
again = combos.run_seed(0, out_dir=tmp / "a", **kw)
check("si la semilla ya está guardada, la carga",
      all(np.array_equal(again["preds"][n]["test"], r0["preds"][n]["test"]) for n in r0["preds"]))
fresh = combos.run_seed(0, out_dir=tmp / "b", **kw)
same = [n for n in r0["preds"] if np.array_equal(fresh["preds"][n]["test"], r0["preds"][n]["test"])]
check("misma semilla desde cero: mismas predicciones (en cpu)", len(same) == len(r0["preds"]))
if len(same) != len(r0["preds"]):
    print("     distintas:", sorted(set(r0["preds"]) - set(same)))
mlp_m = r0["info"][combos.key("propios", "MLP", ("metadatos",))]["params"]["hidden_dim"]
n_m = r0["info"][combos.key("propios", "MLP", ("metadatos",))]["n_parameters"]
check("una modalidad sola entra al MLP con 64 valores", n_m == (64 * 10 + 10 if mlp_m == 0 else 64 * 16 + 16 + 16 * 10 + 10))

print("=== 4) Tablas ===")
ct = combos.combo_table(results)
check("tabla 7 x 3 de combinaciones (propios)", ct.shape == (7, 3) and "±" in ct.loc["F+E+M", "coseno kNN"])
check("tabla de combinaciones para CLIP", "±" in combos.combo_table(results, "AstroM3-CLIP").loc["F", "MLP"])
xt = combos.cross_modal_table(results)
check("matriz 3x3 de consultas", xt.shape == (3, 3) and "±" in xt.iloc[0, 1])
al = combos.alignment_table(results)
check("alineación: 3 pares para cada fuente", al.shape[0] == 6)
trio, pair = combos.key("propios", "MLP", multiseed.NAMES), combos.key("propios", "MLP", ("fotometria", "espectros"))
dt = multiseed.difference_table(results, [(trio, pair)], n_boot=50, n_perm=100)
check("las pruebas estadísticas del E4 funcionan con estas estrategias", dt.shape[0] == 1)

print("\nRESULTADO:", "TODO OK (datos sintéticos)" if OK else "HAY FALLAS")
sys.exit(0 if OK else 1)
