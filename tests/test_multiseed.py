# -*- coding: utf-8 -*-
"""Pruebas del E4 (varias semillas + pruebas estadísticas) con datos sintéticos.
No producen resultados reales, solo verifican que la lógica está bien.

Necesita internet para clonar el código de AstroM3 (igual que test_entregable3.py). El AstroM3 que se usa aquí es
uno diminuto con pesos aleatorios, no el preentrenado.

Ejecutar desde la raíz del repositorio:
    python tests/test_multiseed.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src import compare, config, fusion, multiseed, transfer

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


print("=== 1) Pruebas estadísticas ===")
y = rng.randint(0, 10, 500)
p = np.where(rng.rand(500) < 0.7, y, rng.randint(0, 10, 500))
p[:5] = -1   # abstenciones de la votación
check("macro-F1 rápido = sklearn, incluso con abstenciones (-1)",
      abs(compare.fast_macro_f1(y, p) - compare.macro_f1(y, p)) < 1e-12)

check("permutación: un método contra sí mismo da p = 1",
      compare.permutation_test(y, p, p, n_perm=200)["p_value"] == 1.0)
check("permutación: perfecto contra 70 % de aciertos da p < 0.01",
      compare.permutation_test(y, y, p, n_perm=500)["p_value"] < 0.01)
# cambio simétrico: 3 errores corregidos y 3 aciertos perdidos, no debería salir significativo
q = p.copy()
hits, misses = np.where(p == y)[0][:3], np.where((p != y) & (p >= 0))[0][:3]
q[hits] = (y[hits] + 1) % 10
q[misses] = y[misses]
check("permutación: 3 corregidos y 3 empeorados da p > 0.05",
      compare.permutation_test(y, p, q, n_perm=500)["p_value"] > 0.05)

t = compare.paired_t([0.01, 0.012, 0.009, 0.011, 0.010])
check("t pareada: diferencias consistentes dan p < 0.05 e IC sin el 0", t["p_value"] < 0.05 and t["ci95"][0] > 0)
t = compare.paired_t([0.01, -0.012, 0.004, -0.006, 0.002])
check("t pareada: diferencias que cambian de signo dan p > 0.05 e IC con el 0",
      t["p_value"] > 0.05 and t["ci95"][0] < 0 < t["ci95"][1])
check("t pareada: con una sola semilla no hay valor p", np.isnan(compare.paired_t([0.01])["p_value"]))

h = compare.holm({"a": 0.01, "b": 0.04, "c": 0.03})
check("Holm: a=0.01*3, c=0.03*2, b=max(0.06, 0.04)", abs(h["a"] - 0.03) < 1e-12 and abs(h["c"] - 0.06) < 1e-12
      and abs(h["b"] - 0.06) < 1e-12)

print("=== 2) Corrida completa por semilla (datos sintéticos, AstroM3 diminuto) ===")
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
          head_grid={"hidden_dim": [0, 16], "dropout": [0.1], "weight_decay": [0.0]},
          finetune_hp=dict(transfer.FINETUNE_HP, epochs=2, warmup_epochs=1, batch_size=16))
out_a, out_b = tmp / "a", tmp / "b"
results = [multiseed.run_seed(s, out_dir=out_a, **kw) for s in (0, 1, 2)]
r0 = results[0]
check("están todas las estrategias", set(multiseed.ORDER) == set(r0["preds"]))
check("todas se evalúan sobre los mismos 30 objetos de prueba",
      all(len(p["test"]) == 30 for p in r0["preds"].values())
      and np.array_equal(r0["y_true"]["test"], np.array(cache["test"].labels)))
check("se guarda un json por semilla", all((out_a / f"seed_{s}.json").exists() for s in (0, 1, 2)))
again = multiseed.run_seed(0, out_dir=out_a, **kw)
check("si la semilla ya está guardada, la carga sin reentrenar",
      all(np.array_equal(again["preds"][n]["test"], r0["preds"][n]["test"]) for n in r0["preds"]))
fresh = multiseed.run_seed(0, out_dir=out_b, **kw)
same = [n for n in r0["preds"] if np.array_equal(fresh["preds"][n]["test"], r0["preds"][n]["test"])]
check("misma semilla desde cero en otra carpeta: mismas predicciones (en cpu)", len(same) == len(r0["preds"]))
if len(same) != len(r0["preds"]):
    print("     distintas:", sorted(set(r0["preds"]) - set(same)))
check("se guarda la regla de desempate y el análisis de acuerdo",
      r0["info"][multiseed.S_VOTE]["tie_break"] in fusion.TIE_BREAKS
      and "oracle_any_model_correct" in r0["info"][multiseed.S_VOTE]["agreement_test"])
check("el ajuste fino entrena todos los pesos del modelo",
      r0["info"][multiseed.S_FT]["n_parameters"] == sum(p.numel() for p in pre.parameters()) + 32 * 10 + 10)

print("=== 3) Juntar las semillas ===")
tbl = multiseed.mean_std_table(results)
check("tabla media ± desviación con 3 semillas por estrategia", (tbl["semillas"] == 3).all()
      and "±" in tbl.loc[multiseed.S_CONCAT, "F1 macro (test)"])
check("filas en el orden de las tablas del documento", list(tbl.index) == list(multiseed.ORDER))
m = tbl.loc[multiseed.S_PHOT, "_macro_f1_test_media"]
check("la media coincide con el promedio de las semillas",
      abs(m - np.mean([compare.macro_f1(r["y_true"]["test"], r["preds"][multiseed.S_PHOT]["test"]) for r in results])) < 1e-12)
check("un método contra sí mismo: diferencia 0 en todas las semillas",
      np.all(multiseed.seed_deltas(results, multiseed.S_CONCAT, multiseed.S_CONCAT) == 0))
dt = multiseed.difference_table(results, [(multiseed.S_CONCAT, multiseed.S_PHOT),
                                          (multiseed.S_CONCAT, multiseed.S_FT),
                                          (multiseed.S_CONCAT, multiseed.S_CONCAT)], n_boot=50, n_perm=100)
check("tabla de diferencias: una fila por par, con Holm y veredicto",
      dt.shape[0] == 3 and {"p t (Holm)", "p permutación (mediana)", "diferencia mínima sostenible"} <= set(dt.columns)
      and set(dt["veredicto"]) <= {"diferencia sostenida", "no concluyente"})
self_row = dt.loc[f"{multiseed.S_CONCAT}  vs  {multiseed.S_CONCAT}"]
check("un método contra sí mismo: no concluyente y p de permutación = 1",
      self_row["veredicto"] == "no concluyente" and self_row["p permutación (mediana)"] == 1.0)
fig = multiseed.plot_mean_std(tbl)
check("gráfico de barras con desviación", fig is not None)

print("\nRESULTADO:", "TODO OK (datos sintéticos)" if OK else "HAY FALLAS")
sys.exit(0 if OK else 1)
