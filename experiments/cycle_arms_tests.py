"""Tests D et E de `paper/protocole_tests.md`, sur les modèles de train_cycle_arms.py.

Écrit avant l'entraînement. Images, traductions et R̄ sont ceux de new_image_tests.py (jeu 1).

    python experiments/cycle_arms_tests.py --models modeles.pt
    python experiments/cycle_arms_tests.py --models modeles.pt --analyze-only

Sorties : results/publication/cycle_DE/ (donnees/, tests.csv, synthese.md).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "SSD_eval"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
import paths  # noqa: E402
import device_compat  # noqa: E402,F401
import new_image_tests as nit  # noqa: E402
import train_cycle_arms as tca  # noqa: E402
from shape_noise_sweep import hls_arrays, load_model, md_table, thesis_models  # noqa: E402

ARMS = list(tca.ARMS)


def load_arm(gw, params, m):
    """Copie les poids du modèle m dans un GW de shimmer (même architecture)."""
    from check_train_cycle_arms import linear_layers
    with torch.no_grad():
        for key, group in linear_layers(gw).items():
            w, b, start = params[f"{key}.w"][m].T, params[f"{key}.b"][m, 0], 0
            for layer in group:
                stop = start + layer.out_features
                layer.weight.copy_(w[start:stop])
                layer.bias.copy_(b[start:stop])
                start = stop
    return gw


def jonckheere(groups):
    """Jonckheere-Terpstra unilatéral (tendance croissante), p exact par énumération des répartitions."""
    from itertools import combinations
    values = np.concatenate(groups)
    sizes = [len(g) for g in groups]

    def stat(parts):
        return sum((np.sign(np.subtract.outer(b, a)) + 1).sum() / 2
                   for i, a in enumerate(parts) for b in parts[i + 1:])

    observed, count, total = stat(groups), 0, 0
    everyone = set(range(len(values)))
    if len(groups) != 3:
        raise ValueError("trois groupes attendus")
    greater = (np.sign(np.subtract.outer(values, values)) + 1) / 2  # greater[i, j] : i dépasse j
    for first in combinations(range(len(values)), sizes[0]):
        rest = sorted(everyone - set(first))
        base = greater[np.ix_(rest, first)].sum()
        for second in combinations(rest, sizes[1]):
            third = [i for i in rest if i not in second]
            count += base + greater[np.ix_(third, second)].sum() >= observed - 1e-9
            total += 1
    return observed, count / total


def summarize(f, img):
    z = dict(np.load(f))
    row = nit.channel_rows(z, img, "jeu1")
    fixed = (z["b_cellule"][:, 0] < 0)
    row["S_residu_fixe"] = float(np.median(hls_arrays(z["b_rgb"][fixed].astype(float))[2]))
    row["bras"], row["graine"] = row.pop("config"), int(row.pop("instance").removeprefix("seed"))
    return row


def analyze(data_dir, out_dir, img):
    d = pd.DataFrame([summarize(f, img) for f in sorted(data_dir.glob("jeu1_*.npz"))])
    d["part_forme"] = d["R_forme"] - d["R_continus"]
    d.to_csv(out_dir / "tests.csv", index=False, float_format="%.5g")
    get = lambda arm, key: d[d["bras"] == arm].sort_values("graine")[key].to_numpy()  # noqa: E731
    if any(len(get(a, "r2")) != len(tca.SEEDS) for a in ARMS):
        raise SystemExit("Il manque des modèles : aucun verdict sur un jeu incomplet.")
    _, p1 = jonckheere([get(a, "R_cycle") for a in ARMS[:3]])
    p2 = mannwhitneyu(get("cycle10", "part_forme"), get("cycle1", "part_forme"), alternative="greater").pvalue
    low, high = sorted((p1, p2))
    holm = {low: min(1, 2 * low), high: min(1, max(2 * low, high))}
    p3 = mannwhitneyu(get("onehot10", "S_residu_fixe"), get("cycle10", "S_residu_fixe"), alternative="less").pvalue
    gray = int((get("onehot10", "S_residu_fixe") <= 0.2).sum())
    verdict = lambda ok: "réussi" if ok else "échoué"  # noqa: E731
    rows = [["D1", "R̄ du cycle complet croît avec le poids", nit.fr(holm[p1], 4), verdict(holm[p1] < 0.05)],
            ["D2", "part de la forme plus grande à ×10", nit.fr(holm[p2], 4), verdict(holm[p2] < 0.05)],
            ["E1", f"one-hot : saturation plus basse, ≤ 0,2 dans {gray}/5", nit.fr(p3, 4),
             verdict(p3 < 0.05 and gray >= 4)]]
    keys = ["r2", "R_cycle", "R_forme", "R_continus", "S_propre", "S_residu_fixe"]
    detail = [[a, s, *(nit.fr(v) for v in r)] for a in ARMS
              for s, r in zip(tca.SEEDS, np.column_stack([get(a, k) for k in keys]))]
    (out_dir / "synthese.md").write_text("\n".join([
        "# Tests D et E", "", "Seuils : `paper/protocole_tests.md`. D : p corrigé par Holm.", "",
        md_table(["Test", "Mesure", "p", "Verdict"], rows), "", md_table(["Bras", "Graine"] + keys, detail)]) + "\n",
        encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, required=True, help="modeles.pt de train_cycle_arms.py")
    ap.add_argument("--images", type=Path, help="images_jeu1.npz (défaut : celui de new_image_tests.py)",
                    default=paths.RESULTS_DIR / "publication" / "images_nouvelles" / "donnees" / "images_jeu1.npz")
    ap.add_argument("--index", type=int, nargs="+", help="numéros des modèles à calculer (défaut : tous)")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--out", type=Path, default=paths.RESULTS_DIR / "publication" / "cycle_DE")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    data_dir = args.out / "donnees"
    data_dir.mkdir(parents=True, exist_ok=True)
    img = dict(np.load(args.images))
    if not args.analyze_only:
        saved = torch.load(args.models, map_location="cpu", weights_only=False)
        template = thesis_models(include_controls=False)[0][2]
        device = torch.device(args.device)
        for m, (arm, seed) in enumerate(saved["names"]):
            if args.index is None or m in args.index:
                gw = load_arm(load_model(template, False, device), saved["params"], m)
                nit.compute_loaded(gw, arm, f"seed{seed}", False, img, "jeu1", data_dir, device)
    if args.index is None:
        analyze(data_dir, args.out, img)


if __name__ == "__main__":
    main()
