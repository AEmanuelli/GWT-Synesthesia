"""Tests A, B et C de `paper/protocole_tests.md`, sur des images nouvelles.

Les définitions et les seuils sont ceux du protocole, versionné avant tout calcul ; ce script ne fait que les
appliquer. Les images sont dessinées par le générateur de Simple Shapes (graine SEED), donc absentes du jeu
d'évaluation. Pour chaque modèle :

  1. image -> VAE -> GW -> attributs décodés (résidu de forme, écarts continus) ;
  2. A : relecture de la couleur d'entrée (perceptron de residual_regression.py), traductions et greffes de
     colour_code_transplant.py ;
  3. B : couleur des associations (résidu fixe de l'annexe E) prédite par le perceptron appris en 2, comparée
     aux traductions ;
  4. C : effet de chaque canal à l'amplitude que le décodeur produit.

    python experiments/new_image_tests.py --images                  # dessine les deux jeux d'images
    python experiments/new_image_tests.py --experiment high_cycles  # calcul (reprend où il s'est arrêté)
    python experiments/new_image_tests.py --analyze-only

Sorties : results/publication/images_nouvelles/ (donnees/, tests.csv, associations.csv, synthese.md).
"""
import argparse
import itertools
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "SSD_eval"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
import paths  # noqa: E402
import device_compat  # noqa: E402,F401
import residual_regression as rr  # noqa: E402
from colour_code_map import shape_vector  # noqa: E402
from colour_code_transplant import attribute_vectors, measure, rbar  # noqa: E402
from shape_noise_sweep import (CONFIG_LABELS, SHAPE_LABELS, annex_e_noise, hls_arrays, load_model,  # noqa: E402
                               md_table, opponent, thesis_models)
from SSD_utils import normalize_position, normalize_rotation, normalize_size  # noqa: E402
from synesthesia_figure import translate  # noqa: E402

SEED = 20261223
N_IMAGES, N_TRANSLATED, N_GEOMETRIES = 19200, 4800, 1000   # N_GEOMETRIES : par forme (test B)
DONOR_MIN_HUE = 14.0
CHROMA_COLOURED, HUE_TOL, MIN_SHARE = 40.0, 30.0, 0.5      # associations retenues (test B)
GRID_M, GRID_W = (0.001, 0.003, 0.01, 0.03), np.linspace(0, 1, 9)
GRID_GEOMETRIES = 40                                       # par forme et par cellule (secondaire de B)
MAIN_CONFIGS = ("base_params", "high_cycles")
SETS = {"jeu1": "teintes de l'article", "jeu2": "couleurs de l'entraînement"}


# ----------------------------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------------------------
def draw(params):
    """Images 32 x 32 dessinées comme celles de Simple Shapes (simple_shapes_dataset.cli.utils.save_dataset)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from simple_shapes_dataset.cli.utils import generate_image
    out = np.empty((len(params[0]), 32, 32, 3), np.uint8)
    for i, (cls, loc, size, rot, col) in enumerate(zip(*params)):
        fig, ax = plt.subplots(figsize=(32, 32), dpi=1)
        generate_image(ax, int(cls), loc, int(size), float(rot), col, 32)
        ax.set_facecolor("black")
        plt.tight_layout(pad=0)
        fig.canvas.draw()
        out[i] = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        plt.close(fig)
    return out


def draw_parallel(params, workers=4):
    chunks = np.array_split(np.arange(len(params[0])), workers * 8)
    with Pool(workers) as pool:
        return np.concatenate(pool.map(draw, [tuple(p[c] for p in params) for c in chunks]))


def true_attributes(location, size, rotation):
    return np.array([[*normalize_position(p), normalize_size(s), *normalize_rotation(r)]
                     for p, s, r in zip(location, size, rotation)], dtype=np.float32)


def make_images(data_dir):
    import cv2
    from simple_shapes_dataset.cli.utils import generate_dataset
    data_dir.mkdir(parents=True, exist_ok=True)
    for k, name in enumerate(SETS):
        np.random.seed(SEED + k)
        d = generate_dataset(N_IMAGES, 7, 14, 46, 256, 32)
        rgb = d.colors
        if name == "jeu1":
            hls = np.zeros((1, N_IMAGES, 3), np.uint8)
            hls[0] = np.column_stack([np.random.randint(0, 180, N_IMAGES), np.full(N_IMAGES, 180),
                                      np.full(N_IMAGES, 230)])
            rgb = cv2.cvtColor(hls, cv2.COLOR_HLS2RGB)[0].astype(int)
        images = draw_parallel((d.classes, d.locations, d.sizes, d.rotations, rgb))
        np.savez_compressed(data_dir / f"images_{name}.npz", images=images, forme=d.classes,
                            position=d.locations, taille=d.sizes, rotation=d.rotations,
                            rgb_palette=rgb.astype(np.float32),
                            attributs_vrais=true_attributes(d.locations, d.sizes, d.rotations))
        print(f"{name} : {len(images)} images")


# ----------------------------------------------------------------------------------------------
# Calcul
# ----------------------------------------------------------------------------------------------
def circ_dist(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def pick_donors(shape, hue, seed):
    """Donneur de même forme, à une teinte distante d'au moins DONOR_MIN_HUE."""
    rng = np.random.default_rng(seed)
    donor = np.empty(len(shape), int)
    for i in range(len(shape)):
        donor[i] = rng.choice(np.where((shape == shape[i]) & (circ_dist(hue, hue[i]) >= DONOR_MIN_HUE))[0])
    return donor


def with_colour(attrs, rgb, colored):
    """Attributs continus, suivis de la couleur pour les contrôles (entraînés avec elle)."""
    return np.hstack([attrs, rgb / 127.5 - 1]).astype(np.float32) if colored else attrs.astype(np.float32)


def translate_and_measure(gw, shapes_p, attrs, device, batch=1024):
    return np.concatenate([measure(translate(gw, shapes_p[i:i + batch].astype(np.float32), attrs[i:i + batch], device))
                           for i in range(0, len(shapes_p), batch)])


def log_ratios(p, shapes):
    return rr.residual_log_ratios(np.log(np.clip(p, 1e-300, None)), shapes)


def association_inputs(img):
    """Entrées du test B : résidu de l'annexe E, puis grille (m, w), sur des attributs continus exacts."""
    noise = annex_e_noise().astype(np.float64)
    p, c, t, tag = [], [], [], []
    for s in range(3):
        idx = np.where(img["forme"] == s)[0][:N_GEOMETRIES]
        noisy = np.clip(np.eye(3)[s] + noise, 1e-8, None)
        cells = [((-1.0, -1.0), noisy / noisy.sum(), idx)]
        cells += [((m, w), shape_vector(s, m, w), idx[:GRID_GEOMETRIES]) for m in GRID_M for w in GRID_W]
        for (m, w), vector, rows in cells:
            p.append(np.repeat(vector[None], len(rows), 0))
            c.append(img["attributs_vrais"][rows])
            t.append(np.full(len(rows), s))
            tag.append(np.tile([m, w], (len(rows), 1)))
    return np.concatenate(p), np.concatenate(c), np.concatenate(t), np.concatenate(tag)


def compute(exp_name, instance, ckpt, colored, img, name, data_dir, device):
    if not (data_dir / f"{name}_{exp_name}_{instance}.npz").exists():
        compute_loaded(load_model(ckpt, colored, device), exp_name, instance, colored, img, name, data_dir, device)


def compute_loaded(gw, exp_name, instance, colored, img, name, data_dir, device):
    f = data_dir / f"{name}_{exp_name}_{instance}.npz"
    if f.exists():
        return
    t0 = time.time()
    raw = rr.run_model(gw, img["images"], device, 1024)
    logits, c_hat = raw["sorties_decodeur"][:, :3], raw["sorties_decodeur"][:, 3:8]
    t, c = img["forme"].astype(int), img["attributs_vrais"]
    out = dict(probas=raw["probas"], logits_forme=logits, attributs_decodes=c_hat)
    # A et C : traductions et greffes
    n = N_TRANSLATED
    hue = hls_arrays(img["rgb_palette"][:n].astype(float))[0]
    donor = pick_donors(t[:n], hue, SEED)
    out["donneur"] = donor
    for cond, (p, a) in attribute_vectors(t[:n], c[:n], raw["probas"][:n], c_hat[:n], donor).items():
        out[f"rgb_{cond}"] = translate_and_measure(gw, p, with_colour(a, img["rgb_palette"][:n], colored), device)
    # B : associations (jeu 1, modèles sans couleur)
    new = None
    if name == "jeu1" and not colored:
        p_new, c_new, t_new, tag = association_inputs(img)
        out.update(b_rgb=translate_and_measure(gw, p_new, c_new, device), b_forme=t_new, b_cellule=tag,
                   b_log_rapports=log_ratios(p_new, t_new))
        new = (np.hstack([out["b_log_rapports"], np.zeros((len(t_new), 5)), c_new]), t_new)
    # Relecture de la couleur d'entrée
    x = np.hstack([rr.residual_log_ratios(logits.astype(np.float64), t), c_hat.astype(np.float64) - c, c])
    rgb = img["rgb_palette"].astype(np.float64)
    y = np.column_stack([*opponent(rgb), rgb.mean(1)])
    rng = np.random.default_rng(0)
    folds = np.array_split(rng.permutation(len(y)), rr.N_FOLDS)
    shuffled = y[rng.permutation(len(y))]
    fitted = rr.mlp_cross_val_predict(x, [y], t, folds, 0, device, new=new)
    pred = fitted if new is None else fitted[0]
    out["r2"] = rr.scores(y, pred[0])["r2_chrominance"]
    out["r2_melangees"] = rr.scores(shuffled, rr.mlp_cross_val_predict(x, [shuffled], t, folds, 0,
                                                                     device)[0])["r2_chrominance"]
    if new is not None:
        out["b_predit"] = fitted[1][0][:, :2]
        knn = np.empty((len(t_new), 3))
        for s in range(3):
            knn[t_new == s] = rr.knn_predict(x[t == s], y[t == s], new[0][t_new == s])
        out["b_predit_knn"] = knn[:, :2]
    np.savez_compressed(f, config=exp_name, instance=instance, colored=colored, **out)
    print(f"{f.name} : {time.time() - t0:.0f} s", flush=True)


# ----------------------------------------------------------------------------------------------
# Analyse
# ----------------------------------------------------------------------------------------------
def channel_rows(z, img, name):
    """Tests A et C pour un modèle."""
    n = N_TRANSLATED
    h_in, _, s_in = hls_arrays(img["rgb_palette"][:n].astype(float))
    donor = z["donneur"]
    row = dict(jeu=name, config=str(z["config"]), instance=str(z["instance"]), controle=bool(z["colored"]),
               r2=float(z["r2"]), r2_melangees=float(z["r2_melangees"]))
    plane = {}
    for cond in ("propre", "cycle", "forme", "continus", "greffe_forme", "greffe_continus", "greffe_tout"):
        rgb = z[f"rgb_{cond}"].astype(float)
        h, _, s = hls_arrays(rgb)
        src = donor if cond.startswith("greffe") else np.arange(n)
        keep = s_in[src] >= 0.3
        row[f"R_{cond}"] = rbar((h - h_in[src])[keep])
        row[f"S_{cond}"] = float(np.median(s))
        plane[cond] = np.column_stack(opponent(rgb))
    for label, shape, cont in (("", "greffe_forme", "greffe_continus"), ("_propre_image", "forme", "continus")):
        effect = [np.linalg.norm(plane[c] - plane["propre"], axis=1).mean() for c in (shape, cont)]
        row[f"effet_forme{label}"], row[f"effet_continus{label}"] = map(float, effect)
        row[f"rapport{label}"] = float(effect[0] / effect[1])
    return row


def angle(v):
    return float(np.degrees(np.arctan2(v[1], v[0])) % 360)


def association_rows(z):
    """Teinte observée et teintes prédites, par forme et par vecteur de forme (test B)."""
    rows = []
    seen = np.column_stack(opponent(z["b_rgb"].astype(float)))
    chroma, hue = np.hypot(*seen.T), np.degrees(np.arctan2(seen[:, 1], seen[:, 0])) % 360
    logits, t_img = z["logits_forme"].astype(float), z["forme_images"]
    natural = rr.residual_log_ratios(logits, t_img)
    for s in range(3):
        for m, w in np.unique(z["b_cellule"], axis=0):
            sel = (z["b_forme"] == s) & (z["b_cellule"] == (m, w)).all(1)
            h = angle(seen[sel].mean(0))
            coloured = chroma[sel] >= CHROMA_COLOURED
            constancy = float(np.mean(coloured & (circ_dist(hue[sel], h) <= HUE_TOL)))
            mass = 1 - 1 / (1 + np.exp(natural[t_img == s]).sum(1))
            fixed = 1 - 1 / (1 + np.exp(z["b_log_rapports"][sel][0]).sum())
            rows.append(dict(config=str(z["config"]), instance=str(z["instance"]), forme=s, m=m, w=w, teinte=h,
                             chroma=float(np.median(chroma[sel])), colorees=float(coloured.mean()),
                             constance=constancy, predite=angle(z["b_predit"][sel].mean(0)),
                             predite_knn=angle(z["b_predit_knn"][sel].mean(0)), masse=float(fixed),
                             part_naturelle=float(np.mean(mass >= fixed))))
            r = rows[-1]
            r["retenue"] = r["colorees"] >= MIN_SHARE and constancy >= MIN_SHARE
            r["erreur"], r["erreur_knn"] = (float(circ_dist(r[k], h)) for k in ("predite", "predite_knn"))
    return rows


def permutation_p(assoc):
    """Prédictions échangées entre modèles, à forme égale : toutes les permutations des modèles."""
    models = list(dict.fromkeys(zip(assoc["config"], assoc["instance"])))
    kept = assoc[assoc["retenue"]]
    predicted = {(c, i, s): h for c, i, s, h in zip(assoc["config"], assoc["instance"], assoc["forme"],
                                                    assoc["predite"])}
    medians = []
    for perm in itertools.permutations(range(len(models))):
        other = {models[a]: models[b] for a, b in enumerate(perm)}
        medians.append(np.median([circ_dist(predicted[(*other[(c, i)], s)], h) for c, i, s, h in
                                  zip(kept["config"], kept["instance"], kept["forme"], kept["teinte"])]))
    medians = np.array(medians)
    return medians[0], float(np.mean(medians <= medians[0] + 1e-9)), float(np.median(medians))


def fr(x, nd=2):
    return "–" if not np.isfinite(x) else f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def verdict_table(tests, assoc):
    d = tests[(tests["jeu"] == "jeu1") & tests["config"].isin(MAIN_CONFIGS)]
    six, ctrl = d[~d["controle"]], d[d["controle"]]
    gap = (six["R_greffe_forme"] - six["R_forme"]).abs()
    checks = [("A1", "R² de relecture", six["r2"], ">=", 0.7), ("A2", "R² des contrôles", ctrl["r2"], "<=", 0.2),
              ("A3", "R², couleurs mélangées", d["r2_melangees"], "<=", 0.05),
              ("A4", "R̄, attributs décodés entiers", six["R_cycle"], ">=", 0.6),
              ("A5", "R̄, attributs exacts", six["R_propre"], "<=", 0.1),
              ("A5", "saturation, attributs exacts", six["S_propre"], "<=", 0.15),
              ("A6", "écart R̄ greffé / propre image (forme)", gap, "<=", 0.10),
              ("A7", "R̄, écarts continus greffés", six["R_greffe_continus"], "<=", 0.10),
              ("C", "effet forme / effet continus", six["rapport"], ">=", 5.0)]
    rows = []
    for test, label, v, op, limit in checks:
        ok = v >= limit if op == ">=" else v <= limit
        rows.append([test, label, f"{'≥' if op == '>=' else '≤'} {fr(limit)}", " / ".join(fr(x) for x in v),
                     f"{int(ok.sum())}/{len(ok)}", "réussi" if ok.all() else "échoué"])
    main = assoc[(assoc["m"] < 0) & assoc["config"].isin(MAIN_CONFIGS)]
    error, p, chance = permutation_p(main)
    n = int(main["retenue"].sum())
    rows.append(["B", f"erreur médiane de teinte, {n} associations (échanges : {fr(chance, 0)}°)", "≤ 30° et p < 0,05",
                 f"{fr(error, 0)}° ; p = {fr(p, 4)}", "–", "réussi" if error <= 30 and p < 0.05 else "échoué"])
    return rows


def analyze(data_dir, out_dir):
    images = {k: dict(np.load(data_dir / f"images_{k}.npz")) for k in SETS}
    tests, assoc = [], []
    for name in SETS:
        for f in sorted(data_dir.glob(f"{name}_*.npz")):
            z = dict(np.load(f))
            tests.append(channel_rows(z, images[name], name))
            if "b_rgb" in z:
                z["forme_images"] = images[name]["forme"].astype(int)
                assoc += association_rows(z)
    tests, assoc = pd.DataFrame(tests), pd.DataFrame(assoc)
    tests.to_csv(out_dir / "tests.csv", index=False, float_format="%.5g")
    assoc.to_csv(out_dir / "associations.csv", index=False, float_format="%.5g")
    lines = ["# Tests A, B et C sur des images nouvelles", "",
             "Définitions et seuils : `paper/protocole_tests.md`. Valeurs dans l'ordre Référence puis "
             "Emphase Cycle-Complet, graines 0 / 1 / 2 (puis contrôles).", "",
             md_table(["Test", "Mesure", "Seuil", "Valeurs", "Modèles", "Verdict"], verdict_table(tests, assoc))]
    label = lambda r: f"{CONFIG_LABELS.get(r['config'], r['config'])} {r['instance']}"  # noqa: E731
    keys = ["r2", "R_propre", "S_propre", "R_cycle", "R_forme", "R_continus", "R_greffe_forme", "R_greffe_continus",
            "effet_forme", "effet_continus", "rapport", "rapport_propre_image"]
    for name, title in SETS.items():
        lines += ["", f"## {name} : {title}", "", md_table(
            ["Modèle"] + keys, [[label(r)] + [fr(r[k]) for k in keys]
                                for _, r in tests[tests["jeu"] == name].iterrows()])]
    fixed = assoc[assoc["m"] < 0]
    lines += ["", "## Associations (résidu de l'annexe E)", "", md_table(
        ["Modèle", "Forme", "Teinte", "Colorées", "Constance", "Prédite", "Erreur", "Prédite (kNN)", "Erreur (kNN)",
         "Images au-delà de ce résidu", "Retenue"],
        [[label(r), SHAPE_LABELS[r["forme"]], f"{fr(r['teinte'], 0)}°", fr(r["colorees"]), fr(r["constance"]),
          f"{fr(r['predite'], 0)}°", f"{fr(r['erreur'], 0)}°", f"{fr(r['predite_knn'], 0)}°",
          f"{fr(r['erreur_knn'], 0)}°", fr(r["part_naturelle"]), "oui" if r["retenue"] else "non"]
         for _, r in fixed.iterrows()])]
    grid = assoc[(assoc["m"] > 0) & assoc["retenue"]]
    rows = []
    for (c, i), g in grid.groupby(["config", "instance"]):
        rows.append([label(dict(config=c, instance=i))]
                    + [f"{fr(e['erreur'].median(), 0)}° ({len(e)})" if len(e) else "–"
                       for e in (g[np.isclose(g["m"], m)] for m in GRID_M)])
    lines += ["", "## Erreur médiane par masse de résidu (nombre de cellules colorées et constantes sur 27)", "",
              md_table(["Modèle"] + [f"{fr(100 * m, 1)} %" for m in GRID_M], rows)]
    (out_dir / "synthese.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", action="store_true", help="dessine les images et s'arrête")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--experiment", nargs="+")
    ap.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=paths.RESULTS_DIR / "publication" / "images_nouvelles")
    args = ap.parse_args()
    data_dir = args.out / "donnees"
    if args.images:
        return make_images(data_dir)
    if not args.analyze_only:
        for name in args.sets:
            img = dict(np.load(data_dir / f"images_{name}.npz"))
            for model in thesis_models(args.experiment):
                compute(*model, img, name, data_dir, torch.device(args.device))
    analyze(data_dir, args.out)


if __name__ == "__main__":
    main()
