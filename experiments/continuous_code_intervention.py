"""Test causal du canal continu : le GW lit-il, dans les écarts des attributs continus, la composante qui
dépend de la couleur, ou réagit-il à n'importe quel écart de même amplitude ?

`colour_code_transplant.py` a montré que les écarts continus décodés d'une image, réinjectés seuls,
transmettent sa teinte, et qu'ils ne transmettent rien sur une autre géométrie. Restait à les comparer à des
perturbations aléatoires de même amplitude (le balayage de `shape_noise_sweep.py` s'arrête à des écarts bien
plus petits que ceux du décodeur), à isoler leur partie « couleur », et à traiter les 5 configurations.

Le jeu de test croise les 25 teintes avec chaque géométrie g (forme, taille, orientation, position). Pour
chaque g tirée au hasard, on décode les attributs continus ĉ(g, h) des 25 images et on sépare

    ĉ(g, h) - c(g) = b(g) + κ(g, h),   b(g) = moyenne sur les 25 teintes h de l'écart

b : biais de décodage, le même pour toutes les teintes ; κ : partie qui dépend de la teinte (le code
supposé). De même p̄(g) : probabilités de forme sans leur dépendance à la teinte (softmax de la moyenne des
logits). On traduit ensuite (attributs -> GW -> image) les vecteurs (forme, attributs continus) de CONDITIONS
et on mesure si la teinte d'entrée h est transmise. Trois questions :

  suffisance   κ ajouté à des attributs sans couleur (« code ») transmet-il h, contrairement à un écart
               aléatoire de même norme (« aleatoire ») ou au κ de la même teinte pris sur une autre géométrie ?
  nécessité    retirer κ des attributs décodés (« cycle_sans_continus ») fait-il perdre h en cycle complet ?
               Témoin : remplacer κ par un écart aléatoire de même norme (« cycle_aleatoire »).
  écriture     κ prédit pour une teinte non vue (« ecriture » : harmoniques 1 et 2 de la teinte, ajustées
               géométrie par géométrie sur une teinte sur deux, testées sur les autres) produit-il cette teinte ?

Écart aléatoire : direction gaussienne dont l'échelle de chaque attribut est celle de κ sur cette géométrie,
ramenée à la norme de κ(g, h). Les attributs perturbés ne sont pas ramenés dans [-1, 1] (cela changerait leur
direction) ; la part des vecteurs qui en sortent est indiquée. Second témoin (« melange ») : les κ eux-mêmes,
attribués au hasard aux 25 teintes de leur géométrie ; même distribution que les vrais, donc même domaine.

Mesures : transmission signée T = moyenne de cos(h_sortie - h) (1 : teinte transmise ; 0 : sans rapport, ou
sortie qui ne dépend pas de h ; -1 : teinte opposée). Les verdicts portent sur T et non sur le R̄ des autres
scripts, R̄ = |moyenne de exp(i(h_sortie - h))| : R̄ est toujours positif, a un plancher de bruit d'autant plus
haut qu'il y a peu de géométries, et compte comme transmise une teinte décalée d'un angle constant. R̄ est donné
dans resultats.csv et sert à la validation contre `colour_code_transplant.py`. Autres mesures : part transmise
(S >= 0,3 et teinte à ±30° ; hasard : environ 1/6 des traductions colorées), saturation. IC à 95 % par
bootstrap des géométries (les 25 teintes d'une géométrie ne sont pas indépendantes).
Critères fixés avant le calcul, par instance : voir VERDICTS.

Analyse exploratoire, ajoutée après avoir vu les résultats : un canal qui ne distinguerait que deux teintes
opposées donnerait T = 2/pi = 0,64 et 1/3 de teintes à ±30°. `two_poles` mesure, géométrie par géométrie, si
les teintes produites se rangent sur un seul axe du cercle ; `radial_share`, quelle part de κ (orientation) est
dans la distance de (cos, sin) au cercle unité, que des attributs exacts gardent toujours à 1.

    python experiments/continuous_code_intervention.py                          # calcul (reprend) + analyse
    python experiments/continuous_code_intervention.py --experiment base_params --max-models 1 --per-shape 4 \\
        --device cpu --out /tmp/essai                                          # essai rapide
    python experiments/continuous_code_intervention.py --analyze-only

Entrées : jeu de test et checkpoints. Sorties : results/publication/canal_continu/ (donnees/, resultats.csv,
synthese.md, conditions.png, conditions_article.png, dose.png).
"""
import argparse
import ast
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "SSD_eval"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
import paths  # noqa: E402
import device_compat  # noqa: E402,F401
from colour_code_transplant import CONFIG_ORDER, S_COLOURED, measure  # noqa: E402
from residual_regression import fr, run_model, softmax  # noqa: E402
from shape_noise_sweep import CONFIG_LABELS, circ_diff, hls_arrays, load_model, md_table, thesis_models  # noqa: E402
from synesthesia_figure import translate  # noqa: E402
from SSD_utils import (generate_fixed_colors, normalize_position, normalize_rotation,  # noqa: E402
                       normalize_size)

N_HUES = 25
N_BOOT = 1000
DOSES = {"code_inverse": -1.0, "code_0.25": 0.25, "code_0.5": 0.5, "code": 1.0, "code_1.5": 1.5}
ATTRIBUTES = {"position": [0, 1], "taille": [2], "orientation": [3, 4]}
# t : one-hot exact ; p : probabilités décodées ; p̄ : les mêmes, sans dépendance à la teinte ; r : écart aléatoire
CONDITIONS = {
    "propre": "aucun code (t, c)",
    "biais": "biais seul (t, c + b)",
    "code": "écarts réels (t, c + b + κ)",
    "code_sans_biais": "code sans biais (t, c + κ)",
    "aleatoire": "aléatoire, même norme (t, c + b + r)",
    "melange": "κ mélangés entre teintes, même géométrie",
    "autre_geometrie": "κ d'une autre géométrie, même teinte",
    "ecriture": "écriture : κ prédit, teinte non vue",
    "code_inverse": "code inversé (t, c + b − κ)",
    "code_0.25": "0,25 κ",
    "code_0.5": "0,5 κ",
    "code_1.5": "1,5 κ",
    "code_position": "κ sur la position seulement",
    "code_taille": "κ sur la taille seulement",
    "code_orientation": "κ sur l'orientation seulement",
    "cycle": "cycle complet (p, c + b + κ)",
    "cycle_sans_continus": "cycle sans κ (p, c + b)",
    "cycle_aleatoire": "cycle, κ remplacé (p, c + b + r)",
    "cycle_sans_forme": "cycle, résidu sans couleur (p moyen, c + b + κ)",
}
# nom -> (condition, témoin, signification si T(condition) - T(témoin) >= seuil et IC à 95 % > 0)
EFFECT_THRESHOLD = 0.1
PAPER_CONFIGS = ("base_params", "high_cycles")  # réglages retenus dans l'article
VERDICTS = {
    "suffisance": ("code", "aleatoire", "κ transmet la teinte, un écart aléatoire de même norme non"),
    "nécessité": ("cycle", "cycle_sans_continus", "sans κ, le cycle complet perd de la teinte"),
    "écriture": ("ecriture", "aleatoire", "une teinte non vue s'écrit dans les attributs continus"),
    "lié à la géométrie": ("code", "autre_geometrie", "κ ne vaut que sur sa géométrie"),
}


# ----------------------------------------------------------------------------------------------
# Images : toutes les teintes de géométries tirées au hasard
# ----------------------------------------------------------------------------------------------
def load_geometries(data_dir, per_shape, seed):
    """per_shape géométries par forme × 25 teintes, rangées par (géométrie, teinte)."""
    f = data_dir / "images.npz"
    if f.exists():
        z = np.load(f)
        if int(z["par_forme"]) != per_shape or int(z["graine"]) != seed:
            raise SystemExit(f"{f} a été calculé avec --per-shape {int(z['par_forme'])} --seed {int(z['graine'])} : "
                             "changer --out ou supprimer le dossier donnees/.")
        return {k: z[k] for k in z.files}
    df = pd.read_csv(paths.EVALSET_DIR / "attributes.csv")
    df["geometrie"] = df.groupby(["class", "size", "rotation", "location"], sort=True).ngroup()
    rng = np.random.default_rng(seed)
    shape_of = df.groupby("geometrie")["class"].first()
    chosen = np.concatenate([np.sort(rng.choice(shape_of.index[shape_of == t], per_shape, replace=False))
                             for t in range(3)])
    sub = df[df["geometrie"].isin(chosen)].copy()
    sub["rang"] = sub["geometrie"].map({g: i for i, g in enumerate(chosen)})
    sub = sub.sort_values(["rang", "color_index"])
    if len(sub) != len(chosen) * N_HUES or not (sub["color_index"].to_numpy() == np.tile(np.arange(N_HUES),
                                                                                       len(chosen))).all():
        raise SystemExit("Jeu de test incomplet : il faut les 25 teintes de chaque géométrie.")
    print(f"Lecture de {len(sub)} images ({paths.EVALSET_DIR})")
    images = np.empty((len(sub), 32, 32, 3), dtype=np.uint8)
    for i in np.argsort(sub.index.to_numpy()):  # ordre du disque
        with Image.open(paths.EVALSET_DIR / sub["filename"].iloc[i]) as im:
            images[i] = np.asarray(im.convert("RGB"))
    true_cont = np.column_stack([
        np.array([normalize_position(ast.literal_eval(s)) for s in sub["location"]]),
        [normalize_size(s) for s in sub["size"].astype(float)],
        np.array([normalize_rotation(r) for r in sub["rotation"].astype(float)])]).astype(np.float32)
    palette, _ = generate_fixed_colors(N_HUES)
    data = dict(images=images, numero=sub.index.to_numpy(), forme=sub["class"].to_numpy(),
                geometrie=sub["rang"].to_numpy(), color_index=sub["color_index"].to_numpy(),
                attributs_vrais=true_cont, teinte=hls_arrays(palette.astype(float))[0][sub["color_index"]],
                par_forme=per_shape, graine=seed)
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **data)
    return data


# ----------------------------------------------------------------------------------------------
# Vecteurs d'attributs
# ----------------------------------------------------------------------------------------------
def predicted_deviation(dev, hues):
    """Écart (G, 25, 5) prédit pour chaque teinte par une régression sur les harmoniques 1 et 2 de la teinte,
    ajustée géométrie par géométrie sur les teintes de l'autre moitié (paires / impaires)."""
    a = np.radians(hues)
    x = np.column_stack([np.ones(N_HUES), np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)])
    out = np.empty_like(dev)
    for parity in (0, 1):
        test = np.arange(N_HUES) % 2 == parity
        weights = x[test] @ np.linalg.pinv(x[~test])  # (teintes testées, teintes d'apprentissage)
        out[:, test] = np.einsum("ij,gjk->gik", weights, dev[:, ~test])
    return out


def attribute_vectors(img, logits, c_hat, seed):
    """{condition: (vecteurs de forme (N, 3), attributs continus (N, 5))}, et κ, r (pour contrôle)."""
    rng = np.random.default_rng(seed + 1)
    n_geo = len(c_hat) // N_HUES
    t = img["forme"].astype(int)
    onehot = np.eye(3)[t]
    c = img["attributs_vrais"].astype(np.float64)
    dev = (c_hat.astype(np.float64) - c).reshape(n_geo, N_HUES, 5)
    bias = dev.mean(1, keepdims=True)
    kappa = dev - bias
    # Aléatoire : échelle par attribut de κ sur la géométrie, norme de κ(g, h)
    noise = rng.normal(size=kappa.shape) * kappa.std(1, keepdims=True)
    noise *= np.linalg.norm(kappa, axis=2, keepdims=True) / np.linalg.norm(noise, axis=2, keepdims=True)
    # Mêmes κ, attribués au hasard aux 25 teintes de la géométrie : même distribution, lien avec la teinte rompu
    shuffled = np.stack([k[rng.permutation(N_HUES)] for k in kappa])
    # Autre géométrie de même forme (permutation circulaire dans un ordre aléatoire : jamais la même)
    donor = np.empty(n_geo, dtype=int)
    shape_geo = t.reshape(n_geo, N_HUES)[:, 0]
    for s in np.unique(shape_geo):
        order = rng.permutation(np.where(shape_geo == s)[0])
        donor[order] = np.roll(order, 1)
    written = predicted_deviation(dev, img["teinte"][:N_HUES])

    def flat(x):
        return np.broadcast_to(x, kappa.shape).reshape(-1, 5)

    l = logits.astype(np.float64).reshape(n_geo, N_HUES, 3)
    p = softmax(l.reshape(-1, 3))
    p_mean = np.repeat(softmax(l.mean(1)), N_HUES, axis=0)
    b, k, r = flat(bias), flat(kappa), flat(noise)
    vec = {"propre": (onehot, c), "biais": (onehot, c + b), "code_sans_biais": (onehot, c + k),
           "aleatoire": (onehot, c + b + r), "melange": (onehot, c + b + flat(shuffled)),
           "autre_geometrie": (onehot, c + b + flat(kappa[donor])),
           "ecriture": (onehot, c + flat(written)),
           "cycle": (p, c + b + k), "cycle_sans_continus": (p, c + b), "cycle_aleatoire": (p, c + b + r),
           "cycle_sans_forme": (p_mean, c + b + k)}
    for name, dose in DOSES.items():
        vec[name] = (onehot, c + b + dose * k)
    for name, dims in ATTRIBUTES.items():
        part = np.zeros_like(k)
        part[:, dims] = k[:, dims]
        vec[f"code_{name}"] = (onehot, c + b + part)
    vec = {cond: tuple(v.astype(np.float32) for v in vec[cond]) for cond in CONDITIONS}
    return vec, k, r, b


# ----------------------------------------------------------------------------------------------
# Calcul
# ----------------------------------------------------------------------------------------------
def translate_colours(gw, one_hots, attrs, device, batch_size):
    """Couleur (RGB 0-255) de la traduction ; les vecteurs identiques (« propre », « biais ») ne sont traduits
    qu'une fois."""
    rows, inverse = np.unique(np.hstack([one_hots, attrs]), axis=0, return_inverse=True)
    rgb = [measure(translate(gw, rows[s:s + batch_size, :3], rows[s:s + batch_size, 3:], device))
           for s in range(0, len(rows), batch_size)]
    return np.concatenate(rgb)[inverse.ravel()]


def compute(models, img, data_dir, device, batch_size, seed):
    for exp_name, instance, ckpt, colored in models:
        f = data_dir / f"{exp_name}_{instance}.npz"
        if f.exists():
            print(f"Déjà calculé : {f.name}")
            continue
        print(f"Canal continu : {exp_name}/{instance} ({len(img['images'])} images × {len(CONDITIONS)} conditions)",
              flush=True)
        t0 = time.time()
        gw = load_model(ckpt, colored, device)
        raw = run_model(gw, img["images"], device, batch_size)["sorties_decodeur"]
        logits, c_hat = raw[:, :3], raw[:, 3:8]
        vectors, kappa, noise, bias = attribute_vectors(img, logits, c_hat, seed)
        rgb = {f"rgb_{cond}": translate_colours(gw, *v, device, batch_size) for cond, v in vectors.items()}
        outside = {f"hors_{cond}": float((np.abs(v[1]) > 1 + 1e-6).any(1).mean()) for cond, v in vectors.items()}
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **rgb, **outside, logits_forme=logits, attributs_decodes=c_hat,
                            kappa=kappa.astype(np.float32), aleatoire=noise.astype(np.float32),
                            biais=bias.astype(np.float32), config=exp_name, instance=instance, checkpoint=str(ckpt))
        tmp.replace(f)  # écriture atomique : un calcul interrompu ne laisse pas de fichier incomplet
        print(f"  {time.time() - t0:.0f} s", flush=True)
        del gw
        if device.type == "cuda":
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------
# Analyse
# ----------------------------------------------------------------------------------------------
def two_poles(rgb, n_geo, min_coloured=8):
    """Part des teintes colorées à ±30° de l'un des deux pôles de l'axe de leur géométrie (hasard : 1/3), et R2,
    concentration de l'angle double (1 : un seul axe). Validation croisée : l'axe et la contribution à R2 de
    chaque teinte sont évalués sur les autres teintes de la géométrie (sinon l'ajustement gonfle le score)."""
    h, _, s = hls_arrays(rgb.astype(float))
    double = np.exp(2j * np.radians(h)).reshape(n_geo, N_HUES)
    coloured = (s >= S_COLOURED).reshape(n_geo, N_HUES)
    near, conc = [], []
    for g in range(n_geo):
        d = double[g][coloured[g]]
        if len(d) < min_coloured:
            continue
        others = d.sum() - d
        near.append(np.mean(np.cos(np.angle(d) - np.angle(others)) >= 0.5))  # ±30° sur l'axe : ±60° en angle double
        conc.append(np.sqrt(max(0.0, np.mean((d * np.conj(others)).real) / (len(d) - 1))))
    return dict(n=len(near), poles=np.mean(near) if near else np.nan, R2=np.mean(conc) if near else np.nan)


def radial_share(kappa, img):
    """Part de la variance de κ (orientation) dans la direction radiale ; 0,5 si elle est isotrope."""
    k, c = kappa[:, 3:5].astype(float), img["attributs_vrais"][:, 3:5].astype(float)
    return ((k * c).sum(1) ** 2).sum() / (k ** 2).sum()  # (cos, sin) vrais : déjà de norme 1


def analyze_model(z, img, rng):
    """Mesures par condition et verdicts ; le même tirage de géométries sert à toutes les conditions
    (différences appariées)."""
    n_geo = len(img["forme"]) // N_HUES
    draws = rng.integers(0, n_geo, (N_BOOT, n_geo))
    key = dict(config=str(z["config"]), instance=str(z["instance"]))
    rows, boot = [], {}
    for cond in CONDITIONS:
        h, _, s = hls_arrays(z[f"rgb_{cond}"].astype(float))
        dh = circ_diff(h, img["teinte"])
        phase = np.exp(1j * np.radians(dh)).reshape(n_geo, N_HUES).mean(1)
        ok = ((s >= S_COLOURED) & (np.abs(dh) <= 30)).reshape(n_geo, N_HUES).mean(1)
        boot[cond] = phase.real[draws].mean(1)
        lo, hi = np.percentile(boot[cond], [2.5, 97.5])
        t_lo, t_hi = np.percentile(ok[draws].mean(1), [2.5, 97.5])
        mean = phase.mean()
        rows.append(dict(**key, condition=cond, n=len(h), n_geometries=n_geo, T=mean.real, T_lo=lo, T_hi=hi, R=abs(mean),
                         decalage_deg=np.degrees(np.angle(mean)), transmis=ok.mean(), transmis_lo=t_lo,
                         transmis_hi=t_hi, S_mediane=np.median(s), colores=np.mean(s >= S_COLOURED),
                         hors_domaine=float(z[f"hors_{cond}"])))
    by = {r["condition"]: r for r in rows}
    verdicts = {}
    for name, (cond, ref, _) in VERDICTS.items():
        diff = by[cond]["T"] - by[ref]["T"]
        lo, hi = np.percentile(boot[cond] - boot[ref], [2.5, 97.5])
        verdicts[name] = dict(diff=diff, lo=lo, hi=hi, oui=bool(diff >= EFFECT_THRESHOLD and lo > 0))
    k, b = z["kappa"], z["biais"]
    size = dict(norme_kappa=np.median(np.linalg.norm(k, axis=1)), norme_biais=np.median(np.linalg.norm(b, axis=1)),
                **{f"rms_{a}": np.sqrt((k[:, d] ** 2).mean()) for a, d in ATTRIBUTES.items()},
                radial=radial_share(k, img), poles={c: two_poles(z[f"rgb_{c}"], n_geo) for c in ("code", "cycle")})
    return key, by, verdicts, size


def transplant_reference():
    """R̄ des conditions communes dans colour_code_transplant.py (validation)."""
    f = paths.RESULTS_DIR / "publication" / "greffe" / "greffe.csv"
    if not f.exists():
        return {}
    with open(f, encoding="utf-8") as fh:
        return {(r["config"], r["instance"], r["condition"]): float(r["R"]) for r in csv.DictReader(fh)}


def analyze(data_dir, img, out_dir):
    results = []
    for f in sorted(data_dir.glob("*_seed*.npz")):
        if not f.name.endswith(".tmp.npz"):
            with np.load(f) as z:
                results.append(analyze_model(z, img, np.random.default_rng(0)))
    if not results:
        raise SystemExit(f"Aucun résultat dans {data_dir}")
    results.sort(key=lambda r: (CONFIG_ORDER.index(r[0]["config"]), r[0]["instance"]))
    rows = [row for _, by, _, _ in results for row in by.values()]
    with open(out_dir / "resultats.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_synthesis(results, img, out_dir / "synthese.md")
    conditions_figure(results, out_dir / "conditions.png")
    retained = [r for r in results if r[0]["config"] in PAPER_CONFIGS]
    if retained:
        conditions_figure(retained, out_dir / "conditions_article.png")
    dose_figure(results, out_dir / "dose.png")


def label(key):
    return f"{CONFIG_LABELS[key['config']]}, graine {key['instance'][-1]}"


def write_synthesis(results, img, out_file):
    n_geo = len(img["forme"]) // N_HUES
    L = ["# Test causal du canal continu", "",
         f"{len(results)} modèles « vide sémantique » ; {n_geo} géométries × {N_HUES} teintes par modèle. Définitions "
         "et conditions : `experiments/continuous_code_intervention.py`. b : biais de décodage, commun aux 25 teintes "
         "d'une géométrie ; κ : partie de l'écart qui dépend de la teinte ; r : écart aléatoire de même norme que κ. "
         "T = moyenne de cos(h_sortie − h) : transmission de la teinte d'entrée (1 : transmise ; 0 : sans rapport ; "
         "−1 : teinte opposée). IC à 95 % par bootstrap des "
         "géométries.", "", "## Verdicts", "",
         f"« oui » : différence de T d'au moins {fr(EFFECT_THRESHOLD, 1)} et IC à 95 % au-dessus de 0 (critère fixé "
         "avant le calcul). Entre crochets : IC de la différence.", ""]
    L += [f"- **{name}** : T({cond}) − T({ref}) ; {meaning}." for name, (cond, ref, meaning) in VERDICTS.items()]
    L += ["", md_table(["Modèle"] + list(VERDICTS), [
        [label(key)] + [f"{'oui' if v['oui'] else 'non'} : {fr(v['diff'])} [{fr(v['lo'])} ; {fr(v['hi'])}]"
                        for v in verdicts.values()] for key, _, verdicts, _ in results])]
    groups = [("Suffisance et écriture (forme exacte)", ["propre", "biais", "code", "code_sans_biais", "aleatoire",
                                                         "melange", "autre_geometrie", "ecriture"]),
              ("Nécessité (cycle complet)", ["cycle", "cycle_sans_continus", "cycle_aleatoire", "cycle_sans_forme"]),
              ("Dose", ["code_0.25", "code_0.5", "code", "code_1.5", "code_inverse"]),
              ("Quels attributs portent le code ?", ["code", "code_position", "code_taille", "code_orientation"])]
    for title, conds in groups:
        L += ["", f"## {title}", "", "T [IC à 95 %] ; part transmise (S ≥ 0,3 et teinte à ±30°) ; S médiane."]
        if "code_inverse" in conds:
            L[-1] += (" Code inversé : entre parenthèses, décalage moyen de la teinte produite (un code linéaire "
                      "donnerait la teinte opposée, 180°).")
        table = []
        for key, by, _, _ in results:
            cells = [label(key)]
            for cond in conds:
                r = by[cond]
                txt = (f"{fr(r['T'])} [{fr(r['T_lo'])} ; {fr(r['T_hi'])}] ; {fr(100 * r['transmis'], 0)} % ; "
                       f"{fr(r['S_mediane'])}")
                cells.append(txt + (f" ({r['decalage_deg']:.0f}°)" if cond == "code_inverse" else ""))
            table.append(cells)
        L += ["", md_table(["Modèle"] + [CONDITIONS[c] for c in conds], table)]
    def poles(p):
        return f"{fr(p['poles'])} ; {fr(p['R2'])} ({p['n']})" if p["n"] else "–"

    L += ["", "## Deux teintes opposées ? (exploratoire)", "",
          "Part des teintes colorées à ±30° de l'un des deux pôles de l'axe de leur géométrie (hasard : 0,33) ; "
          "concentration R2 sur cet axe (1 : deux teintes opposées au plus) ; entre parenthèses, nombre de "
          "géométries ayant au moins 8 traductions colorées. Un canal limité à deux teintes opposées donnerait "
          "T = 0,64 et 33 % de teintes transmises. Dernière colonne : part de la variance de κ (orientation) dans la "
          "distance de (cos, sin) au cercle unité (0,50 si isotrope).", "",
          md_table(["Modèle", CONDITIONS["code"], CONDITIONS["cycle"], "part radiale de κ"],
                   [[label(key), poles(s["poles"]["code"]), poles(s["poles"]["cycle"]), fr(s["radial"])]
                    for key, _, _, s in results])]
    L += ["", "## Ampleur des écarts", "",
          "Échelle −1 à 1. Dernière colonne : part des vecteurs dont un attribut sort de [−1, 1] (κ ; aléatoire ; "
          "1,5 κ ; inversé) ; une part plus grande pour l'aléatoire affaiblirait ce témoin.", "",
          md_table(["Modèle", "norme de κ (médiane)", "norme de b (médiane)", "κ position (rms)", "κ taille (rms)",
                    "κ orientation (rms)", "hors de [−1, 1]"],
                   [[label(key), fr(s["norme_kappa"], 3), fr(s["norme_biais"], 3)]
                    + [fr(s[f"rms_{a}"], 3) for a in ATTRIBUTES]
                    + [" ; ".join(f"{fr(100 * by[c]['hors_domaine'], 0)} %"
                                  for c in ("code", "aleatoire", "code_1.5", "code_inverse"))]
                    for key, by, _, s in results])]
    ref = transplant_reference()
    checks = [(label(key), by[c]["R"], ref[(key["config"], key["instance"], other)], c)
              for key, by, _, _ in results for c, other in (("code", "continus"), ("cycle", "cycle"))
              if (key["config"], key["instance"], other) in ref]
    if checks:
        L += ["", "## Validation", "",
              "Mêmes conditions dans `colour_code_transplant.py`, sur d'autres images : R̄ attendus égaux, à "
              "l'échantillonnage près.", "",
              md_table(["Modèle", "condition", "ici", "greffe"], [[m, CONDITIONS[c], fr(a), fr(b)]
                                                                for m, a, b, c in checks])]
    out_file.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#d9d8d4", "#fcfcfb"
BLUE, GREY = "#2a78d6", "#8a8984"  # interventions ; témoins
MARKERS = {"seed0": "o", "seed1": "s", "seed2": "^"}


def panels(results, height):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    configs = [c for c in CONFIG_ORDER if any(r[0]["config"] == c for r in results)]
    fig, axes = plt.subplots(1, len(configs), figsize=(2.6 * len(configs) + 3, height), sharex=True, sharey=True,
                             squeeze=False, facecolor=SURFACE)
    for ax, cfg in zip(axes[0], configs):
        ax.set_facecolor(SURFACE)
        ax.set_title(CONFIG_LABELS[cfg], fontsize=10, color=INK)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    return plt, fig, list(zip(axes[0], configs))


def seed_legend(fig, extra):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=7, color=c, label=name) for name, c in extra]
    handles += [Line2D([], [], ls="", marker=m, ms=7, color="white", mec=INK, label=f"graine {s[-1]}")
                for s, m in MARKERS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8.5, frameon=False,
               labelcolor=INK)


def conditions_figure(results, out_file):
    """T par condition ; gris : témoins ; barres : IC à 95 %."""
    controls = {"propre", "biais", "aleatoire", "melange", "autre_geometrie", "cycle_aleatoire"}
    conds = ["propre", "biais", "aleatoire", "melange", "autre_geometrie", "code", "ecriture", None,
             "cycle", "cycle_sans_continus", "cycle_aleatoire", "cycle_sans_forme"]
    plt, fig, axes = panels(results, 5)
    for ax, cfg in axes:
        for key, by, _, _ in (r for r in results if r[0]["config"] == cfg):
            offset = (int(key["instance"][-1]) - 1) * 0.22
            for y, cond in enumerate(conds):
                if cond is None:
                    continue
                r, colour = by[cond], GREY if cond in controls else BLUE
                ax.plot([r["T_lo"], r["T_hi"]], [y + offset] * 2, color=colour, lw=1.4)
                ax.plot(r["T"], y + offset, MARKERS[key["instance"]], ms=7, color=colour, mec=SURFACE, mew=0.8)
        ax.axhline(conds.index(None), color=MUTED, lw=0.6)
        ax.set_xlabel("T = moyenne de cos(écart de teinte)", color=INK, fontsize=8.5)
    ax = axes[0][0]
    ax.set_yticks([i for i, c in enumerate(conds) if c], [CONDITIONS[c] for c in conds if c])
    ax.set_xlim(-0.25, 1.05)
    ax.set_ylim(len(conds) - 0.4, -0.6)
    fig.suptitle("Teinte d'entrée transmise selon ce qui est placé dans les attributs", fontsize=12, color=INK)
    seed_legend(fig, [("intervention", BLUE), ("témoin", GREY)])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_file, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def dose_figure(results, out_file):
    """Part des traductions de la bonne teinte selon la dose de κ ; gris : aléatoire de même norme (dose 1)."""
    doses = [(0.0, "biais")] + sorted((d, c) for c, d in DOSES.items() if d > 0)
    plt, fig, axes = panels(results, 3.8)
    for ax, cfg in axes:
        for key, by, _, _ in (r for r in results if r[0]["config"] == cfg):
            marker = MARKERS[key["instance"]]
            ax.plot([d for d, _ in doses], [100 * by[c]["transmis"] for _, c in doses], marker=marker, ms=7, lw=2,
                    color=BLUE, mec=SURFACE, mew=0.8)
            ax.plot(1, 100 * by["aleatoire"]["transmis"], marker, ms=7, color=GREY, mec=SURFACE, mew=0.8, zorder=3)
        ax.set_xlabel("dose de κ (1 : écart réel)", color=INK, fontsize=9)
    axes[0][0].set_ylabel("traductions de la bonne teinte (%)", color=INK, fontsize=9)
    axes[0][0].set_ylim(-3, 103)
    fig.suptitle("Dose-réponse du code continu (forme exacte)", fontsize=12, color=INK)
    seed_legend(fig, [("code κ", BLUE), ("aléatoire, même norme", GREY)])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_file, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", action="append", help="Configuration(s) (défaut : les cinq)")
    ap.add_argument("--max-models", type=int, default=None)
    ap.add_argument("--per-shape", type=int, default=64, help="Géométries par forme (× 25 teintes ; 64 -> 4 800 images)")
    ap.add_argument("--seed", type=int, default=0, help="Graine des géométries et des écarts aléatoires")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--out", type=Path, default=paths.RESULTS_DIR / "publication" / "canal_continu")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = ap.parse_args()
    if args.per_shape < 2:
        ap.error("--per-shape : au moins 2 (la condition « autre géométrie » a besoin d'un donneur)")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = args.out / "donnees"
    img = load_geometries(data_dir, args.per_shape, args.seed)
    if not args.analyze_only:
        models = thesis_models(args.experiment, include_controls=False)[:args.max_models]
        compute(models, img, data_dir, torch.device(args.device), args.batch_size, args.seed)
    analyze(data_dir, img, args.out)
    print(f"\nRésultats dans {args.out}")


if __name__ == "__main__":
    main()
