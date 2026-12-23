"""Le test causal des écarts continus (`continuous_code_intervention.py`) refait sur des géométries nouvelles.

Géométries tirées de façon continue, comme à l'entraînement, et non sur la grille du jeu de
test ; 25 teintes de l'article pour chacune. Mêmes conditions, mêmes critères, même code d'analyse.

S'y ajoute une analyse exploratoire, décidée après l'échec du test C : de combien chaque écart déplace-t-il la
couleur (distance dans le plan de chrominance à la traduction des attributs exacts), à côté de ce qu'il transmet (T) ?
Le test C comparait des déplacements ; un canal peut déplacer la couleur sans transmettre de teinte.

    python experiments/continuous_code_new_images.py --out DOSSIER --images-only
    python experiments/continuous_code_new_images.py --out DOSSIER [--experiment base_params] [--instance seed0] [--analyze-only]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "SSD_eval"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
import continuous_code_intervention as cci  # noqa: E402
from new_image_tests import draw_parallel, true_attributes  # noqa: E402
from shape_noise_sweep import CONFIG_LABELS, hls_arrays, md_table, opponent, thesis_models  # noqa: E402
from SSD_utils import generate_fixed_colors  # noqa: E402

SEED = 20261224
MOVES = {"biais": "biais b", "code": "b + κ", "aleatoire": "b + aléatoire", "melange": "b + κ d'autres teintes",
         "autre_geometrie": "b + κ d'une autre géométrie"}


def make_images(f, per_shape):
    from simple_shapes_dataset.cli.utils import generate_dataset
    np.random.seed(SEED)
    d = generate_dataset(per_shape * 30, 7, 14, 46, 256, 32)
    pick = np.concatenate([np.where(d.classes == s)[0][:per_shape] for s in range(3)])
    assert len(pick) == 3 * per_shape
    n = cci.N_HUES
    palette = np.asarray(generate_fixed_colors(n)[0])
    shape, loc, size, rot = (np.repeat(np.asarray(v)[pick], n, axis=0)
                             for v in (d.classes, d.locations, d.sizes, d.rotations))
    colour = np.tile(np.arange(n), len(pick))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, images=draw_parallel((shape, loc, size, rot, palette[colour])), numero=np.arange(len(shape)),
                        forme=shape, geometrie=np.repeat(np.arange(len(pick)), n), color_index=colour,
                        attributs_vrais=true_attributes(loc, size, rot),
                        teinte=hls_arrays(palette.astype(float))[0][colour], par_forme=per_shape, graine=SEED)


def displacement_table(data_dir, img):
    rows = []
    for config in cci.CONFIG_ORDER:
        for f in sorted(data_dir.glob(f"{config}_seed*.npz")):
            with np.load(f) as z:
                plane = {c: np.column_stack(opponent(z[f"rgb_{c}"].astype(float))) for c in ("propre", *MOVES)}
                cells = []
                for c in MOVES:
                    move = np.linalg.norm(plane[c] - plane["propre"], axis=1).mean()
                    h = hls_arrays(z[f"rgb_{c}"].astype(float))[0]
                    t = np.cos(np.radians(h - img["teinte"])).mean()
                    cells.append(f"{move:.0f} ; {t:.2f}".replace(".", ","))
                rows.append([f"{CONFIG_LABELS[config]} graine {f.stem[-1]}", *cells])
    return md_table(["Déplacement ; T", *MOVES.values()], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--experiment", action="append")
    ap.add_argument("--instance", help="seed0, seed1 ou seed2 (défaut : les trois), pour calculer en parallèle")
    ap.add_argument("--per-shape", type=int, default=32, help="Géométries par forme")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--images-only", action="store_true")
    args = ap.parse_args()
    data_dir = args.out / "donnees"
    if not (data_dir / "images.npz").exists():
        make_images(data_dir / "images.npz", args.per_shape)
    if args.images_only:
        return
    img = cci.load_geometries(data_dir, args.per_shape, SEED)
    if not args.analyze_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = [m for m in thesis_models(args.experiment, include_controls=False) if args.instance in (None, m[1])]
        cci.compute(models, img, data_dir, device, 512, SEED)
        return
    cci.analyze(data_dir, img, args.out)
    (args.out / "deplacement.md").write_text(displacement_table(data_dir, img) + "\n", encoding="utf-8")
    print((args.out / "deplacement.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
