"""La teinte varie-t-elle de proche en proche quand le résidu passe d'une forme absente à l'autre ?

Carte du code (`colour_code_map.py`) : 41 répartitions w, donc des pas de 2,5 % du résidu. Pour chaque paire de
répartitions voisines, à même géométrie et même masse (0,7 à 1,3 %), toutes deux colorées (S >= 0,3) : écart de teinte.
Analyse exploratoire, sans critère fixé d'avance.

    python experiments/hue_continuity.py [--data results/publication/carte/donnees]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "SSD_eval"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
import paths  # noqa: E402
from shape_noise_sweep import CONFIG_LABELS, circ_diff, hls_arrays, md_table  # noqa: E402


def neighbour_steps(meta, rgb, k=1):
    """Écarts absolus de teinte entre répartitions distantes de k pas."""
    h, _, s = hls_arrays(rgb.astype(float))
    rows = {(int(e), round(float(m), 7), round(w * 40)): i for i, (e, _, _, m, w) in enumerate(meta) if 0.007 < m < 0.013}
    pairs = [(i, rows[e, m, w + k]) for (e, m, w), i in rows.items() if (e, m, w + k) in rows]
    return np.array([abs(circ_diff(h[j], h[i])) for i, j in pairs if min(s[i], s[j]) >= 0.3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=paths.RESULTS_DIR / "publication" / "carte" / "donnees")
    rows = []
    for f in sorted(ap.parse_args().data.glob("*_seed*.npz")):
        with np.load(f) as z:
            for k in (1, 7):  # 7 pas : environ l'écart entre deux directions voisines du balayage
                d = neighbour_steps(z["meta"], z["rgb"], k)
                rows.append([f"{CONFIG_LABELS[str(z['config'])]} graine {str(z['instance'])[-1]}", f"{k * 2.5:.1f} %".replace(".", ","),
                             len(d), *(f"{np.percentile(d, q):.0f}°" for q in (50, 95, 100))])
    print(md_table(["Modèle", "Pas de répartition", "Paires", "Écart médian", "95e centile", "Maximum"], rows))


if __name__ == "__main__":
    main()
