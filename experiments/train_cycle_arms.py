"""Entraînement des tests D et E de `paper/protocole_tests.md` : 20 Global Workspaces en parallèle.

Un seul processus entraîne tous les modèles ensemble (produits matriciels par lots), avec les données en
mémoire du GPU. Architecture, initialisation, pertes, optimiseur et planning sont ceux de SSD_Train.py ;
`experiments/check_train_cycle_arms.py` vérifie que pertes et gradients sont ceux de `shimmer`. Le script ne
dépend que de torch et numpy, pour tourner tel quel sur Colab.

Bras (5 graines chacun, 10 à 14 ; même graine = même initialisation et mêmes lots dans tous les bras) :
  cycle0, cycle1, cycle10 : poids de la perte de cycle 0, 1 et 10 (test D) ;
  onehot10                : poids 10, formes décodées remplacées par leur one-hot dans le cycle (test E).

    python experiments/train_cycle_arms.py --prepare --dataset DOSSIER --vae domain_v.ckpt --data donnees.npz
    python experiments/train_cycle_arms.py --data donnees.npz --out modeles --time-trial
    python experiments/train_cycle_arms.py --data donnees.npz --out modeles          # reprend où il s'est arrêté
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ARMS = {"cycle0": (0.0, False), "cycle1": (1.0, False), "cycle10": (10.0, False), "onehot10": (10.0, True)}
SEEDS = (10, 11, 12, 13, 14)
HIDDEN, WORKSPACE, LATENT, ATTR = 256, 12, 12, 8
SIZES = {  # réseaux du GW : (entrée, sortie) de chaque couche linéaire
    "enc_v": [(LATENT, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, WORKSPACE)],
    "enc_attr": [(ATTR, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, WORKSPACE)],
    "dec_v": [(WORKSPACE, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, LATENT)],
    # deux couches cachées, puis deux têtes (3 formes, 5 attributs continus) réunies en une matrice
    "dec_attr": [(WORKSPACE, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, ATTR)],
}
COEF_TRANSLATION, COEF_CONTRASTIVE, COEF_DEMI = 1.0, 0.1, 1.0
LOGIT_SCALE = 1 / 0.07
BATCH, MAX_STEPS = 2056, 300_000
LR, MAX_LR, WEIGHT_DECAY, PCT_START = 1e-5, 1.5e-4, 1e-6, 0.03


# ----------------------------------------------------------------------------------------------
# Données
# ----------------------------------------------------------------------------------------------
def attributes(labels):
    """Entrée « attributs sans couleur » : one-hot de la forme, x, y, taille, cos et sin de l'orientation."""
    cls, x, y, size, rot = labels[:, :5].T
    cont = [(x - 7) / 18 * 2 - 1, (y - 7) / 18 * 2 - 1, (size - 7) / 7 * 2 - 1, np.cos(rot), np.sin(rot)]
    return np.column_stack([np.eye(3)[cls.astype(int)], *cont]).astype(np.float32)


class Encoder(torch.nn.Module):
    """Partie « image -> latent moyen » du VAE, relue directement dans domain_v.ckpt."""

    def __init__(self, checkpoint):
        super().__init__()
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        prefix = next(k for k in state if k.endswith("encoder.layers.0.weight"))[:-len("layers.0.weight")]
        state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        layers = []
        for i in range(4):
            w = state[f"layers.{3 * i}.weight"]
            layers += [torch.nn.Conv2d(w.shape[1], w.shape[0], w.shape[2], stride=2, padding=1,
                                       bias=f"layers.{3 * i}.bias" in state),
                       torch.nn.BatchNorm2d(w.shape[0]), torch.nn.ReLU()]
        self.layers = torch.nn.Sequential(*layers)
        self.q_mean = torch.nn.Linear(*reversed(state["q_mean.weight"].shape))
        self.load_state_dict({k: v for k, v in state.items() if not k.startswith("q_logvar")})
        self.eval()

    def forward(self, x):
        return self.q_mean(self.layers(x).flatten(1))


def read_image(path):
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def prepare(dataset, vae, out, split, device):
    """Latents du VAE et attributs du jeu d'entraînement, dans un seul fichier."""
    from concurrent.futures import ProcessPoolExecutor
    # l'archive contient parfois 1 000 000 d'images ; `shapesd download` n'en garde que les 500 000 premières
    labels = np.load(dataset / f"{split}_labels.npy")[:500_000]
    encoder = Encoder(vae).to(device)
    files = [dataset / split / f"{i}.png" for i in range(len(labels))]
    latents, t0 = [], time.time()
    with ProcessPoolExecutor(os.cpu_count()) as pool, torch.no_grad():
        for start in range(0, len(files), 10_000):
            images = np.stack(list(pool.map(read_image, files[start:start + 10_000], chunksize=250)))
            for chunk in np.array_split(images, 10):
                x = torch.from_numpy(chunk).to(device).permute(0, 3, 1, 2).float() / 255
                latents.append(encoder(x).cpu().numpy())
            print(f"\r{start + len(images)}/{len(files)} images ({time.time() - t0:.0f} s)", end="", flush=True)
    np.savez(out, latents=np.concatenate(latents), attributs=attributes(labels))
    print(f"\nÉcrit : {out}")


# ----------------------------------------------------------------------------------------------
# Modèles
# ----------------------------------------------------------------------------------------------
def init_layer(rows, cols, seed):
    """Kaiming normal (fan_out, relu), générateur réinitialisé à chaque couche comme dans SSD_Train.py."""
    w = torch.empty(rows, cols)
    torch.nn.init.kaiming_normal_(w, mode="fan_out", nonlinearity="relu",
                                  generator=torch.Generator().manual_seed(seed))
    return w


def init_params(seeds):
    """Poids {réseau.couche: (modèles, entrée, sortie)} et biais {(modèles, 1, sortie)}."""
    params = {}
    for net, sizes in SIZES.items():
        for i, (n_in, n_out) in enumerate(sizes):
            heads = (3, 5) if (net, i) == ("dec_attr", 2) else (n_out,)
            weights = [torch.cat([init_layer(h, n_in, s) for h in heads]).T for s in seeds]
            params[f"{net}.{i}.w"] = torch.stack(weights)
            params[f"{net}.{i}.b"] = torch.zeros(len(seeds), 1, n_out)
    return params


def mlp(params, net, x):
    n = len(SIZES[net])
    for i in range(n):
        x = torch.baddbmm(params[f"{net}.{i}.b"], x, params[f"{net}.{i}.w"])
        if i < n - 1:
            x = torch.relu(x)
    return x


def encode(params, domain, x):
    """Projection dans l'espace de travail avant fusion (la fusion est une tanh)."""
    return mlp(params, f"enc_{domain}", x)


def decode_attr(params, z):
    """Log-probabilités des formes et attributs continus."""
    out = mlp(params, "dec_attr", z)
    return torch.cat([F.log_softmax(out[..., :3], dim=-1), torch.tanh(out[..., 3:])], dim=-1)


# ----------------------------------------------------------------------------------------------
# Pertes (une valeur par modèle)
# ----------------------------------------------------------------------------------------------
def loss_v(pred, target):
    return ((pred - target) ** 2).mean((1, 2))


def loss_attr(pred, target):
    cross_entropy = -(pred[..., :3] * target[..., :3]).sum(-1).mean(1)
    return cross_entropy + ((pred[..., 3:] - target[..., 3:]) ** 2).mean((1, 2))


def loss_contrastive(x, y):
    logits = LOGIT_SCALE * F.normalize(x, dim=-1) @ F.normalize(y, dim=-1).transpose(1, 2)
    diagonal = torch.diagonal(logits, dim1=1, dim2=2)
    return 0.5 * sum((torch.logsumexp(logits, d) - diagonal).mean(1) for d in (1, 2))


def losses(params, v, attr, pair_v, pair_attr, onehot):
    """Pertes de GWLosses2Domains. onehot (modèles,) : formes décodées passées en one-hot dans le cycle."""
    z_v, z_attr = torch.tanh(encode(params, "v", v)), torch.tanh(encode(params, "attr", attr))
    attr_from_v, v_from_attr = decode_attr(params, z_v), mlp(params, "dec_v", z_attr)
    demi = (loss_v(mlp(params, "dec_v", z_v), v) + loss_attr(decode_attr(params, z_attr), attr)) / 2
    hard = F.one_hot(attr_from_v[..., :3].argmax(-1), 3).to(attr_from_v.dtype)
    shapes = torch.where(onehot[:, None, None], hard, attr_from_v[..., :3].exp())
    through_attr = torch.cat([shapes, attr_from_v[..., 3:]], dim=-1)
    cycle_v = mlp(params, "dec_v", torch.tanh(encode(params, "attr", through_attr)))
    cycle_attr = decode_attr(params, torch.tanh(encode(params, "v", v_from_attr)))
    cycle = (loss_v(cycle_v, v) + loss_attr(cycle_attr, attr)) / 2
    pre_v, pre_attr = encode(params, "v", pair_v), encode(params, "attr", pair_attr)
    translation = (loss_attr(decode_attr(params, torch.tanh(pre_v)), pair_attr)
                   + loss_v(mlp(params, "dec_v", torch.tanh(pre_attr)), pair_v)) / 2
    return dict(demi=demi, cycle=cycle, translation=translation, contrastive=loss_contrastive(pre_v, pre_attr))


def total_loss(parts, cycle_weight):
    """Moyenne des pertes pondérées de poids non nul (combine_loss de shimmer)."""
    total = (COEF_DEMI * parts["demi"] + COEF_TRANSLATION * parts["translation"]
             + COEF_CONTRASTIVE * parts["contrastive"])
    # à poids nul, le cycle n'entre pas dans le graphe des gradients (ni par un NaN éventuel)
    cycle = torch.where(cycle_weight > 0, parts["cycle"], torch.zeros_like(parts["cycle"]))
    return (total + cycle_weight * cycle) / (3 + (cycle_weight > 0).float())


# ----------------------------------------------------------------------------------------------
# Entraînement
# ----------------------------------------------------------------------------------------------
class Batches:
    """Lots tirés sans remise à chaque époque, par graine et par groupe (images, attributs, paires)."""

    def __init__(self, n, seeds, batch, device):
        self.n, self.seeds, self.batch, self.device = n, seeds, batch, device
        self.steps_per_epoch, self.epoch = n // batch, None

    def __call__(self, step):
        epoch, k = divmod(step, self.steps_per_epoch)
        if epoch != self.epoch:
            orders = []
            for group in range(3):
                for seed in self.seeds:
                    g = torch.Generator(self.device).manual_seed(1_000_003 * seed + 3 * epoch + group)
                    orders.append(torch.randperm(self.n, generator=g, device=self.device))
            self.order, self.epoch = torch.stack(orders).view(3, len(self.seeds), -1), epoch
        return self.order[:, :, k * self.batch:(k + 1) * self.batch]


def state_files(out):
    """Deux fichiers d'état écrits à tour de rôle : une coupure pendant l'écriture de l'un laisse l'autre intact.
    Ils sont réécrits sur place, sans suppression, pour ne pas remplir la corbeille de Drive."""
    return [out / "etat_0.pt", out / "etat_1.pt"]


def load_state(out):
    """(état lisible le plus avancé, numéro du fichier à écrire ensuite) ; (None, 0) s'il n'y en a pas."""
    states = {}
    for k, f in enumerate(state_files(out)):
        if f.exists():
            try:
                states[k] = torch.load(f, map_location="cpu", weights_only=False)
            except Exception as e:  # fichier tronqué par une coupure
                print(f"{f.name} illisible, ignoré ({type(e).__name__})")
    if not states:
        if any(f.exists() for f in state_files(out)):
            raise SystemExit("Aucun état lisible : vérifier le dossier --out avant de tout recommencer.")
        return None, 0
    k = max(states, key=lambda i: states[i]["step"])
    return states[k], 1 - k


def truncate_log(log, step):
    """Retire de pertes.csv les lignes écrites après l'état repris (elles seront recalculées)."""
    if log.exists():
        lines = [x for x in log.read_text().splitlines(True) if x.endswith("\n") and int(x.split(",")[0]) <= step]
        log.write_text("".join(lines))


def train(args, device):
    data = np.load(args.data)
    latents, attrs = (torch.from_numpy(data[k]).float().to(device) for k in ("latents", "attributs"))
    names = [(arm, seed) for arm in ARMS for seed in SEEDS]
    weight = torch.tensor([ARMS[a][0] for a, _ in names], device=device)
    onehot = torch.tensor([ARMS[a][1] for a, _ in names], device=device)
    params = {k: p.to(device).requires_grad_() for k, p in init_params([s for _, s in names]).items()}
    optimizer = torch.optim.AdamW(params.values(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, MAX_LR, args.max_steps, pct_start=PCT_START,
                                                    div_factor=.38, final_div_factor=5)
    batches = Batches(len(latents), SEEDS, args.batch, device)
    args.out.mkdir(parents=True, exist_ok=True)
    log, first = args.out / "pertes.csv", 0
    state, slot = (None, 0) if args.time_trial else load_state(args.out)
    if state is not None:
        if state["max_steps"] != args.max_steps or state["batch"] != args.batch:
            raise SystemExit("L'état enregistré vient d'un entraînement d'une autre durée : choisir un autre --out.")
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(state["params"][k])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first = state["step"]
        print(f"Reprise au pas {first}", flush=True)
    if not args.time_trial:
        truncate_log(log, first)
    trial = (50, 350)  # pas d'échauffement, puis fin de l'essai
    last = trial[1] if args.time_trial else args.max_steps
    t0 = time.time()
    for step in range(first, last):
        if args.time_trial and step == trial[0]:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        # un lot par graine, le même pour tous les bras
        i_v, i_attr, i_pair = (i.repeat(len(ARMS), 1) for i in batches(step))
        parts = losses(params, latents[i_v], attrs[i_attr], latents[i_pair], attrs[i_pair], onehot)
        optimizer.zero_grad(set_to_none=True)
        total = total_loss(parts, weight)
        total.sum().backward()  # modèles indépendants : la somme redonne le gradient de chacun
        torch.nn.utils.clip_grad_value_(params.values(), 1.0)
        optimizer.step()
        scheduler.step()
        done = step + 1
        if args.time_trial:
            continue
        if done % args.log_every == 0 or done == last:
            values = {k: v.tolist() for k, v in parts.items()}
            if not torch.isfinite(total).all():
                raise SystemExit(f"Perte non finie au pas {done} : {total.tolist()}")
            with open(log, "a") as fh:
                for m, (arm, seed) in enumerate(names):
                    fh.write(f"{done},{arm},{seed}," + ",".join(f"{values[k][m]:.6g}" for k in values) + "\n")
            rate = (time.time() - t0) / (done - first)
            print(f"pas {done}/{last} ; reste {rate * (last - done) / 3600:.1f} h", flush=True)
        if done % args.save_every == 0 or done == last:
            torch.save(dict(step=done, max_steps=args.max_steps, batch=args.batch, names=names,
                            params={k: p.detach() for k, p in params.items()},
                            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()),
                       state_files(args.out)[slot])
            slot = 1 - slot
    if args.time_trial:
        if device.type == "cuda":
            torch.cuda.synchronize()
        per_step = (time.time() - t0) / (trial[1] - trial[0])
        print(f"{1000 * per_step:.1f} ms par pas pour {len(names)} modèles ; {args.max_steps} pas : "
              f"{per_step * args.max_steps / 3600:.1f} h")
        if not all(torch.isfinite(v).all() for v in parts.values()):
            raise SystemExit("Perte non finie pendant l'essai.")
        return
    torch.save(dict(names=names, step=last, params={k: p.detach().cpu() for k, p in params.items()}),
               args.out / "modeles.pt")
    print(f"Terminé : {args.out / 'modeles.pt'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--prepare", action="store_true", help="écrit --data à partir de --dataset et --vae")
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--vae", type=Path)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", type=Path, default=Path("modeles_DE"))
    ap.add_argument("--time-trial", action="store_true", help="350 pas, sans rien enregistrer")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=10_000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.prepare:
        return prepare(args.dataset, args.vae, args.data, args.split, device)
    train(args, device)


if __name__ == "__main__":
    main()
