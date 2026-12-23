"""Vérifie que train_cycle_arms.py calcule les mêmes pertes et gradients que l'entraînement d'origine.

Construit le GW de SSD_Train.py (shimmer) avec une graine, compare son initialisation à celle de
train_cycle_arms.py, puis, sur les poids d'un modèle publié et sur des données aléatoires, compare les quatre
pertes, la perte totale et les gradients. Vérifie aussi l'encodeur du VAE relu sans shimmer, et que la
variante one-hot annule le gradient du cycle vers les formes décodées.

    python experiments/check_train_cycle_arms.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "SSD_eval"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))
import paths  # noqa: E402
import device_compat  # noqa: E402,F401
import train_cycle_arms as tca  # noqa: E402
from shape_noise_sweep import load_model, thesis_models  # noqa: E402


def linear_layers(gw):
    """Couches linéaires du GW, dans l'ordre et sous les noms de train_cycle_arms.py."""
    out = {}
    for name, modules in (("enc", gw.gw_mod.gw_encoders), ("dec", gw.gw_mod.gw_decoders)):
        for domain, key in (("v_latents", "v"), ("attr", "attr")):
            layers = [m for m in modules[domain].modules() if isinstance(m, nn.Linear)]
            if (name, key) == ("dec", "attr"):
                layers = [(layers[0],), (layers[1],), (layers[2], layers[3])]
            else:
                layers = [(m,) for m in layers]
            for i, group in enumerate(layers):
                out[f"{name}_{key}.{i}"] = group
    return out


def as_params(gw, attribute="data"):
    get = lambda t: t.data if attribute == "data" else t.grad  # noqa: E731
    params = {}
    for key, group in linear_layers(gw).items():
        params[f"{key}.w"] = torch.cat([get(m.weight) for m in group]).T[None].clone()
        params[f"{key}.b"] = torch.cat([get(m.bias) for m in group])[None, None].clone()
    return params


def init_like_ssd_train(gw, seed):
    """init_weights de SSD_Train.py."""
    for group in linear_layers(gw).values():
        for m in group:
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu",
                                    generator=torch.Generator().manual_seed(seed))
            nn.init.constant_(m.bias, 0)


def check(label, gap, limit):
    print(f"{'ok ' if gap <= limit else 'ÉCHEC'} {label} : écart {gap:.1e} (limite {limit:.0e})")
    return gap <= limit


def main():
    from shimmer.modules.losses import GWLosses2Domains
    torch.manual_seed(0)
    ok = True
    _, _, ckpt, _ = thesis_models(["high_cycles"], include_controls=False)[0]
    gw = load_model(ckpt, False, torch.device("cpu"))
    n = 512
    shapes = torch.eye(3)
    batch = lambda: torch.cat([shapes[torch.randint(3, (n,))], torch.rand(n, 5) * 2 - 1], 1)  # noqa: E731
    v, attr, pair_v, pair_attr = torch.randn(n, 12), batch(), torch.randn(n, 12), batch()
    latents = {frozenset(["v_latents"]): {"v_latents": v}, frozenset(["attr"]): {"attr": attr},
               frozenset(["v_latents", "attr"]): {"v_latents": pair_v, "attr": pair_attr}}
    for p in gw.gw_mod.parameters():
        p.requires_grad_(True)
    for weight in (0.0, 1.0, 10.0):
        coefs = {"translations": 1.0, "contrastives": 0.1, "demi_cycles": 1.0, "cycles": weight}
        reference = GWLosses2Domains(gw.gw_mod, gw.selection_mod, gw.domain_mods, coefs, gw.loss_mod.contrastive_fn)
        out = reference.step(latents, latents, "train")
        gw.gw_mod.zero_grad()
        out.loss.backward()
        params = {k: p.requires_grad_() for k, p in as_params(gw).items()}
        parts = tca.losses(params, v[None], attr[None], pair_v[None], pair_attr[None], torch.tensor([False]))
        total = tca.total_loss(parts, torch.tensor([weight]))
        total.sum().backward()
        names = dict(demi="demi_cycles", cycle="cycles", translation="translations", contrastive="contrastives")
        gap = max(abs(parts[k].item() / out.metrics[name].item() - 1) for k, name in names.items())
        ok &= check(f"poids {weight:g}, quatre pertes (relatif)", gap, 1e-5)
        ok &= check(f"poids {weight:g}, perte totale (relatif)", abs(total.item() / out.loss.item() - 1), 1e-5)
        grads = as_params(gw, "grad")
        gap = max(((params[k].grad - g).norm() / g.norm()).item() for k, g in grads.items())
        ok &= check(f"poids {weight:g}, gradients (relatif)", gap, 1e-4)
    # Variante one-hot : la perte de cycle « image » n'atteint plus la tête des formes
    params = {k: p.requires_grad_() for k, p in as_params(gw).items()}
    grads = {}
    for onehot in (False, True):
        z = torch.tanh(tca.encode(params, "v", v[None]))
        head = params["dec_attr.2.w"]
        parts = tca.losses(params, v[None], attr[None], pair_v[None], pair_attr[None], torch.tensor([onehot]))
        cycle_attr = tca.loss_attr(tca.decode_attr(params, torch.tanh(tca.encode(params, "v", tca.mlp(
            params, "dec_v", torch.tanh(tca.encode(params, "attr", attr[None])))))), attr[None])
        cycle_v = 2 * parts["cycle"] - cycle_attr
        grads[onehot] = torch.autograd.grad(cycle_v.sum(), head)[0][..., :3].norm().item()
        del z
    ok &= check("one-hot, gradient du cycle vers les formes (rapporté au cycle normal)",
                grads[True] / grads[False], 1e-4)
    # Initialisation
    init_like_ssd_train(gw, 11)
    mine = tca.init_params([11])
    ok &= check("initialisation", max((mine[k] - p).abs().max().item() for k, p in as_params(gw).items()), 0)
    # Encodeur du VAE
    x = torch.rand(64, 3, 32, 32)
    with torch.no_grad():
        gap = (tca.Encoder(paths.DOMAIN_V_CKPT)(x) - gw.domain_mods["v_latents"].visual_module.encode(x)).abs().max()
    ok &= check("latents du VAE", gap.item(), 1e-5)
    # Attributs
    from simple_shapes_dataset.domain import Attribute
    from simple_shapes_dataset.pre_process import NormalizeAttributes, attribute_to_tensor
    labels = np.array([[2, 9, 23, 13, 4.2] + [0] * 7, [0, 24, 7, 7, 0.3] + [0] * 7])
    for row, mine in zip(labels, tca.attributes(labels)):
        t = [torch.tensor(float(r)) for r in row]
        raw = Attribute(t[0].long(), *t[1:5], *([torch.tensor(0.)] * 3), None)
        shape, cont = attribute_to_tensor(NormalizeAttributes(image_size=32)(raw))
        ok &= check("attributs", np.abs(np.r_[shape.numpy(), cont.numpy()[:5]] - mine).max(), 1e-6)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
