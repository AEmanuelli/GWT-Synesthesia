"""Étape 5 du notebook Tests_DE_Colab.ipynb, lançable depuis un terminal sans onglet Colab ouvert.

S'exécute sur la machine Colab, envoyé par le Colab CLI (https://github.com/googlecolab/google-colab-cli) :

    colab new -s gw --gpu L4
    colab drivemount -s gw                                          # autoriser Drive dans le navigateur
    colab exec -s gw --timeout 0 -f experiments/colab_train.py      # environ 13 h ; relancer pour reprendre

Pourquoi pas `colab run --gpu L4` : cette commande ne sait pas monter Drive, et elle rend la machine si la
connexion du terminal tombe ; tout serait perdu. Avec `colab exec`, le calcul reste dans le noyau de la machine
et l'état sur Drive.

Données : lues dans Drive (GWT_tests_DE/donnees_entrainement.npz, écrit par l'étape 3), copiées sur le disque de
la machine. État : GWT_tests_DE/modeles/etat_0.pt et etat_1.pt à tour de rôle, tous les 10 000 pas (26 min sur L4).
Si la session s'arrête (12 h au plus hors Pro+), refaire les trois commandes : le calcul repart du dernier état.
Journal : GWT_tests_DE/modeles/journal.txt. Résultat : GWT_tests_DE/modeles/modeles.pt.
La machine est rendue à la fin, réussie ou non, pour ne pas consommer d'unités.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DRIVE = Path(os.environ.get("GWT_DRIVE", "/content/drive/MyDrive/GWT_tests_DE"))
LOCAL = Path(os.environ.get("GWT_LOCAL", "/content"))
REPO_URL = "https://github.com/AEmanuelli/GWT-Synesthesia"
BRANCH = "claude/project-thread-84jlw5"
N_TRAIN = 500_000


def stream(command, log):
    """Lance la commande en recopiant sa sortie à l'écran et dans le journal."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        try:
            print(line, end="", flush=True)
        except OSError:  # terminal déconnecté : le calcul continue
            pass
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(line)
    return process.wait()


def train():
    import numpy as np
    import torch
    source, out = DRIVE / "donnees_entrainement.npz", DRIVE / "modeles"
    if not source.exists():
        raise RuntimeError(f"{source} absent : monter Drive (colab drivemount) et faire l'étape 3 du notebook.")
    if not torch.cuda.is_available():
        raise RuntimeError("Pas de GPU sur cette machine.")
    out.mkdir(exist_ok=True)
    data, repo = LOCAL / "donnees_entrainement.npz", LOCAL / "GWT-Synesthesia"
    shutil.copyfile(source, data)
    with np.load(data) as d:
        shapes = {k: d[k].shape for k in d.files}
    if shapes != {"latents": (N_TRAIN, 12), "attributs": (N_TRAIN, 8)}:
        raise RuntimeError(f"Données inattendues : {shapes}")
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", "-b", BRANCH, REPO_URL, str(repo)], check=True)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    log = out / "journal.txt"
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} UTC, {torch.cuda.get_device_name(0)}, "
                 f"torch {torch.__version__}, commit {commit.stdout.strip()}\n")
    code = stream([sys.executable, "-u", str(repo / "experiments" / "train_cycle_arms.py"),
                   "--data", str(data), "--out", str(out)], log)
    if code:
        raise RuntimeError(f"Entraînement arrêté (code {code}) : voir {log}")


def release():
    """Attend que Drive ait tout reçu, puis rend la machine."""
    try:
        from google.colab import drive, runtime
        drive.flush_and_unmount()
        runtime.unassign()
    except Exception as e:
        print(f"Machine non rendue ({e}) : lancer `colab stop -s gw`.")


if __name__ == "__main__":
    try:
        train()
    finally:
        release()
