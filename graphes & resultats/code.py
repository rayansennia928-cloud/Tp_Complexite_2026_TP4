"""Exploitation des mesures de test_resultat.c : tableaux (Pandas) et graphiques (Matplotlib).
Usage : python analyse_tris.py resultats_tache2.csv
Aucune donnee n'est inventee : tout provient du CSV.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = sys.argv[1] if len(sys.argv) > 1 else "resultats_tache2.csv"
ALGOS = ["TriBulle", "TriBulleOpt", "TriGnome", "TriBase", "TriRapide", "TriTas"]
NOMS = {"TriBulle": "Tri à bulles", "TriBulleOpt": "Tri à bulles optimisé",
        "TriGnome": "Tri Gnome", "TriBase": "Tri par distribution (base)",
        "TriRapide": "Tri rapide", "TriTas": "Tri par tas"}
CAS = ["Meilleur", "Aleatoire", "Pire"]
LIBCAS = {"Meilleur": "Meilleur cas", "Aleatoire": "Cas aléatoire (moyen)", "Pire": "Pire cas"}
STYLE_CAS = {"Meilleur": ("tab:green", "o", "--"), "Aleatoire": ("tab:blue", "s", "-"),
             "Pire": ("tab:red", "^", "-.")}
COUL = dict(zip(ALGOS, ["tab:red", "tab:orange", "tab:olive", "tab:green", "tab:blue", "tab:purple"]))
MARK = dict(zip(ALGOS, ["o", "s", "^", "D", "v", "P"]))
REP = 10  # NB_ESSAIS dans test_resultat.c

df = pd.read_csv(CSV)
df["Cas"] = pd.Categorical(df["Cas"], CAS, ordered=True)

# ---------- Tableaux ----------
for a in ALGOS:
    t = df[df.Algorithme == a].pivot(index="N", columns="Cas", values="Temps_ms")[CAS]
    t["Repetitions"] = REP
    t.to_csv(f"tableau_{a}.csv", float_format="%.4f")
for c in CAS:
    t = df[df.Cas == c].pivot(index="N", columns="Algorithme", values="Temps_ms")[ALGOS]
    t.to_csv(f"tableau_global_{c}.csv", float_format="%.4f")

# exposants empiriques : pente de log T = f(log n)
rows = []
for c in CAS:
    for a in ALGOS:
        s = df[(df.Cas == c) & (df.Algorithme == a)].sort_values("N")
        x, y = np.log(s.N.values), np.log(s.Temps_ms.values)
        rows.append([c, a, np.polyfit(x, y, 1)[0], np.polyfit(x[-4:], y[-4:], 1)[0]])
pd.DataFrame(rows, columns=["Cas", "Algorithme", "pente_globale", "pente_1000_10000"]).to_csv(
    "exposants_empiriques.csv", index=False, float_format="%.2f")

# ---------- Graphiques individuels ----------
def pente_ref(ax, n, ref, k, label):
    ax.plot(n, ref * (n / n[-1]) ** k, color="gray", ls=":", lw=1, label=label)

for a in ALGOS:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for c in CAS:
        s = df[(df.Cas == c) & (df.Algorithme == a)].sort_values("N")
        col, m, ls = STYLE_CAS[c]
        for ax in (ax1, ax2):
            ax.plot(s.N, s.Temps_ms, color=col, marker=m, ls=ls, lw=1.6, label=LIBCAS[c])
    ax1.set_title("Échelle linéaire")
    ax2.set_title("Échelle logarithmique (log-log)")
    ax2.set_xscale("log"); ax2.set_yscale("log")
    for ax in (ax1, ax2):
        ax.set_xlabel("Taille du tableau n (éléments)")
        ax.set_ylabel("Temps moyen d'exécution (ms)")
        ax.grid(True, which="both", alpha=0.35)
        ax.legend(fontsize=8)
    fig.suptitle(f"{NOMS[a]} : temps d'exécution en fonction de n (moyenne de {REP} exécutions)", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"graphique_{a}.png", dpi=170)
    plt.close(fig)

# ---------- Graphiques globaux (cas aléatoire) ----------
s_all = df[df.Cas == "Aleatoire"]
for log in (False, True):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for a in ALGOS:
        s = s_all[s_all.Algorithme == a].sort_values("N")
        ax.plot(s.N, s.Temps_ms, color=COUL[a], marker=MARK[a], lw=1.7, label=NOMS[a])
    ax.set_xlabel("Taille du tableau n (éléments)")
    ax.set_ylabel("Temps moyen d'exécution (ms)")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend()
    t = "Comparaison expérimentale des algorithmes de tri"
    if log:
        ax.set_yscale("log"); ax.set_xscale("log")
        t += "\n(échelle logarithmique, tableaux aléatoires)"
    else:
        t += "\n(échelle linéaire, tableaux aléatoires)"
    ax.set_title(t)
    fig.tight_layout()
    fig.savefig("graphique_global_log.png" if log else "graphique_global_lineaire.png", dpi=170)
    plt.close(fig)
print("OK")