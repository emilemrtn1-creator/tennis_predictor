"""
features.py — Chargement des données et construction des variables (feature engineering).

C'est le cœur réutilisable du projet : les autres modules (models, calibration,
value_betting) importent la fonction construire_features() définie ici.

Principe fondamental, répété pour chaque variable :
  - un DICTIONNAIRE retient un état par joueur (Elo, forme, stats...)
  - on LIT cet état AVANT le match -> c'est la variable d'entrée
  - on MET À JOUR cet état APRÈS le match

RÈGLE D'OR (anti-fuite de données) : une variable n'utilise que l'information
disponible AVANT le match. Les statistiques d'un match (aces, % au service...)
n'entrent donc que sous forme de MOYENNE sur les matchs PRÉCÉDENTS du joueur.
"""

import pandas as pd
import glob
import os

# Paramètres Elo (constantes conventionnelles)
ELO_DEPART = 1500
K = 32          # ampleur de la mise à jour après chaque match
DIVISEUR = 400  # constante de la formule Elo
JOUR = 86400    # secondes dans un jour (les dates sont des timestamps)

# Les 12 variables d'entrée du modèle, dans l'ordre
VARIABLES = [
    "ecart_elo",         # écart d'Elo global
    "ecart_elo_surf",    # écart d'Elo sur la surface du match
    "ecart_forme",       # écart de forme récente (10 derniers matchs)
    "ecart_fatigue",     # écart de matchs joués sur 14 jours
    "ecart_repos",       # écart de jours depuis le dernier match
    "ecart_h2h",         # avantage dans les confrontations directes
    "ecart_rank",        # écart de classement ATP
    "ecart_points",      # écart de points ATP
    "ecart_serv",        # écart de % de points gagnés au service (glissant)
    "ecart_retour",      # écart de % de points gagnés au retour (glissant)
    "ecart_bp",          # écart de % de balles de break sauvées (glissant)
    "ecart_aces",        # écart de nombre d'aces (glissant)
]


def charger_donnees(dossier="data"):
    """Charge et empile tous les CSV du dossier, puis les trie par date.

    Le tri chronologique GLOBAL (toutes saisons confondues) est indispensable :
    l'Elo d'un joueur doit tenir compte de tous ses matchs passés, dans l'ordre.
    """
    fichiers = sorted(glob.glob(os.path.join(dossier, "*.csv")))
    if not fichiers:
        raise FileNotFoundError(f"Aucun fichier CSV trouvé dans '{dossier}/'.")
    df = pd.concat([pd.read_csv(f) for f in fichiers], ignore_index=True)
    df = df[(df["status"] == "FINISHED") & (df["winner_code"].isin([1, 2]))]
    df = df.sort_values("date_timestamp").reset_index(drop=True)
    df["annee"] = pd.to_datetime(df["date_timestamp"], unit="s").dt.year
    return df


def _moyenne(liste, defaut):
    """Moyenne d'une liste, ou valeur par défaut si elle est vide."""
    return sum(liste) / len(liste) if liste else defaut


def construire_features(df):
    """Parcourt les matchs dans l'ordre et construit les 12 variables + la cible y.

    Renvoie le DataFrame enrichi des colonnes VARIABLES et 'y'.
    """
    # Dictionnaires d'état (un par information suivie)
    elo, elo_surf, forme = {}, {}, {}
    dernier_match, matchs_dates, h2h = {}, {}, {}
    serv, retour, bp_saved, aces = {}, {}, {}, {}  # stats glissantes

    # Listes de sortie (une valeur par match)
    cols = {v: [] for v in VARIABLES}

    for row in df.itertuples():
        home, away, surf, date = row.home_name, row.away_name, row.surface, row.date_timestamp
        home_gagne = (row.winner_code == 1)

        # ---------- LECTURE (état AVANT le match) ----------
        eh, ea = elo.get(home, ELO_DEPART), elo.get(away, ELO_DEPART)
        cols["ecart_elo"].append(eh - ea)

        esh, esa = elo_surf.get((home, surf), ELO_DEPART), elo_surf.get((away, surf), ELO_DEPART)
        cols["ecart_elo_surf"].append(esh - esa)

        cols["ecart_forme"].append(_moyenne(forme.get(home, []), .5) - _moyenne(forme.get(away, []), .5))

        fat_h = sum(1 for d in matchs_dates.get(home, []) if date - d <= 14 * JOUR)
        fat_a = sum(1 for d in matchs_dates.get(away, []) if date - d <= 14 * JOUR)
        cols["ecart_fatigue"].append(fat_h - fat_a)

        rep_h = (date - dernier_match[home]) / JOUR if home in dernier_match else 30
        rep_a = (date - dernier_match[away]) / JOUR if away in dernier_match else 30
        cols["ecart_repos"].append(rep_h - rep_a)

        cle = tuple(sorted([home, away]))
        bilan = h2h.get(cle, [0, 0])
        cols["ecart_h2h"].append((bilan[0] - bilan[1]) if cle[0] == home else (bilan[1] - bilan[0]))

        # Classement et points ATP (déjà connus avant le match)
        cols["ecart_rank"].append((row.away_rank - row.home_rank)
                                  if pd.notna(row.home_rank) and pd.notna(row.away_rank) else 0)
        cols["ecart_points"].append((row.home_points - row.away_points)
                                    if pd.notna(row.home_points) and pd.notna(row.away_points) else 0)

        # Stats glissantes (moyenne des matchs précédents, valeurs par défaut réalistes)
        cols["ecart_serv"].append(_moyenne(serv.get(home, []), 60) - _moyenne(serv.get(away, []), 60))
        cols["ecart_retour"].append(_moyenne(retour.get(home, []), 40) - _moyenne(retour.get(away, []), 40))
        cols["ecart_bp"].append(_moyenne(bp_saved.get(home, []), 60) - _moyenne(bp_saved.get(away, []), 60))
        cols["ecart_aces"].append(_moyenne(aces.get(home, []), 5) - _moyenne(aces.get(away, []), 5))

        # ---------- MISE À JOUR (état APRÈS le match) ----------
        r = 1 if home_gagne else 0

        p = 1 / (1 + 10 ** ((ea - eh) / DIVISEUR))
        elo[home] = eh + K * (r - p)
        elo[away] = ea + K * ((1 - r) - (1 - p))

        ps = 1 / (1 + 10 ** ((esa - esh) / DIVISEUR))
        elo_surf[(home, surf)] = esh + K * (r - ps)
        elo_surf[(away, surf)] = esa + K * ((1 - r) - (1 - ps))

        forme[home] = (forme.get(home, []) + [r])[-10:]
        forme[away] = (forme.get(away, []) + [1 - r])[-10:]

        matchs_dates[home] = matchs_dates.get(home, []) + [date]
        matchs_dates[away] = matchs_dates.get(away, []) + [date]
        dernier_match[home] = date
        dernier_match[away] = date

        if cle[0] == home:
            bilan[0 if r == 1 else 1] += 1
        else:
            bilan[1 if r == 1 else 0] += 1
        h2h[cle] = bilan

        # Mise à jour des stats glissantes (on ajoute la stat de CE match pour les suivants)
        def ajoute(d, j, v):
            if pd.notna(v):
                d[j] = (d.get(j, []) + [v])[-20:]
        ajoute(serv, home, row.home_service_points_won_perc)
        ajoute(serv, away, row.away_service_points_won_perc)
        ajoute(retour, home, row.home_return_points_won_perc)
        ajoute(retour, away, row.away_return_points_won_perc)
        ajoute(bp_saved, home, row.home_break_points_saved_perc)
        ajoute(bp_saved, away, row.away_break_points_saved_perc)
        ajoute(aces, home, row.home_aces)
        ajoute(aces, away, row.away_aces)

    for v in VARIABLES:
        df[v] = cols[v]
    df["y"] = (df["winner_code"] == 1).astype(int)
    return df


def decoupage_train_test(df, premiere_annee_train=2023):
    """Entraînement sur toutes les années sauf la dernière ; test sur la dernière.

    'On apprend sur le passé, on teste sur l'avenir' : le seul découpage honnête
    pour une tâche temporelle (évite la fuite de données).
    """
    annee_test = df["annee"].max()
    train = df[(df["annee"] < annee_test) & (df["annee"] >= premiere_annee_train)]
    test = df[df["annee"] == annee_test].copy()
    return train, test, annee_test
