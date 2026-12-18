"""
value_betting.py — Backtest : aurait-on gagné de l'argent sur l'année de test ?

Stratégie "value betting" : on parie sur une issue seulement si
    (notre proba) x (sa cote) > 1 + seuil
C'est la condition d'espérance positive (démontrée dans le README).

On teste plusieurs seuils. Résultat clé : la stratégie perd à tous les seuils,
parce que notre modèle est à peu près aussi bon que le bookmaker, et que sa
MARGE (~5 %) suffit alors à nous faire perdre. Démonstration d'un marché efficace.

Usage : python src/value_betting.py
"""

import numpy as np

from features import charger_donnees, construire_features, decoupage_train_test, VARIABLES
from models import gradient_boosting


def backtest(test, seuil):
    """Mise 1 € sur chaque issue dont la valeur (p*cote) dépasse 1 + seuil."""
    t = test.dropna(subset=["home_odds_match_winner", "away_odds_match_winner"])
    gains = []
    for m in t.itertuples():
        p_home = m.p_home
        p_away = 1 - p_home
        home_gagne = (m.y == 1)
        if p_home * m.home_odds_match_winner > 1 + seuil:
            gains.append((m.home_odds_match_winner - 1) if home_gagne else -1)
        if p_away * m.away_odds_match_winner > 1 + seuil:
            gains.append((m.away_odds_match_winner - 1) if (not home_gagne) else -1)
    gains = np.array(gains)
    nb = len(gains)
    profit = gains.sum()
    roi = profit / nb * 100 if nb else 0
    taux = (gains > 0).mean() * 100 if nb else 0
    return nb, profit, roi, taux


def main():
    df = construire_features(charger_donnees())
    train, test, annee = decoupage_train_test(df)

    gb = gradient_boosting().fit(train[VARIABLES], train["y"])
    test["p_home"] = gb.predict_proba(test[VARIABLES])[:, 1]

    print(f"=== Backtest value betting — saison {annee} (mise 1 €/pari) ===\n")
    print(f"  {'seuil':>8s} | {'paris':>6s} | {'profit':>9s} | {'ROI':>7s} | {'% gagnés':>8s}")
    print("  " + "-" * 50)
    for s in [0.00, 0.05, 0.10, 0.15, 0.20, 0.30]:
        nb, profit, roi, taux = backtest(test, s)
        print(f"  {'p*C>'+format(1+s,'.2f'):>8s} | {nb:>6d} | {profit:>+8.1f}€ | {roi:>+6.1f}% | {taux:>7.1f}%")


if __name__ == "__main__":
    main()
