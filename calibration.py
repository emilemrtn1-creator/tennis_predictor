"""
calibration.py — Le modèle est-il "honnête" dans ses probabilités ?

Un modèle est BIEN CALIBRÉ si, quand il annonce 70 %, l'évènement arrive ~70 %
du temps. On le vérifie avec un diagramme de fiabilité : on range les prédictions
par tranches et on compare la proba moyenne prédite au taux réel observé.

On compare notre modèle au bookmaker. Résultat clé du projet : les deux sont
aussi bien calibrés -> on perd au pari à cause de la MARGE, pas d'un défaut du modèle.

Usage : python src/calibration.py
"""

import numpy as np

from features import charger_donnees, construire_features, decoupage_train_test, VARIABLES
from models import gradient_boosting, proba_bookmaker


def diagramme(proba, reel, nom, nb_tranches=10):
    """Affiche la calibration par tranches et l'erreur moyenne (ECE)."""
    proba, reel = np.array(proba), np.array(reel)
    bornes = np.linspace(0, 1, nb_tranches + 1)
    print(f"\n=== {nom} ===")
    print(f"  {'tranche':12s} | {'prédit':>7s} | {'réel':>6s} | {'n':>5s}")
    print("  " + "-" * 40)
    ecart_total, n_total = 0, 0
    for i in range(nb_tranches):
        m = (proba >= bornes[i]) & (proba < bornes[i + 1])
        if m.sum() == 0:
            continue
        pm, tr, n = proba[m].mean(), reel[m].mean(), m.sum()
        print(f"  [{bornes[i]:.1f}-{bornes[i+1]:.1f}] | {pm:>6.1%} | {tr:>5.1%} | {n:>5d}")
        ecart_total += abs(pm - tr) * n
        n_total += n
    print(f"  -> ECE (erreur de calibration) : {ecart_total / n_total:.3f}  (plus bas = mieux)")


def main():
    df = construire_features(charger_donnees())
    train, test, annee = decoupage_train_test(df)

    gb = gradient_boosting().fit(train[VARIABLES], train["y"])
    test["p_home"] = gb.predict_proba(test[VARIABLES])[:, 1]

    diagramme(test["p_home"], test["y"], "NOTRE MODÈLE (gradient boosting)")
    t = proba_bookmaker(test)
    diagramme(t["p_book"], t["y"], "LE BOOKMAKER")


if __name__ == "__main__":
    main()
