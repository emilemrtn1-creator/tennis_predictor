"""
models.py — Entraînement et comparaison des modèles.

Compare trois niveaux :
  - régression logistique (modèle linéaire, référence)
  - gradient boosting (modèle non linéaire, capte les interactions)
  - le bookmaker (barre à viser, calculée depuis ses cotes)

Usage : python src/models.py
"""

import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss

from features import charger_donnees, construire_features, decoupage_train_test, VARIABLES


def proba_bookmaker(test):
    """Convertit les cotes en probabilités, en retirant la marge (normalisation).

    proba implicite = 1/cote, mais la somme des deux dépasse 100 % (la marge) :
    on divise donc chacune par leur somme pour retrouver de vraies probabilités.
    """
    t = test.dropna(subset=["home_odds_match_winner", "away_odds_match_winner"]).copy()
    ph = 1 / t["home_odds_match_winner"]
    pa = 1 / t["away_odds_match_winner"]
    t["p_book"] = ph / (ph + pa)
    return t


def gradient_boosting():
    """Renvoie un modèle LightGBM réglé (arbres faibles, corrections prudentes)."""
    return lgb.LGBMClassifier(
        n_estimators=300,      # nombre d'arbres empilés
        max_depth=3,           # arbres faibles (peu de questions)
        learning_rate=0.03,    # corrections prudentes
        min_child_samples=50,  # anti-surapprentissage
        subsample=0.8,
        colsample_bytree=0.8,
        verbose=-1,
    )


def main():
    df = construire_features(charger_donnees())
    train, test, annee = decoupage_train_test(df)
    print(f"Entraînement : {len(train)} matchs | Test : {len(test)} matchs (saison {annee})\n")

    # Régression logistique (avec normalisation des variables pour une convergence propre)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    lr.fit(train[VARIABLES], train["y"])
    ll_lr = log_loss(test["y"], lr.predict_proba(test[VARIABLES])[:, 1])

    # Gradient boosting
    gb = gradient_boosting().fit(train[VARIABLES], train["y"])
    ll_gb = log_loss(test["y"], gb.predict_proba(test[VARIABLES])[:, 1])

    # Bookmaker
    t = proba_bookmaker(test)
    ll_book = log_loss(t["y"], t["p_book"])

    print("=== Log-loss sur l'année de test (plus bas = mieux) ===")
    print(f"  Régression logistique : {ll_lr:.4f}")
    print(f"  Gradient boosting     : {ll_gb:.4f}")
    print(f"  Bookmaker (à viser)   : {ll_book:.4f}")

    print("\n=== Importance des variables (gradient boosting) ===")
    for v, imp in sorted(zip(VARIABLES, gb.feature_importances_), key=lambda x: -x[1]):
        print(f"  {v:16s} {imp}")


if __name__ == "__main__":
    main()
