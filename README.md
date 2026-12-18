Prédiction de matchs de tennis ATP & test d'une stratégie de paris

Projet personnel de data science, mené pour monter en compétence sur un pipeline complet : de la donnée brute jusqu'à l'évaluation d'une stratégie de paris, en comprenant chaque étape plutôt qu'en empilant des outils.

Résultat principal : un modèle bien construit et bien calibré, qui prédit presque aussi bien qu'un bookmaker professionnel — mais qui ne permet pas de gagner de l'argent au pari. Ce projet est surtout une démonstration empirique, sur données réelles, de l'efficience du marché des paris de tennis ATP.

Le problème

Prédire l'issue d'un match de tennis ATP (joueur A gagne ou perd) à partir de l'historique des matchs, puis répondre à une question concrète : peut-on, à partir de ces prédictions, battre les cotes d'un bookmaker ?

Les données

Quatre saisons du circuit ATP (2023–2026), un fichier CSV par an. Chaque match fournit la date, la surface, les deux joueurs, le vainqueur, les classements et points ATP, les cotes du bookmaker, et des statistiques de match (aces, points gagnés au service/retour, balles de break).

Les fichiers de données ne sont pas inclus dans le dépôt. Placer les CSV dans un dossier data/ à la racine.

Méthode
1. Feature engineering (src/features.py)

Le cœur du projet. On parcourt les matchs dans l'ordre chronologique et on construit 12 variables, toutes exprimées comme un écart entre les deux joueurs :

Variable	Description
ecart_elo	Écart d'Elo global (calculé maison)
ecart_elo_surf	Écart d'Elo sur la surface du match
ecart_forme	Forme récente (10 derniers matchs)
ecart_fatigue	Matchs joués sur les 14 derniers jours
ecart_repos	Jours depuis le dernier match
ecart_h2h	Bilan des confrontations directes
ecart_rank	Écart de classement ATP
ecart_points	Écart de points ATP
ecart_serv	% de points gagnés au service (moyenne glissante)
ecart_retour	% de points gagnés au retour (moyenne glissante)
ecart_bp	% de balles de break sauvées (moyenne glissante)
ecart_aces	Nombre d'aces (moyenne glissante)

Le classement Elo n'est pas une donnée téléchargée : il est calculé en balayant l'historique. Chaque joueur démarre à 1500 ; après chaque match, son score est mis à jour selon nouvel_Elo = ancien + K·(résultat − proba_attendue). Chaque état (Elo, forme, stats...) est tenu à jour dans un dictionnaire indexé par joueur.

Règle anti-fuite de données : chaque variable n'utilise que l'information connue avant le match. En particulier, les statistiques d'un match (aces, service...) ne sont jamais utilisées telles quelles — seulement sous forme de moyenne sur les matchs précédents du joueur.

2. Modèles (src/models.py)
Régression logistique : modèle linéaire, équivalent à un neurone unique. Sert de référence interprétable.
Gradient boosting (LightGBM) : empile de petits arbres de décision, chacun corrigeant l'erreur du précédent. Capte les interactions entre variables que le modèle linéaire ne peut pas voir.

Évaluation par log-loss (qualité des probabilités), avec un découpage chronologique : entraînement sur 2023–2025, test sur 2026.

3. Calibration (src/calibration.py)

Un diagramme de fiabilité vérifie que les probabilités sont honnêtes : quand le modèle annonce 70 %, l'évènement arrive-t-il vraiment ~70 % du temps ?

4. Backtest de paris (src/value_betting.py)

Stratégie value betting : on parie sur une issue seulement quand (notre probabilité) × (cote) > 1, c'est-à-dire quand l'espérance est positive. On teste plusieurs seuils et on mesure le ROI sur la saison 2026.

Résultats (test sur 2026, entraînement sur 2023–2025)
Performance de prédiction (log-loss, plus bas = mieux)
Modèle	Log-loss
Référence 50/50 (ignorance)	0,693
Gradient boosting, 6 variables de base	0,6313
Gradient boosting, 12 variables	0,6207
Bookmaker	0,5767

Le modèle parcourt ainsi plus de la moitié du chemin entre le hasard (0,693) et le bookmaker (0,577). L'enrichissement de 6 à 12 variables fait gagner 0,0106 de log-loss. Les variables les plus utiles sont la qualité au service (importance 290), le classement ATP (280) et les points ATP (267) — soit trois des variables ajoutées par rapport au modèle de base, ce qui confirme leur apport.

Calibration

Le modèle est aussi bien calibré que le bookmaker : son erreur de calibration est même légèrement plus faible (ECE de 0,018 contre 0,019 pour le bookmaker). Autrement dit, ses probabilités sont honnêtes — ce n'est pas un modèle défaillant.

Backtest de paris (modèle à 12 variables)
Seuil de valeur	Paris pris	ROI
p·C > 1,00	12 471	−14,5 %
p·C > 1,10	8 295	−18,5 %
p·C > 1,30	4 270	−27,5 %

La stratégie perd à tous les seuils, et perd davantage quand on devient plus sélectif — parce que les plus gros écarts entre notre modèle et la cote sont nos propres erreurs, pas des failles du bookmaker.

Difficultés rencontrées

Les principales difficultés de ce projet n'étaient pas techniques mais méthodologiques — savoir reconnaître et éviter les pièges du domaine.

La fuite de données (data leakage). C'est le piège central de la prédiction sportive : utiliser, pour prédire un match, une information qui n'est en réalité connue qu'après. Les statistiques de match (aces, % au service...) sont très prédictives mais interdites telles quelles ; je les ai donc transformées en moyennes sur les matchs précédents de chaque joueur. Même logique pour l'Elo (calculé en balayant l'historique dans l'ordre) et pour le découpage train/test (entraînement sur le passé, test sur l'avenir). Toute la rigueur du projet tient à cette discipline.
Distinguer un vrai bug d'un optimum atteint. Pendant l'entraînement, la log-loss se « figeait » rapidement, ce que j'ai d'abord pris pour un défaut de convergence. En comparant le résultat à l'optimum exact calculé par scikit-learn, j'ai constaté qu'il n'y avait pas de bug : le modèle avait simplement atteint sa meilleure performance possible avec les variables disponibles. La leçon : avant de « réparer » un entraînement, vérifier avec une référence s'il y a réellement quelque chose à réparer.
Évaluer l'apport réel de chaque variable. Ajoutées une par une, certaines variables n'apportaient rien, voire dégradaient le modèle (l'Elo par surface et les confrontations directes, sur une seule saison). La cause n'était pas l'idée mais le manque de données : ces variables ont besoin d'historique pour être informatives, et elles ont effectivement gagné en importance une fois passé à quatre saisons. Une variable ne se juge pas dans l'absolu, mais par ce qu'elle apporte en plus des autres.
Comprendre pourquoi un bon modèle perd quand même. La difficulté la plus profonde. Le modèle est bien calibré (ses probabilités sont honnêtes), et pourtant la stratégie de paris est perdante. Démêler cela a demandé de séparer trois notions : la qualité de prédiction, la calibration, et la marge du bookmaker. C'est cette dernière — un prélèvement structurel indépendant du résultat — qui explique les pertes, et non un défaut du modèle.
Conclusion : pourquoi on ne gagne pas

Le modèle est bon et bien calibré, et pourtant la stratégie de paris est perdante. La raison est double et instructive :

La marge du bookmaker. Ses cotes sont « rognées » par rapport aux cotes justes : la somme de ses probabilités implicites dépasse 100 % (d'environ 5 %). Cette marge est un prélèvement structurel qu'il encaisse quel que soit le résultat, comme un casino. Pour être rentable, il ne suffit donc pas d'égaler sa qualité de prédiction : il faut la dépasser d'au moins sa marge.
Un marché efficace. Notre modèle, nourri de données publiques (Elo, forme, classement, statistiques), prédit à peu près aussi bien que le bookmaker — parce qu'il exploite la même information, que le bookmaker a déjà intégrée dans ses cotes. On le rejoint, mais on ne le dépasse pas.

Point remarquable : enrichir le modèle de 6 à 12 variables a nettement amélioré la log-loss, mais n'a quasiment pas changé le ROI du pari. Améliorer la prédiction ne rend pas rentable tant qu'on reste sous le seuil imposé par la marge. C'est la leçon centrale du projet.

Rapprochement avec la littérature

Cette conclusion rejoint celle des travaux académiques sur la prédiction de tennis. La recherche établit que l'essentiel de l'information prédictive est déjà incorporé dans les cotes des bookmakers, et qu'ajouter des données spécifiques aux joueurs ou aux matchs n'améliore pas significativement la rentabilité ; les rendements des stratégies de paris fondées sur un modèle sont le plus souvent négatifs à long terme (Kovalchik et coll., Journal of Sports Analytics). Plusieurs modèles de la littérature atteignent, comme ici, une qualité de prédiction proche mais inférieure à celle du bookmaker, avec une forte corrélation entre les deux.

Les rares approches rentables le sont avec des ROI faibles (de l'ordre de 3–4 %) et sur des segments de marché particuliers plutôt que sur l'ensemble des matchs — par exemple en ciblant des configurations de style de jeu que le marché valorise mal. Cela conforte les pistes ci-dessous : la voie vers la rentabilité passe par une inefficience locale du marché, non par un modèle globalement meilleur.

Ce projet reproduit donc, à son échelle et sur données récentes, un résultat connu de l'économie des marchés de paris : le marché du tennis ATP est largement efficient.

Pistes pour aller plus loin
Marchés moins efficaces : les petits tournois (Challengers, ITF) sont moins surveillés par les bookmakers ; leurs cotes y sont moins parfaites. C'est là que les parieurs professionnels trouvent de la valeur. (Nécessite des données supplémentaires.)
Information exogène : pour dépasser le bookmaker, il faut une information qu'il n'a pas ou exploite mal (données physiques, météo, blessures, etc.).
Recalibration fine des probabilités (Platt / isotonique), bien que le modèle soit déjà bien calibré ici.
Structure du dépôt
tennis-predictor/
├── README.md
├── requirements.txt
├── data/                  # y placer les CSV (non inclus)
└── src/
    ├── features.py        # chargement + 12 variables (cœur réutilisable)
    ├── models.py          # régression logistique + gradient boosting
    ├── calibration.py     # diagramme de fiabilité
    └── value_betting.py   # backtest de la stratégie de paris
Utilisation
bash
pip install -r requirements.txt
# placer les CSV des saisons dans data/
PYTHONPATH=src python src/models.py          # entraîner et comparer les modèles
PYTHONPATH=src python src/calibration.py     # analyser la calibration
PYTHONPATH=src python src/value_betting.py   # backtester la stratégie de paris
Stack technique

Python, pandas, scikit-learn, LightGBM.
