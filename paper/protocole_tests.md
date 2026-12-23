# Protocole des tests A à E

Écrit et versionné le 23 décembre 2026, **avant** tout calcul sur les images nouvelles et avant tout nouvel
entraînement. Les seuils ne changeront pas au vu des résultats ; tout écart au protocole sera daté et justifié
en fin de fichier. Les résultats négatifs seront rapportés comme les autres.

Ce qui était déjà connu au moment d'écrire : toutes les mesures publiées dans `article.md` sur le jeu
d'évaluation, dont les transmissions R̄ par canal. Le test C n'est donc pas aveugle : ces mesures laissent
attendre un échec chez Référence, où les écarts continus transmettent plus de couleur que le résidu de forme.
Le test B n'a jamais été calculé sous aucune forme.

## Commun aux tests A, B et C

**Modèles.** Verdicts sur les 6 modèles de l'article (Référence et Emphase Cycle-Complet, 3 graines) et leurs
2 contrôles. Les 9 modèles des trois autres réglages et leurs contrôles sont calculés de la même façon et
rapportés à part, sans verdict.

**Images nouvelles.** Dessinées par le générateur de Simple Shapes (graine 20261223), donc absentes du jeu
d'évaluation : forme équiprobable, position entière de 7 à 24, taille entière de 7 à 14, orientation continue.

- *Jeu 1 (verdicts)* : 19 200 images ; teinte tirée parmi les 180 d'OpenCV, L = 180 et S = 230 comme dans
  l'article.
- *Jeu 2 (sans verdict)* : 19 200 images aux couleurs de l'entraînement (teinte, luminosité et saturation
  aléatoires) ; R̄ calculé sur les images d'entrée de saturation ≥ 0,3.

**Mesures.** Celles de l'article : couleur au barycentre du masque d'Otsu, chrominance (a, b), R̄. Régression :
perceptron de `residual_regression.py`, réglages inchangés, 5 plis, un réseau par forme. Traductions et greffes :
4 800 premières images du jeu ; donneur de même forme dont la teinte diffère d'au moins 14°.

## A. Les mesures tiennent-elles sur des images nouvelles ? (affirmations 1, 2 et 4)

| | Mesure | Réussite |
|---|---|---|
| A1 | R² de la chrominance d'entrée, relue dans résidu + écarts continus + géométrie | ≥ 0,7 dans chacun des 6 modèles |
| A2 | même R² dans les 2 contrôles | ≤ 0,2 dans chacun |
| A3 | même R², couleurs mélangées entre images | ≤ 0,05 dans les 8 modèles |
| A4 | R̄ de la traduction des attributs décodés entiers | ≥ 0,6 dans chacun des 6 modèles |
| A5 | traduction des attributs exacts : R̄ et saturation médiane | R̄ ≤ 0,1 et S ≤ 0,15 dans chacun des 6 |
| A6 | greffe du résidu de forme : écart entre R̄ greffé et R̄ sur sa propre image | ≤ 0,10 dans chacun des 6 |
| A7 | greffe des écarts continus : R̄ de la teinte du donneur | ≤ 0,10 dans chacun des 6 |

## B. Le code du décodeur prédit-il la couleur des associations ? (affirmation 10)

Si la « synesthésie » est la lecture du code, la couleur d'une forme traduite avec un résidu fixe doit se
prédire sans regarder aucune traduction.

- *Prédiction* : le perceptron du test A apprend, sur le seul chemin image → attributs, à passer de (résidu,
  écarts continus, géométrie) à la chrominance d'entrée. On l'applique au résidu fixe de l'annexe E (bruit de
  graine 42, 1 %), avec des écarts continus nuls, sur 1 000 géométries par forme. Teinte prédite : direction de
  la chrominance moyenne prédite (moyenne des 5 réseaux).
- *Observation* : traduction de ces mêmes vecteurs. Teinte observée : direction de la chrominance moyenne.
- *Unité* : une association (modèle × forme), retenue si au moins 50 % de ses traductions sont colorées
  (chroma ≥ 40) et au moins 50 % à ±30° de la teinte observée.
- *Témoin* : prédictions échangées entre les 6 modèles, à forme égale (les 720 permutations).

**Réussite** : erreur médiane ≤ 30° **et** p < 0,05 contre les permutations (part des permutations dont l'erreur
médiane est inférieure ou égale à celle observée, identité comprise).

*Secondaire, sans verdict* : même comparaison pour des résidus de 0,1 %, 0,3 %, 1 % et 3 % et 9 répartitions,
avec la part des images dont le résidu naturel atteint ces valeurs ; même prédiction avec les k plus proches
voisins.

## C. Forme ou attributs continus : quel canal pèse le plus à son échelle naturelle ? (affirmation 3)

L'article compare les deux canaux à amplitude égale (84 à 166 fois). On les compare ici aux amplitudes que le
décodeur produit réellement : résidu de forme d'un donneur, ou écarts continus d'un donneur, posés sur des
attributs exacts. Effet : distance moyenne, dans le plan (a, b), à la traduction des attributs exacts.

**Réussite** : effet de la forme ≥ 5 fois celui des continus dans chacun des 6 modèles.
*Secondaire, sans verdict* : même rapport avec le résidu et les écarts de l'image elle-même.

## D. La cohérence de cycle crée-t-elle le code ? (affirmations 7 et 8)

Nouveaux entraînements, mêmes données et mêmes hyperparamètres que la Référence sauf le poids de la perte de
cycle : 0, ×1 et ×10. Cinq graines nouvelles par poids, identiques d'un bras à l'autre ; tous les modèles ont la
même durée, fixée après l'essai de chronométrage et avant le lancement. Aucun modèle n'est écarté.

- **D1 (principal)** : R̄ du cycle complet croissant avec le poids (Jonckheere-Terpstra unilatéral).
- **D2** : part de la forme (R̄ résidu seul − R̄ continus seuls) plus grande à ×10 qu'à ×1 (Mann-Whitney
  unilatéral).

**Réussite** : p < 0,05 après correction de Holm sur D1 et D2. À poids nul, un R² de relecture ≥ 0,2 indiquerait
une fuite qui ne doit rien au cycle ; il sera rapporté dans tous les cas.

## E. Lecture d'un code, ou simple réaction à une entrée inhabituelle ? (affirmations 3 et 10)

Cinq modèles à poids ×10, mêmes graines qu'en D, où les probabilités de forme décodées sont remplacées par le
one-hot de la forme la plus probable avant d'être ré-encodées pendant l'entraînement. Le canal de forme ne peut
alors rien transporter, mais un résidu à l'entrée reste tout aussi inhabituel.

- **E1 (principal)** : traduction avec le résidu de l'annexe E, saturation médiane plus basse qu'à ×10 sans
  cette contrainte (Mann-Whitney unilatéral, p < 0,05) **et** ≤ 0,2 dans au moins 4 modèles sur 5.
- Si la couleur apparaît malgré tout, elle ne vient pas de la lecture d'un code et l'affirmation 10 est
  abandonnée.
- *Sans verdict* : R̄ du cycle complet, qui peut rester élevé par les attributs continus.

## Précisions ajoutées avant l'entraînement de D et E (23 décembre 2026)

- Les 20 modèles sont entraînés ensemble par `experiments/train_cycle_arms.py`, et non un par un par
  `SSD_Train.py`. `experiments/check_train_cycle_arms.py` vérifie que l'initialisation, les pertes et les gradients
  sont les mêmes. Tous les bras, ×1 et ×10 compris, passent par ce script : ils ne sont pas comparés aux modèles
  déjà publiés. Graines 10 à 14.
- Durée : 300 000 pas, comme la Référence, sauf si l'essai annonce plus de 20 h ; une durée plus courte serait
  alors écrite ici avant le lancement, la même pour tous.
- Essai du 23 décembre 2026 sur GPU L4 : 153,7 ms par pas, soit 12,8 h. La durée reste donc de 300 000 pas. Le
  calcul peut être interrompu et repris ; sur processeur, la reprise redonne exactement le calcul continu.
- Modèle évalué : celui du dernier pas. Mesures sur le jeu 1, par `experiments/cycle_arms_tests.py`, écrit avant
  l'entraînement.

## Écarts au protocole

Aucun à ce jour.
