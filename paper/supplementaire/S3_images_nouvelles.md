# S3. Tests A, B et C sur des images nouvelles

A et B réussissent, C échoue. Calcul : `python experiments/new_image_tests.py --images`, puis sans option.

- **A.** Sur 19 200 images nouvelles, la couleur d'entrée se relit dans les attributs décodés des 6 modèles, et la
  traduction la restitue. Avec les couleurs de l'entraînement (jeu 2, sans verdict), souvent sombres ou peu saturées,
  la transmission reste forte, mais le R² baisse : 0,54 à 0,70 chez Référence, 0,77 à 0,90 chez Emphase Cycle-Complet.
- **B.** Le code appris sur le seul chemin image → attributs prédit la teinte des 10 associations retenues, à 6° près
  en médiane et 19° au plus. Les 8 autres associations ne sont pas assez colorées ou constantes pour avoir une teinte
  à prédire. Hors verdict, Emphase Attributs Continus va dans le même sens (7 associations, 1° à 30°). Traduction et
  Contrastive, qui n'utilisent presque pas le résidu de forme, restent gris.
- **C.** Aux amplitudes que le décodeur produit, la forme n'est pas le canal dominant : son effet vaut 0,2 à 3,7 fois
  celui des attributs continus, contre 84 à 166 fois à amplitude égale dans l'article.

Définitions et seuils : `paper/protocole_tests.md`. Valeurs dans l'ordre Référence puis Emphase Cycle-Complet, graines 0 / 1 / 2 (puis contrôles).

| Test | Mesure | Seuil | Valeurs | Modèles | Verdict |
|---|---|---|---|---|---|
| A1 | R² de relecture | ≥ 0,70 | 0,73 / 0,85 / 0,89 / 0,98 / 0,91 / 0,93 | 6/6 | réussi |
| A2 | R² des contrôles | ≤ 0,20 | −0,00 / 0,03 | 2/2 | réussi |
| A3 | R², couleurs mélangées | ≤ 0,05 | −0,01 / −0,01 / −0,01 / −0,01 / −0,01 / −0,01 / −0,01 / −0,01 | 8/8 | réussi |
| A4 | R̄, attributs décodés entiers | ≥ 0,60 | 0,73 / 0,83 / 0,86 / 0,99 / 0,98 / 0,99 | 6/6 | réussi |
| A5 | R̄, attributs exacts | ≤ 0,10 | 0,01 / 0,01 / 0,02 / 0,01 / 0,00 / 0,01 | 6/6 | réussi |
| A5 | saturation, attributs exacts | ≤ 0,15 | 0,04 / 0,04 / 0,05 / 0,04 / 0,04 / 0,04 | 6/6 | réussi |
| A6 | écart R̄ greffé / propre image (forme) | ≤ 0,10 | 0,00 / 0,03 / 0,07 / 0,04 / 0,04 / 0,02 | 6/6 | réussi |
| A7 | R̄, écarts continus greffés | ≤ 0,10 | 0,00 / 0,01 / 0,00 / 0,04 / 0,03 / 0,01 | 6/6 | réussi |
| C | effet forme / effet continus | ≥ 5,00 | 0,24 / 0,95 / 0,93 / 3,71 / 1,82 / 1,56 | 0/6 | échoué |
| B | erreur médiane de teinte, 10 associations (échanges : 69°) | ≤ 30° et p < 0,05 | 6° ; p = 0,0028 | – | réussi |

## jeu1 : teintes de l'article

| Modèle | r2 | R_propre | S_propre | R_cycle | R_forme | R_continus | R_greffe_forme | R_greffe_continus | effet_forme | effet_continus | rapport | rapport_propre_image |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Référence control | −0,00 | 1,00 | 0,80 | 1,00 | 1,00 | 1,00 | 0,08 | 0,08 | 0,00 | 2,61 | 0,00 | 0,00 |
| Référence seed0 | 0,73 | 0,01 | 0,04 | 0,73 | 0,11 | 0,62 | 0,11 | 0,00 | 11,82 | 48,40 | 0,24 | 0,17 |
| Référence seed1 | 0,85 | 0,01 | 0,04 | 0,83 | 0,29 | 0,51 | 0,26 | 0,01 | 43,38 | 45,90 | 0,95 | 0,63 |
| Référence seed2 | 0,89 | 0,02 | 0,05 | 0,86 | 0,36 | 0,55 | 0,30 | 0,00 | 44,62 | 48,21 | 0,93 | 0,65 |
| Emphase Attributs Continus control | 0,00 | 1,00 | 0,80 | 1,00 | 1,00 | 1,00 | 0,08 | 0,08 | 0,00 | 1,91 | 0,00 | 0,00 |
| Emphase Attributs Continus seed0 | 0,88 | 0,02 | 0,05 | 0,82 | 0,33 | 0,60 | 0,26 | 0,02 | 21,13 | 54,32 | 0,39 | 0,34 |
| Emphase Attributs Continus seed1 | 0,92 | 0,02 | 0,05 | 0,88 | 0,43 | 0,54 | 0,39 | 0,02 | 41,74 | 54,67 | 0,76 | 0,56 |
| Emphase Attributs Continus seed2 | 0,91 | 0,01 | 0,05 | 0,88 | 0,43 | 0,51 | 0,43 | 0,02 | 37,26 | 53,98 | 0,69 | 0,50 |
| Emphase Contrastive control | 0,00 | 1,00 | 0,79 | 1,00 | 1,00 | 1,00 | 0,08 | 0,08 | 0,01 | 4,43 | 0,00 | 0,00 |
| Emphase Contrastive seed0 | 0,19 | 0,01 | 0,04 | 0,26 | 0,01 | 0,26 | 0,03 | 0,02 | 0,01 | 10,97 | 0,00 | 0,00 |
| Emphase Contrastive seed1 | 0,07 | 0,02 | 0,05 | 0,15 | 0,01 | 0,15 | 0,01 | 0,03 | 0,06 | 11,94 | 0,00 | 0,01 |
| Emphase Contrastive seed2 | 0,09 | 0,02 | 0,05 | 0,18 | 0,02 | 0,17 | 0,03 | 0,01 | 0,06 | 12,18 | 0,00 | 0,01 |
| Emphase Cycle-Complet control | 0,03 | 1,00 | 0,81 | 0,99 | 0,99 | 0,99 | 0,08 | 0,08 | 19,10 | 27,40 | 0,70 | 0,63 |
| Emphase Cycle-Complet seed0 | 0,98 | 0,01 | 0,04 | 0,99 | 0,87 | 0,19 | 0,83 | 0,04 | 65,88 | 17,75 | 3,71 | 1,22 |
| Emphase Cycle-Complet seed1 | 0,91 | 0,00 | 0,04 | 0,98 | 0,18 | 0,07 | 0,14 | 0,03 | 74,86 | 41,11 | 1,82 | 1,49 |
| Emphase Cycle-Complet seed2 | 0,93 | 0,01 | 0,04 | 0,99 | 0,14 | 0,10 | 0,12 | 0,01 | 72,91 | 46,61 | 1,56 | 0,64 |
| Emphase Traduction seed0 | 0,55 | 0,02 | 0,04 | 0,58 | 0,02 | 0,58 | 0,02 | 0,01 | 0,00 | 43,62 | 0,00 | 0,00 |
| Emphase Traduction seed1 | 0,53 | 0,01 | 0,04 | 0,59 | 0,01 | 0,59 | 0,02 | 0,01 | 0,00 | 42,97 | 0,00 | 0,00 |
| Emphase Traduction seed2 | 0,50 | 0,01 | 0,05 | 0,55 | 0,01 | 0,55 | 0,02 | 0,01 | 0,00 | 35,50 | 0,00 | 0,00 |

## jeu2 : couleurs de l'entraînement

| Modèle | r2 | R_propre | S_propre | R_cycle | R_forme | R_continus | R_greffe_forme | R_greffe_continus | effet_forme | effet_continus | rapport | rapport_propre_image |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Référence control | −0,02 | 0,98 | 0,37 | 0,98 | 0,98 | 0,98 | 0,10 | 0,10 | 0,01 | 1,64 | 0,01 | 0,00 |
| Référence seed0 | 0,54 | 0,02 | 0,04 | 0,63 | 0,08 | 0,54 | 0,07 | 0,00 | 10,21 | 33,83 | 0,30 | 0,24 |
| Référence seed1 | 0,68 | 0,02 | 0,04 | 0,73 | 0,21 | 0,44 | 0,17 | 0,03 | 31,19 | 34,12 | 0,91 | 0,69 |
| Référence seed2 | 0,70 | 0,02 | 0,05 | 0,78 | 0,28 | 0,47 | 0,23 | 0,01 | 34,13 | 35,77 | 0,95 | 0,74 |
| Emphase Attributs Continus control | −0,02 | 0,98 | 0,37 | 0,98 | 0,98 | 0,98 | 0,10 | 0,10 | 0,01 | 1,16 | 0,00 | 0,00 |
| Emphase Attributs Continus seed0 | 0,64 | 0,03 | 0,05 | 0,72 | 0,23 | 0,53 | 0,17 | 0,01 | 20,65 | 39,14 | 0,53 | 0,47 |
| Emphase Attributs Continus seed1 | 0,74 | 0,03 | 0,05 | 0,79 | 0,33 | 0,49 | 0,28 | 0,01 | 30,63 | 39,49 | 0,78 | 0,65 |
| Emphase Attributs Continus seed2 | 0,69 | 0,04 | 0,05 | 0,78 | 0,33 | 0,43 | 0,30 | 0,03 | 31,27 | 38,97 | 0,80 | 0,64 |
| Emphase Contrastive control | −0,02 | 0,97 | 0,37 | 0,97 | 0,97 | 0,97 | 0,10 | 0,10 | 0,01 | 2,72 | 0,00 | 0,00 |
| Emphase Contrastive seed0 | 0,06 | 0,03 | 0,04 | 0,20 | 0,03 | 0,20 | 0,01 | 0,01 | 0,06 | 12,11 | 0,00 | 0,01 |
| Emphase Contrastive seed1 | 0,02 | 0,03 | 0,05 | 0,12 | 0,03 | 0,12 | 0,01 | 0,04 | 0,22 | 12,53 | 0,02 | 0,01 |
| Emphase Contrastive seed2 | 0,02 | 0,02 | 0,05 | 0,15 | 0,01 | 0,15 | 0,00 | 0,02 | 0,04 | 13,23 | 0,00 | 0,01 |
| Emphase Cycle-Complet control | −0,02 | 0,96 | 0,33 | 0,95 | 0,95 | 0,94 | 0,09 | 0,09 | 9,62 | 15,24 | 0,63 | 0,62 |
| Emphase Cycle-Complet seed0 | 0,90 | 0,00 | 0,04 | 0,95 | 0,74 | 0,08 | 0,68 | 0,01 | 45,26 | 22,67 | 2,00 | 0,64 |
| Emphase Cycle-Complet seed1 | 0,77 | 0,02 | 0,04 | 0,93 | 0,11 | 0,03 | 0,10 | 0,02 | 73,36 | 40,74 | 1,80 | 1,46 |
| Emphase Cycle-Complet seed2 | 0,79 | 0,02 | 0,04 | 0,94 | 0,09 | 0,07 | 0,10 | 0,02 | 70,89 | 45,08 | 1,57 | 0,62 |
| Emphase Traduction seed0 | 0,39 | 0,04 | 0,04 | 0,52 | 0,04 | 0,52 | 0,01 | 0,03 | 0,02 | 30,67 | 0,00 | 0,00 |
| Emphase Traduction seed1 | 0,36 | 0,03 | 0,04 | 0,50 | 0,04 | 0,50 | 0,01 | 0,01 | 0,01 | 30,01 | 0,00 | 0,00 |
| Emphase Traduction seed2 | 0,34 | 0,03 | 0,04 | 0,46 | 0,03 | 0,46 | 0,02 | 0,01 | 0,05 | 26,13 | 0,00 | 0,00 |

## Associations (résidu de l'annexe E)

| Modèle | Forme | Teinte | Colorées | Constance | Prédite | Erreur | Prédite (kNN) | Erreur (kNN) | Images au-delà de ce résidu | Retenue |
|---|---|---|---|---|---|---|---|---|---|---|
| Référence seed0 | losange | 56° | 0,77 | 0,74 | 55° | 1° | 37° | 19° | 0,01 | oui |
| Référence seed0 | œuf | 46° | 0,00 | 0,00 | 6° | 40° | 24° | 23° | 0,00 | non |
| Référence seed0 | triangle | 37° | 0,01 | 0,01 | 34° | 3° | 38° | 1° | 0,00 | non |
| Référence seed1 | losange | 99° | 0,91 | 0,62 | 104° | 5° | 89° | 11° | 0,00 | oui |
| Référence seed1 | œuf | 69° | 1,00 | 0,89 | 57° | 12° | 27° | 42° | 0,01 | oui |
| Référence seed1 | triangle | 67° | 1,00 | 0,90 | 63° | 4° | 56° | 11° | 0,01 | oui |
| Référence seed2 | losange | 260° | 0,98 | 0,78 | 241° | 19° | 241° | 19° | 0,02 | oui |
| Référence seed2 | œuf | 37° | 1,00 | 0,65 | 44° | 7° | 28° | 9° | 0,03 | oui |
| Référence seed2 | triangle | 29° | 0,96 | 0,56 | 22° | 7° | 36° | 7° | 0,01 | oui |
| Emphase Attributs Continus seed0 | losange | 10° | 0,87 | 0,60 | 340° | 30° | 331° | 38° | 0,02 | oui |
| Emphase Attributs Continus seed0 | œuf | 137° | 0,22 | 0,19 | 169° | 33° | 188° | 52° | 0,11 | non |
| Emphase Attributs Continus seed0 | triangle | 83° | 0,12 | 0,09 | 54° | 30° | 76° | 7° | 0,02 | non |
| Emphase Attributs Continus seed1 | losange | 346° | 0,98 | 0,68 | 343° | 3° | 326° | 20° | 0,04 | oui |
| Emphase Attributs Continus seed1 | œuf | 136° | 1,00 | 0,87 | 132° | 4° | 135° | 1° | 0,03 | oui |
| Emphase Attributs Continus seed1 | triangle | 136° | 0,98 | 0,82 | 137° | 1° | 140° | 4° | 0,03 | oui |
| Emphase Attributs Continus seed2 | losange | 162° | 0,92 | 0,78 | 179° | 17° | 204° | 43° | 0,00 | oui |
| Emphase Attributs Continus seed2 | œuf | 171° | 1,00 | 0,96 | 190° | 19° | 222° | 51° | 0,01 | oui |
| Emphase Attributs Continus seed2 | triangle | 166° | 0,94 | 0,81 | 163° | 3° | 172° | 6° | 0,00 | oui |
| Emphase Contrastive seed0 | losange | 8° | 0,01 | 0,01 | 203° | 164° | 177° | 170° | 0,00 | non |
| Emphase Contrastive seed0 | œuf | 14° | 0,00 | 0,00 | 188° | 174° | 156° | 142° | 0,00 | non |
| Emphase Contrastive seed0 | triangle | 9° | 0,00 | 0,00 | 199° | 170° | 189° | 180° | 0,00 | non |
| Emphase Contrastive seed1 | losange | 9° | 0,02 | 0,01 | 199° | 170° | 191° | 179° | 0,01 | non |
| Emphase Contrastive seed1 | œuf | 17° | 0,02 | 0,01 | 158° | 141° | 196° | 179° | 0,01 | non |
| Emphase Contrastive seed1 | triangle | 30° | 0,01 | 0,01 | 50° | 20° | 61° | 31° | 0,00 | non |
| Emphase Contrastive seed2 | losange | 15° | 0,02 | 0,01 | 211° | 164° | 197° | 178° | 0,01 | non |
| Emphase Contrastive seed2 | œuf | 12° | 0,01 | 0,01 | 241° | 131° | 204° | 167° | 0,01 | non |
| Emphase Contrastive seed2 | triangle | 13° | 0,01 | 0,01 | 331° | 42° | 233° | 140° | 0,00 | non |
| Emphase Cycle-Complet seed0 | losange | 328° | 0,22 | 0,16 | 306° | 22° | 324° | 3° | 0,85 | non |
| Emphase Cycle-Complet seed0 | œuf | 181° | 0,97 | 0,97 | 181° | 1° | 180° | 1° | 0,26 | oui |
| Emphase Cycle-Complet seed0 | triangle | 109° | 0,93 | 0,87 | 110° | 0° | 111° | 1° | 0,30 | oui |
| Emphase Cycle-Complet seed1 | losange | 9° | 0,33 | 0,29 | 17° | 8° | 11° | 2° | 0,84 | non |
| Emphase Cycle-Complet seed1 | œuf | 41° | 0,59 | 0,14 | 169° | 127° | 274° | 127° | 0,67 | non |
| Emphase Cycle-Complet seed1 | triangle | 39° | 0,66 | 0,38 | 8° | 31° | 347° | 52° | 0,80 | non |
| Emphase Cycle-Complet seed2 | losange | 137° | 0,34 | 0,19 | 199° | 62° | 107° | 29° | 0,93 | non |
| Emphase Cycle-Complet seed2 | œuf | 169° | 0,63 | 0,47 | 230° | 62° | 248° | 80° | 0,87 | non |
| Emphase Cycle-Complet seed2 | triangle | 173° | 0,80 | 0,72 | 157° | 16° | 125° | 47° | 0,87 | oui |
| Emphase Traduction seed0 | losange | 41° | 0,00 | 0,00 | 316° | 85° | 5° | 36° | 0,00 | non |
| Emphase Traduction seed0 | œuf | 32° | 0,00 | 0,00 | 76° | 44° | 69° | 37° | 0,00 | non |
| Emphase Traduction seed0 | triangle | 40° | 0,00 | 0,00 | 139° | 99° | 106° | 65° | 0,00 | non |
| Emphase Traduction seed1 | losange | 21° | 0,00 | 0,00 | 347° | 34° | 275° | 106° | 0,00 | non |
| Emphase Traduction seed1 | œuf | 33° | 0,00 | 0,00 | 349° | 44° | 342° | 50° | 0,00 | non |
| Emphase Traduction seed1 | triangle | 63° | 0,00 | 0,00 | 277° | 147° | 214° | 151° | 0,00 | non |
| Emphase Traduction seed2 | losange | 338° | 0,00 | 0,00 | 332° | 6° | 340° | 2° | 0,00 | non |
| Emphase Traduction seed2 | œuf | 20° | 0,01 | 0,00 | 355° | 26° | 46° | 26° | 0,00 | non |
| Emphase Traduction seed2 | triangle | 38° | 0,01 | 0,00 | 79° | 40° | 57° | 19° | 0,00 | non |

## Erreur médiane par masse de résidu (nombre de cellules colorées et constantes sur 27)

| Modèle | 0,1 % | 0,3 % | 1,0 % | 3,0 % |
|---|---|---|---|---|
| Référence seed0 | 15° (2) | 15° (6) | 21° (8) | 27° (8) |
| Référence seed1 | 4° (15) | 4° (22) | 6° (25) | 10° (25) |
| Référence seed2 | 13° (17) | 11° (23) | 8° (23) | 18° (16) |
| Emphase Attributs Continus seed0 | 19° (2) | 20° (8) | 19° (15) | 23° (17) |
| Emphase Attributs Continus seed1 | 10° (18) | 5° (23) | 5° (25) | 11° (25) |
| Emphase Attributs Continus seed2 | 10° (17) | 17° (23) | 19° (24) | 25° (24) |
| Emphase Cycle-Complet seed0 | 7° (8) | 13° (11) | 10° (21) | 12° (20) |
| Emphase Cycle-Complet seed1 | – | 17° (1) | 18° (4) | 16° (4) |
| Emphase Cycle-Complet seed2 | – | 9° (5) | 9° (14) | 16° (16) |

## Test causal des écarts continus, géométries nouvelles

Calcul : `experiments/continuous_code_new_images.py`. 96 géométries tirées au hasard × 25 teintes, 6 modèles de
l'article. Mêmes conditions, critères et code d'analyse que `continuous_code_intervention.py`, dont les critères
avaient été fixés avant son premier calcul. Les verdicts de suffisance et de nécessité sont ceux de l'article.

« oui » : différence de T d'au moins 0,1 et IC à 95 % au-dessus de 0.

| Modèle | suffisance | nécessité | écriture | lié à la géométrie |
|---|---|---|---|---|
| Référence, graine 0 | oui : 0,60 [0,57 ; 0,64] | oui : 0,58 [0,55 ; 0,61] | oui : 0,60 [0,57 ; 0,63] | oui : 0,57 [0,48 ; 0,67] |
| Référence, graine 1 | oui : 0,52 [0,48 ; 0,55] | oui : 0,41 [0,38 ; 0,44] | oui : 0,51 [0,47 ; 0,54] | oui : 0,51 [0,42 ; 0,60] |
| Référence, graine 2 | oui : 0,54 [0,51 ; 0,57] | oui : 0,42 [0,40 ; 0,45] | oui : 0,55 [0,52 ; 0,58] | oui : 0,55 [0,47 ; 0,64] |
| Emphase Cycle-Complet, graine 0 | oui : 0,17 [0,13 ; 0,21] | non : 0,01 [0,00 ; 0,01] | oui : 0,16 [0,12 ; 0,20] | oui : 0,14 [0,09 ; 0,19] |
| Emphase Cycle-Complet, graine 1 | non : 0,08 [0,04 ; 0,12] | oui : 0,21 [0,18 ; 0,24] | non : 0,08 [0,04 ; 0,12] | non : 0,04 [0,01 ; 0,08] |
| Emphase Cycle-Complet, graine 2 | non : 0,08 [0,06 ; 0,11] | oui : 0,18 [0,15 ; 0,21] | non : 0,08 [0,05 ; 0,11] | non : 0,02 [−0,01 ; 0,04] |

T [IC à 95 %] ; part transmise (S ≥ 0,3 et teinte à ±30°) ; S médiane.

| Modèle | cycle complet (p, c + b + κ) | cycle sans κ (p, c + b) | cycle, κ remplacé (p, c + b + r) | cycle, résidu sans couleur (p moyen, c + b + κ) |
|---|---|---|---|---|
| Référence, graine 0 | 0,71 [0,69 ; 0,73] ; 40 % ; 0,47 | 0,13 [0,09 ; 0,17] ; 4 % ; 0,07 | 0,13 [0,08 ; 0,17] ; 13 % ; 0,26 | 0,62 [0,61 ; 0,64] ; 32 % ; 0,43 |
| Référence, graine 1 | 0,83 [0,81 ; 0,85] ; 59 % ; 0,54 | 0,42 [0,39 ; 0,45] ; 12 % ; 0,16 | 0,32 [0,29 ; 0,35] ; 22 % ; 0,37 | 0,64 [0,62 ; 0,65] ; 29 % ; 0,37 |
| Référence, graine 2 | 0,87 [0,85 ; 0,89] ; 65 % ; 0,54 | 0,45 [0,42 ; 0,48] ; 15 % ; 0,13 | 0,36 [0,33 ; 0,39] ; 25 % ; 0,39 | 0,60 [0,58 ; 0,62] ; 29 % ; 0,37 |
| Emphase Cycle-Complet, graine 0 | 0,99 [0,99 ; 1,00] ; 99 % ; 0,74 | 0,99 [0,98 ; 0,99] ; 97 % ; 0,69 | 0,98 [0,97 ; 0,98] ; 93 % ; 0,70 | 0,33 [0,28 ; 0,37] ; 1 % ; 0,06 |
| Emphase Cycle-Complet, graine 1 | 0,98 [0,98 ; 0,99] ; 97 % ; 0,72 | 0,77 [0,74 ; 0,80] ; 47 % ; 0,51 | 0,62 [0,58 ; 0,66] ; 49 % ; 0,63 | 0,71 [0,68 ; 0,74] ; 30 % ; 0,31 |
| Emphase Cycle-Complet, graine 2 | 0,99 [0,98 ; 0,99] ; 99 % ; 0,74 | 0,80 [0,78 ; 0,84] ; 56 % ; 0,57 | 0,68 [0,65 ; 0,71] ; 59 % ; 0,64 | 0,64 [0,61 ; 0,67] ; 29 % ; 0,30 |

**Déplacement et transmission** (exploratoire, décidé après l'échec du test C, dont il ne change pas le verdict).
Distance moyenne, dans le plan de chrominance, à la traduction des attributs exacts ; puis T. Forme exacte partout.

| Déplacement ; T | biais b | b + κ | b + aléatoire | b + κ d'autres teintes | b + κ d'une autre géométrie |
|---|---|---|---|---|---|
| Référence graine 0 | 14 ; 0,00 | 75 ; 0,62 | 53 ; 0,01 | 75 ; −0,00 | 61 ; 0,05 |
| Référence graine 1 | 22 ; −0,00 | 73 ; 0,53 | 54 ; 0,01 | 73 ; −0,01 | 62 ; 0,02 |
| Référence graine 2 | 18 ; −0,00 | 73 ; 0,54 | 56 ; −0,00 | 73 ; 0,00 | 63 ; −0,01 |
| Emphase Cycle-Complet graine 0 | 40 ; 0,00 | 46 ; 0,17 | 44 ; 0,00 | 46 ; 0,02 | 45 ; 0,03 |
| Emphase Cycle-Complet graine 1 | 47 ; 0,00 | 47 ; 0,08 | 46 ; −0,00 | 47 ; −0,01 | 45 ; 0,04 |
| Emphase Cycle-Complet graine 2 | 116 ; 0,00 | 117 ; 0,09 | 114 ; 0,01 | 117 ; −0,00 | 114 ; 0,07 |

## La teinte varie-t-elle par degrés avec la répartition du résidu ?

Calcul : `experiments/hue_continuity.py`, sur la carte du code (masse de 0,7 à 1,3 %, exploratoire). Le balayage de la
figure 5 donnait des sauts de teinte jusqu'à 74° en médiane entre directions voisines et ne permettait pas de
conclure. Avec un pas sept fois plus fin, les écarts sont de 0 à 2° en médiane ; un pas de 17,5 %, proche de celui du
balayage, redonne sur la même carte des écarts allant jusqu'à 96°. La teinte change donc par degrés, avec quelques
passages rapides (48° au plus).

| Modèle | Pas de répartition | Paires | Écart médian | 95e centile | Maximum |
|---|---|---|---|---|---|
| Référence graine 0 | 2,5 % | 557 | 0° | 2° | 3° |
| Référence graine 0 | 17,5 % | 461 | 2° | 11° | 18° |
| Référence graine 1 | 2,5 % | 1811 | 0° | 2° | 15° |
| Référence graine 1 | 17,5 % | 1524 | 1° | 9° | 39° |
| Référence graine 2 | 2,5 % | 1819 | 0° | 3° | 16° |
| Référence graine 2 | 17,5 % | 1531 | 2° | 11° | 35° |
| Emphase Cycle-Complet graine 0 | 2,5 % | 1862 | 2° | 12° | 48° |
| Emphase Cycle-Complet graine 0 | 17,5 % | 1555 | 15° | 60° | 96° |
| Emphase Cycle-Complet graine 1 | 2,5 % | 1506 | 2° | 8° | 25° |
| Emphase Cycle-Complet graine 1 | 17,5 % | 1188 | 14° | 43° | 81° |
| Emphase Cycle-Complet graine 2 | 2,5 % | 1466 | 1° | 5° | 15° |
| Emphase Cycle-Complet graine 2 | 17,5 % | 1164 | 6° | 28° | 77° |
