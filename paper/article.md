# Un code couleur caché dans les attributs d'un Global Workspace

*Brouillon d'article — corrections proposées à partir de la branche `publication` (250bd50). Figures : `paper/figures/` ; supplément :
[`paper/supplementaire/`](supplementaire/README.md).*

## Résumé

Un Global Workspace (GW) bimodal apprend à relier des images de formes simples et un vecteur
d'attributs (forme, taille, position, orientation). Quand la couleur est absente des attributs, une
traduction des attributs en image devrait ne rien en savoir. Des travaux antérieurs [1] y ont pourtant
trouvé des associations forme → couleur propres à chaque modèle, comparées à une synesthésie. Nous montrons
d'où vient cette couleur : **le décodeur d'attributs cache la couleur de l'image dans ses sorties, et le GW
la relit**. Traduire des attributs exacts donne un gris ; réinjecter les attributs décodés restitue la
teinte (R̄ de 0,70 à 0,99 dans 6 modèles, 0,73 à 0,99 sur 19 200 images nouvelles). Le code emprunte deux
canaux : une masse de probabilité infime attribuée aux formes absentes, et de petits écarts des attributs
continus, qui ne se lisent qu'avec la géométrie de l'image et ne distinguent guère que deux teintes
opposées. Aucun des deux ne domine partout. Le résidu de forme, greffé sur une autre
image, transmet autant de teinte que sur la sienne ; dans un modèle sur six, il forme à lui seul un code
complet, qui permet d'écrire une teinte choisie et que décrit une formule à deux primaires et réponse
logarithmique. Appris sur le seul chemin image → attributs, ce code prédit la couleur des associations
forme → couleur à 6° près (médiane de 10 associations) : elles sont la lecture d'un résidu fixe à travers
lui. Les modèles dont la cohérence de cycle est dix fois plus forte transmettent mieux la teinte, mais trois
modèles par réglage ne suffisent pas à l'établir.

## 1. Introduction

Dans un GW [2, 3], des encodeurs projettent chaque modalité dans un espace de travail commun et des
décodeurs en reconstruisent chaque modalité. Entraîné sur des paires image-attributs, le modèle sait
**traduire** (attributs → GW → image) et parcourir un **cycle complet** (image → GW → attributs → GW →
image). Si la couleur est retirée des attributs, la traduction doit produire une couleur que rien ne
spécifie, et le cycle complet devrait la perdre. Des travaux antérieurs [1] ont rapporté que la teinte
produite en traduction dépend de la forme au sein d'un modèle et change d'un modèle à l'autre, par
analogie avec la synesthésie humaine.

Nous cherchons par où passe cette couleur :

1. Sans perturbation, la traduction est grise ; une infime masse de probabilité sur les formes absentes
   suffit à la colorer dans la plupart des modèles (§ 3.1).
2. Le décodeur d'attributs cache la couleur de l'image dans ses sorties (§ 3.2).
3. Le GW lit ce code, par deux canaux : le résidu de forme, transportable d'une image à l'autre, et les
   écarts des attributs continus, liés à la géométrie et limités à peu près à un axe de teintes (§ 3.3).
4. Étude de cas : dans un modèle, le canal de forme est un code complet, où l'on écrit une teinte choisie en
   dosant le résidu (§ 3.4).
5. Une formule décrit la réponse au résidu : deux primaires à réponse logarithmique, additionnées (§ 3.5).
6. Les modèles à cohérence de cycle renforcée transmettent mieux la couleur (§ 3.6).
7. Le code du décodeur prédit la couleur des associations forme → couleur (§ 3.7).

## 2. Méthodes

**Modèles.** GW de la bibliothèque `shimmer` [2]. Domaine image : latent d'un VAE pré-entraîné (12
dimensions). Domaine attributs : probabilités des 3 formes (losange, œuf, triangle) et 5 attributs
continus (position x, y, taille, cosinus et sinus de l'orientation). Deux réglages, trois graines
chacun, sans couleur dans les attributs :

- **Référence** : poids des pertes par défaut (traduction 1, contrastive 0,1, demi-cycle 1, cycle 1) ;
- **Emphase Cycle-Complet** : cohérence de cycle ×10.

Contrôles : un modèle par réglage entraîné avec la couleur dans les attributs (« Modèle Complet »).

Durée prévue : 300 000 pas. Référence graine 1 s'est arrêtée à 206 550 pas ; les cinq autres modèles vont de
295 245 à 299 862. Les contrôles ont été arrêtés plus tôt (211 896 et 149 931 pas).

Trois autres réglages (traduction ×10, contrastive ×10, attributs continus ×5 ; trois graines chacun) servent
à fixer la portée des résultats ; détails en supplément.

**Données.** Simple Shapes [2] ; évaluation sur 153 600 images de 32 × 32 pixels : 3 formes × 25 teintes
(saturation 0,91 et luminosité 0,71 fixes) × 8 tailles × 16 orientations × 16 positions.

**Mesure de la couleur.** Masque de la forme par seuillage d'Otsu, couleur moyenne de 3 × 3 pixels au
barycentre ; teinte h et saturation S (HLS) ; plan de chrominance a = R − (G + B)/2,
b = √3/2 (G − B). Transmission de la teinte d'une source vers une sortie :
R̄ = |moyenne de exp(i(h_sortie − h_source))| (1 : transmise ; 0 : sans rapport).

**Interventions** (toutes en inférence, modèles figés) :

- *Résidu contrôlé* : vecteur de forme p_t = 1 − m, p_j = m·w, p_k = m·(1 − w) (masse m retirée à la
  forme cible t, répartie entre les deux autres selon w), toutes les autres entrées fixées.
- *Réinjection et greffe* : traduction des attributs que le GW décode d'une image (probabilités de forme
  p, attributs continus ĉ), entiers ou en partie, éventuellement posés sur la géométrie d'une autre
  image de même forme et d'une autre teinte (4 800 images par modèle).
- *Canal continu* : pour 192 géométries × 25 teintes, l'écart des attributs continus décodés à leurs
  vraies valeurs est séparé en un biais b, moyen sur les 25 teintes et donc sans couleur, et une partie κ
  qui dépend de la teinte. κ est ajouté, retiré, dosé, inversé, prédit pour une teinte non vue
  (harmoniques 1 et 2 de la teinte, ajustées géométrie par géométrie), ou remplacé par des témoins : écart
  aléatoire de même norme, κ d'autres teintes de la même géométrie, κ d'une autre géométrie. Mesure :
  T = moyenne de cos(h_sortie − h_source), qui, contrairement à R̄, vaut 0 en moyenne sans lien et ne compte
  pas comme transmise une teinte décalée. Critères de verdict fixés avant le calcul (différence de T ≥ 0,1
  et IC à 95 % au-dessus de 0, bootstrap des géométries).
- *Carte et écriture* : grille de 20 masses (0,01 à 3 %) × 41 répartitions sur 24 géométries ; pour chaque
  teinte cible, (m, w) choisi sur la moitié des géométries et testé sur l'autre moitié.

**Tests sur des images nouvelles.** Trois tests, avec leurs seuils, ont été écrits avant tout calcul
([protocole](protocole_tests.md)) sur 19 200 images dessinées par le générateur du jeu, à des géométries et
des teintes tirées au hasard : (A) relecture, réinjection et greffe ; (B) prédiction de la couleur des
associations à partir du seul code du décodeur ; (C) comparaison des deux canaux aux amplitudes que le
décodeur produit. Le test C n'était pas aveugle : les mesures antérieures laissaient attendre un échec chez
Référence. Résultats complets : [supplément S3](supplementaire/S3_images_nouvelles.md).

**Statistiques.** Unités explicites (exemple, image, modèle) ; intervalles de confiance à 95 % par
bootstrap ou de Wilson ; tests appariés de Wilcoxon ; correction de Holm.

## 3. Résultats

### 3.1 Sans résidu la traduction est grise ; une infime masse résiduelle la colore

À partir d'attributs exacts, les modèles sans couleur traduisent en formes presque grises : saturation
médiane 0,05 (Référence) et 0,04 (Emphase Cycle-Complet), contre 0,91 en entrée et 0,80 à 0,83 chez les
contrôles (figure S1).

Retirer 0,7 à 0,8 % de masse à la forme cible change tout (figure 2) : la saturation passe à 0,71–0,81
chez Référence graines 1 et 2 et à 0,59–0,85 chez Emphase Cycle-Complet (39 à 48 exemples colorés sur
48 ; Wilcoxon apparié, p < 10⁻⁴ après correction de Holm), avec une relation dose-réponse croissante
(ρ de Spearman médian par exemple ≥ 0,93). Chez Référence, 0,07 à 0,15 % suffit déjà. La saturation des contrôles ne bouge pas. La forme reste reconnue (95 à 100 %, sauf Emphase
Cycle-Complet graine 1 : 72 %). Une instance, Référence graine 0, ne répond que pour les losanges.
Statistiques : supplément S1.

**Le résidu de forme n'est pas pour autant le canal spécifique de la couleur.** Pour une perturbation
aléatoire minuscule (ε = 0,001) et de même amplitude, les attributs continus déplacent la couleur 84 à 166
fois moins (sauf Référence graine 0). Ce rapport ne vaut qu'à cette échelle : le décodeur produit des écarts
continus bien plus grands. Aux amplitudes naturelles (test C), l'effet d'un résidu de forme greffé vaut 0,24,
0,95 et 0,93 fois celui des écarts continus greffés chez Référence, et 3,71, 1,82 et 1,56 fois chez Emphase
Cycle-Complet. Le seuil fixé pour parler de canal spécifique, 5 fois, n'est atteint par aucun modèle. Déplacer
la couleur n'est d'ailleurs pas transmettre une teinte ; le § 3.3 sépare les deux.

**Portée.** La réponse au résidu n'est pas générale. Les 6 modèles sans couleur des réglages traduction ×10 et
contrastive ×10 restent gris avec un résidu de 1 % (saturation médiane 0,04 et 0,05) ; ceux du réglage
attributs continus ×5 se colorent (0,62). Neuf modèles sans couleur sur 15 répondent donc au résidu, dont
Référence graine 0 pour les seuls losanges.

![Figure 1](figures/fig1_associations_galerie.png)

**Figure 1 — Une synesthésie qui n'apparaît qu'avec un résidu.** Chaque ligne : la même description
(forme, position, taille, orientation) traduite par un modèle, avec des attributs exacts (à gauche,
toujours gris) puis avec un résidu fixe de 1 % (4 exemples non triés) ; bande : 240 des 51 200
traductions de la forme ; pourcentage : part des traductions à ±30° de la teinte dominante.
★ : même couleur quelle que soit la forme qui reçoit le résidu ; ◆ : même couleur pour au moins 4
directions de résidu sur 6 et trois amplitudes. Pour chaque forme, les associations les plus nettes parmi
les 6 modèles (au plus 5 ; seules celles de constance ≥ 60 % sont retenues).

**Les associations les plus nettes ne dépendent ni de l'orientation ni de la taille.** Pour chaque modèle et chaque
forme colorée, nous avons retrouvé la géométrie de chacune des 51 200 traductions de la forme (figure 1b ;
constance : part des traductions colorées, S ≥ 0,3, à ±30° de la teinte dominante). Dans les associations
les plus nettes, la teinte dominante est la même pour les 16 orientations et les 8 tailles, et pour 94 à
100 % des 16 positions : œufs cyan d'Emphase Cycle-Complet graine 0 (constance 99 % ; 95 à 100 % pour
chaque orientation), œufs et triangles jaunes de Référence graine 1 (88 et 86 %), losanges violets de
Référence graine 2 (72 %). La position est le facteur qui affaiblit le plus la constance (jusqu'à 9 % pour
certaines positions des œufs de Référence graine 1). Les associations faibles (constance < 50 %,
Emphase Cycle-Complet graines 1 et 2) changent au contraire de teinte avec l'orientation. Et aucune
association d'Emphase Cycle-Complet ne garde sa couleur pour au moins 4 directions de résidu sur 6 (supplément
S2).

**Aucune association universelle détectée.** D'un modèle à l'autre, une forme ne prend pas la même couleur : les
losanges ne sont colorés que dans 2 des 6 modèles (vert, violet). Les œufs et les triangles, colorés dans
5 des 6 modèles, prennent des teintes allant de l'orange au cyan (26° à 181°), jamais de bleu, de violet
ou de magenta, mais cette concentration n'est pas significative (test de Rayleigh, p = 0,13 et 0,27 ;
figure S15). Avec 5 modèles colorés par forme, le test ne prouve pas non plus l'absence de tendance commune.

![Figure 1b](figures/fig1b_associations_par_geometrie.png)

**Figure 1b — Couleur de chaque association selon la géométrie : stable pour les plus nettes, variable pour les faibles.** Une ligne par forme colorée de
chacun des 6 modèles (traduction avec un résidu fixe de 1 %) ; chaque case : couleur médiane des
traductions colorées pour une orientation (16), une taille (8) ou une position (16) ; pourcentage :
constance sur toutes les géométries.

![Figure 2](figures/fig2_saturation_dose_reponse.png)

**Figure 2 — Effet dose-réponse de la masse résiduelle.** Gauche : saturation médiane des traductions
selon l'amplitude ε de la perturbation du vecteur de forme (masse retirée : 0,71 ε à 0,82 ε ; premier
point : sans perturbation) ; une courbe par instance ; tirets gris : contrôles ; la courbe basse de
Référence est la graine 0. Centre : même perturbation aléatoire, à amplitude égale, sur les attributs continus ; aux amplitudes
naturelles, les deux canaux ont des effets comparables (§ 3.1).
Droite : forme reconnue après ré-encodage de l'image traduite (traits pleins : directions qui restent dans
le simplexe ; pointillés : hors du simplexe).

### 3.2 Le décodeur d'attributs cache la couleur de l'image

Nous avons fait passer 19 200 images par image → VAE → GW → décodeur d'attributs et prédit la couleur
d'entrée à partir des seules sorties du décodeur (régressions ridge, k plus proches voisins et petit
perceptron ; R² en validation croisée ; couleurs mélangées : R² ≤ 0).

| R² de la chrominance d'entrée | résidu de forme | écarts continus + géométrie | tout | latent du GW | transmission en cycle complet R̄ |
|---|---|---|---|---|---|
| Référence (3 graines) | 0,36 (0,24–0,43) | 0,60 | 0,83 (0,75–0,89) | 0,95 | 0,79 |
| Emphase Cycle-Complet (3 graines) | 0,65 (0,42–0,96) | 0,55 | 0,96 (0,94–0,98) | 0,99 | 0,99 |
| Contrôles | ≤ 0,02 | ≤ 0,13 | ≤ 0,15 | 1,00 | – |

La couleur se relit dans des sorties qui n'en contiennent pas ; les contrôles, qui la reçoivent par un
attribut dédié, n'en cachent pas. Sur des images nouvelles (test A), R² = 0,73 à 0,98 dans les 6 modèles
et au plus 0,03 chez les contrôles. Avec les couleurs de l'entraînement, souvent sombres ou ternes, la relecture
baisse (0,54 à 0,70 chez Référence, 0,77 à 0,90 chez Emphase Cycle-Complet ; mesure sans seuil). Le latent du GW contient la couleur ; c'est le décodeur d'attributs
qui la laisse fuir. Ce qui se relit prédit ce que le cycle complet restitue (ρ de Spearman 0,99 sur
15 modèles, dont ceux de trois réglages exploratoires ; supplément). Les résidus en jeu sont ceux du
§ 3.1 : sur de vraies images, la masse résiduelle produite par le décodeur a pour médiane 0 à 0,02 % chez
Référence (15 à 27 % des images au-delà de 0,07 %) et 0,4 à 1 % chez Emphase Cycle-Complet.

![Figure 3](figures/fig3_couleur_lisible_regression.png)

**Figure 3 — La couleur de l'image se relit dans les attributs décodés.** R² de la chrominance d'entrée
par modèle et groupe de variables (bleu : résidu de forme ; rouge : écarts des attributs continus ;
vert : écarts + géométrie ; jaune : tout) ; trait noir : couleur lue dans le latent du GW ; étoile :
contrôles. Droite : R² du résidu (bleu) et de « tout » (jaune) contre la transmission de la teinte en
cycle complet, une marque par instance.

### 3.3 Le GW lit ce code, par deux canaux

Pour chaque image, nous traduisons des vecteurs d'attributs construits à partir de ce que le GW en décode
et mesurons la transmission R̄ de la teinte de l'image source (figure 4 ; 4 800 images par modèle ; IC à
95 % de largeur ≤ 0,04) :

| R̄ (teinte de la source) | attributs exacts | décodés entiers (p, ĉ) | résidu de forme seul (p, c) | écarts continus seuls (t, ĉ) | greffe : résidu d'une autre image | greffe : écarts d'une autre image |
|---|---|---|---|---|---|---|
| Référence, graines 0 / 1 / 2 | 0,01–0,02 | 0,70 / 0,81 / 0,85 | 0,09 / 0,28 / 0,37 | 0,61 / 0,51 / 0,53 | 0,10 / 0,28 / 0,31 | 0,01–0,03 |
| Emphase Cycle-Complet, graines 0 / 1 / 2 | 0,00–0,01 | 0,99 / 0,98 / 0,99 | 0,87 / 0,14 / 0,13 | 0,18 / 0,07 / 0,09 | 0,82 / 0,12 / 0,13 | 0,01–0,02 |

Pour les greffes, la source est l'image donneuse ; la teinte du receveur n'est pas transmise (R̄ ≤ 0,04).

- **Le GW lit le code.** Des attributs exacts donnent un gris ; les attributs décodés redonnent la
  couleur. C'est le cycle complet refait en deux étapes ; l'accord avec l'évaluation standard (écart médian
  0,002) vérifie donc le calcul et n'apporte pas de preuve de plus. Sur des images nouvelles : R̄ de 0,73 à
  0,99, contre 0,02 au plus avec des attributs exacts.
- **Le résidu de forme est transportable, mais rarement riche.** Greffé sur la géométrie d'une autre image, il
  transmet la teinte du donneur presque autant que sur sa propre image (écart ≤ 0,06 ; ≤ 0,07 sur des images
  nouvelles). Chez Emphase Cycle-Complet graine 0, il porte à lui seul presque toute la couleur (R̄ = 0,87 ;
  greffé : 0,82) ; dans les cinq autres modèles, il en porte peu (greffé : 0,10 à 0,31).
- **Les écarts des attributs continus sont un code lié à la géométrie.** Sur leur propre image, ils
  transmettent la couleur, surtout chez Référence (0,51 à 0,61) ; greffés sur une autre géométrie, plus
  rien (≤ 0,03).
- **Les deux canaux se complètent, chacun lu dans le contexte des autres attributs décodés.** Chez
  Emphase Cycle-Complet graines 1 et 2, un canal posé sur des attributs exacts transmet peu (0,07 à 0,14).
  Mais il suffit de garder le biais de décodage b, qui ne contient pas de couleur, pour que le résidu de
  forme transmette T = 0,73 et 0,80 ; de même, κ transmet 0,71 et 0,61 quand le résidu de forme est
  remplacé par sa moyenne sur les teintes. Les deux ensemble : 0,98 et 0,99. Aucun des deux canaux n'est
  donc vide de couleur sans l'autre : c'est le reste des attributs décodés qui manquait.
- **Les canaux se partagent le cercle des teintes** (figure S10). Chez Référence, de façon semblable
  pour les trois graines, le résidu de forme transmet une bande jaune-orangé (environ 40 à 110°), les
  écarts continus les verts (environ 120 à 170°) et les bleu-violet (environ 240 à 300°) ; le cycle
  complet restitue l'union de ces bandes et perd les rouges et les cyans.

![Figure 4](figures/fig4_greffe.png)

**Figure 4 — Réinjection et greffe du code couleur.** Haut : transmission R̄ de la teinte de l'image source
(l'image elle-même ; le donneur pour les greffes, sur fond gris), par condition et par instance, IC à
95 % ; bas : saturation médiane des traductions. Attributs exacts : gris ; attributs décodés entiers : la
couleur revient ; le résidu de forme d'une autre image transmet sa teinte ; les écarts continus d'une
autre image, non.

![Figure 4b](figures/fig4b_greffe_exemples_cycle_complet.png)

**Figure 4b — Exemples (Emphase Cycle-Complet graine 0, œufs).** Colonnes : image d'entrée ; traduction
des attributs exacts (gris) ; des attributs décodés entiers (la couleur revient) ; du seul résidu de
forme ; des seuls écarts continus ; du résidu de forme d'une autre image (carré en coin : teinte de cette
image) ; des écarts continus d'une autre image. Le résidu greffé transmet la teinte du donneur (jaune,
vert, cyan), parfois pâlie ; les écarts continus greffés ne transmettent rien. Référence : figure S11.

**Le canal continu porte un vrai code, mais presque limité à un axe de teintes** (figure 4c). Une perturbation
de même taille suffirait-elle à colorer la traduction ? Non :

| T (teinte de la source) | κ (écarts réels) | écart aléatoire de même norme | κ d'autres teintes | κ d'une autre géométrie | κ inversé | κ prédit, teinte non vue | cycle complet | cycle complet sans κ |
|---|---|---|---|---|---|---|---|---|
| Référence, graines 0 / 1 / 2 | 0,61 / 0,52 / 0,55 | 0,00–0,02 | −0,01–0,00 | 0,06–0,07 | −0,56 / −0,49 / −0,53 | 0,60 / 0,52 / 0,56 | 0,71 / 0,82 / 0,87 | 0,13 / 0,40 / 0,41 |
| Emphase Cycle-Complet, graines 0 / 1 / 2 | 0,15 / 0,07 / 0,10 | −0,01–0,00 | 0,00–0,01 | 0,03–0,07 | −0,16 / −0,07 / −0,10 | 0,15 / 0,07 / 0,10 | 0,99 / 0,98 / 0,99 | 0,98 / 0,73 / 0,80 |

- *Suffisance.* Chez Référence, κ transmet la teinte et les témoins non ; inversé, il donne une teinte
  presque opposée. Chez Emphase Cycle-Complet, l'effet de κ seul est faible et ne passe le seuil fixé que
  pour la graine 0.
- *Nécessité.* Sans κ, le cycle complet perd une grande part de la teinte chez Référence et une partie chez
  Emphase Cycle-Complet graines 1 et 2 ; rien chez la graine 0, dont le résidu de forme suffit.
- *Où.* κ restreint à l'orientation transmet presque autant que κ entier (Référence : 0,50 à 0,58) ;
  restreint à la position ou à la taille, presque rien (≤ 0,04). Chez Référence, 75 % de sa variance tient à la distance de
  (cos, sin) au cercle unité, un degré de liberté que des attributs exacts n'utilisent jamais.
- *Combien de teintes* (analyse exploratoire, faite après avoir vu les résultats). Un canal limité à deux
  teintes opposées donnerait T = 2/π = 0,64 et 33 % de teintes à ±30° ; Référence atteint 0,52 à 0,61 et 29
  à 31 %. À géométrie fixée, 64 à 83 % des teintes produites sont à ±30° de l'un de deux pôles opposés
  (hasard : 33 %). « Écrire » une teinte non vue par ce canal revient donc surtout à choisir le bon côté du
  cercle, pas une teinte précise.

*Images nouvelles.* Refait avec les mêmes critères sur 96 géométries tirées au hasard, le test donne les mêmes
verdicts de suffisance et de nécessité dans les 6 modèles ; T de κ seul et des cycles complets, avec ou sans κ, à
0,05 près (supplément S3).

**Déplacer la couleur n'est pas la transmettre.** Le test C (§ 3.1) comparait des déplacements. Sur ces mêmes
images (analyse exploratoire), un écart aléatoire de même norme déplace la couleur aux trois quarts de κ chez
Référence (53 à 56 unités RGB contre 73 à 75) sans rien transmettre (T ≤ 0,01). Chez Emphase Cycle-Complet, le biais
b, qui ne contient aucune teinte, produit à lui seul presque tout le déplacement (40, 47 et 116, contre 46, 47 et 117
avec κ). L'échec du test C dit donc que la forme n'est pas le seul canal auquel la traduction est sensible ; il ne
mesure pas la part de couleur portée par chacun.

**Quelle part pour chaque canal ?** Pour la mesurer, on retire du cycle complet la seule partie colorée d'un canal
(T, images nouvelles) :

| | cycle complet | sans la couleur du résidu de forme | sans la couleur des écarts continus (κ) |
|---|---|---|---|
| Référence, graines 0 / 1 / 2 | 0,71 / 0,83 / 0,87 | 0,62 / 0,64 / 0,60 | 0,13 / 0,42 / 0,45 |
| Emphase Cycle-Complet, graines 0 / 1 / 2 | 0,99 / 0,98 / 0,99 | 0,33 / 0,71 / 0,64 | 0,99 / 0,77 / 0,80 |

Référence dépend surtout des écarts continus, Emphase Cycle-Complet davantage du résidu de forme.

![Figure 4c](figures/fig4c_canal_continu.png)

**Figure 4c — Le GW lit la partie des écarts continus qui dépend de la teinte.** Transmission T de la teinte
d'entrée selon ce qui est placé dans les attributs ; t : forme exacte ; p : probabilités de forme décodées ;
p moyen : les mêmes, moyennées sur les teintes ; c : attributs continus exacts ; b : biais de décodage ; κ : partie
qui dépend de la teinte. Haut : forme exacte ; bas : cycle complet. Bleu : interventions ; gris : témoins ;
barres : IC à 95 %. Cinq réglages : figure S16.

### 3.4 Carte et écriture du canal de forme : un modèle sur six

Nous avons traduit, pour chaque forme et 8 géométries, une grille de 20 masses résiduelles (0,01 à 3 %)
× 41 répartitions entre les deux formes absentes (figure 6).

Chez **Emphase Cycle-Complet graine 0**, le résidu seul est un code couleur complet :

- il colore la traduction dès 0,03 % de masse (œufs ; 0,08 % pour les triangles, 0,27 % pour les
  losanges) ; à 1 %, saturation médiane 0,73 à 0,92, forme reconnue à 100 % ;
- il atteint tous les secteurs de 30° du cercle des teintes pour les losanges et les œufs (9 sur 12 pour
  les triangles) ;
- il ne dépend presque pas de la géométrie : à résidu égal, l'écart-type circulaire de la teinte entre
  géométries est de 6° (œufs) et 4° (triangles), 32° pour les losanges ;
- il permet d'**écrire** une teinte : en choisissant (m, w) sur 4 géométries, on obtient la teinte voulue
  (±30°, forme colorée et reconnue) sur 4 autres géométries dans 94 % des cas pour les œufs (12 cibles
  sur 12 atteignables), 72 % pour les triangles (9 sur 12) et 48 % pour les losanges (figure 7). Les verts
  et les cyans sont saturés ; les rouges, les bleus et les magentas restent pâles. Pour les œufs, sur les 70
  façons de partager les 8 géométries, la médiane est de 90 %.

Dans les autres instances, le canal de forme est plus pauvre : 0 à 4 secteurs atteints, une teinte qui
dépend davantage de la géométrie (17 à 67°) et 0 à 5 teintes cibles atteignables par forme (figures S12
à S14) ; en comptant les 12 teintes demandées, 21 % au plus des essais réussissent. La richesse du code de forme est donc propre à chaque instance, comme les associations
synesthésiques qu'il produit.

![Figure 5](figures/fig5_deplacement_chrominance_emphase_cycle_complet.png)

**Figure 5 — La couleur suit la répartition du résidu (Emphase Cycle-Complet).** Déplacement moyen
(Δa, Δb) de la couleur traduite pour 36 directions de perturbation du vecteur de forme (ε = 0,01) ; un
panneau par forme, une courbe par instance (gris : contrôle) ; trait épais : directions qui restent dans
le simplexe, de « tout vers une forme absente » à « tout vers l'autre ». Chaque instance a sa propre
direction (arbitraire) et la couleur parcourt un grand arc quand la répartition change. Ce balayage est trop
grossier pour dire si elle le fait par degrés ; la carte, sept fois plus fine, le montre : entre répartitions
voisines, la teinte change de 1 à 2° en médiane (95 % des écarts sous 12° ; supplément S3). Référence : figure S5.

![Figure 6](figures/fig6_carte_du_code.png)

**Figure 6 — Carte du code de forme (Emphase Cycle-Complet graine 0).** Couleur réellement produite en
traduction selon la masse résiduelle m (ordonnée, échelle logarithmique) et sa répartition w entre les
deux formes absentes (abscisse), pour deux géométries de chaque forme. Sous 0,03 % la forme est grise ;
au-delà, la teinte dépend de façon régulière de (m, w), et la carte est presque la même d'une géométrie à
l'autre pour les œufs et les triangles.

![Figure 7](figures/fig7_ecriture_d_une_teinte.png)

**Figure 7 — Écrire une teinte avec le résidu de forme (Emphase Cycle-Complet graine 0).** Ligne du
haut : teinte demandée ; dessous : traduction, sur des géométries non utilisées pour choisir le résidu,
avec la masse et la répartition choisies pour cette teinte (moins de 3 % de masse ; « – » : teinte non
atteignable pour cette forme).

### 3.5 Une description : deux primaires, une réponse logarithmique

**Où naît la non-linéarité.** En suivant la réponse au résidu étage par étage (sortie e de l'encodeur du
GW, état z = tanh(e) de l'espace de travail, latent du VAE, valeurs avant la sigmoïde de sortie, couleur),
on la trouve fixée dès l'encodeur du GW, un perceptron ReLU qui reçoit les 3 probabilités de forme et les
5 attributs continus. Son gain |Δe|/m vaut 60 à 170 tant que m ≤ 0,1 %, puis chute (4 à 21 à m = 5 %),
sauf chez Référence graine 0, qui ne répond presque pas :
la réponse est très sensible aux masses infimes, puis compressive. La tangente hyperbolique ne fait que
suivre (z ≈ e) et la sigmoïde de sortie n'est pas en cause : un mélange linéaire placé juste avant elle
prédit mal les grandes quantités. Chez Référence, la direction de la réponse reste la même quand m
augmente (cosinus 0,86 à 0,99 entre 0,001 % et 5 %) ; chez Emphase Cycle-Complet, elle tourne (0,62 à
0,87), ce qui fait tourner la teinte. Détails : supplément.

**Une formule.** La sortie de l'encodeur se décrit par deux contributions, une par forme absente, dont
l'effet croît comme le logarithme de la probabilité qu'on lui donne, et qui s'additionnent :

    e(m, w) = e0 + φ(m·w)·g_j + φ(m·(1 − w))·g_k,     φ(x) = x0·log(1 + x / x0)

Ajustée géométrie par géométrie sur la moitié des quantités, elle prédit l'autre moitié (0,001 % à 5 %)
avec R² = 0,76 à 0,99 pour les 6 modèles et les 3 formes, contre −0,34 à 0,77 sans compression
(φ(x) = x ; seule exception, les œufs de Référence graine 0, dont la réponse, minuscule, est linéaire).
Le logarithme n'est comparé qu'à une droite : une autre fonction compressive pourrait convenir aussi bien.

Des primaires communes à toutes les géométries ne sont qu'une approximation, et chez Emphase Cycle-Complet
graine 0 seulement. Ajustée sur 3 géométries, la formule y explique une partie de la sortie de l'encodeur sur 3
autres (R² de 0,35 à 0,58), assez pour prédire la couleur produite (erreur de teinte médiane 5 à 16°, R² de la
saturation 0,78 à 0,95, contre 0,07 à 0,48 sans compression ; figure 9). Pour les œufs, la compression
n'améliore pas la teinte (16° avec, 15° sans). Dans les autres modèles, ces directions changent avec la
géométrie : la forme de la formule tient, pas des primaires communes.

**Une analogie avec la vision des couleurs.** Elle décrit des régularités, sans impliquer un mécanisme commun.

- *Gain énorme pour des masses infimes, puis compression* : comme la loi de Weber–Fechner, la réponse
  croît comme le logarithme de l'intensité du stimulus.
- *La teinte* : à faible quantité, c'est celle du mélange des deux primaires dans la proportion
  w : (1 − w), comme deux projecteurs colorés dont on dose les intensités.
- *La teinte qui tourne avec la quantité* : la compression change le rapport effectif des deux
  contributions quand m grandit (φ(0,8 m)/φ(0,2 m) se rapproche de 1). C'est l'analogue de l'effet
  Bezold–Brücke, où la teinte perçue change avec l'intensité parce que les canaux de couleur sont
  compressés inégalement.
- *Une teinte par forme chez Référence* : une seule des deux primaires est active (voir ci-dessous).

**Une palette canonique.** Plutôt qu'un vecteur de bruit tiré au hasard, trois directions de référence
caractérisent chaque modèle : tout le résidu vers l'une des formes absentes, moitié-moitié, ou tout vers
l'autre (figure 8, m = 0,9 %).

- *Référence : une « clé » par forme.* Seule l'une des deux formes absentes colore la traduction, toujours
  de la même teinte. Graine 2 : du résidu sur l'œuf rend les losanges violet-bleu (249°) ; du résidu sur le
  losange rend les œufs orange (28°) ; vers l'autre forme absente, rien.
- *La palette prédit les associations observées avec le bruit.* Le vecteur de [1] envoie 35 % du résidu
  du losange vers l'œuf, d'où les losanges violet-bleu de Référence graine 2 (figure 1).
- *Emphase Cycle-Complet graine 0 : deux primaires très différentes, presque opposées.* Pour l'œuf : jaune-vert
  (93°) vers le losange, lavande très pâle (275°) vers le triangle, cyan (187°) moitié-moitié ; d'où une gamme
  complète de teintes.

![Figure 8](figures/fig8_palette_canonique.png)

**Figure 8 — Palette canonique des 6 modèles.** Pour chaque forme, couleur produite quand 0,9 % de résidu va
tout vers l'une des formes absentes (à gauche, à droite) ou moitié-moitié (au centre) ; médiane sur 8
géométries.

![Figure 9](figures/fig9_formule.png)

**Figure 9 — La formule prédit la carte du code sur une géométrie non vue.** Couleur selon la quantité m
(ordonnée, de 0,001 % à 5 %) et la répartition w du résidu : observée (gauche), prédite par la formule
(centre, primaires communes ajustées sur d'autres géométries), prédite sans compression (droite). Haut :
Emphase Cycle-Complet graine 0, où la formule reproduit la carte ; bas : Référence graine 1, où les
primaires dépendent de la géométrie et la formule à primaires communes échoue.

### 3.6 Avec une cohérence de cycle renforcée, la couleur passe mieux

| | Référence | Emphase Cycle-Complet |
|---|---|---|
| Masse résiduelle produite sur de vraies images (médiane) | 0–0,02 % | 0,4–1 % |
| Transmission de la teinte en cycle complet | 0,70–0,85 | 0,98–0,99 |
| R² de la couleur d'entrée, résidu de forme seul (régression) | 0,24–0,43 | 0,42–0,96 |
| Résidu de forme seul, réinjecté (R̄) | 0,09–0,37 | 0,13–0,87 |
| Écarts continus seuls, réinjectés (R̄) | 0,51–0,61 | 0,07–0,18 |
| Cycle complet privé de la couleur des écarts continus (T) | 0,13–0,41 | 0,73–0,98 |
| Dépendance de la teinte à la répartition du résidu (écart médian entre extrêmes) | 18–28° (2 instances sur 3) | 65–156° |

Les trois modèles à cohérence de cycle dix fois plus forte transmettent la teinte presque intacte, et leur
décodeur produit des résidus des dizaines de fois plus grands. Les deux groupes ne se recouvrent pas, mais avec
trois modèles contre trois, le test de permutation bilatéral ne peut pas descendre sous p = 0,10, sa valeur ici.
L'effet reste donc à confirmer.

**Le code se déplace-t-il vers le résidu de forme ? Les mesures ne concordent pas.** Posé seul sur des attributs
exacts, ce résidu ne transmet pas mieux la teinte qu'en Référence, sauf dans une instance (0,87, 0,14 et 0,13 contre
0,09, 0,28 et 0,37 ; p = 0,80). Retiré du cycle complet, il manque davantage (perte de T de 0,66, 0,27 et 0,35 contre
0,09, 0,19 et 0,27), et κ manque moins (0,01, 0,21 et 0,18 contre 0,58, 0,41 et 0,42). Ces deux écarts vont dans le
sens d'un déplacement, mais p = 0,10 au mieux là encore. Le code
complet et indépendant de la géométrie de la graine 0 est un cas sur trois, dont la fréquence est inconnue. Chez
Emphase Cycle-Complet, même le contrôle, qui reçoit pourtant la couleur, reste sensible au résidu de forme
(supplément S1).

### 3.7 Le code du décodeur prédit les associations forme → couleur

Si une association est la lecture d'un résidu fixe à travers le code, on doit pouvoir la prédire sans regarder
une seule traduction. Pour chaque modèle et chaque forme, nous avons appris la relation entre résidu et couleur sur
le seul chemin image → attributs, puis nous l'avons lue au résidu fixe de 1 % (test B).

Sur 18 couples modèle × forme, 10 ont une couleur assez saturée et constante pour qu'il y ait une teinte à prédire.
L'erreur médiane est de **6°** (19° au plus), contre 69° quand on échange les modèles (p = 0,003). Hors verdict, le
réglage attributs continus ×5 va dans le même sens (7 associations, 1 à 30°). Les réglages traduction ×10 et
contrastive ×10, qui n'utilisent presque pas le résidu de forme, restent gris.

Cette prédiction relie les associations au code. Elle ne montre pas encore qu'elles disparaissent quand le code ne
peut pas se former ; c'est l'objet d'un entraînement où les probabilités de forme sont durcies en one-hot (§ 5).

## 4. Discussion

**Une stéganographie induite par la cohérence de cycle.** Pour reconstruire l'image après un passage par
les attributs, un modèle privé d'attribut de couleur a intérêt à cacher la couleur dans ce qu'il décode.
Les modèles de type CycleGAN cachent ainsi de l'information dans des signaux de faible amplitude [4, 5].
Nous retrouvons ce phénomène dans un GW, sur une sortie symbolique (des probabilités de classes) et sur
des attributs continus, et nous montrons qu'il est lu : réinjecté, le code restitue la couleur ; greffé,
il la transporte. Que des probabilités de concepts transportent plus que le concept est aussi connu des modèles
à goulot conceptuel, où les durcir ne suffit pas toujours [7] ; des défenses existent pour les modèles à cohérence de
cycle [6].

**Que devient la « synesthésie » ?** Traduire avec un petit résidu fixe revient à lire le canal de forme de ce code,
d'où une couleur propre à chaque forme et à chaque modèle, prévisible à partir du code (§ 3.7). Le mot reste une
analogie : une description exacte donne du gris, le résidu fixe est ajouté par l'expérimentateur, et la plupart des
associations changent avec la direction de ce résidu. Une synesthésie humaine est au contraire automatique et
stable.

**Deux canaux de nature différente, sans canal dominant.** Le résidu de forme se transporte d'une géométrie à
l'autre et, dans un modèle, se cartographie et s'écrit. Les écarts des attributs continus forment un code lié à la
géométrie : ils ne prennent sens qu'avec la position, la taille et l'orientation de l'image, passent
surtout par l'orientation et ne distinguent guère que deux teintes opposées. Un seul axe ne peut pas porter
un cercle de teintes, ce qui expliquerait que les deux canaux se complètent : chez Référence, ils se
partagent le cercle de façon reproductible d'une graine à l'autre ; chez Emphase Cycle-Complet, le résidu de
forme suffit dans une instance, et les deux autres ont besoin des deux canaux.

**Une réponse compressive.** La réponse au résidu ressemble à celle d'un système sensoriel : logarithmique en
intensité, avec une teinte qui vient du mélange de deux primaires et dérive avec l'intensité. C'est une description
commode, non la preuve d'un mécanisme commun. La palette canonique caractérise chaque modèle sans dépendre du tirage
d'un bruit.

**Conséquences.** (i) Un « vide sémantique » n'est pas vide : la couleur passe par les canaux censés
l'exclure. (ii) Une teinte de gris n'est pas une couleur : les mesures de synesthésie doivent contrôler
la saturation. (iii) Une association « ce modèle voit les X en Y » ne vaut que pour une direction de
résidu (figure S8).

**Limites.** Trois instances par réglage, donc aucune conclusion statistique sur l'effet du cycle ; pas de modèle
sans cohérence de cycle ; un seul jeu de données, à saturation et luminosité fixes, et une relecture moins bonne avec
les couleurs de l'entraînement ; un seul code de forme vraiment complet sur six instances ; six modèles sur quinze
qui ne répondent pas au résidu de forme ; des images nouvelles, mais aucun modèle nouveau.

## 5. Suite

Deux tests sont en cours, avec des critères fixés avant l'entraînement ([protocole](protocole_tests.md)), sur 20
modèles neufs :

- **Effet du cycle** : cinq graines par poids de cohérence de cycle (0, ×1, ×10), à durée égale.
- **Rôle causal du résidu** : cinq modèles dont les probabilités de forme sont durcies en one-hot dans le cycle. Si les
  associations sont la lecture du résidu, ils doivent rester gris même quand on leur ajoute ce résidu ; la couleur
  peut encore passer par les attributs continus.

Resteraient ensuite la fréquence des codes de forme complets, qui demande bien plus de graines, et la capacité de
chaque canal en bits.

## Références

1. Emanuelli, A. (2025). *Définition et émergence d'une synesthésie artificielle dans un modèle
   d'apprentissage profond inspiré de la théorie du Global Workspace* [Mémoire de M2].
2. Devillers, B., Maytié, L., VanRullen, R. (2024). *Semi-supervised multimodal representation learning
   through a global workspace.*
3. VanRullen, R., Kanai, R. (2021). *Deep learning and the Global Workspace Theory.*
4. Chu, C., Zhmoginov, A., Sandler, M. (2017). *CycleGAN, a master of steganography.*
5. Zhu, J.-Y., Park, T., Isola, P., Efros, A. A. (2017). *Unpaired image-to-image translation using
   cycle-consistent adversarial networks.*
6. Bashkirova, D., Usman, B., Saenko, K. (2019). *Adversarial Self-Defense for Cycle-Consistent GANs.*
   arXiv:1908.01517.
7. Mahinpei, A., Clark, J., Lage, I., Doshi-Velez, F., Pan, W. (2021). *Promises and Pitfalls of Black-Box Concept
   Learning Models.* arXiv:2106.13314.
