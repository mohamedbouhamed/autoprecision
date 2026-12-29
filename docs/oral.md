# AutoPrecision · fiche pour l’oral

## Le résultat à défendre en priorité

« Mon hypothèse était que les gradients aideraient à choisir les matrices
à protéger. Pour la tester, j’ai comparé des allocations de taille identique
sur deux modèles. Sur un échantillon de WikiText-2, le gradient réduit la
perplexité de 10,05 % sur SmolLM2 et de 5,84 % sur Qwen par rapport à la
moyenne géométrique de cinq tirages aléatoires. Mais une erreur quadratique
simple fait presque aussi bien sur SmolLM2 et légèrement mieux sur Qwen.
Avec seulement 16 fenêtres, les écarts entre ces deux méthodes restent
incertains. Si la calibration coûte cher, je commencerais donc par la méthode
qui évite la rétropropagation. »

**Pourquoi ne pas dire que les deux méthodes se valent ?** Les intervalles
à 95 % incluent zéro. Ils restent aussi compatibles avec de petits avantages
dans les deux directions. Démontrer une équivalence demanderait de fixer une
marge acceptable avant le test et de disposer de suffisamment de données.

**Comment lire la courbe ?** Chaque point vert représente un compromis observé.
Un point disparaît si une autre configuration utilise au plus autant d’octets
et donne une perplexité au moins aussi basse avec un gain strict sur un axe.
Le point orange est le témoin aléatoire. La courbe ne garantit aucun optimum
entre les budgets mesurés.

[Note scientifique et graphiques](../paper/autoprecision.pdf)

## Première étude sur Shakespeare

## La question de départ

Imagine que tu disposes de 90 matrices de même taille. Tu peux en garder 22
en huit bits et tu dois stocker les 68 autres en quatre bits. Comment choisir
celles qui méritent les quatre bits supplémentaires ?

## Explication en une minute

« J’ai travaillé sur SmolLM2, un modèle de langage de 135 millions de
paramètres. Je voulais savoir si l’erreur locale d’arrondi permet de prédire
la qualité du texte modélisé. J’ai donc comparé plusieurs allocations qui
occupent exactement le même espace. Pour chaque matrice, je mesure comment
changer la précision modifie sa sortie. Puis je pondère cette perturbation
par le gradient de la perte de prédiction du prochain token. Cela donne plus
de poids aux erreurs auxquelles le modèle est sensible. Une seule
rétropropagation suffit pour obtenir ces gradients, sans réentraîner le modèle.

Sur 4 080 prédictions de Shakespeare, la perplexité passe de 45,81 pour la
moyenne géométrique de cinq allocations aléatoires à 40,80 avec ce critère.
Le modèle d’origine reste meilleur à 37,94. J’ai donc réduit une partie de
la dégradation due à la compression. »

## Questions possibles du jury

**Pourquoi la perplexité ?** Elle vaut exp de la perte moyenne de prédiction
du prochain token. Elle baisse quand le modèle donne plus de probabilité aux
tokens observés. Une baisse de 10,94 % ne signifie pas 10,94 % de bonnes
réponses en plus. Les comparaisons gardent le même tokenizer et le même texte.

**Comment justifier le tri ?** Chaque promotion en huit bits coûte 442 368
octets. À coût identique, remplacer une promotion par une autre de gain
supérieur améliore la somme des gains. Les 22 plus grands gains sont donc
optimaux pour ce score additif. Les interactions entre matrices peuvent
changer le classement réel. Si les coûts diffèrent, la bibliothèque utilise
une programmation dynamique qui élimine les allocations dominées.

**Comment calculer le stockage ?** Chaque matrice contient 576 × 1 536 poids.
Par groupe de 64 poids on stocke aussi une échelle de quatre octets. Une
matrice INT4 occupe 497 664 octets, une INT8 en occupe 940 032. Le total est
68 × 497 664 + 22 × 940 032 = 54 521 856 octets pour les projections MLP.

**Quel est le contre-exemple intéressant ?** Normaliser l’erreur par l’énergie
de la sortie semble raisonnable, mais donne ici 47,61 de perplexité. Ce score
choisit 18 projections de type up sur 22. Le gradient en choisit 10. Ce constat
décrit la sélection et ne démontre pas à lui seul la cause de l’écart.

**As-tu accéléré le modèle ?** Je mesure le stockage des poids compactés.
Je les décompresse en FP32 pour isoler la qualité. Sur Qwen, le débit passe de 29,4 à 5,0 tokens/s si je décompacte les poids
à chaque token. Quand je les décompresse une seule fois, je retrouve 29,6
tokens/s. Il faudrait tester des noyaux fusionnés et mesurer le pic de mémoire.

**Quelle est ta contribution ?** La comparaison contrôlée des critères,
l’implémentation et les tests. La recherche d’échelles inspirée d’AWQ est une
expérience séparée. Je ne revendique pas l’invention de la pondération par
gradient. La deuxième expérience utilise Qwen et WikiText-2.

**Le résultat dépend-il du passage choisi ?** En refaisant la calibration
sur deux autres passages, on obtient 40,96 et 40,98. Une règle qui protège
simplement les 11 premières et 11 dernières projections donne 42,40.
Ces contrôles ont été ajoutés après la première expérience. Ils utilisent
les mêmes 16 fenêtres de test. Il reste à vérifier sur un corpus indépendant.
