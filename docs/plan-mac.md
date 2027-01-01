# AutoPrecision sur Apple M4, 16 Go

**Question principale** — À taille de poids égale, le gradient préserve-t-il mieux les prédictions que l’erreur quadratique moyenne (MSE) et que le choix des premières et dernières projections ? Quel temps de calibration supplémentaire faut-il payer ?

## Campagne locale

| Étape | Protocole | Décision |
|---|---|---|
| 1. Vitesse | SmolLM2 135M et Qwen2.5 0,5B, première couche, projections gate et down. FP16, INT4 et INT8 natifs sur MPS, 1 à 256 lignes. | Repérer les tailles où la compression accélère le calcul. |
| 2. Qualité | Sur les deux mêmes modèles, comparer FP16, MSE, gradient, extrémités et trois tirages aléatoires sur 20 480 prédictions identiques par modèle. | Mesurer la dégradation par rapport au FP16 et comparer les allocations au même budget. |
| 3. Stabilité | 32, 128 et 256 tokens sur trois extraits du train de WikiText-2 aux positions 0, 100 000 et 200 000 caractères. | Comparer les sélections et les 4 096 premières prédictions communes à chaque variante, sans choisir de gagnant sur le test. |
| 4. Passage à l’échelle du test | Prolonger FP16, MSE, gradient et extrémités à 100 096 prédictions puis sur tout le test. Calibration principale fixée à 256 tokens, extrait 0. | Vérifier si le classement tient quand on élargit le corpus. |
| 5. Taille des modèles | Qwen2.5 1,5B puis 3B, un processus à la fois. Calibration de 128 tokens sur l’extrait 0, quatre stratégies, 20 480 prédictions. | Vérifier si le résultat se retrouve à plus grande taille. Les essais restent exploratoires. |

La file compte 110 étapes après le profilage. Les étapes de prolongation reprennent le calcul antérieur. Sur SmolLM2, le test contient 304 977 prédictions. Les tokeniseurs diffèrent entre modèles.

## Lecture des mesures

- **Qualité** — Une perplexité plus basse est meilleure. Les fenêtres contiguës de 129 tokens partagent un token et couvrent chaque cible une fois. Le contexte repart de zéro à chaque fenêtre. L’ancien pilote utilisait des extraits espacés. Les scores absolus des deux protocoles ne sont donc pas directement comparables.
- **Budget** — Seules les projections linéaires des MLP sont quantifiées. Un quart, arrondi au nombre inférieur, passe à 8 bits, le reste à 4 bits. Toutes les promotions coûtent autant dans un modèle. Le témoin positionnel partage les promotions entre le début et la fin de la liste des projections. Le FP16 sert de référence hors budget. La qualité est mesurée après décompression en FP16 sur MPS, avec des groupes de 64 poids.
- **Coût** — Un processus CPU par calibration, quatre threads, FP32 sur les petits modèles et FP16 sur les grands. Le chronomètre inclut la passe avant, le calcul éventuel des gradients, la compression et le classement. La MSE évite la tête de sortie. Le pic mémoire RSS inclut le chargement, exclu du chronomètre. Une mesure par configuration, donc prudence sur les petits écarts.
- **Vitesse** — Médiane de neuf séries de 40 appels après chauffe, synchronisation MPS par série. Une ligne correspond par exemple au décodage d’un token pour une requête. Plusieurs lignes peuvent représenter un lot ou le traitement d’un prompt. Ces mesures isolées ne donnent ni la latence complète, ni la bande passante physique. Les formats natifs diffèrent du format utilisé pour la qualité.
- **Après la campagne** — Comparer les pertes par fenêtre appariée, estimer l’incertitude par rééchantillonnage de blocs et vérifier les effets de taille sur le débit de bout en bout avec cache KV. Réserver les comparaisons officielles GPTQ et AWQ et les modèles 7–8B à une campagne séparée.

## Suivi et reprise

Depuis la racine du dépôt avec l’environnement local et les poids en cache, lancer ou reprendre avec `sh benchmarks/mac.sh`. Les téléchargements sont séparés. Pour reprendre celui du 1,5B, utiliser `sh benchmarks/qwen15.sh`. Le 3B provient du cache voisin `../relay-infer/.cache/qwen3b`. Les deux petits modèles et les fichiers Parquet sont décrits dans [le protocole WikiText](wiki.md).

Le tableau `.cache/study/STATUS.md` est actualisé entre les étapes. Pour suivre les sauvegardes intermédiaires, utiliser `tail -f .cache/study/run.log`. Chaque évaluation sauvegarde les pertes toutes les 2 048 prédictions et à chaque palier. Une étape en échec est retentée une fois puis signalée. Conserver les mêmes poids, données et paramètres pour reprendre. Utiliser un nouveau dossier de résultats si le protocole change.

Garder le Mac branché et ouvert. La commande utilise `caffeinate -s` pendant le calcul sur secteur. Aucun réglage permanent ni service cloud.

Les [mesures brutes des projections](../results/mac-kernels/) contiennent les neuf séries pour chaque configuration. Le fichier `model-kernels.json` correspond à SmolLM2 et `qwen-kernels.json` à Qwen2.5 0,5B. Les durées sont en microsecondes par appel.
