# LoRA. Six lignes de `peft`, expliquées

> Étape 3 sur 5 du dépôt.

> **Où j'en suis.** L'étape 2 a mesuré le compromis, les représentations
> gelées sont économiques mais limitées, le fine-tuning complet est expressif
> mais coûte une copie du modèle par tâche. LoRA prétend obtenir les deux.
> Je le réimplémente pour vérifier.

---

## Nouveautés par rapport à l'étape 2

| Fichier | Ce que j'ajoute |
|---|---|
| `src/lora.py` | `AdaptateurLoRA` (décomposition de rang faible, avant + arrière), `EncodeurLoRA` (modèle gelé + adaptateurs), **fusion** des poids, analyse spectrale des mises à jour, balayage du rang et des cibles. |
| `tests/test_lora.py` | 18 tests, dont la vérification que la fusion est exacte à la précision machine. |

## Origine universitaire, les six lignes que j'écrivais sans les comprendre

TP n°1 de M2 (Marie Candito), fait en binôme.

```python
lora_config = LoraConfig(r=16, lora_alpha=32,
                         target_modules=["q_lin", "k_lin", "v_lin"],
                         lora_dropout=0.1, task_type=TaskType.SEQ_CLS)
lora_model = get_peft_model(base_model, lora_config)
lora_model.print_trainable_parameters()
```

Nous affichions bien le nombre de paramètres entraînables. Mais je n'aurais pas
su expliquer **ce que `r` change**, ni pourquoi `lora_alpha` valait exactement le
double de `r`, ni pourquoi on ciblait `q_lin`, `k_lin`, `v_lin`.

Ces trois décisions sont maintenant chacune mesurées dans ce module.

## Lancer le code

```bash
python -m src.lora
```

```bash
python -m tests.test_lora
```

---

## L'idée

Au lieu d'apprendre une mise à jour `ΔW` de taille `d × k`, on l'écrit comme un
produit de deux matrices fines.

```
ΔW = (α/r) · B A       A : (r, k)     B : (d, r)     r ≪ min(d, k)
```

Le nombre de paramètres passe de `d × k` à `r × (d + k)`.

| dimensions | complet | r=4 | r=8 | r=16 | gain (r=8) |
|---|---:|---:|---:|---:|---:|
| 768 × 768 (BERT) | 589 824 | 6 144 | 12 288 | 24 576 | **48×** |
| 4096 × 4096 | 16 777 216 | 32 768 | 65 536 | 131 072 | **256×** |
| **4096 × 11008** (LLaMA-7B) | **45 088 768** | 60 416 | **120 832** | 241 664 | **373×** |

Adapter une seule matrice de LLaMA-7B coûte **120 000 paramètres au lieu de
45 millions**.

---

## Les trois décisions de conception, et leur raison

### 1. `A` aléatoire, `B` à zéro

Conséquence. `ΔW = BA = 0` à l'initialisation. **Le modèle adapté est
exactement le modèle pré-entraîné tant qu'on n'a rien appris.**

Si les deux étaient aléatoires, on partirait d'un modèle déjà perturbé. Si les
deux étaient nulles, le gradient serait nul et rien ne s'apprendrait jamais.

Vérifié par `test_delta_nul_a_l_initialisation` et
`test_identique_au_modele_de_base_a_l_initialisation`.

### 2. Le facteur `α/r`

Il **découple le taux d'apprentissage du rang**. Sans lui, augmenter `r`
augmente mécaniquement l'amplitude de `ΔW` (plus de termes dans la somme), et il
faudrait réajuster le pas à chaque changement de rang.

C'est exactement pourquoi la convention est `lora_alpha = 2 × r`, celle que
nous utilisions en TP (`r=16, lora_alpha=32`) sans savoir qu'elle maintenait
l'échelle constante à 2,0.

### 3. Le choix des cibles

| cibles | entraînés | test (moy.) |
|---|---:|---:|
| W1 | 1 628 | **0,405** |
| W2 | 384 | 0,357 |
| W1 + W2 | 2 012 | 0,393 |

Ce n'est **pas** un détail, c'est un vrai hyperparamètre. L'article original
cible les projections de l'attention, les travaux ultérieurs montrent
qu'adapter aussi les couches feed-forward aide souvent.

---

## Résultat n°1, ce que le rang change (moyennes sur 3 graines)

| méthode | entraînés | part du modèle | test | σ |
|---|---:|---:|---:|---:|
| tête gelée | 396 | 1,6 % | 0,274 | 0,034 |
| **LoRA r=1** | **899** | **3,7 %** | **0,369** | 0,094 |
| LoRA r=2 | 1 402 | 5,7 % | **0,405** | 0,067 |
| LoRA r=4 | 2 408 | 9,8 % | 0,393 | 0,077 |
| LoRA r=8 | 4 420 | 18,0 % | 0,393 | 0,077 |
| LoRA r=16 | 8 444 | 34,5 % | 0,405 | 0,067 |
| fine-tuning complet | 24 492 | 100 % | 0,429 | 0,051 |

**Le résultat qui m'a le plus surpris. `r=1` suffit déjà.** Avec 503 paramètres
de plus que la tête gelée, soit 2 % du modèle, on gagne près de 10 points, et
on récupère l'essentiel de l'écart avec le fine-tuning complet.

Au-delà de `r=2`, la courbe est plate. Augmenter le rang n'apporte plus rien sur
cette tâche.

*(Les écarts-types restent du même ordre que les différences, comme à la
étape 2, ce tableau montre une tendance, pas un classement.)*

---

## Résultat n°2, la fusion est exacte

```
écart maximal entre modèle adapté et modèle fusionné : 4,44e-16
```

C'est la précision machine. Après `W ← W + ΔW`, l'encodeur est un encodeur
ordinaire et **l'inférence ne coûte rien de plus** que le modèle d'origine.

C'est l'avantage décisif de LoRA sur les **adaptateurs à goulot** (Houlsby et
al., 2019), qui insèrent des couches supplémentaires et ajoutent donc de la
latence à chaque appel, pour toujours.

Vérifié par `test_la_fusion_est_exacte`.

---

## Résultat n°3, l'hypothèse de LoRA, mesurée

L'hypothèse d'Hu et al. (2021), la mise à jour nécessaire pour adapter un
modèle pré-entraîné a un **rang intrinsèque faible**.

Je la teste directement, en décomposant en valeurs singulières le `ΔW` produit
par un fine-tuning **complet**.

| `ΔW` de W1 (343×64, rang max 64) | énergie capturée |
|---|---:|
| 1 direction | 23,0 % |
| 2 directions | 44,4 % |
| 4 directions | 71,1 % |
| **8 directions** | **88,7 %** |

Huit directions sur soixante-quatre capturent 89 % de la mise à jour. Le rang
numérique est plein (64), mais l'énergie est **très concentrée**.

> Le pré-entraînement a fait l'essentiel du travail. L'adaptation ne fait que
> corriger dans quelques directions.

C'est ça, l'hypothèse de LoRA, et elle se mesure.

---

## Ce que je retiens

**LoRA n'est pas une astuce d'implémentation, c'est une hypothèse sur la nature
de l'adaptation.** Et cette hypothèse est vérifiable, je la vérifie en trois
lignes de `np.linalg.svd`.

Les six lignes de `peft` que j'écrivais en TP encodent trois décisions, le
rang, l'échelle `α/r`, les cibles, et chacune a une raison que je peux
maintenant expliquer et mesurer.

Un dernier chiffre pour la route, avec LoRA, on garde **un seul** modèle de base
en mémoire et autant d'adaptateurs qu'on a de tâches. Chacun pèse quelques
dizaines de kilo-octets au lieu de plusieurs gigaoctets. C'est ce qui rend
possible de servir des centaines de modèles spécialisés depuis une seule machine.

---

## Ce qui reste ouvert

LoRA demande encore des données étiquetées et une boucle d'entraînement.

Je ne sais pas ce que donnerait une méthode qui n'entraîne rien du tout, et je
n'ai aucun chiffre pour en juger.
