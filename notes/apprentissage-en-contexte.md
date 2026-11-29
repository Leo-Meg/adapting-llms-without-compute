# Apprentissage en contexte. N'entraîner rien, et sa fragilité

> Étape 4 sur 5 du dépôt.

> **Où j'en suis.** LoRA (étape 3) entraîne 4 % des paramètres. L'apprentissage en
> contexte n'en entraîne **aucun.** Le modèle est l'invite. C'est le régime que
> nous comparions à LoRA en TP, sur **une seule** configuration d'exemples.
> Cette étape mesure ce que ce choix cachait.

---

## Nouveautés par rapport à l'étape 3

| Fichier | Ce que j'ajoute |
|---|---|
| `src/contexte.py` | Vecteurs TF-IDF, `ClassifieurEnContexte` (k-NN pondéré par similarité), **quatre stratégies de sélection d'exemples**, mesure de la variance selon les exemples tirés, reconstruction du gabarit d'invite du TP. |
| `tests/test_contexte.py` | 23 tests. |

## Origine universitaire, la question que nous n'avons pas posée

TP n°1 de M2 (Marie Candito), fait en binôme. Notre invite 2-shot.

```python
example_1 = {"def": "Synonyme de webcam.",           "label": "inanimate"}
example_2 = {"def": "Habite la commune de Réguiny.", "label": "animate"}
```

**Deux exemples, fixes, choisis à la main.** Jamais remis en question. Nous
avons donc comparé LoRA à *une* configuration d'ICL parmi des milliers, et nous
en avons tiré une conclusion.

## Lancer le code

```bash
python -m src.contexte
```

```bash
python -m tests.test_contexte
```

---

## Comment je simule l'ICL sans LLM, et ce que je ne simule pas

Un LLM en few-shot fait, en gros, deux choses, il **repère les exemples de
l'invite qui ressemblent à la requête**, et il **copie leur étiquette**. C'est le
mécanisme des « têtes d'induction » (Olsson et al., 2022).

Je le simule par un **k-NN pondéré par la similarité**, restreint aux exemples
de l'invite. Cela reproduit fidèlement les deux propriétés qui m'intéressent.
la dépendance au **choix** des exemples et à leur **nombre**, parce que ce sont
des propriétés de la *sélection*, pas du modèle.

**Ce que ça ne reproduit pas**, et que je préfère dire.

- l'effet de l'**ordre** des exemples (Lu et al., 2022), qui vient de leur
  position dans le contexte,
- le **biais de récence**,
- les **connaissances pré-entraînées**, qui permettent le zero-shot,
- la sensibilité au **format** de l'invite.

---

## Résultat n°1, un chiffre unique ne caractérise pas l'ICL

30 tirages d'exemples différents, à taille constante.

| k | moyenne | σ | minimum | maximum | **étendue** |
|---:|---:|---:|---:|---:|---:|
| 2 | 0,098 | 0,028 | 0,071 | 0,179 | **0,107** |
| 4 | 0,105 | 0,034 | 0,071 | 0,214 | 0,143 |
| 8 | 0,133 | 0,049 | 0,036 | 0,286 | **0,250** |
| 12 | 0,156 | 0,052 | 0,036 | 0,250 | 0,214 |
| 24 | 0,229 | 0,074 | 0,107 | 0,429 | **0,321** |

À `k = 2`, l'exactitude va **du simple au double** selon les deux exemples
tirés. À `k = 24`, l'étendue atteint **32 points**.

> Rapporter une valeur unique, comme nous l'avons fait, revient à tirer au sort
> le résultat de sa comparaison.

Et l'étendue **augmente** avec `k`, plus d'exemples ne stabilise pas, cela
donne plus de configurations possibles.

---

## Résultat n°2, les stratégies de sélection

| stratégie | k=4 | k=12 | classes couvertes (k=12) |
|---|---:|---:|---:|
| manuelle (comme en TP) | 0,107 | 0,143 | 7 |
| aléatoire | 0,107 | 0,071 | 9 |
| équilibrée par classe | 0,179 | 0,250 | **12** |
| **par similarité à la requête** | **0,429** | **0,429** | 8 |

Deux enseignements.

**La couverture des classes est décisive.** Avec 12 classes et 4 exemples tirés
au hasard, deux tiers des classes sont absentes de l'invite, et *une classe
absente ne peut pas être prédite*. C'est une contrainte structurale, vérifiée
par `test_une_classe_absente_ne_peut_pas_etre_predite`.

**La sélection par similarité change la nature du système.** L'invite n'est plus
fixe, elle est **construite pour chaque requête**. C'est l'architecture d'un
RAG appliquée au choix des exemples (Liu et al., 2022).

---

## Résultat n°3, le chiffre qui m'a le plus frappé

| k | manuelle | aléatoire | équilibrée | **par similarité** |
|---:|---:|---:|---:|---:|
| **1** | 0,107 | 0,071 | 0,071 | **0,464** |
| 2 | 0,179 | 0,071 | 0,107 | **0,500** |
| 12 | 0,143 | 0,071 | 0,250 | 0,429 |
| 48 | 0,393 | 0,250 | 0,393 | 0,464 |

**Un seul exemple bien choisi (0,464) bat quarante-huit exemples tirés au hasard
(0,250).**

Vérifié par `test_un_seul_exemple_bien_choisi_bat_beaucoup_d_exemples_au_hasard`.

Si la sélection compte à ce point, alors c'est elle qui est le vrai problème, et
non le modèle.

---

## L'arbitrage réel entre ICL et LoRA

Il ne se joue pas sur l'exactitude. Il se joue sur les coûts.

| | LoRA | ICL |
|---|---|---|
| coût **fixe** | un entraînement | zéro |
| coût **marginal** par requête | zéro | l'invite entière, à chaque appel |
| déploiement | un adaptateur de quelques ko | rien à déployer |
| itération | réentraîner | éditer un texte |

Avec 48 exemples dans l'invite, l'ICL coûte plus cher que le fine-tuning au bout
de quelques milliers d'appels. C'est un calcul qu'on peut faire, et que nous
n'avions pas fait.

---

## Ce que je retiens

Notre conclusion de M2 (« LoRA fait mieux que Qwen en ICL ») n'était pas fausse.
Elle était **indéterminée.** Nous avions mesuré un point d'une distribution dont
l'étendue dépasse largement l'écart que nous rapportions.

La bonne façon de comparer aurait été de mesurer la **distribution** des
performances ICL sur plusieurs jeux d'exemples, et de la confronter à LoRA. C'est
ce que fait ce module.

---

## Ce qui reste ouvert

Un seul exemple bien choisi bat quarante-huit exemples tirés au hasard.

Si l'écart tient à ce point au choix des exemples, alors c'est la sélection qui
est le vrai problème. Je ne sais pas encore comment la faire correctement.
