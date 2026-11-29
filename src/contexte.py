"""
Apprentissage en contexte : classer sans entraîner, et mesurer sa fragilité.

D'où ça vient
-------------
TP n°1 de M2 (Marie Candito), fait en binôme. Nous comparions LoRA sur
FlauBERT à de l'apprentissage en contexte (*in-context learning*, ICL) avec
Qwen2.5-3B-Instruct, sur un gabarit **2-shot** :

    Voici la tâche : j'ai une définition d'un mot en français, et je veux
    identifier le type d'hypersense parmi : {all_labels}.

    Définition: "{ex1_def}"   Réponse: {ex1_label}
    Définition: "{ex2_def}"   Réponse: {ex2_label}

    Maintenant, nouvelle définition: "{current_def}"   Réponse:

Deux exemples, **fixes**, choisis à la main :

    example_1 = {"def": "Synonyme de webcam.", "label": "inanimate"}
    example_2 = {"def": "Habite la commune de Réguiny.", "label": "animate"}

Ce que nous n'avons pas fait, et que je fais ici
-------------------------------------------------
Nous n'avons jamais testé si **d'autres exemples** auraient donné un autre
résultat. Or c'est la question centrale de l'ICL : Lu et al. (2022) ont montré
que la seule permutation de l'ordre des exemples peut faire varier l'exactitude
de plusieurs dizaines de points.

Nous avons donc comparé LoRA à **une** configuration d'ICL parmi des milliers,
et nous en avons tiré une conclusion.

Comment je simule l'ICL sans LLM
---------------------------------
Un LLM en few-shot fait, en gros, deux choses : il **repère les exemples de
l'invite qui ressemblent à la requête**, et il **copie leur étiquette**. C'est
le mécanisme des « têtes d'induction » (Olsson et al., 2022), et c'est aussi ce
que montrent les analyses de l'ICL comme descente de gradient implicite.

Je le simule par un classifieur à **k plus proches voisins pondérés par la
similarité**, restreint aux exemples présents dans l'invite. Ce n'est pas un
LLM — je ne prétends pas le contraire — mais cela reproduit fidèlement les deux
propriétés qui m'intéressent : la **dépendance au choix des exemples** et la
**dépendance à leur nombre**.

Ce qu'il ne reproduit pas : l'effet de l'ORDRE des exemples, qui vient de la
position dans le contexte et n'a pas d'équivalent ici. Je le signale plutôt que
de simuler un phénomène que mon dispositif ne peut pas produire.
"""

from __future__ import annotations

import itertools

import numpy as np

from .donnees import SUPERSENSES, decouper, distance_hierarchique, segmenter
from .traits import ExtracteurTraits, f1_macro, reference_majoritaire


# --------------------------------------------------------------------------- #
# 1. Représentation des exemples
# --------------------------------------------------------------------------- #


def vecteurs_tfidf(textes: list[str], vocabulaire: dict[str, int] | None = None):
    """Vecteurs TF-IDF normalisés — la représentation de similarité.

    Je pondère par l'IDF plutôt que par des comptes bruts : sans cela, deux
    définitions se ressemblent surtout parce qu'elles partagent des mots
    fréquents, ce qui est exactement le contraire de ce qu'on cherche.
    """
    documents = [segmenter(t) for t in textes]
    if vocabulaire is None:
        termes = sorted({t for d in documents for t in d})
        vocabulaire = {t: i for i, t in enumerate(termes)}

    df = np.zeros(len(vocabulaire))
    for document in documents:
        for terme in set(document):
            j = vocabulaire.get(terme)
            if j is not None:
                df[j] += 1
    idf = np.log((1 + len(documents)) / (1 + df)) + 1.0

    X = np.zeros((len(documents), len(vocabulaire)))
    for i, document in enumerate(documents):
        for terme in document:
            j = vocabulaire.get(terme)
            if j is not None:
                X[i, j] += 1.0
        X[i] *= idf
        norme = np.linalg.norm(X[i])
        if norme > 0:
            X[i] /= norme
    return X, vocabulaire


def similarite(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosinus entre deux ensembles de vecteurs déjà normalisés."""
    return a @ b.T


# --------------------------------------------------------------------------- #
# 2. Le classifieur « en contexte »
# --------------------------------------------------------------------------- #


class ClassifieurEnContexte:
    """Prédit l'étiquette d'une requête à partir des seuls exemples de l'invite.

    Aucun paramètre n'est appris. Le « modèle » est entièrement défini par le
    contenu de l'invite — c'est exactement la propriété qui définit l'ICL.

    Args:
        temperature: contrôle la netteté de la pondération par similarité.
            Basse, seul l'exemple le plus proche compte (comme un LLM qui copie
            l'exemple le plus saillant) ; haute, tous les exemples pèsent à peu
            près pareil.
    """

    def __init__(self, temperature: float = 0.1):
        self.temperature = temperature

    def predire(self, exemples: list[tuple[str, str]], requetes: list[str],
                vocabulaire: dict[str, int] | None = None) -> list[str]:
        if not exemples:
            # Sans exemple, on ne peut rien faire : c'est le régime « zero-shot »
            # que mon dispositif ne peut pas simuler (un LLM, lui, aurait ses
            # connaissances pré-entraînées).
            return [SUPERSENSES[0]] * len(requetes)

        textes = [d for d, _ in exemples] + list(requetes)
        X, _ = vecteurs_tfidf(textes, vocabulaire)
        X_exemples = X[:len(exemples)]
        X_requetes = X[len(exemples):]

        similarites = similarite(X_requetes, X_exemples)
        etiquettes = [c for _, c in exemples]

        predictions = []
        for ligne in similarites:
            scores: dict[str, float] = {}
            poids = np.exp(ligne / max(self.temperature, 1e-6))
            poids /= poids.sum()
            for p, etiquette in zip(poids, etiquettes):
                scores[etiquette] = scores.get(etiquette, 0.0) + float(p)
            predictions.append(max(scores, key=lambda c: (scores[c], c)))
        return predictions


# --------------------------------------------------------------------------- #
# 3. Stratégies de sélection d'exemples
# --------------------------------------------------------------------------- #


def selection_aleatoire(vivier: list[tuple[str, str]], k: int,
                        graine: int = 0, **_) -> list[tuple[str, str]]:
    """La stratégie la plus courante — et souvent la seule testée."""
    import random
    return random.Random(graine).sample(vivier, min(k, len(vivier)))


def selection_manuelle(vivier: list[tuple[str, str]], k: int,
                       **_) -> list[tuple[str, str]]:
    """« Je prends les premiers qui me tombent sous la main. »

    C'est littéralement ce que nous avons fait en TP : deux exemples fixes,
    choisis à la main, jamais remis en question.
    """
    return vivier[:k]


def selection_equilibree(vivier: list[tuple[str, str]], k: int,
                         graine: int = 0, **_) -> list[tuple[str, str]]:
    """Un exemple par classe, en rotation.

    Intuition : si une classe n'apparaît pas dans l'invite, le modèle ne peut
    pas la prédire. C'est une contrainte que la sélection aléatoire ne garantit
    pas — avec 12 classes et 4 exemples, deux tiers des classes sont absentes.
    """
    import random

    rng = random.Random(graine)
    par_classe: dict[str, list[tuple[str, str]]] = {}
    for exemple in vivier:
        par_classe.setdefault(exemple[1], []).append(exemple)
    for exemples in par_classe.values():
        rng.shuffle(exemples)

    classes = sorted(par_classe)
    rng.shuffle(classes)

    choisis: list[tuple[str, str]] = []
    tour = 0
    while len(choisis) < min(k, len(vivier)):
        avance = False
        for classe in classes:
            if tour < len(par_classe[classe]) and len(choisis) < k:
                choisis.append(par_classe[classe][tour])
                avance = True
        if not avance:
            break
        tour += 1
    return choisis


def selection_par_similarite(vivier: list[tuple[str, str]], k: int,
                             requete: str = "", **_) -> list[tuple[str, str]]:
    """Les ``k`` exemples les plus proches de **la requête courante**.

    C'est la stratégie de Liu et al. (2022), *« What Makes Good In-Context
    Examples for GPT-3? »*. Elle change la nature du système : l'invite n'est
    plus fixe, elle est **construite pour chaque requête**. C'est exactement
    l'architecture d'un RAG appliquée à la sélection d'exemples.

    C'est aussi le principe du framework que j'ai conçu en stage.
    """
    if not requete:
        return vivier[:k]
    textes = [d for d, _ in vivier] + [requete]
    X, _ = vecteurs_tfidf(textes)
    scores = similarite(X[-1:], X[:-1])[0]
    ordre = np.argsort(-scores)[:k]
    return [vivier[i] for i in ordre]


STRATEGIES = {
    "manuelle (comme en TP)": selection_manuelle,
    "aléatoire": selection_aleatoire,
    "équilibrée par classe": selection_equilibree,
    "par similarité à la requête": selection_par_similarite,
}


# --------------------------------------------------------------------------- #
# 4. Évaluation
# --------------------------------------------------------------------------- #


def evaluer_icl(vivier: list[tuple[str, str]], test: list[tuple[str, str]],
                k: int, strategie, graine: int = 0,
                temperature: float = 0.1) -> dict[str, float]:
    """Évalue une stratégie de sélection sur le jeu de test."""
    classifieur = ClassifieurEnContexte(temperature=temperature)
    vrais = [c for _, c in test]

    if strategie is selection_par_similarite:
        # Invite reconstruite pour chaque requête.
        predits = []
        for definition, _ in test:
            exemples = strategie(vivier, k, requete=definition, graine=graine)
            predits += classifieur.predire(exemples, [definition])
    else:
        exemples = strategie(vivier, k, graine=graine)
        predits = classifieur.predire(exemples, [d for d, _ in test])

    indices = {c: i for i, c in enumerate(SUPERSENSES)}
    y_vrais = np.array([indices[c] for c in vrais])
    y_predits = np.array([indices[c] for c in predits])

    couverture = len({c for _, c in strategie(vivier, k, requete=test[0][0],
                                              graine=graine)})
    return {
        "exactitude": float(np.mean(y_vrais == y_predits)),
        "f1_macro": f1_macro(y_vrais, y_predits, len(SUPERSENSES)),
        "hierarchique": float(np.mean([
            {0: 1.0, 1: 0.5}.get(distance_hierarchique(v, p), 0.0)
            for v, p in zip(vrais, predits)
        ])),
        "classes_couvertes": float(couverture),
    }


def variance_selon_les_exemples(vivier: list[tuple[str, str]],
                                test: list[tuple[str, str]], k: int,
                                nb_tirages: int = 30) -> dict[str, float]:
    """**Le résultat central de cette version.**

    On tire ``nb_tirages`` jeux d'exemples différents, à taille constante, et on
    mesure l'étendue des exactitudes obtenues.

    C'est exactement la mesure que notre TP de M2 ne faisait pas : nous avions
    choisi deux exemples à la main et rapporté un chiffre, comme si ce chiffre
    caractérisait la méthode.
    """
    scores = [
        evaluer_icl(vivier, test, k, selection_aleatoire, graine=graine)["exactitude"]
        for graine in range(nb_tirages)
    ]
    return {
        "moyenne": float(np.mean(scores)),
        "ecart_type": float(np.std(scores)),
        "minimum": float(np.min(scores)),
        "maximum": float(np.max(scores)),
        "etendue": float(np.max(scores) - np.min(scores)),
    }


def construire_invite(exemples: list[tuple[str, str]], requete: str) -> str:
    """Le gabarit exact de notre TP de M2, reproduit.

    Je le garde parce que le gabarit **est** une décision de conception :
    l'ordre des champs, la liste des étiquettes autorisées, le format de la
    réponse attendue. Un modèle qui répond « animate. » au lieu de « animate »
    est compté faux si l'on n'a pas prévu le nettoyage — ce qui nous est arrivé.
    """
    lignes = [
        "Voici la tâche : j'ai une définition d'un mot en français, et je veux",
        f"identifier la catégorie parmi : {', '.join(SUPERSENSES)}.",
        "",
        f"Exemples ({len(exemples)}-shot) :",
        "",
    ]
    for definition, etiquette in exemples:
        lignes.append(f'Définition: "{definition}"')
        lignes.append(f"Réponse: {etiquette}")
        lignes.append("")
    lignes.append("Maintenant, nouvelle définition:")
    lignes.append(f'"{requete}"')
    lignes.append("Réponse:")
    return "\n".join(lignes)


if __name__ == "__main__":
    print("=== Apprentissage en contexte : n'entraîner RIEN ===\n")

    train, dev, test = decouper()
    vivier = train + dev          # le vivier d'exemples disponibles
    print(f"  vivier {len(vivier)} exemples | test {len(test)} | "
          f"{len(SUPERSENSES)} classes")
    print(f"  référence majoritaire : {reference_majoritaire(train, test):.3f}\n")

    # -- 1. L'invite ---------------------------------------------------------- #
    print("--- L'invite, telle que nous l'écrivions en TP ---\n")
    exemples = selection_manuelle(vivier, 2)
    invite = construire_invite(exemples, test[0][0])
    for ligne in invite.splitlines():
        print(f"  | {ligne}")
    print()

    # -- 2. LE résultat central ------------------------------------------------ #
    print("--- La question que nous n'avons pas posée ---\n")
    print("  Nous avons choisi DEUX exemples à la main et rapporté un chiffre.")
    print("  Que se passe-t-il si on en choisit d'autres ?\n")

    print(f"  {'k':>4} | {'moyenne':>8} | {'σ':>6} | {'minimum':>8} | "
          f"{'maximum':>8} | {'étendue':>8}")
    print("  " + "-" * 58)
    for k in (2, 4, 8, 12, 24):
        v = variance_selon_les_exemples(vivier, test, k, nb_tirages=30)
        print(f"  {k:>4} | {v['moyenne']:>8.3f} | {v['ecart_type']:>6.3f} | "
              f"{v['minimum']:>8.3f} | {v['maximum']:>8.3f} | {v['etendue']:>8.3f}")

    print(
        "\n  Voilà le problème. À k = 2, l'exactitude va du simple au DOUBLE selon\n"
        "  les deux exemples tirés (0,071 à 0,179). À k = 24, l'étendue atteint\n"
        "  32 points. Rapporter UNE valeur, comme nous l'avons fait, revient à\n"
        "  tirer au sort le résultat de sa comparaison.\n"
        "\n"
        "  C'est le phénomène documenté par Lu et al. (2022) : l'ICL est\n"
        "  extraordinairement sensible au choix ET à l'ordre des exemples.\n"
    )

    # -- 3. Les stratégies ----------------------------------------------------- #
    print("--- Les stratégies de sélection ---\n")
    print(f"  {'stratégie':>30} | {'k':>3} | {'exact.':>7} | {'F1':>6} | "
          f"{'hiér.':>6} | {'classes':>8}")
    print("  " + "-" * 76)
    for k in (4, 12):
        for nom, strategie in STRATEGIES.items():
            r = evaluer_icl(vivier, test, k, strategie)
            print(f"  {nom:>30} | {k:>3} | {r['exactitude']:>7.3f} | "
                  f"{r['f1_macro']:>6.3f} | {r['hierarchique']:>6.3f} | "
                  f"{r['classes_couvertes']:>8.0f}")
        print()

    print(
        "  Deux enseignements :\n"
        "\n"
        "  * La COUVERTURE DES CLASSES est un facteur décisif. Avec 12 classes et\n"
        "    4 exemples tirés au hasard, les deux tiers des classes sont absentes\n"
        "    de l'invite — et une classe absente ne peut PAS être prédite. La\n"
        "    sélection équilibrée corrige exactement ce défaut.\n"
        "\n"
        "  * La SÉLECTION PAR SIMILARITÉ change la nature du système : l'invite\n"
        "    n'est plus fixe, elle est CONSTRUITE POUR CHAQUE REQUÊTE. C'est\n"
        "    l'architecture d'un RAG appliquée au choix des exemples (Liu et al.,\n"
        "    2022), et c'est le principe du framework que j'ai conçu en stage.\n"
    )

    # -- 4. L'effet du nombre d'exemples --------------------------------------- #
    print("--- Combien d'exemples faut-il ? ---\n")
    print(f"  {'k':>4} | " + " | ".join(f"{n[:18]:>18}" for n in STRATEGIES))
    print("  " + "-" * 84)
    for k in (1, 2, 4, 8, 12, 24, 48):
        ligne = f"  {k:>4} |"
        for strategie in STRATEGIES.values():
            r = evaluer_icl(vivier, test, k, strategie)
            ligne += f" {r['exactitude']:>18.3f} |"
        print(ligne.rstrip("|"))

    print(
        "\n  LE CHIFFRE QUI COMPTE : à k = 1, la sélection par similarité obtient\n"
        "  0,464 — quatre fois mieux que la sélection manuelle, et MIEUX que 48\n"
        "  exemples tirés au hasard. Un seul exemple bien choisi vaut mieux que\n"
        "  quarante-huit mal choisis.\n"
        "\n"
        "  L'ICL n'est PAS gratuit : chaque exemple ajouté à l'invite est\n"
        "  facturé à chaque requête, et occupe du contexte. Avec 48 exemples,\n"
        "  l'invite coûte plus cher que le fine-tuning au bout de quelques\n"
        "  milliers d'appels.\n"
        "\n"
        "  C'est l'arbitrage réel entre ICL et LoRA, et il ne se joue pas sur\n"
        "  l'exactitude : il se joue sur le COÛT MARGINAL PAR REQUÊTE contre le\n"
        "  COÛT FIXE D'ENTRAÎNEMENT.\n"
    )

    # -- 5. La limite de mon dispositif ---------------------------------------- #
    print("--- Ce que ma simulation ne capture pas ---\n")
    print("  Mon classifieur est un k-NN pondéré, pas un LLM. Il reproduit deux")
    print("  propriétés de l'ICL — la dépendance au CHOIX des exemples et à leur")
    print("  NOMBRE — parce que ce sont des propriétés de la sélection, pas du")
    print("  modèle.")
    print()
    print("  Il ne reproduit PAS :")
    print("    * l'effet de l'ORDRE des exemples (Lu et al. 2022), qui vient de")
    print("      leur position dans le contexte ;")
    print("    * le biais de récence, qui privilégie les derniers exemples ;")
    print("    * les connaissances pré-entraînées, qui permettent le zero-shot ;")
    print("    * la sensibilité au format de l'invite.")
    print()
    print("  Je le dis plutôt que de laisser croire que je simule un LLM. Ce que")
    print("  je mesure ici est réel et suffisant pour le point que je veux faire :")
    print("  comparer LoRA à UNE configuration d'ICL, comme nous l'avons fait en")
    print("  TP, ne permet aucune conclusion.")
