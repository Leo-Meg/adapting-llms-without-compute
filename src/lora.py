"""
LoRA : adapter un modèle en n'entraînant que des matrices de rang faible.

D'où ça vient
-------------
TP n°1 de *Machine Learning for NLP 3* (Marie Candito, M2), fait en binôme.
Nous appliquions LoRA à FlauBERT avec la bibliothèque `peft` :

    lora_config = LoraConfig(r=16, lora_alpha=32,
                             target_modules=["q_lin", "k_lin", "v_lin"],
                             lora_dropout=0.1, task_type=TaskType.SEQ_CLS)
    lora_model = get_peft_model(base_model, lora_config)
    lora_model.print_trainable_parameters()

Six lignes, et le modèle était adapté. Nous avions bien affiché le nombre de
paramètres entraînables, mais je n'aurais pas su expliquer **ce que `r` change**,
ni pourquoi `lora_alpha` valait le double de `r`, ni pourquoi on ciblait
précisément `q_lin`, `k_lin` et `v_lin`.

Je réimplémente donc LoRA de zéro, et je mesure chacune de ces trois décisions.

L'idée, en une phrase
----------------------
Au lieu d'apprendre une mise à jour ``ΔW`` de taille ``d × k``, on l'écrit comme
un produit de deux matrices fines :

    ΔW = B A        avec  A de taille (r, k)  et  B de taille (d, r),  r ≪ min(d, k)

Le nombre de paramètres passe de ``d × k`` à ``r × (d + k)``. Pour ``d = k = 768``
et ``r = 8`` : de 590 000 à 12 288, soit **48 fois moins**.

Pourquoi ça marche
------------------
L'hypothèse d'Hu et al. (2021) est que la mise à jour nécessaire pour adapter un
modèle pré-entraîné à une tâche a un **rang intrinsèque faible** : le
pré-entraînement a déjà fait l'essentiel, l'adaptation n'a qu'à corriger dans
quelques directions. C'est une hypothèse empirique, et elle se vérifie
remarquablement bien — je la teste ici en faisant varier ``r``.
"""

from __future__ import annotations

import numpy as np

from .donnees import SUPERSENSES
from .transfert import (
    Encodeur,
    TeteClassification,
    entrainer_complet,
    entrainer_tete_gelee,
    evaluer,
    perte_et_gradient_scores,
    pre_entrainer,
    preparer_transfert,
)


# --------------------------------------------------------------------------- #
# 1. L'adaptateur
# --------------------------------------------------------------------------- #


class AdaptateurLoRA:
    """Une paire ``(A, B)`` qui produit une mise à jour ``ΔW = (α/r) · B A``.

    Les trois décisions de conception, et leur raison :

    **1. ``A`` est initialisée aléatoirement, ``B`` à zéro.**
    Conséquence : ``ΔW = B A = 0`` au départ, donc le modèle adapté est
    **exactement** le modèle pré-entraîné à l'initialisation. On ne dégrade rien
    avant d'avoir appris quoi que ce soit. Si les deux étaient aléatoires, on
    partirait d'un modèle déjà perturbé ; si les deux étaient nulles, le
    gradient serait nul et rien ne s'apprendrait jamais.

    **2. Le facteur d'échelle ``α/r``.**
    Il découple le taux d'apprentissage du rang. Sans lui, augmenter ``r``
    augmente mécaniquement l'amplitude de ``ΔW`` (plus de termes dans la somme),
    et il faudrait réajuster le pas à chaque changement de rang. C'est pour ça
    que la convention est ``lora_alpha = 2 × r`` — celle que nous utilisions en
    TP sans le savoir (`r=16, lora_alpha=32`).

    **3. La mise à jour est fusionnable.**
    ``W_final = W + ΔW`` : après entraînement, on peut absorber l'adaptateur dans
    les poids et l'inférence ne coûte **rien de plus** que le modèle d'origine.
    C'est l'avantage décisif de LoRA sur les adaptateurs à goulot (Houlsby et
    al., 2019), qui ajoutent des couches et donc de la latence.
    """

    def __init__(self, dimension_entree: int, dimension_sortie: int,
                 rang: int = 4, alpha: float | None = None,
                 graine: int = 0):
        assert rang >= 1
        rng = np.random.default_rng(graine)
        self.rang = rang
        self.alpha = alpha if alpha is not None else 2.0 * rang
        self.echelle = self.alpha / rang

        # A : initialisation gaussienne. B : zéros -> ΔW = 0 au départ.
        self.A = rng.normal(0, 1.0 / np.sqrt(dimension_entree),
                            size=(rang, dimension_sortie))
        self.B = np.zeros((dimension_entree, rang))

        self.grad_A = np.zeros_like(self.A)
        self.grad_B = np.zeros_like(self.B)

    def delta(self) -> np.ndarray:
        """La mise à jour ``(α/r) · B A``, de la même forme que ``W``."""
        return self.echelle * (self.B @ self.A)

    def avant(self, X: np.ndarray) -> np.ndarray:
        """Contribution de l'adaptateur : ``(α/r) · (X B) A``.

        L'ordre des produits compte pour l'efficacité : ``(X B) A`` coûte
        ``n·d·r + n·r·k`` opérations, alors que ``X (B A)`` en coûte
        ``d·r·k + n·d·k``. Avec ``r ≪ d``, le premier est bien plus rapide — et
        c'est ainsi que LoRA est implémenté en pratique.
        """
        self._cache_X = X
        self._cache_XB = X @ self.B
        return self.echelle * (self._cache_XB @ self.A)

    def arriere(self, grad_sortie: np.ndarray) -> np.ndarray:
        """Gradients de ``A`` et ``B``, et gradient renvoyé vers l'entrée."""
        grad = self.echelle * grad_sortie
        self.grad_A += self._cache_XB.T @ grad
        self.grad_B += self._cache_X.T @ (grad @ self.A.T)
        return grad @ self.A.T @ self.B.T

    def zero_grad(self) -> None:
        self.grad_A.fill(0.0)
        self.grad_B.fill(0.0)

    @property
    def nb_parametres(self) -> int:
        return self.A.size + self.B.size

    @staticmethod
    def nb_parametres_theorique(d: int, k: int, rang: int) -> int:
        return rang * (d + k)


# --------------------------------------------------------------------------- #
# 2. Un encodeur équipé d'adaptateurs
# --------------------------------------------------------------------------- #


class EncodeurLoRA:
    """Encodeur **gelé** auquel on ajoute des adaptateurs LoRA.

    Le modèle de base ne bouge jamais : seuls ``A`` et ``B`` sont entraînés.
    C'est ce qui permet de garder **un seul** modèle de base en mémoire et
    autant d'adaptateurs qu'on a de tâches — chacun pesant quelques dizaines de
    kilo-octets au lieu de plusieurs gigaoctets.

    Args:
        cibles: quelles matrices équiper. En TP nous ciblions ``q_lin``,
            ``k_lin`` et ``v_lin`` — les projections de l'attention. Ici je peux
            cibler ``W1`` (la première couche), ``W2`` (la seconde), ou les deux,
            et **mesurer ce que ça change**.
    """

    def __init__(self, encodeur: Encodeur, rang: int = 4,
                 alpha: float | None = None, cibles: tuple[str, ...] = ("W1", "W2"),
                 graine: int = 0):
        self.base = encodeur           # gelé, jamais modifié
        self.cibles = cibles
        self.adaptateurs: dict[str, AdaptateurLoRA] = {}
        for i, nom in enumerate(cibles):
            d, k = encodeur.params[nom].shape
            self.adaptateurs[nom] = AdaptateurLoRA(d, k, rang=rang, alpha=alpha,
                                                   graine=graine + i)
        self.dimension_sortie = encodeur.dimension_sortie

    def encoder_avec_cache(self, X: np.ndarray):
        p = self.base.params

        pre1 = X @ p["W1"] + p["b1"]
        if "W1" in self.adaptateurs:
            pre1 = pre1 + self.adaptateurs["W1"].avant(X)
        cachee = np.tanh(pre1)

        pre2 = cachee @ p["W2"] + p["b2"]
        if "W2" in self.adaptateurs:
            pre2 = pre2 + self.adaptateurs["W2"].avant(cachee)
        sortie = np.tanh(pre2)

        return sortie, (X, cachee, sortie)

    def encoder(self, X: np.ndarray) -> np.ndarray:
        return self.encoder_avec_cache(X)[0]

    def arriere(self, cache, grad_sortie: np.ndarray) -> None:
        """Rétropropagation **vers les adaptateurs uniquement**.

        On traverse le modèle de base pour propager le gradient, mais on ne
        calcule aucun gradient pour ses paramètres. C'est là que se trouve
        l'économie de mémoire : pas d'états d'optimiseur pour des millions de
        poids gelés.
        """
        X, cachee, sortie = cache
        grad_pre2 = grad_sortie * (1 - sortie ** 2)
        if "W2" in self.adaptateurs:
            self.adaptateurs["W2"].arriere(grad_pre2)

        grad_cachee = grad_pre2 @ self.base.params["W2"].T
        grad_pre1 = grad_cachee * (1 - cachee ** 2)
        if "W1" in self.adaptateurs:
            self.adaptateurs["W1"].arriere(grad_pre1)

    def zero_grad(self) -> None:
        for adaptateur in self.adaptateurs.values():
            adaptateur.zero_grad()

    def pas(self, lr: float, regularisation: float = 0.0) -> None:
        for adaptateur in self.adaptateurs.values():
            adaptateur.A -= lr * (adaptateur.grad_A + regularisation * adaptateur.A)
            adaptateur.B -= lr * (adaptateur.grad_B + regularisation * adaptateur.B)

    def fusionner(self) -> Encodeur:
        """Absorbe les adaptateurs dans les poids : ``W ← W + ΔW``.

        Après fusion, l'encodeur est un encodeur ordinaire et l'inférence ne
        coûte **rien de plus** que le modèle d'origine. C'est l'avantage décisif
        de LoRA sur les adaptateurs à goulot, qui ajoutent des couches et donc
        de la latence à chaque appel.

        Je le vérifie numériquement dans les tests : le modèle fusionné doit
        produire exactement les mêmes sorties que le modèle avec adaptateurs.
        """
        fusionne = self.base.copie()
        for nom, adaptateur in self.adaptateurs.items():
            fusionne.params[nom] = fusionne.params[nom] + adaptateur.delta()
        return fusionne

    @property
    def nb_parametres_entraines(self) -> int:
        return sum(a.nb_parametres for a in self.adaptateurs.values())

    @property
    def nb_parametres_geles(self) -> int:
        return self.base.nb_parametres


# --------------------------------------------------------------------------- #
# 3. Entraînement
# --------------------------------------------------------------------------- #


def entrainer_lora(encodeur: Encodeur, X_tr: np.ndarray, y_tr: np.ndarray,
                   nb_classes: int, rang: int = 4, alpha: float | None = None,
                   cibles: tuple[str, ...] = ("W1", "W2"),
                   nb_epoques: int = 400, lr: float = 0.5,
                   regularisation: float = 1e-3, graine: int = 0):
    """Entraîne les adaptateurs LoRA **et** la tête de classification.

    La tête est toujours entraînée entièrement : elle est neuve (la tâche est
    nouvelle) et minuscule. C'est ce que fait `peft` avec `modules_to_save`.
    """
    modele = EncodeurLoRA(encodeur, rang=rang, alpha=alpha, cibles=cibles,
                          graine=graine)
    tete = TeteClassification(encodeur.dimension_sortie, nb_classes, graine=graine)

    for _ in range(nb_epoques):
        modele.zero_grad()
        H, cache = modele.encoder_avec_cache(X_tr)
        scores = tete.scores(H)
        _, grad_scores = perte_et_gradient_scores(scores, y_tr)

        grad_H = grad_scores @ tete.params["W"].T
        modele.arriere(cache, grad_H)

        tete.params["W"] -= lr * (H.T @ grad_scores
                                  + regularisation * tete.params["W"])
        tete.params["b"] -= lr * grad_scores.sum(axis=0)
        modele.pas(lr, regularisation)

    return modele, tete


def rang_effectif(matrice: np.ndarray, seuil: float = 1e-8) -> int:
    """Rang numérique d'une matrice, par sa décomposition en valeurs singulières."""
    valeurs = np.linalg.svd(matrice, compute_uv=False)
    return int(np.sum(valeurs > seuil * valeurs[0])) if valeurs.size else 0


def energie_par_rang(matrice: np.ndarray, rang: int) -> float:
    """Part de l'« énergie » d'une matrice capturée par ses ``r`` premières
    directions singulières.

    C'est la mesure directe de l'hypothèse de LoRA : si une mise à jour ``ΔW``
    est vraiment de rang faible, quelques directions suffisent à la reconstituer.
    """
    valeurs = np.linalg.svd(matrice, compute_uv=False)
    total = float(np.sum(valeurs ** 2))
    if total == 0:
        return 0.0
    return float(np.sum(valeurs[:rang] ** 2) / total)


if __name__ == "__main__":
    print("=== LoRA : adapter en rang faible ===\n")

    GRAINES = [0, 1, 2]

    (X_tr, y_tr, y_gros), _, (X_te, y_te, _), _, _ = preparer_transfert()
    encodeur = pre_entrainer(X_tr, y_gros, X_tr.shape[1])
    nb_classes = len(SUPERSENSES)
    tete_reference = TeteClassification(encodeur.dimension_sortie, nb_classes)

    print(f"  encodeur gelé : {encodeur.nb_parametres:,} paramètres")
    print(f"  train {len(y_tr)} | test {len(y_te)}\n")

    # -- 1. L'économie de paramètres ------------------------------------------ #
    print("--- Ce que LoRA économise, en théorie ---\n")
    print(f"  {'d × k':>14} | {'complet':>12} | {'r=4':>10} | {'r=8':>10} | "
          f"{'r=16':>10} | {'gain (r=8)':>11}")
    print("  " + "-" * 78)
    for d, k in [(64, 32), (768, 768), (4096, 4096), (4096, 11008)]:
        complet = d * k
        ligne = f"  {d:>6} × {k:<5} | {complet:>12,} |"
        for rang in (4, 8, 16):
            ligne += f" {AdaptateurLoRA.nb_parametres_theorique(d, k, rang):>10,} |"
        gain = complet / AdaptateurLoRA.nb_parametres_theorique(d, k, 8)
        print(ligne + f" {gain:>10.0f}×")

    print("\n  La dernière ligne correspond aux dimensions d'une couche de LLaMA-7B.")
    print("  Adapter une seule de ses matrices coûte 120 000 paramètres au lieu")
    print("  de 45 millions.\n")

    # -- 2. L'effet du rang ---------------------------------------------------- #
    print("--- Ce que le rang change réellement ---\n")

    def moyenne(fonction) -> tuple[float, float]:
        valeurs = []
        for graine in GRAINES:
            (X_a, y_a, y_g), _, (X_b, y_b, _), _, _ = preparer_transfert(graine)
            enc = pre_entrainer(X_a, y_g, X_a.shape[1], graine=graine)
            valeurs.append(fonction(enc, X_a, y_a, X_b, y_b, graine))
        return float(np.mean(valeurs)), float(np.std(valeurs))

    entete = (f"  {'méthode':>22} | {'entraînés':>10} | {'part':>7} | "
              f"{'test (moy.)':>12} | {'σ':>6}")
    print(entete)
    print("  " + "-" * (len(entete) - 2))

    total_modele = encodeur.nb_parametres + tete_reference.nb_parametres

    def evaluer_gele(enc, X_a, y_a, X_b, y_b, graine):
        e, t = entrainer_tete_gelee(enc, X_a, y_a, nb_classes, graine=graine)
        return evaluer(e, t, X_b, y_b)["exactitude"]

    m, s = moyenne(evaluer_gele)
    print(f"  {'tête gelée':>22} | {tete_reference.nb_parametres:>10,} | "
          f"{100 * tete_reference.nb_parametres / total_modele:>6.1f}% | "
          f"{m:>12.3f} | {s:>6.3f}")

    for rang in (1, 2, 4, 8, 16):
        def evaluer_lora(enc, X_a, y_a, X_b, y_b, graine, rang=rang):
            modele, tete = entrainer_lora(enc, X_a, y_a, nb_classes, rang=rang,
                                          graine=graine)
            return evaluer(modele, tete, X_b, y_b)["exactitude"]

        m, s = moyenne(evaluer_lora)
        exemple = EncodeurLoRA(encodeur, rang=rang)
        entraines = exemple.nb_parametres_entraines + tete_reference.nb_parametres
        print(f"  {f'LoRA r={rang}':>22} | {entraines:>10,} | "
              f"{100 * entraines / total_modele:>6.1f}% | {m:>12.3f} | {s:>6.3f}")

    def evaluer_complet(enc, X_a, y_a, X_b, y_b, graine):
        e, t = entrainer_complet(enc, X_a, y_a, nb_classes, graine=graine)
        return evaluer(e, t, X_b, y_b)["exactitude"]

    m, s = moyenne(evaluer_complet)
    print(f"  {'fine-tuning complet':>22} | {total_modele:>10,} | "
          f"{100.0:>6.1f}% | {m:>12.3f} | {s:>6.3f}")

    # -- 3. La fusion ---------------------------------------------------------- #
    print("\n--- La fusion : LoRA ne coûte rien à l'inférence ---\n")
    modele, tete = entrainer_lora(encodeur, X_tr, y_tr, nb_classes, rang=4)
    fusionne = modele.fusionner()
    ecart = float(np.max(np.abs(modele.encoder(X_te) - fusionne.encoder(X_te))))
    print(f"  écart maximal entre modèle adapté et modèle fusionné : {ecart:.2e}")
    print("  (à la précision machine près : les deux calculent la même chose)\n")
    print("  Après fusion, l'inférence coûte EXACTEMENT ce que coûtait le modèle")
    print("  d'origine. C'est l'avantage décisif de LoRA sur les adaptateurs à")
    print("  goulot (Houlsby et al., 2019), qui ajoutent des couches donc de la")
    print("  latence à chaque appel.\n")

    # -- 4. L'hypothèse du rang faible ----------------------------------------- #
    print("--- L'hypothèse de LoRA, vérifiée ---\n")
    _, tete_complete = entrainer_complet(encodeur, X_tr, y_tr, nb_classes)
    encodeur_complet, _ = entrainer_complet(encodeur, X_tr, y_tr, nb_classes)

    for nom in ("W1", "W2"):
        delta = encodeur_complet.params[nom] - encodeur.params[nom]
        d, k = delta.shape
        print(f"  ΔW pour {nom} ({d}×{k}) — rang maximal possible : {min(d, k)}")
        print(f"    rang numérique effectif : {rang_effectif(delta)}")
        for rang in (1, 2, 4, 8):
            print(f"    énergie capturée par les {rang:>2} premières directions : "
                  f"{100 * energie_par_rang(delta, rang):>5.1f} %")
        print()

    print(
        "  C'est l'hypothèse d'Hu et al. (2021), mesurée : la mise à jour\n"
        "  nécessaire pour adapter un modèle pré-entraîné se concentre dans très\n"
        "  peu de directions. Le pré-entraînement a fait l'essentiel du travail ;\n"
        "  l'adaptation ne fait que corriger localement.\n"
    )

    # -- 5. Les cibles ---------------------------------------------------------- #
    print("--- Quelles matrices adapter ? ---\n")
    print(f"  {'cibles':>16} | {'entraînés':>10} | {'test (moy.)':>12}")
    print("  " + "-" * 44)
    for cibles in [("W1",), ("W2",), ("W1", "W2")]:
        def evaluer_cibles(enc, X_a, y_a, X_b, y_b, graine, cibles=cibles):
            modele, tete = entrainer_lora(enc, X_a, y_a, nb_classes, rang=4,
                                          cibles=cibles, graine=graine)
            return evaluer(modele, tete, X_b, y_b)["exactitude"]

        m, _ = moyenne(evaluer_cibles)
        exemple = EncodeurLoRA(encodeur, rang=4, cibles=cibles)
        print(f"  {' + '.join(cibles):>16} | "
              f"{exemple.nb_parametres_entraines:>10,} | {m:>12.3f}")

    print(
        "\n  En TP nous ciblions q_lin, k_lin et v_lin — les projections de\n"
        "  l'attention — parce que c'est ce que fait l'article original. Mais le\n"
        "  choix des cibles est un vrai hyperparamètre, et les travaux ultérieurs\n"
        "  montrent qu'adapter AUSSI les couches feed-forward aide souvent.\n"
        "\n"
        "  Ce que je retiens de ce module : LoRA n'est pas une astuce\n"
        "  d'implémentation, c'est une HYPOTHÈSE sur la nature de l'adaptation —\n"
        "  et cette hypothèse se mesure. Les six lignes de `peft` que j'écrivais\n"
        "  en TP encodent trois décisions (le rang, l'échelle α/r, les cibles),\n"
        "  et chacune a une raison que je peux maintenant expliquer."
    )
