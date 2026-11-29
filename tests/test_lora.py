"""
Tests de la version 3 — LoRA.

    python -m tests.test_lora
"""

from __future__ import annotations

import numpy as np

from src.donnees import SUPERSENSES
from src.lora import (
    AdaptateurLoRA,
    EncodeurLoRA,
    energie_par_rang,
    entrainer_lora,
    rang_effectif,
)
from src.transfert import (
    Encodeur,
    TeteClassification,
    entrainer_complet,
    entrainer_tete_gelee,
    evaluer,
    pre_entrainer,
    preparer_transfert,
)

NB_CLASSES = len(SUPERSENSES)


def _contexte(graine: int = 0):
    (X_tr, y_tr, y_gros), _, (X_te, y_te, _), _, _ = preparer_transfert(graine)
    encodeur = pre_entrainer(X_tr, y_gros, X_tr.shape[1], graine=graine)
    return encodeur, X_tr, y_tr, X_te, y_te


# --------------------------------------------------------------------------- #
# L'adaptateur
# --------------------------------------------------------------------------- #


def test_delta_nul_a_l_initialisation() -> None:
    """LA propriété d'initialisation de LoRA : on ne dégrade rien au départ.

    ``B`` est à zéro, donc ``ΔW = BA = 0``. Le modèle adapté est exactement le
    modèle pré-entraîné tant qu'on n'a rien appris.
    """
    adaptateur = AdaptateurLoRA(20, 10, rang=4)
    assert np.allclose(adaptateur.delta(), 0.0)
    assert np.allclose(adaptateur.B, 0.0)
    assert not np.allclose(adaptateur.A, 0.0), "A doit être aléatoire"


def test_delta_a_bien_le_rang_annonce() -> None:
    rng = np.random.default_rng(0)
    for rang in (1, 2, 4, 8):
        adaptateur = AdaptateurLoRA(30, 20, rang=rang)
        adaptateur.B = rng.normal(size=adaptateur.B.shape)
        assert rang_effectif(adaptateur.delta()) <= rang


def test_comptage_des_parametres() -> None:
    for d, k, rang in [(64, 32, 4), (768, 768, 8), (100, 50, 1)]:
        adaptateur = AdaptateurLoRA(d, k, rang=rang)
        assert adaptateur.nb_parametres == rang * (d + k)
        assert adaptateur.nb_parametres == AdaptateurLoRA.nb_parametres_theorique(
            d, k, rang)


def test_economie_de_parametres() -> None:
    """L'argument central de LoRA, chiffré."""
    d = k = 768
    complet = d * k
    for rang, gain_minimal in [(4, 90), (8, 45), (16, 20)]:
        lora = AdaptateurLoRA.nb_parametres_theorique(d, k, rang)
        assert complet / lora > gain_minimal, (rang, complet / lora)


def test_echelle_alpha_sur_r() -> None:
    """``α/r`` découple l'amplitude de la mise à jour du rang choisi."""
    for rang in (2, 8, 32):
        adaptateur = AdaptateurLoRA(10, 10, rang=rang)
        assert adaptateur.alpha == 2.0 * rang     # convention par défaut
        assert adaptateur.echelle == 2.0
    # Avec un alpha fixe, l'échelle varie avec le rang.
    assert AdaptateurLoRA(10, 10, rang=4, alpha=8).echelle == 2.0
    assert AdaptateurLoRA(10, 10, rang=8, alpha=8).echelle == 1.0


def test_gradients_de_l_adaptateur() -> None:
    """Différences finies sur ``A`` et ``B``."""
    rng = np.random.default_rng(1)
    adaptateur = AdaptateurLoRA(6, 5, rang=3, graine=0)
    adaptateur.B = rng.normal(size=adaptateur.B.shape) * 0.1
    X = rng.normal(size=(4, 6))

    def cout() -> float:
        return float(np.sum(adaptateur.avant(X) ** 2))

    adaptateur.zero_grad()
    sortie = adaptateur.avant(X)
    adaptateur.arriere(2.0 * sortie)
    grads = {"A": adaptateur.grad_A.copy(), "B": adaptateur.grad_B.copy()}

    eps = 1e-6
    for nom in ("A", "B"):
        matrice = getattr(adaptateur, nom)
        for _ in range(5):
            idx = tuple(int(rng.integers(0, d)) for d in matrice.shape)
            initial = matrice[idx]
            matrice[idx] = initial + eps
            c_plus = cout()
            matrice[idx] = initial - eps
            c_moins = cout()
            matrice[idx] = initial

            numerique = (c_plus - c_moins) / (2 * eps)
            analytique = grads[nom][idx]
            denom = max(abs(numerique) + abs(analytique), 1e-9)
            assert abs(numerique - analytique) / denom < 1e-4, f"{nom}{idx}"


# --------------------------------------------------------------------------- #
# L'encodeur adapté
# --------------------------------------------------------------------------- #


def test_le_modele_de_base_reste_gele() -> None:
    """C'est toute la promesse de LoRA : un seul modèle de base en mémoire."""
    encodeur, X_tr, y_tr, _, _ = _contexte()
    avant = {n: p.copy() for n, p in encodeur.params.items()}
    entrainer_lora(encodeur, X_tr, y_tr, NB_CLASSES, rang=4)
    for nom, valeur in avant.items():
        assert np.allclose(encodeur.params[nom], valeur), nom


def test_identique_au_modele_de_base_a_l_initialisation() -> None:
    """Avant tout entraînement, LoRA ne change rien aux sorties."""
    encodeur, X_tr, _, _, _ = _contexte()
    adapte = EncodeurLoRA(encodeur, rang=8)
    assert np.allclose(adapte.encoder(X_tr), encodeur.encoder(X_tr))


def test_la_fusion_est_exacte() -> None:
    """Après fusion, l'inférence ne coûte rien de plus que le modèle d'origine."""
    encodeur, X_tr, y_tr, X_te, _ = _contexte()
    modele, _ = entrainer_lora(encodeur, X_tr, y_tr, NB_CLASSES, rang=4)
    fusionne = modele.fusionner()
    ecart = float(np.max(np.abs(modele.encoder(X_te) - fusionne.encoder(X_te))))
    assert ecart < 1e-12, ecart


def test_la_fusion_ne_touche_pas_le_modele_de_base() -> None:
    encodeur, X_tr, y_tr, _, _ = _contexte()
    modele, _ = entrainer_lora(encodeur, X_tr, y_tr, NB_CLASSES, rang=4)
    avant = {n: p.copy() for n, p in encodeur.params.items()}
    modele.fusionner()
    for nom, valeur in avant.items():
        assert np.allclose(encodeur.params[nom], valeur), nom


def test_choix_des_cibles() -> None:
    encodeur, _, _, _, _ = _contexte()
    for cibles in [("W1",), ("W2",), ("W1", "W2")]:
        modele = EncodeurLoRA(encodeur, rang=4, cibles=cibles)
        assert set(modele.adaptateurs) == set(cibles)
        attendu = sum(4 * sum(encodeur.params[c].shape) for c in cibles)
        assert modele.nb_parametres_entraines == attendu


def test_l_entrainement_modifie_les_adaptateurs() -> None:
    encodeur, X_tr, y_tr, _, _ = _contexte()
    modele, _ = entrainer_lora(encodeur, X_tr, y_tr, NB_CLASSES, rang=4)
    for nom, adaptateur in modele.adaptateurs.items():
        assert not np.allclose(adaptateur.B, 0.0), f"{nom} n'a pas appris"
        assert not np.allclose(adaptateur.delta(), 0.0)


# --------------------------------------------------------------------------- #
# Les résultats
# --------------------------------------------------------------------------- #


def _moyenne(fonction, graines=(0, 1, 2)) -> float:
    valeurs = []
    for graine in graines:
        encodeur, X_tr, y_tr, X_te, y_te = _contexte(graine)
        valeurs.append(fonction(encodeur, X_tr, y_tr, X_te, y_te, graine))
    return float(np.mean(valeurs))


def test_lora_bat_la_tete_gelee() -> None:
    """Le résultat central : quelques centaines de paramètres de plus, et un
    gain net."""
    def gele(enc, X_tr, y_tr, X_te, y_te, graine):
        e, t = entrainer_tete_gelee(enc, X_tr, y_tr, NB_CLASSES, graine=graine)
        return evaluer(e, t, X_te, y_te)["exactitude"]

    def lora(enc, X_tr, y_tr, X_te, y_te, graine):
        m, t = entrainer_lora(enc, X_tr, y_tr, NB_CLASSES, rang=4, graine=graine)
        return evaluer(m, t, X_te, y_te)["exactitude"]

    assert _moyenne(lora) > _moyenne(gele) + 0.05, (_moyenne(gele), _moyenne(lora))


def test_lora_approche_le_fine_tuning_complet() -> None:
    """Avec ~10 % des paramètres, LoRA doit s'approcher du fine-tuning complet."""
    def complet(enc, X_tr, y_tr, X_te, y_te, graine):
        e, t = entrainer_complet(enc, X_tr, y_tr, NB_CLASSES, graine=graine)
        return evaluer(e, t, X_te, y_te)["exactitude"]

    def lora(enc, X_tr, y_tr, X_te, y_te, graine):
        m, t = entrainer_lora(enc, X_tr, y_tr, NB_CLASSES, rang=8, graine=graine)
        return evaluer(m, t, X_te, y_te)["exactitude"]

    score_lora, score_complet = _moyenne(lora), _moyenne(complet)
    assert score_lora > score_complet * 0.85, (score_lora, score_complet)


def test_meme_un_rang_de_un_apporte_quelque_chose() -> None:
    """Le résultat qui m'a le plus surpris : r=1 suffit déjà à progresser."""
    def gele(enc, X_tr, y_tr, X_te, y_te, graine):
        e, t = entrainer_tete_gelee(enc, X_tr, y_tr, NB_CLASSES, graine=graine)
        return evaluer(e, t, X_te, y_te)["exactitude"]

    def lora1(enc, X_tr, y_tr, X_te, y_te, graine):
        m, t = entrainer_lora(enc, X_tr, y_tr, NB_CLASSES, rang=1, graine=graine)
        return evaluer(m, t, X_te, y_te)["exactitude"]

    assert _moyenne(lora1) > _moyenne(gele)


# --------------------------------------------------------------------------- #
# L'hypothèse du rang faible
# --------------------------------------------------------------------------- #


def test_energie_par_rang_est_croissante_et_bornee() -> None:
    rng = np.random.default_rng(0)
    matrice = rng.normal(size=(40, 30))
    energies = [energie_par_rang(matrice, r) for r in (1, 2, 5, 10, 30)]
    assert energies == sorted(energies)
    assert 0.0 < energies[0] < 1.0
    assert abs(energies[-1] - 1.0) < 1e-9


def test_matrice_de_rang_faible_a_toute_son_energie_dans_r_directions() -> None:
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 30))
    B = rng.normal(size=(40, 3))
    matrice = B @ A
    assert rang_effectif(matrice) == 3
    assert abs(energie_par_rang(matrice, 3) - 1.0) < 1e-9


def test_la_mise_a_jour_du_fine_tuning_est_concentree() -> None:
    """L'hypothèse d'Hu et al. (2021), mesurée sur ma propre expérience.

    La mise à jour ΔW produite par un fine-tuning complet doit concentrer
    l'essentiel de son énergie dans très peu de directions — bien moins que le
    rang maximal.
    """
    encodeur, X_tr, y_tr, _, _ = _contexte()
    adapte, _ = entrainer_complet(encodeur, X_tr, y_tr, NB_CLASSES)

    for nom in ("W1", "W2"):
        delta = adapte.params[nom] - encodeur.params[nom]
        rang_max = min(delta.shape)
        # 8 directions sur des dizaines doivent déjà capturer l'essentiel.
        assert energie_par_rang(delta, 8) > 0.8, (nom, energie_par_rang(delta, 8))
        assert 8 < rang_max


def executer_tous_les_tests() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    echecs = 0
    for test in tests:
        try:
            test()
            print(f"  [OK]     {test.__name__}")
        except AssertionError as e:
            echecs += 1
            print(f"  [ÉCHEC]  {test.__name__} : {e}")
    print(f"\n{len(tests) - echecs}/{len(tests)} tests passés.")
    if echecs:
        raise SystemExit(1)


if __name__ == "__main__":
    print("=== Tests — version 3 : LoRA ===\n")
    executer_tous_les_tests()
