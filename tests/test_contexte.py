"""
Tests de la version 4 — apprentissage en contexte.

    python -m tests.test_contexte
"""

from __future__ import annotations

import numpy as np

from src.donnees import SUPERSENSES, decouper
from src.contexte import (
    STRATEGIES,
    ClassifieurEnContexte,
    construire_invite,
    evaluer_icl,
    selection_aleatoire,
    selection_equilibree,
    selection_manuelle,
    selection_par_similarite,
    similarite,
    variance_selon_les_exemples,
    vecteurs_tfidf,
)

TRAIN, DEV, TEST = decouper()
VIVIER = TRAIN + DEV


# --------------------------------------------------------------------------- #
# Représentation
# --------------------------------------------------------------------------- #


def test_vecteurs_tfidf_normalises() -> None:
    X, _ = vecteurs_tfidf(["le chat dort", "le chien court vite"])
    normes = np.linalg.norm(X, axis=1)
    assert np.allclose(normes, 1.0)


def test_similarite_bornee() -> None:
    X, _ = vecteurs_tfidf([d for d, _ in VIVIER[:20]])
    S = similarite(X, X)
    assert np.all(S <= 1.0 + 1e-9) and np.all(S >= -1e-9)
    assert np.allclose(np.diag(S), 1.0)


def test_documents_identiques_ont_similarite_un() -> None:
    X, _ = vecteurs_tfidf(["Personne qui court.", "Personne qui court."])
    assert abs(similarite(X[:1], X[1:])[0, 0] - 1.0) < 1e-9


def test_documents_disjoints_ont_similarite_nulle() -> None:
    X, _ = vecteurs_tfidf(["chat chien lapin", "voiture avion train"])
    assert abs(similarite(X[:1], X[1:])[0, 0]) < 1e-9


# --------------------------------------------------------------------------- #
# Le classifieur
# --------------------------------------------------------------------------- #


def test_aucun_parametre_appris() -> None:
    """La propriété qui DÉFINIT l'ICL : le modèle est l'invite."""
    classifieur = ClassifieurEnContexte()
    assert not [a for a in vars(classifieur) if a != "temperature"]


def test_predit_l_etiquette_de_l_exemple_le_plus_proche() -> None:
    classifieur = ClassifieurEnContexte(temperature=0.05)
    exemples = [("Mammifère carnivore domestique.", "animal"),
                ("Période de douze mois.", "temps")]
    predits = classifieur.predire(exemples, ["Mammifère herbivore domestique."])
    assert predits == ["animal"]


def test_une_classe_absente_ne_peut_pas_etre_predite() -> None:
    """La contrainte structurale de l'ICL, et la raison d'être de l'équilibrage."""
    classifieur = ClassifieurEnContexte()
    exemples = [(d, c) for d, c in VIVIER if c in ("animal", "temps")][:6]
    predits = classifieur.predire(exemples, [d for d, _ in TEST])
    assert set(predits) <= {"animal", "temps"}


def test_invite_vide_ne_plante_pas() -> None:
    assert len(ClassifieurEnContexte().predire([], ["une définition"])) == 1


def test_temperature_basse_favorise_le_plus_proche() -> None:
    """Basse température = copier l'exemple le plus saillant."""
    exemples = [("Mammifère carnivore domestique.", "animal"),
                ("Oiseau migrateur au long bec.", "animal"),
                ("Période de douze mois consécutifs.", "temps")]
    requete = ["Mammifère carnivore sauvage."]
    assert ClassifieurEnContexte(0.02).predire(exemples, requete) == ["animal"]


# --------------------------------------------------------------------------- #
# Les stratégies de sélection
# --------------------------------------------------------------------------- #


def test_chaque_strategie_respecte_k() -> None:
    for nom, strategie in STRATEGIES.items():
        for k in (1, 4, 12):
            choisis = strategie(VIVIER, k, requete=TEST[0][0], graine=0)
            assert len(choisis) <= k, nom
            assert all(e in VIVIER for e in choisis), nom


def test_selection_aleatoire_depend_de_la_graine() -> None:
    a = selection_aleatoire(VIVIER, 8, graine=0)
    b = selection_aleatoire(VIVIER, 8, graine=99)
    assert a != b


def test_selection_manuelle_est_deterministe() -> None:
    assert selection_manuelle(VIVIER, 4) == selection_manuelle(VIVIER, 4)


def test_selection_equilibree_couvre_plus_de_classes() -> None:
    """Le point central : avec 12 classes et 12 exemples, l'équilibrage doit
    toutes les couvrir, ce que le hasard ne garantit pas."""
    k = len(SUPERSENSES)
    equilibree = {c for _, c in selection_equilibree(VIVIER, k)}
    aleatoire = {c for _, c in selection_aleatoire(VIVIER, k)}
    assert len(equilibree) == len(SUPERSENSES)
    assert len(equilibree) > len(aleatoire)


def test_selection_par_similarite_depend_de_la_requete() -> None:
    """C'est ce qui change la NATURE du système : l'invite n'est plus fixe."""
    a = selection_par_similarite(VIVIER, 4, requete="Mammifère carnivore.")
    b = selection_par_similarite(VIVIER, 4, requete="Période de douze mois.")
    assert a != b


def test_selection_par_similarite_ramene_bien_les_plus_proches() -> None:
    requete = "Mammifère carnivore domestique de la famille des félidés."
    choisis = selection_par_similarite(VIVIER, 3, requete=requete)
    # Au moins un exemple de la classe attendue doit remonter.
    assert "animal" in {c for _, c in choisis}, choisis


# --------------------------------------------------------------------------- #
# Les résultats
# --------------------------------------------------------------------------- #


def test_le_choix_des_exemples_fait_varier_massivement_le_resultat() -> None:
    """**Le résultat central de cette version.**

    C'est exactement la mesure que notre TP de M2 ne faisait pas : nous avions
    choisi deux exemples à la main et rapporté un chiffre unique.
    """
    v = variance_selon_les_exemples(VIVIER, TEST, k=2, nb_tirages=30)
    assert v["etendue"] > 0.08, v
    assert v["maximum"] > v["minimum"] * 1.8, v


def test_l_etendue_ne_disparait_pas_avec_plus_d_exemples() -> None:
    petite = variance_selon_les_exemples(VIVIER, TEST, k=2, nb_tirages=25)
    grande = variance_selon_les_exemples(VIVIER, TEST, k=24, nb_tirages=25)
    assert grande["etendue"] > petite["etendue"] * 1.5, (petite, grande)


def test_la_selection_par_similarite_domine() -> None:
    """Le résultat qui motive la version 5."""
    par_similarite = evaluer_icl(VIVIER, TEST, 4, selection_par_similarite)
    aleatoire = evaluer_icl(VIVIER, TEST, 4, selection_aleatoire)
    manuelle = evaluer_icl(VIVIER, TEST, 4, selection_manuelle)

    assert par_similarite["exactitude"] > aleatoire["exactitude"] * 2
    assert par_similarite["exactitude"] > manuelle["exactitude"] * 2


def test_un_seul_exemple_bien_choisi_bat_beaucoup_d_exemples_au_hasard() -> None:
    """Le chiffre qui m'a le plus frappé."""
    un_bon = evaluer_icl(VIVIER, TEST, 1, selection_par_similarite)["exactitude"]
    beaucoup_au_hasard = evaluer_icl(VIVIER, TEST, 48,
                                     selection_aleatoire)["exactitude"]
    assert un_bon > beaucoup_au_hasard, (un_bon, beaucoup_au_hasard)


def test_l_equilibrage_ameliore_la_f1_macro() -> None:
    """Couvrir les classes rares améliore surtout la métrique qui les compte."""
    equilibree = evaluer_icl(VIVIER, TEST, 12, selection_equilibree)
    aleatoire = evaluer_icl(VIVIER, TEST, 12, selection_aleatoire)
    assert equilibree["f1_macro"] > aleatoire["f1_macro"]
    assert equilibree["classes_couvertes"] > aleatoire["classes_couvertes"]


def test_metriques_completes() -> None:
    r = evaluer_icl(VIVIER, TEST, 4, selection_aleatoire)
    assert set(r) == {"exactitude", "f1_macro", "hierarchique", "classes_couvertes"}
    assert 0.0 <= r["exactitude"] <= 1.0
    assert r["hierarchique"] >= r["exactitude"]   # la hiérarchique est plus clémente


# --------------------------------------------------------------------------- #
# L'invite
# --------------------------------------------------------------------------- #


def test_l_invite_contient_tout_le_necessaire() -> None:
    exemples = selection_manuelle(VIVIER, 2)
    invite = construire_invite(exemples, "une nouvelle définition")
    for classe in SUPERSENSES:
        assert classe in invite, f"étiquette {classe} absente de l'invite"
    for definition, etiquette in exemples:
        assert definition in invite and etiquette in invite
    assert "une nouvelle définition" in invite
    assert invite.rstrip().endswith("Réponse:")


def test_la_taille_de_l_invite_croit_avec_k() -> None:
    """L'ICL n'est pas gratuit : chaque exemple est refacturé à chaque requête."""
    tailles = [len(construire_invite(selection_manuelle(VIVIER, k), "x"))
               for k in (1, 4, 16)]
    assert tailles == sorted(tailles)
    assert tailles[-1] > tailles[0] * 3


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
    print("=== Tests — version 4 : apprentissage en contexte ===\n")
    executer_tous_les_tests()
