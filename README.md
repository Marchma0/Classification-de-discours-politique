# Projet NLP — Classification de textes

Projet de Master (Sorbonne Université, cours de TAL / RITAL). Rapport complet : [docs/rapport.pdf](docs/rapport.pdf).

Ce projet a pour objectif d’explorer différentes approches de Traitement Automatique du Langage (TAL - NLP) appliquées à deux tâches de classification :

* La classification d’avis de films (*sentiment analysis*).
* L’attribution de phrases à Chirac ou Mitterrand (auteur de discours politiques).

Nous avons testé à la fois des méthodes classiques (**Bag-of-Words, TF-IDF, Naïve Bayes, SVM, Régression Logistique**…) et des approches modernes utilisant des transformers (**BERT, RoBERTa, CamemBERT**).

---

## Résumé du projet

Le projet se découpe en plusieurs étapes :

### 1. Analyse des jeux de données
* **Movies :** Vocabulaire riche, très lié au domaine du cinéma. Présence de bruit (fautes, contexte filmique, noms propres).
* **Présidents :** Discours politiques structurés mais dataset très déséquilibré (80 % Chirac / 20 % Mitterrand).

### 2. Préprocessing
* Mise en minuscule, suppression ponctuation / chiffres.
* Suppression des stopwords.
* Lemmatisation ou stemming.
* Suppression des mots trop fréquents / trop rares.
* **Pour le dataset président :**
    * → Tests de sur-échantillonnage, sous-échantillonnage et SMOTE.

### 3. Apprentissage
* Entraînement de modèles classiques : **SVC, Naïve Bayes, Logistic Regression**.
* Mise en place de validation croisée stratifiée (**StratifiedKFold**).
* Suivi de nombreuses métriques (F1, ROC-AUC, AP, accuracy).

### 4. Transformers
* **Movies :** BERT et RoBERTa → excellents résultats ($F1 \approx 91$).
* **Présidents :** RoBERTa (anglais) inefficace, mais CamemBERT donne de très bons scores ($F1 \approx 81$).

---

## Problèmes rencontrés

* **Déséquilibre important des classes** sur les données Présidents → mauvais ROC-AUC sans équilibrage.
* Sur les movies : **sur-apprentissage** observé sur BoW/TF-IDF.
* **RoBERTa (anglais) inefficace** pour des discours français → nécessité d’utiliser des modèles FR (CamemBERT).
* Les résultats sur le dataset non labellisé sont souvent moins bons que sur les données d’entraînement, signe de difficulté à généraliser.
* Limitations matérielles pour les modèles transformers (taille séquence, batch size).

---

## Résultats principaux

Chiffres tirés du rapport.

| Tâche | Modèle | F1 |
|---|---|---|
| Films | BERT | 90,8 |
| Films | RoBERTa | 91,8 |
| Présidents | RoBERTa (anglais) | 24,4 |
| Présidents | CamemBERT | 81,3 |

Les scores des méthodes classiques (BoW, TF-IDF) et l'effet du rééquilibrage des classes sont détaillés dans le rapport et dans les notebooks `*_bow`.

---

## Données

Les données ne sont pas dans le dépôt.

* **Films :** dossier `movies1000/` (un sous-dossier par classe, un fichier texte par avis), fourni dans le cadre du cours.
* **Présidents :** archive `AFDpresidentutf8.zip`, qui contient `corpus.tache1.learn.utf8.txt` (phrases étiquetées C pour Chirac, M pour Mitterrand). La première cellule de `pres_bow.ipynb` la télécharge depuis Google Drive avec `gdown`.
* **Fichiers de test non étiquetés :** `test.txt` (films) et `corpus.tache1.test.utf8.txt` (présidents) ; les notebooks y écrivent leurs prédictions.

Placez ces fichiers dans le dossier depuis lequel le notebook est lancé.

---

## Installation et utilisation

Les notebooks ont été exécutés sur **Google Colab**, avec un GPU pour les transformers. C'est la façon la plus simple de les relancer : ouvrez le notebook dans Colab, ajoutez les données, puis exécutez les cellules dans l'ordre.

En local :

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Sous macOS ou Linux, activez avec `source .venv/bin/activate`. Les transformers demandent un GPU pour un temps d'entraînement raisonnable.

| Notebook | Contenu |
|---|---|
| `movies_bow` | Films : préprocessing, BoW / TF-IDF, Naïve Bayes, régression logistique, SVM… |
| `movies_transformers` | Films : BERT et RoBERTa |
| `pres_bow` | Présidents : préprocessing, rééquilibrage (sur/sous-échantillonnage, SMOTE), modèles classiques |
| `pres_transformers` | Présidents : RoBERTa et CamemBERT |

---

## Structure du projet

```text
notebooks/          notebooks du projet (films et présidents)
notebooks/tme/      notebooks des TME : prise en main et essais exploratoires
docs/rapport.pdf    rapport
requirements.txt    bibliothèques utilisées
```

---

## Limites et améliorations possibles

* **Chemins propres à Colab :** plusieurs cellules utilisent `/content/...` ou des archives (`bert_model.zip`, `roberta_model_movies.zip`) qui ne sont pas dans le dépôt. Il faut adapter les chemins pour un lancement local.
* **Erreurs restées dans les sorties :** `movies_transformers` affiche une erreur CUDA (*device-side assert*) et `pres_transformers` une erreur de chargement de `bert_model`. Elles viennent d'exécutions précédentes (modèle absent, session GPU), pas du code d'entraînement.
* **Ordre d'exécution :** certains notebooks ont été exécutés partiellement ou dans le désordre ; les sorties ne correspondent pas toujours à une exécution complète.
* **Reproductibilité :** aucune graine aléatoire n'est fixée, les scores peuvent varier légèrement d'une exécution à l'autre.
* **Code dupliqué :** les fonctions de chargement (`load_movies`, `load_pres`) et de métriques sont recopiées dans chaque notebook ; elles pourraient être regroupées dans un module Python commun.
* **Import inutile :** `tensorflow` est importé dans les notebooks transformers mais pas utilisé (seul PyTorch sert).

## Corrections (2026)

* `pres_transformers` : l'import `ap_score` n'existe pas dans scikit-learn et faisait planter la première cellule. Remplacé par `average_precision_score`.
