# Projet Overfitting – Analyse de la qualité du vin 

## 1. Description du projet

Ce projet illustre l’**overfitting** avec des modèles supervisés sur des datasets de vins rouges et blancs.  
L’objectif est de montrer comment un modèle peut **s’adapter trop fortement aux données d’entraînement**, et comment les métriques (F1-score, matrices de confusion, courbes d’apprentissage) permettent de le détecter.

Deux modèles sont utilisés :  

- **RandomForestClassifier** sur le **vin rouge** (`winequality-red.csv`)  
- **XGBoost** sur le **vin blanc** (`winequality-white.csv`)  

Le projet inclut :  

- Préparation des données (normalisation, recadrage des labels)  
- Split train/test  
- Entraînement de modèles volontairement overfittés  
- Analyse des scores (accuracy, F1-score pondéré)  
- Courbes d’apprentissage avec annotation du **gap** entre train et test  
- Matrices de confusion et rapports de classification (multiclass et binaire)  

---

 2. Dataset et target

Le target est la **qualité du vin** (`quality`). Nous avons classé la qualité en trois catégories :  

- **Mauvais** : qualité ≤ 5  
- **Bon** : qualité = 6–7  
- **Excellent** : qualité ≥ 8  

# Détail par dataset

- **Vin rouge (`winequality-red.csv`)** – utilisé pour **RandomForestClassifier**
  - Target : `quality`
  - Classes originales : 3, 4, 5, 6, 7, 8
  - Nombre de classes : 6
  - Catégories :
    - Mauvais : 3, 4, 5
    - Bon : 6, 7
    - Excellent : 8

- **Vin blanc (`winequality-white.csv`)** – utilisé pour **XGBoost**
  - Target : `quality`
  - Classes originales : 3, 4, 5, 6, 7, 8, 9
  - Nombre de classes : 7
  - Catégories :
    - Mauvais : 3, 4, 5
    - Bon : 6, 7
    - Excellent : 8, 9

> Pour certaines analyses (F1 binaire ou courbes d’apprentissage), les labels ont été **recalés** :  
> - Vin blanc : 3–9 → 0–6  
> - Vin rouge : 3–8 → 0–5  

---

 3. Installation des dépendances

Il est recommandé d’utiliser un **environnement Conda** pour isoler les dépendances.  

# Création de l’environnement

```bash
conda create -n INGC1_overfitting python=3.10
conda activate INGC1_overfitting

Installation des bibliothèques

pip install pandas numpy matplotlib seaborn scikit-learn==1.2.2 xgboost imbalanced-learn==0.11.1 jupyterlab plotly

4. Exécution du projet
jupyter notebook

5. Fichiers principaux
wine_quality_xgb.py – pipeline XGBoost pour le vin blanc
wine_quality_rf.py – pipeline RandomForest pour le vin rouge
winequality-white.csv – dataset vin blanc
winequality-red.csv – dataset vin rouge
requirements.txt – liste des dépendances
README.md – ce fichier


6. Notes importantes
Les datasets ne sont pas inclus dans le dépôt GitHub (taille importante), téléchargez-les depuis UCI Wine Quality Dataset
.
Les modèles montrent volontairement un overfitting pour démontrer les différences entre F1-score train vs test.
Les courbes d’apprentissage incluent le gap entre train et test pour visualiser l’overfitting.

