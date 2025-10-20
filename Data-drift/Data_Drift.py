import evidently
import time 
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from evidently import ColumnMapping
import pandas as pd 
import numpy as np
import os
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", message="ks_2samp: Exact calculation unsuccessful")
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*invalid value encountered in divide.*")


chemin_fichier = Path(__file__).resolve()         # Chemin complet du fichier .py
chemin_parent0= chemin_fichier.parents[0]
chemin_parent1= chemin_fichier.parents[1]

# === Étape 1: Charger les données ===

train_path = os.path.join(chemin_parent1,'Simulations', 'Data_processed', 'data_train_imputed.csv')
test_path = os.path.join(chemin_parent1,'Simulations', 'Data_processed', 'data_test_imputed.csv')

df_train = pd.read_csv(train_path)
df_test = pd.read_csv(test_path)


# === Étape 2: Vérification et pré-traitement des données ===

ignore_features = ['SK_ID_CURR', 'INDEX', 'TARGET']
relevant_features = [col for col in df_train.columns if col not in ignore_features]

application_train=df_train[relevant_features]
application_test=df_test[relevant_features]


# Pour les colonnes catégorielles on va ne prendre que les colonnes ayant que des 0 et des 1 
categorical_columns = []

# Parcourir chaque colonne
for col in application_train.columns:
    # Récupérer les valeurs uniques de la colonne
    unique_vals = set(application_train[col].unique())
    
    # Vérifier si les valeurs uniques sont uniquement 0, 1, et potentiellement NaN
    if unique_vals.issubset({0, 1, np.nan}):
        categorical_columns.append(col)

numerical_columns = [col for col in application_train.columns if col not in categorical_columns]


# Vérifiez que vos deux DataFrames ont exactement les mêmes colonnes
assert set(application_train.columns) == set(application_test.columns)

# Si l'assertion est réussie, cela signifie que les colonnes correspondent
print("Les colonnes correspondent!")


# Lignes avec des NaN
print("Nb lignes avec NaN - train :", application_train.isna().any(axis=1).sum())
print("Nb lignes avec NaN - test  :", application_test.isna().any(axis=1).sum())

# Colonnes avec écart-type = 0 (constantes)
print("Colonnes constantes train :", application_train.loc[:, application_train.std() == 0].columns.tolist())
print("Colonnes constantes test  :", application_test.loc[:, application_test.std() == 0].columns.tolist())


# === Étape 3: Créer le rapport de dérive des données Evidently ===

start_time = time.time()

# Création du column mapping
column_mapping = ColumnMapping()

column_mapping.numerical_features = numerical_columns
column_mapping.categorical_features = categorical_columns

# Configuration du rapport-drift et choix des métriques
data_drift_report = Report(metrics=[
    DataDriftPreset(num_stattest='ks', cat_stattest='psi', num_stattest_threshold=0.2, cat_stattest_threshold=0.2),
])

print("Création du data_drift_report")
data_drift_report.run(reference_data=application_train, current_data=application_test, column_mapping=column_mapping)

print("Run du data_drift_report")
elapsed_time_fit = time.time() - start_time

print(elapsed_time_fit)

# # === Étape 4: Sauvegarder le rapport HTML ===

data_drift_report.save_html('data_drift_report.html')