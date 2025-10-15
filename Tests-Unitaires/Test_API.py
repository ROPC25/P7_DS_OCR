import os
import sys
import joblib
import pandas as pd
import pytest
from flask import Flask, jsonify, request


# Ajouter le chemin relatif du fichier api.py au sys.path pour pouvoir l'importer
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Deployment','API', 'Scripts')))

# Importer les éléments nécessaires du fichier api.py
from API_01_G10 import app, PATH, credit, load_model, load_df

current_directory=PATH

# Créer un client de test pour l'application Flask
@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

# ==== Tester le chargement du modèle de prédiction ====
def test_model_loading():
    
    #model = None
    try:
        model_path, model = load_model(PATH)
    except FileNotFoundError:
        pass  # on ne fait rien, model reste None
     
    # Vérifie que le modèle a été chargé correctement
    assert model is not None, "Erreur dans le chargement du modele (modèle introuvable)."
    # Vérifie que l'objet chargé est bien un modèle avec méthode "predict"
    assert hasattr(model, "predict"), "Erreur: l'objet chargé n’est pas un modèle"
    # Vérifie que le modèle chargé est entraîné
    assert hasattr(model, "classes_") or hasattr(model, "coef_"), "Erreur: le modèle chargé n’est pas entraîné (pas de classes_ ni de coef_)"


# ==== Tester le chargement du fichier CSV contenant les données de train ====
def test_csv_loading():
       
    #df = None
    try:
    # Charge le fichier CSV dans un DataFrame        
        csv_path,df=load_df(PATH=PATH)
    except FileNotFoundError:
        pass  # on laisse df à None

    # Vérifie que le fichier CSV a été chargé correctement
    assert df is not None, "Erreur dans le chargement du fichier CSV (CSV introuvable)."
    # Vérifie que le DataFrame n'est pas vide
    assert not df.empty, "Erreur dans le chargement du CSV (CSV vide)."
 



# ==== Tester la fonction de prédiction de l'API ====
def test_prediction():
    from flask import json
   
    csv_path,df=load_df(PATH=PATH)
    # Prend un échantillon pour la prédiction
    sk_id_curr = int(df.iloc[0]['SK_ID_CURR'])  # ID du 1er échantillon-client 

    # Créer une requête de test pour la prédiction en utilisant l'échantillon sélectionné
    with app.test_client() as client:
        # Appelle la bonne URL avec GET
        response = client.get(f'/credit/{sk_id_curr}')
        # Convertit la réponse JSON en dictionnaire Python
        data = json.loads(response.data)
        
        print("Status code:", response.status_code)
        #print("Response:", response.data.decode())
        print("prediction:", data['prediction'])

        # Vérifie que la réponse HTTP est correcte (code 200)
        assert response.status_code == 200, "Erreur de réponse HTTP (status_code =/= 200)"             
        # Vérifie que la clé 'prediction' est présente dans la réponse
        assert 'prediction' in data, "Erreur: la clé 'prediction' est absente de la réponse"
        # Vérifie que la clé 'proba' est présente dans la réponse
        assert 'proba' in data, "Erreur: la clé 'proba' est absente de la réponse"
        # Vérifie que la valeur de 'prediction' est un entier
        assert isinstance(data['prediction'], int), "Erreur: 'prediction' n'est pas un entier"