import pytest
from unittest.mock import patch, Mock
import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Ajouter le chemin relatif du fichier DASHBOARD.py au sys.path pour pouvoir l'importer
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..','Deployment','DASHBOARD','Scripts')))






# ==== Tester le chargement des infos client (la fonction "get_client_info") ====
from Dashboard_01_G10 import get_client_info, data_train

def test_get_client_info_found():
    data = data_train # data_train brute (contenant les 20% de data_test)
    id_client = int(data.iloc[0]['SK_ID_CURR'])  # ID du 1er échantillon-client existant 
    result = get_client_info(data, id_client)
    
    assert not result.empty, "Erreur: les données de l'ID client ne sont pas récupérées (CSV vide, ou erreur dans la fonction get_client_info)."
    assert result.iloc[0].equals(data.iloc[0]), "Erreur: les données ne correspondent pas à celles de l'ID client."
    #assert result.iloc[0] == data.iloc[0]

def test_get_client_info_not_found():
    data = data_train # data_train brute (contenant les 20% de data_test)
    id_client = -1  # ID échantillon-client non existant
    result = get_client_info(data, id_client)
    
    assert result.empty, "Erreur: données récupérées pour un ID client non-existant (erreur dans la fonction get_client_info)."





# ==== Tester la décision de crédit (la fonction "get_credit_decision") ====
from Dashboard_01_G10 import get_credit_decision

def test_decision_refused():
    prediction = 1
    expected = "Crédit Refusé"
    assert get_credit_decision(prediction) == expected, "Erreur dans la décision pour classe"

def test_decision_accepted():
    prediction = 0
    expected = "Crédit Accordé"
    assert get_credit_decision(prediction) == expected, "Erreur dans la décision pour classe"


# ==== Tester l'affichage des graphiques (la fonction "plot_distribution") ====
from matplotlib.figure import Figure
from Dashboard_01_G10 import plot_distribution, data_train

def test_plot_distribution_outputs_figure():
    sample_data = data_train.copy()
    sample_data = sample_data[sample_data['TARGET'].notna()]
    feature = 'DAYS_BIRTH'
    value = sample_data[feature].iloc[0]
    
    # Appelle la fonction mais redirige l'affichage matplotlib
    import matplotlib
    matplotlib.use('Agg')  # mode non-interactif
    
    try:
        plot_distribution(sample_data, feature, value, 'Test Title')
        assert True, "Erreur de la logique interne: le graphique n'est pas généré"
    except Exception:
        assert False

        

# ==== Tester l'affichage des graphiques (la fonction "univariate_categorical") ====
from matplotlib.figure import Figure
from Dashboard_01_G10 import univariate_categorical, data_train

def test_univariate_categorical_plot_runs():
    sample_data = data_train.copy()
    feature = 'CODE_GENDER'
    value = sample_data[feature].iloc[[0]]
    var="Genre"
    
    try:
        univariate_categorical(sample_data, feature, value, var)
        assert True, "Erreur de la logique interne : le graphique n'est pas généré"
    except Exception:
        assert False
