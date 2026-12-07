# Importation des bibliothèques
import pandas as pd
import numpy as np

# Fixer la graine aléatoire pour obtenir les mêmes résultats à chaque exécution
np.random.seed(42)

# Nombre de clients fictifs
n = 500

# Création des données
data = pd.DataFrame({
    "age": np.random.randint(18, 70, n),                  # âge entre 18 et 69 ans
    "salaire": np.random.randint(1200, 8000, n),         # salaire mensuel
    "abonnement": np.random.choice(
        ["Basique", "Standard", "Premium"], n
    ),                                                   # type d'abonnement
    "anciennete": np.random.randint(0, 15, n),           # ancienneté en années
    "consommation": np.random.randint(0, 100, n)         # score d'utilisation
})

# Création de la variable cible (target)
# Un client est considéré à risque de départ s'il est peu actif
# et qu'il est récent
data["churn"] = (
    (data["consommation"] < 30) &
    (data["anciennete"] < 2)
).astype(int)

# Sauvegarde du dataset dans un fichier CSV
data.to_csv("churn_data.csv", index=False)

# Affichage des 5 premières lignes
print("Aperçu des données :")
print(data.head())

# Affichage d'informations générales
print("\nInformations sur le dataset :")
print(data.info())

# Statistiques descriptives
print("\nStatistiques descriptives :")
print(data.describe())

# Taux de churn
print(f"\nTaux de churn : {data['churn'].mean():.1%}")