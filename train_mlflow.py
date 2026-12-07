# ===== 1. Importer les bibliothèques =====

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ===== 2. Configuration MLflow =====

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("churn-prediction")

# ===== 3. Préparer les données =====

df = pd.read_csv("churn_data.csv")

df["abonnement"] = df["abonnement"].map({
    "Basique": 0,
    "Standard": 1,
    "Premium": 2
})

y = df["churn"]

# ===== 4. Fonction de lancement d'un essai =====

def lancer_essai(nom, n_estimators, max_depth, colonnes):

    X_train, X_test, y_train, y_test = train_test_split(
        df[colonnes],
        y,
        test_size=0.2,
        random_state=42
    )

    with mlflow.start_run(run_name=nom):

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        # Paramètres
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("features", ",".join(colonnes))

        # Métriques
        acc = accuracy_score(y_test, pred)
        precision = precision_score(
            y_test,
            pred,
            zero_division=0
        )
        recall = recall_score(
            y_test,
            pred,
            zero_division=0
        )
        f1 = f1_score(
            y_test,
            pred,
            zero_division=0
        )

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1", f1)

        # Sauvegarde du modèle
        mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="cloudpickle"
        )

        print(
            f"{nom} -> accuracy : {acc:.3f} | f1 : {f1:.3f}"
        )

# ===== 5. Les 3 essais =====

toutes = [
    "age",
    "salaire",
    "abonnement",
    "anciennete",
    "consommation"
]

sans_salaire = [
    "age",
    "abonnement",
    "anciennete",
    "consommation"
]

lancer_essai("essai-1", 100, 5, toutes)
lancer_essai("essai-2", 50, 3, toutes)
lancer_essai("essai-3", 100, 5, sans_salaire)
