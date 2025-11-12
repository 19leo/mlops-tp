import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
import mlflow
import mlflow.sklearn
import os

# Définir le nom de l'expérience MLflow
mlflow.set_experiment("Analyse de Sentiments Twitter")

def train_model(model_name, pipeline):
    """Entraîne un modèle et log les informations avec MLflow."""
    with mlflow.start_run(run_name=model_name):
        # Charger les données
        train_df = pd.read_csv(os.path.join('data', 'train.csv'))
        test_df = pd.read_csv(os.path.join('data', 'test.csv'))

        X_train, y_train = train_df['text'].astype(str), train_df['sentiment']
        X_test, y_test = test_df['text'].astype(str), test_df['sentiment']

        # Logger les paramètres du modèle
        params = pipeline.get_params()
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("tfidf_ngram_range", params['tfidf__ngram_range'])
        mlflow.log_param("tfidf_max_features", params['tfidf__max_features'])
        if model_name == 'LogisticRegression':
            mlflow.log_param("clf_max_iter", params['clf__max_iter'])

        # Entraînement
        print(f"Entraînement du modèle {model_name}...")
        pipeline.fit(X_train, y_train)
        print("Entraînement terminé.")

        # 🔹 Évaluation sur les données de test
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')

        # 🔹 Log des métriques
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score_weighted", f1)

        # 🔹 Logger le modèle comme artefact
        mlflow.sklearn.log_model(pipeline, f"{model_name}_pipeline")

        print(f"Modèle {model_name} loggé avec accuracy={acc:.3f}, f1={f1:.3f}.")


if __name__ == "__main__":
    # Pipeline pour la Régression Logistique
    lr_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ('clf', LogisticRegression(max_iter=200))
    ])
    train_model('LogisticRegression', lr_pipeline)

    # Pipeline pour Naive Bayes
    nb_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ('clf', MultinomialNB())
    ])
    train_model('NaiveBayes', nb_pipeline)
