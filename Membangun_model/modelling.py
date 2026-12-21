import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import mlflow
import mlflow
import os

def load_data(data_dir):
    train_df = pd.read_csv(os.path.join(data_dir, "train_preprocessing.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test_preprocessing.csv"))

    X_train = train_df.drop(columns=["Exam_Score"])
    y_train = train_df["Exam_Score"]
    X_test = test_df.drop(columns=["Exam_Score"])
    y_test = test_df["Exam_Score"]
    return X_train, X_test, y_train, y_test

def run_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Student_Performance")

    X_train, X_test, y_train, y_test = load_data(base_dir)

    mlflow.sklearn.autolog()

    with mlflow.start_run(run_name="rf_baseline"):
        model = RandomForestRegressor(n_estimators=100, max_depth=20, random_state=42)
        model.fit(X_train, y_train)
        score = model.score(X_test, y_test)
        mlflow.log_metric("r2_score_test", score)
        print(f"R2 Score (Test): {score:.2f}")

if __name__ == "__main__":
    run_model()