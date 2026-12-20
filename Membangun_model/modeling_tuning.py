import os
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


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
    mlflow.set_experiment("Student_Performance_Tuning")

    X_train, X_test, y_train, y_test = load_data(base_dir)

    input_example = X_train[:5]

    param_grid = {
        "n_estimators": [50, 100, 150],
        "max_depth": [10, 20, 25],
        "min_samples_split": [2, 5],
    }

    with mlflow.start_run(run_name="rf_gridsearch"):
        base_model = RandomForestRegressor(random_state=42)
        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=3,
            scoring="r2",
            n_jobs=-1,
        )
        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_

        y_pred = best_model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        # Manual logging
        mlflow.log_params(best_params)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2_score", r2)
        mlflow.sklearn.log_model(best_model, 
                                 artifact_path="model", 
                                 input_example=input_example)

        print(f"Best Params: {best_params}")
        print(f"MAE: {mae:.2f} | RMSE: {rmse:.2f} | R2: {r2:.2f}")


if __name__ == "__main__":
    run_model()