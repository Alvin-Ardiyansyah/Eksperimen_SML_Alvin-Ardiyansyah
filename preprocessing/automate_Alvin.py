import pandas as pd
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent   # folder preprocessing/
ROOT_DIR = BASE_DIR.parent                   # root repo

def load_and_clean(csv_data):
    df = pd.read_csv(csv_data)
    drop_cols = ['Sleep_Hours', 'Internet_Access', 'Distance_from_Home', 'Gender', 'Physical_Activity']
    return df.drop(columns=drop_cols)

def preprocess(numeric_cols, category_cols):
    num_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder())
    ])

    return ColumnTransformer(
        transformers=[
            ('num', num_pipeline, numeric_cols),
            ('cat', cat_pipeline, category_cols)
        ]
    )

def run_preprocess(csv_path):
    df = load_and_clean(csv_path)

    X = df.drop(columns="Exam_Score")
    y = df["Exam_Score"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)

    numeric_cols = X_train.select_dtypes(include='number').columns
    category_cols = X_train.select_dtypes(include='object').columns

    preprocessor = preprocess(numeric_cols, category_cols)
    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    feature_names = list(numeric_cols) + list(category_cols)

    train_final = pd.DataFrame(X_train, columns=feature_names)
    train_final["Exam_Score"] = y_train.values

    test_final = pd.DataFrame(X_test, columns=feature_names)
    test_final["Exam_Score"] = y_test.values

    print(X_train)
    train_final.to_csv(BASE_DIR / "train_preprocessing.csv", index=False)
    test_final.to_csv(BASE_DIR / "test_preprocessing.csv", index=False)

if __name__ == "__main__":
    run_preprocess(
        csv_path=ROOT_DIR / "StudentPerformanceFactors_raw.csv",
    )
    

