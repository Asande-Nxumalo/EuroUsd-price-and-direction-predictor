
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


def train_direction_model():

    # Load prepared dataset
    file_path = Path("data/eurusd_h4_features.csv")

    if not file_path.exists():
        raise FileNotFoundError(
            "Run build_dataset.py first."
        )

    data = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    data = data.sort_index()

    # Define prediction target
    target = "target_direction"

    # Exclude all future information
    excluded = [
        "target_direction",
        "target_price",
        "target_return"
    ]

    features = [
        col for col in data.select_dtypes(
            include=[np.number]
        ).columns
        if col not in excluded
    ]

    data = data.replace(
        [np.inf, -np.inf], np.nan
    )

    data = data.dropna(
        subset=features + [target]
    )

    X = data[features]
    y = data[target].astype(int)

    if y.nunique() < 2:
        raise ValueError(
            "The dataset must contain both UP and DOWN observations."
        )

    # Chronological data splitting
    n = len(data)

    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_val = X.iloc[train_end:validation_end]
    y_val = y.iloc[train_end:validation_end]

    X_test = X.iloc[validation_end:]
    y_test = y.iloc[validation_end:]

    if y_train.nunique() < 2:
        raise ValueError("Training data needs both classes.")

    # Define candidate models
    models = {

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000,
                class_weight="balanced"
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    }

    # Train and compare using validation data
    best_name = None
    best_score = -np.inf

    for name, model in models.items():

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)[:, 1]

        if y_val.nunique() == 2:
            score = roc_auc_score(
                y_val, probabilities
            )
        else:
            predictions = (
                probabilities >= 0.5
            ).astype(int)

            score = balanced_accuracy_score(
                y_val, predictions
            )

        print(name, "Validation score:", round(score, 4))

        if score > best_score:
            best_score = score
            best_name = name

    # Retrain selected model on training + validation
    X_development = pd.concat([X_train, X_val])
    y_development = pd.concat([y_train, y_val])

    best_model = models[best_name]

    best_model.fit(X_development, y_development)

    # Final evaluation on unseen test data
    test_probabilities = best_model.predict_proba(
        X_test
    )[:, 1]

    test_predictions = (
        test_probabilities >= 0.5
    ).astype(int)

    print("\nSELECTED MODEL:", best_name)

    print(
        "Test accuracy:",
        round(accuracy_score(y_test, test_predictions), 4)
    )

    print(
        "Balanced accuracy:",
        round(balanced_accuracy_score(y_test, test_predictions), 4)
    )

    if y_test.nunique() == 2:
        print(
            "Test ROC-AUC:",
            round(roc_auc_score(y_test, test_probabilities), 4)
        )

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, test_predictions))

    # Majority-class benchmark
    majority_class = y_train.value_counts().idxmax()

    baseline_predictions = np.full(
        len(y_test), majority_class
    )

    print(
        "Majority baseline accuracy:",
        round(
            accuracy_score(y_test, baseline_predictions),
            4
        )
    )

    # Save trained model
    output_dir = Path("models")
    output_dir.mkdir(exist_ok=True)

    joblib.dump(
        {
            "model": best_model,
            "features": features,
            "model_name": best_name
        },
        output_dir / "eurusd_direction_model.pkl"
    )

    print("\nModel saved successfully.")


if __name__ == "__main__":
    train_direction_model()
