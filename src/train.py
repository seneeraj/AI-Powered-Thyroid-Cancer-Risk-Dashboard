import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from preprocess import load_data, preprocess


def train_model():
    # Load and preprocess
    df = load_data('data/thyroid.csv')
    X, y = preprocess(df)

    # Handle imbalance
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42
    )

    # Optimized XGBoost (SMALL + POWERFUL)
    model = XGBClassifier(
        n_estimators=100,        # keep small
        max_depth=4,             # shallow trees
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42
    )

    # Train
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)

    print("📊 Classification Report:\n", classification_report(y_test, y_pred))
    print("📊 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # Save model (compressed)
    joblib.dump(model, 'models/model.pkl', compress=3)

    print("✅ Model saved successfully!")


if __name__ == '__main__':
    train_model()