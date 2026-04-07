import pandas as pd


def load_data(path):
    return pd.read_csv(path)


def preprocess(df):
    # Drop missing values
    df = df.dropna()

    # Clean string values (important)
    df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)

    # Encode Gender
    df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

    # Encode Diagnosis (Target)
    df['Diagnosis'] = df['Diagnosis'].map({'Benign': 0, 'Malignant': 1})

    # Binary encoding
    binary_cols = [
        'Family_History', 'Radiation_Exposure',
        'Iodine_Deficiency', 'Smoking',
        'Obesity', 'Diabetes'
    ]

    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})

    # Feature selection
    features = [
        'Age',
        'Gender',
        'TSH_Level',
        'T3_Level',
        'T4_Level',
        'Nodule_Size',
        'Radiation_Exposure',
        'Family_History',
        'Smoking',
        'Obesity',
        'Diabetes',
        'Iodine_Deficiency'
    ]

    # Final dataset
    X = df[features]
    y = df['Diagnosis']

    return X, y
    
    print(X.head())