import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def load_data(path):
    """Load CSV or Excel data based on file extension."""
    if path.endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_excel(path)

def preprocess_features(df, target_col):
    """
    Preprocess features for modeling:
    - Separate X and y
    - Impute missing values (median)
    - Standard scale features
    - Return fitted transformers for reuse
    """
    # Separate target
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 1. Imputation
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)

    # 2. Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    # Return dataframe with column names
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

    return X_scaled, y, imputer, scaler