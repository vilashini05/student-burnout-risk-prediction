# ============================================
# 3_preprocessing.py
# ============================================

# Import required libraries
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# ============================================
# LOAD DATASET
# ============================================
df = pd.read_csv("ai_student_impact_dataset (1).csv")

print("=" * 50)
print("Dataset Loaded Successfully")
print("=" * 50)

print("Dataset Shape:", df.shape)

# ============================================
# INPUT (X) AND OUTPUT (y)
# ============================================
target = "Burnout_Risk_Level"

X = df.drop(columns=["Student_ID", target])
y = df[target]

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)

# ============================================
# TRAIN-TEST SPLIT
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain Shape:")
print(X_train.shape)
print(y_train.shape)

print("\nTest Shape:")
print(X_test.shape)
print(y_test.shape)

# ============================================
# IDENTIFY NUMERICAL COLUMNS
# ============================================
num_cols = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

print("\nNumerical Columns:")
print(num_cols)

# ============================================
# IDENTIFY CATEGORICAL COLUMNS
# ============================================
cat_cols = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nCategorical Columns:")
print(cat_cols)

# ============================================
# NUMERICAL PIPELINE
# ============================================
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

# ============================================
# CATEGORICAL PIPELINE
# ============================================
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# ============================================
# COMBINE BOTH PIPELINES
# ============================================
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

# ============================================
# APPLY PREPROCESSING
# ============================================
X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

# ============================================
# DISPLAY RESULTS
# ============================================
print("\n" + "=" * 50)
print("PREPROCESSING COMPLETED")
print("=" * 50)

print("\nOriginal Features :", X_train.shape[1])

print("Processed Features:", X_train_processed.shape[1])

print("\nProcessed Training Shape:")
print(X_train_processed.shape)

print("\nProcessed Testing Shape:")
print(X_test_processed.shape)

# ============================================
# FEATURE NAMES AFTER ENCODING
# ============================================
feature_names = preprocessor.get_feature_names_out()

print("\nEncoded Feature Names:")
for feature in feature_names:
    print(feature)

print("\nTotal Features After Encoding:", len(feature_names))

print("\nPreprocessing completed successfully!")