"""
============================================================
CROP RECOMMENDATION SYSTEM
MACHINE LEARNING MODEL TRAINING
============================================================

This file:

1. Loads the crop dataset
2. Validates the dataset
3. Separates features and target
4. Splits the data
5. Trains multiple ML models
6. Selects the best model
7. Evaluates the model
8. Saves the trained model
============================================================
"""


# ============================================================
# IMPORT LIBRARIES
# ============================================================

import os

import pandas as pd

import joblib

from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

from sklearn.metrics import classification_report


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = "crop_data.csv"

MODEL_DIRECTORY = "models"

MODEL_PATH = os.path.join(

    MODEL_DIRECTORY,

    "crop_model.pkl"

)


# ============================================================
# REQUIRED DATASET COLUMNS
# ============================================================

REQUIRED_COLUMNS = [

    "Nitrogen",

    "Phosphorus",

    "Potassium",

    "Temperature",

    "Humidity",

    "pH",

    "Rainfall",

    "Crop"

]


# ============================================================
# LOAD DATASET
# ============================================================

print("\n")

print("=" * 70)

print("🌱 CROP RECOMMENDATION AI MODEL TRAINING")

print("=" * 70)


print("\n📂 Loading dataset...")

data = pd.read_csv(DATASET_PATH)


print("✅ Dataset loaded successfully!")


# ============================================================
# DISPLAY DATASET INFORMATION
# ============================================================

print("\n📊 DATASET INFORMATION")

print("-" * 70)

print(f"Total Rows    : {data.shape[0]}")

print(f"Total Columns : {data.shape[1]}")


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

print("\n🔍 Checking dataset columns...")


missing_columns = [

    column

    for column in REQUIRED_COLUMNS

    if column not in data.columns

]


if missing_columns:

    raise ValueError(

        f"❌ Missing columns: {missing_columns}"

    )


print("✅ All required columns are available!")


# ============================================================
# CHECK MISSING VALUES
# ============================================================

print("\n🔍 Checking missing values...")


missing_values = data.isnull().sum()


if missing_values.sum() > 0:

    print("⚠️ Missing values found:")

    print(missing_values)

    print("\n🧹 Removing rows with missing values...")

    data = data.dropna()

else:

    print("✅ No missing values found!")


# ============================================================
# REMOVE DUPLICATE ROWS
# ============================================================

print("\n🔍 Checking duplicate rows...")


duplicates = data.duplicated().sum()


if duplicates > 0:

    print(

        f"⚠️ {duplicates} duplicate rows found."

    )

    data = data.drop_duplicates()

else:

    print("✅ No duplicate rows found!")


# ============================================================
# DISPLAY CROP DISTRIBUTION
# ============================================================

print("\n🌾 CROP DISTRIBUTION")

print("-" * 70)

print(data["Crop"].value_counts())


# ============================================================
# SELECT FEATURES
# ============================================================

features = [

    "Nitrogen",

    "Phosphorus",

    "Potassium",

    "Temperature",

    "Humidity",

    "pH",

    "Rainfall"

]


# ============================================================
# INPUT FEATURES
# ============================================================

X = data[features]


# ============================================================
# TARGET VARIABLE
# ============================================================

y = data["Crop"]


# ============================================================
# SPLIT DATASET
# ============================================================

print("\n✂️ Splitting dataset...")


X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)


print(

    f"Training samples : {len(X_train)}"

)


print(

    f"Testing samples  : {len(X_test)}"

)


# ============================================================
# MODEL 1: DECISION TREE
# ============================================================

print("\n🌳 Training Decision Tree model...")


decision_tree = DecisionTreeClassifier(

    criterion="entropy",

    max_depth=15,

    random_state=42

)


decision_tree.fit(

    X_train,

    y_train

)


decision_tree_predictions = decision_tree.predict(

    X_test

)


decision_tree_accuracy = accuracy_score(

    y_test,

    decision_tree_predictions

)


print(

    f"Decision Tree Accuracy: "

    f"{decision_tree_accuracy * 100:.2f}%"

)


# ============================================================
# MODEL 2: RANDOM FOREST
# ============================================================

print("\n🌲 Training Random Forest model...")


random_forest = RandomForestClassifier(

    n_estimators=100,

    max_depth=20,

    random_state=42

)


random_forest.fit(

    X_train,

    y_train

)


random_forest_predictions = random_forest.predict(

    X_test

)


random_forest_accuracy = accuracy_score(

    y_test,

    random_forest_predictions

)


print(

    f"Random Forest Accuracy: "

    f"{random_forest_accuracy * 100:.2f}%"

)


# ============================================================
# SELECT BEST MODEL
# ============================================================

print("\n🏆 Selecting best model...")


if (

    random_forest_accuracy

    >=

    decision_tree_accuracy

):

    best_model = random_forest

    best_model_name = "Random Forest"

    best_accuracy = random_forest_accuracy

else:

    best_model = decision_tree

    best_model_name = "Decision Tree"

    best_accuracy = decision_tree_accuracy


print(

    f"🏆 Best Model: {best_model_name}"

)


print(

    f"🎯 Best Accuracy: "

    f"{best_accuracy * 100:.2f}%"

)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n📋 CLASSIFICATION REPORT")

print("=" * 70)


final_predictions = best_model.predict(X_test)


print(

    classification_report(

        y_test,

        final_predictions

    )

)


# ============================================================
# CREATE MODELS DIRECTORY
# ============================================================

if not os.path.exists(MODEL_DIRECTORY):

    os.makedirs(MODEL_DIRECTORY)


# ============================================================
# SAVE MODEL
# ============================================================

print("\n💾 Saving trained model...")


joblib.dump(

    best_model,

    MODEL_PATH

)


print(

    f"✅ Model saved successfully!"

)


print(

    f"📁 Location: {MODEL_PATH}"

)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n")

print("=" * 70)

print("🎉 MODEL TRAINING COMPLETED SUCCESSFULLY!")

print("=" * 70)

print("\nNow you can run:")

print("👉 python app.py")

print("\n")