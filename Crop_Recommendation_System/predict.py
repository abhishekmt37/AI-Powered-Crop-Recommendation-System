"""
============================================================
CROP RECOMMENDATION SYSTEM
PREDICTION MODULE
============================================================

This file is responsible for:

1. Loading the trained ML model
2. Receiving agricultural input
3. Validating input
4. Predicting the best crop
5. Calculating prediction confidence
============================================================
"""


# ============================================================
# IMPORT LIBRARIES
# ============================================================

import os

import joblib

import numpy as np


# ============================================================
# IMPORT PREPROCESSING FUNCTION
# ============================================================

from utils.preprocessing import (

    prepare_input_data

)


# ============================================================
# MODEL PATH
# ============================================================

MODEL_PATH = (

    "models/crop_model.pkl"

)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_model():

    """
    Loads the trained machine learning model.

    Returns:
        Trained ML model
    """


    # Check if model exists

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(

            "Trained model not found. "

            "Please run train_model.py first."

        )


    # Load model

    model = joblib.load(

        MODEL_PATH

    )


    return model


# ============================================================
# PREDICT CROP
# ============================================================

def predict_crop(

    nitrogen,

    phosphorus,

    potassium,

    temperature,

    humidity,

    ph,

    rainfall

):

    """
    Predicts the most suitable crop.

    Parameters:

        nitrogen     : Soil Nitrogen

        phosphorus   : Soil Phosphorus

        potassium    : Soil Potassium

        temperature  : Temperature in Celsius

        humidity     : Humidity percentage

        ph           : Soil pH

        rainfall     : Rainfall in millimeters


    Returns:

        Dictionary containing:

        - predicted crop

        - confidence score

        - input values

    """


    # --------------------------------------------------------
    # PREPARE INPUT DATA
    # --------------------------------------------------------

    prepared_data = prepare_input_data(

        nitrogen,

        phosphorus,

        potassium,

        temperature,

        humidity,

        ph,

        rainfall

    )


    # --------------------------------------------------------
    # CONVERT TO NUMPY ARRAY
    # --------------------------------------------------------

    input_data = np.array(

        [prepared_data]

    )


    # --------------------------------------------------------
    # LOAD TRAINED MODEL
    # --------------------------------------------------------

    model = load_model()


    # --------------------------------------------------------
    # PREDICT CROP
    # --------------------------------------------------------

    prediction = model.predict(

        input_data

    )


    predicted_crop = prediction[0]


    # --------------------------------------------------------
    # CALCULATE CONFIDENCE
    # --------------------------------------------------------

    confidence = 0


    if hasattr(

        model,

        "predict_proba"

    ):


        probabilities = model.predict_proba(

            input_data

        )


        confidence = (

            max(probabilities[0])

            * 100

        )


    # --------------------------------------------------------
    # RETURN RESULT
    # --------------------------------------------------------

    result = {

        "crop": predicted_crop,

        "confidence": round(

            confidence,

            2

        ),

        "input": {

            "nitrogen": nitrogen,

            "phosphorus": phosphorus,

            "potassium": potassium,

            "temperature": temperature,

            "humidity": humidity,

            "ph": ph,

            "rainfall": rainfall

        }

    }


    return result


# ============================================================
# TESTING FUNCTION
# ============================================================

if __name__ == "__main__":


    print("\n")

    print("=" * 60)

    print("🌱 CROP PREDICTION TEST")

    print("=" * 60)


    # Example agricultural input

    result = predict_crop(

        nitrogen=90,

        phosphorus=42,

        potassium=43,

        temperature=20.8,

        humidity=82,

        ph=6.5,

        rainfall=202

    )


    print("\n🌾 Recommended Crop:")

    print(

        result["crop"]

    )


    print("\n🎯 AI Confidence:")

    print(

        f"{result['confidence']}%"

    )


    print("\n📊 Input Data:")

    print(

        result["input"]

    )