from flask import Flask, render_template, request
import joblib
import numpy as np
import os


# ============================================================
# CREATE FLASK APPLICATION
# ============================================================

app = Flask(__name__)


# ============================================================
# LOAD TRAINED MACHINE LEARNING MODEL
# ============================================================

MODEL_PATH = "models/crop_model.pkl"

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None


# ============================================================
# CROP INFORMATION
# ============================================================

crop_info = {

    "Rice": {
        "emoji": "🌾",
        "description": "Rice grows best in warm, humid conditions with high rainfall.",
        "soil": "Clay or loamy soil",
        "season": "Monsoon"
    },

    "Wheat": {
        "emoji": "🌾",
        "description": "Wheat prefers cool weather and moderate rainfall.",
        "soil": "Loamy soil",
        "season": "Winter"
    },

    "Maize": {
        "emoji": "🌽",
        "description": "Maize grows well in warm weather with fertile soil.",
        "soil": "Well-drained loamy soil",
        "season": "Summer / Monsoon"
    },

    "Cotton": {
        "emoji": "☁️",
        "description": "Cotton requires warm temperatures and a long frost-free season.",
        "soil": "Black soil",
        "season": "Summer"
    },

    "Sugarcane": {
        "emoji": "🎋",
        "description": "Sugarcane requires warm temperatures and plenty of water.",
        "soil": "Deep fertile loamy soil",
        "season": "Year-round"
    },

    "Barley": {
        "emoji": "🌾",
        "description": "Barley grows well in cool and relatively dry climates.",
        "soil": "Loamy soil",
        "season": "Winter"
    },

    "Soybean": {
        "emoji": "🫘",
        "description": "Soybean grows well in warm climates with good soil drainage.",
        "soil": "Loamy soil",
        "season": "Monsoon"
    },

    "Groundnut": {
        "emoji": "🥜",
        "description": "Groundnut grows best in loose, sandy and well-drained soil.",
        "soil": "Sandy loam",
        "season": "Summer"
    },

    "Tomato": {
        "emoji": "🍅",
        "description": "Tomatoes grow best in moderate temperatures and fertile soil.",
        "soil": "Well-drained fertile soil",
        "season": "Winter"
    },

    "Potato": {
        "emoji": "🥔",
        "description": "Potatoes prefer cool climates and loose soil.",
        "soil": "Sandy loam",
        "season": "Winter"
    },

    "Onion": {
        "emoji": "🧅",
        "description": "Onions grow well in fertile, well-drained soil.",
        "soil": "Sandy loam",
        "season": "Winter"
    },

    "Banana": {
        "emoji": "🍌",
        "description": "Bananas require tropical weather, warmth and high humidity.",
        "soil": "Rich loamy soil",
        "season": "Year-round"
    },

    "Mango": {
        "emoji": "🥭",
        "description": "Mango grows best in warm climates with moderate rainfall.",
        "soil": "Deep well-drained soil",
        "season": "Summer"
    },

    "Chickpea": {
        "emoji": "🫘",
        "description": "Chickpeas grow well in cool and dry conditions.",
        "soil": "Well-drained loamy soil",
        "season": "Winter"
    },

    "Millets": {
        "emoji": "🌾",
        "description": "Millets are highly drought-resistant and require less water.",
        "soil": "Sandy or loamy soil",
        "season": "Summer"
    }
}


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html",
        crops=crop_info.keys()
    )


# ============================================================
# CROP PREDICTION
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # ----------------------------------------------------
        # GET VALUES FROM HTML FORM
        # ----------------------------------------------------

        nitrogen = float(request.form["nitrogen"])

        phosphorus = float(request.form["phosphorus"])

        potassium = float(request.form["potassium"])

        temperature = float(request.form["temperature"])

        humidity = float(request.form["humidity"])

        ph = float(request.form["ph"])

        rainfall = float(request.form["rainfall"])


        # ----------------------------------------------------
        # CREATE INPUT ARRAY
        # ----------------------------------------------------

        input_data = np.array([[
            nitrogen,
            phosphorus,
            potassium,
            temperature,
            humidity,
            ph,
            rainfall
        ]])


        # ----------------------------------------------------
        # CHECK MODEL
        # ----------------------------------------------------

        if model is None:

            return "Model not found. Please run train_model.py first."


        # ----------------------------------------------------
        # PREDICT CROP
        # ----------------------------------------------------

        predicted_crop = model.predict(input_data)[0]


        # ----------------------------------------------------
        # CALCULATE CONFIDENCE
        # ----------------------------------------------------

        confidence = 0

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)

            confidence = max(probabilities[0]) * 100


        # ----------------------------------------------------
        # GET CROP INFORMATION
        # ----------------------------------------------------

        information = crop_info.get(
            predicted_crop,
            {
                "emoji": "🌱",
                "description": "This crop is suitable for the given conditions.",
                "soil": "Suitable agricultural soil",
                "season": "Depends on region"
            }
        )


        # ----------------------------------------------------
        # SEND RESULT TO RESULT PAGE
        # ----------------------------------------------------

        return render_template(

            "result.html",

            crop=predicted_crop,

            emoji=information["emoji"],

            description=information["description"],

            soil=information["soil"],

            season=information["season"],

            confidence=round(confidence, 2),

            nitrogen=nitrogen,

            phosphorus=phosphorus,

            potassium=potassium,

            temperature=temperature,

            humidity=humidity,

            ph=ph,

            rainfall=rainfall

        )


    except Exception as error:

        return render_template(

            "result.html",

            crop="Prediction Error",

            emoji="⚠️",

            description=f"Something went wrong: {error}",

            soil="N/A",

            season="N/A",

            confidence=0

        )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(

        debug=True,

        host="127.0.0.1",

        port=5000

    )