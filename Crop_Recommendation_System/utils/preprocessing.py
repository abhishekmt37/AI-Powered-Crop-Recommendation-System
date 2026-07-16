"""
============================================================
CROP RECOMMENDATION SYSTEM
DATA PREPROCESSING MODULE
============================================================

This file is responsible for:

1. Validating user input
2. Checking allowed value ranges
3. Preparing data for the ML model
4. Returning clean input data
============================================================
"""


# ============================================================
# ALLOWED VALUE RANGES
# ============================================================

FEATURE_RANGES = {

    "Nitrogen": {
        "min": 0,
        "max": 140
    },

    "Phosphorus": {
        "min": 0,
        "max": 145
    },

    "Potassium": {
        "min": 0,
        "max": 205
    },

    "Temperature": {
        "min": 0,
        "max": 50
    },

    "Humidity": {
        "min": 0,
        "max": 100
    },

    "pH": {
        "min": 0,
        "max": 14
    },

    "Rainfall": {
        "min": 0,
        "max": 500
    }

}


# ============================================================
# VALIDATE SINGLE VALUE
# ============================================================

def validate_value(feature_name, value):

    """
    Validates one agricultural feature.

    Example:

    validate_value("Nitrogen", 90)

    Returns:

    True
    """

    # Check whether feature exists

    if feature_name not in FEATURE_RANGES:

        raise ValueError(
            f"Unknown feature: {feature_name}"
        )


    # Get minimum value

    minimum = FEATURE_RANGES[feature_name]["min"]


    # Get maximum value

    maximum = FEATURE_RANGES[feature_name]["max"]


    # Check range

    if value < minimum or value > maximum:

        raise ValueError(

            f"{feature_name} must be between "
            f"{minimum} and {maximum}"

        )


    return True


# ============================================================
# VALIDATE ALL CROP INPUTS
# ============================================================

def validate_crop_input(

    nitrogen,

    phosphorus,

    potassium,

    temperature,

    humidity,

    ph,

    rainfall

):

    """
    Validates all crop prediction inputs.
    """


    # Store all values

    input_values = {

        "Nitrogen": nitrogen,

        "Phosphorus": phosphorus,

        "Potassium": potassium,

        "Temperature": temperature,

        "Humidity": humidity,

        "pH": ph,

        "Rainfall": rainfall

    }


    # Validate every feature

    for feature_name, value in input_values.items():


        # Check numeric value

        if not isinstance(value, (int, float)):

            raise ValueError(

                f"{feature_name} must be a number"

            )


        # Validate range

        validate_value(

            feature_name,

            value

        )


    return True


# ============================================================
# PREPARE DATA FOR MACHINE LEARNING MODEL
# ============================================================

def prepare_input_data(

    nitrogen,

    phosphorus,

    potassium,

    temperature,

    humidity,

    ph,

    rainfall

):

    """
    Creates a clean list of input features
    in the exact order required by the ML model.
    """


    # Validate input first

    validate_crop_input(

        nitrogen,

        phosphorus,

        potassium,

        temperature,

        humidity,

        ph,

        rainfall

    )


    # Create feature list

    prepared_data = [

        nitrogen,

        phosphorus,

        potassium,

        temperature,

        humidity,

        ph,

        rainfall

    ]


    # Return prepared data

    return prepared_data


# ============================================================
# FORMAT INPUT DATA FOR DISPLAY
# ============================================================

def format_input_data(

    nitrogen,

    phosphorus,

    potassium,

    temperature,

    humidity,

    ph,

    rainfall

):

    """
    Creates a dictionary for displaying
    user input on the result page.
    """


    return {

        "Nitrogen": f"{nitrogen} mg/kg",

        "Phosphorus": f"{phosphorus} mg/kg",

        "Potassium": f"{potassium} mg/kg",

        "Temperature": f"{temperature} °C",

        "Humidity": f"{humidity} %",

        "pH": f"{ph}",

        "Rainfall": f"{rainfall} mm"

    }