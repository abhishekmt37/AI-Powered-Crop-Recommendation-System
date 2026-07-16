# 🌱 AI FARM LAB

## AI-Powered Crop Recommendation System

An intelligent machine learning web application that recommends the most suitable crop based on soil nutrients and environmental conditions.

The system analyzes:

* Nitrogen
* Phosphorus
* Potassium
* Temperature
* Humidity
* Soil pH
* Rainfall

and uses a trained Machine Learning model to recommend a suitable crop.

---

# 🚀 Project Overview

Choosing the correct crop is an important decision for farmers.

Different crops require different:

* Soil nutrients
* Temperature
* Humidity
* pH levels
* Rainfall conditions

This project solves this real-world problem using Artificial Intelligence and Machine Learning.

The user enters the conditions of their land, and the AI model analyzes the input and provides a crop recommendation.

---

# 🎯 Real-World Problem

Farmers may face difficulty deciding:

> "Which crop is best for my land?"

Traditional crop selection can depend on:

* Experience
* Weather conditions
* Soil conditions
* Local knowledge

This application provides a data-driven recommendation using Machine Learning.

---

# 🧠 How the AI System Works

```text
User
  │
  ▼
Enter Soil and Climate Data
  │
  ▼
Flask Web Application
  │
  ▼
Input Validation
  │
  ▼
Machine Learning Model
  │
  ▼
Crop Prediction
  │
  ▼
Result Page
  │
  ▼
Recommended Crop
```

---

# 🛠️ Technologies Used

## Programming Language

```text
Python
```

## Machine Learning

```text
Scikit-learn
```

## Backend

```text
Flask
```

## Data Processing

```text
Pandas
NumPy
```

## Model Saving

```text
Joblib
```

## Frontend

```text
HTML5
CSS3
JavaScript
```

---

# 📁 Project Structure

```text
Crop_Recommendation_System/
│
├── app.py
│
├── train_model.py
│
├── predict.py
│
├── requirements.txt
│
├── README.md
│
├── crop_data.csv
│
├── models/
│   │
│   └── crop_model.pkl
│
├── templates/
│   │
│   ├── index.html
│   │
│   └── result.html
│
├── static/
│   │
│   ├── css/
│   │   │
│   │   └── style.css
│   │
│   └── images/
│
└── utils/
    │
    └── preprocessing.py
```

---

# 📊 Dataset Features

The dataset contains the following features:

| Feature     | Description             |
| ----------- | ----------------------- |
| N           | Nitrogen level          |
| P           | Phosphorus level        |
| K           | Potassium level         |
| temperature | Temperature in Celsius  |
| humidity    | Humidity percentage     |
| ph          | Soil pH value           |
| rainfall    | Rainfall in millimeters |
| label       | Recommended crop        |

---

# 🌾 Supported Crop Categories

The model can recommend crops such as:

```text
Rice
Maize
Chickpea
Kidney Beans
Pigeon Peas
Moth Beans
Mung Bean
Black Gram
Lentil
Pomegranate
Banana
Mango
Grapes
Watermelon
Muskmelon
Apple
Orange
Papaya
Coconut
Cotton
Jute
Coffee
```

---

# ⚙️ Installation

## Step 1: Clone or Download the Project

Download the project to your computer.

Then open the project folder in:

```text
VS Code
```

or

```text
Command Prompt
```

---

## Step 2: Open the Project Folder

```bash
cd Crop_Recommendation_System
```

---

## Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

---

## Step 4: Activate the Virtual Environment

### Windows

```bash
venv\Scripts\activate
```

### macOS/Linux

```bash
source venv/bin/activate
```

---

## Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

---

# 🤖 Train the Machine Learning Model

Run:

```bash
python train_model.py
```

The training process will:

```text
1. Load the dataset
2. Separate features and target
3. Split the data
4. Train the model
5. Test the model
6. Calculate accuracy
7. Save the model
```

The trained model will be saved here:

```text
models/crop_model.pkl
```

---

# 🔮 Test Prediction

Run:

```bash
python predict.py
```

The prediction script will accept values such as:

```text
Nitrogen: 90
Phosphorus: 42
Potassium: 43
Temperature: 25
Humidity: 80
pH: 6.5
Rainfall: 200
```

Then the model will generate a prediction:

```text
Recommended Crop: Rice
```

---

# 🌐 Run the Flask Application

Start the web application:

```bash
python app.py
```

You should see:

```text
Running on http://127.0.0.1:5000
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

# 🖥️ Application Workflow

## Step 1: Open the Website

The user sees the AI Farm Lab interface.

---

## Step 2: Enter Land Information

The user enters:

```text
Nitrogen
Phosphorus
Potassium
Temperature
Humidity
Soil pH
Rainfall
```

---

## Step 3: Submit the Form

The user clicks:

```text
ANALYZE MY LAND
```

---

## Step 4: Flask Receives the Data

The Flask backend receives the form values.

Example:

```python
nitrogen = request.form["nitrogen"]
```

---

## Step 5: Data Conversion

The input is converted from text to numbers:

```python
nitrogen = float(request.form["nitrogen"])
```

---

## Step 6: Machine Learning Prediction

The input is sent to the trained model:

```python
prediction = model.predict(input_data)
```

---

## Step 7: Result

The model recommends the crop:

```text
🌾 Recommended Crop: Rice
```

---

# 🧠 Machine Learning Pipeline

```text
Dataset
   │
   ▼
Data Cleaning
   │
   ▼
Feature Selection
   │
   ▼
Train-Test Split
   │
   ▼
Model Training
   │
   ▼
Model Evaluation
   │
   ▼
Save Model
   │
   ▼
Flask Integration
   │
   ▼
Prediction
```

---

# 🌲 Machine Learning Model

The system uses a classification model.

The model learns the relationship between:

```text
Soil + Climate Conditions
```

and:

```text
Suitable Crop
```

Example:

```text
N = 90
P = 42
K = 43
Temperature = 25°C
Humidity = 80%
pH = 6.5
Rainfall = 200mm
```

The model learns patterns from the dataset and produces:

```text
Rice
```

---

# 🎨 UI Features

The application includes:

* Futuristic dark theme
* Glassmorphism design
* Animated background
* AI system status
* Horizontal input form
* Quick environment presets
* Responsive design
* Animated recommendation page
* Confidence score
* Soil analysis cards
* AI insight section

---

# 💡 Quick Presets

The application includes sample environments:

```text
🌾 Rice Field
🌾 Wheat Field
🌽 Maize Farm
☁️ Cotton Field
🌵 Dry Land
```

When the user selects a preset, the form automatically fills example values.

---

# 🔒 Data Privacy

The application processes the input through the local machine learning model.

No personal user data is required.

---

# ⚠️ Important Disclaimer

This project is designed for educational and decision-support purposes.

Actual farming decisions should also consider:

* Professional soil testing
* Local weather conditions
* Regional climate
* Water availability
* Agricultural expert advice

---

# 🎤 Interview Explanation

## Question: Explain your project.

### Answer:

> I developed an AI-powered Crop Recommendation System using Python, Flask, and Machine Learning. The system accepts soil and environmental parameters such as nitrogen, phosphorus, potassium, temperature, humidity, soil pH, and rainfall. These features are passed to a trained classification model, which analyzes patterns learned from agricultural data and recommends the most suitable crop. I integrated the trained model with a Flask web application and designed a responsive user interface using HTML, CSS, and JavaScript. The project demonstrates the complete machine learning lifecycle from data preprocessing and model training to deployment and real-time prediction.

---

# 🔮 Future Improvements

Future versions can include:

* Live weather API
* GPS-based location detection
* Soil image analysis
* Plant disease detection
* Fertilizer recommendation
* Multilingual support
* Voice-based farmer assistant
* Mobile application
* Deep Learning model
* IoT soil sensors

---

# 👨‍💻 Author

## Abhishek

AI & Machine Learning Project

---

# ⭐ Project Goal

> Helping farmers make smarter crop decisions using Artificial Intelligence and Machine Learning.

---
