from flask import Flask, render_template, request
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)

# Load dataset
df = pd.read_csv("https://raw.githubusercontent.com/Gaurav123183/DataSets/refs/heads/main/fitness_dataset.csv")

# Encode gender
df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

# Features & Label
features = df[['Age', 'Gender', 'Height_cm', 'Weight_kg', 'BMI']]
label = df['Fitness_Status']

# Train model
model = DecisionTreeClassifier()
model.fit(features, label)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    age = int(request.form['age'])
    gender = request.form['gender']
    height = float(request.form['height'])
    weight = float(request.form['weight'])

    # Encode gender
    gender = 0 if gender.lower() == "male" else 1

    # Calculate BMI
    bmi = round(weight / ((height / 100) ** 2), 2)

    # Create new input data for prediction
    newdata = pd.DataFrame([{
        'Age': age,
        'Gender': gender,
        'Height_cm': height,
        'Weight_kg': weight,
        'BMI': bmi
    }])

    result = model.predict(newdata)[0]

    return render_template('index.html', prediction=result, bmi=bmi)

if __name__ == '__main__':
    app.run(debug=True)
