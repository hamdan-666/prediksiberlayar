import os
from flask import Flask, request, render_template
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from collections import Counter
import math
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

app = Flask(__name__)

file_path = os.path.join(os.path.dirname(__file__), 'Weather-for-Boating-Activities.csv')
print("Using file path:", file_path)  

try:
    data = pd.read_csv(file_path)
except FileNotFoundError as e:
    print("File not found:", e)
    raise

# Preprocess the data
label_encoders = {}
encoded_data = data.copy()

for column in data.columns:
    le = LabelEncoder()
    encoded_data[column] = le.fit_transform(data[column])
    label_encoders[column] = le

# Split features and target variable
X = encoded_data.iloc[:, :-1]
y = encoded_data.iloc[:, -1]

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a decision tree classifier
clf = DecisionTreeClassifier(class_weight='balanced', random_state=42)
clf.fit(X_train, y_train)

# Calculate accuracy on the test set
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# print(classification_report(y_test, y_pred))
# print(cm)
# train_acc = clf.score(X_train, y_train)
# test_acc = clf.score(X_test, y_test)

# print("Train Accuracy:", train_acc)
# print("Test Accuracy :", test_acc)

data_train = data.head(50)

# Fungsi untuk menghitung entropi
def entropy(target_col):
    elements, counts = np.unique(target_col, return_counts=True)
    entropy = np.sum([(-counts[i]/np.sum(counts)) * np.log2(counts[i]/np.sum(counts)) for i in range(len(elements))])
    return entropy

# Fungsi untuk menghitung gain informasi
def info_gain(data, split_attribute_name, target_name="Decision"):
    total_entropy = entropy(data[target_name])
    
    vals, counts = np.unique(data[split_attribute_name], return_counts=True)
    weighted_entropy = np.sum([(counts[i]/np.sum(counts)) * entropy(data.where(data[split_attribute_name] == vals[i]).dropna()[target_name]) for i in range(len(vals))])
    
    information_gain = total_entropy - weighted_entropy
    return information_gain

@app.route('/')
def index():
    gains = {feature: info_gain(data_train, feature, 'Decision') for feature in data.columns[:-1]}
    data_html = data_train.to_html(classes='data', header="true")
    return render_template('index.html', tables=data_html, gains=gains, accuracy=accuracy)

@app.route('/input')
def input_page():
    return render_template('input.html')

label_id = {
    "Wind Speed": "Kecepatan Angin",
    "Wave Height": "Ketinggian Gelombang",
    "Weather": "Cuaca",
    "Day of the Week": "Hari",
    "Boat Technical Condition": "Kondisi Kapal"
}

value_id = {
    "Low": "Rendah",
    "Medium": "Sedang",
    "High": "Tinggi",
    "Sunny": "Cerah",
    "Cloudy": "Berawan",
    "Rainy": "Hujan",
    "Weekday": "Hari Kerja",
    "Weekend": "Akhir Pekan",
    "Poor": "Buruk",
    "Average": "Sedang",
    "Good": "Baik"
}

decision_id = {
    "Yes": "Ya",
    "No": "Tidak"
}

@app.route('/predict', methods=['POST'])
def predict():
    raw_input = request.form.to_dict()

    display_input = {}
    for key, value in raw_input.items():
        key_id = label_id.get(key, key)
        value_idn = value_id.get(value, value)
        display_input[key_id] = value_idn
    
    # Extract input values and transform using the appropriate LabelEncoder for each column
    input_values = []
    for column in X.columns:
        value = raw_input[column]
        if value in label_encoders[column].classes_:
            encoded_value = label_encoders[column].transform([value])[0]
        else:
            return render_template('error.html', message=f"Unknown value '{value}' for column '{column}'")
        input_values.append(encoded_value)

    # Prediksi Kelas
    prediction = clf.predict([input_values])
    decision_raw = label_encoders[y.name].inverse_transform(prediction)[0]  
    decision = decision_id[decision_raw]

    # Prediksi probabilitas
    probabilities = clf.predict_proba([input_values])[0]

    # Ambil label asli target (Yes / No)
    class_labels = label_encoders[y.name].inverse_transform(clf.classes_)

    prob_dict = {
        decision_id[class_labels[i]]: round(probabilities[i] * 100, 2)
        for i in range(len(class_labels))
    }
    
    if decision == 'Tidak':
        message = "Keputusan yang disarankan: Tidak berlayar"
    else:
        message = "Keputusan yang disarankan: Berlayar"

    return render_template('hasil.html', input_data=display_input, decision=decision, message=message, probabilities=prob_dict)

if __name__ == '__main__':
    app.run()
