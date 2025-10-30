# road_accident_severity.py
# Linear Regression Model to Analyze Road Accident Severity

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# -------------------------------
# STEP 1: Create a sample dataset
# -------------------------------
data = pd.DataFrame({
    'Vehicle_Speed': [40, 60, 80, 100, 120, 50, 70, 90, 110, 130],
    'Driver_Age': [25, 45, 35, 22, 30, 40, 50, 28, 33, 38],
    'Weather_Condition': [1, 2, 1, 3, 2, 1, 3, 1, 2, 3],   # 1=Clear, 2=Rainy, 3=Foggy
    'Road_Surface': [1, 2, 1, 2, 1, 2, 2, 1, 1, 2],        # 1=Dry, 2=Wet
    'Light_Condition': [1, 2, 1, 1, 2, 1, 2, 1, 1, 2],     # 1=Day, 2=Night
    'Accident_Severity': [1, 2, 2, 3, 3, 2, 3, 2, 3, 3]
})

# -------------------------------
# STEP 2: Define X and y
# -------------------------------
X = data[['Vehicle_Speed', 'Driver_Age', 'Weather_Condition', 'Road_Surface', 'Light_Condition']]
y = data['Accident_Severity']

# -------------------------------
# STEP 3: Split into training and test sets
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# STEP 4: Train the model
# -------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -------------------------------
# STEP 5: Save the trained model
# -------------------------------
joblib.dump(model, 'road_accident_severity_model.pkl')
print("Model saved successfully as 'road_accident_severity_model.pkl'")

# -------------------------------
# STEP 6: Test with hypothetical data
# -------------------------------
sample_input = pd.DataFrame({
    'Vehicle_Speed': [95],
    'Driver_Age': [29],
    'Weather_Condition': [2],
    'Road_Surface': [2],
    'Light_Condition': [1]
})

predicted_severity = model.predict(sample_input)
print("\n--- Accident Severity Prediction ---")
print(sample_input)
print("Predicted Severity Level:", round(predicted_severity[0], 2))

# -------------------------------
# STEP 7: Optional – display model info
# -------------------------------
print("\nModel Coefficients:", model.coef_)
print("Model Intercept:", model.intercept_)
