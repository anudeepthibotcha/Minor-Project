import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# Load dataset
data = pd.read_csv("electricity.csv")

print("Dataset Loaded Successfully")
print("Total Records:", len(data))
print("\nFirst 5 Records:")
print(data.head())


# Features and target
X = data[[
    "Month",
    "Temperature",
    "Humidity",
    "Family_Members",
    "Appliances",
    "AC_Count",
    "Refrigerator_Count",
    "TV_Count",
    "Washing_Machine_Count",
    "Motor_Pump_Count",
    "Previous_Units"
]]

y = data["Electricity_Bill"]


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# Train Multiple Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)


# Model evaluation
y_pred = model.predict(X_test)

print("\nModel Evaluation")
print("----------------")
print("Mean Absolute Error:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 2))


# User input
print("\n===== Electricity Bill Forecaster =====")

month = int(input("Enter Month (1-12): "))
temperature = float(input("Enter Temperature: "))
humidity = float(input("Enter Humidity: "))
family_members = int(input("Enter Number of Family Members: "))
appliances = int(input("Enter Total Number of Appliances: "))
ac_count = int(input("Enter Number of ACs: "))
refrigerator_count = int(input("Enter Number of Refrigerators: "))
tv_count = int(input("Enter Number of TVs: "))
washing_machine_count = int(input("Enter Number of Washing Machines: "))
motor_pump_count = int(input("Enter Number of Motor Pumps: "))
previous_units = float(input("Enter Previous Month Units: "))


# Create user input dataframe
user_data = pd.DataFrame({
    "Month": [month],
    "Temperature": [temperature],
    "Humidity": [humidity],
    "Family_Members": [family_members],
    "Appliances": [appliances],
    "AC_Count": [ac_count],
    "Refrigerator_Count": [refrigerator_count],
    "TV_Count": [tv_count],
    "Washing_Machine_Count": [washing_machine_count],
    "Motor_Pump_Count": [motor_pump_count],
    "Previous_Units": [previous_units]
})


# Prediction
predicted_bill = model.predict(user_data)[0]

print("\n===== Prediction Result =====")
print("Predicted Electricity Bill: ₹", round(predicted_bill, 2))
