# 1. Importing Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 2. Loading Dataset
df = pd.read_csv("temperature.csv")

# 3. Data Preprocessing
df = df.dropna()

X = df[['Data.Temperature.Max Temp',
        'Data.Temperature.Min Temp',
        'Data.Precipitation',
        'Data.Wind.Speed']]

y = df['Data.Temperature.Avg Temp']

# 4. Train and Test Splitting
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 5. Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Testing and Evaluation
y_pred = model.predict(X_test)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# 7. Prediction
new_data = pd.DataFrame([{
    'Data.Temperature.Max Temp': 46,
    'Data.Temperature.Min Temp': 32,
    'Data.Precipitation': 0.0,
    'Data.Wind.Speed': 4.33}])
prediction = model.predict(new_data)
print("Predicted Average Temperature:", prediction[0], "°F")
