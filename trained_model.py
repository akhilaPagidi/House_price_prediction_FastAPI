from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib

housing = fetch_california_housing(as_frame=True)

# Load the dataset as a pandas DataFrame
df = housing.frame

# Display the first 5 rows and dataset info
# print(df.head())

X, y = housing.data, housing.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a pipeline with a scaler and a knn model
model= Pipeline([
    ('scaler', StandardScaler()),
    ('regressor', KNeighborsRegressor(n_neighbors=5, p=1,weights='distance'))
])

# Fit the pipeline on the training data
model.fit(X_train, y_train)

# Make predictions on the test data
y_pred = model.predict(X_test)

# Calculate the mean squared error and R-squared score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R-Squared Score: {r2}")

# Save the trained model to a file
joblib.dump(model, 'trained_model_housing.joblib')
print('SUCCESSFULLY SAVED THE MODEL')


