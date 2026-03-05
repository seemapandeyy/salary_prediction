import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
try:
	data = pd.read_csv("dataset.csv")
except Exception as e:
	print(f"Error loading dataset: {e}")
	exit(1)

try:
	X = data[['experience', 'education_level', 'age']]
	y = data['salary']
except Exception as e:
	print(f"Error extracting features/target: {e}")
	exit(1)

try:
	model = LinearRegression()
	model.fit(X, y)
except Exception as e:
	print(f"Error training model: {e}")
	exit(1)

try:
	with open("model.pkl", "wb") as f:
		pickle.dump(model, f)
	print("Model saved successfully!")
except Exception as e:
	print(f"Error saving model: {e}")
	exit(1)

print("Model trained successfully!")