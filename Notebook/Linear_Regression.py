import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("../Results", exist_ok=True)

df = pd.read_csv("../Datasets/Housing.csv")

print("\nFirst 5 Rows")
print(df.head())

print("\nDataset Information")
df.info()

print("\nDataset Shape")
print(df.shape)

print("\nSummary Statistics")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

encoder = LabelEncoder()

categorical_columns = df.select_dtypes(include=["object"]).columns

for column in categorical_columns:
    df[column] = encoder.fit_transform(df[column])

X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("R² Score:", r2)

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred, color="blue")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linewidth=2
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")

plt.tight_layout()

plt.savefig("../Results/actual_vs_predicted.png", dpi=300)

plt.show()

plt.close()

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

coefficients = coefficients.sort_values(
    by="Coefficient",
    key=abs,
    ascending=False
)

plt.figure(figsize=(10,6))

sns.barplot(
    data=coefficients,
    x="Coefficient",
    y="Feature"
)

plt.title("Feature Importance")

plt.tight_layout()

plt.savefig("../Results/feature_importance.png", dpi=300)

plt.show()

plt.close()

plt.figure(figsize=(8,6))

sns.regplot(
    x=y_test,
    y=y_pred,
    scatter_kws={"alpha":0.7},
    line_kws={"color":"red"}
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Regression Line")

plt.tight_layout()

plt.savefig("../Results/regression_line.png", dpi=300)

plt.show()

plt.close()

print("\nModel Intercept")
print(model.intercept_)

print("\nFeature Coefficients")
print(coefficients)

print("\nTask 3 Completed Successfully!")