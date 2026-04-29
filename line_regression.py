import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
data = pd.read_csv("data.csv")

print("Dataset:\n", data)

X = data[['Area', 'Bedrooms', 'Age']]

# Target (output)
y = data['Price']

model = LinearRegression()

model.fit(X, y)

new_house = [[2000, 3, 5]]
predicted_price = model.predict(new_house)

print("\nPredicted Price:", predicted_price[0])

plt.scatter(data['Area'], data['Price'])
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Area vs Price")
plt.show()
