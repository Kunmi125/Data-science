import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets, model_selection
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics
from sklearn.preprocessing import OrdinalEncoder


dataset = r"C:\Users\fikun\OneDrive\Data Science\car.data"

data = pd.read_csv(dataset)
print(data.head())
print(data.shape)

columnames = ["buying", "Maintainance", "Doors","Persons", "Luggage boot", "safety", "class"]
data.columns = columnames
print(data.head())

data = data.dropna()
print(data)

data = data.fillna("Empty")
print(data)

plt.subplot(2,2,1)
plt.scatter(data["Maintainance"], data["class"])

plt.subplot(2,2,2)
plt.scatter(data["safety"], data["class"])

plt.subplot(2,2,3)
plt.scatter(data["Persons"], data["class"])

plt.subplot(2,2,4)
plt.scatter(data["buying"], data["class"])

plt.show()

x = data.drop("class", axis = 1)

x = x.drop("Doors", axis = 1)

y = data["class"]

categories = [
["low", "med", "high", "vhigh"], # buying
["low", "med", "high", "vhigh"], # maintainance
["2", "4", "more"], # persons 
["small", "med", "big"], # lug_boot 
["low", "med", "high"] # safety
]

encoder = OrdinalEncoder(categories=categories)

x_encoded = encoder.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(x_encoded, y, test_size = 0.2, random_state = 1)
print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)


model = DecisionTreeClassifier( random_state = 1)

model.fit(x_train, y_train)

y_pred = model.predict(x_test)
print("Accuracy:", metrics.accuracy_score(y_test, y_pred)) 
print(metrics.classification_report(y_test, y_pred))

print(x_test)

answers = model.predict(np.array([1, 0, 1, 1, 2]).reshape(1, -1) )
print(answers)