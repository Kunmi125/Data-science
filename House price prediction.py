import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets, model_selection
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from xgboost import XGBRegressor 
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, r2_score

data = pd.read_csv(r"C:\Users\fikun\OneDrive\Data Science\archive (2)\house_prices.csv")
print(data.head())
print(data.shape)

x = data.drop("price", axis = 1)

x = x.drop("id", axis = 1)

x = x.drop("yr_renovated", axis = 1)

x = x.drop("date", axis = 1)

y = data["price"]

print(x.shape)
print(y.shape)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 1,)

x_train['waterfront'] = x_train['waterfront'].astype('category')
x_test['waterfront'] = x_test['waterfront'].astype('category')

x_train['condition'] = x_train['condition'].astype('category')
x_test['condition'] = x_test['condition'].astype('category')

print(x_test['condition'])

# Training the model

xgb = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, eval_metric="rmse", random_state=42, tree_method="hist", enable_categorical=True)

xgb.fit(x_train, y_train)

# Bulk testing

xgb_probs = xgb.predict(x_test)

accuracy_score = r2_score(xgb_probs, y_test)

print(accuracy_score)

# Unit testing

# Unit testing

house = pd.DataFrame(
    [[3,2,1500,1076,2,"Y",0,"Good",7,1020,0,2008,98144,47.5941,-122.299,1020,1357]],
    columns=x_train.columns
)

house["waterfront"] = house["waterfront"].astype(x_train["waterfront"].dtype)
house["condition"] = house["condition"].astype(x_train["condition"].dtype)

answers = xgb.predict(house)

print(answers)