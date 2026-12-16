import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets, model_selection
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

data = pd.read_csv("winequality.csv")

print(data.head())
print(data.shape)

data = data.drop("citric acid", axis = 1)

plt.subplot(2,2,1)
plt.scatter(data["alcohol"], data["quality"])

plt.subplot(2,2,2)
plt.scatter(data["density"], data["quality"])

plt.subplot(2,2,3)
plt.scatter(data["free sulfur dioxide"], data["quality"])

plt.subplot(2,2,4)
plt.scatter(data["sulphates"], data["quality"])

plt.show()

y = data["quality"]
x = data.drop("quality", axis = 1)

print(x.head())
print(y.head())

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 1, stratify = y)

print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)

randomforest_model = RandomForestClassifier(n_estimators = 300, class_weight = "balanced", random_state = 42)
randomforest_model.fit(x_train, y_train)

rf_probs = randomforest_model.predict_proba(x_test)
print("RF ROC-AUC:", roc_auc_score(y_test, rf_probs, multi_class = 'ovo'))
print(classification_report(y_test, randomforest_model.predict(x_test)))

xgb = XGBClassifier( n_estimators=300, learning_rate=0.05, max_depth=6, eval_metric="logloss", random_state=42, )

xgb.fit(x_train, y_train - 3) 

xgb_probs = xgb.predict_proba(x_test)

print("XGB ROC-AUC:", roc_auc_score(y_test, xgb_probs, multi_class = 'ovo'))

answers = xgb.predict( np.array([8.9,0.875,3.45,0.08800000000000001,4.0,14.0,0.9994,3.44,0.52,11.5]).reshape(1, -1) )
print(answers)

answers = randomforest_model.predict( np.array([8.9,0.875,3.45,0.08800000000000001,4.0,14.0,0.9994,3.44,0.52,11.5]).reshape(1, -1) )
print(answers)