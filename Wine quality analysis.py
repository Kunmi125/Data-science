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

answers = xgb.predict( np.array([10.2,0.49,2.9,0.07200000000000001,10.0,26.0,0.9968,3.16,0.78,12.5]).reshape(1, -1) ) #7
print(answers + 3)

answers = randomforest_model.predict( np.array([10.2,0.49,2.9,0.07200000000000001,10.0,26.0,0.9968,3.16,0.78,12.5]).reshape(1, -1) ) #7
print(answers)

answers = xgb.predict( np.array([7.7,0.27,3.5,0.358,5.0,10.0,0.9972,3.25,1.08,9.9]).reshape(1, -1) ) #7
print(answers + 3)

answers = xgb.predict( np.array([6.9,0.685,2.5,0.105,22.0,37.0,0.9966,3.46,0.57,10.6]).reshape(1, -1) )
print(answers + 3)