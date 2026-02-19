import numpy as np
import pandas as pd
Dataset = pd.read_csv('50_AdAgency.csv')
X = Dataset.iloc[:, : -1].values
Y = Dataset.iloc[: , 4].values
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(),
[3])], remainder='passthrough')
X = np.array(ct.fit_transform(X))
print(X)
#Avoiding the dummy variable trap
X = X[:, 1:]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size = 0.2, random_state = 0) 

from sklearn.linear_model import LinearRegression
linear_regressor = LinearRegression()
linear_regressor.fit(X_train, y_train)
Y_pred = linear_regressor.predict(X_test)

from sklearn import metrics
# Evaluating the model and printing the value of MAE
print('Mean Absolute Error')
print(metrics.mean_absolute_error(y_test, Y_pred))
# Evaluating the model and printing the value of MSE
print('Mean Square Error')
print(metrics.mean_squared_error(y_test, Y_pred))
# Evaluating the model and printing the value of RMSE
print('Root Mean Square Error')
print(np.sqrt(metrics.mean_squared_error(y_test, Y_pred)))
