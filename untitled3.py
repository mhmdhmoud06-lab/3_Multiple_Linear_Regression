import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
dataset = pd.read_csv('Position_Salaries.csv') 
X = dataset.iloc[:, 1:2].values
Y = dataset.iloc[:, 2].values 

#Transforming X to higher degree polynomial terms
from sklearn.preprocessing import PolynomialFeatures
Poly_reg = PolynomialFeatures(degree = 2)
X_poly = Poly_reg.fit_transform(X)

#Training the polynomial regression model on the whole dataset
from sklearn.linear_model import LinearRegression
Poly_reg_model = LinearRegression()
Poly_reg_model.fit(X_poly, Y)

#Visualizing the polynomial regression results
plt.scatter(X,Y, color = 'red')
plt.plot(X, Poly_reg_model.predict(X_poly), color = 'blue')
