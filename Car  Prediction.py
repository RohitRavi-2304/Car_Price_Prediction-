# Importing the Dependencies


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn import metrics



# Data Collection and Processing

# Load dataset
car = pd.read_csv('/content/car data.csv')

# Display first 5 rows
print(car.head())


car.shape

print(car.info())

# Check for missing values
print("Missing values:\n", car.isnull().sum())


car.isnull().sum()

#Checking the distribution of categorical value
print(car.Fuel_Type.value_counts())
print(car.Seller_Type.value_counts())
print(car.Transmission.value_counts())

# Encoding the categorical value

# Encode Fuel_Type
car.replace({'Fuel_Type': {'Petrol': 0, 'Diesel': 1, 'CNG': 2}}, inplace=True)

# Encode Seller_Type
car.replace({'Seller_Type': {'Dealer': 0, 'Individual': 1}}, inplace=True)

# Encode Transmission
car.replace({'Transmission': {'Manual': 0, 'Automatic': 1}}, inplace=True)



car.head()

# Splitting the data into training and testing

X=car.drop(['Car_Name','Selling_Price'],axis=1)
Y=car['Selling_Price']

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.1,random_state=2)

print(X.shape, X_train.shape, X_test.shape)

# 1) Linear Regression

lin_reg_model=LinearRegression()

lin_reg_model.fit(X_train,Y_train)

#prediction on training data
training_data_prediction=lin_reg_model.predict(X_train)

# R squared error
error_score=metrics.r2_score(Y_train,training_data_prediction)
print("R squared error: ",error_score)

Visualise the predicated value and actual value


plt.scatter(Y_train,training_data_prediction)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual Prices vs Predicted Prices")
plt.show()

#prediction on testing data
testing_data_prediction=lin_reg_model.predict(X_test)

# R squared error
error_score=metrics.r2_score(Y_test,testing_data_prediction)
print("R squared error: ",error_score)

plt.scatter(Y_test,testing_data_prediction)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual Prices vs Predicted Prices")
plt.show()

2)Lasso regression

lass_reg_model=Lasso()

lass_reg_model.fit(X_train,Y_train)

#prediction on training data
training_data_prediction=lass_reg_model.predict(X_train)

# R squared error
error_score=metrics.r2_score(Y_train,training_data_prediction)
print("R squared error: ",error_score)

Visualise the predicated value and actual value


plt.scatter(Y_train,training_data_prediction)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual Prices vs Predicted Prices")
plt.show()

#prediction on testing data
testing_data_prediction=lass_reg_model.predict(X_test)

# R squared error
error_score=metrics.r2_score(Y_test,testing_data_prediction)
print("R squared error: ",error_score)

plt.scatter(Y_test,testing_data_prediction)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual Prices vs Predicted Prices")
plt.show()