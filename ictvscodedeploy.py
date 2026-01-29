import sys
print(sys.executable)

#importing basic libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#loading the dataset
data=pd.read_csv("uber.csv")
data

data.shape

#checking for missing values
data.isnull().sum()

#removing the missing values
data=data.dropna(subset=['dropoff_longitude', 'dropoff_latitude'])
data.isnull().sum()

#checking the data types
data.dtypes

#convert pickup_datatime to datetime
data['pickup_datetime']=pd.to_datetime(data['pickup_datetime'])
data.dtypes

#extracting day and time from pickup date time
data['pickup_hour']=data['pickup_datetime'].dt.hour #hour
data['pickup_day']=data['pickup_datetime'].dt.dayofweek #day

data

#Exploratory Data Analysis
#statistical summary of the data
data.describe()

#passenger count distribution
sns.countplot(x="passenger_count",data=data)

#Model Development
data.columns

x=data[['pickup_longitude', 'pickup_latitude', 'dropoff_longitude','dropoff_latitude', 'passenger_count', 'pickup_hour', 'pickup_day']]
y=data['fare_amount']

#train test split
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)

#scaling the features 
from sklearn.preprocessing import StandardScaler
Scaler=StandardScaler()
x_train_scaled=Scaler.fit_transform(x_train)
x_test_scaled=Scaler.transform(x_test)

#Train the model using linear regression
from sklearn.linear_model import LinearRegression 
lr_model=LinearRegression()

lr_model.fit(x_train_scaled,y_train)

#Predictions using linear regression 
lr_pred=lr_model.predict(x_test_scaled)
lr_pred

import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("/Users/mac/Downloads/ICT PROJECT/uber.csv")

df2 = df.drop(columns=['key','pickup_datetime','Unnamed: 0'])
df2 = df2.dropna()

X = df2.drop(columns=['fare_amount'])
y = df2['fare_amount']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

lasso = Lasso(alpha=0.1)
lasso.fit(X_scaled, y)

coeffs = pd.DataFrame({'feature': X.columns, 'coefficient': lasso.coef_})
coeffs

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Load data
df = pd.read_csv("/Users/mac/Downloads/ICT PROJECT/uber.csv")


# Drop non-numeric / unused columns
df2 = df.drop(columns=['key','pickup_datetime','Unnamed: 0'])

# Remove rows with missing values
df2 = df2.dropna()

# Split features and target
X = df2.drop(columns=['fare_amount'])
y = df2['fare_amount']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Ridge model
ridge = Ridge(alpha=1.0)   # You can tune alpha
ridge.fit(X_scaled, y)

# View coefficients
coeffs = pd.DataFrame({
    'feature': X.columns,
    'coefficient': ridge.coef_
})

print(coeffs)

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# Load data
df = pd.read_csv("/Users/mac/Downloads/ICT PROJECT/uber.csv")

# Drop non-numeric / unused columns
df2 = df.drop(columns=['key', 'pickup_datetime', 'Unnamed: 0'])

# Remove rows with missing values
df2 = df2.dropna()

# Split features and target
X = df2.drop(columns=['fare_amount'])
y = df2['fare_amount']

# Scale features (optional but often helpful)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train linear regression model
linreg = LinearRegression()
linreg.fit(X_scaled, y)

# Coefficients
coeffs = pd.DataFrame({
    'feature': X.columns,
    'coefficient': linreg.coef_
})

print(coeffs)

# Intercept
print("Intercept:", linreg.intercept_)

import pandas as pd
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

# Load data
df = pd.read_csv("/Users/mac/Downloads/ICT PROJECT/uber.csv")

# Drop non-numeric / unused columns
df2 = df.drop(columns=['key', 'pickup_datetime', 'Unnamed: 0'])

# Remove missing values
df2 = df2.dropna()

# Split into features and target
X = df2.drop(columns=['fare_amount'])
y = df2['fare_amount']

# Polynomial Regression pipeline (degree 2)
poly_model = Pipeline([
    ("poly_features", PolynomialFeatures(degree=2, include_bias=False)),
    ("scaler", StandardScaler()),
    ("lin_reg", LinearRegression())
])

# Fit model
poly_model.fit(X, y)

# Display coefficients
poly_features = poly_model.named_steps["poly_features"]
lin_reg = poly_model.named_steps["lin_reg"]

# Feature names for clarity
feature_names = poly_features.get_feature_names_out(X.columns)

coeffs = pd.DataFrame({
    "feature": feature_names,
    "coefficient": lin_reg.coef_
})

print(coeffs)
print("Intercept:", lin_reg.intercept_)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Load data
df = pd.read_csv("/Users/mac/Downloads/ICT PROJECT/uber.csv")

# Clean dataset
df2 = df.drop(columns=['key','pickup_datetime','Unnamed: 0'])
df2 = df2.dropna()

# Create binary target (high vs low fare)
median_fare = df2['fare_amount'].median()
df2['high_fare'] = (df2['fare_amount'] > median_fare).astype(int)

# Features and target
X = df2.drop(columns=['fare_amount', 'high_fare'])
y = df2['high_fare']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Logistic Regression
logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train_scaled, y_train)

# Predict
y_pred = logreg.predict(X_test_scaled)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

import pandas as pd
import statsmodels.api as sm

# Load data
df = pd.read_csv("/Users/mac/Downloads/ICT PROJECT/uber.csv")

# Drop unnecessary columns
df2 = df.drop(columns=['key', 'pickup_datetime', 'Unnamed: 0'])

# Remove missing values
df2 = df2.dropna()

# Example: suppose "passenger_count" is the count variable to predict
y = df2['passenger_count']
X = df2.drop(columns=['passenger_count'])

# Add constant term
X = sm.add_constant(X)

# Fit Poisson regression
poisson_model = sm.GLM(y, X, family=sm.families.Poisson())
poisson_results = poisson_model.fit()

print(poisson_results.summary())