# TSA-Ex-6
## HOLT WINTERS METHOD




### AIM:
To perform time series forecasting on the monthly average silver prices using the Holt-Winters Exponential Smoothing method by analyzing trend and seasonality, training the model, evaluating its prediction accuracy, and forecasting future silver prices.

### DataSet:
Ice_creame.csv

### software used:
Google Collab

### ALGORITHM:
1. You import the necessary libraries
2. You load a CSV file containing daily sales data into a DataFrame, parse the 'date' column as
datetime, and perform some initial data exploration
3. You group the data by date and resample it to a monthly frequency (beginning of the month
4. You plot the time series data
5. You import the necessary 'statsmodels' libraries for time series analysis
6. You decompose the time series data into its additive components and plot them:
7. You calculate the root mean squared error (RMSE) to evaluate the model's performance
8. You calculate the mean and standard deviation of the entire sales dataset, then fit a Holt-
Winters model to the entire dataset and make future predictions
9. You plot the original sales data and the predictions
### PROGRAM:
```

# Import necessary modules
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load the dataset and perform data exploration
data = pd.read_csv(
    '/content/ice_cream.csv',
    parse_dates=['DATE'],
    index_col='DATE'
)

data.head()

# Resample and plot data
data_monthly = data.resample('MS').mean()

data_monthly.head()

data_monthly.plot()
plt.title('Monthly Ice Cream Data')
plt.show()

# Scale the data and check for seasonality
scaler = MinMaxScaler()

scaled_data = pd.Series(
    scaler.fit_transform(
        data_monthly[['IPN31152N']]
    ).flatten(),
    index=data_monthly.index
)

scaled_data.plot()
plt.title('Scaled Ice Cream Data')
plt.show()

# Check seasonality
from statsmodels.tsa.seasonal import seasonal_decompose

decomposition = seasonal_decompose(
    data_monthly['IPN31152N'],
    model='additive',
    period=12
)

decomposition.plot()
plt.show()

# Split train and test data
scaled_data = scaled_data + 1

train_data = scaled_data[:int(len(scaled_data) * 0.8)]
test_data = scaled_data[int(len(scaled_data) * 0.8):]

# Create model using Holt-Winters method
model_add = ExponentialSmoothing(
    train_data,
    trend='add',
    seasonal='mul',
    seasonal_periods=12
).fit()

# Predict test data
test_predictions_add = model_add.forecast(
    steps=len(test_data)
)

# Visual evaluation
ax = train_data.plot()

test_predictions_add.plot(ax=ax)
test_data.plot(ax=ax)

ax.legend([
    "train_data",
    "test_predictions_add",
    "test_data"
])

ax.set_title('Visual Evaluation')
plt.show()

# Evaluate the model
print("MAE:", mean_absolute_error(
    test_data, test_predictions_add
))

print("MSE:", mean_squared_error(
    test_data, test_predictions_add
))

print("RMSE:", np.sqrt(
    mean_squared_error(test_data, test_predictions_add)
))

print(
    np.sqrt(scaled_data.var()),
    scaled_data.mean()
)

# Create final model and predict future data
final_model = ExponentialSmoothing(
    scaled_data,
    trend='add',
    seasonal='mul',
    seasonal_periods=12
).fit()

# Predict next 12 months
final_predictions = final_model.forecast(steps=12)

# Plot prediction
ax = scaled_data.plot()

final_predictions.plot(ax=ax)

ax.legend([
    "Ice Cream Data",
    "Final Predictions"
])

ax.set_xlabel('Date')
ax.set_ylabel('Scaled Values')
ax.set_title('Ice Cream Prediction')

plt.show()

```

### OUTPUT:




<img width="1707" height="1038" alt="image" src="https://github.com/user-attachments/assets/c89bde4f-733c-4b33-b54c-e9e253cf0086" />



<img width="1782" height="1129" alt="image" src="https://github.com/user-attachments/assets/97217862-1e14-4bd3-8a01-c521a036f38d" />



<img width="921" height="511" alt="image" src="https://github.com/user-attachments/assets/00e9f4b7-0a9d-464c-a977-fdc3e86c2d97" />



### RESULT:
Thus the program run successfully based on the Holt Winters Method model.
