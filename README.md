# TSEC259-TSA_EXP6
# NAME:Harshini Y
# Reg NO:212223240050
# AIM:
To implement the Holt Winters Method Model using Python

# ALGORITHM:
Import the necessary libraries

Load a CSV file containing daily sales data into a DataFrame, parse the 'date' column as datetime, set it as index, and perform some initial data exploration.

Resample it to a monthly frequency beginning of the month.

You plot the time series data, and determine whether it has additive/multiplicative trend/seasonality

Split test,train data,create a model using Holt-Winters method, train with train data and Evaluate the model predictions against test data

Create the final model and predict future data and plot it.

# PROGRAM:
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

# Load the uploaded CSV
data = pd.read_csv("/content/TSLA.csv")

# Check the columns
print("Columns in dataset:", data.columns)

# Convert Date column to datetime and set as index
data['Date'] = pd.to_datetime(data['Date'])
data.set_index('Date', inplace=True)

# Choose the column to forecast
ts = data['Close']

# Plot original data
ts.plot(title='TSLA Closing Price')
plt.xlabel('Date')
plt.ylabel('Price')
plt.show()

# Scale data between 0 and 1
scaler = MinMaxScaler()
scaled_ts = pd.Series(scaler.fit_transform(ts.values.reshape(-1,1)).flatten(), index=ts.index)
scaled_ts.plot(title='Scaled TSLA Closing Price')
plt.show()

# Split into train and test
train_size = int(len(scaled_ts)*0.8)
train_data = scaled_ts[:train_size]
test_data = scaled_ts[train_size:]

# Fit Holt-Winters model (additive trend, multiplicative seasonality)
model = ExponentialSmoothing(train_data, trend='add', seasonal='mul', seasonal_periods=252).fit()
predictions = model.forecast(steps=len(test_data))

# Plot train, test, and predictions
ax = train_data.plot(label='Train Data')
test_data.plot(ax=ax, label='Test Data')
predictions.plot(ax=ax, label='Predictions')
ax.set_title('Holt-Winters Forecast on TSLA')
ax.set_xlabel('Date')
ax.set_ylabel('Scaled Price')
ax.legend()
plt.show()

# Calculate RMSE
rmse = np.sqrt(mean_squared_error(test_data, predictions))
print(f'Test RMSE (scaled data): {rmse:.4f}')

# Forecast future values (next 30 days)
final_model = ExponentialSmoothing(scaled_ts, trend='add', seasonal='mul', seasonal_periods=252).fit()
future_steps = 30
future_predictions = final_model.forecast(steps=future_steps)

# Plot future forecast
plt.figure(figsize=(14,6))
ax = scaled_ts.plot(label='Original Scaled Data')
future_predictions.plot(ax=ax, label='Forecast')
ax.set_title('TSLA Closing Price Forecast (Scaled)')
ax.set_xlabel('Date')
ax.set_ylabel('Scaled Price')
ax.legend()
plt.show()

# Optional: Convert forecast back to original scale
future_forecast_original = scaler.inverse_transform(future_predictions.values.reshape(-1,1))
print("Future forecast in original price scale:\n", future_forecast_original.flatten())
```
# Output:

<img width="1057" height="433" alt="image" src="https://github.com/user-attachments/assets/5e993eea-a956-440b-9ffa-6a11984400a4" />



<img width="676" height="446" alt="image" src="https://github.com/user-attachments/assets/ef21b645-cf5a-4d50-b406-699081e4a217" />

<img width="913" height="407" alt="image" src="https://github.com/user-attachments/assets/ca349fe2-4440-4e80-91ba-43e994c1b8ca" />
<img width="1392" height="490" alt="image" src="https://github.com/user-attachments/assets/00ef1482-5051-473b-b529-f0dd3fae6e95" />
# RESULT:
Thus, the program run successfully based on the Holt Winters Method model.

