#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
from string import ascii_letters
from numpy.random import randint
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from numpy import log
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima_model import ARIMA
#preprocessing dataset
#reading original dataset
df = pd.DataFrame(pd.read_csv('ARIMA-dataset.csv'))
print(df)
# delete lat column
del df['lat']
#delete lon column
del df['lon']
#remove and count rows with null value
df = df.dropna(how='any',axis=0)
df.isna().sum()
print(df)
#removing time and keep just Date
df['time']=df['time'].map(lambda x: str(x)[:11])
df.rename(columns= {'time' : 'Date'} ,inplace = True)
#To find the discrete difference
df['dev_acc_d'] = df['dev_acc_d'].diff()
#applying groupby() function to group the data on Date value
df = df.groupby(['Date']).sum()
df.reset_index(inplace = True)
#insert missing value to dataset
Mean1= df['dev_acc_d'].mean()
df.loc[len(df.index)] = {'Date' : '2022-03-25', 'dev_acc_d' : Mean1 }
Mean2= df['dev_acc_d'].mean()
df.loc[len(df.index)] = {'Date' : '2022-03-27', 'dev_acc_d' : Mean2 }
Mean3= df['dev_acc_d'].mean()
df.loc[len(df.index)] = {'Date' : '2022-03-28', 'dev_acc_d' : Mean3 }
df = df.sort_values(['Date'], axis=0, inplace=False, ignore_index=True )
print(df)


# In[2]:


#showing original dataset after preprocessing
df.plot(x = 'Date',figsize=(12,8))
print(df)


# In[3]:


#calculate p-value
result = adfuller(df['dev_acc_d'].dropna())
print('ADF Statistic:%f' % result[0])
print('p-value: %f' % result[1])


# In[4]:


# PACF plot of series
plt.rcParams.update({'figure.figsize':(9,3), 'figure.dpi':100})
fig, axes = plt.subplots(1, 2, sharex=True)
axes[0].plot(df['dev_acc_d']); 
axes[0].set_title('original series')
axes[1].set(ylim=(0,5))
plot_pacf(df['dev_acc_d'], ax=axes[1] ,lags=5,method='ywm')
plt.show()
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import matplotlib.pyplot as plt
#ACF plot of series
plt.rcParams.update({'figure.figsize':(9,3), 'figure.dpi':100})
fig, axes = plt.subplots(1, 2, sharex=True)
axes[0].plot(df['dev_acc_d']);
axes[0].set_title('Original series')
axes[1].set(ylim=(0,1.2))
plot_acf(df['dev_acc_d'], ax=axes[1])
plt.show()


# In[5]:


#split dataset to test and train data
training_data = df.sample(frac=0.6, random_state=25)
testing_data = df.drop(training_data.index)

print(f"No. of training examples: {training_data.shape[0]}")
print(f"No. of testing examples: {testing_data.shape[0]}")


# In[6]:


# 2,0,1 ARIMA Model
from statsmodels.tsa.arima.model import ARIMA
model = ARIMA(df['dev_acc_d'], order=(2,0,1))
model_fit = model.fit()
print(model_fit.summary())
fig = plt.figure(figsize=(8,4))
num_points = len(['dev_acc_d'])
i = model_fit.predict(dynamic=False)
plt.plot(df['dev_acc_d'])
plt.plot(i , color='r')


# In[7]:


#forecasting time series with test and train data
forecast_test=model_fit.forecast(len(training_data))
forecast_test.plot()
forecast_test=model_fit.forecast(len(testing_data))
forecast_test.plot()


# In[8]:


# 0,0,0 ARIMA Model
from statsmodels.tsa.arima.model import ARIMA
model = ARIMA(df['dev_acc_d'], order=(0,0,0))
model_fit = model.fit()
print(model_fit.summary())


# In[9]:


# Plot residual errors
residuals = pd.DataFrame(model_fit.resid)
fig, ax = plt.subplots(1,2)
residuals.plot(title="Residuals", ax=ax[0])
residuals.plot(kind='kde', title='Density', ax=ax[1])
plt.show()


# In[10]:


fig = plt.figure(figsize=(8,4))
num_points = len(['dev_acc_d'])
i = model_fit.predict(dynamic=False)
plt.plot(df['dev_acc_d'])
plt.plot(i , color='r')


# In[11]:


#forecasting time series with test and train data
forecast_test=model_fit.forecast(len(training_data))
forecast_test.plot()
forecast_test=model_fit.forecast(len(testing_data))
forecast_test.plot()


# In[ ]:




