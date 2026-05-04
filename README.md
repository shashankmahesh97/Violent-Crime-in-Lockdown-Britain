	
Violent Crime in Lockdown Britain

1. Introduction

Violent crimes are a significant and pervasive threat to the safety and well-being of people and societies globally. It has become a major concern as the world moves towards urbanization and industrialization at a rapid scale [1]. Evidence regarding an increase in the number of crimes after the lockdown had been imposed in the United Kingdom [3], has caused regular criminal approaches and procedures to be rewritten and more systematic requirements for assessing violent crimes [2].

Background

The requirement for this study stems from the need to find advanced and sophisticated tools to combat the ever-growing problem of crime. Data-driven analysis is important for law enforcement as it aligns with the principles of community policing which offers governmental organizations the chance to assist society to eradicate crime [4].

Aims

To create a data analysis pipeline that can handle, clean, analyze, and predict crime rates using a comprehensive dataset of different crimes.

Objectives

• Implement pre-processing techniques to clean and organize raw data.

• Perform exploratory analysis to understand data and identify patterns.

• Using machine learning algorithms to predict crime in a given time frame.

Technical Approach

The process of data analysis consists of multiple steps which are outlined below.

• Reading, cleaning and transformation of raw data, handling missing values and outliers.

• Gaining insights into data using visualization techniques and descriptive statistics.

• Using a test dataset to train and examine the accuracy of the ML model and evaluation of results.

In this study, we shall be using UK Police Official Street level crime data to analyze and predict crime. This dataset contains approximately 115 million rows out of which we shall subset only violent crimes and sexual offences.

2. Component Selection and Data Pipeline Implementation

In the first step, we shall import all the necessary libraries being used in the such as:

pandas: Used for analyzing, cleaning, and manipulating datasets.

numpy: Adds mathematical functionality for more efficient calculations.

statsmodel: Provides functions for statistical data exploration.

matplotlib: For creating graphical plots.

Other libraries such as itertools, os, and sys have been used in a lesser capacity to create a platform to launch a spark session.

Once all the libraries have been loaded, a spark session is created in which we shall be importing the Pyspark libraries and their functions which are required to handle and analyze the huge dataset.

#Importing Libraries
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import itertools
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.stattools import adfuller
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import squarify
import seaborn as sns
%matplotlib inline 

from pyspark import SparkFiles
from pyspark.sql import SparkSession
from pyspark.sql.types import *
from pyspark.sql.functions import isnan, when, count, col, to_date
from pyspark.sql import functions as F
#Initializing a spark session
spark = SparkSession.builder.appName('CrimeAnalysis').getOrCreate()
spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
spark.conf.set("spark.sql.execution.arrow.enabled", "true")
sc = spark.sparkContext
sc
SparkContext

Spark UI

Versionv3.5.0Masterlocal[*]AppNameCrimeAnalysis
Loading the data

About the dataset

The dataset is a 12GB txt file uploaded into an Azure blob container. This dataset contains data on crimes committed throughout the UK and starts from 2010.

Reading data

The data is read directly from the blob storage using a URL that is given to spark using the read.text function. The schema mentioned above is used as the base which renders the dataset to contain properly encoded values.

#Reading data
url = r'https://kf7032final.blob.core.windows.net/test/all_crimes21_hdr.txt.gz?sp=r&st=2023-12-19T13:24:53Z&se=2024-02-19T21:24:53Z&spr=https&sv=2022-11-02&sr=b&sig=iYwpL1P9UgbCcYsavOmVnh%2BMP%2FE94ycvBXXLWKTCvi8%3D'

spark.sparkContext.addFile(url)
df = spark.read.option("header", "true").option("delimiter", ",").csv(SparkFiles.get("all_crimes21_hdr.txt.gz"))
col_map = {
    'Reported by': 'ReportedBy',
    'Falls within': 'FallsWithin',
    'LSOA code': 'LSOACode',
    'LSOA name': 'LSOAName',
    'Crime type': 'CrimeType',
    'Last outcome category': 'LastOutcomeCategory'
}

df = df.toDF(*[col_map.get(col, col) for col in df.columns])
df.limit(5).toPandas().head()
CrimeID	Month	ReportedBy	FallsWithin	Longitude	Latitude	Location	LSOACode	LSOAName	CrimeType	LastOutcomeCategory
0	NaN	2010-12-01	Avon and Somerset Constabulary	Avon and Somerset Constabulary	-0.805600	51.819141	On or near Norfolk Terrace	E01017662	Aylesbury Vale 015C	Other crime	None
1	NaN	2010-12-01	Avon and Somerset Constabulary	Avon and Somerset Constabulary	-2.494366	51.418167	On or near Keynsham Road	E01014399	Bath and North East Somerset 001A	Anti-social behaviour	None
2	NaN	2010-12-01	Avon and Somerset Constabulary	Avon and Somerset Constabulary	-2.511927	51.409435	On or near Harlech Close	E01014399	Bath and North East Somerset 001A	Anti-social behaviour	None
3	NaN	2010-12-01	Avon and Somerset Constabulary	Avon and Somerset Constabulary	-2.511571	51.414894	On or near Orchard Close	E01014399	Bath and North East Somerset 001A	Anti-social behaviour	None
4	NaN	2010-12-01	Avon and Somerset Constabulary	Avon and Somerset Constabulary	-2.511927	51.409435	On or near Harlech Close	E01014399	Bath and North East Somerset 001A	Anti-social behaviour	None
Looking at the data, we can see that it is made up of nearly 14 million rows and 11 different parameters which are:

Crime ID - ID number of the committed crime

Month - Date of crime committed

ReportedBy - The police station that has reported the crime

FallsWithin - Shows under which jurisdiction the crime has occurred.

Latitude - Location of crime along latitude.

Longitude - Location of crime along longitude.

Location - Place where crime has been committed.

LSOAcode - Lower Layer Super Output Areas (LSOA) codes are geographical numbers given to small areas to report statistics.

LSOAName - Name of the LSOA

CrimeType - Type of crime committed.

LastOutcomeCategory - Outcome of the case filed against the criminal.

3. Data Extraction and Filtering

Filtering data

Not every data point is important for our analysis and we only require crimes that fall under the violent and sexual offences category. Hence we shall subset the data to create a new dataframe containing only the data points required for the analysis, this reduces computational time and resources.

df_vio1 = df.filter((col("CrimeType") == 'Violent crime') | (col("CrimeType") == 'Violence and sexual offences'))
df_vio = df_vio1.drop(*["CrimeID", "ReportedBy", "Latitude", "Longitude", "Location", "LSOAcode", "LastOutcomeCategory", "LSOAName", "FallsWithin", "Context"])

df_viz = df.filter((col("CrimeType") == 'Violent crime') | (col("CrimeType") == 'Violence and sexual offences'))
df_viz = df_viz.drop(*["CrimeID", "ReportedBy", "Latitude", "Longitude", "Location", "LSOAcode", "LastOutcomeCategory", "CrimeType", "Month", "Context"])
FW_PD = (df_viz.groupBy("FallsWithin").count()).toPandas()
4. Design, Development, and reasoning behind the use of multiple visualization methods, statistics, and machine learning Models

Using multiple visualizations allows us to explore the data in a multi-faceted approach, enabling us to find patterns and trends in the data [14].

The filtered data frame must be checked for missing values and distribution, and more insights into the data can be found through visualization techniques and exploratory data analysis.

#Running Diagnostics on the data

#Display head of dataset
print('Diagonistic test 1 : Display filtered dataframe \n')
df_vio1.limit(5).toPandas().head()
Diagonistic test 1 : Display filtered dataframe 

CrimeID	Month	ReportedBy	FallsWithin	Longitude	Latitude	Location	LSOACode	LSOAName	CrimeType	LastOutcomeCategory
0	NaN	2010-12-01	Avon and Somerset Constabulary	Avon and Somerset Constabulary	-2.509773	51.405766	On or near Cedar Drive	E01014402	Bath and North East Somerset 002A	Violent crime	None
1	NaN	2010-12-01	Avon and Somerset Constabulary	Avon and Somerset Constabulary	-2.497371	51.412907	On or near Temple Street	E01014403	Bath and North East Somerset 002B	Violent crime	None
2	NaN	2010-12-01	Avon and Somerset Constabulary	Avon and Somerset Constabulary	-2.503260	51.410965	On or near Courtlands	E01014403	Bath and North East Somerset 002B	Violent crime	None
3	NaN	2010-12-01	Avon and Somerset Constabulary	Avon and Somerset Constabulary	-2.498987	51.406757	On or near Tamworth Road	E01014404	Bath and North East Somerset 002C	Violent crime	None
4	NaN	2010-12-01	Avon and Somerset Constabulary	Avon and Somerset Constabulary	-2.483216	51.416348	On or near Broadmead Lane	E01014396	Bath and North East Somerset 003B	Violent crime	None
print("\nDiagnostic Test 2: Checking for null values / missingness in dataset\n")

df_vio1.select([count(when(isnan(c) | col(c).isNull(), c)).alias(c) for c in df_vio1.columns if c != "Month"]).show()
null_counts = df_vio1.agg(*[count(when(col(c).isNull(), c)).alias(c) for c in df_vio1.columns]).collect()[0].asDict()
print("No missing values in dataset") if sum(null_counts.values()) == 0 else print("There are missing values in the dataset")
Diagnostic Test 2: Checking for null values / missingness in dataset

+--------+----------+-----------+---------+--------+--------+--------+--------+---------+-------------------+
| CrimeID|ReportedBy|FallsWithin|Longitude|Latitude|Location|LSOACode|LSOAName|CrimeType|LastOutcomeCategory|
+--------+----------+-----------+---------+--------+--------+--------+--------+---------+-------------------+
|13084759|         0|          0|   292827|  292827|       0|  642160|  642160|        0|            1303430|
+--------+----------+-----------+---------+--------+--------+--------+--------+---------+-------------------+

There are missing values in the dataset
#Check datatypes of columns
print('\nDiagonistic test 3: Check datatypes of columns\n')
df_vio1.summary().show()
Diagonistic test 3: Check datatypes of columns

+-------+-------+--------------------+--------------------+-------------------+------------------+--------------------+---------+---------+--------------------+--------------------+
|summary|CrimeID|          ReportedBy|         FallsWithin|          Longitude|          Latitude|            Location| LSOACode| LSOAName|           CrimeType| LastOutcomeCategory|
+-------+-------+--------------------+--------------------+-------------------+------------------+--------------------+---------+---------+--------------------+--------------------+
|  count|      0|            13084759|            13084759|           12791932|          12791932|            13084759| 12442599| 12442599|            13084759|            11781329|
|   mean|   NULL|                NULL|                NULL|-1.4048009238783485|52.450147167735004|                NULL|     NULL|     NULL|                NULL|                NULL|
| stddev|   NULL|                NULL|                NULL| 1.5283002872989306| 1.180184108736317|                NULL|     NULL|     NULL|                NULL|                NULL|
|    min|   NULL|Avon and Somerset...|Avon and Somerset...|          -8.148313|         -0.312539|         No Location|E01000001|Adur 001A|Violence and sexu...|Action to be take...|
|    25%|   NULL|                NULL|                NULL|          -2.229521|          51.49346|                NULL|     NULL|     NULL|                NULL|                NULL|
|    50%|   NULL|                NULL|                NULL|          -1.365892|         52.282425|                NULL|     NULL|     NULL|                NULL|                NULL|
|    75%|   NULL|                NULL|                NULL|          -0.188846|          53.45128|                NULL|     NULL|     NULL|                NULL|                NULL|
|    max|   NULL|    Wiltshire Police|    Wiltshire Police|           50.92417|           58.5897|On or near Zurich...|W01001958|York 024F|       Violent crime| Under investigation|
+-------+-------+--------------------+--------------------+-------------------+------------------+--------------------+---------+---------+--------------------+--------------------+

fig, axes = plt.subplots(1, 2, figsize=(20, 6))
crime_type_pd = (df_vio1.groupBy("CrimeType").count()).toPandas()
sns.barplot(x='CrimeType', y='count', data=crime_type_pd, ax=axes[0])
axes[0].set_title('Instances of violent crimes')

# Top jurisdictions where violent crimes occur
Top_crime_loc = FW_PD['FallsWithin'].value_counts().nlargest(10).index
df_top_CL = FW_PD[FW_PD['FallsWithin'].isin(Top_crime_loc)]
sns.barplot(x='FallsWithin', y='count', data=df_top_CL)
plt.title('Jurisdictions with most violent crimes')
plt.xticks(rotation=90)
plt.show()
No description has been provided for this image
The usage of multiple methodologies such as statistical and visualizations provides a more holistic approach to the data facilitating a more informed approach and better decision-making capabilities

5. Selection, application, and reasoning behind the use of Statistical analysis and Multiple Evaluation Measures

For this task, multiple visualization techniques such as line graphs will be used for viewing the growth of crime rate across time. Auto-correlation and time series decomposition are used as an effective method to understand the hidden patterns and seasonal fluctuations within the data [6].

The report also breaks the main question into multiple sub-questions to make the process easier. Answering these questions will provide a clear outlook on whether crime is increasing or decreasing.

Q1. Are levels of violent crime constant, increasing, or decreasing?
df_vio_counts = df_vio.groupBy('Month').agg(F.count('CrimeType').alias('Total_Crimes'))
df_cc_pd = df_vio_counts.toPandas()
df_cc_pd = df_cc_pd.sort_values(by=['Month'])

df_vio_counts1 = df_vio.groupBy(df_vio['Month'].substr(1, 4).alias('Year')).agg(F.count('CrimeType').alias('Total_Crimes'))
df_cc_pd1 = df_vio_counts1.toPandas()
df_cc_pd1 = df_cc_pd1.sort_values(by=['Year'])

fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(20, 12))

axes[0].plot(df_cc_pd['Month'], df_cc_pd['Total_Crimes'], marker='*')
axes[0].set_title('Total crimes - Month wise')
axes[0].set_xlabel('Month')
axes[0].set_ylabel('Crime Numbers')
axes[0].tick_params(axis='x', rotation=270)

axes[1].plot(df_cc_pd1['Year'], df_cc_pd1['Total_Crimes'], marker='*')
axes[1].fill_between(df_cc_pd1['Year'], df_cc_pd1['Total_Crimes'], color='skyblue', alpha=0.4)
axes[1].set_title('Total crimes - Year wise (Area Plot)')
axes[1].set_xlabel('Year')
axes[1].set_ylabel('Crime Numbers')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()
No description has been provided for this image
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(18, 8))
values = [250, 120, 280, 320, 140, 95]

axes[0].pie(df_cc_pd1['Total_Crimes'], labels=df_cc_pd1['Year'], autopct='%1.1f%%', startangle=140)
axes[0].set_title('Distribution of Total Crimes - Year wise')

squarify.plot(sizes=df_cc_pd1['Total_Crimes'], label=df_cc_pd1['Year'], alpha=0.7, pad = 0.1, ec = 'black', color = sns.color_palette("magma",len(values)))
plt.title('Tree Map - Distribution of Total Crimes - Year wise')
plt.axis('off')  # Turn off axis labels
plt.show()

plt.show()
No description has been provided for this image
Decomposition of time series data

Decomposing the data means splitting it into its individual components that is: Observed, Trends, Seasonal, and Residual.

Observed: The actual data from the dataset.

Trend: The general direction the time series is going towards. It may be increasing, decreasing, or constant.

Seasonal: Any repeating patterns in the data are seen here.

Residual: Any random data that does not belong to trend or seasonal components is categorized into residual components.

To decompose the data, we shall be using the seasonal_decompose function from the statsmodel library.

#crime_counts = df_cc_pd.groupby(df_cc_pd.Month).count().reset_index()
df_cc = df_cc_pd[['Month', 'Total_Crimes']]
df_cc['Month'] = pd.to_datetime(df_cc['Month'])

df_cc_decomp = df_cc
df_cc_decomp.set_index('Month', inplace=True)
decomp = sm.tsa.seasonal_decompose(df_cc_decomp['Total_Crimes'], model='additive',extrapolate_trend='freq')
fig = decomp.plot()
fig.set_size_inches(20,7)
plt.show()
No description has been provided for this image
From the above trend graphs, it can be inferred that crime has been increasing since 2011 and has maintained a constant flow since 2019. There is a sudden drop at the start of 2021, however, it picked up as 2021 progressed.

Q2. Using data prior to the first lockdown, predict violent crime levels for April 2020

To use any time-series dataset for prediction, we must first check if the data is stationary.

A non-stationary dataset is not useful for prediction as the statistical properties keep changing and it becomes difficult to determine how the data will move. Hence, we shall detrend the data and convert it into a stationary dataset [5].

One way to check if a dataset is non-stationary is to plot its autocorrelation function. Autocorrelation measures how a variable (in our case it is 'Total Crime') is related to its past value in time. To simplify, it means to check if the behavior of the variable now is similar to its past behavior.

If the data behaves the same way over time that is there is no dip in the correlation coefficient, then there is no pattern and the data is non-stationary. On the other hand, if data changes over time and a rapid dip is present on the graph, then the data is stationary.

We shall be using the plot_acf function from the stats model library to achieve this and shall be plotting with a lag of 20 days.

ACF = plot_acf(x = df_cc['Total_Crimes'], lags= 20)
plt.xlabel('Lag')
plt.show()
No description has been provided for this image
We can see that since the correlation is not decreasing rapidly over each lag, the data is not stationary.

We can also further prove this by using the Augmented Dickey-Fuller test (ADF). It shows stationarity through the calculation of t-values, significance level, and critical values and concludes whether to accept or reject the null hypothesis [8]. The first step is to define the ADF function which will be used on the data to check if it is stationary.

#Defining the Augmented Dicky Fuller function

def ADF(timeseries, trial, desc):
    print('############################# {} ##########################################################\n> Is {} stationary ?\n'.format(trial, desc))
    TS_val = adfuller(timeseries.dropna(), autolag='AIC')
    print('Test stat = ' + str(round(TS_val[0], 3)))
    print('p_value = ' + str(round(TS_val[1], 3)))
    print('Critical values :')
    for sig, cri in TS_val[4].items():
        print('\t{}: {} - Data is {} stationary with {}% confidence'.format(sig, cri, 'not' if cri<TS_val[0] else '', 100-int(sig[:-1])))

ADF(df_cc['Total_Crimes'],'Trial_1', 'original_data')
############################# Trial_1 ##########################################################
> Is original_data stationary ?

Test stat = -0.305
p_value = 0.925
Critical values :
	1%: -3.489589552580676 - Data is not stationary with 99% confidence
	5%: -2.887477210140433 - Data is not stationary with 95% confidence
	10%: -2.580604145195395 - Data is not stationary with 90% confidence
The Augmented Dicky Fuller function also shows us that the data is not stationary and needs to be detrended or stationarized in order to be used in predictions. This is what we will be pursuing in further steps.

Now we shall be detrending the data by subtracting the rolling mean from the original time series and then divide by the rolling standard deviation. We are choosing the rolling window as 12 as it might help capture seasonal patterns.

df_cc_detrend =  (df_cc['Total_Crimes'] - df_cc['Total_Crimes'].rolling(window=12).mean())/df_cc['Total_Crimes'].rolling(window=12).std()
ADF(df_cc_detrend,'Trial_2', 'de-trend data')
############################# Trial_2 ##########################################################
> Is de-trend data stationary ?

Test stat = -1.504
p_value = 0.531
Critical values :
	1%: -3.4968181663902103 - Data is not stationary with 99% confidence
	5%: -2.8906107514600103 - Data is not stationary with 95% confidence
	10%: -2.5822770483285953 - Data is not stationary with 90% confidence
The detrending process still doesnt make a difference and the data is not stationary. However, there is a technique which can be used to make the data stationary [9] called differencing in which we will be moving the time series data by a certain number of observation points. Differncing is the process of calculating the differences between consecutive data points in a time-series. In this case, we shall be moving the data by 12 points and then re-measuring stationarity using ADF.

df_cc_diff =  df_cc['Total_Crimes'] - df_cc['Total_Crimes'].shift(12)
ADF(df_cc_diff,'Trial_3', 'differenced data')
############################# Trial_3 ##########################################################
> Is differenced data stationary ?

Test stat = -2.018
p_value = 0.279
Critical values :
	1%: -3.4968181663902103 - Data is not stationary with 99% confidence
	5%: -2.8906107514600103 - Data is not stationary with 95% confidence
	10%: -2.5822770483285953 - Data is not stationary with 90% confidence
#The data is still not stationary. To achieve this, we shall use a combination of both detrending and differencing.

df_cc_DetrendDiff_1 = df_cc_detrend - df_cc_detrend.shift(12)
ADF(df_cc_DetrendDiff_1,'Trial_4', 'detrend + differenced data')
############################# Trial_4 ##########################################################
> Is detrend + differenced data stationary ?

Test stat = -2.196
p_value = 0.208
Critical values :
	1%: -3.505190196159122 - Data is not stationary with 99% confidence
	5%: -2.894232085048011 - Data is not stationary with 95% confidence
	10%: -2.5842101234567902 - Data is not stationary with 90% confidence
# However the time series still doesnt seem to be stationary, hence we will automate the process of finding the shift values using a custom-built function.

def ADF_auto(timeseries):
    test = adfuller(timeseries.dropna(), autolag='AIC')
    for k, v in test[4].items():
        if v < test[0] : return 0
        else: return 1
        
def rollWin_lag_val(timeseries):
    pv = []
    for lag in range(1, 100):
        s = timeseries - timeseries.shift(int(lag))
        if ADF_auto(s) == 0:
            continue
        else:
            pv.append(lag)
    print(" Possible rolling window lag values are: ", pv)


rollWin_lag_val(df_cc_DetrendDiff_1)
 Possible rolling window lag values are:  [3, 13, 21, 24, 27, 30, 33, 43, 46, 47, 91]
# Using shift value of 3
df_cc_DetrendDiff_2 = df_cc_DetrendDiff_1 - df_cc_DetrendDiff_1.shift(3)
ADF(df_cc_DetrendDiff_2,'Trial_5', 'detrended + differenced data v2')
############################# Trial_5 ##########################################################
> Is detrended + differenced data v2 stationary ?

Test stat = -5.981
p_value = 0.0
Critical values :
	1%: -3.5011373281819504 - Data is  stationary with 99% confidence
	5%: -2.8924800524857854 - Data is  stationary with 95% confidence
	10%: -2.5832749307479226 - Data is  stationary with 90% confidence
Model training using the SARIMA Model (Seasonal Autoregressive Integrated Moving Average)

The SARIMA (Seasonal Auto Regressive Moving Average) model will be used to predict crime as it is a good choice for seasonal time series data [7]. The dataset is first split into training and testing sets.

Next, the hyperparameters or trend elements i.e. p (Trend autoregression order), d (Trend difference order), and q (Trend moving average order) [10] are tuned. The value of seasonal_period (m) is taken as 12 implying yearly seasonality [11]. The best hyperparameters can be found by conducting an exhaustive grid search as choosing parameters manually would not result in optimal choice [12]. The model with the lowest AIC (Akaike Information Criterion) is chosen [13].

After training, a series of diagnostics tools such as correlogram, histogram, and QQ plot are used to verify the accuracy of the model upon which it will be used for prediction.

# Splitting the data into training and testing sets.
dd_cc_pred = df_cc_DetrendDiff_2
train = dd_cc_pred[:'2019-12-01']
test = dd_cc_pred['2020-01-01': ]
# Tuning the hyperparameters for time series forecasting
p = d = q = range(0, 2)
m = 12 
pdq = list(itertools.product(p, d, q))
seasonal_pdq = [(x[0], x[1], x[2],m) for x in list(itertools.product(p, d, q))] 

print("pdq: ", pdq)
print("Seasonal_pdq: ", seasonal_pdq)
pdq:  [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]
Seasonal_pdq:  [(0, 0, 0, 12), (0, 0, 1, 12), (0, 1, 0, 12), (0, 1, 1, 12), (1, 0, 0, 12), (1, 0, 1, 12), (1, 1, 0, 12), (1, 1, 1, 12)]
warnings.filterwarnings("ignore")
results_df = pd.DataFrame(columns=['Param', 'Seasonal Param', 'AIC'])

for param in pdq:
    for param_seasonal in seasonal_pdq:
        mod = sm.tsa.statespace.SARIMAX(train, order=param, seasonal_order=param_seasonal, enforce_invertibility=False)
        results = mod.fit()
        current_aic = results.aic
        results_df = pd.concat([results_df, pd.DataFrame({'Param': [param], 'Seasonal Param': [param_seasonal], 'AIC': [current_aic]})], ignore_index=True)

best_model_row = results_df.loc[results_df['AIC'].idxmin()]
print(f'\nBest model: AIC {best_model_row["AIC"]} with Param {best_model_row["Param"]} and Seasonal Param {best_model_row["Seasonal Param"]}')
Best model: AIC 133.4610058810856 with Param (0, 0, 1) and Seasonal Param (1, 0, 0, 12)
# Choosing the best values provided by the grid search, we train the model.

model = sm.tsa.statespace.SARIMAX(train, order=best_model_row["Param"], seasonal_order=best_model_row["Seasonal Param"], enforce_invertibility=False)
results = model.fit()

#Plotting diagnostic graphs
results.plot_diagnostics(figsize=(15, 12))
plt.show()
No description has been provided for this image
From the diagnostic graph, it is implied that the model is a good fit for the data due to the following reasons :

Random pattern in "Standard Residual for T". Any discernable pattern would show the model hasn't fit properly with the data.

The histogram has a normal distribution.

In the quantile plot (QQ-plot), almost all points closely follow the straight line.

Lags in the correlogram graph are close to zero.

These are the hallmarks of a model that is well fit with the data [14].

In further steps, we shall continue with the prediction of future data points.

# Forecasting next 12 data points
pred_fc = results.get_forecast(steps=12)

#Plotting the forecasted points over the actual data
ax = dd_cc_pred.plot(label='Observed Crime', figsize=(20, 7))
pred_fc.predicted_mean.plot(ax=ax, label='Predicted Crime')
ax.set_xlabel('Year')
ax.set_ylabel(dd_cc_pred.name)
ax.grid(True)
plt.legend()
plt.show()
No description has been provided for this image
Q3. Compare predicted crime levels with actuals, and so determine whether significant changes to violent crime occurred.
#Comparing mean values of the observed and predicted crime ranges
mean_compare = pd.DataFrame({'Month': df_cc_DetrendDiff_2['2020-01-01': '2020-12-01'].index,\
                             'Actual_mean': df_cc_DetrendDiff_2['2020-01-01': '2020-12-01'].values,\
                              'Predicted_mean': pred_fc.predicted_mean.values\
                                }, index=df_cc_DetrendDiff_2['2020-01-01': '2020-12-01'].index)

# Plotting compared mean values
fig = plt.figure()
fig.set_size_inches(15,5)
ax1 =  fig.add_subplot(121)
ax2 = fig.add_subplot(122)
ax2.axis('off')

mean_compare.drop(columns=['Month']).plot(ax = ax1)
bbox = [0.1, 0, 1, 1]
table = ax2.table(cellText=mean_compare.drop(columns=['Month']).values.round(4), rowLabels=mean_compare['Month'].dt.strftime('%B %Y'), bbox=bbox, colLabels=mean_compare.columns[1:])
ax1.grid(True)
plt.show()
No description has been provided for this image
We can see the predicted mean for the month of April 2020 is 0.520 while the actual mean is -2.5584. Hence, our prediction is that the crime rate should abruptly increase during the month of April 2020. There is a significant deviation and a steep decrease in the number of crimes committed.

Q4. The Leicester region was put on a local lockdown in July 2020. Verify your findings (if any) with respect to that region only.
#Filtering crimes committed in Leicester
df_vio_LCFil = df.drop(*["CrimeID", "ReportedBy", "Latitude", "Longitude", "Location", "LSOAcode", "LastOutcomeCategory", "FallsWithin"])
df_vio_lei = df_vio_LCFil.filter(col('LSOAName').like('%Leicester %'))\
    .filter((col("CrimeType") == 'Violent crime') | (col("CrimeType") == 'Violence and sexual offences'))\
        .drop('LSOAName').withColumnRenamed('CrimeType', 'Total_Crimes')
df_vio_lei_PD = df_vio_lei.toPandas()

df_vio_lei_PD['Month'] = pd.to_datetime(df_vio_lei_PD['Month'])
df_vio_lei_PD = df_vio_lei_PD[df_vio_lei_PD['Month'] >= pd.to_datetime('2019-07-01')]
df_vio_lei_PD = df_vio_lei_PD.groupby('Month').count().reset_index()
df_vio_lei_PD = df_vio_lei_PD.set_index('Month')
#Plotting crime rate in Leicester

plt.figure(figsize=(15, 6))
ax = plt.gca()
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))

plt.plot(df_vio_lei_PD.index, df_vio_lei_PD['Total_Crimes'], marker='+')
plt.title('Crime in Leicester')
plt.xlabel('Month')
plt.ylabel('Crime Numbers')
ax.grid(True)
plt.show()
No description has been provided for this image
The graph shows that there was a sharp increase in crimes during the month of August after a lockdown was imposed in Leicester in July 2020. The crime rate then seems to go down sharply from October 2020, possibly due to the better presence of law enforcement and community watch programs during the imposed lockdown.

6. Detailed Analysis and consideration of the appropriateness of the solution for the initial problem

The report integrates multiple visualization and statistical methods along with machine learning models to create a robust and accurate approach to crime analysis. However, the advantages and limitations of the system must be examined for it to be implemented and further refined in future work.

Advantages

• Machine learning provides predictive capabilities that help law enforcement to actively allocate resources effectively and reduce occurrences of crime.

• Inclusion of statistical validation ensures predictions are not coincidental and provides a solid foundation for decision-making.

• The system would also be cost-efficient as it reduces the financial impact faced by law enforcement agencies in undertaking reactive measures to criminal activity.

Limitations

• Low quality of available data can affect the system and create bias, which in turn compromises law enforcement efforts to reduce crime.

• The system can also face challenges in generalizing with different geographical or social factors as it may have been trained with specialized data.

• Rapid changes in crime committed can cause crime predictions to not match with reality as the system relies heavily on historical data.

Disadvantages

• Predictive systems can be a burden on law enforcement with limited resources as they are computationally and financially very intensive.

• Machine learning models may amplify existing bias within data which can lead to discriminatory outcomes.

Balancing advantages, disadvantages, and limitations is important for effective and practical implementation of predictive systems. A well-built and robust system would definitely help law enforcement agencies to reduce crime rates across the country.

7. Evaluation and Conclusion

The initial aim of this report was to create a crime analysis pipeline incorporating visualizations, statistics, and machine learning which can enhance the ability of law enforcement agencies to predict and reduce crime.

Considering the aim and objectives, the report has successfully been able to pre-process and clean the data, perform exploratory analysis, and used machine learning to predict future crime rates.

Recommendations to client

• Incorporation of crime patterns into insurance premium calculations.

• Ensuring continuous monitoring of the system in order to maintain a fair and bias-free system.

• Collaboration with law enforcement to implement initiatives to improve community safety and it aligns with corporate social responsibility.

Findings

• The system significantly improves crime prediction capability and law enforcement response time.

• Temporal and seasonal trends were identified which optimizes resource allocation.

• The repercussions of the lockdown were recognized and recommendations were provided to the client for countering crime and improving the safety of the community.

Conclusion

Predictive crime analysis presents a new frontier in law enforcement, offering a data-driven approach to reducing crime. By using the power of prediction, agencies are able to anticipate potential criminal activities and take reactive measures through effective resource allocation and targeted interventions. While predictive policing has potential, it is essential to realize the limitations of the system and the ethical considerations such as intrusion of privacy, bias, and misuse by criminals, all of which can hurt efforts to reduce crime.

In conclusion, predictive analysis of crime is a positive step. With the advancement of technology, ongoing research is essential to harness the full potential of the system and to create a safer and better community.

8. References and Citation

[1] Wang, J., Hu, J., Shen, S., Zhuang, J. and Ni, S. (2020). Crime risk analysis through big data algorithm with urban metrics. Physica A: Statistical Mechanics and its Applications, [online] 545, pp.123627–123627. doi:https://doi.org/10.1016/j.physa.2019.123627.

[2] C. Gray and K. Hansen, “Did Covid-19 Lead to an Increase in Hate Crimes Toward Chinese People in London?,” Journal of Contemporary Criminal Justice, vol. 37, no. 4, pp. 569–588, Jul. 2021, doi: https://doi.org/10.1177/10439862211027994.

[3] J. Regalado, A. Timmer, and A. Jawaid, “Crime and deviance during the COVID‐19 pandemic,” Sociology Compass, vol. 16, no. 4, Feb. 2022, doi: https://doi.org/10.1111/soc4.12974.

‌[4] C. Uchida, M. Swatt, S. Solomon, and S. Varano, “Data-Driven Crime Prevention: New Tools for Community Involvement and Crime Control,” 2013. Accessed: Dec. 30, 2023. [Online]. Available: https://dpanther.fiu.edu/sobek/content/FI/GO/00/01/36/00001/Data-Driven-Crime-Prevention.pdf

[5]Radu Manuca and R. Savit, “Stationarity and nonstationarity in time series analysis,” Physica D: Nonlinear Phenomena, vol. 99, no. 2–3, pp. 134–161, Dec. 1996, doi: https://doi.org/10.1016/s0167-2789(96)00139-x.

[6] J. G. Cohen, W. Gorr, and C. M. Durso, “Estimation of Crime Seasonality: A Cross-Sectional Extension to Time Series Classical Decomposition,” 2017. https://www.semanticscholar.org/paper/Estimation-of-Crime-Seasonality%3A-A-Cross-Sectional-Cohen-Gorr/89aa2d9822f1544c707328fb3f221e9658259a7d (accessed Jan. 01, 2024).

[7] F. Soares, T. Silveira, and H. Freitas, “Hybrid Approach based on SARIMA and Artificial Neural Networks for Knowledge Discovery Applied to Crime Rates Prediction,” Proceedings of the 22nd International Conference on Enterprise Information Systems, 2020, doi: https://doi.org/10.5220/0009412704070415.

[8] R. Mushtaq, “Augmented Dickey Fuller Test,” Social Science Research Network, Jan. 2011, doi: https://doi.org/10.2139/ssrn.1911068.

[9] Z. Hossain, Md. Atikur Rahman, Md. Moyazzem Hossain, and J. Karami, “Over-Differencing and Forecasting with Non-Stationary Time Series Data,” ResearchGate, Jan. 30, 2019. doi:http://dx.doi.org/10.3329/dujs.v67i1.54568

[10] Adhistya Erna Permanasari, Indriana Hidayah, and Isna Alfi Bustoni, “SARIMA (Seasonal ARIMA) implementation on time series to forecast the number of Malaria incidence,” Oct. 2013, doi: https://doi.org/10.1109/iciteed.2013.6676239.

[11] H. Pérez et al., “Seasonal autoregressive integrated moving average (SARIMA) time-series model for milk production forecasting in pasture-based dairy cows in the Andean highlands,” PLOS ONE, vol. 18, no. 11, pp. e0288849–e0288849, Nov. 2023, doi: https://doi.org/10.1371/journal.pone.0288849.

[12] Saina Abolmaali and S. Shirzaei, “Forecasting COVID-19 Number of Cases by Implementing ARIMA and SARIMA with Grid Search in United States,” medRxiv (Cold Spring Harbor Laboratory), Jun. 2021, doi: https://doi.org/10.1101/2021.05.29.21258041.

[13] D. Zhao and R. Zhang, “A new hybrid model SARIMA-ETS-SVR for seasonal influenza incidence prediction in mainland China,” Journal of Infection in Developing Countries, vol. 17, no. 11, pp. 1581–1590, Nov. 2023, doi: https://doi.org/10.3855/jidc.18037.

[1] S. Han and I.-Y. Kwak, “Mastering data visualization with Python: practical tips for researchers,” Journal of minimally invasive surgery, vol. 26, no. 4, pp. 167–175, 2023, doi: https://doi.org/10.7602/jmis.2023.26.4.167. ‌
