# MACHINE-LEARNING-LESSONS-1-2-PRACTICAL-WORK-AND-DOCUMENTATION
1. INTRODUCTION
In this task, I worked through Lessons 1 and 2 of the Machine Learning module by following the practical instructions and Python code provided in the learning materials. The main purpose was to understand how to work with a dataset, explore the information it contains, prepare the data for machine learning and begin building a model that can make predictions.

For this practical exercise, I worked with the Melbourne Housing Dataset, which contains information about houses and their prices. I used Python and the Pandas library to load and examine the dataset, select the important columns and prepare the information needed to train a machine learning model.
2. LESSON 1 – LOADING AND EXPLORING THE DATASET
Importing the Pandas Library
The first thing I did was import the Pandas library using:
import pandas as pd



Pandas is a Python library that helps us work with data. It allows us to organise information into tables, read files, examine datasets and perform different data operations. I used pd as a shorter name for Pandas so that I could easily access its functions throughout the notebook.
Loading the Dataset
After importing Pandas, I loaded the Melbourne housing dataset using:
import pandas as pddf = pd.read_csv(r"C:\Users\h\OneDrive\VEPHLA DOCUMENT\DATA ANALYTICS SCHOOL\melb_data.csv")



I used the read_csv() function to open the CSV file and store its contents inside a variable called df.

The variable df represents a DataFrame. A DataFrame is a table containing rows and columns, similar to a spreadsheet. After loading the file, I entered df to display the dataset and check that the information had been loaded successfully.
Understanding the DataFrame
I used the following code:
df
<img width="1765" height="687" alt="image" src="https://github.com/user-attachments/assets/fe63e122-6d6a-40db-8571-227cb4b1a427" />



This displayed the dataset so that I could see the information it contained. It helped me become familiar with the structure of the data and understand how the housing information was arranged in rows and columns.
Summarising the Dataset
Next, I worked with the describe() function:
df = df.describe()df

<img width="1726" height="480" alt="image" src="https://github.com/user-attachments/assets/eed7ee11-53ad-4f12-a4c2-01b7292a218c" />


The describe() function provides a statistical summary of the numerical columns in a dataset. It displays information such as the count, mean, standard deviation, minimum, maximum and quartiles.

This helped me understand the general characteristics of the numerical information in the dataset without having to examine every single row individually.
Checking the Dataset Columns
I used:
df.columns



This command displays the names of the columns available in the DataFrame. It is useful because it helps me identify the different types of information contained in the dataset and understand which columns may be useful for the machine learning task.
Removing Missing Values
I also practised removing rows containing missing values using:
df = df.dropna(axis=0)df



The dropna() function removes missing values from the dataset. The axis=0 setting tells Python to remove rows that contain missing values.

This step is important because missing information can affect data analysis and cause problems when preparing data for a machine learning model.

I learned that cleaning a dataset helps improve the quality of the information being used.
3. LESSON 2 – PREPARING DATA FOR MACHINE LEARNING
In Lesson 2, I continued working with the Melbourne housing dataset. The main focus was selecting the information needed to train a machine learning model.
Loading the Dataset Again
I started by importing Pandas and loading the original dataset again:
import pandas as pddf = pd.read_csv(r"C:\Users\h\OneDrive\VEPHLA DOCUMENT\DATA ANALYTICS SCHOOL\melb_data.csv")



I loaded the dataset again because I needed the original housing information for the next steps.

This was important because the previous lesson included assigning the summary produced by describe() back to df. Reloading the CSV allowed me to work with the original dataset again.
Selecting the Target Variable
I then selected the Price column using:
y = df["Price"]

<img width="1245" height="642" alt="image" src="https://github.com/user-attachments/assets/a6779d0a-6b9e-47a2-b1a2-9b7254b3d18a" />


The target variable is the information that the machine learning model is expected to predict.

In this exercise, the target variable is the house price. I stored it inside a variable called y because the model will use this information as the correct answers during training.

I displayed it using:
y



This allowed me to see the house prices selected from the dataset.
Understanding the Features
Next, I learned about features and how they are used in machine learning.

Features are the columns containing information that helps a model make predictions.

In this practical exercise, I selected five features from the Melbourne housing dataset:
x = df_features = ['Rooms', 'Bathroom', 'Lattitude', 'Longtitude', 'Landsize']

<img width="1212" height="682" alt="image" src="https://github.com/user-attachments/assets/c7a025cb-fe22-4239-8b30-201b04f910b8" />


These five features represent different details about each property.

Rooms: This shows the number of rooms in a property.

Bathroom: This shows the number of bathrooms in the property.

Lattitude: This represents the geographical latitude of the property's location.

Longtitude: This represents the geographical longitude of the property's location.

Landsize: This represents the size of the land belonging to the property.

I selected these columns because they contain information that may help the model understand the relationship between property characteristics and house prices.
Creating the Feature Dataset
After selecting the feature names, I used:
x = df[df_features]



This command selects the five columns from the original dataset and stores them inside a new variable called x.

The difference between x and y is that x contains the information used to make predictions, while y contains the actual house prices the model is trying to predict.
Summarising the Selected Features
I used:
x.describe()

<img width="1066" height="470" alt="image" src="https://github.com/user-attachments/assets/5e231fae-4388-4464-8e73-718726e1fbb3" />


This command provides a statistical summary of the selected features.

It helped me understand the numerical information in the columns, including their minimum values, maximum values, averages and other statistical details.

This is useful because it allows me to examine the selected information before using it to train the model.
Eyeballing the Dataset
Another technique I learned was called eyeballing.

Eyeballing means looking directly at the actual rows in a dataset to check whether the information looks correct and reasonable.

I used:
x.head()

<img width="1116" height="702" alt="image" src="https://github.com/user-attachments/assets/c92d15be-45e8-4d8a-ba9a-04d4a67cebdc" />


The head() function displays the first five rows of the dataset by default.

I also used:
x.head(15)



This displays the first fifteen rows instead of just five.

This technique is important because summary statistics do not always show everything about a dataset. Looking at the actual rows helps me notice unusual values, incorrect entries or information that may need further attention.
4. BUILDING THE MACHINE LEARNING MODEL
After preparing the dataset, I moved on to building a machine learning model.

The learning material introduced the following five stages:
1. Define
2. Fit
3. Predict
4. Validate
5. Evaluate
These stages explain the general process involved in building and checking a machine learning model.
Importing the Decision Tree Regressor
I started by importing the Decision Tree Regressor from Scikit-learn:
from sklearn.tree import DecisionTreeRegressor



Scikit-learn is a Python library that provides tools for machine learning.

A Decision Tree Regressor is an algorithm used to predict numerical values, such as house prices.

I learned that a regressor predicts numbers, while a classifier predicts categories. For example, predicting a house price is a regression task, while classifying a house as cheap or expensive is a classification task.
STEP 1 – DEFINE
The first step was defining the model.

I used:
df_model = DecisionTreeRegressor(random_state=1)



This creates a new Decision Tree Regressor model.

At this stage, the model has been created, but it has not learned anything from the dataset yet.

The random_state=1 setting helps make the model's results repeatable. It controls the random choices made during the model-building process so that running the same code again can produce consistent results.

I also practised creating another model using:
melbourne_model = DecisionTreeRegressor(random_state=1)

<img width="1352" height="580" alt="image" src="https://github.com/user-attachments/assets/20fd8ace-69f5-46fa-8de2-ca4375bd9e45" />


This helped me understand how to define a machine learning model and store it inside a variable.
STEP 2 – FIT (TRAINING)
The next step was fitting the model, which is also known as training.

I used:
df_model.fit(x, y)



The fit() function trains the model using the selected features and target variable.

In this exercise, x contains the five property features, while y contains the actual house prices.

The model studies the information provided and learns patterns that can help it estimate house prices.

For example, it can learn how the number of rooms, bathrooms and land size relate to the prices of different properties.

The Decision Tree works by creating different decision points or splits based on the information in the dataset. These splits help it separate properties into groups and produce predicted prices.

This is the actual learning stage because the model uses the available examples to learn relationships between the features and the target variable.

Note: The supplied notebook demonstrates defining and fitting the model. Although it introduces Predict, Validate and Evaluate as the wider modelling process, it does not contain completed code for those remaining stages.
5. METHODS AND TECHNIQUES USED
Throughout the practical exercise, I worked with different Python methods and machine learning techniques.

Pandas: I used Pandas to load, organise and examine the Melbourne housing dataset.

DataFrame: I learned how information is stored in rows and columns using a DataFrame.

read_csv(): I used this function to load the CSV dataset into Python.

describe(): I used this method to generate statistical summaries of numerical columns.

columns: I used this to identify the names of the columns available in the dataset.

dropna(): I practised removing rows containing missing values.

Target Variable: I selected the Price column as the value the model is expected to predict.

Features: I selected Rooms, Bathroom, Lattitude, Longtitude and Landsize as the input information for the model.

head(): I used this method to display the first five or fifteen rows and inspect the dataset directly.

Decision Tree Regressor: I used this machine learning algorithm to create a model for predicting numerical values.

Define: I created the Decision Tree Regressor model.

Fit: I trained the model using the selected features and actual house prices.
6. CHALLENGES FACED AND HOW I UNDERSTOOD THEM
During this practical exercise, I came across some concepts that required more attention before I could fully understand how they worked.

One of the things I needed to understand was how to load a dataset into Python and store it inside a variable. At first, I had to become familiar with the meaning of df and why the dataset was stored inside it. As I followed the practical steps, I understood that df represents a DataFrame and that it allows me to access and work with the information in the CSV file.

Another area I needed to understand was the describe() function. I learned that it does not display the entire dataset but instead produces a statistical summary of the numerical information. Understanding the difference between displaying the original dataset and displaying its summary helped me understand why these two operations are useful for different purposes.

I also had to pay attention to how variables are assigned. For example, when I used df = df.describe(), the variable df was reassigned to the summary table. This meant that it no longer contained the original housing records. I understood why the original CSV file needed to be loaded again before continuing with Lesson 2.

Understanding the difference between features and the target variable was another important part of the exercise. I learned that the target variable represents what the model is trying to predict, while the features provide the information the model uses to make that prediction. In this case, the house price was the target, while the five selected property details were the features.

I also needed to understand what eyeballing meant and why it was included in the practical exercise. I learned that looking at actual rows helps me check the information directly instead of depending only on statistical summaries. Using head() and head(15) made this easier to understand.

Finally, understanding how the Decision Tree Regressor works required me to pay attention to the difference between defining and fitting a model. I learned that defining creates the model, while fitting allows it to learn from the available data. This helped me understand that a model does not automatically know how to make predictions simply because it has been created. It must first be trained using the appropriate information.
7. WHAT I LEARNED FROM LESSONS 1 AND 2
These two lessons helped me understand the foundation of machine learning and how Python can be used to prepare data for predictive modelling.

I learned how to import Pandas, load a CSV file, examine a dataset, generate statistical summaries and work with missing values. I also learned how to select specific columns from a dataset and organise them into features and a target variable.

One of my major takeaways was understanding that the quality and preparation of data are important before training a machine learning model. A model needs relevant information to learn useful patterns and produce predictions.

I also gained a better understanding of the Decision Tree Regressor and how it can be used to predict numerical values. Learning about the Define and Fit stages helped me understand how a model is created and how it learns from examples.

Overall, this practical exercise improved my understanding of how data preparation connects with machine learning. It also gave me more confidence in working with Python code and understanding the purpose of each step in a machine learning workflow.
8. CONCLUSION
In conclusion, Lessons 1 and 2 provided me with practical knowledge of the early stages of machine learning. I worked with the Melbourne Housing Dataset, explored its information, selected important features, identified the target variable and created a Decision Tree Regressor.

The exercise helped me understand that machine learning requires a clear process, starting with understanding the data and preparing it before training a model. I now have a better understanding of how the different Python methods and machine learning techniques work together to prepare data and begin building a predictive model.
