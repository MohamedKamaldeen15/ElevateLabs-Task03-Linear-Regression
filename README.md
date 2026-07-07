# Linear Regression for House Price Prediction

## Project Overview

This repository contains **Task 03** of my **AI & Machine Learning Internship** at **Elevate Labs**. The objective of this project is to implement a **Linear Regression** model to predict house prices using various housing features.

The project demonstrates the complete machine learning workflow, including data preprocessing, model training, performance evaluation, visualization, and interpretation of regression coefficients.

## Objectives

* Load and explore the housing dataset
* Encode categorical variables
* Split data into training and testing sets
* Train a Linear Regression model
* Predict house prices
* Evaluate model performance using regression metrics
* Visualize prediction results and feature importance

## Dataset

**Dataset Used:** Housing.csv

The dataset contains information about residential properties, including:

* Area
* Bedrooms
* Bathrooms
* Stories
* Main Road Access
* Guest Room
* Basement
* Hot Water Heating
* Air Conditioning
* Parking
* Preferred Area
* Furnishing Status
* House Price (Target Variable)

## Technologies Used

* Python
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn

## Project Structure

ELEVATELABS-TASK03-LINEAR REGRESSION

Datasets/
Housing.csv

Notebook/
Linear_Regression.py

Results/
actual_vs_predicted.png
feature_importance.png
regression_line.png

README.md
requirements.txt
.gitignore

## Workflow

1. Import the dataset
2. Explore dataset structure
3. Encode categorical variables using Label Encoding
4. Split the dataset into training and testing sets
5. Train a Linear Regression model
6. Predict house prices
7. Evaluate model performance using:

   * Mean Absolute Error (MAE)
   * Mean Squared Error (MSE)
   * R² Score
8. Visualize:

   * Actual vs Predicted Prices
   * Regression Line
   * Feature Importance

## Evaluation Metrics

The model is evaluated using the following metrics:

* **Mean Absolute Error (MAE)** – Measures the average prediction error.
* **Mean Squared Error (MSE)** – Measures the average squared prediction error.
* **R² Score** – Indicates how well the model explains the variation in house prices.

## Visualizations

The project automatically generates and saves:

* Actual vs Predicted House Prices
* Regression Line
* Feature Importance Chart

## Key Learnings

Through this project, I learned:

* Data preprocessing for regression problems
* Feature encoding
* Train-test splitting
* Building Linear Regression models
* Evaluating regression performance
* Interpreting model coefficients
* Visualizing prediction results

## Future Improvements

* Apply One-Hot Encoding for categorical variables
* Perform feature selection
* Compare multiple regression algorithms
* Tune model parameters
* Explore advanced regression techniques

## Author

**Mohamed Kamaldeen**

AI & Machine Learning Intern

This project was completed as part of my AI & Machine Learning Internship to strengthen my understanding of regression analysis and predictive modeling using Python and Scikit-learn.
