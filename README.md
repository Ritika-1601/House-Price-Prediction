
# 🏡 House Price Prediction

### A Machine Learning Based Web Application

<p align="center">
  <b>Predict House Prices Using Machine Learning Algorithms</b>
</p>

---

## 📌 Project Overview

House Price Prediction is a machine learning based web application developed using Python and Flask. It predicts house prices based on different property features such as area, number of bedrooms, bathrooms, stories, parking facilities and furnishing status.

The project implements two machine learning algorithms, Linear Regression and Decision Tree Regression, using two different datasets to compare their performance.

The application provides an interactive interface where users can enter house details, get predicted prices, view model evaluation results and maintain their prediction history.

## 🎯 Project Objectives

- To predict house prices using machine learning.
- To understand and implement Linear Regression and Decision Tree Regression.
- To compare the performance of different algorithms.
- To develop a user-friendly web application using Flask.
- To display model evaluation metrics and prediction results.
- To maintain and manage prediction history.

## ✨ Features

- **House Price Prediction:** Predict house prices based on user-entered property details.
- **Multiple ML Algorithms:** Implementation of Linear Regression and Decision Tree Regression.
- **Two Datasets:** Model training and comparison using two different datasets.
- **Model Evaluation:** Display MAE, MSE, RMSE and R² score.
- **Data Visualization:** Actual vs Predicted graphs, correlation heatmaps and feature importance.
- **Prediction History:** Store previous house price predictions.
- **History Management:** Delete individual prediction records.
- **Dark Mode:** Switch between light and dark themes.
- **User-Friendly Interface:** Web-based interface developed using Flask, HTML and CSS.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Flask | Web application framework |
| Pandas | Data handling and preprocessing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning algorithms |
| Matplotlib | Data visualization |
| Seaborn | Heatmap visualization |
| Joblib | Saving and loading trained models |
| SQLite | Prediction history storage |
| HTML | Web page structure |
| CSS | Styling and layout |
| JavaScript | Frontend interactions |

## 🤖 Machine Learning Algorithms

### 1. Linear Regression

Linear Regression is a supervised machine learning algorithm used to predict continuous numerical values.

In this project, it is used to predict house prices based on property-related features.

### 2. Decision Tree Regression

Decision Tree Regression is a supervised machine learning algorithm that uses decision rules to predict continuous values.

It divides data into smaller groups based on feature conditions and generates predictions using the resulting tree structure.

## 📂 Datasets Used

### Dataset 1: Housing Price Dataset

- File: `Housing.csv`
- Records: 545
- Target variable: `price`
- Features include:
  - Area
  - Bedrooms
  - Bathrooms
  - Stories
  - Main road
  - Guest room
  - Basement
  - Hot water heating
  - Air conditioning
  - Parking
  - Preferred area
  - Furnishing status

### Dataset 2: Real Estate Valuation Dataset

- File: `House_Pridiction.csv`
- Records: 414 in the original UCI dataset
- Target variable: `Y house price of unit area`
- Features include:
  - Transaction date
  - House age
  - Distance to nearest MRT station
  - Number of convenience stores
  - Latitude
  - Longitude

**Note:** The Real Estate dataset contains price-per-unit-area values from Taiwan. Its target values are not in Indian Rupees.

## 📊 Model Performance Comparison

The following results were obtained using an 80:20 train-test split.

### Dataset 1: Housing.csv

| Evaluation Metric | Linear Regression | Decision Tree |
|---|---:|---:|
| MAE | 970,043 | 1,230,810 |
| MSE | 1,754,318,687,330.66 | 2,701,167,171,509.85 |
| RMSE | 1,324,507 | 1,643,523 |
| R² Score | 0.653 | 0.4656 |

**Result:** Linear Regression performed better on the Housing dataset.

### Dataset 2: Real Estate Valuation

| Evaluation Metric | Linear Regression | Decision Tree |
|---|---:|---:|
| MAE | 5.3054 | 4.4234 |
| MSE | 53.5056 | 35.2076 |
| RMSE | 7.3148 | 5.9336 |
| R² Score | 0.6811 | 0.7901 |

**Result:** Decision Tree Regression performed better on the Real Estate dataset.

### Conclusion of Model Comparison

The performance of a machine learning algorithm depends on the dataset. Linear Regression performed better on the Housing dataset, whereas Decision Tree Regression performed better on the Real Estate dataset.

The models are compared within their respective datasets because their target values have different units and scales.

## ⚙️ Project Workflow

1. Collect the datasets.
2. Load and inspect the data.
3. Perform data preprocessing.
4. Split the data into training and testing sets.
5. Train Linear Regression and Decision Tree models.
6. Evaluate models using MAE, MSE, RMSE and R² score.
7. Save trained models using Joblib.
8. Develop the Flask web application.
9. Accept house details from users.
10. Generate predicted prices and store prediction history.

## 📁 Project Structure

```text
House-Price-Prediction/
│
├── Linear_Regression/
│   ├── Housing.csv
│   ├── linear_regression.py
│   └── decision_tree_housing.py
│
├── Decision_Tree/
│   ├── House_Pridiction.csv
│   ├── decision_tree.py
│   └── linear_regression_real_estate.py
│
├── templates/
│   ├── home.html
│   ├── index.html
│   ├── evaluation.html
│   ├── about.html
│   └── history.html
│
├── static/
│   └── style.css
│
├── app.py
├── house_price_model.pkl
├── decision_tree_model.pkl
├── decision_tree_housing_model.pkl
├── linear_regression_real_estate.pkl
├── decision_tree_metrics.json
├── prediction_history.db
└── README.md
```

*Note: This structure represents the planned project layout. Keep only the files and folders that actually exist in your repository.*

## 💻 Installation and Setup

### Prerequisites

Install the following:

- Python 3.x
- Visual Studio Code
- pip

### Step 1: Clone the Repository

```bash
git clone https://github.com/Ritika-1601/House-Price-Prediction.git
```

### Step 2: Open Project Folder

```bash
cd House-Price-Prediction
```

### Step 3: Create Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Required Libraries

```bash
pip install flask pandas numpy scikit-learn matplotlib seaborn joblib
```

### Step 5: Run the Application

```bash
python app.py
```

### Step 6: Open in Browser


## 📈 Evaluation Metrics

The project uses the following evaluation metrics:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted values.
- **MSE (Mean Squared Error):** Measures the average squared difference between actual and predicted values.
- **RMSE (Root Mean Squared Error):** Measures the square root of the mean squared error.
- **R² Score:** Measures how well the model explains the variation in the target variable.

## 🔮 Future Scope

- Improve prediction accuracy using additional machine learning algorithms.
- Add more housing datasets from different locations.
- Develop user authentication and personalized dashboards.
- Add interactive charts and advanced data visualization.
- Deploy the application on a cloud hosting platform.
- Improve the user interface and mobile responsiveness.

## 🎓 Conclusion

The House Price Prediction project demonstrates the practical implementation of machine learning algorithms in a real-world application.

It provides house price predictions through a Flask-based web interface and compares Linear Regression and Decision Tree Regression using two datasets.

The project helped in understanding data preprocessing, model training, evaluation metrics, visualization and web application development.

## 👩‍💻 Author

**Ritika Bisht**

---

<p align="center">
  ⭐ If you find this project useful, consider giving it a star!
</p>
