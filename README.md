# House Price Estimation using Machine Learning

An end-to-end machine learning project for estimating median housing prices using the California Housing Dataset. The project covers exploratory data analysis, data preprocessing, feature engineering, supervised learning, dimensionality reduction, clustering, model evaluation, and an interactive Streamlit web application.

Developed as part of **AIT511 – Machine Learning Project-II** at **IIIT Bangalore**.

## Project Highlights

- Exploratory data analysis with 21 generated visualizations across the pipeline.
- Training and comparison of 10 regression models.
- Feature engineering and standardization.
- Dimensionality reduction using PCA and SVD.
- Housing region segmentation using K-Means and Gaussian Mixture Models.
- Model evaluation using MAE, RMSE, R², and cross-validation.
- Interactive Streamlit application for housing price estimation.

## Dataset

The project uses the **California Housing Dataset** from scikit-learn.

| Parameter | Description |
|---|---|
| Total records | 20,640 |
| Original input features | 8 |
| Target variable | MedHouseVal |
| Missing values | 0 |
| Duplicate records | 0 |
| Problem type | Regression |
| Training samples | 16,512 |
| Testing samples | 4,128 |

### Input Features

| Feature | Description |
|---|---|
| MedInc | Median income of households |
| HouseAge | Median house age |
| AveRooms | Average number of rooms per household |
| AveBedrms | Average number of bedrooms per household |
| Population | Population of the census block group |
| AveOccup | Average household occupancy |
| Latitude | Geographical latitude |
| Longitude | Geographical longitude |

**Target:** Median house value in units of $100,000.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Statistical Analysis | Statsmodels, SciPy |
| Web Application | Streamlit |
| Model Serialization | Joblib |
| Version Control | Git, GitHub |

## Project Workflow

```mermaid
flowchart TD
    A[California Housing Dataset] --> B[Exploratory Data Analysis]
    B --> C[Data Preprocessing]
    C --> D[Feature Engineering]
    D --> E[Train-Test Split]
    E --> F[Supervised Learning]
    E --> G[Unsupervised Learning]
    F --> H[Model Evaluation and Comparison]
    G --> I[PCA and Clustering Analysis]
    H --> J[Best Model Selection]
    J --> K[Streamlit Web Application]
```

## Exploratory Data Analysis

The dataset was analyzed to understand feature distributions, relationships, outliers and geographical patterns.

Key analyses include:

- Descriptive statistics.
- Missing value and duplicate detection.
- Target variable distribution.
- Feature distributions and skewness.
- Outlier detection using the IQR method.
- Pearson correlation analysis.
- Multicollinearity analysis.
- Geographical distribution of housing prices.
- Income-based housing price analysis.

### Key Findings

- Median income is the strongest individual feature correlated with housing prices, with a Pearson correlation of approximately 0.69.
- Geographical location plays an important role in housing prices.
- Several features exhibit significant right skewness.
- Approximately 4.7% of the target values are capped at $500,001.
- Outliers are present in average rooms, bedrooms, occupancy and population.

### Correlation Matrix

![Correlation Matrix](ML_Project2_HousePriceEstimation/plots/04_correlation_matrix.png)

### Geographical Analysis

![Geographical Analysis](ML_Project2_HousePriceEstimation/plots/06_geographic_analysis.png)

## Data Preprocessing and Feature Engineering

The following preprocessing techniques were implemented:

1. Outlier clipping.
2. Handling of capped target values by retaining the observations.
3. Feature engineering.
4. Log transformation of skewed features.
5. Train-test split using an 80:20 ratio.
6. Feature standardization using StandardScaler.

### Engineered Features

| Feature | Formula |
|---|---|
| BedroomRatio | AveBedrms / AveRooms |
| RoomsPerPerson | AveRooms / AveOccup |
| PopPerHousehold | Population / AveOccup |
| IncomePerRoom | MedInc / AveRooms |

Log transformations were applied to:

- AveRooms
- AveBedrms
- Population
- AveOccup

The final training dataset contains **12 input features**.

StandardScaler was fitted on the training dataset and then applied to the testing dataset.

## Supervised Learning Models

The following 10 regression approaches were implemented and evaluated:

1. Ordinary Least Squares (OLS)
2. Linear Regression
3. Polynomial Regression (Degree 2)
4. Ridge Regression
5. Lasso Regression
6. Bayesian Ridge Regression
7. Decision Tree Regressor
8. Bagging Regressor
9. Random Forest Regressor
10. Gradient Boosting Regressor

## Model Evaluation and Comparison

The models were evaluated using the following metrics:

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **R²:** Coefficient of Determination

### Test Dataset Results

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Ordinary Least Squares | 0.4869 | 0.6702 | 0.6572 |
| Linear Regression | 0.4869 | 0.6702 | 0.6572 |
| Polynomial Regression | 0.4240 | 0.6056 | 0.7201 |
| Ridge Regression | 0.4869 | 0.6702 | 0.6572 |
| Lasso Regression | 0.4869 | 0.6704 | 0.6571 |
| Bayesian Ridge | 0.4869 | 0.6702 | 0.6572 |
| Decision Tree | 0.4235 | 0.6304 | 0.6967 |
| Bagging Regressor | 0.3684 | 0.5427 | 0.7753 |
| Random Forest | 0.3324 | 0.5075 | 0.8035 |
| **Gradient Boosting** | **0.3026** | **0.4578** | **0.8401** |

MAE and RMSE are expressed in units of $100,000.

### Best Performing Model

**Gradient Boosting Regressor** achieved the best performance on the test dataset.

| Metric | Result |
|---|---:|
| Test R² Score | 0.8401 |
| Test MAE | $30,258 |
| Test RMSE | $45,776 |
| Mean 5-Fold Cross-Validation R² | 0.8345 |

The model explains approximately 84% of the variation in median housing values on the test dataset.

### Model Performance Visualization

![Model Comparison](ML_Project2_HousePriceEstimation/plots/12_model_comparison.png)

### Actual vs Predicted Values

![Actual vs Predicted](ML_Project2_HousePriceEstimation/plots/13_actual_vs_predicted.png)

### Feature Importance

![Feature Importance](ML_Project2_HousePriceEstimation/plots/15_feature_importance.png)

## Unsupervised Learning

In addition to regression, unsupervised learning techniques were implemented to explore underlying patterns in the housing dataset.

### Dimensionality Reduction

- Principal Component Analysis (PCA)
- Truncated Singular Value Decomposition (SVD)

PCA reduced the dimensionality from 12 features to 6 principal components while preserving approximately **91.8% of the total variance**.

![PCA Analysis](ML_Project2_HousePriceEstimation/plots/17_pca_analysis.png)

### Clustering

The following clustering algorithms were implemented:

- K-Means Clustering
- Gaussian Mixture Model (GMM)

| Algorithm | Selected Clusters | Selection Metric |
|---|---:|---|
| K-Means | 5 | Silhouette Score: 0.2117 |
| GMM | 10 | Bayesian Information Criterion |

These techniques were used to explore housing segments based on socioeconomic and geographical characteristics.

![Clustering Analysis](ML_Project2_HousePriceEstimation/plots/20_cluster_scatter.png)

## Streamlit Web Application

An interactive web application was developed using Streamlit.

The application provides four main sections:

### 1. Price Predictor

- Accepts housing-related input features.
- Allows users to select trained regression models.
- Estimates median housing prices in real time.

### 2. Model Comparison

- Compares regression model performance.
- Displays MAE, RMSE and R² metrics.
- Visualizes model evaluation results.

### 3. Data Explorer

- Provides interactive dataset exploration.
- Displays housing and geographical patterns.

### 4. EDA Plots

- Displays exploratory data analysis visualizations.
- Helps users understand feature distributions and relationships.

## Project Structure

```text
House_price_prediction/
│
├── README.md
│
└── ML_Project2_HousePriceEstimation/
    │
    ├── 01_EDA_and_Analysis.py
    ├── 02_Preprocessing_and_Feature_Engineering.py
    ├── 03_Model_Training_and_Comparison.py
    ├── 04_Unsupervised_Learning.py
    ├── 05_streamlit_app.py
    ├── 06_generate_report.py
    │
    ├── california_housing.csv
    ├── requirements.txt
    │
    ├── models/
    │   ├── best_model.pkl
    │   ├── scaler.pkl
    │   ├── feature_cols.pkl
    │   └── Other trained models
    │
    ├── plots/
    │   └── Generated visualizations
    │
    ├── reports/
    │   ├── 01_EDA_Report.txt
    │   ├── 02_Preprocessing_Report.txt
    │   ├── 03_Model_Training_Report.txt
    │   ├── 04_Unsupervised_Report.txt
    │   ├── FINAL_PROJECT_REPORT.txt
    │   └── model_comparison.csv
    │
    ├── X_train.csv
    ├── X_test.csv
    ├── X_train_scaled.csv
    ├── X_test_scaled.csv
    ├── y_train.csv
    └── y_test.csv
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/vermaarnish/House_price_prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd House_price_prediction/ML_Project2_HousePriceEstimation
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## Running the Application

The repository contains pretrained models, so retraining is not required to launch the Streamlit application.

```bash
python -m streamlit run 05_streamlit_app.py
```

Open the following URL in your browser:

```text
http://localhost:8501
```

If pretrained models fail to load because of library version incompatibilities, regenerate them using the training pipeline.

## Reproducing the Machine Learning Pipeline

To regenerate the preprocessing outputs, trained models, visualizations and reports, execute the following scripts sequentially:

```bash
python 01_EDA_and_Analysis.py
python 02_Preprocessing_and_Feature_Engineering.py
python 03_Model_Training_and_Comparison.py
python 04_Unsupervised_Learning.py
python 06_generate_report.py
```

## Limitations

- The dataset contains historical California housing data and does not represent current real estate market prices.
- Predictions represent median housing values for census block groups rather than the exact price of individual properties.
- The target variable is capped at approximately $500,000.
- Clustering results indicate exploratory segments rather than strongly separated groups.
- Training and application preprocessing should be consolidated into a shared pipeline to ensure consistent transformations.

## Future Improvements

- Hyperparameter optimization using GridSearchCV or RandomizedSearchCV.
- Evaluation of advanced models such as XGBoost and LightGBM.
- Model explainability using SHAP.
- Geographically grouped validation.
- Integration of more recent real estate datasets.
- Docker-based application deployment.
- Cloud deployment of the Streamlit application.

## Conclusion

This project demonstrates a complete machine learning workflow, from exploratory data analysis and feature engineering to model development, evaluation, unsupervised learning and interactive application development.

Among the evaluated regression models, Gradient Boosting achieved the best predictive performance with a test R² score of 0.8401.

## Academic Information

- **Institute:** International Institute of Information Technology Bangalore (IIIT-B)
- **Programme:** M.Tech Computer Science and Engineering
- **Course:** AIT511 – Machine Learning
- **Project:** Machine Learning Project-II
- **Team:** Athens

## Author

**Arnish Verma**

M.Tech Computer Science and Engineering, IIIT Bangalore

GitHub: [vermaarnish](https://github.com/vermaarnish)
