import os
import pandas as pd
import numpy as np
import joblib
import mlflow
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import BaggingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error

def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    mape = mean_absolute_percentage_error(actual, pred)
    return rmse, mae, r2, mape

def train_model():
    # 1. Load splits
    train_df = pd.read_csv('superkart_project/data/train.csv')
    test_df = pd.read_csv('superkart_project/data/test.csv')
    
    X_train = train_df.drop('Product_Store_Sales_Total', axis=1)
    y_train = train_df['Product_Store_Sales_Total']
    X_test = test_df.drop('Product_Store_Sales_Total', axis=1)
    y_test = test_df['Product_Store_Sales_Total']
    
    # 2. Extract column definitions
    categorical_features = X_train.select_dtypes(include='object').columns.tolist()
    numerical_features = X_train.select_dtypes(include=np.number).columns.tolist()
    
    preprocessor_pipeline = make_column_transformer(
        (OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
        (StandardScaler(), numerical_features),
        remainder='passthrough'
    )
    
    # 3. Create training pipeline with Tuned Bagging Regressor
    pipeline = Pipeline(steps=[('preprocessor', preprocessor_pipeline),
                               ('regressor', BaggingRegressor(random_state=42))])
    
    param_grid = {
        'regressor__n_estimators': [50, 100],
        'regressor__max_features': [0.8, 1.0],
        'regressor__max_samples': [0.7, 0.8]
    }
    
    print("Starting Hyperparameter Tuning using GridSearchCV...")
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
    
    # Setup MLflow Experiment tracking
    mlflow.set_experiment("Superkart_Sales_Forecasting")
    
    with mlflow.start_run():
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        
        # Predict
        train_preds = best_model.predict(X_train)
        test_preds = best_model.predict(X_test)
        
        # Evaluate
        train_rmse, train_mae, train_r2, train_mape = eval_metrics(y_train, train_preds)
        test_rmse, test_mae, test_r2, test_mape = eval_metrics(y_test, test_preds)
        
        print(f"Best Parameters: {grid_search.best_params_}")
        print(f"Test R-squared: {test_r2:.4f}")
        
        # Log hyperparameters
        for param_name, param_val in grid_search.best_params_.items():
            mlflow.log_param(param_name, param_val)
            
        # Log metrics
        mlflow.log_metric("train_rmse", train_rmse)
        mlflow.log_metric("train_r2", train_r2)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("test_r2", test_r2)
        mlflow.log_metric("test_mape", test_mape)
        
        # Log model
        mlflow.sklearn.log_model(best_model, "model")
        
        # Save model locally inside the specified deployment folder
        deployment_model_path = 'superkart_project/deployment/best_model.joblib'
        joblib.dump(best_model, deployment_model_path)
        print(f"Best model successfully saved to: {deployment_model_path}")

if __name__ == '__main__':
    train_model()
