import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from datetime import datetime
import os

def prepare_data():
    # 1. Load dataset
    data_path = 'superkart_project/data/superkart.csv'
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    
    df = pd.read_csv(data_path)
    print(f"Loaded dataset with shape: {df.shape}")

    # 2. Replicate the feature engineering steps from EDA
    # Extract product categories
    df['product_category'] = df['Product_Id'].str[:2]
    
    # Unify sugar content labels
    df['Product_Sugar_Content'] = df['Product_Sugar_Content'].replace(['Reg', 'reg'], 'Regular')
    
    # Calculate Store Age
    current_year = datetime.now().year
    df['Store_Age'] = current_year - df['Store_Establishment_Year']
    
    # 3. Remove unnecessary columns
    # We drop original identifiers and Store_Establishment_Year
    cols_to_drop = ['Product_Id', 'Store_Establishment_Year']
    df.drop(columns=cols_to_drop, inplace=True, errors='ignore')
    
    # Reorder columns to match original EDA order
    current_cols = df.columns.tolist()
    current_cols.remove('product_category')
    current_cols.remove('Store_Age')
    store_size_idx = current_cols.index('Store_Size')
    current_cols.insert(store_size_idx, 'Store_Age')
    new_column_order = ['product_category'] + current_cols
    df = df[new_column_order]
    
    # 4. Split data into train and test sets (80/20 split)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # 5. Save splits locally as CSVs
    train_path = 'superkart_project/data/train.csv'
    test_path = 'superkart_project/data/test.csv'
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Successfully saved training set ({train_df.shape}) to {train_path}")
    print(f"Successfully saved testing set ({test_df.shape}) to {test_path}")

if __name__ == '__main__':
    prepare_data()
