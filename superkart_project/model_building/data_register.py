import pandas as pd
import os

def register_dataset(csv_path):
    if not os.path.exists(csv_path):
        print(f"Dataset file {csv_path} does not exist.")
        return
    
    df = pd.read_csv(csv_path)
    expected_columns = [
        'Product_Id', 'Product_Weight', 'Product_Sugar_Content', 
        'Product_Allocated_Area', 'Product_Type', 'Product_MRP', 
        'Store_Id', 'Store_Establishment_Year', 'Store_Size', 
        'Store_Location_City_Type', 'Store_Type', 'Product_Store_Sales_Total'
    ]
    
    missing_columns = [col for col in expected_columns if col not in df.columns]
    
    print("--- Dataset Registration Summary ---")
    print(f"File path: {csv_path}")
    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    
    if len(missing_columns) == 0:
        print("Status: SUCCESS! All expected columns are present.")
    else:
        print(f"Status: WARNING! Missing expected columns: {missing_columns}")
        
if __name__ == '__main__':
    register_dataset('superkart_project/data/superkart.csv')
