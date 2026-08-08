import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

def generate_dirty_data(num_rows=1000, output_file='raw_sales_data.csv'):
    np.random.seed(42)
    random.seed(42)
    
    # Generate dates
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=random.randint(0, 365)) for _ in range(num_rows)]
    
    # Generate customer IDs
    customer_ids = np.random.randint(1000, 1500, size=num_rows)
    
    # Generate product categories
    categories = ['Electronics', 'Clothing', 'Home & Kitchen', 'Sports', 'Toys']
    product_categories = [random.choice(categories) for _ in range(num_rows)]
    
    # Generate sales amounts (normal distribution)
    sales = np.random.normal(loc=150, scale=50, size=num_rows)
    sales = np.maximum(sales, 10) # Ensure no negative sales
    
    # Generate quantities
    quantities = np.random.randint(1, 10, size=num_rows)
    
    # Create DataFrame
    df = pd.DataFrame({
        'TransactionID': range(1, num_rows + 1),
        'Date': dates,
        'CustomerID': customer_ids,
        'Category': product_categories,
        'SalesAmount': sales,
        'Quantity': quantities
    })
    
    # Introduce "dirty" data elements
    
    # 1. Missing Values
    # Set ~5% of CustomerIDs to NaN
    df.loc[df.sample(frac=0.05, random_state=1).index, 'CustomerID'] = np.nan
    # Set ~10% of SalesAmount to NaN
    df.loc[df.sample(frac=0.10, random_state=2).index, 'SalesAmount'] = np.nan
    # Set ~5% of Category to NaN
    df.loc[df.sample(frac=0.05, random_state=3).index, 'Category'] = np.nan
    
    # 2. Outliers
    # Introduce extremely high sales amounts for ~2% of the data
    outlier_indices = df.sample(frac=0.02, random_state=4).index
    df.loc[outlier_indices, 'SalesAmount'] = df.loc[outlier_indices, 'SalesAmount'] * random.uniform(5, 10)
    
    # Introduce a few negative sales amounts (errors)
    error_indices = df.sample(frac=0.01, random_state=5).index
    df.loc[error_indices, 'SalesAmount'] = -100
    
    # 3. Duplicates
    # Duplicate ~5% of the rows
    duplicates = df.sample(frac=0.05, random_state=6)
    df = pd.concat([df, duplicates], ignore_index=True)
    
    # 4. Inconsistent Formatting
    # Mess up some categories (lower case, extra spaces)
    messy_categories = {
        'Electronics': ['electronics', '  Electronics  ', 'ELECTRONICS'],
        'Clothing': ['clothing', 'Cloth '],
        'Home & Kitchen': ['home & kitchen', 'Home and Kitchen'],
        'Sports': [' sports '],
        'Toys': ['TOYS']
    }
    
    def mess_up_category(cat):
        if pd.isna(cat):
            return cat
        if random.random() < 0.2 and cat in messy_categories: # 20% chance to mess up
            return random.choice(messy_categories[cat])
        return cat
        
    df['Category'] = df['Category'].apply(mess_up_category)
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    print(f"Generated {len(df)} rows of dirty data and saved to '{output_file}'")

if __name__ == "__main__":
    generate_dirty_data()
