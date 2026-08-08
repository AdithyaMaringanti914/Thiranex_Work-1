import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set visual styles
sns.set_theme(style="whitegrid")
plt.rcParams.update({'figure.max_open_warning': 0})

def analyze_and_clean_data(input_file='raw_sales_data.csv', output_dir='reports'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Loading data from {input_file}...")
    df = pd.read_csv(input_file)
    
    print("\n--- Initial Data Overview ---")
    print(df.info())
    print("\nMissing values before cleaning:")
    print(df.isnull().sum())
    
    # 1. Visualize Missing Data
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis', yticklabels=False)
    plt.title('Missing Data Heatmap (Before Cleaning)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '1_missing_data_heatmap.png'))
    plt.close()

    # 2. Visualize Outliers Before Cleaning
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=df['SalesAmount'])
    plt.title('Sales Amount Boxplot (Before Cleaning)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '2_sales_outliers_before.png'))
    plt.close()

    # ==========================
    # DATA CLEANING
    # ==========================
    print("\n--- Starting Data Cleaning ---")
    
    # A. Handle Duplicates
    initial_rows = len(df)
    df.drop_duplicates(inplace=True)
    print(f"Dropped {initial_rows - len(df)} duplicate rows.")

    # B. Handle Missing Values
    # Drop rows where CustomerID is missing (crucial info)
    df.dropna(subset=['CustomerID'], inplace=True)
    # Impute missing SalesAmount with the median
    sales_median = df['SalesAmount'].median()
    df['SalesAmount'] = df['SalesAmount'].fillna(sales_median)
    # Fill missing Categories with 'Unknown'
    df['Category'] = df['Category'].fillna('Unknown')
    
    print("Handled missing values.")

    # C. Standardize Text (Categories)
    df['Category'] = df['Category'].str.strip().str.title()
    # Fix 'Unknown' capitalization
    df['Category'] = df['Category'].replace('Unknown', 'Unknown')
    print("Standardized category formats.")

    # D. Handle Outliers and Errors (Negative values)
    # Remove negative sales
    df = df[df['SalesAmount'] > 0]
    
    # Cap outliers using IQR
    Q1 = df['SalesAmount'].quantile(0.25)
    Q3 = df['SalesAmount'].quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 1.5 * IQR
    
    # Cap the extreme values
    df.loc[df['SalesAmount'] > upper_bound, 'SalesAmount'] = upper_bound
    print(f"Capped extreme outliers above {upper_bound:.2f}.")

    # E. Data Types
    df['Date'] = pd.to_datetime(df['Date'])
    df['CustomerID'] = df['CustomerID'].astype(int)

    # Save cleaned data
    cleaned_file = 'cleaned_sales_data.csv'
    df.to_csv(cleaned_file, index=False)
    print(f"\nSaved cleaned dataset to '{cleaned_file}'")

    # ==========================
    # VISUALIZATION OF CLEANED DATA
    # ==========================
    print("\n--- Generating Visualizations ---")
    
    # 3. Sales Outliers After Cleaning
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=df['SalesAmount'])
    plt.title('Sales Amount Boxplot (After Cleaning)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '3_sales_outliers_after.png'))
    plt.close()

    # 4. Sales Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(df['SalesAmount'], bins=30, kde=True, color='skyblue')
    plt.title('Distribution of Sales Amounts')
    plt.xlabel('Sales Amount')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '4_sales_distribution.png'))
    plt.close()

    # 5. Sales by Category
    plt.figure(figsize=(12, 6))
    category_sales = df.groupby('Category')['SalesAmount'].sum().sort_values(ascending=False)
    sns.barplot(x=category_sales.index, y=category_sales.values, palette='viridis')
    plt.title('Total Sales by Category')
    plt.xticks(rotation=45)
    plt.ylabel('Total Sales')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '5_sales_by_category.png'))
    plt.close()

    # 6. Time Series Analysis (Monthly Sales)
    df_time = df.copy()
    df_time.set_index('Date', inplace=True)
    monthly_sales = df_time['SalesAmount'].resample('ME').sum()
    
    plt.figure(figsize=(14, 6))
    monthly_sales.plot(kind='line', marker='o', color='coral', linewidth=2)
    plt.title('Monthly Sales Trend')
    plt.xlabel('Date')
    plt.ylabel('Total Sales Amount')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '6_monthly_sales_trend.png'))
    plt.close()
    
    # 7. Correlation Heatmap
    # We only correlate numerical columns
    num_df = df[['SalesAmount', 'Quantity']]
    plt.figure(figsize=(6, 5))
    sns.heatmap(num_df.corr(), annot=True, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Correlation between Quantity and SalesAmount')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '7_correlation_heatmap.png'))
    plt.close()
    
    print(f"All visualizations saved in '{output_dir}/' directory.")

if __name__ == "__main__":
    analyze_and_clean_data()
