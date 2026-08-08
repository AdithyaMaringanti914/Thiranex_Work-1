import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Page config
st.set_page_config(page_title="Sales Data Dashboard", page_icon="📈", layout="wide")

st.title("📈 Sales Data Dashboard")
st.markdown("This dashboard demonstrates data cleaning and visualizations on our sales dataset.")

# Load Data
@st.cache_data
def load_data():
    if os.path.exists('cleaned_sales_data.csv'):
        return pd.read_csv('cleaned_sales_data.csv')
    elif os.path.exists('raw_sales_data.csv'):
        st.warning("Cleaned data not found. Loading raw data instead.")
        return pd.read_csv('raw_sales_data.csv')
    else:
        st.error("No data files found! Please run the data generation script.")
        return None

df = load_data()

if df is not None:
    # Sidebar
    st.sidebar.header("Filters")
    categories = st.sidebar.multiselect("Select Categories", options=df['Category'].dropna().unique(), default=df['Category'].dropna().unique())
    
    # Filter data
    filtered_df = df[df['Category'].isin(categories)]
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", len(filtered_df))
    col2.metric("Total Sales", f"${filtered_df['SalesAmount'].sum():,.2f}")
    col3.metric("Average Sale", f"${filtered_df['SalesAmount'].mean():,.2f}")
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Sales Distribution")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(filtered_df['SalesAmount'], bins=30, kde=True, color='skyblue', ax=ax)
        st.pyplot(fig)
        
        st.subheader("Sales by Category")
        fig, ax = plt.subplots(figsize=(8, 5))
        category_sales = filtered_df.groupby('Category')['SalesAmount'].sum().sort_values(ascending=False)
        sns.barplot(x=category_sales.index, y=category_sales.values, palette='viridis', ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)
        
    with col2:
        st.subheader("Monthly Sales Trend")
        filtered_df['Date'] = pd.to_datetime(filtered_df['Date'])
        df_time = filtered_df.copy()
        df_time.set_index('Date', inplace=True)
        monthly_sales = df_time['SalesAmount'].resample('ME').sum()
        
        fig, ax = plt.subplots(figsize=(8, 5))
        monthly_sales.plot(kind='line', marker='o', color='coral', linewidth=2, ax=ax)
        ax.grid(True, linestyle='--', alpha=0.7)
        st.pyplot(fig)
        
        st.subheader("Sales vs Quantity")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=filtered_df, x='Quantity', y='SalesAmount', hue='Category', palette='viridis', ax=ax)
        st.pyplot(fig)
        
    st.markdown("---")
    st.subheader("Data Preview")
    st.dataframe(filtered_df.head(100))

