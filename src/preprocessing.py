import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_category_map(map_path):
    with open(map_path, 'r') as f:
        return json.load(f)

def clean_data(df):
    """
    Mandatory Cleaning Steps (perform in this exact order):
    1. Drop rows where CustomerID is null.
    2. Remove cancelled orders — any InvoiceNo starting with the letter "C".
    3. Remove rows where Quantity <= 0 or UnitPrice <= 0.
    4. Create column TotalPrice = Quantity * UnitPrice.
    5. Set the analysis 'snapshot date' to one day after the last invoice date in the dataset.
    """
    df = df.copy()
    
    # 1. Drop rows where CustomerID is null
    df = df.dropna(subset=['CustomerID'])
    df['CustomerID'] = df['CustomerID'].astype(int)
    
    # 2. Remove cancelled orders
    df['InvoiceNo'] = df['InvoiceNo'].astype(str)
    df = df[~df['InvoiceNo'].str.startswith('C')]
    
    # 3. Remove rows where Quantity <= 0 or UnitPrice <= 0
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    
    # 4. Create column TotalPrice = Quantity * UnitPrice
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
    
    # Convert InvoiceDate to datetime
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    
    return df

def assign_category_map(df, category_map):
    """
    Assign every StockCode to exactly one of the 5 categories (in priority order), or 'Other'.
    """
    df = df.copy()
    
    # In priority order:
    categories = ["Homeware", "Stationery", "Gadgets", "Decorations", "Kitchenware"]
    
    # Get unique stock codes and their descriptions to build a consistent mapping
    stock_desc = df.dropna(subset=['Description']).groupby('StockCode')['Description'].agg(lambda x: x.value_counts().index[0]).reset_index()
    
    def match_desc(desc):
        if not isinstance(desc, str):
            return "Other"
        desc_upper = desc.upper()
        for cat in categories:
            for keyword in category_map[cat]:
                if keyword in desc_upper:
                    return cat
        return "Other"
        
    stock_desc['Category'] = stock_desc['Description'].apply(match_desc)
    
    # Create dict mapping
    stock_cat_dict = dict(zip(stock_desc['StockCode'], stock_desc['Category']))
    
    # Map to transactions
    df['Category'] = df['StockCode'].map(stock_cat_dict).fillna('Other')
    return df

def calculate_customer_features(df, category_map, snapshot_date=None):
    """
    Calculate customer-level features:
    - Recency (R)
    - Frequency (F)
    - Monetary (M)
    - Product Diversity
    - Avg. Spend / Transaction
    - Category Spend % for each of the 5 categories
    """
    if snapshot_date is None:
        snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
        
    # Group by CustomerID
    cust_df = df.groupby('CustomerID').agg(
        LastInvoiceDate=('InvoiceDate', 'max'),
        Frequency=('InvoiceNo', 'nunique'),
        Monetary=('TotalPrice', 'sum'),
        ProductDiversity=('StockCode', 'nunique')
    ).reset_index()
    
    # Recency (R)
    cust_df['Recency'] = (snapshot_date - cust_df['LastInvoiceDate']).dt.days
    cust_df.drop(columns=['LastInvoiceDate'], inplace=True)
    
    # Avg. Spend / Transaction
    cust_df['AvgSpendPerTransaction'] = cust_df['Monetary'] / cust_df['Frequency']
    
    # Category Spend %
    categories = ["Homeware", "Stationery", "Gadgets", "Decorations", "Kitchenware", "Other"]
    for cat in categories:
        cat_spend = df[df['Category'] == cat].groupby('CustomerID')['TotalPrice'].sum().reset_index()
        cat_spend.rename(columns={'TotalPrice': f'{cat}_Spend'}, inplace=True)
        cust_df = cust_df.merge(cat_spend, on='CustomerID', how='left').fillna({f'{cat}_Spend': 0.0})
        
    for cat in categories[:-1]:  # omit 'Other' as required, we only standardize 5 categories
        cust_df[f'{cat}_SpendPct'] = (cust_df[f'{cat}_Spend'] / cust_df['Monetary']) * 100
        cust_df.drop(columns=[f'{cat}_Spend'], inplace=True)
    cust_df.drop(columns=['Other_Spend'], inplace=True)
    
    return cust_df

def split_customers(cust_df, random_state=42):
    """
    Split customers: 80% train, 10% validation, 10% test
    """
    train_ids, test_val_ids = train_test_split(cust_df['CustomerID'].unique(), test_size=0.2, random_state=random_state)
    val_ids, test_ids = train_test_split(test_val_ids, test_size=0.5, random_state=random_state)
    
    train_df = cust_df[cust_df['CustomerID'].isin(train_ids)].copy()
    val_df = cust_df[cust_df['CustomerID'].isin(val_ids)].copy()
    test_df = cust_df[cust_df['CustomerID'].isin(test_ids)].copy()
    
    return train_df, val_df, test_df
