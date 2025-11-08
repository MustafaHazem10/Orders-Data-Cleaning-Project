import pandas as pd
import numpy as np

# =================================================================
# 1. DATA DISCOVERY AND LOADING
# =================================================================

# Load the dataset (assuming it's in the same directory or adjust the path)
try:
    df = pd.read_csv("Orders_with_issues.csv")
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: The file 'Orders_with_issues.csv' was not found.")
    exit()

# Initial Data Check
print("\n--- 1. Initial Data Discovery ---")
print("First 5 rows:")
print(df.head())
print("\nColumn Info (Dtypes, Null Counts):")
df.info()
print("\nDetailed Null Value Count:")
print(df.isna().sum())

# =================================================================
# 2. TYPE CONVERSION & IMPUTATION SETUP
# =================================================================

# 2.1 Convert Date Columns (Use errors='coerce' for safety)
df['OrderDate'] = pd.to_datetime(df['OrderDate'], errors='coerce') 
df['ShippedDate'] = pd.to_datetime(df['ShippedDate'], errors='coerce')

# 2.2 Clean and Convert Numeric Columns
# Convert to numeric, setting invalid parsing to NaN, then enforce non-negative constraint
df['ShippingCost'] = pd.to_numeric(df['ShippingCost'], errors='coerce')
# Replace negative costs (which don't make sense) with NaN
df.loc[df['ShippingCost'] < 0, 'ShippingCost'] = np.nan

# =================================================================
# 3. HANDLING MISSING VALUES (NULLS)
# =================================================================

# 3.1 Handling Primary Keys/Identifiers
# Fill missing OrderID using the previous non-null value (Forward Fill)
df['OrderID'] = df['OrderID'].fillna(method='ffill')
# Fill missing CustomerID with a specific label 'Unknown'
df['CustomerID'] = df['CustomerID'].fillna('Unknown')
# Fill missing geographic data with 'Unspecified'
df['ShipCity'] = df['ShipCity'].fillna('Unspecified')

# 3.2 Imputing Missing ShippingCost (Numeric)
# Calculate the mean shipping cost only for non-null values
mean_shipping_cost = df['ShippingCost'].mean()
# Fill remaining NaN values in ShippingCost with the mean
df['ShippingCost'].fillna(mean_shipping_cost, inplace=True)

# =================================================================
# 4. DATA STANDARDIZATION AND FEATURE ENGINEERING
# =================================================================

# 4.1 Standardization: Fixing inconsistent Shipping Company names
# Using .str.contains and na=False to handle potential NaNs safely
df.loc[df['ShippingCompany'].str.contains('Kiwilytics', case=False, na=False), 'ShippingCompany'] = 'Kiwilytics Goods Shipping LLC'

# 4.2 Feature Engineering: Calculate Total Revenue (Assuming ProductPrice and Quantity exist)
# Note: You did not include this, but it is crucial for analysis.
# If ProductPrice/Quantity are missing, we assume they are 1.
df['TotalRevenue'] = df.get('ProductPrice', 1) * df.get('Quantity', 1)


# 4.3 Feature Engineering: Calculate Delivery Status (Vectorized Operation)
# A. Calculate delivery duration in days
df['DeliveryDays'] = (df['ShippedDate'] - df['OrderDate']).dt.days

# B. Determine Delivery Status based on 15-day threshold (Vectorized np.where)
# Default to 'Unknown' if DeliveryDays is NaN
df['DeliveryStatus'] = np.where(df['DeliveryDays'].isna(), 'Unknown', 
                                np.where(df['DeliveryDays'] > 15, 'Late', 'OnTime'))


# 4.4 Feature Engineering: Determine Domestic/International (Vectorized Operation)
domestic_countries = ["Germany", "France", "Spain"] # Define the domestic list

# Create 'isDomestic' column using .isin() (Faster than apply/def)
df['isDomestic'] = np.where(df['ShipCountry'].isin(domestic_countries), 'Yes', 'No')


# =================================================================
# 5. AGGREGATION AND FINAL OUTPUT
# =================================================================

print("\n--- 5. Aggregation and Summary ---")

# Calculate average shipping cost per company
avg_shipping_by_company = df.groupby("ShippingCompany")['ShippingCost'].mean().sort_values(ascending=False)
print("\nAverage Shipping Cost by Company:")
print(avg_shipping_by_company)

# Final Data Save
df.to_csv("cleaned_orders_final.csv", index=False)
print("\n✅ Cleaned data saved to 'cleaned_orders_final.csv'")

# Final Summary Printouts
print("\n--- Final Dataset Snapshot ---")
print(df.head())
print("\n📈 Delivery Status Breakdown:")
print(df['DeliveryStatus'].value_counts())
print("\n📦 Top 3 Shipping Companies:")
print(df['ShippingCompany'].value_counts().head(3))