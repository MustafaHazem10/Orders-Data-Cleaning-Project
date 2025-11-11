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

import pandas as pd
import matplotlib.pyplot as plt
# import seaborn as sns # Optional: If you want better default aesthetics

# --- Assume DataFrame 'df' is loaded and cleaned here ---
# In a real environment, you would place your data loading and cleaning (ETL) logic here.
# Example: df = pd.read_csv('your_orders_data.csv') 
# Example: df['unit_price'] = pd.to_numeric(df['unit_price'], errors='coerce')

# Assuming 'OrderDate' is converted to datetime for time-series analysis
# df['OrderDate'] = pd.to_datetime(df['OrderDate'])


def visualize_shipping_costs(df):
    """
    Generates a bar plot showing the average shipping cost per country, sorted.
    This helps identify countries with higher shipping overheads.
    """
    print("Generating Plot 1: Average Shipping Cost by Country...")

    # Group, calculate mean, and sort values before plotting
    avg_cost_by_country = df.groupby('ShipCountry')['ShippingCost'].mean().sort_values()
    
    avg_cost_by_country.plot(
        kind='bar', 
        figsize=(10, 6),
        color='skyblue'
    )

    plt.title('Average Shipping Cost by Country')
    plt.xlabel('Ship Country') # Correct label based on data grouped
    plt.ylabel('Average Shipping Cost') 
    plt.grid(axis='y', linestyle='--') # Grid only on the y-axis for cleaner look
    plt.tight_layout() 
    plt.show()


def visualize_delivery_distribution(df):
    """
    Generates a histogram showing the frequency distribution of delivery days.
    Useful for assessing service speed and typical delivery windows.
    """
    print("Generating Plot 2: Distribution of Delivery Days...")
    
    # Use dropna() to ensure only valid numeric data is plotted
    df['DeliveryDays'].dropna().plot(
        kind='hist', 
        bins=20, 
        color='green', 
        edgecolor='black'
    )

    plt.title("Distribution of Delivery Days")
    plt.xlabel("Days")
    plt.ylabel("Frequency")
    plt.grid(axis='y', linestyle='--')
    plt.tight_layout()
    plt.show()


def visualize_delivery_status_breakdown(df):
    """
    Generates a pie chart for the breakdown of order delivery statuses.
    Helps visualize the proportion of delivered, pending, or delayed orders.
    """
    print("Generating Plot 3: Delivery Status Breakdown...")
    
    # Calculate value counts for the pie chart
    status_counts = df['DeliveryStatus'].value_counts()
    
    status_counts.plot(
        kind='pie',
        figsize=(8, 8),
        colors=['#FF6347', '#3CB371', '#1E90FF'], # Using professional color codes
        autopct='%1.1f%%', # Display percentage on slices
        startangle=90
    )

    plt.title("Delivery Status Breakdown")
    plt.ylabel("") 
    plt.tight_layout()
    plt.show()


def visualize_monthly_orders_trend(df):
    """
    Generates a line plot showing the trend of total orders over time (monthly).
    Essential for identifying seasonality and growth trends.
    """
    print("Generating Plot 4: Monthly Orders Trend...")
    
    # 1. Convert to period ('M') only if OrderDate is already datetime type
    # (Assuming the original data load step handles the initial conversion)
    df['Month'] = df['OrderDate'].dt.to_period('M')

    # 2. Group by month and count the number of orders (using .size() is efficient)
    monthly_orders = df.groupby('Month').size()
    
    # 3. Line plot visualization
    monthly_orders.plot(
        kind='line', 
        marker='o', 
        color='purple',
        figsize=(10, 5)
    )

    plt.title("Monthly Orders Trend")
    plt.xlabel("Month")
    plt.ylabel("Number of Orders")
    plt.grid(axis='y', linestyle='--')
    plt.tight_layout()
    plt.show()


# --- Execution Block (Recommended for GitHub) ---
if __name__ == '__main__':
    # Place your actual DataFrame loading and pre-processing here before calling functions.
    
    # Example to prevent errors if the actual DataFrame is not loaded:
    try:
        # Assuming df is defined globally or loaded correctly before this block
        # For a real project, pass df to the functions: visualize_shipping_costs(df)
        visualize_shipping_costs(df)
        visualize_delivery_distribution(df)
        visualize_delivery_status_breakdown(df)
        visualize_monthly_orders_trend(df)
    except NameError:
        print("\n[ERROR] DataFrame 'df' not found. Please load your data before executing the visualization functions.")
