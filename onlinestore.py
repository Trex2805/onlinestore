import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns



# Step 1 load data
df = pd.read_excel("OnlineStoreSales.xlsx") 
print("Data Head :\n", df.head())

# step 2 : data cleaning
print("\nMissing Values : \n", df.isnull().sum())

#create Revenue column
df['Revenue'] = df['Quantity'] * df['Price']
print(df['Revenue'])

#step 3: Basic Statistic
print("\nDescriptive Statistics:\n", df.describe())
print("\nCategory Counts:\n", df['Category'].value_counts())
print("\nRegion Counts:\n", df['Region'].value_counts())

#Step 4: Visulaiztion

#1. total sales per category
plt.figure(figsize=(8,5))
category_sales = df.groupby('Category')['Revenue'].sum().reset_index()
sns.barplot(x='Category', y='Revenue', data=category_sales, palette='Blues_d')
plt.title('Total Sales per Category')
plt.ylabel("Revenue")
plt.xlabel("Category")
plt.tight_layout()
plt.show()

# 2. Monthly Sales Trend
plt.figure(figsize=(8,5))
df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.month
monthly_sales = df.groupby('Month')['Revenue'].sum().reset_index()
sns.lineplot(x='Month', y='Revenue', data=monthly_sales, marker='o', color='orange')
plt.title('Monthly Sales Trend')
plt.ylabel("Revenue")
plt.xlabel("Month")
plt.tight_layout()
plt.show()

#group by Date 
daily_sales = df.groupby('Date')['Revenue'].sum().reset_index()
print(daily_sales)

# line Plot daily sales trend
plt.figure(figsize=(10,5))
sns.lineplot(x='Date', y='Revenue', data=daily_sales, marker='o', color='green')
plt.title('Daily Sales Trend')
plt.ylabel("Revenue")
plt.xlabel("Date")
plt.ylabel("Total_sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#3. Region-wise sales
plt.figure(figsize=(8,5))
region_sales = df.groupby('Region')['Revenue'].sum().reset_index()
sns.barplot(x='Region', y='Revenue', data=region_sales, palette='set2')
plt.title('Region-wise Sales')
plt.ylabel("Revenue")
plt.xlabel("Region")
plt.tight_layout()
plt.show()

# 4. Top product by revenue
plt.figure(figsize=(8,5))
top_products = df.groupby('Product')['Revenue'].sum().sort_values(ascending=False).head(5).reset_index()
sns.barplot(x='Product', y='Revenue', data=top_products, palette='pastel')
plt.title('Top 5 product by revenue')
plt.ylabel("Revenue")
plt.xlabel("Product")
plt.tight_layout()
plt.show()

# 5. Scatter Plot: Price vs Quantity
plt.figure(figsize=(8,5))
sns.scatterplot( 
    x='Price',
    y='Quantity',
    hue='Category',
    size='Total Sales',
    sizes =(50,200),
    data= df,
    palette='Set1'

)

plt.title('Price vs Quantity')
plt.xlabel('Price')
plt.ylabel('Quantity')
plt.tight_layout()
plt.show()

# 6. Corelation Heatmap
plt.figure(figsize=(6,5))
numeric_cols = ['Price','Quantity','Revenue']
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()