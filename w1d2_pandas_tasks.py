import os
import pandas as pd

df = pd.read_csv("indian_retail_sales.csv")
print("Shape:", df.shape)
print(df.dtypes)
print(df.head(10))

# Net revenue after discount
df["net_revenue_inr"] = df["units_sold"] * df["unit_price_inr"] * (1 - df["discount_pct"] / 100)

# Filter: orders with net revenue > 50,000 INR
filtered_df = df[df["net_revenue_inr"] > 50000]
print("\nHigh-value orders:\n", filtered_df[["order_id", "city", "net_revenue_inr"]])

# GroupBy: total units and revenue by state
grouped_df = df.groupby("state", as_index=False).agg(
    total_units=("units_sold", "sum"),
    total_revenue_inr=("net_revenue_inr", "sum"),
)
print("\nBy state:\n", grouped_df)

# Merge: attach regional zone
zones = pd.DataFrame({
    "state": ["Karnataka", "Maharashtra", "Delhi", "Tamil Nadu", "Telangana", "West Bengal"],
    "zone": ["South", "West", "North", "South", "South", "East"],
})
merged_df = pd.merge(df, zones, on="state", how="left")

# Pivot table: revenue by zone and category
pivot_df = pd.pivot_table(
    merged_df,
    values="net_revenue_inr",
    index="zone",
    columns="category",
    aggfunc="sum",
    fill_value=0,
)
print("\nPivot table:\n", pivot_df)

# Export CSV & Parquet and compare sizes
merged_df.to_csv("cleaned_indian_retail.csv", index=False)
merged_df.to_parquet("cleaned_indian_retail.parquet", index=False)
print("\nCSV bytes:", os.path.getsize("cleaned_indian_retail.csv"))
print("Parquet bytes:", os.path.getsize("cleaned_indian_retail.parquet"))

