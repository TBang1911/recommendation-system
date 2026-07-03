import os
import polars as pl
import yaml

def run_eda(config_path: str = "configs/config.yaml"):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    processed_dir = config['data']['processed_dir']
    cust_path = os.path.join(processed_dir, "customers.parquet")
    art_path = os.path.join(processed_dir, "articles.parquet")
    trans_path = os.path.join(processed_dir, "transactions.parquet")
    
    if not (os.path.exists(cust_path) and os.path.exists(art_path) and os.path.exists(trans_path)):
        raise FileNotFoundError("Processed parquet files not found. Run training/cleaning first.")
        
    print("Executing EDA business analysis...")
    cust = pl.read_parquet(cust_path)
    art = pl.read_parquet(art_path)
    trans = pl.read_parquet(trans_path)

    # 1. High value users
    top_cust = (
        trans.group_by("customer_id")
        .agg([
            pl.len().alias("purchase_count"),
            pl.col("price").sum().alias("total_spent")
        ])
        .sort("purchase_count", descending=True)
        .head(10)
    )

    # 2. Weekday activity
    # Add day of week name
    trans_with_day = trans.with_columns(
        pl.col("t_dat").dt.weekday().alias("weekday")
    )
    weekday_counts = (
        trans_with_day.group_by("weekday")
        .len()
        .sort("weekday")
    )

    # 3. Revenue stats
    total_revenue = trans["price"].sum()
    total_transactions = len(trans)
    unique_items_sold = trans["article_id"].n_unique()

    # 4. Age distribution
    age_desc = cust["age"].describe()

    # 5. Retention: Customer Repurchase Frequency
    cust_freq = (
        trans.group_by("customer_id")
        .len()
    )
    repeat_buyers = len(cust_freq.filter(pl.col("len") > 1))
    one_time_buyers = len(cust_freq.filter(pl.col("len") == 1))
    repurchase_rate = (repeat_buyers / len(cust_freq)) * 100 if len(cust_freq) > 0 else 0.0

    # Build the report content
    report = f"""# Exploratory Data Analysis Report
Generated automatically from cleaned transaction data.

## Business Metrics Summary
- **Total Revenue**: {total_revenue:.2f} (Synthetic scale)
- **Total Transactions**: {total_transactions}
- **Unique Products Sold**: {unique_items_sold}
- **Repeat Purchase Rate**: {repurchase_rate:.2f}% (Users buying more than once)

## User Age Distribution
{age_desc}

## Top 10 Most Active Customers
{top_cust}

## Transaction Count by Weekday (1 = Monday, 7 = Sunday)
{weekday_counts}
"""
    print(report)

    # Save to docs
    os.makedirs("docs", exist_ok=True)
    report_path = "docs/eda_report.md"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"EDA report successfully saved to {report_path}")

if __name__ == "__main__":
    run_eda()
