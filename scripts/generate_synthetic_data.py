import os
import random
import uuid
import pandas as pd
import numpy as np

def generate_data(output_dir="data/raw", num_customers=1000, num_articles=500, num_transactions=20000):
    os.makedirs(output_dir, exist_ok=True)
    print(f"Generating synthetic H&M dataset in '{output_dir}'...")

    # 1. Customers
    customer_ids = [uuid.uuid4().hex for _ in range(num_customers)]
    ages = [random.choice([None, random.randint(18, 70)]) for _ in range(num_customers)]
    club_member_statuses = [random.choice(["ACTIVE", "PRE-CREATE", "LEFT CLUB", None]) for _ in range(num_customers)]
    
    customers_df = pd.DataFrame({
        "customer_id": customer_ids,
        "FN": np.random.choice([1.0, np.nan], size=num_customers, p=[0.3, 0.7]),
        "Active": np.random.choice([1.0, np.nan], size=num_customers, p=[0.25, 0.75]),
        "club_member_status": club_member_statuses,
        "fashion_news_frequency": np.random.choice(["NONE", "Regularly", np.nan], size=num_customers, p=[0.6, 0.3, 0.1]),
        "age": ages,
        "postal_code": [uuid.uuid4().hex[:10] for _ in range(num_customers)]
    })
    customers_df.to_csv(os.path.join(output_dir, "customers.csv"), index=False)
    print(f"Saved {num_customers} customers.")

    # 2. Articles (Products)
    article_ids = [random.randint(100000000, 999999999) for _ in range(num_articles)]
    product_groups = ["Garment Upper body", "Garment Lower body", "Socks & Tights", "Shoes", "Accessories"]
    departments = ["Tops", "Trousers", "Socks", "Sneakers", "Bags", "Jackets"]
    colours = ["Black", "White", "Blue", "Red", "Grey", "Beige"]

    articles_df = pd.DataFrame({
        "article_id": article_ids,
        "product_code": [random.randint(100000, 999999) for _ in range(num_articles)],
        "prod_name": [f"Product_{i}" for i in range(num_articles)],
        "product_type_no": [random.randint(100, 500) for _ in range(num_articles)],
        "product_type_name": [f"Type_{random.randint(1, 10)}" for _ in range(num_articles)],
        "product_group_name": [random.choice(product_groups) for _ in range(num_articles)],
        "colour_group_code": [random.randint(1, 99) for _ in range(num_articles)],
        "colour_group_name": [random.choice(colours) for _ in range(num_articles)],
        "department_no": [random.randint(1000, 9999) for _ in range(num_articles)],
        "department_name": [random.choice(departments) for _ in range(num_articles)],
        "index_group_name": [random.choice(["Ladieswear", "Menswear", "Baby/Children", "Sport", "Divided"]) for _ in range(num_articles)],
        "section_name": [f"Section_{random.randint(1, 5)}" for _ in range(num_articles)],
        "garment_group_name": [f"GarmentGroup_{random.randint(1, 5)}" for _ in range(num_articles)],
        "detail_desc": [f"Description for product {i} goes here." for i in range(num_articles)]
    })
    articles_df.to_csv(os.path.join(output_dir, "articles.csv"), index=False)
    print(f"Saved {num_articles} articles.")

    # 3. Transactions
    dates = pd.date_range(start="2026-01-01", end="2026-06-30", freq="H")
    t_dat = [random.choice(dates).strftime("%Y-%m-%d") for _ in range(num_transactions)]
    t_cust = [random.choice(customer_ids) for _ in range(num_transactions)]
    t_art = [random.choice(article_ids) for _ in range(num_transactions)]
    t_price = [round(random.uniform(0.01, 0.1), 4) for _ in range(num_transactions)] # typical scale in H&M kaggle
    t_sales_channel = [random.choice([1, 2]) for _ in range(num_transactions)]

    transactions_df = pd.DataFrame({
        "t_dat": t_dat,
        "customer_id": t_cust,
        "article_id": t_art,
        "price": t_price,
        "sales_channel_id": t_sales_channel
    })
    transactions_df.to_csv(os.path.join(output_dir, "transactions.csv"), index=False)
    print(f"Saved {num_transactions} transactions.")
    print("Synthetic data generation completed successfully.")

if __name__ == "__main__":
    generate_data()
