"""Make a small shop database to try the agent on:  python examples/make_shop.py shop.sqlite"""

import random
import sqlite3
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "shop.sqlite")
if path.exists():
    sys.exit(f"{path} already exists")
r, c = random.Random(4), sqlite3.connect(path)
c.executescript("""
    CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, city TEXT, joined_on DATE);
    CREATE TABLE products (product_id INTEGER PRIMARY KEY, title TEXT, category TEXT, price REAL);
    CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INT REFERENCES customers, ordered_on DATE, status TEXT);
    CREATE TABLE order_items (order_id INT REFERENCES orders, product_id INT REFERENCES products, quantity INT);
""")
for i in range(1, 81):
    city = r.choice(["Delhi", "Pune", "Chennai", "Kanpur", "Hyderabad"])
    c.execute("INSERT INTO customers VALUES (?, ?, ?, ?)", (i, f"Customer {i}", city, f"2026-{r.randint(1, 9):02}-{r.randint(1, 28):02}"))
for i in range(1, 31):
    c.execute("INSERT INTO products VALUES (?, ?, ?, ?)", (i, f"Item {i}", r.choice(["books", "toys", "kitchen"]), r.randint(50, 900)))
for order in range(1, 601):
    c.execute("INSERT INTO orders VALUES (?, ?, ?, ?)", (order, r.randint(1, 80), f"2026-{r.randint(10, 11)}-{r.randint(1, 28):02}",
                                                         r.choices(["paid", "cancelled"], [9, 1])[0]))
    for item in r.sample(range(1, 31), r.randint(1, 3)):
        c.execute("INSERT INTO order_items VALUES (?, ?, ?)", (order, item, r.randint(1, 4)))
c.commit()
print(f"made {path}")
