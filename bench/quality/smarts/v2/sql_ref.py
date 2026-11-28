import random, sqlite3

SCHEMA = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, country TEXT NOT NULL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id),
                     created_at TEXT NOT NULL, status TEXT NOT NULL);
CREATE TABLE order_items (order_id INTEGER NOT NULL REFERENCES orders(id), sku TEXT NOT NULL,
                          qty INTEGER NOT NULL, unit_price_cents INTEGER NOT NULL);
"""

REF_SQL = """
WITH rev AS (
  SELECT c.id, c.name, c.country, COALESCE(SUM(oi.qty * oi.unit_price_cents), 0) AS revenue_cents
  FROM customers c
  JOIN orders o ON o.customer_id = c.id AND o.status = 'paid'
       AND o.created_at >= '2026-01-01' AND o.created_at < '2027-01-01'
  LEFT JOIN order_items oi ON oi.order_id = o.id
  GROUP BY c.id
), ranked AS (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY country ORDER BY revenue_cents DESC, id ASC) AS rn FROM rev
)
SELECT country, name AS customer_name, revenue_cents FROM ranked WHERE rn = 1
ORDER BY revenue_cents DESC, country ASC
"""


def py_ref(cust, orders, items):
    paid = {o[0]: o[1] for o in orders if o[3] == "paid" and o[2].startswith("2026-")}
    rev = {}
    for oid, cid in paid.items():
        rev.setdefault(cid, 0)
    for oid, sku, q, p in items:
        if oid in paid:
            rev[paid[oid]] += q * p
    best = {}
    for cid, r in rev.items():
        _, name, country = cust[cid - 1]
        b = best.get(country)
        if b is None or r > b[2] or (r == b[2] and cid < b[3]):
            best[country] = (country, name, r, cid)
    return sorted([b[:3] for b in best.values()], key=lambda t: (-t[2], t[0]))


def make_db(seed):
    rng = random.Random(seed)
    countries = ["DE", "FR", "US", "JP", "BR", "NL"][: rng.randint(2, 6)]
    names = ["Ana", "Ben", "Cy", "Dee", "Eli", "Fay", "Gus", "Hal"]
    cust = [(i + 1, rng.choice(names), rng.choice(countries)) for i in range(rng.randint(3, 25))]
    dates = ["2025-12-31", "2026-01-01", "2026-06-15", "2026-12-31", "2027-01-01", "2026-03-03"]
    orders = []
    for i in range(rng.randint(0, 60)):
        orders.append((i + 1, rng.randint(1, len(cust)), rng.choice(dates) + rng.choice(["", " 23:59:59", "T08:00:00"]),
                       rng.choice(["paid", "paid", "refunded", "pending"])))
    items = []
    for o in orders:
        for _ in range(rng.choice([0, 1, 1, 2, 3])):
            items.append((o[0], rng.choice("ABCD"), rng.randint(1, 3), rng.choice([100, 250, 999, 500])))
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO customers VALUES (?,?,?)", cust)
    db.executemany("INSERT INTO orders VALUES (?,?,?,?)", orders)
    db.executemany("INSERT INTO order_items VALUES (?,?,?,?)", items)
    return db, py_ref(cust, orders, items)


if __name__ == "__main__":
    bad = 0
    ties = 0
    for s in range(3000):
        db, exp = make_db(s)
        got = [tuple(r) for r in db.execute(REF_SQL)]
        bad += got != exp
    print("mismatches", bad)
