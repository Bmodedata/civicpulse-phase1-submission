import duckdb

con = duckdb.connect()
path = "data/warehouse/clean_dockets.parquet"

query = """
SELECT
    SUBDIVISION,
    subdivision_clean,
    CONS_CAT,
    COUNT(*) AS records
FROM read_parquet(?)
GROUP BY SUBDIVISION, subdivision_clean, CONS_CAT
ORDER BY subdivision_clean, records DESC
"""

print(con.execute(query, [path]).fetchdf().to_string(index=False))

con.close()