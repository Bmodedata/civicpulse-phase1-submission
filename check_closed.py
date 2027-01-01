import duckdb

con = duckdb.connect()
path = "data/warehouse/clean_dockets.parquet"

query = """
SELECT
    COUNT(*) AS valid_closed_records,
    COUNT(*) FILTER (
        WHERE subdivision_clean = 'Unallocated'
    ) AS unallocated_closed,
    COUNT(*) FILTER (
        WHERE subdivision_clean <> 'Unallocated'
    ) AS mapped_closed
FROM read_parquet(?)
WHERE closed_ts IS NOT NULL
  AND closed_ts >= logged_ts
"""

print(con.execute(query, [path]).fetchdf().to_string(index=False))

con.close()