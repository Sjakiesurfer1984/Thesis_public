import os, psycopg2
c = psycopg2.connect(host="thesis-manifest-dbpayg1.postgres.database.azure.com",
                     port=5432, dbname="manifest", user="pgadmin",
                     password=os.environ["PGPASSWORD"], sslmode="require")
k = c.cursor()
k.execute("SHOW default_transaction_read_only"); print("SESSION_READONLY", k.fetchone())
k.execute("SELECT pg_size_pretty(pg_database_size('manifest'))"); print("DB_SIZE", k.fetchone())
k.execute("SELECT relname, pg_size_pretty(pg_total_relation_size(relid)) FROM pg_stat_user_tables ORDER BY pg_total_relation_size(relid) DESC LIMIT 6")
for r in k.fetchall(): print("TABLE", r)
