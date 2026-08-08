import os, psycopg2
c = psycopg2.connect(host="thesis-manifest-dbpayg1.postgres.database.azure.com",
                     port=5432, dbname="manifest", user="pgadmin",
                     password=os.environ["PGPASSWORD"], sslmode="require")
k = c.cursor()
for t in ["manifest","sweep_results","attention_graph_meta","attention_graph_edges","daily_statistics"]:
    k.execute("SELECT count(*) FROM " + t)
    print(t, k.fetchone()[0])
k.execute("SELECT status,count(*) FROM manifest GROUP BY status ORDER BY status")
print("STATUS", k.fetchall())
