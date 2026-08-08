import os, psycopg2
c = psycopg2.connect(host="thesis-manifest-dbpayg1.postgres.database.azure.com",
                     port=5432, dbname="manifest", user="pgadmin",
                     password=os.environ["PGPASSWORD"], sslmode="require")
k = c.cursor()
k.execute("SELECT status,count(*) FROM manifest GROUP BY status ORDER BY status")
print("STATUS", k.fetchall())
k.execute("SELECT tier,count(*) FROM manifest WHERE completed_at > now()-interval '3 hours' GROUP BY tier ORDER BY tier")
print("DONE_LAST_3H", k.fetchall())
k.execute("SELECT tier,count(*) FROM manifest WHERE completed_at > now()-interval '24 hours' GROUP BY tier ORDER BY tier")
print("DONE_LAST_24H", k.fetchall())
k.execute("SELECT id,tier,worker_id, round(extract(epoch from now()-last_heartbeat)) FROM manifest WHERE status='in_progress' ORDER BY last_heartbeat")
print("IN_PROGRESS", k.fetchall())
k.execute("SELECT count(*) FROM manifest WHERE status='failed'")
print("FAILED", k.fetchone())
