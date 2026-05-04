import sqlite3

con = sqlite3.connect("traffic.db")
cur = con.cursor()

cur.execute("""
select city, count(*) 
from traffic_incidents
group by city
""")

print(cur.fetchall())
con.close()
