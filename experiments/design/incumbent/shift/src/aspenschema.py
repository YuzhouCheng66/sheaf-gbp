from aspenget import *
M=sorted(set(pq.read_schema(dest/'babi.parquet').names)-{'item_key'})
with open('results/shift/aspen-schema0.csv','x')as f:
 w=csv.writer(f);w.writerow(['column','panel1']);w.writerows([[t,int(t in models)]for t in M])
print(len(M))
