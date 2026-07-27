import pandas as pd
df = pd.read_excel("ACLED Data_2026-06-11 (2).xlsx")
to_export = df['admin1']
setfor = set(to_export)
print(setfor)#vairations from the acled data