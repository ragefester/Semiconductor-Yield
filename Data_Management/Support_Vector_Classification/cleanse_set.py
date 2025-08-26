import pandas as pd

df = pd.read_csv(r'Data_files\Dirty\sensor_wafer.csv')

print(df.info) # 101 rows x 592 columns

print(df.isnull().values.any())

'''Fill in Null values with 0'''
df = df.fillna(0)

'''Rename headings and drop unneeded names'''
df = df.rename(columns={'Good/Bad':'State'})
df.rename(columns={ df.columns[0]: 'Wafer' }, inplace = True)
df.columns = df.columns.str.replace('Sensor-', '')

outfile = df
outfile.to_csv(r"Data_files\Cleansed\Clean_sensor_wafer.csv", index=False)


