import pandas as pd

df = pd.read_csv(r'Data_files\Dirty\Train.csv')

'''shape of data'''
# print(df.info) #1763 rows x 1559 columns

'''check for missing values'''
# print(df.isnull().values.any()) 0

'''Look at the Keys'''
#print(df.keys())

'''Shows first row of data'''
#print(df.iloc[0])

'''Shows first column of data'''
# print(df.iloc[:,i])

'''Shows Class column of data (first 5 rows)'''
#print(df['Class'].head())

'''Shows a random sample (with replacement)'''
#print(df.sample(frac=.01, replace=True))

'''Shows data types'''
# print(df.dtypes)

'''Shorten Column names'''
df.columns = df.columns.str.replace('feature_', '')
#print(df.columns)

outfile = df
outfile.to_csv(r"Data_files\Cleansed\Clean_Train.csv", index=True)