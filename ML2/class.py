import pandas as pd 

file = pd.read_csv("/Users/progressive/Downloads/AI Engineering/ML2/TITANIC.csv")

col = file['Fare']


print(col)