import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_excel("student_performance.xlsx")
print(df)
print(df.head())
print(df.isnull().sum)

#Missing data handling


#average