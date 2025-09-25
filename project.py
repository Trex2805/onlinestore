import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# Data ko manipulate karne ke liye pandas
# Numerical operations ke liye numpy
# Graphs banane ke liye matplotlib aur seaborn

df = pd.read_excel('student_performance.xlsx')
# Excel file ko DataFrame mein convert karta hai.
# print(df)

# print(df.head())
# print(df.describe())
# print(df.isnull().sum())
# head() → pehle 5 rows
# describe() → summary stats (mean, min, max)
# isnull().sum() → missing data kahan hai check karna

# Missing data ko handle karna
df.fillna(df.mean(numeric_only=True), inplace=True)
# ✔ Missing values ko numeric columns ke mean se replace karte hain.
# print(df.head(30))

# Total Marks nikalna
df['Total Marks'] = df[['Math','Science','English','History']].sum(axis=1)

# Correlation matrix calculate karna
corr = df.select_dtypes(include='number').corr()
# print("\nCorrelation Matrix:")
# print(corr)


## 1. Distribution of Math Marks
# plt.figure(figsize=(10,5))
# sns.histplot(df['Math'], bins=20, kde=True)
# plt.title('Distribution of Math Marks')
# plt.xlabel('Marks')
# plt.ylabel('Frequency')
# plt.savefig('math_distribution.png')
# plt.show()
# Yahan ek naya graph bana rahe hain aur uski size set kar rahe hain.
# figsize=(10,5) matlab width 10 aur height 5.
# Yeh histogram banayega jo dikhayega Math ke marks ka distribution.
# df['Math']: DataFrame df se Math column le rahe hain jisme students ke marks hain.
# bins=20: Data ko 20 parts mein tod ke dikhayega.
# kde=True: Isse ek smooth curve dikhegi jo marks ka pattern batayega.


## 2. Average Math by Gender
# plt.figure(figsize=(10,5))
# sns.barplot(x='Gender', y='Math', data=df, ci=None)
# plt.title('Average Math Marks by Gender')
# plt.savefig('avg_math_gender.png')
# plt.show()

## 3. Attendance vs Total Marks with Regression
# plt.figure(figsize=(10,5))
# sns.regplot(x='Attendance %', y='Total Marks', data=df, scatter_kws={"s":10})
# plt.title('Attendance vs Total Marks (Regression)')
# plt.savefig('attendance_regression.png')
# plt.show()

# Yeh code Attendance % aur Total Marks ke beech ka relation (correlation) dikhane ke liye hai, aur ek regression line bhi draw karta hai jo batata hai ki attendance ka total marks par kya effect hai.

# Yeh scatter plot aur regression line dono banata hai.
# x='Attendance %': X-axis par “Attendance %” dikhayega.
# y='Total Marks': Y-axis par “Total Marks” dikhayega.
# data=df: DataFrame df se data use karenge.
# scatter_kws={"s":10}: Scatter points ka size chhota rakha hai (s=10).
# Is plot mein har point ek student ko represent karega, aur line batayegi ki attendance zyada hone par marks kaise change hote hain.
# Agar line upar ja rahi hai to matlab attendance badhne par marks bhi badhte hain.
# Agar line flat hai to attendance ka effect kam hai.
# Agar line neeche ja rahi hai to attendance zyada hone par marks kam ho rahe hain (rare case).
# Scatter points se individual students ka data bhi dikhega

## 4. Heatmap of Correlations
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.savefig('correlation_heatmap.png')
plt.show()

# Is graph se pata chalega kaunse features ek dusre ke saath zyada ya kam related hain. Yani, agar attendance, marks, age, etc. kaise ek doosre se influence karte hain, wo dikhaya jaata hai.

# Yeh heatmap plot banata hai jo correlation matrix ko visually dikhata hai.
# corr: Pehle se calculate kiya gaya correlation matrix hai (jaise df.corr() se bana hota hai).
# annot=True: Har cell mein uski correlation value likh di jayegi.
# cmap='coolwarm': Color map set kar raha hai — blue se red tak, jisme positive aur negative correlation dikhai degi.
# fmt=".2f": Values ko 2 decimal points tak format karega.

# Values 1 ke paas hongi to features ka strong positive relation hai.
# -1 ke paas hongi to strong negative relation hai.
# 0 ke aas-paas hongi to relation weak ya nahi ke barabar hai.
# Color se bhi easily samajh aa jayega kaunse features ek dusre se linked hain.

## 5. Extra Activities vs Total Marks
plt.figure(figsize=(10,5))
sns.boxplot(x='Extra Activities', y='Total Marks', data=df)
plt.title('Effect of Extra Activities on Total Marks')
plt.savefig('extra_activities.png')
plt.show()

# ye code Extra Activities aur Total Marks ka relation dikhata hai boxplot ke through:
# Boxplot se hume pata chalta hai ki alag-alag groups (yahan “Extra Activities”) ke students ke marks mein kitna variation hai, aur average ya spread kaisa hai.

# Yeh boxplot banata hai.
# x='Extra Activities': X-axis par “Extra Activities” dikhayega — matlab students ne kitni extra activities mein participate kiya hai (jaise “Yes” ya “No” ya koi category).
# y='Total Marks': Y-axis par “Total Marks” dikhayega — marks ka distribution.
# data=df: DataFrame df se data use kar rahe hain.
# Boxplot har category ke liye distribution dikhata hai:
# Median (beech ki value)
# Quartiles (25% aur 75% range)
# Outliers (jo marks normal range se bahar hain)

# Dekh sakte ho ki extra activities mein participate karne wale aur na karne wale students ke marks mein kitna farak hai.

# Median line se pata chalega kaunsa group generally zyada marks laata hai.

# Box ki range se variability aur consistency ka pata chalega.

# Outliers se pata chalega kuch students normal trend se alag perform kar rahe hain.

## 6. Semester-wise Average Total Marks
plt.figure(figsize=(10,5))
semester_avg = df.groupby('Semester')['Total Marks'].mean().reset_index()

sns.barplot(x='Semester', y='Total Marks', data=semester_avg, palette="Blues_d")
plt.title('Semester-wise Average Total Marks')
plt.savefig('semester_avg.png')
plt.show()

# ye code semester-wise average total marks dikhane ke liye hai:

# Is graph se hume pata chalega har semester ke students ka average total marks kitna hai, matlab kaunse semester ke students overall zyada ya kam perform kar rahe hain.
# Yahan hum data ko semester ke hisaab se group kar rahe hain aur har group ka average total marks calculate kar rahe hain.

# df.groupby('Semester'): Data ko semester ke hisaab se group karega.

# ['Total Marks'].mean(): Har semester ke students ke total marks ka average lega.

# .reset_index(): Result ko DataFrame format mein wapas le aayega taaki plotting mein use kar saken.

# Yeh bar plot banata hai:

# x='Semester': X-axis par semester dikhayega.

# y='Total Marks': Y-axis par average total marks dikhayega.

# data=semester_avg: Aggregated data use kar rahe hain.

# palette="Blues_d": Bars ko blue shades mein color kar raha hai.

# Isse kya samajh aayega?

# Kaunse semester ke students zyada perform kar rahe hain aur kaunse kam.

# Agar kisi semester ka average bahut zyada ya kam hai to us par aur analysis kar sakte hain.

# Bars ki height se easily compare kar sakte hain.

# Color scheme se graph visually attractive aur samajhne mein aasan ban jaata hai.

## 7. Top 10 Students by Total Marks
top_students = df.sort_values(by='Total Marks', ascending=False).head(10)
print("\nTop 10 Students:")
print(top_students[['StudentID', 'Name', 'Total Marks']])


## 8. Bottom 10 Students by Total Marks
bottom_students = df.sort_values(by='Total Marks', ascending=True).head(10)
print("\nBottom 10 Students:")
print(bottom_students[['StudentID', 'Name', 'Total Marks']])


## 9. Attendance Impact Threshold
df['Attendance Group'] = df['Attendance %'].apply(lambda x: 'High Attendance' if x >= 85 else 'Low Attendance')

plt.figure(figsize=(10,5))
sns.boxplot(x='Attendance Group', y='Total Marks', data=df)
plt.title('Impact of Attendance on Total Marks')
plt.savefig('attendance_group.png')
plt.show()

# ye code attendance ke impact ko dikhata hai Total Marks par, using threshold:

# Isme humne attendance ko 2 groups mein divide kiya hai: High Attendance aur Low Attendance (threshold = 85%). Fir boxplot se dono groups ke marks ka comparison dikhaya hai.

# Yahan humne Attendance Group naam ka naya column banaya hai:

# Agar student ka attendance ≥ 85% hai → 'High Attendance'

# Agar attendance < 85% hai → 'Low Attendance'

# apply(lambda x: ...) har row ke Attendance % par check karta hai.


## 10. Gender-wise Comparison Across Subjects
# subjects = ['Math','Science','English','History']
# for subject in subjects:
#     plt.figure(figsize=(10,5))
#     sns.boxplot(x='Gender', y=subject, data=df)
#     plt.title(f'{subject} Marks by Gender')
#     plt.savefig(f'{subject.lower()}_gender.png')
#     plt.show()

## 11. Age vs Total Marks
plt.figure(figsize=(10,5))
sns.scatterplot(x='Age', y='Total Marks', hue='Gender', palette='Set2')
plt.title('Age vs Total Marks')
plt.savefig('age_vs_total.png')
plt.show()    

