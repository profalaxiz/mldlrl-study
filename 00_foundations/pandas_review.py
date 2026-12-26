import pandas as pd

# pandas is a convenient tool for dealing with tabular datasets

# pandas series is a 1d labeled array, like a column in a table
a = [12393, True, "Guthrie"]
myvar = pd.Series(a)
ages = pd.Series([20, 30, 25])
my_var_2 = pd.Series(a, index=["ID", "Is Student", "Name"])

print(myvar.iloc[2])    # access by position
print(my_var_2["ID"])   # access by label
print(ages)


# dataframe is a 2D labeled table, cols can have different data types
data = {
    "age": [20, 30, 25],
    "salary": [3000, 5000, 4000],
    "city": ["Beijing", "Shanghai", "Beijing"]
}

df = pd.DataFrame(data)    # can also use index=[...] to name each row

print(df)
print(f"data of the first row:\n{df.loc[0]}")    # returns a pandas series
print(df.loc[[0, 1]])    # returns a pandas dataframe
print(f"salary of first person: {df.loc[0, 'salary']}")    # loc uses labels
print(f"salary of first person: {df.iloc[0, 1]}")          # iloc uses numerical positions

# df.loc[0:1] includes both labels, df.iloc[0:1] excludes position 1
print(df[["age", "salary"]])


# reading files (replace with the path to an actual file when needed)
# csv (comma separated values) -> data that naturally fits into rows and cols
# df = pd.read_csv("data.csv")
# json (javascript object notation) -> commonly used in APIs and web applications
# df = pd.read_json("data.json")

# print(df.to_string())    # display all rows and cols
# print(df.head(10))
# print(df.tail())
# df.info()
# print(df.describe())


# data cleaning
data = {
    "Calories": [150, None, 200, 180, 180],
    "Maxpulse": [140, 170, 160, None, 155],
    "Duration": [60, 45, 60, 30, None],
    "Pulse": [100, 130, 125, 110, 135]
}

df = pd.DataFrame(data)
df.info()    # structural overview, prints directly

new_df = df.dropna()    # returns a new dataframe without missing rows
new_df.info()
# df.dropna(inplace=True) -> modify the original dataframe

print(df.head())
print(df.describe())    # statistical summary of numerical cols
print(df.dtypes)
print(df.columns)
print(df.isna().sum())    # count missing values per col
print(df.isna().sum(axis=1))    # count missing values per row
print(f"total missing values in the whole dataset: {df.isna().sum().sum()}")

x = df["Calories"].mean()    # avg value
y = df["Calories"].median()  # middle value after sorting (or avg of two middle values)
z = df["Calories"].mode()    # most frequent value(s), returns a series

print(x, y)
print(z)

df.fillna({"Calories": x, "Maxpulse": 140, "Duration": 60}, inplace=True)

# for ML, calculate imputation values from training data only
df.info()

high_pulse = df[
    (df["Pulse"] > 120) &
    (df["Maxpulse"] > 150)
]

print(high_pulse.sort_values(by="Pulse"))
print(high_pulse.sort_index())    # sort by row index, axis=1 sorts cols by name

# use a copy when modifying a filtered dataframe
new_df = df[df["Duration"] >= 45].copy()
new_df["High_Pulse"] = new_df["Pulse"] > 120
print(new_df.head())


# grouping and aggregating
data = {
    "Department": ["Sales", "Tech", "Sales", "Tech", "HR"],
    "Employee": ["Alice", "Bob", "Charlie", "David", "Eva"],
    "Salary": [50000, 85000, 62000, 90000, 55000]
}

df = pd.DataFrame(data)

avg_salary = df.groupby("Department")["Salary"].mean()
print(avg_salary)

salary_info = df.groupby("Department").agg({"Salary": ["min", "max", "mean"]})
print(salary_info)

# pandas -> numpy
# mixed numerical and text cols usually produce an object array
X = df[["Salary"]].to_numpy()    # shape (5, 1)
print(X)


# practice
data = {
    "name": ["A", "B", "C", "D", "E"],
    "age": [20, 25, None, 35, 40],
    "salary": [3000, 4500, 5000, None, 8000],
    "department": ["IT", "HR", "IT", "HR", "IT"]
}

# 1
df = pd.DataFrame(data)

# 2
print(f"types:\n{df.dtypes}")
print(f"shape: {df.shape}")

# 3
print(df.isna().sum())

# 4
df.fillna({"age": df["age"].mean()}, inplace=True)

# 5
df.fillna({"salary": df["salary"].median()}, inplace=True)

# 6
emp = df[df["salary"] > 4000]
print(emp)

# 7
avg_salary = df.groupby("department")["salary"].mean()
print(avg_salary)

# 8
df["salary_per_age"] = df["salary"] / df["age"]

# 9
print(df.sort_values(by="salary", ascending=False))

# 10
X = df[["age", "salary"]].to_numpy()
print(X)

# 11
it_salary = df[(df["department"] == "IT") & (df["salary"] > 4000)]
print(it_salary)

# 12
dept_avg = df.groupby("department")[["age", "salary"]].mean()
print(dept_avg)

# 13
df["above_avg_salary"] = df["salary"] > df["salary"].mean()
print(df.head())

# 14
Age_Salary = df.loc[df["department"] == "IT", ["age", "salary"]].to_numpy()
print(Age_Salary)

# 15: prepare features and target for ML
# convert categorical features into numerical features
X = pd.get_dummies(df[["age", "department"]], dtype=int)
y = df["salary"]

print(X)
print(y.to_numpy())
