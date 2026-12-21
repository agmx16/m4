import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import *

df = pd.read_csv("https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv")

# Fill missing values
for c in ['crim', 'zn', 'indus']:
    df[c] = df[c].fillna(df[c].mean())
for c in ['age', 'lstat']:
    df[c] = df[c].fillna(df[c].median())
df['chas'] = df['chas'].fillna(df['chas'].mode()[0]).astype(int)

# Graphs
for c in df.columns:
    plt.subplot(1, 2, 1)
    df[c].hist()
    plt.subplot(1, 2, 2)
    plt.boxplot(df[c], vert=False)
    plt.show()

sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.show()

# Train model
X = StandardScaler().fit_transform(df.drop('medv', axis=1))
y = df['medv']

a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(a, c)
pred = model.predict(b)

print(pred)
print("MSE:", mean_squared_error(d, pred))
print("RMSE:", np.sqrt(mean_squared_error(d, pred)))
print("R2:", r2_score(d, pred))
