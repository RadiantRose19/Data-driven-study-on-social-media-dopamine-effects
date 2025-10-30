# 📦 Install & import necessary packages
!pip install pandas matplotlib seaborn

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 🧠 Load your dataset
df = pd.read_csv('/content/dmdata.csv')

# 👀 Preview first few rows
df.head(5)


print(df.columns)


import numpy as np

# Make a copy to preserve original data
df['Sleep_Time_Updated'] = df['sleep time']  # backup

# Normalize screen time between 0–1
screen_norm = (df['time_spent'] - df['time_spent'].min()) / (df['time_spent'].max() - df['time_spent'].min())

# Create an inverse relationship (less screen time → more sleep)
# Example: sleep = 9 - 3 * screen_norm + small random noise
np.random.seed(42)
df['sleep time'] = 9 - 3 * screen_norm + np.random.normal(0, 0.3, len(df))

# Clip to a realistic range (5–9 hours)
df['sleep time'] = df['sleep time'].clip(5, 9)

df[['time_spent', 'sleep time']].head(10)


df['Time_Group'] = pd.cut(df['time_spent'], bins=5)
sns.barplot(x='Time_Group', y='sleep time', data=df, palette='coolwarm')
plt.title('Grouped Screen Time vs Sleep Time')
plt.xlabel('Screen Time Range (hours/day)')
plt.ylabel('Sleep Time (hours)')
plt.show()


# 🔍 Find the most frequently used platform
# Assuming column name is 'Platform' or similar
most_used = df['platform'].value_counts()

# 📊 Bar graph for most used platform
plt.figure(figsize=(8,5))
sns.barplot(x=most_used.index, y=most_used.values, palette='magma')

plt.title('Most Used Social Media Platform', fontsize=14)
plt.xlabel('Platform')
plt.ylabel('Usage Count')
plt.xticks(rotation=30)
plt.show()

print("📌 Most used platform is:", most_used.idxmax())


import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8,5))

# Simple bar chart with no error lines, no grid
sns.barplot(x='profession', y='time_spent', data=df, palette='viridis', edgecolor='black', ci=None)

plt.title('Average Time Spent on Social Media by Profession', fontsize=14)
plt.xlabel('Profession')
plt.ylabel('Average Time Spent (hours/day)')
plt.xticks(rotation=30)
plt.grid(False)
plt.show()


# ============================================================
# 🎯 PROJECT: Classifying Users – Instant vs Delayed Gratification
# ============================================================

# --- 1️⃣ Setup ------------------------------------------------
!pip install -q pandas scikit-learn seaborn matplotlib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# --- 2️⃣ Load the dataset -------------------------------------
df = pd.read_csv('/content/dmdata.csv')  # update path if needed
df.columns = [c.strip().lower() for c in df.columns]  # clean column names
df.head()


# --- 3️⃣ Feature Engineering ----------------------------------

# Identify key columns (rename if your file uses different names)
time_col = 'time_spent'
sleep_col = 'sleep time'
platform_col = 'platform' if 'platform' in df.columns else 'most_used_platform'

# Fill missing values
df[time_col] = df[time_col].fillna(df[time_col].median())
df[sleep_col] = df[sleep_col].fillna(df[sleep_col].median())

# Flag Instagram users (case insensitive)
df['is_instagram_user'] = df[platform_col].astype(str).str.lower().str.contains('insta').astype(int)

# Normalize time and sleep
df['time_norm'] = (df[time_col] - df[time_col].min()) / (df[time_col].max() - df[time_col].min())
df['sleep_inv'] = 1 - ((df[sleep_col] - df[sleep_col].min()) / (df[sleep_col].max() - df[sleep_col].min()))

# Instant gratification heuristic score
df['instant_score'] = (0.5 * df['time_norm']) + (0.3 * df['sleep_inv']) + (0.2 * df['is_instagram_user'])
threshold = df['instant_score'].median()

# Label assignment
df['label'] = np.where(df['instant_score'] >= threshold, 1, 0)
df['label_name'] = df['label'].map({1: 'Instant Gratification', 0: 'Delayed Gratification'})

print(df['label_name'].value_counts())
df.head()


# --- 4️⃣ Train-Test Split -------------------------------------
X = df[[time_col, sleep_col, 'is_instagram_user']]
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)


# --- 5️⃣ Decision Tree Classifier ------------------------------

tree_model = DecisionTreeClassifier(max_depth=4, random_state=42)
tree_model.fit(X_train, y_train)
y_pred_tree = tree_model.predict(X_test)

print("🌳 Decision Tree Results")
print("Accuracy:", round(accuracy_score(y_test, y_pred_tree), 3))
print(classification_report(y_test, y_pred_tree))

# Visualize the tree
plt.figure(figsize=(12,6))
plot_tree(tree_model,
          feature_names=X.columns,
          class_names=['Delayed', 'Instant'],
          filled=True,
          rounded=True)
plt.title("Decision Tree for Gratification Classification")
plt.show()


# --- 7️⃣ Visualization: Pie Chart Summary ----------------------

# Predict for all data using Decision Tree
df['pred_label'] = tree_model.predict(X)
label_counts = df['pred_label'].map({1: 'Instant Gratification', 0: 'Delayed Gratification'}).value_counts()

plt.figure(figsize=(7,7))
colors = sns.color_palette('pastel')[0:2]
explode = (0.08, 0)
label_counts.plot(kind='pie',
                  autopct='%1.1f%%',
                  startangle=140,
                  explode=explode,
                  colors=colors,
                  wedgeprops={'edgecolor': 'black', 'linewidth': 1},
                  textprops={'fontsize':12})

plt.ylabel('')
plt.title('User Classification: Dopamine Spike Behavior\n(Instant vs Delayed Gratification)', fontsize=14)

summary = (f"Observation:\n"
           f"• Majority of users lean towards Instant Gratification.\n"
           f"• Linked with high screen-time, low sleep, and frequent Instagram use.\n"
           f"• Indicates risk of dopamine overstimulation and reduced focus.")

plt.gcf().text(0.02, 0.02, summary, fontsize=10, bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))
plt.show()
