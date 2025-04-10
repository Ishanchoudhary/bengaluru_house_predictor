import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

# --- Data Loading and Initial Inspection ---
print("--- Data Loading ---")
df = pd.read_csv('Bengaluru_House_Data.csv')
print("First 5 rows of the dataset:")
print(df.head())
print("\nInformation about the dataset:")
print(df.info())

# --- Data Cleaning and Preparation ---
print("\n--- Data Cleaning and Preparation ---")
df = df.drop(['area_type', 'availability', 'society'], axis='columns')
print("DataFrame after dropping 'area_type', 'availability', 'society' columns:")
print(df.head())

print("\nNull values before handling:")
print(df.isnull().sum())

df.dropna(subset=['location', 'size', 'bath'], inplace=True)
print("\nNull values after dropping rows with nulls in 'location', 'size', or 'bath':")
print(df.isnull().sum())

df['balcony'].fillna(df['balcony'].median(), inplace=True)
print("\nNull values after filling 'balcony' with median:")
print(df.isnull().sum())

df['bhk'] = df['size'].apply(lambda x: int(x.split(' ')[0]))
df = df.drop('size', axis='columns')
print("\nDataFrame after converting 'size' to 'bhk' and dropping 'size' column:")
print(df.head())

print("\nUnique values in 'total_sqft' before conversion:")
print(df['total_sqft'].unique())

def convert_sqft_to_num(x):
    try:
        tokens = x.split('-')
        if len(tokens) == 2:
            return (float(tokens[0]) + float(tokens[1])) / 2
        return float(x)
    except:
        return None

df['total_sqft'] = df['total_sqft'].apply(convert_sqft_to_num)
df.dropna(subset=['total_sqft'], inplace=True)
print("\nDataFrame after converting 'total_sqft' to numeric and dropping problematic rows:")
print(df.head())

df['price_per_sqft'] = (df['price'] * 100000) / df['total_sqft']
print("\nDataFrame with 'price_per_sqft' feature:")
print(df.head())

# --- Exploratory Data Analysis (EDA) & Outlier Removal ---
print("\n--- EDA & Outlier Removal ---")
print("Number of unique locations:", len(df['location'].unique()))

df['location'] = df['location'].apply(lambda x: x.strip())

location_stats = df['location'].value_counts(ascending=False)
location_less_than_10 = location_stats[location_stats <= 10]
df['location'] = df['location'].apply(lambda x: 'other' if x in location_less_than_10 else x)
print("Number of unique locations after grouping 'other':", len(df['location'].unique()))

print("\nShape of DataFrame before sqft/bhk outlier removal:", df.shape)
df = df[~(df['total_sqft'] / df['bhk'] < 300)]
print("Shape of DataFrame after sqft/bhk outlier removal:", df.shape)

def remove_pps_outliers(df):
    df_out = pd.DataFrame()
    for key, subdf in df.groupby('location'):
        m = subdf['price_per_sqft'].mean()
        st = subdf['price_per_sqft'].std()
        reduced_df = subdf[(subdf['price_per_sqft'] > (m - st)) & (subdf['price_per_sqft'] <= (m + st))]
        df_out = pd.concat([df_out, reduced_df], ignore_index=True)
    return df_out

print("\nShape of DataFrame before price_per_sqft outlier removal:", df.shape)
df = remove_pps_outliers(df)
print("Shape of DataFrame after price_per_sqft outlier removal:", df.shape)

print("\nShape of DataFrame before bath vs. bhk outlier removal:", df.shape)
df = df[df['bath'] < df['bhk'] + 2]
print("Shape of DataFrame after bath vs. bhk outlier removal:", df.shape)

df = df.drop('price_per_sqft', axis='columns')
print("\nDataFrame after dropping 'price_per_sqft' column:")
print(df.head())

df.to_csv('cleaned_bengaluru_house_data.csv', index=False)
print("\nCleaned data saved to 'cleaned_bengaluru_house_data.csv'")

# --- Feature Engineering ---
print("\n--- Feature Engineering ---")
dummies = pd.get_dummies(df['location'])
df = pd.concat([df, dummies], axis='columns')
df = df.drop('location', axis='columns')
print("Shape of DataFrame after one-hot encoding 'location':", df.shape)
print("\nDataFrame after one-hot encoding:")
print(df.head())

# --- Model Training and Evaluation ---
print("\n--- Model Training and Evaluation ---")
X = df.drop(['price'], axis='columns')
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")

# Linear Regression
print("\nTraining Linear Regression model...")
lr_clf = LinearRegression()
lr_clf.fit(X_train, y_train)
y_pred_lr = lr_clf.predict(X_test)
r2_lr = r2_score(y_test, y_pred_lr)
mae_lr = mean_absolute_error(y_test, y_pred_lr)
mse_lr = mean_squared_error(y_test, y_pred_lr)
print("Linear Regression Model Evaluation:")
print(f"R-squared: {r2_lr:.2f}")
print(f"Mean Absolute Error (MAE): {mae_lr:.2f}")
print(f"Mean Squared Error (MSE): {mse_lr:.2f}")

# Random Forest Regressor
print("\nTraining Random Forest Regressor model...")
rf_clf = RandomForestRegressor(n_estimators=100, random_state=42)
rf_clf.fit(X_train, y_train)
y_pred_rf = rf_clf.predict(X_test)

r2_rf = r2_score(y_test, y_pred_rf)
mae_rf = mean_absolute_error(y_test, y_pred_rf)
mse_rf = mean_squared_error(y_test, y_pred_rf)
print("Random Forest Regressor Model Evaluation:")
print(f"R-squared: {r2_rf:.2f}")
print(f"Mean Absolute Error (MAE): {mae_rf:.2f}")
print(f"Mean Squared Error (MSE): {mse_rf:.2f}")

# Save model and columns
joblib.dump(rf_clf, 'bangalore_house_price_model.pkl')
joblib.dump(X.columns, 'bangalore_house_price_columns.pkl')
print("\nRandom Forest Regressor model and columns saved successfully.")

# --- Prediction Function ---
print("\n--- Testing Prediction Function ---")
def predict_price(location, sqft, bath, bhk, model, columns):
    loc_index = np.where(columns == location)[0]
    x = np.zeros(len(columns))
    x[0] = sqft
    x[1] = bath
    x[2] = bhk
    if len(loc_index) > 0:
        x[loc_index[0]] = 1
    return model.predict([x])[0]

try:
    if 'Electronic City Phase II' in X.columns:
        pred_price1 = predict_price('Electronic City Phase II', 1000, 2, 2, rf_clf, X.columns)
        print(f"Predicted price for 1000 sqft, 2 BHK, 2 Bath in Electronic City Phase II: {pred_price1:.2f} Lakhs")
    else:
        print("Electronic City Phase II not found in training columns. Skipping prediction for this location.")

    if 'Rajaji Nagar' in X.columns:
        pred_price2 = predict_price('Rajaji Nagar', 1500, 3, 3, rf_clf, X.columns)
        print(f"Predicted price for 1500 sqft, 3 BHK, 3 Bath in Rajaji Nagar: {pred_price2:.2f} Lakhs")
    else:
        print("Rajaji Nagar not found in training columns. Skipping prediction for this location.")

    if 'Marathahalli' in X.columns:
        pred_price3 = predict_price('Marathahalli', 2000, 4, 4, rf_clf, X.columns)
        print(f"Predicted price for 2000 sqft, 4 BHK, 4 Bath in Marathahalli: {pred_price3:.2f} Lakhs")
    else:
        print("Marathahalli not found in training columns. Skipping prediction for this location.")

except Exception as e:
    print(f"An error occurred during prediction testing: {e}")