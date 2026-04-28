"""
Script to Add Age Column to E-Commerce Customer Churn Dataset
This creates realistic age data based on customer characteristics
"""

import pandas as pd
import numpy as np

print("="*70)
print("ADDING AGE COLUMN TO E-COMMERCE DATASET")
print("="*70)

# Load dataset
print("\n[1/4] Loading dataset...")
try:
    df = pd.read_excel('E Commerce Dataset.xlsx', sheet_name='E Comm')
    print(f"✓ Dataset loaded successfully!")
except:
    print("✗ ERROR: Could not find 'E Commerce Dataset.xlsx'")
    print("Make sure the file is in the same folder as this script!")
    exit(1)

print(f"Original shape: {df.shape}")
print(f"Original columns ({len(df.columns)}): {df.columns.tolist()}")

# Check if Age already exists
if 'Age' in df.columns:
    print("\n⚠️  WARNING: Age column already exists!")
    response = input("Do you want to overwrite it? (yes/no): ")
    if response.lower() != 'yes':
        print("Aborted. No changes made.")
        exit(0)

# Generate Age based on realistic patterns
print("\n[2/4] Generating age data based on customer characteristics...")
np.random.seed(42)  # For reproducibility

ages = []

for idx, row in df.iterrows():
    # Progress indicator
    if idx % 1000 == 0 and idx > 0:
        print(f"  Processing... {idx}/{len(df)} customers")
    
    # Base age: 35 years (average customer)
    base_age = 35
    
    # FACTOR 1: Tenure (longer customers tend to be older)
    tenure = row.get('Tenure', 0)
    if pd.notna(tenure):
        if tenure > 20:
            base_age += 15  # Long-term customers (50+)
        elif tenure > 10:
            base_age += 8   # Medium-term customers (40s)
        elif tenure < 3:
            base_age -= 10  # New customers (younger)
    
    # FACTOR 2: Marital Status
    marital = row.get('MaritalStatus', '')
    if pd.notna(marital):
        if marital == 'Single':
            base_age -= 7   # Singles tend to be younger
        elif marital == 'Married':
            base_age += 5   # Married tend to be older
        elif marital == 'Divorced':
            base_age += 8   # Divorced tend to be older
    
    # FACTOR 3: City Tier (urban vs rural)
    city_tier = row.get('CityTier', 2)
    if pd.notna(city_tier):
        if city_tier == 1:
            base_age -= 3   # Tier 1 cities: younger professionals
        elif city_tier == 3:
            base_age += 2   # Tier 3 cities: slightly older
    
    # FACTOR 4: Number of Devices (tech-savvy = younger)
    devices = row.get('NumberOfDeviceRegistered', 0)
    if pd.notna(devices):
        if devices >= 4:
            base_age -= 5   # Many devices = tech-savvy = younger
        elif devices == 1:
            base_age += 3   # One device = less tech-savvy = older
    
    # FACTOR 5: Hours on App (younger people spend more time on apps)
    app_hours = row.get('HourSpendOnApp', 0)
    if pd.notna(app_hours):
        if app_hours > 3:
            base_age -= 4   # Heavy app users = younger
        elif app_hours < 0.5:
            base_age += 4   # Light app users = older
    
    # FACTOR 6: Preferred Payment Mode
    payment = row.get('PreferredPaymentMode', '')
    if pd.notna(payment):
        if payment in ['E wallet', 'UPI']:
            base_age -= 3   # Digital payment = younger
        elif payment == 'COD':
            base_age += 5   # Cash on delivery = older
    
    # Add randomness (+/- 8 years for variation)
    age = base_age + np.random.randint(-8, 9)
    
    # Ensure age is in realistic range (18-70)
    age = max(18, min(70, age))
    
    ages.append(age)

print(f"  ✓ Processed all {len(df)} customers")

# Add Age column to dataframe
df['Age'] = ages

print(f"\n[3/4] Age column statistics:")
print(f"  Minimum age:     {df['Age'].min()}")
print(f"  Maximum age:     {df['Age'].max()}")
print(f"  Average age:     {df['Age'].mean():.1f}")
print(f"  Median age:      {df['Age'].median():.1f}")
print(f"\n  Age distribution:")
print(f"    18-25 years:   {((df['Age'] >= 18) & (df['Age'] <= 25)).sum()} customers ({((df['Age'] >= 18) & (df['Age'] <= 25)).sum()/len(df)*100:.1f}%)")
print(f"    26-35 years:   {((df['Age'] >= 26) & (df['Age'] <= 35)).sum()} customers ({((df['Age'] >= 26) & (df['Age'] <= 35)).sum()/len(df)*100:.1f}%)")
print(f"    36-45 years:   {((df['Age'] >= 36) & (df['Age'] <= 45)).sum()} customers ({((df['Age'] >= 36) & (df['Age'] <= 45)).sum()/len(df)*100:.1f}%)")
print(f"    46-55 years:   {((df['Age'] >= 46) & (df['Age'] <= 55)).sum()} customers ({((df['Age'] >= 46) & (df['Age'] <= 55)).sum()/len(df)*100:.1f}%)")
print(f"    56-70 years:   {((df['Age'] >= 56) & (df['Age'] <= 70)).sum()} customers ({((df['Age'] >= 56) & (df['Age'] <= 70)).sum()/len(df)*100:.1f}%)")

# Save files
print("\n[4/4] Saving files...")

# Save as Excel
output_excel = 'E Commerce Dataset with Age.xlsx'
df.to_excel(output_excel, sheet_name='E Comm', index=False)
print(f"✓ Saved Excel: {output_excel}")

# Save as CSV backup
output_csv = 'E Commerce Dataset with Age.csv'
df.to_csv(output_csv, index=False)
print(f"✓ Saved CSV:   {output_csv}")

print("\n" + "="*70)
print("SUCCESS! Age column added successfully!")
print("="*70)
print("\nNext steps:")
print("1. Backup your original file (optional)")
print("2. Rename 'E Commerce Dataset with Age.xlsx' to 'E Commerce Dataset.xlsx'")
print("3. Run your ecommerce_app.py")
print("\nNow age-based retention strategies will work! 🎉")