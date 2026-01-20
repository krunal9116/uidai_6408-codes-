"""
COMPREHENSIVE AADHAAR ENROLMENT DATA CLEANING
Cleaning steps:
1. Data size assessment
2. Handle null values
3. Handle missing values
4. Handle negative/invalid age counts
5. Remove duplicates
6. Validate data consistency
"""

import pandas as pd
import numpy as np
import os

# ==========================================
# 1. LOAD DATA WITH PROPER SETTINGS
# ==========================================
print("📊 STEP 1: LOADING DATA")
print("=" * 50)

# Load your enrolment data
eno_df = pd.read_csv(r"E:\Edunet\UDAI_Hackathon\UDAI_Hackathon\code\uidai_final_analysis_ready.csv")

print(f"✅ Data loaded successfully!")
print(f"   Shape: {eno_df.shape[0]} rows, {eno_df.shape[1]} columns")
print(f"   Memory usage: {eno_df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")

print("\nFirst 5 rows:")
print(eno_df.head())

print("\nData types:")
print(eno_df.dtypes)

# ==========================================
# 2. EXPLORE DATA STRUCTURE
# ==========================================
print("\n\n🔍 STEP 2: DATA EXPLORATION")
print("=" * 50)

# Basic info
print("\n1. COLUMN NAMES:")
print(eno_df.columns.tolist())

print("\n2. MISSING VALUES:")
missing_summary = eno_df.isnull().sum()
missing_percentage = (eno_df.isnull().sum() / len(eno_df) * 100).round(2)

missing_df = pd.DataFrame({
    'Missing Count': missing_summary,
    'Missing %': missing_percentage
})
print(missing_df[missing_df['Missing Count'] > 0])

print("\n3. BASIC STATISTICS:")
print(eno_df.describe())

# ==========================================
# 3. DATA CLEANING
# ==========================================
print("\n\n🧹 STEP 3: DATA CLEANING")
print("=" * 50)

# Create a copy for cleaning
eno_clean = eno_df.copy()
original_rows = len(eno_clean)

print(f"Starting with {original_rows:,} rows")

# 3.1 Drop null values in CRITICAL columns only
print("\n3.1 HANDLING NULL VALUES:")
critical_columns = ['date', 'state', 'district', 'pincode']
available_critical = [col for col in critical_columns if col in eno_clean.columns]

if available_critical:
    before = len(eno_clean)
    eno_clean = eno_clean.dropna(subset=available_critical)
    print(f"   Dropped {before - len(eno_clean)} rows with nulls in critical columns")
else:
    print("   Warning: Critical columns not found in dataset")

# 3.2 Handle missing values in age columns
print("\n3.2 HANDLING MISSING VALUES IN AGE COLUMNS:")
age_columns = [col for col in eno_clean.columns if "age" in col.lower()]

if age_columns:
    print(f"   Found {len(age_columns)} age columns: {age_columns}")
    
    # Check for missing values in age columns
    age_missing = eno_clean[age_columns].isnull().sum()
    print("\n   Missing values in age columns:")
    for col, count in age_missing.items():
        if count > 0:
            print(f"   - {col}: {count} missing values ({count/len(eno_clean)*100:.2f}%)")
    
    # Fill missing age values with 0 (assuming no enrolment)
    # Alternatively, you could fill with median if appropriate
    for col in age_columns:
        eno_clean[col] = eno_clean[col].fillna(0)
    
    print("   ✅ Filled missing age values with 0")
else:
    print("   Warning: No age columns found")

# 3.3 Handle negative/invalid age values
print("\n3.3 HANDLING NEGATIVE/INVALID AGE VALUES:")

if age_columns:
    negative_counts = {}
    
    for col in age_columns:
        # Find negative values
        negative_mask = eno_clean[col] < 0
        negative_count = negative_mask.sum()
        
        if negative_count > 0:
            negative_counts[col] = negative_count
            
            # Replace negative values with 0
            eno_clean.loc[negative_mask, col] = 0
            print(f"   - {col}: Fixed {negative_count} negative values (set to 0)")
    
    if not negative_counts:
        print("   ✅ No negative values found in age columns")
    
    # Also check for unusually high values (potential outliers)
    print("\n   Checking for potential outliers:")
    for col in age_columns:
        Q1 = eno_clean[col].quantile(0.25)
        Q3 = eno_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        upper_bound = Q3 + (3 * IQR)  # Using 3*IQR for wider range
        
        outliers = eno_clean[eno_clean[col] > upper_bound]
        if len(outliers) > 0:
            print(f"   - {col}: {len(outliers)} potential outliers (> {upper_bound:.0f})")
            # You could cap these values if needed:
            # eno_clean.loc[eno_clean[col] > upper_bound, col] = upper_bound
else:
    print("   Skipping: No age columns found")

# 3.4 Remove duplicates
print("\n3.4 REMOVING DUPLICATES:")

# Check for exact duplicates
exact_duplicates = eno_clean.duplicated().sum()
print(f"   Exact duplicate rows: {exact_duplicates}")

if exact_duplicates > 0:
    eno_clean = eno_clean.drop_duplicates()
    print(f"   ✅ Removed {exact_duplicates} exact duplicates")
else:
    print("   ✅ No exact duplicates found")

# Check for logical duplicates (same location/date)
print("\n   Checking for logical duplicates:")
key_columns = ['date', 'state', 'district', 'pincode']
available_keys = [col for col in key_columns if col in eno_clean.columns]

if available_keys and len(available_keys) >= 2:
    logical_duplicates = eno_clean.duplicated(subset=available_keys).sum()
    print(f"   Rows with same location/date: {logical_duplicates}")
    
    if logical_duplicates > 0:
        print("\n   Sample of logical duplicates:")
        dup_samples = eno_clean[eno_clean.duplicated(subset=available_keys, keep=False)]
        print(dup_samples.head(10))
        
        # Strategy 1: Keep the one with highest total enrolment
        if age_columns:
            eno_clean['total_enrolment'] = eno_clean[age_columns].sum(axis=1)
            eno_clean = eno_clean.sort_values('total_enrolment', ascending=False)
            eno_clean = eno_clean.drop_duplicates(subset=available_keys, keep='first')
            eno_clean = eno_clean.drop(columns=['total_enrolment'])
            print(f"   ✅ Kept rows with highest enrolment for each location")
        
        # Strategy 2: Aggregate duplicates (alternative approach)
        # eno_clean = eno_clean.groupby(available_keys, as_index=False).sum()
else:
    print("   Skipping logical duplicate check: Not enough key columns")

# ==========================================
# 4. DATA VALIDATION
# ==========================================
print("\n\n✅ STEP 4: DATA VALIDATION")
print("=" * 50)

# 4.1 Validate date format
if 'date' in eno_clean.columns:
    print("\n4.1 VALIDATING DATES:")
    try:
        # Convert to datetime
        eno_clean['date'] = pd.to_datetime(eno_clean['date'], errors='coerce')
        invalid_dates = eno_clean['date'].isnull().sum()
        
        if invalid_dates > 0:
            print(f"   ⚠️ Found {invalid_dates} invalid dates")
            # Option: Drop rows with invalid dates
            # eno_clean = eno_clean.dropna(subset=['date'])
        else:
            print(f"   ✅ All dates are valid")
            print(f"   Date range: {eno_clean['date'].min().date()} to {eno_clean['date'].max().date()}")
    except Exception as e:
        print(f"   ❌ Date validation error: {e}")

# 4.2 Validate pincodes (if applicable)
if 'pincode' in eno_clean.columns:
    print("\n4.2 VALIDATING PINCODES:")
    eno_clean['pincode'] = eno_clean['pincode'].astype(str).str.strip()
    
    # Check for 6-digit pincodes
    valid_pincode_mask = eno_clean['pincode'].str.match(r'^\d{6}$')
    invalid_pincodes = (~valid_pincode_mask).sum()
    
    if invalid_pincodes > 0:
        print(f"   ⚠️ Found {invalid_pincodes} invalid pincodes (not 6 digits)")
        print("   Sample of invalid pincodes:")
        print(eno_clean[~valid_pincode_mask]['pincode'].unique()[:10])
        
        # Clean pincodes: keep only digits
        eno_clean['pincode'] = eno_clean['pincode'].str.replace(r'\D', '', regex=True)
        eno_clean['pincode'] = eno_clean['pincode'].str.zfill(6)
    else:
        print("   ✅ All pincodes are valid 6-digit codes")

# 4.3 Standardize text fields
print("\n4.3 STANDARDIZING TEXT FIELDS:")
text_columns = ['state', 'district']
available_text = [col for col in text_columns if col in eno_clean.columns]

for col in available_text:
    before_samples = eno_clean[col].unique()[:3] if len(eno_clean[col].unique()) > 3 else eno_clean[col].unique()
    eno_clean[col] = eno_clean[col].astype(str).str.strip().str.title()
    after_samples = eno_clean[col].unique()[:3] if len(eno_clean[col].unique()) > 3 else eno_clean[col].unique()
    
    print(f"   {col}: Standardized text formatting")
    # print(f"     Before: {before_samples}")
    # print(f"     After: {after_samples}")

# 4.4 Add data quality metrics
print("\n4.4 DATA QUALITY METRICS:")

# Calculate total enrolment for validation
if age_columns:
    eno_clean['total_enrolment'] = eno_clean[age_columns].sum(axis=1)
    
    # Check for zero enrolment rows
    zero_enrolment = (eno_clean['total_enrolment'] == 0).sum()
    print(f"   Rows with zero enrolment: {zero_enrolment}")
    
    if zero_enrolment > 0:
        print(f"   Percentage: {zero_enrolment/len(eno_clean)*100:.2f}%")
        # Optional: Remove zero enrolment rows
        # eno_clean = eno_clean[eno_clean['total_enrolment'] > 0]

# ==========================================
# 5. SAVE CLEANED DATA
# ==========================================
print("\n\n💾 STEP 5: SAVING CLEANED DATA")
print("=" * 50)

# Save cleaned data
output_path = r"E:\Edunet\UDAI_Hackathon\UDAI_Hackathon\code\eno_operations\combined_Enrollement_cleaned.csv"
eno_clean.to_csv(output_path, index=False)
print(f"✅ Cleaned data saved to: {output_path}")

# Save cleaning report
cleaning_report = f"""
AADHAAR ENROLMENT DATA CLEANING REPORT
========================================
Original dataset: {original_rows:,} rows
Cleaned dataset: {len(eno_clean):,} rows
Rows removed: {original_rows - len(eno_clean):,} rows

CLEANING OPERATIONS PERFORMED:
1. Removed null values in critical columns
2. Filled missing age values with 0
3. Fixed negative age values
4. Removed exact duplicates: {exact_duplicates} rows
5. Standardized text formatting
6. Validated dates and pincodes

DATA QUALITY SUMMARY:
- Missing values remaining: {eno_clean.isnull().sum().sum()}
- Negative values remaining: {(eno_clean[age_columns] < 0).sum().sum() if age_columns else 'N/A'}
- Duplicate rows remaining: {eno_clean.duplicated().sum()}

COLUMN SUMMARY:
{eno_clean.dtypes.to_string()}

SAMPLE OF CLEANED DATA (first 5 rows):
{eno_clean.head().to_string()}
"""

report_path = r"E:\Edunet\UDAI_Hackathon\UDAI_Hackathon\code\cleaning_report.txt"
with open(report_path, 'w') as f:
    f.write(cleaning_report)

print(f"✅ Cleaning report saved to: {report_path}")

# ==========================================
# 6. FINAL SUMMARY
# ==========================================
print("\n\n🎉 CLEANING PROCESS COMPLETE!")
print("=" * 50)

print(f"\n📊 FINAL DATASET STATISTICS:")
print(f"   Rows: {len(eno_clean):,}")
print(f"   Columns: {len(eno_clean.columns)}")
print(f"   Memory: {eno_clean.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")

if age_columns:
    print(f"\n📈 AGE GROUP TOTALS:")
    for col in age_columns:
        total = eno_clean[col].sum()
        print(f"   {col}: {total:,.0f}")

print(f"\n📍 GEOGRAPHIC COVERAGE:")
if 'state' in eno_clean.columns:
    print(f"   States: {eno_clean['state'].nunique()}")
if 'district' in eno_clean.columns:
    print(f"   Districts: {eno_clean['district'].nunique()}")

print(f"\n📅 TEMPORAL COVERAGE:")
if 'date' in eno_clean.columns and pd.api.types.is_datetime64_any_dtype(eno_clean['date']):
    print(f"   From: {eno_clean['date'].min().date()}")
    print(f"   To: {eno_clean['date'].max().date()}")
    print(f"   Days: {(eno_clean['date'].max() - eno_clean['date'].min()).days + 1}")

print("\n" + "=" * 50)
print("✅ Ready for analysis!")
print("=" * 50)

# Display first few rows of cleaned data
print("\nCleaned data preview:")
print(eno_clean.head())

print(eno_clean['state'].unique())