import sqlite3
import pandas as pd
import numpy as np

def extract_and_format():
    db_path = '/Users/ananya/Documents/NLP/Project_NLP/main_database.db'
    conn = sqlite3.connect(db_path)
    
    # 1. Load Data
    print("Loading data from SQLite databases...")
    df_main = pd.read_sql("SELECT PATNO, ANYFAMPD, COHORT_DEFINITION, ENROLL_AGE, SEX FROM patient_main", conn)
    df_1 = pd.read_sql("SELECT * FROM updrs_part_i", conn).drop(columns=['RECORD_ID'])
    df_2 = pd.read_sql("SELECT * FROM updrs_part_ii", conn).drop(columns=['RECORD_ID'])
    df_3 = pd.read_sql("SELECT * FROM updrs_part_iii", conn).drop(columns=['RECORD_ID'])
    df_4 = pd.read_sql("SELECT * FROM updrs_part_iv", conn).drop(columns=['RECORD_ID'])
    conn.close()
    
    # 2. Outer Join all time-series events
    print("Combining UPDRS parts into a single timeline (OUTER JOIN)...")
    df_events = pd.merge(df_1, df_2, on=['PATNO', 'EVENT_ID', 'INFODT'], how='outer')
    df_events = pd.merge(df_events, df_3, on=['PATNO', 'EVENT_ID', 'INFODT'], how='outer')
    df_events = pd.merge(df_events, df_4, on=['PATNO', 'EVENT_ID', 'INFODT'], how='outer')
    
    # 3. Sort by PATNO and Date
    print("Sorting sequences chronologically...")
    df_events['INFODT_FORMATTED'] = pd.to_datetime(df_events['INFODT'], format='%m/%Y', errors='coerce')
    df_events = df_events.sort_values(by=['PATNO', 'INFODT_FORMATTED'])
    
    # 4. Handle Missing Data via Forward Fill
    print("Imputing missing values via Forward-Fill...")
    cols_to_fill = [c for c in df_events.columns if c != 'PATNO']
    df_events[cols_to_fill] = df_events.groupby('PATNO')[cols_to_fill].ffill()
    
    # 5. Create Target Variable
    print("Generating TOTAL_UPDRS target variable...")
    # Sum of 4 components, treating missing parts as 0 specifically for the target sum calculation
    df_events['TOTAL_UPDRS'] = df_events[['NP1PTOT', 'NP2PTOT', 'NP3TOT', 'NP4TOT']].fillna(0).sum(axis=1)

    # 6. Fill remaining NaNs (initial baseline misses) with 0
    df_events = df_events.fillna(0)
    
    # Let's map PATNO back correctly since groupby ffill sometimes alters indexing
    df_events = df_events.reset_index(drop=True)
    if 'PATNO' not in df_events.columns:
        # Safety catch if patno became index
        df_events = df_events.reset_index()

    # Left join the static demographics
    df_unified = pd.merge(df_events, df_main, on='PATNO', how='left')
    
    # Process static demographic features for Tensor inclusion
    print("Formatting numeric features...")
    df_unified['SEX'] = pd.to_numeric(df_unified['SEX'], errors='coerce').fillna(0)
    df_unified['ENROLL_AGE'] = pd.to_numeric(df_unified['ENROLL_AGE'], errors='coerce').fillna(0)

    # Feature Selection (Drop ID strings and Target for X array)
    features_to_drop = ['PATNO', 'EVENT_ID', 'INFODT', 'INFODT_FORMATTED', 'TOTAL_UPDRS', 'ANYFAMPD', 'COHORT_DEFINITION']
    feature_cols = [c for c in df_unified.columns if c not in features_to_drop]

    # Convert all feature variables strictly to numeric format
    for col in feature_cols:
        df_unified[col] = pd.to_numeric(df_unified[col], errors='coerce').fillna(0)
        
    print("Constructing 3D Tensors (X, Y) ...")
    X_list = []
    Y_list = []
    
    MAX_SEQ_LEN = 10
    
    # Ensure sorted iteration
    df_unified = df_unified.sort_values(by=['PATNO', 'INFODT_FORMATTED'])
    
    for patno, group in df_unified.groupby('PATNO'):
        # We need at least 2 events chronologically to predict t+1 based on t
        if len(group) < 2:
            continue
        
        features = group[feature_cols].values
        targets = group['TOTAL_UPDRS'].values
        
        # Iterate over sequence steps to create shifted target predictions
        for i in range(1, len(group)):
            # Sequence consists of ALL events up to current idx (i)
            # Example: to predict event i=3, we feed the model events 0, 1, and 2.
            seq_x = features[:i]
            target_y = targets[i]
            
            # Pad or truncate sequence backwards to max length
            if len(seq_x) > MAX_SEQ_LEN:
                seq_x = seq_x[-MAX_SEQ_LEN:]
            elif len(seq_x) < MAX_SEQ_LEN:
                pad_len = MAX_SEQ_LEN - len(seq_x)
                pad = np.zeros((pad_len, seq_x.shape[1]))
                seq_x = np.vstack((pad, seq_x))
                
            X_list.append(seq_x)
            Y_list.append(target_y)

    X_np = np.array(X_list)
    Y_np = np.array(Y_list)
    
    print("\n--- Tensor Extraction Complete ---")
    print(f"X features structure: {X_np.shape} => (Samples, Max_Sequence_Length, Variables)")
    print(f"Y targets structure:  {Y_np.shape} => (Samples, Future_TOTAL_UPDRS)")
    
    np.save('/Users/ananya/Documents/NLP/Project_NLP/data_features.npy', X_np)
    np.save('/Users/ananya/Documents/NLP/Project_NLP/data_labels.npy', Y_np)
    print("Files successfully dumped to 'data_features.npy' and 'data_labels.npy'!")

if __name__ == '__main__':
    extract_and_format()
