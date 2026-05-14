import sqlite3
import pandas as pd
import numpy as np

import sqlite3
import pandas as pd
import numpy as np

def extract_and_format():
    db_path = 'local_artifacts/database/main_database.db'
    conn = sqlite3.connect(db_path)

    # 1. Load Data
    print("Loading data from SQLite database...")
    df_main = pd.read_sql("SELECT PATNO, ANYFAMPD, COHORT_DEFINITION, ENROLL_AGE, SEX FROM patient_main", conn)
    df_1 = pd.read_sql("SELECT * FROM updrs_part_i", conn).drop(columns=['RECORD_ID'])
    df_2 = pd.read_sql("SELECT * FROM updrs_part_ii", conn).drop(columns=['RECORD_ID'])
    df_3 = pd.read_sql("SELECT * FROM updrs_part_iii", conn).drop(columns=['RECORD_ID'])
    df_4 = pd.read_sql("SELECT * FROM updrs_part_iv", conn).drop(columns=['RECORD_ID'])
    conn.close()

    # 2. Outer join all event tables
    print("Combining UPDRS parts...")
    df_events = pd.merge(df_1, df_2, on=['PATNO', 'EVENT_ID', 'INFODT'], how='outer')
    df_events = pd.merge(df_events, df_3, on=['PATNO', 'EVENT_ID', 'INFODT'], how='outer')
    df_events = pd.merge(df_events, df_4, on=['PATNO', 'EVENT_ID', 'INFODT'], how='outer')

    # 3. Parse date and sort
    print("Sorting by patient and time...")
    df_events['INFODT_FORMATTED'] = pd.to_datetime(df_events['INFODT'], format='%m/%Y', errors='coerce')
    df_events = df_events.sort_values(by=['PATNO', 'INFODT_FORMATTED']).reset_index(drop=True)

    # 4. Build missing-value indicators BEFORE fill
    print("Creating missingness indicators...")
    raw_feature_cols = [c for c in df_events.columns if c not in ['PATNO', 'EVENT_ID', 'INFODT', 'INFODT_FORMATTED']]
    for col in raw_feature_cols:
        df_events[f'{col}_missing'] = df_events[col].isna().astype(np.float32)

    # 5. Forward fill within patient
    print("Forward-filling within each patient...")
    fill_cols = [c for c in df_events.columns if c not in ['PATNO']]
    df_events[fill_cols] = df_events.groupby('PATNO')[fill_cols].ffill()

    # 6. Create target
    print("Creating TOTAL_UPDRS target...")
    df_events['TOTAL_UPDRS'] = df_events[['NP1PTOT', 'NP2PTOT', 'NP3TOT', 'NP4TOT']].fillna(0).sum(axis=1)

    # 7. Fill any remaining NaNs
    print("Filling remaining NaNs with 0...")
    df_events = df_events.fillna(0)

    # 8. Merge static demographics
    print("Merging demographics...")
    df_unified = pd.merge(df_events, df_main, on='PATNO', how='left')

    df_unified['SEX'] = pd.to_numeric(df_unified['SEX'], errors='coerce').fillna(0)
    df_unified['ENROLL_AGE'] = pd.to_numeric(df_unified['ENROLL_AGE'], errors='coerce').fillna(0)

    # 9. Add explicit time features
    print("Adding time features...")
    df_unified['INFODT_FORMATTED'] = pd.to_datetime(df_unified['INFODT_FORMATTED'], errors='coerce')

    df_unified['months_since_first'] = (
        df_unified.groupby('PATNO')['INFODT_FORMATTED']
        .transform(lambda x: ((x - x.iloc[0]).dt.days / 30.44).fillna(0))
    )

    df_unified['months_since_prev'] = (
        df_unified.groupby('PATNO')['INFODT_FORMATTED']
        .diff()
        .dt.days.div(30.44)
        .fillna(0)
    )

    # 10. Choose feature columns
    features_to_drop = [
        'PATNO', 'EVENT_ID', 'INFODT', 'INFODT_FORMATTED',
        'TOTAL_UPDRS', 'ANYFAMPD', 'COHORT_DEFINITION'
    ]
    feature_cols = [c for c in df_unified.columns if c not in features_to_drop]

    for col in feature_cols:
        df_unified[col] = pd.to_numeric(df_unified[col], errors='coerce').fillna(0)

    print(f"Total feature columns before windowing: {len(feature_cols)}")

    # 11. Windowing
    print("Constructing X, Y, and masks...")
    X_list = []
    Y_list = []
    M_list = []

    MAX_SEQ_LEN = 10

    df_unified = df_unified.sort_values(by=['PATNO', 'INFODT_FORMATTED'])

    for patno, group in df_unified.groupby('PATNO'):
        if len(group) < 2:
            continue

        features = group[feature_cols].values.astype(np.float32)
        targets = group['TOTAL_UPDRS'].values.astype(np.float32)

        for i in range(1, len(group)):
            seq_x = features[:i]
            target_y = targets[i]

            real_len = min(len(seq_x), MAX_SEQ_LEN)

            if len(seq_x) > MAX_SEQ_LEN:
                seq_x = seq_x[-MAX_SEQ_LEN:]
                mask = np.ones(MAX_SEQ_LEN, dtype=np.float32)
            else:
                pad_len = MAX_SEQ_LEN - len(seq_x)
                pad = np.zeros((pad_len, seq_x.shape[1]), dtype=np.float32)
                seq_x = np.vstack((pad, seq_x))
                mask = np.concatenate([
                    np.zeros(pad_len, dtype=np.float32),
                    np.ones(len(seq_x) - pad_len, dtype=np.float32)
                ])

            X_list.append(seq_x)
            Y_list.append(target_y)
            M_list.append(mask)

    X_np = np.array(X_list, dtype=np.float32)
    Y_np = np.array(Y_list, dtype=np.float32)
    M_np = np.array(M_list, dtype=np.float32)

    print("\nBefore scaling:")
    print("X shape:", X_np.shape)
    print("Y shape:", Y_np.shape)
    print("Mask shape:", M_np.shape)

    # 12. Chronological split index for fitting scalers only on training portion
    split_idx = int(len(X_np) * 0.8)

    X_train_for_stats = X_np[:split_idx]
    Y_train_for_stats = Y_np[:split_idx]

    # 13. Selective feature scaling
    print("Computing feature scaling stats...")
    unique_counts = []
    for j in range(X_np.shape[2]):
        vals = X_train_for_stats[:, :, j]
        vals = vals.reshape(-1)
        unique_counts.append(len(np.unique(vals)))

    unique_counts = np.array(unique_counts)

    # Do not scale mostly-binary columns
    scale_feature_mask = unique_counts > 2

    feat_mean = X_train_for_stats.mean(axis=(0, 1))
    feat_std = X_train_for_stats.std(axis=(0, 1))
    feat_std[feat_std < 1e-6] = 1.0

    X_np_scaled = X_np.copy()
    X_np_scaled[:, :, scale_feature_mask] = (
        X_np[:, :, scale_feature_mask] - feat_mean[scale_feature_mask]
    ) / feat_std[scale_feature_mask]

    # 14. Scale target
    print("Scaling target...")
    y_mean = Y_train_for_stats.mean()
    y_std = Y_train_for_stats.std()
    if y_std < 1e-6:
        y_std = 1.0

    Y_np_scaled = (Y_np - y_mean) / y_std

    # 15. Save everything
    np.save('local_artifacts/data/data_features.npy', X_np_scaled)
    np.save('local_artifacts/data/data_labels.npy', Y_np_scaled)
    np.save('local_artifacts/data/data_mask.npy', M_np)

    np.savez(
        'local_artifacts/data/feature_scaler_stats.npz',
        mean=feat_mean,
        std=feat_std,
        scale_mask=scale_feature_mask.astype(np.int32),
        feature_names=np.array(feature_cols, dtype=object)
    )

    np.savez(
        'local_artifacts/data/target_scaler_stats.npz',
        mean=np.array([y_mean], dtype=np.float32),
        std=np.array([y_std], dtype=np.float32)
    )

    print("\n--- Extraction Complete ---")
    print(f"Saved X: {X_np_scaled.shape}")
    print(f"Saved Y: {Y_np_scaled.shape}")
    print(f"Saved Mask: {M_np.shape}")
    print("Files written successfully.")

if __name__ == '__main__':
    extract_and_format()

if __name__ == '__main__':
    extract_and_format()
