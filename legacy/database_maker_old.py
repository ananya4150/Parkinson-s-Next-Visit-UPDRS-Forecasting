import csv
import sqlite3
import os

def create_main_database():
    family_csv_path = '/Users/ananya/Documents/NLP/Project_NLP/DATA/Family_History_21Apr2026.csv'
    participant_csv_path = '/Users/ananya/Documents/NLP/Project_NLP/DATA/Participant_Status_21Apr2026.csv'
    demographics_csv_path = '/Users/ananya/Documents/NLP/Project_NLP/DATA/Demographics_21Apr2026.csv'
    updrs_part_i_path = '/Users/ananya/Documents/NLP/Project_NLP/DATA/MDS-UPDRS_Part_I_Patient_Questionnaire_21Apr2026.csv'
    updrs_part_ii_path = '/Users/ananya/Documents/NLP/Project_NLP/DATA/MDS_UPDRS_Part_II__Patient_Questionnaire_21Apr2026.csv'
    updrs_part_iii_path = '/Users/ananya/Documents/NLP/Project_NLP/DATA/MDS-UPDRS_Part_III_21Apr2026.csv'
    updrs_part_iv_path = '/Users/ananya/Documents/NLP/Project_NLP/DATA/MDS-UPDRS_Part_IV__Motor_Complications_21Apr2026.csv'
    db_file_path = '/Users/ananya/Documents/NLP/Project_NLP/main_database.db'
    
    # Establish connection to the database
    conn = sqlite3.connect(db_file_path)
    cursor = conn.cursor()
    
    # Drop tables if they exist
    cursor.execute('DROP TABLE IF EXISTS patient_main')
    cursor.execute('DROP TABLE IF EXISTS updrs_part_i')
    cursor.execute('DROP TABLE IF EXISTS updrs_part_ii')
    cursor.execute('DROP TABLE IF EXISTS updrs_part_iii')
    cursor.execute('DROP TABLE IF EXISTS updrs_part_iv')
    
    # Create the static dimension table
    cursor.execute('''
        CREATE TABLE patient_main (
            PATNO INTEGER PRIMARY KEY,
            ANYFAMPD TEXT,
            COHORT_DEFINITION TEXT,
            ENROLL_AGE REAL,
            SEX INTEGER
        )
    ''')
    
    # Create the longitudinal fact table for Part I
    cursor.execute('''
        CREATE TABLE updrs_part_i (
            RECORD_ID INTEGER PRIMARY KEY AUTOINCREMENT,
            PATNO INTEGER,
            EVENT_ID TEXT,
            INFODT TEXT,
            NP1SLPN INTEGER,
            NP1SLPD INTEGER,
            NP1PAIN INTEGER,
            NP1URIN INTEGER,
            NP1CNST INTEGER,
            NP1LTHD INTEGER,
            NP1FATG INTEGER,
            NP1PTOT INTEGER,
            FOREIGN KEY(PATNO) REFERENCES patient_main(PATNO)
        )
    ''')

    # Create the longitudinal fact table for Part II
    cursor.execute('''
        CREATE TABLE updrs_part_ii (
            RECORD_ID INTEGER PRIMARY KEY AUTOINCREMENT,
            PATNO INTEGER,
            EVENT_ID TEXT,
            INFODT TEXT,
            NP2SPCH INTEGER,
            NP2SALV INTEGER,
            NP2SWAL INTEGER,
            NP2EAT INTEGER,
            NP2DRES INTEGER,
            NP2HYGN INTEGER,
            NP2HWRT INTEGER,
            NP2HOBB INTEGER,
            NP2TURN INTEGER,
            NP2TRMR INTEGER,
            NP2RISE INTEGER,
            NP2WALK INTEGER,
            NP2FREZ INTEGER,
            NP2PTOT INTEGER,
            FOREIGN KEY(PATNO) REFERENCES patient_main(PATNO)
        )
    ''')

    # Create the longitudinal fact table for Part III
    cursor.execute('''
        CREATE TABLE updrs_part_iii (
            RECORD_ID INTEGER PRIMARY KEY AUTOINCREMENT,
            PATNO INTEGER,
            EVENT_ID TEXT,
            INFODT TEXT,
            NP3SPCH INTEGER,
            NP3FACXP INTEGER,
            NP3RIGN INTEGER,
            NP3RIGRU INTEGER,
            NP3RIGLU INTEGER,
            NP3RIGRL INTEGER,
            NP3RIGLL INTEGER,
            NP3FTAPR INTEGER,
            NP3FTAPL INTEGER,
            NP3HMOVR INTEGER,
            NP3HMOVL INTEGER,
            NP3PRSPR INTEGER,
            NP3PRSPL INTEGER,
            NP3TTAPR INTEGER,
            NP3TTAPL INTEGER,
            NP3LGAGR INTEGER,
            NP3LGAGL INTEGER,
            NP3RISNG INTEGER,
            NP3GAIT INTEGER,
            NP3FRZGT INTEGER,
            NP3PSTBL INTEGER,
            NP3POSTR INTEGER,
            NP3BRADY INTEGER,
            NP3PTRMR INTEGER,
            NP3PTRML INTEGER,
            NP3KTRMR INTEGER,
            NP3KTRML INTEGER,
            NP3RTARU INTEGER,
            NP3RTALU INTEGER,
            NP3RTARL INTEGER,
            NP3RTALL INTEGER,
            NP3RTALJ INTEGER,
            NP3RTCON INTEGER,
            NP3TOT INTEGER,
            FOREIGN KEY(PATNO) REFERENCES patient_main(PATNO)
        )
    ''')
    
    # Create the longitudinal fact table for Part IV
    cursor.execute('''
        CREATE TABLE updrs_part_iv (
            RECORD_ID INTEGER PRIMARY KEY AUTOINCREMENT,
            PATNO INTEGER,
            EVENT_ID TEXT,
            INFODT TEXT,
            NP4FLCTI INTEGER,
            NP4FLCTX INTEGER,
            NP4DYSTN INTEGER,
            NP4DYSTNDEN INTEGER,
            NP4DYSTNNUM INTEGER,
            NP4DYSTNPCT INTEGER,
            NP4TOT INTEGER,
            FOREIGN KEY(PATNO) REFERENCES patient_main(PATNO)
        )
    ''')
    
    unique_patients = {}
    
    def init_patient():
        return {
            'ANYFAMPD': None,
            'COHORT_DEFINITION': None,
            'ENROLL_AGE': None,
            'SEX': None
        }

    print("Reading Family History CSV...")
    with open(family_csv_path, mode='r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                patno = int(row['PATNO'])
            except (ValueError, KeyError):
                continue
                
            anyfampd = row.get('ANYFAMPD', '').strip()
            
            if patno not in unique_patients:
                unique_patients[patno] = init_patient()
                
            if anyfampd and not unique_patients[patno]['ANYFAMPD']:
                unique_patients[patno]['ANYFAMPD'] = anyfampd

    print("Reading Participant Status CSV...")
    with open(participant_csv_path, mode='r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                patno = int(row['PATNO'])
            except (ValueError, KeyError):
                continue
                
            cohort = row.get('COHORT_DEFINITION', '').strip()
            age_str = row.get('ENROLL_AGE', '').strip()
            
            try:
                age = float(age_str) if age_str else None
            except ValueError:
                age = None
            
            if patno not in unique_patients:
                unique_patients[patno] = init_patient()
                
            unique_patients[patno]['COHORT_DEFINITION'] = cohort or None
            unique_patients[patno]['ENROLL_AGE'] = age

    print("Reading Demographics CSV...")
    with open(demographics_csv_path, mode='r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                patno = int(row['PATNO'])
            except (ValueError, KeyError):
                continue
                
            sex_str = row.get('SEX', '').strip()
            sex = int(sex_str) if sex_str.isdigit() else None
            
            if patno not in unique_patients:
                unique_patients[patno] = init_patient()
                
            unique_patients[patno]['SEX'] = sex
                    
    print("Inserting data into patient_main table...")
    count = 0
    for patno, data in unique_patients.items():
        cursor.execute('''
            INSERT INTO patient_main (
                PATNO, ANYFAMPD, COHORT_DEFINITION, ENROLL_AGE, SEX
            )
            VALUES (?, ?, ?, ?, ?)
        ''', (
            patno, data['ANYFAMPD'], data['COHORT_DEFINITION'], data['ENROLL_AGE'], data['SEX']
        ))
        count += 1
        
    print(f"Success! Inserted {count} unique patients into the database.")
    
    print("Reading and inserting MDS-UPDRS Part I longitudinal records...")
    updrs_count = 0
    with open(updrs_part_i_path, mode='r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                patno = int(row['PATNO'])
            except (ValueError, KeyError):
                continue
                
            event_id = row.get('EVENT_ID', '').strip()
            infodt = row.get('INFODT', '').strip()
            
            def get_int(key):
                val = row.get(key, '').strip()
                return int(val) if val.isdigit() else None
                
            cursor.execute('''
                INSERT INTO updrs_part_i (
                    PATNO, EVENT_ID, INFODT,
                    NP1SLPN, NP1SLPD, NP1PAIN, NP1URIN, NP1CNST, NP1LTHD, NP1FATG, NP1PTOT
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                patno, event_id, infodt,
                get_int('NP1SLPN'), get_int('NP1SLPD'), get_int('NP1PAIN'), get_int('NP1URIN'),
                get_int('NP1CNST'), get_int('NP1LTHD'), get_int('NP1FATG'), get_int('NP1PTOT')
            ))
            updrs_count += 1

    print(f"Success! Inserted {updrs_count} longitudinal observation records into updrs_part_i.")

    print("Reading and inserting MDS-UPDRS Part II longitudinal records...")
    updrs_ii_count = 0
    with open(updrs_part_ii_path, mode='r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                patno = int(row['PATNO'])
            except (ValueError, KeyError):
                continue
                
            event_id = row.get('EVENT_ID', '').strip()
            infodt = row.get('INFODT', '').strip()
            
            def get_int(key):
                val = row.get(key, '').strip()
                return int(val) if val.isdigit() else None
                
            cursor.execute('''
                INSERT INTO updrs_part_ii (
                    PATNO, EVENT_ID, INFODT,
                    NP2SPCH, NP2SALV, NP2SWAL, NP2EAT, NP2DRES, NP2HYGN, NP2HWRT,
                    NP2HOBB, NP2TURN, NP2TRMR, NP2RISE, NP2WALK, NP2FREZ, NP2PTOT
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                patno, event_id, infodt,
                get_int('NP2SPCH'), get_int('NP2SALV'), get_int('NP2SWAL'), get_int('NP2EAT'),
                get_int('NP2DRES'), get_int('NP2HYGN'), get_int('NP2HWRT'), get_int('NP2HOBB'),
                get_int('NP2TURN'), get_int('NP2TRMR'), get_int('NP2RISE'), get_int('NP2WALK'),
                get_int('NP2FREZ'), get_int('NP2PTOT')
            ))
            updrs_ii_count += 1

    print(f"Success! Inserted {updrs_ii_count} longitudinal observation records into updrs_part_ii.")

    print("Reading and inserting MDS-UPDRS Part III longitudinal records...")
    updrs_iii_count = 0
    with open(updrs_part_iii_path, mode='r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                patno = int(row['PATNO'])
            except (ValueError, KeyError):
                continue
                
            event_id = row.get('EVENT_ID', '').strip()
            infodt = row.get('INFODT', '').strip()
            
            def get_int(key):
                val = row.get(key, '').strip()
                return int(val) if val.isdigit() else None
                
            cursor.execute('''
                INSERT INTO updrs_part_iii (
                    PATNO, EVENT_ID, INFODT,
                    NP3SPCH, NP3FACXP, NP3RIGN, NP3RIGRU, NP3RIGLU, NP3RIGRL, NP3RIGLL,
                    NP3FTAPR, NP3FTAPL, NP3HMOVR, NP3HMOVL, NP3PRSPR, NP3PRSPL, NP3TTAPR,
                    NP3TTAPL, NP3LGAGR, NP3LGAGL, NP3RISNG, NP3GAIT, NP3FRZGT, NP3PSTBL,
                    NP3POSTR, NP3BRADY, NP3PTRMR, NP3PTRML, NP3KTRMR, NP3KTRML, NP3RTARU,
                    NP3RTALU, NP3RTARL, NP3RTALL, NP3RTALJ, NP3RTCON, NP3TOT
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                patno, event_id, infodt,
                get_int('NP3SPCH'), get_int('NP3FACXP'), get_int('NP3RIGN'), get_int('NP3RIGRU'),
                get_int('NP3RIGLU'), get_int('NP3RIGRL'), get_int('NP3RIGLL'), get_int('NP3FTAPR'),
                get_int('NP3FTAPL'), get_int('NP3HMOVR'), get_int('NP3HMOVL'), get_int('NP3PRSPR'),
                get_int('NP3PRSPL'), get_int('NP3TTAPR'), get_int('NP3TTAPL'), get_int('NP3LGAGR'),
                get_int('NP3LGAGL'), get_int('NP3RISNG'), get_int('NP3GAIT'), get_int('NP3FRZGT'),
                get_int('NP3PSTBL'), get_int('NP3POSTR'), get_int('NP3BRADY'), get_int('NP3PTRMR'),
                get_int('NP3PTRML'), get_int('NP3KTRMR'), get_int('NP3KTRML'), get_int('NP3RTARU'),
                get_int('NP3RTALU'), get_int('NP3RTARL'), get_int('NP3RTALL'), get_int('NP3RTALJ'),
                get_int('NP3RTCON'), get_int('NP3TOT')
            ))
            updrs_iii_count += 1

    print(f"Success! Inserted {updrs_iii_count} longitudinal observation records into updrs_part_iii.")

    print("Reading and inserting MDS-UPDRS Part IV longitudinal records...")
    updrs_iv_count = 0
    with open(updrs_part_iv_path, mode='r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                patno = int(row['PATNO'])
            except (ValueError, KeyError):
                continue
                
            event_id = row.get('EVENT_ID', '').strip()
            infodt = row.get('INFODT', '').strip()
            
            def get_int(key):
                val = row.get(key, '').strip()
                return int(val) if val.isdigit() else None
                
            cursor.execute('''
                INSERT INTO updrs_part_iv (
                    PATNO, EVENT_ID, INFODT,
                    NP4FLCTI, NP4FLCTX, NP4DYSTN, NP4DYSTNDEN, NP4DYSTNNUM, NP4DYSTNPCT, NP4TOT
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                patno, event_id, infodt,
                get_int('NP4FLCTI'), get_int('NP4FLCTX'), get_int('NP4DYSTN'),
                get_int('NP4DYSTNDEN'), get_int('NP4DYSTNNUM'), get_int('NP4DYSTNPCT'),
                get_int('NP4TOT')
            ))
            updrs_iv_count += 1

    print(f"Success! Inserted {updrs_iv_count} longitudinal observation records into updrs_part_iv.")
    
    # Commit changes and close
    conn.commit()
    conn.close()

if __name__ == '__main__':
    create_main_database()
