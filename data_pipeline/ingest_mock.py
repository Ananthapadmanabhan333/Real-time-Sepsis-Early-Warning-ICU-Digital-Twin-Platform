import pandas as pd
import numpy as np
import datetime
import os

def generate_mock_icu_data(num_patients=100, hours_per_patient=48):
    """
    Generates mock ICU data for development and testing.
    Includes vital signs, labs, and a mock sepsis outcome.
    """
    records = []
    
    for patient_id in range(1, num_patients + 1):
        # Base vitals
        hr_base = np.random.normal(80, 10)
        rr_base = np.random.normal(16, 2)
        map_base = np.random.normal(85, 5)
        temp_base = np.random.normal(37.0, 0.5)
        
        # Sepsis scenario (30% chance)
        is_sepsis = np.random.rand() < 0.3
        sepsis_onset_hour = np.random.randint(12, hours_per_patient) if is_sepsis else hours_per_patient + 100
        
        start_time = datetime.datetime.now() - datetime.timedelta(hours=hours_per_patient)
        
        for hour in range(hours_per_patient):
            current_time = start_time + datetime.timedelta(hours=hour)
            
            # Add noise and trends
            hr = hr_base + np.random.normal(0, 5)
            rr = rr_base + np.random.normal(0, 1)
            mean_ap = map_base + np.random.normal(0, 3)
            temp = temp_base + np.random.normal(0, 0.2)
            wbc = np.random.normal(7.0, 1.5)
            lactate = np.random.normal(1.2, 0.4)
            
            # If approaching sepsis, vitals worsen
            if is_sepsis and hour >= (sepsis_onset_hour - 12):
                hr += (hour - (sepsis_onset_hour - 12)) * 1.5
                rr += (hour - (sepsis_onset_hour - 12)) * 0.5
                mean_ap -= (hour - (sepsis_onset_hour - 12)) * 1.0
                temp += 0.1
                wbc += 0.5
                lactate += 0.2
            
            records.append({
                "patient_id": patient_id,
                "timestamp": current_time,
                "heart_rate": hr,
                "respiratory_rate": rr,
                "mean_arterial_pressure": mean_ap,
                "temperature": temp,
                "wbc": wbc,
                "lactate": lactate,
                "sepsis_label": 1 if is_sepsis and hour >= sepsis_onset_hour else 0
            })
            
    df = pd.DataFrame(records)
    
    # Save to data_pipeline folder
    output_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(output_dir, "mock_icu_data.csv")
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} rows of mock data at {output_path}")

if __name__ == "__main__":
    generate_mock_icu_data()
