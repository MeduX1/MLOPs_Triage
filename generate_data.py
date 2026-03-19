import math
import random
import numpy as np 
import pandas as pd 

print("[DATA-LOG] Generating Data for Clinical Use")
np.random.seed()

data = {
    "pain_level": np.random.randint(1,11,3000),
    "heart_rate": np.random.randint(50,150,3000),
    "age": np.random.randint(18, 90, 3000),
    "temperature": np.round(np.random.uniform(36.0, 40.5, 3000), 1)
}

df = pd.DataFrame(data)

def assign_priority(row):
    risk = (row['pain_level'] * 1.5) + (row['heart_rate'] * 0.2) + (row['temperature'] - 37) * 5
    
    # Add random statistical noise (Simulating human doctor subjectivity)
    noise = np.random.normal(0, 5) 
    final_score = risk + noise

    if final_score > 55:
        return 2  # Critical
    elif final_score > 40:
        return 1  # Urgent
    else:
        return 0

df['Priority'] = df.apply(assign_priority, axis = 1)

df.to_csv('historical_triage_data.csv', index = False)
print("[DATA-LOG] Successfully saved 'historical_triage_data.csv' to disk.")

