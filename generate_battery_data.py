# generate_battery_data.py

import pandas as pd
import numpy as np
import os

def generate_battery_dataset():
    """
    Generate realistic battery cycling dataset for testing the predictor
    """
    print("Generating battery dataset...")
    
    # Create dataset directory if it doesn't exist
    os.makedirs("battery_dataset", exist_ok=True)
    
    # Generate multiple batteries
    for batt_num in range(1, 4):
        filename = f"battery_dataset/Battery_{batt_num}.csv"
        df = generate_single_battery_data(100, batt_num)
        df.to_csv(filename, index=False)
        print(f"Created {filename} with {len(df)} records")
    
    print("\nGenerated 3 battery dataset files in 'battery_dataset' folder")

def generate_single_battery_data(total_cycles, battery_id):
    """
    Generate realistic cycling data for a single battery
    """
    all_data = []
    initial_capacity = 2.0  # Ah
    
    for cycle in range(1, total_cycles + 1):
        # Simulate capacity fade
        capacity_fade = 0.002 * cycle  # 0.2% degradation per cycle
        current_capacity = initial_capacity * (1 - capacity_fade/100)
        
        # Add some random variation
        current_capacity += np.random.normal(0, 0.01)
        
        # Generate multiple measurements per cycle
        for measurement in range(10):
            time_in_cycle = measurement / 10.0
            
            # Simulate charge/discharge patterns
            if measurement < 5:  # Charge phase
                current = 1.5  # A
                voltage = 3.7 + time_in_cycle * 0.5 + np.random.normal(0, 0.02)
                capacity = current_capacity * time_in_cycle * 0.9
            else:  # Discharge phase
                current = -1.5  # A
                voltage = 4.2 - (time_in_cycle - 0.5) * 0.6 + np.random.normal(0, 0.02)
                capacity = current_capacity * (1 - (time_in_cycle - 0.5)) * 0.95
            
            temperature = 25 + abs(current) * 1.5 + np.random.normal(0, 0.5)
            
            all_data.append({
                'Cycle_Index': cycle,
                'Current_A': current,
                'Voltage_V': voltage,
                'Capacity_Ah': capacity,
                'Temperature_C': temperature,
                'Battery_ID': f'Battery_{battery_id}'
            })
    
    return pd.DataFrame(all_data)

if __name__ == "__main__":
    generate_battery_dataset()