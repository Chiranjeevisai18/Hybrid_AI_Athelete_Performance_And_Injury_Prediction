"""
Synthetic Athlete Performance Dataset Generator
Generates realistic training and testing datasets for the Athlete Monitoring App
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

def generate_athlete_data(num_days=180, athlete_profile='balanced'):
    """
    Generate synthetic athlete data with realistic patterns
    
    Parameters:
    - num_days: Number of training days to generate
    - athlete_profile: 'balanced', 'overtrained', 'undertrained', 'elite'
    """
    
    # Base parameters based on athlete profile
    profiles = {
        'balanced': {
            'base_hr': 65, 'hr_std': 8,
            'base_workload': 450, 'workload_std': 100,
            'base_fatigue': 5, 'fatigue_std': 2,
            'base_steps': 10000, 'steps_std': 2500,
            'injury_risk': 0.15
        },
        'overtrained': {
            'base_hr': 75, 'hr_std': 12,
            'base_workload': 600, 'workload_std': 120,
            'base_fatigue': 7, 'fatigue_std': 2.5,
            'base_steps': 14000, 'steps_std': 3000,
            'injury_risk': 0.35
        },
        'undertrained': {
            'base_hr': 70, 'hr_std': 6,
            'base_workload': 300, 'workload_std': 80,
            'base_fatigue': 3, 'fatigue_std': 1.5,
            'base_steps': 7000, 'steps_std': 2000,
            'injury_risk': 0.08
        },
        'elite': {
            'base_hr': 55, 'hr_std': 5,
            'base_workload': 550, 'workload_std': 90,
            'base_fatigue': 4, 'fatigue_std': 1.8,
            'base_steps': 12000, 'steps_std': 2200,
            'injury_risk': 0.12
        }
    }
    
    profile = profiles[athlete_profile]
    
    data = []
    
    # Generate weekly training cycles
    for day in range(1, num_days + 1):
        # Weekly periodization (harder training mid-week, recovery on weekends)
        day_of_week = day % 7
        
        if day_of_week in [0, 6]:  # Weekend - recovery
            workload_multiplier = 0.6
            fatigue_multiplier = 0.7
        elif day_of_week in [2, 3, 4]:  # Mid-week - intense training
            workload_multiplier = 1.3
            fatigue_multiplier = 1.2
        else:  # Normal training
            workload_multiplier = 1.0
            fatigue_multiplier = 1.0
        
        # Monthly periodization (build-up phase)
        week_number = day // 7
        if week_number % 4 == 3:  # Every 4th week is recovery
            workload_multiplier *= 0.7
            fatigue_multiplier *= 0.8
        
        # Generate correlated metrics
        workload = max(0, np.random.normal(
            profile['base_workload'] * workload_multiplier, 
            profile['workload_std']
        ))
        
        # Fatigue increases with workload
        fatigue_base = profile['base_fatigue'] * fatigue_multiplier
        fatigue_from_workload = (workload - profile['base_workload']) / 100
        fatigue = np.clip(
            np.random.normal(fatigue_base + fatigue_from_workload, profile['fatigue_std']),
            1, 10
        )
        
        # Heart rate increases with fatigue and workload
        hr_adjustment = (fatigue - 5) * 2 + (workload - profile['base_workload']) / 50
        heart_rate = max(45, np.random.normal(
            profile['base_hr'] + hr_adjustment,
            profile['hr_std']
        ))
        
        # Steps correlate with workload
        steps = max(0, np.random.normal(
            profile['base_steps'] * (workload / profile['base_workload']),
            profile['steps_std']
        ))
        
        # Sleep quality decreases with high fatigue
        sleep_hours = np.clip(
            np.random.normal(8 - (fatigue - 5) * 0.3, 1),
            4, 10
        )
        
        # Sleep quality score (1-10)
        sleep_quality = np.clip(
            10 - (fatigue - 5) * 0.8 + np.random.normal(0, 1),
            1, 10
        )
        
        # Muscle soreness correlates with workload and fatigue
        muscle_soreness = np.clip(
            np.random.normal((workload / 100) + (fatigue / 2), 1.5),
            1, 10
        )
        
        # Training intensity (1-10)
        training_intensity = np.clip(
            workload / 100 + np.random.normal(0, 1),
            1, 10
        )
        
        # Recovery score (inverse of fatigue)
        recovery_score = np.clip(
            10 - fatigue + np.random.normal(0, 1),
            1, 10
        )
        
        # Calculate injury risk based on multiple factors
        injury_risk_score = (
            (fatigue > 7) * 0.3 +
            (workload > profile['base_workload'] * 1.5) * 0.25 +
            (muscle_soreness > 7) * 0.2 +
            (sleep_quality < 5) * 0.15 +
            (recovery_score < 4) * 0.1
        )
        
        # Add some randomness and cumulative fatigue effect
        cumulative_fatigue = sum([d['Fatigue'] for d in data[-7:]]) / 7 if len(data) >= 7 else fatigue
        injury_risk_score += (cumulative_fatigue - 5) * 0.05
        
        # Determine injury (binary)
        injury_probability = profile['injury_risk'] + injury_risk_score
        injury = 1 if np.random.random() < injury_probability else 0
        
        # If injured, adjust metrics for recovery period
        if injury == 1 and len(data) > 0:
            # Mark next 3-7 days as recovery/injury period
            recovery_days = np.random.randint(3, 8)
        
        data.append({
            'Day': day,
            'HeartRate': round(heart_rate, 1),
            'Steps': int(steps),
            'Workload': round(workload, 1),
            'Fatigue': round(fatigue, 1),
            'SleepHours': round(sleep_hours, 1),
            'SleepQuality': round(sleep_quality, 1),
            'MuscleSoreness': round(muscle_soreness, 1),
            'TrainingIntensity': round(training_intensity, 1),
            'RecoveryScore': round(recovery_score, 1),
            'Injury': injury
        })
    
    return pd.DataFrame(data)


def generate_multiple_athletes(num_athletes=5, days_per_athlete=180):
    """Generate data for multiple athletes with different profiles"""
    profiles = ['balanced', 'overtrained', 'undertrained', 'elite', 'balanced']
    
    all_data = []
    for i in range(num_athletes):
        profile = profiles[i % len(profiles)]
        df = generate_athlete_data(days_per_athlete, profile)
        df['AthleteID'] = f'Athlete_{i+1}'
        df['Profile'] = profile
        all_data.append(df)
    
    return pd.concat(all_data, ignore_index=True)


# Generate datasets
print("Generating synthetic athlete datasets...\n")

# 1. Training Dataset (180 days, balanced athlete)
print("📊 Generating Training Dataset (180 days)...")
training_data = generate_athlete_data(num_days=180, athlete_profile='balanced')
training_data.to_csv('athlete_training_data.csv', index=False)
print(f"✅ Training data saved: {len(training_data)} records")
print(f"   - Injury cases: {training_data['Injury'].sum()} ({training_data['Injury'].mean()*100:.1f}%)")
print(f"   - Features: {list(training_data.columns)}\n")

# 2. Testing Dataset (60 days, balanced athlete)
print("📊 Generating Testing Dataset (60 days)...")
testing_data = generate_athlete_data(num_days=60, athlete_profile='balanced')
testing_data.to_csv('athlete_testing_data.csv', index=False)
print(f"✅ Testing data saved: {len(testing_data)} records")
print(f"   - Injury cases: {testing_data['Injury'].sum()} ({testing_data['Injury'].mean()*100:.1f}%)\n")

# 3. Unlabeled Prediction Dataset (30 days, no injury column)
print("📊 Generating Unlabeled Dataset for Predictions (30 days)...")
unlabeled_data = generate_athlete_data(num_days=30, athlete_profile='balanced')
unlabeled_data_no_label = unlabeled_data.drop(columns=['Injury'])
unlabeled_data_no_label.to_csv('athlete_unlabeled_data.csv', index=False)
print(f"✅ Unlabeled data saved: {len(unlabeled_data_no_label)} records")
print(f"   - Features: {list(unlabeled_data_no_label.columns)}\n")

# 4. Multi-athlete Dataset (5 athletes, 180 days each)
print("📊 Generating Multi-Athlete Dataset (5 athletes × 180 days)...")
multi_athlete_data = generate_multiple_athletes(num_athletes=5, days_per_athlete=180)
multi_athlete_data.to_csv('multi_athlete_data.csv', index=False)
print(f"✅ Multi-athlete data saved: {len(multi_athlete_data)} records")
print(f"   - Athletes: {multi_athlete_data['AthleteID'].nunique()}")
print(f"   - Profiles: {multi_athlete_data['Profile'].unique()}")
print(f"   - Total injury cases: {multi_athlete_data['Injury'].sum()}\n")

# 5. Analytics Dataset (90 days with trends)
print("📊 Generating Analytics Dataset (90 days)...")
analytics_data = generate_athlete_data(num_days=90, athlete_profile='overtrained')
analytics_data.to_csv('athlete_analytics_data.csv', index=False)
print(f"✅ Analytics data saved: {len(analytics_data)} records")
print(f"   - Profile: Overtrained (high injury risk)")
print(f"   - Injury cases: {analytics_data['Injury'].sum()} ({analytics_data['Injury'].mean()*100:.1f}%)\n")

# Display summary statistics
print("\n" + "="*60)
print("DATASET SUMMARY")
print("="*60)
print("\nTraining Data Sample:")
print(training_data.head(10))
print("\nTraining Data Statistics:")
print(training_data.describe())

print("\n" + "="*60)
print("FILES GENERATED:")
print("="*60)
print("1. athlete_training_data.csv      - Train your model (180 days)")
print("2. athlete_testing_data.csv       - Evaluate model accuracy (60 days)")
print("3. athlete_unlabeled_data.csv     - Make predictions (30 days)")
print("4. multi_athlete_data.csv         - Multi-athlete analysis (900 records)")
print("5. athlete_analytics_data.csv     - Trend analysis (90 days)")
print("\n✅ All datasets generated successfully!")