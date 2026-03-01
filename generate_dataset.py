"""
Generate a large synthetic click fraud dataset for training.
Creates realistic patterns including normal clicks and various fraud patterns.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Configuration - LARGE DATASET
NUM_NORMAL_USERS = 5000
NUM_FRAUD_USERS = 1000
NUM_LEGITIMATE_ADS = 200
NUM_TOTAL_CLICKS = 100000
START_DATE = datetime(2025, 1, 1, 0, 0, 0)
END_DATE = datetime(2025, 3, 31, 23, 59, 59)  # 3 months of data

# Generate entities
normal_users = [f"user_{i}" for i in range(1, NUM_NORMAL_USERS + 1)]
fraud_users = [f"fraud_{i}" for i in range(1, NUM_FRAUD_USERS + 1)]
all_users = normal_users + fraud_users

ip_addresses = [f"192.168.{i}.{j}" for i in range(1, 100) for j in range(1, 50)]
devices = [f"device_{i}" for i in range(1, 1000)]
ads = [f"ad_{i}" for i in range(1, NUM_LEGITIMATE_ADS + 1)]

clicks = []

def random_timestamp():
    """Generate random timestamp between start and end date."""
    time_between = END_DATE - START_DATE
    random_seconds = random.randint(0, int(time_between.total_seconds()))
    return START_DATE + timedelta(seconds=random_seconds)

print("Generating normal user clicks...")
# Normal user behavior: diverse, not too frequent
for _ in range(int(NUM_TOTAL_CLICKS * 0.6)):  # 60% normal traffic
    user = random.choice(normal_users)
    ip = random.choice(ip_addresses)
    device = random.choice(devices)
    ad = random.choice(ads)
    timestamp = random_timestamp()
    clicks.append({
        'user_id': user,
        'ip_address': ip,
        'device_id': device,
        'ad_id': ad,
        'timestamp': timestamp
    })

print("Generating click fraud patterns...")

# Pattern 1: Click farms (same IP, many users/devices, same ads)
for _ in range(int(NUM_TOTAL_CLICKS * 0.1)):  # 10% click farm
    farm_ip = random.choice(ip_addresses[:20])  # Concentrated IPs
    user = random.choice(fraud_users)
    device = f"farm_device_{random.randint(1, 50)}"
    ad = random.choice(ads[:10])  # Target specific ads
    timestamp = random_timestamp()
    clicks.append({
        'user_id': user,
        'ip_address': farm_ip,
        'device_id': device,
        'ad_id': ad,
        'timestamp': timestamp
    })

# Pattern 2: Repeated clicks (same user, device, IP clicking same ad multiple times)
for _ in range(int(NUM_TOTAL_CLICKS * 0.1)):  # 10% repeated clicks
    user = random.choice(fraud_users)
    ip = random.choice(ip_addresses)
    device = random.choice(devices)
    ad = random.choice(ads)
    base_time = random_timestamp()
    # Generate burst of clicks within short time
    for offset in range(random.randint(3, 10)):
        timestamp = base_time + timedelta(seconds=offset * random.randint(1, 30))
        clicks.append({
            'user_id': user,
            'ip_address': ip,
            'device_id': device,
            'ad_id': ad,
            'timestamp': timestamp
        })

# Pattern 3: Bot behavior (high frequency from single device)
for _ in range(int(NUM_TOTAL_CLICKS * 0.1)):  # 10% bot traffic
    bot_device = f"bot_device_{random.randint(1, 20)}"
    user = random.choice(fraud_users + normal_users)
    ip = random.choice(ip_addresses)
    ad = random.choice(ads)
    timestamp = random_timestamp()
    clicks.append({
        'user_id': user,
        'ip_address': ip,
        'device_id': bot_device,
        'ad_id': ad,
        'timestamp': timestamp
    })

# Pattern 4: IP spoofing (one user, many IPs, same device)
for _ in range(int(NUM_TOTAL_CLICKS * 0.05)):  # 5% IP spoofing
    user = random.choice(fraud_users)
    ip = f"10.{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}"
    device = f"spoof_device_{random.randint(1, 10)}"
    ad = random.choice(ads)
    timestamp = random_timestamp()
    clicks.append({
        'user_id': user,
        'ip_address': ip,
        'device_id': device,
        'ad_id': ad,
        'timestamp': timestamp
    })

# Pattern 5: Missing data (suspicious incomplete records)
for _ in range(int(NUM_TOTAL_CLICKS * 0.05)):  # 5% missing data
    user = '' if random.random() < 0.5 else random.choice(all_users)
    ip = '' if random.random() < 0.3 else random.choice(ip_addresses)
    device = '' if random.random() < 0.3 else random.choice(devices)
    ad = random.choice(ads)
    timestamp = random_timestamp()
    clicks.append({
        'user_id': user,
        'ip_address': ip,
        'device_id': device,
        'ad_id': ad,
        'timestamp': timestamp
    })

print(f"Generated {len(clicks)} total clicks")

# Create DataFrame
df = pd.DataFrame(clicks)

# Sort by timestamp
df = df.sort_values('timestamp').reset_index(drop=True)

# Format timestamp
df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')

# Save to CSV
output_path = 'data/clicks_dataset.csv'
df.to_csv(output_path, index=False)

print(f"\n✓ Dataset saved to {output_path}")
print(f"Total records: {len(df)}")
print(f"\nDataset statistics:")
print(f"  Unique users: {df['user_id'].nunique()}")
print(f"  Unique IPs: {df['ip_address'].nunique()}")
print(f"  Unique devices: {df['device_id'].nunique()}")
print(f"  Unique ads: {df['ad_id'].nunique()}")
print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"\nMissing values:")
print(df.isin(['']).sum())
print("\nFirst few rows:")
print(df.head(10))
print("\nFraud patterns included:")
print("  - Normal user clicks (60%)")
print("  - Click farms (10%)")
print("  - Repeated clicks (10%)")
print("  - Bot behavior (10%)")
print("  - IP spoofing (5%)")
print("  - Missing data (5%)")
