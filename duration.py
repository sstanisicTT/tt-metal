import csv

csv_path = "/localdev/sstanisic/tt-metal/generated/profiler/.logs/profile_log_device.csv"

durations = []
with open(csv_path, newline='') as csvfile:
    reader = csv.reader(csvfile)
    start_time = None
    for row in reader:
        timestamp = int(row[5])
        if start_time is None:
            start_time = timestamp
        else:
            durations.append(timestamp - start_time)
            start_time = None

for i, d in enumerate(durations, 8):
    print(f"{d - i*10}")