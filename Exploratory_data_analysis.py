# ==========================================================
# Assignment: Flight Data Analysis with Pandas
# Student Name: ______________________
# Date: ______________________
#
# This script performs data analysis on a flight dataset.
# Each section is clearly commented according to the tasks.
# ==========================================================

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ==========================================================
# STEP 1: Create the dataset (Provided in assignment)
# ==========================================================

# Set random seed for reproducibility
np.random.seed(42)

# Generate dates for 2023
dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')

# Airlines and destinations
airlines = ['SIA', 'Emirates', 'Cathay', 'AirAsia', 'Qatar']
destinations = ['Tokyo', 'London', 'Dubai', 'Bangkok', 'Sydney']

# Generate random data
n_flights = 1000
data = {
    'date': np.random.choice(dates, n_flights),
    'airline': np.random.choice(airlines, n_flights),
    'destination': np.random.choice(destinations, n_flights),
    'departure_delay': np.random.normal(15, 30, n_flights),
    'arrival_delay': np.random.normal(20, 35, n_flights),
    'passengers': np.random.randint(100, 400, n_flights),
    'ticket_price': np.random.uniform(200, 1500, n_flights)
}

# Create DataFrame
flights = pd.DataFrame(data)

# Sort by date
flights = flights.sort_values('date')

print("\n================ FLIGHT DATA CREATED ================\n")

# ==========================================================
# TASK 1: DateTime Analysis
# ==========================================================

print("\n========== TASK 1: DATETIME ANALYSIS ==========\n")

# Convert date column to datetime (if needed)
flights['date'] = pd.to_datetime(flights['date'])

# Create month column
flights['month'] = flights['date'].dt.month

# Average delays by month
monthly_delays = flights.groupby('month')[['departure_delay', 'arrival_delay']].mean()

print("Average Delays by Month")
print(monthly_delays)

# Create a 7-day rolling average of passengers
# First calculate daily passenger totals
daily_passengers = flights.groupby('date')['passengers'].sum()

rolling_avg = daily_passengers.rolling(window=7).mean()

print("\n7-Day Rolling Average of Passenger Numbers")
print(rolling_avg.head(15))

# Find busiest day of week for each airline
flights['day_name'] = flights['date'].dt.day_name()

busiest_day = (
    flights.groupby(['airline', 'day_name'])['passengers']
    .sum()
    .reset_index()
)

busiest_day = busiest_day.loc[
    busiest_day.groupby('airline')['passengers'].idxmax()
]

print("\nBusiest Day of the Week for Each Airline")
print(busiest_day)

# ==========================================================
# TASK 2: Correlation Analysis
# ==========================================================

print("\n========== TASK 2: CORRELATION ANALYSIS ==========\n")

# Correlation between departure and arrival delay
delay_corr = flights['departure_delay'].corr(flights['arrival_delay'])

print("Correlation between Departure and Arrival Delay:")
print(delay_corr)

# Correlation between passengers and ticket prices
passenger_price_corr = flights['passengers'].corr(flights['ticket_price'])

print("\nCorrelation between Passengers and Ticket Prices:")
print(passenger_price_corr)

# Correlation between delays and ticket price by airline
print("\nCorrelation between Departure Delay and Ticket Price by Airline")

airline_corr = flights.groupby('airline').apply(
    lambda x: x['departure_delay'].corr(x['ticket_price'])
)

print(airline_corr)

print("\nAirline with strongest correlation:")
print(airline_corr.abs().idxmax())

# ==========================================================
# TASK 3: Data Reshaping
# ==========================================================

print("\n========== TASK 3: DATA RESHAPING ==========\n")

# Pivot table
pivot_table = flights.pivot_table(
    values='ticket_price',
    index='airline',
    columns='destination',
    aggfunc='mean'
)

print("Average Ticket Price by Airline and Destination")
print(pivot_table)

# Wide format
wide = flights.pivot_table(
    values='passengers',
    index='date',
    columns='airline',
    aggfunc='sum'
)

print("\nWide Format")
print(wide.head())

# Convert back to long format
long = wide.reset_index().melt(
    id_vars='date',
    var_name='airline',
    value_name='passengers'
)

print("\nLong Format")
print(long.head())

# ==========================================================
# TASK 4: Hierarchical Indexing
# ==========================================================

print("\n========== TASK 4: HIERARCHICAL INDEXING ==========\n")

# Create MultiIndex DataFrame
multi = flights.groupby(
    ['airline', 'destination']
).agg({
    'departure_delay': 'mean',
    'arrival_delay': 'mean',
    'ticket_price': 'mean'
})

print(multi)

# First selection method
print("\nData for Emirates")
print(multi.loc['Emirates'])

# Second selection method
print("\nData for Emirates flying to Tokyo")
print(multi.loc[('Emirates', 'Tokyo')])

# ==========================================================
# TASK 5: Data Combination
# ==========================================================

print("\n========== TASK 5: DATA COMBINATION ==========\n")

# Split into first and last 6 months
first_half = flights[flights['date'].dt.month <= 6]
second_half = flights[flights['date'].dt.month > 6]

# Merge using concat
merged_concat = pd.concat([first_half, second_half])

print("Merged using Concatenation")
print(merged_concat.head())

# Merge using outer join
merged_outer = pd.merge(
    first_half,
    second_half,
    how='outer'
)

print("\nOuter Merge Shape:")
print(merged_outer.shape)

# Monthly summary
monthly_summary = flights.groupby('month').agg({
    'passengers': 'sum',
    'ticket_price': 'mean'
}).reset_index()

print("\nMonthly Summary")
print(monthly_summary)

# Merge monthly summary with original data
merged_month = flights.merge(
    monthly_summary,
    on='month',
    suffixes=('', '_monthly')
)

print("\nMerged Original Data with Monthly Summary")
print(merged_month.head())

# ==========================================================
# TASK 6: Advanced Aggregation
# ==========================================================

print("\n========== TASK 6: ADVANCED AGGREGATION ==========\n")

# Cross-tabulation
cross_tab = pd.crosstab(
    flights['airline'],
    flights['destination']
)

print("Cross-tabulation")
print(cross_tab)

# Percentage of delayed flights
flights['delayed'] = flights['departure_delay'] > 15

delay_percentage = (
    flights.groupby('airline')['delayed']
    .mean() * 100
)

print("\nPercentage of Delayed Flights (>15 minutes)")
print(delay_percentage)

# Multiple aggregation
stats = flights.groupby('airline').agg({
    'departure_delay': ['min', 'max', 'mean', 'count'],
    'arrival_delay': ['min', 'max', 'mean', 'count'],
    'passengers': ['min', 'max', 'mean', 'count'],
    'ticket_price': ['min', 'max', 'mean', 'count']
})

print("\nMultiple Statistics")
print(stats)

print("\n================ END OF ASSIGNMENT ================\n")