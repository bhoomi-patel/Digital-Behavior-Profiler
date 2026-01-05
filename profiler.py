import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans # For persona detection
from sklearn.preprocessing import StandardScaler # For scaling data before clustering
from datetime import datetime

# --- Configuration ---
DATA_FILE = "usage_log.csv"
PERSONA_REPORT_PATH = "persona_report.txt"
CLUSTER_PLOT_PATH = "usage_cluster.png"
N_CLUSTERS = 5

# --- 1. Data Loading and Initial Preparation ---
df = pd.read_csv(DATA_FILE)
print("Step 1: Data Loaded and Initial Prep ")
print("Raw Data Head:","\n", df.head())
print(df.info())
# Convert 'date' column to datetime objects
df['date'] = pd.to_datetime(df['date'])
# Extract day of week name (e.g., 'Monday') and number (0=Monday, 6=Sunday)
df['day_name'] = df['date'].dt.day_name()
df['day_of_week_num'] = df['date'].dt.dayofweek # 0=Monday, 6=Sunday
print("\nData after date conversion and day of week extraction:")
print(df.head())

# -----2. Core EDA & Pattern Identification
print("\n Step 2: Core EDA & Pattern Identification ")
total_days = len(df)
overall_avg_daily_screentime = df['total_minutes'].mean()
print(f"\nTotal days logged: {total_days}")
print(f"Overall average daily screen time: {overall_avg_daily_screentime:.2f} minutes.")
app_cols = df.columns.drop(['date','total_minutes','day_name','day_of_week_num'])
avg_usage_by_dow = df.groupby('day_name')[app_cols].mean()
# Reorder days of the week for plotting
ordered_days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
avg_usage_by_dow = avg_usage_by_dow.reindex(ordered_days)
print("\nAverage App Usage (Minutes) by Day of Week:")
print(avg_usage_by_dow)
# Visualize Average App Usage by Day of Week (Heatmap)
plt.figure(figsize=(10,6))
sns.heatmap(avg_usage_by_dow,cmap='viridis',annot=True,fmt=".1f",linewidths=.5,cbar_kws={'label':'Avg Minutes'})
plt.title('Average App Usage by Day of Week (Minutes)')
plt.xlabel('App')
plt.ylabel('Day of Week')
plt.tight_layout()
plt.savefig(CLUSTER_PLOT_PATH)
plt.close()
print(f"saved average app usage heatmap as : {CLUSTER_PLOT_PATH}")
print("\n---Top 3 Apps by Overall Usage ---")
total_app_usage = df[app_cols].sum().sort_values(ascending=False)
print("Top 3 Apps by Overall Usage (Minutes):\n",total_app_usage.head(3))

# ----- 3.Persona Detection (Unsupervised ML - K-Means Clustering)
print("\nStep 3: Persona Detection (K-Means Clustering)")
# Prepare data for clustering
features_for_clustering = df[app_cols].copy()
features_for_clustering['total_minutes'] = df['total_minutes']
# StandardScaler makes sure all features (apps) contribute equally regardless of their raw minute counts.
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features_for_clustering)
print(f"\nFeatures for clustering (scaled, first 5 rows):\n{scaled_features[:5]}")
# N_CLUSTERS (e.g., 3) determines how many distinct personas/patterns we're looking for.
kmeans = KMeans(n_clusters=N_CLUSTERS,random_state=42,n_init=10)
df['persona_cluster'] = kmeans.fit_predict(scaled_features)
print(f"\nAssigned {N_CLUSTERS} personas to each day.")
print(df[['date','day_name','persona_cluster','total_minutes']].head())
# Analyze Cluster Centroids to understand personas
# Inverse transform the centroids to get them back into original minute scales
# This helps in interpreting what each cluster (persona) represents.
cluster_centroids_scaled = kmeans.cluster_centers_
cluster_centroids_original = scaler.inverse_transform(cluster_centroids_scaled)
df_centroids = pd.DataFrame(cluster_centroids_original,columns = features_for_clustering.columns)
df_centroids.index.name = 'persona_cluster'
print("\nPersona Profiles (Cluster Centroids - Avg Minutes Spent for each App/Total):")
print(df_centroids)
#  Labeling Personas based on centroids
persona_labels={}
for i,row in df_centroids.iterrows():
    top_apps = row[app_cols].nlargest(2).index.tolist()
    total_min = row['total_minutes']
    if total_min > overall_avg_daily_screentime * 1.2:
        persona_labels[i] = "High User"
    elif total_min > overall_avg_daily_screentime * 1.1:
        persona_labels[i] = "Heavy User"
    elif total_min < overall_avg_daily_screentime * 0.8:
        persona_labels[i] = "Low User"
    elif total_min < overall_avg_daily_screentime * 0.9:
        persona_labels[i] = "Light User"
    elif 'youtube' in top_apps and 'netflix' in top_apps:
        persona_labels[i] = "Show Lover"
    elif any(app in top_apps for app in ['whatsapp', 'snapchat', 'instagram', 'facebook']):
        persona_labels[i] = "Social Butterfly"
    elif any(app in top_apps for app in ['linkedin', 'gmail', 'google', 'news']):
        persona_labels[i] = "Productive User"
    elif any(app in top_apps for app in ['gallery', 'phone']):
        persona_labels[i] = "Media Consumer"
    elif abs(total_min - overall_avg_daily_screentime) < 20:
        persona_labels[i] = "Balanced User"
    else:
        persona_labels[i] = "Mixed/Standard Day"
df['persona_label'] = df['persona_cluster'].map(persona_labels)
print("\nDays with assigned Persona Labels:")
print(df[['date', 'day_name', 'persona_cluster', 'persona_label']].head())
# Visualize Cluster as Line Plot over Time
plt.figure(figsize=(12,6))
sns.lineplot(x='date', y='total_minutes', hue='persona_label', data=df, marker='o', palette='tab10')
plt.title('Daily Screen Time Trends by Persona')
plt.xlabel('Date')
plt.ylabel('Total Screen Time (Minutes)')
plt.legend(title='Persona')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(CLUSTER_PLOT_PATH)
plt.close()
print(f"Saved cluster visualization to '{CLUSTER_PLOT_PATH}'")
#  Visualize app usage using pie chart
last7 = df.tail(7)
plt.figure(figsize=(8,8))
slices = last7[app_cols].sum()
plt.pie(slices,labels=slices.index,autopct='%.1f%%')
plt.title('App Usage Distribution (last 7 days)')
plt.savefig('app_usage_pie.png'); plt.close()
print("Saved pie chart as app_usage_pie.png")
# Quick Bar Chart: Total App Rankings
plt.figure(figsize=(8,5))
sns.barplot(x=total_app_usage.values, y=total_app_usage.index, palette='viridis')
plt.title('Total Minutes by App (All Days)')
plt.xlabel('Total Minutes Used')
plt.ylabel('App')
plt.tight_layout()
plt.savefig('total_app_usage_bars.png')
plt.close()
print("Saved bar chart as total_app_usage_bars.png")

# ---- 4.narrative summary
persona_summary = df.groupby('persona_label')[app_cols].mean()
persona_summary['avg_total_minutes'] = df.groupby('persona_label')['total_minutes'].mean()
print("\nPersona Summary (Average App Usage & Total Minutes):")
print(persona_summary)

with open (PERSONA_REPORT_PATH,'w', encoding='utf-8') as report_file:
    report_file.write(f"--- LifeFlow: Your Personal Digital Habits Report ({datetime.now().strftime('%Y-%m-%d')}) ---\n")
    report_file.write(f"Total days analyzed: {total_days}\n")
    report_file.write(f"Overall average daily screen time: {overall_avg_daily_screentime:.2f} minutes.\n\n")
    report_file.write("--- Your Digital Personas Detected ---\n")
    for persona, row in persona_summary.iterrows():
        report_file.write(f"\nPersona: '{persona}'\n")
        report_file.write(f"  - Average total screen time: {row['avg_total_minutes']:.2f} minutes.\n")
        top_apps_in_persona = row[app_cols].nlargest(3)
        report_file.write(f"  - Top Apps for this Persona: {', '.join([f'{app} ({val:.0f}min)' for app, val in top_apps_in_persona.items()])}\n")
        if "High User" in persona:
            report_file.write(" Balance Tip: Extremely high screen time! Consider setting strict app limits and incorporating more offline activities to prevent burnout.\n")
        elif "Heavy User" in persona:
            report_file.write(" Balance Tip: High screen time detected. Try the 20-20-20 rule: every 20 minutes, look at something 20 feet away for 20 seconds to reduce eye strain and promote balance.\n")
        elif "Low User" in persona:
            report_file.write(" Balance Tip: Minimal screen time is excellent! Keep up the great work and explore new hobbies to enrich your life.\n")
        elif "Light User" in persona:
            report_file.write(" Balance Tip: Great job keeping screen time low! Use this as a foundation to explore offline hobbies and maintain your healthy digital habits.\n")
        elif "Show Lover" in persona:
            report_file.write(" Balance Tip: Show-loving days are fun, but balance them with 'no-screen' activities like reading or walking to recharge your mind.\n")
        elif "Social Butterfly" in persona:
            report_file.write(" Balance Tip: Social media connects us, but real connections matter more. Schedule 'digital detox' hours for face-to-face interactions.\n")
        elif "Productive User" in persona:
            report_file.write(" Balance Tip: Your productive focus is inspiring! Remember to take short breaks to stretch and hydrate, keeping productivity sustainable.\n")
        elif "Media Consumer" in persona:
            report_file.write(" Balance Tip: Enjoying media is great, but diversify your activities with creative pursuits or outdoor time for a well-rounded lifestyle.\n")
        elif "Balanced User" in persona:
            report_file.write(" Balance Tip: Your screen time is well-balanced! Continue this mindful approach and adjust as needed for optimal well-being.\n")
        else:
            report_file.write(" Balance Tip: Mixed usage is normal, but aim for balance by setting app limits and prioritizing meaningful screen time over mindless scrolling.\n")

    report_file.write("\n--- Day of Week Trends ---\n")
    for day, row in avg_usage_by_dow.iterrows():
            report_file.write(f"\nDay: {day}\n")
            top_apps_day = row.nlargest(2)
            report_file.write(f"  - Avg Total App Usage: {row.sum():.2f} minutes. Top Apps: {', '.join([f'{app} ({val:.0f}min)' for app, val in top_apps_day.items()])}\n")

        # Advanced insight: Check for significant changes from overall average
    if overall_avg_daily_screentime > 350: # Example threshold (5.8 hours)
            report_file.write("\nAlert: Your overall average screen time is quite high. Consider reviewing your digital habits.\n")

    report_file.write(f"\n--- Analysis Complete ---\n")

print(f"\nReport generated and saved to '{PERSONA_REPORT_PATH}'.")