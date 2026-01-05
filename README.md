# LifeFlow: Your Personal Digital Habits Report

A mini data science project that analyzes daily app usage logs to uncover digital habits, cluster them into diverse "personas" (e.g., Heavy User, Light User, Productive User, Social Butterfly, Show Lover, Media Consumer, Balanced User), and provide actionable insights for better screen time management.

## Key Features
- **Data Loading & Prep**: Loads CSV data, converts dates, extracts day of week.
- **EDA & Patterns**: Calculates total days, average screen time, average usage by day of week, top apps.
- **Persona Detection**: Uses K-Means clustering (with StandardScaler) to group days into personas, labels them based on top apps and usage levels.
- **Visualizations**: Heatmap of average app usage by day of week, line plot of daily screen time trends by persona, pie chart of app distribution (last 7 days), bar chart of total app rankings.
- **Insights Report**: Generates a personalized text report with persona summaries, day-of-week trends, and coaching tips.

## Tech Stack
- Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

## Outputs
- `usage_cluster.png`: Line plot of daily screen time trends by persona (overwrites the initial heatmap).
- `app_usage_pie.png`: Pie chart of app usage distribution for the last 7 days.
- `total_app_usage_bars.png`: Bar chart ranking apps by total minutes used.
- `persona_report.txt`: Personalized report with personas, trends, and coaching advice.

## How to Run
1. Ensure `usage_log.csv` is in the directory.
2. Install dependencies: `pip install pandas numpy matplotlib seaborn scikit-learn`
3. Run: `python profiler.py`
4. View outputs: Images (`.png`) and `persona_report.txt` report.