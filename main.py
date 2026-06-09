import pandas as pd
from prophet import Prophet

# Load data
df = pd.read_csv("hospital_data.csv")
df['date'] = pd.to_datetime(df['date'])

results = []

# Loop each hospital
for hospital in df['hospital'].unique():
    temp = df[df['hospital'] == hospital][['date','patients']]
    temp.columns = ['ds','y']

    model = Prophet()
    model.fit(temp)

    future = model.make_future_dataframe(periods=7)
    forecast = model.predict(future)

    forecast['hospital'] = hospital
    results.append(forecast[['ds','yhat','hospital']])

# Combine all
final_df = pd.concat(results)

# 🚨 Add status
final_df['Status'] = final_df['yhat'].apply(lambda x: "Overload" if x > 250 else "Normal")

# 💡 Add suggestion
def suggest(x):
    if x > 300:
        return "Increase beds + staff"
    elif x > 250:
        return "Prepare extra resources"
    else:
        return "Normal operation"

final_df['Suggestion'] = final_df['yhat'].apply(suggest)

# Save output
final_df.to_csv("forecast_output.csv", index=False)

print("✅ Final system ready with multi-hospital + AI + recommendations")