# crime_map.py
import pandas as pd
import folium
from folium.plugins import HeatMap

DATA_PATH = "data/crime_dataset.csv"

def generate_crime_map():
    df = pd.read_csv(DATA_PATH)

    if not {'Latitude', 'Longitude'}.issubset(df.columns):
        raise ValueError("Dataset must contain 'Latitude' and 'Longitude' columns for mapping.")

    m = folium.Map(
        location=[df['Latitude'].mean(), df['Longitude'].mean()],
        zoom_start=11,
        tiles="CartoDB positron"
    )

    for _, row in df.iterrows():
        folium.CircleMarker(
            location=[row['Latitude'], row['Longitude']],
            radius=4,
            color='red',
            fill=True,
            fill_color='red',
            fill_opacity=0.6,
            popup=f"Crime: {row.get('Crime_Type', 'Unknown')}<br>Location: {row.get('Location', 'N/A')}"
        ).add_to(m)

    heat_data = df[['Latitude', 'Longitude']].values.tolist()
    HeatMap(heat_data, radius=12, blur=15, max_zoom=1).add_to(m)

    m.save("crime_map.html")
    print("Crime map saved as crime_map.html")

if __name__ == "__main__":
    generate_crime_map()
