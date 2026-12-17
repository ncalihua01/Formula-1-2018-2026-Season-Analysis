# -*- coding: utf-8 -*-
"""F1 2018-2026 Season Analysis
By Noemi Calihua
CPSC 507
"""
# upload these: results, sprint_results, races, drivers, constructors, circuits, and status (seven in total).

import pandas as pd

def load(name):
    return pd.read_csv(name + ".csv", na_values="\\N")   # \N means "missing"

results, sprints, races = load("results"), load("sprint_results"), load("races")
drivers, teams = load("drivers"), load("constructors")
circuits, status = load("circuits"), load("status")

# give columns clear names
drivers["driver"] = drivers["forename"] + " " + drivers["surname"]
races = races[["raceId", "year", "round", "name", "date", "circuitId"]].rename(
    columns={"year": "season", "name": "race"})
teams = teams[["constructorId", "name"]].rename(columns={"name": "team"})
circuits = circuits[["circuitId", "name", "location", "country", "lat", "lng"]].rename(
    columns={"name": "circuit", "lng": "lon"})

# look up each ID
data = (results
        .merge(races, on="raceId")
        .merge(drivers[["driverId", "driver"]], on="driverId")
        .merge(teams, on="constructorId")
        .merge(circuits, on="circuitId")
        .merge(status, on="statusId"))

# add sprint points (0 if there was no sprint)
sprints = sprints[["raceId", "driverId", "points"]].rename(columns={"points": "sprint_points"})
data = data.merge(sprints, on=["raceId", "driverId"], how="left")
data["sprint_points"] = data["sprint_points"].fillna(0)

# recent seasons and useful columns
data = data[data["season"] >= 2018].rename(columns={"positionOrder": "finish"})
data = data[["season", "round", "race", "date", "circuit", "location", "country", "lat", "lon",
             "driver", "team", "grid", "finish", "points", "sprint_points", "status"]]
data = data.sort_values(["season", "round", "finish"])
data.to_csv("F1_2018_2026_SeasonData.csv", index=False)

# additional variables needed
data["total"] = data["points"] + data["sprint_points"]

# treat renamed teams as the same team
renames = {"Sauber": "Audi", "Alfa Romeo": "Audi", "Toro Rosso": "RB F1 Team",
           "AlphaTauri": "RB F1 Team", "Renault": "Alpine F1 Team",
           "Force India": "Aston Martin", "Racing Point": "Aston Martin"}
data["team"] = data["team"].replace(renames)

import plotly.express as px

# only the winner of each 2026 race
winners = data[(data["season"] == 2026) & (data["finish"] == 1)]

team_colors = {
    "Mercedes": "#00A19C",   # green (teal)
    "Ferrari": "#DC0000",    # red
    "McLaren": "#FF8700",    # orange
    "Red Bull": "#1E41FF",   # blue
}

# draw the map; hover over a dot to see who won
fig = px.scatter_geo(winners, lat="lat", lon="lon",
                     color="team",
                     color_discrete_map=team_colors,
                     labels={"team": "Team", "driver": "Driver"},
                     hover_name="race",
                     hover_data={"driver": True, "team": True, "lat": False, "lon": False},
                     title="2026 Formula 1 Race Winners")
#centering title
fig.update_layout(
    title_x=0.5,
    title_xanchor="center" 
)
fig.update_traces(marker_size=10)   # bigger dots
fig.show()

"""## Last Year's Champion Wins Again"""

season_points = data.groupby(["season", "driver"])["total"].sum()
champions = {year: season_points[year].idxmax() for year in range(2018, 2027)}
baseline = pd.DataFrame([{"Season": y, "Predicted": champions[y-1], "Actual": champions[y],
                          "correct": champions[y-1] == champions[y]} for y in range(2019, 2027)])
print(baseline.to_string(index=False))
print("Baseline correct:", baseline["correct"].sum(), "of", len(baseline))


"""## Analysis 1: Regression forecast of 2026 from the previous season"""

import numpy as np
#summery of each drivers season
driver_season = data.groupby(["season", "driver"]).agg(
    ppr=("total", "mean"), team=("team", "last")).reset_index() #average points per race
team_season = data.groupby(["season", "team"])["total"].sum() / data.groupby(["season", "team"])["round"].nunique() #average points per race for teams divided by the number of races
#lines up last season with this season (2026)
prev = driver_season[["season", "driver", "ppr"]].rename(columns={"ppr": "driver_prev"})
prev["season"] += 1 # relabels 2025 results as inputs for 2026
model_data = driver_season.merge(prev, on=["season", "driver"], how="left") #aligns results with 2026 results
model_data["team_prev"] = [team_season.get((s-1, t), 0) for s, t in zip(model_data.season, model_data.team)] #looking up previous season
model_data["driver_prev"] = model_data["driver_prev"].fillna(0)   # rookies (no previous points)
model_data = model_data[model_data.season >= 2019]

# Learn from 2019-2025, then test on 2026
train = model_data[model_data["season"] < 2026]
test = model_data[model_data["season"] == 2026].copy()

# Inputs: a column of 1s (for the intercept), then the two predictors
X = np.column_stack([np.ones(len(train)), train["driver_prev"], train["team_prev"]])
y = train["ppr"].to_numpy()

# Find the numbers that make the squared prediction errors as small as possible
coef = np.linalg.lstsq(X, y, rcond=None)[0]
intercept, driver_weight, team_weight = coef

test["predicted"] = intercept + driver_weight * test["driver_prev"] + team_weight * test["team_prev"]
test["predicted_rank"] = test["predicted"].rank(ascending=False).astype(int)
test["actual_rank"] = test["ppr"].rank(ascending=False, method="min").astype(int)

print(test.sort_values("predicted_rank")[["driver", "team", "predicted", "ppr",
                                          "predicted_rank", "actual_rank"]].head(10).round(1).to_string(index=False))
print(coef.round(2))
print("Rank correlation, model:", round(test["predicted"].corr(test["ppr"], method="spearman"), 2))
print("Rank correlation, baseline:", round(test["driver_prev"].corr(test["ppr"], method="spearman"), 2))

"""## From which race did the eventual champion take the lead and never lose it?"""

def called_after(year):
    s = data[data.season == year].pivot_table(index="round", columns="driver", values="total", aggfunc="sum").fillna(0).cumsum()
    leaders = s.idxmax(axis=1) # finds the leader after each race
    wrong = leaders[leaders != champions[year]] #finds when the champion was last not leading
    first = 1 if wrong.empty else wrong.index.max() + 1
    return first, s.index.max() #holds the races after which someone else was leading. 
    #If there are none, the champion led from race 1. Otherwise, take the last of those races and add 1.

for year in range(2018, 2027):
    first, n = called_after(year)
    print(year, champions[year], f"led for good from race {first} of {n}")

"""## Analysis 2: driver or car?"""
data["car"] = data["team"] + " " + data["season"].astype(str)
data["dnf"] = ~(data["status"].eq("Finished") | data["status"].str.startswith("+"))
def adjusted_r2(columns, df):
    # Turn names into yes/no (1/0) columns, plus a column of 1s for the intercept
    X = pd.get_dummies(df[columns], dtype=float)
    X["intercept"] = 1
    X = X.to_numpy()
    y = df["finish"].to_numpy()
    # Fit the linear regression (rank = number of independent columns)
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    # R-squared: share of the variation the model explains
    errors = y - X @ coef
    r2 = 1 - (errors ** 2).sum() / ((y - y.mean()) ** 2).sum()
    # Adjust it: penalize models that use more columns
    n = len(y)
    return 1 - (1 - r2) * (n - 1) / (n - rank)

models = {"Driver only": ["driver"], "Car only": ["car"], "Driver + car": ["driver", "car"]}

scores = pd.DataFrame(index=list(models))
for label, df in [("All results", data), ("Finishers only", data[~data["dnf"]])]:
    scores[label] = [adjusted_r2(cols, df) for cols in models.values()]
print(scores.round(3))
print("DNF share:", round(data["dnf"].mean(), 3))

"""## Chart 1: the 2026 title race"""

s26 = data[data.season == 2026].groupby(["driver", "team", "round"])["total"].sum().reset_index()
top = s26.groupby("driver")["total"].sum().nlargest(5).index
s26 = s26[s26.driver.isin(top)].sort_values("round")
s26["points_so_far"] = s26.groupby("driver")["total"].cumsum()
fig1 = px.line(s26, x="round", y="points_so_far", color="team", line_dash="driver",
               color_discrete_map=team_colors, title="2026 Title Race: Top 5 Drivers",
               labels={"round": "Race", "points_so_far": "Points", "team": "Team", "driver": "Driver"})
#centering title
fig1.update_layout(
    title_x=0.5,
    title_xanchor="center"  # Ensures the text itself is centered on the 0.5 mark
)
fig1.show()

"""## Chart 2: predicted vs actual 2026"""

top10 = test.nlargest(10, "ppr").melt(id_vars="driver", value_vars=["predicted", "ppr"], var_name="kind", value_name="value")
top10["kind"] = top10["kind"].map({"predicted": "Predicted", "ppr": "Actual"})
fig2 = px.bar(top10, x="driver", y="value", color="kind", barmode="group",
              title="2026 Points per Race: Predicted vs Actual",
              labels={"driver": "Driver", "value": "Points per race", "kind": ""})
#centering title
fig2.update_layout(
    title_x=0.5,
    title_xanchor="center"  # Ensures the text itself is centered on the 0.5 mark
)
fig2.show()

"""## Chart 3: driver or car?"""

fig3 = px.bar(scores, x="Model", y="R2", color="Data", barmode="group", text_auto=".2f",
              title="How Much of Finishing Position Can We Explain? (2018-2026)",
              labels={"R2": "Cross-validated R²"})
fig3.update_layout(
    title_x=0.5,
    title_xanchor="center"  # Ensures the text itself is centered on the 0.5 mark
)
fig3.show()
