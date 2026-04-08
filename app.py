import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="🏏 IPL Predictor Pro", page_icon="🔥", layout="wide")

# -----------------------------
# UI Styling
# -----------------------------
st.markdown("""
<style>
body {background: linear-gradient(135deg,#141E30,#243B55);} 
.title {font-size:48px;font-weight:bold;text-align:center;color:#FFD700;}
.card {padding:20px;border-radius:15px;background:rgba(255,255,255,0.08);
backdrop-filter:blur(12px);box-shadow:0 8px 30px rgba(0,0,0,0.4);} 
.result-box {padding:25px;border-radius:20px;text-align:center;font-size:26px;
font-weight:bold;background:linear-gradient(135deg,#00c6ff,#0072ff);
color:white;animation:pop 0.6s ease-in-out;} 
@keyframes pop {0%{transform:scale(0.8);opacity:0;}100%{transform:scale(1);opacity:1;}}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🏏 IPL Match Winner Predictor PRO</div>', unsafe_allow_html=True)

# -----------------------------
# Load & Clean Data
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data.csv")
    df = df[df['result'] == 'normal']
    df = df.drop(columns=['umpire1','umpire2','umpire3','id','date'], errors='ignore')
    df.dropna(inplace=True)
    return df

df = load_data()

# -----------------------------
# Feature Engineering 🔥
# -----------------------------

# Team win percentage
team_win_counts = df['winner'].value_counts()
team_matches = pd.concat([df['team1'], df['team2']]).value_counts()
team_win_rate = (team_win_counts / team_matches).fillna(0)

def get_win_rate(team):
    return team_win_rate.get(team, 0)

# Head-to-head feature

def head_to_head(team1, team2):
    matches = df[((df['team1']==team1)&(df['team2']==team2)) |
                 ((df['team1']==team2)&(df['team2']==team1))]
    if len(matches) == 0:
        return 0.5
    wins = (matches['winner'] == team1).sum()
    return wins / len(matches)

# Venue advantage
venue_team_wins = df.groupby(['venue','winner']).size()
venue_total = df['venue'].value_counts()

def venue_advantage(team, venue):
    try:
        return venue_team_wins[venue][team] / venue_total[venue]
    except:
        return 0.5

# Add engineered features to dataframe

df['team1_win_rate'] = df['team1'].apply(get_win_rate)
df['team2_win_rate'] = df['team2'].apply(get_win_rate)

df['head_to_head'] = df.apply(lambda x: head_to_head(x['team1'], x['team2']), axis=1)

df['venue_adv'] = df.apply(lambda x: venue_advantage(x['team1'], x['venue']), axis=1)

# -----------------------------
# Encoding
# -----------------------------
le_team = LabelEncoder()
le_venue = LabelEncoder()
le_city = LabelEncoder()
le_toss = LabelEncoder()

all_teams = pd.concat([df['team1'], df['team2']]).unique()
le_team.fit(all_teams)
le_venue.fit(df['venue'])
le_city.fit(df['city'])
le_toss.fit(df['toss_decision'])

# Encode
df['team1'] = le_team.transform(df['team1'])
df['team2'] = le_team.transform(df['team2'])
df['toss_winner'] = le_team.transform(df['toss_winner'])
df['winner'] = le_team.transform(df['winner'])
df['venue'] = le_venue.transform(df['venue'])
df['city'] = le_city.transform(df['city'])
df['toss_decision'] = le_toss.transform(df['toss_decision'])

# Features
X = df[['team1','team2','toss_winner','toss_decision','venue','city','season',
        'team1_win_rate','team2_win_rate','head_to_head','venue_adv']]
y = df['winner']

# -----------------------------
# Train Model
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=300)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("⚙️ Match Inputs")

team1 = st.sidebar.selectbox("Team 1", le_team.classes_)
team2 = st.sidebar.selectbox("Team 2", le_team.classes_)

stadium = st.sidebar.selectbox("Stadium", le_venue.classes_)
city = st.sidebar.selectbox("City", le_city.classes_)

toss_winner = st.sidebar.selectbox("Toss Winner", [team1, team2])
toss_decision = st.sidebar.selectbox("Decision", le_toss.classes_)

season = st.sidebar.slider("Season", int(df['season'].min()), int(df['season'].max()), int(df['season'].max()))

# Compute dynamic features
team1_wr = get_win_rate(team1)
team2_wr = get_win_rate(team2)
h2h = head_to_head(team1, team2)
venue_adv_val = venue_advantage(team1, stadium)

# -----------------------------
# Layout
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📊 Match Summary")
    st.write(f"{team1} vs {team2}")
    st.write(f"🏟️ {stadium} ({city})")
    st.write(f"🪙 Toss: {toss_winner} ({toss_decision})")
    st.write(f"📅 Season: {season}")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📈 Model Insights")
    st.write(f"Accuracy: {round(accuracy*100,2)}%")
    st.write(f"Team1 Win%: {round(team1_wr,2)}")
    st.write(f"Head-to-Head: {round(h2h,2)}")
    st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🚀 Predict Winner"):
    input_data = [[
        le_team.transform([team1])[0],
        le_team.transform([team2])[0],
        le_team.transform([toss_winner])[0],
        le_toss.transform([toss_decision])[0],
        le_venue.transform([stadium])[0],
        le_city.transform([city])[0],
        season,
        team1_wr,
        team2_wr,
        h2h,
        venue_adv_val
    ]]

    pred = model.predict(input_data)[0]
    winner = le_team.inverse_transform([pred])[0]

    st.markdown(f'<div class="result-box">🏆 {winner} likely to win!</div>', unsafe_allow_html=True)

    probs = model.predict_proba(input_data)[0]
    confidence = np.max(probs)

    st.subheader("🔮 Winning Probability")
    st.progress(float(confidence))
    st.write(f"Confidence: {round(confidence*100,2)}%")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption("🔥 IPL Predictor PRO | Feature Engineered ML Model")