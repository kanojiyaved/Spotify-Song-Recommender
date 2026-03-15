"""
Playlist Song Recommender — Pure ML Model
==========================================
Algorithm  : Content-Based Filtering  +  K-Nearest Neighbors (KNN)
Features   : Audio features (energy, valence, danceability, tempo,
             acousticness, loudness, speechiness, instrumentalness)
Distance   : Cosine similarity in feature space
Scaler     : StandardScaler (zero-mean, unit-variance normalisation)
Output     : Pickled model data → model_data.pkl  (loaded by HTML)
             JSON export       → model_data.json  (consumed by HTML/JS)

No LLMs. No APIs. Pure scikit-learn + numpy + scipy.
"""

import json, pickle, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA


# ──────────────────────────────────────────────────────────────────────────────
#  1.  SONG DATASET
#  Audio features are representative values based on published Spotify data.
#  Scale:  energy / valence / danceability / acousticness /
#          speechiness / instrumentalness  →  0.0 – 1.0
#          tempo   →  BPM (typically 60–200)
#          loudness→  dBFS (typically -20 – 0)
# ──────────────────────────────────────────────────────────────────────────────
SONGS = [
    # title, artist, year, genre, energy, valence, danceability, tempo, acousticness, loudness, speechiness, instrumentalness
    ("Blinding Lights",         "The Weeknd",           2019, "Synth-Pop",    0.80, 0.57, 0.51, 171, 0.00, -5.9, 0.06, 0.00),
    ("As It Was",               "Harry Styles",         2022, "Indie Pop",    0.73, 0.66, 0.52, 174, 0.07, -5.3, 0.05, 0.00),
    ("Heat Waves",              "Glass Animals",        2020, "Indie Pop",    0.53, 0.77, 0.72,  80, 0.02, -7.2, 0.04, 0.01),
    ("Stay",                    "The Kid LAROI",        2021, "Pop/Hip-Hop",  0.59, 0.42, 0.69, 170, 0.05, -5.7, 0.05, 0.00),
    ("Anti-Hero",               "Taylor Swift",         2022, "Pop",          0.64, 0.56, 0.74, 113, 0.05, -5.7, 0.04, 0.00),
    ("Levitating",              "Dua Lipa",             2020, "Disco-Pop",    0.83, 0.92, 0.70, 103, 0.01, -3.8, 0.09, 0.00),
    ("Save Your Tears",         "The Weeknd",           2020, "Synth-Pop",    0.84, 0.72, 0.61, 118, 0.00, -5.7, 0.05, 0.00),
    ("Good 4 U",                "Olivia Rodrigo",       2021, "Pop-Punk",     0.90, 0.73, 0.56, 166, 0.01, -4.3, 0.09, 0.00),
    ("drivers license",         "Olivia Rodrigo",       2021, "Pop",          0.43, 0.14, 0.59, 144, 0.25, -7.3, 0.03, 0.00),
    ("Peaches",                 "Justin Bieber",        2021, "R&B/Pop",      0.67, 0.77, 0.67,  90, 0.11, -5.6, 0.08, 0.00),
    ("Watermelon Sugar",        "Harry Styles",         2019, "Indie Pop",    0.82, 0.95, 0.55,  95, 0.12, -4.5, 0.04, 0.00),
    ("Dynamite",                "BTS",                  2020, "Dance-Pop",    0.74, 0.74, 0.75, 114, 0.00, -4.0, 0.09, 0.00),
    ("Butter",                  "BTS",                  2021, "Dance-Pop",    0.74, 0.73, 0.84, 110, 0.00, -3.8, 0.18, 0.00),
    ("Montero",                 "Lil Nas X",            2021, "Pop/Hip-Hop",  0.69, 0.52, 0.59, 179, 0.02, -4.9, 0.06, 0.00),
    ("Industry Baby",           "Lil Nas X",            2021, "Hip-Hop/Pop",  0.73, 0.63, 0.74, 149, 0.01, -4.9, 0.14, 0.01),
    ("Bad Guy",                 "Billie Eilish",        2019, "Electropop",   0.43, 0.56, 0.70, 135, 0.01, -5.9, 0.10, 0.03),
    ("Happier Than Ever",       "Billie Eilish",        2021, "Alt-Pop",      0.63, 0.24, 0.34, 139, 0.29, -6.5, 0.03, 0.00),
    ("Solar Power",             "Lorde",                2021, "Indie Pop",    0.44, 0.67, 0.65,  93, 0.17, -8.5, 0.03, 0.00),
    ("Royals",                  "Lorde",                2013, "Indie Pop",    0.42, 0.33, 0.64, 130, 0.06, -8.1, 0.04, 0.01),
    ("golden hour",             "JVKE",                 2022, "Indie Pop",    0.40, 0.70, 0.51, 100, 0.38, -8.7, 0.03, 0.00),
    ("Circles",                 "Post Malone",          2019, "Pop/Hip-Hop",  0.69, 0.53, 0.70, 120, 0.19, -5.5, 0.06, 0.00),
    ("Sunflower",               "Post Malone",          2018, "Pop/Hip-Hop",  0.48, 0.83, 0.76,  93, 0.22, -6.4, 0.08, 0.00),
    ("rockstar",                "Post Malone",          2017, "Hip-Hop",      0.62, 0.13, 0.58, 160, 0.09, -6.4, 0.09, 0.00),
    ("Starboy",                 "The Weeknd",           2016, "Synth-Pop",    0.59, 0.50, 0.63, 186, 0.02, -6.1, 0.29, 0.00),
    ("In My Head",              "Ariana Grande",        2019, "R&B/Pop",      0.91, 0.76, 0.77, 108, 0.01, -3.0, 0.08, 0.00),
    ("positions",               "Ariana Grande",        2020, "R&B/Pop",      0.49, 0.51, 0.72, 144, 0.05, -7.8, 0.05, 0.00),
    ("thank u next",            "Ariana Grande",        2019, "Pop/R&B",      0.64, 0.53, 0.72, 107, 0.07, -5.5, 0.06, 0.00),
    ("Señorita",                "Shawn Mendes",         2019, "Pop",          0.75, 0.75, 0.76, 117, 0.05, -5.0, 0.04, 0.00),
    ("Night Changes",           "One Direction",        2014, "Pop",          0.60, 0.53, 0.55, 127, 0.27, -5.3, 0.03, 0.00),
    ("Something Just Like This","The Chainsmokers",     2017, "Electro-Pop",  0.81, 0.63, 0.63, 103, 0.09, -5.5, 0.04, 0.01),
    ("Paris",                   "The Chainsmokers",     2017, "Electro-Pop",  0.70, 0.52, 0.62, 100, 0.22, -6.1, 0.05, 0.02),
    ("Don't Let Me Down",       "The Chainsmokers",     2016, "Electro-Pop",  0.83, 0.61, 0.62, 161, 0.04, -5.3, 0.08, 0.01),
    ("Closer",                  "The Chainsmokers",     2016, "Electro-Pop",  0.73, 0.64, 0.67, 100, 0.06, -4.4, 0.07, 0.00),
    ("Shake It Off",            "Taylor Swift",         2014, "Pop",          0.80, 0.94, 0.65, 160, 0.07, -4.2, 0.14, 0.00),
    ("Love Story",              "Taylor Swift",         2008, "Pop/Country",  0.62, 0.70, 0.59, 119, 0.17, -5.9, 0.03, 0.00),
    ("Cruel Summer",            "Taylor Swift",         2019, "Synth-Pop",    0.70, 0.56, 0.55, 170, 0.00, -5.7, 0.14, 0.00),
    ("cardigan",                "Taylor Swift",         2020, "Indie Folk",   0.36, 0.36, 0.51,  93, 0.73, -8.8, 0.04, 0.00),
    ("exile",                   "Taylor Swift",         2020, "Indie Folk",   0.28, 0.24, 0.44,  76, 0.91, -9.6, 0.03, 0.00),
    ("Midnight Rain",           "Taylor Swift",         2022, "Pop",          0.50, 0.30, 0.41, 175, 0.01, -8.0, 0.06, 0.00),
    ("Astronaut in the Ocean",  "Masked Wolf",          2019, "Hip-Hop",      0.74, 0.50, 0.83, 150, 0.03, -5.3, 0.18, 0.00),
    ("Mood",                    "24kGoldn",             2020, "Hip-Hop/Pop",  0.76, 0.67, 0.79, 160, 0.04, -4.8, 0.07, 0.00),
    ("MONTERO (Call Me)",       "Lil Nas X",            2021, "Pop",          0.69, 0.52, 0.59, 179, 0.02, -4.9, 0.06, 0.00),
    ("Uptown Funk",             "Mark Ronson",          2014, "Funk/Pop",     0.93, 0.96, 0.86, 115, 0.03, -4.0, 0.19, 0.00),
    ("Happy",                   "Pharrell Williams",    2013, "Neo-Soul/Pop", 0.85, 0.96, 0.71, 160, 0.24, -4.7, 0.04, 0.00),
    ("Get Lucky",               "Daft Punk",            2013, "Funk/Disco",   0.77, 0.81, 0.73, 116, 0.10, -5.7, 0.04, 0.07),
    ("One Dance",               "Drake",                2016, "Afrobeats/R&B",0.61, 0.65, 0.79, 104, 0.23, -6.4, 0.07, 0.00),
    ("God's Plan",              "Drake",                2018, "Hip-Hop",      0.44, 0.42, 0.75,  77, 0.13, -9.2, 0.09, 0.01),
    ("HUMBLE.",                 "Kendrick Lamar",       2017, "Hip-Hop",      0.62, 0.42, 0.91, 150, 0.00, -6.3, 0.10, 0.00),
    ("Sicko Mode",              "Travis Scott",         2018, "Hip-Hop",      0.73, 0.30, 0.61, 155, 0.00, -3.8, 0.07, 0.00),
    ("Goosebumps",              "Travis Scott",         2016, "Hip-Hop/Trap", 0.79, 0.44, 0.74, 130, 0.04, -4.9, 0.07, 0.00),
    ("Blueberry Faygo",         "Lil Mosey",            2020, "Hip-Hop",      0.66, 0.78, 0.77, 141, 0.05, -5.4, 0.20, 0.00),
    ("ROCKSTAR",                "DaBaby",               2020, "Hip-Hop",      0.55, 0.44, 0.77, 180, 0.05, -7.5, 0.16, 0.00),
    ("Therefore I Am",          "Billie Eilish",        2020, "Electropop",   0.65, 0.70, 0.79, 133, 0.01, -6.0, 0.27, 0.00),
    ("lovely",                  "Billie Eilish",        2018, "Alt-Pop",      0.29, 0.13, 0.35, 115, 0.87, -10.4,0.03, 0.00),
    ("Ocean Eyes",              "Billie Eilish",        2016, "Indie Pop",    0.35, 0.30, 0.32,  84, 0.87, -11.0,0.03, 0.00),
    ("Someone Like You",        "Adele",                2011, "Pop/Soul",     0.26, 0.22, 0.44,  68, 0.94, -10.4,0.03, 0.00),
    ("Rolling in the Deep",     "Adele",                2010, "Pop/Soul",     0.81, 0.67, 0.73, 105, 0.07, -5.6, 0.04, 0.00),
    ("Hello",                   "Adele",                2015, "Pop/Soul",     0.43, 0.24, 0.41,  79, 0.57, -6.6, 0.03, 0.00),
    ("Shape of You",            "Ed Sheeran",           2017, "Pop/Dancehall",0.65, 0.93, 0.83,  96, 0.08, -3.2, 0.08, 0.00),
    ("Thinking Out Loud",       "Ed Sheeran",           2014, "Pop/Soul",     0.52, 0.68, 0.76,  79, 0.23, -5.9, 0.03, 0.00),
    ("Perfect",                 "Ed Sheeran",           2017, "Pop/Acoustic", 0.45, 0.75, 0.49,  95, 0.56, -5.6, 0.04, 0.00),
    ("Bad Habits",              "Ed Sheeran",           2021, "Synth-Pop",    0.88, 0.79, 0.80, 126, 0.03, -3.9, 0.06, 0.00),
    ("Shivers",                 "Ed Sheeran",           2021, "Synth-Pop/Dance",0.91,0.80, 0.82, 141, 0.01, -4.4, 0.09, 0.01),
    ("Photograph",              "Ed Sheeran",           2014, "Pop/Acoustic", 0.47, 0.63, 0.61,  108,0.51, -6.7, 0.05, 0.00),
    ("Bohemian Rhapsody",       "Queen",                1975, "Rock/Opera",   0.40, 0.23, 0.40,  72, 0.35, -8.2, 0.04, 0.00),
    ("Hotel California",        "Eagles",               1977, "Classic Rock", 0.45, 0.46, 0.39, 147, 0.35, -8.2, 0.04, 0.33),
    ("Stairway to Heaven",      "Led Zeppelin",         1971, "Rock",         0.34, 0.27, 0.34,  82, 0.59, -9.6, 0.04, 0.01),
    ("Smells Like Teen Spirit", "Nirvana",              1991, "Grunge/Rock",  0.91, 0.69, 0.50, 117, 0.00, -5.4, 0.08, 0.00),
    ("Come As You Are",         "Nirvana",              1991, "Grunge/Rock",  0.54, 0.35, 0.48, 120, 0.08, -7.7, 0.05, 0.03),
    ("Mr. Brightside",          "The Killers",          2003, "Indie Rock",   0.93, 0.53, 0.33, 148, 0.03, -4.8, 0.05, 0.00),
    ("Somebody That I Used To Know","Gotye",            2011, "Indie Pop",    0.59, 0.48, 0.63, 129, 0.07, -7.4, 0.03, 0.02),
    ("Pumped Up Kicks",         "Foster the People",    2010, "Indie Pop",    0.61, 0.69, 0.70, 129, 0.20, -7.3, 0.03, 0.02),
    ("Ho Hey",                  "The Lumineers",        2012, "Folk/Indie",   0.71, 0.80, 0.72, 164, 0.51, -7.3, 0.11, 0.00),
    ("Stubborn Love",           "The Lumineers",        2012, "Folk/Indie",   0.48, 0.59, 0.63, 162, 0.58, -9.1, 0.03, 0.01),
    ("Take Me to Church",       "Hozier",               2013, "Alternative",  0.66, 0.28, 0.56, 130, 0.11, -5.9, 0.04, 0.00),
    ("Work Song",               "Hozier",               2014, "Soul/Folk",    0.41, 0.54, 0.47, 118, 0.76, -9.3, 0.03, 0.00),
    ("Riptide",                 "Vance Joy",            2013, "Indie Pop",    0.49, 0.79, 0.55, 100, 0.73, -8.3, 0.05, 0.00),
    ("Budapest",                "George Ezra",          2014, "Indie Pop",    0.63, 0.83, 0.64, 135, 0.31, -5.8, 0.05, 0.00),
    ("Barcelona",               "George Ezra",          2018, "Indie Pop",    0.87, 0.91, 0.80, 123, 0.03, -4.7, 0.04, 0.00),
    ("Waiting for Love",        "Avicii",               2015, "EDM/Pop",      0.84, 0.60, 0.60, 126, 0.00, -4.4, 0.05, 0.01),
    ("Wake Me Up",              "Avicii",               2013, "EDM/Folk",     0.64, 0.65, 0.57, 124, 0.12, -5.8, 0.04, 0.01),
    ("The Nights",              "Avicii",               2014, "EDM/Pop",      0.93, 0.73, 0.57, 128, 0.02, -4.4, 0.04, 0.01),
    ("Pompeii",                 "Bastille",             2013, "Indie Pop",    0.70, 0.60, 0.63, 127, 0.13, -5.7, 0.04, 0.00),
    ("Happily",                 "One Direction",        2013, "Pop",          0.72, 0.78, 0.61, 143, 0.09, -4.6, 0.05, 0.00),
    ("Story of My Life",        "One Direction",        2013, "Pop",          0.46, 0.55, 0.54, 120, 0.46, -7.5, 0.03, 0.00),
    ("Rather Be",               "Clean Bandit",         2014, "Dance-Pop",    0.65, 0.66, 0.56, 126, 0.17, -5.4, 0.04, 0.02),
    ("Rockabye",                "Clean Bandit",         2016, "Dance-Pop",    0.72, 0.49, 0.71, 100, 0.04, -3.8, 0.07, 0.00),
    ("Lean On",                 "Major Lazer",          2015, "Dance/Pop",    0.73, 0.68, 0.76, 100, 0.03, -3.6, 0.09, 0.00),
    ("Cold Water",              "Major Lazer",          2016, "Dance/Pop",    0.71, 0.46, 0.66, 130, 0.04, -4.6, 0.05, 0.00),
    ("Cheap Thrills",           "Sia",                  2016, "Pop",          0.70, 0.83, 0.71, 136, 0.10, -4.5, 0.05, 0.00),
    ("Chandelier",              "Sia",                  2014, "Pop",          0.77, 0.36, 0.39, 130, 0.07, -5.1, 0.04, 0.00),
    ("Born This Way",           "Lady Gaga",            2011, "Pop/Dance",    0.84, 0.69, 0.70, 124, 0.00, -4.4, 0.04, 0.01),
    ("Bad Romance",             "Lady Gaga",            2009, "Electropop",   0.88, 0.55, 0.58, 119, 0.01, -3.8, 0.07, 0.00),
    ("Poker Face",              "Lady Gaga",            2008, "Electropop",   0.87, 0.43, 0.60, 120, 0.01, -4.1, 0.11, 0.01),
    ("Roar",                    "Katy Perry",           2013, "Pop",          0.73, 0.79, 0.59, 180, 0.04, -5.6, 0.05, 0.00),
    ("Firework",                "Katy Perry",           2010, "Pop/Dance",    0.82, 0.74, 0.54, 124, 0.01, -3.9, 0.03, 0.01),
    ("Teenage Dream",           "Katy Perry",           2010, "Pop/Dance",    0.78, 0.82, 0.61, 120, 0.03, -3.5, 0.06, 0.00),
    ("Umbrella",                "Rihanna",              2007, "R&B/Pop",      0.85, 0.65, 0.84, 126, 0.01, -3.3, 0.06, 0.01),
    ("We Found Love",           "Rihanna",              2011, "EDM/Pop",      0.82, 0.64, 0.76, 128, 0.00, -3.2, 0.05, 0.05),
    ("Diamonds",                "Rihanna",              2012, "Pop",          0.63, 0.68, 0.60, 124, 0.08, -5.9, 0.04, 0.00),
    ("Lose Yourself",           "Eminem",               2002, "Hip-Hop/Rock", 0.85, 0.31, 0.67, 171, 0.01, -5.3, 0.32, 0.00),
    ("Not Afraid",              "Eminem",               2010, "Hip-Hop",      0.89, 0.32, 0.60, 100, 0.01, -4.0, 0.29, 0.00),
    ("Mockingbird",             "Eminem",               2004, "Hip-Hop",      0.54, 0.37, 0.61,  84, 0.09, -6.3, 0.21, 0.00),
    ("Without Me",              "Eminem",               2002, "Hip-Hop",      0.75, 0.46, 0.78, 158, 0.01, -4.2, 0.19, 0.00),
    ("Counting Stars",          "OneRepublic",          2013, "Pop/Rock",     0.73, 0.60, 0.70, 122, 0.17, -5.6, 0.04, 0.01),
    ("Secrets",                 "OneRepublic",          2009, "Pop",          0.50, 0.60, 0.52, 139, 0.51, -7.2, 0.04, 0.01),
    ("Let Her Go",              "Passenger",            2012, "Folk/Pop",     0.24, 0.42, 0.44, 105, 0.86, -10.7,0.04, 0.04),
    ("Fast Car",                "Tracy Chapman",        1988, "Folk/Pop",     0.48, 0.58, 0.64, 100, 0.84, -9.4, 0.04, 0.02),
]

FEATURE_COLS = ["energy","valence","danceability","tempo_norm","acousticness","loudness_norm","speechiness","instrumentalness"]

def build_dataframe(songs):
    rows = []
    for s in songs:
        title, artist, year, genre, energy, valence, dance, tempo, acoustic, loud, speech, instr = s
        # Normalise tempo 0-1 (assuming range 60-200 BPM)
        tempo_norm = (tempo - 60) / 140
        # Normalise loudness 0-1 (range -20 to 0 dBFS)
        loud_norm  = (loud + 20) / 20
        rows.append({
            "title": title, "artist": artist, "year": year, "genre": genre,
            "energy": energy, "valence": valence, "danceability": dance,
            "tempo_raw": tempo, "tempo_norm": np.clip(tempo_norm,0,1),
            "acousticness": acoustic,
            "loudness_raw": loud, "loudness_norm": np.clip(loud_norm,0,1),
            "speechiness": speech, "instrumentalness": instr,
        })
    return pd.DataFrame(rows)


def train(df):
    """
    Fit StandardScaler + KNN on the audio feature matrix.
    Returns (scaler, knn_model, feature_matrix_scaled, pca, pca_coords).
    """
    X = df[FEATURE_COLS].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # KNN with cosine metric — content-based filtering
    knn = NearestNeighbors(n_neighbors=20, metric="cosine", algorithm="brute")
    knn.fit(X_scaled)

    # PCA for 2-D visualisation in the frontend
    pca = PCA(n_components=2)
    pca_coords = pca.fit_transform(X_scaled)

    return scaler, knn, X_scaled, pca, pca_coords


def recommend(query_indices, df, scaler, knn, X_scaled, top_n=8):
    """
    Given indices of playlist songs in df, compute a mean feature vector
    and return top_n nearest neighbours that are NOT in the playlist.
    """
    playlist_vec = X_scaled[query_indices].mean(axis=0, keepdims=True)
    distances, indices = knn.kneighbors(playlist_vec, n_neighbors=len(df))
    distances, indices = distances[0], indices[0]

    results = []
    for dist, idx in zip(distances, indices):
        if idx in query_indices:
            continue
        sim = float(1 - dist)   # cosine similarity
        row = df.iloc[idx]
        results.append({
            "title":       row["title"],
            "artist":      row["artist"],
            "year":        int(row["year"]),
            "genre":       row["genre"],
            "similarity":  round(sim, 4),
            "energy":      round(float(row["energy"]),   2),
            "valence":     round(float(row["valence"]),  2),
            "danceability":round(float(row["danceability"]),2),
            "tempo":       int(row["tempo_raw"]),
            "acousticness":round(float(row["acousticness"]),2),
        })
        if len(results) >= top_n:
            break
    return results


def build_json_export(df, scaler, knn, X_scaled, pca_coords):
    """Build the full JSON payload consumed by index.html (no pickle needed in browser)."""
    songs_json = []
    for i, row in df.iterrows():
        songs_json.append({
            "id":          i,
            "title":       row["title"],
            "artist":      row["artist"],
            "year":        int(row["year"]),
            "genre":       row["genre"],
            "energy":      round(float(row["energy"]),   2),
            "valence":     round(float(row["valence"]),  2),
            "danceability":round(float(row["danceability"]),2),
            "tempo":       int(row["tempo_raw"]),
            "acousticness":round(float(row["acousticness"]),2),
            "loudness":    round(float(row["loudness_raw"]),1),
            "speechiness": round(float(row["speechiness"]),2),
            "instrumentalness":round(float(row["instrumentalness"]),3),
            "pca_x":       round(float(pca_coords[i,0]),4),
            "pca_y":       round(float(pca_coords[i,1]),4),
        })

    return {
        "meta": {
            "algorithm":          "K-Nearest Neighbours (KNN) — Content-Based Filtering",
            "distance_metric":    "Cosine Similarity",
            "scaler":             "StandardScaler (zero-mean, unit-variance)",
            "features":           FEATURE_COLS,
            "embedding_dims":     len(FEATURE_COLS),
            "total_songs":        len(df),
            "pca_variance":       None,   # filled below
        },
        "scaler_mean":  [round(float(v),6) for v in scaler.mean_],
        "scaler_scale": [round(float(v),6) for v in scaler.scale_],
        "feature_matrix": X_scaled.round(6).tolist(),
        "songs": songs_json,
    }


if __name__ == "__main__":
    import os

    print("Building dataset …")
    df = build_dataframe(SONGS)
    print(f"  {len(df)} songs, {len(FEATURE_COLS)} features")

    print("Training KNN model …")
    scaler, knn, X_scaled, pca, pca_coords = train(df)

    # ── Pickle export (Python use) ──────────────────────────────────────────
    pkl_path = os.path.join(os.path.dirname(__file__), "model_data.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump({
            "df":         df,
            "scaler":     scaler,
            "knn":        knn,
            "X_scaled":   X_scaled,
            "pca":        pca,
            "pca_coords": pca_coords,
            "features":   FEATURE_COLS,
        }, f)
    print(f"  Saved pickle → {pkl_path}")

    # ── JSON export (HTML/JS use) ───────────────────────────────────────────
    export = build_json_export(df, scaler, knn, X_scaled, pca_coords)

    # Add PCA explained variance
    export["meta"]["pca_variance"] = [round(float(v),4) for v in pca.explained_variance_ratio_]

    json_path = os.path.join(os.path.dirname(__file__), "model_data.json")
    with open(json_path, "w") as f:
        json.dump(export, f, separators=(",",":"))
    print(f"  Saved JSON  → {json_path}")

    # ── Quick smoke-test ────────────────────────────────────────────────────
    playlist_titles = ["Blinding Lights", "As It Was", "Heat Waves", "Stay", "Anti-Hero"]
    query_idx = [df[df["title"]==t].index[0] for t in playlist_titles if t in df["title"].values]
    recs = recommend(query_idx, df, scaler, knn, X_scaled, top_n=8)
    print(f"\nSmoke-test — playlist: {playlist_titles}")
    print("Recommendations:")
    for r in recs:
        print(f"  {r['similarity']:.3f}  {r['title']} — {r['artist']}  ({r['genre']})")

    print("\nDone.")