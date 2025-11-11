import streamlit as st
import pandas as pd
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics.pairwise import cosine_similarity
import json
from datetime import datetime

# --- Konfigurasi Path ---
BASE_PATH = "News Dataset"
LABEL_PATH = os.path.join(BASE_PATH, "label.csv")
DATASET_PATH = os.path.join(BASE_PATH, "dataset")
STOPLIST_PATH = os.path.join(BASE_PATH, "stoplist.txt")
FEEDBACK_DB_PATH = "feedback_db.json"

FEEDBACK_WEIGHT = 0.0001
PROBABILITY_THRESHOLD = 0.3

# --- Pemuatan Data & Preprocessing ---
@st.cache_data
def load_stopwords():
    try:
        with open(STOPLIST_PATH, "r", encoding="latin-1") as f:
            return set(f.read().splitlines())
    except FileNotFoundError:
        st.error(f"File stoplist.txt tidak ditemukan di {STOPLIST_PATH}")
        return set()

@st.cache_data
def load_data():
    try:
        labels = pd.read_csv(LABEL_PATH, header=None, names=["filename", "category"])
    except FileNotFoundError:
        st.error(f"File label.csv tidak ditemukan di {LABEL_PATH}")
        return pd.DataFrame()

    texts = []
    for _, row in labels.iterrows():
        file_path = os.path.join(DATASET_PATH, f"{row['filename']}.txt")
        try:
            with open(file_path, "r", encoding="latin-1") as f:
                texts.append(f.read())
        except Exception:
            texts.append("")
    
    labels["text"] = texts
    return labels.copy()

def preprocess_text(text, stopwords):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    return " ".join([w for w in words if w not in stopwords and len(w) > 2])

# --- Feedback Database ---
def load_feedback_db():
    if not os.path.exists(FEEDBACK_DB_PATH):
        return []
    try:
        with open(FEEDBACK_DB_PATH, "r") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []

def save_feedback(query, filename, feedback_type):
    db = load_feedback_db()
    db.append({
        "query": query,
        "article_filename": filename,
        "feedback": feedback_type,
        "timestamp": datetime.now().isoformat()
    })
    try:
        with open(FEEDBACK_DB_PATH, "w") as f:
            json.dump(db, f, indent=4)
        return True
    except Exception as e:
        st.error(f"Gagal menyimpan feedback: {e}")
        return False

def get_feedback_scores():
    scores = {}
    for entry in load_feedback_db():
        filename = entry.get("article_filename")
        feedback = entry.get("feedback")
        if filename:
            scores[filename] = scores.get(filename, 0) + (1 if feedback == "upvote" else -1)
    return scores

# --- Model Training ---
@st.cache_resource
def train_models(df, stopwords):
    df['cleaned_text'] = df['text'].apply(lambda x: preprocess_text(x, stopwords))
    vectorizer = TfidfVectorizer(max_features=1000)
    tfidf_matrix = vectorizer.fit_transform(df['cleaned_text'])
    classifier = MultinomialNB().fit(tfidf_matrix, df['category'])
    return vectorizer, tfidf_matrix, classifier, df

# --- Information Retrieval ---
def recognize_contexts(query, vectorizer, classifier, stopwords):
    cleaned = preprocess_text(query, stopwords)
    if not cleaned:
        return []
    query_vec = vectorizer.transform([cleaned])
    probs = classifier.predict_proba(query_vec)[0]
    return [cat for cat, prob in zip(classifier.classes_, probs) if prob >= PROBABILITY_THRESHOLD]

def search_in_subspace(query, category, df, vectorizer, tfidf_matrix, stopwords):
    subspace = df[df['category'] == category]
    if subspace.empty:
        return pd.DataFrame()
    
    indices = subspace.index.tolist()
    subspace_matrix = tfidf_matrix[indices]
    cleaned = preprocess_text(query, stopwords)
    if not cleaned:
        return pd.DataFrame()
    
    query_vec = vectorizer.transform([cleaned])
    sims = cosine_similarity(query_vec, subspace_matrix).flatten()
    subspace = subspace.copy()
    subspace['similarity'] = sims
    results = subspace[subspace['similarity'] > 0].sort_values('similarity', ascending=False)
    return results

# --- Streamlit App ---
st.set_page_config(page_title="IR Berita", layout="wide")
st.title("Cari Artikel Berita Indonesia")

if 'selected_category' not in st.session_state:
    st.session_state.selected_category = None
if 'potential_categories' not in st.session_state:
    st.session_state.potential_categories = []
if 'last_query' not in st.session_state:
    st.session_state.last_query = ""

stopwords = load_stopwords()
df_raw = load_data()

if not df_raw.empty and stopwords:
    vectorizer, tfidf_matrix, classifier, df = train_models(df_raw, stopwords)
    query = st.text_input("Masukkan query pencarian:", placeholder="Contoh: pajak mobil baru")

    if query != st.session_state.last_query:
        st.session_state.selected_category = None
        st.session_state.potential_categories = []
        st.session_state.last_query = query

    if query:
        if st.session_state.selected_category:
            st.info(f"Menampilkan hasil untuk kategori: **{st.session_state.selected_category.upper()}**")
            results = search_in_subspace(query, st.session_state.selected_category, df, vectorizer, tfidf_matrix, stopwords)

            if not results.empty:
                feedback_scores = get_feedback_scores()
                results['final_score'] = results.apply(
                    lambda row: row['similarity'] + feedback_scores.get(row['filename'], 0) * FEEDBACK_WEIGHT,
                    axis=1
                )
                results = results.sort_values('final_score', ascending=False).head(10)

                st.subheader(f"Hasil Pencarian Teratas (Top {len(results)})")
                for _, row in results.iterrows():
                    st.markdown("---")
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        st.markdown(f"**{row['filename'].upper()}**")
                        st.write(f"Kategori: {row['category']} | **Skor Akhir: {row['final_score']:.6f}** (Asli: {row['similarity']:.6f})")
                        first_sentence = row['text'].split('.')[0] + '.' if '.' in row['text'] else row['text'][:150] + "..."
                        st.caption(first_sentence)
                        with st.expander("Baca Artikel Lengkap"):
                            st.write(row['text'])
                    with col2:
                        st.write("")
                        if st.button("👍🏼 Relevan", key=f"up_{row['filename']}"):
                            save_feedback(query, row['filename'], "upvote")
                            st.success("Feedback tersimpan!")
                        if st.button("👎🏼 Tidak Relevan", key=f"down_{row['filename']}"):
                            save_feedback(query, row['filename'], "downvote")
                            st.warning("Feedback tersimpan!")
            else:
                st.warning("Tidak ada artikel yang ditemukan di kategori ini.")

        elif not st.session_state.potential_categories:
            st.session_state.potential_categories = recognize_contexts(query, vectorizer, classifier, stopwords)
            if len(st.session_state.potential_categories) == 1:
                st.session_state.selected_category = st.session_state.potential_categories[0]
                st.rerun()
            elif len(st.session_state.potential_categories) == 0:
                st.warning("Tidak ada kategori yang cocok dengan query.")

        if len(st.session_state.potential_categories) > 1 and not st.session_state.selected_category:
            st.subheader("Pilih kategori yang Anda maksud:")
            cols = st.columns(len(st.session_state.potential_categories))
            for i, cat in enumerate(st.session_state.potential_categories):
                with cols[i]:
                    if st.button(cat.upper(), key=f"cat_{cat}"):
                        st.session_state.selected_category = cat
                        st.rerun()
else:
    st.error("Gagal memuat data. Pastikan folder 'News Dataset' tersedia.")