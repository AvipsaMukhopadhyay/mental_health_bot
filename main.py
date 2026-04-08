import pandas as pd
import random
import re
import json
from collections import deque
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# -------------------------
# PARAMETERS
# -------------------------
epsilon = 0.2
alpha = 0.1

# -------------------------
# TEXT CLEANING
# -------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_csv("dataset generalised.csv")
df.columns = df.columns.str.strip()
df['Text'] = df['Text'].apply(clean_text)
df['Label'] = df['Label'].str.strip().str.lower()
df = df.dropna()

print("Dataset Loaded ✅\n")
print(df['Label'].value_counts())

# -------------------------
# TRAIN MODEL
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df['Text'], df['Label'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    max_features=5000,
    stop_words='english'
)

X_train_vec = vectorizer.fit_transform(X_train)

model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train_vec, y_train)

# -------------------------
# EVALUATION
# -------------------------
X_test_vec = vectorizer.transform(X_test)
y_pred = model.predict(X_test_vec)

print("\nModel Performance:\n")
print(classification_report(y_test, y_pred))

# -------------------------
# RESPONSE SYSTEM
# -------------------------
responses = {
    "stress": [
        "Try breaking your tasks into smaller steps.",
        "Take a short break and prioritize what matters."
    ],
    "anxiety": [
        "Take a deep breath. You're going to be okay.",
        "Focus on what you can control right now."
    ],
    "depression": [
        "I'm really sorry you're feeling this way.",
        "You matter. Want to talk more about it?"
    ],
    "loneliness": [
        "That sounds really isolating. I'm here with you.",
        "Feeling disconnected can be really hard. Want to share more?"
    ],
    "burnout": [
        "It sounds like you're exhausted. Try to rest and take things slowly.",
        "You’ve been doing a lot. It’s okay to pause and recharge."
    ],
    "neutral": [
        "Glad you're doing okay!",
        "Tell me more about your day."
    ]
}

# -------------------------
# EMOTIONAL SUPPORT LAYER
# -------------------------
emotional_support = {
    "stress": [
        "That sounds really overwhelming.",
        "You’re handling a lot right now.",
        "It’s okay to feel pressured sometimes."
    ],
    "anxiety": [
        "That must feel really unsettling.",
        "I can see why that would make you anxious.",
        "You're not alone in feeling this way."
    ],
    "depression": [
        "That sounds really heavy to carry.",
        "I'm really sorry you're feeling this way.",
        "That must be really difficult for you."
    ],
    "loneliness": [
        "That sounds really isolating.",
        "Feeling disconnected can be really hard.",
        "I understand how lonely that can feel."
    ],
    "burnout": [
        "You seem really drained.",
        "That sounds exhausting.",
        "You’ve been pushing yourself a lot."
    ],
    "neutral": [
        "Thanks for sharing that.",
        "I’m here with you.",
        "Got it."
    ]
}

# -------------------------
# LOAD Q-TABLE
# -------------------------
try:
    with open("q_table.json", "r") as f:
        q_table = json.load(f)
except:
    q_table = {}

# -------------------------
# LOAD MEMORY
# -------------------------
try:
    with open("memory.json", "r") as f:
        memory = json.load(f)
except:
    memory = {"history": [], "emotion_count": {}}

recent_emotions = deque(maxlen=5)

# -------------------------
# CHATBOT LOOP
# -------------------------
print("\n💬 Mental Health Chatbot (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Bot: Take care! 💙")
        break

    cleaned_input = clean_text(user_input)

    # Predict emotion
    vec = vectorizer.transform([cleaned_input])
    emotion = model.predict(vec)[0]

    # -------------------------
    # MEMORY UPDATE
    # -------------------------
    recent_emotions.append(emotion)
    memory["history"].append(emotion)

    if emotion not in memory["emotion_count"]:
        memory["emotion_count"][emotion] = 0

    memory["emotion_count"][emotion] += 1

    # Debug (you can remove later)
    print("DEBUG → Recent:", list(recent_emotions))
    print("DEBUG → Counts:", memory["emotion_count"])

    dominant_emotion = max(memory["emotion_count"], key=memory["emotion_count"].get)

    # -------------------------
    # RL SETUP
    # -------------------------
    options = responses.get(emotion, ["I'm here to listen."])

    if emotion not in q_table:
        q_table[emotion] = {resp: 0.0 for resp in options}

    for resp in options:
        if resp not in q_table[emotion]:
            q_table[emotion][resp] = 0.0

    # Clip values
    for resp in q_table[emotion]:
        q_table[emotion][resp] = max(-5, min(5, q_table[emotion][resp]))

    # Epsilon-greedy
    if random.uniform(0,1) < epsilon:
        reply = random.choice(options)
    else:
        reply = max(q_table[emotion], key=q_table[emotion].get)

    # -------------------------
    # EMOTIONAL INTELLIGENCE
    # -------------------------
    support_line = random.choice(emotional_support.get(emotion, ["I understand."]))

    # Repeated emotion detection
    if len(recent_emotions) >= 3 and len(set(recent_emotions)) == 1:
        print("Bot: I’ve noticed this feeling coming up repeatedly.")
        print("Bot:", support_line)
        print("Bot: Do you want to talk more about what might be causing it?")

    # Dominant emotion insight
    if emotion == dominant_emotion:
        print("Bot: This seems to be affecting you quite a bit.")

    # Final response
    print(f"Bot: {support_line}")
    print(f"Bot ({emotion}): {reply}")

    # -------------------------
    # FEEDBACK (RL)
    # -------------------------
    feedback = input("Was this helpful? (y/n): ")
    reward = 1 if feedback == 'y' else -1

    old_value = q_table[emotion][reply]
    q_table[emotion][reply] = old_value + alpha * (reward - old_value)

    # -------------------------
    # SAVE
    # -------------------------
    with open("q_table.json", "w") as f:
        json.dump(q_table, f, indent=4)

    with open("memory.json", "w") as f:
        json.dump(memory, f, indent=4)