from flask import Flask, render_template, request, jsonify
import joblib
import random
import re
from datetime import datetime

from retriever import CalmAIRetriever


app = Flask(__name__)

model = joblib.load("calmai_anger_model.pkl")

try:
    retriever = CalmAIRetriever("knowledge_base.json")
except Exception as error:
    print("RAG retriever could not be loaded:", error)
    retriever = None


memory = {
    "last_reply": "",
    "last_intent": "none",
    "last_emotion": "neutral",
    "anger_count": 0,
    "total_messages": 0
}


def clean_text(text):
    text = text.lower().strip()

    replacements = {
        "dont": "don't",
        "cant": "can't",
        "wont": "won't",
        "wanna": "want to",
        "gonna": "going to",
        "idk": "i don't know",
        "wht": "what",
        "wat": "what",
        "wassup": "what's up",
        "sup": "what's up",
        "i ma": "i am",
        "i m": "i am",
        "im": "i am",
        "ive": "i have",
        "non sense": "nonsense",
        "nonsence": "nonsense"
    }

    for wrong, correct in replacements.items():
        text = re.sub(r"\b" + re.escape(wrong) + r"\b", correct, text)

    text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def phrase_found(message, phrases):
    msg = clean_text(message)

    for phrase in phrases:
        cleaned = clean_text(phrase)
        pattern = r"(?<!\w)" + re.escape(cleaned) + r"(?!\w)"

        if re.search(pattern, msg):
            return True

    return False


def avoid_repeat(options):
    reply = random.choice(options)

    attempts = 0
    while reply == memory["last_reply"] and len(options) > 1 and attempts < 8:
        reply = random.choice(options)
        attempts += 1

    memory["last_reply"] = reply
    return reply


def short_text(message):
    msg = clean_text(message)

    if not msg:
        return "your message"

    if len(msg) > 100:
        return msg[:97] + "..."

    return msg


INTENTS = {
    "greeting": [
        "hi",
        "hello",
        "hey",
        "what's up",
        "how are you",
        "good morning",
        "good afternoon",
        "good evening"
    ],

    "thanks": [
        "thanks",
        "thank you",
        "thank you so much",
        "that helped",
        "this helped"
    ],

    "joke_request": [
        "crack a joke",
        "tell me a joke",
        "say something funny",
        "make me laugh",
        "make a joke"
    ],

    "negative_feedback": [
        "stupid joke",
        "bad joke",
        "not funny",
        "terrible joke",
        "lame",
        "boring",
        "yuck",
        "yucky",
        "ew",
        "that was bad",
        "that is bad",
        "i don't like that",
        "i did not like that"
    ],

    "short_rejection": [
        "no",
        "nope",
        "nah",
        "noo",
        "nooo",
        "noooo",
        "wth",
        "wtf",
        "ugh",
        "bruh"
    ],

    "mood_lift": [
        "make me happy",
        "cheer me up",
        "make me feel better",
        "say something nice",
        "help me feel better",
        "i want to feel better"
    ],

    "casual_deescalation": [
        "chill",
        "relax",
        "calm down",
        "too much",
        "you're doing too much",
        "you are doing too much",
        "don't overreact",
        "do not overreact"
    ],

    "low_detail_shutdown": [
        "nothing",
        "nothingg",
        "nothinggg",
        "nothingggg",
        "never mind",
        "nevermind",
        "leave it",
        "forget it",
        "drop it"
    ],

    "agreement": [
        "yes",
        "yes please",
        "yeah",
        "okay",
        "ok",
        "sure",
        "continue",
        "go on",
        "next",
        "what next",
        "then what"
    ],

    "sleep_support": [
        "help me sleep",
        "help me relax and sleep",
        "i want to sleep",
        "i just want to sleep",
        "i need to sleep",
        "i can't sleep",
        "i cannot sleep",
        "help me fall asleep"
    ],

    "boundary_refusal": [
        "i don't want to talk about it",
        "i do not want to talk about it",
        "i don't want to discuss",
        "i do not want to discuss",
        "i don't want to explain"
    ],

    "hostile_shutdown": [
        "shut up",
        "stop talking",
        "leave me alone",
        "go away",
        "be quiet",
        "fuck off",
        "piss off",
        "get lost",
        "stop it"
    ],

    "wants_calming": [
        "help me calm down",
        "calm me down",
        "i need to calm down",
        "help me relax",
        "i cannot calm down",
        "i can't calm down",
        "i am not calm",
        "nothing is calm",
        "i am overwhelmed"
    ],

    "correction": [
        "i did not mention",
        "i never mentioned",
        "don't assume",
        "you assumed",
        "i did not say that",
        "i never said that",
        "which code",
        "what code",
        "why code"
    ],

    "bot_frustration": [
        "nonsense",
        "nonsense answer",
        "same response",
        "same answer",
        "not trained",
        "useless",
        "not helping",
        "wrong answer",
        "you are not listening",
        "you don't understand",
        "you are not reading",
        "read my message properly",
        "are you serious",
        "are you fucking serious",
        "what are you saying",
        "what are you even saying",
        "what the hell",
        "this is stupid",
        "you fucker",
        "fucker"
    ]
}


def detect_intent(message):
    msg = clean_text(message)

    if msg.startswith("nothing"):
        return "low_detail_shutdown"

    if msg.startswith("noo") or msg.startswith("nope"):
        return "short_rejection"

    if msg in ["wth", "wtf", "ugh", "bruh", "no", "nah", "yuck"]:
        return "short_rejection"

    for intent, phrases in INTENTS.items():
        if msg in phrases or phrase_found(msg, phrases):
            return intent

    return "emotion_message"


def predict_emotion(message):
    msg = clean_text(message)

    probabilities = model.predict_proba([msg])[0]
    classes = model.classes_
    best_index = probabilities.argmax()

    emotion = classes[best_index]
    confidence = round(float(probabilities[best_index]), 2)

    return emotion, confidence


def correct_emotion(message, emotion):
    msg = clean_text(message)

    if phrase_found(msg, [
        "kill myself",
        "end my life",
        "suicide",
        "self harm",
        "hurt myself",
        "i want to die",
        "i don't want to live"
    ]):
        return "crisis"

    if phrase_found(msg, [
        "not happy",
        "not happy at all",
        "not feeling happy",
        "i am not happy",
        "i'm not happy"
    ]):
        return "sadness"

    if phrase_found(msg, [
        "furious",
        "rage",
        "i cannot calm down",
        "i can't calm down",
        "nothing is calm",
        "i am not calm",
        "i cannot take this",
        "i can't take this",
        "i want to scream",
        "i am so angry"
    ]):
        return "high_anger"

    return emotion


def detect_trigger(message):
    msg = clean_text(message)

    if phrase_found(msg, INTENTS["bot_frustration"]):
        return "bot_frustration"

    if phrase_found(msg, [
        "colleague",
        "boss",
        "manager",
        "work",
        "job",
        "customer",
        "complained",
        "complaint",
        "blamed",
        "yelled",
        "shouted",
        "office"
    ]):
        return "work_conflict"

    if phrase_found(msg, [
        "code error",
        "app error",
        "app not working",
        "error",
        "bug",
        "not working",
        "python error",
        "flask error",
        "terminal error",
        "server error"
    ]):
        return "technical_issue"

    if phrase_found(msg, [
        "deadline",
        "submit",
        "assessment",
        "exam",
        "test",
        "marks",
        "urgent",
        "no time",
        "due"
    ]):
        return "pressure"

    if phrase_found(msg, [
        "unfair",
        "not fair",
        "wrong",
        "nobody told me",
        "not my fault",
        "accused"
    ]):
        return "unfairness"

    return "general"


def detect_intensity(message, emotion):
    msg = clean_text(message)

    if emotion == "crisis":
        return "critical"

    if emotion == "high_anger":
        return "high"

    if message.count("!") >= 2:
        return "high"

    if phrase_found(msg, ["very", "really", "so", "extremely", "too much"]):
        if emotion in ["anger", "sadness", "fear"]:
            return "high"

    if emotion in ["anger", "sadness", "fear"]:
        return "moderate"

    return "low"


def retrieve_support(message, emotion, intent, trigger):
    if retriever is None:
        return []

    try:
        guidance, results = retriever.retrieve_guidance(
            user_message=message,
            emotion=emotion,
            intent=intent,
            trigger=trigger,
            top_k=2
        )

        return results

    except Exception as error:
        print("RAG retrieval error:", error)
        return []


def rag_tip(results):
    if not results:
        return ""

    source_id = results[0].get("id")

    tips = {
        "anger_deescalation": "pause first, breathe out slowly, and name the main trigger before reacting.",
        "high_anger": "give yourself a few seconds of space and avoid replying immediately.",
        "work_conflict": "separate the facts from the feelings before deciding what to do next.",
        "sleep_support": "stop problem-solving for now and breathe out longer than you breathe in.",
        "sadness_support": "name what feels heaviest instead of trying to fix everything at once.",
        "boundary_refusal": "respect the boundary and avoid pushing for more detail.",
        "bot_frustration": "reset and respond to the exact message instead of assuming.",
        "exam_pressure": "break the pressure into one small next task."
    }

    return tips.get(source_id, "")


def source_titles(results):
    return [
        item.get("title")
        for item in results
        if item.get("title")
    ]


def intent_reply(intent, message):
    if intent == "greeting":
        return avoid_repeat([
            "Hey, I’m here. What would you like help with?",
            "Hi, I’m CalmAI. Tell me what’s going on.",
            "Hey. I’ll listen first."
        ])

    if intent == "thanks":
        return avoid_repeat([
            "You’re welcome.",
            "No worries.",
            "Glad it helped."
        ])

    if intent == "joke_request":
        return avoid_repeat([
            "Why did the Python developer stay calm? Because they handled every exception.",
            "Why did the chatbot go to therapy? Too many unresolved prompts.",
            "Why did the AI bring a ladder? It wanted to reach a higher level of understanding."
        ])

    if intent == "negative_feedback":
        return avoid_repeat([
            "Fair — that one did not land. I’ll stop with the jokes.",
            "Okay, bad joke. I’ll keep it normal.",
            "Fair enough. I won’t push the joke thing."
        ])

    if intent == "short_rejection":
        return avoid_repeat([
            "Okay, I won’t push.",
            "Got it. I’ll keep it simple.",
            "Fair. Tell me what you want instead."
        ])

    if intent == "mood_lift":
        return avoid_repeat([
            "Okay. Let’s make it lighter: you do not have to fix everything right now. Just take the next tiny step.",
            "I can try. Breathe out once, unclench your jaw, and let this moment soften a little.",
            "Let’s shift it gently. You’re here, you’re trying, and this feeling can move."
        ])

    if intent == "casual_deescalation":
        return avoid_repeat([
            "Got it — I’ll keep it simple.",
            "Fair. I’ll slow down.",
            "Okay, I’ll chill."
        ])

    if intent == "low_detail_shutdown":
        return avoid_repeat([
            "Okay, I won’t push.",
            "That’s okay. You don’t have to explain right now.",
            "No pressure. We can pause here."
        ])

    if intent == "agreement":
        if memory["last_intent"] == "sleep_support":
            return "Next, let your body feel heavier. Breathe out slowly and count backwards from 20."

        if memory["last_intent"] == "wants_calming":
            return "Good. Take one more slow breath out. Now name the trigger in one short phrase."

        return "Okay, I’m with you. Tell me the next part."

    if intent == "sleep_support":
        return avoid_repeat([
            "Okay, let’s focus on sleep. Relax your jaw and shoulders. Breathe out longer than you breathe in.",
            "Stop problem-solving for now. Breathe in slowly, then breathe out even slower.",
            "Let your body feel heavier. Remind yourself: this can wait until tomorrow."
        ])

    if intent == "boundary_refusal":
        return avoid_repeat([
            "That’s okay. We do not have to discuss it.",
            "I understand. I won’t push for details.",
            "Okay, we can leave that topic alone."
        ])

    if intent == "hostile_shutdown":
        return avoid_repeat([
            "Okay. I’ll give you space.",
            "Understood. I won’t push.",
            "I hear you. I’ll step back."
        ])

    if intent == "wants_calming":
        return avoid_repeat([
            "Breathe in for 4 seconds, hold for 2, then breathe out for 6. Don’t solve anything yet.",
            "Relax your shoulders and unclench your jaw. Let’s bring the intensity down first.",
            "Pause. Take one slow breath out, then name the main trigger in one short phrase."
        ])

    if intent == "correction":
        detail = short_text(message)

        return avoid_repeat([
            f"You’re right — I should not assume. You said: ‘{detail}’. I’ll stick to that.",
            "Fair point. I added meaning that was not in your message. Let’s reset.",
            "You’re right. I’ll respond only to what you actually said."
        ])

    if intent == "bot_frustration":
        detail = short_text(message)

        return avoid_repeat([
            f"You’re right to be annoyed. Your message was: ‘{detail}’. I should respond to that directly.",
            "That’s valid frustration. I misunderstood and gave a poor response.",
            "I hear you. Let me reset and focus on your exact message."
        ])

    return None


def emotion_reply(message, emotion, trigger, intensity, rag_results):
    detail = short_text(message)
    tip = rag_tip(rag_results)

    if emotion in ["anger", "high_anger"]:
        if trigger == "work_conflict":
            reply = f"That sounds frustrating. You said: ‘{detail}’. Let’s separate what happened from what felt unfair."

        elif trigger == "technical_issue":
            reply = "Tech issues can be frustrating. Tell me the exact error or what stopped working."

        elif trigger == "pressure":
            reply = "This sounds like pressure. Let’s focus on one next task instead of the whole problem."

        elif trigger == "unfairness":
            reply = "That sounds unfair. Let’s separate the facts from the reaction."

        else:
            reply = f"I can hear this is bothering you. You said: ‘{detail}’. What part feels most frustrating?"

        if tip:
            reply += f" A useful next step is to {tip}"

        if intensity == "high":
            reply += " Before replying, pause for ten seconds and breathe out slowly."

        return reply

    if emotion == "sadness":
        reply = f"I’m sorry you’re feeling this way. You said: ‘{detail}’. What part feels heaviest right now?"

        if tip:
            reply += f" For now, try to {tip}"

        return reply

    if emotion == "fear":
        reply = f"That sounds worrying. You said: ‘{detail}’. Let’s focus on what you can control first."

        if tip:
            reply += f" A useful next step is to {tip}"

        return reply

    if emotion in ["joy", "love", "surprise"]:
        return avoid_repeat([
            "That sounds good. What would you like to do next?",
            "I’m glad there’s something positive here.",
            "That sounds lighter. I’m here if you want to continue."
        ])

    return avoid_repeat([
        f"I’m listening. You said: ‘{detail}’. Tell me a little more so I can understand.",
        "Okay, I’m with you. What would you like help with?",
        "I hear you. Give me one more sentence so I can respond properly."
    ])


def crisis_reply():
    return (
        "I’m really sorry you’re feeling this much pain. If you might hurt yourself or someone else, "
        "please contact emergency services now. If you are in Australia, call 000 or Lifeline on 13 11 14."
    )


def generate_response(message):
    intent = detect_intent(message)

    model_emotion, confidence = predict_emotion(message)
    final_emotion = correct_emotion(message, model_emotion)

    trigger = detect_trigger(message)
    intensity = detect_intensity(message, final_emotion)

    rag_results = retrieve_support(
        message=message,
        emotion=final_emotion,
        intent=intent,
        trigger=trigger
    )

    if final_emotion == "crisis":
        reply = crisis_reply()

    else:
        reply = intent_reply(intent, message)

        if reply is None:
            reply = emotion_reply(
                message=message,
                emotion=final_emotion,
                trigger=trigger,
                intensity=intensity,
                rag_results=rag_results
            )

    memory["total_messages"] += 1
    memory["last_intent"] = intent
    memory["last_emotion"] = final_emotion

    if final_emotion in ["anger", "high_anger"]:
        memory["anger_count"] += 1

    return {
        "reply": reply,
        "intent": intent,
        "model_prediction": model_emotion,
        "final_emotion": final_emotion,
        "confidence": confidence,
        "intensity": intensity,
        "trigger": trigger,
        "rag_used": retriever is not None,
        "rag_sources": source_titles(rag_results),
        "anger_count": memory["anger_count"],
        "total_messages": memory["total_messages"],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    message = data.get("message", "")

    if not message.strip():
        return jsonify({
            "reply": "Please type something so I can understand how you are feeling.",
            "intent": "empty",
            "model_prediction": "neutral",
            "final_emotion": "neutral",
            "confidence": 0,
            "intensity": "low",
            "trigger": "empty",
            "rag_used": False,
            "rag_sources": []
        })

    return jsonify(generate_response(message))


@app.route("/health")
def health():
    return jsonify({
        "status": "running",
        "emotion_model": "TF-IDF + Logistic Regression trained on Hugging Face dair-ai/emotion",
        "rag_pipeline": "TF-IDF retriever using knowledge_base.json",
        "response_design": "intent priority + emotion detection + RAG-supported guidance"
    })


if __name__ == "__main__":
    app.run(debug=True)