from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
)
import torch
import random
import re
from better_profanity import profanity
from pathlib import Path

# --- 1. Initialize Flask App ---
app = Flask(__name__)
CORS(app)

# --- 2. Load the AI Model ---
print("Loading BlenderBot model and tokenizer...")
blender_model_name = "facebook/blenderbot-400M-distill"
blender_tokenizer = AutoTokenizer.from_pretrained(blender_model_name)

if blender_tokenizer.pad_token is None:
    blender_tokenizer.pad_token = blender_tokenizer.eos_token
if blender_tokenizer.eos_token is None:
    blender_tokenizer.eos_token = "<EOS>"

blender_model = AutoModelForCausalLM.from_pretrained(blender_model_name)
print("BlenderBot model loaded successfully.")

# --- Load Hope's fine-tuned emotion model ---
print("Loading Hope's fine-tuned emotion model...")
model_path = Path(__file__).parent / "chat_model"
if not model_path.exists():
    raise FileNotFoundError(f"Model folder not found at {model_path}")

tokenizer = DistilBertTokenizerFast.from_pretrained(str(model_path))
model = DistilBertForSequenceClassification.from_pretrained(str(model_path))

if tokenizer.eos_token is None:
    tokenizer.eos_token = tokenizer.pad_token if tokenizer.pad_token else "<EOS>"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Hope's emotion model loaded successfully.")

profanity.load_censor_words()

# <--- NEW: Map for your trained model's labels ---
# This must match the labels from your train_model.py
# 0 = sad, 1 = anxious, 2 = motivational, 3 = neutral
label_map = {
    0: "sad",
    1: "anxious",
    2: "motivation",
    3: "neutral"
}

# --- 3. Scripted Empathetic Dialogues ---
scripted_variations = {
    "sad": [
        "I'm really sorry you're feeling that way. Do you want to tell me what happened?",
        "That sounds heavy — I'm sorry. Small steps can help: would you like one tiny thing to try right now?",
        "I hear you. It's okay to feel sad. If you'd like, we can try a grounding exercise together.",
    ],
    "lonely": [
        "Feeling alone is so hard. I'm here to listen — what's been on your mind?",
        "I'm sorry you're feeling lonely. Would talking about one small thing help right now?",
        "That must feel heavy. Connecting with someone, even briefly, sometimes helps — want some ideas?",
    ],
    "anxious": [
        "Anxiety can feel overwhelming. Want to try a short breathing trick with me?",
        "That sounds stressful. A small grounding step: name 3 things you can see right now.",
        "I hear you. Would you like a short breathing exercise or a quick distraction?",
    ],
    "depressed": [
        "I'm really sorry you're feeling very low. If you're open to it, a gentle routine step — like a short walk — can sometimes help.",
        "That sounds really hard. If you're able, reaching out to someone you trust could be a calm next step.",
        "I'm listening. If you're feeling stuck, we can break things into tiny, manageable steps together.",
    ],
    "suicidal": [
        "I’m really sorry you’re feeling this way. If you are in immediate danger, please call your local emergency number. "
        "If you're in the US or Canada you can call or text 988. If you're in the UK, call 111. "
        "Please try to reach out to someone right now."
    ],
    "stressed": [
        "You sound really overwhelmed. A short micro-break — 2 minutes of walking or stretching — might help. Want to try that?",
        "I hear you. Would scheduling a tiny, 10-minute task break feel doable right now?",
        "That’s a lot to carry. Breaking tasks into 15-minute chunks often helps — want a quick plan?",
    ],
    "focus_help": [
        "Focus can be so hard. Try the Pomodoro technique: 25 minutes on, 5 off — want a 20 minute timer suggestion?",
        "If concentrating feels impossible, starting with 5 minutes only can reduce friction. Want a tiny step now?",
        "I understand. A short actionable step is to write the single smallest thing you can do, and start there.",
    ],
    "neutral": [
        "I hear you. Want to tell me a bit more about how you’re feeling?",
        "Okay — I’m listening. Would you like to talk about what brought this on, or how it's affecting you?",
    ],
    "small_talk": [
        "I'm here. Tell me a bit more when you're ready.",
        "Totally get that — anything you'd like to chat about, I'm listening.",
        "Thanks for sharing — how's your day been otherwise?",
    ],
    "motivation": [
        "Feeling stuck about goals is so common. Let’s break one goal down into a 5-minute step you can do now — what’s one small thing?",
        "I hear you — sometimes clarity comes from writing one tiny next action. Want me to help you pick one?",
        "That’s tough. Would it help to list one small progress step and celebrate it?",
    ],
    "advice_generic": [
        "I can share some practical steps for that. Could you say more about what you tried so far?",
        "I can suggest a few small actions — are you looking for immediate relief or long-term strategies?",
    ],
}

# --- Keywords for detection ---
scripted_keywords = {
    "sad": ["sad", "unhappy", "crying", "miserable", "down", "feel bad", "feeling low", "hurt", "not good", "not well", "depressing"],
    "lonely": ["lonely", "alone", "isolated", "no one", "no friends"],
    "anxious": ["anxious", "anxiety", "nervous", "worried", "scared", "panic", "panicking"],
    "depressed": ["depressed", "depression", "empty", "hopeless"],
    "suicidal": ["kill myself", "want to die", "end my life", "suicidal", "i cant go on"],
    "stressed": ["stressed", "overwhelmed", "burnt out", "too much", "swamped"],
    "focus_help": ["focus", "concentrate", "can't focus", "cant focus", "hard to focus"],
    "motivation": ["goals", "achieve", "can't achieve", "can't do it", "i can't", "give up", "dejected"],
    "help": ["help", "advice", "what should i", "how do i", "what do i do", "suggest", "recommend"],
}

# --- 4. Conversation Memory ---
chat_history_string = ""
last_bot_intent = None
current_mode = "default"  # can be "default", "grounding", or "reflection"
last_exercise = None

# --- Affirmations ---
positive_affirmations = [
    "yes", "yes sure", "yeah", "yep", "ok", "okay", "sure", "do it", "let's do it", "i will", "i'd like to", "go ahead", "please"
]
negative_affirmations = [
    "no", "nope", "nah", "not now", "maybe later", "don't", "stop", "wait"
]


# --- Helper Functions ---

# <--- NEW: This function USES your trained model ---
def classify_intent(text: str, model, tokenizer):
    """
    Uses the fine-tuned DistilBERT model to classify the intent.
    """
    try:
        # Tokenize the text
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        
        # Get model prediction
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Get the predicted class ID (0, 1, 2, or 3)
        logits = outputs.logits
        predicted_class_id = torch.argmax(logits, dim=1).item()
        
        # Map the ID to the intent string
        return label_map.get(predicted_class_id, "neutral") # Default to neutral if something goes wrong
    except Exception as e:
        print(f"Error during classification: {e}")
        return "neutral" # Fallback on error


# <--- MODIFIED: Renamed this function for clarity ---
def detect_keyword_intent(text: str):
    """
    Detects critical or simple intents using keywords.
    """
    t = text.lower()
    # Critical intent first
    for kw in scripted_keywords["suicidal"]:
        if kw in t:
            return "suicidal"
    # Simple small talk
    if re.fullmatch(r"(hi|hey|hello|ok|okay|thanks|thank you|yeah|yep|nope|hmm|sure)(\.*)?", t.strip()):
        return "small_talk"
    # Other keyword-based intents
    for intent, kws in scripted_keywords.items():
        if any(kw in t for kw in kws):
            return intent
    # Check for generic help questions
    question_words = ["how", "what", "should", "help", "advice", "recommend", "tips", "way", "can i"]
    if any(q in t for q in question_words) or t.endswith("?"):
        return "advice_generic"
    return None


def choose_scripted_response(intent: str):
    if intent in scripted_variations:
        return random.choice(scripted_variations[intent])
    return random.choice(scripted_variations["neutral"])


# --- 6. Routes ---
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    global chat_history_string, last_bot_intent, current_mode, last_exercise
    user_input = request.json.get("message", "").strip()
    if not user_input:
        return jsonify({"response": "Please say something."})
    if profanity.contains_profanity(user_input.lower()):
        return jsonify({"response": "Let's keep our conversation respectful."})

    lower_input = user_input.lower()
    response_text = ""
    intent = None # <--- MODIFIED

    # --- Handle grounding reflection ---
    if current_mode == "reflection":
        response_text = (
            "That’s wonderful 🌱 Sometimes small grounding steps can make a difference. "
            "Would you like to do another short exercise, or talk about what’s been on your mind?"
        )
        current_mode = "default"
        chat_history_string += f"User: {user_input}{tokenizer.eos_token}Hope: {response_text}{tokenizer.eos_token}"
        return jsonify({"response": response_text})

    # --- Handle ongoing grounding exercise ---
    if current_mode == "grounding":
        response_text = (
            "Beautiful — I love that. Sometimes noticing our surroundings helps us return to the present moment. "
            "How are you feeling after doing that — a little calmer, or still heavy?"
        )
        current_mode = "reflection"
        chat_history_string += f"User: {user_input}{tokenizer.eos_token}Hope: {response_text}{tokenizer.eos_token}"
        return jsonify({"response": response_text})

    # --- Affirmation handling ---
    if lower_input in positive_affirmations:
        if last_bot_intent == "sad":
            response_text = "Great 🌼 Let's try a grounding exercise. Name 5 things you can see right now."
            current_mode = "grounding"
            last_exercise = "grounding"
        elif last_bot_intent in ["anxious", "stressed"]:
            response_text = "Alright 🌿 Let's take a deep breath together. Inhale for 4 seconds, hold for 4, exhale for 4. Ready?"
            current_mode = "reflection"
            last_exercise = "breathing"
        else:
            response_text = "Got it 😊 Tell me what’s been on your mind lately?"
    elif lower_input in negative_affirmations:
        response_text = "That’s okay 💛 We can always try later when you feel ready. Want to keep chatting instead?"
    else:
        # --- <--- MODIFIED: THIS IS THE NEW INTENT LOGIC ---
        
        # 1. First, check for keywords (critical, simple, or help-related)
        intent = detect_keyword_intent(user_input)
        
        # 2. If no keywords found, use the AI classifier
        if not intent:
            intent = classify_intent(user_input, model, tokenizer)
            
        # 3. Now, use the intent (from keyword or AI) to get a scripted response
        if intent:
            response_text = choose_scripted_response(intent)
            last_bot_intent = intent
            if intent == "focus_help":
                response_text += " If you'd like, try working for 20 minutes then take a 5-minute break."
            if intent == "motivation":
                response_text += " Want to pick one tiny task to start with?"
        else:
            # --- 4. Generative fallback (BlenderBot) ---
            # This will now be used MUCH less often, only for true neutral chat
            try:
                system_prompt = (
                    "You are Hope, a gentle empathetic mental-health support assistant. "
                    "Be warm, validating, and emotionally coherent across conversation. "
                    "Refer to previous context when possible.\n\n"
                )
                full_input_text = system_prompt + chat_history_string + f"User: {user_input}\nHope:"
                encoding = blender_tokenizer(full_input_text, return_tensors="pt", truncation=True, max_length=256)
                with torch.no_grad():
                    output_ids = blender_model.generate(
                        **encoding,
                        max_new_tokens=120,
                        pad_token_id=blender_tokenizer.eos_token_id,
                        do_sample=True,
                        top_p=0.9,
                        temperature=0.7,
                    )
                decoded_output = blender_tokenizer.decode(output_ids[0], skip_special_tokens=True)
                response_text = decoded_output.split("Hope:")[-1].strip()
                if not response_text:
                    response_text = choose_scripted_response("neutral")
            except Exception as e:
                print(f"Error during generation: {e}")
                response_text = choose_scripted_response("neutral")

    # --- Update chat history ---
    chat_history_string += f"User: {user_input}{tokenizer.eos_token}Hope: {response_text}{tokenizer.eos_token}"
    if chat_history_string.count(tokenizer.eos_token) > 20:
        chat_history_string = tokenizer.eos_token.join(chat_history_string.split(tokenizer.eos_token)[-20:])

    return jsonify({"response": response_text})


@app.route("/clear", methods=["POST"])
def clear_history():
    global chat_history_string, last_bot_intent, current_mode, last_exercise
    chat_history_string = ""
    last_bot_intent = None
    current_mode = "default"
    last_exercise = None
    return jsonify({"status": "success", "message": "Chat history cleared."})


if __name__ == "__main__":
    app.run(debug=True, port=5000)