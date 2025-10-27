# 🧠 AI-Powered Web Applications: Vocalyzer & Hope

This repository contains two distinct **AI-powered web applications** submitted as part of our project.

---

## 🎙️ Vocalyzer  
**(Inside the `Vocalyzer/` folder)**  
A high-fidelity, real-time **Text-to-Speech (TTS)** application powered by the **Gemini TTS API**.

---

## 🌿 Hope  
**(Inside the `Hope/` folder)**  
An empathetic **AI mental health companion** built with a **hybrid intent system (Python/Flask + Transformers)**.

---

## 📑 Table of Contents
1. [Project 1: Vocalyzer 🎙️](#-project-1-Vocalyzer)
   - [Overview](#overview)
   - [Technology Stack](#technology-stack)
   - [How to Run](#how-to-run)
2. [Project 2: Hope 🌿](#-project-2-hope)
   - [Overview](#overview-1)
   - [The Hybrid Intent System](#the-hybrid-intent-system)
   - [Technology Stack](#technology-stack-1)
   - [How to Run](#how-to-run-1)
3. [Repository Structure](#-repository-structure)
4. [Credits](#-credits)

---

# 🎙️ Project 1: Vocalyzer

<p align="center">
  <img src="Vocalyzer/src/static/logo.png" alt="Vocalyzer Logo" width="150">
</p>

**Vocalyzer** is a web-based utility that converts written text into natural, human-sounding speech.  
It leverages the **Gemini TTS API** to provide a range of voices and styles, processing raw audio data directly in the browser for instant playback.

---

### 🧩 Overview

- **Real-time TTS** — Converts text into audio instantly.  
- **Voice & Style Control** — Choose from multiple voices or styles (e.g., *“Say in a cheerful voice…”*).  
- **Multi-Speaker Mode** — Generates conversational audio from scripts.  
- **Accessible Design** — Aids users with visual or reading impairments.

---

### ⚙️ Technology Stack

| Component | Technology |
|------------|-------------|
| **Frontend** | HTML5, CSS3, JavaScript (ES6+) |
| **Core AI Model** | Gemini TTS API (`gemini-2.5-flash-preview-tts`) |
| **Audio Processing** | Client-side JS for Base64 decoding → PCM → WAV Blob |

---

### 🚀 How to Run

1. **Locate the file:**  
Vocalyzer/src/templates/index.html

2. **Run in browser:**  
Open the file in any modern browser.  
The app is fully client-side — no backend setup required.

---

# 🌿 Project 2: Hope

<p align="center">
<img src="Hope/src/static/logo.png" alt="Hope Logo" width="150">
</p>

**Hope** is an empathetic AI chatbot designed to provide a safe, anonymous, and non-judgmental space for emotional expression.  
It serves as a gentle, always-available companion that offers validation, coping strategies, and mindful exercises.

---

### 🧩 Overview

- **Empathetic Intent Recognition** — Understands emotions such as sadness, anxiety, and stress.  
- **Actionable Support** — Suggests breathing, grounding, or focus techniques (e.g., Pomodoro).  
- **Safe & Robust** — Includes profanity filters and a “safety net” for critical cases (e.g., suicidal ideation).  
- **Conversational AI** — Maintains natural flow using generative fallback models.

---

### 🧠 The Hybrid Intent System

The **core backend logic** of *Hope* ensures accuracy and emotional sensitivity, overcoming the typical “not feeling good = joy” issue found in general-purpose models.

#### Step 1: 🔍 Keyword Safety Net
Checks user input for critical or corrective phrases:
- **Critical Phrases:** (e.g., “suicidal”) → Provides crisis helplines.  
- **Model-Failure Phrases:** (e.g., “not feeling too good”) → Forces correct emotional mapping.  
- **Negations:** (e.g., “I am not angry”) → Ensures neutral tone.

#### Step 2: 🤖 AI Classifier
If no keyword is matched:
- Input is passed to a fine-tuned **DistilBert** model on the `dair-ai/emotion` dataset to identify emotional intent.

#### Step 3: 💬 Generative Fallback
If the classifier returns *neutral*:
- Input is processed by **BlenderBot-400M-Distill** to generate a coherent, compassionate reply.

This **hybrid pipeline** merges the safety of rule-based systems with the fluidity of AI-driven conversation.

---

### ⚙️ Technology Stack

| Component | Technology |
|------------|-------------|
| **Backend** | Flask (Python) |
| **Core Models** | `DistilBertForSequenceClassification`, `AutoModelForCausalLM` (BlenderBot) |
| **ML/Data** | PyTorch, Datasets |
| **Frontend** | HTML5, CSS3, JavaScript (fetch API) |

---

### 🚀 How to Run

#### 1️⃣ Backend Setup (Terminal)
```bash
# Navigate to the Hope project directory
cd Hope/

# Create a virtual environment
python -m venv .venv

# Activate the environment
# On macOS/Linux:
source .venv/bin/activate
# On Windows:
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the Flask backend server
python src/app.py

```
🖥️ Once running, the backend will be available at http://localhost:5000/.

### 🌐 2️⃣ Frontend Setup (Browser)

Open the following file in your web browser:
Hope/src/templates/index.html


> ⚠️ **Important:**  
> Ensure the Flask backend is already running before opening the HTML file.  
> Some browsers may block `fetch` API calls for local files. If that happens, serve the file locally using Python:

```bash
# From the Hope/src/templates directory
python -m http.server
```
Then visit http://localhost:8000 in your browser while the backend runs at http://localhost:5000.

# Repository Structure
```
Project-E.M.O.T.E/
│
├── Vocalyzer/
│   ├── src/
│   │   ├── static/
│   │   │   └── logo.png
│   │   └── templates/
│   │       └── index.html
│
├── Hope/
│   ├── src/
│   │   ├── static/
│   │   │   └── logo.png
│   │   └── templates/
│   │       └── index.html
│   ├── requirements.txt
│
└── README.md   ← (This file)
```
