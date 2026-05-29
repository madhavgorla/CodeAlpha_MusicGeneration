# 🎵 Music Generation with AI

### CodeAlpha AI Internship — Task 3

## 📌 Description
An AI Music Generator that uses a 2nd Order Markov Chain
to learn music patterns and generate original compositions.

## ✨ Features
- Trains on Classical and Jazz note sequences
- 2nd Order Markov Chain AI model
- Adjustable Notes, BPM and Creativity
- Generates original MIDI music
- Play, Stop and Save to Desktop
- Beautiful dark UI

## 🛠️ Tech Stack
- Python 3.13
- Tkinter (UI)
- music21 (MIDI generation)
- pygame (MIDI playback)
- NumPy (AI probability calculations)

## 📁 Project Files

| File | Description |
|------|-------------|
| `music_generation.py` | Main Python script with AI model |
| `generated_music.mid` | Sample generated MIDI output |
| `img.png` | Screenshot of the app |
| `README.md` | Project documentation |

## ⚙️ How It Works
1. AI trains on 14 Classical and Jazz note sequences
2. Builds a 2nd Order Markov Chain transition matrix
3. Learns which notes follow which patterns
4. Generates new original note sequences
5. Converts sequences to MIDI using music21
6. Plays back using pygame

## ▶️ How to Run
```bash
pip install music21 numpy pygame
python music_generation.py
```

## 🎵 Controls
- Notes slider — how many notes to generate
- BPM slider — music speed
- Creativity slider — how random the AI is
- Generate — create new music
- Play — listen to it
- Save — save MIDI to Desktop

## 📸 Screenshot
![img.png](img.png)

## 👨‍💻 Author
Madhav Gorla — CodeAlpha AI Internship