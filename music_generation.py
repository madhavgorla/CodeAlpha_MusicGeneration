import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import random
import os
import threading
from music21 import stream, note, chord, tempo, instrument, midi

# ─── Markov Chain Music AI ───────────────────────────────────────

# Training data — note sequences (classical/jazz patterns)
TRAINING_SEQUENCES = [
    # Classical patterns
    ['C4','E4','G4','C5','G4','E4','C4','D4','F4','A4','F4','D4'],
    ['A3','C4','E4','A4','E4','C4','A3','B3','D4','G4','D4','B3'],
    ['G3','B3','D4','G4','D4','B3','G3','A3','C4','E4','C4','A3'],
    ['E4','G4','B4','E5','B4','G4','E4','F4','A4','C5','A4','F4'],
    ['C4','D4','E4','F4','G4','A4','B4','C5','B4','A4','G4','F4'],
    ['E4','F4','G4','E4','C4','D4','E4','C4','A3','B3','C4','D4'],
    # Jazz patterns
    ['C4','E4','G4','Bb4','G4','E4','C4','E4','G4','B4','G4','E4'],
    ['D4','F4','A4','C5','A4','F4','D4','F4','A4','C5','E5','C5'],
    ['G3','B3','D4','F4','D4','B3','G3','B3','D4','F#4','D4','B3'],
    ['A3','C4','Eb4','G4','Eb4','C4','A3','C4','E4','G4','E4','C4'],
    ['F4','A4','C5','Eb5','C5','A4','F4','A4','C5','E5','C5','A4'],
    # Pentatonic patterns
    ['C4','D4','E4','G4','A4','G4','E4','D4','C4','E4','G4','A4'],
    ['A3','C4','D4','E4','G4','E4','D4','C4','A3','C4','E4','G4'],
    ['G3','A3','C4','D4','E4','D4','C4','A3','G3','A3','C4','E4'],
]

class MarkovMusicAI:
    def __init__(self):
        self.transition_matrix = {}
        self.order = 2  # 2nd order Markov chain

    def train(self, sequences):
        """Train the Markov chain on note sequences"""
        for seq in sequences:
            for i in range(len(seq) - self.order):
                state = tuple(seq[i:i+self.order])
                next_note = seq[i+self.order]
                if state not in self.transition_matrix:
                    self.transition_matrix[state] = {}
                if next_note not in self.transition_matrix[state]:
                    self.transition_matrix[state][next_note] = 0
                self.transition_matrix[state][next_note] += 1

        # Convert counts to probabilities
        for state in self.transition_matrix:
            total = sum(self.transition_matrix[state].values())
            for next_note in self.transition_matrix[state]:
                self.transition_matrix[state][next_note] /= total

        return len(self.transition_matrix)

    def generate(self, length=32, temperature=1.0):
        """Generate a new music sequence"""
        if not self.transition_matrix:
            return []

        # Start with a random state from training data
        start_state = random.choice(list(self.transition_matrix.keys()))
        sequence    = list(start_state)

        for _ in range(length - self.order):
            state = tuple(sequence[-self.order:])

            if state not in self.transition_matrix:
                # If state not found, pick random known state
                state    = random.choice(list(self.transition_matrix.keys()))
                sequence.extend(list(state))
                continue

            # Apply temperature to probabilities
            probs = self.transition_matrix[state]
            notes = list(probs.keys())
            weights = np.array(list(probs.values()))

            # Temperature scaling
            weights = np.log(weights + 1e-10) / temperature
            weights = np.exp(weights - np.max(weights))
            weights = weights / weights.sum()

            next_note = np.random.choice(notes, p=weights)
            sequence.append(next_note)

        return sequence

# ─── MIDI Creation ───────────────────────────────────────────────
def create_midi(note_sequence, bpm=120, output_file="generated_music.mid"):
    """Convert note sequence to MIDI file"""
    s  = stream.Stream()
    p  = stream.Part()
    t  = tempo.MetronomeMark(number=bpm)
    p.append(t)
    p.append(instrument.Piano())

    durations = [0.5, 0.5, 1.0, 1.0, 0.5, 0.5, 1.0, 0.5]

    for i, note_name in enumerate(note_sequence):
        try:
            duration = durations[i % len(durations)]
            n = note.Note(note_name)
            n.quarterLength = duration
            p.append(n)
        except Exception:
            r = note.Rest()
            r.quarterLength = 0.5
            p.append(r)

    s.append(p)

    mf = midi.translate.streamToMidiFile(s)
    mf.open(output_file, 'wb')
    mf.write()
    mf.close()
    return output_file

# ─── Play MIDI ───────────────────────────────────────────────────
def play_midi(filepath):
    try:
        import pygame
        pygame.mixer.init()
        pygame.mixer.music.load(filepath)
        pygame.mixer.music.play()
        return True
    except Exception as e:
        return False

def stop_midi():
    try:
        import pygame
        pygame.mixer.music.stop()
    except:
        pass

# ─── Train AI ────────────────────────────────────────────────────
ai = MarkovMusicAI()
num_states = ai.train(TRAINING_SEQUENCES)

# ─── Colors ──────────────────────────────────────────────────────
BG     = "#0d1117"
HDR_BG = "#161b22"
CARD   = "#21262d"
PURPLE = "#c084fc"
GREEN  = "#3fb950"
BLUE   = "#58a6ff"
WHITE  = "#f0f6fc"
GRAY   = "#8b949e"
PINK   = "#f778ba"
ORANGE = "#f0a500"

# ─── Main Window ─────────────────────────────────────────────────
root = tk.Tk()
root.title("🎵 Music Generation with AI — CodeAlpha")
root.geometry("750x700")
root.configure(bg=BG)
root.resizable(False, False)

# ─── Header ──────────────────────────────────────────────────────
header = tk.Frame(root, bg=HDR_BG, height=70)
header.pack(fill="x")
header.pack_propagate(False)

tk.Label(header, text="🎵  AI Music Generator",
         font=("Segoe UI", 20, "bold"),
         bg=HDR_BG, fg=PURPLE).pack(side="left", padx=20, pady=15)

tk.Label(header, text="Markov Chain AI  •  CodeAlpha",
         font=("Segoe UI", 10),
         bg=HDR_BG, fg=GRAY).pack(side="right", padx=20)

# ─── AI Stats Card ───────────────────────────────────────────────
stats_frame = tk.Frame(root, bg=BG)
stats_frame.pack(fill="x", padx=20, pady=12)

for title, value, color in [
    ("Training Sequences", str(len(TRAINING_SEQUENCES)), GREEN),
    ("Markov States",      str(num_states),              BLUE),
    ("AI Order",           "2nd Order",                  PURPLE),
    ("Note Patterns",      "Classical + Jazz",           PINK),
]:
    card = tk.Frame(stats_frame, bg=CARD, padx=15, pady=10)
    card.pack(side="left", expand=True, fill="x", padx=5)
    tk.Label(card, text=value, font=("Segoe UI", 16, "bold"),
             bg=CARD, fg=color).pack()
    tk.Label(card, text=title, font=("Segoe UI", 8),
             bg=CARD, fg=GRAY).pack()

tk.Frame(root, bg="#30363d", height=1).pack(fill="x", padx=20, pady=5)

# ─── Controls ────────────────────────────────────────────────────
ctrl_frame = tk.Frame(root, bg=BG)
ctrl_frame.pack(fill="x", padx=20, pady=10)

# Notes length
tk.Label(ctrl_frame, text="🎼 Notes to Generate:",
         font=("Segoe UI", 11, "bold"),
         bg=BG, fg=WHITE).grid(row=0, column=0, sticky="w", pady=8)

notes_var = tk.IntVar(value=32)
notes_scale = tk.Scale(ctrl_frame, from_=16, to=64,
                        orient="horizontal", variable=notes_var,
                        bg=BG, fg=PURPLE, troughcolor=CARD,
                        highlightthickness=0, length=300,
                        font=("Segoe UI", 9))
notes_scale.grid(row=0, column=1, padx=15)

notes_lbl = tk.Label(ctrl_frame, textvariable=notes_var,
                      font=("Segoe UI", 11, "bold"),
                      bg=BG, fg=PURPLE, width=4)
notes_lbl.grid(row=0, column=2)

# BPM
tk.Label(ctrl_frame, text="🥁 Tempo (BPM):",
         font=("Segoe UI", 11, "bold"),
         bg=BG, fg=WHITE).grid(row=1, column=0, sticky="w", pady=8)

bpm_var = tk.IntVar(value=120)
bpm_scale = tk.Scale(ctrl_frame, from_=60, to=200,
                      orient="horizontal", variable=bpm_var,
                      bg=BG, fg=GREEN, troughcolor=CARD,
                      highlightthickness=0, length=300,
                      font=("Segoe UI", 9))
bpm_scale.grid(row=1, column=1, padx=15)

bpm_lbl = tk.Label(ctrl_frame, textvariable=bpm_var,
                    font=("Segoe UI", 11, "bold"),
                    bg=BG, fg=GREEN, width=4)
bpm_lbl.grid(row=1, column=2)

# Temperature
tk.Label(ctrl_frame, text="🌡️ Creativity:",
         font=("Segoe UI", 11, "bold"),
         bg=BG, fg=WHITE).grid(row=2, column=0, sticky="w", pady=8)

temp_var = tk.DoubleVar(value=1.0)
temp_scale = tk.Scale(ctrl_frame, from_=0.5, to=2.0,
                       resolution=0.1,
                       orient="horizontal", variable=temp_var,
                       bg=BG, fg=ORANGE, troughcolor=CARD,
                       highlightthickness=0, length=300,
                       font=("Segoe UI", 9))
temp_scale.grid(row=2, column=1, padx=15)

temp_lbl = tk.Label(ctrl_frame, textvariable=temp_var,
                     font=("Segoe UI", 11, "bold"),
                     bg=BG, fg=ORANGE, width=4)
temp_lbl.grid(row=2, column=2)

tk.Frame(root, bg="#30363d", height=1).pack(fill="x", padx=20, pady=5)

# ─── Generated Notes Display ─────────────────────────────────────
tk.Label(root, text="🎹 Generated Note Sequence:",
         font=("Segoe UI", 11, "bold"),
         bg=BG, fg=WHITE).pack(anchor="w", padx=20, pady=(5,3))

notes_display = tk.Text(root, height=4, width=80,
                         font=("Courier New", 11),
                         bg=CARD, fg=GREEN,
                         relief="flat", padx=10, pady=8,
                         state="disabled",
                         highlightthickness=2,
                         highlightbackground="#30363d",
                         highlightcolor=PURPLE)
notes_display.pack(padx=20, fill="x")

# ─── Status ──────────────────────────────────────────────────────
status_var = tk.StringVar(value="🎵 Ready to generate music!")
status_lbl = tk.Label(root, textvariable=status_var,
                        font=("Segoe UI", 11),
                        bg=BG, fg=GRAY)
status_lbl.pack(pady=8)

# Progress bar
progress = ttk.Progressbar(root, mode='indeterminate', length=400)
progress.pack(pady=4)

# ─── Buttons ─────────────────────────────────────────────────────
btn_frame = tk.Frame(root, bg=BG)
btn_frame.pack(pady=15)

btn_style = {"font": ("Segoe UI", 12, "bold"),
             "relief": "flat", "cursor": "hand2",
             "padx": 20, "pady": 12, "bd": 0}

generated_file = [None]
generated_seq  = [None]

def generate_music():
    def run():
        progress.start(10)
        status_var.set("🧠 AI is composing music...")
        root.update()

        length   = notes_var.get()
        bpm      = bpm_var.get()
        temp     = temp_var.get()

        # Generate sequence
        sequence = ai.generate(length=length, temperature=temp)
        generated_seq[0] = sequence

        # Show notes
        notes_display.config(state="normal")
        notes_display.delete("1.0", tk.END)
        notes_display.insert(tk.END, "  " + "  →  ".join(sequence))
        notes_display.config(state="disabled")

        # Create MIDI
        status_var.set("🎼 Creating MIDI file...")
        root.update()

        filepath = create_midi(sequence, bpm=bpm)
        generated_file[0] = filepath

        progress.stop()
        status_var.set(f"✅ Music generated! {len(sequence)} notes  |  {bpm} BPM  |  Saved: {filepath}")
        status_lbl.config(fg=GREEN)

        play_btn.config(state="normal")
        save_btn.config(state="normal")

    threading.Thread(target=run, daemon=True).start()

def play_music():
    if generated_file[0] and os.path.exists(generated_file[0]):
        status_var.set("🔊 Playing music...")
        status_lbl.config(fg=ORANGE)
        result = play_midi(generated_file[0])
        if result:
            status_var.set("🎵 Playing! Click Stop to stop.")
        else:
            status_var.set("⚠️ Cannot play — open the .mid file in Windows Media Player!")
            status_lbl.config(fg=ORANGE)

def stop_music():
    stop_midi()
    status_var.set("⏹️ Stopped.")
    status_lbl.config(fg=GRAY)

def save_music():
    if generated_file[0]:
        import shutil
        save_path = os.path.join(os.path.expanduser("~"),
                                 "Desktop", "generated_music.mid")
        shutil.copy(generated_file[0], save_path)
        status_var.set(f"💾 Saved to Desktop: generated_music.mid")
        status_lbl.config(fg=GREEN)
        messagebox.showinfo("Saved!",
            f"Music saved to your Desktop!\n\nOpen with Windows Media Player or VLC to listen.")

gen_btn = tk.Button(btn_frame, text="🎵 Generate Music",
                    bg=PURPLE, fg=BG,
                    command=generate_music, **btn_style)
gen_btn.grid(row=0, column=0, padx=8)

play_btn = tk.Button(btn_frame, text="▶ Play",
                     bg=GREEN, fg=BG,
                     command=play_music,
                     state="disabled", **btn_style)
play_btn.grid(row=0, column=1, padx=8)

stop_btn = tk.Button(btn_frame, text="⏹ Stop",
                     bg=ORANGE, fg=BG,
                     command=stop_music, **btn_style)
stop_btn.grid(row=0, column=2, padx=8)

save_btn = tk.Button(btn_frame, text="💾 Save to Desktop",
                     bg=BLUE, fg=BG,
                     command=save_music,
                     state="disabled", **btn_style)
save_btn.grid(row=0, column=3, padx=8)

# ─── Info ────────────────────────────────────────────────────────
info_frame = tk.Frame(root, bg=CARD)
info_frame.pack(fill="x", padx=20, pady=10)

tk.Label(info_frame,
         text="ℹ️  How it works: AI trains on Classical & Jazz note patterns using a 2nd Order Markov Chain.\n"
              "    It learns which notes follow which, then generates new original music based on those patterns.",
         font=("Segoe UI", 9), bg=CARD, fg=GRAY,
         justify="left", padx=10, pady=8).pack(anchor="w")

# ─── Footer ──────────────────────────────────────────────────────
tk.Label(root, text="CodeAlpha AI Internship — Task 3 | Music Generation with AI",
         font=("Segoe UI", 8),
         bg=BG, fg="#45475a").pack(side="bottom", pady=8)

root.mainloop()