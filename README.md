# Encoder–Decoder RNN Laboratory
### Mission: Hanapin Mo Ang Bit

---

## About

This is a school laboratory activity for our Machine Learning / AI course. The goal is to implement an **Encoder–Decoder RNN (Recurrent Neural Network)** from scratch using only **Python and NumPy** — no deep learning libraries like TensorFlow or PyTorch.

Our group was assigned the **"Mirror Mirror" Protocol (Group 1)**, where the model reads a sequence of digits and outputs the exact reverse.

**Example:**
```
Input:  [4, 1, 9, 3]
Output: [3, 9, 1, 4]
```

---

## How It Works

1. **Encoder** — reads the input digit sequence one token at a time and compresses it into a single *context vector* (its final hidden state)
2. **Decoder** — takes the context vector and generates the reversed sequence one digit at a time
3. **Training** — uses SGD (Stochastic Gradient Descent) with a fixed learning rate of 0.01 over 3,000 epochs

---

## Constraints
- NumPy only (no ML libraries)
- Encoder–Decoder RNN architecture
- SGD optimizer, learning rate = 0.01
- One-hot encoding for all inputs
- Vocabulary size: 10 (digits 0–9)
- Fixed sequence length: 4

---

## Results

| Metric | Value |
|---|---|
| Training Samples | 200 |
| Test Accuracy | 10/10 (100%) |
| Final Avg Loss | 0.0002 |
| Epochs | 3,000 |

### Loss Curve
![Loss Curve](loss_curve.png)

### Hidden-State Heatmap
![Heatmap](hidden_state_heatmap.png)

---

## How to Run

1. Make sure Python and NumPy are installed
```bash
pip install numpy matplotlib
```

2. Run the script
```bash
python mirror_mirror_rnn.py
```

This will train the model, print test results, and save the graphs automatically.
