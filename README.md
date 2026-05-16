# 🐭 MABe Challenge — Social Action Recognition in Mice

AI-powered mouse behavior recognition system using Deep Learning, Computer Vision, and Flask.

---

## 📌 Project Overview

The MABe (Mouse Action Benchmark) Challenge is a machine learning benchmark focused on recognizing social behaviors between interacting mice using pose keypoint trajectories.

This project automatically classifies mouse behavior frame-by-frame in real time using a hybrid BiLSTM + Temporal CNN model.

Supported behaviors:

- ⚔️ Attack
- 🔍 Investigation
- 🐭 Mount
- 💤 Other

---

## 🚀 Features

- Real-time mouse behavior prediction
- Flask REST API backend
- Interactive HTML/CSS/JavaScript frontend
- Drag & drop video upload
- Video URL support
- Live skeleton overlay visualization
- Frame-by-frame prediction timeline
- Behavior probability bars
- Event logging system
- Real-time streaming using Server-Sent Events (SSE)

---

## 🧠 Model Architecture

Hybrid Deep Learning Architecture:

- Bidirectional LSTM
- Multi-scale Temporal CNN
- Dense Classification Layers

### Why BiLSTM?

Behavior depends on temporal motion patterns.  
The model analyzes sequences of 128 frames to understand movement over time.

### Why Multi-scale CNN?

Different kernel sizes capture:

- Short rapid attacks
- Medium movement patterns
- Long investigation sequences

---

## 📊 Dataset

Dataset Used:

### CalMS21 — California Mouse Social Dataset 2021

Dataset contains:

- 507,738 labeled frames
- 70+ video sequences
- 7 body keypoints per mouse
- 4 behavior classes

### Keypoints

Each mouse contains:

- Nose
- Left Ear
- Right Ear
- Neck
- Left Hip
- Right Hip
- Tail Base

Official Dataset:

https://data.caltech.edu/records/s0vdx-0k302

---

## ⚙️ Feature Engineering

The system extracts 83 handcrafted features including:

- Inter-mouse distances
- Nose-to-nose distances
- Velocity and acceleration
- Heading angles
- Body posture features
- Pairwise keypoint distances

---

## 🏗️ Tech Stack

### Backend

- Python
- Flask
- OpenCV
- PyTorch
- NumPy
- SciPy
- scikit-learn

### Frontend

- HTML5
- CSS3
- Vanilla JavaScript
- Canvas API
- Server-Sent Events (SSE)

---

## 📈 Results

Validation Results:

- ✅ Accuracy: 88%
- ✅ Weighted F1 Score: 0.88

### Per-class Performance

| Behavior | F1 Score |
|----------|----------|
| Attack | 0.65 |
| Investigation | 0.82 |
| Mount | 0.73 |
| Other | 0.93 |

<img width="2056" height="658" alt="mabe_results" src="https://github.com/user-attachments/assets/52a7dc6f-9186-4fcd-a0e2-e6ac990e9eb3" />

---

## 🖥️ Web Application

The web application allows users to:

- Upload mouse videos
- Analyze behaviors in real time
- View live predictions
- Track behavior distribution
- Visualize skeleton tracking
- Monitor event logs

---

## 📂 Project Structure

```bash
├── app.py
├── mabe_solution.py
├── mabe_train.py
├── feature_scaler.pkl
├── templates/
│   └── index.html
├── static/
├── requirements.txt
└── README.md
```

---

## 📸 Performance
<img width="1176" height="936" alt="confusion_matrix" src="https://github.com/user-attachments/assets/02c42088-b0cb-4f8f-9ffe-0e22017b7bf9" />



---

## 🔮 Future Improvements

- Transformer-based temporal models
- Real MARS pose estimation integration
- Real-time webcam support
- New behavior discovery
- Multi-animal interaction analysis

---

## 👨‍💻 Team Members

- Priyanka Vasant Mohan
- Aditya Sanjay Londhe
- Kalyani Yadav Daine
- Aarya Avinash Chavan


Guided By:

Prof. Sandip Shivarkar

Department of Computer Engineering  
Sanjivani College of Engineering, Kopargaon

---

## 📚 References

- CalMS21 Dataset
- PyTorch Documentation
- OpenCV Documentation
- scikit-learn Documentation
- NumPy Documentation

Research Papers:

- Sun et al., “The Multi-Agent Behavior Dataset,” NeurIPS 2021
- Mathis et al., “DeepLabCut,” Nature Neuroscience 2018

---

## ⭐ Acknowledgement

Special thanks to:

- Caltech Research Dataset Repository
- MABe Challenge Organizers
- Sanjivani College of Engineering

---

## 📄 License

This project is developed for academic and research purposes.
