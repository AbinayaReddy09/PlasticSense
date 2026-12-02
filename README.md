# PlasticSense: AI-Based Recycling Decision Logic for Routing Waste into Mechanical and Chemical Processing Pathways with Digital Weighing and Incentive Mechanism

An end-to-end smart plastic recycling kiosk prototype that integrates **YOLO11s** computer vision, rule-based recycling pathway decision logic, **ESP32** automated sorting, digital load-cell weighing, and **FastAPI + SQLite** reward traceability.

---

## Project Overview

Mixed plastic waste degrades recycling efficiency because different polymer resins require distinct processing pathways. **PlasticSense** automates waste segregation at the point of collection using a low-cost kiosk prototype (built under ₹2,000):

1. **Detection & Capture:** An IR proximity sensor detects deposited items and triggers a webcam to capture an image.
2. **6-Class Polymer Identification:** A **YOLO11s** computer vision model classifies the plastic into one of six resin codes (**PET, HDPE, LDPE, PVC, PP, PS**) with a confidence score.
3. **Digital Weighing:** A 1 kg Load Cell paired with an HX711 amplifier measures the exact weight of the deposited item.
4. **Recycling Pathway Decision Logic:** Evaluates classification confidence, weight validity, and polymer compatibility—assigning clean thermoplastics toward **Mechanical Recycling** while flagging specialist or hazardous polymers (such as **PVC** and **PS**) or low-confidence detections for isolation/review.
5. **Automated Sorting:** An **ESP32** microcontroller actuates an **SG90 servo motor** flap to route items into **Bin A (Accepted)** or **Bin B (Rejected / Manual Review)**.
6. **Incentive & Traceability Ledger:** Calculates weight-based user rewards (`Accepted Weight (kg) × Rate per kg`) and logs full transaction and batch records in **SQLite**.

---

## Tech Stack

* **Computer Vision / AI:** YOLO11s (Ultralytics), OpenCV, Python
* **Backend & Database:** FastAPI, Uvicorn, SQLite
* **Frontend:** HTML5, CSS3, JavaScript
* **Embedded Hardware:** ESP32, IR Proximity Sensor, 1 kg Load Cell + HX711, SG90 Servo Motor, USB Webcam

---

## Repository Structure

```text
PlasticSense/
├── backend/              # FastAPI server, decision engine, and hardware serial interface
├── frontend/             # Web portal for plastic identification, rates, and user rewards
├── evaluation/           # Model validation metrics, F1/PR curves, and confusion matrices
├── diagnostics/          # Sample inference diagnostics
├── prepare_dataset.py    # Dataset preprocessing and formatting script
└── plasticsense_data.json
