from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
from threading import Lock
import json
import uuid

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO
import cv2
import numpy as np


# ==================================================
# PlasticSense API
# ==================================================

app = FastAPI(
    title="PlasticSense API",
    description=(
        "AI-Based Plastic Waste Identification, "
        "Plastic-Specific Recycling Workflow and Reward Management System"
    ),
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================================================
# Paths and AI model
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "plasticsense_negative_v1"
    / "weights"
    / "best.pt"
)

DATA_FILE = BASE_DIR / "plasticsense_data.json"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"PlasticSense model not found: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

# Load the frontal-face detector once at startup rather than once per frame.
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
FACE_GUARD_AVAILABLE = not face_cascade.empty()


def detect_face_boxes(image):
    """Detect frontal faces in a PIL RGB image; boxes use x1,y1,x2,y2."""
    if not FACE_GUARD_AVAILABLE:
        return []
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
    )
    return [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h in faces]


def detection_overlaps_face(bbox, face_boxes, overlap_threshold=0.20):
    """Return True when the detection center is inside a face or >=20% overlaps it."""
    x1, y1, x2, y2 = map(float, bbox)
    detection_area = max(1.0, (x2 - x1) * (y2 - y1))
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    for fx1, fy1, fx2, fy2 in face_boxes:
        if fx1 <= center_x <= fx2 and fy1 <= center_y <= fy2:
            return True
        ix1, iy1 = max(x1, fx1), max(y1, fy1)
        ix2, iy2 = min(x2, fx2), min(y2, fy2)
        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if intersection / detection_area >= overlap_threshold:
            return True
    return False


# ==================================================
# Configurable demo reward settings
# ==================================================

REDEMPTION_THRESHOLD = 2000
POINTS_PER_RUPEE = 50

# Example demo rates: points per gram.
# These are demonstration values, not real market prices.
POINTS_PER_GRAM = {
    "PET": 1.0,
    "HDPE": 1.2,
    "PVC": 0.2,
    "LDPE": 0.8,
    "PP": 1.0,
    "PS": 0.2,
    "OTHER": 0.0,
}

MECHANICAL_CLASSES = {"PET", "HDPE", "LDPE", "PP"}
SPECIAL_ASSESSMENT_CLASSES = {"PVC", "PS"}


# ==================================================
# Plastic-specific recycling process recommendations
# ==================================================
# These are recommended process stages for the software demo.
# They do not mean the physical recycling operations have occurred.

PLASTIC_PROCESS_INFO = {
    "PET": {
        "process_name": "PET bottle recycling",
        "recycling_route": "Mechanical recycling",
        "suggested_stages": [
            "Sort PET by type and colour",
            "Remove caps, labels and contaminants",
            "Wash and dry",
            "Shred into PET flakes",
            "Melt and extrude",
            "Cool and pelletize",
        ],
        "output": "Recycled PET flakes or pellets",
        "process_note": (
            "Food-grade reuse requires additional processing and quality controls."
        ),
    },
    "HDPE": {
        "process_name": "HDPE rigid-plastic recycling",
        "recycling_route": "Mechanical recycling",
        "suggested_stages": [
            "Sort HDPE items",
            "Remove caps, labels and contaminants",
            "Wash and dry",
            "Shred into flakes",
            "Melt and extrude",
            "Cool and pelletize",
        ],
        "output": "Recycled HDPE pellets",
        "process_note": (
            "The final use depends on material quality and contamination."
        ),
    },
    "LDPE": {
        "process_name": "LDPE film or flexible-plastic recycling",
        "recycling_route": "Mechanical recycling",
        "suggested_stages": [
            "Separate films from rigid plastics",
            "Remove dirt and contaminants",
            "Wash and dry thoroughly",
            "Shred or granulate",
            "Melt and extrude",
            "Cool and pelletize",
        ],
        "output": "Recycled LDPE pellets",
        "process_note": (
            "Dirty or multilayer films may need a different recycling route."
        ),
    },
    "PP": {
        "process_name": "Polypropylene recycling",
        "recycling_route": "Mechanical recycling",
        "suggested_stages": [
            "Sort and inspect PP",
            "Remove labels and contaminants",
            "Wash and dry",
            "Shred into flakes",
            "Melt and extrude",
            "Cool and pelletize",
        ],
        "output": "Recycled PP pellets",
        "process_note": (
            "The final use depends on material quality and intended application."
        ),
    },
    "PVC": {
        "process_name": "PVC-specific assessment",
        "recycling_route": "Specialized recycling assessment required",
        "suggested_stages": [
            "Isolate PVC from mixed plastics",
            "Identify additives and contamination",
            "Check acceptance at a suitable PVC recycling facility",
            "Follow the facility-approved recycling process",
        ],
        "output": "To be determined by the recycling facility",
        "process_note": (
            "Do not send PVC through an ordinary mixed-plastic melting line. "
            "Heating PVC can release hazardous substances if poorly controlled."
        ),
    },
    "PS": {
        "process_name": "Polystyrene recycling assessment",
        "recycling_route": "Specialized recycling assessment required",
        "suggested_stages": [
            "Identify rigid PS or expanded foam",
            "Remove contaminants",
            "Check acceptance at a suitable recycling facility",
            "Follow the facility-approved recycling route",
        ],
        "output": "Depends on the accepted PS recycling route",
        "process_note": (
            "Some PS streams can be mechanically recycled where suitable facilities accept them."
        ),
    },
    "OTHER": {
        "process_name": "Unclassified material",
        "recycling_route": "Material assessment required",
        "suggested_stages": [
            "Inspect the material",
            "Identify its composition",
            "Determine a suitable recycling route",
        ],
        "output": "Not determined",
        "process_note": (
            "Do not assign a recycling process until the material is identified."
        ),
    },
}


# ==================================================
# Local JSON storage
# ==================================================

data_lock = Lock()


def current_time():
    return datetime.now(timezone.utc).isoformat()


def load_data():
    if not DATA_FILE.exists():
        return {"deposits": [], "redemptions": []}

    try:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))

        if not isinstance(data, dict):
            raise ValueError("Invalid data structure")

        data.setdefault("deposits", [])
        data.setdefault("redemptions", [])
        return data

    except (json.JSONDecodeError, OSError, ValueError):
        raise HTTPException(
            status_code=500,
            detail=(
                "Could not read PlasticSense data. "
                "Check plasticsense_data.json."
            ),
        )


def save_data(data):
    temporary_file = DATA_FILE.with_suffix(".tmp")
    temporary_file.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )
    temporary_file.replace(DATA_FILE)


def get_wallet_summary(data):
    total_earned = sum(
        deposit["points_credited"] for deposit in data["deposits"]
    )

    total_redeemed = sum(
        redemption["points_used"]
        for redemption in data["redemptions"]
        if redemption["status"] == "approved_demo"
    )

    balance = total_earned - total_redeemed

    return {
        "points_earned": total_earned,
        "points_redeemed": total_redeemed,
        "points_balance": balance,
        "redemption_threshold": REDEMPTION_THRESHOLD,
        "points_per_rupee": POINTS_PER_RUPEE,
        "balance_value_rupees": round(balance / POINTS_PER_RUPEE, 2),
        "redemption_eligible": balance >= REDEMPTION_THRESHOLD,
    }


def get_process_info(plastic_type):
    """Return the recycling recommendation for a plastic class."""
    return PLASTIC_PROCESS_INFO.get(
        plastic_type,
        PLASTIC_PROCESS_INFO["OTHER"],
    )


def determine_route(plastic_type):
    return get_process_info(plastic_type)["recycling_route"]


def determine_stages(plastic_type):
    return get_process_info(plastic_type)["suggested_stages"].copy()


# ==================================================
# Request models
# ==================================================

class DepositRequest(BaseModel):
    plastic_type: str
    weight_grams: float = Field(gt=0, le=100000)
    confidence_percent: float = Field(ge=0, le=100)


class ProcessingRequest(BaseModel):
    verified: bool = False


class RedemptionRequest(BaseModel):
    points: int = Field(ge=REDEMPTION_THRESHOLD)


# ==================================================
# Home and health endpoints
# ==================================================

@app.get("/")
def home():
    return {
        "project": "PlasticSense",
        "status": "running",
        "version": "2.1.0",
        "features": [
            "AI plastic detection",
            "Plastic-specific recycling process recommendations",
            "Simulated processing workflow",
            "Reward points",
            "Wallet and redemption requests",
        ],
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": MODEL_PATH.name,
        "storage": "local JSON",
    }


@app.get("/config")
def get_config():
    return {
        "redemption_threshold_points": REDEMPTION_THRESHOLD,
        "points_per_rupee": POINTS_PER_RUPEE,
        "points_per_gram_demo": POINTS_PER_GRAM,
        "plastic_process_info": PLASTIC_PROCESS_INFO,
        "processing_mode": "simulated software workflow",
        "note": (
            "Demo reward rates are configurable examples. "
            "No real payments or physical processing are performed."
        ),
    }


# ==================================================
# AI plastic detection
# ==================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    allowed_types = {"image/jpeg", "image/png", "image/webp"}

    try:
        if file.content_type not in allowed_types:
            raise HTTPException(
                status_code=415,
                detail="Upload a JPG, PNG, or WebP image.",
            )

        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="The uploaded image is empty.",
            )

        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image must be smaller than 10 MB.",
            )

        try:
            image = Image.open(BytesIO(contents)).convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise HTTPException(
                status_code=400,
                detail="Could not read the image. Upload a valid image.",
            )

        # A higher threshold reduces weak guesses. This alone cannot guarantee
        # correct classification; the model should also be trained with negative
        # examples (faces, hands, clothing, background) that have no plastic labels.
        results = model.predict(
            source=image,
            imgsz=416,
            conf=0.45,
            verbose=False,
        )

        detections = []
        image_width, image_height = image.size

        # Filter model predictions that overlap a detected frontal face.
        face_boxes = detect_face_boxes(image)

        rejected_face_detections = 0
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                plastic_type = str(model.names[class_id]).upper()
                confidence = float(box.conf[0])
                raw_bbox = [float(value) for value in box.xyxy[0].tolist()]
                if detection_overlaps_face(raw_bbox, face_boxes):
                    rejected_face_detections += 1
                    continue

                # Only accept categories supported by the PlasticSense model.
                if plastic_type not in POINTS_PER_GRAM:
                    continue

                process_info = get_process_info(plastic_type)
                bbox = [round(value, 2) for value in raw_bbox]

                detections.append({
                    "plastic_type": plastic_type,
                    "confidence": round(confidence, 4),
                    "confidence_percent": round(confidence * 100, 2),
                    "bbox": bbox,
                    "recycling_route": process_info["recycling_route"],
                    "process_name": process_info["process_name"],
                    "suggested_stages": process_info["suggested_stages"].copy(),
                    "output": process_info["output"],
                    "process_note": process_info["process_note"],
                    "demo_points_per_gram": POINTS_PER_GRAM.get(
                        plastic_type, 0
                    ),
                })

        return {
            "project": "PlasticSense",
            "filename": file.filename,
            "image_width": image_width,
            "image_height": image_height,
            "count": len(detections),
            "detections": detections,
            "face_guard_active": FACE_GUARD_AVAILABLE,
            "face_detected": bool(face_boxes),
            "face_overlapping_detections_filtered": rejected_face_detections,
            "message": (
                "Plastic detected. Verify the item before recording a deposit."
                if detections
                else (
                    "Face detected, but no valid plastic item was detected. Show a plastic item clearly."
                    if face_boxes or rejected_face_detections
                    else "No plastic detected. Show one plastic item clearly and try again."
                )
            ),
            "note": (
                "AI predictions are estimates. OpenCV frontal-face filtering is used "
                "when available to reduce face-as-plastic false positives, but it can "
                "miss side profiles and other non-plastic objects. Verify the material. "
                "Suggested stages are "
                "recommendations and do not confirm physical processing."
            ),
        }

    finally:
        await file.close()


# ==================================================
# Create a deposit
# ==================================================

@app.post("/deposits")
def create_deposit(request: DepositRequest):
    plastic_type = request.plastic_type.strip().upper()

    if plastic_type not in POINTS_PER_GRAM:
        raise HTTPException(
            status_code=400,
            detail="Unknown plastic category.",
        )

    if plastic_type == "OTHER":
        raise HTTPException(
            status_code=400,
            detail=(
                "OTHER requires material assessment "
                "before a reward can be calculated."
            ),
        )

    # Award points in 0.5-point increments, with a minimum of 0.5
    # points for each eligible deposit. Points are credited only after
    # the simulated processing workflow is completed.
    raw_points = request.weight_grams * POINTS_PER_GRAM[plastic_type]
    estimated_points = max(0.5, round(raw_points * 2) / 2)
    process_info = get_process_info(plastic_type)

    deposit = {
        "id": str(uuid.uuid4()),
        "plastic_type": plastic_type,
        "weight_grams": request.weight_grams,
        "weight_source": "manual_estimate_sensor_planned",
        "weight_is_verified": False,
        "confidence_percent": request.confidence_percent,
        "recycling_route": process_info["recycling_route"],
        "process_name": process_info["process_name"],
        "processing_stages": process_info["suggested_stages"].copy(),
        "process_output": process_info["output"],
        "process_note": process_info["process_note"],
        "completed_stages": [],
        "points_estimate": estimated_points,
        "rupee_value_estimate": round(estimated_points / POINTS_PER_RUPEE, 2),
        "points_credited": 0,
        "status": "awaiting_processing",
        "processing_mode": "simulated",
        "created_at": current_time(),
        "processed_at": None,
    }

    with data_lock:
        data = load_data()
        data["deposits"].append(deposit)
        save_data(data)

    return {
        "deposit": deposit,
        "message": (
            "Deposit recorded using an unverified manual weight estimate. "
            "Points remain provisional until simulated processing is verified."
        ),
    }


# ==================================================
# Deposit history
# ==================================================

@app.get("/deposits")
def list_deposits():
    with data_lock:
        data = load_data()
        return {
            "deposits": data["deposits"],
            "count": len(data["deposits"]),
        }


# ==================================================
# Simulated processing verification
# ==================================================

@app.post("/deposits/{deposit_id}/process")
def complete_processing(deposit_id: str, request: ProcessingRequest):
    if not request.verified:
        raise HTTPException(
            status_code=400,
            detail=(
                "Set verified=true to confirm the simulated "
                "processing workflow for this demo."
            ),
        )

    with data_lock:
        data = load_data()

        deposit = next(
            (item for item in data["deposits"] if item["id"] == deposit_id),
            None,
        )

        if deposit is None:
            raise HTTPException(
                status_code=404,
                detail="Deposit not found.",
            )

        if deposit["status"] == "processed_verified":
            return {
                "deposit": deposit,
                "wallet": get_wallet_summary(data),
                "message": "Points were already credited.",
            }

        deposit["completed_stages"] = deposit["processing_stages"].copy()
        deposit["status"] = "processed_verified"
        deposit["processed_at"] = current_time()
        deposit["points_credited"] = deposit["points_estimate"]

        save_data(data)

        return {
            "deposit": deposit,
            "wallet": get_wallet_summary(data),
            "message": "Demo workflow completed; eligible points credited.",
            "note": (
                "This is simulated software verification. "
                "It does not establish that physical recycling occurred."
            ),
        }


# ==================================================
# Wallet
# ==================================================

@app.get("/wallet")
def get_wallet():
    with data_lock:
        data = load_data()
        return {
            **get_wallet_summary(data),
            "redemptions": data["redemptions"],
        }


# ==================================================
# Redemption requests
# ==================================================

@app.post("/redeem")
def request_redemption(request: RedemptionRequest):
    if request.points % POINTS_PER_RUPEE != 0:
        raise HTTPException(
            status_code=400,
            detail="Requested points must be a multiple of 50.",
        )

    with data_lock:
        data = load_data()
        wallet = get_wallet_summary(data)

        if wallet["points_balance"] < REDEMPTION_THRESHOLD:
            raise HTTPException(
                status_code=400,
                detail="You need at least 2000 points to redeem.",
            )

        if request.points > wallet["points_balance"]:
            raise HTTPException(
                status_code=400,
                detail="Insufficient points balance.",
            )

        redemption = {
            "id": str(uuid.uuid4()),
            "points_used": request.points,
            "amount_rupees": round(
                request.points / POINTS_PER_RUPEE, 2
            ),
            "status": "pending_demo",
            "created_at": current_time(),
            "note": (
                "Demo redemption request only. "
                "No real payment is made."
            ),
        }

        data["redemptions"].append(redemption)
        save_data(data)

        return {
            "redemption": redemption,
            "wallet": get_wallet_summary(data),
            "message": "Redemption request recorded for the demo.",
        }


# ==================================================
# Demo redemption review
# ==================================================

@app.post("/redeem/{redemption_id}/approve-demo")
def approve_demo_redemption(redemption_id: str):
    """
    Demonstration endpoint only.
    This is not secure admin authorization for production.
    """
    with data_lock:
        data = load_data()

        redemption = next(
            (
                item for item in data["redemptions"]
                if item["id"] == redemption_id
            ),
            None,
        )

        if redemption is None:
            raise HTTPException(
                status_code=404,
                detail="Redemption request not found.",
            )

        if redemption["status"] != "pending_demo":
            raise HTTPException(
                status_code=400,
                detail="This request is not pending.",
            )

        wallet = get_wallet_summary(data)

        if wallet["points_balance"] < redemption["points_used"]:
            raise HTTPException(
                status_code=400,
                detail="Insufficient points for this request.",
            )

        redemption["status"] = "approved_demo"
        redemption["reviewed_at"] = current_time()
        save_data(data)

        return {
            "redemption": redemption,
            "wallet": get_wallet_summary(data),
            "message": (
                "Demo request approved and points deducted. "
                "No real money was transferred."
            ),
        }


# ==================================================
# Redemption history
# ==================================================

@app.get("/redemptions")
def list_redemptions():
    with data_lock:
        data = load_data()
        return {
            "redemptions": data["redemptions"],
            "count": len(data["redemptions"]),
        }
