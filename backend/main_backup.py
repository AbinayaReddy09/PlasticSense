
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


# ============================================================
# PLASTICSENSE API
# ============================================================

app = FastAPI(
    title="PlasticSense API",
    description=(
        "AI-Based Plastic Waste Identification, "
        "Plastic-Specific Recycling Workflow and Reward Management System"
    ),
    version="2.3.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# PATHS AND AI MODEL
# ============================================================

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
    raise FileNotFoundError(
        f"PlasticSense model not found: {MODEL_PATH}"
    )

model = YOLO(str(MODEL_PATH))


# ============================================================
# MATERIAL PRICING AND REWARD CONFIGURATION
# ============================================================

REDEMPTION_THRESHOLD = 2000
POINTS_PER_RUPEE = 50

# Illustrative demo prices in rupees per kilogram.
# These are not verified market quotations.
MATERIAL_PRICE_PER_KG = {
    "PET": 25.0,
    "HDPE": 35.0,
    "LDPE": 20.0,
    "PP": 25.0,
    "PVC": 10.0,
    "PS": 8.0,
    "OTHER": 0.0,
}

# Percentage of estimated material value offered as a reward.
REWARD_SHARE_PERCENT = {
    "PET": 20.0,
    "HDPE": 20.0,
    "LDPE": 15.0,
    "PP": 15.0,
    "PVC": 5.0,
    "PS": 5.0,
    "OTHER": 0.0,
}


# ============================================================
# PLASTIC-SPECIFIC RECYCLING WORKFLOWS
# ============================================================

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
            "Food-grade reuse requires additional processing "
            "and quality controls."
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
            "Final use depends on material quality and contamination."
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
            "Dirty or multilayer films may require a different route."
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
            "Final use depends on material quality and intended application."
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
        "output": "Determined by the recycling facility",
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
            "Some PS streams can be mechanically recycled where "
            "suitable facilities accept them."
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


# ============================================================
# LOCAL JSON STORAGE
# ============================================================

data_lock = Lock()


def current_time():
    return datetime.now(timezone.utc).isoformat()


def load_data():
    if not DATA_FILE.exists():
        return {
            "deposits": [],
            "redemptions": [],
        }

    try:
        data = json.loads(
            DATA_FILE.read_text(encoding="utf-8")
        )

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
        float(deposit.get("points_credited", 0))
        for deposit in data["deposits"]
    )

    total_redeemed = sum(
        float(redemption.get("points_used", 0))
        for redemption in data["redemptions"]
        if redemption.get("status") == "approved_demo"
    )

    balance = round(total_earned - total_redeemed, 2)

    return {
        "points_earned": round(total_earned, 2),
        "points_redeemed": round(total_redeemed, 2),
        "points_balance": balance,
        "redemption_threshold": REDEMPTION_THRESHOLD,
        "points_per_rupee": POINTS_PER_RUPEE,
        "balance_value_rupees": round(
            balance / POINTS_PER_RUPEE, 2
        ),
        "redemption_eligible": (
            balance >= REDEMPTION_THRESHOLD
        ),
    }


def get_process_info(plastic_type):
    return PLASTIC_PROCESS_INFO.get(
        plastic_type,
        PLASTIC_PROCESS_INFO["OTHER"],
    )


def determine_route(plastic_type):
    return get_process_info(plastic_type)["recycling_route"]


def determine_stages(plastic_type):
    return get_process_info(plastic_type)["suggested_stages"].copy()


# ============================================================
# REQUEST MODELS
# ============================================================

class DepositRequest(BaseModel):
    plastic_type: str
    weight_grams: float = Field(gt=0, le=100000)
    confidence_percent: float = Field(ge=0, le=100)


class ProcessingRequest(BaseModel):
    verified: bool = False


class RedemptionRequest(BaseModel):
    points: int = Field(ge=REDEMPTION_THRESHOLD)


# ============================================================
# HOME, HEALTH AND CONFIGURATION
# ============================================================

@app.get("/")
def home():
    return {
        "project": "PlasticSense",
        "status": "running",
        "version": "2.3.0",
        "features": [
            "AI plastic detection with bounding boxes",
            "Plastic-specific recycling recommendations",
            "Estimated material value by plastic type",
            "Separate user reward calculation",
            "Simulated processing verification",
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
        "material_price_per_kg": MATERIAL_PRICE_PER_KG,
        "reward_share_percent": REWARD_SHARE_PERCENT,
        "plastic_process_info": PLASTIC_PROCESS_INFO,
        "processing_mode": "simulated software workflow",
        "note": (
            "Material prices and reward percentages are configurable "
            "demo estimates, not verified market quotations. "
            "No real payments or physical processing are performed."
        ),
    }


# ============================================================
# AI PLASTIC DETECTION WITH BOUNDING BOXES
# ============================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp",
    }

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
            image = Image.open(
                BytesIO(contents)
            ).convert("RGB")

        except (UnidentifiedImageError, OSError):
            raise HTTPException(
                status_code=400,
                detail="Could not read the image. Upload a valid image.",
            )

        image_width, image_height = image.size

        results = model.predict(
            source=image,
            imgsz=416,
            conf=0.35,
            verbose=False,
        )

        detections = []

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                plastic_type = str(
                    model.names[class_id]
                ).upper()

                confidence = float(box.conf[0])
                process_info = get_process_info(plastic_type)

                detections.append({
                    "plastic_type": plastic_type,
                    "confidence": round(confidence, 4),
                    "confidence_percent": round(
                        confidence * 100, 2
                    ),
                    # Original image pixel coordinates: x1, y1, x2, y2
                    "bbox": [
                        round(float(value), 2)
                        for value in box.xyxy[0].tolist()
                    ],
                    "recycling_route": process_info["recycling_route"],
                    "process_name": process_info["process_name"],
                    "suggested_stages": (
                        process_info["suggested_stages"].copy()
                    ),
                    "output": process_info["output"],
                    "process_note": process_info["process_note"],
                    "estimated_price_per_kg": (
                        MATERIAL_PRICE_PER_KG.get(
                            plastic_type, 0.0
                        )
                    ),
                    "reward_share_percent": (
                        REWARD_SHARE_PERCENT.get(
                            plastic_type, 0.0
                        )
                    ),
                })

        detections.sort(
            key=lambda item: item["confidence"],
            reverse=True,
        )

        return {
            "project": "PlasticSense",
            "filename": file.filename,
            "count": len(detections),
            "image_width": image_width,
            "image_height": image_height,
            "detections": detections,
            "message": (
                "Plastic detected."
                if detections
                else "No plastic detected. Try another image."
            ),
            "note": (
                "AI predictions are estimates. Verify the material "
                "before recycling. Suggested stages describe a "
                "recommended route; they do not confirm physical processing."
            ),
        }

    finally:
        await file.close()


# ============================================================
# CREATE A DEPOSIT AND CALCULATE MATERIAL VALUE AND REWARD
# ============================================================

@app.post("/deposits")
def create_deposit(request: DepositRequest):
    plastic_type = request.plastic_type.strip().upper()

    if plastic_type not in MATERIAL_PRICE_PER_KG:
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

    # 1. Estimate material value using the configured price per kg.
    price_per_kg = MATERIAL_PRICE_PER_KG[plastic_type]

    material_value = (
        request.weight_grams / 1000.0
    ) * price_per_kg

    material_value = round(material_value, 4)

    # 2. Calculate the user's reward separately.
    reward_share = REWARD_SHARE_PERCENT[plastic_type]

    reward_rupees = round(
        material_value * reward_share / 100.0,
        4,
    )

    # 3. Convert the reward to points.
    # No artificial minimum points are applied.
    estimated_points = round(
        reward_rupees * POINTS_PER_RUPEE,
        2,
    )

    process_info = get_process_info(plastic_type)

    deposit = {
        "id": str(uuid.uuid4()),
        "plastic_type": plastic_type,
        "weight_grams": request.weight_grams,
        "confidence_percent": request.confidence_percent,

        "material_price_per_kg": price_per_kg,
        "estimated_material_value_rupees": material_value,
        "reward_share_percent": reward_share,
        "reward_estimate_rupees": reward_rupees,
        "points_estimate": estimated_points,
        "points_credited": 0,

        "recycling_route": process_info["recycling_route"],
        "process_name": process_info["process_name"],
        "processing_stages": (
            process_info["suggested_stages"].copy()
        ),
        "process_output": process_info["output"],
        "process_note": process_info["process_note"],

        "completed_stages": [],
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
            "Deposit recorded. Reward points remain provisional "
            "until simulated processing is verified."
        ),
        "note": (
            "Material value and reward are demo estimates. "
            "This is not a real recycler quotation or payment."
        ),
    }


# ============================================================
# DEPOSIT HISTORY
# ============================================================

@app.get("/deposits")
def list_deposits():
    with data_lock:
        data = load_data()

        return {
            "deposits": data["deposits"],
            "count": len(data["deposits"]),
        }


# ============================================================
# SIMULATED PROCESSING VERIFICATION
# ============================================================

@app.post("/deposits/{deposit_id}/process")
def complete_processing(
    deposit_id: str,
    request: ProcessingRequest,
):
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
            (
                item for item in data["deposits"]
                if item["id"] == deposit_id
            ),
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

        deposit["completed_stages"] = (
            deposit["processing_stages"].copy()
        )

        deposit["status"] = "processed_verified"
        deposit["processed_at"] = current_time()
        deposit["points_credited"] = deposit["points_estimate"]

        save_data(data)

        return {
            "deposit": deposit,
            "wallet": get_wallet_summary(data),
            "message": (
                "Demo workflow completed; estimated reward points credited."
            ),
            "note": (
                "This is simulated software verification. "
                "It does not establish that physical recycling occurred."
            ),
        }


# ============================================================
# WALLET
# ============================================================

@app.get("/wallet")
def get_wallet():
    with data_lock:
        data = load_data()

        return {
            **get_wallet_summary(data),
            "redemptions": data["redemptions"],
        }


# ============================================================
# REDEMPTION REQUESTS
# ============================================================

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
                request.points / POINTS_PER_RUPEE,
                2,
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


# ============================================================
# DEMO REDEMPTION APPROVAL
# ============================================================

@app.post("/redeem/{redemption_id}/approve-demo")
def approve_demo_redemption(redemption_id: str):
    """
    Demo-only approval endpoint.
    It does not provide secure administrator authorization.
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


# ============================================================
# REDEMPTION HISTORY
# ============================================================

@app.get("/redemptions")
def list_redemptions():
    with data_lock:
        data = load_data()

        return {
            "redemptions": data["redemptions"],
            "count": len(data["redemptions"]),
        }
