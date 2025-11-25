from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel
from .db import SessionLocal, init_db
from .models import Product, Inventory
from .ml import load_model, predict_product_demand, retrain_background
import datetime

router = APIRouter()

# ensure DB exists
init_db()

class IngestItem(BaseModel):
    product_sku: str
    date: str  # YYYY-MM-DD
    units_sold: int
    stock_level: int

class PredictRequest(BaseModel):
    product_sku: str
    days: int = 14

@router.post("/ingest")
def ingest(item: IngestItem):
    session = SessionLocal()
    try:
        # find product
        product = session.query(Product).filter_by(sku=item.product_sku).first()
        if not product:
            product = Product(sku=item.product_sku, name=item.product_sku)
            session.add(product)
            session.commit()
        inv = Inventory(product_id=product.id,
                        date=datetime.date.fromisoformat(item.date),
                        units_sold=item.units_sold,
                        stock_level=item.stock_level)
        session.add(inv)
        session.commit()
        return {"status": "ok"}
    except Exception as e:
        session.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()

@router.post("/predict")
def predict(req: PredictRequest):
    # load model (or fail if not present)
    model = load_model()
    if model is None:
        raise HTTPException(status_code=404, detail="Model not trained yet")
    y_pred = predict_product_demand(req.product_sku, req.days)
    return {"sku": req.product_sku, "predictions": y_pred}

@router.post("/retrain")
def retrain(background_tasks: BackgroundTasks):
    # run retrain in background and return immediately
    background_tasks.add_task(retrain_background)
    return {"status": "retraining_started"}