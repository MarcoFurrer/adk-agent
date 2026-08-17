from pydantic import BaseModel, computed_field, Field
from typing import Optional


class RequestedItem(BaseModel):
    position_number: Optional[str] = None
    description: str
    material: Optional[str] = None
    specification: Optional[str] = None   # e.g. "NSi/Sicht", "GKB 12.5mm"
    quantity: float
    unit: str
    quality_requirements: Optional[str] = None


class PriceRequest(BaseModel):
    title: Optional[str] = None
    items: list[RequestedItem]


class SupplierItem(BaseModel):
    supplier_description: str             # raw text from offer
    matched_to: str                       # description of matched RequestedItem
    quantity: float
    unit: str
    unit_price: float
    total_price: float
    quantity_matches: bool = True
    quality_matches: bool = True
    deviation_note: Optional[str] = None


class SupplierOffer(BaseModel):
    supplier_name: str
    items: list[SupplierItem]
    transport_cost: float = 0.0
    payment_conditions: Optional[str] = None
    delivery_time: Optional[str] = None
    missing_positions: list[str] = Field(default_factory=list)

    @computed_field
    @property
    def total_price(self) -> float:
        return sum(i.total_price for i in self.items) + self.transport_cost
