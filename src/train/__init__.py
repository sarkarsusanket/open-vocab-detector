"""Training code for the EO open-vocabulary detector (OWL-ViT style heads on a frozen CLIP ViT)."""
from src.train.owlvit import (  # noqa: F401
    OwlViTDetector, obb_cost_rows, obb_cost_matrix, quad_iou, canonicalize,
)
from src.train.data import EoMaskDataset, mask_to_box, DEFAULT_STOPLIST, DEFAULT_MAX_COVERAGE  # noqa: F401
from src.train.obb import poly_to_obb3, canonical_rect, obb3_to_4, quad_iou as quad_iou_np  # noqa: F401
from src.train.objdet_aug import ObjDetAugDataset  # noqa: F401
