"""Export Grounding DINO tiny with the fixed classification prompt to ONNX (gd.onnx for recon/hd_segment.py).

Needs torch, transformers and onnx (development only, not part of the program). Usage: python export_gd_onnx.py gd.onnx
"""
import sys, time, torch
import transformers.models.grounding_dino.modeling_grounding_dino as G
from transformers import AutoModelForZeroShotObjectDetection
m = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny", revision="a2bb814dd30d776dcf7e30523b00659f4f141c71").eval()
IDS = [101, 2311, 1012, 4412, 1012, 2160, 1012, 2346, 1012, 14271, 1012, 5581, 2843, 1012, 11996, 1012, 2598, 1012, 2482, 1012, 4744, 1012, 3902, 1012, 9055, 1012, 2711, 1012, 3392, 1012, 5568, 1012, 5747, 1012, 3712, 1012, 102]
ids = torch.tensor([IDS])
A, P = G.generate_masks_with_special_tokens_and_transfer_map(ids, special_tokens=m.model.special_tokens)
G.generate_masks_with_special_tokens_and_transfer_map = lambda input_ids, special_tokens=None: (A.clone(), P.clone())   # constant text masks (aten::isin has no ONNX export)
class Wr(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, pv, pm):
        o = s.m(pixel_values=pv, pixel_mask=pm, input_ids=ids, token_type_ids=torch.zeros_like(ids), attention_mask=torch.ones_like(ids))
        return o.logits, o.pred_boxes
w = Wr(m); pv = torch.randn(1, 3, 800, 1066); pm = torch.ones(1, 800, 1066, dtype=torch.long)
t = time.time()
torch.onnx.export(w, (pv, pm), sys.argv[1], input_names=["pixel_values", "pixel_mask"], output_names=["logits", "pred_boxes"], opset_version=17, dynamo=False)
print("exported", round(time.time() - t, 1))
