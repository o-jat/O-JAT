"""Exercise rebuilt CUDA kernels on the actual allocated A40."""
from pathlib import Path
import json
import torch
import MultiScaleDeformableAttention as msda
from detectron2.layers import nms_rotated
from sam2.utils.misc import get_connected_components

assert torch.cuda.get_device_capability() == (8, 6)
boxes = torch.tensor([[0., 0., 10., 10., 0.], [0., 0., 10., 10., 0.]], device='cuda')
keep = nms_rotated(boxes, torch.tensor([1., .5], device='cuda'), .5)
assert keep.tolist() == [0]
labels, counts = get_connected_components(torch.ones((1, 1, 32, 32), device='cuda', dtype=torch.uint8))
assert counts.max().item() == 1024
value = torch.ones((1, 4, 1, 4), device='cuda')
shapes = torch.tensor([[2, 2]], device='cuda', dtype=torch.long)
starts = torch.tensor([0], device='cuda', dtype=torch.long)
locations = torch.full((1, 1, 1, 1, 1, 2), .5, device='cuda')
weights = torch.ones((1, 1, 1, 1, 1), device='cuda')
out = msda.ms_deform_attn_forward(value, shapes, starts, locations, weights, 64)
assert torch.isfinite(out).all() and out.shape == (1, 1, 4)
torch.cuda.synchronize()
result = dict(gpu=torch.cuda.get_device_name(), checks=['detectron2 CUDA NMS', 'SAM2 connected components', 'CropFormer deformable attention'])
Path(__file__).with_name('validation').mkdir(exist_ok=True)
(Path(__file__).with_name('validation')/'kernels.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result), flush=True)
