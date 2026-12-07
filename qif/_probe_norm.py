
"""同一权重、同一批图，只改预处理：带/不带 (x-0.5)/0.25 的 AUC 差多少。"""
import sys; sys.path.insert(0, ".")
import numpy as np, torch
from qif import taxonomy
from qif.adapters.weld_folders import WeldFolders
from qif.evaluate.image_level import auc
from qif.infer import batch
from qif.models.centernet_lite import CenterNetLite

tax = taxonomy.load("taxonomy/weld.yaml")
ad = WeldFolders("data/interim/riawelc", tax)
keys = [k for ks in ad.splits().values() for k in ks]
pos = np.array([not ad.sample(k).is_negative for k in keys])

blob = torch.load("labs/10-detection-train/artifacts/seed0/best.pt", map_location="cpu")
model = CenterNetLite(num_classes=blob["num_classes"], width=blob["width"])
model.load_state_dict(blob["model"]); model.eval().cuda()

def scores(normalise):
    out = []
    with torch.no_grad():
        for i in range(0, len(keys), 64):
            x = batch(ad, keys[i:i+64], 480)
            if not normalise:
                x = x * 0.25 + 0.5          # 还原回 [0,1]，等于不做归一化
            hm = torch.sigmoid(model(x.cuda())["hm"])
            out.append(hm.amax(dim=(2,3)).max(dim=1).values.cpu().numpy())
    return np.concatenate(out)

for flag in (True, False):
    s = scores(flag)
    print(f"normalise={flag}: AUC={auc(s[~pos], s[pos]):.4f}  pos_p50={np.median(s[pos]):.4f}  neg_p50={np.median(s[~pos]):.4f}")
