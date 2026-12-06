"""Lab 14：把帘线几何测量接进检查项配置，输出 JSON 判定。"""
import json
import hashlib
import numpy as np
import cv2

DEVICE = {"device_id": "X1", "pixel_scale_x": 0.10, "pixel_scale_y": 0.10,
          "marker_mask": []}
SPEC = {"spec_id": "205-55R16", "roi": [0, 0, 320, 320], "template_version": "t-3"}
ITEM = {"item_id": "cord_geometry", "name": "帘线角度与间距", "class": "B",
        "algo": {"module": "cord_geometry",
                 "params": {"win_px": 31, "min_coherence": 0.35, "bend_tol_deg": 3.0,
                            "min_area_px": 400, "merge_gap_px": 24}},
        "rules": [{"field": "angle_deg", "nominal": 22.0, "tol": 1.5, "unit": "deg", "grade": "block"},
                  {"field": "pitch_mm", "nominal": 1.40, "tol": 0.15, "unit": "mm", "grade": "block"},
                  {"field": "bend_max_deg", "nominal": 0.0, "tol": 3.0, "unit": "deg", "grade": "review"}]}


def config_hash(*cfs):
    return hashlib.sha256(json.dumps(cfs, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()[:12]


def synth(angle_deg=22.0, pitch_px=14.0, size=(320, 320), bend=None, seed=0):
    """合成帘线图。bend=(cx, cy, sigma_px, amp_px)：沿法线位移，模拟局部弯曲。"""
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.deg2rad(angle_deg)
    dx = dy = np.zeros_like(xx)
    if bend is not None:
        cx, cy, sig, amp = bend
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sig ** 2)))
        dx, dy = -np.sin(t) * amp * g, np.cos(t) * amp * g
    phase = ((xx + dx) * -np.sin(t) + (yy + dy) * np.cos(t)) / pitch_px
    img = 205.0 - 95.0 * (0.5 + 0.5 * np.cos(2 * np.pi * phase))
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)
    img += np.random.default_rng(seed).normal(0.0, 3.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def orientation_field(gray, win_px):
    """结构张量：返回帘线方向（弧度，模 pi）与相干性，两者都逐像素。"""
    g = gray.astype(np.float32)
    gx, gy = cv2.Scharr(g, cv2.CV_32F, 1, 0), cv2.Scharr(g, cv2.CV_32F, 0, 1)
    s = win_px / 3.0
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), s)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), s)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), s)
    theta_grad = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    return theta_grad + np.pi / 2.0, coh


def wrap_pi(a):
    return (a + np.pi / 2.0) % np.pi - np.pi / 2.0


def dominant_angle(theta_line, coh, mask, min_coh):
    sel = mask & (coh > min_coh)
    if int(sel.sum()) < 200:
        return None
    t, w = theta_line[sel], coh[sel]
    return 0.5 * np.arctan2((w * np.sin(2 * t)).sum(), (w * np.cos(2 * t)).sum())


def cord_pitch(gray, angle_img, scale_normal):
    """沿帘线法线投影成一维，自相关第一个峰 + 抛物线亚像素插值。"""
    h, w = gray.shape
    ux, uy = np.cos(angle_img), np.sin(angle_img)
    s = np.linspace(-0.3 * min(h, w), 0.3 * min(h, w), 48)
    d = np.arange(-0.45 * w, 0.45 * w, 1.0)
    S, D = np.meshgrid(s, d)
    samp = cv2.remap(gray.astype(np.float32),
                     (w / 2.0 + S * ux - D * uy).astype(np.float32),
                     (h / 2.0 + S * uy + D * ux).astype(np.float32), cv2.INTER_LINEAR)
    prof = samp.mean(axis=1)
    prof = prof - prof.mean()
    ac = np.correlate(prof, prof, mode="full")[len(prof) - 1:]
    lo, hi = 4, len(prof) // 3
    k = lo + int(np.argmax(ac[lo:hi]))
    y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
    lag = k + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return float(lag), float(lag * scale_normal)


def merge_regions(regions, gap_px):
    """同类合并：包围盒间隙不超过 gap_px 的两块并成一块。"""
    merged = []
    for r in sorted(regions, key=lambda r: -r["area_px"]):
        for m in merged:
            ax, ay, aw, ah = m["bbox"]
            bx, by, bw, bh = r["bbox"]
            if max(ax - (bx + bw), bx - (ax + aw), ay - (by + bh), by - (ay + ah)) <= gap_px:
                wa, wb = m["area_px"], r["area_px"]
                m["centroid_px"] = [(m["centroid_px"][k] * wa + r["centroid_px"][k] * wb) / (wa + wb)
                                    for k in (0, 1)]
                m["bbox"] = [min(ax, bx), min(ay, by),
                             max(ax + aw, bx + bw) - min(ax, bx), max(ay + ah, by + bh) - min(ay, by)]
                m["area_px"], m["max_dev_deg"] = wa + wb, max(m["max_dev_deg"], r["max_dev_deg"])
                break
        else:
            merged.append(dict(r))
    return merged


def bend_regions(theta_line, coh, angle_ref, mask, p):
    """方向偏差超过 bend_tol_deg 的连通域，过滤小面积后合并。"""
    dev = np.abs(wrap_pi(theta_line - angle_ref))
    cand = ((dev > np.deg2rad(p["bend_tol_deg"])) & (coh > p["min_coherence"]) & mask).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cand = cv2.morphologyEx(cv2.morphologyEx(cand, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(cand, 8)
    out = []
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) >= p["min_area_px"]:
            out.append({"area_px": int(stats[i, cv2.CC_STAT_AREA]),
                        "centroid_px": [float(cents[i][0]), float(cents[i][1])],
                        "max_dev_deg": float(np.degrees(dev[lab == i].max())),
                        "bbox": [int(stats[i, m]) for m in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                            cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]})
    return merge_regions(out, p["merge_gap_px"])


def measure(gray, device, spec, item):
    p = item["algo"]["params"]
    x0, y0, x1, y1 = spec["roi"]
    roi = gray[y0:y1, x0:x1]
    mask = np.ones(roi.shape, np.uint8)
    for poly in device["marker_mask"]:
        cv2.fillPoly(mask, [np.array(poly, np.int32)], 0)
    # 这里只应用了 marker_mask；叠层区与边缘静默区（要点 6）接生产时按 spec 的
    # layer_zones 与 edge_px 补在这里，补法是把对应像素置 0
    mask = mask.astype(bool)
    sx, sy = device["pixel_scale_x"], device["pixel_scale_y"]

    theta_line, coh = orientation_field(roi, p["win_px"])
    a_img = dominant_angle(theta_line, coh, mask, p["min_coherence"])
    if a_img is None:                       # 纹理不足：不许当成「没缺陷」
        return None, None
    angle_deg = float(np.degrees(np.arctan(np.tan(a_img) * sy / sx)))
    a_phys = float(np.arctan(np.tan(np.deg2rad(angle_deg)) * sx / sy))
    scale_normal = float(np.hypot(-np.sin(a_phys) * sx, np.cos(a_phys) * sy))
    pitch_px, pitch_mm = cord_pitch(roi, a_phys, scale_normal)
    regions = bend_regions(theta_line, coh, a_phys, mask, p)
    values = {"angle_deg": round(angle_deg, 2), "pitch_px": round(pitch_px, 2),
              "pitch_mm": round(pitch_mm, 3), "coherence_mean": round(float(coh[mask].mean()), 3),
              "bend_max_deg": round(max([r["max_dev_deg"] for r in regions], default=0.0), 2)}
    return values, {"theta_line": theta_line, "coh": coh, "regions": regions}


def judge(values, item):
    checks, verdict = [], "OK"
    for r in item["rules"]:
        ok = bool(abs(values[r["field"]] - r["nominal"]) <= r["tol"])
        checks.append({"field": r["field"], "value": values[r["field"]], "nominal": r["nominal"],
                       "tol": r["tol"], "unit": r["unit"], "ok": ok, "grade": r["grade"]})
        if not ok:
            verdict = "NG" if r["grade"] == "block" else ("REVIEW" if verdict == "OK" else verdict)
    return verdict, checks


def render(gray, spec, aux, values, verdict, path):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    x0, y0, x1, y1 = spec["roi"]
    cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (0, 160, 0), 1)
    th, coh = aux["theta_line"], aux["coh"]
    for yy in range(16, th.shape[0] - 16, 24):          # 方向场箭头，长度按相干性
        for xx in range(16, th.shape[1] - 16, 24):
            if coh[yy, xx] > 0.4:
                L, dx, dy = 9.0 * coh[yy, xx], np.cos(th[yy, xx]), np.sin(th[yy, xx])
                cv2.line(vis, (x0 + xx - int(L * dx), y0 + yy - int(L * dy)),
                         (x0 + xx + int(L * dx), y0 + yy + int(L * dy)), (0, 200, 255), 1)
    for r in aux["regions"]:                            # 超差区域框
        bx, by, bw, bh = r["bbox"]
        cv2.rectangle(vis, (x0 + bx, y0 + by), (x0 + bx + bw, y0 + by + bh), (0, 0, 255), 2)
    for i, txt in enumerate(["angle=%.1f deg" % values["angle_deg"],
                             "pitch=%.2f mm" % values["pitch_mm"], "verdict=" + verdict]):
        cv2.putText(vis, txt, (6, 16 + 14 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3)
        cv2.putText(vis, txt, (6, 16 + 14 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    cv2.imwrite(path, vis)


def run(tire_id, gray, device=DEVICE, spec=SPEC, item=ITEM, out_png=None):
    values, aux = measure(gray, device, spec, item)
    if values is None:
        return {"tire_id": tire_id, "verdict": "REVIEW", "reason": "too_few_texture_pixels"}
    verdict, checks = judge(values, item)
    rec = {"tire_id": tire_id, "spec": spec["spec_id"], "device": device["device_id"],
           "item": item["item_id"], "config_hash": config_hash(device, spec, item),
           "values": values, "checks": checks, "verdict": verdict,
           "regions": [{"area_px": r["area_px"], "centroid_px": [round(c) for c in r["centroid_px"]],
                        "max_dev_deg": round(r["max_dev_deg"], 2), "bbox": r["bbox"]}
                       for r in aux["regions"]]}
    if out_png:
        render(gray, spec, aux, values, verdict, out_png)
    return rec


if __name__ == "__main__":
    cases = [("T-ok", dict(angle_deg=22.0, pitch_px=14.0), 22.0, 14.0, "OK"),
             ("T-angle", dict(angle_deg=26.0, pitch_px=14.0), 26.0, 14.0, "NG"),
             ("T-pitch", dict(angle_deg=22.0, pitch_px=16.0), 22.0, 16.0, "NG"),
             ("T-bend", dict(angle_deg=22.0, pitch_px=14.0, bend=(170, 150, 22.0, 6.0)), 22.0, 14.0, "REVIEW")]
    hit, worst_ang, worst_pitch = 0, 0.0, 0.0
    for i, (tid, kw, true_ang, true_pitch, want) in enumerate(cases):
        rec = run(tid, synth(seed=i, **kw), out_png="verdict_%s.png" % tid)
        v = rec["values"]
        d_ang, d_pitch = v["angle_deg"] - true_ang, v["pitch_px"] - true_pitch
        worst_ang, worst_pitch = max(worst_ang, abs(d_ang)), max(worst_pitch, abs(d_pitch))
        hit += rec["verdict"] == want
        print("%-7s angle=%6.2f (%+5.2f)  pitch=%6.2f px (%+5.2f)  bend=%5.2f  %-6s want %s"
              % (tid, v["angle_deg"], d_ang, v["pitch_px"], d_pitch, v["bend_max_deg"], rec["verdict"], want))
    dev = dict(DEVICE, pixel_scale_y=0.12)      # 各向异性当量：物理 22°/1.40 mm 在图上呈 18.61°/11.93 px
    rec = run("T-aniso", synth(angle_deg=18.61, pitch_px=11.93, seed=9), device=dev)
    a, pm = rec["values"]["angle_deg"], rec["values"]["pitch_mm"]
    print("T-aniso angle=%.2f (want 22.00)  pitch=%.2f mm (want 1.40)  -> %s" % (a, pm, rec["verdict"]))
    ok = (hit == len(cases) and worst_ang <= 1.0 and worst_pitch <= 1.0
          and abs(a - 22) <= 0.5 and abs(pm - 1.40) <= 0.02)
    print("verdict %d/%d  误差上限 角度 %.2f° 间距 %.2f px  %s"
          % (hit, len(cases), worst_ang, worst_pitch, "PASS" if ok else "FAIL"))
    print(json.dumps(run("T-bend", synth(seed=3, angle_deg=22.0, pitch_px=14.0,
                                         bend=(170, 150, 22.0, 6.0))), ensure_ascii=False, indent=1))
    raise SystemExit(0 if ok else 1)          # 退出码才是验收判据，人看输出只用来核对
