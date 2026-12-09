"""Vectorise the brand logo PNG into SVG paths (mark + wordmark), colour-free so CSS can tint it."""
import cv2, numpy as np
from pathlib import Path
B = Path(__file__).resolve().parent.parent / "static/img/brand"
img = cv2.imread(str(B / "akshaa_logo_original.png"), cv2.IMREAD_UNCHANGED)
bgr = img[..., :3]
g = bgr.astype(int); green = (g[..., 1] - (g[..., 0] + g[..., 2]) / 2)  # greenness
mask = (green > 40).astype(np.uint8)
ys, xs = np.nonzero(mask); col = np.median(bgr[mask > 0], axis=0)[::-1]
print("brand colour #%02x%02x%02x" % tuple(int(c) for c in col))
# upscale mask for smoother contours
S = 4
big = cv2.resize(mask * 255, None, fx=S, fy=S, interpolation=cv2.INTER_LINEAR)
big = cv2.GaussianBlur(big, (0, 0), S * 0.6); big = (big > 127).astype(np.uint8)
def path_for(region):
    cs, _ = cv2.findContours(region, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    d = []
    for c in cs:
        c = cv2.approxPolyDP(c, S * 0.35, True).reshape(-1, 2) / S
        d.append("M" + " ".join(f"{x:.1f},{y:.1f}" for x, y in c) + "Z")
    return "".join(d)
split = 905 * S
top = big.copy(); top[split:] = 0
bot = big.copy(); bot[:split] = 0
mx0, my0, mw, mh = cv2.boundingRect(top); wx0, wy0, ww, wh = cv2.boundingRect(bot)
print("mark box", [v / S for v in (mx0, my0, mw, mh)], "word box", [v / S for v in (wx0, wy0, ww, wh)])
mark, word = path_for(top), path_for(bot)
pad = 2
def svg(d, x, y, w, h, extra=""):
    x, y, w, h = x / S - pad, y / S - pad, w / S + 2 * pad, h / S + 2 * pad
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x:.1f} {y:.1f} {w:.1f} {h:.1f}"{extra}><path fill-rule="evenodd" fill="currentColor" d="{d}"/></svg>'
(B / "mark.svg").write_text(svg(mark, mx0, my0, mw, mh))
ux, uy = min(mx0, wx0), my0; uw = max(mx0 + mw, wx0 + ww) - ux; uh = wy0 + wh - uy
(B / "logo.svg").write_text(svg(mark + word, ux, uy, uw, uh))
(B / "word.svg").write_text(svg(word, wx0, wy0, ww, wh))
(B / "mark_d.txt").write_text(f"{(mx0/S-pad):.1f} {(my0/S-pad):.1f} {(mw/S+2*pad):.1f} {(mh/S+2*pad):.1f}\n{mark}")
(B / "logo_d.txt").write_text(f"{(ux/S-pad):.1f} {(uy/S-pad):.1f} {(uw/S+2*pad):.1f} {(uh/S+2*pad):.1f}\n{mark+word}")
# favicon: brand-green mark on ink rounded square
fav = svg(mark, mx0, my0, mw, mh).replace('fill="currentColor"', 'fill="#7fd957"')
(B / "favicon.svg").write_text(fav)
print("sizes", len(mark), len(word))
