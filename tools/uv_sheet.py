"""P5 用：64×64 展开图模板（1 格 = 16px）和马里奥展开图示例。"""

from PIL import Image, ImageDraw, ImageFont

C = 16
BASE = {
    "HEAD": [
        ("top", 8, 0, 8, 8),
        ("bot", 16, 0, 8, 8),
        ("R", 0, 8, 8, 8),
        ("FRONT", 8, 8, 8, 8),
        ("L", 16, 8, 8, 8),
        ("BACK", 24, 8, 8, 8),
    ],
    "BODY": [
        ("top", 20, 16, 8, 4),
        ("bot", 28, 16, 8, 4),
        ("R", 16, 20, 4, 12),
        ("FRONT", 20, 20, 8, 12),
        ("L", 28, 20, 4, 12),
        ("BACK", 32, 20, 8, 12),
    ],
    "R ARM": [
        ("t", 44, 16, 4, 4),
        ("b", 48, 16, 4, 4),
        ("out", 40, 20, 4, 12),
        ("F", 44, 20, 4, 12),
        ("in", 48, 20, 4, 12),
        ("BK", 52, 20, 4, 12),
    ],
    "L ARM": [
        ("t", 36, 48, 4, 4),
        ("b", 40, 48, 4, 4),
        ("in", 32, 52, 4, 12),
        ("F", 36, 52, 4, 12),
        ("out", 40, 52, 4, 12),
        ("BK", 44, 52, 4, 12),
    ],
    "R LEG": [
        ("t", 4, 16, 4, 4),
        ("b", 8, 16, 4, 4),
        ("out", 0, 20, 4, 12),
        ("F", 4, 20, 4, 12),
        ("in", 8, 20, 4, 12),
        ("BK", 12, 20, 4, 12),
    ],
    "L LEG": [
        ("t", 20, 48, 4, 4),
        ("b", 24, 48, 4, 4),
        ("in", 16, 52, 4, 12),
        ("F", 20, 52, 4, 12),
        ("out", 24, 52, 4, 12),
        ("BK", 28, 52, 4, 12),
    ],
}
OVER = {
    "HEAD": (32, 0),
    "BODY": (0, 16),
    "R ARM": (0, 16),
    "L ARM": (16, 0),
    "R LEG": (0, 16),
    "L LEG": (-16, 0),
}
try:
    F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
except Exception:
    F = ImageFont.load_default()


def draw_regions(d, fill_base, fill_over, label=True):
    for part, faces in BASE.items():
        ox, oy = OVER[part]
        for n, x, y, w, h in faces:
            for fx, fy, col, tag in ((x, y, fill_base, ""), (x + ox, y + oy, fill_over, "+")):
                r = [fx * C, fy * C, (fx + w) * C - 1, (fy + h) * C - 1]
                if col:
                    d.rectangle(r, fill=col)
                d.rectangle(r, outline=(120, 120, 140), width=1)
                if label and w * C >= 48:
                    d.text(
                        (fx * C + 3, fy * C + 2), f"{tag}{part} {n}", fill=(110, 110, 128), font=F
                    )


tpl = Image.new("RGB", (64 * C, 64 * C), (255, 255, 255))
d = ImageDraw.Draw(tpl)
for i in range(65):
    d.line([i * C, 0, i * C, 64 * C], fill=(236, 236, 242))
    d.line([0, i * C, 64 * C, i * C], fill=(236, 236, 242))
draw_regions(d, (240, 240, 244), (232, 240, 252))
tpl.save("template_uv_64.png")
mario = (
    Image.open("/mnt/user-data/uploads/skins_batch/s029.png")
    .convert("RGBA")
    .resize((64 * C, 64 * C), Image.NEAREST)
)
ex = Image.new("RGBA", (64 * C, 64 * C), (255, 255, 255, 255))
ex.alpha_composite(mario)
d = ImageDraw.Draw(ex)
draw_regions(d, None, None, label=False)
ex.convert("RGB").save("example_mario_uv_64.png")
print("ok")
