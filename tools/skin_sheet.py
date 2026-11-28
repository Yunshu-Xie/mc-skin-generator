from PIL import Image, ImageDraw, ImageFont

CELL = 20
W, H = 1536, 1024
VIEWS = [("FRONT", 16), ("RIGHT", 8), ("BACK", 16), ("LEFT", 8)]
HINT = {"RIGHT": "face points →", "LEFT": "← face points"}
GAP = 4
total = sum(w for _, w in VIEWS) + GAP * (len(VIEWS) - 1)
X0 = (W - total * CELL) // 2
Y0 = (H - 32 * CELL) // 2 + 20
try:
    FL = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    FS = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    FT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
except Exception:
    FL = FS = FT = ImageFont.load_default()

# 每个视角里各部件的位置（以格为单位：x, y, w, h, 名称）
PARTS = {
    "front": [
        (4, 0, 8, 8, "HEAD 8×8"),
        (4, 8, 8, 12, "BODY 8×12"),
        (0, 8, 4, 12, "ARM"),
        (12, 8, 4, 12, "ARM"),
        (4, 20, 4, 12, "LEG"),
        (8, 20, 4, 12, "LEG"),
    ],
    "side": [(0, 0, 8, 8, "HEAD 8×8"), (2, 8, 4, 12, "ARM 4×12"), (2, 20, 4, 12, "LEG 4×12")],
    "back": [
        (4, 0, 8, 8, "HEAD"),
        (4, 8, 8, 12, "BODY"),
        (0, 8, 4, 12, "ARM"),
        (12, 8, 4, 12, "ARM"),
        (4, 20, 4, 12, "LEG"),
        (8, 20, 4, 12, "LEG"),
    ],
}


def origins():
    x = X0
    out = []
    for name, w in VIEWS:
        out.append((name, w, x))
        x += (w + GAP) * CELL
    return out


def blank():
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text(
        (X0, 40),
        "MINECRAFT SKIN SHEET  ·  64×64 Java  ·  1 cell = 1 skin pixel",
        fill=(40, 40, 48),
        font=FT,
    )
    for name, w, x in origins():
        key = "front" if name == "FRONT" else ("back" if name == "BACK" else "side")
        d.text((x, Y0 - 50), name, fill=(40, 40, 48), font=FL)
        if name in HINT:
            d.text((x, Y0 - 22), HINT[name], fill=(120, 120, 135), font=FS)
        for px, py, pw, ph, lab in PARTS[key]:
            x0, y0 = x + px * CELL, Y0 + py * CELL
            d.rectangle([x0, y0, x0 + pw * CELL, y0 + ph * CELL], fill=(244, 244, 247))
            for i in range(pw + 1):
                d.line([x0 + i * CELL, y0, x0 + i * CELL, y0 + ph * CELL], fill=(214, 214, 222))
            for j in range(ph + 1):
                d.line([x0, y0 + j * CELL, x0 + pw * CELL, y0 + j * CELL], fill=(214, 214, 222))
            d.rectangle([x0, y0, x0 + pw * CELL, y0 + ph * CELL], outline=(120, 120, 135), width=2)
            d.text((x0 + 4, y0 + 3), lab, fill=(130, 130, 145), font=FS)
    d.text(
        (X0, Y0 + 32 * CELL + 22),
        "Fill every cell with ONE flat colour. Keep exactly this layout, size and position. "
        "White background.",
        fill=(90, 90, 100),
        font=FS,
    )
    return im


def filled(tex_path, out):
    t = Image.open(tex_path).convert("RGBA")

    def face(b, o):
        im = t.crop((b[0], b[1], b[0] + b[2], b[1] + b[3])).copy()
        im.alpha_composite(t.crop((o[0], o[1], o[0] + o[2], o[1] + o[3])))
        return im

    V = {
        "FRONT": [
            ((8, 8, 8, 8), (40, 8, 8, 8), 4, 0),
            ((20, 20, 8, 12), (20, 36, 8, 12), 4, 8),
            ((44, 20, 4, 12), (44, 36, 4, 12), 0, 8),
            ((36, 52, 4, 12), (52, 52, 4, 12), 12, 8),
            ((4, 20, 4, 12), (4, 36, 4, 12), 4, 20),
            ((20, 52, 4, 12), (4, 52, 4, 12), 8, 20),
        ],
        "BACK": [
            ((24, 8, 8, 8), (56, 8, 8, 8), 4, 0),
            ((32, 20, 8, 12), (32, 36, 8, 12), 4, 8),
            ((44, 52, 4, 12), (60, 52, 4, 12), 0, 8),
            ((52, 20, 4, 12), (52, 36, 4, 12), 12, 8),
            ((28, 52, 4, 12), (12, 52, 4, 12), 4, 20),
            ((12, 20, 4, 12), (12, 36, 4, 12), 8, 20),
        ],
        "RIGHT": [
            ((0, 8, 8, 8), (32, 8, 8, 8), 0, 0),
            ((40, 20, 4, 12), (40, 36, 4, 12), 2, 8),
            ((0, 20, 4, 12), (0, 36, 4, 12), 2, 20),
        ],
        "LEFT": [
            ((16, 8, 8, 8), (48, 8, 8, 8), 0, 0),
            ((40, 52, 4, 12), (56, 52, 4, 12), 2, 8),
            ((24, 52, 4, 12), (8, 52, 4, 12), 2, 20),
        ],
    }
    im = blank()
    d = ImageDraw.Draw(im)
    for name, w, x in origins():
        key = name.split()[0]
        cv = Image.new("RGBA", (w, 32), (0, 0, 0, 0))
        for b, o, dx, dy in V[key]:
            cv.alpha_composite(face(b, o), (dx, dy))
        big = cv.resize((w * CELL, 32 * CELL), Image.NEAREST)
        im.paste(big, (x, Y0), big)
        for i in range(w + 1):
            d.line(
                [x + i * CELL, Y0, x + i * CELL, Y0 + 32 * CELL],
                fill=(0, 0, 0, 0) if False else None,
            ) if False else None
    d.rectangle([0, 0, W, 90], fill=(255, 255, 255))
    d.text(
        (X0, 40),
        "WORKED EXAMPLE  ·  Mario  ·  64×64 Java  ·  1 cell = 1 skin pixel",
        fill=(40, 40, 48),
        font=FT,
    )
    im.save(out)


blank().save("template_64.png")
filled("/mnt/user-data/uploads/skins_batch/s029.png", "example_mario_64.png")
print("ok")
