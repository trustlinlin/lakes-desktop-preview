"""Generate Lakes vector artwork and platform icons using Pillow.

Run from the repository root: .venv/bin/python desktop/scripts/generate-icons.py
"""
from pathlib import Path

from PIL import Image, ImageDraw


DESTINATION = Path(__file__).resolve().parents[1] / "assets"
SIZE = 1024
SCALE = 2
LAKE = [
    ("M", 350, 256),
    ("C", 413, 202, 468, 239, 510, 224),
    ("C", 572, 202, 673, 220, 701, 282),
    ("C", 722, 330, 681, 369, 714, 415),
    ("C", 752, 467, 805, 496, 770, 558),
    ("C", 746, 600, 680, 609, 670, 661),
    ("C", 658, 722, 598, 779, 533, 774),
    ("C", 468, 768, 441, 723, 383, 712),
    ("C", 317, 699, 254, 654, 270, 585),
    ("C", 281, 539, 238, 494, 263, 440),
    ("C", 289, 384, 329, 388, 321, 333),
    ("C", 315, 299, 325, 277, 350, 256),
]
WAVES = [
    [("M", 362, 445), ("C", 420, 407, 458, 481, 516, 445), ("C", 574, 409, 612, 480, 670, 443)],
    [("M", 351, 553), ("C", 409, 515, 447, 589, 505, 553), ("C", 563, 517, 601, 588, 659, 551)],
]


def svg_path(commands):
    return " ".join(str(value) for command in commands for value in command)


def points(commands, scale=1):
    result = []
    for command in commands:
        if command[0] == "M":
            current = command[1:]
            result.append(current)
        else:
            x0, y0 = current
            _, x1, y1, x2, y2, x3, y3 = command
            for step in range(1, 65):
                t = step / 64
                result.append(((1-t)**3*x0 + 3*(1-t)**2*t*x1 + 3*(1-t)*t*t*x2 + t**3*x3,
                               (1-t)**3*y0 + 3*(1-t)**2*t*y1 + 3*(1-t)*t*t*y2 + t**3*y3))
            current = (x3, y3)
    return [((512 + (x-512)*scale)*SCALE, (512 + (y-512)*scale)*SCALE) for x, y in result]


def gradient(top, bottom):
    image = Image.new("RGBA", (SIZE*SCALE, SIZE*SCALE))
    draw = ImageDraw.Draw(image)
    for y in range(SIZE*SCALE):
        t = y / (SIZE*SCALE-1)
        color = tuple(round(a*(1-t) + b*t) for a, b in zip(top, bottom)) + (255,)
        draw.line((0, y, SIZE*SCALE, y), fill=color)
    return image


def main():
    DESTINATION.mkdir(exist_ok=True)
    lake_path = svg_path(LAKE) + " Z"
    contours = "\n".join(
        f'<path d="{lake_path}" transform="translate(512 512) scale({scale}) translate(-512 -512)" '
        'fill="none" stroke="#366b65" stroke-width="5"/>' for scale in (1.16, 1.32)
    )
    waves = "\n".join(f'<path d="{svg_path(wave)}" fill="none" stroke="#f1fff8" stroke-width="22" stroke-linecap="round"/>' for wave in WAVES)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
  <title>Lakes · 水体识别</title>
  <defs>
    <linearGradient id="land" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="1024"><stop stop-color="#1b5147"/><stop offset="1" stop-color="#102c36"/></linearGradient>
    <linearGradient id="water" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="1024"><stop stop-color="#9af5d7"/><stop offset="1" stop-color="#249ac8"/></linearGradient>
  </defs>
  <rect x="64" y="64" width="896" height="896" rx="208" fill="url(#land)"/>
  {contours}
  <path d="{lake_path}" fill="url(#water)"/>
  {waves}
</svg>
'''
    (DESTINATION / "lakes.svg").write_text(svg, encoding="utf-8")
    mask = Image.new("L", (SIZE*SCALE, SIZE*SCALE))
    ImageDraw.Draw(mask).rounded_rectangle((64*SCALE, 64*SCALE, 960*SCALE, 960*SCALE), radius=208*SCALE, fill=255)
    image = gradient((27, 81, 71), (16, 44, 54))
    image.putalpha(mask)
    draw = ImageDraw.Draw(image)
    for scale in (1.16, 1.32):
        draw.line(points(LAKE, scale), fill="#366b65", width=5*SCALE, joint="curve")
    lake_mask = Image.new("L", image.size)
    ImageDraw.Draw(lake_mask).polygon(points(LAKE), fill=255)
    water = gradient((154, 245, 215), (36, 154, 200))
    image.paste(water, mask=lake_mask)
    draw = ImageDraw.Draw(image)
    for wave in WAVES:
        line = points(wave)
        draw.line(line, fill="#f1fff8", width=22*SCALE, joint="curve")
        radius = 11*SCALE
        for x, y in line:
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill="#f1fff8")
    # Preserve the transparent rounded tile boundary after contour rendering.
    image.putalpha(mask)
    image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    image.save(DESTINATION / "icon.png")
    image.save(DESTINATION / "icon.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    image.save(DESTINATION / "icon.icns")
    print(f"Generated SVG, PNG, ICO and ICNS in {DESTINATION}")


if __name__ == "__main__":
    main()
