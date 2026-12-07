"""Render measured FastWAM language attention on its matching predicted RGB at 4 fps."""
import argparse
import colorsys
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CELL = 96
WIDTH = 7 * CELL
TOP = 126
SIZE = (WIDTH * 2, TOP + WIDTH + 66)
FONT_NAME = "DejaVuSans.ttf"


def font(size):
    return ImageFont.truetype(FONT_NAME, size)


def latent_for_frame(frame):
    # Causal 4x VAE. RGB block 0, then RGB blocks 1..4 and 5..8.
    return (frame + 3) // 4


def word_winners(probability, metadata, scope):
    words = [w for w in metadata["words"] if scope == "prompt" or w["instruction"]]
    if not words:
        raise ValueError("No candidate words.")
    positions = [i for w in words for i in w["positions"]]
    if len(positions) != len(set(positions)) or not all(
            0 <= i < len(metadata["text_mask"]) and metadata["text_mask"][i] and not metadata["special"][i]
            for i in positions):
        raise ValueError("Invalid or overlapping word positions.")
    scores = np.stack([probability[..., w["positions"]].sum(-1) for w in words], axis=-1)
    return words, scores.argmax(-1), scores.max(-1)


def color(index):
    rgb = colorsys.hsv_to_rgb((0.59 + index * 0.618034) % 1.0, 0.65, 0.98)
    return tuple(int(v * 255) for v in rgb)


def draw_frame(rgb, winners, values, words, metadata, frame, scope, view):
    # One view per video. Preserve the same geometry for the clean RGB and the labelled RGB.
    start = 0 if view == "agentview" else 224
    clean = Image.fromarray(rgb[frame, :, start:start + 224]).resize((WIDTH, WIDTH), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", SIZE, (21, 25, 32))
    canvas.paste(clean, (0, TOP))
    canvas.paste(clean, (WIDTH, TOP))
    draw = ImageDraw.Draw(canvas, "RGBA")
    index = latent_for_frame(frame)
    rgb_label = "conditioned first frame" if frame == 0 else "predicted future"
    draw.text((18, 12), f"FastWAM   |   {view}   |   {metadata['prompt_kind']} instruction",
              font=font(25), fill="white")
    draw.text((18, 50), metadata["instruction"], font=font(23), fill=(222, 235, 246))
    draw.text((18, 91), f"Decoded RGB   |   frame {frame + 1}/9   |   {rgb_label}", font=font(17), fill="white")
    draw.text((WIDTH + 16, 91), f"Highest-attention word   |   latent {index + 1}/3   |   {scope} words",
              font=font(17), fill="white")
    for row, col in np.ndindex(7, 7):
        cell_x = col + (0 if view == "agentview" else 7)
        w = winners[index, row, cell_x]
        x, y = WIDTH + col * CELL, TOP + row * CELL
        hue = color(int(w))
        draw.rectangle((x, y, x + CELL - 1, y + CELL - 1), fill=(*hue, 33), outline=(*hue, 200), width=1)
        label = words[w]["text"]
        label_font = font(16)
        if draw.textlength(label, font=label_font) > CELL - 8:
            label_font = font(max(8, int(16 * (CELL - 8) / draw.textlength(label, font=label_font))))
        draw.rounded_rectangle((x + 2, y + CELL - 41, x + CELL - 3, y + CELL - 3),
                               radius=3, fill=(12, 17, 23, 216))
        draw.text((x + CELL / 2, y + CELL - 31), label, font=label_font, anchor="mm", fill="white")
        draw.text((x + CELL / 2, y + CELL - 13), f"#{w + 1}   {100*values[index,row,cell_x]:.1f}%",
                  font=font(12), anchor="mm", fill=(*hue, 255))
    y = TOP + WIDTH + 7
    draw.text((16,y), "Cell text = word with largest summed subtoken attention; # = word occurrence in selected text.",
              font=font(16), fill="white")
    draw.text((16,y+24), "Percentage = share of total context attention. The same latent grid covers frames 1–4 and 5–8 (zero-based).",
              font=font(16), fill=(202, 214, 226))
    return np.asarray(canvas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scope", choices=("prompt", "instruction"), default="prompt")
    parser.add_argument("--view", choices=("agentview", "wrist"), default="agentview")
    parser.add_argument("--ffmpeg", default=None, help="FFmpeg binary with a libx264 encoder.")
    args = parser.parse_args()
    if args.out.is_symlink() or args.out.exists():
        raise FileExistsError(args.out)
    with np.load(args.capture, allow_pickle=False) as bundle:
        rgb = bundle["rgb"]
        prob = bundle["probability"]
        metadata = json.loads(bundle["metadata"].item())
    if rgb.shape != (9, 224, 448, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected nine decoded 224x448 two-view RGB frames.")
    if (prob.shape != (3,7,14,len(metadata["text_mask"])+1) or
        not np.isfinite(prob).all() or (prob < 0).any() or not np.allclose(prob.sum(-1),1,atol=2e-5)):
        raise ValueError("Expected normalized full-context 3x7x14 probabilities.")
    words, winners, values = word_winners(prob, metadata, args.scope)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    encoder = args.ffmpeg or imageio_ffmpeg.get_ffmpeg_exe()
    command = [encoder, "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{SIZE[0]}x{SIZE[1]}",
               "-framerate", "4", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        try:
            for frame in range(len(rgb)):
                pixels = draw_frame(rgb, winners, values, words, metadata, frame, args.scope, args.view)
                writer.stdin.write(pixels.tobytes())
        finally:
            writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the visualization.")
    print(args.out)


if __name__ == "__main__":
    main()
