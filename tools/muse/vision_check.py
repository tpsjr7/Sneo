"""Run against a local managed Sneo worker. Requires Pillow and Windows Arial."""
import argparse
import base64
import io
import json
from pathlib import Path
import re
import secrets
import urllib.request

from PIL import Image, ImageDraw, ImageFont


def picture(color, digits, fmt):
    canvas = Image.new("RGB", (720, 400), "white")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((230, 30, 490, 180), fill=color)
    font = ImageFont.truetype("arialbd.ttf", 125)
    draw.text((360, 290), " ".join(digits), font=font, fill="black", anchor="mm")
    buf = io.BytesIO()
    canvas.save(buf, fmt)
    url = f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=21085)
    parser.add_argument("--api-key-file", required=True, type=Path)
    args = parser.parse_args()
    key = args.api_key_file.read_text().strip()
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    prompt = {"type": "text", "text": "Give the color of the rectangle and the four digits in each picture in order. Answer briefly."}
    digits = ["".join(secrets.choice("23456789") for _ in range(4)) for _ in range(2)]
    if digits[0] == digits[1]:
        digits[1] = "2222" if digits[0] != "2222" else "3333"
    images = [picture("red", digits[0], "PNG"), picture("blue", digits[1], "JPEG")]
    for indices, speculate in [([0], False), ([0], True), ([1], True), ([0, 1], True), ([1, 0], True)]:
        content = [prompt] + [images[i] for i in indices]
        body = dict(model="Muse-Glimmer-1.5-30B-INT4-Q4_K", temperature=0, max_tokens=128,
                    messages=[dict(role="user", content=content)], speculate=speculate, reasoning_effort="none")
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        with client.open(req, timeout=180) as reply:
            answer = json.load(reply)["choices"][0]["message"]["content"]
        print(indices, "speculate", speculate, answer)
        numbers = re.sub(r"\D", "", answer)
        colors = re.findall(r"red|blue", answer.lower())
        for i in indices:
            if digits[i] not in numbers:
                raise ValueError(f"Expected {digits[i]} in order")
            numbers = numbers.split(digits[i], 1)[1]
        if colors != [("red", "blue")[i] for i in indices]:
            raise ValueError("Missing or misordered colors")
    print("All five image checks passed")


if __name__ == "__main__":
    main()
