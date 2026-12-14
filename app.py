import json, torch, gradio as gr
from model import Net, eval_tf

TR = {"buildings": "Bina", "forest": "Orman", "glacier": "Buzul",
      "mountain": "Dağ", "sea": "Deniz", "street": "Sokak"}

classes = json.load(open("classes.json"))
model = Net(len(classes))
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

def predict(img):
    if img is None:
        return {}
    x = eval_tf(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0]
    return {TR.get(c, c): float(p[i]) for i, c in enumerate(classes)}

with gr.Blocks(title="Görsel Sınıflandırıcı") as demo:
    gr.Markdown("## Doğa ve Şehir Görseli Sınıflandırıcı\nBina, orman, buzul, dağ, deniz veya sokak görseli yükle.")
    with gr.Row():
        inp = gr.Image(type="pil", label="Görsel yükle")
        out = gr.Label(num_top_classes=6, label="Tahmin")
    inp.change(predict, inp, out)

demo.launch()