import json, torch, torch.nn as nn, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from sklearn.metrics import classification_report, matthews_corrcoef, confusion_matrix
from model import Net, train_tf, eval_tf

TRAIN_DIR, TEST_DIR = "seg_train/seg_train", "seg_test/seg_test"
BS, EPOCHS = 64, 20
dev = "cuda" if torch.cuda.is_available() else "cpu"

def run_eval(model, loader):
    model.eval(); preds, ys, loss = [], [], 0
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(dev))
            loss += nn.functional.cross_entropy(out, y.to(dev), reduction="sum").item()
            preds += out.argmax(1).cpu().tolist(); ys += y.tolist()
    acc = sum(p == t for p, t in zip(preds, ys)) / len(ys)
    return loss / len(ys), acc, preds, ys

def main():
    tr_full = datasets.ImageFolder(TRAIN_DIR, train_tf)
    va_full = datasets.ImageFolder(TRAIN_DIR, eval_tf)  # val'e augmentation uygulanmasın
    classes = tr_full.classes
    json.dump(classes, open("classes.json", "w"))
    g = torch.Generator().manual_seed(42)
    idx = torch.randperm(len(tr_full), generator=g).tolist()
    cut = int(0.85 * len(idx))
    tr = DataLoader(Subset(tr_full, idx[:cut]), BS, shuffle=True, num_workers=2)
    va = DataLoader(Subset(va_full, idx[cut:]), BS, num_workers=2)
    te = DataLoader(datasets.ImageFolder(TEST_DIR, eval_tf), BS, num_workers=2)

    model = Net(len(classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    hist, best = {"tl": [], "vl": [], "va": []}, 0

    for ep in range(EPOCHS):
        model.train(); tl = 0
        for x, y in tr:
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x.to(dev)), y.to(dev))
            loss.backward(); opt.step(); tl += loss.item() * len(y)
        sched.step()
        vl, vacc, _, _ = run_eval(model, va)
        hist["tl"].append(tl / cut); hist["vl"].append(vl); hist["va"].append(vacc)
        print(f"epoch {ep+1}/{EPOCHS} train_loss {tl/cut:.3f} val_loss {vl:.3f} val_acc {vacc:.3f}")
        if vacc > best:
            best = vacc; torch.save(model.state_dict(), "model.pth")

    # test: sadece bir kere, en iyi modelle
    model.load_state_dict(torch.load("model.pth", map_location=dev))
    _, tacc, preds, ys = run_eval(model, te)
    print(classification_report(ys, preds, target_names=classes, digits=3))
    print("Test acc:", round(tacc, 4), "| MCC:", round(matthews_corrcoef(ys, preds), 4))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["tl"], label="train"); ax[0].plot(hist["vl"], label="val"); ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(hist["va"]); ax[1].set_title("Val accuracy")
    fig.savefig("egri.png", dpi=150)
    cm = confusion_matrix(ys, preds)
    fig, ax = plt.subplots(figsize=(6, 5)); ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45); ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.tight_layout(); fig.savefig("confusion.png", dpi=150)

if __name__ == "__main__":
    main()  