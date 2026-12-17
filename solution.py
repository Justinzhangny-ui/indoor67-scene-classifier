# DAML AITP Fall 26 - Team 24 - MIT Indoor67 scene classifier
# ImageNet-only pretrained EVA02-Base (timm: MIM on ImageNet-22k, fine-tuned IN-22k -> IN-1k). No Places/SUN/Indoor67 weights.
# AI assistance: drafted with Claude (Anthropic). Seeds fixed below.
import os, glob, random, time, hashlib, json
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import torchvision.transforms as T

SEED = 42
def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all()
CFG = dict(model='eva02_base_patch14_448.mim_in22k_ft_in22k_in1k', img=448, bs=16, epochs=10, lr=4e-5, wd=0.05,
           label_smoothing=0.1, val_frac=0.15, probe_epochs=2, refit_full=True, workers=4)
DATA = os.path.dirname(sorted(glob.glob('/kaggle/input/**/train.csv', recursive=True))[0])
OUT = '/kaggle/working'
device = 'cuda'
print(DATA, torch.__version__, timm.__version__, torch.cuda.get_device_name(0), CFG, flush=True)

train_df = pd.read_csv(f'{DATA}/train.csv'); test_df = pd.read_csv(f'{DATA}/test.csv')
cdf = pd.read_csv(f'{DATA}/classes.csv'); classes = cdf[cdf.columns[-1] if 'label' not in cdf.columns else 'label'].astype(str).tolist()
c2i = {c: i for i, c in enumerate(classes)}
train_df['y'] = train_df['label'].map(c2i)
assert train_df['y'].notna().all() and len(classes) == 67, (len(classes), classes[:3])
def resolve(p):
    for base in [os.path.join(DATA, 'images'), DATA, os.path.join(DATA, 'images', 'images')]:
        q = os.path.join(base, p)
        if os.path.exists(q): return q
    hits = glob.glob(f'{DATA}/**/{os.path.basename(p)}', recursive=True)
    if hits: return hits[0]
    raise FileNotFoundError(p)
train_df['path'] = train_df['file_path'].map(resolve); test_df['path'] = test_df['file_path'].map(resolve)
tr_df, va_df = train_test_split(train_df, test_size=CFG['val_frac'], stratify=train_df['y'], random_state=SEED)
print('train/val/test', len(tr_df), len(va_df), len(test_df), flush=True)

_m = timm.create_model(CFG['model'], pretrained=True, num_classes=67)
dcfg = timm.data.resolve_data_config({}, model=_m); MEAN, STD = dcfg['mean'], dcfg['std']; del _m
S = CFG['img']
train_tf = T.Compose([T.RandomResizedCrop(S, scale=(0.35, 1.0)), T.RandomHorizontalFlip(),
                      T.RandAugment(num_ops=2, magnitude=9), T.ToTensor(), T.Normalize(MEAN, STD), T.RandomErasing(p=0.25)])
eval_tf = T.Compose([T.Resize(S), T.CenterCrop(S), T.ToTensor(), T.Normalize(MEAN, STD)])
class DS(Dataset):
    def __init__(s, df, tf, labels=True): s.p, s.y, s.tf, s.l = df['path'].values, (df['y'].values if labels else None), tf, labels
    def __len__(s): return len(s.p)
    def __getitem__(s, i):
        x = s.tf(Image.open(s.p[i]).convert('RGB'))
        return (x, int(s.y[i])) if s.l else x
def loader(df, tf, shuffle, labels=True, bs=None):
    return DataLoader(DS(df, tf, labels), batch_size=bs or CFG['bs'], shuffle=shuffle, num_workers=CFG['workers'],
                      pin_memory=True, drop_last=shuffle)

@torch.no_grad()
def predict(model, df, labels=False, tta=True):
    model.eval(); outs = []
    for b in loader(df, eval_tf, False, labels, bs=32):
        x = (b[0] if labels else b).to(device)
        with torch.autocast('cuda', dtype=torch.float16):
            p = model(x).float().softmax(1)
            if tta: p = (p + model(torch.flip(x, dims=[3])).float().softmax(1)) / 2
        outs.append(p.cpu())
    return torch.cat(outs).numpy()

def train(df, epochs, lr, freeze=False, val=None, tag=''):
    seed_all()
    model = timm.create_model(CFG['model'], pretrained=True, num_classes=67).to(device)
    if freeze:
        for n, p in model.named_parameters(): p.requires_grad = n.startswith('head')
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=CFG['wd'])
    dl = loader(df, train_tf, True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl), pct_start=0.1)
    crit = nn.CrossEntropyLoss(label_smoothing=CFG['label_smoothing'])
    scaler = torch.cuda.amp.GradScaler(); hist = []
    for ep in range(epochs):
        model.train(); t0 = time.time(); tl = 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16): loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); tl += loss.item()
        msg = dict(tag=tag, epoch=ep + 1, train_loss=round(tl / len(dl), 4), sec=round(time.time() - t0))
        if val is not None and (ep + 1 == epochs or (ep + 1) % 2 == 0):
            msg['val_acc'] = round(float((predict(model, val, True).argmax(1) == val['y'].values).mean()), 4)
        print(msg, flush=True); hist.append(msg)
    return model, hist

# Experiment 1: baseline = frozen backbone, linear head
base, h_base = train(tr_df, CFG['probe_epochs'], 1e-3, freeze=True, val=va_df, tag='linear_probe')
del base; torch.cuda.empty_cache()
# Experiment 2: full fine-tune with augmentation + label smoothing
ft, h_ft = train(tr_df, CFG['epochs'], CFG['lr'], val=va_df, tag='finetune')
val_acc = float((predict(ft, va_df, True).argmax(1) == va_df['y'].values).mean())
print('FINAL VAL ACC (hflip TTA):', val_acc, flush=True)
json.dump(dict(cfg=CFG, seed=SEED, baseline=h_base, finetune=h_ft, final_val_acc=val_acc), open(f'{OUT}/experiments.json', 'w'), indent=2)

def write_sub(model, name):
    probs = predict(model, test_df)
    sub = pd.DataFrame({'id': test_df['id'], 'label': [classes[i] for i in probs.argmax(1)]})
    ss = pd.read_csv(f'{DATA}/sample_submission.csv')
    sub = ss[['id']].merge(sub, on='id', how='left'); assert sub['label'].notna().all() and len(sub) == len(ss)
    sub.to_csv(f'{OUT}/{name}.csv', index=False); np.save(f'{OUT}/{name}_probs.npy', probs)
    torch.save(model.state_dict(), f'{OUT}/{name}_weights.pt')
    sha = hashlib.sha256(open(f'{OUT}/{name}_weights.pt', 'rb').read()).hexdigest()
    open(f'{OUT}/{name}_weights.sha256', 'w').write(sha); print(name, 'sha256', sha, flush=True)
write_sub(ft, 'submission_trainsplit')       # model validated above
# Final: refit same recipe on all labeled training images
if CFG['refit_full']:
    del ft; torch.cuda.empty_cache()
    full, _ = train(train_df, CFG['epochs'], CFG['lr'], tag='refit_full')
    write_sub(full, 'submission')
print('DONE', flush=True)
