"""
Train a noise-robust YAMNet embedding classifier head for cockpit audio distress.

Uses strictly DISJOINT splits from eval_audio_datasets.py (zero data leakage):
  - FSD50K:      dev_audio (dev.csv) ONLY   [eval uses eval_audio / eval.csv]
  - ESC-50:      folds 3, 4, 5 ONLY         [eval uses folds 1, 2]
  - AeroSonicDB: folds 1,2,3,4,7,8 ONLY     [eval uses folds 0,5,6,9; test untouched]

Classes:
  0 = normal / hard negative (speech, laughter, cough, sneeze, snore, siren, alarm, aircraft)
  1 = crying / sobbing / crying_baby
  2 = screaming

Saves pure NumPy weights to models/yamnet_distress_head.npz so AudioDetector
can run inference in <0.1 ms with zero scikit-learn runtime dependency.

Run: python train_audio_distress_head.py
"""
import json
import os
import time
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
TFHUB_CACHE = MODELS_DIR / "tfhub_cache"
TFHUB_CACHE.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TFHUB_CACHE_DIR", str(TFHUB_CACHE))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import librosa
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier

SR = 16000
WINDOW_SAMPLES = SR  # 1.0 s
MAX_CLIP_SECONDS = 5.0
MIN_WINDOW_RMS = 0.003
RNG = np.random.default_rng(42)

TRAIN_ESC_FOLDS = {3, 4, 5}
TRAIN_AERO_FOLDS = {"1", "2", "3", "4", "7", "8"}

CACHE_PATH = MODELS_DIR / "yamnet_distress_train_cache.npz"
OUT_HEAD_PATH = MODELS_DIR / "yamnet_distress_head.npz"


def labels_set(val) -> set:
    return {tok.strip() for tok in str(val).split(",") if tok.strip()}


def load_clip(path: Path, max_seconds: float = MAX_CLIP_SECONDS) -> np.ndarray:
    try:
        audio, _ = librosa.load(str(path), sr=SR, mono=True, duration=max_seconds)
        return np.asarray(audio, dtype=np.float32)
    except Exception:
        return np.empty(0, dtype=np.float32)


def select_active_windows(audio: np.ndarray, max_windows: int = 2) -> list:
    """Pick up to max_windows highest-energy 1.0s windows (0.5s hop) above MIN_WINDOW_RMS."""
    if audio.size == 0:
        return []
    if len(audio) < WINDOW_SAMPLES:
        padded = np.pad(audio, (0, WINDOW_SAMPLES - len(audio)))
        rms = float(np.sqrt(np.mean(padded ** 2)))
        return [padded.astype(np.float32)] if rms >= MIN_WINDOW_RMS else []

    candidates = []
    hop = SR // 2
    for start in range(0, len(audio) - WINDOW_SAMPLES + 1, hop):
        win = audio[start:start + WINDOW_SAMPLES]
        rms = float(np.sqrt(np.mean(win ** 2)))
        if rms >= MIN_WINDOW_RMS:
            candidates.append((rms, win.astype(np.float32)))

    if not candidates:
        return []

    candidates.sort(key=lambda item: item[0], reverse=True)
    # Keep top energy windows spread apart when possible
    chosen = []
    for _, win in candidates:
        chosen.append(win)
        if len(chosen) >= max_windows:
            break
    return chosen


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    if len(noise) < len(signal):
        reps = int(np.ceil(len(signal) / max(len(noise), 1)))
        noise = np.tile(noise, reps)
    start = int(RNG.integers(0, max(1, len(noise) - len(signal) + 1)))
    noise_seg = noise[start:start + len(signal)].astype(np.float32)

    sig_rms = float(np.sqrt(np.mean(signal ** 2))) + 1e-8
    noise_rms = float(np.sqrt(np.mean(noise_seg ** 2))) + 1e-8
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    mixed = signal + noise_seg * (target_noise_rms / noise_rms)
    peak = float(np.max(np.abs(mixed))) if mixed.size else 1.0
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32)


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-8)


def load_yamnet():
    import tensorflow_hub as hub
    local_yamnet = MODELS_DIR / "yamnet"
    if (local_yamnet / "saved_model.pb").is_file() or (local_yamnet / "saved_model.pbtxt").is_file():
        return hub.load(str(local_yamnet))
    return hub.load("https://tfhub.dev/google/yamnet/1")


def extract_embedding(yamnet, window: np.ndarray) -> np.ndarray:
    _, embeddings, _ = yamnet(window)
    emb = np.mean(embeddings.numpy(), axis=0).astype(np.float32)
    return emb


def collect_disjoint_clips():
    raw = BASE_DIR / "datasets" / "raw"

    # --- 1) FSD50K dev ONLY ---
    fsd_csv = raw / "FSD50K" / "FSD50K.ground_truth" / "dev.csv"
    fsd_dir = raw / "FSD50K" / "FSD50K.dev_audio"
    fsd_df = pd.read_csv(fsd_csv)

    pos_scream = []
    pos_cry = []
    neg_buckets = {
        "Laughter": [],
        "Cough": [],
        "Siren_Alarm": [],
        "Speech": [],
        "Other": [],
    }
    laugh_excl = {"Laughter", "Giggle", "Chuckle_chortle"}
    distress_excl = {
        "Screaming", "Crying_and_sobbing", "Groan", "Whimper",
        "Wail_moan", "Shout", "Yell", "Screaming",
    }

    for _, row in fsd_df.iterrows():
        lset = labels_set(row["labels"])
        wav = fsd_dir / f"{row['fname']}.wav"
        if not wav.exists():
            continue

        if "Screaming" in lset and not (laugh_excl & lset) and len(pos_scream) < 250:
            pos_scream.append((2, f"fsd_dev_{row['fname']}", "FSD_dev:Screaming", wav))
        elif "Crying_and_sobbing" in lset and not (laugh_excl & lset) and len(pos_cry) < 110:
            pos_cry.append((1, f"fsd_dev_{row['fname']}", "FSD_dev:Crying", wav))
        elif not (distress_excl & lset):
            if "Laughter" in lset and len(neg_buckets["Laughter"]) < 320:
                neg_buckets["Laughter"].append((0, f"fsd_dev_{row['fname']}", "FSD_dev:Laughter", wav))
            elif (
                {"Siren", "Alarm", "Vehicle_horn_and_car_horn_and_honking", "Car_alarm", "Smoke_detector_and_smoke_alarm"} & lset
            ) and len(neg_buckets["Siren_Alarm"]) < 380:
                neg_buckets["Siren_Alarm"].append((0, f"fsd_dev_{row['fname']}", "FSD_dev:Siren_Alarm", wav))
            elif "Cough" in lset and len(neg_buckets["Cough"]) < 140:
                neg_buckets["Cough"].append((0, f"fsd_dev_{row['fname']}", "FSD_dev:Cough", wav))
            elif "Speech" in lset and len(neg_buckets["Speech"]) < 320:
                neg_buckets["Speech"].append((0, f"fsd_dev_{row['fname']}", "FSD_dev:Speech", wav))
            elif ({"Music", "Applause", "Sneeze", "Snoring", "Engine"} & lset) and len(neg_buckets["Other"]) < 150:
                neg_buckets["Other"].append((0, f"fsd_dev_{row['fname']}", "FSD_dev:Other", wav))

    # --- 2) ESC-50 folds 3, 4, 5 ONLY (eval uses folds 1 & 2) ---
    esc_csv = raw / "ESC-50" / "ESC-50-master" / "meta" / "esc50.csv"
    esc_dir = raw / "ESC-50" / "ESC-50-master" / "audio"
    esc_df = pd.read_csv(esc_csv)
    esc_tr = esc_df[esc_df["fold"].isin(TRAIN_ESC_FOLDS)]

    esc_pos = []
    esc_neg = []
    for _, row in esc_tr.iterrows():
        wav = esc_dir / row["filename"]
        if not wav.exists():
            continue
        cat = str(row["category"])
        if cat == "crying_baby":
            esc_pos.append((1, f"esc_{row['filename']}", "ESC_f345:crying_baby", wav))
        elif cat in {
            "laughing", "coughing", "sneezing", "snoring",
            "siren", "clock_alarm", "engine", "airplane", "helicopter",
        }:
            esc_neg.append((0, f"esc_{row['filename']}", f"ESC_f345:{cat}", wav))

    # --- 3) AeroSonicDB folds 1,2,3,4,7,8 ONLY (eval uses 0,5,6,9) ---
    aero_csv = raw / "AeroSonicDB" / "sample_meta.csv"
    aero_root = raw / "AeroSonicDB" / "audio"
    aero_df = pd.read_csv(aero_csv)
    aero_tr = aero_df[(aero_df["class"] == 1) & (aero_df["fold"].astype(str).isin(TRAIN_AERO_FOLDS))]

    aero_clips = []
    for eng, limit in (("Piston", 25), ("Turboprop", 40), ("Turbofan", 60), ("Turboshaft", 5)):
        sub = aero_tr[aero_tr["engtype"] == eng].head(limit)
        for _, row in sub.iterrows():
            cand = aero_root / "audio" / str(row["fold"]) / str(row["filename"])
            if not cand.exists():
                matches = list(aero_root.rglob(str(row["filename"])))
                cand = matches[0] if matches else cand
            if cand.exists():
                aero_clips.append((0, f"aero_{row['filename']}", f"Aero_tr:{eng}", cand))

    neg_all = []
    for lst in neg_buckets.values():
        neg_all.extend(lst)
    neg_all.extend(esc_neg)
    neg_all.extend(aero_clips)

    pos_all = pos_scream + pos_cry + esc_pos
    return pos_all, neg_all, aero_clips


def build_or_load_embeddings(use_cache: bool = True):
    pos_all, neg_all, aero_clips = collect_disjoint_clips()
    print(
        f"Collected disjoint clips: {len(pos_all)} positive "
        f"(scream={sum(1 for c in pos_all if c[0]==2)}, cry={sum(1 for c in pos_all if c[0]==1)}), "
        f"{len(neg_all)} negative (incl. {len(aero_clips)} aircraft)."
    )

    existing_groups = set()
    X_list, y_list, g_list, n_list, s_list = [], [], [], [], []
    if use_cache and CACHE_PATH.exists():
        print(f"Loading cached training embeddings from {CACHE_PATH}...")
        with np.load(str(CACHE_PATH), allow_pickle=False) as d:
            X_old = d["X"].astype(np.float32)
            y_old = d["y"].astype(np.int64)
            g_old = d["groups"]
            n_old = d["is_noisy"].astype(bool)
            s_old = d["sources"]
            X_list.extend(X_old)
            y_list.extend(y_old.tolist())
            g_list.extend(g_old.tolist())
            n_list.extend(n_old.tolist())
            s_list.extend(s_old.tolist())
            existing_groups = set(str(g) for g in g_old.tolist())

    pos_new = [c for c in pos_all if c[1] not in existing_groups]
    neg_new = [c for c in neg_all if c[1] not in existing_groups]

    if not pos_new and not neg_new and X_list:
        print(f"Cache already up-to-date ({len(X_list)} windows).")
        return (
            np.vstack(X_list).astype(np.float32),
            np.asarray(y_list, dtype=np.int64),
            np.asarray(g_list),
            np.asarray(n_list, dtype=bool),
            np.asarray(s_list),
        )

    print(f"Delta to extract: {len(pos_new)} new positive, {len(neg_new)} new negative clips.")
    print("Loading YAMNet for embedding extraction...")
    yamnet = load_yamnet()

    print("Preloading AeroSonicDB aircraft noise pool for SNR augmentation...")
    noise_pool = []
    for _, _, _, p in aero_clips:
        w = load_clip(p)
        if w.size >= SR:
            noise_pool.append(w)
    print(f"Aircraft noise pool ready: {len(noise_pool)} clips.")

    t0 = time.perf_counter()

    def add_sample(emb, label, group, noisy, src):
        X_list.append(emb)
        y_list.append(label)
        g_list.append(group)
        n_list.append(noisy)
        s_list.append(src)

    snr_choices = [10.0, 5.0, 2.0, 0.0, -2.0]
    if pos_new:
        print(f"Extracting embeddings for {len(pos_new)} new positive clips (clean + SNR)...")
        for idx, (label, group, src, path) in enumerate(pos_new):
            audio = load_clip(path)
            windows = select_active_windows(audio, max_windows=2)
            for win in windows:
                add_sample(extract_embedding(yamnet, win), label, group, False, src)
                if noise_pool:
                    for _ in range(2):
                        noise = noise_pool[int(RNG.integers(0, len(noise_pool)))]
                        snr = float(snr_choices[int(RNG.integers(0, len(snr_choices)))])
                        mixed = mix_at_snr(win, noise, snr)
                        add_sample(extract_embedding(yamnet, mixed), label, group, True, f"{src}_snr")
            if (idx + 1) % 75 == 0 or (idx + 1) == len(pos_new):
                print(f"  Positives: {idx + 1}/{len(pos_new)} ({time.perf_counter() - t0:.1f}s)")

    if neg_new:
        print(f"Extracting embeddings for {len(neg_new)} new negative clips (clean + noisy hard negatives)...")
        for idx, (label, group, src, path) in enumerate(neg_new):
            audio = load_clip(path)
            windows = select_active_windows(audio, max_windows=1)
            is_aero = src.startswith("Aero_tr:")
            for win in windows:
                add_sample(extract_embedding(yamnet, win), label, group, False, src)
                if not is_aero and noise_pool and RNG.random() < 0.65:
                    noise = noise_pool[int(RNG.integers(0, len(noise_pool)))]
                    snr = float(snr_choices[int(RNG.integers(0, len(snr_choices)))])
                    mixed = mix_at_snr(win, noise, snr)
                    add_sample(extract_embedding(yamnet, mixed), label, group, True, f"{src}_snr")
            if (idx + 1) % 150 == 0 or (idx + 1) == len(neg_new):
                print(f"  Negatives: {idx + 1}/{len(neg_new)} ({time.perf_counter() - t0:.1f}s)")

    X = np.vstack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    groups = np.asarray(g_list)
    is_noisy = np.asarray(n_list, dtype=bool)
    sources = np.asarray(s_list)

    np.savez_compressed(
        str(CACHE_PATH),
        X=X,
        y=y,
        groups=groups,
        is_noisy=is_noisy,
        sources=sources,
    )
    print(f"Saved embedding cache ({len(X)} windows) to {CACHE_PATH} in {time.perf_counter() - t0:.1f}s.")
    return X, y, groups, is_noisy, sources


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def pick_threshold(probs_val: np.ndarray, y_val: np.ndarray, noisy_val: np.ndarray, sources_val=None):
    """Maximize recall on combined clean+noisy validation while strictly keeping FPR low."""
    y_bin = (y_val > 0).astype(int)
    distress_prob = probs_val[:, 1] + probs_val[:, 2]

    aero_mask = np.zeros(len(y_val), dtype=bool)
    if sources_val is not None:
        aero_mask = np.array([str(s).startswith("Aero_tr:") for s in sources_val], dtype=bool)

    clean_neg = (y_bin == 0) & (~noisy_val)
    noisy_neg = (y_bin == 0) & noisy_val

    best = None
    for thr in np.linspace(0.30, 0.98, 137):
        pred = (distress_prob >= thr).astype(int)
        fpr_clean = float(pred[clean_neg].mean()) if np.any(clean_neg) else 0.0
        fpr_noisy = float(pred[noisy_neg].mean()) if np.any(noisy_neg) else 0.0
        fpr_all = float(pred[y_bin == 0].mean()) if np.any(y_bin == 0) else 0.0
        fpr_aero = float(pred[aero_mask].mean()) if np.any(aero_mask) else 0.0
        rec = float(recall_score(y_bin, pred, zero_division=0))
        prec = float(precision_score(y_bin, pred, zero_division=0))
        f1 = float(f1_score(y_bin, pred, zero_division=0))

        # Strict safety constraint: <= 4.5% clean FPR, 0% aircraft FPR, <= 5.0% overall FPR.
        # (AudioDetector also adds 2-window temporal confirmation and AudioSet class vetoes at runtime.)
        if fpr_clean <= 0.045 and fpr_aero == 0.0 and fpr_all <= 0.05:
            score_tuple = (f1, rec, -fpr_all)
            if best is None or score_tuple > best[0]:
                best = (score_tuple, True, float(thr), rec, prec, f1, fpr_clean, fpr_noisy, fpr_all, fpr_aero)

    if best is None:
        # Relax slightly to <= 3% clean FPR (never allow 20% FPR!)
        for thr in np.linspace(0.50, 0.99, 99):
            pred = (distress_prob >= thr).astype(int)
            fpr_clean = float(pred[clean_neg].mean()) if np.any(clean_neg) else 0.0
            fpr_noisy = float(pred[noisy_neg].mean()) if np.any(noisy_neg) else 0.0
            fpr_all = float(pred[y_bin == 0].mean()) if np.any(y_bin == 0) else 0.0
            fpr_aero = float(pred[aero_mask].mean()) if np.any(aero_mask) else 0.0
            if fpr_clean <= 0.03 and fpr_all <= 0.06:
                rec = float(recall_score(y_bin, pred, zero_division=0))
                prec = float(precision_score(y_bin, pred, zero_division=0))
                f1 = float(f1_score(y_bin, pred, zero_division=0))
                score_tuple = (f1, rec, -fpr_all)
                if best is None or score_tuple > best[0]:
                    best = (score_tuple, False, float(thr), rec, prec, f1, fpr_clean, fpr_noisy, fpr_all, fpr_aero)

    if best is None:
        return (False, 0.95, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)
    return best[1:]


def train_and_select(X, y, groups, is_noisy, sources=None):
    X_norm = l2_normalize_rows(X)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, val_idx = next(gss.split(X_norm, y, groups))

    X_tr, y_tr = X_norm[train_idx], y[train_idx]
    X_va, y_va = X_norm[val_idx], y[val_idx]
    noisy_va = is_noisy[val_idx]
    sources_va = sources[val_idx] if sources is not None else None

    print(
        f"\nTrain windows: {len(X_tr)} (pos={int((y_tr>0).sum())}, neg={int((y_tr==0).sum())}) | "
        f"Val windows: {len(X_va)} (pos={int((y_va>0).sum())}, neg={int((y_va==0).sum())})"
    )

    candidates = []

    print("\n--- Candidate 1: L2 LogisticRegression (well-calibrated, natural prior) ---")
    for cw in (None, "balanced"):
        for C in (0.1, 0.3, 0.7, 1.0, 2.0, 5.0):
            clf = LogisticRegression(
                C=C,
                class_weight=cw,
                max_iter=1000,
                random_state=42,
            )
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_va)
            met_strict, thr, rec, prec, f1, fpr_c, fpr_n, fpr_a, fpr_air = pick_threshold(
                probs, y_va, noisy_va, sources_va
            )
            tag = f"LR(C={C},cw={cw})"
            print(
                f"  {tag:<24} | ok={int(met_strict)} | thr={thr:.3f} | rec={rec*100:5.1f}% | "
                f"prec={prec*100:5.1f}% | F1={f1:.3f} | FPR(c/n/all/air)={fpr_c*100:.1f}%/{fpr_n*100:.1f}%/{fpr_a*100:.1f}%/{fpr_air*100:.1f}%"
            )
            candidates.append((met_strict, f1, rec, "linear", (C, cw), tag, thr, rec, prec, f1, fpr_c, fpr_n, fpr_a, fpr_air))

    print("\n--- Candidate 2: Compact MLP (64 ReLU) ---")
    for alpha in (0.2, 0.5, 1.0, 2.0):
        mlp = MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            alpha=alpha,
            learning_rate_init=1e-3,
            max_iter=300,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42,
        )
        mlp.fit(X_tr, y_tr)
        probs = mlp.predict_proba(X_va)
        met_strict, thr, rec, prec, f1, fpr_c, fpr_n, fpr_a, fpr_air = pick_threshold(
            probs, y_va, noisy_va, sources_va
        )
        tag = f"MLP(64,alpha={alpha})"
        print(
            f"  {tag:<24} | ok={int(met_strict)} | thr={thr:.3f} | rec={rec*100:5.1f}% | "
            f"prec={prec*100:5.1f}% | F1={f1:.3f} | FPR(c/n/all/air)={fpr_c*100:.1f}%/{fpr_n*100:.1f}%/{fpr_a*100:.1f}%/{fpr_air*100:.1f}%"
        )
        candidates.append((met_strict, f1, rec, "mlp", (alpha,), tag, thr, rec, prec, f1, fpr_c, fpr_n, fpr_a, fpr_air))

    # Strictly prefer models satisfying the low-FPR safety constraint, then highest F1 & recall.
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    met_strict, _, _, head_type, params, desc, thr, rec, prec, f1, fpr_c, fpr_n, fpr_a, fpr_air = candidates[0]
    print(
        f"\nSelected best model: {desc} (strict_fpr={met_strict}) | thr={thr:.3f} | "
        f"val F1={f1:.3f} | rec={rec*100:.1f}% | prec={prec*100:.1f}% | air_FPR={fpr_air*100:.1f}%"
    )

    # Refit selected architecture on ALL disjoint dev/train data for final artifact
    if head_type == "linear":
        C, cw = params
        final_model = LogisticRegression(
            C=C,
            class_weight=cw,
            max_iter=1000,
            random_state=42,
        )
        final_model.fit(X_norm, y)
        payload = {
            "head_type": np.array("linear"),
            "classes": np.array(["normal", "crying", "screaming"]),
            "W": final_model.coef_.T.astype(np.float32),       # (1024, 3)
            "b": final_model.intercept_.astype(np.float32),    # (3,)
        }
    else:
        (alpha,) = params
        final_model = MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            alpha=alpha,
            learning_rate_init=1e-3,
            max_iter=300,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42,
        )
        final_model.fit(X_norm, y)
        payload = {
            "head_type": np.array("mlp"),
            "classes": np.array(["normal", "crying", "screaming"]),
            "W1": final_model.coefs_[0].astype(np.float32),      # (1024, 64)
            "b1": final_model.intercepts_[0].astype(np.float32), # (64,)
            "W2": final_model.coefs_[1].astype(np.float32),      # (64, 3)
            "b2": final_model.intercepts_[1].astype(np.float32), # (3,)
        }

    # Single-window trigger threshold slightly stricter than 2-consecutive-window temporal threshold
    single_thr = float(min(0.97, max(thr + 0.08, 0.85)))
    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "model_desc": desc,
        "head_type": head_type,
        "strict_fpr_met": bool(met_strict),
        "n_windows_total": int(len(X)),
        "n_windows_pos": int((y > 0).sum()),
        "n_windows_neg": int((y == 0).sum()),
        "val_threshold": round(thr, 3),
        "single_window_threshold": round(single_thr, 3),
        "val_recall_pct": round(rec * 100.0, 2),
        "val_precision_pct": round(prec * 100.0, 2),
        "val_f1": round(f1, 4),
        "val_fpr_clean_pct": round(fpr_c * 100.0, 2),
        "val_fpr_noisy_pct": round(fpr_n * 100.0, 2),
        "val_fpr_aircraft_pct": round(fpr_air * 100.0, 2),
        "splits": {
            "fsd50k_train": "dev_audio (dev.csv)",
            "esc50_train_folds": sorted(TRAIN_ESC_FOLDS),
            "aerosonicdb_train_folds": sorted(TRAIN_AERO_FOLDS),
        },
    }
    payload["threshold"] = np.array(thr, dtype=np.float32)
    payload["single_window_threshold"] = np.array(single_thr, dtype=np.float32)
    payload["meta_json"] = np.array(json.dumps(meta))

    np.savez_compressed(str(OUT_HEAD_PATH), **payload)
    report_path = LOGS_DIR / f"yamnet_head_train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    report_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Saved trained head: {OUT_HEAD_PATH}")
    print(f"Saved train report: {report_path}")
    return meta


def main():
    X, y, groups, is_noisy, sources = build_or_load_embeddings(use_cache=True)
    train_and_select(X, y, groups, is_noisy, sources=sources)


if __name__ == "__main__":
    main()
