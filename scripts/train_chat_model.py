#!/usr/bin/env python3
"""
Train Shri Ram APS RF AI Chat Intent Classifier (TF-IDF char+word + Logistic Regression).
Exports compact JSON weights to src/lib/chatModelWeights.json for zero-latency
in-browser inference in aiCore.ts and AnalyzerChat.tsx.
"""

from __future__ import annotations

import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "src" / "lib" / "chatModelWeights.json"

INTENT_EXAMPLES: dict[str, list[str]] = {
    "design_antenna": [
        "design a patch antenna at 2.45 ghz",
        "design 5.8 ghz antenna for drone",
        "recommend an antenna for 28 ghz 5g mmwave",
        "calculate patch width and length for 3.5 ghz on fr4",
        "which antenna is best for long range high gain",
        "compact antenna for iot ble 2.4 ghz",
        "suggest antenna topology for uwb radar",
        "build a circularly polarized gps antenna at 1.575 ghz",
        "how to size a microstrip patch on rogers",
        "give me dimensions for 4.8 ghz patch",
        "design a 915 mhz lora yagi antenna",
        "make an antenna for wifi 6e 6 ghz",
    ],
    "fix_s11_matching": [
        "my s11 is bad only -6 db how to fix",
        "why is return loss poor and vswr too high",
        "how to improve impedance matching to 50 ohm",
        "antenna is not matching at resonant frequency",
        "how to tune inset feed depth y0 for better s11",
        "s11 is above -10 db what should i change",
        "quarter wave transformer matching tips",
        "reduce reflection coefficient and mismatch loss",
        "fix poor s11 and high vswr",
        "how do i get s11 below -20 db",
    ],
    "tune_frequency": [
        "resonant frequency shifted from 2.45 to 2.6 ghz why",
        "how to shift f0 lower or higher on patch",
        "frequency is off after fabrication",
        "how does patch length L affect resonant frequency",
        "tune my antenna to exactly 3.5 ghz",
        "why is measured frequency lower than simulated",
        "shift resonant frequency up or down",
        "how to adjust f0 to target frequency",
        "my resonance is at 2.3 instead of 2.4 ghz",
        "frequency tuning formula for patch",
    ],
    "widen_bandwidth": [
        "bandwidth is too narrow how to increase bw",
        "how to make patch antenna wideband or uwb",
        "increase -10 db bandwidth of microstrip antenna",
        "does thicker substrate h improve bandwidth",
        "u slot or e shaped patch for wider bandwidth",
        "fractional bandwidth is only 2 percent how to boost",
        "how to widen antenna bandwidth",
        "make my antenna cover wider frequency band",
        "improve bw without losing gain",
    ],
    "improve_gain_pattern": [
        "how to increase antenna gain and directivity",
        "gain is low why is efficiency dropping",
        "explain radiation pattern e plane h plane hpbw",
        "difference between directivity gain and realized gain",
        "how to reduce side lobes and improve front to back ratio",
        "2x2 or 4x4 array to increase gain",
        "why does fr4 lose gain at high frequency",
        "boost gain and radiation efficiency",
        "how to make beamwidth narrower and more directional",
    ],
    "reduce_coupling_mimo": [
        "how to reduce s12 s21 mutual coupling in mimo",
        "port isolation is poor in 2 port array",
        "what is s12 and s21 in two port antenna",
        "decoupling techniques dgs ebg neutralization line",
        "how to get ecc below 0.05 in mimo",
        "improve isolation between port 1 and port 2",
        "reduce mutual coupling s21 below -20 db",
        "mimo port isolation and diversity",
    ],
    "substrate_guide": [
        "which substrate is better fr4 or rogers ro4003c",
        "compare rt duroid 5880 vs f4bme220 vs fr4",
        "what dielectric thickness h should i choose",
        "loss tangent tan delta effect on efficiency",
        "best pcb material for 28 ghz or 10 ghz",
        "difference between fr4 and rogers substrate",
        "which dielectric er is best for patch",
        "choose substrate for high frequency",
    ],
    "explain_metrics": [
        "explain all measuring parameters s11 vswr gain q factor",
        "what is vswr and how does it relate to s11",
        "explain q rad q diel q cond q total",
        "what is fraunhofer far field distance",
        "explain axial ratio and cross polarization xpd",
        "explain effective permittivity eeff and fringing delta l",
        "what do s11 s12 s21 s22 mean",
        "explain return loss mismatch loss and accepted power",
    ],
    "analyzer_help": [
        "how to analyze my uploaded antenna photo or plot",
        "upload s11 screenshot or cst file to get parameters",
        "how does the analyzer predict frequency from image",
        "what file formats does analyzer support s1p s2p pdf cst",
        "check my current uploaded antenna results",
        "analyze my screenshot or touchstone file",
        "how accurate is the analyzer ml model",
        "read my uploaded antenna design",
    ],
    "cst_workflow": [
        "how to create cst file for my project",
        "export cst studio macro bas mcs file",
        "connect cst studio suite to this website",
        "how to open generated antenna in cst",
        "cst 50 ohm port and boundary setup",
        "download cst project file",
        "open my design in cst microwave studio",
        "run cst macro in cst studio",
    ],
    "matlab_workflow": [
        "how to verify results in matlab antenna toolbox",
        "run matlab script on my pc",
        "export matlab m code from analyzer or studio",
        "connect matlab desktop bridge",
        "verify antenna gain and s11 in matlab",
        "download matlab script",
        "open in matlab",
    ],
    "research_paper": [
        "how to generate ieee research paper with low plagiarism",
        "create research paper from analyzer results",
        "add photos and result graphs to paper and export latex",
        "paraphrase paper under 10 percent similarity",
        "write ieee paper for my antenna",
        "export tex or pdf research paper",
        "edit paper title abstract and add figures",
    ],
    "topology_compare": [
        "compare patch vs dipole vs monopole vs yagi",
        "difference between vivaldi horn and helical antenna",
        "when to use pifa vs meander vs fractal",
        "what is a dra or metamaterial or leaky wave antenna",
        "which antenna type should i choose",
        "compare horn vs parabolic dish vs array",
        "difference between bowtie and slot antenna",
    ],
    "workspace_app": [
        "sort and organize my workspace files",
        "how to install website as app on phone or pc",
        "how to switch between studio and junsan theme",
        "clear temporary cache or connect gemini key",
        "install app pwa on android or desktop",
        "change website theme",
        "organize my projects",
    ],
    "greeting": [
        "hi hello hey who are you",
        "what can you do as my rf assistant",
        "help me get started with shri ram aps",
        "good morning assistant",
        "hello ai",
        "hey bro help me",
        "who built you",
    ],
}


def main() -> None:
    texts, labels = [], []
    for intent, samples in INTENT_EXAMPLES.items():
        for s in samples:
            texts.append(s)
            labels.append(intent)

    vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        lowercase=True,
        sublinear_tf=True,
        min_df=1,
        max_features=700,
    )
    X = vec.fit_transform(texts)
    clf = LogisticRegression(C=12.0, max_iter=2000, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, labels, cv=cv)
    clf.fit(X, labels)

    print(f"Trained RF AI Chat Intent Classifier on {len(texts)} samples across {len(clf.classes_)} intents")
    print(f"  Vocab size: {len(vec.vocabulary_)} | 5-fold Stratified CV accuracy: {scores.mean()*100:.1f}%")

    vocab = {k: int(v) for k, v in sorted(vec.vocabulary_.items(), key=lambda kv: kv[1])}
    payload = {
        "version": 2,
        "cvAccuracy": round(float(scores.mean()), 4),
        "classes": clf.classes_.tolist(),
        "vocab": vocab,
        "idf": [round(float(x), 5) for x in vec.idf_],
        "coef": [[round(float(w), 5) for w in row] for row in clf.coef_],
        "intercept": [round(float(b), 5) for b in clf.intercept_],
    }
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Saved -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
