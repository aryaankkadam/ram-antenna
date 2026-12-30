#!/usr/bin/env python3
"""
Train Shri Ram APS RF AI Chat Intent Classifier (v3 — 240+ samples, 15 intents).
Exports compact JSON weights to src/lib/chatModelWeights.json for zero-latency
multi-turn in-browser inference in aiChatEngine.ts, aiCore.ts, and AnalyzerChat.tsx.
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
        "design 5.8 ghz antenna for drone fpv",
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
        "what about on rogers ro4003c at 3.5 ghz",
        "size a patch for 10 ghz x band",
        "i need to build a 2.4 ghz wifi antenna step by step",
        "calculate dimensions w and l for 5.8 ghz",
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
        "why is my vswr 2.8 and how to lower it",
        "improve return loss at port 1",
        "how to match feed impedance to 50 ohms",
        "my reflection is too high what to adjust",
        "steps to fix impedance mismatch",
        "how to optimize inset cut depth",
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
        "what changes resonant frequency f0",
        "patch length change for 100 mhz shift",
        "why did f0 move after soldering sma",
        "bring resonance down to 2.45 ghz",
        "calibrate center frequency",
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
        "why is microstrip patch bandwidth so narrow",
        "how to get 500 mhz bandwidth at 5.8 ghz",
        "parasitic patch or slot for dual band wideband",
        "tricks to increase impedance bandwidth",
        "how much does substrate thickness h widen bw",
        "widen -10 db return loss band",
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
        "how to get 12 dbi gain from patch array",
        "why is radiation efficiency only 60 percent",
        "improve realized gain and front to back ratio",
        "how does ground plane size affect radiation pattern",
        "reduce dielectric loss to boost gain",
        "make radiation pattern more directive",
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
        "why is s12 high in my dual port antenna",
        "how far apart should mimo elements be spaced",
        "defected ground structure dgs for isolation",
        "reduce cross talk between adjacent patches",
        "how to achieve -25 db isolation",
        "mimo envelope correlation coefficient tips",
        "orthogonal polarization for better s21 isolation",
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
        "what happens if i switch from fr4 to rogers",
        "is fr4 okay for 5.8 ghz",
        "compare dielectric constant and loss tangent",
        "best laminate for low loss mmwave",
        "ceramic alumina vs rogers vs fr4",
        "what thickness 0.8 mm vs 1.6 mm should i use",
        "substrate recommendation for 2.45 ghz",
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
        "what is effective aperture and radiation resistance",
        "how is bandwidth calculated from s11 curve",
        "explain half power beamwidth hpbw",
        "what is surface wave loss q sw",
        "explain smith chart real and imaginary impedance",
        "what is total efficiency vs radiation efficiency",
        "define directivity vs gain",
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
        "how does prototype show my uploaded image",
        "can i paste a screenshot with ctrl v",
        "how does plot digitizer extract s11 curve",
        "what does ocr read from my image",
        "explain my analyzed antenna report",
        "how was the analyzer model trained",
        "verify accuracy of analyzer predictions",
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
        "how to import bas file in cst",
        "does cst file include farfield monitor and discrete port",
        "generate cst file from analyzer result",
        "how to pair desktop kit with cst",
        "save cst project automatically",
        "cst microwave studio simulation steps",
        "export project to cst",
    ],
    "matlab_workflow": [
        "how to verify results in matlab antenna toolbox",
        "run matlab script on my pc",
        "export matlab m code from analyzer or studio",
        "connect matlab desktop bridge",
        "verify antenna gain and s11 in matlab",
        "download matlab script",
        "open in matlab",
        "create matlab 3d antenna project file",
        "plot s11 and radiation pattern in matlab",
        "how to run m file in matlab antenna toolbox",
        "generate matlab file from analyzer",
        "verify f0 and gain in matlab",
        "load matlab script into editor",
        "matlab sparameters and pattern commands",
        "connect matlab solver",
    ],
    "research_paper": [
        "how to generate ieee research paper with low plagiarism",
        "create research paper from analyzer results",
        "add photos and result graphs to paper and export latex",
        "paraphrase paper under 10 percent similarity",
        "write ieee paper for my antenna",
        "export tex or pdf research paper",
        "edit paper title abstract and add figures",
        "how to attach design image and vna photo to paper",
        "download latex tex file for ieee conference",
        "keep plagiarism below 10 percent",
        "generate paper from current design",
        "edit authors affiliation and references",
        "print or save paper as pdf",
        "open 06 paper studio",
        "create paper for my uploaded antenna",
    ],
    "topology_compare": [
        "compare patch vs dipole vs monopole vs yagi",
        "difference between vivaldi horn and helical antenna",
        "when to use pifa vs meander vs fractal",
        "what is a dra or metamaterial or leaky wave antenna",
        "which antenna type should i choose",
        "compare horn vs parabolic dish vs array",
        "difference between bowtie and slot antenna",
        "patch vs vivaldi which is better for wideband",
        "dipole vs monopole gain and ground plane",
        "compare helical vs spiral for circular polarization",
        "when should i use phased array vs massive mimo",
        "what are all 34 antenna types in designer",
        "difference between inset patch and slot patch",
        "compare reflectarray vs parabolic reflector",
        "best antenna for drone vs satellite vs iot",
    ],
    "workspace_app": [
        "sort and organize my workspace files",
        "how to install website as app on phone or pc",
        "how to switch between studio and junsan theme",
        "clear temporary cache or connect gemini key",
        "install app pwa on android or desktop",
        "change website theme",
        "organize my projects",
        "how to add gemini api key",
        "use junsan archive theme",
        "download desktop kit zip",
        "reset browser cache",
        "how to use ai organizer",
        "install shri ram aps app",
        "switch between two themes",
        "open workspace settings",
    ],
    "greeting": [
        "hi hello hey who are you",
        "what can you do as my rf assistant",
        "help me get started with shri ram aps",
        "good morning assistant",
        "hello ai",
        "hey bro help me",
        "who built you",
        "hi gemini style assistant",
        "can you help me with my antenna project",
        "good evening",
        "hey there",
        "what are your capabilities",
        "how can you guide me",
        "namaste",
        "start chatting",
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
        max_features=1200,
    )
    X = vec.fit_transform(texts)
    clf = LogisticRegression(C=10.0, max_iter=2000, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, labels, cv=cv)
    clf.fit(X, labels)

    print(f"Trained v3 RF AI Chat Classifier on {len(texts)} samples across {len(clf.classes_)} intents")
    print(f"  Vocab size: {len(vec.vocabulary_)} | 5-fold Stratified CV accuracy: {scores.mean()*100:.1f}%")

    vocab = {k: int(v) for k, v in sorted(vec.vocabulary_.items(), key=lambda kv: kv[1])}
    payload = {
        "version": 3,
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
