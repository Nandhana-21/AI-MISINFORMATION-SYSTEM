"""
data_loader.py
==============
Handles loading and validating the fake news dataset.
Supports real CSV files or generates a synthetic dataset for demo/testing.
"""

import os
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification


# ─── Constants ────────────────────────────────────────────────────────────────
REQUIRED_COLUMNS = {"text", "label"}
LABEL_MAP = {0: "FAKE", 1: "REAL", "fake": 0, "real": 1,
             "FAKE": 0, "REAL": 1, "0": 0, "1": 1}


# ─── Synthetic dataset headlines ──────────────────────────────────────────────
FAKE_TEMPLATES = [
    "SHOCKING: Scientists discover 100% guaranteed cure for all diseases using secret herb",
    "You won't believe what the government is HIDING about 5G towers and mind control",
    "Miracle weight loss pill destroys 30 pounds overnight with no diet needed",
    "EXCLUSIVE: Celebrity secretly admits to shocking conspiracy against the public",
    "Scientists BAFFLED by this one weird trick that banks don't want you to know",
    "Breaking: Alien spacecraft confirmed by whistleblower, government covers up truth",
    "This natural remedy DESTROYS cancer cells — doctors are furious and want it banned",
    "URGENT WARNING: New vaccine contains microchip that tracks your every movement",
    "Billionaire reveals the secret formula to unlimited wealth that elites suppress",
    "Shocking expose: The real reason behind every major disaster you never heard",
    "100% proven method to reverse aging discovered, Big Pharma desperately silenced it",
    "Insider leaks bombshell documents proving election was completely rigged by shadow group",
    "Scientists alarmed as miracle food cures diabetes in 3 days with zero side effects",
    "BOMBSHELL: Famous actor confesses to being part of global pedophile ring",
    "Secret NASA footage reveals what's really on the dark side of the moon",
    "This banned documentary exposes the shocking truth about chemtrails poisoning water",
    "Guaranteed way to triple your income with this one secret investment trick",
    "Mainstream media REFUSES to report this terrifying truth about climate change hoax",
    "Ancient remedy rediscovered that CURES every known illness, suppressed for centuries",
    "EXPOSED: The deep state plot to replace the population with obedient clones",
    "Doctors shocked as patient cures stage 4 cancer with baking soda in 7 days",
    "Breaking exclusive: World leaders secretly meeting to plan global economic collapse",
    "This shocking fruit kills 93% of cancer cells in just 72 hours, Harvard confirms",
    "New law quietly passed that will steal your savings accounts starting next month",
    "REVEALED: The truth about fluoride and why the government wants you brainwashed",
    "Miracle mineral supplement reverses autism in children, government tries to hide it",
    "Scientists admit they've been lying about vaccines causing autism for decades",
    "Bombshell leaked email proves global warming data was completely fabricated",
    "Secret society controls every major election, insider reveals the master plan",
    "This man cured HIV with a simple home remedy that pharmaceutical companies suppress",
]

REAL_TEMPLATES = [
    "Federal Reserve raises interest rates by 25 basis points amid inflation concerns",
    "New climate study published in Nature finds global temperatures rising faster than projected",
    "Congress passes bipartisan infrastructure bill allocating funds for road and bridge repair",
    "Tech companies announce layoffs affecting thousands of employees amid economic slowdown",
    "World Health Organization releases updated guidelines on antibiotic resistance prevention",
    "Study finds regular exercise reduces risk of heart disease by approximately 35 percent",
    "Supreme Court issues landmark ruling on voting rights in closely watched case",
    "Scientists sequence genome of rare deep-sea creature discovered off Pacific coast",
    "Local government announces new zoning regulations to address housing shortage",
    "University researchers develop more efficient solar panel technology in breakthrough study",
    "Stock market closes lower as investors weigh unemployment data and trade concerns",
    "Public health officials confirm seasonal flu vaccine effectiveness at 45 percent this year",
    "City council votes to approve new public transit expansion project after years of debate",
    "New research links excessive screen time to sleep disruption in adolescents",
    "International trade agreement signed between multiple nations after years of negotiations",
    "Archaeologists uncover ancient settlement dating back approximately 3,000 years in Turkey",
    "Hospital systems report staffing shortages worsening in rural communities nationwide",
    "State legislature passes new data privacy law requiring companies to disclose data usage",
    "Scientists report measurable decline in Arctic sea ice extent compared to previous decade",
    "Economic report shows unemployment rate steady at 3.8 percent for third consecutive month",
    "New study suggests Mediterranean diet associated with lower risk of cognitive decline",
    "Federal agency approves new drug treatment for rare autoimmune disorder after clinical trials",
    "Local school district adopts updated curriculum standards following community input sessions",
    "Research team develops promising new approach to treating antibiotic-resistant infections",
    "Census Bureau releases population data showing demographic shifts in major urban areas",
    "International climate summit produces agreement on emission reduction targets for 2030",
    "Public transit authority reports ridership numbers recovering to pre-pandemic levels",
    "University study finds link between air pollution and increased hospital admissions",
    "Government accountability office releases report criticizing agency's use of public funds",
    "Scientists complete mapping of previously uncharted deep ocean trench ecosystem",
]


def load_dataset(filepath: str = None) -> pd.DataFrame:
    """
    Load the fake news dataset from a CSV file or generate a synthetic one.

    Parameters
    ----------
    filepath : str, optional
        Path to a CSV file with 'text' and 'label' columns.
        If None or file not found, a synthetic dataset is generated.

    Returns
    -------
    pd.DataFrame
        DataFrame with 'text' (str) and 'label' (int: 0=FAKE, 1=REAL) columns.
    """
    if filepath and os.path.exists(filepath):
        print(f"[DataLoader] Loading dataset from: {filepath}")
        try:
            df = _load_from_csv(filepath)
            print(f"[DataLoader] Loaded {len(df)} rows from file.")
            return df
        except Exception as e:
            print(f"[DataLoader] Failed to load file: {e}. Falling back to synthetic data.")

    print("[DataLoader] No valid CSV found — generating synthetic dataset for demo.")
    return _generate_synthetic_dataset()


def _load_from_csv(filepath: str) -> pd.DataFrame:
    """Load and validate a CSV file."""
    df = pd.read_csv(filepath)

    # Normalise column names
    df.columns = [c.strip().lower() for c in df.columns]

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()

    # Map string labels to integers
    df["label"] = df["label"].map(
        lambda v: LABEL_MAP.get(v, LABEL_MAP.get(str(v).strip().lower(), None))
    )
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    if df["label"].nunique() < 2:
        raise ValueError("Dataset must contain both FAKE (0) and REAL (1) examples.")

    return df.reset_index(drop=True)


def _generate_synthetic_dataset(n_augment: int = 10) -> pd.DataFrame:
    """
    Build a reproducible synthetic dataset by augmenting template headlines
    with small lexical variations.
    """
    np.random.seed(42)
    records = []

    # Base templates
    for text in FAKE_TEMPLATES:
        records.append({"text": text, "label": 0})
    for text in REAL_TEMPLATES:
        records.append({"text": text, "label": 1})

    # Light augmentation: shuffle words, add fillers
    fake_fillers = ["URGENT:", "BREAKING:", "EXCLUSIVE:", "HIDDEN:", "SHOCKING TRUTH:"]
    real_fillers = ["Report:", "Update:", "Analysis:", "Officials say", "Study shows"]

    for _ in range(n_augment):
        for text in FAKE_TEMPLATES:
            filler = np.random.choice(fake_fillers)
            words = text.split()
            np.random.shuffle(words)
            records.append({"text": f"{filler} {' '.join(words)}", "label": 0})
        for text in REAL_TEMPLATES:
            filler = np.random.choice(real_fillers)
            words = text.split()
            records.append({"text": f"{filler} {' '.join(words[::-1])}", "label": 1})

    df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"[DataLoader] Synthetic dataset: {len(df)} rows "
          f"({(df.label==0).sum()} FAKE, {(df.label==1).sum()} REAL)")
    return df


def get_label_name(label_int: int) -> str:
    """Convert integer label to human-readable string."""
    return "REAL" if label_int == 1 else "FAKE"
