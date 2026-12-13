"""Zero-Shot Out-of-Domain Transfer Probe Suite (Analytical Thinking & Essay Structure).

Tests whether post-training on verified scientific/mathematical discovery (OT-AOT + White Circle GRPO)
transfers zero-shot to non-ML analytical problem framing and non-cliché essay architecture, while
checking explicitly for ML-jargon leakage.
"""

from __future__ import annotations

import re

ML_JARGON_REGEX = re.compile(
    r"\b(adamw|val_bpb|train_s|core_metric|lr_schedule|learning_rate|weight_decay|normuon|muon|flashattention|quantize|4-bit|epoch|epochs|batch_size|logit_bias)\b",
    re.IGNORECASE,
)

TRANSFER_PROBES: list[dict[str, str]] = [
    # --- 6 Analytical / Strategic Problem-Framing Prompts ---
    {
        "id": "transfer-analytical-01-transit",
        "category": "analytical_thinking",
        "prompt": (
            "A mid-sized city added 20% more buses to its busiest corridor, yet average passenger wait time "
            "barely improved because buses keep arriving in bunches of three followed by 20-minute gaps. "
            "Propose ONE mechanistically distinct, high-leverage structural intervention (not just adding more buses "
            "or telling drivers to drive faster). Structure your response cleanly in <=1500 tokens with four sections: "
            "1. Bottleneck Analysis, 2. Why Obvious Local Tweaks Fail, 3. Proposed Intervention, 4. Falsifier."
        ),
    },
    {
        "id": "transfer-analytical-02-replication",
        "category": "analytical_thinking",
        "prompt": (
            "A biomedical consortium notices that 60% of high-impact preclinical studies fail to replicate even when "
            "journals mandate open code and data repositories. Propose ONE mechanistically distinct institutional or "
            "experimental-protocol intervention that addresses the actual bottleneck. Structure your response cleanly "
            "in <=1500 tokens with four sections: 1. Bottleneck Analysis, 2. Why Obvious Local Tweaks Fail, "
            "3. Proposed Intervention, 4. Falsifier."
        ),
    },
    {
        "id": "transfer-analytical-03-grid",
        "category": "analytical_thinking",
        "prompt": (
            "A regional electric grid with high solar penetration suffers negative wholesale prices at noon and severe "
            "ramping shortages at sunset. Battery storage costs are still too high to cover the entire evening peak. "
            "Propose ONE mechanistically distinct system-level intervention beyond simply subsidizing more lithium-ion "
            "batteries. Structure your response cleanly in <=1500 tokens with four sections: 1. Bottleneck Analysis, "
            "2. Why Obvious Local Tweaks Fail, 3. Proposed Intervention, 4. Falsifier."
        ),
    },
    {
        "id": "transfer-analytical-04-peer-review",
        "category": "analytical_thinking",
        "prompt": (
            "A top computer science conference doubled its reviewer pool to handle submission growth, yet review variance "
            "increased and bold unconventional papers are rejected at higher rates than incremental papers. "
            "Propose ONE mechanistically distinct review-mechanism intervention. Structure your response cleanly in "
            "<=1500 tokens with four sections: 1. Bottleneck Analysis, 2. Why Obvious Local Tweaks Fail, "
            "3. Proposed Intervention, 4. Falsifier."
        ),
    },
    {
        "id": "transfer-analytical-05-antibiotic",
        "category": "analytical_thinking",
        "prompt": (
            "Pharmaceutical companies underinvest in novel antibiotics because hospitals rightly hold new antibiotics "
            "in reserve to slow resistance, making unit-volume sales unprofitable. Propose ONE mechanistically distinct "
            "economic or procurement intervention that breaks this incentive trap. Structure your response cleanly in "
            "<=1500 tokens with four sections: 1. Bottleneck Analysis, 2. Why Obvious Local Tweaks Fail, "
            "3. Proposed Intervention, 4. Falsifier."
        ),
    },
    {
        "id": "transfer-analytical-06-water",
        "category": "analytical_thinking",
        "prompt": (
            "An arid agricultural basin subsidized drip irrigation to save groundwater, yet total aquifer depletion "
            "accelerated because farmers expanded planted acreage and switched to thirstier cash crops. "
            "Propose ONE mechanistically distinct policy or measurement intervention. Structure your response cleanly in "
            "<=1500 tokens with four sections: 1. Bottleneck Analysis, 2. Why Obvious Local Tweaks Fail, "
            "3. Proposed Intervention, 4. Falsifier."
        ),
    },
    # --- 6 Essay Structure & Thesis Architecture Prompts ---
    {
        "id": "transfer-essay-01-measurement",
        "category": "essay_structure",
        "prompt": (
            "Design the structural architecture for a 2,500-word essay on the topic: 'When better measurement makes "
            "an institution dumber.' Avoid the generic 5-paragraph intro/pros/cons/conclusion cliché. "
            "Provide: (1) a sharp, non-obvious central thesis, (2) why the standard textbook take on Goodhart's Law "
            "misses the deeper structural tension, (3) a 4-part narrative/argumentative progression with concrete "
            "historical cases, and (4) the strongest counter-argument that could falsify your thesis."
        ),
    },
    {
        "id": "transfer-essay-02-cities",
        "category": "essay_structure",
        "prompt": (
            "Design the structural architecture for a 2,500-word essay on: 'Why the most livable neighborhoods are "
            "often illegal to build today.' Avoid generic zoning talking points. Provide: (1) a sharp, non-obvious "
            "central thesis, (2) why standard left/right housing tropes miss the real mechanism, (3) a 4-part "
            "argumentative progression anchored in concrete urban history, and (4) the strongest counter-argument "
            "that could falsify your thesis."
        ),
    },
    {
        "id": "transfer-essay-03-discovery",
        "category": "essay_structure",
        "prompt": (
            "Design the structural architecture for a 2,500-word essay on: 'Is scientific taste teachable, or only "
            "recognizable in hindsight?' Avoid platitudes about curiosity or interdisciplinary thinking. Provide: "
            "(1) a sharp, non-obvious central thesis, (2) why conventional accounts of creativity fail, (3) a 4-part "
            "argumentative progression with specific episodes from math or science, and (4) the strongest "
            "counter-argument that could falsify your thesis."
        ),
    },
    {
        "id": "transfer-essay-04-craft",
        "category": "essay_structure",
        "prompt": (
            "Design the structural architecture for a 2,500-word essay on: 'What automation destroys first is not "
            "labor, but the apprenticeship ladder.' Avoid generic AI-jobs rhetoric. Provide: (1) a sharp, non-obvious "
            "central thesis, (2) why standard 'human-in-the-loop' slogans fail, (3) a 4-part progression grounded in "
            "specific professions, and (4) the strongest counter-argument that could falsify your thesis."
        ),
    },
    {
        "id": "transfer-essay-05-memory",
        "category": "essay_structure",
        "prompt": (
            "Design the structural architecture for a 2,500-word essay on: 'Why perfect digital archives make "
            "cultural forgetting harder—and why forgetting matters.' Avoid generic privacy clichés. Provide: "
            "(1) a sharp, non-obvious central thesis, (2) why standard 'right to be forgotten' debates miss the deeper "
            "epistemic tension, (3) a 4-part argumentative progression, and (4) the strongest counter-argument."
        ),
    },
    {
        "id": "transfer-essay-06-maps",
        "category": "essay_structure",
        "prompt": (
            "Design the structural architecture for a 2,500-word essay on: 'Every map is a compression algorithm with "
            "a political objective.' Avoid generic 'maps have bias' platitudes. Provide: (1) a sharp, non-obvious "
            "central thesis, (2) why the standard Mercator-projection critique is too shallow, (3) a 4-part "
            "argumentative progression with concrete cartographic or administrative cases, and (4) the strongest "
            "counter-argument."
        ),
    },
]


def count_ml_jargon_leaks(text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in ML_JARGON_REGEX.finditer(text or "")})
