"""Procedural, seed-reproducible crime case generator with anti-repetition."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

from mindheist.case_loader import _parse_case_dict
from mindheist.config import CASE_HISTORY_FILE
from mindheist.models import CaseBundle


# Pool of 15 distinct suspect archetypes with behavioral strategies and unrelated secrets
SUSPECT_POOL: list[dict[str, Any]] = [
    {
        "name": "Dr. Imran Qazi",
        "role": "Chief Curator",
        "personality": "Formal, defensive, image-conscious",
        "strategy": "defensive",
        "background": "20 years overseeing heritage vaults and private appraisals.",
        "motive": "Faced severe budget cuts threatening his flagship department.",
        "unrelated_secret": "Quietly appraised a family heirloom to pay off tuition fees.",
    },
    {
        "name": "Nadia Vance",
        "role": "Security Architect",
        "personality": "Calm, analytical, calculating",
        "strategy": "overconfident",
        "background": "Designed biometric relays and diagnostic camera overrides.",
        "motive": "Facing 12M PKR in secret gambling debts due within 48 hours.",
        "unrelated_secret": "Bypassed a routine compliance check to finish a contract early.",
    },
    {
        "name": "Tariq Malik",
        "role": "Private Collector",
        "personality": "Charismatic, evasive, sarcastic",
        "strategy": "evasive",
        "background": "High-stakes bidder with connections to private auction houses.",
        "motive": "Long-standing obsession with acquiring the target artifact.",
        "unrelated_secret": "Was outside on the terrace smoking an undeclared cigar.",
    },
    {
        "name": "Bilal Dar",
        "role": "Investigative Journalist",
        "personality": "Brash, observant, impatient",
        "strategy": "cooperative",
        "background": "Covers corporate and institutional scandals.",
        "motive": "Seeking a career-making scoop on lax internal security.",
        "unrelated_secret": "Sneaked a telephoto lens to photograph restricted guest badges.",
    },
    {
        "name": "Farah Gillani",
        "role": "Restoration Technician",
        "personality": "Nervous, detail-oriented, protective",
        "strategy": "nervous",
        "background": "Maintains climate-controlled displays and workshop tools.",
        "motive": "Passed over for promotion twice in three years.",
        "unrelated_secret": "Accidentally scratched a display frame and hid the repair log.",
    },
    {
        "name": "Dr. Tariq Mahmood",
        "role": "Firmware Lead",
        "personality": "Composed, arrogant, technically evasive",
        "strategy": "manipulative",
        "background": "PhD in embedded systems; wrote low-level diagnostic opcodes.",
        "motive": "Offered a 60M PKR buyout by a competing syndicate.",
        "unrelated_secret": "Maintained an undocumented factory debug port in production.",
    },
    {
        "name": "Sana Iqbal",
        "role": "Junior QA Engineer",
        "personality": "Anxious, earnest, easily flustered",
        "strategy": "truthful_suspicious",
        "background": "Joined six months ago and fears failing probation.",
        "motive": "Pressured by impossible overnight testing deadlines.",
        "unrelated_secret": "Lost her spare access badge three days ago and didn't report it.",
    },
    {
        "name": "Usman Afridi",
        "role": "Night Security Supervisor",
        "personality": "Gruff, proud, defensive",
        "strategy": "defensive",
        "background": "Former military guard managing overnight perimeter logs.",
        "motive": "Heavy personal crypto trading losses.",
        "unrelated_secret": "Was trading on his phone in the booth instead of patrolling.",
    },
    {
        "name": "Zara Qureshi",
        "role": "Treasury Systems Analyst",
        "personality": "Sharp, composed, guarded",
        "strategy": "deceptive_confronted",
        "background": "Maintains automated settlement and reconciliation scripts.",
        "motive": "Deeply indebted from failed real-estate speculation.",
        "unrelated_secret": "Registered an undisclosed consulting shell company.",
    },
    {
        "name": "Omar Farooq",
        "role": "Compliance Officer",
        "personality": "Methodical, stern, transparent",
        "strategy": "cooperative",
        "background": "Oversees regulatory audits and hardware token custody.",
        "motive": "Under pressure from external auditors over last quarter's report.",
        "unrelated_secret": "Delayed filing a minor paperwork typo to avoid a reprimand.",
    },
    {
        "name": "Hina Javed",
        "role": "Network Security Lead",
        "personality": "Cynical, precise, blunt",
        "strategy": "protective",
        "background": "Manages switch port logs and firewall rules.",
        "motive": "Frustrated by repeated budget denials for hardware locks.",
        "unrelated_secret": "Muted a noisy non-critical switch alert last month.",
    },
    {
        "name": "Prof. Haroon Siddiqui",
        "role": "Visiting Scholar",
        "personality": "Eloquent, condescending, calculating",
        "strategy": "overconfident",
        "background": "Renowned authority on rare manuscripts and antique instruments.",
        "motive": "Arranged an illicit private sale to fund his estate.",
        "unrelated_secret": "Used institutional letterhead for a private appraisal.",
    },
    {
        "name": "Dr. Salma Aziz",
        "role": "Facility Director",
        "personality": "Calm, authoritative, protective",
        "strategy": "protective",
        "background": "Directed the institution's flagship wing for a decade.",
        "motive": "Facing severe operational deficit.",
        "unrelated_secret": "Borrowed petty cash for emergency roof repairs without approval.",
    },
    {
        "name": "Yasir Butt",
        "role": "Luxury Merchant",
        "personality": "Flashy, evasive, quick-tempered",
        "strategy": "secretive",
        "background": "Frequent VIP guest with offshore courier contacts.",
        "motive": "Despises regulatory inspectors and customs fees.",
        "unrelated_secret": "Carrying two undeclared luxury watches in his briefcase.",
    },
    {
        "name": "Mariam Noor",
        "role": "Graduate Fellow",
        "personality": "Earnest, observant, anxious",
        "strategy": "cooperative",
        "background": "Assists senior staff with overnight equipment calibration.",
        "motive": "Needs a strong recommendation letter for her fellowship.",
        "unrelated_secret": "Accidentally cracked a minor calibration lens earlier.",
    },
]


CRIME_TEMPLATES: list[dict[str, Any]] = [
    {
        "crime_type": "biometric_heist",
        "title_prefix": "The Shadow Vault",
        "setting": "National Heritage Pavilion — Islamabad",
        "target": "The Starlight Emerald Brooch ($3.8M)",
        "window": "21:35–21:43",
        "method_verb": "looped the gallery camera feed and bypassed the biometric pedestal",
        "locations": [
            ("loc_main", "Exhibition Hall", "Shattered display pedestal with faint ozone odor.", "Diagnostic port cover hangs open."),
            ("loc_ctrl", "Security Control Terminal", "RFID badge readers and CCTV diagnostic console.", "An unclosed script shell sits on Monitor 2."),
            ("loc_lounge", "VIP Reception Atrium", "Refreshment tables and balcony doors.", "Staff logged guests stepping outside."),
            ("loc_prep", "Maintenance & Storage Room", "Calibration cases and spare technician gloves.", "A foam-lined case sits misaligned on the shelf."),
        ],
        "clues": {
            "forensic_main": ("Bypassed Biometric Relay", "forensic", "Pedestal opened via diagnostic key, not forced.", "Firmware log matches credentials held by {culprit}.", 0.94, 0.91),
            "digital_ctrl": ("Control Terminal Access Log", "digital", "Access badge entered Control at 21:36.", "Timestamped badge belongs to {culprit}, refuting their atrium alibi.", 0.96, 0.95),
            "physical_prep": ("Hollowed Calibration Case", "physical", "Foam cut to match the stolen brooch.", "Trace residue and {culprit}'s print found inside the latch.", 0.97, 0.96),
            "motive_doc": ("Encrypted Creditor Demand", "documentary", "Urgent 48-hour debt notice addressed to '{initials}'.", "Linked to {culprit}'s personal account.", 0.89, 0.84),
            "alibi_lounge": ("Waiter Timestamped Receipt", "testimonial", "Independent witness places {innocent1} and {innocent2} in the Atrium.", "Continuous witness coverage during 21:35–21:43.", 0.87, 0.80),
            "exon_prep": ("Locked Cab Key Audit", "documentary", "Master physical key remained sealed in the supervisor safe.", "Rules out {innocent3} from physical entry.", 0.86, 0.78),
            "rh_1": ("Private Appraisal Slip", "documentary", "Personal valuation note dropped by {rh_suspect}.", "Unrelated personal errand—zero connection to the vault.", 0.65, 0.24),
            "rh_2": ("Unlogged Break Note", "physical", "Minor policy slip by {innocent4}.", "Embarrassing workplace infraction, not the heist.", 0.62, 0.20),
        },
    },
    {
        "crime_type": "prototype_sabotage",
        "title_prefix": "Ghost Firmware",
        "setting": "Quantum Microelectronics Lab — Lahore",
        "target": "Q-Core Neural Wafer Prototype",
        "window": "01:15–01:28",
        "method_verb": "silenced the Faraday telemetry beacon via UART and smuggled the wafer in an ESD thermos",
        "locations": [
            ("loc_main", "Cleanroom Bay 4", "Laminar-flow testbench and unlatched wafer socket.", "Zero scorch marks—clean extraction."),
            ("loc_ctrl", "Telemetry Server Rack", "Keycard logs and Faraday cage integrity monitors.", "Rack 3 shows a local terminal override."),
            ("loc_lounge", "Night Break Lounge", "Coffee dispenser logs and hallway camera.", "Automated log tracks late-night cups."),
            ("loc_prep", "Engineering Office Wing", "Oscilloscope benches and shielded storage.", "A metallic ESD thermos sits near the printer."),
        ],
        "clues": {
            "forensic_main": ("UART Kill-Switch Packet", "digital", "Beacon silenced at 01:20 using an undocumented opcode.", "Commit history links the opcode to {culprit}.", 0.96, 0.95),
            "digital_ctrl": ("Faraday Override Trace", "digital", "Door opened at 01:17 via workstation belonging to {culprit}.", "Directly contradicts {culprit}'s claim of never leaving their desk.", 0.94, 0.92),
            "physical_prep": ("Shielded ESD Thermos", "physical", "Copper-lined canister blocking RF pings.", "Cleanroom silicon dust and {culprit}'s print on the cap.", 0.95, 0.94),
            "motive_doc": ("Rival Syndicate Term Sheet", "documentary", "Unsigned buyout offer contingent on working silicon.", "Recovered from {culprit}'s encrypted draft folder.", 0.90, 0.86),
            "alibi_lounge": ("Break Lounge Camera & Coffee Log", "testimonial", "Shows {innocent1} and {innocent2} continuously from 01:12 to 01:32.", "Rules out both from entering Bay 4.", 0.88, 0.82),
            "exon_prep": ("Deactivated Spare Badge", "documentary", "Old badge found in hallway was disabled 3 days ago.", "Cannot open Cleanroom Bay 4; clears {innocent3}.", 0.84, 0.76),
            "rh_1": ("Crypto Margin Printout", "documentary", "Personal trading loss alert belonging to {rh_suspect}.", "Financial stress, but {rh_suspect} lacks cleanroom access.", 0.67, 0.25),
            "rh_2": ("Late Break Sheet", "documentary", "Falsified break timer by {innocent4}.", "Minor HR violation unrelated to the prototype theft.", 0.61, 0.21),
        },
    },
    {
        "crime_type": "ledger_embezzlement",
        "title_prefix": "Cipher Ledger",
        "setting": "Crescent Clearing House — Karachi",
        "target": "45M PKR Overnight Settlement Pool",
        "window": "18:48–19:00",
        "method_verb": "split the transfer into 16 micro-batches through a staging switch port",
        "locations": [
            ("loc_main", "Floor 4 Trading Desk", "Dual-screen settlement terminals.", "One workstation was freshly rebooted."),
            ("loc_ctrl", "Vault Server Annex", "Air-gapped HSM cage and network patch panels.", "A yellow patch cable hangs from Port 14."),
            ("loc_lounge", "Executive Turnstile Lobby", "Exit turnstiles and garage gate cameras.", "Security logs every evening departure."),
            ("loc_prep", "Compliance Archive", "HSM sign-out binders and shredder bin.", "Backup token ledger lies open."),
        ],
        "clues": {
            "forensic_main": ("Micro-Batch Routing Script", "digital", "Splits 45M PKR below the 3M alert threshold.", "Signed with {culprit}'s developer PGP key.", 0.95, 0.94),
            "digital_ctrl": ("Switch Port 14 MAC Log", "digital", "Hardware MAC connected at 18:50 belongs to {culprit}.", "Refutes {culprit}'s claim of never entering the Annex.", 0.97, 0.96),
            "physical_prep": ("Discarded USB-C Bridge", "physical", "Found behind Rack B with '{initials}' asset tag.", "ARP cache still holds the shadow clearing IP.", 0.93, 0.91),
            "motive_doc": ("Offshore Shell KYC Draft", "documentary", "Courier receipt for an offshore entity in {culprit}'s name.", "Matches the receiving settlement account.", 0.91, 0.88),
            "alibi_lounge": ("Turnstile & Garage Camera Log", "digital", "{innocent1} and {innocent2} exited the building at 18:45.", "Proves neither was inside during the 18:55 transfer.", 0.90, 0.85),
            "exon_prep": ("Boardroom Attendance Minutes", "documentary", "Signed minutes place {innocent3} on Floor 10 until 19:15.", "Verified by five independent directors.", 0.87, 0.79),
            "rh_1": ("Angry Bonus Grievance", "documentary", "Heated email sent by {rh_suspect}.", "Shows frustration, but {rh_suspect} had already left the building.", 0.66, 0.24),
            "rh_2": ("Muted Port Alert Note", "documentary", "Old alert-silencing ticket by {innocent4}.", "Routine maintenance error, not the embezzlement.", 0.63, 0.22),
        },
    },
    {
        "crime_type": "delayed_arson",
        "title_prefix": "Cinder Codex",
        "setting": "Margalla Ridge Observatory — Islamabad",
        "target": "17th-Century Brass Astrolabe Codex",
        "window": "21:55–22:20",
        "method_verb": "rigged a delayed permanganate-glycerin igniter to create a Dome Deck alibi",
        "locations": [
            ("loc_main", "East Archive Wing", "Charred oak shelves and water-soaked cabinets.", "Sweet chemical odor near the waste bin."),
            ("loc_ctrl", "Main Telescope Dome", "Rotating steel dome and equipment crates.", "One counterweight tube feels unusually heavy."),
            ("loc_lounge", "Optics & Chemistry Prep Room", "Lens solvents and glycerin dropper bottles.", "One glycerin bottle is missing its dropper."),
            ("loc_prep", "Observatory Courtyard", "Pine walkway and caretaker's shed.", "Muddy bootprints near the drain."),
        ],
        "clues": {
            "forensic_main": ("Delayed Chemical Igniter Residue", "forensic", "Permanganate-glycerin igniter delays fire by 20 minutes.", "Proves {culprit} did not need to be in the Archive at 22:15.", 0.94, 0.92),
            "digital_ctrl": ("Hollow Counterweight Tube", "physical", "Contains the missing Codex wrapped in lens cloth.", "Belongs to {culprit}'s crate; glycerin smear on the cap.", 0.98, 0.97),
            "physical_prep": ("Missing Glycerin Dropper", "forensic", "Found beside a prep kit signed out to {culprit}.", "Matches the Archive igniter residue.", 0.93, 0.90),
            "motive_doc": ("Forged Provenance Certificate", "documentary", "Drafted on {culprit}'s stationery for a private sale.", "Establishes clear premeditated fencing.", 0.91, 0.88),
            "alibi_lounge": ("Dome Spectrometer Sky-Log", "testimonial", "Continuous timestamped frames place {innocent1} and {innocent2} in the Dome.", "Rules out both from the Archive and Prep Room.", 0.90, 0.83),
            "exon_prep": ("Courtyard Drain Repair Log", "physical", "Confirms {innocent3} was outdoors fixing a blocked pipe.", "Muddy boots corroborate outdoor alibi.", 0.85, 0.77),
            "rh_1": ("Rejected Grant Appeal", "documentary", "Denied funding notice belonging to {rh_suspect}.", "Explains {rh_suspect}'s bad mood, not arson.", 0.66, 0.23),
            "rh_2": ("Cracked Eyepiece Note", "physical", "Minor lab accident hidden by {innocent4}.", "Unrelated to the Codex theft.", 0.60, 0.19),
        },
    },
]


def _load_history(path: Path | None = None) -> list[dict[str, Any]]:
    target = path or CASE_HISTORY_FILE
    if not target.exists():
        return []
    try:
        with target.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _save_history(history: list[dict[str, Any]], path: Path | None = None) -> None:
    target = path or CASE_HISTORY_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(history[-25:], f, indent=2)
    tmp.replace(target)


def compute_case_fingerprint(bundle: CaseBundle, crime_type: str = "") -> str:
    """Fingerprint meaningful case attributes so title/seed tweaks don't count as new."""
    names = sorted(s.name for s in bundle.public.suspects)
    culprit_name = next(s.name for s in bundle.public.suspects if s.id == bundle.truth.culprit_id)
    motives = sorted(s.motive[:18] for s in bundle.public.suspects)
    return f"{crime_type}|{culprit_name}|{'/'.join(names)}|{'/'.join(motives)}"


def generate_case(
    seed: int,
    avoid_repetition: bool = False,
    history_path: Path | None = None,
) -> tuple[CaseBundle, int]:
    """Generate a logically consistent, reproducible CaseBundle from a seed.

    Returns (CaseBundle, effective_seed_used).
    """
    history = _load_history(history_path) if avoid_repetition else []
    recent_fps = {entry.get("fingerprint") for entry in history[-12:]}

    effective_seed = seed
    for attempt in range(40):
        candidate_seed = seed + attempt
        bundle, fp, crime_type = _build_case_for_seed(candidate_seed)
        if not avoid_repetition or fp not in recent_fps:
            effective_seed = candidate_seed
            if avoid_repetition:
                history.append({"seed": effective_seed, "crime_type": crime_type, "fingerprint": fp})
                _save_history(history, history_path)
            return bundle, effective_seed

    bundle, fp, crime_type = _build_case_for_seed(effective_seed)
    return bundle, effective_seed


def _build_case_for_seed(seed: int) -> tuple[CaseBundle, str, str]:
    rng = random.Random(seed)
    tmpl = CRIME_TEMPLATES[rng.randrange(len(CRIME_TEMPLATES))]
    chosen_pool = rng.sample(SUSPECT_POOL, 5)
    culprit_idx = rng.randrange(5)
    culprit_arch = chosen_pool[culprit_idx]

    innocents = [p for i, p in enumerate(chosen_pool) if i != culprit_idx]
    inn1, inn2, inn3, inn4 = innocents[0], innocents[1], innocents[2], innocents[3]
    rh_suspect = inn4

    initials = "".join(part[0] for part in culprit_arch["name"].split()[:2] if part)
    fmt = {
        "culprit": culprit_arch["name"],
        "initials": initials,
        "innocent1": inn1["name"],
        "innocent2": inn2["name"],
        "innocent3": inn3["name"],
        "innocent4": inn4["name"],
        "rh_suspect": rh_suspect["name"],
    }

    culprit_sid = f"s{culprit_idx + 1}"
    sid_by_name = {p["name"]: f"s{i + 1}" for i, p in enumerate(chosen_pool)}

    # Build 4 locations & 8 evidence items
    loc_defs = tmpl["locations"]
    clue_specs = list(tmpl["clues"].items())
    # Pair 2 clues per location deterministically
    ev_pairs = [
        (clue_specs[0], clue_specs[6]),  # main: forensic + rh_1
        (clue_specs[1], clue_specs[4]),  # ctrl: digital + alibi
        (clue_specs[2], clue_specs[7]),  # lounge/prep: physical + rh_2
        (clue_specs[3], clue_specs[5]),  # prep: motive + exon
    ]

    locations_raw: list[dict[str, Any]] = []
    evidence_raw: list[dict[str, Any]] = []

    for l_idx, (lid, lname, ldesc, lnote) in enumerate(loc_defs):
        loc_ev_ids: list[str] = []
        for c_key, (cname, ccat, csum, cdet, rel, relw) in ev_pairs[l_idx]:
            eid = f"ev_g{seed}_{c_key}"
            loc_ev_ids.append(eid)
            is_rh = c_key.startswith("rh_")
            imp: list[str] = []
            exo: list[str] = []
            contra: list[str] = []

            if c_key in ("forensic_main", "digital_ctrl", "physical_prep", "motive_doc"):
                imp = [culprit_sid]
                if c_key == "digital_ctrl":
                    contra = [f"c_g{seed}_{culprit_sid}_1"]
                elif c_key == "forensic_main":
                    contra = [f"c_g{seed}_{culprit_sid}_2"]
            elif c_key == "alibi_lounge":
                exo = [sid_by_name[inn1["name"]], sid_by_name[inn2["name"]]]
            elif c_key == "exon_prep":
                exo = [sid_by_name[inn3["name"]]]
            elif c_key == "rh_1":
                imp = [sid_by_name[rh_suspect["name"]]]
                contra = [f"c_g{seed}_{sid_by_name[rh_suspect['name']]}_1"]
            elif c_key == "rh_2":
                imp = [sid_by_name[inn4["name"]]]

            evidence_raw.append(
                {
                    "id": eid,
                    "name": cname,
                    "location_id": lid,
                    "category": ccat,
                    "summary": csum.format(**fmt),
                    "examination_detail": cdet.format(**fmt),
                    "reliability": rel,
                    "relevance_weight": relw,
                    "implicated_suspect_ids": imp,
                    "exonerated_suspect_ids": exo,
                    "contradicts_claim_ids": contra,
                    "is_red_herring": is_rh,
                }
            )
        locations_raw.append(
            {
                "id": lid,
                "name": lname,
                "description": ldesc,
                "ambient_note": lnote,
                "evidence_ids": loc_ev_ids,
            }
        )

    suspects_raw: list[dict[str, Any]] = []
    for i, arch in enumerate(chosen_pool):
        sid = f"s{i + 1}"
        is_c = i == culprit_idx
        other_sid = f"s{((i + 1) % 5) + 1}"
        other_name = chosen_pool[(i + 1) % 5]["name"]

        if is_c:
            alibi = f"Claims they remained at their workstation throughout {tmpl['window']}."
            claims = [
                {
                    "id": f"c_g{seed}_{sid}_1",
                    "topic": "alibi",
                    "claim_text": f"I never entered {loc_defs[1][1]} or left my post during {tmpl['window']}.",
                    "truthful": False,
                    "contradicted_by_evidence_id": f"ev_g{seed}_digital_ctrl",
                    "reveals_if_pressed": "Perhaps someone cloned my credential or stepped in briefly.",
                    "confront_reaction": "That log entry is circumstantial—you can't prove I triggered it!",
                },
                {
                    "id": f"c_g{seed}_{sid}_2",
                    "topic": "technical",
                    "claim_text": "I have no access to the diagnostic keys or specialized tools used.",
                    "truthful": False,
                    "contradicted_by_evidence_id": f"ev_g{seed}_forensic_main",
                    "reveals_if_pressed": "Even if my key was registered, anyone could have copied it earlier.",
                    "confront_reaction": "Forensic traces can be planted—check the other suspects!",
                },
            ]
        elif arch["name"] == rh_suspect["name"]:
            alibi = f"In the {loc_defs[2][1]} during {tmpl['window']}."
            claims = [
                {
                    "id": f"c_g{seed}_{sid}_1",
                    "topic": "secret",
                    "claim_text": "I have no private dealings or hidden disputes tonight.",
                    "truthful": False,
                    "contradicted_by_evidence_id": f"ev_g{seed}_rh_1",
                    "reveals_if_pressed": f"Fine! {arch['unrelated_secret']}—but that has nothing to do with the crime!",
                    "confront_reaction": "My personal mistake isn't a felony—check my alibi!",
                }
            ]
        else:
            alibi = f"With {inn1['name']} or at {loc_defs[2][1]} during {tmpl['window']}."
            claims = [
                {
                    "id": f"c_g{seed}_{sid}_1",
                    "topic": "alibi",
                    "claim_text": f"I was nowhere near {loc_defs[0][1]} during {tmpl['window']}; I noticed {culprit_arch['name']} acting hurried.",
                    "truthful": True,
                    "contradicted_by_evidence_id": None,
                    "reveals_if_pressed": f"If you must know, {arch['unrelated_secret'].lower()}",
                    "confront_reaction": "Check the logs—my alibi holds up completely.",
                }
            ]

        suspects_raw.append(
            {
                "id": sid,
                "name": arch["name"],
                "role": arch["role"],
                "personality": f"{arch['personality']} [{arch['strategy']}]",
                "background": arch["background"],
                "motive": arch["motive"],
                "relationships": {other_sid: f"Works alongside {other_name}"},
                "public_alibi": alibi,
                "is_culprit": is_c,
                "secret": tmpl["method_verb"].capitalize() if is_c else arch["unrelated_secret"],
                "secret_is_crime_related": is_c,
                "knowledge_items": [
                    f"Knows {culprit_arch['name']} had motive: {culprit_arch['motive'].lower()}"
                    if not is_c
                    else f"Knows every blind spot in {loc_defs[0][1]}."
                ],
                "pressure_threshold": 3 if is_c else 2,
                "claims": claims,
            }
        )

    raw_case = {
        "case_id": f"gen_{seed}",
        "title": f"{tmpl['title_prefix']} (#{seed % 1000})",
        "setting": tmpl["setting"],
        "victim_or_target": tmpl["target"],
        "crime_summary": (
            f"During {tmpl['window']} at {tmpl['setting']}, {tmpl['target']} was compromised. "
            f"Evidence indicates an insider {tmpl['method_verb']}."
        ),
        "culprit_id": culprit_sid,
        "true_method": f"{culprit_arch['name']} ({culprit_arch['role']}) {tmpl['method_verb']}.",
        "true_timeline": [
            f"Before {tmpl['window'][:5]} — {inn1['name']} and {inn2['name']} gather in {loc_defs[2][1]}.",
            f"{tmpl['window'][:5]} — {culprit_arch['name']} accesses {loc_defs[1][1]} using insider credentials.",
            f"{tmpl['window'][-5:]} — {tmpl['target']} is secured; {culprit_arch['name']} returns before count.",
        ],
        "solution_summary": (
            f"{culprit_arch['name']} ({culprit_arch['role']}) had both technical access and motive ({culprit_arch['motive']}). "
            f"Their alibi is refuted by {loc_defs[1][1]} logs and {loc_defs[0][1]} forensics."
        ),
        "locations": locations_raw,
        "evidence": evidence_raw,
        "suspects": suspects_raw,
    }

    bundle = _parse_case_dict(raw_case)
    fp = compute_case_fingerprint(bundle, tmpl["crime_type"])
    return bundle, fp, tmpl["crime_type"]
