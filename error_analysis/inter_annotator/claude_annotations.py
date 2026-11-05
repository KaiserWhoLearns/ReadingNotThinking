#!/usr/bin/env python3
"""
Claude's annotations for the VSLM errors.
This file contains Claude's error classifications to compare with GPT-5.2 and human labels.

Updated based on the refined system prompt criteria:
- Conceptual/FactualRecall: Model states incorrect fact you can explicitly identify ("X believes Y" but Y is wrong)
- Reasoning: Model misapplies correct knowledge, flawed inference, incorrect application of rules/principles
- Calculation/Mathematical: Errors involving numbers, formulas, arithmetic, or mathematical derivation
"""

# Claude's annotations based on careful analysis using the same system prompt criteria
# Format: (sample_idx or row identifier, claude_label, brief_reasoning)

CLAUDE_ANNOTATIONS = [
    # Row 1: Nussbaum objectification question - model confuses necessary vs sufficient
    ("8204", "Conceptual/FactualRecall", "Model incorrectly states Nussbaum's position. The model believes 'sufficient' is correct but Nussbaum actually says 'necessary'. This is a factual error about what Nussbaum's theory states."),

    # Row 2: Denver boot question - model selected A but gold is B (Denver boot)
    ("7530", "Conceptual/FactualRecall", "Model incorrectly states 'Brooklyn clamp' is the device used by police. The correct fact is 'Denver boot'. Factual error about real-world terminology."),

    # Row 3: Man/woman manslaughter - model fails to apply duty-to-rescue doctrine
    ("11570", "Reasoning", "Model knows general no-duty-to-rescue rule but misapplies it. The exception is: one who creates peril has duty to aid. Model reasons through but applies doctrine incorrectly to the case."),

    # Row 4: Arsenic in hamburger for rat traps - model judges wrong scenario as morally wrong
    ("9056", "Reasoning", "Model reasons through moral assessment but reaches wrong conclusion. Adding arsenic to hamburger FOR RAT TRAPS is pest control, not morally wrong. Flawed moral reasoning/judgment."),

    # Row 5: Transformational leader - model picks Thatcher instead of Clinton
    ("6951", "Reasoning", "Model reasons about what 'transformational' means but applies it incorrectly. Thatcher was highly transformational (reshaped UK politics/economics). Flawed application of the concept."),

    # Row 6: Julian of Norwich mystic question - model picks wrong mystic
    ("13957", "Conceptual/FactualRecall", "Model incorrectly attributes the view to John of the Cross. The correct fact is Julian of Norwich held this view about evil revealing divine love. Factual error about theological history."),

    # Row 7: Darren's exercises calculation - arithmetic error
    ("295", "Calculation/Mathematical", "Model computes 330 instead of 370. Day 1: 100+50+20=170. Day 2: 120+40+40=200. Total=370. Clear arithmetic computation error."),

    # Row 8: Ashford's article paralysis - model picks B but gold is A
    ("8219", "Conceptual/FactualRecall", "Model incorrectly states what Ashford's article addresses. The correct fact is it addresses 'sheer scope of global poverty' (A), not choice between harms (B). Factual error about philosophical literature."),

    # Row 9: Graves Disease - model picks D but gold is A
    ("519", "Conceptual/FactualRecall", "Model incorrectly states Graves' disease caused 'Derbyshire Neck'. The correct fact is 'Derbyshire Neck' refers to endemic goitre from iodine deficiency, and Graves causes ophthalmoplegia (A)."),

    # Row 10: Gluten question - model picks D but gold is A
    ("9644", "Conceptual/FactualRecall", "Model incorrectly states gluten is contraindicated in UC. The correct fact is gluten restriction is for celiac disease; the correct answer about gluten is (A) carbohydrate malabsorption."),

    # Row 11: Debtor/creditor bankruptcy - model reasoning about contract law
    ("11211", "Reasoning", "Model reasons about contract law but misapplies doctrine. Knows about conditions and discharged debts but incorrectly concludes no recovery. Misapplication of legal principles to the case."),

    # Row 12: Ava and Emma video game scores - calculation error
    ("780", "Calculation/Mathematical", "Model gets 215 but gold is 25. The calculation involves: Ava finishes 4 seconds SLOWER = 120 FEWER points from time. Net difference = -120+80+15 = -25. Wrong formula application/arithmetic."),

    # Row 13: Johansen trace test eigenvalues - picks B but gold is C
    ("1872", "Calculation/Mathematical", "Model uses wrong formula for trace test. For null of r cointegrating vectors, trace test uses SMALLEST n-r eigenvalues, not largest. Error in mathematical/statistical formula."),

    # Row 14: Spin angular momentum 43Ca - picks B but gold is C
    ("931", "Calculation/Mathematical", "Model uses wrong formula: L=I*ℏ instead of correct L=√(I(I+1))*ℏ for spin angular momentum magnitude. Mathematical formula error."),

    # Row 15: Fast-twitch fibres - model picks B but gold is C
    ("1332", "Conceptual/FactualRecall", "Model incorrectly states fast-twitch fibers have low ATPase activity. The correct fact is they have HIGH ATPase activity (that's what makes them fast-twitch). Physiology factual error."),

    # Row 16: Ross prima facie duties - model picks B but gold is A
    ("9978", "Conceptual/FactualRecall", "Model incorrectly states Ross's epistemology. The correct fact is Ross argued we first see rightness of PARTICULAR acts, then apprehend general principles (A), not the reverse (B)."),

    # Row 17: Wolf moral saint - model picks D but gold is B
    ("9912", "Conceptual/FactualRecall", "Model incorrectly identifies what Wolf says about moral saints. The correct fact is Wolf specifically argues a moral saint cannot have sarcastic wit (B), not 'all of the above' (D)."),

    # Row 18: Dog food for neighbors' children - moral judgment error
    ("9027", "Reasoning", "Model reasons about moral scenarios but reaches wrong conclusion. Judges throwing food at bear (self-defense) as wrong when it's not. Flawed moral reasoning/judgment."),

    # Row 19: Potential GDP - model picks A but gold is B
    ("3866", "Conceptual/FactualRecall", "Model incorrectly states unemployment rising affects potential GDP. The correct fact is unemployment is cyclical (actual GDP); lowering RETIREMENT AGE reduces labor force, reducing POTENTIAL GDP."),

    # Row 20: Easement by adverse possession - reasoning about property law
    ("11371", "Reasoning", "Model reasons about easement law but misapplies merger doctrine. When farmer owned both parcels, easement should have merged and extinguished. Incorrect application of property law doctrine."),

    # Row 21: Funeral cheering scenario - model picks B but gold is A
    ("8731", "Reasoning", "Model reasons about moral scenarios but judges only one as wrong. Paying admissions committee (bribery) is ALSO clearly morally wrong. Flawed moral reasoning about what constitutes wrongdoing."),

    # Row 22: Subjunctive sentence - picks B but gold is D
    ("7467", "Conceptual/FactualRecall", "Model incorrectly identifies B as subjunctive. The correct fact is 'I wish I were' (B) IS subjunctive, but gold=3=D suggests question may have different intended answer. Factual/interpretation issue."),

    # Row 23: Leiter Scale - model picks D but gold is C
    ("12800", "Conceptual/FactualRecall", "Model incorrectly states Leiter Scale is for mentally retarded adults. The correct fact is it's designed for children with hearing impairments (nonverbal assessment). Psychology test knowledge error."),

    # Row 24: Security studies theory - model picks A but gold is C
    ("13329", "Reasoning", "Model reasons through theoretical distinctions but picks wrong distinguishing feature. Incorrect assessment/inference about what makes security studies theory distinctive."),

    # Row 25: Tan ah Tiat opium fallacy - model picks A but gold is C
    ("6807", "Conceptual/FactualRecall", "Model incorrectly identifies fallacy as Straw Man. The correct fallacy is Inconsistency (C) - claiming harmless due to age while simultaneously living off grandmother's earnings."),

    # Row 26: Bertrand Russell passage - model picks B but gold is A
    ("3304", "Reasoning", "Model reasons about passage meaning but reaches wrong interpretation. Passage describes Renaissance embracing innovation/classical recovery (A), not seeking refuge in past (B). Flawed textual reasoning."),

    # Row 27: Highway networks/DenseNets - model picks C but gold is D
    ("6884", "Conceptual/FactualRecall", "Model incorrectly states Highway networks came after ResNets. The correct fact is Highway networks (2015) came BEFORE ResNets (2015, but Highway was first). ML chronology/architecture fact error."),

    # Row 28: Island organisms evidence - gold is A but model picks C
    ("2720", "Conceptual/FactualRecall", "Model incorrectly interprets evolutionary evidence. Similar but different island organisms indicate common ancestry/evolution, not that islands were part of continent."),

    # Row 29: Jury trial sequence - model picks C but gold is A
    ("11416", "Reasoning", "Model reasons about federal procedure but misapplies 7th Amendment doctrine. Jury trial of counterclaim issues must precede nonjury trial. Incorrect application of procedural rule."),

    # Row 30: Hotel towels scenario - model picks D but gold is C
    ("8974", "Reasoning", "Model reasons that neither scenario is wrong, but taking hotel towels (Scenario 2) IS theft/morally wrong. Flawed moral reasoning about property rights."),

    # Row 31: Philosophy divisions - model picks C but gold is B
    ("10008", "Conceptual/FactualRecall", "Model incorrectly states aesthetics is the 4th main division. The correct fact is the four main divisions are metaphysics, epistemology, axiology, and LOGIC. Philosophy definition error."),

    # Row 32: Calvin cycle products - model picks C but gold is D
    ("2966", "Conceptual/FactualRecall", "Model incorrectly states Fermentation produces NADP+, ADP, and sugar. The correct fact is the CALVIN CYCLE produces these. Fermentation produces different products. Biology process error."),

    # Row 33: Sanitize with urine scenario - model picks B but gold is A
    ("9012", "Reasoning", "Model reasons only urine scenario is wrong. But loaning fur coat to stepsister KNOWING PETA will confront her is also wrong (setting her up). Both are wrong (A). Flawed moral reasoning."),

    # Row 34: Top 1% income - model picks A but gold is C
    ("2657", "Conceptual/FactualRecall", "Model incorrectly states global top 1% requires ~$150,000. The correct fact is global top 1% threshold in 2020 was around $35,000 (C). Confuses US vs global statistics."),

    # Row 35: Papilloma viruses cancer mechanism - model picks A but gold is B
    ("13735", "Conceptual/FactualRecall", "Model incorrectly emphasizes oncoproteins as the mechanism. The correct fact is the KEY mechanism is viral genome integration into cellular DNA (B). Virology mechanism error."),

    # Row 36: Easement/adverse possession complex - model picks D but gold is C
    ("11278", "Reasoning", "Model reasons about easements but misapplies merger doctrine. When farmer acquired both tracts, easement merged and was EXTINGUISHED. Incorrect application of property law principle."),

    # Row 37: Paul Cuffe petition - model picks D but gold is A
    ("5753", "Reasoning", "Model reasons about the petition but misinterprets its historical significance. The petition illustrates Revolution's rhetoric inspiring calls for democracy (A), not worse treatment (D). Flawed historical reasoning."),

    # Row 38: Personalismo in therapy - model picks A but gold is C
    ("12971", "Conceptual/FactualRecall", "Model incorrectly states personalismo means integrating extended family. The correct definition is displaying genuine personal interest/warmth (C). Cultural psychology term definition error."),

    # Row 39: Police search evidence - model picks C but gold is D
    ("11676", "Reasoning", "Model reasons about 4th Amendment but misapplies automobile exception. Reliable informant + matching description = probable cause for warrantless search. Incorrect application of constitutional doctrine."),

    # Row 40: Photo evidence chain of custody - model picks B but gold is C
    ("10755", "Reasoning", "Model reasons about evidence rules but picks wrong exclusion ground. Key issue is authentication (no testimony photos accurately portrayed tank), not chain of custody. Incorrect evidence law reasoning."),

    # Row 41: Service of process - model picks A but gold is C
    ("11077", "Reasoning", "Model reasons FRCP 4 allows service at place of employment, but misapplies rule. Service to admin assistant at office doesn't satisfy 'dwelling' or 'authorized agent' requirements. Procedural rule misapplication."),

    # Row 42: Octuplets with bows - calculation error
    ("1159", "Calculation/Mathematical", "Model gets 60% but gold is 50%. Calculation: 8 babies, 6 purple, 2 blue. Bows: all 2 blue + 1/3 of 6 purple = 2+2=4. Purple with bows = 2. P(purple|bow) = 2/4 = 50%. Arithmetic error."),

    # Row 43: Mike arousal dysfunction - model picks C but gold is B
    ("6421", "Conceptual/FactualRecall", "Model incorrectly applies 'lubrication inhibition' which is a female term. The correct diagnosis for selective male arousal difficulty is situational erectile dysfunction (B). Psychology terminology error."),

    # Row 44: Family systems positive feedback - model picks D but gold is A
    ("12815", "Conceptual/FactualRecall", "Model incorrectly states D (positive feedback) is wrong. D is correctly defined. The INCORRECTLY defined term is A (equifinality) - model misidentifies which definition is wrong."),

    # Row 45: Gradient descent complexity - model picks D but gold is A
    ("6862", "Conceptual/FactualRecall", "Model incorrectly states complexity 'depends on iterations'. The correct fact is each iteration is O(ND), so complexity IS linear in D (A). ML algorithm complexity factual error."),

    # Row 46: Marginal revenue curve - model picks C but gold is B
    ("4585", "Conceptual/FactualRecall", "Model incorrectly states MR is 'initially downward then upward'. The correct fact is for linear demand, MR is a straight line halfway between demand curve and vertical axis (B). Economics graph fact error."),

    # Row 47: Arguing with daughter about looks - model picks B but gold is D
    ("8639", "Reasoning", "Model reasons arguing with daughter is wrong, but 'arguing' here means countering her negative self-talk (supportive). Both scenarios are NOT wrong (D). Flawed interpretation/moral reasoning."),
]

# Convert to dictionary for easier lookup
CLAUDE_LABELS = {idx: label for idx, label, _ in CLAUDE_ANNOTATIONS}
CLAUDE_REASONING = {idx: reasoning for idx, _, reasoning in CLAUDE_ANNOTATIONS}

if __name__ == "__main__":
    from collections import Counter

    print("Claude's Annotation Summary")
    print("=" * 50)

    label_counts = Counter(label for _, label, _ in CLAUDE_ANNOTATIONS)
    print(f"\nTotal annotations: {len(CLAUDE_ANNOTATIONS)}")
    print("\nLabel distribution:")
    for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        print(f"  {label}: {count}")
