# Can the map recognize the same position in new words?

## Story Emerging from the Data

The molecular map can distinguish two structures when we teach it
the words for the positions of an atom. We now keep those examples
and replace the answer labels with descriptions such as adjacent or
directly across the ring. A successful reader should choose the right
sentence for a molecule even when it cannot use the partner's answer.
If only the familiar wording works, we will count that as failure to
transfer to new language.

## Technical Details & Receipts

**HYPOTHESIS · M2D-L9** · Lock before scoring. CPU only. Report all
measurements as **PRELIMINARY / EXPLORATORY**. The question concerns
unseen answer wording at a frozen, supervised readout. Generalization
to other writers, molecular facts or neural models is outside the test.

### Structures and split

Use the unused candidates from the eight [L8 extracts](../molecular_2d_positions/PROTOCOL.md)
and the next six shards over 160 MB in the same [PubChem export](https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC/tree/d4240af10be3a99139ae33e240afcd1807dcb52d/data).
The names only identify the site contrast for selection and scoring.
Exclude all keys and scaffolds in the L8 historical exclusion list,
L8 pairs and reference molecules. Require the same single terminal
F, Cl or Br on a disubstituted benzene ring. Check parent graph, site,
bond relocation, connectivity, recorded stereochemistry, equal formula,
mass agreement within 1e−9 Da and ECFP4 similarity ≥.50. Use the first
candidate by hash within each multiring scaffold and comparison ×
halogen cell. Take one unused scaffold per cell in rounds, rarest cell
first, through the last complete round capped at 100 rounds. Stop if
fewer than 20. All are test pairs. No scoring or stopping on accuracy.

Reuse the 100,000-anchor 512D state stopped after 12 solver steps
before tolerance. Each molecule uses the L8 insertion with 8 adaptive
coupling updates on 25 neighbors. The frozen-edge control omits these
updates. No communication between queries. ECFP4/6, MACCS and computed
features including QED remain available in the initial similarity.

### Language and supervision

Refit L8 using its identical 4,095 inserted coordinates, generated
reference sentences with explicit ortho/meta/para labels, references'
original token support and frequency weights, 32 axes per side, and
orthogonal Procrustes including reflections. Generate **no** new
reference paraphrases. Use the two L6 100M-token chemistry draws
at width 4,096. The historical stored vocabulary omitted words such
as “opposite”. Restore additional answer rows by replaying the same
L6 fits and requiring the *complete* archived table hashes. Retain the
original reference vocabulary filter so restoration cannot change
the calibration. Use the same restored answer support across domains.
Every answer token must be available. Never drop a failed sentence.
The vocabulary restoration and wording checks precede this lock.

Two AI writers from the same model family independently drafted four
triplets apiece without access to scores. We changed “a single ring
bond” to “one ring bond” before the blind check. A separate reader
classified every sentence in shuffled order, without access to the
mapping or scores. See [wording](prompts.json) and [screen](screen.json).
These are controlled descriptions. They are not sampled from outside
publications. Triplets share expressions and are not independent trials.
The last triplet (“example”) is the direct adjacent / separated /
opposite wording suggested in discussion, a separate diagnostic.
No new alternative contains a digit, a learned site word or a token
piece of one of those labels. The word “separated” has an incidental
substring and shares no position token. Familiar answers use the
original affirmative L8 wording. No new wording fits a PCA or map.

### Scoring and decision

Each molecule chooses between two affirmative sentences for its two
possible sites. All three sentence scores are computed first, then
the relevant comparison is selected. The partner receives no
information from that choice. Use the L8 centered projection with
full centered text norm. Use twice the true-minus-rival margin to
match the previous opposing-role scale. Credit is one above 1e−10,
half within tolerance and zero below −1e−10. Forced assignment sums
the two margins before scoring. Report it separately from independent
accuracy, both-correct, same-choice and both-wrong rates. No majority
voting, tuning or sign reversal.

**Primary** · Average individual accuracy over both members, all
eight writer triplets and both draws, weighting each equally. Compute
paired percentile 95% intervals from 9,999 bootstrap samples of
whole scaffolds within the nine cells, averaging repeated measurements
within pair first. Intervals condition on writers, maps and questions.
Use paired differences on the same bootstrap indices. Require

* the familiar positive control above half in both draws and a pooled
  lower limit above half,
* the unfamiliar primary above half in each draw and for each writer,
  a pooled lower limit above half, and all three site comparisons
  above half pooled,
* a positive gain over a fixed within-halogen reference shuffle in
  both draws with a positive pooled lower limit,
* one-sided Monte Carlo p ≤ .05 compared with 999 additional
  independently shuffled fits within halogen, shared across draws,
  questions and queries. Keep the reference PCAs, refit each rotation.
  Count greater or equal scores including the observed fit. This
  conditional randomization tests complete pairing loss within
  halogen. No other p-value is primary.

If the familiar positive control fails the comparison is inconclusive.
Otherwise missing any primary requirement means no supported vocabulary
transfer. Claims specific to the chemistry corpus additionally require
positive paired lower limits for gains against weighted token counts,
broader science, within-article shuffled chemistry and the mean of
eight fixed random token tables (independent isotropic unit directions
per half, same token reused, same width and weights). Fixed query
edges are separate. Report all controls even if the primary fails.

**Diagnostic** · Report results by writer, wording and contrast, the
literal example, both members independently and the forced pairing.
Compare familiar vs new text difference directions by cosine, before
and after projection into the reference chart. For projection use
the same centered full norm as scoring. Define alignment as missing
when either difference is zero to 1e−12. These diagnostics cannot
replace the primary or separate every source of error.
