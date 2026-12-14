"""Select disjoint, pre-existing structural and functional passages, with no vector access."""
import re
from experiments.molecular_2d_multiview.prepare import tidy,words

# Conservative chemical-class and relation cues. Use on both sources.
CHEM = re.compile(
    r"\b(?:derivativ\w*|analog(?:ue)?s?|isomers?|stereoisomers?|enantiomers?|"
    r"substitut\w+|positions?|hydrocarbons?|carbon|hydrogen|aromatic|aliphatic|"
    r"alkaloids?|esters?|groups?|residues?|aglycone|peptides?|glycosides?|"
    r"lactones?|steroids?|hydroxy\w*|alkyl\w*|phenyl\w*|class of|"
    r"formal (?:condensation|addition)|[a-z]*(?:amides?|azoles?|amines?|enes?|"
    r"pyridines?|pyrimidines?|oxides?|piperazines?|ones?|diones?|azines?|"
    r"opyrroles?|carbamates?|quinolines?|carboxylates?|porins?|cillins?|"
    r"lactams?|sulfonylureas?|quinolones?|flavonoids?|steroidals?|thiols?|"
    r"ergolines?|xanthines?|anilines?|anthracyclines?|indoles?|thiazides?))\b",re.I)
ACTION = re.compile(
    r"\b(?:anti[-a-z]+|agonist\w*|antagonist\w*|block\w*|drug\w*|inhibit\w*|"
    r"activit\w*|activat\w*|use[ds]?|treat\w*|therap\w*|relie\w*|"
    r"prodrugs?|metabolite\w*|toxi\w*|agent\w*|stimul\w*|bind\w*|"
    r"targets?|targeting|prescri\w*|effective|analges\w*|sedative|anesthe\w*|"
    r"anaesthe\w*|steroidals?|modulat\w*|receptor\w*|decreas\w*|increas\w*|"
    r"reduc\w*|preven\w*|suppress\w*|induc\w*|disrupt\w*|diuretic\w*|"
    r"pesticide\w*|herbicide\w*|fungicide\w*|insecticide\w*|bacterici\w*|"
    r"pharmaco\w*|cytosta\w*|cytoto\w*|vasodi\w*|cardio\w*|sympathomimetic\w*|"
    r"hypnotic\w*|efficacy|causes?|potentiat\w*|management|approved|potency|"
    r"acts?|agonism|antagonism|cancer|disease\w*|diagnos\w*|administration)\b",re.I)
# Avoid labels for generic biomedical words that share chemical suffixes.
NOT_CHEM = re.compile(
    r"^(?:one|ones|hormones?|alone|everyone|someone|gene|genes|immune|ketone bodies|"
    r"groups?|positions?|residues?|steroidals?|proteins?|histones?|dopamine|histamine|"
    r"acetylcholine|norepinephrine|serotonin|epinephrine|tyrosine|glutamine|cytokines?)$",re.I)
CUT = re.compile(r"\s+(?:with (?:potential|anti|activity|analges|positive|cyto|sedative)|"
                 r"(?:that |which )?(?:is )?(?:used|inhibits|blocks|targets|acts|binds|exhibits)|"
                 r"capable of|isolated from|found in|targeting)\b",re.I)
ADMIN = re.compile(r"\b(?:orally|available|bioavailable|synthetic|semisynthetic|"
                   r"semi-synthetic|long-acting|short-acting|potent|selective|"
                   r"second-generation|third-generation|first-generation|water-soluble)\b",re.I)


def chemical(s):
    return any(not NOT_CHEM.fullmatch(m[0]) for m in CHEM.finditer(s))


def split(s):
    """One structural opening and up to two later function sentences. Never reuse text."""
    head,*rest=re.split(r"(?<=[.!?])\s+",s)
    head=CUT.split(head,maxsplit=1)[0]
    hit=ACTION.search(head)
    if hit:
        head=head[:hit.start()]
    head=tidy(ADMIN.sub(" ",head)).strip(" .,-;:")
    head=re.sub(r"\s+(?:and|with|as|for|that|a|an|the|of|in|is|which|potential)$","",head,flags=re.I)
    body=[t for t in rest if len(words(t))>=4 and ACTION.search(t) and not chemical(t)]
    return (head if chemical(head) and not ACTION.search(head) else "", " ".join(body[:2]))
