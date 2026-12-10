import re

# Words in the labels that are not medicines (dosage forms, instructions)
GENERIC = {"tab", "tablet", "cap", "capsule", "syp", "syrup", "inj", "injection",
           "sup", "supp", "diet"}

def norm(s):
    """Lowercase, drop punctuation and spaces, keep decimal points and %."""
    return re.sub(r"(?<!\d)\.|\.(?!\d)|[^a-z0-9.%]", "", str(s).lower())
