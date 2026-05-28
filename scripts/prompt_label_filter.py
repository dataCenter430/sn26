"""
Heuristic approximation of validator's LLM semantic filter (Qwen2.5-1.5B).
Decides whether an EfficientNet predicted label semantically belongs to the
prompt category, mirroring tools/llm_endpoint_service.py::_prompt logic.

For each of the 20 validator prompts (perturbnet.constants.PROMPTS), this
contains a substring list. A prediction passes if any substring matches
its lowercase normalized form. Built by inspecting ImageNet-1k label set
and grouping by validator's biological categories.

This is NOT a perfect LLM stand-in but catches the obvious "off-category"
predictions (butcher shop ∉ porcine, etc.) that the LLM filters out.
"""

from __future__ import annotations

# Map prompt → list of substring patterns. A prediction is accepted if any
# pattern appears in the prediction string. Conservative on inclusion:
# better to keep a borderline-true challenge than reject a real one.

PROMPT_LABEL_PATTERNS: dict[str, tuple[str, ...]] = {
    "dog": (
        "dog", "terrier", "retriever", "spaniel", "shepherd", "poodle", "bulldog",
        "hound", "mastiff", "collie", "chihuahua", "dachshund", "schnauzer", "pinscher",
        "pug", "boxer", "samoyed", "husky", "malamute", "akita", "shih-tzu", "shih tzu",
        "pekinese", "maltese", "papillon", "pomeranian", "chow", "keeshond", "pyrenees",
        "saluki", "whippet", "borzoi", "doberman", "rottweiler", "ridgeback", "vizsla",
        "weimaraner", "newfoundland", "leonberg", "great dane", "saint bernard",
        "appenzeller", "bernese", "entlebucher", "kuvasz", "komondor", "groenendael",
        "malinois", "briard", "kelpie", "puli", "cardigan", "pembroke", "corgi",
        "dingo", "dhole", "wolf", "fox", "coyote", "jackal", "lhasa", "shiba",
        "basenji", "affenpinscher", "redbone", "bluetick", "beagle", "harrier",
        "afghan", "elkhound", "otterhound", "irish wolfhound", "scottish deerhound",
        "miniature pinscher", "rhodesian", "italian greyhound", "borzoi", "lakeland",
        "kerry blue", "wirehair",
    ),
    "cat": (
        "cat", "tabby", "siamese", "persian", "tiger cat", "egyptian", "cougar",
        "lynx", "leopard", "jaguar", "panther", "tiger", "lion", "cheetah",
    ),
    "bird": (
        "bird", "jay", "magpie", "chickadee", "robin", "finch", "sparrow", "junco",
        "bulbul", "warbler", "wren", "hummingbird", "jacamar", "bee eater", "hornbill",
        "kingfisher", "hen", "rooster", "cock", "ostrich", "brambling", "goldfinch",
        "house finch", "indigo bunting", "water ouzel", "kite", "bald eagle", "vulture",
        "great grey owl", "owl", "peacock", "quail", "partridge", "african grey",
        "macaw", "cockatoo", "lorikeet", "coucal", "drake", "goose", "swan", "duck",
        "albatross", "pelican", "flamingo", "stork", "spoonbill", "heron", "egret",
        "bittern", "crane", "limpkin", "rail", "coot", "bustard", "ruddy turnstone",
        "redshank", "dowitcher", "oystercatcher", "ptarmigan", "ruffed grouse",
        "prairie chicken", "black grouse", "toucan", "lorikeet", "parrot",
    ),
    "fish": (
        "fish", "shark", "stingray", "ray", "tench", "goldfish", "great white",
        "tiger shark", "hammerhead", "electric ray", "puffer", "anemone", "barracuda",
        "rock beauty", "coral reef", "lionfish", "eel", "sturgeon", "gar",
    ),
    "reptile": (
        "lizard", "gecko", "iguana", "chameleon", "agama", "frilled lizard",
        "alligator", "crocodile", "snake", "cobra", "viper", "rattlesnake",
        "boa", "python", "mamba", "anaconda", "kingsnake", "garter", "hognose",
        "thunder snake", "ringneck", "night snake", "sea snake", "horned viper",
        "diamondback", "sidewinder", "triceratops", "turtle", "tortoise", "terrapin",
        "loggerhead", "leatherback", "mud turtle", "box turtle", "common iguana",
        "american chameleon", "whiptail", "banded gecko", "green lizard",
    ),
    "amphibian": (
        "frog", "toad", "tree frog", "tailed frog", "bullfrog", "spotted salamander",
        "salamander", "newt", "axolotl", "eft", "european fire", "common newt",
    ),
    "insect": (
        "insect", "bee", "wasp", "ant", "beetle", "fly", "moth", "butterfly", "mantis",
        "cricket", "grasshopper", "cockroach", "stick", "leafhopper", "lacewing",
        "dragonfly", "damselfly", "admiral", "ringlet", "monarch", "cabbage butterfly",
        "sulphur butterfly", "lycaenid", "tiger beetle", "ladybug", "ground beetle",
        "long-horned beetle", "leaf beetle", "dung beetle", "rhinoceros beetle",
        "weevil", "harvestman", "barometer", "walking stick", "cicada",
    ),
    "arachnid": (
        "spider", "scorpion", "tick", "harvestman", "tarantula", "black widow",
        "wolf spider", "garden spider", "barn spider", "black and gold",
    ),
    "crustacean": (
        "crab", "lobster", "crayfish", "shrimp", "prawn", "isopod", "hermit",
        "spiny lobster", "american lobster", "dungeness", "rock crab", "fiddler",
        "king crab", "conch",
    ),
    "mollusk": (
        "snail", "slug", "octopus", "squid", "cuttlefish", "nautilus", "clam",
        "oyster", "mussel", "chiton", "scallop", "conch", "sea slug", "chambered",
    ),
    "primate": (
        "primate", "monkey", "ape", "chimpanzee", "chimp", "gorilla", "orangutan",
        "baboon", "macaque", "marmoset", "capuchin", "howler", "guenon", "patas",
        "colobus", "proboscis", "gibbon", "siamang", "indri", "lemur", "madagascar cat",
        "spider monkey", "squirrel monkey", "titi", "saki",
    ),
    "rodent": (
        "rodent", "mouse", "rat", "squirrel", "chipmunk", "beaver", "porcupine",
        "marmot", "hamster", "guinea pig", "wood rabbit", "groundhog", "woodchuck",
        "fox squirrel", "gerbil",
    ),
    "rabbit": ("rabbit", "hare", "wood rabbit", "angora", "lepus"),
    "equine": ("horse", "pony", "donkey", "mule", "zebra", "sorrel", "stallion", "mare"),
    "bovine": ("ox", "cow", "bull", "cattle", "buffalo", "bison", "yak", "water buffalo"),
    "ovine": ("sheep", "ram", "ewe", "lamb", "bighorn", "argali", "mouflon"),
    "caprine": ("goat", "ibex", "billy", "kid", "mountain goat", "chamois"),
    "porcine": ("pig", "hog", "boar", "sow", "swine", "wild boar", "warthog"),
    "ungulate": (
        "deer", "elk", "moose", "antelope", "gazelle", "impala", "ungulate",
        "bighorn", "ibex", "horse", "zebra", "rhinoceros", "hippopotamus",
        "camel", "llama", "giraffe", "ox", "sorrel", "stallion",
    ),
    "marine_mammal": (
        "whale", "dolphin", "porpoise", "seal", "sea lion", "walrus", "manatee",
        "dugong", "killer whale", "orca", "humpback", "blue whale", "grey whale",
        "narwhal", "beluga",
    ),
}


def label_belongs_to_prompt(predicted: str, prompt: str) -> bool:
    """Mirror of tools/llm_endpoint_service.py::_ollama_match heuristic intent.

    Returns True if the prediction semantically belongs in the prompt category,
    matching what the LLM would say with high probability.
    """
    pred = (predicted or "").lower().strip().replace("_", " ")
    prm_raw = (prompt or "").lower().strip()
    prm_spaced = prm_raw.replace("_", " ")
    if not pred or not prm_raw:
        return False
    # Exact-match
    if pred == prm_spaced or pred == prm_raw:
        return True
    # Substring of broader category in prediction (e.g., "bird of paradise" for "bird")
    if prm_spaced in pred:
        return True
    # Pattern table lookup — try both raw (underscore) and spaced forms.
    patterns = PROMPT_LABEL_PATTERNS.get(prm_raw) or PROMPT_LABEL_PATTERNS.get(prm_spaced)
    if patterns is None:
        # Unknown prompt — default to permissive (don't drop).
        return True
    for pat in patterns:
        if pat in pred:
            return True
    return False


if __name__ == "__main__":
    import sys
    cases = [
        ("irish terrier", "dog", True),
        ("tabby", "cat", True),
        ("persian cat", "cat", True),
        ("goldfish", "fish", True),
        ("alligator lizard", "reptile", True),
        ("snail", "mollusk", True),
        ("black and gold garden spider", "arachnid", True),
        ("american lobster", "crustacean", True),
        ("bullfrog", "amphibian", True),
        ("sorrel", "equine", True),
        ("butcher shop", "porcine", False),
        ("fountain", "mollusk", False),
        ("cardigan", "caprine", False),
        ("street sign", "porcine", False),
    ]
    fails = 0
    for pred, prm, want in cases:
        got = label_belongs_to_prompt(pred, prm)
        status = "OK " if got == want else "FAIL"
        if got != want:
            fails += 1
        print(f"  {status}  pred={pred!r:>40} prompt={prm!r:>16} want={want} got={got}")
    sys.exit(1 if fails else 0)
