"""Build 10,000 short passages from "The Keepers of Lantern Bay", an original story.

The story follows a small seaside town through twelve chapters: a great storm,
a night market, a glasshouse garden, an observatory, a reef rescue, a kite
festival, a solar ferry, a lost map, harbor music, a map library, an orchard,
and a frozen winter. Characters are named only (no pronouns, titles, religion,
caste, nationality or gender roles), so the corpus stays neutral for any audience.

The output is deterministic: the same seed always produces the same passages.
"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DOCUMENT_FILE = DATA_DIR / "documents.json"
QUERY_FILE = DATA_DIR / "query.txt"
MAX_DOCUMENTS = 10_000
MAX_CHARS = 180
SEED = 2026

NAMES = [
    "Wren", "Rowan", "Sky", "River", "Sage", "Kai", "Remy", "Robin", "Quinn",
    "Ari", "Jules", "Ellis", "Emery", "Finley", "Harper", "Lane", "Marlo",
    "Nico", "Reese", "Shay", "Avery", "Indigo", "Cedar", "Tali",
]

# The passage that answers the demo query. Every other passage comes from templates.
ANSWER = (
    "The Great Storm: As waves struck the north lighthouse, Wren the clockmaker "
    "climbed the spiral stairs and repaired the broken tide clock with a spare brass gear."
)
QUERY = "Who repaired the broken tide clock in the north lighthouse during the great storm?"

CHAPTERS = [
    {
        "title": "The Great Storm",
        "place": ["north lighthouse", "harbor wall", "fishing pier", "boathouse",
                  "sea cliffs", "lifeboat station", "weather station"],
        "item": ["storm lanterns", "rope ladders", "sandbags", "window shutters",
                 "signal flags", "rain barrels", "lifeboats", "radio batteries"],
        "time": ["Before the storm", "At dusk", "Just after midnight", "In the howling wind",
                 "As thunder rolled", "Early in the morning", "When the rain began"],
        "templates": [
            "{time}, {name} tied down the {item} at the {place} while the wind grew stronger.",
            "{name} and {name2} carried {item} to the {place} as dark storm clouds rolled in.",
            "{name} counted the {item} at the {place} and wrote the numbers in the storm logbook.",
            "{time}, {name} read the tide clock at the {place} and warned everyone the water was rising.",
            "{name} wound the old tide clock at the {place} so it would keep time through the storm.",
            "{name} shared hot vegetable soup with the lifeboat crew at the {place} after the storm.",
            "{name} watched waves crash over the {place} and checked that the {item} were safe.",
            "{time}, {name} sent a radio message from the {place} asking {name2} to bring {item}.",
        ],
    },
    {
        "title": "The Night Market",
        "place": ["harbor square", "lantern street", "old warehouse", "riverside steps", "clock plaza"],
        "item": ["honey cakes", "roasted corn", "lemon tea", "berry pies", "noodle soup",
                 "paper lanterns", "wooden toys", "glass marbles", "knitted scarves", "tomato bread"],
        "time": ["At sunset", "As the first lanterns glowed", "Late in the evening",
                 "Just before midnight", "On the busiest night of summer"],
        "templates": [
            "{time}, {name} opened a stall in the {place} selling {item}.",
            "{name} traded a basket of {item} for {item2} from {name2} at the night market.",
            "At the {place}, {name} taught a crowd of children how to make {item}.",
            "The smell of {item} drifted across the {place} while {name} and {name2} played music.",
            "{time}, {name} sold the last of the {item} in the {place} and packed up the stall.",
            "{name} hung strings of lights above the {place} so visitors could find the {item}.",
            "{name} gave free {item} to every market helper in the {place}.",
        ],
    },
    {
        "title": "The Glasshouse Garden",
        "place": ["glasshouse", "seed library", "herb terrace", "rooftop garden", "compost corner"],
        "item": ["tomato seedlings", "sunflowers", "mint", "basil", "strawberries", "pumpkins",
                 "chili peppers", "lavender", "runner beans", "carrots"],
        "time": ["At dawn", "On the first warm day of spring", "In the middle of summer",
                 "After a light rain", "On a cool autumn morning"],
        "templates": [
            "{time}, {name} planted {item} in the {place} and labeled each row by hand.",
            "{name} and {name2} watered the {item} in the {place} using rain collected from the roof.",
            "{name} measured how tall the {item} had grown in the {place} and noted it in a journal.",
            "{name} saved seeds from the {item} in the seed library so the town could plant them next year.",
            "Bolt the robot helped {name} move pots of {item} into the warmest corner of the {place}.",
            "{time}, {name} spotted aphids on the {item} and released ladybugs in the {place}.",
            "{name} harvested {item} from the {place} and shared them with {name2}.",
        ],
    },
    {
        "title": "The Hilltop Observatory",
        "place": ["hilltop observatory", "roof deck", "star room", "telescope tower"],
        "item": ["comet", "red planet", "ringed planet", "meteor shower", "crescent moon",
                 "star cluster", "northern lights", "lunar eclipse", "distant galaxy"],
        "time": ["Long after sunset", "On a clear winter night", "Under a full moon",
                 "Just before sunrise", "On the darkest night of the year"],
        "templates": [
            "{time}, {name} pointed the big telescope at the {item} from the {place}.",
            "{name} and {name2} sketched the {item} on graph paper at the {place}.",
            "{name} took a long-exposure photograph of the {item} from the {place}.",
            "Pepper the heron perched on the {place} railing while {name} watched the {item}.",
            "{name} calculated when the {item} would return and pinned the date on the {place} wall.",
            "{time}, {name} showed a group of students the {item} through the {place} telescope.",
        ],
    },
    {
        "title": "The Reef Rescue",
        "place": ["coral reef", "turtle beach", "tide pools", "kelp forest", "marine lab"],
        "item": ["a green sea turtle", "a shy octopus", "a red starfish", "a tiny seahorse",
                 "a young parrotfish", "a baby dolphin", "a hermit crab", "a giant clam",
                 "a blue jellyfish"],
        "time": ["At low tide", "Early one summer morning", "During the reef survey",
                 "On a calm afternoon", "As the sun went down"],
        "templates": [
            "{name} found {item} tangled in old fishing line near the {place} and gently set it free.",
            "{time}, {name} photographed {item} at the {place} for the marine lab survey.",
            "{name} and {name2} cleared plastic from the {place} after spotting {item} nearby.",
            "Biscuit the otter splashed around the {place} while {name} watched {item}.",
            "{name} drew {item} in a field journal while snorkeling at the {place}.",
            "{time}, {name} guided {name2} through the {place} to see {item}.",
        ],
    },
    {
        "title": "The Kite Festival",
        "place": ["kite field", "sand dunes", "cliff top", "harbor beach"],
        "item": ["a box kite", "a fish-shaped kite", "a rainbow kite", "a giant octopus kite",
                 "a tiny paper kite", "a glowing night kite", "a three-tailed kite", "a hexagon kite"],
        "time": ["On a breezy morning", "At noon", "In the late afternoon", "On festival day"],
        "templates": [
            "{time}, {name} launched {item} from the {place} and it climbed above the gulls.",
            "{name} and {name2} spent all week building {item} for the festival at the {place}.",
            "The wind tugged so hard at {item} that {name} needed {name2} to help hold the line.",
            "{name} fixed a torn sail on {item} with tape and thread at the {place}.",
            "Judges at the {place} gave {name} a blue ribbon for {item}.",
            "{time}, {name} taught a group of beginners to fly {item} on the {place}.",
        ],
    },
    {
        "title": "The Solar Ferry",
        "place": ["boatyard", "workshop", "dry dock", "harbor channel"],
        "item": ["solar panels", "electric motor", "propeller", "battery pack", "steering wheel",
                 "wooden hull", "navigation lights", "rudder"],
        "time": ["Early on Monday", "After lunch", "On the day before launch", "Late at night"],
        "templates": [
            "{time}, {name} bolted the {item} onto the new solar ferry at the {place}.",
            "{name} and {name2} tested the {item} at the {place} before the first voyage.",
            "Bolt the robot carried the {item} across the {place} for {name}.",
            "{name} drew plans for the {item} on a chalkboard in the {place}.",
            "{name} painted the {item} bright yellow at the {place} so it would be easy to spot.",
            "On its trial run, the solar ferry glided through the harbor channel while {name} checked the {item}.",
        ],
    },
    {
        "title": "The Lost Map",
        "place": ["library attic", "old ferry terminal", "sea caves", "lighthouse cellar",
                  "pine forest", "abandoned windmill", "sandbar island"],
        "item": ["a faded map", "a brass compass", "a coded note", "a box of old postcards",
                 "a rusted key", "a bottle with a message", "a hand-drawn star chart"],
        "time": ["One rainy afternoon", "At first light", "While exploring", "On a foggy morning"],
        "templates": [
            "{time}, {name} discovered {item} hidden in the {place}.",
            "{name} and {name2} followed clues from {item} all the way to the {place}.",
            "{name} cleaned {item} carefully and brought it from the {place} to the town archive.",
            "Using {item}, {name} found a forgotten path behind the {place}.",
            "{name} copied {item} into a notebook before returning it to the {place}.",
            "{time}, {name} showed {name2} {item} found in the {place}.",
        ],
    },
    {
        "title": "Harbor Music",
        "place": ["harbor steps", "bandstand", "ferry deck", "lighthouse lawn", "boathouse"],
        "item": ["fiddle", "accordion", "drum", "ukulele", "flute", "harmonica",
                 "xylophone", "cello", "guitar"],
        "time": ["At sunset", "On a warm evening", "During the summer fair", "On a quiet weekend afternoon"],
        "templates": [
            "{time}, {name} played the {item} at the {place} while gulls circled overhead.",
            "{name} and {name2} wrote a song about the tides and performed it on the {item} at the {place}.",
            "{name} mended a cracked {item} and played it for the first time at the {place}.",
            "A crowd gathered at the {place} when {name} began a duet on the {item} with {name2}.",
            "{name} taught a beginners' class on the {item} at the {place}.",
        ],
    },
    {
        "title": "The Map Library",
        "place": ["map library", "reading room", "archive vault", "printing room"],
        "item": ["tide charts", "island maps", "weather records", "ship drawings",
                 "bird field guides", "star atlases", "recipe collections"],
        "time": ["On a rainy morning", "After closing time", "During the winter break", "Every Thursday"],
        "templates": [
            "{time}, {name} sorted the {item} in the {place} and labeled each drawer.",
            "{name} helped {name2} find old {item} in the {place}.",
            "{name} printed fresh copies of the {item} in the {place} for the town school.",
            "{name} mended torn pages of the {item} with thin paper in the {place}.",
            "{time}, {name} read the {item} by lamplight in the {place}.",
        ],
    },
    {
        "title": "The Orchard and the Bees",
        "place": ["hillside orchard", "beehive meadow", "apple press barn", "honey shed", "wildflower field"],
        "item": ["apples", "pears", "plums", "cherries", "apricots", "peaches"],
        "time": ["At harvest time", "On a sunny morning", "In early autumn", "After the spring bloom"],
        "templates": [
            "{time}, {name} picked {item} in the hillside orchard and filled three baskets.",
            "{name} and {name2} checked the beehives near the {place} wearing veiled hats.",
            "{name} jarred fresh honey in the {place} and gave the first jar to {name2}.",
            "{name} pressed {item} and {item2} into juice at the {place} for the harvest picnic.",
            "{time}, {name} counted bees visiting the blossoms near the {place}.",
        ],
    },
    {
        "title": "The Frozen Winter",
        "place": ["frozen lake", "snowy meadow", "skating pond", "mountain trail", "town square"],
        "item": ["a snow fort", "ice sculptures", "snow lanterns", "a snow castle",
                 "a giant snowball", "a snow owl sculpture"],
        "time": ["On the coldest morning", "During the first snowfall", "On a starry winter night",
                 "In the middle of January"],
        "templates": [
            "{time}, {name} built {item} near the {place}.",
            "{name} and {name2} pulled a sled full of firewood across the {place}.",
            "{time}, {name} skated across the frozen lake while {name2} timed each lap.",
            "{name} handed out hot cocoa and wool mittens at the {place} during the winter festival.",
            "{time}, {name} followed fox tracks along the {place} wearing snowshoes.",
            "{name} helped {name2} carve {item} near the {place}.",
        ],
    },
]


def fill(template, chapter, rng):
    name, name2 = rng.sample(NAMES, 2)
    item, item2 = rng.sample(chapter["item"], 2)
    text = template.format(
        name=name, name2=name2, item=item, item2=item2,
        place=rng.choice(chapter["place"]), time=rng.choice(chapter["time"]),
    )
    return f"{chapter['title']}: {text}"


def main():
    rng = random.Random(SEED)
    seen = {ANSWER}
    documents = [ANSWER]
    per_chapter = (MAX_DOCUMENTS - 1) // len(CHAPTERS) + 1

    for chapter in CHAPTERS:
        made = 0
        for _ in range(per_chapter * 50):
            if made == per_chapter or len(documents) == MAX_DOCUMENTS:
                break
            passage = fill(rng.choice(chapter["templates"]), chapter, rng)
            if passage in seen:
                continue
            if len(passage) > MAX_CHARS:
                raise ValueError(f"Passage too long ({len(passage)} chars): {passage}")
            seen.add(passage)
            documents.append(passage)
            made += 1

    if len(documents) != MAX_DOCUMENTS:
        raise ValueError(f"Expected {MAX_DOCUMENTS:,} distinct passages; built {len(documents):,}")

    rng.shuffle(documents)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOCUMENT_FILE.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
    QUERY_FILE.write_text(QUERY + "\n", encoding="utf-8")
    print(f"Prepared {len(documents):,} passages from 'The Keepers of Lantern Bay' in {DOCUMENT_FILE}.")
    print(f"Query question: {QUERY}")
    print(f"Answer passage: doc_{documents.index(ANSWER)}")


if __name__ == "__main__":
    main()
