"""Fixed attraction guides used to build day plans (japan-guide / GO TOKYO style).

Live search still re-checks hours and ticket hints for the chosen stops.
"""

from __future__ import annotations

from smartflight.services.themes import theme_match_score


# Each stop points at a stable public guide page. Names are concrete places, not city homepages.
DESTINATION_GUIDES: dict[str, dict] = {
    "Tokyo": {
        "guide_url": "https://www.japan-guide.com/e/e2164.html",
        "guide_name": "japan-guide.com",
        "stops": [
            {
                "name": "Senso-ji Temple",
                "area": "Asakusa",
                "themes": ["history", "sightseeing"],
                "url": "https://www.japan-guide.com/e/e3001.html",
                "blurb": "Tokyo's oldest temple and the Nakamise shopping street.",
            },
            {
                "name": "Meiji Shrine",
                "area": "Harajuku",
                "themes": ["history", "nature", "sightseeing"],
                "url": "https://www.japan-guide.com/e/e3046.html",
                "blurb": "Forest shrine dedicated to Emperor Meiji and Empress Shoken.",
            },
            {
                "name": "Tokyo National Museum",
                "area": "Ueno",
                "themes": ["history", "museums", "art"],
                "url": "https://www.japan-guide.com/e/e3018.html",
                "blurb": "Japan's largest collection of cultural treasures in Ueno Park.",
            },
            {
                "name": "East Gardens of the Imperial Palace",
                "area": "Marunouchi",
                "themes": ["history", "nature", "sightseeing"],
                "url": "https://www.japan-guide.com/e/e3012.html",
                "blurb": "Former castle grounds next to Tokyo Station.",
            },
            {
                "name": "teamLab Planets",
                "area": "Toyosu",
                "themes": ["art", "sightseeing", "family"],
                "url": "https://www.japan-guide.com/e/e3045.html",
                "blurb": "Immersive digital art museum (timed tickets).",
            },
            {
                "name": "Shibuya Crossing & Hachiko",
                "area": "Shibuya",
                "themes": ["sightseeing", "shopping", "nightlife"],
                "url": "https://www.japan-guide.com/e/e3007.html",
                "blurb": "Famous scramble crossing and evening neon streets.",
            },
            {
                "name": "Shinjuku Gyoen",
                "area": "Shinjuku",
                "themes": ["nature", "sightseeing"],
                "url": "https://www.japan-guide.com/e/e3083.html",
                "blurb": "Large landscaped garden with Japanese, English, and French sections.",
            },
            {
                "name": "Tsukiji Outer Market",
                "area": "Tsukiji",
                "themes": ["food", "sightseeing"],
                "url": "https://www.japan-guide.com/e/e3024.html",
                "blurb": "Food stalls and kitchenware around the former wholesale market.",
            },
            {
                "name": "Tokyo Skytree",
                "area": "Oshiage",
                "themes": ["sightseeing", "family"],
                "url": "https://www.japan-guide.com/e/e3063.html",
                "blurb": "Tall observation tower with city views.",
            },
            {
                "name": "Akihabara",
                "area": "Akihabara",
                "themes": ["shopping", "sightseeing", "family"],
                "url": "https://www.japan-guide.com/e/e3003.html",
                "blurb": "Electronics, anime, and themed cafes.",
            },
            {
                "name": "Odaiba",
                "area": "Odaiba",
                "themes": ["sightseeing", "family", "nightlife"],
                "url": "https://www.japan-guide.com/e/e3112.html",
                "blurb": "Waterfront leisure island with malls and evening views.",
            },
            {
                "name": "Yanaka Ginza",
                "area": "Yanaka",
                "themes": ["history", "food", "sightseeing"],
                "url": "https://www.japan-guide.com/e/e3081.html",
                "blurb": "Shitamachi shopping street with old-Tokyo atmosphere.",
            },
        ],
    },
    "Paris": {
        "guide_url": "https://en.parisinfo.com/",
        "guide_name": "parisinfo.com",
        "stops": [
            {
                "name": "Louvre Museum",
                "area": "1st arr.",
                "themes": ["art", "museums", "history", "sightseeing"],
                "url": "https://www.louvre.fr/en",
                "blurb": "World-famous art museum on the Right Bank.",
            },
            {
                "name": "Eiffel Tower",
                "area": "7th arr.",
                "themes": ["sightseeing", "family"],
                "url": "https://www.toureiffel.paris/en",
                "blurb": "Iconic tower with summit views.",
            },
            {
                "name": "Notre-Dame & Île de la Cité",
                "area": "4th arr.",
                "themes": ["history", "sightseeing"],
                "url": "https://www.notredamedeparis.fr/en/",
                "blurb": "Historic island heart of Paris.",
            },
            {
                "name": "Musée d'Orsay",
                "area": "7th arr.",
                "themes": ["art", "museums"],
                "url": "https://www.musee-orsay.fr/en",
                "blurb": "Impressionist masterpieces in a former railway station.",
            },
            {
                "name": "Montmartre & Sacré-Cœur",
                "area": "18th arr.",
                "themes": ["sightseeing", "art", "history"],
                "url": "https://www.sacre-coeur-montmartre.com/english/",
                "blurb": "Hilltop basilica and village streets.",
            },
            {
                "name": "Le Marais",
                "area": "3rd/4th arr.",
                "themes": ["sightseeing", "food", "shopping", "history"],
                "url": "https://en.parisinfo.com/discovering-paris/the-paris-of/the-marais",
                "blurb": "Historic district with cafes, boutiques, and museums.",
            },
            {
                "name": "Centre Pompidou",
                "area": "4th arr.",
                "themes": ["art", "museums", "sightseeing"],
                "url": "https://www.centrepompidou.fr/en/",
                "blurb": "Modern art museum with rooftop city views.",
            },
            {
                "name": "Sainte-Chapelle",
                "area": "1st arr.",
                "themes": ["history", "sightseeing", "art"],
                "url": "https://www.sainte-chapelle.fr/en/",
                "blurb": "Gothic chapel known for stained-glass windows.",
            },
            {
                "name": "Musée Rodin",
                "area": "7th arr.",
                "themes": ["art", "museums", "nature"],
                "url": "https://www.musee-rodin.fr/en",
                "blurb": "Rodin sculptures indoors and in the garden.",
            },
            {
                "name": "Latin Quarter & Pantheon",
                "area": "5th arr.",
                "themes": ["history", "sightseeing", "food"],
                "url": "https://www.paris-pantheon.fr/en/",
                "blurb": "Student district, bookshops, and the Panthéon.",
            },
            {
                "name": "Versailles day trip",
                "area": "Versailles",
                "themes": ["history", "sightseeing", "art"],
                "url": "https://en.chateauversailles.fr/",
                "blurb": "Palace and gardens; allow most of a day.",
            },
            {
                "name": "Canal Saint-Martin",
                "area": "10th arr.",
                "themes": ["sightseeing", "food", "nightlife"],
                "url": "https://en.parisinfo.com/transport/158160/Canal-Saint-Martin",
                "blurb": "Canal walks, cafes, and local atmosphere.",
            },
            {
                "name": "Musée de l'Orangerie",
                "area": "1st arr.",
                "themes": ["art", "museums"],
                "url": "https://www.musee-orangerie.fr/en",
                "blurb": "Monet's Water Lilies in the Tuileries.",
            },
        ],
    },
    "New York": {
        "guide_url": "https://www.nycgo.com/",
        "guide_name": "nycgo.com",
        "stops": [
            {
                "name": "The Metropolitan Museum of Art",
                "area": "Upper East Side",
                "themes": ["art", "museums", "history", "sightseeing"],
                "url": "https://www.metmuseum.org/",
                "blurb": "One of the world's great encyclopedic art museums on Fifth Avenue.",
            },
            {
                "name": "Statue of Liberty & Ellis Island",
                "area": "New York Harbor",
                "themes": ["history", "sightseeing", "family"],
                "url": "https://www.nps.gov/stli/index.htm",
                "blurb": "Harbor icons reached by ferry; timed tickets recommended.",
            },
            {
                "name": "Central Park",
                "area": "Manhattan",
                "themes": ["nature", "sightseeing", "family"],
                "url": "https://www.centralparknyc.org/",
                "blurb": "Vast urban park for walks, lakes, and museum-edge views.",
            },
            {
                "name": "Museum of Modern Art (MoMA)",
                "area": "Midtown",
                "themes": ["art", "museums"],
                "url": "https://www.moma.org/",
                "blurb": "Modern and contemporary art collection in Midtown.",
            },
            {
                "name": "Times Square & Broadway",
                "area": "Midtown",
                "themes": ["sightseeing", "nightlife", "shopping"],
                "url": "https://www.nycgo.com/attractions/times-square/",
                "blurb": "Neon crossroads and theater district evenings.",
            },
            {
                "name": "9/11 Memorial & Museum",
                "area": "Lower Manhattan",
                "themes": ["history", "sightseeing"],
                "url": "https://www.911memorial.org/",
                "blurb": "Memorial pools and museum at the World Trade Center site.",
            },
            {
                "name": "Brooklyn Bridge & DUMBO",
                "area": "Brooklyn",
                "themes": ["sightseeing", "history", "food"],
                "url": "https://www.nycgo.com/attractions/brooklyn-bridge/",
                "blurb": "Walk the bridge for skyline views, then cafes in DUMBO.",
            },
            {
                "name": "High Line & Chelsea Market",
                "area": "Chelsea / Meatpacking",
                "themes": ["sightseeing", "food", "art"],
                "url": "https://www.thehighline.org/",
                "blurb": "Elevated park walk paired with food halls nearby.",
            },
            {
                "name": "American Museum of Natural History",
                "area": "Upper West Side",
                "themes": ["museums", "family", "sightseeing"],
                "url": "https://www.amnh.org/",
                "blurb": "Dinosaurs, planetarium, and science halls beside Central Park.",
            },
            {
                "name": "Empire State Building",
                "area": "Midtown",
                "themes": ["sightseeing", "family"],
                "url": "https://www.esbnyc.com/",
                "blurb": "Classic observation decks over Midtown Manhattan.",
            },
        ],
    },
    "London": {
        "guide_url": "https://www.visitlondon.com/",
        "guide_name": "visitlondon.com",
        "stops": [
            {
                "name": "British Museum",
                "area": "Bloomsbury",
                "themes": ["history", "museums", "art"],
                "url": "https://www.britishmuseum.org/",
                "blurb": "World cultures collection with free general admission.",
            },
            {
                "name": "Tower of London",
                "area": "Tower Hamlets",
                "themes": ["history", "sightseeing"],
                "url": "https://www.hrp.org.uk/tower-of-london/",
                "blurb": "Historic fortress and Crown Jewels on the Thames.",
            },
            {
                "name": "Westminster & Big Ben",
                "area": "Westminster",
                "themes": ["history", "sightseeing"],
                "url": "https://www.visitlondon.com/things-to-do/sightseeing/london-attraction/big-ben",
                "blurb": "Parliament, the Elizabeth Tower, and Westminster Abbey nearby.",
            },
            {
                "name": "Tate Modern",
                "area": "Bankside",
                "themes": ["art", "museums"],
                "url": "https://www.tate.org.uk/visit/tate-modern",
                "blurb": "Contemporary art in a former power station.",
            },
            {
                "name": "Borough Market",
                "area": "Southwark",
                "themes": ["food", "sightseeing"],
                "url": "https://boroughmarket.org.uk/",
                "blurb": "Historic food market near London Bridge.",
            },
            {
                "name": "Hyde Park & Kensington Gardens",
                "area": "Westminster / Kensington",
                "themes": ["nature", "sightseeing", "family"],
                "url": "https://www.royalparks.org.uk/visit/parks/hyde-park",
                "blurb": "Central royal parks for walking and museums on the edge.",
            },
            {
                "name": "National Gallery",
                "area": "Trafalgar Square",
                "themes": ["art", "museums"],
                "url": "https://www.nationalgallery.org.uk/",
                "blurb": "European paintings from the Middle Ages to the early 20th century.",
            },
            {
                "name": "Covent Garden & Neal's Yard",
                "area": "Covent Garden",
                "themes": ["sightseeing", "food", "shopping"],
                "url": "https://www.visitlondon.com/things-to-do/london-areas/covent-garden",
                "blurb": "Street performers, shopping arcades, and casual dining.",
            },
            {
                "name": "St Paul's Cathedral",
                "area": "City of London",
                "themes": ["history", "sightseeing"],
                "url": "https://www.stpauls.co.uk/",
                "blurb": "Wren's dome with galleries overlooking the City.",
            },
            {
                "name": "Shakespeare's Globe & South Bank walk",
                "area": "Bankside",
                "themes": ["history", "sightseeing", "art"],
                "url": "https://www.shakespearesglobe.com/",
                "blurb": "Replica Elizabethan theatre and riverside views.",
            },
            {
                "name": "Camden Market",
                "area": "Camden",
                "themes": ["food", "shopping", "nightlife"],
                "url": "https://www.camdenmarket.com/",
                "blurb": "Street food, indie shops, and canal-side browsing.",
            },
            {
                "name": "Natural History Museum",
                "area": "South Kensington",
                "themes": ["museums", "family", "science"],
                "url": "https://www.nhm.ac.uk/",
                "blurb": "Dinosaurs, earth galleries, and free general admission.",
            },
            {
                "name": "Greenwich & Cutty Sark",
                "area": "Greenwich",
                "themes": ["history", "sightseeing", "nature"],
                "url": "https://www.rmg.co.uk/",
                "blurb": "Maritime museum, prime meridian, and park views of the Thames.",
            },
        ],
    },
    "Singapore": {
        "guide_url": "https://www.visitsingapore.com/",
        "guide_name": "visitsingapore.com",
        "stops": [
            {
                "name": "Gardens by the Bay",
                "area": "Marina Bay",
                "themes": ["nature", "sightseeing", "family"],
                "url": "https://www.gardensbythebay.com.sg/",
                "blurb": "Conservatories and Supertree Grove by the bay.",
            },
            {
                "name": "Marina Bay Sands & Helix Bridge",
                "area": "Marina Bay",
                "themes": ["sightseeing", "nightlife"],
                "url": "https://www.marinabaysands.com/",
                "blurb": "Waterfront skyline views and evening light shows.",
            },
            {
                "name": "Chinatown & Sri Mariamman Temple",
                "area": "Chinatown",
                "themes": ["history", "food", "sightseeing"],
                "url": "https://www.visitsingapore.com/see-do-singapore/places-to-see/chinatown/",
                "blurb": "Heritage streets, temples, and food.",
            },
            {
                "name": "National Gallery Singapore",
                "area": "City Hall",
                "themes": ["art", "museums", "history"],
                "url": "https://www.nationalgallery.sg/",
                "blurb": "Southeast Asian art in the former City Hall and Supreme Court.",
            },
            {
                "name": "Sentosa",
                "area": "Sentosa",
                "themes": ["family", "sightseeing", "nature"],
                "url": "https://www.sentosa.com.sg/",
                "blurb": "Island beaches, Universal Studios, and cable car access.",
            },
            {
                "name": "Hawker centres (Maxwell / Lau Pa Sat)",
                "area": "CBD / Chinatown",
                "themes": ["food", "sightseeing"],
                "url": "https://www.visitsingapore.com/dining-drinks-singapore/local-dishes/",
                "blurb": "Local dishes at classic hawker centres.",
            },
        ],
    },
}


def guide_for(destination: str | None) -> dict | None:
    if not destination:
        return None
    key = destination.strip()
    if key in DESTINATION_GUIDES:
        return DESTINATION_GUIDES[key]
    for name, guide in DESTINATION_GUIDES.items():
        if name.lower() == key.lower():
            return guide
    return None


def pick_stops(destination: str | None, interests: list[str] | None, count: int) -> list[dict]:
    guide = guide_for(destination)
    if not guide:
        return []
    return _rank_stops(guide["stops"], interests, count)


def resolve_stops(
    destination: str | None,
    interests: list[str] | None,
    count: int,
    *,
    discovered: list[dict] | None = None,
) -> tuple[dict, list[dict]]:
    """Return (guide_meta, stops). Uses a fixed city guide when available."""
    guide = guide_for(destination)
    if guide:
        return guide, _rank_stops(guide["stops"], interests, count)
    stops = list(discovered or [])
    meta = {
        "guide_url": None,
        "guide_name": "live attraction search",
        "stops": stops,
    }
    return meta, _rank_stops(stops, interests, count) if stops else []


def _rank_stops(stops: list[dict], interests: list[str] | None, count: int) -> list[dict]:
    ranked: list[tuple[int, int, dict]] = []
    for index, stop in enumerate(stops):
        score = theme_match_score(stop.get("themes") or [], interests)
        ranked.append((-score, index, stop))
    ranked.sort()
    chosen = [item[2] for item in ranked[: max(count, 1)]]
    # Prefer high-scoring stops, but always return enough concrete places for the day count.
    if len(chosen) < min(count, len(stops)):
        seen = {stop["name"] for stop in chosen}
        for stop in stops:
            if stop["name"] in seen:
                continue
            chosen.append(stop)
            if len(chosen) >= count:
                break
    return chosen
