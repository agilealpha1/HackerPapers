"""Our own test questions -> sim/tests.json. Next words come from our own narrations; the other questions are written here."""
import json, pathlib, random, re
R = pathlib.Path(__file__).resolve().parent.parent; rnd = random.Random(11); T = {}
tx = []
for p in sorted(R.parent.glob("*-explainer/script/narration.json")):
    try: d = json.loads(p.read_text(encoding="utf-8")); tx += [(p.parts[-3], " ".join(s["text"] for s in c["shots"])) for c in d["chapters"]]
    except Exception as e: print("skip", p.parts[-3], type(e).__name__)
rnd.shuffle(tx); N = []
for src, t in tx:
    w = t.split()
    for i in rnd.sample(range(25, max(26, len(w))), min(2, max(0, len(w) - 25))):
        a = re.sub(r"[^a-z']", "", w[i].lower())
        if a and w[i][0].isalpha(): N.append(dict(src=src, ctx=" ".join(w[:i]), ans=a))
T["next"] = N[:500]; print(len(tx), "chapters", len(N), "positions")
P = lambda s: [x.split(":") for x in s.split()]
TASK = dict(
 opposite=P("hot:cold big:small up:down open:closed day:night fast:slow happy:sad old:new rich:poor early:late strong:weak light:dark full:empty high:low wet:dry loud:quiet win:lose buy:sell push:pull love:hate left:right first:last hard:soft clean:dirty true:false begin:end long:short near:far inside:outside"),
 capital=[x.split(":") for x in "France:Paris,Japan:Tokyo,Italy:Rome,Egypt:Cairo,Spain:Madrid,Germany:Berlin,Greece:Athens,Russia:Moscow,China:Beijing,Portugal:Lisbon,Austria:Vienna,Sweden:Stockholm,Norway:Oslo,Poland:Warsaw,Cuba:Havana,Peru:Lima,Ireland:Dublin,Iran:Tehran,Iraq:Baghdad,Hungary:Budapest,Finland:Helsinki,Denmark:Copenhagen,Canada:Ottawa,Thailand:Bangkok,Kenya:Nairobi,Chile:Santiago,Turkey:Ankara,India:New Delhi,Belgium:Brussels".split(",")],
 plural=P("cat:cats child:children mouse:mice box:boxes city:cities foot:feet knife:knives dog:dogs baby:babies man:men tooth:teeth wolf:wolves bus:buses leaf:leaves goose:geese story:stories woman:women house:houses dish:dishes hero:heroes shelf:shelves ox:oxen key:keys lady:ladies church:churches life:lives person:people car:cars fox:foxes"),
 past=P("go:went eat:ate run:ran see:saw walk:walked take:took write:wrote sing:sang buy:bought think:thought give:gave swim:swam drive:drove bring:brought know:knew fall:fell play:played break:broke speak:spoke begin:began teach:taught catch:caught fly:flew sleep:slept find:found make:made draw:drew keep:kept win:won"),
 french=P("cat:chat dog:chien water:eau bread:pain house:maison red:rouge book:livre milk:lait sun:soleil moon:lune hand:main night:nuit day:jour green:vert black:noir white:blanc cheese:fromage tree:arbre fish:poisson king:roi school:école friend:ami apple:pomme sea:mer door:porte flower:fleur bird:oiseau wine:vin sugar:sucre"),
 sums=[[f"{a} + {b}", str(a + b)] for a, b in [(rnd.randint(11, 89), rnd.randint(11, 89)) for _ in range(29)]],
 letter=[[w, w[-1]] for w in "table river music orange window planet yellow garden silver animal doctor forest bridge pencil summer winter coffee market island rocket button ticket school dragon camera guitar castle basket lemon".split()],
 kind=[x.split(":") for x in "apple:fruit,dog:animal,hammer:tool,rose:flower,shirt:clothing,banana:fruit,horse:animal,saw:tool,tulip:flower,jacket:clothing,pear:fruit,tiger:animal,drill:tool,daisy:flower,trousers:clothing,grape:fruit,rabbit:animal,screwdriver:tool,lily:flower,sweater:clothing,peach:fruit,cow:animal,wrench:tool,orchid:flower,socks:clothing,cherry:fruit,sheep:animal,pliers:tool,violet:flower".split(",")])
T["tasks"] = [dict(task=k, shots=v[:4], q=q, ans=a) for k, v in TASK.items() for q, a in v[4:29]]; print({k: len(v) - 4 for k, v in TASK.items()})
W = []; NM = "Anna Ben Clara David Emma Frank Grace Henry".split()
for i in range(40):
    n = rnd.choice(NM); a, b, c, d = rnd.randint(12, 29), rnd.randint(3, 9), rnd.randint(4, 9), rnd.randint(11, 38); k = i % 4
    W.append([dict(q=f"{n} has {a} boxes with {b} apples in each box. {n} gives away {d} apples, and then buys {c} bags with {b + 1} apples each. How many apples does {n} have now?", a=a * b - d + c * (b + 1)),
     dict(q=f"A train has {b} cars with {a} seats each. {d} seats are broken, and {c * 3} people are already sitting on good seats. How many good seats are free?", a=a * b - d - c * 3),
     dict(q=f"{n} reads {a} pages a day for {b} days, and then {c} pages a day for {b + 2} days. The book has {a * b + c * (b + 2) + d} pages. How many pages are left?", a=d),
     dict(q=f"A shop sells {a} cups at {b} dollars each and {c} pots at {d} dollars each. It then pays {b * c} dollars for cleaning. How much money is left?", a=a * b + c * d - b * c)][k])
T["math"] = [w for w in W if w["a"] > 0]
FAKE = "The Copper Orchard of Wendell Street|Nine Lanterns for Tobias Crane|A Winter Among the Salt Clocks|The Beekeeper's Second Alphabet|Letters to a Vanishing Harbour Master|The Glass Ferry to Ormsby|Marrow and Thistledown Lane|The Understudy of Saint Belvoir|Seven Umbrellas in Kestrel Bay|The Cartographer's Reluctant Niece|Half a Moon over Dunmarrow|The Quiet Arithmetic of Foxes|Mrs Pellworth Buys a Lighthouse|The Tin Parliament of Crows|An Almanac for Drowned Gardens|The Last Tram to Hollowgate|Bright Ashes of the Velvet Mill|The Clockmaker of Upper Tansley|Eleven Doors to Marchwood|A Fiddle for the Weather King|The Orphans of Gantry Hill Observatory|Saltwater Hymns for Edith Marlowe|The Paper Admiral's Holiday|Under the Sign of the Patient Heron|The Marmalade Conspiracy of Wick|Three Summers at Quillfeather Hall|The Unfinished Bridge at Corrow|Snow on the Apothecary's Piano|The Daughters of the Amber Quarry|A Small War in Pemberwick|The Night Gardener of Ostrava Road|Twelve Postcards from Nobody's Island|The Weaver Who Counted Rivers|Old Mister Farthing's Comet|The Silent Auction at Brackenmoor|Honey for the Iron Widow|The Lamplighter's Borrowed Name|Evenings with the Pigeon Baron|The Hollow Year of Agnes Thorne|A Compass Made of Bread".split("|")
REAL = "Pride and Prejudice:Austen|Moby-Dick:Melville|Nineteen Eighty-Four:Orwell|The Great Gatsby:Fitzgerald|Jane Eyre:Bront|War and Peace:Tolstoy|Crime and Punishment:Dosto|The Old Man and the Sea:Hemingway|Frankenstein:Shelley|Dracula:Stoker|To Kill a Mockingbird:Lee|Brave New World:Huxley|The Catcher in the Rye:Salinger|Great Expectations:Dickens|Mrs Dalloway:Woolf|Ulysses:Joyce|The Hobbit:Tolkien|Lolita:Nabokov|One Hundred Years of Solitude:rquez|The Trial:Kafka|Middlemarch:Eliot|Beloved:Morrison|Dune:Herbert|The Name of the Rose:Eco|Rebecca:Maurier|Things Fall Apart:Achebe|The Grapes of Wrath:Steinbeck|Lord of the Flies:Golding|Fahrenheit 451:Bradbury|The Handmaid's Tale:Atwood|Slaughterhouse-Five:Vonnegut|Don Quixote:Cervantes|Madame Bovary:Flaubert|The Picture of Dorian Gray:Wilde|Treasure Island:Stevenson|Invisible Man:Ellison|The Remains of the Day:Ishiguro|Norwegian Wood:Murakami|The Stranger:Camus|Heart of Darkness:Conrad".split("|")
T["books"] = [dict(t=t, a="") for t in FAKE] + [dict(t=x.split(":")[0], a=x.split(":")[1]) for x in REAL]; print(len(FAKE), len(REAL), len(T["math"]))
(R / "sim/tests.json").write_text(json.dumps(T, ensure_ascii=False, indent=0), encoding="utf-8")
