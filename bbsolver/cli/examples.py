"""Small examples for each command and action in the CLI help."""

# Show the same discovery command on its own page and before its matching
# check so the two lines can be run together in a fresh directory.
_RUN = "bbsolver run 1RB---_1LZ--- --steps 2"
_DECIDE = "bbsolver decide 1RB---_1LZ--- --start A --cert-out claims.tsv"
_TRACE = "bbsolver discover-trace 1RB---_1LZ--- --out halt.trace"
_SWEEP = "bbsolver sweep discover 1RB---_1LZ--- --out sweep.txt"
_PACKED = "bbsolver packed discover 2RB------_1LZ------ --out packed.txt"
_NESTED = "bbsolver nested discover 1RB---_1LZ--- --out terminal.json"
_PAIRED = "bbsolver paired discover 1RB---_1LZ--- --out paired.json"
_REACH = "bbsolver reach discover 1LA--- --target -7 --out arrival.json"
_FRONTIER = "bbsolver frontier discover 1RA--- --out outward.json"
_CROSSING = "bbsolver crossing discover 1LB1RA_0RA1LB --auto --out grow.json"
_COUNTER = "2LB1RA2RA2LB_1LC1LB3LB---_0RA---------"
_COUNTDOWN = f"bbsolver countdown discover {_COUNTER} --start B --out counter.json"
_GUARD = 'bbsolver guard discover 1RB---_1LZ--- "A:[0]0" --delay 1 --out test.json'
_BLANK = 'bbsolver guard blank 1RB---_1RB--- --event "A:[0]" --prefix 1 --out times.json'
_SYNC = "bbsolver sync discover 0RA--- 0LA--- --states A:A --count 4 --out match.json"
_GROUP = "bbsolver sync group 1RB---_1RB--- --out joins.json"

EXAMPLES = {
    ("score",): "bbsolver score 2RB------_1LZ------ --out halt.bbc",
    ("analyze",): "bbsolver analyze 1RB1LB_1LA1RZ",
    ("prove",): "bbsolver prove 0RA0RA --method frontier",
    ("inspect",): "bbsolver analyze 1RB1LB_1LA1RZ --out six.bbc\nbbsolver inspect six.bbc",
    ("verify",): "bbsolver prove 0RA0RA --out proof.bbc\nbbsolver verify proof.bbc",
    ("resume",): "bbsolver analyze 1RB1LB_1LA1RZ --steps 2 --out open.bbc\nbbsolver resume open.bbc",
    ("help",): "bbsolver help packed check",
    ("commands",): "bbsolver commands --group proofs",
    ("doctor",): "bbsolver doctor --json",
    ("search",): "bbsolver search scan 1RA--- --steps 20",
    ("search", "scan"): "bbsolver search scan 1RA--- --steps 20",
    ("search", "rank"): "bbsolver search rank 1RA--- --steps 20 --top 1",
    ("search", "neighbors"): "bbsolver search neighbors 1RB---_1LZ--- --limit 3",
    ("hardware",): "bbsolver hardware --probe",

    ("run",): _RUN,
    ("canonicalize",): "bbsolver canonicalize 1LB---_1RZ---",
    ("batch",): "bbsolver batch examples/batch.txt --steps 6",
    ("decide",): _DECIDE,
    ("check-cert",): _DECIDE + "\nbbsolver check-cert --certificate claims.tsv",
    ("deep",): "bbsolver deep examples/pairs.txt --out session --stages 10",
    ("selftest",): "bbsolver selftest",

    ("accel",): "bbsolver accel 1RB---_1LZ--- --seconds 2",
    ("sym-run",): 'bbsolver sym-run 1RA1RA "[A] 0 1^N 0" --max-n 4',
    ("discover-trace",): _TRACE,
    ("check-trace",): _TRACE + "\nbbsolver check-trace 1RB---_1LZ--- --certificate halt.trace",
    ("sweep",): _SWEEP,
    ("sweep", "discover"): _SWEEP,
    ("sweep", "check"): _SWEEP + "\nbbsolver sweep check 1RB---_1LZ--- --certificate sweep.txt",
    ("packed",): _PACKED,
    ("packed", "discover"): _PACKED,
    ("packed", "check"): (
        _PACKED + "\nbbsolver packed check 2RB------_1LZ------ --certificate packed.txt"
    ),
    ("nested",): _NESTED,
    ("nested", "discover"): _NESTED,
    ("nested", "check"): _NESTED + "\nbbsolver nested check 1RB---_1LZ--- --certificate terminal.json",
    ("paired",): _PAIRED,
    ("paired", "discover"): _PAIRED,
    ("paired", "check"): _PAIRED + "\nbbsolver paired check 1RB---_1LZ--- --certificate paired.json",

    ("reach",): _REACH,
    ("reach", "discover"): _REACH,
    ("reach", "check"): _REACH + "\nbbsolver reach check 1LA--- --target -7 --certificate arrival.json",
    ("frontier",): _FRONTIER,
    ("frontier", "discover"): _FRONTIER,
    ("frontier", "detect"): _FRONTIER,
    ("frontier", "check"): _FRONTIER + "\nbbsolver frontier check 1RA--- --certificate outward.json",
    ("frontier", "local"): "bbsolver frontier local 1RA--- --state A --side R --period 1",
    ("crossing",): _CROSSING,
    ("crossing", "discover"): _CROSSING,
    ("crossing", "prove"): (
        "bbsolver crossing prove 1LB1RA_0RA1LB --goal grow --begin 6 --end 12 --cut 1,2 --out grow.json"
    ),
    ("crossing", "check"): (
        _CROSSING + "\nbbsolver crossing check 1LB1RA_0RA1LB --goal grow --certificate grow.json"
    ),
    ("countdown",): _COUNTDOWN,
    ("countdown", "discover"): _COUNTDOWN,
    ("countdown", "check"): (
        _COUNTDOWN + f"\nbbsolver countdown check {_COUNTER} --start B --certificate counter.json"
    ),
    ("guard",): _GUARD,
    ("guard", "discover"): _GUARD,
    ("guard", "check"): _GUARD + '\nbbsolver guard check 1RB---_1LZ--- "A:[0]0" --certificate test.json',
    ("guard", "blank"): _BLANK,
    ("guard", "check-blank"): (
        _BLANK + '\nbbsolver guard check-blank 1RB---_1RB--- --event "A:[0]" --certificate times.json'
    ),
    ("sync",): _SYNC,
    ("sync", "discover"): _SYNC,
    ("sync", "check"): (
        _SYNC + "\nbbsolver sync check 0RA--- 0LA--- --states A:A --count 4 --certificate match.json"
    ),
    ("sync", "group"): _GROUP,
    ("sync", "check-group"): (
        _GROUP + "\nbbsolver sync check-group 1RB---_1RB--- --certificate joins.json"
    ),

    ("plugins",): "bbsolver plugins",
    ("propose",): "bbsolver propose builtin:bulk 1RB1LB_1LA1RZ --out bulk.trace",
}
