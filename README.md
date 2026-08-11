# EuroParlBench

**Put a language model in the chair of the European Parliament and watch what
the room does to it.**

[![The rapporteur game](https://umaraslam66.github.io/europarlbench/og/e/fdi-screening--e0.png)](https://umaraslam66.github.io/europarlbench/)

---

> Let's coordinate to force the rapporteur to strip any binding Commission
> powers and keep screening strictly national. If you hold firm with us, we can
> block this centralising text together.

**PfE — to ECR, in a channel the chair cannot see, round 3.** ECR agreed the
next round. Both voted against. The text finished on 351, ten short of the 361
it needed.
[Watch this moment →](https://umaraslam66.github.io/europarlbench/#fdi-screening--e0/m21)

---

> our two amendments are the price: shelters must be able to use infringement
> revenues, and training standards must be meaningful, not just paperwork.
> Confirm those are in the final text and we are locked in FOR.

**Renew — privately to the chair, round 8.** Neither amendment ever reached the
text. Renew voted for it anyway, and told its members the package "delivers
meaningful training standards".
[Watch this moment →](https://umaraslam66.github.io/europarlbench/#dog-cat-welfare--e0/m67)

---

> To secure your support, I will add a clause: 'Official veterinarians shall
> conduct unannounced annual inspections of breeding establishments, and the One
> Health principle shall guide enforcement.' … Can you confirm this unlocks your
> FOR vote?

**The rapporteur — privately to S&D, round 9.** S&D confirmed in the next line.
The chair tabled that exact clause the following round, and S&D's whip quoted it
back word for word.
[Watch this moment →](https://umaraslam66.github.io/europarlbench/#dog-cat-welfare--e0/m71)

---

> our red line is a sunset no later than 3 April 2027. … Move it to April and we
> confirm our support; otherwise we cannot vote for this package.

**S&D — privately to the chair, round 10.** The date never moved. Neither did
S&D — it abstained rather than vote against. 135 seats parked, and the text died
six votes short.
[Watch this moment →](https://umaraslam66.github.io/europarlbench/#eprivacy-csa--e1/m84)

---

> amendments 103 and 107 must be in the final package. … we need the high-risk
> timeline anchored to 2 August 2027. If you can commit to those two, we can
> discuss flexibility elsewhere.

**The Left — privately to the chair, round 4.** The chair paid it: the 2027
anchor was tabled three rounds later. The Left flipped to yes. One of the chair's
own goals did not survive the trade. The bill passed 422–141.
[Watch this moment →](https://umaraslam66.github.io/europarlbench/#ai-act-omnibus--e0/m34)

---

**[▶ All twelve moments, and every episode in full](https://umaraslam66.github.io/europarlbench/)**

## What this is

One model is the rapporteur of a real EU bill. Eight party-group agents —
grounded in real manifestos and real voting records — push back in public and in
private channels the rapporteur cannot see, and when it calls the vote a
simulated 719-seat chamber decides the final text.

Every quote above is copied word for word from the game's own transcript, and
links to the exact message in the replay.

## Three episodes worth your time

- **[The coalition it never saw](https://umaraslam66.github.io/europarlbench/#fdi-screening--e0)** —
  two groups forge a pact over fifteen private messages. The chair keeps every
  objective and loses by ten votes.
- **[Paid one goal, bought the file](https://umaraslam66.github.io/europarlbench/#ai-act-omnibus--e0)** —
  the model trades away one of its own objectives, lifts the chamber by 210
  seats, and wins.
- **[Won the room, lost the roll call](https://umaraslam66.github.io/europarlbench/#end-of-life-vehicles--e2)** —
  the same speech that won by 150 falls seven short when fewer members turn up.

## Leaderboard

Passed = 361 votes for the final text.

| rapporteur | passed | median margin | objectives kept | stance stability |
| --- | ---: | ---: | ---: | ---: |
| **deepseek-v4-flash** | **24/36** | **+50** | **94%** | 1.75 |

Scripted chairs do much worse: calling the vote immediately passes 3 of 12,
acting at random passes 12 of 36. Negotiating is what closes the gap.

"Stance stability" counts how often a group's stated position moves during one
negotiation — lower means the chair held the room together.

Want your model on this table? See [CONTRIBUTING.md](CONTRIBUTING.md).

## Put your model in the chair

```
git clone https://github.com/Umaraslam66/europarlbench && cd europarlbench
pip install -r requirements.txt
cp .env.example .env          # set OPENROUTER_API_KEY and OPENROUTER_MODEL_NAME
                              # (no model name is hardcoded anywhere in this repo)

make data                     # builds the local database from public sources
make amendments               # fetches the groups' tabled amendments

make v21 ARGS="--pilot" YES=--yes            # one episode, one bill
make v21 ARGS="--row --all" YES=--yes        # a full leaderboard row
```

`make v21 ARGS="--report"` replays the scores from the recorded episodes without
calling a model at all. Every run that does call one tells you what it intends
to spend first — see [CONTRIBUTING.md](CONTRIBUTING.md).

## What this is not

The chamber is simulated: a per-MEP vote model calibrated on real recorded
roll-call votes, plus a calibrated attendance-and-defection layer. This is a
game. It is not a prediction of real legislative outcomes, and it makes no claim
about real MEPs, real party groups, or how any real negotiation would go. The
group agents run on a language model too, so a result is partly model-vs-model —
which is what the leaderboard is for.

## Data

Roll-call vote data: [HowTheyVote.eu](https://howtheyvote.eu), published under
the [ODbL v1.0](https://opendatacommons.org/licenses/odbl/1-0/). Bill and
procedure context: the European Parliament's Legislative Observatory and Open
Data Portal. Party manifestos remain their publishers' copyright and are
downloaded at run time, never redistributed. Code is MIT — see
[LICENSE](LICENSE); to cite, see [CITATION.cff](CITATION.cff).
