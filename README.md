# Evaluating screens: easy to see, hard to measure

**Video:** [YouTube](https://www.youtube.com/watch?v=wOioVHp_QcY) · **Data:** SkillCorner open data, Liga ACB 2025-26 (10 games) · **License:** MIT

## 1. The problem
I play basketball as a big man, and on offense most of what I do is set screens, mostly in the pick-and-roll. The problem is that I don't know how to grade my screens: I only see how the action ends. Sometimes I set a great screen and my point guard loses the ball; sometimes I screen nothing and he hits a tough shot. No box-score stat tells you whether a big is good at creating good looks, even though the pick-and-roll is the most used action in pro basketball. Now imagine a scout who wants to pair a big man with his point guard: 50 profiles to check, time to watch 5. This is a shot-quality question seen from the screen: can we measure how well a screener creates good looks, for himself or his teammates? (Spoiler: it is hard.)

## 2. The measure
In basketball advantages are spaces, so I started from distance. In the pick-and-roll it has to be measured from the nearest defender, frame by frame, not from the assigned one: switches and hedges make the assigned defender misleading. Measured this way, the first finding: the screen rarely isolates the ball handler in open space (more than 3 ft of extra separation in 9% of picks, against 6% of isolations). The defense does not let the handler go free: it rotates, and the space moves elsewhere. So the measure credits the screener with the space created for himself plus the most open teammate, measured only until the ball moves (first pass, shot, turnover or foul, max 2 s), so that space coming from an action already going well is not counted. Sample: 1,278 picks against show or drop coverage, 131 screeners.

## 3. What the data say
The role decides who gets the space. Against the show, rollers and poppers create the same total space (8.3 vs 8.4 ft): the popper keeps it, the roller gives it to his teammates by drawing help. Measuring only the screener's own distance would penalise rollers.

Space is also worth points (Figure 1): against the show, every 3 ft of space created is worth +0.09 points per chance, controlling for game, court zone and the ball handler's own space. In practice, a screen in the top quarter instead of the bottom quarter is worth about +0.2 points per chance: the gap between an average chance (0.9 points) and a very good one (1.1). I wrote this hypothesis down before the final test, but the analysis as a whole was exploratory: read it as a strong signal, not a proof. Against the drop the effect is smaller (+0.07) and less robust.

The extra points do not come from fewer turnovers or more free throws: the first shot after the screen goes in more often. Yet SkillCorner's shot quality for that shot does not rise, so space seems to help the shooter in a way shot quality does not capture (rhythm? a defense still rotating?), or it is partly noise.

Contact is not the ingredient: screens with and without contact create the same space, consistent with a screener also creating advantage by reading the defense (slips, early releases). Finally, rating 16 random picks blind, without seeing the measure, my ratings and the measure agree (Spearman 0.75), a small check with a single rater, but an encouraging one.

![Figure 1](figures/fig1_space_to_points.png)

## 4. Using it: from 50 profiles to 5
A scout with 50-60 profiles could shortlist the top 5 bigs at creating space, and also separate rollers from poppers. The final choice stays with the human eye. A reliable value needs 60-80 picks per player (2-4 games for a big who screens a lot). With 10 games nobody stands out from the average (Figure 2): the figure shows the method, not a ranking to use. With a season of tracking, which SkillCorner already collects, the measure could be computed for every rotation big in a league and checked on whether it predicts future points. A second use, still a hypothesis, is for coaches: preparing the coverage against an opposing big depending on how he creates space (roll or pop).

![Figure 2](figures/fig2_screener_ranking.png)

## 5. Limits and next steps
Limits: the tracking data cover only 10 games, and most players appear in one game only, so player, team and opponent are mixed. Picks are detected by an algorithm, so screens that hit nobody ("screening air") are probably missing: only 4% of detected picks never come close to the defender. The distance is static (no speed or direction), feet are not weighted by court zone (in the eye test, a backcourt screen scored high), and the most open teammate is not always freed by the screen.
Going forward: weight space by court zone or EPV, add velocities, timing and angle of the screen, and study switches and the mismatches they create, all with a full season of data. `screen_space` could become a small Python package.

## How to reproduce

Requirements: Python 3.10+, Git and [Git LFS](https://git-lfs.com).

```bash
git clone https://github.com/Bigmonz-17/analytics-cup-2.0-evaluating-screens.git
cd analytics-cup-2.0-evaluating-screens
git lfs install
git clone https://github.com/SkillCorner/opendata-basketball.git   # data, ~400 MB
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

`run_all.py` (about 15 s) builds one row per pick (`build_measures.py`), writes every number quoted here to `output/results.txt` (`analysis.py`) and draws the figures (`figures.py`). The measure is in `screen_space/measures.py`; `animate_pick.py` draws any pick from the tracking data.

**References:** Cleaning the Glass, "Ball Screens"; McQueen, Wiens & Guttag, Sloan 2014; Cervone et al., EPV. Thanks to Francesco Vannoni (SkillCorner) for the idea of looking at shot quality after the screen.
