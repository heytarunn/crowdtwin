# Tirumala temple discrete-event simulation

This is your DES (`temple_des.py`), extended rather than replaced. It now runs on a 31-compartment Tirumala layout that `tirumala_layout.py` builds.

## Run it

```bash
pip install -r requirements.txt
python temple_des.py --days 7 --start 2027-06-07 --no-video     # summer-peak week on the 31-compartment layout
```

The script prints a summary and a day-by-day table, and writes `des_results/` containing `summary.json`, `daily.csv`, `stations.csv`, `rooms.csv`, `timeseries.csv`, `pilgrims.csv`, `flow.png` and `station_wait.png`. If you leave out `--no-video`, it also writes `temple_des.mp4`, which needs ffmpeg.

Other runs:

```bash
python temple_des.py --original                                   # your v1 settings (5 rooms, timed release, 50,000 pilgrims)
python temple_des.py --scenario Temple_Pilgrim_Flow_Sequential_Rooms_500_v2.scenario --days 3   # your 5-room layout, full scale
python temple_des.py --days 7 --start 2026-07-06 --replay ttd_daily_2026-03_to_08.csv  # replay TTD's real daily counts
python temple_des.py --days 7 --set darshan_rate=4200             # what-if: change any CONFIG value
python temple_des.py --days 7 --set 'release_policy="timed"'      # what-if: your original room release rule
python tirumala_layout.py                                         # rebuild the layout .scenario and layout.png
python calibrate_des.py                                           # refit darshan rate and latent demand (about 10 minutes)
```

A 7-day run takes about 2 minutes, plus 3 warm-up days that are simulated first and left out of the results.

## Moving pedestrians (one day)

```bash
python pedestrians.py                          # 7 Jun 2027 (summer peak), after 3 warm-up days -> pedestrians.mp4 (~2.5 min video, ~15 min to make)
python pedestrians.py --date 2026-12-14 --sample 1    # December day, every pilgrim drawn
python pedestrians.py --step 120               # faster video: 20 simulated minutes per second (default is 10)
python pedestrians.py --no-warmup              # start the day with the temple empty
```

It also writes `pedestrians_hourly.csv`: arrivals, pilgrims turned away, darshans, outside line, compartment occupancy and the median wait, hour by hour.

How it works:
- **Walled channels.** `tirumala_layout.py` defines every walkway as a channel (`CHANNELS`: centre line and width) and puts walls along both edges, open only at compartment doors, VQC-I halls, station buildings and arrival points. Roads are 10 m, the outside-line road 25 m, the corridors and temple lanes 4 m.
- **Routing inside the channels.** Walkers follow the shortest path on the footway network (`NETWORK`), never a straight line across the map. The run prints a wall check: the share of drawn positions that fall outside the channels, compartments and buildings. It is 0 for the default day.
- **One proper DES day.** The DES decides when each pilgrim arrives, queues, is served, waits in a compartment and has darshan. Walking is part of the DES: each walk takes path length / the pilgrim's own speed (0.8 to 1.4 m/s), and a pilgrim joining a line walks to where its tail is at that moment, so walks get longer as lines grow.
- **Where people stand.** Station queues run along the road from the counter. The outside line stands 8 abreast along the north road, head at the compartments. Each pilgrim has a seat in a compartment. The free and pre-registered darshan lines stand 3 abreast in their own lanes back from the sanctum. Inside the temple the pre-registered, free and exit lanes run side by side through Mahadwaram, Vendi Vakili and Bangaru Vakili.

The video shows the whole site, plus close-ups of the temple and of the 31 compartments. Without ffmpeg it writes a GIF.

This is a DES-driven animation, not a force-based crowd model, so dots inside a channel do not avoid each other. For real collision avoidance, the same `.scenario` file can be loaded into Vadere.

## Multi-day digital twin (1–15 December 2026)

```bash
python twin_build.py                      # ~25 min: data, one continuous DES run, forecasts -> twin/data/
python -m http.server -d twin 8000        # then open http://localhost:8000 and pick a day
```

- **Data.** TTD daily darshan counts are downloaded from the TTDHistoricData project on GitHub (parsed from news.tirumala.org) into `data/ttd_darshan_daily.csv`. That dataset currently ends on 16 Aug 2026, so each December day without a count gets a forecast: the same weekday one and two years earlier, scaled by the year-on-year growth (1.064). Put real counts (`kind=daily`) and live-status bulletins (`kind=bulletin`) in `observations_dec2026.csv` and rebuild: counted days are replayed, and bulletins are drawn on the timeline and used to re-start the forecast.
- **Backlog.** The whole period (28 Nov warm-up to 15 Dec) is ONE simulation, so pilgrims still in the outside line, the compartments or the darshan lines at midnight are carried into the next day. Each day shows what it carried in and out.
- **Next 30 minutes.** Every 5 minutes the twin runs 300 Monte Carlo copies of a reduced queue model from its current state (arrival rate from the last hour adjusted by the hour-of-day profile, darshan rate, room admission and release rules). It shows the median and the 80% range for the outside line, compartments, both darshan lines, darshans and arrivals, raises simple alerts, and is scored against what the full simulation then did and against a no-change baseline.
- **Player.** `twin/index.html` reads `twin/data/`. Pick a day, press play (1 minute to 1 hour of simulated time per second), drag the slider, zoom and pan the map. Each dot is 10 pilgrims; walks follow the walled channels.
- **December calibration.** A first run with the July settings (3,900 darshans/h, arrivals = TTD count x 1.16) had 19,600 people in the outside line at 13:30 on 11 Dec, where the live-status bulletin reported about 900 (two compartments) and 12,010 inside. A grid of 12 runs picked 3,650 darshans/h and arrivals = TTD count x 1.02 (`--darshan-rate`, `--latent`): 13,400 inside and no outside line at that time, a 7.6 h median free wait that day (bulletin: 6-18 h), 8-14 h over the fortnight (TTD December 2023-25: mostly 8-15 h), and 75,100 darshans a day against 75,400 forecast. One bulletin is a thin basis: archive more and refit.
- `python twin_build.py --reuse` re-does the forecasts and export from the saved run (`data/twin_run.pkl`) without re-simulating.

## Emergency gates and evacuation

**The route being evacuated** runs from the Narayanagiri sheds entry gate to the exit. It covers:
- the sheds (the outside line from its entry gate to its head at the compartments);
- the 31 compartments and their corridor;
- the free-darshan corridor and bridge, and the VQC-I / token corridor;
- the temple lanes, the exit lane and the laddu counters.

Two ways out are always open: the normal exit (Akhilandam) and the sheds entry gate. When the alarm sounds, entry is closed. The outside line on the North road has an open footway beside it, and VQC-I is its own building, so neither is counted as inside the route.

**Emergency gates.** Two sets of gates are in `tirumala_layout.py`:
- **E1–E5, placed by hand** (`EMERGENCY_EXITS`):

  | Gate | Where | Door | Why there |
  |---|---|---|---|
  | E1 | Compartment corridor, west end | 6 m | the densest place (up to 13,950 people) |
  | E2 | Compartment corridor, east end | 6 m | the other end, by the sheds |
  | E3 | Free-darshan corridor, half-way | 4 m | 365 m with no other way out |
  | E4 | Bridge landing by Mahadwaram | 4 m | lets the temple lanes out without sharing the exit lane |
  | E5 | South Mada street corner | 4 m | the furthest the pre-registered line reaches |

- **A1–A3 and B1–B2, from the gate optimiser** (`optimised_gates.json`, written by `optimise_gates.py --save`). A1–A3 are in the sheds, between the entry gate and the compartments: 4 m doors 220, 180 and 150 m from the entry gate. B1 and B2 are 2 m passages out between two compartments (B1 on the north side at x = 1049, B2 on the south side at x = 1019).

**The model** (`evacuation.py`) is a cell-transmission model for pedestrians:
- The route is cut into cells of 5 m or less.
- **Every open gate is used, as marshals would direct people.** At the alarm, the people in each cell share themselves over the open gates. Each person's cost of a gate is the walk to it plus the longer of two waits: the queue at that gate (people heading there ÷ door flow) and the worst bottleneck on the way (people passing a cell ÷ its flow). The shares are found by averaging over 30 rounds (`EVAC['choice_rounds']`; `0` gives the nearest-gate rule). So if gate 2 lies beyond a busy gate 1, part of the crowd walks on to gate 2, and in the sheds A1, A2 and A3 all take people.
- **People keep the gate they chose.** The model tracks where each person is heading, so crowds bound for different gates can share a corridor. Where two streams walk in opposite directions between the same two cells, the part that passes each other needs no free space ahead. Without this, the junction between two gates locks up.
- Flow through any cell is limited by its width × 1.3 persons per metre per second, and by the free space ahead (jam at 5.4 persons/m²).
- Free walking speed is 1.2 m/s.
- Compartments empty through 3 m doors.

These figures are assumptions from pedestrian-engineering practice. The starting state is the twin at the chosen moment, with the outside line packed from its head. `--full` is the design case: the sheds and all compartments full. The player runs the same model in JavaScript and gives the same numbers to the person per gate.

Against the nearest-gate rule, sharing the gates this way gives a shorter average time out in every case tested, and a much shorter one when narrow gates would otherwise draw whole corridors (all A/B gates at 01:26: average 7.5 min instead of 25.4). The choice is made at the alarm and kept. If a gate is opened or closed during an evacuation, everyone chooses again. A closed gate takes no one.

```bash
python evacuation.py                          # 11 Dec 2026 at its busiest minute, all 32 combinations of E1-E5
python evacuation.py --plus A1 A2 A3 B1 B2    # with the optimised gates open in every plan
python evacuation.py --full --exits E1 E2     # design case, one plan
python evacuation.py --groups                 # the groups-and-ages twin
python evacuation.py --patch-twin             # put the gates into twin/data*/index.json without re-simulating
```

Example (`results/evacuation_2026-12-11/`): at 01:23 on 11 Dec, 21,687 people are inside the route: 3,712 in the sheds, 13,950 in compartments and 4,025 elsewhere.

| Gates open | Everyone out after | Average time out |
|---|---|---|
| Normal ways out only | 31.3 min | 14.8 min |
| E1 + E2 | 21.3 min | 7.4 min |
| E1–E5 | 17.1 min | 6.3 min |
| A1–A3 + B1–B2 (no E gates) | 26.9 min | 8.5 min |
| E1–E5 + A1–A3 + B1–B2 | 13.9 min | 4.5 min |

With only A1–A3 open, A1 (nearest the compartments) takes about 8,000 people, A2 4,500 and A3 1,400.

## Gate optimiser: gates before the compartments, then after them

`optimise_gates.py` evacuates every candidate gate position from the same starting state:
- **Stage A:** every 10 m along the sheds.
- **Stage B:** the 2 m gaps between compartments, the two corridor ends, and every 10 m of the free-darshan corridor and bridge.

It adds the gate that helps most, one at a time, and stops early if another gate no longer helps or no candidate is left at the minimum spacing. It then moves each gate to its best position with the others fixed, until nothing improves. Stage B then adds its gates on top of A.
- **How many:** any number. The default is 3 before the compartments and 2 after (`--a-max`, `--b`).
- **Score:** the average time a pilgrim needs to get out (`--objective p95` or `all` for the other measures).
- **Spacing:** gates stay at least 30 m from any other open gate (`--min-spacing`).
- **Base:** E1–E5 stay open (`--base none` designs from scratch).
- **Starting state:** the design case at the busiest minute (`--state twin` uses the twin as it is).

```bash
python optimise_gates.py                    # -> gate_results/: results.csv scans.csv gates.csv gate_map.png gate_scans.png gate_gain.png gate_curves.png
python optimise_gates.py --save             # also writes optimised_gates.json, rebuilds the layout and updates the twin
python optimise_gates.py --base none        # from scratch
```

The saved result is in `results/gate_optimisation_2026-12-11/`. It took 317 evacuations and 106 s.
- **Stage A, on top of E1–E5:** A1–A3 cut the average time out from 6.3 to 5.8 min. Each takes 800–900 people. Everyone is out in 16.8 min instead of 17.1.
- **Stage B:** B1 and B2, two 2 m passages between compartments, give the biggest gain. With them, everyone is out in 13.9 min and the average is 4.5 min.
- **Diminishing returns:** A2 and A3 add little once E1–E5 are open. `gate_scans.png` shows the score of every position for each gate.

From scratch (`results/gate_optimisation_2026-12-11_from_scratch/`):
- **Sheds gates shorten the average** from 14.8 to 11.2 min, but not the time until everyone is out: the compartments still empty through the normal ways out.
- **The best gate after the compartments** is the west end of the compartment corridor, the place chosen by hand for E1. With a 2 m passage between compartments as well, the average is 6.4 min and everyone is out in 18.0 min.

## The player: tabs, gates and density fog

Serve the folder as before and open `twin/`.
- **Twin tab.** The **Emergency gates** and **Groups and ages** cards are folded to their headings; click a heading to open one. The gates card lists E1–E5 and A1–B2 with tick boxes: tick the gates that work, at any time, including during an evacuation. A gate that is not ticked is not drawn on the map: its door is shown closed and nobody uses it.
  - **⚠ Start evacuation** evacuates from the moment on screen. The map shows the crowd moving to the gates, with counts per gate.
  - An **Evacuation** card appears with the time to get half, 90 %, 95 % and everyone out.
  - The **Next 30 minutes** card explains its 80% range.
  - **Evacuation colours.** People evacuating are cyan; people who are out are grey, walking from their gate onto the open ground behind it. Each group stands in a half circle starting 8 m from the door, so the doorway stays clear. People who do not move (outside line, road queues) are faded. In groups mode, people evacuating keep their group-pace colours.
  - **Evacuation playback speed.** The playback starts at 1 min/s, i.e. 60 times real time; the clock shows real minutes after the alarm. The times themselves come from the model: about 1.3 people per metre of door per second, so a 4 m gate lets out about 310 people a minute and queues build up behind busy gates.
  - **Incident area** (folded card). Click **Mark incident on the map**, then click the route, and choose how much is closed around it (10–100 m). **⚠ Evacuate incident area** then:
    - closes the incident area, so nobody walks through it;
    - sends people on each side to the nearest open gate on their side, measured along the route, so two gates are used, one at each end;
    - clears only the queue between the incident and those two gates;
    - leaves the compartments, the laddu hall and the queue beyond those gates where they are (shown faded).

    If you close one of the two gates during the evacuation, that side switches to its next open gate. A side with no open gate waits. Incident mode is in the player only; `evacuation.py` has no incident option.
  - **🔓 Lock map** stops the mouse wheel and dragging from zooming or moving the map. The page then scrolls normally, and the view buttons still work. The setting is remembered in the browser.
  - **3D view** shows the same moment in 3D:
    - walls 2.5 m high, buildings as blocks, the sanctum with a gold vimana;
    - the same people as the map, and the open gates and incident;
    - drag to turn, right-drag to move, scroll to zoom.

    It plays and evacuates like the map. To mark an incident or place gates, switch back to the map; the density fog is not shown in 3D. The 3D view loads the three.js library (0.160) from cdn.jsdelivr.net the first time it is opened, so it needs internet; everything else works offline.
  - **Dots stay between the walls.** Before, the outside line was drawn up to 12 m either side of its path, and walkers could overlap a wall when zoomed out. Now every drawn dot keeps its whole radius inside the walls. Only the drawing changed; the simulation and its counts did not.
- **Gate optimiser tab.** Runs the same search as `optimise_gates.py` in the browser in about 5 s. You can choose:
  - the starting state (design case, or the moment on screen);
  - how many gates before and after the compartments (any number);
  - the score and the minimum spacing.

  The gates found appear on the map. **Evacuate with these gates** runs the evacuation with them.
- **Place gates tab (in progress).** Click on the sheds, a corridor or the temple lanes to add a gate of the chosen width; it snaps to the nearest cell boundary. **Compare** shows the times with and without your gates; **Evacuate with my gates** runs it on the map. Not done yet:
  - no check that there is open ground behind a gate;
  - gates cannot be dragged;
  - gates are lost on reload.
- **Groups & ages + density fog.** In groups mode a fog over the walkable floor shows crowd density in persons/m², coloured by Fruin's level of service for standing crowds:

  | Level | Persons/m² |
  |---|---|
  | A | below 0.83 |
  | B | 0.83–1.11 |
  | C | 1.11–1.54 |
  | D | 1.54–3.57 |
  | E | 3.57–5.26 |
  | F | above 5.26 |

  These are the same thresholds and colours as `hotspots.py`. People are spread over the floor of their line or room and smoothed over a few metres, so the fog is an average: a crush at a door would be higher. The fog also works during an evacuation, and it can be turned off from the key.

**Drawing the outside line.** The player now draws the outside line packed from its head (8 abreast, a row every 0.6 m, as described above). Before, it was spread over the whole 2 km road. See the note on `out_spacing` below.

## Group dynamics and age groups (a switch, off by default)

The switch is `CONFIG['groups']` in `temple_des.py`, or `--groups` on the command line. With it on:
- **Groups.** Pilgrims arrive in groups of 2–12 that share an entry point, a route and, if pre-registered, one VQC-I slot. P(size) ∝ exp(−(size−2)/3), so the mean is about 4.2–4.4.
- **Ages.** Each member is a child (15 %), an adult (70 %) or elderly (15 %). Every group has at least one non-child.
- **Pace.** A group walks at its slowest member's pace: children at 0.8× and elderly people at 0.7× an adult's speed.
- **Regrouping.** After each counter and after darshan, a group waits until all its members are through.

All of these are assumptions, set in `CONFIG`. With the switch off, the groups code does nothing; I checked one day against the code without it (summary, daily, timeseries, pilgrims, stations and rooms were byte-identical). The VQC-I walk (item 10 under "What changed in your code") applies in both modes.

- **Player:** the **Groups & ages** button plays `twin/data_groups/`. To rebuild it, run `python twin_build.py --groups` (about 30 min), then `python evacuation.py --patch-twin`. Dots are coloured by age, and moving groups walk as clusters. A card shows group sizes and the age mix, with walking speed and free-darshan wait by age. Evacuations move each group at its slowest member's pace.
- **`group_dynamics.py`:** runs the simulation twice with the same seed, without and with groups. It uses the walking distances of the layout and the twin's demand and calibration from 28 Nov, and writes the normal plots (`normal.png`) and the emergency plots (`emergency.png`: all 32 E-plans plus the plan with all ten gates).

```bash
python group_dynamics.py                  # 11 Dec 2026, simulated from 28 Nov like the twin (about 30 minutes) -> group_results/
python group_dynamics.py --warmup 3       # quicker; less backlog builds up
python temple_des.py --days 7 --groups    # the usual DES outputs, with groups
```

Example (`results/group_dynamics_2026-12-11/`, 11 Dec, simulated from 28 Nov, same seed):

| | Without groups | With groups and ages |
|---|---|---|
| Median walking time per pilgrim | 65 min | 80 min (elderly 91 min, children 85 min) |
| Median free-darshan wait | 9.4 h | 9.5 h |
| Everyone out, E1–E5 open (alarm at 01:30) | 16.7 min | 19.9 min |
| Everyone out, all ten gates open | 13.6 min | 15.5 min |
| Everyone out, normal ways out only | 31.0 min | 37.5 min |

- **Walking:** slower, because groups move at their slowest member's pace.
- **Waiting:** about the same, because the darshan counters set the pace, not walking.
- **Who it falls on:** 55 % of pilgrims walk at an elderly member's pace, and groups with an elderly member are the last out.


## A note on `out_spacing` (not changed)

`pedestrians.Geometry.out_spacing` returns `max(OUT_ROW / OUT_ABREAST, Q.len / n)`. Its comment says it "squeezes if the line is longer than the road", which needs `min`. With `max`, the spacing is always at least the road length divided by the line length, so every walk-in pilgrim walks to the far end of the North road (about 2 km) to join the line, whatever its length. I left the simulation as it is, because changing it changes the walking times and the calibrated results. Only the player and the evacuation place the line packed from its head. To fix it, change `max` to `min` and rebuild the twin.

## What is still missing against the Stage 2 application

1. **Live data.** The twin replays forecast demand. It needs a small collector that archives every tirumalainfo.com bulletin and each TTD daily count (with time stamps, into SQLite as the application says) and a freshness indicator. These hosts are blocked from the cloud environment used to build this, so the collector should run on your machine.
2. **State reconciliation inside the DES.** Bulletins currently restart only the 30-minute forecast. The simulation itself should be nudged to the observed compartment and outside-line counts (add or remove waiting pilgrims) so the twin stays synced.
3. **A learned forecast.** The application names scikit-learn (gradient boosting on lagged counts and calendar features) scored against persistence on held-out periods. That needs the archived bulletins from item 1.
4. **What-if and ranked recommendations.** Run baseline and alternatives (release buffer, darshan rate, holding entry at the sheds, extra counters) with common random numbers and rank them on wait, throughput and peak outside line, within the 120 s target.
5. **Decision log and feedback.** An operator acknowledges an alert, records the action, and the next observation is compared with what the twin predicted.
6. **The other streams.** Rs 300 special-entry and SSD tokens have time slots, VIP break darshan pauses the free line, and VQC-I is not a queue yet (pre-registered waits here are about 1 h against the 3-7 h reported).
7. **Geometry and density.** Verified compartment and corridor plans, then Vadere runs on the busiest spots for density (people per m²), which the application promises only where geometry is verified.
8. **Uncertainty across runs.** Daily figures come from one simulation; several seeds give ranges.
9. **Numbers to update in the application.** Its benefit baselines (184.4 s mean wait and 417 peak queue at station 1200) come from the old 50,000-pilgrim experiment, not this calibrated model. The concept note says CrowdTwin was trained on 2025 Maha Kumbh Mela data; nothing in this code uses that data.

## Files
- `temple_des.py` is the simulation: your code, with the changes listed below.
- `tirumala_layout.py` writes `Tirumala_Layout_31_Compartments.scenario` (same Vadere format as yours) and `layout.png`.
- `Temple_Pilgrim_Flow_Sequential_Rooms_500_v2.scenario` is your original layout. It still works, and the new layout reuses its model settings.
- `ttd_calibration_2023_2026.json` holds weekday, month, tonsure and wait statistics from 1,310 TTD bulletins.
- `ttd_daily_2026-03_to_08.csv` holds day-by-day TTD figures (pilgrims, tonsures, sarva hours, compartments).
- `pedestrians.py` animates one day with moving pedestrians.
- `twin_build.py` builds the multi-day twin; `twin/index.html` plays it; `observations_dec2026.csv` holds your own observations.
- `calibrate_des.py` replays TTD days and fits the darshan rate and latent demand.
- `evacuation.py` is the evacuation model and the study of exit plans. `optimise_gates.py` is the gate optimiser; its result is in `optimised_gates.json`. The gates and candidate positions are in `tirumala_layout.py`.
- `group_dynamics.py` runs the groups-and-ages variant against the normal model. `twin/data_groups/` holds the groups twin.
- `hotspots.py` and `measures.py` are yours, unchanged.
- `results/` holds a December week, a summer-peak week, the calibration grid, an evacuation study, two gate optimisations and a group-dynamics run.

## What changed in your code
1. The command line now works. In v1, `parse_args([])` ignored every argument.
2. Arrivals come from TTD data: weekday × month averages, or a day-by-day replay. They are spread over the day by an hour-of-day profile instead of uniformly. Runs can cover any number of days, with a warm-up.
3. Rooms are read from the scenario (ids 1100 to 1199): 5 rooms in your layout, 31 compartments in the Tirumala one. Together they hold 13,950 people.
4. Rooms fill in sequence. The room that filled first is released whole when the darshan line runs short. Your timed release (40 people every 120 s) is still available. `holding` is now the outside line on the road.
5. Source weights are rebalanced so that 62% of pilgrims are walk-ins (sources with 1000) and 38% get tonsure (1002), which matches TTD data.
6. Pre-registered pilgrims (sources without 1000) skip the rooms and share darshan slots 50/50 with the free line.
7. Station sizes are scaled to full volume. Darshan is closed 00:00 to 03:00 and calibrated to 3,900 darshans an hour, or 3,600 in December.
8. Balking is optional: some pilgrims postpone their visit when the posted wait passes 18 hours.
9. A `daily.csv` uses TTD's bulletin terms: darshans, tonsures, morning wait, and compartments and outside line at 06:00.
10. **Pre-registered pilgrims walk from the VQC-I halls to the temple.** Before, they were put straight on the pre-registered line at the temple. Now each walks the route from the halls (560, 200) along the South road, up the token corridor and across the south Mada street (`vwalk` and the `vreach` event in `temple_des.py`). With the layout the walk time comes from the route; without it, `vqc1_walk_min` (8 min) is used. The halls count people still walking against `vqc1_release_buffer`, so no more are released than before. In the twin and in `pedestrians.py`, these walks are now drawn. This changes the numbers slightly: on a test day there were 76,083 → 75,946 darshans, and the pre-registered median wait went from 1.64 to 1.70 h.

## Results (31-compartment layout, 7 reported days)

*These week runs (`results/december_week`, `results/pedestrians` and the others not named above) were made before the VQC-I walk was added, so they differ slightly from a new run: on a test day, about 0.2 % fewer darshans and a pre-registered wait about 4 minutes longer. The twin, the evacuation, the gate optimisation and the group-dynamics results were run again with it.*
| | December week | Summer-peak week | TTD median, same month |
|---|---|---|---|
| Darshans per day | 75,589 | 81,896 | 66,621 Dec, 78,752 Jun (averages) |
| Free-line wait to darshan, median | 11.7 h | 21.5 h | 12 h Dec, 18 h Jun |
| Free-line wait to darshan, 90th percentile | 15.2 h | 24.0 h | |
| Pre-registered wait, median | 0.1 h | 0.3 h | 3–7 h (₹300, live status) |
| Compartments full at 06:00 | 31/31 on 5 of 7 days | 31/31 every day | 31 or outside line on 34% of days |
| Outside line at 06:00 | 0–3,960 | 15,800–25,300 | |
| Postponed per day | 642 | 8,774 | not published |

Calibration (replay of 6 to 26 July 2026): median morning wait 21.6 h against TTD's 24 h, total darshans within 2%, daily error about ±4.9 h.

Known gaps:
- The model serves 13% more darshans than TTD's December average.
- Pre-registered pilgrims wait far less than the 3–7 h that is reported, because their VQC-I halls are not modelled as a queue yet.

## Layout: what is real and what is approximate
- **From sources:** the route order and elements. The temple faces east (Mahadwaram). Pilgrims pass the Sampangi pradakshinam, Vendi Vakili, the Vimana pradakshinam and Bangaru Vakili to reach the garbhagriha. VQC-I is a semicircular building with 19 halls per level on 3 levels, across South Mada Street to the south-west. VQC-II is "down the road", and its corridors reach the temple's south-east over an overhead bridge, then turn to the main gopuram. There are 31 compartments (TTD live status). The Swami Pushkarini (about 1.5 acres) lies north of the temple, and the outside line is reported "up to Silathoranam / Octopus circle / ATC".
- **Approximate (guesses):** all positions and sizes, the arrival points and their shares, the exit location, and the station capacities. Every number is in `LAYOUT`, `CHANNELS`, `NETWORK` and `SOURCES` at the top of `tirumala_layout.py`, so you can replace them with a survey, CAD or satellite trace without touching the code. `temple_des.py` on its own uses only the route order and the 31 compartments; `pedestrians.py` also takes walking times from the channel lengths.

Sources: [Vaikuntam Queue Complex](https://en.wikipedia.org/wiki/Vaikuntam_Queue_Complex), [Architecture of Tirumala Venkateswara Temple](https://en.wikipedia.org/wiki/Architecture_of_Tirumala_Venkateswara_Temple), [TTD historic darshan data](https://shravancreddy.github.io/TTDHistoricData/darshan_report.html), [Tirumala live status](https://tirumalainfo.com/tirumala-live-status.php).
