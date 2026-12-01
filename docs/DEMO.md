# Running the live demo

Everything runs offline on one laptop: map, fonts and models are local, and the
weather lookup falls back to typical values when there is no network.

## Start

```powershell
.venv\Scripts\uvicorn mdi.api:app --port 8000
```

Open http://localhost:8000 and sign in with a demo account from `data/seed_users.json`
(`op.mumbai` is a watch officer; `admin.hq` sees every region).

For a fully offline run (skips the weather lookup entirely):

```powershell
$env:MDI_OFFLINE = "1"; .venv\Scripts\uvicorn mdi.api:app --port 8000
```

The six demo calls live in `data/audio_demo/`. To rebuild them (Windows offline voices
through the VHF channel simulator):

```powershell
.venv\Scripts\python scripts\make_demo_calls.py
```

### Using real voices

There is no public, licensed collection of real Indian Coast Guard distress calls, so the
demo calls are scripted. To replace the synthetic voices with real people:

```powershell
.venv\Scripts\python scripts\import_recorded_calls.py --sheet
```

That writes `docs/RECORDING_SCRIPT.md`: every line with the file name to save it under.
Record each line on a phone, copy the files into `data\recordings\` (for example
`demo-01_t00.m4a`), then:

```powershell
.venv\Scripts\python scripts\import_recorded_calls.py
```

Caller turns get engine, wind and sea noise; every turn goes through the VHF channel
simulator. Lines you have not recorded keep the synthetic voice. Restart the server
afterwards so it picks up the new audio.

## The Watch screen

One screen: the chart in the middle (calls, ships, our units, search area; toggle each with the
chips top left), the case board on the right (**Incoming**, **Needs your decision**, **Help on the
way**, **On scene**, plus **Handovers for you**), a focus card over the chart for the selected call
or ship, and a timeline along the bottom. Status counts sit in the top bar. Click a ship on the
chart for a plain-language ship card.

1. Press **reset** (top right of the board) for a clean board.
2. Press **Start live watch**. Calls arrive on their own, one after another, and you hear each one.
   The focus card follows the live call; press **End call** to cut a call short.
3. For each call the focus card fills in by itself:
   - what the caller says (live speech recognition),
   - what happened: vessel, emergency, people on board, position and zone,
   - severity (red critical, orange high, blue moderate, cyan low),
   - the plan: which units to send and how soon they arrive, nearby ships to alert,
     the search area, and what to tell the caller.
   - **Full SAR plan** (expand it): emergency phase, SAR mission coordinator, on-scene
     coordinator, datum and search radius, each unit's task with search pattern and track
     spacing, radio channels, who to notify, medical and landing arrangements, SITREP
     schedule and when the operation ends.
4. You decide: **Send help** (units move on the map until they are on scene), **Hold**, or **Resolved**.
   Sending also acknowledges the incident's alarm.

Unit travel is sped up 60× so a 30-minute transit takes 30 seconds.

## The seven calls

| Call | What happens | Plan you should see |
|---|---|---|
| Sagar Rani (Tamil) | Fishing boat capsizing, 12 people, off Chennai | Rescue boat, helicopter, patrol ship; alert nearby ships |
| Ocean Pearl | Engine-room fire, 22 people, two with burns, off Mumbai | Fire-fighting ship and rescue boat; CRITICAL (fire with injuries) |
| Matsya Devi (Malayalam) | Engine failure, drifting, 6 people, off Kochi | One tow boat; LOW |
| Blue Heron | Man overboard from a yacht, off Goa | Helicopter and rescue boat |
| Jal Lakshmi (Hindi) | Medical emergency, chest pain, off Visakhapatnam | Medical evacuation |
| Coral Star | Collision, the fishing boat sinking, 7 crew in the water | Patrol ship, rescue boats, helicopter; CRITICAL |
| Kanni Amman | Engine failure off Kanyakumari, in Kochi's area, drifting east | One tow boat; LOW; **region handover to MRCC Chennai proposed** |

Indian-language calls are code-mixed, as real fishermen speak: native language with English
radio words and numbers. Each caller turn is recognised twice: in the caller's language (shown on
the card and kept with the incident) and in English (used for extraction). The MRCC read-back of
position, persons on board and nature of distress is accepted unless the caller objects, which
corrects what the radio audio garbled. Indian-language turns take about 1.5-3x their length to
transcribe on a CPU, so their cards fill in a little after the caller stops.

Things to point out:
- Severity never drops below what the distress words demand (the safety layer).
- Every number on the card is quoted from the call; open **details** to see the evidence.
- A call located in another MRCC's region raises a handover alert to that MRCC.
- **Region handover.** After each plan the system forecasts the casualty's drift 6 hours ahead.
  If at least half of it lies in another MRCC's region, it proposes handing the case over: both
  centres are alerted, the receiving centre can open the case and presses **Take over the case**
  (or **Decline**). The case then belongs to the new MRCC; the old one keeps seeing it. Show it by
  signing in as `op.chennai` in a second browser after the Kanni Amman call. An owner can also
  propose a handover by hand ("Hand this case to another MRCC…"). With live weather the forecast
  uses the real current, so whether Kanni Amman crosses depends on the day; offline mode
  (`MDI_OFFLINE=1`) uses the fixed fallback current and always shows the handover.
- Everything you click is in the audit log.

## Search, monitoring and learning

- After **Send**, units at a rescue reach the scene and start searching: the Watch map shows the
  probability heatmap, the searched boxes (cyan) and the next box (red dashes). The card shows the
  number of search legs and the probability of success. If a leg covers the casualty's true position,
  the unit may find it (with probability POD) and an alert says so.
- On an incident page, **Search next box** logs an unsuccessful search by the chosen unit type and
  updates the map.
- The **Models** page ends with the active-learning curves and the drift-detection charts.

## If something goes wrong

- **No sound:** click anywhere on the page once (browsers block audio until you interact), or check the speaker icon in the top bar.
- **Alarm chime keeps playing:** acknowledge the red banner, or mute with the speaker icon.
- **Slow transcription:** close other heavy programs; speech recognition runs on the CPU.
