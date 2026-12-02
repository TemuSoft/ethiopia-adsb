# ATC Replay Scope

Open flights .parquet Map outline (GeoJSON) Open a flights file written by prepare_training_data.py, or try the demo. --- UTC

## No traffic loaded

Choose a **flights .parquet** file made with `prepare_training_data.py clean`. The file is read in your browser and never uploaded. Or press **Demo traffic** to see the scope with synthetic aircraft.

--:--:-- [ ] Loop

Filters & display

Flight level range

Callsign, type or squawk contains

Labels

Colour by

Trail length

Speed vector

[x] History trails [x] Range rings [x] Dim others when one is selected [ ] Follow selected aircraft

Selected aircraft

Click an aircraft on the scope or in the list.

Callsign

Squawk

Altitude

Vertical

Ground speed

Track

Phase

Type

Category

ICAO24

Registration

Position

From centre

On track

Data quality

flownstill to fly

Flown path is cyan, the recorded path still to come is amber. Ticks mark each minute.

Conflict alert (STCA) off

[x] Predict conflicts (straight-line)

Look-ahead (s)

Horizontal (NM)

Vertical (ft)

Uses each aircraft’s current speed, track and vertical rate. Red = under 30 s, amber = later. This is a simple demonstration, not a certified tool.

Aircraft shown 0

Help

Drag to pan, wheel or pinch to zoom, double-click to zoom in. Space plays or pauses, arrow keys move 10 s (Shift 60 s), Esc deselects.\
The centre of the display and the range rings sit at the middle of your data. To draw coastlines, open a GeoJSON file with **Map outline** after loading traffic.\
Flight levels use barometric altitude.