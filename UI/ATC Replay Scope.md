# ATC Replay Scope

Open flights .parquet Extra outline (GeoJSON) Open a flights file written by prepare_training_data.py, or try the demo. --- UTC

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

Map

[x] Country names [x] Airports (ICAO) [x] Latitude / longitude grid [x] History trails [x] Range rings [x] Dim others when one is selected [ ] Follow selected aircraft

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

Drag to pan, wheel or pinch to zoom, double-click to zoom in.\
**Rotate:** the ↺ and ↻ buttons turn the map 15° anticlockwise or clockwise, Q and E do the same from the keyboard (with Shift, 90°), Shift-drag or right-drag turns it freely, Alt + wheel turns it in steps, and a two-finger twist works on touch screens. The compass (top right), the N button or the N key return to north up. “UP 270°” beside the compass means west is at the top of the screen.\
Space plays or pauses, arrow keys move 10 s (Shift 60 s), Esc deselects.\
The map (countries, borders, names, airports) is built into the page and works offline. The centre of the display and the range rings sit at the middle of your data. For finer coastlines, open a GeoJSON file with **Extra outline** after loading traffic.\
Map data: Natural Earth (public domain). Airports: OurAirports (public domain). Only large airports and medium airports with scheduled service are included.\
Flight levels use barometric altitude.