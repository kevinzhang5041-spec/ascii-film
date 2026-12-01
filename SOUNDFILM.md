# soundfilm: sound makes image

The soundtrack drives both the editing and the ASCII rendering of the film, frame-accurately at 24 fps.
Every onset in the track becomes a hard cut on exactly that frame. Loudness, spectral centroid and flatness then pick
the image pool, the grid resolution, the glyphs and the colour. The ASCII drawing is `ascii_film.py`'s renderer.

## Setup (once)

```bash
cd ~/ascii-film
./film setup
```

This creates `.venv/` here if needed and adds librosa, PyYAML and matplotlib to it. Nothing outside this folder changes.

## Your film

Put your files here:

| path | what |
|---|---|
| `audio/track.wav` | the soundtrack (`.mp3` / `.m4a` / `.aif` / `.flac` work too) |
| `images/bright/` | scans for high, glassy sounds (jpg / png / heic, and video clips: mov / mp4 / m4v) |
| `images/texture/` | scans for the middle of the spectrum |
| `images/dark/` | scans for low, heavy sounds |
| `background/video.mov` | optional: a clip that plays instead of black (`.mp4` / `.m4v` work too) |
| `title:` in `config.yaml` | optional: a title card before the film (Tune → Title card) |

Then:

```bash
./film analyze                  # analysis.json + analysis.png (look at this first)
./film --preview 30 45          # 0:30-0:45, 640x360, fast
./film --preview 30 45 --debug  # same, with the why-overlay
./film                          # the full film, 1920x1080 -> renders/film_seed1.mp4
./film --debug                  # the full film with the overlay
./film --seed 7                 # a different edit from the same rules
./film verify                   # sync checks on the newest render
./film stills                   # a contact sheet of telling frames from the newest render
./film plot 30 45               # analysis plot zoomed to 0:30-0:45
```

A preview shows exactly the frames the full render will have there, only smaller. The edit is computed for the whole track first.

### Choosing photos by hand: the sorter

In the dashboard, click **Sort photos…** (or go to http://127.0.0.1:8778/sort).

- **Bringing photos in:** they land in `images/inbox/`, which the film doesn't use. You can bring them in four ways:
  - **Drag from Finder:** drag photos or whole folders onto the page. While you drag, a row of pools appears at the bottom. Drop on one to add the photos straight to that pool, or drop on the grid to add them to the tab you're on (the inbox, unless you're looking at a pool). Files that aren't photos are skipped. So is a photo the sorter already has (same name and size). A different photo with a name that's already taken in that pool is skipped too: rename it and drop it again.
  - **Import Photos selection:** select photos in the Photos app first, then click this.
  - **Import album…:** a whole Photos album.
  - **Add files…:** pick files, or copy them into `images/inbox/` in Finder.

  Videos come in too, as clips (see *Video clips among the photos*), and anything you imported before isn't imported again. The first time, macOS may ask whether the dashboard can control Photos; click OK. To drag from the Photos app, drag the photos to the Desktop first, then onto the page (or use *Import Photos selection*). The Claude app's browser pane doesn't take drags from Finder; use Safari or Chrome for that.
- **Sorting:** each photo shows the automatic **suggestion** (→ bright / texture / dark), which you can ignore. The thumbnails show the 16:9 crop the film uses. *whole* shows the full photo.
  - **Drag** a photo onto a pool to move it there: onto the row of pools that appears at the bottom, a tab at the top, or a pool's card in the usage strip. Dragging a selected photo moves everything selected. Esc cancels the drag.
  - Click selects, ⇧-click selects a range, ⌘-click adds to the selection, ⌘A selects all.
  - **1** bright · **2** texture · **3** dark · **S** take the suggestion · **X** reject · **0** back to the inbox.
  - Space (or a double-click) opens one photo large, with what the film crops away dimmed. There, 1/2/3/S/X move it and go on to the next, and ← → step through. That's the quickest way through an inbox.
- **How often photos repeat:** the strip above the grid shows, for each pool:
  - how many photos it has, how many cuts draw from it, and how many times each photo appears on average and at most;
  - unused photos, and the shortest gap before a photo comes back;
  - roughly how many photos it would need for about 5 appearances each.

  Green means few repeats, amber several, red a lot. Every photo in a pool gets a ×N badge showing how many cuts it has in the film. Choose *most used first* to find the worst repeaters, and click a pool's card to open it in that order. The large view also tells you when the photo first appears and how long it's on screen. All of this reflects the next render with your saved settings. Tune's live numbers show the same figures for unsaved changes.
- **Where the files go:** sorting moves the file between `images/inbox`, `bright`, `texture`, `dark` and `rejected`. Nothing is deleted, and a name that's taken gets `-2`.
- **Cropping and rotating by hand:** in the large view press **C** (or *✂ Crop / rotate…*), or press C on a selected thumbnail in the grid. A 16:9 frame appears over the photo.
  - Drag inside it to move it, drag a corner to resize, scroll to zoom. Arrow keys nudge it (⇧ for bigger steps), and + / − change its size.
  - **⟲ / ⟳** (or **[** **]**) turn the photo 90°, which is handy for fitting more of a portrait photo into the frame. The **tilt** slider (or **,** **.**, with ⇧ for 5°) turns it up to ±45°, and the corners that opens up are black (empty space in the film).
  - **Enter** saves, **R** resets (no rotation, centre of the photo), **Esc** cancels.

  The crop is saved in `images/crops.json`, and the photo file itself is never changed. Cropped photos get a ✂ in the grid, their thumbnails show your crop, and the photo panel beside the player outlines it. The film then uses your crop instead of the centre of the photo. Cropped photos skip the random crop/zoom, so they're shown exactly as you framed them; to change that, untick **keep my crops exact** in Tune → Treatments.

### Sections: different photos for different parts of the track

You can split the track into **sections** and give each one its own photos:

1. **Make sets** of photos. A set is a named group, like "faces" or "woods". A photo stays in its pool (bright / texture / dark), can be in several sets, and keeps its sets when you move it.
   - **Make a set:** *+ New set* in the sorter's set row, or the *new set name* field under the Sections panel.
   - **Tag photos:** drag photos onto a set's chip (or onto a set in the row that appears at the bottom while you drag). Or select photos and press **⇧1**…**⇧9** to put them in or out of set 1-9, or use the *＋ set…* / *− set…* menus. In the large view, click a set's chip.
   - **Filter:** click a set's chip to show only its photos. *in no set* shows the rest; *any* shows everything again.
2. **Mark the sections** in the dashboard's **Sections** panel. The timeline shows the whole track: bar height is loudness, colour is the pool the sound asks for there (yellow bright, green texture, blue dark).
   - **Split:** double-click the timeline where a new section should start, or click *Split at playhead* while a render plays.
   - **Move a boundary:** drag it. It snaps to the nearest onset so the section starts on a cut; hold ⌥ while dragging to place it freely.
   - **Suggest sections…** splits the track where its sound changes most (2-10 sections). You can move the boundaries afterwards.
   - *Merge ←* removes a boundary. *One section* goes back to a single section that uses every photo.
3. **Give each section its sets:** tick them on its row. A section with no sets ticked uses every photo.
   - Inside a section the sound still chooses bright / texture / dark from that section's photos. Tick *any pool* to ignore that and use any photo from its sets, whatever the sound.
   - If a section's sets have no photo in the pool the sound asks for, the nearest pool stands in. If they have none in the pools at all, the section uses every photo. Its row says so in amber, and so does the render.

Each row shows the section's cuts, its photos per pool and how often each one comes back (green / amber / red, as in the sorter). *Preview this* sets the preview range to the section. Everything saves straight away, to `images/sets.json`, and the next render follows it. Sections don't change `config.yaml`, so a saved look in `looks/` works with any sections. In a `--debug` render the overlay names the section, and the EDL has a `section` column.

### Video clips among the photos

A pool can hold video clips as well as photos: put `.mov` / `.mp4` / `.m4v` files in `images/bright`, `texture` or `dark` (or bring them into the sorter like photos). The edit treats a clip like any photo. The sound picks the pool, a cut picks the clip, and crop/zoom, colour shift, layering, your hand crop, sets and sections all apply. The difference is that a clip plays while its shot is on screen, through the cut, the hold and the fade, one clip frame per film frame. Its sound is never used.

The options are under `clips:` in `config.yaml`, and in Tune → **Clips**:

- **use clips:** off leaves the clips out, and the film cuts only to photos.
- **timing:** with `shots`, a clip only moves while it's on screen, so each cut to it carries on where the last one stopped and the clip unfolds over the film. With `film`, every clip runs under the whole film and each cut is a window onto it. With `random`, each cut starts somewhere new (the same place every time for the same seed).
- **speed:** 1 is real time, 0.5 half speed, 2 twice as fast. At 0, each cut shows a still from the clip.
- **skip start:** seconds left out at the start of every clip, such as the shake as you press record. A clip loops at its end.

Clips are auto-levelled like the photos, with one stretch for the whole clip so it doesn't flicker. Thumbnails, the sorter's suggestions and the photo panel use a still from the middle of the clip. Clips are underlined in the Inputs boxes and marked ▶ in the sorter. A render decodes the frames it needs from each clip once, before drawing, into its scratch folder (removed when it finishes), and the log says how long that took. The EDL's `clip` and `layer_clip` columns give the clip's frame number for each frame that shows one. Without clips the film is exactly what it was before.

#### Long videos are cut into pieces

A long video is cut into pieces automatically: `IMG_1234.MOV` becomes `IMG_1234_p01.MOV`, `IMG_1234_p02.MOV` and so on, in the folder it landed in. This happens when the video is longer than 10 s and lands in the inbox or a pool by any route (Add…, a drop, the Photos import, or a copy in Finder). Each piece is a clip of its own. The sorter suggests a pool for each one, so a walk that goes from bright sky to dark undergrowth ends up partly in `bright` and partly in `dark`, and each piece takes its own share of the cuts. One long clip would sit in one pool as one photo among fifty.

- **Where it cuts:** about every 4 s, moved to wherever the picture changes most within a second or so of that point. An edited video is always cut on its hard cuts, so each shot starts its own piece. A sudden lighting change in one continuous take counts as a hard cut too.
- **How:** iPhone videos have a keyframe every second, so the pieces are stream copies. Nothing is re-encoded and nothing is lost. A 3-minute 1080p video takes about 15 s.
- **When it re-encodes:** if a hard cut falls between keyframes, or a piece wouldn't play every frame (open-GOP HEVC), the video is re-encoded so the pieces start exactly where they should. SDR becomes H.264; HDR becomes 10-bit HEVC and stays HDR. Rotated videos come out upright.
- **The safety check:** before anything moves, the pieces are checked to play every frame of the video exactly once.
- **What carries over:** your hand crop and sets go from the original to every piece. The pieces have no sound and no metadata (no location).
- **The original:** it moves to `.work/split/<when>/` and is never deleted. `.work/split/index.json` records which pieces came from it. Adding the same video again is refused, so you never get a second set of pieces.
- **While it runs:** the sorter's top line says what is being cut, and the dashboard lists it as a job. A file still being copied in is left alone until its size stops changing.

Tune → **Clips** has **cut long videos** (off: a video stays one clip however long), **longer than** (10 s) and **piece length** (4 s). These are `clips.split.enabled`, `longer_than` and `seconds`. Changing them doesn't re-cut videos that are already in pieces. **skip start** applies to every piece, so keep it at 0 if your long videos are cut up.

From the terminal:

```
~/ascii-film/film split --dry-run                 # where the cuts would go, changing nothing
~/ascii-film/film split                           # cut every long video in the inbox and the pools
~/ascii-film/film split images/bright/IMG_1.MOV --seconds 2   # just this one, even if it's short
```

### A background video instead of black

Between and around the shots the film is black: before the first hit, after a shot fades out, and in silence. Put a clip at `background/video.mov` (or use *Add…* on the dashboard's **background video** box) and it plays there instead. The cuts don't change at all. Only what fills the black does.

The options are under `background:` in `config.yaml`, and in Tune → **Background video**:

- **shows in:** `black` (every frame that would be black) or `silence` (only where the track itself is silent).
- **brightness:** 0-1. It starts at 0.5, so the photos stay the brightest thing on screen.
- **drawn as:** `ascii`, in characters like the photos, at its own steady **columns**, **characters** and **colour**; or `plain`, the video itself, dimmed. Either way it gets the film's grain and gate weave. Like the photos, the clip is auto-levelled, with one stretch for the whole clip so it doesn't flicker.
- **timing:** `film` means the video runs under the whole film and each gap is a window onto it. `gaps` means it only moves while it shows, so each gap carries on where the last one stopped. Either way it starts at **start at** and loops at its end.
- **fade in:** frames it takes to come up after a photo (0 = at once). Most gaps in a busy track are only a frame or two long, so a fade keeps it faint there.

*Remove…* on the box takes the clip out of the film by moving it to `.work/replaced/`. *use it* in Tune turns it off and leaves the file where it is. Without a clip, or with it off, the film is exactly what it was before. The EDL's `background` column gives the video's frame number for each frame that shows it, and the `--debug` overlay names it too.

### A title card

The film can open with a title card: your words in a corner of the frame, over the background video (or black if there isn't one), in silence. When it ends, the film and the music start exactly as they would without it, so the film gets that much longer. The background video plays under the card from its **start at** point and carries straight on into the film.

Type the words in Tune → **Title card**, one line per line (an empty line leaves a gap), or put them under `title:` in `config.yaml` (`text: "my film\nby me"`). The other options:

- **show it:** off hides the card but keeps the text.
- **seconds:** how long it shows (5 to start with).
- **corner:** `top-right`, `top-left`, `bottom-right`, `bottom-left` or `centre`. Lines are aligned to that side.
- **text size** and **margin:** shares of the frame height. A line of text is 0.03 of it (32 px at 1080p), 0.05 in from the edges.
- **colour:** empty uses the mono tint.

The text is plain, in the characters' monospace font, and it holds still: no grain or gate weave on it. Every full render starts with the card, and so does a preview from 0 s. The live frames in Tune show it first when the preview start is 0. Nothing changes until there's text: without it the film is exactly what it was before. `verify` checks that the card is silent and that the music starts exactly when it ends.

### Sorting photos automatically

```bash
~/ascii-film/film sort ~/Desktop/scans
```

This scores every photo in the folder or folders you name (clips aren't included: add those with *Add…* or the sorter) and copies each into `images/bright`, `images/texture` or `images/dark`. It judges the photo by what the film will show of it: the 16:9 centre crop, auto-levelled:

- **texture:** the most detailed third (leaves, gravel, busy scenes).
- **bright / dark:** the rest, split at their median brightness.

The copies are JPEGs up to 2560 px with the EXIF removed, so no GPS location travels with them. Your originals aren't touched, and a name that's already in a pool is skipped. Open `images_sorted.png` to see the result. `images/sort_report.csv` lists each photo's scores. To overrule a choice, move the copy to another pool folder.

- `--dry-run` writes only the report and the contact sheet.
- `--texture-share 0.5` sends half the photos to texture.
- `--root DIR` sorts into another project folder.

## Dashboard

```bash
~/ascii-film/film dashboard
```

This opens http://127.0.0.1:8778 in your browser. Stop it with Ctrl-C in that terminal. One page holds everything:

- **Inputs:** click *Add…* on the track, bright, texture or dark box to open the macOS file chooser (Cmd-click or Cmd-A picks several photos or clips). The files are copied in and your originals stay where they are. In Safari or Chrome you can also drag files, or a whole folder of photos, from Finder onto a box; files that aren't photos or clips are skipped, and the track box takes one audio file at a time. The Claude app's browser pane doesn't accept drags from Finder, so use *Add…* there. To move a photo to another pool, drag its thumbnail onto that pool's box (this works in the pane too). To swap files:
  - **Track:** click *Replace…* on the track box, or drop a new track on it.
  - **Background video:** *Add…* / *Replace…* on its box, or drop one clip on it. *Remove…* takes it out of the film (see *A background video instead of black*).
  - **Photo:** click a thumbnail, then *Replace…*. The new photo goes into that pool with its own name.
  - **Same name:** adding a photo whose name is already in the pool offers to replace it.

  The page always asks first. The old file is moved to `.work/replaced/<date-time>/` in the project folder, not deleted, so you can move it back. After a new track arrives, the dashboard re-analyses it automatically.
- **Photo panel:** *Show photo* opens a panel beside the player with the real photo behind the frame on screen. It follows the video frame by frame and outlines the part of the photo the film shows. Fading and black frames dim it. For a clip it shows a still from its middle, and ▶ gives the clip frame on screen. Renders made before this panel existed show the photo, but their outline only marks the centre crop.
- **Player:** set the preview range, then *Render preview* or *Render full film*. The debug overlay, the seed, and a sync check after rendering are optional. A finished render opens in the player.
- **Sections:** split the track into parts and choose which photo sets each part uses (see *Sections* above).
- **Analysis:** *Analyse* draws `analysis.png`. *Plot preview range* zooms the plot to the preview range.
- **Renders:** play, verify, export stills and open the contact sheet for any render. *sync report* shows the verify results.
- **Tune:** sliders, switches and colour pickers for every rule: cuts and timing, photo pools, resolution, character sets, colour, brightness, the treatments, the clips and the background video. Hover over a label for what it does. Before you save, the right side shows the effect on the whole film: cuts, flashes, the cuts per pool, how much is black, character sets, columns and colour. Each changed number also shows what it was. It also draws the first cuts from the preview start with the new settings. Changed rows turn amber, ↺ puts one back to its default, and *Discard* drops all unsaved changes. *Save* writes only the changed values into `config.yaml`, leaving comments and layout alone, and keeps the old version. *Save & render preview* saves, then renders the preview range. Onset sensitivity re-analyses the track, so its numbers take a second or two.
- **config.yaml:** edit the rules right on the page. *Save* checks the file first and refuses one that wouldn't load. Every save copies the previous version to `.work/config-history/`. *Save & render preview* saves and then re-renders the current range. ⌘S saves.

Jobs run one at a time, and the Activity panel shows their progress and output. `--root testrun` points the dashboard at the test folder.

## Tuning

Every rule and threshold is in **`config.yaml`**, with a comment on each line. Edit it and re-render. The analysis is cached in `analysis.json`; it's only recomputed when the track or the `analysis:` block changes. To see how a setting moved things, look at `analysis.png` (it draws the thresholds) or at a `--debug` preview.

| rule | config |
|---|---|
| onset → hard cut, no repeat within N cuts | `editing.no_repeat_within` |
| onset strength → hold 1-4 frames | `editing.hold`. Strength mixes spectral jump and loudness: `analysis.onset_loudness_weight` |
| between onsets: hold, or decay to black; a sound that rings on keeps its picture | `editing.between_onsets` (`sustain`: 0 = fade whatever you hear) |
| silence → pure black | `editing.silence.threshold_db` |
| centroid → bright / texture / dark pool | `editing.pools` |
| very strong onset → 1-frame invert flash | `editing.flash` |
| RMS → 15-200 columns, smoothed | `ascii.resolution` |
| centroid → glyph ramp | `ascii.charset.bands` (any characters; ramps are auto-sorted by ink) |
| flatness → mono / colour | `ascii.color` |
| crop/zoom, char jitter, gate weave, grain, colour shift, layering, exposure | `treatments.*` (each `enabled` + `intensity`) |
| more / fewer onsets detected | `analysis.onset_delta` (lower = more), `analysis.onset_wait_ms` |

The curves that follow the sound (columns, character set, colour, exposure) are smoothed only between one onset and the next. So a change in the sound shows on the cut it belongs to, never a frame or two before it. On a cut the grid jumps straight to its new size, and the cut and its hold keep the hit's own character set, so each hit reads as one picture on its own frame.

Defaults live in `soundfilm/defaults.yaml`. A key you delete from `config.yaml` falls back to its default. A misspelt key prints a warning.

## What a render leaves in `renders/`

- `film_seed1.mp4`: H.264 1920x1080 24 fps (x264 `veryfast`, CRF 18) plus the original audio (AAC 320k)
- `film_seed1.edl.csv`: one line per frame: cut / hold / decay / black / silence, the image (and a clip's frame), the background video's frame if it shows, and the reason
- `film_seed1.json`: seed, frame range, sizes, config digest
- `film_seed1.fp.npy`: a thumbnail of every frame as it went into the encoder (used by `verify`)
- `film_seed1.verify.json`, `film_seed1_contact.png`, `film_seed1_stills/`: written by `verify` and `stills`

Re-rendering with the same seed overwrites that seed's render. Copy or rename a version you want to keep.

## Test run

`testrun/` holds a synthetic 20 s track and 90 placeholder images. The track has silence, clicks from weak to strong, glassy pings, low tones, noise bursts, a dense glitch passage and a crescendo. `audio/track_events.json` records when every sound really starts. Re-run everything with:

```bash
./film selftest
```

That analyses the track, renders the full film, a `--debug` film and a 13-17 s preview, and verifies all three. It also exports stills and checks determinism: the same seed twice must give an identical file, and another seed a different edit. It takes about 15 s. To regenerate the test assets: `./film testgen --force` (it only overwrites files it made). Any command takes `--root testrun` to work on the test folder instead of your real one.

### What `verify` checks

- **plan**: every cut in the EDL sits on an onset frame, and every onset frame has a cut
- **frames**: the decoded video matches, frame by frame, what the renderer sent to the encoder. So nothing was dropped, duplicated or shifted.
- **audio**: the muxed soundtrack is cross-correlated with the original at points from start to end. It passes if it's within 1 ms everywhere, which also rules out drift. A delay of 10 ms shows up as 480 samples and fails. Onsets re-detected from the AAC are listed for information. In a dense track a few land on a neighbouring peak, which is the detector, not timing.
- **blind**: from pixels and sound only: for each isolated onset, does the biggest burst of new light happen on that exact frame? Onsets right next to the background video are left out, because the video brings light of its own when a shot ends.
- **duration**: the video and audio streams match the track (or the preview range), plus the title card
- **title**: the title card is silent, and the music starts exactly when it ends
- **truth** (test track only): detected onsets vs the times the sounds were actually placed at

## Code

`soundfilm/`: `analysis.py` (librosa features, `analysis.json`), `score.py` (the mapping rules, one decision per frame), `sets.py` (photo sets and track sections), `clips.py` (video clips in the pools), `splitclips.py` (long videos cut into pieces), `background.py` (the video instead of black), `title.py` (the title card), `frames.py` (draws a frame: crop, layer, colour, exposure, then `ascii_film`, then grain and jitter), `render.py` (parallel segments → x264 → mux), `debug.py` (overlay), `plot.py`, `verify.py`, `testgen.py`, `dashboard.py` + `web/index.html`, `web/sort.html` and `web/drag.js` (`./film dashboard`), `__main__.py` (the `./film` command).

Speed: about 190 frames/s at 1080p on an Apple M5 Pro, so a 3-minute film takes about 25 s.
