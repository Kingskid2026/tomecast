# The desktop window: how it's built

The look is defined in [design.md](design.md) and owned by the maintainer. This file is the engineering side: the module layout, and the **contract between Python and QML** that every part of the window follows. The mockups the window must match are the maintainer's Night Studio canvas (a local copy of its source lives in `local/mockups/canvas/project/*.dc.html` on the maintainer's machine; it isn't committed).

Run it with `tomecast gui [BOOK]`.

## Layout

```
src/tomecast/gui/
  __init__.py      run(argv) -> int, imported lazily by `tomecast gui` so the CLI never loads Qt
  app.py           QGuiApplication, fonts, theme, image provider, QML engine, loads qml/Main.qml
  backend.py       Backend: the one QObject QML talks to (registered as the singleton `Backend`)
  models.py        ChapterModel (QAbstractListModel) for the chapter list
  worker.py        ConversionWorker: runs downloads, book reading (and the AI layout pass) and convert_book() on a long-lived QThread
  fixes.py         FixLists: the book's and the global pronunciation list, as the Names screen edits them
  dots.py          render_dots(): images to Night Studio dots (pure Qt, no Pillow)
  dotgrid.py       DotGrid: the sentence grid as one painted QML item
  images.py        DotImageProvider: serves "image://dots/<name>/<theme>" to QML
  assets/          cantoria.jpg (source photo, public domain) and its credit
  fonts/           Doto, IBM Plex Sans, IBM Plex Mono static .ttf files plus OFL.txt
  icons/           tomecast.svg (the app icon, the sentence grid; see docs/design.md) and png/ (its PNG sizes, made by scripts/render_icons.py)
  qml/
    Main.qml       ApplicationWindow; shows the screen named by Backend.screen
    Theme.qml      singleton: palettes, fonts, spacing (follows Backend.theme)
    components/    buttons, meters, labels, the header, the error banner, the chapter row, LineField
                   (a field that is one 1 px line) and TagButton (the 36 px Names pills) (see the folder)
    screens/       DropScreen, ChaptersScreen, VoiceScreen, NamesScreen, ConvertingScreen, DoneScreen
```

**Imports:**
- Python registers its types under the URI `TomecastNative` 1.0: the `Backend` singleton (`qmlRegisterSingletonInstance`) and `DotGrid` (`qmlRegisterType`). QML files write `import TomecastNative`.
- The QML files are plain directory imports. `qml/qmldir` declares `singleton Theme 1.0 Theme.qml`. `Main.qml` writes `import "."`, `import "components"` and `import "screens"`; files in subfolders write `import ".."` (for `Theme`) and `import "../components"`.
- `app.py` loads `qml/Main.qml` by file path, after registering the Python types and the `dots` image provider.

## Rules

- **Threads:** `convert_book()`, downloads, book reading (with the name finder and reading the two pronunciation lists), the AI layout pass and voicing previews run on a `QThread` that lives for the whole job, never on the GUI thread. Saving a change to a pronunciation list (a few hundred bytes) happens on the GUI thread, so a problem shows in the banner at once. The engine's "stop when Tomecast dies" signal fires when the *thread* that started it exits, so the engine must be started from that long-lived thread. Workers talk to the GUI only through Qt signals (queued connections). QML never sees worker objects.
- **Light on resources:** nothing animates continuously while converting. `DotGrid` repaints only when `done` changes, and then only the rows whose dots changed; screen changes animate for 150–400 ms. A system "reduce motion" setting (or `Backend.reduceMotion`) turns animations off.
- **No new heavy dependencies:** PySide6-Essentials only (no QtMultimedia, no Pillow). The voice preview plays through the system's player (`pw-play`, then `paplay`, then `aplay`).
- **Accessibility:** every control has `Accessible.name`; keyboard focus is visible (2 px accent outline); text meets 4.5:1.
- **Native window decorations.**
- **One design that resizes well** (see `docs/design.md`). The window opens at 1200 × 780, is at least 400 × 560, and remembers its size. At 680 px wide and under, padding and gaps shrink, side-by-side parts stack, and chapter rows drop the word count and length dots. The sentence grid always fits: up to 70 columns of 5 px dots with 3 px gaps. **Every dot outside the dot art is 5 px at every width**: the grid, the meters, the waveform, and Doto's numerals, which are 67 px because Doto's dots are 0.075 em. Nothing scrolls sideways; tall screens scroll down. The mockups' `@container tc` CSS block is the spec.

## The `Backend` singleton (Python ↔ QML contract)

Every property has a `<name>Changed` notify signal. Lists are plain JS arrays of objects (`QVariantList` of `QVariantMap`), except `chapters`, which is a model.

### App

| Property | Type | Meaning |
|---|---|---|
| `screen` | string | `"drop"`, `"chapters"`, `"voice"`, `"names"`, `"converting"` or `"done"` |
| `themeSetting` | string | `"system"`, `"dark"` or `"light"` (saved between runs) |
| `theme` | string | the effective theme: `"dark"` or `"light"` |
| `reduceMotion` | bool | true when animations should be skipped: `TOMECAST_REDUCE_MOTION=1`, GNOME's `enable-animations` off (asked through `gsettings`), or KDE's animation speed set to instant (`AnimationDurationFactor=0` in the `[KDE]` group of `$XDG_CONFIG_HOME/kdeglobals`, `~/.config/kdeglobals` by default. The file is read line by line, as KDE reads it, so an odd line elsewhere in it doesn't hide the setting, and KDE's `[$i]` lock markers after the group or the key are fine. A missing or unreadable file counts as no). Read once at start (`system_reduce_motion()`) |
| `engineLabel` | string | the drop screen's footer, `"KOKORO 82M · AUDIO.CPP 0.9.8 · EVERYTHING STAYS ON THIS COMPUTER"`, with the version from `manifest.AUDIOCPP_VERSION`, so it follows the pinned engine. A constant, so no notify signal |
| `hardwareLabel` | string | what is voicing. `"CPU · 8 THREADS"` on the CPU, or the graphics card's short name (`short_name()`: `"NVIDIA RTX PRO 1000"`) when it is available, switched on and known. Once the speed of that hardware is known it ends `" · ABOUT 19.8× REAL TIME"` (`"CPU · ABOUT 4.7× REAL TIME"` on the CPU): from the speed test at start-up (see "The speed test" below), then from what a conversion measured, which replaces it for the rest of the session. Each device keeps its own speed, so switching `useGpu` shows the other one's (or none) |
| `gpuAvailable` | bool | true when `vulkan_possible()` was true at start: a Vulkan loader and a graphics device exist. `VoiceScreen.qml` shows the "Use graphics card" row only then |
| `useGpu` | bool | the "Use graphics card" choice, default true, saved between runs (`QSettings` key `useGpu`). It has an effect only while `gpuAvailable` is true |
| `gpuName` | string | the full description of the card that is (or would be) used, e.g. `"NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU"`; `""` until known. It is learned by a scan at start-up (only if a graphics-card engine build is installed) and each time an engine starts with the card asked for, which also sets it back to `""` when the engine fell back to the CPU. An engine started on the CPU because "Use graphics card" is off says nothing about the card, so it leaves the name (and with it the measured `gpuNote`) as it is |
| `gpuNote` | string | the note under "Use graphics card". Until both the CPU's and the card's speeds are known: `"FASTER · USES THE DRIVER ALREADY INSTALLED"` (on) or `"USING THE CPU · THE GRAPHICS CARD IS USUALLY SEVERAL TIMES FASTER"` (off). Once they are, with the measured speed-up (card ÷ CPU, one decimal): `"ABOUT 4.3× FASTER HERE · USES THE DRIVER ALREADY INSTALLED"` or `"USING THE CPU · THE GRAPHICS CARD IS ABOUT 4.3× FASTER HERE"`, and when the card is under 1.05 times the CPU's speed, `"NO FASTER THAN THE CPU HERE · USES THE DRIVER ALREADY INSTALLED"` or `"USING THE CPU · THE GRAPHICS CARD WAS NO FASTER HERE"` |
| `errorMessage` | string | a problem to show in the error banner; `""` when there's none. While converting, it can also be the sentence that the book moved from the graphics card to the CPU and goes on there (the card ran out of memory or stopped working, or a crash restart came back off it; see "The graphics card"); that one is cleared when the done screen shows it |

| Slot | Does |
|---|---|
| `setThemeSetting(name)` | switch the theme |
| `setUseGpu(on)` | use the graphics card (through the driver already installed) or the CPU. Saved. Refreshes `downloadNote` and `hardwareLabel` |
| `goTo(screen)` | move between screens that are allowed from here (back buttons, and Next): `"voice"` from chapters, done or names; `"names"` only from voice, and only when `names` isn't empty. `"drop"` (the chapters screen's Back) closes the book, as `convertAnother()` does: the drop screen is where no book is loaded yet. A book still being read is dropped too |
| `chooseBookFolder()` → string | the folder the file dialog should open in (last used, else `~`) |
| `dismissError()` | clear `errorMessage` |

### Book (drop and chapters screens)

| Property | Type | Meaning |
|---|---|---|
| `bookLoaded` | bool | |
| `loading` | bool | true while a book is being read |
| `bookTitle`, `bookAuthors` | string | authors joined with ", " |
| `coverSource` | string | `"image://dots/cover/<theme>?<n>"` (`<n>` changes per book), or `""` without a cover (a cover that won't decode, or whose shape is thinner than 1:4 or wider than 4:1, counts as none: `images.usable_cover()` decides, once per book, and the image goes to the dots provider) |
| `artSource` | string | `"image://dots/cantoria/<theme>"` |
| `formatsLabel` | string | the formats Tomecast can read today, from `tomecast.readers.FORMATS` joined with `" · "` ("EPUB · PDF · DOCX · FB2 · HTML · TXT" today). The file dialog's filter in `DropScreen.qml` must list the same suffixes as `tomecast.readers.SUFFIXES` (a test checks this). Books are read with `tomecast.readers.read_book`, which also picks the reader by content, so a mis-named book still opens once it's chosen |
| `chapters` | ChapterModel | one row per section of the book. A section with no title is called `"Untitled section"` (its accessible name is "Include untitled section") |
| `skipFrontMatter` | bool | ticks and unticks the rows marked front or back matter. On by default; not saved between runs |
| `bookHasPages` | bool | the open book is laid out in pages (a PDF), so it can have page numbers and running headers. `ChaptersScreen.qml` shows "Skip page numbers" only when this is true |
| `skipPageNumbers` | bool | leave out page numbers and running headers and footers (the `page-numbers` cleanup rule). On by default; not saved between runs |
| `footnotesAtEnd` | bool | read footnote text at the end of its chapter instead of leaving it out (`footnotes="end"`). Off by default; not saved between runs |
| `aiLayout` | bool | "Read complex layouts with AI" (the Docling Heron pass, issue #12): the rows come from the pass's reading of the PDF. On while it reads, too. Off by default; not saved between runs |
| `aiLayoutNote` | string | the note under the switches (design 3A). Off: `"COMPLEX LAYOUTS · AN AI MODEL READS COLUMNS, BOXES AND FOOTNOTES · HERON · 171 MB DOWNLOAD ONCE · APACHE 2.0"` (the size is left out once the model is downloaded). While it works: `"DOWNLOADING THE LAYOUT MODEL ONCE · 45% OF 171 MB"`, then `"READING THE LAYOUT · PAGE 37 OF 192 · ABOUT 2 MIN LEFT"` (the time after 3 pages). Done: `"LAYOUT READ BY AI · 192 PAGES · FOUND 186 HEADERS AND FOOTERS, 41 FOOTNOTES AND 12 PICTURE CAPTIONS"`, plus `" · 3 PAGES READ THE USUAL WAY"` if the model's boxes couldn't be trusted on some. `""` for a book without pages |
| `aiLayoutBusy` | bool | the pass is downloading its model or reading pages. "Choose a voice" waits while it's true |
| `aiLayoutPages`, `aiLayoutPagesDone` | int | the PDF's pages, and how many the pass has read (the dots under the note) |
| `selectionSummary` | object | `{sections, words, audio, make}`: ready-to-show uppercase strings, as in the mockup. `audio` is the length of the finished book, so it shrinks as the speed goes up; `make` is the time to voice it, which stops shrinking above 1.5× because the voice never speaks faster than that. It is recomputed when the speed changes ("12 OF 15 SECTIONS", "26,371 WORDS", "ABOUT 2 H 47 MIN OF AUDIO", "ABOUT 36 MIN TO MAKE HERE") |

`ChapterModel` roles: `title` (without a leading "Chapter N."; rows show titles only, no index numbers), `wordsLabel` (`"2,181"`), `minutesLabel` (`"14 min"`, `"<1 min"`), `meterLit` (0–17 dots), `frontMatter` (bool: front or back matter, which "Skip front matter" unticks), `matterLabel` (`"FRONT MATTER"` before the story, `"BACK MATTER"` after it, `""` otherwise; a flagged section between two read ones, such as the contents after a preface, goes with the nearer end; the tag after the title shows it), `selected` (bool, editable).

A title loses a leading "Chapter N." and a bare number ("IV. ", "12. "). After digits, or a well-formed Roman numeral written all in capitals or all in small letters, a space is enough ("Chapter 7 Seas" and "Chapter VII Seas" show "Seas"); a word in mixed case that only looks like a numeral is part of the title ("Chapter Mix Tape" shows whole). A number in words needs a separator after it (". ", ": ", " - " or a dash): "Chapter Seven: Seas" shows "Seas", while "Chapter Seven Seas" and "Chapter One Hundred Years" show whole, because the words may be the title. A lone numeral letter ("I. ", "V. ") is dropped only when at least two of the book's titles start with a bare number, and never before another initial, so "C. S. Lewis Remembered", "M. Poirot Explains" and "L. Frank Baum" keep their first initial in the rows, their accessible names and the converting screen's chapter label.

| Slot | Does |
|---|---|
| `openBook(url)` | read a book (a `file://` URL from the file dialog, or a dropped file), then go to `"chapters"` |
| `setChapterSelected(row, selected)` | |
| `setSkipFrontMatter(on)` | |
| `setSkipPageNumbers(on)` | cleans the book again with the new switch and refreshes the chapter list (see below) |
| `setFootnotesAtEnd(on)` | the same, for footnotes |
| `setAiLayout(on)` | on: read the PDF again with the AI layout pass on the worker (`LayoutJob`), downloading the model first if it's missing (ticking the switch is the asking: its note gives the model, the size and the licence), unless it was read already. Off: back to the rules' reading at once, stopping a pass in progress. Only for books with pages; does nothing while a book is read or converted. Without the `layout` extra it shows the command that adds it in the error banner and stays off |
| `stopAiLayout()` | Stop: the pass ends before its next page (or mid-download), the switch goes off and the rows stay as the rules read them |

**Cleanup.** The worker reads the book with `read_book()` and cleans it with `tomecast.cleanup.clean()`, using the switches the `ReadJob` carries: `page_numbers=skipPageNumbers`, `footnotes="end"` if `footnotesAtEnd` else `"drop"`, and `skip=frozenset()`. Front and back matter is found (`CleanupResult.matter`) but not removed, because "Skip front matter" unticks those rows instead, so they can be ticked again. It sends the book as read (for a PDF, with its layout in `Book.raw`) and the cleaned result together in one `BookRead`. The backend keeps the book as read and fills the chapter list from the cleaned result, or cleans it again on the GUI thread if a switch changed while the book was being read. Cleaning doesn't parse the PDF again, so it's quick: about 35 ms for a 360-page book (reading that book takes about 2.5 s). When `setSkipPageNumbers` or `setFootnotesAtEnd` changes a switch, the book is cleaned again (on the GUI thread) and the rows replaced. The ticks the user set survive a re-clean. Each row the user ticked or unticked is found again by its title and the first words of its text (then by either one alone, counting rows that share it), not by its position. So a section that appears or goes away above it doesn't move the tick to another row. Rows the user didn't touch get the new defaults. Turning "Skip front matter" on or off sets every front and back matter row, and those rows follow the switch again. `startConversion` sends the cleaned book. Front and back matter rules are in docs/architecture.md ("Cleanup").

The switches sit above the chapter list in a `Flow`, as in `Chapters.dc.html`: "Skip page numbers", "Skip front matter", "Read footnotes at chapter end", for a PDF "Read complex layouts with AI" (the maintainer's design 3A, `layout-A.html`), and "Tidy up with AI" (design 1A, `ai-pass-A.html`), each a `CheckRow`, wrapping with 24 px between switches and 10 px between rows (the Flow's spacing is 10, and every switch but the last sits in a slot 14 px wider than itself). Their object names are `skipPageNumbersSwitch`, `skipFrontMatterSwitch`, `footnotesAtEndSwitch`, `aiLayoutSwitch` and `aiCleanupSwitch`. Neither mockup shows the other add-on: the layout switch and its note come first, because the layout is read before the book is tidied up.

**Stopping a read.** A PDF can have up to 20,000 pages (`MAX_PAGES`), and the reader takes about 60 to 70 pages a second on a real book, so a big or hostile PDF can keep the worker busy for minutes. Each `ReadJob` carries a `threading.Event` (`stop`), as a `LayoutJob` does. The backend sets it when it drops a book that is still being read: Back to the drop screen, "Convert another", or opening another book. Closing the window stops the worker too (`ConversionWorker.stop()`). The worker passes `cancelled` to `read_book()`, which hands it to `read_pdf()`. The other formats are read quickly, so they don't ask. The PDF reader asks before each page and raises `tomecast.downloads.Cancelled` once the flag is set, so no part of the book comes back. The worker sends nothing for that job, and the next book is read at once. Asking costs nothing that can be measured: the 0.3.0 sweep's 466-page `31246-pdf.pdf` takes the same time either way (9.6 s before the change and 8.8 s after, the median of three reads each on a busy laptop), and all 53 PDFs in the sweep's corpora read to the same text. While a book is read from the drop screen there is no Back, so there only closing the window stops it.

**The AI layout pass.** Under the switches, 6 px down (the mockup's `margin-top: -14px` against the column's 20 px spacing), `aiLayoutStatus` holds the note (`aiLayoutNote`, Plex Mono 11 px, muted; in the text colour while the pass works) and, while it works, `aiLayoutProgress`: one dot per page (`aiLayoutDots`, a `SentenceGrid` in the room Stop leaves, at most 560 px, so 70 dots to a row) and a plain `TagButton` "Stop" (`aiLayoutStop`) 16 px to its right. The worker downloads the model through `layout_pass.download` (the data folder's install lock, the pinned SHA-256) and reads with `layout_pass.read_with_layout`, which asks before each page whether to stop (Stop sets the job's `threading.Event`, as do opening another book, Back to the drop screen, "Convert another" and closing the window). It sends `layoutProgress(job, LayoutUpdate)` and then `layoutRead(job, LayoutRead)`: the book as the pass read it and the names found in it. The backend keeps both readings and both name lists, so unticking goes back to the rules' reading at once and ticking again needs no second pass; either way the book is cleaned with the switches as they are and the rows rebuilt keeping their ticks, as for the other switches. It uses as many CPU threads as the voice, at most 4. Pages the model's boxes couldn't be trusted on are read by the rules (no text lost) and counted in the done note.

### Tidy up with AI (the AI cleanup pass)

The optional AI pass ([#13](https://github.com/Kingskid2026/tomecast/issues/13); how it works is in docs/architecture.md, "The judge"), laid out as the maintainer's mockup `mockups/0.3.0/ai-pass-A.html`, design 1A: one more skip switch, with everything else in the same place, under the switches (under the AI layout pass's note, for a PDF).

| Property | Type | Meaning |
|---|---|---|
| `aiCleanup` | bool | "Tidy up with AI" is ticked. Off for every book until ticked; not saved between runs |
| `aiStep` | string | what shows under the switches: `"off"` (the muted note), `"consent"` (the first tick, when the files aren't here: what it does, the model, its size and its licence), `"working"` (the download, then one dot per chapter, with Stop) or `"done"` (the lines it left out) |
| `aiNote` | string | the muted note: `"TIDY UP WITH AI LEAVES OUT STRAY LINES, LIKE LEFTOVER HEADERS · 1.07 GB DOWNLOAD ONCE"`, without the download once the files are here |
| `aiExplanation`, `aiModelLine`, `aiLicenceLine` | string (constant) | the consent block's text: what it does, `"LFM3-1.7B BY LIQUID AI · 1.07 GB, DOWNLOADED ONCE · RUNS ON THIS COMPUTER"`, and the licence's name and terms (`tomecast.manifest.LFM3_LICENCE`) |
| `aiProgressLabel` | string | `"AI PASS · DOWNLOADING ONCE · 45% OF 1.07 GB"`, then `"AI PASS · CHAPTER 4 OF 12 · ABOUT 2 MIN LEFT"` (the time left once a chapter is done) |
| `aiChaptersDone`, `aiChaptersTotal` | int | the dots: one per chapter as read (one per part of the layout for a PDF) |
| `aiLeftOut` | list | one row per line it left out, the same text grouped, most first: `{text, count ("25×"), where ("IN 11 CHAPTERS" or the one chapter's title), back (put back)}` |
| `aiLeftOutLabel` | string | `"LEFT OUT BY THE AI PASS · 37 LINES · 1 PUT BACK"` |
| `aiListShown` | bool | the list is open (Hide folds it to its heading, Show opens it) |

| Slot | Does |
|---|---|
| `setAiCleanup(on)` | tick: with this book's pass already made, uses it; with the files here, starts the pass; otherwise shows the consent block. Untick ("Not now" too): stops a pass that's running and throws it away, and the book is cleaned by the rules alone |
| `acceptAiDownload()` | "Download and tidy up": the consent. Downloads the files, then runs the pass |
| `openAiLicence()` | "Read the licence": opens the licence's page |
| `stopAiCleanup()` | Stop: as unticking. The model's server is stopped at once, so a request waiting on it ends |
| `restoreAiLine(row)`, `leaveOutAiLine(row)` | put a row's lines back, or leave them out again: the list changes at once, and the book is made again on the worker |
| `setAiListShown(on)` | Hide and Show |

**How it runs.** All of it is on the worker thread (`AiCleanupJob`, `AiRestoreJob`): the download, starting `llama-server`, judging and making the book again after a Restore. The worker reports `aiProgressed`, `aiFinished` and `aiRestored`; a result for a pass that was stopped, or for another book, is dropped. The pass judges the book as read, before cleanup (`tomecast.ai.cleanup_pass.run_pass`), and the backend then cleans its result with the switches, as it cleans a book read without it. "Choose a voice" (and Names) waits while it works; on the consent block it counts as "Not now". After a Restore or Leave out, "Choose a voice" (and Convert) waits for the book to be made again: pressed meanwhile, it goes on once the book is ready, so the voice reads exactly what the list shows. If the book can't be made again, it stays as it was, the row goes back, and the banner says so. A pass that can't run (no download, a server that won't start, a model that keeps timing out, or any other error, even one the worker didn't expect) never stops the book: the switch goes off, the book is cleaned by the rules alone, and the error banner says why in one line. A pass that stopped partway keeps what it did, and the banner says so. Opening another book (at once, so the new book isn't read only after the pass), Back to the drop screen, "Convert another" and closing the window stop it (`tomecast.ai.llama.stop_all_servers`).

**With the AI layout pass.** The pass judges the reading in use (`_raw_book`: the rules' or the layout pass's), and its labels are for that reading's lines. So when "Read complex layouts with AI" changes the reading (the layout pass's result arrives, or the switch goes off, or on again from the reading it kept), a pass still running, or a Restore on its way, stops, and the pass for the new reading is used. Each reading's pass is kept, with its list and the lines put back, until another book is opened: going back to a reading uses its pass at once, without the model, and a line put back stays put back (one whose Restore was still being made is made again). A reading with no pass yet gets one if "Tidy up with AI" is on and has run or is running (its files are here by then). The worker runs one job at a time, and a job queued behind the layout pass would start before the window had its reading. So nothing waits on the worker: while the layout pass runs, the AI pass waits in the window (`aiStep` `"working"`, `Backend._ai_waiting`). Ticking the layout switch while the AI pass works stops that pass (and its server), and ticking "Tidy up with AI" while the layout pass runs doesn't start it. Once the layout pass ends, the AI pass starts on the reading in use: the layout's once it arrives, or the rules' if the layout pass is stopped or fails. Unticked meanwhile, it doesn't run. "Choose a voice" waits for both.

**Layout (design 1A).** Under the switches, in the mockup's 6 px gap (a -14 px top margin in the page's 20 px spacing): `aiNote` (a `MonoLabel`); the consent block `aiConsent` (at most 660 wide: `aiExplanation` at 15 px on 24, muted; `aiModelLine` and `aiLicenceLine`; the buttons `aiDownloadButton` (strong), `aiLicenceButton` and `aiNotNowButton` in a `Flow`); `aiProgress` (`aiProgressLabel` in the text colour, then the dots `aiDots`, a `DotMeter` whose done dots are the text colour, the current one the accent, the rest waiting, and `aiStopButton`, a plain `TagButton`); and `aiLeftOut` (the heading `aiLeftOutLabel` with `aiHideButton`, wrapping like the mockup's `.lhead`, then rows `aiLeftOutRow<i>` of 48 px plus a rule: the text `aiLeftOutText<i>` (15 px, muted, or the text colour once put back), the count (44 px, 34 narrow), where (190 px, hidden when narrow) and `aiRestore<i>`, a plain `TagButton` reading Restore, or Leave out in the text colour once put back). The first 8 rows show; `aiShowAll` ("Show all N lines" / "Show fewer") shows the rest. `TagButton` has a `strongText` property for the mockup's plain tag in the text colour.

### Voice

The muted line under the voice groups (`languagesNote`), "ENGLISH VOICES SHOWN · 49 VOICES IN 8 LANGUAGES", counts the Kokoro voices Tomecast offers (`audiocpp.VOICES`, without the Japanese ones), with US and UK English as two languages, as Kokoro counts them. The numbers are typed in `VoiceScreen.qml`, and a test checks them against `audiocpp.VOICES`.

| Property | Type | Meaning |
|---|---|---|
| `voiceGroups` | list | `[{label: "AMERICAN · FEMALE", voices: [{id: "af_heart", name: "Heart"}, …]}, …]` for American and British English, then, while the graphics card is in use (`gpuAvailable` and `useGpu`) the premium voices (Ming, issue #11) as two more groups: `"PREMIUM · BRITISH"` (George, Charlotte) and `"PREMIUM · AMERICAN"` (Emma, James), with ids such as `"UK_George"`. `VoiceScreen.qml` draws them with the same `Repeater` and `ChoicePill`s as Kokoro's, so they need no QML of their own. Turning the card off while a premium voice is chosen goes back to the default voice (`af_heart`) |
| `voice` | string | the chosen voice id (saved between runs; a saved premium voice is used only while it's listed, that is while the card is in use; otherwise it's the default voice) |
| `voiceLabel` | string | `"HEART · AMERICAN · FEMALE"`, or `"GEORGE · PREMIUM · BRITISH"` |
| `outputFormat` | string | `"m4b"` (one audiobook file, the default) or `"mp3"` (a folder with one MP3 per chapter), saved between runs (`QSettings` key `outputFormat`; anything else falls back to `"m4b"`). `VoiceScreen.qml` shows it as two `ChoicePill`s (the pills the voice list uses), "M4B audiobook" (`format_m4b`) and "MP3 per chapter" (`format_mp3`), in a `Flow` (`outputFormatChoice`) under an OUTPUT label below the speed meter |
| `speed` | real | 0.5–3.0 in steps of 0.25 on the meter, 11 dots with 1.00× the third (saved between runs; an older saved value such as 1.05 snaps to the nearest step). With a premium voice it stops at 2.0 (`ming.MAX_SPEED`: all of Ming's speed is the packager's stretch): choosing one lowers a faster speed to 2.0, and so does starting with a saved premium voice and a saved faster speed; the meter itself is unchanged |
| `minSpeed`, `maxSpeed`, `speedStep` | real | the meter's range (`MIN_SPEED`, `MAX_SPEED`, `SPEED_STEP` in `backend.py`). Constants, so no notify signal. `VoiceScreen.qml` reads its end labels ("0.5×", "3×") and dot values from them instead of hard-coding the range |
| `previewText` | string | the first sentence of the first selected chapter |
| `previewPlaying` | bool | |
| `previewAvailable` | bool | false when no system audio player was found (the button explains) |
| `premiumNote` | string | the muted line under the premium voice groups, in the `gpuNote` style (`premiumNote` `MonoLabel` in `VoiceScreen.qml`, between the groups and the "ENGLISH VOICES SHOWN" line): `"PREMIUM VOICES · 1.8 GB DOWNLOAD · NEED A GRAPHICS CARD"`. The size is what choosing one would download now (the Ming model, the recogniser the spoken-text check listens with, and the graphics-card build if it's missing), left out once nothing is missing. `""` while the premium voices aren't listed. Recomputed with `downloadNote` |
| `downloadNote` | string | what Start will download: `""` when every file in `voices.required_assets(voice, use_gpu)` (the Vulkan build with the card on, the CPU build with it off, plus eSpeak and Kokoro; for a premium voice, the Vulkan build, the Ming model and the recogniser, with eSpeak and Kokoro too) is installed (`needs_download()`), otherwise `"STARTING DOWNLOADS THE VOICE ONCE · 271 MB"` (the sizes of the *missing* assets added up, in MB, rounded up), or `"STARTING DOWNLOADS A VOICE ENGINE UPDATE · 45 MB"` when everything missing is a newer build of an engine that is installed (Start checks it before using it), or `"STARTING DOWNLOADS THE PREMIUM VOICE ONCE · 1,803 MB · NEEDS A GRAPHICS CARD"` when the premium voice's model or the recogniser (both opt-in) is among the missing files: choosing a premium voice and pressing Start is the asking. An update that failed its self-check with this version of Tomecast isn't counted as missing. Recomputed each time the voice screen is shown, when `useGpu` or `voice` changes, and once a conversion's downloads have finished. A file already checked against its SHA-256 isn't hashed again until its size or modification time changes. `VoiceScreen.qml` shows it as a muted `MonoLabel` right above Start converting. |

| Slot | Does |
|---|---|
| `setVoice(id)`, `setSpeed(value)` | |
| `setOutputFormat(name)` | `"m4b"` or `"mp3"`; anything else is ignored. Saved |
| `togglePreview()` | voice `previewText` with the chosen voice and speed, then play it; again to stop. The round button (`previewButton`) is named "Play preview", or "Stop preview" while it plays, since a press stops it and the next starts from the beginning (its glyph stays design.md's play/pause). Above 1.5× the preview is also time-stretched, so it sounds like the book will (see the architecture notes on speed). Like every player in the window it says the text as the book would: the pronunciation fixes, then the language's rules (what `tomecast preview` does), while `previewText` stays as written |
| `startConversion()` | write `<book folder>/<book title>.m4b` (with `outputFormat == "mp3"`: the folder `<book folder>/<book title>/`) and go to `"converting"`. It does nothing while `loading` is true (Start is disabled then), because the book being read would replace this one. The job carries the **whole book** plus `chapters`, the indices of the ticked rows (see "Ticked sections and resuming" below). |

`VoiceScreen.qml`'s primary button is **Next** (`voiceNextButton`, `goTo("names")`) when `names` isn't empty, and **Start converting** (`startConvertingButton`) when it is, so a book without names skips the Names step. `downloadNote` shows above whichever it is.

### Names

The Names step (design.md, "Screens") comes after Voice for books where the name finder found something. The worker computes the list when the book is read, with `find_book_names(book, cleaned=…)` on the book it has just cleaned for the chapter list (above), so the book is cleaned once. Only the sections that aren't front or back matter count, so running headers, the contents and the index aren't listed. It's the same as `tomecast names` (which cleans with the default switches), but without leaving out words that already have a fix. The worker reads both pronunciation lists there too. Both arrive with the book in one `BookRead`.

| Property | Type | Meaning |
|---|---|---|
| `names` | list | `[{word: "Gryphon", count: 55, countLabel: "55×", meterLit: 7}, …]`, most frequent first. `meterLit` is 1–11 dots, log-scaled to the most frequent name (`round(log(count) / log(top) × 11)`, at least 1). Empty: no Names step |
| `nameFixes` | object | `{"Gryphon": "GRIFF-on"}`: for each listed name with a fix, the right side of the fix that applies to it (the book's list first, then the global one), as written in the list. A row's field shows it |
| `fixes` | list | YOUR FIXES: `[{word: "Gryphon", say: "GRIFF-on", scope: "book"}, …]`, one per left side, the book's (`"book"`) first, then the global ones (`"all"`) the book doesn't override, each in its file's order |
| `bookListName` | string | the book's list file name, `"alice.pronunciations.txt"` (for the footnote) |
| `playingName` | string | the name whose row is playing (or being voiced), `""` otherwise |
| `tryPlaying` | bool | the TRY ANY WORD text is playing (or being voiced) |

| Slot | Does |
|---|---|
| `setNameFix(word, say)` | save how to say a listed name. An empty (or blank) `say` removes its fix. A fix that exists is changed in the list that has it (keeping its left side, arrow, spacing and comment); a new one goes at the end of the book's list. Nothing is written if it's the same as before. A respelling the list can't hold is refused with a sentence in the banner that says what to do: a phonetic spelling (IPA symbols, including stress and length marks; eSpeak's `[[…]]` markup anywhere in it; or plain letters wrapped in /slashes/ or [brackets]), or a "#" that would start a comment. A name with no fix because its list line is IPA gets the respelling on that line, in whichever list has it, and that list's other IPA lines for the name are removed |
| `removeFix(scope, word)` | remove the fix for `word` from the book's list (`"book"`) or the global one (`"all"`) |
| `toggleFixScope(scope, word)` | move the fix to the other list (the THIS BOOK / EVERY BOOK pill): it is written to the other file first, then removed from this one |
| `playName(word)` | voice `word` with the fixes, in the chosen voice and speed, and play it; again to stop |
| `playText(text)` | the same for any text (TRY ANY WORD). Again with the same text (spaces at the ends aside) stops it; other text, such as the field edited while it plays and Enter pressed, plays the new text instead, and `tryPlaying` stays true. An empty text plays nothing, so it only stops what plays. Enter in `tryField` sends the field's text. `tryButton` reads "Stop" while it plays, and then sends `""`, so a press stops it even after the field was edited; otherwise it reads "Hear it" and sends the field's text |

**Playing.** The preview, the rows' buttons and TRY ANY WORD share one path (`PreviewJob` on the worker, then the system player, as `togglePreview`): only one thing plays at a time, pressing another button switches to it, pressing the same one again stops it (Enter in TRY ANY WORD's field after an edit plays the new text instead), and changing screen, voice or speed stops it too. Each voiced text is cached by voice, speed and the text as spoken, so a changed fix is voiced afresh.

**Saving** (`gui/fixes.py`). Each list is kept as its file's text. A change re-reads the file first (so lines added in an editor meanwhile are kept), applies `pronunciations.edit` and saves it with `pronunciations.save`: a temporary file next to it, moved into place, a symbolic link followed, the file's permissions kept, and a list left empty removed rather than kept as an empty file. If the book's folder (or the data folder) can't be written, the banner says so in a sentence ("Tomecast couldn't save alice.pronunciations.txt in /books (permission denied). The change works until you close Tomecast.") and the change is kept for the session. A list that exists but can't be read is never written, and the banner says so when the book opens, so its fixes aren't missed only after a long conversion: *"Tomecast couldn't read alice.pronunciations.txt (it isn't UTF-8 text), so its fixes won't be used. Save it as UTF-8 text, then open the book again."* (or "…(permission denied)… Check its permissions…"). The list for every book is named by its path in the data folder. A fix change that works clears a banner an earlier fix change put up.

**Converting with the fixes.** `ConvertJob.fixes` is `None` normally: the worker reads the lists with `load_for_book(data folder, book)`, exactly as the command line does, and builds the `TextPrep` that `plan_chunks` and `convert_book` use. When a change couldn't be saved, the window passes its own lists instead, so the fix still reaches the book. Lines the lists can't use are added to the done screen's warnings ("Pronunciation list: alice.pronunciations.txt, line 3: …"), and so is a list that couldn't be read, in the same plain words as the banner ("Pronunciation list: couldn't read /books/alice.pronunciations.txt (it isn't UTF-8 text), so its fixes aren't used.").

`NamesScreen.qml`: header buttons `namesBackButton` and `namesStartButton` (and `namesDownloadNote`, as on Voice); the table `namesTable` with rows `nameRow<i>` (`nameWord<i>`, `nameCount<i>`, `nameMeter<i>`, `nameField<i>`, `namePlay<i>`) and `showAllNames`; the side panel `namesSide` with `tryField`, `tryButton`, `tryWave`, `heardAs`, `fixesCount`, rows `fixRow<i>` (`fixText<i>`, `fixScope<i>`, `fixRemove<i>`) and `fixesNote`. A row's field saves on `editingFinished` (Enter, Tab or a click elsewhere) and then shows what was saved. Saving rebuilds the list of fixes, so the pill and Remove don't take focus on the press (`focusPolicy: Qt.TabFocus`): a press and release on different rows would be no click. Their click moves focus to them, which saves a name being typed first, and then changes the fix that was clicked (`fixClicked` in `NamesScreen.qml`). After the THIS BOOK / EVERY BOOK pill or Remove rebuilds the list, keyboard focus goes back to the same fix's pill (or the Remove now in that place).

### Converting

| Property | Type | Meaning |
|---|---|---|
| `stage` | string | `"downloading"`, `"starting"`, `"voicing"`, `"packaging"` |
| `downloadLabel` | string | e.g. `"DOWNLOADING THE KOKORO VOICE MODEL · 45% OF 190 MB"` |
| `chunksDone`, `chunksTotal` | int | for the sentence grid and the percentage |
| `chapterLabel` | string | the chapter being voiced, in capitals: `"A CAUCUS-RACE AND A LONG TALE"` |
| `timeLeft` | string | `"00:30:32"`, or `"--:--:--"` until it's measurable |
| `progressLabel` | string | `"225 / 1,610 PIECES · 14%"` |
| `speedLabel` | string | `"4.7× REAL TIME"` (measured: the audio voiced in this run ÷ the time spent voicing it, from the start of its first piece to the end of its last, minus pauses; pieces reused from an earlier run and packaging don't count, so it's the voice's speed, as the speed test measures it) |
| `nowSpeaking` | string | the sentence being voiced |
| `paused` | bool | |

| Slot | Does |
|---|---|
| `pauseConversion()` | pauses before the next piece. **Only while `stage == "voicing"`**: during the download, the start-up and packaging it does nothing. |
| `resumeConversion()` | |
| `cancelConversion()` | stops after the current sentence; the work is kept, so starting the same book again resumes. **Not available while `stage == "packaging"`**: it does nothing then, because the audiobook is written regardless. |

Availability by stage (`ConvertingScreen.qml` disables the buttons to match; a paused conversion can always be resumed):

| `stage` | Pause | Cancel |
|---|---|---|
| `downloading`, `starting` | no | yes |
| `voicing` | yes | yes |
| `packaging` | no | no |

`convert_book()` calls `control.checkpoint()` after the last piece and right before packaging, so a Cancel that came during the last piece stops there (nothing is written, and "Stopped" is true). It then calls `control.commit()`: from that moment `ConversionControl.cancel()` and `pause()` return `False` and change nothing. The window uses the return value, so a Cancel that races the `"packaging"` stage message is refused instead of reporting "Stopped" while the book is written. Quitting the window during packaging waits for it to finish (`shutdown()` asks with `control.cancel()`, which refuses exactly when packaging has begun, so a commit can't slip in between looking and cancelling). At any other time quitting doesn't wait long: `shutdown()` stops every running engine at once (`stop_all_engines()`), the worker's waits stop when asked, and it waits at most `SHUTDOWN_WAIT_MS` twice over. If the worker is still busy even then (an engine stuck in a graphics driver, a stalled download), `app.finish()` writes the settings and leaves with `os._exit`: returning would let Qt destroy a running thread, which aborts with a core dump. The engines still get SIGKILL from the parent-death signal. SIGTERM (logout, `kill`) and Ctrl-C quit the window the same way (`quit_on_signals()` in `app.py`), from before the backend starts its worker thread until `finish()` has stopped it; one that comes while the window is still starting quits as soon as the event loop runs, instead of raising `KeyboardInterrupt` and leaving the thread running. So does a hang-up (SIGHUP: the terminal that started `tomecast gui` closed, an ssh session dropped), except on Windows, which has none, and under `nohup`, which ignores it from the start and so leaves it ignored. Otherwise a hang-up would end the window at once: a book being packaged wouldn't be written, and its hidden `.partial.m4b` would stay in the book's folder. A real terminal's shell hangs up on ffmpeg too, so packaging then fails, its finally block removes the half-written file and its scratch folder, and the voiced pieces stay for the next Start. After a hang-up, `sys.stdout` and `sys.stderr` drop write errors (`_AfterHangUp`): the terminal is gone and every write to it fails (EIO), and the first message said while quitting would otherwise stop the shutdown half-way. A stream that is still there, such as `2> log`, keeps getting everything. The previous handlers and streams are put back when the window has stopped.

A book that finishes reading while a conversion runs (a drop that started before Start was pressed) is dropped: `_on_book_read` clears `loading` and leaves the converting screen, the book and the conversion alone.

**When a conversion fails** the window goes back to the voice screen and the banner says what went wrong (`failure_sentence()` in `gui/worker.py`), followed by "The audio made so far is kept, so starting again continues from there." when some was made (or the update rollback's sentence). For these failures it's one plain sentence that says what to do, without ffmpeg's log, error numbers or URLs, and the full error goes to the log on stderr instead:

- A full disk (`ENOSPC` anywhere in the error's chain, or ffmpeg's last lines saying "No space left on device"): *"There isn't enough free space for the book's folder (/books). Free some space, then press Start again."* The folder is the one holding the file the error names; with no file named, it's the book's folder when packaging (ffmpeg writes the audiobook there) and Tomecast's data folder otherwise (the voiced pieces and downloads go there).
- A folder Tomecast can't write to (`EACCES`, `EPERM`, `EROFS` or `ENAMETOOLONG` anywhere in the error's chain, naming a file), in the book's folder: *"Tomecast can't save the audiobook in /books: permission denied. Move the book to a folder you can write to, and open it again."* ("its disk is read-only"; for a name too long, "…to a folder with a shorter path…"). In the data folder, or anywhere else: *"Tomecast can't use its data folder (/…/tomecast): its disk is read-only. Check that you can write there, then press Start again."* An error that names no file keeps its own text, and a refused connection is the download's sentence below, not a folder's.
- ffmpeg failing for another reason: *"Tomecast couldn't put the audiobook together (ffmpeg stopped with exit code 1)."* `PackagingError.exit_code` and `log_tail` carry what ffmpeg said; the message itself is unchanged, for the command line.
- A download that couldn't connect, or broke off: *"Tomecast couldn't download the Kokoro voice model (82M, 8-bit). Check the internet connection, then press Start again."* (`DownloadError.asset_name`, with the reason as its cause). One the server refused says its HTTP error and "Try again later."
- An engine that crashed, didn't start, or stopped when the graphics card ran out of memory or was lost: the first line of its message, as a sentence (*"The voice engine keeps crashing."*). The engines' errors end with ":" or "Its log:" and the last 20 lines of the engine's log; the banner leaves those out, and the whole message goes to the log on stderr. The same goes for any error message of more than one line, in the banner for a conversion, reading a book, the AI layout pass or a preview (`_as_sentence()`), so the banner stays a few lines tall at the smallest window size (400×560) and Dismiss stays in view.
- Anything else is the error's own message, as a sentence.

The AI layout pass's download uses the same sentences, ending "then turn on Read complex layouts with AI again" instead of "then press Start again" (`failure_sentence(..., again=LAYOUT_AGAIN)`).

**The voice check** (architecture §4) runs in the window as on the command line, before anything is downloaded or voiced. The worker passes `plan_chunks` the voice that reads the book, after routing (`voice=job.voice`), and a list for its warnings (`warn=`). Only the ticked chapters are checked.

- A book mostly in a script the voice can't read is refused. `UnreadableTextError` is a `MissingAudioError`, so the existing error banner shows the check's own sentence, which names the voices that read it: *"This book (Chinese, zh) is mostly Chinese characters (Han), but the voice af_heart reads American English, so it can't read the words: they'd come out as letter names or noise. The Mandarin Chinese voices read it (see `tomecast voices`)."* Nothing is downloaded or voiced, no work folder is made, and no engine build is blamed. A premium voice is checked as the Kokoro voice routing gives the book to (Kokoro's George for a Chinese book with UK_George), so the refusal comes before its 1.8 GB download.
- A piece the voice has no sound for at all is refused by its ID, as before, and now the letters only the voice's own language has no sound for count too. So in a French book read by af_heart, a paragraph of Devanagari digits (English eSpeak says nothing for them) is refused before voicing, instead of stopping the book when its turn comes.
- A book the voice can read is made with every word. Each chapter with stretches of a script the voice can't read (a Greek quotation in an English book) is named in the done screen's `warnings`, after routing's notes and before an engine update's: *"Chapter 1, “The Sea”, has Greek text that the voice af_heart can't read, so it will come out as letter names or noise: “επι οινοπα πόντον”."*

The window adds no message to the Voice screen before Start: the refusal and the notes use the banner and the done screen's list that are already there.

### Ticked sections and resuming

`convert_book(book, engine, output, *, workdir, chapters=None, overwrite=True, ...)` takes the **whole** book and `chapters`, the indices into `book.chapters` to voice (`None`: all). Chunk IDs (`cNNN-…`) always use the chapter's index in the whole book, so the same chapter has the same chunk files whichever sections are ticked, and a run from the command line and a run from the window reuse each other's work. The M4B gets only the chosen chapters, in book order. Progress reports `chapter_index` as the position among the chosen chapters (so it indexes the converting screen's labels), and `chunks_total` counts only their chunks. The worker hands `convert_book` its speed meter (`_Meter`) wrapped around the engine, and the meter passes the engine's `voice_speed` and `tempo` on, so a book from the window above 1.5× gets the same time-stretch as one from the command line (and the same length check).

### Where the book is written

The window passes `overwrite=False` and `format=outputFormat`. For MP3, `startConversion` picks the folder `<title>` (or `<title> (2)`…) and `write_mp3s` claims the name with `mkdir` when it publishes, trying `(2)`, `(3)`… if somebody made it meanwhile; the folder is `ConversionResult.output`, and `ConvertResult.size_bytes` is the size of all its files. For M4B, `startConversion` picks `<title>.m4b` (or `<title> (2).m4b`…) if the name is free then, and `write_m4b` checks again when it publishes: it hard-links the finished file to the wanted name (which fails if the name exists), and tries `(2)`, `(3)`… if somebody saved a file there meanwhile. The file that was written is `ConversionResult.output`, which becomes `ConvertResult.output` and so `outputPath`. The command line passes `overwrite=` whether `--force` was given and `rename=False`: without `--force` it never uses "(2)", and a name taken while the book was made stops it with `OutputExistsError` instead (architecture §7).

### Done

| Property | Type | Meaning |
|---|---|---|
| `outputPath` | string | the file that was written (for MP3, the folder), taken from `ConversionResult.output` (it may be `<title> (2).m4b` if the name was taken while converting) |
| `audioLength` | string | `"2:47:00"` |
| `doneSummary` | string | `"OF AUDIO · 12 CHAPTERS · 79 MB · MADE IN 36 MIN"`; for MP3, `"OF AUDIO · 12 MP3 FILES · …"` |
| `warnings` | list of string | e.g. a damaged cover was left out, or a chapter has text the voice can't read (see "The voice check") |

| Slot | Does |
|---|---|
| `openOutputFolder()` | open the folder in the file manager (for an MP3 run, the folder of MP3 files itself; for an M4B, the folder holding the file) |
| `convertAnother()` | back to `"drop"` with no book (as `goTo("drop")`), keeping voice and speed |

### The graphics card

The jobs sent to the worker carry `use_gpu` (`useGpu` and `gpuAvailable`). The engine factory is `(data folder, voice, speed, use_gpu) -> Engine`; the real one is `AutoKokoro` (or `AutoMing` for a premium voice, which is an `AutoKokoro`), which falls back to the CPU itself and sets `engine.warning`, `engine.device_label` and `engine.gpu_description` once started. The worker reports the description through its `deviceChosen(description, asked)` signal (`asked`: the scan looked for the card, or the job asked for it; only then does an empty description clear `gpuName`), and adds the engine's warning to the conversion's `warnings` (so the done screen shows "The graphics card didn't work, so Tomecast used the CPU."). Previews use the card's engine only if some build of it is already installed (previews never download, and use the build in use while an update waits), else the CPU's. The preview engine keeps running between previews; switching "Use graphics card" off stops one running on the card at once (the worker's `leave_card`, after the job in hand), so it doesn't hold the card's memory until the next preview. The work folder is keyed by `use_gpu` and the engine build in use, so a run with the card switched off and one with it on never share chunks (the Vulkan build's own CPU fallback keeps the book's folder: same build, voice and seed).

**Out of graphics memory** (#49, architecture §5). `AutoKokoro` carries on on the CPU by itself, with the same voice, from the piece that failed, and sets `Engine.out_of_memory`, `Engine.fell_back` and `Engine.warning` (as it started, or partway through the book). The worker notices the partway case when `fell_back` is newly set after a piece (`_Meter` wraps every `synthesize`, and looks in a `finally`, so the switch is noticed even when the CPU's first try at that piece fails and `convert_book` retries it). Either way it:

- sends `noticed(job, sentence, threads)`, with the CPU threads the engine was made with. The backend sets `gpuName` to `""`, so `hardwareLabel` (and the converting screen's status line) says the CPU, and takes that thread count as it is instead of reading the machine again (a charger pulled mid-book would otherwise file this run's CPU speed under `CPU/4` while the engine voices with 8);
- the backend puts the sentence in the existing error banner (`errorMessage`) while the book is made: *"The graphics card ran out of memory, so Tomecast carried on with the same voice on the CPU (slower)."*, or *"The graphics card didn't have enough free memory, so Tomecast used the CPU (slower)."* at start. The banner keeps its look; Dismiss clears it. When the book is done the backend clears it, because the done screen's `warnings` list the same sentence. A failure or Cancel replaces it as usual. As the engine starts, only running out of memory shows in the banner: a card that didn't work there for another reason shows only on the done screen, as before. Partway through a book, any move to the CPU does (`_Meter` calls the same `on_fallback`), including the card lost and a crash restart that came back off the card (below);
- measures the speed and time left again from the next piece, because the card's speed says nothing about the CPU's. Until the CPU has voiced `MIN_VOICED_FOR_ESTIMATES` pieces, the speed is the CPU's as the window knows it (`ConvertJob.cpu_speedup`: its `CPU/<threads>` speed, from the speed test or a conversion this session), and the time left is the rest of the text at that speed; with no known CPU speed it shows `--:--:--` until measured.

Such a run doesn't prove the engine build (it's a CPU-fallback run; `Engine.proves()` leaves it out, and eSpeak NG is still proven), and a failure after it never rolls a build back: other programs used up the memory, not the build.

**The card lost** (`VK_ERROR_DEVICE_LOST`, #53) partway through a book works the same way, with `Engine.device_lost` set instead of `out_of_memory`, and the banner says *"The graphics card stopped working, so Tomecast carried on with the same voice on the CPU (slower)."* Lost as the engine starts, it's the general "didn't work" note, on the done screen only (`deviceChosen("")`, no banner), though a failure after it still never rolls a build back.

**A crash restart that comes back off the card** partway through a book (the engine crashed, and its restart reported another backend or wouldn't start on the card again, architecture §5) also carries on on the CPU, with `Engine.fell_back` set but neither `out_of_memory` nor `device_lost`. The banner says *"The graphics card didn't work, so Tomecast used the CPU."* The run doesn't prove the engine build, but a failure after it can still roll an unproven build back.

A preview that moves to the CPU (for any of these reasons) sends `deviceChosen("")`, so the hardware label says the CPU at once.

The start-up speed test's `Speeds.cpu_threads` is the thread count the CPU was measured with; the backend files the speed under `CPU/<that count>`, not the count it reads when the result arrives.

**The premium voice in the worker.** Before making the engine (always through `voices.make_engine`), the conversion routes the book's language (`voices.route`, architecture §4): an Italian book with a premium voice is made with the closest Kokoro voice, and a Kokoro book in a language only the premium voice is checked for goes to it only if `voices.premium_can_take()` (already installed, a card with room: routing never downloads it). A book that ends up with the premium voice above 2× is made at 2×, never refused. The sentences saying so are listed first among the done screen's notes. When routing changes the voice, the worker sends `routed(voice)` before anything is voiced, so the window measures the book as the voice that reads it. A new engine build is self-checked for the job's own voice (`voice_checks(root, job.voice, …)`), so a premium-only install never runs Kokoro's check. A premium-voice failure never rolls the engine build back. The window keeps the premium voice's speeds apart from Kokoro's (`_speed_key(device, "ming")` adds `/ming`), uses them, at its voice speed of 1.0, for the premium voice's estimate (`DEFAULT_PREMIUM_SPEEDUP`, 3.0×, until measured: Ming on Vulkan with 5 flow steps on the maintainer's NVIDIA card; with that default, a speed test's, the estimate adds the listen-back check's cost, `listen_back=True`, while a speed a book measured already includes it), and files what a book measures under the voice that voiced it (Kokoro's, once Kokoro has taken over or when routing sent the book to it); the hardware label and the "Use graphics card" note show Kokoro's. What a run needs installed (`AssetsFor`, now `(voice, use_gpu) -> assets`) and what the worker remembers as prepared or usable are per engine and per card choice, since Kokoro and Ming need different files. A premium voice is previewed only on the card, with its model installed; otherwise the banner says "The premium voice downloads once, when you start converting a book with it on the graphics card. Previews work after that." The preview engine is restarted when the voice moves between Kokoro and Ming. Ming's speed is all `tempo`, which the worker's speed meter passes on to `convert_book` (see above). If the graphics card fails during a premium-voice book, Kokoro takes over (the default of `--if-card-fails`; the window has no setting for it yet): the worker hands the engine a `BookPosition` fed by its progress reports, so the note names the chapters in the premium voice, and it reaches the window as #49's note does (`noticed`), in the existing error banner while the book is made, then with the done screen's notes. For example: "The graphics card stopped working, so the rest of this book uses Kokoro's George (similar British voice). Chapter 1 is in the premium voice." When Kokoro carries on on the card, the worker sends `deviceChosen` again after the notice, so the hardware label names the card rather than the CPU. A premium preview is made with `if_card_fails = "stop"`, so it never turns into Kokoro: it fails with the banner instead.

On `VoiceScreen.qml`, in the preview panel below the speed meter and only when `gpuAvailable`: a `CheckRow` (the same component as "Skip front matter") labelled "Use graphics card" (`useGpuSwitch`), and a muted `MonoLabel` (`gpuNote`) showing `Backend.gpuNote`.

**Downloads, updates and the self-check.** Before converting, the worker runs `tomecast.downloads.prepare()` for the files the choice needs: pressing Start counts as agreeing to the downloads. It's skipped for the rest of the session once nothing is left to download or check; a download that failed, or a check with no verdict, is tried again at the next Start. `downloadLabel` reads `"DOWNLOADING ONCE (1 OF 2) · …"` for a first install and `"DOWNLOADING AN UPDATE · …"` for a newer engine build; the self-check of a new build runs during the `"starting"` stage. Waiting for another Tomecast that is installing, downloading and the self-check all stop when the conversion is cancelled or the window closes, and a stopped check records nothing. If the update didn't work on this computer, or couldn't be downloaded, the old build is used and the conversion's `warnings` start with *"The voice engine update didn't work on this computer, so Tomecast kept using the previous version."* (or "…couldn't be downloaded…"), shown on the done screen like the other notes. The engine is given the builds `prepare()` chose (`Engine.pin_builds`), and the work folder is keyed by them. If a just-switched build then fails on the book, it's rolled back (see architecture §11) and the error banner's message ends with that sentence and "Start again to make the book with it." (never while stopping or after Cancel). A finished book marks the builds it proves as proven (`Engine.proves()`): all of them, or after the run fell back to the CPU (`Engine.fell_back`, at start or partway) all but the engine build, so eSpeak NG is still proven. That happens after `converted` is sent, so the done screen never waits on another Tomecast's install. A run in which the graphics card ran out of memory or was lost (`Engine.out_of_memory`, `Engine.device_lost`) never rolls back. The checks are injectable for tests (`Backend(engine_check=...)`: `(data folder, use_gpu, cancelled) -> SelfCheck | [VoiceCheck]`).

**The speed test.** At start-up the window sends one `ScanJob(gpu=gpuAvailable and useGpu)` to the worker: with "Use graphics card" off, Tomecast doesn't touch the card at all. Switching it on later sends another `ScanJob(gpu=True)` if the card's name or speed isn't known yet. The job lists the cards once (`Backend(device_scanner=...)`, `(data folder, cancelled) -> list[GpuDevice] | None`, `None` meaning there's no graphics-card build or it didn't answer), takes the card's name from that list, closes any preview engine, and calls the speed probe with the same list (`Backend(speed_probe=...)`, `(data folder, gpu, cancelled, devices) -> Speeds`; the real one is `tomecast.speed.probe`, with short time limits, a failure remembered for 3 days (but not running out of graphics memory: other programs are using the card, so it's measured again at the next start-up), and closing the window stopping it), so the cards aren't listed twice in one scan. That returns the CPU's speed and, with `gpu`, the card's: remembered in `speeds.json` per engine build and device, or measured now with the builds that are installed (a few seconds each, once per build and device; nothing is downloaded, and nothing is measured before the first conversion has installed the engine). The worker sends them back with `speedsKnown(Speeds)`, which fills `hardwareLabel`, `gpuNote` and `selectionSummary`'s "TO MAKE HERE" estimate. Until a speed is known the estimate uses 4.7× (`DEFAULT_SPEEDUP`). Because the worker runs one job at a time, a book opened during that first measurement is read once it's done.

## `DotGrid` (QML type from `dotgrid.py`)

```qml
DotGrid {
    total: Backend.chunksTotal      // one dot per piece of text
    done: Backend.chunksDone
    columns: 70
    dotSize: 5; gap: 3              // logical px; implicitWidth/Height follow
    doneColor: Theme.text; currentColor: Theme.accent; waitColor: Theme.wait
    complete: false                 // true: every dot in doneColor (the done screen)
}
```

One `QQuickPaintedItem`. It repaints only when a property changes, and draws in device pixels, so it stays crisp at fractional scaling. A paint costs time in proportion to the dots it draws: each dot is a small antialiased picture, made once per colour, screen scale and sixteenth-of-a-pixel position, and copied into place. A new `done` repaints only the rows whose dots changed (`update(QRect)`), and the paint draws only the dots that reach its clip, so a progress tick costs the same for a 35,000-piece book as for a short one. Any other change repaints it all, and so does a `done` that comes before that repaint has happened. Accessible role: progress bar, named "<done> of <total> pieces voiced".

## Gotchas found while building it

- **Register `Backend` before creating the QML engine.** With PySide6 6.12, calling `qmlRegisterSingletonInstance` after a `QQmlEngine` exists breaks that engine.
- **One QML engine per process.** A second engine doesn't see the shared singleton's change signals, so the tests share one window and reset the demo backend between tests.
- **No QML property may start with `on` plus a capital.** QML reads it as a signal handler, so the accent's text colour is `Theme.textOnAccent`, not `onAccent`.
- **Qt asks image providers for screen pixels** (`sourceSize` times the screen scale), and the dots provider draws for that scale.
- **`QQuickPaintedItem` merges `update()` and a later `update(rect)` into just the rect,** and a resize gives the item a new, empty texture without calling `update()`. So `DotGrid` remembers that it owes a whole repaint (any change but `done`, a resize, a new window or screen scale) and asks for everything until it has painted it.

## Testing

- Headless: `QT_QPA_PLATFORM=offscreen` (set in `tests/gui/conftest.py`, together with an empty `QT_QPA_PLATFORMTHEME` so the desktop's theme plugin can't leak a colour scheme in; the backend fixture also replaces `system_reduce_motion`, so the real `gsettings` never runs), using pytest-qt's `qtbot`.
- The backend is tested with a fake engine (`tests/test_convert.py` has the pattern): a whole conversion through the backend, with pause, cancel and resume.
- `scripts/gui_screenshots.py` renders every screen in both themes to PNG, from a demo backend with Alice in Wonderland's real numbers, so the window can be compared with the mockups without a display. Some screens are also drawn in other states (`VARIANTS`: the chapters screen with the AI layout pass reading and done); `--screens` picks screens and `--height` draws at a fixed window height.
